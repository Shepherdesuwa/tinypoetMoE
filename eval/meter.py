"""Generate and mechanically score the frozen Luna V1 test questions."""
from collections import defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path

from opencc import OpenCC

from configs.loader import project_path
from core.checkpoints import file_provenance, read_checkpoint, restore_model
from core.files import sha256, write_json
from core.runtime import run_environment, setup_torch
from data.prepare import body_key, clean_text
from data.sft import LABEL_KEYS, SCHEMA, load_references, parts_of, read_json, rows, structured_prompt, verified_file
from data.sft_meter import Meter
from data.sft_psi import Score, allowed_rhyme, historical_readings
from inference.rollout import rollouts
from model.tokenizer import GENRES, decode_body, encode


DEFAULT_CASES = "outputs/sft-psi-18k/生成抽测-各50.json"


def load_scores(directory, manifest):
    source = verified_file(directory / "scores.json", manifest["scores_sha256"])
    scores = defaultdict(list)
    for entry in read_json(source):
        meter = Meter(**entry.pop("meter"))
        entry["pauses"] = tuple(map(tuple, entry["pauses"]))
        scores[meter.genre, meter.name, meter.variant].append(Score(meter, **entry))
    return scores


def match_score(row, scores):
    thought = row["thought"]
    genre = thought["genre"]
    profile = (genre, thought[LABEL_KEYS[genre]], row["source"]["meter_variant"])
    candidates = scores[profile]
    matches = [score for score in candidates if row["meter_template"] in
               (score.render(), score.render(thought["selected_rhymes"]))]
    if len(matches) != 1:
        raise ValueError(f"Cannot resolve the frozen score for {row['source']['work_id']}")
    return matches[0]


def frozen_questions(directory, manifest, cases_path, limit):
    source = verified_file(directory / "test.jsonl", manifest["splits"]["test"]["sha256"])
    frozen = read_json(cases_path)
    if frozen["split"] != "test" or frozen["test_sha256"] != manifest["splits"]["test"]["sha256"]:
        raise ValueError("The benchmark questions must match the frozen test split")
    by_id = {row["source"]["work_id"]: row for row in rows(source)}
    cases = frozen["cases"][:limit]
    ids = [case["work_id"] for case in cases]
    if not ids or len(set(ids)) != len(ids) or any(work not in by_id for work in ids):
        raise ValueError("Missing, repeated, or unknown benchmark questions")
    questions = [by_id[work] for work in ids]
    for stored, row in zip(cases, questions, strict=True):
        if (stored["instruction"], stored["meter_template"]) != (row["instruction"], row["meter_template"]):
            raise ValueError(f"The question or template changed for {stored['work_id']}")
    train = verified_file(directory / "train.jsonl", manifest["splits"]["train"]["sha256"])
    bodies, groups = set(), set()
    for row in rows(train):
        bodies.add(body_key(row["answer"]))
        groups.add(row["source"]["group_id"])
    if any(body_key(row["answer"]) in bodies or row["source"]["group_id"] in groups for row in questions):
        raise ValueError("A benchmark question overlaps the training split")
    return questions, bodies


def match_rhyme_groups(parts, score, readings):
    group_choices = []
    for positions in score.rhymes:
        allowed = []
        for index in positions:
            slot = score.meter.pattern[index][-1]
            ends = readings.get(parts[index][-1], {})
            allowed.append({group for group, tones in ends.items() if allowed_rhyme(slot, tones)})
        group_choices.append(sorted(set.intersection(*allowed)))
    return next((groups for groups in product(*group_choices)
                 if all(a != b for a, b in zip(groups, groups[1:]))), ())


def score_reply(reply, row, score, tokenizer, tones, readings, train_bodies):
    end = tokenizer.convert_tokens_to_ids("<EOT>")
    marker = tokenizer.convert_tokens_to_ids("<ANSWER>")
    finished = bool(reply and reply[-1] == end)
    tokens = reply[:-1] if finished else reply
    boundary = tokens.index(marker) if marker in tokens else len(tokens)
    body = decode_body(tokenizer, tokens[boundary + 1:])
    clauses = parts_of(body)
    valid = finished and tokens.count(marker) == 1 and bool(clauses)
    actual = tuple(map(len, clauses))
    exact = valid and actual == score.meter.lengths
    violations = None
    if exact:
        assigned = row["thought"]["selected_rhymes"]
        if row["meter_template"] != score.render(assigned):
            assigned = match_rhyme_groups(clauses, score, readings)
        violations = score.check(body, tones, readings, assigned) if assigned else {"韵部": "未匹配"}
    unmarked = [part for index, part in enumerate(clauses) if index not in score.meter.repeated]
    return {
        "work_id": row["source"]["work_id"],
        "genre": score.meter.genre,
        "form": score.meter.name,
        "instruction": row["instruction"],
        "meter_template": row["meter_template"],
        "expected_lengths": score.meter.lengths,
        "actual_lengths": actual,
        "thought": decode_body(tokenizer, tokens[:boundary]),
        "body": body,
        "valid": valid,
        "exact_lengths": exact,
        "rhyme_ok": violations is not None and not {"韵部", "韵脚不符_句_实际字_要求韵部"}.intersection(violations),
        "full_meter": violations == {},
        "repeated": len(set(unmarked)) < len(unmarked),
        "train_copy": bool(body_key(body) in train_bodies),
        "violations": violations,
    }


def evaluate_meter(config, target, checkpoint, tokenizer_path=None, *, cases_path=None, output_path, limit=None):
    if limit is not None and limit < 1:
        raise ValueError("Benchmark limit must be positive")
    if config["batch_size"] < 1:
        raise ValueError("Benchmark batch size must be positive")
    output_path = Path(output_path)
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"Benchmark report already exists: {output_path}")
    directory = project_path(config["data"])
    cases_path = project_path(cases_path or DEFAULT_CASES)
    manifest_path = directory / "manifest.json"
    manifest = read_json(manifest_path)
    payload, architecture, tokenizer, _ = read_checkpoint(checkpoint, tokenizer_path)
    signature = sha256(manifest_path)
    if (manifest.get("curriculum") != "psi_composition" or payload.get("pipeline") != SCHEMA
            or payload["stage"] != "sft" or payload["data_signature"] != signature
            or payload["tokenizer_signature"] != manifest["tokenizer_signature"]):
        raise ValueError("The checkpoint and dataset must match the frozen Luna V1 composition benchmark")

    questions, train_bodies = frozen_questions(directory, manifest, cases_path, limit)
    scores = load_scores(directory, manifest)
    data_config = manifest["config"]
    convert = OpenCC("t2s").convert
    clean = lru_cache(maxsize=65536)(lambda text: clean_text(text, convert))
    seed_tones, seed_rhymes, *_ = load_references(project_path(data_config["reference"]), clean)
    tones, readings = historical_readings(project_path(data_config["references"]), clean, seed_tones, seed_rhymes)

    device, dtype, precision = setup_torch(target, config["seed"], config["precision"])
    model = restore_model(payload, architecture, device).eval()
    context = payload["context_length"]
    provenance = file_provenance(checkpoint, payload)
    del payload
    encoded = [(index, encode(tokenizer, structured_prompt(row["instruction"], row["meter_template"])))
               for index, row in enumerate(questions)]
    encoded.sort(key=lambda item: len(item[1]))
    width = config["batch_size"]
    results = [None] * len(questions)
    for start in range(0, len(encoded), width):
        chunk = encoded[start:start + width]
        prompts = [ids for _, ids in chunk]
        budget = min(384, context - max(map(len, prompts)))
        if budget < 1 or any(tokenizer.unk_token_id in ids for ids in prompts):
            raise ValueError("A frozen benchmark prompt is oversized or has an unknown token")
        replies = rollouts(model, prompts, tokenizer, device=device, dtype=dtype, limit=budget, temperature=0)
        for (index, _), (reply, _) in zip(chunk, replies, strict=True):
            row = questions[index]
            score = match_score(row, scores)
            genre = score.meter.genre
            results[index] = score_reply(reply, row, score, tokenizer, tones[genre], readings[genre], train_bodies)
    metrics = ("valid", "exact_lengths", "rhyme_ok", "full_meter", "repeated", "train_copy")
    genres = {}
    for genre in GENRES:
        subset = [row for row in results if row["genre"] == genre]
        genres[genre] = {"total": len(subset), **{key: sum(row[key] for row in subset) for key in metrics}}
    summary = {"checkpoint": provenance, "split": "test", "split_sha256": manifest["splits"]["test"]["sha256"],
               "cases_sha256": sha256(cases_path), "data_signature": signature, "genres": genres,
               "config": config, "environment": run_environment(device, precision)}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, {**summary, "cases": results}, replace=False)
    return {**summary, "output": str(output_path.resolve())}
