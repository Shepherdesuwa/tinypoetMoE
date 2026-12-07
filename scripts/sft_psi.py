#!/usr/bin/env python3
"""Produce complete, independently generated PSI-style student training samples."""

import argparse
import fcntl
import hashlib
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from functools import lru_cache
from itertools import groupby
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.loader import load, project_path
from core.files import canonical_bytes, new_directory, sha256, write_json
from core.luna import MODEL, Luna, object_schema, teacher_metadata, usage_report
from core.runtime import configure_device
from data.prepare import SPLITS, body_key, clean_text
from data.sft import (
    HAN, LABEL_KEYS, SCHEMA, eligible_record, load_references, parts_of, read_json, rows, verified_file, write_split,
)
from data.sft_meter import Meter, allowed, qu_profiles
from data.sft_psi import NUMBERS, Score, allowed_rhyme, ci_score, historical_readings, poem_scores
from model.tokenizer import load_fast_tokenizer
from rapidfuzz.distance import Levenshtein


SCENES = (
    "暮市散场", "渡口送别", "远人回村", "江头停船", "春汛过桥", "夜里守城", "初雪扫院", "灶边等人",
    "驿站换马", "茶铺避雨", "夜航闻笛", "重访旧校", "荒园寻碑", "清晨赶集", "小院育蚕", "村口打铁",
    "山寺撞钟", "暮春采桑", "新米入仓", "放牛过岭", "旧友借灯", "风中晒书", "写好的信迟迟未寄", "初秋夜织",
    "船上补网", "寒夜煮药", "旅舍听雨", "灯会散去", "溪上观洗衣", "荒村遇见归人", "客舍闻鸡", "棋局未终",
    "渔人收桨", "边城换岗", "石桥修成", "疏林伐木", "节后拆灯", "雨里卖花", "冬夜试新酒", "坡上拾柴",
    "送学徒出门", "济水扛行李", "书馆归还旧卷", "草市收摊", "旱后开渠", "入夜缝衣", "晴日补屋瓦", "山路借伞",
    "隔墙听邻家教孩子识字", "清明归乡扫墓", "江边候信", "雨里过渡", "破篱边看新苗", "晨光里叫卖豆腐",
    "寒潮来时分炭", "小孩趁雪放纸鸢", "远客带走一包新茶", "夏天河水忽涨", "中秋陪老人看月", "秋分迁蜂箱",
)
ANGLES = (
    "用一个动作写出情绪", "从旁观人眼里写", "先听见声音，再看见那个人", "末句收在一个近处的细节",
    "写出事情做完后留下的痕迹", "从一个微小的变化写起", "让天气变化推动场面", "用远近两层景写",
    "让等待的人最后才出现", "只写眼前一个短场面", "给人物一个具体的动作", "写到最后从热闹转到安静",
    "用一个不起眼的小物件串起来", "从脚步声或水声写起", "露一点喜意", "写出熟悉地方的一点陌生感",
    "收尾留一点人在场的声音", "让光线的变化贯穿始终", "把一件小事写出微微的紧张", "首尾呼应一个物件",
    "让人物在最后做个决定", "写出人去后景物仍在", "以另一人的反应写出心情", "开头写得安静，结尾有人声",
    "写出繁忙中一个安静的片刻", "让气味和声音各出现一次", "结尾落在远处的灯或窗", "表现一点想留却必须走的心情",
)
SYNTAX = (
    "写一篇{name}，题材是{scene}。{angle}。", "想看一篇写{scene}的{name}。{angle}。",
    "用{name}写{scene}，{angle}。", "{scene}，这个场面用{name}来写。{angle}。",
    "我想把{scene}写成{name}，{angle}。", "按{name}写一篇，以{scene}为背景。{angle}。",
    "{scene}能写一篇{name}吗？{angle}。", "以{name}成篇，写{scene}。{angle}。",
)
WRITING = (
    "你为一批独立题目写古典诗、词和北曲新作。逐项满足instruction的具体内容和创作要求，"
    "依template逐字填写。中可以平仄，括号里的调任选一个，阴阳是阴平阳平。"
    "顿号表示句中停顿，头尾不加题目、序、解说，每句用中文逗号、句号或分号分开。"
    "同一个韵号用指定韵部；下列各句备选韵脚已经按古韵和该字位声调预筛，可从中挑好写的字，"
    "叠句才重复前句；其他押韵句尽量换字。律诗按格律说明让中间两联词性和句法对应。"
    "plan写一句20到45字的内容规划，具体写这篇的情景和转折，单独的韵脚信息会自动加入。"
    "lines的每个字段只写对应的一句，需顿读时按模板写顿号。叠句字段由系统原样复制，不必另写。"
    "按字段约束写完整作品。有上次草稿及定位错误时修正或重写，"
    "确保整篇仍自然连贯。不要用现成作品或常见名句。每项保留自己的id。"
)
GRAMMAR_VERSION = 2


def response_format(score, feet, letters, *, compact=False):
    meter = score.meter
    constraints = {}
    for i, row in enumerate(meter.pattern):
        if i in meter.repeated:
            continue
        patterns = [letters[slot] for slot in row]
        if ending := feet.get(i + 1):
            patterns[-1] = "[" + ending + "]"
        for line, offset in reversed(score.pauses):
            if line == i:
                patterns.insert(offset, "、")
        if compact:
            runs = [(slot, sum(1 for _ in group)) for slot, group in groupby(patterns)]
            patterns = [slot if count == 1 else f"{slot}{{{count}}}" for slot, count in runs]
        constraints[f"句{i + 1}"] = {"type": "string", "pattern": "^" + "".join(patterns) + "$"}
    return {"type": "json_schema", "name": "psi_creations", "strict": True, "schema": object_schema({
        "items": {"type": "array", "items": object_schema({
            "id": {"type": "integer"}, "plan": {"type": "string"}, "lines": object_schema(constraints),
        })},
    })}


def constrained_alphabets(scores, token, tones, counts, limit):
    words = sorted((c for c in token.get_vocab() if len(c) == 1 and HAN.fullmatch(c)),
                   key=lambda c: (-counts[c], c))
    alphabets = {}
    for score in scores:
        genre = score.meter.genre
        for slot in {slot for row in score.meter.pattern for slot in row}:
            if (genre, slot) in alphabets:
                continue
            if slot == "中":
                alphabets[genre, slot] = "[一-鿿]"
            else:
                usable = [c for c in words if allowed(slot, tones[genre].get(c, ()))]
                alphabets[genre, slot] = "[" + "".join(usable[:limit]) + "]"
    return {g: {slot: chars for (genre, slot), chars in alphabets.items() if genre == g} for g in tones}


def body_from_lines(score, lines):
    clauses = []
    for i in range(len(score.meter.pattern)):
        if i in score.meter.repeated:
            clauses.append(clauses[-1])
        else:
            clauses.append(lines[f"句{i + 1}"])
    return "，".join(clauses) + "。"


def inputs(config):
    from opencc import OpenCC

    def file(root, name):
        return project_path(config[root]) / name

    convert = OpenCC("t2s").convert
    clean = lru_cache(maxsize=65536)(lambda s: clean_text(s, convert))
    token, signature = load_fast_tokenizer(project_path(config["tokenizer"]))
    seed_path = file("meter_seed", "manifest.json")
    seed = read_json(seed_path)
    bank_path = verified_file(file("meter_seed", "meters.json"), seed["meters_sha256"])
    verse_path = file("verse_data", "manifest.json")
    verse = read_json(verse_path)
    mix_path = file("mixed_data", "manifest.json")
    mix_hash = sha256(mix_path)
    if signature != seed["tokenizer_signature"] or signature != verse["tokenizer_signature"]:
        raise ValueError("The PSI corpus must use the frozen project tokenizer")
    if mix_hash != seed["pretrain_data_signature"] or sha256(verse_path) != seed["verse_manifest_sha256"]:
        raise ValueError("The meter seed is from a different pretraining corpus")
    poem_tones, poem_rhymes, _, _ = load_references(project_path(config["reference"]), clean)
    tones, readings = historical_readings(project_path(config["references"]), clean, poem_tones, poem_rhymes)
    ci_path = file("reference", "data/Ci_Tunes.json")
    hashes = {str(p): sha256(p) for p in (bank_path, ci_path, file("reference", "data/Pingshui_Rhyme.json"),
              file("references", "cilin"), file("references", "zhongyuan"), verse_path, seed_path, mix_path)}
    source = {"path": str(ci_path), "sha256": hashes[str(ci_path)], "basis": "御定词谱数字谱式"}
    catalog = read_json(ci_path)
    qu_dir = project_path(config["references"])
    acquisition = read_json(qu_dir / "acquisition.json")
    scores = poem_scores() + [ci_score(name, catalog[name]["formats"][n - 1], n, source, clean) for name, n in config["ci_tunes"].items()]
    for item in read_json(bank_path):
        if item["genre"] == "qu":
            m = Meter(**item)
            if m.source.get("basis") != "元人小令格律":
                mode = config["qu_modes"][m.name]
                alternatives = [form for form in qu_profiles(qu_dir, m.name, acquisition["candidates"].get(m.name, ()), clean)
                                if form.source["basis"] == "元人小令格律" and form.variant.startswith(mode)]
                if alternatives:
                    m = alternatives[0]
            if m.name == "后庭花" and m.source.get("section"):
                m = replace(m, source={**m.source, "section": "御定曲谱卷二〈北仙吕宫中吕宫南吕宫〉"})
            scores.append(Score(m, (tuple(m.rhyme),), mode=config["qu_modes"][m.name]))
    counts = Counter(g for g, _ in {(s.meter.genre, s.meter.name) for s in scores})
    if counts != {"shi": 4, "ci": 30, "qu": 30} or any(config[q] % n for n in counts.values()
                                                          for q in ("train_per_genre", "holdout_per_genre")):
        raise ValueError(f"Invalid form coverage or quotas: {counts}")
    freq = Counter()
    known = set()
    for split in SPLITS:
        for source_config, manifest, field in (("meter_seed", seed, "answer"), ("verse_data", verse, "body")):
            path = verified_file(file(source_config, split + ".jsonl"), manifest["splits"][split]["sha256"])
            for row in rows(path):
                if field == "answer" and row.get("task") == "lookup":
                    continue
                key = body_key(row[field])
                known.add(key)
                if source_config == "meter_seed" and split == "train":
                    freq.update(key)
    meta = {"config": config, "tokenizer_signature": signature, "source_hashes": hashes,
            "verse_manifest_sha256": hashes[str(verse_path)], "pretrain_data_signature": mix_hash}
    return scores, tones, readings, token, freq, known, clean, meta


def ending_options(score, readings, token_vocab, frequency):
    slots = {score.meter.pattern[i][-1] for g in score.rhymes for i in g}
    by_rhyme = defaultdict(lambda: defaultdict(list))
    for char, by_group in readings.items():
        if char not in token_vocab:
            continue
        for group, tones in by_group.items():
            for slot in slots:
                if allowed_rhyme(slot, tones):
                    by_rhyme[group][slot].append(char)
    result = []
    for group in score.rhymes:
        required = {score.meter.pattern[i][-1] for i in group}
        choices = {name: {slot: "".join(sorted(available[slot], key=lambda c: (-frequency[c], c))[:28])
                          for slot in sorted(required)} for name, available in by_rhyme.items()
                   if all(len(available[slot]) >= 5 for slot in required)}
        if not choices:
            raise ValueError(f"No compatible rhyme group for {score.meter.name}, positions {group}")
        result.append(dict(sorted(choices.items())))
    return result


def schedule(config, scores, readings, token, frequency):
    rng = random.Random(config["seed"])
    labels = defaultdict(list)
    endings = {}
    for i, score in enumerate(scores):
        labels[score.meter.genre, score.meter.name].append(i)
        endings[i] = ending_options(score, readings[score.meter.genre], token.get_vocab(), frequency)
    counts = Counter(g for g, _ in labels)
    pilot, rest = [], []
    for (genre, label), indexes in labels.items():
        # No shared scene/angle pairs between train, validation and test for a given form.
        prompts = [(scene, angle) for scene in SCENES for angle in ANGLES]
        rng.shuffle(prompts)
        train = config["train_per_genre"] // counts[genre]
        held = config["holdout_per_genre"] // counts[genre]
        if train + held * 2 > len(prompts):
            raise ValueError(f"Not enough unique thematic briefs for {label}")
        phase = ["train"] * train + ["val"] * held + ["test"] * held
        for i, (split, (scene, angle)) in enumerate(zip(phase, prompts)):
            index = indexes[i % len(indexes)]
            score, options = scores[index], endings[index]
            assigned, foot_options = [], {}
            for group_index, groups in enumerate(options):
                names = [name for name in groups if not assigned or name != assigned[-1]]
                if not names:
                    raise ValueError(f"Adjacent rhyme groups cannot switch for {label}")
                name = names[(i // len(indexes) + group_index) % len(names)]
                assigned.append(name)
                for j in score.rhymes[group_index]:
                    foot_options[j + 1] = groups[name][score.meter.pattern[j][-1]]
            name = (label if genre == "shi" else f"词牌《{label}》" if genre == "ci"
                    else f"{score.mode}曲牌《{label}》")
            instruction = rng.choice(SYNTAX).format(name=name, scene=scene, angle=angle)
            if genre == "shi":
                instruction = instruction.replace("一篇", "一首")
            explicit = (i + len(pilot)) % 7 == 0
            if explicit:
                instruction += (f"押{assigned[0]}。" if len(assigned) == 1 else "韵部依次用" + "、".join(assigned) + "。")
            template = score.render(assigned if explicit else ())
            target = pilot if split == "train" and i < max(len(indexes), config["pilot_per_label"]) else rest
            target.append({"score": index, "split": split, "instruction": instruction, "template": template,
                           "assigned": assigned, "foot_options": foot_options})
    rng.shuffle(pilot)
    rng.shuffle(rest)
    for i, job in enumerate(pilot + rest):
        job["id"] = i
    return pilot, rest


def check_candidate(job, answer, score, tones, readings, token, context, clean, known, recent):
    genre = score.meter.genre
    normalize = str.maketrans({"“": "", "”": "", "‘": "", "’": ""})
    body = clean(answer["body"].translate(normalize))
    plan = clean(answer["plan"].translate(normalize))
    if failures := score.check(body, tones[genre], readings[genre], job["assigned"]):
        return None, failures
    key = body_key(body)
    if key in known or any(Levenshtein.distance(key, other, score_cutoff=limit) <= limit
                           for other in recent[genre, score.meter.name] if abs(len(key) - len(other)) <= (limit := max(3, len(key) // 5))):
        return None, {"重复": "用不同文句和意象重新创作整篇"}
    if not 10 <= len(body_key(plan)) <= 65:
        return None, {"构思长度": "写一句20到45字的具体内容安排"}
    parts = parts_of(body)
    # Standardize stanza separators, preserving the actual words and score-defined pauses.
    if score.stanza:
        clauses = [c for c in re.split(r"[，。！？；,.!?;]+", re.sub(r"\s+", "", body)) if c]
        body = "，".join(clauses[:score.stanza]) + "。\n" + "，".join(clauses[score.stanza:]) + "。"
    rhyme_desc = ["、".join(parts[i][-1] for i in group) for group in score.rhymes]
    if len(rhyme_desc) > 1:
        tails = "。".join(f"韵{NUMBERS[i]}用{desc}" for i, desc in enumerate(rhyme_desc)) + "。"
    else:
        tails = f"韵脚用{rhyme_desc[0]}。"
    ident = hashlib.sha256(key.encode()).hexdigest()
    record = {"task": "compose", "instruction": job["instruction"], "meter_template": job["template"],
              "thought": {"genre": genre, LABEL_KEYS[genre]: score.meter.name, "mode": score.mode,
                          "selected_rhymes": job["assigned"], "plan": plan.rstrip("。！？.!? ") + "。" + tails},
              "answer": body, "source": {"work_id": ident, "group_id": ident, "job_id": job["id"],
                                          "label_basis": "Luna original verified against frozen score",
                                          "meter_variant": score.meter.variant}}
    if not (size := eligible_record(record, token, context)):
        return None, {"词表或上下文": "用常见字，缩短构思并保证正文完整"}
    return (record, size, key), {}


def replacement_instruction(job, score, attempt):
    m = score.meter
    r = random.Random(f"{job['id']}-{attempt}")
    name = m.name if m.genre == "shi" else (f"词牌《{m.name}》" if m.genre == "ci" else f"{score.mode}曲牌《{m.name}》")
    topic = r.choice(SCENES)
    if attempt % 5 == 0:
        return r.choice(SYNTAX).format(name=name, scene=topic, angle=r.choice(ANGLES))
    action = r.choice(("写出眼前的景和一个动作", "写出当时的一点心情", "收在一个可见的细节上", "写得自然些"))
    return f"写一篇{name}，写{topic}。{action}。"


def generate(jobs, label, config, client, scores, tones, readings, token, clean, known, recent, work, alphabets,
             instructions, rounds):
    accepted, reject, examples = [], Counter(), {}
    pending = [(job, None, {}) for job in jobs]
    for attempt in range(rounds):
        if not pending:
            break
        requests = []
        for job, previous, problem in pending:
            score = scores[job["score"]]
            if attempt >= 3 and attempt % 2 == 1:
                for alternate in range(attempt, attempt + 100):
                    instruction = replacement_instruction(job, score, alternate)
                    if instruction not in instructions:
                        instructions.add(instruction)
                        job = {**job, "instruction": instruction}
                        if ("押" in job["template"] or "韵部依次用" in job["template"]):
                            job["template"] = score.render()
                        previous = None
                        break
            task = {"id": job["id"], "instruction": job["instruction"], "template": score.render(job["assigned"]),
                    "rhyming_characters_by_line": job["foot_options"],
                    "budget": 150 + 2 * sum(score.meter.lengths)}
            if previous:
                task.update(previous_draft=previous, validation_errors=problem)
            requests.append((task, job))
        returned = {}
        sets = defaultdict(list)
        for task, job in requests:
            sets[job["score"], tuple(job["assigned"])].append((task, job))
        batches = []
        for (index, _), grouped in sets.items():
            score = scores[index]
            selection = int(bool(attempt)) if attempt < 6 else 2 + (attempt - 6) % (len(alphabets) - 2)
            schema = response_format(score, grouped[0][1]["foot_options"],
                                     alphabets[selection][score.meter.genre], compact=attempt >= 6)
            for start in range(0, len(grouped), config["request_items"]):
                batches.append((grouped[start:start + config["request_items"]], schema))
        with ThreadPoolExecutor(max_workers=config["workers"]) as pool:
            futures = {}
            for batch, schema in batches:
                tasks = [task for task, _ in batch]
                signature = hashlib.sha256(canonical_bytes([tasks, schema])).hexdigest()[:16]
                tag = f"{label}-{attempt:02d}-{signature}"
                future = pool.submit(client.responses, tag, tasks, schema, prompt=WRITING)
                futures[future] = batch
            for done, future in enumerate(as_completed(futures), 1):
                batch, receipt = futures[future], future.result()
                by_id = {r.get("id"): r for r in receipt["items"] if isinstance(r, dict)
                         and isinstance(r.get("lines"), dict) and isinstance(r.get("plan"), str)}
                for _, job in batch:
                    raw = by_id.get(job["id"])
                    answer = None
                    if raw is not None:
                        try:
                            answer = {"plan": raw["plan"], "body": body_from_lines(scores[job["score"]], raw["lines"])}
                        except (KeyError, TypeError):
                            pass
                    returned[job["id"]] = (answer, teacher_metadata(receipt))
                if done % 40 == 0 or done == len(futures):
                    print(f"{label} pass {attempt + 1}: {done:,}/{len(futures):,} requests", flush=True)
        pending = []
        for _, job in requests:
            answer, teacher = returned[job["id"]]
            score = scores[job["score"]]
            if answer is None:
                result, failures = None, {"缺少结果": True}
            else:
                result, failures = check_candidate(job, answer, score, tones, readings, token,
                                                   config["context_length"], clean, known, recent)
            if result:
                record, sizes, key = result
                record["teacher"] = teacher
                known.add(key)
                recent[score.meter.genre, score.meter.name].append(key)
                accepted.append((job["split"], record, sizes))
            else:
                reject.update(failures.keys())
                if len(examples) < 80 or job["id"] in examples:
                    examples[job["id"]] = failures
                pending.append((job, answer, failures))
        print(f"{label} pass {attempt + 1}: {len(accepted):,}/{len(jobs):,} accepted, {len(pending):,} remaining", flush=True)
        write_json(work / f"{label}-progress.json", {"accepted": len(accepted), "planned": len(jobs),
                              "pass": attempt + 1, "exclusions": reject, "examples": examples})
        if label == "pilot":
            write_split(work / "pilot-reviewed.jsonl", [(record, sizes) for _, record, sizes in accepted])
    if pending:
        with (work / f"{label}-pending.jsonl").open("w", encoding="utf-8") as stream:
            for job, draft, error in pending:
                stream.write(canonical_bytes({"job": job, "draft": draft, "error": error}).decode() + "\n")
    return accepted, reject, [job for job, _, _ in pending]


def run(config, pilot_only=False, reusable_receipts=None):
    out, work = project_path(config["output"]), project_path(config["work"])
    if not pilot_only and out.exists():
        raise FileExistsError(out)
    work.mkdir(parents=True, exist_ok=True)
    scores, tones, readings, token, freq, known, clean, meta = inputs(config)
    pilot, rest = schedule(config, scores, readings, token, freq)
    catalog = [asdict(score) for score in scores]
    for entry in catalog:
        entry["meter"].pop("example", None)
    freeze = {**meta, "teacher": MODEL, "writing": WRITING, "catalog": catalog, "grammar_version": GRAMMAR_VERSION, "validation": "meter_originality_and_encoding",
              "job_signature": hashlib.sha256(canonical_bytes(pilot + rest)).hexdigest(),
              "character_limits": [260, 480, 165, 105]}
    key_tag = hashlib.sha256(canonical_bytes(freeze)).hexdigest()[:16]
    work = work / key_tag
    work.mkdir(exist_ok=True)
    write_json(work / "generation.json", freeze)
    credential = Path.home() / ".config/tinypoet/openai-key"
    key = credential.read_text(encoding="utf-8").strip()
    if credential.stat().st_mode & 0o077 or not key.startswith("sk-proj-"):
        raise ValueError("The saved project credential must be a private OpenAI project key")
    client = Luna(key, work / "receipts")
    if reusable_receipts:
        # Request tags contain the exact task and strict output schema fingerprint.
        for path in reusable_receipts.glob("*.json"):
            if re.fullmatch(r"(?:pilot|full|pilot-topup)-\d{2}-[0-9a-f]{16}\.json", path.name):
                target = client.directory / path.name
                if not target.exists():
                    target.hardlink_to(path)
    recent = defaultdict(list)
    alphabets = tuple(constrained_alphabets(scores, token, tones, freq, limit) for limit in freeze["character_limits"])
    print(f"Generation {key_tag}: {len(scores)} profiles across 64 labels, pilot {len(pilot)}", flush=True)
    instructions = {job["instruction"] for job in pilot + rest}
    if len(instructions) != len(pilot) + len(rest):
        raise ValueError("Duplicate initial instructions in the composition queue")
    accepted, exclusions, deferred = generate(pilot, "pilot", config, client, scores, tones, readings, token,
                                               clean, known, recent, work, alphabets, instructions, config["pilot_rounds"])
    write_split(work / "pilot.jsonl", [(record, sizes) for _, record, sizes in accepted])
    if pilot_only:
        return
    additional, extra_exclusions, missing = generate(rest, "full", config, client, scores, tones, readings, token,
                                                    clean, known, recent, work, alphabets, instructions, config["rounds"])
    if deferred:
        deferred_data, deferred_exclusions, missing_deferred = generate(
            deferred, "pilot-topup", config, client, scores, tones, readings, token,
            clean, known, recent, work, alphabets, instructions, config["rounds"],
        )
        additional.extend(deferred_data)
        extra_exclusions.update(deferred_exclusions)
        missing.extend(missing_deferred)
    exclusions.update(extra_exclusions)
    if missing:
        raise RuntimeError(f"{len(missing)} tracks still have no approved work, audit saved at {work}")
    if len({r["instruction"] for _, r, _ in accepted + additional}) != len(accepted) + len(additional):
        raise ValueError("A creative prompt reappears across the frozen corpus")
    with new_directory(out) as temporary:
        write_json(temporary / "scores.json", catalog)
        data = {}
        for split in SPLITS:
            chosen = [(record, sizes) for split_name, record, sizes in accepted + additional if split_name == split]
            random.Random(config["seed"]).shuffle(chosen)
            data[split] = write_split(temporary / (split + ".jsonl"), chosen)
        manifest = {**meta, "schema": SCHEMA, "sft_stage": 1, "kind": "corpus", "curriculum": "psi_composition",
                    "validation": "meter_originality_and_encoding", "splits": data, "scores_sha256": sha256(temporary / "scores.json"), "rejected_candidates": exclusions,
                    "generation": str(work / "generation.json"), "api_usage": usage_report(client.directory)}
        write_json(temporary / "manifest.json", manifest)
    print(f"PSI data ready at {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--reuse-receipts", type=Path)
    args = parser.parse_args()
    configure_device("cpu")
    try:
        config = load("sft_psi_data", args.config or project_path("configs/sft/data.yaml"))
        work = project_path(config["work"])
        work.mkdir(parents=True, exist_ok=True)
        with (work / ".generation.lock").open("a", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(config, args.pilot_only, args.reuse_receipts)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
