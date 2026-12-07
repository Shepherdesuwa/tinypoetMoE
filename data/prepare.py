import glob
import hashlib
import html
import json
import random
import re
import sys
import unicodedata
import zlib
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

from configs.loader import ROOT, project_path
from core.files import canonical_bytes, new_directory, sha256, write_json
from model.tokenizer import GENRES, encode, has_reserved_token, load_fast_tokenizer, load_tokenizer


SPLITS = ("train", "val", "test")
SCHEMA = "tiny-poet-corpus-v1.2"
PUNCTUATION = str.maketrans(",.!?;:﹐﹑﹒﹔", "，。！？；：，、。；")
HTML_NOISE = re.compile(r"<!--.*?-->|<[^<>]+>", flags=re.DOTALL)
NOTES = re.compile(r"【[^】]*】|〔[^〕]*〕|\[(?:注|按|校)[^\]]*\]|[（(](?:注|按|校)[：:][^）)]*[）)]")
NON_ALPHANUM = re.compile(r"[\W_]+")
DOUBLE_SENTENCE_END = re.compile(r"([，。！？；])[，。！？；]+")


def normalize_sentence_ends(body):
    return DOUBLE_SENTENCE_END.sub(r"\1", body)


def clean_text(text, convert):
    if not isinstance(text, str):
        raise ValueError("invalid_text")
    text = html.unescape(text)
    text = HTML_NOISE.sub("", text)
    text = NOTES.sub("", text)
    text = unicodedata.normalize("NFKC", text).translate(PUNCTUATION)
    text = "".join(char for char in text if char.isspace() or unicodedata.category(char) not in {"Cc", "Cf"})
    return convert(re.sub(r"\s+", " ", text).strip())


def body_key(body):
    return NON_ALPHANUM.sub("", body.casefold())


def source_rows(path, source_format):
    if source_format == "chinese_poetry":
        with path.open(encoding="utf-8-sig") as stream:
            rows = json.load(stream)
        if not isinstance(rows, list):
            raise ValueError(f"Expected a JSON array: {path}")
        for line, row in enumerate(rows, 1):
            yield line, row, None
    elif source_format in {"jsonl", "shiyun"}:
        with path.open(encoding="utf-8-sig") as stream:
            for line, raw in enumerate(stream, 1):
                try:
                    yield line, json.loads(raw), None
                except json.JSONDecodeError:
                    yield line, None, "invalid_json"
    else:
        raise ValueError(f"Unsupported source format: {source_format}")


def normalize_work(row, source, location, tokenizer, convert):
    if not isinstance(row, dict):
        raise ValueError("invalid_record")
    if source["format"] == "shiyun":
        if row.get("canonical") is False:
            raise ValueError("upstream_noncanonical")
        provenance = row.get("provenance")
        if not isinstance(provenance, dict) or provenance.get("license") not in {"PD", "CC0", "CC0-1.0"}:
            raise ValueError("outside_public_domain_layer")
    if source.get("dynasty") and row.get("dynasty") != source["dynasty"]:
        raise ValueError("outside_declared_dynasty")
    genre = row.get("genre") or source.get("genre")
    if genre not in GENRES or (source.get("genre") and genre != source["genre"]):
        raise ValueError("invalid_genre")
    if source["format"] == "chinese_poetry":
        paragraphs = row.get("paragraphs")
        if not isinstance(paragraphs, list) or any(not isinstance(item, str) for item in paragraphs):
            raise ValueError("invalid_paragraphs")
        originals = paragraphs
        parts = [item.strip() for item in paragraphs if item.strip()]
        body = "".join(
            part + ("。" if i < len(parts) - 1 and part[-1] not in "，。！？；：、,.!?;:" else "")
            for i, part in enumerate(parts)
        )
    else:
        originals = body = row.get("body")
    values = {
        "title": row.get("title"),
        "tune": row.get("tune") or row.get("rhythmic"),
        "form": row.get("form"),
        "body": body,
    }
    clean = {}
    for field, value in values.items():
        if value is None and field != "body":
            clean[field] = None
            continue
        if not isinstance(value, str):
            raise ValueError(f"invalid_{field}")
        if "\ufffd" in value or has_reserved_token(html.unescape(value), tokenizer):
            raise ValueError(f"invalid_{field}_characters")
        clean[field] = clean_text(value, convert) or None
        if clean[field] and has_reserved_token(clean[field], tokenizer):
            raise ValueError(f"invalid_{field}_characters")
    if not clean["body"] or not body_key(clean["body"]):
        raise ValueError("empty_body")
    clean["body"] = normalize_sentence_ends(clean["body"])
    ids = encode(tokenizer, clean["body"])
    if not ids:
        raise ValueError("empty_tokenized_body")
    result = {
        "genre": genre, **clean,
        "source": location["path"],
        "source_row": location["row"],
        "source_id": location["source_id"],
        "original_body": originals,
        "work_id": hashlib.sha256(canonical_bytes({"location": location, "record": row})).hexdigest(),
        "body_tokens": len(ids),
        "body_unk": ids.count(tokenizer.unk_token_id),
    }
    if source["format"] == "shiyun":
        result["upstream_provenance"] = provenance
    return result


def fingerprints(key):
    hashes = [zlib.crc32(key[i:i + 5].encode()) for i in range(len(key) - 4)]
    if not hashes:
        return set()
    window = min(8, len(hashes))
    return {min(hashes[i:i + window]) for i in range(len(hashes) - window + 1)}


def group_variants(keys, threshold):
    from rapidfuzz.distance import Levenshtein

    parents = list(range(len(keys)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    postings = defaultdict(list)
    for index, key in enumerate(keys):
        anchors = fingerprints(key)
        candidates = {earlier for anchor in anchors for earlier in postings[anchor]}
        for earlier in candidates:
            if root(index) == root(earlier):
                continue
            old = keys[earlier]
            if min(len(key), len(old)) < threshold * max(len(key), len(old)):
                continue
            if Levenshtein.normalized_similarity(key, old, score_cutoff=threshold) >= threshold:
                left, right = sorted((root(index), root(earlier)))
                parents[right] = left
        for anchor in anchors:
            postings[anchor].append(index)
    return [root(index) for index in range(len(keys))]


def work_priority(record):
    return (
        record["body_unk"] / record["body_tokens"],
        -sum(bool(record[field]) for field in ("title", "tune", "form")),
        record["work_id"],
    )


def split_groups(groups, ratios, seed):
    strata = {genre: [] for genre in GENRES}
    for group_id, works in sorted(groups.items()):
        counts = Counter(work["genre"] for work in works)
        genre = max(GENRES, key=counts.__getitem__)
        strata[genre].append(group_id)
    rng = random.Random(seed)
    output = {split: [] for split in SPLITS}
    for group_ids in strata.values():
        rng.shuffle(group_ids)
        count = len(group_ids)
        expected = {split: count * ratios[split] for split in SPLITS}
        sizes = {split: int(expected[split]) for split in SPLITS}
        residues = sorted(SPLITS, key=lambda s: expected[s] - sizes[s], reverse=True)
        for split in residues[: count - sum(sizes.values())]:
            sizes[split] += 1
        if count >= 3:
            for split in SPLITS:
                if not sizes[split] and ratios[split] > 0:
                    donor = max(SPLITS, key=sizes.__getitem__)
                    sizes[donor] -= 1
                    sizes[split] += 1
        start = 0
        for split in SPLITS:
            end = start + sizes[split]
            for group_id in group_ids[start:end]:
                output[split].extend(groups[group_id])
            start = end
    return output


def display_path(path):
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def locate_sources(sources):
    inventory = []
    for source in sources:
        for field in ("origin", "version", "license", "license_basis", "format"):
            if not source.get(field):
                raise ValueError(f"Source is missing {field}: {source.get('paths')}")
        paths = set()
        for pattern in source["paths"]:
            matched = {Path(name).resolve() for name in glob.glob(str(project_path(pattern)), recursive=True)
                       if Path(name).is_file()}
            if not matched:
                raise FileNotFoundError(f"No source files match {pattern}")
            paths.update(matched)
        for path in sorted(paths):
            item = {key: value for key, value in source.items() if key not in {"paths", "sha256"}}
            item.update(path=display_path(path), sha256=sha256(path))
            if source.get("sha256") and source["sha256"] != item["sha256"]:
                raise ValueError(f"Source SHA-256 mismatch: {path}")
            item["source_id"] = hashlib.sha256(canonical_bytes(item)).hexdigest()
            inventory.append(item)
    if not inventory or len({item["path"] for item in inventory}) != len(inventory):
        raise ValueError("At least one source file is required, and each file must be listed once")
    return inventory


def write_split(path, records):
    counts = {
        genre: {"works": 0, "body_tokens": 0, "body_unk": 0, "tunes": Counter()}
        for genre in GENRES
    }
    with path.open("w", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            summary = counts[row["genre"]]
            summary["works"] += 1
            summary["body_tokens"] += row["body_tokens"]
            summary["body_unk"] += row["body_unk"]
            if row["tune"]:
                summary["tunes"][row["tune"]] += 1
    for summary in counts.values():
        summary["unk_ratio"] = summary["body_unk"] / max(1, summary["body_tokens"])
        summary["tunes"] = dict(summary["tunes"].most_common())
    return {"sha256": sha256(path), "works": sum(item["works"] for item in counts.values()), "genres": counts}


def prepare(config):
    loader = load_fast_tokenizer if config.get("fast_tokenizer") else load_tokenizer
    tokenizer, signature = loader(project_path(config["tokenizer"]))
    ratios = config["split_ratios"]
    similarity = config["near_similarity"]
    if (set(ratios) != set(SPLITS) or any(not 0 < value < 1 for value in ratios.values())
            or abs(sum(ratios.values()) - 1) > 1e-9 or not 0 < similarity <= 1):
        raise ValueError("Invalid split_ratios or near_similarity")
    if config["kind"] not in {"corpus", "synthetic_smoke"} or not 0 <= config["max_unk_ratio"] <= 1:
        raise ValueError("Invalid corpus kind or max_unk_ratio")
    normalization = config["normalize"]
    if normalization == "t2s":
        from opencc import OpenCC

        convert = OpenCC("t2s").convert
    elif normalization == "none":
        convert = str
    else:
        raise ValueError("normalize must be t2s or none")
    inventory = locate_sources(config["sources"])
    unique = {}
    exclusions = []
    for source in inventory:
        for line, row, reason in source_rows(project_path(source["path"]), source["format"]):
            location = {"path": source["path"], "row": line, "source_id": source["source_id"]}
            try:
                if reason:
                    raise ValueError(reason)
                work = normalize_work(row, source, location, tokenizer, convert)
            except ValueError as error:
                exclusions.append({**location, "reason": str(error)})
                continue
            key = body_key(work["body"])
            previous = unique.get(key)
            if previous is not None:
                keep, exclude = sorted((previous, work), key=work_priority)
                exclusions.append({
                    "path": exclude["source"], "row": exclude["source_row"], "source_id": exclude["source_id"],
                    "reason": "duplicate_body", "work_id": exclude["work_id"],
                    "retained_body_sha256": hashlib.sha256(key.encode()).hexdigest(),
                })
                work = keep
            unique[key] = work
        if config.get("progress") and len(inventory) < 500:
            print(f"Verse source {source['path']} - {len(unique):,} unique works so far", file=sys.stderr, flush=True)
    if not unique:
        raise ValueError("No usable works were found in source files")
    keys = sorted(unique)
    if config.get("progress"):
        print(f"Grouping {len(keys):,} normalized verse works", file=sys.stderr, flush=True)
    rooted = group_variants(keys, similarity)
    groups = defaultdict(list)
    for key, root in zip(keys, rooted):
        group_id = hashlib.sha256(keys[root].encode()).hexdigest()
        groups[group_id].append({**unique[key], "group_id": group_id})
    splits = split_groups(groups, ratios, config["seed"])
    with new_directory(project_path(config["output"])) as output:
        summary = {
            split: write_split(output / f"{split}.jsonl", records)
            for split, records in splits.items()
        }
        with (output / "exclusions.jsonl").open("w", encoding="utf-8") as stream:
            for row in exclusions:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        report = {
            "schema": SCHEMA,
            "kind": config["kind"],
            "tokenizer_signature": signature,
            "config": config,
            "dependencies": {name: version(name) for name in ("transformers", "opencc-python-reimplemented", "rapidfuzz")},
            "unicode_version": unicodedata.unidata_version,
            "sources": inventory,
            "groups": len(groups),
            "splits": summary,
            "exclusions": dict(Counter(row["reason"] for row in exclusions)),
            "exclusions_sha256": sha256(output / "exclusions.jsonl"),
        }
        write_json(output / "manifest.json", report)
    return report
