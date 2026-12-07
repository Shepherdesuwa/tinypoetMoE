"""Normalize, group and pack the mixed classical prose and verse corpus."""
import csv
import hashlib
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import numpy as np

from configs.loader import load, project_path
from core.files import new_directory, sha256, write_json
from data.prepare import SPLITS, body_key, clean_text, prepare
from model.tokenizer import GENRES, encode, has_reserved_token, load_fast_tokenizer, metadata_prompt


DOMAINS = ("prose", *GENRES)
SCHEMA = "tiny-poet-mixed-pretrain-v1"
PAGE_MARK = re.compile(r"[【〖](?:KR|CK-)[^】〗\n]*[】〗]")
HEADING = re.compile(r"(?m)^\s*(?:\*+\s+|#\+).*$")
SENTENCE_END = re.compile(r"[。！？；]")
VERSE_ANCHOR = 64


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def json_lines(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def packed_dtype(context):
    return np.dtype([
        ("ids", "<u2", context), ("starts", "<u2", context),
        ("length", "<u2"), ("targets", "<u2"),
    ])


class PackWriter:
    def __init__(self, stream, context, pad_id):
        self.stream = stream
        self.context = context
        self.pad_id = pad_id
        self.dtype = packed_dtype(context)
        self.row = np.zeros(1, self.dtype)
        self.rows = 0
        self.input_tokens = 0
        self.target_tokens = 0
        self.works = 0
        self.body_tokens = 0
        self.unknown = 0
        self.length = 0
        self.targets = 0

    def add(self, sequence, body_tokens, unknown):
        if not 2 <= len(sequence) <= self.context:
            raise ValueError("Invalid packed record length")
        if self.length + len(sequence) > self.context:
            self.flush()
        end = self.length + len(sequence)
        self.row["ids"][0, self.length:end] = sequence
        self.row["starts"][0, self.length] = len(sequence) - body_tokens - 1
        self.length = end
        self.targets += len(sequence) - 1
        self.works += 1
        self.body_tokens += body_tokens
        self.unknown += unknown

    def flush(self):
        if self.length == 0:
            return
        self.row["ids"][0, self.length:] = self.pad_id
        self.row["length"][0] = self.length
        self.row["targets"][0] = self.targets
        self.stream.write(self.row.tobytes())
        self.rows += 1
        self.input_tokens += self.length
        self.target_tokens += self.targets
        self.length = self.targets = 0
        self.row["starts"].fill(0)

    def summary(self, path):
        self.flush()
        self.stream.flush()
        return {
            "file": path.name, "sha256": sha256(path), "packs": self.rows, "works": self.works,
            "input_tokens": self.input_tokens, "target_tokens": self.target_tokens,
            "body_tokens": self.body_tokens, "body_unk": self.unknown,
            "unk_ratio": self.unknown / max(1, self.body_tokens),
        }


def verified_source(directory):
    manifest_path = directory / "SOURCE.json"
    manifest = read_json(manifest_path)
    for name, row in manifest["files"].items():
        path = directory / name
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Source SHA-256 mismatch: {path}")
    return manifest, sha256(manifest_path)


def prepare_verse(config, raw_path, output, supplemental):
    verse_config = load("data", project_path(config["verse_sources"]))
    verse_config.update(
        output=str(output), tokenizer=config["tokenizer"], seed=config["seed"],
        split_ratios=config["split_ratios"], max_unk_ratio=config["max_unk_ratio"],
        fast_tokenizer=True, progress=True,
    )
    if supplemental is not None:
        verse_config["sources"].append({
            "paths": [str(raw_path / "shiyun-corpus" / "data/poems.*.jsonl")],
            "format": "shiyun", "origin": supplemental["origin"],
            "version": supplemental["revision"], "license": "Public-domain records",
            "license_basis": supplemental["license_basis"],
        })
    if (output / "manifest.json").is_file():
        manifest = read_json(output / "manifest.json")
        if manifest["config"] != verse_config:
            raise ValueError("Verse cache has a different configuration")
        for split, entry in manifest["splits"].items():
            if sha256(output / f"{split}.jsonl") != entry["sha256"]:
                raise ValueError(f"Verse split has changed: {split}")
    else:
        manifest = prepare(verse_config)
    return manifest


def verse_matchers(verse_path):
    import ahocorasick

    compiled = {}
    for split in SPLITS:
        graph = ahocorasick.Automaton()
        for row in json_lines(verse_path / f"{split}.jsonl"):
            key = body_key(row["body"])
            if len(key) >= 12:
                anchor = key[:VERSE_ANCHOR]
                graph.add_word(anchor, len(anchor))
        if len(graph):
            graph.make_automaton()
        compiled[split] = graph
    return compiled


def book_split(key, seed, ratios):
    value = int(digest(f"{seed}:{key}")[:16], 16) / 2**64
    cumulative = 0.0
    for split in SPLITS:
        cumulative += ratios[split]
        if value < cumulative:
            return split
    return SPLITS[-1]


def book_inventory(raw, sources, config):
    from opencc import OpenCC

    convert = OpenCC("t2s").convert
    anthology_titles = re.compile(config["prose_anthology_titles"])
    groups = defaultdict(list)
    excluded = Counter()
    for name, manifest in sources.items():
        with (raw / name / "catalog.csv").open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                relative = row.get("path")
                if not relative or relative not in manifest["files"]:
                    excluded["missing_catalog_text"] += 1
                    continue
                code = row["id"]
                title = row.get("title") or code
                if code[:4] in config["excluded_book_categories"]:
                    excluded["excluded_book_category"] += 1
                    continue
                cleaned_title = clean_text(title, convert)
                if code[:4] in config["mixed_anthology_categories"] and not anthology_titles.search(cleaned_title):
                    excluded["mixed_anthology_without_prose_title"] += 1
                    continue
                key = body_key(cleaned_title)
                if not key:
                    key = code
                split = book_split(key, config["seed"], config["split_ratios"])
                groups[split].append((raw / name / relative, {
                    "id": code, "title": title, "work_group": digest(key), "category": code[:4],
                    "repo_commit": row.get("commit"), "file_sha256": manifest["files"][relative]["sha256"],
                    "source": manifest["origin"], "source_revision": manifest["revision"], "path": relative,
                }))
    return groups, excluded


def book_blocks(text, limit):
    # Preserve long punctuation-free works while preferring a sentence boundary.
    cursor = 0
    while cursor < len(text):
        end = min(cursor + limit, len(text))
        if end < len(text):
            candidates = list(SENTENCE_END.finditer(text, cursor + limit // 2, end))
            if candidates:
                end = candidates[-1].end()
        yield text[cursor:end].strip()
        cursor = end


def contaminated_blocks(keys, matchers):
    drop = set()
    tail = ""
    for index, key in enumerate(keys):
        joined = tail + key
        for matcher in matchers:
            if not len(matcher):
                continue
            for end, length in matcher.iter(joined):
                if end < len(tail):
                    continue
                drop.add(index)
                if end + 1 - length < len(tail) and index:
                    drop.add(index - 1)
        tail = joined[-(VERSE_ANCHOR - 1):]
    return drop


@lru_cache(maxsize=1)
def prose_converter():
    from opencc import OpenCC

    return OpenCC("t2s").convert


def load_book_chunked(job):
    path, payload = job
    raw = path.read_text(encoding="utf-8-sig")
    text = clean_text(HEADING.sub("", PAGE_MARK.sub("", raw)), prose_converter())
    pieces = list(book_blocks(text, payload))
    keys = [body_key(piece) for piece in pieces]
    key_hash = hashlib.sha256()
    for key in keys:
        key_hash.update(key.encode())
    return key_hash.hexdigest(), pieces, keys


def normalized_books(books, payload, pool, workers):
    # Limit pending results while preserving the order used for cross-split deduplication.
    window = workers * 2
    for offset in range(0, len(books), window):
        batch = books[offset:offset + window]
        normalized = pool.map(load_book_chunked, ((path, payload) for path, _ in batch))
        for (_, metadata), result in zip(batch, normalized):
            yield metadata, result


def prepare_prose(books, writers, tokenizer, matchers, config, report_stream):
    import ahocorasick

    context = config["context_length"]
    prefix = encode(tokenizer, "[CLS]古文<BODY>")
    eot = tokenizer.convert_tokens_to_ids("<EOT>")
    unk = tokenizer.unk_token_id
    payload = context - len(prefix) - 1
    if payload < 8:
        raise ValueError("Mixed corpus context is too short")
    books_seen = set()
    blocks_seen = set()
    dropped = Counter()
    workers = config["prose_workers"]
    if type(workers) is not int or workers < 1:
        raise ValueError("prose_workers must be a positive integer")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split in ("val", "test", "train"):
            protected = [matcher for owner, matcher in matchers.items() if owner != split]
            own_matcher = ahocorasick.Automaton() if split != "train" else None
            normalized = normalized_books(books[split], payload, pool, workers)
            collect_prose_split(split, normalized, len(books[split]), writers[split, "prose"], tokenizer, prefix,
                                eot, unk, payload, protected, own_matcher, books_seen, blocks_seen, dropped,
                                report_stream)
            if own_matcher is not None and len(own_matcher):
                own_matcher.make_automaton()
                matchers[f"prose-{split}"] = own_matcher
    return dict(dropped)


def collect_prose_split(split, normalized, book_count, writer, tokenizer, prefix, eot, unk, payload,
                        protected, own_matcher, books_seen, blocks_seen, dropped, report_stream):
    for index, (metadata, (book_hash, pieces, keys)) in enumerate(normalized, 1):
        reason = None
        if not pieces:
            reason = "empty_book"
        elif book_hash in books_seen:
            reason = "duplicate_book"
        books_seen.add(book_hash)
        counts = Counter()
        if reason is None:
            bad = contaminated_blocks(keys, protected)
            accepted = []
            for i, (piece, key) in enumerate(zip(pieces, keys)):
                if i in bad:
                    counts["heldout_excerpt"] += 1
                elif not key:
                    counts["empty_block"] += 1
                elif has_reserved_token(piece, tokenizer):
                    counts["reserved_token_block"] += 1
                else:
                    key_hash = digest(key)
                    if key_hash in blocks_seen:
                        counts["duplicate_block"] += 1
                    else:
                        blocks_seen.add(key_hash)
                        accepted.append(piece)
                        if own_matcher is not None:
                            for start in range(0, len(key) - VERSE_ANCHOR + 1, 128):
                                own_matcher.add_word(key[start:start + VERSE_ANCHOR], VERSE_ANCHOR)
            for offset in range(0, len(accepted), 256):
                examples = tokenizer(accepted[offset:offset + 256], add_special_tokens=False, verbose=False)
                for ids in examples["input_ids"]:
                    for start in range(0, len(ids), payload):
                        fragment = ids[start:start + payload]
                        writer.add(prefix + fragment + [eot], len(fragment), fragment.count(unk))
                        counts["encoded_blocks"] += 1
        else:
            counts[reason] += 1
        dropped.update({key: value for key, value in counts.items() if key != "encoded_blocks"})
        report_stream.write(json.dumps({**metadata, "split": split, "counts": dict(counts)},
                                       ensure_ascii=False) + "\n")
        if index % 100 == 0 or index == book_count:
            print(f"Prose {split}: {index:,}/{book_count:,} books", file=sys.stderr, flush=True)


def prepare_verse_packs(verse_path, writers, tokenizer, context):
    eot = tokenizer.convert_tokens_to_ids("<EOT>")
    excluded = Counter()
    for split in SPLITS:
        records = json_lines(verse_path / f"{split}.jsonl")
        batch = []
        for row in records:
            batch.append(row)
            if len(batch) == 256:
                encode_verse_pack_batch(split, batch, writers, tokenizer, eot, context, excluded)
                batch.clear()
        if batch:
            encode_verse_pack_batch(split, batch, writers, tokenizer, eot, context, excluded)
        print(f"Packed verse {split}", file=sys.stderr, flush=True)
    return dict(excluded)


def encode_verse_pack_batch(split, rows, writers, tokenizer, eot, context, excluded):
    prefixes = [metadata_prompt(row["genre"], title=row["title"], tune=row["tune"], form=row["form"])
                for row in rows]
    prefix_ids = tokenizer(prefixes, add_special_tokens=False, verbose=False)["input_ids"]
    body_ids = tokenizer([row["body"] for row in rows], add_special_tokens=False, verbose=False)["input_ids"]
    for row, prompt, body in zip(rows, prefix_ids, body_ids):
        if len(prompt) + len(body) + 1 > context:
            excluded[row["genre"]] += 1
            continue
        writers[split, row["genre"]].add(prompt + body + [eot], len(body), body.count(tokenizer.unk_token_id))


def repack_repaired_verse(config, verse_only):
    previous = project_path(config["reuse_prose"])
    previous_manifest = read_json(previous / "manifest.json")
    verse_path = project_path(config["verse_output"])
    verse = read_json(verse_path / "manifest.json")
    context = config["context_length"]
    tokenizer, signature = load_fast_tokenizer(project_path(config["tokenizer"]))
    if (previous_manifest["schema"] != SCHEMA or previous_manifest["context_length"] != context
            or verse["parent_manifest_sha256"] != previous_manifest["verse_manifest_sha256"]
            or signature != verse["tokenizer_signature"] or signature != previous_manifest["tokenizer_signature"]):
        raise ValueError("Repaired verses must be a filtered version of the original verse splits")
    for split in SPLITS:
        if sha256(verse_path / f"{split}.jsonl") != verse["splits"][split]["sha256"]:
            raise ValueError(f"Repaired verse split changed: {split}")
    if verse_only:
        return verse["splits"]
    with new_directory(project_path(config["output"])) as output, ExitStack() as resources:
        writers = {}
        results = {split: {} for split in SPLITS}
        for split in SPLITS:
            prose = previous_manifest["splits"][split]["prose"]
            target = output / prose["file"]
            shutil.copyfile(previous / prose["file"], target)
            if sha256(target) != prose["sha256"]:
                raise ValueError(f"Frozen prose has changed: {split}")
            results[split]["prose"] = prose
            for genre in GENRES:
                stream = resources.enter_context((output / f"{split}-{genre}.bin").open("wb"))
                writers[split, genre] = PackWriter(stream, context, tokenizer.pad_token_id)
        shutil.copyfile(previous / "books.jsonl", output / "books.jsonl")
        if sha256(output / "books.jsonl") != previous_manifest["books_sha256"]:
            raise ValueError("Book provenance has changed")
        rejected = prepare_verse_packs(verse_path, writers, tokenizer, context)
        for split in SPLITS:
            for genre in GENRES:
                results[split][genre] = writers[split, genre].summary(output / f"{split}-{genre}.bin")
                if not results[split][genre]["packs"]:
                    raise ValueError(f"No repaired pretraining packs for {split} {genre}")
        packed = {**previous_manifest, "config":config, "splits":results,
                  "input_manifest_sha256":sha256(previous / "manifest.json"),
                  "verse_manifest_sha256":sha256(verse_path / "manifest.json"),
                  "exclusions":{**previous_manifest["exclusions"], "verse_over_context":rejected,
                                "verse_cleanup":verse["exclusions"]}}
        write_json(output / "manifest.json", packed)
    return packed


def prepare_mixed(config, *, verse_only=False):
    if config.get("reuse_prose"):
        return repack_repaired_verse(config, verse_only)
    raw = project_path(config["raw"])
    verse_path = project_path(config["verse_output"])
    corpus_path = project_path(config["output"])
    context = config["context_length"]
    if not 32 <= context <= 512:
        raise ValueError("Mixed corpus context must be between 32 and 512")
    if corpus_path.exists() and not verse_only:
        raise FileExistsError(corpus_path)
    tokenizer, tokenizer_signature = load_fast_tokenizer(project_path(config["tokenizer"]))
    sha = {}
    supplemental, supplemental_id = verified_source(raw / "shiyun-corpus")
    _, chinese_id = verified_source(raw / "chinese-poetry")
    verse_checks = {"shiyun-corpus": supplemental_id, "chinese-poetry": chinese_id}
    verse_manifest = prepare_verse(config, raw, verse_path, supplemental)
    if verse_only:
        return verse_manifest["splits"]
    sources = {}
    for i in range(1, 5):
        name = f"kanripo-kr{i}"
        sources[name], sha[name] = verified_source(raw / name)
    books, book_exclusions = book_inventory(raw, sources, config)
    guards = verse_matchers(verse_path)
    with new_directory(corpus_path) as output, ExitStack() as resources:
        writers = {}
        for split in SPLITS:
            for domain in DOMAINS:
                path = output / f"{split}-{domain}.bin"
                stream = resources.enter_context(path.open("wb"))
                writers[split, domain] = PackWriter(stream, context, tokenizer.pad_token_id)
        report = resources.enter_context((output / "books.jsonl").open("w", encoding="utf-8"))
        prose_exclusions = prepare_prose(books, writers, tokenizer, guards, config, report)
        report.flush()
        verse_exclusions = prepare_verse_packs(verse_path, writers, tokenizer, context)
        summary = {
            split: {domain: writers[split, domain].summary(output / f"{split}-{domain}.bin")
                    for domain in DOMAINS}
            for split in SPLITS
        }
        verified = {
            "schema": SCHEMA, "kind": "corpus", "config": config, "context_length": context,
            "tokenizer_signature": tokenizer_signature, "splits": summary,
            "sources": {**sha, **verse_checks},
            "verse_manifest_sha256": sha256(verse_path / "manifest.json"),
            "books_sha256": sha256(output / "books.jsonl"),
            "exclusions": {
                "books": dict(book_exclusions), "prose": prose_exclusions, "verse_over_context": verse_exclusions,
                "verse_cleanup": verse_manifest["exclusions"],
            },
        }
        if any(not row["packs"] for part in summary.values() for row in part.values()):
            raise ValueError("One or more mixed-corpus splits have no eligible packs")
        write_json(output / "manifest.json", verified)
    return verified


class PackedCorpus:
    def __init__(self, path, tokenizer_signature, context):
        self.path = Path(path)
        manifest_path = self.path / "manifest.json"
        self.manifest = read_json(manifest_path)
        self.signature = sha256(manifest_path)
        if (self.manifest["schema"] != SCHEMA or self.manifest["context_length"] != context
                or self.manifest["tokenizer_signature"] != tokenizer_signature):
            raise ValueError("Mixed corpus does not match the training context or tokenizer")
        self.dtype = packed_dtype(context)
        self.context = context

    def arrays(self, split):
        for domain, entry in self.manifest["splits"][split].items():
            if domain not in DOMAINS:
                raise ValueError(f"Unknown corpus domain: {domain}")
            path = self.path / entry["file"]
            if path.stat().st_size != entry["packs"] * self.dtype.itemsize or sha256(path) != entry["sha256"]:
                raise ValueError(f"Packed corpus has changed: {path}")
            yield domain, np.memmap(path, mode="r", dtype=self.dtype, shape=(entry["packs"],))


def pack_from_row(domain, row, *, body_only=False):
    from data.batches import Pack, Sequence

    size = int(row["length"])
    offsets = np.flatnonzero(row["starts"][:size])
    offsets = [*offsets, size]
    tokens = row["ids"][:size].tolist()
    works = [Sequence(tokens[left:right], int(row["starts"][left]) if body_only else 1)
             for left, right in zip(offsets, offsets[1:])]
    return Pack(domain, works, size)
