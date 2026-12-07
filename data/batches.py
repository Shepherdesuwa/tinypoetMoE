import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from core.files import sha256
from data.prepare import SCHEMA, SPLITS
from data.sft import SCHEMA as STRUCTURED_SFT_SCHEMA, encode_structured
from model.tokenizer import (
    GENRES, GENRE_TO_ID, encode, make_task, metadata_prompt, sft_prompt,
)


@dataclass
class Sequence:
    ids: list[int]
    answer_start: int


@dataclass
class Pack:
    genre: str
    works: list[Sequence]
    tokens: int


def load_manifest(path, tokenizer_signature):
    path = Path(path)
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["schema"] not in {SCHEMA, STRUCTURED_SFT_SCHEMA} or manifest["tokenizer_signature"] != tokenizer_signature:
        raise ValueError("The prepared corpus and tokenizer are incompatible")
    return manifest, sha256(manifest_path)


def encode_works(path, manifest, split, stage, tokenizer, context, *, sample=None, seed=0):
    if split not in SPLITS or stage not in {"pretrain", "sft"}:
        raise ValueError("Unsupported split or training stage")
    if sample is not None and (split != "train" or sample < 1):
        raise ValueError("Overfit samples must be selected from train")
    structured = manifest["schema"] == STRUCTURED_SFT_SCHEMA
    if structured and stage != "sft":
        raise ValueError("Structured SFT records require the SFT stage")
    file = Path(path) / f"{split}.jsonl"
    if sha256(file) != manifest["splits"][split]["sha256"]:
        raise ValueError(f"Prepared split has changed: {file}")
    with file.open(encoding="utf-8") as stream:
        records = (json.loads(line) for line in stream)
        if sample is None:
            return encode_records(records, stage, tokenizer, context, structured=structured)
        # Choose from eligible train works, since excluded records cannot be overfit.
        sequences, report = encode_records(records, stage, tokenizer, context)
    eligible = [(genre, seq) for genre, group in sequences.items() for seq in group]
    if len(eligible) < sample:
        raise ValueError(f"Requested {sample} overfit works but only {len(eligible)} are eligible")
    limited = {genre: [] for genre in GENRES}
    for genre, sequence in random.Random(seed).sample(eligible, sample):
        limited[genre].append(sequence)
    report["overfit_works"] = {genre: len(group) for genre, group in limited.items()}
    return limited, report


def encode_records(records, stage, tokenizer, context, *, structured=False):
    eot = tokenizer.convert_tokens_to_ids("<EOT>")
    sequences = {genre: [] for genre in GENRES}
    exclusions = []
    for work in records:
        if structured:
            genre = work["thought"]["genre"]
            work_id = work["source"]["work_id"]
            ids, start = encode_structured(work, tokenizer)
        else:
            genre = work["genre"]
            work_id = work["work_id"]
            if stage == "sft":
                prompt = sft_prompt(make_task(work))
            else:
                prompt = metadata_prompt(genre, title=work["title"], tune=work["tune"], form=work["form"])
            prefix = encode(tokenizer, prompt)
            ids = prefix + encode(tokenizer, work["body"]) + [eot]
            start = len(prefix) if stage == "sft" else 1
        if len(ids) > context:
            exclusions.append({
                "work_id": work_id, "genre": genre, "tokens": len(ids),
                "reason": "exceeds_context_length",
            })
            continue
        sequences[genre].append(Sequence(ids, start))
    report = {
        "works": {genre: len(group) for genre, group in sequences.items()},
        "input_tokens": {genre: sum(len(seq.ids) for seq in group) for genre, group in sequences.items()},
        "target_tokens": {
            genre: sum(len(seq.ids) - seq.answer_start for seq in group) for genre, group in sequences.items()
        },
        "exclusion_counts": dict(Counter(item["reason"] for item in exclusions)),
        "exclusions": exclusions,
    }
    return sequences, report


def make_packs(sequences, context, *, seed=None):
    rng = random.Random(seed) if seed is not None else None
    packs = []
    for genre, group in sequences.items():
        group = list(group)
        if rng is not None:
            rng.shuffle(group)
        current = Pack(genre, [], 0)
        for sequence in group:
            if current.tokens + len(sequence.ids) > context:
                packs.append(current)
                current = Pack(genre, [], 0)
            current.works.append(sequence)
            current.tokens += len(sequence.ids)
        if current.works:
            packs.append(current)
    return packs


class WeightedPacks:
    def __init__(self, packs, token_ratios, *, require_all):
        available = {genre: [] for genre in GENRES}
        for pack in packs:
            available[pack.genre].append(pack)
        if set(token_ratios) != set(GENRES) or any(ratio <= 0 for ratio in token_ratios.values()):
            raise ValueError("Positive token ratios are required for shi, ci and qu")
        self.genres = [genre for genre in GENRES if available[genre]]
        if not self.genres or (require_all and len(self.genres) != len(GENRES)):
            raise ValueError("Every genre needs at least one eligible training work")
        self.available = available
        self.weights = [
            token_ratios[genre] / (sum(pack.tokens for pack in available[genre]) / len(available[genre]))
            for genre in self.genres
        ]

    def draw(self, size):
        return [
            random.choice(self.available[genre])
            for genre in random.choices(self.genres, weights=self.weights, k=size)
        ]


def collate(packs, pad_id, device):
    import torch

    width = max(pack.tokens for pack in packs)
    inputs, labels, segments, genres = [], [], [], []
    target_count = 0
    for pack in packs:
        tokens, targets, segment = [], [], []
        for index, sequence in enumerate(pack.works):
            length = len(sequence.ids)
            tokens.extend(sequence.ids)
            targets.extend([-100] * sequence.answer_start + sequence.ids[sequence.answer_start:])
            segment.extend([index] * length)
            target_count += length - sequence.answer_start
        padding = width - len(tokens)
        inputs.append(tokens + [pad_id] * padding)
        labels.append(targets + [-100] * padding)
        segments.append(segment + [-1] * padding)
        genres.append(-1 if pack.genre == "prose" else GENRE_TO_ID[pack.genre])

    def tensor(rows):
        return torch.tensor(rows, dtype=torch.long, device=device)

    return {
        "input_ids": tensor(inputs),
        "labels": tensor(labels),
        "segment_ids": tensor(segments),
        "genre_ids": tensor(genres),
    }, target_count
