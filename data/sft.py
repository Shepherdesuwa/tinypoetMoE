"""Encode structured creative tasks and verify frozen corpus data."""

import json
import re
from collections import Counter, defaultdict

from core.files import sha256
from model.tokenizer import GENRES, encode, has_reserved_token


SCHEMA = "tiny-poet-structured-sft-v1"
THOUGHT_MARKER = "【判断】"
METER_MARKER = "【格律模板】"
PLAN_MARKER = "【构思】"
FIELD_SEPARATOR = "｜"
FORMS = {
    (5, 5, 5, 5): "五言绝句", (7, 7, 7, 7): "七言绝句",
    (5,) * 8: "五言律诗", (7,) * 8: "七言律诗",
}
GENRE_NAMES = {"shi": "诗", "ci": "词", "qu": "曲"}
LABEL_KEYS = {"shi": "form", "ci": "tune", "qu": "tune"}
LABEL_NAMES = {"shi": "诗体", "ci": "词牌", "qu": "曲牌"}
CLAUSE = re.compile(r"[，。！？；,.!?;]+")
HAN = re.compile(r"^[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]+$")
CI_BOUNDARIES = frozenset({"句", "韵", "叶", "叠", "平", "重", "换", "仄"})
POEM_PATTERNS = (
    ("仄仄平平仄", "平平仄仄平", "平平平仄仄", "仄仄仄平平"),
    ("仄仄仄平平", "平平仄仄平", "平平平仄仄", "仄仄仄平平"),
    ("平平平仄仄", "仄仄仄平平", "仄仄平平仄", "平平仄仄平"),
    ("平平仄仄平", "仄仄仄平平", "仄仄平平仄", "平平仄仄平"),
)


def parts_of(body):
    parts = tuple(text for chunk in CLAUSE.split(body)
                  if (text := re.sub(r"[\s、]", "", chunk)))
    return parts if parts and all(HAN.fullmatch(text) for text in parts) else ()


def structured_prompt(instruction, meter_template=None):
    prefix = "[CLS]<TASK>" + instruction
    return prefix + "\n" + METER_MARKER + "\n" + meter_template if meter_template else prefix


def structured_answer(record):
    thought = record["thought"]
    genre = thought["genre"]
    fields = [f"文体={genre}"]
    if author := thought.get("author"):
        fields.append(f"作者={author}")
    fields.append(f"{LABEL_NAMES[genre]}={thought[LABEL_KEYS[genre]]}")
    if variant := thought.get("variant"):
        fields.append(f"谱式={variant}")
    if "line_lengths" in thought:
        fields.append("句长=" + ",".join(map(str, thought["line_lengths"])))
    if pattern := thought.get("tone_pattern"):
        fields.append("声律=" + "/".join(pattern))
    for key, label in (("rhyme_lines", "韵位"), ("repeat_lines", "叠句")):
        if values := thought.get(key):
            fields.append(label + "=" + ",".join(map(str, values)))
    if example := thought.get("example"):
        fields.append("范例=" + example)
    if plan := thought.get("plan"):
        if mode := thought.get("mode"):
            fields.append("宫调=" + mode)
        if rhymes := thought.get("selected_rhymes"):
            fields.append("韵部=" + "、".join(rhymes))
        return PLAN_MARKER + FIELD_SEPARATOR.join(fields) + "\n" + plan + "<ANSWER>" + record["answer"] + "<EOT>"
    return THOUGHT_MARKER + FIELD_SEPARATOR.join(fields) + "<ANSWER>" + record["answer"] + "<EOT>"


def encode_structured(record, tokenizer):
    prefix = encode(tokenizer, structured_prompt(record["instruction"], record.get("meter_template")))
    target = encode(tokenizer, structured_answer(record))
    return prefix + target, len(prefix)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verified_file(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Unexpected corpus hash: {path}")
    return path


def load_references(root, clean):
    manifest = read_json(root / "SOURCE.json")
    tables = {}
    for filename in ("Pingshui_Rhyme.json", "Ci_Tunes.json"):
        name = f"data/{filename}"
        tables[filename] = read_json(verified_file(root / name, manifest["files"][name]["sha256"]))
    tones = defaultdict(set)
    level_rhymes = defaultdict(set)
    for tone_group, rhymes in tables["Pingshui_Rhyme.json"].items():
        tone = "平" if tone_group in {"上平声部", "下平声部"} else "仄"
        for rhyme, chars in rhymes.items():
            for char in chars:
                if len(char := clean(char)) == 1:
                    tones[char].add(tone)
                    if tone == "平":
                        level_rhymes[char].add((tone_group, rhyme))
    ci = defaultdict(set)
    for tune, entry in tables["Ci_Tunes.json"].items():
        for form in entry["formats"]:
            current, lengths = 0, []
            for slot in form["tunes"]:
                current += 1
                if slot.get("rhythm") in CI_BOUNDARIES:
                    lengths.append(current)
                    current = 0
            if current:
                lengths.append(current)
            if lengths:
                ci[clean(tune)].add(tuple(lengths))
    return tones, level_rhymes, ci, manifest


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def eligible_record(record, tokenizer, context):
    texts = [record["instruction"], record["answer"], *record["thought"].values()]
    if any(isinstance(s, str) and (
        has_reserved_token(s, tokenizer) or any(marker in s for marker in (THOUGHT_MARKER, PLAN_MARKER,
                                                                          METER_MARKER, FIELD_SEPARATOR))
    ) for s in texts):
        return None
    template = record.get("meter_template")
    if template is not None and (not isinstance(template, str) or not template.strip() or
                                 has_reserved_token(template, tokenizer) or
                                 any(marker in template for marker in (THOUGHT_MARKER, PLAN_MARKER, METER_MARKER))):
        return None
    ids, start = encode_structured(record, tokenizer)
    if len(ids) > context or tokenizer.unk_token_id in ids:
        return None
    return len(ids), len(ids) - start, len(encode(tokenizer, record["answer"]))


def write_split(path, chosen):
    summaries = {g: Counter() for g in GENRES}
    labels = {g: Counter() for g in GENRES}
    with path.open("w", encoding="utf-8") as stream:
        for row, (total, target, body) in chosen:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            g = row["thought"]["genre"]
            summaries[g].update({"works": 1, "input_tokens": total, "target_tokens": target, "body_tokens": body})
            labels[g][row["thought"][LABEL_KEYS[g]]] += 1
    return {"sha256": sha256(path), "works": len(chosen),
            "genres": {g: {**summaries[g], "unk_ratio": 0.0, "labels": labels[g]} for g in GENRES}}
