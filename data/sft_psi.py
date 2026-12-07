"""Complete metrical templates and validation for original poetry SFT."""

import csv
import re
from collections import defaultdict
from dataclasses import dataclass

from data.sft import FORMS, HAN, POEM_PATTERNS, parts_of, read_json
from data.sft_meter import Meter, allowed


NUMBERS = "一二三四五六七八九"
RHYME_SYSTEMS = {"shi": "平水韵", "ci": "词林正韵", "qu": "中原音韵"}


def contains_tone_notation(clauses):
    """Flag drafts dominated by tone labels copied into the verse."""
    characters = "".join(clauses)
    length = len(characters)
    explicit = sum(c in "平仄阴阳" for c in characters)
    if explicit >= 6 and 4 * explicit >= length:
        return True
    marked = sum(c in "中平仄阴阳上去" for c in characters)
    return (
        marked >= 6
        and 5 * marked >= length
        and 10 * explicit >= length
        and any(re.search(r"[中平仄阴阳上去]{3}", clause) for clause in clauses)
    )


@dataclass(frozen=True)
class Score:
    meter: Meter
    rhymes: tuple
    stanza: int = 0
    pauses: tuple = ()
    mode: str = ""
    require_antithesis: bool = True

    def render(self, assigned=()):
        m = self.meter
        title = "｜".join(x for x in (self.mode, m.name, m.variant if m.genre == "shi" else "",
                                     RHYME_SYSTEMS[m.genre]) if x)
        lines = [f"{title}｜共{sum(m.lengths)}字。"]
        if assigned:
            lines.append("，".join(f"韵{NUMBERS[i]}押{group}" for i, group in enumerate(assigned)) + "。")
        if m.genre == "shi" and len(m.pattern) == 8:
            ending = "并对仗。" if self.require_antithesis else "。"
            lines.append("第三四句、第五六句各成一联" + ending)
        marks = {line: f"韵{NUMBERS[i]}" for i, group in enumerate(self.rhymes) for line in group}
        for i, row in enumerate(m.pattern):
            if self.stanza and i in {0, self.stanza}:
                lines.append("上片：" if i == 0 else "下片：")
            slots = [slot if len(slot) == 1 else "（" + slot + "）" for slot in row]
            for line, offset in reversed(self.pauses):
                if line == i:
                    slots.insert(offset, "、")
            note = marks.get(i, "")
            if i in m.repeated:
                note += f"，叠第{i}句"
            lines.append("".join(slots) + (f"［{note}］" if note else "") +
                         ("。" if note or i == len(m.pattern) - 1 else "，"))
        return "\n".join(lines)

    def check(self, body, tones, readings, assigned):
        m = self.meter
        parts = parts_of(body)
        lengths = tuple(map(len, parts))
        if lengths != m.lengths:
            return {"句长": {"实际": lengths, "要求": m.lengths}}
        errors = {}
        wrong = [(i + 1, j + 1, c, slot) for i, (line, row) in enumerate(zip(parts, m.pattern))
                 for j, (c, slot) in enumerate(zip(line, row)) if not allowed(slot, tones.get(c, ()))]
        if wrong:
            errors["声调不符_句_字位_实际字_要求"] = wrong
        wrong = [(i + 1, parts[i][-1], group) for group, positions in zip(assigned, self.rhymes) for i in positions
                 if not allowed_rhyme(m.pattern[i][-1], readings.get(parts[i][-1], {}).get(group, ()))]
        if wrong:
            errors["韵脚不符_句_实际字_要求韵部"] = wrong
        repeats = [i + 1 for i in m.repeated if parts[i] != parts[i - 1]]
        if repeats:
            errors["叠句不符"] = repeats
        if self.pauses:
            chunks = [c for c in re.split(r"[，。！？；,.!?;]+", re.sub(r"\s+", "", body)) if c]
            found = [(i, len(chunk[:j].replace("、", ""))) for i, chunk in enumerate(chunks)
                     for j, c in enumerate(chunk) if c == "、"]
            if tuple(found) != self.pauses:
                errors["句中顿号_句_读前字数"] = [(i + 1, j) for i, j in self.pauses]
        return errors


def allowed_rhyme(slot, tones):
    return bool(tones) and allowed(slot, tones)


def ci_score(name, form, version, source, clean):
    raw = form["sketch"]
    separate = re.search(r"前后段各([一二三四五六七八九十]+)句|前段([一二三四五六七八九十]+)句", raw)
    if separate:
        value = separate[1] or separate[2]
        stanza = (10 + (NUMBERS.index(value[1]) + 1 if len(value) == 2 else 0)
                  if value.startswith("十") else NUMBERS.index(value) + 1)
    elif raw.startswith("单调"):
        stanza = 0
    else:
        raise ValueError(f"Missing stanza rule for {name}: {raw}")
    pattern, line, pauses, repeats, groups = [], [], [], [], []
    current_tone = None
    for item in form["tunes"]:
        tone = clean(item["tune"])
        boundary = clean(item.get("rhythm", ""))
        if tone not in {"中", "平", "仄"}:
            raise ValueError(f"Unsupported tone for {name}: {tone}")
        line.append(tone)
        if boundary == "读":
            pauses.append((len(pattern), len(line)))
        elif boundary:
            if boundary not in {"句", "叠", "重", "叶", "韵", "换"}:
                raise ValueError(f"Unsupported boundary for {name}: {boundary}")
            if boundary != "句":
                if not groups or boundary == "换" or (boundary == "韵" and tone != current_tone):
                    groups.append([])
                if boundary != "叶":
                    current_tone = tone
                groups[-1].append(len(pattern))
            if boundary in {"叠", "重"}:
                if not pattern or len(pattern[-1]) != len(line):
                    raise ValueError(f"Unsupported repeated clause for {name}")
                repeats.append(len(pattern))
            pattern.append(tuple(line))
            line.clear()
    if line or len(groups) > len(NUMBERS) or not groups or stanza >= len(pattern):
        raise ValueError(f"Incomplete metrical source for {name}")
    m = Meter(name, "ci", f"{clean(form['author'])}体", tuple(pattern), tuple(i for g in groups for i in g),
              tuple(repeats), {**source, "form_number": version, "source_description": raw})
    return Score(m, tuple(map(tuple, groups)), stanza, tuple(pauses))


def poem_scores():
    rules = []
    labels = ("仄起首句不入韵", "仄起首句入韵", "平起首句不入韵", "平起首句入韵")
    for lengths, name in FORMS.items():
        width = lengths[0]
        for i, common in enumerate(POEM_PATTERNS):
            rows = common
            if len(lengths) == 8:
                rows += POEM_PATTERNS[0 if i < 2 else 2]
            if width == 7:
                rows = tuple(("仄仄" if row[0] == "平" else "平平") + row for row in rows)
            rhymes = tuple(j for j in range(len(rows)) if j % 2 or (i % 2 and j == 0))
            variant = labels[i ^ 2] if width == 7 else labels[i]
            m = Meter(name, "shi", variant, tuple(map(tuple, rows)), rhymes, (),
                      {"basis": "近体诗常用四式，采用逐字标出的固定正格"})
            rules.append(Score(m, (rhymes,)))
    return rules


def historical_readings(references, clean, poem_tones, pingshui):
    tones = {"shi": poem_tones, "ci": defaultdict(set), "qu": defaultdict(set)}
    readings = {g: defaultdict(lambda: defaultdict(set)) for g in tones}
    for c, groups in pingshui.items():
        for level, rhyme in groups:
            readings["shi"][c][level.removesuffix("声部") + rhyme].add("平")
    for rhyme, sections in read_json(references / "cilin").items():
        for name, chars in sections.items():
            tone = "平" if name == "平声" else "仄"
            for value in chars:
                c = clean(value)
                if len(c) == 1 and HAN.fullmatch(c):
                    tones["ci"][c].add(tone)
                    readings["ci"][c][rhyme].add(tone)
    # 平仄字表可补全非韵位；韵位仍校验同一条历史读音的声调和韵部。
    for c, values in poem_tones.items():
        tones["ci"][c].update(values)
    with (references / "zhongyuan").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            c, tone, rhyme = clean(row["字"]), clean(row["聲調"]).split("作")[-1], clean(row["韻母"][:2])
            if len(c) == 1 and HAN.fullmatch(c) and tone in {"阴", "阳", "上", "去"}:
                tones["qu"][c].add(tone)
                readings["qu"][c][rhyme].add(tone)
    return tones, readings
