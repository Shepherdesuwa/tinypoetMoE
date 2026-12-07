"""Load traceable single-variant ci and qu meters and check composed text."""

import csv
import re
from collections import defaultdict
from dataclasses import dataclass

from core.files import sha256
from data.sft import HAN, parts_of, read_json


@dataclass(frozen=True)
class Meter:
    name: str
    genre: str
    variant: str
    pattern: tuple
    rhyme: tuple
    repeated: tuple
    source: dict
    example: str = ""

    @property
    def lengths(self):
        return tuple(map(len, self.pattern))

    def thought(self):
        return {
            "genre": self.genre, "tune": self.name, "variant": self.variant,
            "line_lengths": list(self.lengths), "rhyme_lines": [i + 1 for i in self.rhyme],
            "tone_pattern": ["".join(slot if len(slot) == 1 else f"({slot})" for slot in line)
                             for line in self.pattern],
            "repeat_lines": [i + 1 for i in self.repeated], "example": self.example,
        }


def rhyme_tables(root, clean):
    ci = defaultdict(set)
    ci_tones = defaultdict(set)
    for group, sections in read_json(root / "cilin").items():
        for tone, chars in sections.items():
            for value in chars:
                if len(char := clean(value)) == 1 and HAN.fullmatch(char):
                    ci[char].add(group)
                    ci_tones[char].add("平" if tone == "平声" else "仄")
    qu = defaultdict(set)
    qu_tones = defaultdict(set)
    with (root / "zhongyuan").open(encoding="utf-8") as stream:
        for reading in csv.DictReader(stream, delimiter="\t"):
            char = clean(reading["字"])
            tone = clean(reading["聲調"]).split("作")[-1]
            if len(char) == 1 and HAN.fullmatch(char) and tone in {"阴", "阳", "上", "去"}:
                qu[char].add(clean(reading["韻母"][:2]))
                qu_tones[char].add(tone)
    return ci, ci_tones, qu, qu_tones


def ci_profiles(name, entry, provenance, clean):
    for number, raw in enumerate(entry["formats"], 1):
        pattern, rhyme, repeated, phrase = [], [], [], []
        for char in raw["tunes"]:
            tone = clean(char["tune"])
            boundary = clean(char.get("rhythm", ""))
            if tone not in {"中", "平", "仄"} or boundary not in {"", "句", "韵", "叠", "重", "叶"}:
                break
            phrase.append(tone)
            if boundary:
                if boundary != "句":
                    rhyme.append(len(pattern))
                if boundary in {"叠", "重"}:
                    repeated.append(len(pattern))
                pattern.append(tuple(phrase))
                phrase = []
        else:
            if not phrase and len(rhyme) >= 2 and 22 <= sum(map(len, pattern)) <= 105:
                yield Meter(name, "ci", f"{clean(raw['author'])}体第{number}式", tuple(pattern),
                            tuple(rhyme), tuple(repeated), {**provenance, "variant": number})


def qu_slot(tone):
    tone = tone.replace("作", "").replace("声", "").replace("或", "")
    output = "".join(x for x in tone if x in "中平仄上去阴阳")
    return output if output and len(output) == len(tone) else None


def qu_profiles(root, name, ids, clean):
    from bs4 import BeautifulSoup

    for id_ in ids:
        path = root / f"qu-{id_}"
        if not path.is_file():
            continue
        soup = BeautifulSoup(path.read_bytes(), "html.parser")
        for node in soup.select(".quTuneFormat"):
            panel = node.find_parent(class_="tab-page")
            if panel is None:
                continue
            title = panel.select_one(".poemTitle")
            tab = panel.select_one(".tab")
            if title is None or tab is None:
                continue
            anchors = [clean(a.get_text(strip=True)) for a in title.select("a.expand")]
            if len(anchors) < 2 or anchors[0] != "北曲":
                continue
            author = title.select_one(".quTuneAuthor")
            author = clean(author.get_text(strip=True)) if author else ""
            generalized = "元人小令格律" in clean(tab.get_text(strip=True))
            pattern, rhyme, phrases = [], [], []
            for phrase in node.select(".inline"):
                rubies = phrase.select("ruby")
                if not rubies:
                    if phrase.get_text(strip=True):
                        break
                    continue
                end = phrase.select_one(".rhythm")
                marker = clean(end.get_text(strip=True)) if end else ""
                if marker not in {"句", "韵", "叶", "不韵"}:
                    break
                chars, tones = [], []
                for pair in rubies:
                    rt = pair.find("rt")
                    if rt is None:
                        break
                    slot = qu_slot(clean(rt.get_text(strip=True)))
                    char = clean("".join(str(child) for child in pair.find_all(string=True, recursive=False)))
                    if not slot or len(char) != 1 or not HAN.fullmatch(char):
                        break
                    chars.append(char)
                    tones.append(slot)
                if len(chars) != len(rubies):
                    break
                if marker in {"韵", "叶"}:
                    rhyme.append(len(pattern))
                pattern.append(tuple(tones))
                phrases.append("".join(chars))
            else:
                if len(rhyme) >= 2 and 18 <= sum(map(len, pattern)) <= 95:
                    source = {"url": f"https://sou-yun.cn/QueryQuTune.aspx?id={id_}", "sha256": sha256(path),
                              "basis": "元人小令格律" if generalized else "御定曲谱谱例", "license_basis":
                              "仅提取句长、调位等谱式事实和标注的公版古曲，网页存于本地参考目录"}
                    variant = f"{anchors[1]}{author}体" if author else f"{anchors[1]}谱例"
                    yield Meter(name, "qu", variant, tuple(pattern), tuple(rhyme), (), source,
                                "，".join(phrases) + "。")


def allowed(slot, tones):
    if "中" in slot:
        return True
    if "平" in slot and any(t in tones for t in ("平", "阴", "阳")):
        return True
    if "仄" in slot and any(t in tones for t in ("仄", "上", "去")):
        return True
    return any(t in slot for t in tones)


def meter_errors(meter, body, tones, rhymes):
    parts = parts_of(body)
    lengths = tuple(map(len, parts))
    if lengths != meter.lengths:
        return {"lengths": lengths}
    errors = {}
    mismatches = [[i + 1, j + 1, char, slot]
                  for i, (line, pattern) in enumerate(zip(parts, meter.pattern))
                  for j, (char, slot) in enumerate(zip(line, pattern)) if not allowed(slot, tones.get(char, ()))]
    if mismatches:
        errors["tones"] = mismatches
    ends = [parts[i][-1] for i in meter.rhyme]
    if not set.intersection(*(set(rhymes.get(c, ())) for c in ends)):
        errors["rhymes"] = ends
    repeats = [i + 1 for i in meter.repeated if i == 0 or parts[i] != parts[i - 1]]
    if repeats:
        errors["repeat"] = repeats
    return errors


def exemplar_meter(name, body, variant, rhyme, tones, source):
    lines = parts_of(body)
    pattern = tuple(tuple("".join(sorted(tones.get(c, ()))) or "中" for c in line) for line in lines)
    return Meter(name, "qu", variant, pattern, tuple(rhyme), (), source, body)


def book_qu_profiles(root, names, tones, rhymes, clean):
    from bs4 import BeautifulSoup, NavigableString, Tag

    path = root / "qu-book"
    soup = BeautifulSoup(path.read_bytes(), "html.parser").select_one(".mw-parser-output")
    source = {"url": "https://zh.wikisource.org/zh-hant/御定曲譜_(四庫全書本)/全覽",
              "sha256": sha256(path), "basis": "御定曲谱北曲谱例，按例取字位声调",
              "license_basis": "古籍公版谱例，数字校录署名维基文库"}
    section = None
    for item in soup.find_all("p"):
        for pos, node in enumerate(children := list(item.children)):
            if isinstance(node, Tag) and node.name == "span" and clean(node.get_text()).startswith("御定曲谱卷"):
                section = clean(node.get_text(strip=True))
            if not section or not re.match(r"御定曲谱卷[一二三四]", section):
                continue
            if not isinstance(node, NavigableString):
                continue
            if pos == 0 or not isinstance(prev := children[pos - 1], Tag) or "inline-size:2em" not in prev.get("style", ""):
                continue
            title = clean(str(node))
            label = title.split(" ", 1)[0]
            if label not in names:
                continue
            phrase, parts, rhyme = "", [], []
            after_heading = False
            for sibling in children[pos + 1:]:
                if isinstance(sibling, Tag) and sibling.name == "span" and "inline-size:2em" in sibling.get("style", ""):
                    break
                if isinstance(sibling, Tag) and sibling.name == "br":
                    after_heading = True
                elif after_heading and isinstance(sibling, NavigableString):
                    phrase += "".join(c for c in clean(str(sibling)) if HAN.fullmatch(c))
                elif after_heading and isinstance(sibling, Tag) and sibling.name == "small":
                    marker = clean(sibling.get_text(strip=True))
                    if phrase and marker[:1] in {"句", "韵", "叶"}:
                        if marker[:1] != "句":
                            rhyme.append(len(parts))
                        parts.append(phrase)
                        phrase = ""
                elif after_heading and isinstance(sibling, Tag) and sibling.name not in {"link", "style"}:
                    break
            # Retain examples with complete annotated boundaries and one identifiable rhyme group.
            if phrase or not parts or len(rhyme) < 2 or not 18 <= sum(map(len, parts)) <= 95:
                continue
            if not set.intersection(*(set(rhymes.get(parts[i][-1], ())) for i in rhyme)):
                continue
            yield exemplar_meter(label, "，".join(parts) + "。", f"御定曲谱{title.replace(' ', '')}例",
                                 rhyme, tones, {**source, "section": section})
