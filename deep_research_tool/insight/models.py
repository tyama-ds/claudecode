"""
Shared constants and small helpers of the insight pass (no LLM, no I/O).

Every other insight module imports this one; it imports nothing heavy.

Data shapes (plain JSON dicts, see the stage C design §4):
Fact ``f001`` (layer "fact"), Statement ``c0001`` (layer "fact", the
ledger's own id), Calc ``k001`` (layer "calc"), Finding ``x001`` (layer
"calc"), Hyp ``h01`` (layer "hypothesis").
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

INSIGHT_VERSION = 1

# session_contents entry marker of a chapter this pass (or the image
# reading) writes: value "insight" | "image_estimate"
LAYER_MARKER = "layer_chapter"
LAYER_CHAPTER_INSIGHT = "insight"
LAYER_CHAPTER_IMAGE_ESTIMATE = "image_estimate"

# the three layers
LAYER_FACT = "fact"
LAYER_CALC = "calc"
LAYER_HYPOTHESIS = "hypothesis"

# the fixed lens set, in its fixed tie order of the design (§6.1)
LENS_IDS: Tuple[str, ...] = ("economics", "history", "engineering", "regulation", "competition",
                             "base_rate")

# words that show a lens's subject is in the ledger (gap_viewpoint) or in
# a text (lens vocabulary). Matched as substrings of the NFKC, lower-cased
# text; English stems are lower case.
LENS_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "economics": ("価格", "単価", "コスト", "費用", "採算", "収益性", "利益", "補助", "誘因", "インセンティブ",
                  "price", "cost", "margin", "profitab", "incentive", "subsid", "unit econom"),
    "history": ("過去", "歴史", "前例", "かつて", "当時", "以前", "これまで", "転換", "普及の速",
                "history", "historical", "precedent", "previous", "in the past"),
    "engineering": ("生産能力", "供給能力", "設備", "工場", "部材", "部品", "材料", "原料", "人手", "人材",
                    "インフラ", "ボトルネック", "技術", "工程",
                    "capacity", "bottleneck", "supply chain", "infrastructure", "component", "factory",
                    "technolog"),
    "regulation": ("規制", "法", "制度", "認可", "ガイドライン", "補助金", "税制", "基準",
                   "regulat", "law", "policy", "subsid", "standard", "permit", "tax"),
    "competition": ("競合", "競争", "シェア", "参入", "代替", "首位", "寡占", "撤退",
                    "competit", "market share", "entrant", "rival", "substitut"),
    "base_rate": ("見通し", "予測", "予想", "成長率", "平均", "典型", "見込み",
                  "forecast", "projection", "outlook", "typical", "average", "expected"),
}

VERDICTS: Tuple[str, ...] = ("supported", "refuted", "unconfirmed")
VERDICT_LABEL: Dict[str, Dict[str, str]] = {
    "ja": {"supported": "裏づけあり", "refuted": "反証あり", "unconfirmed": "未確認"},
    "en": {"supported": "supported", "refuted": "refuted", "unconfirmed": "unconfirmed"},
}

# direction words of a statement (cross-checks; the contrarian rule of the
# lens ranking). A longer word wins over a shorter one it contains
# ('伸び悩' is down, not the 'up' of '伸び').
DIRECTION: Dict[str, Tuple[str, ...]] = {
    "up": ("拡大", "増加", "上昇", "成長", "伸び", "増え", "高ま", "改善", "黒字", "回復", "普及",
           "increas", "grow", "grew", "rise", "rising", "risen", "expand", "improv", "recover", "surge"),
    "down": ("縮小", "減少", "低下", "落ち込", "減り", "弱ま", "悪化", "赤字", "下落", "停滞", "低迷", "伸び悩",
             "decreas", "declin", "fall", "shrink", "shrank", "drop", "worsen", "slump", "stagnat"),
}
# English entries are word starts ('increas' = increase / increased /
# increasing); Japanese entries are substrings

# a negation within this many characters AFTER a Japanese direction word
# ('拡大していない') makes the unit unusable
NEGATION_WINDOW = 6
_NEGATION_JA = re.compile(r"ない|なかっ|なく|せず|ず|とは限らない|ません")
# an English negation within three words BEFORE the word ('did not grow')
_NEGATION_EN = re.compile(r"(?:\bnot|\bno|n't|\bnever|\bwithout)\W+(?:\w+\W+){0,2}$")

_ID_WIDTH = {"h": 2, "c": 4}


def new_id(prefix: str, n: int) -> str:
    """'f001' / 'k001' / 'x001' (3 digits), 'h01' (2 digits), 'c0001' (4)."""
    width = _ID_WIDTH.get(prefix, 3)
    return f"{prefix}{int(n):0{width}d}"


def stable_key(*parts: Any) -> str:
    """sha1 of the '|'-joined str(parts), first 12 hex digits: the same
    content always gives the same key (ids are assigned in key order)."""
    text = "|".join(str(p) for p in parts)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def _norm(text: Any) -> str:
    return unicodedata.normalize("NFKC", str(text or "")).lower()


def _ascii_word(word: str) -> bool:
    return word.isascii()


def direction_words(text: Any) -> List[Dict[str, Any]]:
    """Every direction word of a text, longest match first and never
    overlapping: [{"cls": "up"|"down", "word", "start", "end", "negated"}],
    in text order. Positions refer to the NFKC, lower-cased text."""
    s = _norm(text)
    words = sorted(((w, cls) for cls, ws in DIRECTION.items() for w in ws),
                   key=lambda t: (-len(t[0]), t[0]))
    taken = [False] * len(s)
    found: List[Dict[str, Any]] = []
    for word, cls in words:
        if _ascii_word(word):
            pattern = re.compile(r"(?<![a-z])" + re.escape(word) + r"[a-z]*")
        else:
            pattern = re.compile(re.escape(word))
        for m in pattern.finditer(s):
            a, b = m.start(), m.end()
            if any(taken[a:b]):
                continue
            for i in range(a, b):
                taken[i] = True
            if _ascii_word(word):
                negated = bool(_NEGATION_EN.search(s[max(0, a - 40):a]))
            else:
                negated = bool(_NEGATION_JA.search(s[b:b + NEGATION_WINDOW]))
            found.append({"cls": cls, "word": word, "start": a, "end": b, "negated": negated})
    found.sort(key=lambda d: d["start"])
    return found


def direction_of(text: Any) -> Optional[str]:
    """'up' | 'down' when the text has direction words of exactly one
    class and none of them is negated; None otherwise (no word, both
    classes, or a negation such as '拡大していない')."""
    found = direction_words(text)
    if not found or any(d["negated"] for d in found):
        return None
    classes = {d["cls"] for d in found}
    return classes.pop() if len(classes) == 1 else None


def strip_direction(text: Any) -> str:
    """The text (NFKC, lower case) without its direction words."""
    s = _norm(text)
    out = list(s)
    for d in direction_words(s):
        for i in range(d["start"], d["end"]):
            out[i] = " "
    return "".join(out)


def lens_hits(text: Any, lens_id: str) -> int:
    """How many LENS_KEYWORDS of a lens occur in a text (each word once)."""
    s = _norm(text)
    return sum(1 for w in LENS_KEYWORDS.get(lens_id, ()) if w in s)


def facts_by_id(facts: Any) -> Dict[str, Dict[str, Any]]:
    """{id: fact} of a fact list."""
    return {str(f.get("id")): f for f in (facts or []) if isinstance(f, dict) and f.get("id")}
