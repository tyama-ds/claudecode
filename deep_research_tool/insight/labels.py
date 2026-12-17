"""
Fixed wording of the 考察 chapter (stage C design §8): the layer labels,
the headings, the fixed introduction, the continuation prefixes that may
follow a 【計算】 or a 【仮説・…】 line, and ``clean_inline`` for every text
that comes from a source page or the LLM.

Nothing here imports another insight module; ``insight.chapter`` builds
the chapter from these tables and ``validate_layers`` checks it against
the same tables, so the two can never disagree.
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

# ----------------------------------------------------------------------
# labels (one per line, never two on one line)
# ----------------------------------------------------------------------

LABELS: Dict[str, Dict[str, str]] = {
    "ja": {"fact": "【事実】", "calc": "【計算】",
           "supported": "【仮説・裏づけあり】", "refuted": "【仮説・反証あり】",
           "unconfirmed": "【仮説・未確認】"},
    "en": {"fact": "【Fact】", "calc": "【Calculation】",
           "supported": "【Hypothesis: supported】", "refuted": "【Hypothesis: refuted】",
           "unconfirmed": "【Hypothesis: unconfirmed】"},
}
HYPOTHESIS_KEYS: Tuple[str, ...] = ("supported", "refuted", "unconfirmed")

# ----------------------------------------------------------------------
# headings (none contains a _REFERENCE_HEADINGS substring of
# report/finalization.py, nor matches claim_verifier._LIMITATIONS_BLOCK_RE)
# ----------------------------------------------------------------------

HEADINGS: Dict[str, Dict[str, str]] = {
    "ja": {"title": "考察 ― 計算と別の視点からの仮説",
           "key_points": "要点",
           "combined": "数値を突き合わせて分かること",
           "tension": "出典どうしの食い違い・章どうしの緊張",
           "gaps": "台帳に足りない点",
           "hypotheses": "別の視点からの仮説",
           "limits": "この章の範囲と限界"},
    "en": {"title": "Analysis: calculations and other-field hypotheses",
           "key_points": "Key points",
           "combined": "What the numbers show when combined",
           "tension": "Where the cited figures disagree",
           "gaps": "Gaps in the ledger",
           "hypotheses": "Hypotheses from other fields",
           "limits": "Scope and limits of this chapter"},
}
# the order of the ### sections in the chapter
SECTION_ORDER: Tuple[str, ...] = ("key_points", "combined", "tension", "gaps", "hypotheses", "limits")

# the chapter key when the plan has no numeric chapter id
FALLBACK_KEY: Dict[str, str] = {"ja": "考察", "en": "Analysis"}

# ----------------------------------------------------------------------
# the fixed introduction (the text between the ## heading and the first ###)
# ----------------------------------------------------------------------

INTRO: Dict[str, str] = {
    "ja": ("この章は本文とは別に、レポートの台帳（出典のある数値と記述）をプログラムが突き合わせた結果と、"
           "別の分野の視点から立てた仮説をまとめたものです。各行の先頭の印で、どの層の内容かを示します。\n"
           "- 【事実】出典に書かれている値・記述です（[n] が出典）。\n"
           "- 【計算】出典の値から、このツールのプログラムが決まった式で求めた値・数えた結果です"
           "（式・数え方を併記）。新しい事実の主張ではありません。\n"
           "- 【仮説・裏づけあり】【仮説・反証あり】【仮説・未確認】別の分野の視点から LLM が立てた仮説と、"
           "追加の検索で確かめた結果です。仮説は事実ではありません。"
           "「裏づけあり」も、整合する記述が1件見つかったという意味です。"),
    "en": ("Separate from the body, this chapter collects what the program found by cross-checking the "
           "report's ledger (sourced values and statements) and hypotheses proposed from the viewpoints of "
           "other fields. The mark at the start of each line shows its layer.\n"
           "- 【Fact】A value or statement written in a source ([n] is the source).\n"
           "- 【Calculation】A value this tool's program derived from source values with a fixed formula, "
           "or a count (the formula or the counting rule is shown). It is not a new factual claim.\n"
           "- 【Hypothesis: supported】【Hypothesis: refuted】【Hypothesis: unconfirmed】A hypothesis an LLM "
           "proposed from another field's viewpoint, and the result of checking it with an extra search. "
           "Hypotheses are not facts. \"Supported\" only means that one consistent passage was found."),
}

# ----------------------------------------------------------------------
# continuation lines (nested under a top line of the right layer)
# ----------------------------------------------------------------------

CONTINUATIONS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "ja": {"calc": ("式:", "条件:", "理由の候補（プログラムの判定、確かめていません）:", "数え方:"),
           "hypothesis": ("正しければ（LLM の見立て）:", "誤りと言える条件（LLM の見立て）:", "確かめ方:",
                          "確認結果:")},
    "en": {"calc": ("Formula:", "Conditions:", "Candidate reasons (the program's judgement, not checked):",
                    "How counted:"),
           "hypothesis": ("If true (the LLM's view):", "Wrong if (the LLM's view):", "How checked:",
                          "Result:")},
}
# index of each continuation in CONTINUATIONS[lang][...]
CALC_FORMULA, CALC_CONDITIONS, CALC_REASONS, CALC_COUNTED = 0, 1, 2, 3
HYP_IF_TRUE, HYP_DISCONFIRM, HYP_HOW, HYP_RESULT = 0, 1, 2, 3

# a nested 【計算】 line carries its formula (or counting rule) inline
INLINE_FORMULA: Dict[str, Tuple[str, str]] = {
    "ja": ("（式: ", "（数え方: "),
    "en": (" (formula: ", " (how counted: "),
}
INLINE_CLOSE: Dict[str, str] = {"ja": "）", "en": ")"}
# ... or, under a hypothesis, points to the same finding printed above
# (its formula is there): '（式は「<heading>」の項に記載）'
BACKREF: Dict[str, Tuple[str, str]] = {
    "ja": ("（式は「", "」の項に記載）"),
    "en": (" (formula under \u201c", "\u201d above)"),
}

# markers right after a nested label
MARKERS: Dict[str, Dict[str, str]] = {
    "ja": {"basis": "（もとにした台帳）", "found": "（確認で見つかった記述）"},
    "en": {"basis": "(basis in the ledger) ", "found": "(passage found by the check) "},
}
# quotation marks of a quoted statement or passage
QUOTES: Dict[str, Tuple[str, str]] = {"ja": ("「", "」"), "en": ("\u201c", "\u201d")}

# the words a 確認結果 line starts with (the verdict, as the record has it)
RESULT_WORDS: Dict[str, Dict[str, str]] = {
    "ja": {"supported": "裏づけあり", "refuted": "反証あり", "unconfirmed": "未確認"},
    "en": {"supported": "supported", "refuted": "refuted", "unconfirmed": "unconfirmed"},
}


def label_pattern(language: str) -> "re.Pattern[str]":
    """Every layer label of a language."""
    lang = "en" if language == "en" else "ja"
    return re.compile("|".join(re.escape(v) for v in LABELS[lang].values()))


def lang_of(language: str) -> str:
    return "en" if language == "en" else "ja"


# ----------------------------------------------------------------------
# inline text
# ----------------------------------------------------------------------

_MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_HTML_TAG = re.compile(r"<[^>]{0,200}>")
_MD_CHARS = re.compile(r"[*_#>|\[\]`]")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_inline(text: str, max_len: int) -> str:
    """Plain one-line text for the chapter: markdown links become their
    text, HTML tags and the markdown characters ``* _ # > | [ ] ` `` are
    removed, a lone ``<`` (an unclosed tag the HTML renderers would pass
    on) becomes ``＜``, control characters and whitespace (line breaks
    included) collapse to one space. A text longer than ``max_len`` (> 0)
    is cut with an ellipsis.

    No Unicode normalisation is applied here (a quoted passage keeps its
    full-width characters); callers that compare texts normalise first."""
    s = _CONTROL.sub(" ", str(text if text is not None else ""))
    s = _MD_LINK.sub(r"\1", s)
    s = _HTML_TAG.sub(" ", s)
    s = _MD_CHARS.sub("", s).replace("<", "＜")
    s = re.sub(r"\s+", " ", s).strip()
    if max_len and len(s) > max_len:
        s = s[:max(0, int(max_len) - 1)] + "…"
    return s


def lens_display(name: str) -> str:
    """'工学（ボトルネック）' -> '工学 ― ボトルネック' and
    'engineering (bottlenecks)' -> 'engineering, bottlenecks': no
    parentheses nested inside the （視点: …） of a hypothesis line."""
    s = str(name or "").strip()
    m = re.fullmatch(r"(.+?)（(.+)）", s)
    if m:
        return f"{m.group(1)} ― {m.group(2)}"
    m = re.fullmatch(r"(.+?)\s*\((.+)\)", s)
    if m:
        return f"{m.group(1)}, {m.group(2)}"
    return s


def section_headings(language: str) -> List[str]:
    lang = lang_of(language)
    return [HEADINGS[lang][k] for k in SECTION_ORDER]
