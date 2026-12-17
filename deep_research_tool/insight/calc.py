"""
Calculations of the insight pass (no LLM): the 【計算】 layer.

Every value is computed from the facts' ``base_value`` with a fixed rule
(stage C design §5.2-5.3), behind one comparability gate
(:func:`comparable`) that refuses what is not the same quantity: other
units or currencies (no FX), rates and indices, other scopes, other
period kinds, forecasts where actual values are needed, and growth
across sources. Every refusal is counted.

:func:`recompute` evaluates a stored calc again from its input facts by
dispatching on its ``rule`` (never by evaluating the formula string):
:func:`compute` itself takes every value from it, so a printed value and
its re-check cannot differ.

Formulas are ASCII (``/ * - ^ ( ) =``); labels, conditions and caveats
come in Japanese (``label``) and English (``label_en``).
"""

from __future__ import annotations

import math
import re
import unicodedata
from decimal import Decimal
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from ..chartkit import data_layer as dl
from ..chartkit import forms
from .models import LAYER_CALC, new_id, stable_key

# ----------------------------------------------------------------------
# tables
# ----------------------------------------------------------------------

REFUSAL_CODES: Tuple[str, ...] = ("unit", "currency", "rate", "scope", "period", "forecast",
                                  "aggregate", "source", "dimension", "per_unit", "value")

# currency bases parse_unit returns ('豪ドル' is its own base: never ドル)
CURRENCY_BASES = frozenset(("円", "ドル", "ユーロ", "ポンド", "元", "ウォン", "ルピー", "ペソ", "フラン",
                            "クローナ", "ルーブル", "レアル", "バーツ", "ルピア", "リンギット", "人民元"))
_CURRENCY_ENDINGS = ("円", "ドル", "ユーロ", "ポンド", "ウォン", "ルピー", "ペソ", "フラン", "クローナ",
                     "ルーブル", "レアル", "バーツ", "ルピア", "リンギット")

ANY = "*"
# whole scope -> the part scopes it contains (share only)
SCOPE_NESTING: Dict[str, Any] = {**forms._FLOW_CONTAINS,
                                 "世界": ANY, "全世界": ANY, "グローバル": ANY,
                                 "国内": ("日本",), "日本": ("国内",)}

# part metrics -> whole metrics (share, Σ parts vs the whole)
PART_WHOLE: Tuple[Tuple[frozenset, frozenset], ...] = (
    (frozenset({"売上高", "販売額", "出荷額"}), frozenset({"市場規模"})),
    (frozenset({"販売台数"}), frozenset({"販売台数"})),
    (frozenset({"生産量", "生産台数"}), frozenset({"生産量", "生産台数"})),
    (frozenset({"出荷量"}), frozenset({"出荷量"})),
    (frozenset({"利用者数", "契約数"}), frozenset({"利用者数", "契約数"})),
)
# a company's sales against a market size: the definitions may differ
_SALES_METRICS = frozenset({"売上高", "販売額", "出荷額"})
_STATED_SHARE = re.compile(r"シェア|占有率|構成比|share")

# (numerator, denominator, ratio name ja, ratio name en)
RATIO_TABLE: Tuple[Tuple[str, str, str, str], ...] = (
    ("営業利益", "売上高", "営業利益率", "operating margin"),
    ("経常利益", "売上高", "経常利益率", "ordinary profit margin"),
    ("純利益", "売上高", "純利益率", "net margin"),
    ("研究開発費", "売上高", "売上高研究開発費比率", "R&D-to-sales ratio"),
    ("設備投資", "売上高", "売上高設備投資比率", "capex-to-sales ratio"),
    ("輸出額", "生産額", "輸出比率", "export ratio"),
)

COUNT_UNITS = frozenset(("人", "世帯", "台", "件", "社", "店", "店舗", "戸", "契約", "回線", "施設"))
DENOMINATOR_METRICS = frozenset(("人口", "世帯数", "従業員数", "販売台数", "出荷台数", "契約数", "利用者数",
                                 "会員数", "店舗数"))
_GEO_DENOMINATORS = frozenset(("人口", "世帯数"))
# a geography's equivalents (アジア, 世界 and 北米 never equal 日本)
GEO_EQUIV: Dict[str, Tuple[str, ...]] = {
    "日本": ("日本", "国内", "全国"), "国内": ("日本", "国内", "全国"), "全国": ("日本", "国内", "全国"),
    "japan": ("日本", "国内", "全国", "japan"),
}

# thresholds
STATED_GAP_MIN = 0.015          # |stated - implied| (1.5 pt)
STATED_GAP_HIGH = 0.03
PERIOD_CONVENTION_TOL = 0.003   # n+1 reproduces the stated value within 0.3 pt
PACE_RATIO = 2.0
PACE_GAP_MIN = 0.05
SHARE_OVER = 1.05
SHARE_CHANGE_MIN = 0.02
MARGIN_CHANGE_MIN = 0.02
SPREAD_RATIO = 1.5
DEFAULT_SURPRISE = 0.5
PEER_SPREAD = 0.2               # a growth rate this far from its peers' median is fully surprising
_MAX_PAIRS_PER_GROUP = 4000

_BASIS_RANK = {dl.BASIS_PUBLISHED: 0, dl.BASIS_CONVERTED: 1, dl.BASIS_SECONDARY: 1}
_GROWTH_SUFFIX = re.compile(r"[\s・の]*(?:年平均)?(?:成長率|伸び率)$|[\s・の]*cagr$")
_STATED_GROWTH = re.compile(r"(?:年平均)?(?:成長率|伸び率)$|cagr$")
# a stated rate that is an annual rate (not the growth over the whole span)
_ANNUAL_RATE = re.compile(r"年平均|年率|cagr|annual")
_PER_UNIT_UNIT = re.compile(r"[/／]|当たり|あたり|(?<![a-z])per(?![a-z])")

# ----------------------------------------------------------------------
# wording (ja / en)
# ----------------------------------------------------------------------

CAVEATS: Dict[str, Tuple[str, str]] = {
    "definition": ("会社の売上高は市場の定義と一致しない場合があります",
                   "A company's sales may not match the market's definition"),
    "cross_source": ("別々の出典の値を組み合わせています", "Combines values from different sources"),
    "rate_source": ("計算に使った値は、記載された成長率とは別の出典です",
                    "The values used come from another source than the stated growth rate"),
    "pace_source": ("過去と見通しで出典が異なります", "The past and the outlook come from different sources"),
    "scope": ("範囲・定義が違う可能性があります", "The scope or definition may differ"),
}
# caveats that lower a finding's confidence (rank_findings)
DEFINITION_CAVEATS = frozenset(("definition", "scope"))


def fmt_sig(x: float, n: int = 3) -> str:
    """x with n significant digits, thousands separators, no exponent,
    no trailing zeros ('0.0851', '1.9', '12,300')."""
    x = float(x)
    if x == 0 or not math.isfinite(x):
        return "0" if x == 0 else str(x)
    digits = n - 1 - int(math.floor(math.log10(abs(x))))
    r = round(x, digits)
    if digits <= 0:
        return f"{int(round(r)):,}"
    s = f"{r:,.{digits}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def fmt_plain(x: float) -> str:
    """A source value as written: '432', '6.1', '1,520,000,000,000'."""
    x = float(x)
    if not math.isfinite(x):
        return str(x)
    if x == int(x) and abs(x) < 1e18:
        return f"{int(x):,}"
    s = f"{x:.12g}"
    if "e" in s or "E" in s:
        s = format(Decimal(s), "f")
    ip, _sep, fp = s.partition(".")
    neg = ip.startswith("-")
    ip = f"{int(ip.lstrip('-') or '0'):,}"
    return ("-" if neg else "") + ip + (("." + fp.rstrip("0")) if fp.rstrip("0") else "")


def fmt_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def fmt_pt(x: float, signed: bool = True) -> str:
    return f"{x * 100:+.1f} pt" if signed else f"{abs(x) * 100:.1f} pt"


def _per_unit_text(v: float, unit: str, lang: str) -> str:
    if lang == "ja":
        for f, word in ((1e12, "兆"), (1e8, "億"), (1e4, "万")):
            if abs(v) >= f:
                return f"約{fmt_sig(v / f)}{word}{unit}"
        return f"約{fmt_sig(v)}{unit}"
    return f"about {fmt_sig(v)} {unit}"


def display_value(value: Optional[float], unit: str, lang: str = "ja") -> str:
    """How a calc value is shown (3 significant digits)."""
    if value is None:
        return ""
    if unit == "%":
        return fmt_pct(value)
    if unit == "pt":
        return fmt_pt(value)
    if unit == "倍":
        return f"{fmt_sig(value)}倍" if lang == "ja" else f"{fmt_sig(value)}x"
    if unit in ("件", "年"):
        n = int(round(value))
        if lang == "ja":
            return f"{n}{unit}"
        return f"{n} " + ("items" if unit == "件" else "years")
    if "/" in unit:
        return _per_unit_text(value, unit, lang)
    return f"{fmt_sig(value)}{unit}" if lang == "ja" else f"{fmt_sig(value)} {unit}"


def year_text(y: Any, lang: str = "ja") -> str:
    return f"{y}年" if lang == "ja" else str(y)


def subject(f: Dict[str, Any], lang: str = "ja") -> str:
    """'A社の売上高' / 'sales of A社' (a market-level value: the metric)."""
    entity = str(f.get("entity") or "")
    metric = str(f.get("metric") or f.get("metric_key") or "")
    if lang == "ja":
        return f"{entity}の{metric}" if entity else metric
    return f"{metric} of {entity}" if entity else metric


def fact_text(f: Dict[str, Any], lang: str = "ja") -> str:
    """A fact's value as the source wrote it: '432億円'."""
    unit = str(f.get("unit") or "")
    sep = "" if lang == "ja" or unit in ("%", "") else " "
    return f"{fmt_plain(f.get('value'))}{sep}{unit}"


def chapter_phrase(sections: Sequence[str], lang: str = "ja") -> str:
    """'第2章' / 'chapter 2' of a fact's first chapter ('' when unknown)."""
    for sid in sections or []:
        s = str(sid)
        if not s or s.startswith("_"):
            continue
        if re.fullmatch(r"\d+(?:\.\d+)+", s):
            return f"{s}節" if lang == "ja" else f"section {s}"
        return (f"第{s}章" if s.isdigit() else f"「{s}」") if lang == "ja" else f"chapter {s}"
    return ""


def fact_sig(f: Dict[str, Any]) -> str:
    """The content identity of a fact (calc keys do not depend on ids)."""
    return "|".join(str(x) for x in (
        f.get("canonical_url"), f.get("entity_key"), f.get("metric_key"), f.get("period"),
        int(bool(f.get("forecast"))), int(bool(f.get("fiscal"))), f.get("span"),
        repr(float(f.get("base_value") or 0.0))))


# ----------------------------------------------------------------------
# predicates
# ----------------------------------------------------------------------

def _norm(text: Any) -> str:
    return unicodedata.normalize("NFKC", str(text or "")).lower()


def is_currency(base_unit: str) -> bool:
    b = str(base_unit or "")
    return b in CURRENCY_BASES or (len(b) > 1 and b.endswith(_CURRENCY_ENDINGS))


def is_rate(f: Dict[str, Any]) -> bool:
    """A rate, a share, a price, a per-unit value or an index: its values
    do not add up and have no CAGR."""
    unit = _norm(f.get("unit"))
    base = str(f.get("base_unit") or "")
    if base == "%" or unit[:1].isdigit() or "=" in unit or "=" in base:
        return True
    if forms._FLOW_RATE_UNIT.search(unit) or forms._FLOW_RATE_UNIT.search(base):
        return True
    return bool(forms._FLOW_RATE_METRIC.search(_norm(f.get("base_metric"))))


def is_per_unit_unit(f: Dict[str, Any]) -> bool:
    unit = _norm(f.get("unit"))
    return bool(dl._PER_POP.search(unit) or _PER_UNIT_UNIT.search(unit))


def scope_tags(scope: str) -> Tuple[str, List[str]]:
    """(segment in ［］, scope tags) of a fact's scope string."""
    s = str(scope or "")
    if "｜" in s:
        seg, tags = s.split("｜", 1)
    elif s.startswith("［"):
        seg, tags = s, ""
    else:
        seg, tags = "", s
    return seg, [t for t in tags.split("・") if t]


def scope_without(scope: str, tag: str) -> str:
    seg, tags = scope_tags(scope)
    rest = "・".join(t for t in tags if t != tag)
    if seg:
        return seg + ("｜" + rest if rest else "")
    return rest


def is_stated_growth(f: Dict[str, Any]) -> bool:
    """A growth rate the source states (CAGR, 年平均成長率), in %."""
    if f.get("base_unit") != "%":
        return False
    _seg, tags = scope_tags(f.get("scope") or "")
    return "年平均" in tags or bool(_STATED_GROWTH.search(_norm(f.get("base_metric"))))


def is_stated_cagr(f: Dict[str, Any]) -> bool:
    """A stated growth rate that is an annual rate: one year long, or named
    so (年平均, 年率, CAGR). '売上高 成長率' over 2019-2024 may be the growth
    over the whole span: it is never compared with a CAGR."""
    if not is_stated_growth(f):
        return False
    span = f.get("span")
    try:
        if isinstance(span, (list, tuple)) and len(span) == 2 and int(span[1]) - int(span[0]) == 1:
            return True
    except (TypeError, ValueError):
        return False
    _seg, tags = scope_tags(f.get("scope") or "")
    names = " ".join(_norm(f.get(k)) for k in ("base_metric", "metric_key", "metric"))
    return "年平均" in tags or bool(_ANNUAL_RATE.search(names))


def growth_base_key(metric_key: str) -> str:
    """The level metric a stated growth rate is about: '市場規模 年平均成長率'
    -> '市場規模', '売上高｜年平均' -> '売上高' ('' when it names none)."""
    base, _q = forms.split_metric_key(metric_key)
    return _GROWTH_SUFFIX.sub("", _norm(base)).strip(" ・の")


def growth_target(f: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """(level base metric, level scope) a stated growth rate is about:
    '国内市場規模 年平均成長率' -> ('市場規模', '国内') — the data layer keeps
    such a compound metric whole, so its level part is keyed again. The
    metric is '' when the rate names none; None when the rate's own scope
    and the one in its metric name differ."""
    scope = scope_without(f.get("scope") or "", "年平均")
    raw = growth_base_key(f.get("metric_key") or "")
    if not raw:
        return "", scope
    base, qualifier = forms.split_metric_key(dl.metric_key(raw) or raw)
    inner = qualifier[1:] if qualifier.startswith("｜") else qualifier
    if inner and scope and inner != scope:
        return None
    return base, (scope or inner)


def _is_aggregate(f: Dict[str, Any]) -> bool:
    from .facts import AGGREGATE_ENTITY
    return f.get("entity_key") == AGGREGATE_ENTITY or forms.is_aggregate_label(f.get("entity") or "")


_WHOLE_NAME = re.compile(r"^(?:合計|総計|総数|全体|計|total|all)$|市場$|market$")


def is_whole(f: Dict[str, Any]) -> bool:
    """A value that can be the whole of a share: a market size, the
    aggregate of a market-level value, a total row."""
    from .facts import AGGREGATE_ENTITY
    if f.get("entity_key") == AGGREGATE_ENTITY or f.get("base_metric") == "市場規模":
        return True
    name = _norm(f.get("entity") or "").strip()
    return bool(_WHOLE_NAME.search(name) or forms._WHOLE_ROW.search(name))


def _scope_nested(whole_scope: str, part_scope: str) -> bool:
    if whole_scope == part_scope:
        return True
    seg_w, tags_w = scope_tags(whole_scope)
    seg_p, tags_p = scope_tags(part_scope)
    if seg_w != seg_p or len(tags_w) != 1 or len(tags_p) > 1:
        return False
    inside = SCOPE_NESTING.get(tags_w[0])
    if inside == ANY:
        return True
    return bool(tags_p) and tags_p[0] in (inside or ())


def _basis_rank(f: Dict[str, Any]) -> int:
    return _BASIS_RANK.get(f.get("basis"), 9)


def _published(f: Dict[str, Any]) -> int:
    """YYYYMMDD of a fact's publication date (0 when unknown)."""
    m = re.match(r"\s*((?:19|20)\d{2})(?:[-/.](\d{1,2}))?(?:[-/.](\d{1,2}))?", str(f.get("published_date") or ""))
    if not m:
        return 0
    return int(m.group(1)) * 10000 + int(m.group(2) or 0) * 100 + int(m.group(3) or 0)


def _best(facts: Iterable[Dict[str, Any]], prefer_url: str = "") -> Optional[Dict[str, Any]]:
    """The value to use of several: the preferred page's, a published
    source's, the most recently published, the most important."""
    items = list(facts)
    if not items:
        return None
    return min(items, key=lambda f: (0 if prefer_url and f.get("canonical_url") == prefer_url else 1,
                                     _basis_rank(f), -_published(f), -float(f.get("importance") or 0.0),
                                     str(f.get("canonical_url") or ""), str(f.get("id") or "")))


def _differ(a: float, b: float) -> bool:
    return abs(a - b) > 0.005 * max(abs(a), abs(b), 1e-300)


def disputed_note(chosen: Dict[str, Any], members: Iterable[Dict[str, Any]]) -> Optional[Tuple[str, str]]:
    """(ja, en) of a caveat saying that the sources disagree on the value a
    calculation uses, and which one it uses; None when they agree."""
    values: List[Dict[str, Any]] = []
    for f in sorted(members, key=lambda f: (float(f["base_value"]), str(f.get("id") or ""))):
        if all(_differ(float(f["base_value"]), float(v["base_value"])) for v in values):
            values.append(f)
    if len(values) < 2:
        return None
    year = chosen.get("year")
    ja = "・".join(fact_text(v) for v in values)
    en = ", ".join(fact_text(v, "en") for v in values)
    return (f"{subject(chosen)}（{year}年）は出典によって {ja} と異なります。ここでは {fact_text(chosen)} で計算しました",
            f"Sources disagree on {subject(chosen, 'en')} ({year}): {en}; {fact_text(chosen, 'en')} is used here")


def add_caveat(calc: Dict[str, Any], code: str, texts: Tuple[str, str]) -> None:
    """A caveat written for this calculation (not from CAVEATS)."""
    if code in (calc.get("caveat_codes") or []):
        return
    calc.setdefault("caveat_codes", []).append(code)
    calc.setdefault("caveats", []).append(texts[0])
    calc.setdefault("caveats_en", []).append(texts[1])


def fmt_operands(op: Callable[..., float], result: float, *values: float) -> List[str]:
    """The inputs of a formula as printed: 3 significant digits, more when
    the printed inputs would not give the printed result; a negative input
    after the first in parentheses ('0.145 - (-0.0286)')."""
    shown = fmt_sig(result)
    n = 3
    for n in range(3, 9):
        try:
            rounded = [float(fmt_sig(v, n).replace(",", "")) for v in values]
            if fmt_sig(op(*rounded)) == shown:
                break
        except (ValueError, ZeroDivisionError, OverflowError):
            continue
    texts = [fmt_sig(v, n) for v in values]
    return [t if i == 0 or not t.startswith("-") else f"({t})" for i, t in enumerate(texts)]


# ----------------------------------------------------------------------
# the comparability gate
# ----------------------------------------------------------------------

_DIRECT_PERCENT = frozenset(("stated_vs_implied", "pace", "discrepancy"))
_SAME_YEAR = frozenset(("share", "sum_vs_total", "share_change", "ratio", "per_unit"))
_BOTH_ACTUAL = _SAME_YEAR
_NO_RATES = frozenset(("growth", "share", "sum_vs_total", "share_change", "ratio", "per_unit",
                       "numeric_tension"))
_OWN_SCOPE_RULE = frozenset(("share", "sum_vs_total", "share_change", "per_unit"))
_PART_RULES = frozenset(("share", "sum_vs_total", "share_change"))


def _per_unit_refusal(num: Dict[str, Any], den: Dict[str, Any]) -> Optional[str]:
    if is_per_unit_unit(num) or is_per_unit_unit(den):
        return "per_unit"
    if den.get("base_unit") not in COUNT_UNITS or den.get("base_metric") not in DENOMINATOR_METRICS:
        return "dimension"
    if num.get("base_unit") in COUNT_UNITS:
        return "dimension"
    return None


def comparable(a: Dict[str, Any], b: Dict[str, Any], rule: str) -> Optional[str]:
    """None when ``a`` and ``b`` may be combined by ``rule``, else the
    refusal code. growth: a = start, b = end; share family: a = part,
    b = whole; ratio / per_unit: a = numerator, b = denominator."""
    ua, ub = str(a.get("base_unit") or ""), str(b.get("base_unit") or "")
    if rule == "per_unit":
        code = _per_unit_refusal(a, b)
        if code:
            return code
    elif ua != ub:
        return "currency" if is_currency(ua) and is_currency(ub) else "unit"
    if rule == "discrepancy":
        # the same cell told by two sources: fiscal / calendar and actual /
        # forecast differences are explanations, not refusals
        if str(a.get("scope") or "") != str(b.get("scope") or ""):
            return "scope"
        if a.get("granularity") != b.get("granularity") or a.get("period") != b.get("period") \
                or not a.get("period") or a.get("span") != b.get("span"):
            return "period"
        return None
    if rule in _NO_RATES:
        if rule == "per_unit":
            if is_rate(a) or (b.get("base_unit") == "%"):
                return "rate"
        elif is_rate(a) or is_rate(b):
            return "rate"
    if rule not in _OWN_SCOPE_RULE and str(a.get("scope") or "") != str(b.get("scope") or ""):
        return "scope"
    # period: annual values of the same kind of year
    if a.get("granularity") != dl.GRAN_ANNUAL or b.get("granularity") != dl.GRAN_ANNUAL:
        return "period"
    if bool(a.get("fiscal")) != bool(b.get("fiscal")):
        return "period"
    if a.get("year") is None or b.get("year") is None:
        return "period"
    if rule not in _DIRECT_PERCENT and (a.get("span") or b.get("span")):
        # a value over a year range (stated growth rates excepted)
        return "period"
    if rule == "growth" and int(a["year"]) >= int(b["year"]):
        return "period"
    if rule in _SAME_YEAR and int(a["year"]) != int(b["year"]):
        return "period"
    # forecasts
    if rule in _BOTH_ACTUAL and (a.get("forecast") or b.get("forecast")):
        return "forecast"
    if rule == "growth" and a.get("forecast"):
        return "forecast"
    # aggregates are only ever the whole of a share
    if rule in _PART_RULES and (_is_aggregate(a) or is_whole(a)):
        return "aggregate"
    if rule == "growth" and a.get("canonical_url") != b.get("canonical_url"):
        return "source"
    return None


# ----------------------------------------------------------------------
# pure value functions (compute and recompute share them)
# ----------------------------------------------------------------------

def _cagr(start: float, end: float, n: float) -> float:
    if n is None or n <= 0 or start is None or end is None or start <= 0 or end <= 0:
        raise ValueError("no growth")
    return (end / start) ** (1.0 / n) - 1.0


def _base(fb: Dict[str, Dict[str, Any]], fid: str) -> float:
    return float(fb[fid]["base_value"])


def _year(fb: Dict[str, Dict[str, Any]], fid: str) -> int:
    return int(fb[fid]["year"])


def _growth_of(fb: Dict[str, Dict[str, Any]], ids: Sequence[str]) -> float:
    """A growth from two level facts (start, end), or a stated rate (one
    fact, in %)."""
    if len(ids) == 1:
        return _base(fb, ids[0]) / 100.0
    s, e = ids
    return _cagr(_base(fb, s), _base(fb, e), _year(fb, e) - _year(fb, s))


def recompute(calc: Dict[str, Any], facts_by_id: Dict[str, Dict[str, Any]]) -> Optional[float]:
    """The calc's value again, from its input facts (None when an input
    is missing or the rule does not apply any more). Dispatches on
    ``rule`` / ``args.op``; never evaluates the formula text."""
    rule = str(calc.get("rule") or "")
    args = calc.get("args") or {}
    op = args.get("op")
    ids = [str(i) for i in calc.get("inputs") or []]
    fb = facts_by_id or {}
    try:
        if rule == "count":
            value = float(args["count"])
        elif rule == "growth":
            s, e = ids
            value = _cagr(_base(fb, s), _base(fb, e), _year(fb, e) - _year(fb, s))
        elif rule == "stated_vs_implied":
            st, s, e = ids
            value = _base(fb, st) / 100.0 - _cagr(_base(fb, s), _base(fb, e), _year(fb, e) - _year(fb, s))
        elif rule == "growth_gap":
            if op == "diff":
                value = _growth_of(fb, args["a"]) - _growth_of(fb, args["b"])
            else:
                value = _growth_of(fb, args["fc"]) / _growth_of(fb, args["hist"])
        elif rule == "share":
            part, whole = ids
            value = _base(fb, part) / _base(fb, whole)
        elif rule == "sum_vs_total":
            whole, parts = ids[0], ids[1:]
            if not parts:
                return None
            total = 0.0
            for p in parts:
                total += _base(fb, p)
            value = total / _base(fb, whole)
        elif rule == "share_change":
            p0, w0, p1, w1 = ids
            value = _base(fb, p1) / _base(fb, w1) - _base(fb, p0) / _base(fb, w0)
        elif rule == "ratio":
            if op == "change":
                n0, d0, n1, d1 = ids
                value = _base(fb, n1) / _base(fb, d1) - _base(fb, n0) / _base(fb, d0)
            else:
                num, den = ids
                value = _base(fb, num) / _base(fb, den)
        elif rule == "per_unit":
            if op == "spread":
                nh, dh, nl, dlo = ids
                value = (_base(fb, nh) / _base(fb, dh)) / (_base(fb, nl) / _base(fb, dlo))
            else:
                num, den = ids
                value = _base(fb, num) / _base(fb, den)
        elif rule == "rel_diff":
            lo, hi = ids
            a, b = _base(fb, lo), _base(fb, hi)
            if op == "pt":
                value = (b - a) / 100.0
            else:
                value = (b - a) / max(abs(a), abs(b))
        else:
            return None
    except (TypeError, ValueError, KeyError, IndexError, ZeroDivisionError, OverflowError):
        return None
    if isinstance(value, complex) or not math.isfinite(value):
        return None
    return value


# ----------------------------------------------------------------------
# calc and finding records
# ----------------------------------------------------------------------

def _sections_of(facts: Iterable[Dict[str, Any]]) -> List[str]:
    from .facts import section_rank_key
    out: List[str] = []
    for f in facts:
        for s in f.get("sections") or []:
            if s not in out:
                out.append(str(s))
    return sorted(out, key=section_rank_key)


def new_calc(rule: str, inputs: Sequence[Dict[str, Any]], *, unit: str, label: Tuple[str, str],
             formula: Callable[[float], str], op: Optional[str] = None,
             args: Optional[Dict[str, Any]] = None, conditions: Sequence[Tuple[str, str]] = (),
             caveats: Sequence[str] = (), method: Tuple[str, str] = ("", ""),
             key_extra: Sequence[Any] = ()) -> Optional[Dict[str, Any]]:
    """One calc record (no id yet), its value from :func:`recompute`;
    None when the value cannot be computed. ``formula(value)`` writes the
    ASCII formula; ``label`` / ``conditions`` / ``method`` are (ja, en)."""
    a = dict(args or {})
    if op:
        a["op"] = op
    fb = {str(f["id"]): f for f in inputs if f.get("id")}
    calc: Dict[str, Any] = {
        "id": "", "layer": LAYER_CALC,
        "key": stable_key(rule, op or "", *[fact_sig(f) for f in inputs], *key_extra),
        "rule": rule, "label": label[0], "label_en": label[1],
        "value": None, "unit": unit, "display": "", "display_en": "", "formula": "",
        "args": a, "inputs": [str(f["id"]) for f in inputs],
        "conditions": [c[0] for c in conditions if c[0]], "conditions_en": [c[1] for c in conditions if c[1]],
        "caveats": [CAVEATS[c][0] for c in caveats], "caveats_en": [CAVEATS[c][1] for c in caveats],
        "caveat_codes": list(caveats),
        "includes_forecast": any(bool(f.get("forecast")) for f in inputs),
        "same_source": len({f.get("canonical_url") for f in inputs}) <= 1,
        "sections": _sections_of(inputs), "in_body": False,
        "method": method[0], "method_en": method[1],
    }
    value = recompute(calc, fb)
    if value is None:
        return None
    calc["value"] = value
    calc["display"] = display_value(value, unit, "ja")
    calc["display_en"] = display_value(value, unit, "en")
    calc["formula"] = formula(value)
    return calc


def new_finding(kind: str, *, title: Tuple[str, str], calcs: Sequence[Dict[str, Any]] = (),
                facts: Sequence[Dict[str, Any]] = (), statements: Sequence[str] = (),
                quotes: Sequence[Dict[str, Any]] = (), explanations: Sequence[Dict[str, str]] = (),
                severity: str = "medium", surprise: Optional[float] = None,
                lens_hint: Optional[str] = None, cross_chapter: Optional[bool] = None,
                key_extra: Sequence[Any] = ()) -> Dict[str, Any]:
    """One finding (no id, no interest yet). ``calcs`` are calc records
    (their ids may still be empty: :func:`link_finding_calcs`)."""
    fact_ids: List[str] = []
    for f in facts:
        if str(f["id"]) not in fact_ids:
            fact_ids.append(str(f["id"]))
    sections = _sections_of(list(facts) + [{"sections": [q.get("section")]} for q in quotes
                                            if q.get("section")])
    if cross_chapter is None:
        per_input = [set(f.get("sections") or []) for f in facts] + \
            [{q.get("section")} for q in quotes if q.get("section")]
        cross_chapter = len(sections) >= 2 and not set.intersection(*per_input) if per_input else False
    caveats: List[str] = []
    for c in calcs:
        for code in c.get("caveat_codes") or []:
            if code not in caveats:
                caveats.append(code)
    entities: List[str] = []
    for f in facts:
        e = str(f.get("entity") or "")
        if e and e not in entities:
            entities.append(e)
    key_parts = sorted(c["key"] for c in calcs) or sorted(fact_sig(f) for f in facts)
    return {
        "id": "", "layer": LAYER_CALC,
        "key": stable_key(kind, *key_parts, *[q.get("text", "") for q in quotes], *key_extra),
        "kind": kind, "title": title[0], "title_en": title[1],
        "facts": fact_ids, "statements": list(statements), "calcs": [],
        "quotes": [dict(q) for q in quotes],
        "explanations": [dict(e) for e in explanations],
        "severity": severity,
        "surprise": float(DEFAULT_SURPRISE if surprise is None else max(0.0, min(1.0, surprise))),
        "weight": 0.0, "confidence": 0.0, "interest": 0.0,
        "sections": sections, "cross_chapter": bool(cross_chapter), "uncombined": False,
        "lens_hint": lens_hint,
        "caveat_codes": caveats, "entities": entities,
        "values_shown": [c.get("display") for c in calcs[:1] if c.get("display")],
        "_calc_objs": list(calcs),
    }


def link_finding_calcs(findings: Iterable[Dict[str, Any]]) -> None:
    """Fill each finding's ``calcs`` with the ids of its calc records."""
    for fnd in findings:
        objs = fnd.pop("_calc_objs", None)
        if objs is not None:
            fnd["calcs"] = [str(c["id"]) for c in objs if c.get("id")]


def assign_calc_ids(calcs: List[Dict[str, Any]], start: int = 1) -> List[Dict[str, Any]]:
    """Sort by key and number k001.. (from ``start``)."""
    calcs.sort(key=lambda c: c["key"])
    for n, c in enumerate(calcs, start):
        c["id"] = new_id("k", n)
    return calcs


# ----------------------------------------------------------------------
# the rules
# ----------------------------------------------------------------------

def _scope_condition(f: Dict[str, Any]) -> Tuple[str, str]:
    scope = str(f.get("scope") or "")
    name = forms.qualifier_name(("｜" + scope) if scope and not scope.startswith("［") else scope)
    return (f"同じ範囲（{name}）", f"same scope ({name})") if name else ("", "")


def _unit_conditions(a: Dict[str, Any], b: Dict[str, Any]) -> Tuple[List[Tuple[str, str]], str, str]:
    """(conditions, a as written, b in a's display unit)."""
    a_txt = fmt_plain(a["value"])
    if a.get("unit") == b.get("unit") and float(a.get("factor") or 1) == float(b.get("factor") or 1):
        return [(f"同じ単位（{a.get('unit')}）", f"same unit ({a.get('unit')})")], a_txt, fmt_plain(b["value"])
    conv = float(b["base_value"]) / float(a.get("factor") or 1.0)
    b_txt = fmt_plain(float(f"{conv:.10g}"))
    text = f"{fact_text(b)} = {b_txt}{a.get('unit')}"
    return [(f"{text}（単位の換算のみ）", f"{text} (unit conversion only)")], a_txt, b_txt


def make_growth_calc(s: Dict[str, Any], e: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """CAGR (前年比 when n = 1) of one source's start and end values."""
    n = int(e["year"]) - int(s["year"])
    fc_end = bool(e.get("forecast"))
    conds, a_txt, b_txt = _unit_conditions(s, e)
    y0, y1 = s["year"], e["year"]
    if n == 1:
        label = (f"{subject(s)}の前年比（{y0}→{y1}年）", f"Year-on-year change of {subject(s, 'en')} ({y0}→{y1})")
    else:
        label = (f"{subject(s)}の年平均成長率（{y0}→{y1}年、{n}年）",
                 f"CAGR of {subject(s, 'en')} ({y0}→{y1}, {n} years)")
    if fc_end:
        label = (label[0] + "（終点は見通し値）", label[1] + " (end value is a forecast)")
    kind = (("同じ出典", "same source"),
            ("始点は実績値、終点は見通し値", "start actual, end forecast") if fc_end
            else ("年次の実績値", "annual actual values"))
    conditions = list(kind) + conds + [_scope_condition(s)]

    def formula(v: float) -> str:
        if n == 1:
            return f"{b_txt} / {a_txt} - 1 = {fmt_sig(v)}"
        return f"({b_txt} / {a_txt})^(1/{n}) - 1 = {fmt_sig(v)}"
    return new_calc("growth", [s, e], unit="%", label=label, formula=formula,
                    args={"start": float(s["base_value"]), "end": float(e["base_value"]), "n": n},
                    conditions=conditions)


class _Ctx:
    """State of one compute() run."""

    def __init__(self, facts: List[Dict[str, Any]], current_year: int):
        self.current_year = int(current_year)
        # views: a value dated after this year is a forecast whatever the
        # extraction said; the stored facts are never changed
        self.facts = [self._view(f) for f in facts if isinstance(f, dict) and f.get("id")]
        self.by_id = {f["id"]: f for f in self.facts}
        self.refusals: Dict[str, int] = {}
        self._pairs_seen: set = set()
        self.calcs: Dict[str, Dict[str, Any]] = {}
        self.findings: List[Dict[str, Any]] = []
        self.growth: Dict[Tuple[Any, ...], Dict[str, Dict[str, Any]]] = {}

    def _view(self, f: Dict[str, Any]) -> Dict[str, Any]:
        y = f.get("year")
        if not f.get("forecast") and isinstance(y, int) and y > self.current_year:
            return dict(f, forecast=True)
        return f

    def check(self, a: Dict[str, Any], b: Dict[str, Any], rule: str) -> Optional[str]:
        code = comparable(a, b, rule)
        if code:
            key = (rule, a.get("id"), b.get("id"))
            if key not in self._pairs_seen:
                self._pairs_seen.add(key)
                self.refusals[code] = self.refusals.get(code, 0) + 1
        return code

    def refuse(self, code: str) -> None:
        self.refusals[code] = self.refusals.get(code, 0) + 1

    def add(self, calc: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if calc is None:
            return None
        return self.calcs.setdefault(calc["key"], calc)

    def find(self, finding: Dict[str, Any]) -> None:
        if all(f["key"] != finding["key"] for f in self.findings):
            self.findings.append(finding)


def _level_ok(f: Dict[str, Any]) -> bool:
    return (f.get("granularity") == dl.GRAN_ANNUAL and f.get("year") is not None
            and not f.get("span") and not is_stated_growth(f))


def _growth(ctx: _Ctx) -> None:
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for f in ctx.facts:
        if _level_ok(f):
            groups.setdefault((f["entity_key"], f["base_metric"]), []).append(f)
    for gkey in sorted(groups):
        members = sorted(groups[gkey], key=lambda f: (f["year"], f["id"]))
        # pairs that pass the gate, per (scope, unit, fiscal, source)
        series: Dict[Tuple[Any, ...], List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {}
        tried = 0
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                if a["year"] >= b["year"]:
                    continue
                tried += 1
                if tried > _MAX_PAIRS_PER_GROUP:
                    break
                if ctx.check(a, b, "growth"):
                    continue
                if a["base_value"] <= 0 or b["base_value"] <= 0:
                    ctx.refuse("value")
                    continue
                skey = (a["scope"], a["base_unit"], bool(a["fiscal"]), a["canonical_url"])
                series.setdefault(skey, []).append((a, b))
        # per (scope, unit, fiscal): the best source for the actual pair and
        # for the forecast pair
        best_actual: Dict[Tuple[Any, ...], Tuple[Any, ...]] = {}
        best_fc: Dict[Tuple[Any, ...], Tuple[Any, ...]] = {}
        for skey in sorted(series, key=str):
            pairs = series[skey]
            fine = skey[:3]
            actual = [(a, b) for a, b in pairs if not b["forecast"]]
            if actual:
                s = min((a for a, _b in actual), key=lambda f: f["year"])
                e = max((b for _a, b in actual), key=lambda f: f["year"])
                if s["year"] < e["year"] and not ctx.check(s, e, "growth"):
                    rank = (-(e["year"] - s["year"]), min(_basis_rank(s), _basis_rank(e)),
                            -max(s["importance"], e["importance"]), skey[3])
                    if fine not in best_actual or rank < best_actual[fine][0]:
                        best_actual[fine] = (rank, s, e)
            fc_pairs = [(a, b) for a, b in pairs if b["forecast"]]
            if fc_pairs:
                actual_years = [f for f in ctx.facts if f["canonical_url"] == skey[3]
                                and (f["entity_key"], f["base_metric"]) == gkey and _level_ok(f)
                                and not f["forecast"] and f["scope"] == skey[0]
                                and f["base_unit"] == skey[1] and bool(f["fiscal"]) == skey[2]]
                if actual_years:
                    s = max(actual_years, key=lambda f: (f["year"], f["id"]))
                    e = max((b for _a, b in fc_pairs), key=lambda f: (f["year"], f["id"]))
                    if s["year"] < e["year"] and not ctx.check(s, e, "growth") \
                            and s["base_value"] > 0 and e["base_value"] > 0:
                        rank = (-(e["year"] - s["year"]), min(_basis_rank(s), _basis_rank(e)),
                                -max(s["importance"], e["importance"]), skey[3])
                        if fine not in best_fc or rank < best_fc[fine][0]:
                            best_fc[fine] = (rank, s, e)
        for fine in sorted(set(best_actual) | set(best_fc), key=str):
            slot = ctx.growth.setdefault((gkey[0], gkey[1]) + tuple(fine), {})
            for which, table in (("hist", best_actual), ("fc", best_fc)):
                if fine not in table:
                    continue
                _rank, s, e = table[fine]
                calc = ctx.add(make_growth_calc(s, e))
                if calc is None:
                    continue
                slot[which] = calc
                ctx.find(new_finding("growth", title=(f"{calc['label']}: {calc['display']}",
                                                      f"{calc['label_en']}: {calc['display_en']}"),
                                     calcs=[calc], facts=[s, e], lens_hint="history"))


def _growth_peers(ctx: _Ctx) -> None:
    """A growth rate set against the same metric's rates of other entities
    over the same years: the further it is from their median, the more
    surprising (so the clearest contrast ranks first, not a hash)."""
    groups: Dict[Tuple[Any, ...], List[Tuple[Dict[str, Any], float, str]]] = {}
    for fnd in ctx.findings:
        if fnd.get("kind") != "growth" or not fnd.get("_calc_objs"):
            continue
        calc = fnd["_calc_objs"][0]
        s, e = (ctx.by_id[i] for i in calc["inputs"])
        key = (s["base_metric"], s["scope"], s["base_unit"], bool(s["fiscal"]), int(s["year"]), int(e["year"]),
               bool(e["forecast"]))
        groups.setdefault(key, []).append((fnd, float(calc["value"]), str(s["entity_key"])))
    for members in groups.values():
        if len({m[2] for m in members}) < 2:
            continue
        values = sorted(m[1] for m in members)
        n = len(values)
        mid = values[n // 2] if n % 2 else (values[n // 2 - 1] + values[n // 2]) / 2.0
        for fnd, value, _entity in members:
            fnd["surprise"] = round(min(1.0, DEFAULT_SURPRISE + abs(value - mid) / PEER_SPREAD), 6)


def _stated_vs_implied(ctx: _Ctx) -> None:
    for st in sorted((f for f in ctx.facts if is_stated_cagr(f) and f.get("span")),
                     key=lambda f: f["id"]):
        y0, y1 = int(st["span"][0]), int(st["span"][1])
        n = y1 - y0
        if n < 1:
            continue
        target = growth_target(st)
        if target is None:
            continue
        gbase, scope = target
        levels = [f for f in ctx.facts
                  if f["entity_key"] == st["entity_key"] and _level_ok(f) and f["base_unit"] != "%"
                  and f["scope"] == scope and f["year"] in (y0, y1)
                  and bool(f["fiscal"]) == bool(st["fiscal"])
                  and (f["base_metric"] == gbase if gbase else True)]
        if not gbase:
            # the rate names no metric: only an unambiguous level metric that
            # the rate's own source sentence names
            bases = sorted({f["base_metric"] for f in levels})
            if len(bases) != 1:
                continue
            said = _norm(st.get("raw_text"))
            names = {_norm(f.get(k)) for f in levels for k in ("base_metric", "metric") if f.get(k)}
            if not any(n and n in said for n in names):
                continue
        by_source: Dict[str, Dict[int, Dict[str, Any]]] = {}
        for f in sorted(levels, key=lambda f: (bool(f["forecast"]), f["id"])):
            by_source.setdefault(f["canonical_url"], {}).setdefault(int(f["year"]), f)
        usable = []
        for url in sorted(by_source):
            years = by_source[url]
            if y0 in years and y1 in years:
                v0, v1 = years[y0], years[y1]
                if ctx.check(v0, v1, "growth"):
                    continue
                if v0["base_value"] <= 0 or v1["base_value"] <= 0:
                    ctx.refuse("value")
                    continue
                usable.append((url, v0, v1))
        if not usable:
            continue
        own = [u for u in usable if u[0] == st["canonical_url"]]
        if own:
            _url, v0, v1 = own[0]
            caveats: List[str] = []
        else:
            _url, v0, v1 = min(usable, key=lambda u: (min(_basis_rank(u[1]), _basis_rank(u[2])),
                                                     -max(u[1]["importance"], u[2]["importance"]), u[0]))
            caveats = ["rate_source"]
        implied_calc = ctx.add(make_growth_calc(v0, v1))
        if implied_calc is None:
            continue
        stated = float(st["base_value"]) / 100.0
        implied = implied_calc["value"]
        if abs(stated - implied) < STATED_GAP_MIN:
            continue
        conds, a_txt, b_txt = _unit_conditions(v0, v1)
        stated_txt = fmt_sig(stated)

        def formula(v: float, a_txt=a_txt, b_txt=b_txt, stated_txt=stated_txt, n=n) -> str:
            inner = f"{b_txt} / {a_txt} - 1" if n == 1 else f"({b_txt} / {a_txt})^(1/{n}) - 1"
            return f"{stated_txt} - ({inner}) = {fmt_sig(v)}"
        diff_calc = ctx.add(new_calc(
            "stated_vs_implied", [st, v0, v1], unit="pt",
            label=(f"{subject(v0)}の記載の年平均成長率と、{y0}年・{y1}年の値から計算した年平均成長率の差",
                   f"Stated CAGR of {subject(v0, 'en')} minus the CAGR computed from its {y0} and {y1} values"),
            formula=formula, caveats=caveats,
            conditions=[(f"同じ期間（{y0}→{y1}年）", f"same period ({y0}→{y1})")] + conds))
        if diff_calc is None:
            continue
        diff = diff_calc["value"]
        explanations = []
        try:
            alt = _cagr(v0["base_value"], v1["base_value"], n + 1)
            if abs(alt - stated) <= PERIOD_CONVENTION_TOL:
                explanations.append({"code": "period_count_convention",
                                     "text": "期間の年数の数え方の違い（始点の年も数えると記載の値に近い）",
                                     "text_en": "a different count of the years (counting the start year too "
                                                "comes close to the stated value)"})
        except ValueError:
            pass
        if v1.get("forecast"):
            explanations.append({"code": "forecast_end", "text": "終点が見通し値",
                                 "text_en": "the end value is a forecast"})
        title = (f"{subject(v0)}の年平均成長率は、記載では {fmt_pct(stated)}、{y0}年と{y1}年の値から計算すると "
                 f"{fmt_pct(implied)}（差 {fmt_pt(diff, signed=False)}）",
                 f"The stated CAGR of {subject(v0, 'en')} is {fmt_pct(stated)}; computed from its {y0} and "
                 f"{y1} values it is {fmt_pct(implied)} ({fmt_pt(diff, signed=False)} apart)")
        ctx.find(new_finding("stated_vs_implied", title=title, calcs=[diff_calc, implied_calc],
                             facts=[st, v0, v1], explanations=explanations,
                             severity="high" if abs(diff) >= STATED_GAP_HIGH else "medium",
                             surprise=min(1.0, abs(diff) / 0.04), lens_hint="base_rate"))


def _pace(ctx: _Ctx) -> None:
    stated = [f for f in ctx.facts if is_stated_cagr(f) and f.get("span")]
    for gkey in sorted(ctx.growth, key=str):
        slot = ctx.growth[gkey]
        hist = slot.get("hist")
        if hist is None:
            continue
        hs, he = (ctx.by_id[i] for i in hist["inputs"])
        if int(he["year"]) - int(hs["year"]) < 2:
            continue
        entity_key, base_metric, scope, _unit, fiscal = gkey
        fc_calc = slot.get("fc")
        fc_ids: List[str]
        fc_facts: List[Dict[str, Any]]
        if fc_calc is not None:
            fc_value = fc_calc["value"]
            fc_ids = list(fc_calc["inputs"])
            fc_facts = [ctx.by_id[i] for i in fc_ids]
            fc_label = (fc_calc["label"], fc_calc["label_en"])
            fy0, fy1 = fc_facts[0]["year"], fc_facts[-1]["year"]
        else:
            # an outlook: it starts at the last actual year (or the one
            # before) and ends after it, in the future or flagged so
            cands = [f for f in stated if f["entity_key"] == entity_key
                     and growth_target(f) == (base_metric, scope)
                     and bool(f["fiscal"]) == fiscal and int(f["span"][0]) >= int(he["year"]) - 1
                     and int(f["span"][1]) > int(he["year"])
                     and (f.get("forecast") or int(f["span"][1]) > ctx.current_year)]
            best = _best(cands, prefer_url=he["canonical_url"])
            if best is None:
                continue
            fc_value = float(best["base_value"]) / 100.0
            fc_ids = [best["id"]]
            fc_facts = [best]
            fc_label = (f"記載の年平均成長率（{best['span'][0]}→{best['span'][1]}年）",
                        f"stated CAGR ({best['span'][0]}→{best['span'][1]})")
            fy0, fy1 = best["span"][0], best["span"][1]
        h = hist["value"]
        if h > 0 and fc_value >= PACE_RATIO * h and fc_value - h >= PACE_GAP_MIN:
            surprise = min(1.0, math.log2(fc_value / h) / 2.0)
            flip = False
        elif h < 0 < fc_value:
            surprise, flip = 1.0, True
        else:
            continue
        sources = {f["canonical_url"] for f in fc_facts} | {hs["canonical_url"]}
        caveats = ["pace_source"] if len(sources) > 1 else []
        fc_txt, h_txt = fmt_operands(lambda a, b: a / b, fc_value / h, fc_value, h)
        gap = ctx.add(new_calc(
            "growth_gap", [hs, he] + fc_facts, op="ratio", unit="倍",
            args={"hist": [hs["id"], he["id"]], "fc": fc_ids},
            label=(f"{subject(hs)}の見通しの伸び / 過去の実績の伸び", f"Outlook growth / past growth of {subject(hs, 'en')}"),
            formula=lambda v, fc_txt=fc_txt, h_txt=h_txt: f"{fc_txt} / {h_txt} = {fmt_sig(v)}",
            caveats=caveats,
            conditions=[(f"同じ指標・範囲（{subject(hs)}）", f"same metric and scope ({subject(hs, 'en')})")]))
        if gap is None:
            continue
        y0, y1 = hs["year"], he["year"]
        if flip:
            title = (f"{subject(hs)}の年平均成長率は、実績（{y0}→{y1}年）では {fmt_pct(h)}、見通し（{fy0}→{fy1}年）では "
                     f"{fmt_pct(fc_value)}（符号が逆）",
                     f"CAGR of {subject(hs, 'en')}: {fmt_pct(h)} in {y0}→{y1} (actual), {fmt_pct(fc_value)} "
                     f"in the outlook ({fy0}→{fy1}; opposite sign)")
        else:
            # the title's ratio is rounded (約); the formula shows it exactly
            title = (f"{subject(hs)}の見通し（{fy0}→{fy1}年）の年平均成長率 {fmt_pct(fc_value)} は、"
                     f"実績（{y0}→{y1}年）の {fmt_pct(h)} の約{fmt_sig(gap['value'], 2)}倍",
                     f"The outlook CAGR of {subject(hs, 'en')} ({fy0}→{fy1}), {fmt_pct(fc_value)}, is about "
                     f"{fmt_sig(gap['value'], 2)}x the actual {fmt_pct(h)} ({y0}→{y1})")
        calcs = [gap, hist] + ([fc_calc] if fc_calc is not None else [])
        ctx.find(new_finding("pace", title=title, calcs=calcs, facts=[hs, he] + fc_facts,
                             severity="high" if flip or gap["value"] >= 3 else "medium",
                             surprise=surprise, lens_hint="history"))


def _shares(ctx: _Ctx) -> None:
    annual = [f for f in ctx.facts if _level_ok(f)]
    for parts_set, wholes_set in PART_WHOLE:
        wholes = [f for f in annual if f["base_metric"] in wholes_set and is_whole(f)]
        parts = [f for f in annual if f["base_metric"] in parts_set and not is_whole(f)
                 and not _is_aggregate(f)]
        if not wholes or not parts:
            continue
        # one whole per (metric, scope, year, unit, fiscal); several
        # different wholes there are ambiguous
        whole_groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
        for w in wholes:
            if w["forecast"]:
                continue
            whole_groups.setdefault((w["base_metric"], w["scope"], int(w["year"]), w["base_unit"],
                                     bool(w["fiscal"])), []).append(w)
        computed: Dict[Tuple[Any, ...], Dict[int, Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]]] = {}
        for wkey in sorted(whole_groups, key=str):
            group = whole_groups[wkey]
            if len({w["entity_key"] for w in group}) > 1:
                ctx.refuse("aggregate")
                continue
            whole = _best(group)
            whole_disputed = disputed_note(whole, group)
            year = wkey[2]
            # the parts of this whole: one value per entity
            by_entity: Dict[str, List[Dict[str, Any]]] = {}
            for p in parts:
                if p["year"] != year or p["entity_key"] == whole["entity_key"]:
                    continue
                if not _scope_nested(whole["scope"], p["scope"]):
                    ctx.refuse("scope")
                    continue
                if ctx.check(p, whole, "share"):
                    continue
                by_entity.setdefault((p["entity_key"], p["base_metric"]), []).append(p)
            # one part value per entity; when the sources disagree on the
            # whole, a part is set against the whole of its own page
            chosen, whole_of, part_notes = [], {}, {}
            for k in sorted(by_entity):
                cands = by_entity[k]
                own = [w for w in group if any(c["canonical_url"] == w["canonical_url"] for c in cands)]
                w_for = _best(own) if whole_disputed and own else whole
                p = _best(cands, prefer_url=w_for["canonical_url"])
                if p is None or w_for["base_value"] <= 0:
                    continue
                chosen.append(p)
                whole_of[p["id"]] = w_for
                part_notes[p["id"]] = disputed_note(p, cands)
            if not chosen:
                continue
            for p in chosen:
                whole_p = whole_of[p["id"]]
                notes = [n for n in (part_notes[p["id"]], disputed_note(whole_p, group)) if n]
                caveats = []
                if p["base_metric"] in _SALES_METRICS and whole_p["base_metric"] == "市場規模":
                    caveats.append("definition")
                if p["canonical_url"] != whole_p["canonical_url"]:
                    caveats.append("cross_source")
                stated = any(f["entity_key"] == p["entity_key"] and f.get("year") == year
                             and f["base_unit"] == "%" and _STATED_SHARE.search(_norm(f["base_metric"]))
                             for f in ctx.facts)
                ratio = p["base_value"] / whole_p["base_value"]
                conds, a_txt, b_txt = _unit_conditions(whole_p, p)
                conds = [(f"同じ年（{year}年）の実績値", f"actual values of the same year ({year})")] + conds
                if ratio > SHARE_OVER:
                    calc = ctx.add(new_calc(
                        "share", [p, whole_p], unit="倍", conditions=conds, caveats=caveats + ["scope"],
                        label=(f"{subject(p)} / {subject(whole_p)}（{year}年）",
                               f"{subject(p, 'en')} / {subject(whole_p, 'en')} ({year})"),
                        formula=lambda v, a=b_txt, b=a_txt: f"{a} / {b} = {fmt_sig(v)}",
                        key_extra=("over",)))
                    if calc is None:
                        continue
                    for i, note in enumerate(notes):
                        add_caveat(calc, f"disputed{i}", note)
                    ctx.find(new_finding(
                        "share", calcs=[calc], facts=[p, whole_p],
                        title=(f"{year}年の{subject(p)}（{fact_text(p)}）は{subject(whole_p)}（{fact_text(whole_p)}）を"
                               f"上回る（{calc['display']}）",
                               f"In {year}, {subject(p, 'en')} ({fact_text(p, 'en')}) exceeds "
                               f"{subject(whole_p, 'en')} ({fact_text(whole_p, 'en')}) ({calc['display_en']})"),
                        explanations=[{"code": "scope", "text": "範囲・定義が違う可能性",
                                       "text_en": "the scope or definition may differ"}],
                        surprise=0.6, lens_hint="competition"))
                    continue
                computed.setdefault((p["entity_key"], p["base_metric"], whole_p["entity_key"],
                                     whole_p["base_metric"], whole_p["scope"]), {})[year] = (p, whole_p, None)
                if stated:
                    continue
                calc = ctx.add(new_calc(
                    "share", [p, whole_p], unit="%", conditions=conds, caveats=caveats,
                    label=(f"{subject(p)}が{subject(whole_p)}に占める割合（{year}年）",
                           f"Share of {subject(p, 'en')} in {subject(whole_p, 'en')} ({year})"),
                    formula=lambda v, a=b_txt, b=a_txt: f"{a} / {b} = {fmt_sig(v)}"))
                if calc is None:
                    continue
                for i, note in enumerate(notes):
                    add_caveat(calc, f"disputed{i}", note)
                computed[(p["entity_key"], p["base_metric"], whole_p["entity_key"], whole_p["base_metric"],
                          whole_p["scope"])][year] = (p, whole_p, calc)
                ctx.find(new_finding("share", calcs=[calc], facts=[p, whole_p],
                                     title=(f"{calc['label']}: {calc['display']}",
                                            f"{calc['label_en']}: {calc['display_en']}"),
                                     lens_hint="competition"))
            # Σ parts against the whole (same part metric)
            by_metric: Dict[str, List[Dict[str, Any]]] = {}
            for p in chosen:
                by_metric.setdefault(p["base_metric"], []).append(p)
            for metric in sorted(by_metric):
                members = sorted(by_metric[metric], key=lambda f: f["entity_key"])
                if len(members) < 2:
                    continue
                total = sum(p["base_value"] for p in members)
                if total <= SHARE_OVER * whole["base_value"]:
                    continue
                # only when it holds whichever of the disputed values is used
                low = sum(min(c["base_value"] for c in by_entity[(p["entity_key"], p["base_metric"])])
                          for p in members)
                if low <= SHARE_OVER * max(w["base_value"] for w in group):
                    continue
                caveats = []
                if metric in _SALES_METRICS and whole["base_metric"] == "市場規模":
                    caveats.append("definition")
                if any(p["canonical_url"] != whole["canonical_url"] for p in members):
                    caveats.append("cross_source")
                w_txt = fmt_plain(whole["value"])
                parts_txt = " + ".join(_unit_conditions(whole, p)[2] for p in members)
                calc = ctx.add(new_calc(
                    "sum_vs_total", [whole] + members, unit="倍", caveats=caveats,
                    label=(f"{len(members)}者の{members[0]['metric']}の合計 / {subject(whole)}（{year}年）",
                           f"Sum of {members[0]['metric']} of {len(members)} entities / {subject(whole, 'en')} ({year})"),
                    conditions=[(f"同じ年（{year}年）の実績値", f"actual values of the same year ({year})"),
                                (f"単位（{whole.get('unit')}）", f"unit ({whole.get('unit')})")],
                    formula=lambda v, parts_txt=parts_txt, w_txt=w_txt: f"({parts_txt}) / {w_txt} = {fmt_sig(v)}"))
                if calc is None:
                    continue
                notes = [n for n in [disputed_note(whole, group)]
                         + [disputed_note(p, by_entity[(p["entity_key"], p["base_metric"])]) for p in members] if n]
                for i, note in enumerate(notes):
                    add_caveat(calc, f"disputed{i}", note)
                names = "・".join(p["entity"] for p in members[:4]) + ("ほか" if len(members) > 4 else "")
                names_en = ", ".join(p["entity"] for p in members[:4]) + (" and others" if len(members) > 4 else "")
                ctx.find(new_finding(
                    "sum_vs_total", calcs=[calc], facts=[whole] + members,
                    title=(f"{year}年の{names}の{members[0]['metric']}の合計は、{subject(whole)}（{fact_text(whole)}）の "
                           f"{calc['display']}",
                           f"In {year} the {members[0]['metric']} of {names_en} add up to {calc['display_en']} "
                           f"{subject(whole, 'en')} ({fact_text(whole, 'en')})"),
                    severity="high" if calc["value"] > 1.2 else "medium",
                    surprise=min(1.0, 0.5 + (calc["value"] - SHARE_OVER) * 2.0), lens_hint="competition"))
        # the share in two stated years
        for ckey in sorted(computed, key=str):
            years = {y: t for y, t in computed[ckey].items()}
            if len(years) < 2:
                continue
            y0, y1 = min(years), max(years)
            p0, w0, _c0 = years[y0]
            p1, w1, _c1 = years[y1]
            calc = ctx.add(new_calc(
                "share_change", [p0, w0, p1, w1], unit="pt",
                label=(f"{subject(p0)}が{subject(w0)}に占める割合の変化（{y0}→{y1}年）",
                       f"Change of the share of {subject(p0, 'en')} in {subject(w0, 'en')} ({y0}→{y1})"),
                conditions=[("各年の実績値", "actual values of each year")],
                caveats=(["definition"] if p0["base_metric"] in _SALES_METRICS
                         and w0["base_metric"] == "市場規模" else [])
                + (["cross_source"] if len({p0["canonical_url"], w0["canonical_url"], p1["canonical_url"],
                                            w1["canonical_url"]}) > 1 else []),
                formula=lambda v, p0=p0, w0=w0, p1=p1, w1=w1: (
                    f"{_unit_conditions(w1, p1)[2]} / {fmt_plain(w1['value'])} - "
                    f"{_unit_conditions(w0, p0)[2]} / {fmt_plain(w0['value'])} = {fmt_sig(v)}")))
            if calc is None or abs(calc["value"]) < SHARE_CHANGE_MIN:
                continue
            s0 = p0["base_value"] / w0["base_value"]
            s1 = p1["base_value"] / w1["base_value"]
            ctx.find(new_finding(
                "share_change", calcs=[calc], facts=[p0, w0, p1, w1],
                title=(f"{subject(p0)}が{subject(w0)}に占める割合は {y0}年 {fmt_pct(s0)} → {y1}年 {fmt_pct(s1)}"
                       f"（{calc['display']}）",
                       f"Share of {subject(p0, 'en')} in {subject(w0, 'en')}: {fmt_pct(s0)} in {y0} -> "
                       f"{fmt_pct(s1)} in {y1} ({calc['display_en']})"),
                surprise=min(1.0, abs(calc["value"]) / 0.05), lens_hint="competition"))


def _stated_ratio(ctx: _Ctx, entity_key: str, year: int, name_ja: str, name_en: str) -> bool:
    for f in ctx.facts:
        if f["entity_key"] == entity_key and f.get("year") == year:
            m = _norm(f["base_metric"])
            if name_ja in m or name_en.lower() in m:
                return True
    return False


def _ratios(ctx: _Ctx) -> None:
    annual = [f for f in ctx.facts if _level_ok(f)]

    def metric_of(f: Dict[str, Any]) -> str:
        b = str(f["base_metric"])
        return dl._METRIC_SYNONYMS.get(b, b)
    for num_m, den_m, name_ja, name_en in RATIO_TABLE:
        nums = [f for f in annual if metric_of(f) == num_m]
        dens = [f for f in annual if metric_of(f) == den_m]
        if not nums or not dens:
            continue
        pairs: Dict[Tuple[str, str, int], List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {}
        for n_ in nums:
            for d in dens:
                if n_["entity_key"] != d["entity_key"] or n_["year"] != d["year"]:
                    continue
                if ctx.check(n_, d, "ratio"):
                    continue
                if d["base_value"] == 0:
                    ctx.refuse("value")
                    continue
                pairs.setdefault((n_["entity_key"], n_["scope"], int(n_["year"])), []).append((n_, d))
        series: Dict[Tuple[str, str], Dict[int, Dict[str, Any]]] = {}
        for pkey in sorted(pairs, key=str):
            entity_key, scope, year = pkey
            num, den = min(pairs[pkey], key=lambda nd: (
                0 if nd[0]["canonical_url"] == nd[1]["canonical_url"] else 1,
                max(_basis_rank(nd[0]), _basis_rank(nd[1])),
                -max(nd[0]["importance"], nd[1]["importance"]), nd[0]["id"], nd[1]["id"]))
            caveats = ["cross_source"] if num["canonical_url"] != den["canonical_url"] else []
            conds, a_txt, b_txt = _unit_conditions(den, num)
            calc = ctx.add(new_calc(
                "ratio", [num, den], unit="%", caveats=caveats,
                label=(f"{num['entity']}の{name_ja}（{year}年、{num['metric']} / {den['metric']}）" if num["entity"]
                       else f"{name_ja}（{year}年、{num['metric']} / {den['metric']}）",
                       f"{name_en} of {num['entity']} ({year}, {num['metric']} / {den['metric']})"),
                conditions=[(f"同じ年（{year}年）の実績値", f"actual values of the same year ({year})")] + conds,
                formula=lambda v, a=b_txt, b=a_txt: f"{a} / {b} = {fmt_sig(v)}"))
            if calc is None:
                continue
            series.setdefault((entity_key, scope), {})[year] = calc
            if _stated_ratio(ctx, entity_key, year, name_ja, name_en):
                continue
            ctx.find(new_finding("ratio", calcs=[calc], facts=[num, den],
                                 title=(f"{calc['label']}: {calc['display']}",
                                        f"{calc['label_en']}: {calc['display_en']}"),
                                 lens_hint="economics"))
        # a margin computed in two years
        for skey in sorted(series, key=str):
            years = series[skey]
            if len(years) < 2:
                continue
            y0, y1 = min(years), max(years)
            c0, c1 = years[y0], years[y1]
            n0, d0 = (ctx.by_id[i] for i in c0["inputs"])
            n1, d1 = (ctx.by_id[i] for i in c1["inputs"])
            change = ctx.add(new_calc(
                "ratio", [n0, d0, n1, d1], op="change", unit="pt",
                label=(f"{n0['entity']}の{name_ja}の変化（{y0}→{y1}年、計算値）",
                       f"Change of the {name_en} of {n0['entity']} ({y0}→{y1}, computed)"),
                conditions=[(f"各年の実績値（どちらの{name_ja}も出典の{n0['metric']}と{d0['metric']}から計算）",
                             f"actual values of each year (both computed from the sources' {n0['metric']} and "
                             f"{d0['metric']})")],
                formula=lambda v, c0=c0, c1=c1: "{} - {} = {}".format(
                    *fmt_operands(lambda a, b: a - b, v, c1["value"], c0["value"]), fmt_sig(v))))
            if change is None or abs(change["value"]) < MARGIN_CHANGE_MIN:
                continue
            ctx.find(new_finding(
                "numeric_tension", calcs=[change, c0, c1], facts=[n0, d0, n1, d1],
                title=(f"{n0['entity']}の{name_ja}（計算値）は {y0}年 {c0['display']} → {y1}年 {c1['display']}"
                       f"（{change['display']}）",
                       f"The {name_en} of {n0['entity']} (computed): {c0['display_en']} in {y0} -> "
                       f"{c1['display_en']} in {y1} ({change['display_en']})"),
                explanations=[{"code": "margin_change", "text": "利益率の変化（計算値どうし）",
                               "text_en": "a change of the margin (computed values)"}],
                surprise=min(1.0, abs(change["value"]) / 0.05), lens_hint="economics"))


def _geo_match(den: Dict[str, Any], num: Dict[str, Any]) -> bool:
    if den["base_metric"] not in _GEO_DENOMINATORS:
        return False
    g = str(den["entity_key"])
    equiv = GEO_EQUIV.get(g, (g,))
    _seg, tags = scope_tags(num.get("scope") or "")
    return num["entity_key"] in equiv or any(t in equiv for t in tags)


def _per_unit(ctx: _Ctx) -> None:
    annual = [f for f in ctx.facts if _level_ok(f)]
    dens = [f for f in annual if f["base_metric"] in DENOMINATOR_METRICS]
    if not dens:
        return
    nums = [f for f in annual if f["base_metric"] not in DENOMINATOR_METRICS]
    made: List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = []
    for num in sorted(nums, key=lambda f: f["id"]):
        per_den: Dict[str, List[Dict[str, Any]]] = {}
        for den in dens:
            if den["year"] != num["year"]:
                continue
            same_entity = den["entity_key"] == num["entity_key"] and den["scope"] == num["scope"]
            if not same_entity and not _geo_match(den, num):
                continue
            if ctx.check(num, den, "per_unit"):
                continue
            if den["base_value"] <= 0:
                ctx.refuse("value")
                continue
            per_den.setdefault(den["base_metric"], []).append(den)
        for den_metric in sorted(per_den):
            den = _best(per_den[den_metric], prefer_url=num["canonical_url"])
            unit = f"{num['base_unit']}/{den['base_unit']}"
            caveats = ["cross_source"] if num["canonical_url"] != den["canonical_url"] else []
            n_txt = f"{fmt_plain(num['base_value'])} {num['base_unit']}"
            d_txt = f"{fmt_plain(den['base_value'])} {den['base_unit']}"
            year = num["year"]
            calc = ctx.add(new_calc(
                "per_unit", [num, den], unit=unit, caveats=caveats,
                label=(f"{subject(num)}の{den['metric']}あたりの値（{year}年）",
                       f"{subject(num, 'en')} per {den['metric']} ({year})"),
                conditions=[(f"同じ年（{year}年）の実績値", f"actual values of the same year ({year})"),
                            ("基準の単位に直して計算", "computed in base units")],
                formula=lambda v, n_txt=n_txt, d_txt=d_txt, unit=unit: (
                    f"{n_txt} / {d_txt} = {fmt_plain(round(v)) if abs(v) >= 100 else fmt_sig(v)} {unit}")))
            if calc is None:
                continue
            made.append((calc, num, den))
            ctx.find(new_finding("per_unit", calcs=[calc], facts=[num, den],
                                 title=(f"{calc['label']}: {calc['display']}",
                                        f"{calc['label_en']}: {calc['display_en']}"),
                                 lens_hint="economics"))
    # spread across entities in one year
    groups: Dict[Tuple[Any, ...], List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]]] = {}
    for calc, num, den in made:
        if _is_aggregate(num):
            continue
        groups.setdefault((num["base_metric"], num["scope"], den["base_metric"], calc["unit"],
                           int(num["year"])), []).append((calc, num, den))
    for gkey in sorted(groups, key=str):
        by_entity: Dict[str, Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = {}
        for item in sorted(groups[gkey], key=lambda t: t[0]["key"]):
            by_entity.setdefault(item[1]["entity_key"], item)
        if len(by_entity) < 2:
            continue
        items = sorted(by_entity.values(), key=lambda t: (t[0]["value"], t[1]["entity_key"]))
        lo, hi = items[0], items[-1]
        if lo[0]["value"] <= 0:
            continue
        spread = ctx.add(new_calc(
            "per_unit", [hi[1], hi[2], lo[1], lo[2]], op="spread", unit="倍",
            label=(f"{gkey[4]}年の{hi[1]['metric']}の{hi[2]['metric']}あたりの値の最大 / 最小",
                   f"Largest / smallest {hi[1]['metric']} per {hi[2]['metric']} in {gkey[4]}"),
            conditions=[(f"同じ年（{gkey[4]}年）の実績値", f"actual values of the same year ({gkey[4]})")],
            formula=lambda v, hi=hi, lo=lo: "{} / {} = {}".format(
                *fmt_operands(lambda a, b: a / b, v, hi[0]["value"], lo[0]["value"]), fmt_sig(v))))
        if spread is None or spread["value"] < SPREAD_RATIO:
            continue
        ctx.find(new_finding(
            "per_unit_spread", calcs=[spread, hi[0], lo[0]], facts=[hi[1], hi[2], lo[1], lo[2]],
            title=(f"{gkey[4]}年の{hi[2]['metric']}あたりの{hi[1]['metric']}は、{hi[1]['entity']} が "
                   f"{lo[1]['entity']} の {spread['display']}（{hi[0]['display']}／{lo[0]['display']}）",
                   f"{hi[1]['metric']} per {hi[2]['metric']} in {gkey[4]}: {hi[1]['entity']} is "
                   f"{spread['display_en']} {lo[1]['entity']} ({hi[0]['display_en']} / {lo[0]['display_en']})"),
            surprise=min(1.0, math.log2(spread["value"]) / 2.0), lens_hint="economics"))
    # across years: the per-unit value and the total move apart
    from ..chartkit.facts import _move
    trends: Dict[Tuple[Any, ...], Dict[int, Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]]] = {}
    for calc, num, den in made:
        trends.setdefault((num["entity_key"], num["base_metric"], num["scope"], den["base_metric"],
                           calc["unit"]), {}).setdefault(int(num["year"]), (calc, num, den))
    for tkey in sorted(trends, key=str):
        years = trends[tkey]
        if len(years) < 2:
            continue
        y0, y1 = min(years), max(years)
        c0, n0, d0 = years[y0]
        c1, n1, d1 = years[y1]
        per_move = _move(c0["value"], c1["value"], "")
        total_move = _move(n0["base_value"], n1["base_value"], "")
        if {per_move, total_move} != {"up", "down"}:
            continue
        word = {"up": ("増加", "rose"), "down": ("減少", "fell")}
        ctx.find(new_finding(
            "per_unit_spread", calcs=[c1, c0], facts=[n0, d0, n1, d1],
            title=(f"{subject(n0)}は {y0}→{y1}年に{word[total_move][0]}（{fact_text(n0)}→{fact_text(n1)}）、"
                   f"{d0['metric']}あたりでは{word[per_move][0]}（{c0['display']}→{c1['display']}）",
                   f"{subject(n0, 'en')} {word[total_move][1]} in {y0}→{y1} ({fact_text(n0, 'en')} -> "
                   f"{fact_text(n1, 'en')}); per {d0['metric']} it {word[per_move][1]} "
                   f"({c0['display_en']} -> {c1['display_en']})"),
            surprise=0.8, lens_hint="economics", key_extra=("trend",)))


def compute(facts: List[Dict[str, Any]], *, current_year: int
            ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    """(calcs with ids k001.. in key order, findings without ids, refusal
    counts per code) of the fact table."""
    ctx = _Ctx(list(facts or []), current_year)
    _growth(ctx)
    _growth_peers(ctx)
    _stated_vs_implied(ctx)
    _pace(ctx)
    _shares(ctx)
    _ratios(ctx)
    _per_unit(ctx)
    calcs = assign_calc_ids(list(ctx.calcs.values()))
    findings = sorted(ctx.findings, key=lambda f: f["key"])
    link_finding_calcs(findings)
    refusals = {code: ctx.refusals[code] for code in sorted(ctx.refusals)}
    return calcs, findings, refusals
