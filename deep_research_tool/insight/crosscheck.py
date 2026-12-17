"""
Cross-checks of the insight pass (no LLM) and the interest ranking.

- source discrepancy: one cell, two pages, two values (with the
  deterministic explanation ladder and a severity);
- numeric tension: complementary series (demand / supply, …) that move
  apart, usually told in different chapters;
- statement direction: the same topic said to go up by one source and
  down by another (``claims_ledger.statement_units``: BEFORE the ledger's
  dedupe merged them), and up / down statements on complementary
  subjects in different chapters;
- gaps: a viewpoint the ledger never touches, a metric most peers have,
  a stale key number, a metric with forecasts only.

Titles only juxtapose what was computed or counted; an interpretation
(a shortage, a glut) is never written here.

``rank_findings`` gives every finding its interest (stage C design §5.5)
and its id; ``select_printed`` applies the printed caps per scale.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ..chartkit import data_layer as dl
from ..chartkit import forms
from .calc import (DEFINITION_CAVEATS, assign_calc_ids, chapter_phrase, comparable, fact_text, fmt_operands,
                   fmt_pct, fmt_plain, fmt_pt, fmt_sig, is_rate, is_stated_growth, link_finding_calcs,
                   make_growth_calc, new_calc, new_finding, subject, year_text, _unit_conditions)
from .facts import AGGREGATE_ENTITY, section_rank_key
from .models import (LENS_IDS, LENS_KEYWORDS, direction_of, direction_words, facts_by_id, new_id,
                     strip_direction)

COMPLEMENT_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("需要", "供給"), ("需要", "生産能力"), ("需要", "供給能力"), ("消費", "生産"), ("輸入", "国内生産"),
    ("販売", "在庫"), ("利用者", "設備"))

KIND_PRIOR: Dict[str, float] = {
    "stated_vs_implied": 1.0, "pace": 1.0, "sum_vs_total": 0.9, "share": 0.85, "share_change": 0.85,
    "discrepancy": 0.85, "numeric_tension": 0.8, "per_unit_spread": 0.75, "ratio": 0.6,
    "per_unit": 0.6, "statement_tension": 0.6, "direction_conflict": 0.6, "growth": 0.4,
    "gap_viewpoint": 0.5, "gap_matrix": 0.45, "gap_stale": 0.45, "gap_forecast_only": 0.45}
BASIS_CONF: Dict[str, float] = {"公表": 1.0, "換算": 0.9, "二次": 0.8}
GAP_KINDS = frozenset(("gap_viewpoint", "gap_matrix", "gap_stale", "gap_forecast_only"))
# printed caps per scale (everything stays in the JSON); "gaps" counts
# every gap kind together
PRINT_CAPS: Dict[str, Dict[str, int]] = {
    "saving": {"findings": 5, "growth": 1, "discrepancy": 2, "gaps": 2},
    "neutral": {"findings": 8, "growth": 2, "discrepancy": 3, "gaps": 2},
    "pro": {"findings": 12, "growth": 2, "discrepancy": 4, "gaps": 3},
}
PRINTED_DISCREPANCY_SEVERITY = ("high", "medium")

# lens names (the chapter's lens list lives in insight.lenses)
LENS_NAMES: Dict[str, Tuple[str, str]] = {
    "economics": ("経済（誘因と単価）", "economics (incentives and unit prices)"),
    "history": ("歴史（過去の似た転換）", "history (similar past transitions)"),
    "engineering": ("工学（ボトルネック）", "engineering (bottlenecks)"),
    "regulation": ("規制・制度", "regulation and institutions"),
    "competition": ("競合の位置", "competitive position"),
    "base_rate": ("基準率（似た例の平均・見通しの当たり外れ）", "base rates (averages of similar cases, how outlooks fared)"),
}
# a lens keyword as the chapter prints it (the stem stays for matching)
_KEYWORD_SHOWN = {"普及の速": "普及の速さ"}

# thresholds
DISCREPANCY_REL = 0.05          # chartkit.facts._material
DISCREPANCY_PT = 1.0
SEVERITY_HIGH_REL, SEVERITY_HIGH_PT = 0.20, 3.0
SEVERITY_MEDIUM_REL, SEVERITY_MEDIUM_PT = 0.10, 2.0
SCALE_SUSPECT_POWERS = (1, 2, 3, 4, 6, 8)
SCALE_SUSPECT_TOL = 0.02
PUBLICATION_DAYS = 180
TENSION_GAP = 0.05
MAX_UNITS = 400
DIRECTION_SIMILARITY = 0.6
MAX_DIRECTION_CONFLICTS = 5
MAX_STATEMENT_TENSIONS = 3
MIN_SHARED_KEYWORDS = 2
MIN_ITEMS_FOR_GAPS = 5
MAX_GAP_MATRIX = 5
MAX_GAP_FORECAST_ONLY = 5
MAX_GAP_STALE = 5
STALE_YEARS = 3

_DATE_ONLY_CODES = frozenset(("publication_dates_differ", "basis_differs", "unexplained"))
_STOP_WORDS = frozenset(("今後", "可能性", "影響", "状況", "傾向", "見込", "予想", "予測", "年度", "全体",
                         "割合", "規模", "見通", "the", "and", "for", "with", "that", "this"))
_RUN = re.compile(r"[\u4e00-\u9fff\u3005\u3006\u30f5\u30f6]{2,}|[\u30a1-\u30f4\u30fc]{2,}|[a-z][a-z0-9]{1,}")
_SENTENCE_SPLIT = re.compile(r"[。．！？!?\n]+")
_BASIS_RANK = {dl.BASIS_PUBLISHED: 0, dl.BASIS_CONVERTED: 1, dl.BASIS_SECONDARY: 1}


def _norm(text: Any) -> str:
    return unicodedata.normalize("NFKC", str(text or "")).lower()


def _compact(text: Any) -> str:
    return re.sub(r"\s+", "", _norm(text))


# ----------------------------------------------------------------------
# body sentences (the in_body down-weight)
# ----------------------------------------------------------------------

def body_sentences(body_texts: Optional[Dict[str, str]]) -> List[str]:
    out: List[str] = []
    for sid in sorted((body_texts or {}), key=section_rank_key):
        for s in _SENTENCE_SPLIT.split(_norm(body_texts[sid])):
            s = re.sub(r"\s+", "", s)
            if s:
                out.append(s)
    return out


def in_body(values: Sequence[str], entities: Sequence[str], sentences: Sequence[str]) -> bool:
    """A shown value (and the entity, when there is one) occur together
    in one body sentence: the body already tells it."""
    vals = [_compact(v) for v in values if v]
    ents = [_compact(e) for e in entities if e]
    if not vals:
        return False
    for s in sentences:
        if any(v in s for v in vals) and (not ents or any(e in s for e in ents)):
            return True
    return False


# ----------------------------------------------------------------------
# state
# ----------------------------------------------------------------------

class _XCtx:
    def __init__(self, facts: List[Dict[str, Any]], calcs: List[Dict[str, Any]], current_year: int):
        self.current_year = int(current_year)
        self.facts = [self._view(f) for f in facts or [] if isinstance(f, dict) and f.get("id")]
        self.by_id = {f["id"]: f for f in self.facts}
        self.known = {c["key"]: c for c in calcs or [] if isinstance(c, dict) and c.get("key")}
        self.new_calcs: Dict[str, Dict[str, Any]] = {}
        self.findings: List[Dict[str, Any]] = []

    def _view(self, f: Dict[str, Any]) -> Dict[str, Any]:
        y = f.get("year")
        if not f.get("forecast") and isinstance(y, int) and y > self.current_year:
            return dict(f, forecast=True)
        return f

    def add(self, calc: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if calc is None:
            return None
        if calc["key"] in self.known:
            return self.known[calc["key"]]
        return self.new_calcs.setdefault(calc["key"], calc)

    def find(self, finding: Dict[str, Any]) -> None:
        if all(f["key"] != finding["key"] for f in self.findings):
            self.findings.append(finding)


def _basis_rank(f: Dict[str, Any]) -> int:
    return _BASIS_RANK.get(f.get("basis"), 9)


def _period_text(f: Dict[str, Any], lang: str) -> str:
    if f.get("granularity") == dl.GRAN_ANNUAL and f.get("year") is not None:
        return year_text(f["year"], lang)
    return str(f.get("period") or "")


# ----------------------------------------------------------------------
# source discrepancy
# ----------------------------------------------------------------------

def _parse_date(text: Any) -> Optional[Tuple[date, bool]]:
    """(date, month known) of an ISO-like date text."""
    m = re.match(r"\s*((?:19|20)\d{2})(?:[-/.](\d{1,2}))?(?:[-/.](\d{1,2}))?", str(text or ""))
    if not m:
        return None
    try:
        y, mo, d = int(m.group(1)), int(m.group(2) or 1), int(m.group(3) or 1)
        return date(y, mo, d), bool(m.group(2))
    except ValueError:
        return None


_MONTHS_EN = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def _date_text(d: Tuple[date, bool], lang: str) -> str:
    day, month_known = d
    if lang == "ja":
        return f"{day.year}年{day.month}月" if month_known else f"{day.year}年"
    return f"{_MONTHS_EN[day.month - 1]} {day.year}" if month_known else str(day.year)


def explanations_for(lo: Dict[str, Any], hi: Dict[str, Any]) -> List[Dict[str, str]]:
    """Every matching explanation code, in the ladder's order (the
    program's candidates, never checked)."""
    out: List[Dict[str, str]] = []
    if lo.get("entity_key") == AGGREGATE_ENTITY and hi.get("entity_key") == AGGREGATE_ENTITY \
            and lo.get("canonical_url") != hi.get("canonical_url"):
        # neither page names the market: they may be about different markets
        out.append({"code": "market_scope",
                    "text": "どちらの出典も市場の名を書いておらず、別の範囲の市場の値の可能性",
                    "text_en": "neither source names the market, so they may be about different markets"})
    a, b = float(lo["base_value"]), float(hi["base_value"])
    if a > 0 and b > 0:
        r = max(a, b) / min(a, b)
        if any(abs(r / 10 ** k - 1.0) <= SCALE_SUSPECT_TOL for k in SCALE_SUSPECT_POWERS):
            out.append({"code": "scale_suspect", "text": "桁の読み違いの可能性（抽出の誤りを含む）",
                        "text_en": "possibly a misread order of magnitude (including an extraction error)"})
    if bool(lo.get("forecast")) != bool(hi.get("forecast")):
        out.append({"code": "forecast_vs_actual", "text": "一方は見通し値、もう一方は実績値",
                    "text_en": "one is a forecast, the other an actual value"})
    if bool(lo.get("fiscal")) != bool(hi.get("fiscal")):
        out.append({"code": "fiscal_vs_calendar", "text": "年度と暦年の違い",
                    "text_en": "fiscal year versus calendar year"})
    da, db = _parse_date(lo.get("published_date")), _parse_date(hi.get("published_date"))
    if da and db and abs((da[0] - db[0]).days) >= PUBLICATION_DAYS:
        first, second = sorted((da, db), key=lambda d: d[0])
        out.append({"code": "publication_dates_differ",
                    "text": f"公表時期が違う（{_date_text(first, 'ja')}／{_date_text(second, 'ja')}）",
                    "text_en": f"published at different times ({_date_text(first, 'en')} / "
                               f"{_date_text(second, 'en')})"})
    if {lo.get("basis"), hi.get("basis")} == {dl.BASIS_PUBLISHED, dl.BASIS_SECONDARY}:
        out.append({"code": "basis_differs", "text": "公表元の資料と二次資料の違い",
                    "text_en": "a primary source versus a secondary one"})
    if not out:
        out.append({"code": "unexplained", "text": "出典の属性からは理由を挙げられない",
                    "text_en": "no reason can be named from the sources' attributes"})
    return out


def discrepancy_severity(rel: float, pct: bool, codes: Iterable[str]) -> str:
    codes = set(codes)
    big = rel >= (SEVERITY_HIGH_PT if pct else SEVERITY_HIGH_REL)
    mid = rel >= (SEVERITY_MEDIUM_PT if pct else SEVERITY_MEDIUM_REL)
    if big and codes <= _DATE_ONLY_CODES:
        return "high"
    if mid or "scale_suspect" in codes:
        return "medium"
    return "low"


def _discrepancies(ctx: _XCtx) -> None:
    cells: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for f in ctx.facts:
        if not f.get("period"):
            continue
        cell = (f["entity_key"], f["base_metric"], f["scope"], f["base_unit"], f["granularity"],
                f["period"], tuple(f["span"]) if f.get("span") else None)
        cells.setdefault(cell, []).append(f)
    for cell in sorted(cells, key=str):
        per_url: Dict[str, Dict[str, Any]] = {}
        for f in sorted(cells[cell], key=lambda f: (bool(f["forecast"]), bool(f["fiscal"]), _basis_rank(f),
                                                    -float(f["importance"]), f["id"])):
            per_url.setdefault(f["canonical_url"], f)
        if len(per_url) < 2:
            continue
        members = sorted(per_url.values(), key=lambda f: (f["base_value"], f["id"]))
        lo, hi = members[0], members[-1]
        if comparable(lo, hi, "discrepancy"):
            continue
        pct = cell[3] == "%"
        a, b = float(lo["base_value"]), float(hi["base_value"])
        if pct:
            size = b - a
            if size < DISCREPANCY_PT:
                continue
        else:
            denom = max(abs(a), abs(b))
            size = (b - a) / denom if denom else 0.0
            if size < DISCREPANCY_REL:
                continue
        if pct:
            hi_txt, lo_txt = fmt_plain(hi["value"]), fmt_plain(lo["value"])
            calc = ctx.add(new_calc(
                "rel_diff", [lo, hi], op="pt", unit="pt",
                label=(f"{subject(hi)} {_period_text(hi, 'ja')}の出典どうしの差",
                       f"Difference between the sources on {subject(hi, 'en')} {_period_text(hi, 'en')}"),
                conditions=[("同じ指標・範囲・時期", "same metric, scope and period")],
                formula=lambda v, h=hi_txt, l=lo_txt: f"{h} - {l} = {fmt_sig(v * 100)}"))
        else:
            conds, hi_txt, lo_txt = _unit_conditions(hi, lo)
            den_txt = hi_txt if abs(b) >= abs(a) else fmt_plain(abs(float(f"{a / float(hi['factor'] or 1):.10g}")))
            calc = ctx.add(new_calc(
                "rel_diff", [lo, hi], op="rel", unit="%",
                label=(f"{subject(hi)} {_period_text(hi, 'ja')}の出典どうしの差",
                       f"Difference between the sources on {subject(hi, 'en')} {_period_text(hi, 'en')}"),
                conditions=[("同じ指標・範囲・時期", "same metric, scope and period")] + conds,
                formula=lambda v, h=hi_txt, l=lo_txt, d=den_txt: f"({h} - {l}) / {d} = {fmt_sig(v)}"))
        if calc is None:
            continue
        explanations = explanations_for(lo, hi)
        codes = [e["code"] for e in explanations]
        severity = discrepancy_severity(size, pct, codes)
        surprise = 0.3 if "scale_suspect" in codes else min(1.0, size / (5.0 if pct else 0.3))
        many = len(members) > 2
        title = (f"{subject(hi)} {_period_text(hi, 'ja')}は、出典によって {fact_text(lo)} "
                 f"{'から' if many else 'と'} {fact_text(hi)}（{f'{len(members)}件、' if many else ''}差 "
                 f"{calc['display'].lstrip('+')}）",
                 f"{subject(hi, 'en')} {_period_text(hi, 'en')}: {fact_text(lo, 'en')} "
                 f"{'to' if many else 'and'} {fact_text(hi, 'en')} depending on the source "
                 f"({f'{len(members)} sources, ' if many else ''}{calc['display_en'].lstrip('+')} apart)")
        ctx.find(new_finding("discrepancy", title=title, calcs=[calc], facts=members,
                             explanations=explanations, severity=severity, surprise=surprise))


# ----------------------------------------------------------------------
# numeric tension between complementary series
# ----------------------------------------------------------------------

def _single_source_series(ctx: _XCtx) -> Dict[Tuple[Any, ...], Dict[int, Dict[str, Any]]]:
    series: Dict[Tuple[Any, ...], Dict[int, Dict[str, Any]]] = {}
    for f in sorted(ctx.facts, key=lambda f: f["id"]):
        if f.get("granularity") != dl.GRAN_ANNUAL or f.get("year") is None or f.get("span") \
                or f.get("forecast") or is_stated_growth(f):
            continue
        key = (f["entity_key"], f["base_metric"], f["scope"], f["base_unit"], bool(f["fiscal"]),
               f["canonical_url"])
        series.setdefault(key, {}).setdefault(int(f["year"]), f)
    return {k: v for k, v in series.items() if len(v) >= 2}


def _numeric_tension(ctx: _XCtx) -> None:
    from ..chartkit.facts import _move
    series = _single_source_series(ctx)
    best: Dict[Tuple[Any, ...], Tuple[Any, ...]] = {}
    for a_word, b_word in COMPLEMENT_PAIRS:
        side_a = [k for k in series if a_word in k[1] and b_word not in k[1]]
        side_b = [k for k in series if b_word in k[1] and a_word not in k[1]]
        for ka in sorted(side_a, key=str):
            for kb in sorted(side_b, key=str):
                if ka[0] != kb[0] or ka[2] != kb[2]:
                    continue
                ya, yb = series[ka], series[kb]
                lo, hi = max(min(ya), min(yb)), min(max(ya), max(yb))
                if hi - lo < 1:
                    continue
                ra = [y for y in sorted(ya) if lo <= y <= hi]
                rb = [y for y in sorted(yb) if lo <= y <= hi]
                if len(ra) < 2 or len(rb) < 2:
                    continue
                a0, a1, b0, b1 = ya[ra[0]], ya[ra[-1]], yb[rb[0]], yb[rb[-1]]
                if comparable(a0, a1, "growth") or comparable(b0, b1, "growth"):
                    continue
                if min(a0["base_value"], a1["base_value"], b0["base_value"], b1["base_value"]) <= 0:
                    continue
                pair_key = (ka[0], ka[2], ka[1], kb[1])
                rank = (-(len(ra) + len(rb)), max(_basis_rank(a0), _basis_rank(b0)), ka[5], kb[5])
                if pair_key not in best or rank < best[pair_key][0]:
                    best[pair_key] = (rank, a0, a1, b0, b1)
    for pair_key in sorted(best, key=str):
        _rank, a0, a1, b0, b1 = best[pair_key]
        ga_calc = ctx.add(make_growth_calc(a0, a1))
        gb_calc = ctx.add(make_growth_calc(b0, b1))
        if ga_calc is None or gb_calc is None:
            continue
        ga, gb = ga_calc["value"], gb_calc["value"]
        dir_a = _move(a0["base_value"], a1["base_value"], a0["base_unit"])
        dir_b = _move(b0["base_value"], b1["base_value"], b0["base_unit"])
        opposite = {dir_a, dir_b} == {"up", "down"}
        if not opposite and abs(ga - gb) < TENSION_GAP:
            continue
        gap = ctx.add(new_calc(
            "growth_gap", [a0, a1, b0, b1], op="diff", unit="pt",
            args={"a": [a0["id"], a1["id"]], "b": [b0["id"], b1["id"]]},
            label=(f"{subject(a0)}と{subject(b0)}の年平均成長率の差",
                   f"CAGR of {subject(a0, 'en')} minus CAGR of {subject(b0, 'en')}"),
            conditions=[("それぞれ一つの出典の実績値", "actual values, one source per series"),
                        (f"重なる期間（{max(a0['year'], b0['year'])}→{min(a1['year'], b1['year'])}年）",
                         f"overlapping years ({max(a0['year'], b0['year'])}→{min(a1['year'], b1['year'])})")],
            formula=lambda v, ga=ga, gb=gb: "{} - {} = {}".format(
                *fmt_operands(lambda a, b: a - b, v, ga, gb), fmt_sig(v))))
        if gap is None:
            continue
        sec_a, sec_b = set(a0.get("sections") or []), set(b0.get("sections") or [])
        cross = bool(sec_a and sec_b and not (sec_a & sec_b))
        ch_a = chapter_phrase(sorted(sec_a, key=section_rank_key))
        ch_b = chapter_phrase(sorted(sec_b, key=section_rank_key))
        ch_a_en = chapter_phrase(sorted(sec_a, key=section_rank_key), "en")
        ch_b_en = chapter_phrase(sorted(sec_b, key=section_rank_key), "en")
        span_a = f"{a0['year']}→{a1['year']}年"
        span_b = f"{b0['year']}→{b1['year']}年"
        title_ja = (f"{ch_a + 'の' if ch_a else ''}出典では{subject(a0)}の年平均成長率 {fmt_pct(ga)}（{span_a}）、"
                    f"{ch_b + 'の' if ch_b else ''}出典では{subject(b0)}の {fmt_pct(gb)}（{span_b}、"
                    f"差 {fmt_pt(ga - gb, signed=False)}）")
        title_en = (f"{('In ' + ch_a_en + ', the') if ch_a_en else 'The'} sources give a CAGR of {fmt_pct(ga)} for "
                    f"{subject(a0, 'en')} ({a0['year']}→{a1['year']}); "
                    f"{('in ' + ch_b_en + ', ') if ch_b_en else ''}{fmt_pct(gb)} for {subject(b0, 'en')} "
                    f"({b0['year']}→{b1['year']}; {fmt_pt(ga - gb, signed=False)} apart)")
        if opposite:
            title_ja += "。向きが逆"
            title_en += "; they move in opposite directions"
        ctx.find(new_finding(
            "numeric_tension", title=(title_ja, title_en), calcs=[gap, ga_calc, gb_calc],
            facts=[a0, a1, b0, b1], cross_chapter=cross,
            severity="high" if opposite and cross else "medium",
            surprise=0.9 if opposite else min(1.0, abs(ga - gb) / 0.15), lens_hint="engineering"))


# ----------------------------------------------------------------------
# statement direction (before the ledger's dedupe)
# ----------------------------------------------------------------------

def _bigrams(text: str) -> Set[str]:
    return {text[i:i + 2] for i in range(len(text) - 1)}


def _jaccard(a: Set[str], b: Set[str]) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def statement_core(text: Any) -> str:
    """The text without its direction words, numbers, spaces and
    punctuation: what it is about."""
    s = strip_direction(text)
    s = re.sub(r"[0-9][0-9,.]*\s*(?:%|％|年|億|兆|万|千|円|ドル|件|台|人|社)?", "", s)
    return re.sub(r"[\s\W_]+", "", s)


def salient_keywords(text: Any) -> Set[str]:
    """Content words of a statement other than its direction words, the
    complementary subjects (需要, 供給, …), numbers and a small stop list:
    kanji, katakana and Latin runs of the keywords
    (``utils.japanese_text.extract_keywords``)."""
    s = strip_direction(text)
    for word in sorted({w for pair in COMPLEMENT_PAIRS for w in pair}, key=lambda w: (-len(w), w)):
        s = s.replace(word, " ")
    s = re.sub(r"[0-9][0-9,.]*", " ", s)
    try:
        from ..utils.japanese_text import extract_keywords
        keywords = extract_keywords(s, 40) or [s]
    except Exception:
        keywords = [s]
    out: Set[str] = set()
    for kw in keywords:
        for run in _RUN.findall(_norm(kw)):
            if run not in _STOP_WORDS:
                out.add(run)
    return out


def _shown_terms(terms: Iterable[str], text: str) -> List[str]:
    """Shared terms as the text writes them (NFKC, original case), in the
    order they occur in it."""
    shown = unicodedata.normalize("NFKC", str(text or ""))
    low = shown.lower()
    out = []
    for term in terms:
        at = low.find(term)
        out.append((at if at >= 0 else len(low), shown[at:at + len(term)] if at >= 0 else term))
    return [t for _at, t in sorted(out)]


def complement_split(a: str, b: str) -> bool:
    """``a`` names one subject of a complementary pair and ``b`` the other
    (需要 / 供給): two topics, never one topic told in opposite directions
    (that pair is a statement_tension candidate instead)."""
    for x, y in COMPLEMENT_PAIRS:
        if (x in a and y not in a and y in b and x not in b) or \
                (y in a and x not in a and x in b and y not in b):
            return True
    return False


def _quote(u: Dict[str, Any], cls: str) -> Dict[str, Any]:
    return {"text": str(u.get("text") or ""), "url": str(u.get("url") or ""),
            "evidence_id": str(u.get("evidence_id") or ""), "section": str(u.get("section") or ""),
            "title": str(u.get("title") or ""), "direction": cls,
            "score": float(u.get("score") or 0.0)}


def _count_calc(label: Tuple[str, str], method: Tuple[str, str], count: int, sections: Sequence[str],
                key_extra: Sequence[Any], unit: str = "件") -> Optional[Dict[str, Any]]:
    calc = new_calc("count", [], unit=unit, label=label, formula=lambda v: "",
                    args={"count": int(count)}, method=method, key_extra=key_extra)
    if calc is not None:
        calc["sections"] = sorted({str(s) for s in sections if s}, key=section_rank_key)
    return calc


def _statement_checks(ctx: _XCtx, units: Sequence[Dict[str, Any]],
                      statements: Sequence[Dict[str, Any]]) -> None:
    items = [(i, u) for i, u in enumerate(units or []) if isinstance(u, dict) and str(u.get("text") or "").strip()]
    top = sorted(items, key=lambda t: (-float(t[1].get("score") or 0.0), t[0]))[:MAX_UNITS]
    top.sort(key=lambda t: t[0])
    by_text = {}
    for s in statements or []:
        by_text.setdefault(str(s.get("text") or ""), str(s.get("id") or ""))
    prepared = []
    for i, u in top:
        cls = direction_of(u["text"])
        if cls is None:
            continue
        core = statement_core(u["text"])
        prepared.append({"i": i, "u": u, "cls": cls, "core": core, "bigrams": _bigrams(core),
                         "url": forms.canonical_url(u.get("url") or ""),
                         "words": [d["word"] for d in direction_words(u["text"])],
                         "text": _norm(u["text"])})

    def statement_ids(*us: Dict[str, Any]) -> List[str]:
        out = []
        for u in us:
            sid = by_text.get(str(u.get("text") or ""))
            if sid and sid not in out:
                out.append(sid)
        return out

    # the same topic, opposite directions, different pages
    conflicts = []
    for x in range(len(prepared)):
        p = prepared[x]
        for q in prepared[x + 1:]:
            if p["cls"] == q["cls"] or not p["url"] or not q["url"] or p["url"] == q["url"]:
                continue
            if len(p["core"]) < 2 or len(q["core"]) < 2 or complement_split(p["text"], q["text"]):
                continue
            sim = _jaccard(p["bigrams"], q["bigrams"])
            if sim >= DIRECTION_SIMILARITY:
                score = float(p["u"].get("score") or 0.0) + float(q["u"].get("score") or 0.0)
                conflicts.append((-score, p["i"], q["i"], p, q, sim))
    conflicts.sort(key=lambda t: t[:3])
    for _s, _i, _j, p, q, sim in conflicts[:MAX_DIRECTION_CONFLICTS]:
        up, down = (p, q) if p["cls"] == "up" else (q, p)
        w_up = "・".join(dict.fromkeys(up["words"]))
        w_down = "・".join(dict.fromkeys(down["words"]))
        shared = _shown_terms(salient_keywords(p["u"]["text"]) & salient_keywords(q["u"]["text"]),
                              p["u"]["text"])[:4]
        topic = "、".join(shared)
        calc = ctx.add(_count_calc(
            ((f"同じ話題（共通の語: {topic}）で向きが逆の記述が2件（判定: 方向語の対）" if topic else
              "同じ話題で向きが逆の記述が2件（判定: 方向語の対）"),
             (f"Two statements on the same topic (shared words: {', '.join(shared)}) point in opposite directions "
              "(rule: a pair of direction words)" if topic else
              "Two statements on the same topic point in opposite directions (rule: a pair of direction words)")),
            (f"方向語の対（{w_up}／{w_down}）と、方向語と数字を除いた文字の重なり {sim * 100:.0f}% で判定",
             f"a pair of direction words ({w_up} / {w_down}) and the overlap of the text without direction "
             f"words and numbers ({sim * 100:.0f}%)"),
            2, [p["u"].get("section"), q["u"].get("section")], (p["u"]["text"], q["u"]["text"])))
        if calc is None:
            continue
        quotes = [_quote(p["u"], p["cls"]), _quote(q["u"], q["cls"])]
        ctx.find(new_finding("direction_conflict", title=(calc["label"], calc["label_en"]), calcs=[calc],
                             statements=statement_ids(p["u"], q["u"]), quotes=quotes, surprise=0.6))

    # complementary subjects told in different chapters (A up, B down)
    tensions = []
    seen_pairs = set()
    salient_cache: Dict[int, Set[str]] = {}

    def salient(p: Dict[str, Any]) -> Set[str]:
        if p["i"] not in salient_cache:
            salient_cache[p["i"]] = salient_keywords(p["u"]["text"])
        return salient_cache[p["i"]]
    for a_word, b_word in COMPLEMENT_PAIRS:
        ups = [p for p in prepared if p["cls"] == "up" and a_word in p["text"] and b_word not in p["text"]]
        downs = [p for p in prepared if p["cls"] == "down" and b_word in p["text"] and a_word not in p["text"]]
        for pa in ups:
            for pb in downs:
                if str(pa["u"].get("section") or "") == str(pb["u"].get("section") or ""):
                    continue
                if (pa["i"], pb["i"]) in seen_pairs:
                    continue
                shared = sorted(salient(pa) & salient(pb))
                if len(shared) < MIN_SHARED_KEYWORDS:
                    continue
                seen_pairs.add((pa["i"], pb["i"]))
                score = float(pa["u"].get("score") or 0.0) + float(pb["u"].get("score") or 0.0)
                tensions.append((-len(shared), -score, pa["i"], pb["i"], pa, pb, a_word, b_word, shared))
    tensions.sort(key=lambda t: t[:4])
    for _n, _s, _i, _j, pa, pb, a_word, b_word, shared in tensions[:MAX_STATEMENT_TENSIONS]:
        ch_a = chapter_phrase([pa["u"].get("section")])
        ch_b = chapter_phrase([pb["u"].get("section")])
        words = "、".join(shared[:4])
        calc = ctx.add(_count_calc(
            (f"{ch_a or '一方の章'}に{a_word}の増加、{ch_b or '別の章'}に{b_word}の減少を述べる記述（共通の語: {words}）",
             f"{chapter_phrase([pa['u'].get('section')], 'en') or 'One chapter'} has a statement that {a_word} "
             f"goes up, {chapter_phrase([pb['u'].get('section')], 'en') or 'another'} one that {b_word} goes down "
             f"(shared words: {', '.join(shared[:4])})"),
            (f"{a_word}と{b_word}の対、方向語（増加／減少）、共通の語 {len(shared)}個で判定",
             f"the pair {a_word} / {b_word}, direction words (up / down) and {len(shared)} shared words"),
            2, [pa["u"].get("section"), pb["u"].get("section")], (pa["u"]["text"], pb["u"]["text"])))
        if calc is None:
            continue
        quotes = [_quote(pa["u"], "up"), _quote(pb["u"], "down")]
        ctx.find(new_finding("statement_tension", title=(calc["label"], calc["label_en"]), calcs=[calc],
                             statements=statement_ids(pa["u"], pb["u"]), quotes=quotes,
                             cross_chapter=True, surprise=0.6, lens_hint="engineering"))


# ----------------------------------------------------------------------
# gaps
# ----------------------------------------------------------------------

def _gaps(ctx: _XCtx, statements: Sequence[Dict[str, Any]]) -> None:
    facts = ctx.facts
    nf, ns = len(facts), len(statements or [])
    if nf + ns >= MIN_ITEMS_FOR_GAPS:
        texts = [_norm(s.get("text")) for s in statements or []] + \
            [_norm(f"{f.get('metric')} {f.get('metric_key')}") for f in facts]
        # forecast values and stated growth rates are base-rate material too
        outlooks = sum(1 for f in facts if f.get("forecast") or is_stated_growth(f))
        for lens in LENS_IDS:
            words = LENS_KEYWORDS.get(lens, ())
            hits = sum(1 for t in texts if any(w in t for w in words))
            if lens == "base_rate":
                hits += outlooks
            if hits:
                continue
            name_ja, name_en = LENS_NAMES[lens]
            ja_words = "・".join(_KEYWORD_SHOWN.get(w, w) for w in words if not w.isascii())
            en_words = ", ".join(w for w in words if w.isascii())
            extra_ja = "と、見通しの値・記載の成長率" if lens == "base_rate" else ""
            extra_en = ", and the forecast values and stated growth rates" if lens == "base_rate" else ""
            calc = ctx.add(_count_calc(
                (f"台帳の数値 {nf}件と記述 {ns}件のうち、{name_ja}に当たるもの: 0件",
                 f"Of {nf} values and {ns} statements in the ledger, items on {name_en}: 0"),
                (f"{ja_words} を含む指標名・記述{extra_ja}を数えた",
                 f"counted the metric names and statements that contain: {en_words}{extra_en}"),
                0, [], (lens, nf, ns)))
            if calc is None:
                continue
            ctx.find(new_finding("gap_viewpoint", title=(calc["label"], calc["label_en"]), calcs=[calc],
                                 lens_hint=lens, key_extra=(lens,)))

    # a metric most peers report in one year, missing for one entity
    named = [f for f in facts if f["entity_key"] != AGGREGATE_ENTITY and not forms.is_aggregate_label(f["entity"])]
    has: Dict[str, Set[str]] = {}
    by_metric_year: Dict[Tuple[str, int], Dict[str, List[Dict[str, Any]]]] = {}
    names: Dict[str, str] = {}
    metric_names: Dict[str, str] = {}
    for f in sorted(named, key=lambda f: f["id"]):
        has.setdefault(f["entity_key"], set()).add(f["metric_key"])
        names.setdefault(f["entity_key"], f["entity"])
        metric_names.setdefault(f["metric_key"], f["metric"])
        if f.get("year") is not None and f.get("granularity") == dl.GRAN_ANNUAL:
            by_metric_year.setdefault((f["metric_key"], int(f["year"])), {}).setdefault(
                f["entity_key"], []).append(f)
    gaps = {}
    for (metric, year) in sorted(by_metric_year, key=lambda k: (k[0], -k[1])):
        peers = by_metric_year[(metric, year)]
        if len(peers) < 3:
            continue
        for e in sorted(has):
            if metric in has[e] or (metric, e) in gaps:
                continue
            shared = sorted(m for m in has[e] if m != metric
                            and sum(1 for x in peers if m in has.get(x, set())) >= 2)
            if len(shared) < 2:
                continue
            gaps[(metric, e)] = (year, peers, shared)
    for (metric, e) in sorted(gaps)[:MAX_GAP_MATRIX]:
        year, peers, shared = gaps[(metric, e)]
        peer_names = [names[x] for x in sorted(peers)]
        shown = "、".join(peer_names[:4]) + ("ほか" if len(peer_names) > 4 else "")
        shown_en = ", ".join(peer_names[:4]) + (" and others" if len(peer_names) > 4 else "")
        mname = metric_names.get(metric, metric)
        calc = ctx.add(_count_calc(
            (f"{year}年の{mname}は {len(peers)}者（{shown}）の値が台帳にあり、{names[e]}には無い",
             f"The ledger has {mname} for {year} for {len(peers)} entities ({shown_en}), none for {names[e]}"),
            ("同じ年に3者以上の値がそろう指標と、その者たちと2つ以上の指標を共有する主体を数えた",
             "counted metrics with values of three or more entities in one year, and entities that share two "
             "or more other metrics with them"),
            len(peers), [s for x in sorted(peers) for f in peers[x] for s in f.get("sections") or []],
            (metric, e, year)))
        if calc is None:
            continue
        peer_facts = [_first(peers[x]) for x in sorted(peers)]
        ctx.find(new_finding("gap_matrix", title=(calc["label"], calc["label_en"]), calcs=[calc],
                             facts=peer_facts, lens_hint="competition", key_extra=(metric, e)))

    # a key number whose newest actual value is old
    series: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for f in facts:
        series.setdefault((f["entity_key"], f["metric_key"]), []).append(f)
    stale = []
    for skey in sorted(series):
        members = series[skey]
        if not any(f.get("key_number") for f in members):
            continue
        actual_years = [int(f["year"]) for f in members if f.get("year") is not None and not f.get("forecast")]
        if not actual_years:
            continue
        newest = max(actual_years)
        if newest < ctx.current_year - STALE_YEARS:
            stale.append((skey, newest, members))
    for skey, newest, members in stale[:MAX_GAP_STALE]:
        f0 = next(f for f in sorted(members, key=lambda f: f["id"]) if f.get("year") == newest
                  and not f.get("forecast"))
        years_ago = ctx.current_year - newest
        calc = ctx.add(_count_calc(
            (f"主要な数値（{subject(f0)}）の最新の実績は {newest}年（{ctx.current_year}年の{years_ago}年前）",
             f"The newest actual value of the key number ({subject(f0, 'en')}) is from {newest} "
             f"({years_ago} years before {ctx.current_year})"),
            ("台帳にある同じ主体・指標の実績値の最新の年を数えた",
             "took the newest year of the actual values of this entity and metric in the ledger"),
            years_ago, f0.get("sections") or [], skey, unit="年"))
        if calc is None:
            continue
        ctx.find(new_finding("gap_stale", title=(calc["label"], calc["label_en"]), calcs=[calc], facts=[f0],
                             lens_hint="history", key_extra=skey))

    # a metric with forecasts but no actual value
    only = []
    for skey in sorted(series):
        members = [f for f in series[skey] if not is_rate(f)]
        if members and all(f.get("forecast") for f in members):
            only.append((skey, members))
    for skey, members in only[:MAX_GAP_FORECAST_ONLY]:
        members = sorted(members, key=lambda f: f["id"])
        calc = ctx.add(_count_calc(
            (f"{subject(members[0])}は見通し値だけで、実績値が台帳に無い（見通し {len(members)}件）",
             f"{subject(members[0], 'en')} has forecasts only, no actual value in the ledger "
             f"({len(members)} forecasts)"),
            ("同じ主体・指標の値のうち、実績値の件数を数えた",
             "counted the actual values of this entity and metric"),
            len(members), [s for f in members for s in f.get("sections") or []], skey))
        if calc is None:
            continue
        ctx.find(new_finding("gap_forecast_only", title=(calc["label"], calc["label_en"]), calcs=[calc],
                             facts=members, lens_hint="base_rate", key_extra=skey))


def _first(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    return min(items, key=lambda f: (_basis_rank(f), -float(f.get("importance") or 0.0), f["id"]))


# ----------------------------------------------------------------------
# the entry points
# ----------------------------------------------------------------------

def _mark_in_body(calcs: Iterable[Dict[str, Any]], fb: Dict[str, Dict[str, Any]],
                  sentences: Sequence[str]) -> None:
    for c in calcs:
        entities = []
        for i in c.get("inputs") or []:
            e = str((fb.get(i) or {}).get("entity") or "")
            if e and e not in entities:
                entities.append(e)
        c["in_body"] = bool(c.get("rule") != "count" and in_body([c.get("display") or ""], entities, sentences))


def cross_check(facts: List[Dict[str, Any]], statements: List[Dict[str, Any]], units: List[Dict[str, Any]],
                calcs: List[Dict[str, Any]], *, body_texts: Dict[str, str],
                current_year: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(extra calcs, findings) of the cross-checks. The extra calcs are
    numbered after ``calcs`` (in key order); a calc that ``calcs`` already
    holds is reused. Every calc (both lists) gets its ``in_body`` flag."""
    ctx = _XCtx(list(facts or []), list(calcs or []), current_year)
    _discrepancies(ctx)
    _numeric_tension(ctx)
    _statement_checks(ctx, list(units or []), list(statements or []))
    _gaps(ctx, list(statements or []))
    taken = [int(c["id"][1:]) for c in calcs or [] if re.fullmatch(r"k\d+", str(c.get("id") or ""))]
    extra = assign_calc_ids(list(ctx.new_calcs.values()), start=(max(taken) + 1) if taken else 1)
    findings = sorted(ctx.findings, key=lambda f: f["key"])
    link_finding_calcs(findings)
    sentences = body_sentences(body_texts)
    _mark_in_body(list(calcs or []) + extra, facts_by_id(facts), sentences)
    return extra, findings


def rank_findings(findings: List[Dict[str, Any]], facts: List[Dict[str, Any]], *,
                  body_texts: Dict[str, str], key_number_ids: Iterable[str] = ()) -> List[Dict[str, Any]]:
    """Set every finding's weight, confidence, uncombined, in_body and
    interest (stage C design §5.5), sort by (-interest, key) and number
    them x001.. Returns the sorted list (the dicts are updated in place)."""
    fb = facts_by_id(facts)
    key_ids = {str(k) for k in key_number_ids or []}
    sentences = body_sentences(body_texts)
    for fnd in findings or []:
        if "_calc_objs" in fnd:
            link_finding_calcs([fnd])
        inputs = [fb[i] for i in fnd.get("facts") or [] if i in fb]
        quotes = list(fnd.get("quotes") or [])
        imps = [float(f.get("importance") or 0.0) for f in inputs] + \
            [float(q.get("score") or 0.0) for q in quotes]
        key_hit = any(f.get("key_number") or (f.get("ledger_id") and f.get("ledger_id") in key_ids)
                      for f in inputs)
        weight = max(0.3, min(1.0, (max(imps) if imps else 0.0) + (0.2 if key_hit else 0.0)))
        confidence = min((BASIS_CONF.get(str(f.get("basis") or ""), 0.8) for f in inputs), default=1.0)
        if set(fnd.get("caveat_codes") or []) & DEFINITION_CAVEATS or \
                any(e.get("code") == "scope" for e in fnd.get("explanations") or []):
            confidence *= 0.7
        urls = {f.get("canonical_url") for f in inputs if f.get("canonical_url")} | \
            {forms.canonical_url(q.get("url")) for q in quotes if q.get("url")}
        uncombined = len(urls) >= 2 and len(set(fnd.get("sections") or [])) >= 2
        told = in_body(fnd.get("values_shown") or [], fnd.get("entities") or [], sentences)
        surprise = float(fnd.get("surprise") if fnd.get("surprise") is not None else 0.5)
        interest = min(1.0, KIND_PRIOR.get(str(fnd.get("kind")), 0.5) * surprise * weight * confidence
                       * (1.25 if uncombined else 1.0) * (0.5 if told else 1.0))
        fnd.update({"weight": round(weight, 4), "confidence": round(confidence, 4),
                    "uncombined": bool(uncombined), "in_body": bool(told), "interest": round(interest, 6)})
    ordered = sorted(findings or [], key=lambda f: (-f["interest"], f["key"]))
    for n, fnd in enumerate(ordered, 1):
        fnd["id"] = new_id("x", n)
    return ordered


def select_printed(findings: List[Dict[str, Any]], scale: str = "pro") -> List[Dict[str, Any]]:
    """The findings the chapter prints, by interest: at most
    PRINT_CAPS[scale]["findings"], with the per-kind caps (growth,
    discrepancy, gaps together); a discrepancy only when its severity is
    high or medium. A finding whose calculations are all printed inside
    another printed finding is a repeat: left out, and it takes no place
    under the caps."""
    caps = PRINT_CAPS.get(str(scale or ""), PRINT_CAPS["pro"])
    ordered = sorted(findings or [], key=lambda f: (-float(f.get("interest") or 0.0), str(f.get("key"))))
    rank = {id(f): n for n, f in enumerate(ordered)}
    repeats: Set[int] = set()
    while True:
        out: List[Dict[str, Any]] = []
        counts: Dict[str, int] = {}
        for fnd in ordered:
            if len(out) >= caps["findings"]:
                break
            if id(fnd) in repeats:
                continue
            kind = str(fnd.get("kind") or "")
            if kind == "discrepancy" and fnd.get("severity") not in PRINTED_DISCREPANCY_SEVERITY:
                continue
            group = "gaps" if kind in GAP_KINDS else kind
            if group in caps and counts.get(group, 0) >= caps[group]:
                continue
            counts[group] = counts.get(group, 0) + 1
            out.append(fnd)
        found = set()
        for f in out:
            mine = {str(c) for c in f.get("calcs") or []}
            if not mine:
                continue
            for g in out:
                theirs = {str(c) for c in g.get("calcs") or []}
                if g is not f and mine <= theirs and (mine != theirs or rank[id(g)] < rank[id(f)]):
                    found.add(id(f))
                    break
        if not found - repeats:
            return out
        repeats |= found
