"""
The fact table of the insight pass (no LLM).

Facts come from the run's RAW numeric store (``NumericalDataStore.
data_points``), never from the chapter catalogs: a catalog keeps one
value per cell and drops single values, and an extraction error there
would look like a source discrepancy here. Only grounded points are
used: the value is a number of its quote and the quote is in the page
(``chartkit.grounding``).

``build_facts`` returns one fact per (page, entity, metric, unit, period,
value) — see the stage C design §5.1 — and the count of every point left
out, by reason. ``build_statements`` lists the ledger's statement claims.
"""

from __future__ import annotations

import math
import re
import unicodedata
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ..chartkit import data_layer as dl
from ..chartkit import forms
from ..chartkit import grounding
from .models import LAYER_FACT, new_id

# reasons a point is not a fact (the order of the checks)
EXCLUDED_KEYS: Tuple[str, ...] = (
    "derived", "fermi", "no_evidence", "no_metric", "no_subject", "bad_value", "bad_unit",
    "period_unknown", "not_grounded", "same_source_conflict", "cap")

# the entity of a market-level value whose source names no subject
AGGREGATE_ENTITY = "市場"
# one page, one cell: values further apart than this are an ambiguous
# extraction (both left out); closer ones are the same value
SAME_SOURCE_TOLERANCE = 0.005
# a fact is the ledger's claim when its base value is this close
LEDGER_TOLERANCE = 0.005
# importance of a fact whose evidence was never scored, and the bonus of
# a primary source (the ledger's rule, claims_ledger.py)
DEFAULT_IMPORTANCE = 0.5
PRIMARY_BASIS_BONUS = 0.1

_MARKET_METRIC = re.compile(r"市場|market")
_BASIS_RANK = {dl.BASIS_PUBLISHED: 0, dl.BASIS_CONVERTED: 1, dl.BASIS_SECONDARY: 1}


# ----------------------------------------------------------------------
# small accessors
# ----------------------------------------------------------------------

_POINT_DEFAULTS = {
    "data_id": "", "value": 0.0, "raw_text": "", "normalized_value": 0.0, "unit": "",
    "metric_name": "", "subject": "", "year": None, "quarter": None, "date_context": "",
    "is_forecast": False, "source_url": "", "source_title": "", "evidence_id": "",
    "section_id": "", "combined_confidence": 0.0, "is_derived": False,
}


def _as_point(point: Any) -> Any:
    """A store point as an object (a dict read back from
    numerical_data.json becomes one with the same attributes)."""
    if not isinstance(point, dict):
        return point
    try:
        from ..evidence.numerical_extractor import NumericalDataPoint
        return NumericalDataPoint.from_dict(point)
    except Exception:
        data = dict(_POINT_DEFAULTS)
        data.update({k: v for k, v in point.items() if isinstance(k, str)})
        data["year"] = dl.coerce_year(data.get("year"))
        return SimpleNamespace(**data)


def source_text(ev: Any) -> str:
    """The page text a quote is checked against: the full extracted text,
    else the excerpt (the rule of the figure stages' grounding check,
    figure_first.FigureFirstCoordinator._source_text)."""
    if ev is None:
        return ""
    return str(getattr(ev, "extracted_text", "") or "") or str(getattr(ev, "content_excerpt", "") or "")


def is_grounded(raw_text: str, value: Any, unit: str, ev: Any) -> bool:
    """The value is a number of its quote and the quote is in the page."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    raw = str(raw_text or "")
    if not raw.strip():
        return False
    try:
        return bool(grounding.value_in_quote(v, unit, raw)
                    and grounding.quote_in_source(raw, source_text(ev)))
    except Exception:
        return False


def _evidence(locker: Any, evidence_id: str, cache: Dict[str, Any]) -> Any:
    if not evidence_id or locker is None:
        return None
    if evidence_id not in cache:
        try:
            cache[evidence_id] = locker.get_evidence(evidence_id)
        except Exception:
            cache[evidence_id] = None
    return cache[evidence_id]


def _score(ev: Any) -> float:
    try:
        return float(getattr(ev, "importance_score", 0.0) or getattr(ev, "relevance_score", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _clamp(value: float) -> float:
    return round(max(0.0, min(1.0, float(value))), 4)


def _locker_sections(locker: Any) -> Dict[str, List[str]]:
    """{evidence id: [chapters whose sources list it]} from the locker's
    section map (insertion order of the chapters)."""
    out: Dict[str, List[str]] = {}
    try:
        mapping = dict(getattr(locker, "_section_evidence", {}) or {})
    except Exception:
        mapping = {}
    for sid, ids in mapping.items():
        for eid in ids or []:
            lst = out.setdefault(str(eid), [])
            if str(sid) not in lst:
                lst.append(str(sid))
    return out


def section_rank_key(sid: Any) -> Tuple[int, Any]:
    """Natural order of chapter ids ('2' before '10'; '_x' last)."""
    s = str(sid or "")
    if re.fullmatch(r"\d+", s):
        return (0, int(s))
    if s.startswith("_") or not s:
        return (2, s)
    return (1, s)


def _section_order(ledger: Any, sections: Iterable[str]) -> Dict[str, int]:
    order: List[str] = []
    for sid in list(getattr(ledger, "section_order", None) or []):
        if str(sid) not in order:
            order.append(str(sid))
    rest = sorted({str(s) for s in sections if str(s) not in order}, key=section_rank_key)
    return {sid: i for i, sid in enumerate(order + rest)}


def _close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol * max(abs(a), abs(b), 1e-12)


# ----------------------------------------------------------------------
# the fact table
# ----------------------------------------------------------------------

def build_facts(points: Any, locker: Any, policy: Any, *, ledger: Any = None,
                key_number_ids: Iterable[str] = (), max_facts: int = 400
                ) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """(facts, excluded counts) of the raw store's points.

    ``policy``: a ``chartkit.data_layer.SourcePolicy`` or a domain list
    (None = the default primary domains). ``ledger``: the report's
    ``ClaimsLedger`` (links facts to its numeric claims, gives the chapter
    order). ``key_number_ids``: the claim ids the executive summary shows.
    """
    excluded = {k: 0 for k in EXCLUDED_KEYS}
    pol = dl._policy(policy if policy is not None else dl.DEFAULT_PRIMARY_DOMAINS)
    ev_cache: Dict[str, Any] = {}
    ev_sections = _locker_sections(locker)
    rows: List[Dict[str, Any]] = []
    for idx, raw_point in enumerate(points or []):
        dp = _as_point(raw_point)
        raw_text = str(getattr(dp, "raw_text", "") or "")
        if getattr(dp, "is_derived", False):
            excluded["derived"] += 1
            continue
        low = raw_text.strip().lower()
        if low.startswith("fermi") or low.startswith("interpolated"):
            excluded["fermi"] += 1
            continue
        eid = str(getattr(dp, "evidence_id", "") or "")
        ev = _evidence(locker, eid, ev_cache)
        if ev is None:
            excluded["no_evidence"] += 1
            continue
        mkey = dl.metric_key(getattr(dp, "metric_name", ""))
        if not mkey:
            excluded["no_metric"] += 1
            continue
        base_metric, qualifier = forms.split_metric_key(mkey)
        scope = qualifier[1:] if qualifier.startswith("｜") else qualifier
        subject = dl.spelling(getattr(dp, "subject", ""))
        ekey = dl.entity_base_key(subject)
        if not ekey:
            # a market-level value with no named subject: the aggregate
            if not _MARKET_METRIC.search(unicodedata.normalize("NFKC", base_metric).lower()):
                excluded["no_subject"] += 1
                continue
            ekey, subject = AGGREGATE_ENTITY, ""
        try:
            value = float(getattr(dp, "value", None))
        except (TypeError, ValueError):
            value = float("nan")
        if not math.isfinite(value):
            excluded["bad_value"] += 1
            continue
        unit = str(getattr(dp, "unit", "") or "")
        base_unit, factor, _label = dl.parse_unit(unit)
        if not base_unit:
            excluded["bad_unit"] += 1
            continue
        gran, period, known = dl._period_of(dp)
        if not known:
            excluded["period_unknown"] += 1
            continue
        if not is_grounded(raw_text, value, unit, ev):
            excluded["not_grounded"] += 1
            continue
        basis = dl._point_basis(dp, pol)
        url = str(getattr(ev, "url", "") or "")
        sid = str(getattr(dp, "section_id", "") or "")
        if sid:
            sections = [sid]
        else:
            sections = list(ev_sections.get(str(getattr(ev, "id", "") or ""), []))
            ref = str(getattr(ev, "section_reference", "") or "")
            if not sections and ref:
                sections = [ref]
        importance = (_score(ev) or DEFAULT_IMPORTANCE) + (
            PRIMARY_BASIS_BONUS if basis == dl.BASIS_PUBLISHED else 0.0)
        span = dl._period_span(dp)
        rows.append({
            "idx": idx, "subject": subject, "raw_ekey": ekey,
            "metric_spelled": dl.spelling(getattr(dp, "metric_name", "")),
            "metric_key": mkey, "base_metric": base_metric, "scope": scope,
            "period": period, "year": dl.coerce_year(period), "granularity": gran,
            "fiscal": bool(dl._fiscal_marked(dp)), "span": list(span) if span else None,
            "forecast": bool(getattr(dp, "is_forecast", False)),
            "value": value, "unit": dl.spelling(unit), "base_unit": base_unit, "factor": float(factor),
            "base_value": value * float(factor), "basis": basis,
            "evidence_id": str(getattr(ev, "id", "") or eid), "url": url,
            "canonical_url": forms.canonical_url(url),
            "title": str(getattr(ev, "title", "") or getattr(dp, "source_title", "") or ""),
            "raw_text": raw_text, "published_date": str(getattr(ev, "published_date", "") or ""),
            "sections": sections, "importance": _clamp(importance),
        })

    # report-wide entity aliases (トヨタ / Toyota; a prefix only when the
    # amounts both report agree) — the data layer's conservative rule
    best_first = sorted(rows, key=lambda r: (_BASIS_RANK.get(r["basis"], 9), -r["importance"],
                                             r["canonical_url"], r["idx"]))
    cells: Dict[str, Dict[Tuple[str, str, str, str], float]] = {}
    for r in best_first:
        if r["raw_ekey"] == AGGREGATE_ENTITY or not r["period"]:
            continue
        cell = (r["metric_key"], r["base_unit"], r["granularity"], r["period"])
        cells.setdefault(r["raw_ekey"], {}).setdefault(cell, r["base_value"])
    for r in rows:
        # a name with no dated value still joins its katakana / Latin twin
        if r["raw_ekey"] != AGGREGATE_ENTITY:
            cells.setdefault(r["raw_ekey"], {})
    alias = dl.resolve_entity_aliases(cells) if cells else {}
    entity_names, metric_names = dl._Spellings(), dl._Spellings()
    for r in rows:
        r["entity_key"] = alias.get(r["raw_ekey"], r["raw_ekey"])
        entity_names.add(r["entity_key"], r["subject"])
        metric_names.add(r["metric_key"], r["metric_spelled"])

    # one fact per page and cell; two values of one page for one cell are
    # an ambiguous extraction and both are left out
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for r in rows:
        cell = (r["canonical_url"], r["entity_key"], r["metric_key"], r["base_unit"], r["granularity"],
                r["period"], tuple(r["span"]) if r["span"] else None, r["fiscal"], r["forecast"])
        groups.setdefault(cell, []).append(r)
    kept: List[Dict[str, Any]] = []
    for cell, members in groups.items():
        values = [m["base_value"] for m in members]
        if not _close(max(values), min(values), SAME_SOURCE_TOLERANCE):
            excluded["same_source_conflict"] += len(members)
            continue
        members = sorted(members, key=lambda m: (_BASIS_RANK.get(m["basis"], 9), -m["importance"], m["idx"]))
        first = dict(members[0])
        for m in members[1:]:
            for sid in m["sections"]:
                if sid not in first["sections"]:
                    first["sections"] = first["sections"] + [sid]
            first["importance"] = max(first["importance"], m["importance"])
        kept.append(first)

    # ledger links
    ledger_index = _ledger_index(ledger)
    key_ids = {str(k) for k in (key_number_ids or [])}
    facts: List[Dict[str, Any]] = []
    for r in kept:
        entity = "" if r["entity_key"] == AGGREGATE_ENTITY else entity_names.get(r["entity_key"], r["subject"])
        fact = {
            "id": "", "layer": LAYER_FACT, "ledger_id": None, "key_number": False,
            "entity": entity, "entity_key": r["entity_key"],
            "metric": metric_names.get(r["metric_key"], r["metric_spelled"]) or r["metric_key"],
            "metric_key": r["metric_key"], "base_metric": r["base_metric"], "scope": r["scope"],
            "period": r["period"], "year": r["year"], "granularity": r["granularity"],
            "fiscal": r["fiscal"], "span": r["span"], "forecast": r["forecast"],
            "value": r["value"], "unit": r["unit"], "base_unit": r["base_unit"], "factor": r["factor"],
            "base_value": r["base_value"], "basis": r["basis"],
            "evidence_id": r["evidence_id"], "url": r["url"], "canonical_url": r["canonical_url"],
            "title": r["title"], "raw_text": r["raw_text"], "published_date": r["published_date"],
            "sections": list(r["sections"]), "importance": r["importance"],
        }
        lid = _ledger_match(fact, r["raw_ekey"], ledger_index)
        if lid:
            fact["ledger_id"] = lid
            fact["key_number"] = lid in key_ids
        facts.append(fact)

    # order, cap, ids
    order = _section_order(ledger, (s for f in facts for s in f["sections"]))

    def sort_key(f: Dict[str, Any]) -> Tuple[Any, ...]:
        rank = min((order.get(s, len(order)) for s in f["sections"]), default=len(order))
        return (rank, f["entity_key"], f["metric_key"], str(f["period"] or ""), f["canonical_url"],
                f["base_unit"], bool(f["forecast"]), bool(f["fiscal"]), str(f["span"]),
                f["base_value"], f["evidence_id"])

    facts.sort(key=sort_key)
    cap = max(0, int(max_facts))
    if len(facts) > cap:
        keep = sorted(range(len(facts)), key=lambda i: (-facts[i]["importance"], i))[:cap]
        excluded["cap"] = len(facts) - cap
        keep_set = set(keep)
        facts = [f for i, f in enumerate(facts) if i in keep_set]
    for n, fact in enumerate(facts, 1):
        fact["id"] = new_id("f", n)
    return facts, excluded


def _ledger_index(ledger: Any) -> Dict[Tuple[str, str, str, str], List[Tuple[str, float]]]:
    """(entity key, metric key, period, base unit) -> [(claim id, base value)]."""
    index: Dict[Tuple[str, str, str, str], List[Tuple[str, float]]] = {}
    if ledger is None:
        return index
    try:
        claims = ledger.numeric() if hasattr(ledger, "numeric") else [
            c for c in (getattr(ledger, "claims", None) or []) if c.get("kind") == "numeric"]
    except Exception:
        claims = []
    for claim in claims:
        try:
            base_unit, factor, _l = dl.parse_unit(claim.get("unit") or "")
            base = float(claim.get("value")) * float(factor)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(base):
            continue
        key = (dl.entity_base_key(claim.get("entity") or ""), dl.metric_key(claim.get("metric") or ""),
               str(claim.get("period") or ""), base_unit)
        index.setdefault(key, []).append((str(claim.get("id") or ""), base))
    for lst in index.values():
        lst.sort()
    return index


def _ledger_match(fact: Dict[str, Any], raw_ekey: str,
                  index: Dict[Tuple[str, str, str, str], List[Tuple[str, float]]]) -> Optional[str]:
    if not index:
        return None
    names = [raw_ekey, fact["entity_key"], dl.entity_base_key(fact["entity"])]
    if fact["entity_key"] == AGGREGATE_ENTITY:
        names += ["全体", ""]
    seen = set()
    for name in names:
        key = (name, fact["metric_key"], str(fact["period"] or ""), fact["base_unit"])
        if key in seen:
            continue
        seen.add(key)
        for cid, base in index.get(key, []):
            if cid and _close(base, fact["base_value"], LEDGER_TOLERANCE):
                return cid
    return None


def build_statements(ledger: Any, max_statements: int = 300) -> List[Dict[str, Any]]:
    """The ledger's statement claims, most important first (ties: id)."""
    if ledger is None:
        return []
    try:
        claims = ledger.statements() if hasattr(ledger, "statements") else [
            c for c in (getattr(ledger, "claims", None) or []) if c.get("kind") == "statement"]
    except Exception:
        claims = []
    ranked = sorted((c for c in claims if isinstance(c, dict) and c.get("text")),
                    key=lambda c: (-float(c.get("importance") or 0.0), str(c.get("id") or "")))
    out = []
    for c in ranked[:max(0, int(max_statements))]:
        out.append({"id": str(c.get("id") or ""), "layer": LAYER_FACT, "text": str(c.get("text") or ""),
                    "sections": [str(s) for s in c.get("sections") or []],
                    "urls": [str(u) for u in c.get("source_urls") or []],
                    "evidence_ids": [str(e) for e in c.get("evidence_ids") or []],
                    "importance": float(c.get("importance") or 0.0)})
    return out
