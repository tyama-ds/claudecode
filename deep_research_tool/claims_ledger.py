"""
Report-level claims ledger (no LLM calls).

One list of what the collected evidence says, over the whole report:

- numeric claims: every value of the chapter catalogs' series
  (``chartkit.data_layer.build_section_catalog``), one claim per
  (entity, metric, period, base unit) — a value two chapters use is ONE
  claim that lists both chapters; what other sources say about the same
  cell is kept as ``alternatives`` (never averaged)
- statement claims: the key points of the collected sources,
  deduplicated report-wide (``report.length_planner.dedupe_units``: the
  match is lexical, so paraphrases stay separate)

Uses: the chapters' share of the body budget (``weights``), the text a
chapter is matched against before it is written (``profile_texts``),
the key numbers of the executive summary (``key_numbers``). ``alternatives``,
``derived_from`` and ``series_ref`` are kept for the later stage that
compares and derives values.

File: ``claims_<session>.json`` = {"version": 1, "claims": [...]}.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

LEDGER_VERSION = 1

KIND_NUMERIC = "numeric"
KIND_STATEMENT = "statement"

# importance of a claim whose source was never scored
DEFAULT_IMPORTANCE = 0.5
# a value a primary source published counts for more
PRIMARY_BASIS_BONUS = 0.1
# every further chapter that supports the claim, up to the cap
CHAPTER_SUPPORT_BONUS = 0.05
CHAPTER_SUPPORT_BONUS_MAX = 0.15
# share of a claim's importance a chapter other than its origin gets in
# the budget weights (the claim is told once, in its origin chapter)
SHARED_CLAIM_WEIGHT = 0.5
# a source without key points counts once, by the start of its text
# (the same rule as report_scale.evidence_units)
EXCERPT_CHARS = 200
# key numbers: at most this many values of one (entity, metric)
KEY_NUMBERS_PER_SERIES = 2
# key numbers: bases that are never offered (computed, not sourced)
KEY_NUMBERS_EXCLUDED_BASIS: Tuple[str, ...] = ("導出", "推定")


def _get(obj: Any, name: str, default: Any = None) -> Any:
    """Attribute or dict key (parts are objects in a run, dicts when
    they were read back from a saved session)."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _part_fields(part: Any) -> Dict[str, Any]:
    url = _get(part, "source_url") or _get(part, "url") or ""
    title = _get(part, "source_title") or _get(part, "title") or ""
    text = _get(part, "processed_content") or _get(part, "content") or ""
    score = _get(part, "importance_score") or _get(part, "relevance_score") or 0.0
    try:
        score = float(score)
    except (TypeError, ValueError):
        score = 0.0
    points = [str(p).strip() for p in (_get(part, "key_points") or []) if str(p).strip()]
    return {"url": str(url), "title": str(title), "text": str(text),
            "score": score, "points": points}


def _clamp(value: float) -> float:
    return round(max(0.0, min(1.0, float(value))), 4)


def _format_value(value: Any) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if v == int(v) and abs(v) < 1e15:
        return f"{int(v):,}"
    return f"{v:,.4f}".rstrip("0").rstrip(".")


def _catalog_list(catalogs: Any) -> List[Tuple[str, Any]]:
    """[(section id, catalog)] from a {section: catalog} map or a list
    of catalogs (each knows its ``section_id``)."""
    if not catalogs:
        return []
    if isinstance(catalogs, dict):
        items = list(catalogs.items())
    else:
        items = [(getattr(c, "section_id", ""), c) for c in catalogs]
    return [(str(sid), cat) for sid, cat in items
            if cat is not None and getattr(cat, "series", None)]


class ClaimsLedger:
    """The claims of one report (plain dicts, JSON-serializable)."""

    def __init__(self, claims: Optional[List[Dict[str, Any]]] = None,
                 sections: Optional[Iterable[str]] = None):
        self.claims: List[Dict[str, Any]] = list(claims or [])
        # report order of the chapters the ledger was built over
        self.section_order: List[str] = [str(s) for s in (sections or [])]
        for claim in self.claims:
            for sid in claim.get("sections") or []:
                if sid not in self.section_order:
                    self.section_order.append(sid)

    # -- lookups ------------------------------------------------------------

    def get(self, claim_id: str) -> Optional[Dict[str, Any]]:
        for claim in self.claims:
            if claim.get("id") == claim_id:
                return claim
        return None

    def numeric(self) -> List[Dict[str, Any]]:
        return [c for c in self.claims if c.get("kind") == KIND_NUMERIC]

    def statements(self) -> List[Dict[str, Any]]:
        return [c for c in self.claims if c.get("kind") == KIND_STATEMENT]

    def for_section(self, sid: str) -> List[Dict[str, Any]]:
        sid = str(sid)
        return [c for c in self.claims if sid in (c.get("sections") or [])]

    # -- the fixed interface ------------------------------------------------

    def weights(self) -> Dict[str, float]:
        """Per chapter, the importance of the claims it supports: full
        for the chapter a claim comes from, ``SHARED_CLAIM_WEIGHT`` of
        it for the other chapters that support it. Every chapter the
        ledger was built over is listed (0.0 = no claim)."""
        out: Dict[str, float] = {sid: 0.0 for sid in self.section_order}
        for claim in self.claims:
            importance = float(claim.get("importance") or 0.0)
            origin = claim.get("origin_section")
            for sid in claim.get("sections") or []:
                share = 1.0 if sid == origin else SHARED_CLAIM_WEIGHT
                out[sid] = out.get(sid, 0.0) + importance * share
        return {sid: round(w, 4) for sid, w in out.items()}

    def profile_texts(self, sid: str) -> List[Tuple[str, float]]:
        """(text, importance) of the claims chapter ``sid`` supports,
        most important first: what the chapter is about before its
        body exists."""
        claims = sorted(self.for_section(sid),
                        key=lambda c: -float(c.get("importance") or 0.0))
        return [(str(c.get("text") or ""), float(c.get("importance") or 0.0))
                for c in claims if c.get("text")]

    def key_numbers(self, n: int = 8,
                    exclude_basis: Tuple[str, ...] = KEY_NUMBERS_EXCLUDED_BASIS
                    ) -> List[Dict[str, Any]]:
        """Up to ``n`` numeric claims, most important first (the later
        period first among equals), at most ``KEY_NUMBERS_PER_SERIES``
        of one entity and metric while others are left.

        A value the program worked out (basis 導出 / 推定: a CAGR, an
        interpolated year) is no sourced number and is never offered
        (``exclude_basis``; pass ``()`` for every claim)."""
        excluded = set(exclude_basis or ())
        ranked = sorted(
            (c for c in self.numeric() if str(c.get("basis") or "") not in excluded),
            key=lambda c: (-float(c.get("importance") or 0.0),
                           _reverse_text(str(c.get("period") or "")),
                           str(c.get("id") or "")))
        chosen: List[Dict[str, Any]] = []
        rest: List[Dict[str, Any]] = []
        per_series: Dict[Tuple[str, str], int] = {}
        for claim in ranked:
            key = (str(claim.get("entity") or ""), str(claim.get("metric") or ""))
            if per_series.get(key, 0) < KEY_NUMBERS_PER_SERIES:
                per_series[key] = per_series.get(key, 0) + 1
                chosen.append(claim)
            else:
                rest.append(claim)
        picked = (chosen + rest)[:max(0, int(n))]
        return [self.key_number(c) for c in picked]

    @staticmethod
    def key_number(claim: Dict[str, Any]) -> Dict[str, Any]:
        """A numeric claim as the executive summary shows it."""
        label = " ".join(p for p in (claim.get("entity"), claim.get("metric"),
                                     claim.get("period")) if p)
        urls = claim.get("source_urls") or []
        url = urls[0] if urls else ""
        return {
            "id": claim.get("id"),
            "label": label,
            "value": claim.get("value"),
            "unit": claim.get("unit") or "",
            "text": claim.get("text") or "",
            "entity": claim.get("entity") or "",
            "metric": claim.get("metric") or "",
            "period": claim.get("period") or "",
            "basis": claim.get("basis") or "",
            "forecast": bool(claim.get("forecast")),
            "source": claim.get("source_title") or url,
            "source_url": url,
            "evidence_ids": list(claim.get("evidence_ids") or []),
            "sections": list(claim.get("sections") or []),
            "importance": float(claim.get("importance") or 0.0),
        }

    # -- file ---------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {"version": LEDGER_VERSION, "sections": list(self.section_order),
                "claims": [dict(c) for c in self.claims]}

    def save(self, path) -> Path:
        """Write the ledger atomically (temp file + rename)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path) -> "ClaimsLedger":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):          # a bare list of claims
            data = {"claims": data}
        return cls(claims=[dict(c) for c in data.get("claims") or []],
                   sections=data.get("sections") or [])


def _reverse_text(text: str) -> Tuple[int, ...]:
    """Sort key that puts the later period ('2024' before '2023') first."""
    return tuple(-ord(ch) for ch in text)


# ----------------------------------------------------------------------
# building
# ----------------------------------------------------------------------

class _EvidenceIndex:
    """The locker by id, by (chapter, URL) and by URL."""

    def __init__(self, locker):
        self.by_id: Dict[str, Any] = {}
        self.by_section_url: Dict[Tuple[str, str], Any] = {}
        self.by_url: Dict[str, Any] = {}
        items = []
        if locker is not None:
            try:
                items = list(locker.get_all_evidence())
            except Exception:
                items = []
        for ev in items:
            eid = str(getattr(ev, "id", "") or "")
            url = str(getattr(ev, "url", "") or "")
            sid = str(getattr(ev, "section_reference", "") or "")
            if eid:
                self.by_id[eid] = ev
            if url:
                self.by_section_url.setdefault((sid, url), ev)
                self.by_url.setdefault(url, ev)

    def find(self, sid: str, url: str):
        return self.by_section_url.get((sid, url)) or self.by_url.get(url)

    @staticmethod
    def score(ev) -> float:
        if ev is None:
            return 0.0
        try:
            return float(getattr(ev, "importance_score", 0.0)
                         or getattr(ev, "relevance_score", 0.0) or 0.0)
        except (TypeError, ValueError):
            return 0.0


def _support_bonus(sections: List[str]) -> float:
    return min(CHAPTER_SUPPORT_BONUS_MAX,
               CHAPTER_SUPPORT_BONUS * max(0, len(sections) - 1))


def _statement_units(parts_by_section: Dict[str, Any], index: _EvidenceIndex
                     ) -> List[Dict[str, Any]]:
    """Every statement with where it comes from, in report order (before
    the report-wide dedupe)."""
    units: List[Dict[str, Any]] = []
    for sid, parts in (parts_by_section or {}).items():
        sid = str(sid)
        for part in parts or []:
            f = _part_fields(part)
            texts = f["points"] or ([f["text"].strip()[:EXCERPT_CHARS]]
                                    if f["text"].strip() else [])
            ev = index.find(sid, f["url"])
            score = f["score"] or index.score(ev)
            for text in texts:
                units.append({"text": text, "section": sid, "url": f["url"],
                              "title": f["title"], "score": score,
                              "evidence_id": str(getattr(ev, "id", "") or "")})
    return units


def statement_units(parts_by_section: Optional[Dict[str, Any]], evidence_locker=None
                    ) -> List[Dict[str, Any]]:
    """The statements of the collected sources BEFORE the report-wide
    dedupe: [{"text", "section", "url", "title", "score", "evidence_id"}]
    in report order. The ledger merges near-identical statements (and
    with them two sources that say the opposite in nearly the same
    words); the insight cross-checks read these units instead."""
    return _statement_units(dict(parts_by_section or {}), _EvidenceIndex(evidence_locker))


def _statement_claims(parts_by_section: Dict[str, Any], index: _EvidenceIndex
                      ) -> List[Dict[str, Any]]:
    from .report.length_planner import DUP_SIMILARITY, _jaccard_bigram, dedupe_units

    # every statement with where it comes from, in report order
    units = _statement_units(parts_by_section, index)

    unique = dedupe_units([u["text"] for u in units])
    position = {text: i for i, text in enumerate(unique)}
    groups: List[List[Dict[str, Any]]] = [[] for _ in unique]
    for unit in units:
        text = unit["text"]
        idx = position.get(text)
        if idx is None:
            # a near-duplicate: it belongs to the first statement it repeats
            idx = next((i for i, seen in enumerate(unique)
                        if _jaccard_bigram(text, seen) > DUP_SIMILARITY), None)
        if idx is not None:
            groups[idx].append(unit)

    claims = []
    for text, members in zip(unique, groups):
        if not members:
            continue
        sections, evidence_ids, urls = [], [], []
        for m in members:
            if m["section"] not in sections:
                sections.append(m["section"])
            if m["evidence_id"] and m["evidence_id"] not in evidence_ids:
                evidence_ids.append(m["evidence_id"])
            if m["url"] and m["url"] not in urls:
                urls.append(m["url"])
        base = max((m["score"] for m in members), default=0.0) or DEFAULT_IMPORTANCE
        claims.append({
            "id": "", "kind": KIND_STATEMENT,
            "origin_section": sections[0], "sections": sections,
            "text": text, "entity": "", "metric": "", "period": "",
            "value": None, "unit": "", "basis": "", "forecast": False,
            "evidence_ids": evidence_ids, "source_urls": urls,
            "source_title": members[0]["title"],
            "importance": _clamp(base + _support_bonus(sections)),
            "alternatives": [], "derived_from": [], "series_ref": None,
        })
    return claims


def _alternative(value: Any, unit: str, source: Optional[Dict[str, Any]],
                 basis: str = "") -> Dict[str, Any]:
    source = source or {}
    return {"value": value, "unit": unit,
            "evidence_id": str(source.get("evidence_id") or ""),
            "url": str(source.get("url") or ""), "basis": basis or ""}


def _add_alternative(claim: Dict[str, Any], alt: Dict[str, Any]) -> None:
    key = (alt["value"], alt["unit"], alt["evidence_id"], alt["url"])
    for seen in claim["alternatives"]:
        if (seen["value"], seen["unit"], seen["evidence_id"], seen["url"]) == key:
            return
    claim["alternatives"].append(alt)


def _numeric_claims(catalogs: Any, index: _EvidenceIndex,
                    url_scores: Dict[str, float]) -> List[Dict[str, Any]]:
    from .chartkit import data_layer as dl

    by_key: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    base_scores: Dict[int, float] = {}
    order: List[Dict[str, Any]] = []
    for sid, cat in _catalog_list(catalogs):
        labels_map = getattr(cat, "labels", {}) or {}
        for key, series in (getattr(cat, "series", {}) or {}).items():
            labels = list(labels_map.get(getattr(series, "labels_ref", ""), []) or [])
            kind = getattr(series, "kind", "")
            metric = getattr(series, "metric", "") or ""
            m_key = getattr(series, "metric_key", "") or dl.metric_key(metric)
            base_unit = getattr(series, "base_unit", "") or ""
            unit = getattr(series, "unit", "") or ""
            factor = float(getattr(series, "scale_factor", 1.0) or 1.0)
            values = list(getattr(series, "values", []) or [])
            basis_list = list(getattr(series, "basis", []) or [])
            sources = list(getattr(series, "sources", []) or [])
            alternatives = list(getattr(series, "alternatives", []) or [])
            for i, value in enumerate(values):
                if value is None:
                    continue
                label = labels[i] if i < len(labels) else ""
                if kind == "comparison":
                    entity = label
                    year = getattr(series, "year", None)
                    period = getattr(series, "period", "") or (str(year) if year else "")
                else:
                    entity = getattr(series, "entity", "") or ""
                    period = label
                source = (sources[i] if i < len(sources) else None) or {}
                basis = (basis_list[i] if i < len(basis_list) else None) or ""
                dedup = (dl.entity_base_key(entity), m_key, str(period), base_unit)
                ev = index.by_id.get(str(source.get("evidence_id") or ""))
                url = str(source.get("url") or "")
                score = (index.score(ev) or url_scores.get(url, 0.0)
                         or index.score(index.by_url.get(url)) or DEFAULT_IMPORTANCE)
                alts = [_alternative(a.get("value"), unit, a.get("source"), a.get("basis") or "")
                        for a in (alternatives[i] if i < len(alternatives) else []) or []]
                claim = by_key.get(dedup)
                if claim is None:
                    shown = " ".join(p for p in (entity, metric, str(period)) if p)
                    claim = {
                        "id": "", "kind": KIND_NUMERIC,
                        "origin_section": sid, "sections": [sid],
                        "text": f"{shown}: {_format_value(value)}{unit}",
                        "entity": entity, "metric": metric, "period": str(period),
                        "value": value, "unit": unit, "basis": basis,
                        "forecast": bool(source.get("forecast")),
                        "evidence_ids": [str(source["evidence_id"])] if source.get("evidence_id") else [],
                        "source_urls": [url] if url else [],
                        "source_title": str(source.get("title") or ""),
                        "importance": 0.0,
                        "alternatives": [], "derived_from": [],
                        "series_ref": {"section": sid, "key": key, "index": i},
                        "_base_value": float(value) * (1.0 if base_unit == "%" else factor),
                    }
                    by_key[dedup] = claim
                    base_scores[id(claim)] = score
                    order.append(claim)
                else:
                    if sid not in claim["sections"]:
                        claim["sections"].append(sid)
                    base = float(value) * (1.0 if base_unit == "%" else factor)
                    same = abs(base - claim["_base_value"]) <= 1e-9 * max(1.0, abs(base))
                    if same:
                        # the same value again: one more supporter
                        eid = str(source.get("evidence_id") or "")
                        if eid and eid not in claim["evidence_ids"]:
                            claim["evidence_ids"].append(eid)
                        if url and url not in claim["source_urls"]:
                            claim["source_urls"].append(url)
                        base_scores[id(claim)] = max(base_scores[id(claim)], score)
                    else:
                        # another chapter (or series) chose another value
                        # for the same cell: kept beside the first one
                        _add_alternative(claim, _alternative(value, unit, source, basis))
                for alt in alts:
                    if alt["url"] in claim["source_urls"] and alt["value"] == claim["value"] \
                            and alt["unit"] == claim["unit"]:
                        continue
                    _add_alternative(claim, alt)
    for claim in order:
        bonus = _support_bonus(claim["sections"])
        if claim["basis"] == dl.BASIS_PUBLISHED:
            bonus += PRIMARY_BASIS_BONUS
        claim["importance"] = _clamp(base_scores[id(claim)] + bonus)
        claim.pop("_base_value", None)
    return order


def build_ledger(parts_by_section: Optional[Dict[str, Any]], evidence_locker=None,
                 catalogs: Any = None) -> ClaimsLedger:
    """Build the report's ledger.

    ``parts_by_section``: {chapter id: the sources collected for it}
    in report order (objects with source_url / key_points /
    processed_content / importance_score, or the dicts a session
    stores). ``evidence_locker``: where evidence ids and importance
    scores are looked up (may be None). ``catalogs``: the chapter
    catalogs of ``chartkit.data_layer.build_section_catalog`` as
    {chapter id: catalog} or a list; None / empty = statement claims
    only.

    Statement claims are numbered first (their ids stay the same when
    the ledger is built again once the catalogs exist), numeric claims
    after them.
    """
    parts_by_section = dict(parts_by_section or {})
    index = _EvidenceIndex(evidence_locker)
    url_scores: Dict[str, float] = {}
    for parts in parts_by_section.values():
        for part in parts or []:
            f = _part_fields(part)
            if f["url"] and f["score"]:
                url_scores[f["url"]] = max(url_scores.get(f["url"], 0.0), f["score"])

    claims = _statement_claims(parts_by_section, index)
    claims += _numeric_claims(catalogs, index, url_scores)
    for n, claim in enumerate(claims, 1):
        claim["id"] = f"c{n:04d}"
    sections = [str(sid) for sid in parts_by_section]
    for sid, _cat in _catalog_list(catalogs):
        if sid not in sections:
            sections.append(sid)
    return ClaimsLedger(claims, sections=sections)
