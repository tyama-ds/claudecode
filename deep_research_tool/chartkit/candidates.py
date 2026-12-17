"""
Chart candidates of a chapter, enumerated and scored by program.

The figure-first pipeline does not ask an LLM to design charts: every
chart the chapter's catalog allows is listed here, each one passed
through the existing gates (``spec.validate_panels``: choose_form,
resolve, validate), described from its own values (``facts``) and scored.
The LLM only picks ids from the ranked list.

Nothing here invents a number: titles, the ``shows`` sentence and the
``key_values`` are templates over the resolved panel; values, units and
sources are the data layer's.

The classic style, or the new forms switched off, enumerates the five
old forms only.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from . import forms as _forms
from .data_layer import BASIS_ESTIMATED, BASIS_PUBLISHED, SectionCatalog
from .facts import _TIME_LABEL, fact_sentence, panel_facts, source_line
from .spec import FORMS, fix_title_unit, validate_panels

# ----------------------------------------------------------------------
# score weights (documented constants; the parts are stored with every
# candidate in figure_plan.json so a ranking can be read back)
# ----------------------------------------------------------------------

# the four parts of a score, each in 0..1; the weights sum to 1
SCORE_WEIGHTS = {"source": 0.30, "completeness": 0.20, "change": 0.25, "topic": 0.25}
# source = SOURCE_PRIMARY_WEIGHT x share of plotted values tagged 公表
#        + (1 - SOURCE_PRIMARY_WEIGHT) x min(1, distinct sources / SOURCE_COUNT_FULL)
SOURCE_PRIMARY_WEIGHT = 0.7
SOURCE_COUNT_FULL = 3
# topic: the candidate's tokens found in the chapter profile, weighted as
# web_images.score_candidate weights a context source (profile weights
# are at most 3; a candidate of fewer than 4 tokens counts as 4, more
# than 12 as 12)
TOPIC_PROFILE_MAX = 3.0
TOPIC_TOKENS = (4, 12)

# ----------------------------------------------------------------------
# enumeration caps (never silent: what is left out is counted in the
# returned stats and printed by the caller)
# ----------------------------------------------------------------------

MAX_SPECS_PER_FORM = 12        # specs tried per requested form and chapter
MAX_SPECS = 96                 # specs tried per chapter (all forms)
MAX_CANDIDATES = 40            # candidates kept per chapter after scoring

# the form shown first when two candidates of one series set score the
# same (the forms made for the shape come before the general ones)
FORM_PRIORITY = ("flow", "area", "donut", "slope", "rank", "ridge", "heatmap", "bubble", "scatter",
                 "spread", "line_period", "line_xy", "hbar", "bar", "stacked_hbar", "stacked_bar")

CAPTION_JA = "数値はデータ層の値（プログラムが選定）。"
CAPTION_EN = "Values come from the data layer (chosen by program)."

_ANNUAL = re.compile(r"^(?:19|20)\d{2}$")


# ----------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------

def _num(v: Any) -> Optional[float]:
    if isinstance(v, dict):
        v = v.get("y")
    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
        return float(v)
    return None


def series_identity(series: Any) -> str:
    """What a series IS, independent of its catalog key (keys are
    renumbered when the catalog changes): kind, display name and unit."""
    return "|".join((str(getattr(series, "kind", "") or ""), str(getattr(series, "name", "") or ""),
                     str(getattr(series, "unit", "") or "")))


def candidate_id(section_id: Any, form: str, identities: Iterable[str], ordered: bool = False) -> str:
    """'ch_<12 hex of sha1>' over the chapter, the drawn form and the
    series identities (in spec order for the forms whose order is the
    meaning — scatter / bubble —, sorted otherwise). The same data in the
    same form gives the same id on a resumed or revised run."""
    ids = list(identities)
    if not ordered:
        ids = sorted(ids)
    raw = "\x1f".join([str(section_id), str(form)] + ids)
    return "ch_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def _labels_of(cat: SectionCatalog, key: str) -> List[str]:
    s = cat.series[key]
    return [str(x) for x in cat.labels.get(s.labels_ref, [])]


def _points(cat: SectionCatalog, key: str) -> int:
    return sum(1 for v in cat.series[key].values if _num(v) is not None)


def _annual(cat: SectionCatalog, key: str) -> bool:
    s = cat.series[key]
    labels = _labels_of(cat, key)
    return bool(labels) and all(_ANNUAL.match(lab) for lab, v in zip(labels, s.values) if _num(v) is not None)


def _spec(form: str, cat: SectionCatalog, keys: List[str], title: str) -> Dict[str, Any]:
    first = cat.series[keys[0]]
    return {
        "id": "c", "form": form, "title": title, "labels_ref": first.labels_ref,
        "series": [{"name": cat.series[k].name, "values_ref": k,
                    "role": "emphasis" if i == 0 else "context"} for i, k in enumerate(keys)],
        # validate needs both; they are replaced by the computed texts
        # once the panel is resolved (see _describe)
        "caption": CAPTION_JA, "judgment": "-",
    }


def _span(labels: List[str]) -> str:
    labels = [str(x) for x in labels if str(x)]
    if not labels:
        return ""
    return labels[0] if len(labels) == 1 else f"{labels[0]}〜{labels[-1]}"


def _names(names: List[str], most: int = 3) -> str:
    names = [n for n in names if n]
    return "、".join(names[:most]) + (f" ほか{len(names) - most}件" if len(names) > most else "")


# ----------------------------------------------------------------------
# enumeration
# ----------------------------------------------------------------------

def _requests(cat: SectionCatalog, data: Dict[str, Any], new_forms: bool) -> List[Tuple[str, List[str], str]]:
    """[(requested form, series keys, title)] — everything the catalog
    allows, in a fixed order (catalog key order inside each form)."""
    out: List[Tuple[str, List[str], str]] = []
    keys = list(cat.series)
    time_keys = [k for k in keys if cat.series[k].kind == "time"]
    cmp_keys = [k for k in keys if cat.series[k].kind == "comparison"]
    hints = _forms.drawable_forms(data, keys) if new_forms else {}

    # one series
    for k in time_keys:
        s, n = cat.series[k], _points(cat, k)
        fits = (hints.get(k) or {}).get("forms") or []
        if n >= 3 and _annual(cat, k):
            out.append(("line_xy", [k], f"{s.name}の推移"))
        elif "line_period" in fits:
            out.append(("line_period", [k], f"{s.name}の推移"))
        if "slope" in fits:
            out.append(("slope", [k], f"{s.name}の変化"))
        if n >= 3:
            out.append(("bar", [k], f"{s.name}の推移"))
    for k in cmp_keys:
        s = cat.series[k]
        fits = (hints.get(k) or {}).get("forms") or []
        if _points(cat, k) >= 3:
            out.append(("hbar", [k], f"{s.name}の比較"))
        if "donut" in fits:
            out.append(("donut", [k], f"{s.name}の構成"))
    for k in keys:
        if "spread" in ((hints.get(k) or {}).get("forms") or []):
            out.append(("spread", [k], f"{cat.series[k].name}：出典による値の違い"))

    # several series of one metric and unit over one label array (the
    # shape the five old forms can draw)
    groups: Dict[Tuple[str, str, str, str], List[str]] = {}
    for k in keys:
        s = cat.series[k]
        if _points(cat, k) >= 2:
            groups.setdefault((s.kind, s.metric, s.unit, s.labels_ref), []).append(k)
    for (kind, metric, _unit, _ref), members in groups.items():
        if kind == "time" and 2 <= len(members) and all(_annual(cat, k) for k in members):
            out.append(("line_xy", members[:8], f"{metric}の推移：{min(len(members), 8)}系列の比較"))
        elif kind == "comparison" and 2 <= len(members) <= 4:
            out.append(("bar", members, f"{metric}の比較"))

    if not new_forms:
        return out

    # the new forms' own sets (the enumerators the catalog hints use)
    for members in _forms.ridge_groups(data, keys):
        metric = cat.series[members[0]].metric
        out.append(("ridge", members[:_forms.RIDGE_SERIES[1]],
                    f"{metric}の推移：{min(len(members), _forms.RIDGE_SERIES[1])}系列の比較"))
    for members in _forms.heatmap_groups(data, keys):
        out.append(("heatmap", members[:_forms.HEATMAP_ROWS[1]],
                    f"{cat.series[members[0]].metric}の推移（一覧）"))
    for members in _forms.rank_groups(data, keys):
        out.append(("rank", members[:_forms.RANK_SERIES[1]],
                    f"{cat.series[members[0]].metric}の順位の推移"))
    pairs = _forms.scatter_pairs(data, keys)
    for a, b in pairs:
        out.append(("scatter", [a, b], f"{cat.series[a].name}と{cat.series[b].name}の関係"))
    for (a, b), sizes in _forms.bubble_sizes(data, keys, pairs).items():
        # one bubble per pair: the first size series that fits
        out.append(("bubble", [a, b, sizes[0]],
                    f"{cat.series[a].name}と{cat.series[b].name}の関係（円：{cat.series[sizes[0]].name}）"))
    for members in _forms.flow_groups(data, keys):
        part_of, _n = _forms.flow_part_names(data, members)
        out.append(("flow", members, f"{part_of or cat.series[members[0]].metric}の内訳"))
    for members in _forms.area_groups(data, keys):
        part_of, _n = _forms.area_part_names(data, members)
        entity = cat.series[members[0]].entity
        out.append(("area", members,
                    f"{entity} {part_of or cat.series[members[0]].metric}の内訳の推移".strip()))
    return out


# ----------------------------------------------------------------------
# description (templates over the resolved panel)
# ----------------------------------------------------------------------

def _series_points(panel: Dict[str, Any], s: Dict[str, Any]) -> List[Tuple[str, float]]:
    labels = [str(x) for x in panel.get("labels") or []]
    out = []
    for j, v in enumerate(s.get("values") or []):
        y = _num(v)
        if y is None:
            continue
        if isinstance(v, dict):
            x = v.get("x")
            lab = str(int(x)) if isinstance(x, float) and x.is_integer() else str(x)
        else:
            lab = labels[j] if j < len(labels) else str(j)
        out.append((lab, y))
    return out


def _axis_labels(panel: Dict[str, Any]) -> List[str]:
    labels = [str(x) for x in panel.get("labels") or []]
    if labels:
        return labels
    seen: List[str] = []
    for s in panel.get("series") or []:
        for lab, _v in _series_points(panel, s):
            if lab not in seen:
                seen.append(lab)
    return sorted(seen)


def key_values(panel: Dict[str, Any], most: int = 6) -> List[Dict[str, Any]]:
    """[{label, value, unit}] read from the resolved panel: for one
    series the first / last (a time series) or the largest / smallest (a
    comparison) and, where the facts have one, the change in %; for
    several series each one's last value (time) or largest value."""
    facts = panel_facts(panel)
    unit = str(facts.get("unit") or "")
    series = panel.get("series") or []
    out: List[Dict[str, Any]] = []

    def add(label: str, value: float, u: str) -> None:
        if len(out) < most and not any(o["label"] == label for o in out):
            out.append({"label": label, "value": value, "unit": u})

    if facts.get("kind") == "time":
        name = str(series[0].get("name") or "")
        for lab, v in (facts["first"], facts["last"]):
            add(f"{name} {lab}".strip(), v, unit)
        if facts.get("change_pct") is not None and not facts.get("not_judged"):
            add(f"{facts['first'][0]}→{facts['last'][0]}の変化率", round(facts["change_pct"], 1), "%")
        for lab, v in (facts["max"], facts["min"]):
            add(f"{name} {lab}".strip(), v, unit)
        return out
    if facts.get("kind") == "comparison":
        for lab, v in (facts["max"], facts["min"]):
            add(str(lab), v, unit)
        for lab, v in facts["points"]:
            add(str(lab), v, unit)
        return out
    for s in series:
        pts = _series_points(panel, s)
        if not pts:
            continue
        u = str(s.get("unit") or unit)
        name = str(s.get("name") or "")
        timed = all(_TIME_LABEL.match(lab) for lab, _v in pts)
        lab, v = pts[-1] if timed else max(pts, key=lambda p: p[1])
        add(f"{name} {lab}".strip(), v, u)
    return out


def shows_sentence(panel: Dict[str, Any]) -> str:
    """One Japanese sentence: what the chart shows (subject, unit, span,
    how many items) — a template, no judgment."""
    form = str(panel.get("form") or "")
    series = panel.get("series") or []
    names = [str(s.get("name") or "") for s in series]
    unit = str(panel.get("unit") or (series[0].get("unit") if series else "") or "")
    unit_text = f"（{unit}）" if unit else ""
    labels = _axis_labels(panel)
    span = _span(labels)
    n = len(series)
    if form in ("scatter", "bubble"):
        text = (f"{len(labels)}件について、{panel.get('x_title')}（{panel.get('x_unit')}）と"
                f"{panel.get('y_title')}（{panel.get('y_unit')}）の関係を示す")
        if form == "bubble":
            text += f"（円の面積は{panel.get('size_title')}（{panel.get('size_unit')}））"
        return text + "。"
    if form == "flow":
        return f"{panel.get('part_of') or names[0]}{unit_text}の内訳を、{len(labels)}件 × {n}区分で示す。"
    if form == "area":
        return f"{panel.get('part_of') or names[0]}{unit_text}の内訳（{n}区分）の{span}の推移を示す。"
    if form == "spread":
        return f"{panel.get('title') or names[0]}について、出典ごとの値{unit_text}を{n}出典で並べる。"
    if form == "donut":
        return f"{names[0]}{unit_text}の構成比を{len(labels)}項目で示す。"
    if form == "rank":
        return f"{_names(names)}の{n}系列について、順位の{span}の推移を示す。"
    if form == "heatmap":
        return f"{_names(names)}の{n}系列 × {len(labels)}期の値{unit_text}を色の濃淡で示す。"
    timed = form in ("line_xy", "line_period", "slope", "ridge") or (
        bool(labels) and all(_TIME_LABEL.match(lab) for lab in labels))
    if n == 1:
        if timed:
            return f"{names[0]}{unit_text}の{span}の推移を示す。"
        return f"{names[0]}{unit_text}を{len(labels)}項目で比べる。"
    if timed:
        return f"{_names(names)}の{n}系列{unit_text}を{span}で比べる。"
    return f"{_names(names)}の{n}系列{unit_text}を{len(labels)}項目で比べる。"


def _judgment(panel: Dict[str, Any]) -> str:
    """The computed 'what to look at' line: the fact sentence of a
    single-series panel, a neutral pointer otherwise."""
    fact = fact_sentence(panel_facts(panel))
    if fact:
        return fact + "。"
    form = str(panel.get("form") or "")
    if form in ("scatter", "bubble"):
        return "2つの指標の位置関係を見る。"
    if form in ("flow", "area", "donut"):
        return "内訳の大きさの違いを見る。"
    if form == "spread":
        return "出典による値の開きを見る。"
    if form == "rank":
        return "順位の入れ替わりを見る。"
    return "系列ごとの水準と動きの違いを見る。"


# ----------------------------------------------------------------------
# score
# ----------------------------------------------------------------------

def _cells(panel: Dict[str, Any]) -> List[Tuple[Optional[float], Any, Any]]:
    out = []
    for s in panel.get("series") or []:
        values = s.get("values") or []
        basis = list(s.get("basis") or []) + [None] * len(values)
        sources = list(s.get("sources") or []) + [None] * len(values)
        for v, b, src in zip(values, basis, sources):
            out.append((_num(v), b, src))
    return out


def _source_part(panel: Dict[str, Any]) -> float:
    cells = [(v, b, src) for v, b, src in _cells(panel) if v is not None]
    if not cells:
        return 0.0
    primary = sum(1 for _v, b, _s in cells if b == BASIS_PUBLISHED) / len(cells)
    distinct = {str(src.get("evidence_id") or src.get("url") or "") for _v, _b, src in cells
                if isinstance(src, dict)} - {""}
    count = min(1.0, len(distinct) / SOURCE_COUNT_FULL)
    return SOURCE_PRIMARY_WEIGHT * primary + (1.0 - SOURCE_PRIMARY_WEIGHT) * count


def _completeness_part(panel: Dict[str, Any]) -> float:
    cells = _cells(panel)
    if not cells:
        return 0.0
    good = sum(1 for v, b, _s in cells if v is not None and b != BASIS_ESTIMATED)
    return good / len(cells)


def _pearson(xs: List[float], ys: List[float]) -> float:
    n = min(len(xs), len(ys))
    if n < 3:
        return 0.0
    mx, my = sum(xs[:n]) / n, sum(ys[:n]) / n
    sxx = sum((x - mx) ** 2 for x in xs[:n])
    syy = sum((y - my) ** 2 for y in ys[:n])
    if sxx <= 0 or syy <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs[:n], ys[:n])) / math.sqrt(sxx * syy)


def _change_part(panel: Dict[str, Any]) -> float:
    """How large the difference the chart shows is, relative to its
    values: a time series' first-to-last move, a comparison's spread
    between the largest and the smallest value (the largest of the
    panel's series), a scatter's |correlation|."""
    form = str(panel.get("form") or "")
    series = panel.get("series") or []
    if form in ("scatter", "bubble") and len(series) >= 2:
        xs = [v for v in (_num(x) for x in series[0].get("values") or []) if v is not None]
        ys = [v for v in (_num(y) for y in series[1].get("values") or []) if v is not None]
        return abs(_pearson(xs, ys))
    best = 0.0
    for s in series:
        pts = _series_points(panel, s)
        if len(pts) < 2:
            continue
        values = [v for _l, v in pts]
        if all(_TIME_LABEL.match(lab) for lab, _v in pts) and form not in ("flow", "donut", "spread"):
            a, b = values[0], values[-1]
            scale = max(abs(a), abs(b))
            move = abs(b - a) / scale if scale > 0 else 0.0
        else:
            scale = max(abs(v) for v in values)
            move = (max(values) - min(values)) / scale if scale > 0 else 0.0
        best = max(best, min(1.0, move))
    return best


def _topic_part(panel: Dict[str, Any], profile: Optional[Dict[str, float]]) -> float:
    if not profile:
        return 0.0
    from ..report.web_images import tokens
    texts = [str(panel.get("title") or "")]
    for s in panel.get("series") or []:
        texts.append(str(s.get("name") or ""))
    texts += [str(x) for x in (panel.get("labels") or []) if not _TIME_LABEL.match(str(x))]
    for key in ("x_title", "y_title", "size_title", "part_of"):
        texts.append(str(panel.get(key) or ""))
    toks = tokens(" ".join(texts))
    hits = toks & profile.keys()
    if not toks or not hits:
        return 0.0
    denom = TOPIC_PROFILE_MAX * min(max(len(toks), TOPIC_TOKENS[0]), TOPIC_TOKENS[1])
    return min(1.0, sum(profile[t] for t in hits) / denom)


def score_panel(panel: Dict[str, Any], profile: Optional[Dict[str, float]] = None
                ) -> Tuple[float, Dict[str, float]]:
    """(score in 0..1, its parts {source, completeness, change, topic})."""
    parts = {"source": _source_part(panel), "completeness": _completeness_part(panel),
             "change": _change_part(panel), "topic": _topic_part(panel, profile)}
    parts = {k: round(max(0.0, min(1.0, v)), 4) for k, v in parts.items()}
    return round(sum(SCORE_WEIGHTS[k] * parts[k] for k in SCORE_WEIGHTS), 4), parts


def _form_rank(form: str) -> int:
    return FORM_PRIORITY.index(form) if form in FORM_PRIORITY else len(FORM_PRIORITY)


def sort_key(cand: Dict[str, Any]) -> Tuple[float, int, str]:
    """Best first: score, then the form made for the shape, then the id."""
    return (-float(cand.get("score") or 0.0), _form_rank(str(cand.get("form") or "")), str(cand.get("id") or ""))


# ----------------------------------------------------------------------
# the entry point
# ----------------------------------------------------------------------

def enumerate_candidates(catalog: SectionCatalog, style: str = "enhanced", new_forms: bool = True,
                         profile: Optional[Dict[str, float]] = None,
                         max_candidates: int = MAX_CANDIDATES,
                         stats: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Every chart the chapter's catalog allows, best first.

    Each candidate: {id, kind: "chart", section, form, form_requested,
    series_keys, series_identity, title, shows, key_values, source_line,
    claim_ids, score, score_parts, panel (resolved), duplicate_of}.
    ``duplicate_of`` names the better-placed candidate that draws the
    same set of series in another form (None for the first of a set).

    ``stats`` receives what happened: {"requested", "tried", "valid",
    "kept", "rejected": [{form, series, reason}], "dropped": {"per_form":
    {form: n}, "over_specs": n, "over_candidates": [ids]}}.
    """
    style = str(style or "classic")
    new_forms = bool(new_forms) and style == "enhanced"
    allowed = set(FORMS) | (set(_forms.NEW_FORMS) if new_forms else set())
    data = catalog.to_data(extended=new_forms)
    st: Dict[str, Any] = {"requested": 0, "tried": 0, "valid": 0, "kept": 0, "rejected": [],
                          "dropped": {"per_form": {}, "over_specs": 0, "over_candidates": []}}
    requests = [r for r in _requests(catalog, data, new_forms) if r[0] in allowed]
    # the forms made for a shape are tried first: where an old form over
    # the same series is replaced by one of them, the candidate keeps the
    # title written for the form that is drawn
    requests.sort(key=lambda r: _form_rank(r[0]))
    st["requested"] = len(requests)

    per_form: Dict[str, int] = {}
    todo: List[Tuple[str, List[str], str]] = []
    for form, keys, title in requests:
        if per_form.get(form, 0) >= MAX_SPECS_PER_FORM:
            st["dropped"]["per_form"][form] = st["dropped"]["per_form"].get(form, 0) + 1
            continue
        if len(todo) >= MAX_SPECS:
            st["dropped"]["over_specs"] += 1
            continue
        per_form[form] = per_form.get(form, 0) + 1
        todo.append((form, keys, title))
    st["tried"] = len(todo)

    found: Dict[str, Dict[str, Any]] = {}
    for form, keys, title in todo:
        spec = _spec(form, catalog, keys, title)
        valid, rejected = validate_panels([spec], data, style=style, new_forms=new_forms)
        if not valid:
            reason = rejected[0][1] if rejected else "?"
            st["rejected"].append({"form": form, "series": list(keys), "reason": str(reason)[:200]})
            continue
        panel = valid[0]
        final = str(panel.get("form") or form)
        if final not in allowed:
            st["rejected"].append({"form": form, "series": list(keys), "reason": f"form {final}"})
            continue
        used = [str(s.get("values_ref")) for s in panel.get("series") or []]
        used = [k for i, k in enumerate(used) if k in catalog.series and k not in used[:i]] or list(keys)
        identities = [series_identity(catalog.series[k]) for k in used]
        cid = candidate_id(catalog.section_id, final, identities, ordered=final in ("scatter", "bubble"))
        if cid in found:
            # an old form replaced by the new form that was also asked for
            st["rejected"].append({"form": form, "series": list(keys), "reason": f"same as {cid}"})
            continue
        panel["id"] = cid
        unit = str(panel.get("unit") or "")
        if style == "enhanced" and unit and panel.get("title") and final not in ("scatter", "bubble"):
            # the title the report prints (facts.apply_facts would add the
            # unit when the chart is drawn; the writer is told the same title)
            panel["title"] = fix_title_unit(str(panel["title"]), unit, append=True)
        panel["caption"] = CAPTION_JA
        panel["judgment"] = _judgment(panel)
        score, parts = score_panel(panel, profile)
        found[cid] = {
            "id": cid, "kind": "chart", "section": str(catalog.section_id), "form": final,
            "form_requested": form, "series_keys": used, "series_identity": identities,
            "title": str(panel.get("title") or title), "shows": shows_sentence(panel),
            "key_values": key_values(panel), "source_line": source_line(panel),
            "claim_ids": [], "score": score, "score_parts": parts, "panel": panel,
            "duplicate_of": None,
        }
    st["valid"] = len(found)

    ordered = sorted(found.values(), key=sort_key)
    first_of: Dict[Tuple[str, ...], str] = {}
    for cand in ordered:
        sig = tuple(sorted(cand["series_identity"]))
        if sig in first_of:
            cand["duplicate_of"] = first_of[sig]
        else:
            first_of[sig] = cand["id"]
    if max_candidates is not None and len(ordered) > max_candidates:
        # the alternative forms of a set that is already listed go first
        keep = [c for c in ordered if not c["duplicate_of"]][:max_candidates]
        keep += [c for c in ordered if c["duplicate_of"]][:max(0, max_candidates - len(keep))]
        kept_ids = {c["id"] for c in keep}
        st["dropped"]["over_candidates"] = [c["id"] for c in ordered if c["id"] not in kept_ids]
        ordered = [c for c in ordered if c["id"] in kept_ids]
    st["kept"] = len(ordered)
    if stats is not None:
        stats.update(st)
    return ordered


def dropped_summary(stats: Dict[str, Any]) -> str:
    """'' when nothing was left out, else one line for the log."""
    d = (stats or {}).get("dropped") or {}
    parts = [f"{form}: {n} over the per-form cap {MAX_SPECS_PER_FORM}"
             for form, n in sorted((d.get("per_form") or {}).items())]
    if d.get("over_specs"):
        parts.append(f"{d['over_specs']} over the chapter cap {MAX_SPECS}")
    if d.get("over_candidates"):
        parts.append(f"{len(d['over_candidates'])} scored candidates over {MAX_CANDIDATES}")
    return "; ".join(parts)
