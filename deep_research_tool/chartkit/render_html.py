"""
HTML renderer: one self-contained page (Chart.js 4.4.1 embedded from
``vendor/chart.umd.js``, no network, no LLM-written script) drawing the
resolved panels with the fixed rules in ``prelude.js`` (and, for the
stage-1 to stage-5 forms, ``prelude_forms.js``).
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .render_png import forecast_flags

HERE = Path(__file__).parent
VENDOR_CHARTJS = HERE / "vendor" / "chart.umd.js"


def _read(name: str) -> str:
    return (HERE / name).read_text(encoding="utf-8")


def kpi_card(k: Dict[str, Any]) -> str:
    e = html.escape
    return (f'<div class="kpi"><p class="kl">{e(str(k.get("label", "")))}</p>'
            f'<p class="kv">{e(str(k.get("value", "")))}</p>'
            f'<p class="ks">{e(str(k.get("sub", "")))}</p></div>')


# the forms prelude.js can draw
_DRAWN_FORMS = ("bar", "hbar", "stacked_bar", "stacked_hbar", "line_xy")
# the forms prelude_forms.js draws (enhanced only; the spec decides the form)
_STAGE1_FORMS = ("donut", "slope", "ridge", "line_period")
# stage 2: scatter is a canvas chart, heatmap is a table built in the page
_STAGE2_FORMS = ("scatter", "heatmap")
# stage 3: flow is an inline SVG built in the page (two columns of nodes, bands)
_STAGE3_FORMS = ("flow",)
# stage 4: bubble is a scatter with a third measure as the circle's area, rank
# a line chart of computed ranks (1 at the top) on the shared period axis
_STAGE4_FORMS = ("bubble", "rank")
# stage 5: area is a stacked line chart on the shared period axis (the parts of
# one whole), spread a dot plot of what different sources say (one row per item)
_STAGE5_FORMS = ("area", "spread")
_NEW_FORMS = _STAGE1_FORMS + _STAGE2_FORMS + _STAGE3_FORMS + _STAGE4_FORMS + _STAGE5_FORMS
# what the spec decided for a stage-2 panel (passed through to the script)
_STAGE2_KEYS = {"scatter": ("x_title", "y_title", "x_unit", "y_unit", "x_range", "emphasis"),
                "heatmap": ("v_range", "diverging", "decimals"),
                "flow": ("left_totals", "right_totals", "total", "decimals", "emphasis", "part_of")}
# ... and for a stage-4 panel (a rank series also keeps its ranks)
_STAGE4_KEYS = {"bubble": _STAGE2_KEYS["scatter"] + ("size_title", "size_unit", "size_range", "size_floor"),
                "rank": ("n", "decimals")}
# ... and for a stage-5 panel
_STAGE5_KEYS = {"area": ("totals", "part_of", "decimals", "y_max"),
                "spread": ("chosen", "x_range", "decimals", "row_kind")}
_SCATTER_HEIGHT = 340
_BUBBLE_HEIGHT = 360
_AREA_HEIGHT = 300
_SPREAD_ROW, _SPREAD_LEAST = 54, 150


def _drawn_form(p: Dict[str, Any]) -> str:
    """The form the PNG was drawn in (enhanced turns a crowded bar chart into
    horizontal bars: form_rendered), so the page and the report agree."""
    form = p.get("form_rendered") or p.get("form", "bar")
    if form not in _DRAWN_FORMS + _NEW_FORMS:
        raise ValueError(f"{p.get('id')}: この形式は描画できません（{form!r}）")
    return form


def panel_html(p: Dict[str, Any]) -> str:
    e = html.escape
    form = _drawn_form(p)
    default_h = 80 if form == "stacked_hbar" else (
        max(260, len(p.get("series") or []) * len(p.get("labels") or []) * 40 + 80) if form == "hbar" else 260)
    if form in _STAGE1_FORMS:
        default_h = {"donut": 280, "slope": 300, "line_period": 280}.get(
            form, max(260, 84 * len(p.get("series") or []) + 60))
    if form == "heatmap":
        # a table, not a canvas: it takes the height its rows need and
        # scrolls sideways inside the panel when the periods do not fit
        return (f'<section class="panel"><p class="lb">{e(str(p.get("title", "")))}</p>'
                f'<div class="lg" id="lg_{e(str(p["id"]))}"></div>'
                f'<div class="hm" id="hm_{e(str(p["id"]))}"></div>'
                f'<p class="cap">{e(str(p.get("caption", "")))}</p>'
                f'<p class="jd">{e(str(p.get("judgment", "")))}</p></section>')
    if form == "flow":
        # an SVG built by the script at the panel's width: it takes the height
        # its nodes need. What the bands add up to ("売上高 2024（億円）") is
        # text above the columns, whole, with the unit
        head = _axis_title(p.get("part_of"), p.get("unit"))
        style = "font-size:12px;line-height:1.4;color:var(--text-secondary);overflow-wrap:anywhere;margin:0 0 6px"
        return (f'<section class="panel"><p class="lb">{e(str(p.get("title", "")))}</p>'
                f'<div class="lg" id="lg_{e(str(p["id"]))}"></div>'
                + (f'<p id="ft_{e(str(p["id"]))}" style="{style}">{e(head)}</p>' if head else "")
                + f'<div class="fl" id="fl_{e(str(p["id"]))}"></div>'
                f'<p class="cap">{e(str(p.get("caption", "")))}</p>'
                f'<p class="jd">{e(str(p.get("judgment", "")))}</p></section>')
    if form == "rank":
        # one row per rank; the same numbers as a table for a screen reader
        # (filled by the script, visually hidden)
        base = max(280, 34 * len(p.get("series") or []) + 80)
        h = max(_px(p.get("height"), base), base)
        return (f'<section class="panel"><p class="lb">{e(str(p.get("title", "")))}</p>'
                f'<div class="lg" id="lg_{e(str(p["id"]))}"></div>'
                f'<div style="position:relative;width:100%;height:{h}px">'
                f'<canvas id="cv_{e(str(p["id"]))}" role="img" aria-label="{e(str(p.get("title", "")))}"></canvas></div>'
                f'<div id="rt_{e(str(p["id"]))}" style="position:relative"></div>'
                f'<p class="cap">{e(str(p.get("caption", "")))}</p>'
                f'<p class="jd">{e(str(p.get("judgment", "")))}</p></section>')
    if form == "area":
        # what the bands add up to ("A社 売上高（億円）") is text above the plot,
        # whole, with the unit; the same numbers as a table for a screen reader
        # (filled by the script, visually hidden)
        head = _axis_title(p.get("part_of"), p.get("unit"))
        style = "font-size:12px;line-height:1.4;color:var(--text-secondary);overflow-wrap:anywhere;margin:0 0 4px"
        h = max(_px(p.get("height"), _AREA_HEIGHT), _AREA_HEIGHT)
        return (f'<section class="panel"><p class="lb">{e(str(p.get("title", "")))}</p>'
                f'<div class="lg" id="lg_{e(str(p["id"]))}"></div>'
                + (f'<p id="at_{e(str(p["id"]))}" style="{style}">{e(head)}</p>' if head else "")
                + f'<div style="position:relative;width:100%;height:{h}px">'
                f'<canvas id="cv_{e(str(p["id"]))}" role="img" aria-label="{e(str(p.get("title", "")))}"></canvas></div>'
                f'<div id="rt_{e(str(p["id"]))}" style="position:relative"></div>'
                f'<p class="cap">{e(str(p.get("caption", "")))}</p>'
                f'<p class="jd">{e(str(p.get("judgment", "")))}</p></section>')
    if form == "spread":
        # one row per item; the value axis' title (the unit) is text below the
        # plot at the right, as for a scatter; the hidden table as above
        # (the height is the least one: the script makes the canvas as tall as
        # the rows need at the page's width — dots that meet stand in lanes)
        base = max(_SPREAD_LEAST, _SPREAD_ROW * len(p.get("labels") or []) + 64)
        h = max(_px(p.get("height"), base), base)
        style = "font-size:12px;line-height:1.4;color:var(--text-secondary);overflow-wrap:anywhere;margin:2px 0 0;text-align:right"
        unit = "" if p.get("unit") is None else str(p.get("unit"))
        return (f'<section class="panel"><p class="lb">{e(str(p.get("title", "")))}</p>'
                f'<div class="lg" id="lg_{e(str(p["id"]))}"></div>'
                f'<div style="position:relative;width:100%;height:{h}px">'
                f'<canvas id="cv_{e(str(p["id"]))}" role="img" aria-label="{e(str(p.get("title", "")))}"></canvas></div>'
                + (f'<p id="xt_{e(str(p["id"]))}" style="{style}">{e(unit)}</p>' if unit else "")
                + f'<div id="rt_{e(str(p["id"]))}" style="position:relative"></div>'
                f'<p class="cap">{e(str(p.get("caption", "")))}</p>'
                f'<p class="jd">{e(str(p.get("judgment", "")))}</p></section>')
    if form in ("scatter", "bubble"):
        # the axis titles are text outside the canvas (the y title above the
        # plot at the left, the x title below it at the right, as in the PNG):
        # a long title wraps and is never cut, and keeps its unit
        # (a bubble's third measure is named in the panel's first note, with the size key)
        least = _BUBBLE_HEIGHT if form == "bubble" else _SCATTER_HEIGHT
        h = max(_px(p.get("height"), least), least)
        style = "font-size:12px;line-height:1.4;color:var(--text-secondary);overflow-wrap:anywhere;margin:"
        yt, xt = _axis_title(p.get("y_title"), p.get("y_unit")), _axis_title(p.get("x_title"), p.get("x_unit"))
        return (f'<section class="panel"><p class="lb">{e(str(p.get("title", "")))}</p>'
                f'<div class="lg" id="lg_{e(str(p["id"]))}"></div>'
                + (f'<p id="yt_{e(str(p["id"]))}" style="{style}0 0 4px">{e(yt)}</p>' if yt else "")
                + f'<div style="position:relative;width:100%;height:{h}px">'
                f'<canvas id="cv_{e(str(p["id"]))}" role="img" aria-label="{e(str(p.get("title", "")))}"></canvas></div>'
                + (f'<p id="xt_{e(str(p["id"]))}" style="{style}2px 0 0;text-align:right">{e(xt)}</p>' if xt else "")
                + f'<p class="cap">{e(str(p.get("caption", "")))}</p>'
                f'<p class="jd">{e(str(p.get("judgment", "")))}</p></section>')
    h = _px(p.get("height"), default_h)
    if form in _STAGE1_FORMS:
        # these forms need their room (bands, end labels): never below the default
        h = max(h, default_h)
    if form == "hbar" and p.get("form") != "hbar":
        # a bar chart turned horizontal: a height written for vertical bars
        # would squeeze the rows (labels vanish) — at least the hbar default
        h = max(h, default_h)
    return (f'<section class="panel"><p class="lb">{e(str(p.get("title", "")))}</p>'
            f'<div class="lg" id="lg_{e(str(p["id"]))}"></div>'
            f'<div style="position:relative;width:100%;height:{h}px">'
            f'<canvas id="cv_{e(str(p["id"]))}" role="img" aria-label="{e(str(p.get("title", "")))}"></canvas></div>'
            f'<p class="cap">{e(str(p.get("caption", "")))}</p>'
            f'<p class="jd">{e(str(p.get("judgment", "")))}</p></section>')


def _axis_title(title: Any, unit: Any) -> str:
    """"name（unit）"; either part may be missing."""
    t = "" if title is None else str(title)
    return t + (f"（{unit}）" if unit not in (None, "") else "")


def _px(value: Any, default: int) -> int:
    """An LLM-written height ("300px", "300.0", 300) as pixels, clamped;
    anything unusable falls back to the default instead of raising."""
    try:
        n = int(float(str(value).strip().lower().removesuffix("px")))
    except (TypeError, ValueError):
        return default
    return max(60, min(2000, n))


def _spec_json(panels: Sequence[Dict[str, Any]]) -> str:
    keep = ("id", "form", "title", "labels", "series", "highlight", "unit", "y_max", "height")
    slim = []
    for p in panels:
        q = {k: p[k] for k in keep if k in p}
        q["form"] = _drawn_form(p)
        # forecast: one flag per value (drawn dashed / hollow, as in the PNG)
        q["series"] = [dict({k: s.get(k) for k in ("name", "role", "values", "basis")},
                            forecast=forecast_flags(s, p.get("labels") or []))
                       for s in (p.get("series") or [])]
        slim.append(q)
    # no "<" at all inside the <script>: "</script" / "<!--" in a label
    # can never end or confuse the script element (< is plain JSON)
    return json.dumps(slim, ensure_ascii=False).replace("<", "\\u003c")


def _spec_json_stage1(panels: Sequence[Dict[str, Any]]) -> str:
    """The stage-1 panels as prelude_forms.js reads them: what the spec
    decided (direction, x, y_range, fill, center, notes) is passed through."""
    keep = ("id", "form", "title", "labels", "series", "unit", "height", "x", "y_range", "fill", "center", "notes")
    slim = []
    for p in panels:
        q = {k: p[k] for k in keep if k in p}
        q["form"] = _drawn_form(p)
        for k in _STAGE2_KEYS.get(q["form"], ()) + _STAGE4_KEYS.get(q["form"], ()) \
                + _STAGE5_KEYS.get(q["form"], ()):
            if k in p:
                q[k] = p[k]
        series = []
        for s in (p.get("series") or []):
            t = dict({k: s.get(k) for k in ("name", "role", "values", "basis")},
                     forecast=forecast_flags(s, p.get("labels") or []))
            if "direction" in s:
                t["direction"] = s["direction"]
            if q["form"] == "rank" and "ranks" in s:
                t["ranks"] = s["ranks"]
            series.append(t)
        q["series"] = series
        slim.append(q)
    return json.dumps(slim, ensure_ascii=False).replace("<", "\\u003c")


def render_html(panels: Sequence[Dict[str, Any]], kpis: Optional[Sequence[Dict[str, Any]]] = None,
                title: str = "チャート", subtitle: str = "",
                sections: Optional[List[Dict[str, Any]]] = None) -> str:
    """A single HTML page. ``panels`` are RESOLVED panels (see spec.resolve).
    ``sections`` = [{"title": str, "panel_ids": [...]}] groups the panels
    under chapter headings; without it they are listed in order."""
    tpl = _read("template.html")
    chartjs = VENDOR_CHARTJS.read_text(encoding="utf-8") if VENDOR_CHARTJS.is_file() else ""
    prelude = _read("prelude.js")
    by_id = {str(p["id"]): p for p in panels}
    if sections:
        body = []
        for sec in sections:
            ids = [i for i in sec.get("panel_ids", []) if i in by_id]
            if not ids:
                continue
            body.append(f'<h2 class="sec">{html.escape(str(sec.get("title", "")))}</h2>')
            body.extend(panel_html(by_id[i]) for i in ids)
        panels_html = "".join(body)
    else:
        panels_html = "".join(panel_html(p) for p in panels)
    if not panels_html:
        panels_html = '<p class="empty">描けるチャートはありませんでした。</p>'
    if not chartjs:
        panels_html = ('<p class="empty">Chart.js が同梱されていないため描画できません'
                       '（deep_research_tool/chartkit/vendor/chart.umd.js）。</p>' + panels_html)
    # the stage-1 to stage-5 forms have their own spec and script, added only when such
    # a panel exists (a page without one is the page it always was)
    old = [p for p in panels if _drawn_form(p) not in _NEW_FORMS]
    new = [p for p in panels if _drawn_form(p) in _NEW_FORMS]
    if new:
        prelude += "\nconst SPEC1 = " + _spec_json_stage1(new) + ";\n" + _read("prelude_forms.js")
    # one pass: a placeholder-like string inside a title / label is never
    # substituted by a later replacement
    fills = {"TITLE": html.escape(title), "SUBTITLE": html.escape(subtitle),
             "KPIS": "".join(kpi_card(k) for k in (kpis or [])), "PANELS": panels_html,
             "CHARTJS": chartjs, "SPEC": _spec_json(old), "PRELUDE": prelude}
    import re as _re
    return _re.sub(r"\{\{(TITLE|SUBTITLE|KPIS|PANELS|CHARTJS|SPEC|PRELUDE)\}\}",
                   lambda m: fills[m.group(1)], tpl)


def to_jupyter(page: str, height: int = 900):
    """IPython.display.HTML with a sandboxed iframe (the page string when
    IPython is not installed)."""
    try:
        from IPython.display import HTML
    except Exception:
        return page
    return HTML(f'<iframe sandbox="allow-scripts" style="width:100%;height:{int(height)}px;border:0" '
                f'srcdoc="{html.escape(page)}"></iframe>')
