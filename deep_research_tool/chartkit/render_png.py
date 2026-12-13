"""
PNG renderer (matplotlib) with the SAME rules as the HTML page, for the
Markdown / Word / PDF outputs: one emphasised series in blue, context in
grey, negative values red, category colours for parts and line_xy,
striped fill for every bar value that is not 公表 (a hollow marker on a
line), forecasts drawn dashed and hollow, value labels, the unit in the
title, a single axis, a legend built from the roles (none for a single
series), and the caption and judgment under the chart (left out with
``embed_text=False``: the report then prints them once as text).

Two styles (``report.chart_style``):

- ``classic``  — the v1.5 look (10 in wide, the same sizes and layout)
- ``enhanced`` — drawn at the size it is printed (5.5 in, the width Word
  and PDF use, so the text is not shrunk), a bar chart with many or long
  labels drawn as horizontal bars, and a layout QA pass (overlapping
  tick labels rotated, the plot enlarged when text spills out of the
  figure)

Both styles get the correctness fixes: negative values are drawn (the
value axis is no longer pinned at 0), a line chart's value axis follows
the data (0 only when the values are near 0), the value axis prints
plain numbers with thousands separators (never a '1e6' offset), point /
value labels never print over each other or over another series'
markers, lines or bars (they move, or are dropped; the emphasised series
keeps its labels), long category names set the left margin, small
numbers keep their digits (0.04, not 0.0), text never breaks inside a
number, proportional CJK fonts come first, and rendering is serialized
(pyplot keeps global state; the Web UI runs several jobs in one process).
"""

from __future__ import annotations

import math
import re
import textwrap
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

ROLE = {"emphasis": "#2a78d6", "context": "#888780", "context2": "#B4B2A9", "negative": "#e34948"}
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEG = [("#85B7EB", "#042C53"), ("#F0997B", "#4A1B0C"), ("#B4B2A9", "#2C2C2A"), ("#A9D8C2", "#0E3D2A")]
# every marker can be drawn hollow (an 'x' could not)
MARKERS = ["o", "s", "^", "D", "*", "v"]
INK = "#52514e"
GRID = "#e1e0d9"
# notes under the legend (prelude.js prints the same words): a value that
# is not 公表 is striped on a bar and hollow on a line; a forecast is dashed
# and hollow (a bar: hollow, dotted, dashed outline)
STRIPE_NOTE = "斜線＝換算・導出・推定・二次"
HOLLOW_NOTE = "白抜き＝換算・導出・推定・二次"
FORECAST_NOTE = "破線・白抜き＝予測値"
FORECAST_DASH = (0, (4, 3))
FORECAST_HATCH = "...."

STYLES = ("classic", "enhanced")
# classic: the v1.5 sizes; enhanced: drawn at the printed width (Word / PDF
# place charts 5.5 in wide) so 8-11 pt text stays 8-11 pt on paper
_LAYOUT = {
    # cat: category names on a horizontal chart; min_plot: the plot area
    # never shrinks below this height (inches) under a long caption / legend
    "classic": {"width": 10.0, "dpi": 150, "title": 12, "tick": 9, "cat": 10, "value": 8, "caption": 8,
                "judgment": 9, "legend": 9, "wrap": 70, "bar_h": 5.2, "min_plot": 1.8, "cat_wrap": 30},
    "enhanced": {"width": 5.5, "dpi": 200, "title": 11, "tick": 8.5, "cat": 8.5, "value": 7.5, "caption": 7.5,
                 "judgment": 8, "legend": 8, "wrap": 46, "bar_h": 3.4, "min_plot": 1.9, "cat_wrap": 16},
}

# both styles: proportional CJK fonts first (Noto / BIZ UDP / IPAex /
# IPAP; a fixed-pitch font set '1,234' and Latin names with wide gaps),
# the fixed-pitch ones (IPAGothic, MS Gothic…) only when nothing else is
# installed. Hints match by substring: 'IPAGothic' does not match
# 'IPAPGothic' or 'IPAexGothic'.
_PROPORTIONAL_FIRST = ("Noto Sans CJK JP", "Noto Sans JP", "NotoSansCJK", "NotoSansJP", "BIZ UDPGothic",
                       "IPAexGothic", "IPAPGothic", "Source Han Sans", "Yu Gothic", "YuGothic",
                       "Hiragino Sans", "Meiryo", "MS PGothic", "TakaoPGothic", "VL PGothic",
                       "IPAGothic", "MS Gothic", "TakaoGothic", "VL Gothic", "WenQuanYi", "Unifont")
_JP_FONT_HINTS = {"classic": _PROPORTIONAL_FIRST, "enhanced": _PROPORTIONAL_FIRST}
_font_cache: Dict[str, Optional[str]] = {}
# pyplot (figure manager, rcParams) is process-global: one render at a time
_RENDER_LOCK = threading.Lock()
# set when no CJK-capable font was found (the caller warns once)
FONT_STATE = {"japanese_missing": False}


def setup_japanese_font(plt, fm, style: str = "classic") -> Optional[str]:
    """Pick a CJK-capable font by substring (the old exact-name search
    silently fell back to DejaVu and drew □□□); returns the family name."""
    key = f"name:{style}"
    if key in _font_cache:
        name = _font_cache[key]
    else:
        name = None
        try:
            names = [f.name for f in fm.fontManager.ttflist]
            for hint in _JP_FONT_HINTS.get(style, _JP_FONT_HINTS["classic"]):
                hits = [n for n in names if hint.lower().replace(" ", "") in n.lower().replace(" ", "")]
                if hits:
                    # a family's fixed-pitch variant ('… Mono') only when it is the only one
                    name = next((n for n in hits if "mono" not in n.lower()), hits[0])
                    break
        except Exception:
            name = None
        _font_cache[key] = name
    FONT_STATE["japanese_missing"] = name is None
    if name:
        plt.rcParams["font.family"] = name
    plt.rcParams["axes.unicode_minus"] = False
    return name


def _published(b) -> bool:
    return b is None or b == "公表"


_GROWTH_RE = re.compile(r"前年比|前期比|成長|伸び|増減|変化|増加率|growth|yoy|change|cagr", re.I)


def _signed_pct(panel: Dict[str, Any]) -> bool:
    """'%' values carry a sign only on change panels (growth / YoY /
    negatives present); shares and ratios stay unsigned — same rule as
    prelude.js."""
    if any(isinstance(v, (int, float)) and v < 0
           for s in (panel.get("series") or []) for v in (s.get("values") or [])):
        return True
    return bool(_GROWTH_RE.search(str(panel.get("title") or "")))


def _fmt(value: float, unit: str, signed: bool = False) -> str:
    if unit == "%":
        return f"{'+' if signed and value > 0 else ''}{value:g}%"
    if float(value).is_integer():
        return f"{int(value):,}"
    if abs(value) < 1:
        # 0.04 must not print as 0.0: three significant digits
        return f"{value:.3g}"
    return f"{value:,.1f}"


# characters that must not start a line (Japanese line-breaking rules:
# closing punctuation, small kana, the long-vowel mark, iteration marks)
_NO_LINE_START = set("、。，．・：；？！）］｝〕〉》」』】〙〗ー々ゝゞ～%％,.:;!?)]}”’"
                     "ぁぃぅぇぉっゃゅょゎゕゖァィゥェォッャュョヮヵヶ")
# … and that must not end one (opening brackets)
_NO_LINE_END = set("（［｛〔〈《「『【〘〖([{“‘")
# a number keeps its multiplier ('6億缶', '1.6億円', '3千5百'); a Latin word stays whole
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9.,%％'’\-/:+]*(?:[千百万億兆京][0-9.,]*)*|\s+|.", re.S)
# ASCII spaces and the ideographic space never start or end a line
_EDGE_SPACE = " \u3000"


def _break_at(chunk: str, room: int, width: int, level: int = 0) -> int:
    """How many characters of ``chunk`` (longer than ``room``) go on this
    line, at most ``room``: after the last hyphen that fits (textwrap's
    rule), otherwise between CJK characters anywhere, but never inside a
    Latin word or a number with its multiplier that fits a line (a URL
    longer than a line is cut), never before closing punctuation and never
    after an opening bracket. 0 when no such break fits.
    ``level`` 1 drops the punctuation rules, 2 also the word rule (a line
    that must break somewhere: cut at ``room``)."""
    if level >= 2:
        return room
    hyphen = chunk.rfind("-", 0, room)
    if hyphen > 0 and any(c != "-" for c in chunk[:hyphen]):
        return hyphen + 1
    whole = [(m.start(), m.end()) for m in _TOKEN.finditer(chunk) if 1 < m.end() - m.start() <= width]
    for end in range(min(room, len(chunk) - 1), 0, -1):
        if any(a < end < b for a, b in whole):
            continue
        if level == 0 and (chunk[end] in _NO_LINE_START or chunk[end - 1] in _NO_LINE_END):
            continue
        return end
    return 0


class _Wrapper(textwrap.TextWrapper):
    """textwrap's chunks and spaces (v1.5 wrapped with textwrap: words
    move to the next line whole, Latin words break at spaces and hyphens),
    except where a word is longer than the room left on a line: it is
    broken by ``_break_at`` (CJK anywhere, Latin words and numbers kept
    whole, Japanese line-breaking rules), or moved to the next line whole.
    A line is never longer than the width."""

    def _handle_long_word(self, reversed_chunks, cur_line, cur_len, width):
        chunk = reversed_chunks[-1]
        if not chunk.strip(_EDGE_SPACE):
            reversed_chunks.pop()               # a run of spaces wider than a line
            return
        width = max(1, width)
        room = width - cur_len
        end = _break_at(chunk, room, width) if room > 0 else 0
        if end <= 0 and any(c.strip(_EDGE_SPACE) for c in cur_line):
            # the whole word goes to the next line: end this one without its
            # trailing space (textwrap 3.11/3.12 kept it when the line was full)
            while cur_line and not cur_line[-1].strip(_EDGE_SPACE):
                cur_line.pop()
            return
        if end <= 0:
            # at the start of a line (or after nothing but spaces): break
            # somewhere, at the latest at the full width
            cur_line.clear()
            room, level = width, 0
            while end <= 0:
                end = _break_at(chunk, room, width, level)
                level += 1
        cur_line.append(chunk[:end])
        if end >= len(chunk):
            reversed_chunks.pop()
        else:
            reversed_chunks[-1] = chunk[end:]


def _wrap(text: str, width: int) -> str:
    """Wrap to ``width`` characters (each character counts 1): Latin text
    breaks at spaces and hyphens as textwrap does (v1.5 used textwrap),
    CJK text between any two characters under the Japanese line-breaking
    rules, a number with its multiplier ('6億缶', '1.5') and a Latin word
    that fits a line are never split; no line starts or ends with a space
    and none is longer than ``width``."""
    text = str(text or "")
    if not text:
        return ""
    wrapper = _Wrapper(width=max(1, width))
    text = wrapper._munge_whitespace(text).strip(_EDGE_SPACE)
    if not text:
        return ""
    lines = (ln.strip(_EDGE_SPACE) for ln in wrapper.wrap(text))
    return "\n".join(ln for ln in lines if ln)


def _overlaps(a, b, pad: float = 1.0) -> bool:
    return not (a.x1 + pad < b.x0 or b.x1 + pad < a.x0 or a.y1 + pad < b.y0 or b.y1 + pad < a.y0)


def _drop_overlapping(fig, texts: List[Any]) -> int:
    """Remove texts that overlap an earlier kept one (value labels of
    close points would otherwise print over each other: '9.0' and '9.5'
    read '905'). Returns how many were dropped."""
    texts = [t for t in texts if t.figure is not None]     # skip labels already removed
    if not texts:
        return 0
    renderer = fig.canvas.get_renderer()
    kept: List[Any] = []
    dropped = 0
    for t in texts:
        bb = t.get_window_extent(renderer=renderer)
        # boxes that only touch are still readable (v1.5 kept them)
        if any(_overlaps(bb, k, pad=-0.5) for k in kept):
            t.remove()
            dropped += 1
        else:
            kept.append(bb)
    return dropped


def _forecast_bar(color: str) -> Dict[str, Any]:
    """A forecast bar / segment: hollow, dotted and outlined dashed in its
    colour (a value that is not 公表 is striped '////' instead)."""
    return dict(facecolor="white", edgecolor=color, linewidth=1.0, linestyle=FORECAST_DASH,
                hatch=FORECAST_HATCH)


def _segment_hits(p, q, box, pad: float) -> bool:
    """Does the segment p–q (display coordinates, ``pad`` px thick each
    side) cross the box? (Liang–Barsky clipping)"""
    x0, y0, x1, y1 = box.x0 - pad, box.y0 - pad, box.x1 + pad, box.y1 + pad
    dx, dy = q[0] - p[0], q[1] - p[1]
    t0, t1 = 0.0, 1.0
    for d, room in ((-dx, p[0] - x0), (dx, x1 - p[0]), (-dy, p[1] - y0), (dy, y1 - p[1])):
        if d == 0:
            if room < 0:
                return False
            continue
        t = room / d
        if d < 0:
            if t > t1:
                return False
            t0 = max(t0, t)
        else:
            if t < t0:
                return False
            t1 = min(t1, t)
    return t0 <= t1


def _mark_geometry(fig, ax, marks: List[Any]) -> Dict[int, Dict[str, List[Any]]]:
    """Per series, in display coordinates: the boxes of its markers and
    bars and the segments of its line."""
    from matplotlib.transforms import Bbox
    renderer = fig.canvas.get_renderer()
    px = fig.dpi / 72.0
    geo: Dict[int, Dict[str, List[Any]]] = {}
    for s, kind, what in marks:
        g = geo.setdefault(s, {"boxes": [], "segs": []})
        if kind == "bar":
            if what.figure is not None:
                g["boxes"].append(what.get_window_extent(renderer=renderer))
            continue
        pts, ms, lw = what
        disp = ax.transData.transform(pts)
        r = ms * px / 2.0 + 1.0
        g["boxes"].extend(Bbox.from_extents(x - r, y - r, x + r, y + r) for x, y in disp)
        g["segs"].extend((p, q, lw * px / 2.0) for p, q in zip(disp, disp[1:]))
    return geo


def _hits_marks(bb, geo: Dict[int, Dict[str, List[Any]]], own: Optional[int], with_own: bool) -> bool:
    for s, g in geo.items():
        if s == own and not with_own:
            continue
        if any(_overlaps(bb, b, pad=-1.0) for b in g["boxes"]):
            return True
        if any(_segment_hits(p, q, bb, pad - 1.0) for p, q, pad in g["segs"]):
            return True
    return False


def _avoid_marks(fig, ax, labels: List[Any], label_series: Dict[int, int], label_moves: Dict[int, List[Any]],
                 marks: List[Any], protected: set, drop: bool) -> int:
    """Point / value labels (in rank order: the emphasised series first)
    never sit on another series' marker, line or bar, nor on a label
    already placed. A point label tries its own place, then below / above,
    then right of its point (a moved label also stays off its own line and
    inside the plot); a bar's label stays at the bar end. A label with no
    free place goes back to its own place, and with ``drop`` is removed —
    except the emphasised series' (``protected``). A label of no series (a
    stack total, a segment label) stays where it is, as an obstacle.
    Returns how many were removed."""
    labels = [t for t in labels if t.figure is not None and id(t) in label_series]
    if not labels or not marks:
        return 0
    renderer = fig.canvas.get_renderer()
    geo = _mark_geometry(fig, ax, marks)
    plot = ax.get_window_extent(renderer=renderer)
    handled = {id(t) for t in labels}
    kept = [t.get_window_extent(renderer=renderer) for t in ax.texts
            if id(t) not in handled and t.get_visible() and t.get_text()]

    def place(t, where):
        if where is not None:
            t.xyann = where[0]
            t.set_va(where[1])
            t.set_ha(where[2])

    removed = 0
    for t in labels:
        own = label_series.get(id(t))
        places = label_moves.get(id(t)) or [None]
        chosen = None
        for k, where in enumerate(places):
            place(t, where)
            bb = t.get_window_extent(renderer=renderer)
            if k > 0 and not (plot.x0 - 1 <= bb.x0 and bb.x1 <= plot.x1 + 1
                              and plot.y0 - 1 <= bb.y0 and bb.y1 <= plot.y1 + 1):
                continue
            if _hits_marks(bb, geo, own, with_own=True):
                continue
            if any(_overlaps(bb, o, pad=-0.5) for o in kept):
                continue
            chosen = bb
            break
        if chosen is None:
            place(t, places[0])
            if drop and id(t) not in protected:
                t.remove()
                removed += 1
                continue
            chosen = t.get_window_extent(renderer=renderer)
        kept.append(chosen)
    return removed


def _labels_on_marks(fig, ax, labels: List[Any], label_series: Dict[int, int], marks: List[Any]) -> int:
    """(QA) drawn labels that sit on another series' marker, line or bar."""
    live = [t for t in labels if t.figure is not None and t.get_visible() and t.get_text()
            and id(t) in label_series]
    if not live or not marks:
        return 0
    renderer = fig.canvas.get_renderer()
    geo = _mark_geometry(fig, ax, marks)
    return sum(1 for t in live
               if _hits_marks(t.get_window_extent(renderer=renderer), geo, label_series.get(id(t)), False))


def _value_range(series: List[Dict[str, Any]], line: bool) -> (float, float):
    vals: List[float] = []
    for s in series:
        for v in (s.get("values") or []):
            if line and isinstance(v, dict):
                v = v.get("y")
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                vals.append(float(v))
    if not vals:
        return 0.0, 0.0
    return min(vals), max(vals)


def _point_label(v: Any, labels: List[Any], j: int) -> str:
    """The label a value is plotted at ('2024' for a line_xy point at x=2024.0)."""
    if isinstance(v, dict):
        x = v.get("x")
        return str(int(x)) if isinstance(x, float) and x.is_integer() else str(x)
    return str(labels[j]) if j < len(labels) else str(j)


def forecast_flags(series: Dict[str, Any], labels: Optional[List[Any]] = None) -> List[bool]:
    """One flag per value: True for a forecast. The source of each point
    says so (``sources[j]["forecast"]``, always set by the data layer).
    Only when a point has no source dict does the series note count, and
    then only an exact entry '<label>: 予測値' — free text (a quoted source
    sentence that mentions a forecast) never marks actual values."""
    values = series.get("values") or []
    sources = series.get("sources") or []
    labels = list(labels or [])
    noted = set()
    for part in re.split(r"[；;]", str(series.get("note") or "")):
        m = re.fullmatch(r"\s*([^:：]{1,20})\s*[:：]\s*予測値\s*", part)
        if m:
            noted.add(m.group(1).strip())
    out = []
    for j, v in enumerate(values):
        src = sources[j] if j < len(sources) else None
        if isinstance(src, dict) and "forecast" in src:
            out.append(bool(src.get("forecast")))
        else:
            out.append(v is not None and _point_label(v, labels, j) in noted)
    return out


def _line_floor(lo: float, hi: float) -> float:
    """Bottom of a line chart's value axis (no negative values): the data
    range padded by 10 %, or 0 when the values are near 0 (the smallest is
    at most a fifth of the largest) or the line is flat. prelude.js
    (lineFromZero) applies the same rule."""
    span = hi - lo
    if hi <= 0 or span <= 0 or lo <= 0.2 * hi:
        return 0.0
    return max(0.0, lo - 0.1 * span)


def _plain_number(v, _pos=None) -> str:
    """A year / x value as written ('2024', never '2.024e3' or an offset)."""
    r = round(v)
    return str(int(r)) if abs(v - r) < 1e-9 else f"{v:g}"


# the forms this renderer can draw (spec.FORMS_BY_STYLE decides which a
# style may choose)
_DRAWN_FORMS = ("bar", "hbar", "stacked_bar", "stacked_hbar", "line_xy")
# stage 1: drawn for the enhanced style only (classic refuses them)
_STAGE1_FORMS = ("donut", "slope", "ridge", "line_period")
# stage 2: two more, under the same rule (enhanced only)
_STAGE2_FORMS = ("scatter", "heatmap")
# stage 3: the two-column flow chart of a published breakdown (enhanced only)
_STAGE3_FORMS = ("flow",)
# stage 4a: a scatter with a third measure as the bubble's area, and the
# order of the series over time (enhanced only)
_STAGE4_FORMS = ("bubble", "rank")
# stage 4b: one entity's published breakdown over time as stacked bands, and
# what different sources say about the same number as a dot plot (enhanced only)
_STAGE5_FORMS = ("area", "spread")
_NEW_FORMS = _STAGE1_FORMS + _STAGE2_FORMS + _STAGE3_FORMS + _STAGE4_FORMS + _STAGE5_FORMS
# a slope line's colour comes from the direction the spec wrote, never
# from comparing the two values here
_SLOPE_COLOR = {"up": ROLE["emphasis"], "down": ROLE["negative"], "flat": ROLE["context"],
                "mixed_source": ROLE["context2"]}


def _pick_form(panel: Dict[str, Any], style: str) -> str:
    """enhanced: a vertical bar chart whose labels would collide (many or
    long labels) is drawn as horizontal bars; the panel's semantic form is
    unchanged (recorded as form_rendered)."""
    form = panel.get("form", "bar")
    # several series side by side as horizontal bars would grow the chart
    # by labels x series (far taller than a page): only one series turns
    if style != "enhanced" or form != "bar" or len(panel.get("series") or []) != 1:
        return form
    labels = [str(l) for l in (panel.get("labels") or [])]
    if len(labels) > 6 or any(len(l) > 10 for l in labels):
        panel["form_rendered"] = "hbar"
        return "hbar"
    return form


def render_png(panel: Dict[str, Any], path: Path, language: str = "ja", dpi: Optional[int] = None,
               style: str = "classic", qa: Optional[Dict[str, Any]] = None, embed_text: bool = True) -> Path:
    """Draw one RESOLVED panel to ``path`` (PNG). Returns the path.
    ``qa`` (a dict) receives the layout facts of the drawn figure: value
    axis range, overlapping labels, labels on another series' marks, text
    outside the image, pixel size.
    ``embed_text`` False leaves the title, the 見るべき点 line and the
    caption out of the image (a report prints them once as text around
    it); the legend and its notes stay. True (the default) draws them, for
    an image used on its own."""
    with _RENDER_LOCK:
        return _render_locked(panel, Path(path), language, dpi, style if style in STYLES else "classic", qa,
                              bool(embed_text))


def _render_locked(panel: Dict[str, Any], path: Path, language: str, dpi: Optional[int],
                   style: str, qa: Optional[Dict[str, Any]] = None, embed_text: bool = True) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm
    import matplotlib.ticker as mticker
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    L = _LAYOUT[style]
    with plt.rc_context():
        setup_japanese_font(plt, fm, style)
        plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                             "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": INK,
                             "ytick.color": INK, "font.size": 10 if style == "classic" else 8.5,
                             "figure.facecolor": "white"})
        form = _pick_form(panel, style)
        if form not in _DRAWN_FORMS + (_NEW_FORMS if style == "enhanced" else ()):
            # never drawn as bars by default: the caller counts it as failed
            raise ValueError(f"{panel.get('id')}: この形式は描画できません（{form!r}）")
        if form in _NEW_FORMS:
            return _render_new_form(panel, path, form, L, dpi, style, qa, embed_text)
        series = panel.get("series") or []
        labels = list(panel.get("labels") or [])
        unit = str(panel.get("unit") or (series[0].get("unit") if series else "") or "")
        n_series = len(series)
        signed = _signed_pct(panel)
        fmt = lambda v: _fmt(v, unit, signed)  # noqa: E731
        horiz = form.endswith("hbar")
        stacked = form.startswith("stacked")
        seg_row = form == "stacked_hbar"
        line = form == "line_xy"
        lo, hi = _value_range(series, line)

        # a category name too long for the left margin is wrapped (it was cut
        # off); each extra line adds to the row height
        cat_labels = [_wrap(l, L["cat_wrap"]) for l in labels] if horiz else labels
        rows_h = sum(1.0 + 0.6 * l.count("\n") for l in cat_labels) if horiz else len(labels)
        if style == "classic":                      # the v1.5 heights
            if seg_row:
                fig_h = max(2.6, 0.55 * max(1, rows_h) + 2.0)
            elif horiz:
                fig_h = max(3.2, 0.45 * max(1, rows_h) * max(1, n_series) + 2.0)
            else:
                fig_h = L["bar_h"]
        else:
            scale = L["width"] / 10.0
            if seg_row:
                fig_h = max(2.6 * scale + 0.6, 0.55 * scale * max(1, rows_h) + 2.0 * scale + 0.4)
            elif horiz:
                # the whole chart stays within a page (10.5 in): a category
                # gets at most 0.6 in and shrinks down to 0.16 in (bars get
                # thinner) before the chart grows past the page
                budget = 10.5 - 0.9 - (2.0 * scale + 0.6)
                per_cat = min(0.45 * scale * max(1, n_series), 0.6, max(0.16, budget / max(1.0, rows_h)))
                fig_h = max(3.2 * scale + 0.6, per_cat * max(1, rows_h) + 2.0 * scale + 0.6)
            else:
                fig_h = L["bar_h"]
            # room for the legend / caption / judgment lines under the plot
            # (only the legend when the text is printed outside the image)
            fig_h += 0.9 if embed_text else 0.45
        fig, ax = plt.subplots(figsize=(L["width"], fig_h))
        forecast = [forecast_flags(s, labels) for s in series]
        any_forecast = any(any(f) for f in forecast)
        # a value that is neither 公表 nor a forecast: striped bar / hollow point
        any_estimated = any(not _published(b) and not (j < len(f) and f[j])
                            for s, f in zip(series, forecast) for j, b in enumerate(s.get("basis") or []))
        handles: List[Any] = []
        point_labels: List[Any] = []
        value_labels: List[Any] = []
        seg_labels: List[Any] = []
        label_rank: Dict[int, int] = {}     # id(text) -> 0 for the emphasised series
        role_rank = {"emphasis": 0, "part": 1, "context": 2, "context2": 3}
        # what each series drew (markers / lines / bars) and which series a
        # label belongs to: a label must not sit on another series' marks
        marks: List[Any] = []
        label_series: Dict[int, int] = {}
        label_moves: Dict[int, List[Any]] = {}  # id(point label) -> its places, the first is its own

        if line:
            lw0 = 2 if style == "classic" else 1.6
            ms = 6 if style == "classic" else 4.5
            for i, s in enumerate(series):
                color = CAT[i % len(CAT)]
                marker = MARKERS[i % len(MARKERS)]
                basis = s.get("basis") or []
                fcs = forecast[i]
                pts = [(float(v["x"]), float(v["y"]), basis[j] if j < len(basis) else None,
                        bool(j < len(fcs) and fcs[j]))
                       for j, v in enumerate(s.get("values") or []) if isinstance(v, dict)]
                if not pts:
                    continue
                pts.sort(key=lambda p: p[0])            # (basis / forecast stay with their point)
                # actual values: a solid line in the series' own colour (a second
                # series is not dashed: dashes mean a forecast); a segment into or
                # out of a forecast is dashed; the emphasised series is drawn
                # thicker, on top
                emph = s.get("role") == "emphasis" and n_series > 1
                lw = lw0 * (1.3 if emph else 1.0)
                z = 3 if emph else 2
                runs: List[Any] = []
                for a, b in zip(pts, pts[1:]):
                    dashed = a[3] or b[3]
                    if runs and runs[-1][0] == dashed:
                        runs[-1][1].append(b)
                    else:
                        runs.append((dashed, [a, b]))
                for dashed, run in runs:
                    ax.plot([p[0] for p in run], [p[1] for p in run], color=color, linewidth=lw,
                            linestyle=FORECAST_DASH if dashed else "-", zorder=z)
                # a forecast, or a value that is not 公表, is a hollow marker
                solid = [(x, y) for x, y, b, f in pts if _published(b) and not f]
                hollow = [(x, y) for x, y, b, f in pts if not _published(b) or f]
                if solid:
                    ax.plot(*zip(*solid), linestyle="none", marker=marker, markersize=ms, color=color,
                            zorder=z + 0.5)
                if hollow:
                    ax.plot(*zip(*hollow), linestyle="none", marker=marker, markersize=ms + 1,
                            markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.4,
                            zorder=z + 0.5)
                marks.append((i, "line", ([(p[0], p[1]) for p in pts], ms + 1, lw)))
                for x, y, _b, _f in pts:
                    # (v1.5 placement above the point; a negative point's label
                    # goes under it — above, it sat on the line)
                    up = (((0, 7), "baseline", "center"), ((0, -7), "top", "center"))
                    places = list(up if y >= 0 else up[::-1]) + [((7, 0), "center", "left")]
                    t = ax.annotate(fmt(y), (x, y), textcoords="offset points", xytext=places[0][0],
                                    va=places[0][1], ha=places[0][2], fontsize=L["value"], color=INK)
                    point_labels.append(t)
                    label_rank[id(t)] = role_rank.get(s.get("role", "context"), 2)
                    label_series[id(t)] = i
                    label_moves[id(t)] = places
                handles.append(Line2D([0], [0], color=color, marker=marker, markersize=ms, linewidth=lw,
                                      label=s.get("name", "")))
            ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(_plain_number))
            ax.set_ylabel(unit)
            # negative values (a fall in growth, a loss) must stay visible
            if lo < 0:
                span = (max(hi, 0.0) - lo) or abs(lo)
                ax.set_ylim(bottom=lo - 0.08 * span, top=panel.get("y_max") or None)
                ax.axhline(0, color="#b9b8b1", linewidth=0.8)
            else:
                # the data range, padded (a line is read by its change; 0 only
                # when the values are near it)
                ax.set_ylim(bottom=_line_floor(lo, hi), top=panel.get("y_max") or None)
            ax.grid(axis="y", color=GRID)
        elif seg_row:
            # one segment row PER LABEL (the HTML page draws the same rows);
            # a missing value is an empty segment, never a later label's value
            rows = max(1, len(labels))
            lefts = [0.0] * rows
            widest = 1e-9
            for i, s in enumerate(series):
                fill, text_color = SEG[i % len(SEG)]
                handles.append(Patch(facecolor=fill, label=s.get("name", "")))
                vals = s.get("values") or []
                basis = s.get("basis") or []
                fcs = forecast[i]
                for j in range(rows):
                    v = vals[j] if j < len(vals) else None
                    if not isinstance(v, (int, float)) or isinstance(v, bool):
                        continue
                    v = float(v)
                    b = basis[j] if j < len(basis) else None
                    if j < len(fcs) and fcs[j]:
                        kw = _forecast_bar(text_color)
                    else:
                        kw = dict(color=fill, hatch="////" if not _published(b) else None, edgecolor="white",
                                  linewidth=0.5)
                    bc = ax.barh([j], [v], left=lefts[j], height=0.6, **kw)
                    marks.append((i, "bar", bc.patches[0]))
                    if v > 0:
                        t = ax.text(lefts[j] + v / 2, j, f"{s.get('name', '')} {fmt(v)}",
                                    ha="center", va="center", fontsize=L["value"] + 1, color=text_color)
                        value_labels.append(t)
                        seg_labels.append((t, lefts[j], lefts[j] + v, fmt(v)))
                    lefts[j] += v
                    widest = max(widest, lefts[j])
            y_max = panel.get("y_max")
            ax.set_xlim(0, max(float(y_max) if isinstance(y_max, (int, float)) else 0.0, widest))
            if rows > 1:
                ax.set_yticks(range(rows)); ax.set_yticklabels(cat_labels, fontsize=L["cat"]); ax.invert_yaxis()
            else:
                ax.set_yticks([])
            ax.set_xticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
        else:
            idx = list(range(len(labels)))
            width = 0.8 / max(1, n_series) if not stacked else 0.6
            bottoms = [0.0] * len(labels)
            span = (max(hi, 0.0) - min(lo, 0.0)) or 1.0
            for i, s in enumerate(series):
                vals = s.get("values") or []
                basis = s.get("basis") or [None] * len(vals)
                role = s.get("role", "context")
                base = CAT[i % len(CAT)] if role == "part" else ROLE.get(role, ROLE["context"])
                hl = panel.get("highlight") or []
                colors = []
                for j, v in enumerate(vals):
                    if hl:
                        colors.append(ROLE["emphasis"] if labels[j] in hl else ROLE["context"])
                    elif n_series == 1 and isinstance(v, (int, float)) and v < 0:
                        colors.append(ROLE["negative"])
                    else:
                        colors.append(base)
                numeric = [float(v) if isinstance(v, (int, float)) else 0.0 for v in vals]
                present = [isinstance(v, (int, float)) for v in vals]
                fcs = forecast[i]
                if stacked:
                    pos = idx
                else:
                    offset = (i - (n_series - 1) / 2) * width
                    pos = [x + offset for x in idx]
                for j in range(len(labels)):
                    if not present[j]:
                        continue
                    if j < len(fcs) and fcs[j]:
                        kw = _forecast_bar(colors[j])
                    else:
                        kw = dict(color=colors[j], edgecolor="white", linewidth=0.5)
                        if not _published(basis[j]):
                            kw["hatch"] = "////"
                    if horiz:
                        bc = ax.barh(pos[j], numeric[j], height=width, left=bottoms[j] if stacked else 0, **kw)
                    else:
                        bc = ax.bar(pos[j], numeric[j], width=width, bottom=bottoms[j] if stacked else 0, **kw)
                    marks.append((i, "bar", bc.patches[0]))
                    if not stacked:
                        if horiz:
                            gap = 0.01 * span
                            if numeric[j] < 0:      # the label sits left of a negative bar
                                t = ax.text(numeric[j] - gap, pos[j], fmt(numeric[j]) + " ",
                                            va="center", ha="right", fontsize=L["value"], color=INK)
                            else:
                                # classic: the v1.5 gap (1% of the bar + 0.02), unless
                                # that fixed 0.02 is large against the data (0.000004)
                                v15 = abs(numeric[j]) * 0.01 + 0.02
                                at = numeric[j] + (v15 if style == "classic" and v15 <= 0.05 * span else gap)
                                t = ax.text(at, pos[j], " " + fmt(numeric[j]),
                                            va="center", ha="left", fontsize=L["value"], color=INK)
                        else:
                            t = ax.text(pos[j], numeric[j], fmt(numeric[j]), ha="center",
                                        va="bottom" if numeric[j] >= 0 else "top",
                                        fontsize=L["value"], color=INK)
                        value_labels.append(t)
                        # highlighted bars and the emphasised series keep their labels first
                        label_rank[id(t)] = 0 if (hl and labels[j] in hl) else role_rank.get(role, 2)
                        label_series[id(t)] = i
                if stacked:
                    bottoms = [bottoms[j] + (numeric[j] if present[j] else 0.0) for j in range(len(labels))]
                handles.append(Patch(facecolor=base, label=s.get("name", "")))
            if stacked:
                for j, total in enumerate(bottoms):
                    if total:
                        if horiz:
                            value_labels.append(ax.text(total, j, " " + fmt(total), va="center", ha="left",
                                                        fontsize=L["value"], color=INK))
                        else:
                            value_labels.append(ax.text(j, total, fmt(total), ha="center", va="bottom",
                                                        fontsize=L["value"], color=INK))
            if horiz:
                # the unit is in the title; an x-axis label would sit where
                # the legend goes
                ax.set_yticks(idx); ax.set_yticklabels(cat_labels, fontsize=L["cat"]); ax.invert_yaxis()
                ax.grid(axis="x", color=GRID)
                if lo < 0:
                    ax.axvline(0, color="#b9b8b1", linewidth=0.8)
                if panel.get("y_max"):
                    # never cut a negative bar: the left edge follows the data
                    left = lo - 0.12 * span if lo < 0 else 0
                    ax.set_xlim(left, float(panel["y_max"]))
                elif lo < 0:
                    ax.set_xlim(lo - 0.15 * span, max(hi, 0.0) + 0.15 * span)
            else:
                wrap_w = 10 if style == "classic" else 8
                ax.set_xticks(idx); ax.set_xticklabels([_wrap(l, wrap_w) for l in labels], fontsize=L["tick"])
                ax.set_ylabel(unit); ax.grid(axis="y", color=GRID)
                if panel.get("y_max"):
                    ax.set_ylim(top=float(panel["y_max"]))
                ax.axhline(0, color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)

        if not seg_row:
            # both styles: plain numbers with thousands separators on the
            # value axis (matplotlib's own formatter printed '0.5 … 3.5' and
            # a '1e6' offset), as many decimals as the tick step needs (1.25
            # never prints as 1.2); classic keeps its tick size
            axis = ax.xaxis if horiz else ax.yaxis
            axis.set_major_formatter(mticker.FuncFormatter(_step_formatter(axis)))
            if style == "enhanced":
                ax.tick_params(labelsize=L["tick"])

        if embed_text:
            ax.set_title(str(panel.get("title", "")), fontsize=L["title"], loc="left", color="#0b0b0b", pad=10)
        # Below the axes, bottom-up, in INCHES: judgment, caption, legend —
        # then the axes bottom margin is set above all of them so tick
        # labels, legend and text never overlap; a long caption or legend
        # makes the figure taller instead of squeezing the plot away.
        line_in = 0.16 if style == "classic" else 0.14
        text_x = 0.05 if style == "classic" else 0.02
        judgment_text = str(panel.get("judgment", "") or "") if embed_text else ""
        caption_text = str(panel.get("caption", "") or "") if embed_text else ""
        if style == "classic":
            # the v1.5 wrap ('見るべき点: ' + 70 characters), narrowed only
            # when the measured line would run past the image edge
            wrap_judgment = lambda w: ("見るべき点: " + _wrap(judgment_text, w)) if judgment_text else ""  # noqa: E731
            j_width = L["wrap"]
        else:
            # larger type than the caption and carries its prefix: the whole
            # line is wrapped to the width that is left
            wrap_judgment = lambda w: _wrap("見るべき点: " + judgment_text, w) if judgment_text else ""  # noqa: E731
            j_width = int((L["width"] * (1 - text_x) - 0.15) * 72 / L["judgment"]) - 2
        # (without the text the legend sits at the bottom edge)
        y_in = 0.4 if style == "classic" and embed_text else 0.12
        # classic also keeps the v1.5 arithmetic in figure fractions, so an
        # unchanged layout lands on exactly the same pixels
        line_f = 0.16 / fig_h
        y_f = y_in / fig_h
        placed: List[Any] = []                       # (artist, y in inches, v1.5 y fraction)
        if judgment_text:
            t = fig.text(text_x, 0, "", fontsize=L["judgment"], color="#0b0b0b", va="bottom")
            judgment = _fit_text_width(fig, t, wrap_judgment, j_width)
            placed.append((t, y_in, y_f))
            y_in += line_in * (judgment.count("\n") + 1) + line_in * 0.4
            y_f += line_f * (judgment.count("\n") + 1) + line_f * 0.4
        if caption_text:
            t = fig.text(text_x, 0, "", fontsize=L["caption"], color="#898781", va="bottom")
            caption = _fit_text_width(fig, t, lambda w: _wrap(caption_text, w), L["wrap"])
            placed.append((t, y_in, y_f))
            y_in += line_in * (caption.count("\n") + 1) + line_in * 0.6
            y_f += line_f * (caption.count("\n") + 1) + line_f * 0.6
        legend = None
        # one series needs no legend (the title names it); the notes stay
        handles = handles if n_series > 1 else []
        if any_estimated:
            handles.append(Line2D([0], [0], linestyle="none", marker="o", markersize=7, markerfacecolor="white",
                                  markeredgecolor=INK, markeredgewidth=1.4, label=HOLLOW_NOTE) if line
                           else Patch(facecolor="white", edgecolor=INK, hatch="////", label=STRIPE_NOTE))
        if any_forecast:
            handles.append(Line2D([0], [0], color=INK, linestyle=FORECAST_DASH, marker="o", markersize=7,
                                  markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1.4,
                                  label=FORECAST_NOTE) if line
                           else Patch(label=FORECAST_NOTE, **_forecast_bar(INK)))
        if handles:
            ncol = min(4 if style == "classic" else 3, len(handles))
            renderer = fig.canvas.get_renderer()
            wrapped_names = False
            while True:
                legend = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0),
                                    ncol=ncol, frameon=False, fontsize=L["legend"])
                width_px = legend.get_window_extent(renderer=renderer).width
                # long series names: fewer columns rather than a legend cut at the edge
                if width_px <= fig.bbox.width * 0.97:
                    break
                legend.remove()
                if ncol > 1:
                    ncol -= 1
                    continue
                if wrapped_names:
                    legend = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0),
                                        ncol=1, frameon=False, fontsize=L["legend"])
                    break
                # one column and still too wide: the names themselves wrap
                longest = max(len(h.get_label()) for h in handles) or 1
                per_line = max(8, int(longest * fig.bbox.width * 0.85 / max(1.0, width_px)))
                for h in handles:
                    h.set_label(_wrap(h.get_label(), per_line))
                wrapped_names = True
            legend_y, legend_f = y_in, y_f
            rows = -(-len(handles) // ncol)
            extra = sum(h.get_label().count("\n") for h in handles) // max(1, ncol)
            y_in += line_in * 1.3 * (rows + extra)   # legend rows
            y_f += line_f * 1.3 * (rows + extra)
        ticks_in = 0.0 if seg_row else 0.45                # tick labels under the axes
        bottom_in = y_in + ticks_in + line_in * 0.5
        bottom_f = y_f + (0.0 if seg_row else 0.45 / fig_h) + line_f * 0.5
        top = (0.86 if style == "classic" else 0.88) if embed_text else 0.95     # (no title: room above)
        # classic grows only where v1.5 hit its cap (bottom margin > 75 %:
        # the legend ran into the tick labels); enhanced keeps a minimum plot
        squeezed = (bottom_f > 0.75) if style == "classic" \
            else (fig_h * top - bottom_in < L["min_plot"])
        if squeezed:
            fig_h = max(fig_h, (bottom_in + L["min_plot"]) / top)
            fig.set_size_inches(L["width"], fig_h)
        as_v15 = style == "classic" and not squeezed
        for artist, at, at_f in placed:
            artist.set_y(at_f if as_v15 else at / fig_h)
        if legend is not None:
            legend.set_bbox_to_anchor((0.5, legend_f if as_v15 else legend_y / fig_h),
                                      transform=fig.transFigure)
        fig.subplots_adjust(bottom=min(0.75, bottom_f) if as_v15 else bottom_in / fig_h, top=top,
                            left=0.09 if style == "classic" else 0.12, right=0.98)

        fig.canvas.draw()
        by_rank = lambda ts: sorted(ts, key=lambda t: label_rank.get(id(t), 1))  # noqa: E731
        protected = {k for k, r in label_rank.items() if r == 0}
        # a label on another series' marker / line / bar moves (above →
        # below → right) where it is free; then close points: drop the labels
        # that would print over each other (the emphasised series keeps its labels)
        _avoid_marks(fig, ax, by_rank(point_labels + value_labels), label_series, label_moves, marks,
                     protected, drop=False)
        _drop_overlapping(fig, by_rank(point_labels))
        _fit_left_margin(fig, ax)
        _fit_title(fig, ax)
        if seg_labels:
            _fit_segment_labels(fig, ax, seg_labels)
        elif value_labels or point_labels:
            _fit_value_labels(fig, ax, value_labels + point_labels, horiz, bool(panel.get("y_max")))
        if not seg_row:
            _thin_value_ticks(fig, ax, horiz)
        if not horiz:
            _rotate_crowded_ticks(fig, ax)
        _fit_axis_edges(fig, ax)
        _fit_left_margin(fig, ax)                    # ticks may have widened meanwhile
        if not seg_row:
            _thin_value_ticks(fig, ax, horiz)        # the plot may have narrowed
        # the final layout: a label still on another series' marks moves or,
        # unless it is the emphasised series', is dropped; labels that touch
        # now (the plot may have narrowed) are dropped too
        _avoid_marks(fig, ax, by_rank(point_labels + value_labels), label_series, label_moves, marks,
                     protected, drop=True)
        _drop_overlapping(fig, by_rank(point_labels))
        _drop_overlapping(fig, by_rank(value_labels))
        _qa_layout(fig, ax, style)
        if qa is not None:
            qa.update(_layout_facts(fig, ax, horiz, seg_row, dpi or L["dpi"]))
            qa["label_on_marks"] = _labels_on_marks(fig, ax, point_labels + value_labels, label_series, marks)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi or L["dpi"], facecolor="white")
        plt.close(fig)
        return path


# ---------------------------------------------------------------------------
# stage-1 forms (enhanced only): donut, slope, line_period, ridge. They take
# their own code path; nothing above is shared except the small helpers.
# Everything decided from the data (slope direction, ridge range and fill,
# donut centre text, extra notes) arrives in the panel.

def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _check_new(panel: Dict[str, Any], form: str) -> None:
    """The panel contract of the stage-1 forms; a broken one is an error
    (never another form)."""
    pid = panel.get("id")

    def bad(why: str):
        raise ValueError(f"{pid}: {form} のパネルが不正です（{why}）")
    labels = panel.get("labels")
    series = panel.get("series")
    if not isinstance(labels, list) or not labels or not isinstance(series, list) or not series:
        bad("labels / series がありません")
    n = len(labels)
    for s in series:
        if not isinstance(s, dict) or not isinstance(s.get("values"), list) or len(s["values"]) != n:
            bad("values の長さが labels と違います")
        if not isinstance(s.get("basis"), list) or len(s["basis"]) != n:
            bad("basis の長さが labels と違います")
        if not all(v is None or _is_num(v) for v in s["values"]):
            bad("values に数値でないものがあります")
    if not isinstance(panel.get("notes", []), list):
        bad("notes がリストではありません")
    if form == "donut":
        if len(series) != 1 or not all(_is_num(v) and v >= 0 for v in series[0]["values"]):
            bad("1 系列・0 以上の数値が必要です")
        if sum(series[0]["values"]) <= 0:
            bad("合計が 0 です")
        if not (panel.get("center") is None or isinstance(panel.get("center"), str)):
            bad("center が文字列ではありません")
    elif form == "slope":
        if n != 2 or not all(_is_num(v) for s in series for v in s["values"]):
            bad("2 時点の数値が必要です")
        if any(s.get("direction") not in _SLOPE_COLOR for s in series):
            bad("direction がありません")
    elif form in ("scatter", "bubble"):
        if form == "bubble" and (len(series) != 3 or not all(_is_num(v) for s in series for v in s["values"])):
            bad("3 系列・欠損のない数値が必要です")
        if form == "scatter" and (len(series) != 2 or not all(_is_num(v) for s in series for v in s["values"])):
            bad("2 系列・欠損のない数値が必要です")
        for key in ("x_range", "y_range"):
            r = panel.get(key)
            if not (isinstance(r, (list, tuple)) and len(r) == 2 and all(_is_num(v) for v in r) and r[0] < r[1]):
                bad(f"{key} がありません")
        if not (panel.get("emphasis") is None or isinstance(panel.get("emphasis"), str)):
            bad("emphasis が文字列ではありません")
        if form == "bubble":
            sizes = [float(v) for v in series[2]["values"]]
            if not all(math.isfinite(v) and v > 0 for v in sizes):
                bad("円の大きさの値は 0 より大きい数値が必要です")
            r = panel.get("size_range")
            if not (isinstance(r, (list, tuple)) and len(r) == 2 and all(_is_num(v) and math.isfinite(v) for v in r)
                    and 0 < r[0] <= r[1]):
                bad("size_range がありません")
            # the two legend circles are the smallest and the largest bubble drawn
            if any(abs(float(a) - b) > 1e-6 * abs(b) for a, b in zip(r, (min(sizes), max(sizes)))):
                bad("size_range が値の最小・最大と違います")
            for key in ("size_title", "size_unit"):
                if not isinstance(panel.get(key, ""), str):
                    bad(f"{key} が文字列ではありません")
            if "size_floor" in panel:
                # the value below which a circle is drawn at the smallest radius
                f, want = panel["size_floor"], float(r[1]) * (_BUBBLE_R_MIN / _BUBBLE_R_MAX) ** 2
                if not (_is_num(f) and math.isfinite(f) and abs(float(f) - want) <= 1e-6 * want):
                    bad("size_floor が size_range と合いません")
            # the chart says what the area means (the spec writes the sentence)
            if not (panel.get("notes") and isinstance(panel["notes"][0], str) and panel["notes"][0].strip()):
                bad("円の面積の注記（notes[0]）がありません")
    elif form == "rank":
        m = len(series)
        x = panel.get("x")
        if not isinstance(x, list) or len(x) != n or not all(_is_num(v) for v in x):
            bad("x がありません")
        if not (_RANK_SERIES[0] <= m <= _RANK_SERIES[1]) or n < 2:
            bad("系列は 3〜8、期間は 2 以上が必要です")
        if not all(_is_num(v) and math.isfinite(v) for s in series for v in s["values"]):
            bad("欠損のない数値が必要です")
        if panel.get("n") != m or isinstance(panel.get("n"), bool):
            bad("n が系列の数と違います")
        d = panel.get("decimals")
        if not (isinstance(d, int) and not isinstance(d, bool) and 0 <= d <= 6):
            bad("decimals がありません")
        for s in series:
            ranks = s.get("ranks")
            if not (isinstance(ranks, list) and len(ranks) == n
                    and all(isinstance(k, int) and not isinstance(k, bool) and 1 <= k <= m for k in ranks)):
                bad("ranks がありません")
        # a better rank is never drawn for a smaller value (ties share a rank)
        for j in range(n):
            col = [(s["ranks"][j], float(s["values"][j])) for s in series]
            if any(ka < kb and va <= vb for ka, va in col for kb, vb in col):
                bad("ranks が値の大きい順と違います")
        # the chart says that the ranks are computed (the spec writes the sentence)
        if not (panel.get("notes") and isinstance(panel["notes"][0], str) and panel["notes"][0].strip()):
            bad("順位の注記（notes[0]）がありません")
    elif form == "heatmap":
        if not any(_is_num(v) for s in series for v in s["values"]):
            bad("数値がありません")
        r = panel.get("v_range")
        if not (isinstance(r, (list, tuple)) and len(r) == 2 and all(_is_num(v) for v in r) and r[0] <= r[1]):
            bad("v_range がありません")
        if not isinstance(panel.get("diverging"), bool):
            bad("diverging がありません")
        d = panel.get("decimals")
        if not (isinstance(d, int) and not isinstance(d, bool) and 0 <= d <= 6):
            bad("decimals がありません")
    elif form == "flow":
        m = len(series)
        if not (_FLOW_ENTITIES[0] <= n <= _FLOW_ENTITIES[1]) or not (_FLOW_PARTS[0] <= m <= _FLOW_PARTS[1]):
            bad("項目は 2〜8、内訳は 2〜6 が必要です")
        if not all(_is_num(v) and math.isfinite(v) and v >= 0 for s in series for v in s["values"]):
            bad("0 以上の欠損のない数値が必要です")
        rows = [math.fsum(float(s["values"][i]) for s in series) for i in range(n)]
        cols = [math.fsum(float(v) for v in s["values"]) for s in series]
        for key, sums in (("left_totals", rows), ("right_totals", cols), ("total", [math.fsum(rows)])):
            got = panel.get(key)
            got = [got] if key == "total" else got
            if not (isinstance(got, list) and len(got) == len(sums)
                    and all(_is_num(v) and math.isfinite(v) for v in got)):
                bad(f"{key} がありません")
            # a node's number is the sum of the bands drawn at it, nothing else
            if any(abs(float(g) - t) > 1e-6 * max(1.0, abs(t)) for g, t in zip(got, sums)):
                bad(f"{key} が値の合計と違います")
        if min(rows + cols) <= 0:
            bad("合計が 0 の項目があります")
        d = panel.get("decimals")
        if not (isinstance(d, int) and not isinstance(d, bool) and 0 <= d <= 6):
            bad("decimals がありません")
        if not (panel.get("emphasis") is None or isinstance(panel.get("emphasis"), str)):
            bad("emphasis が文字列ではありません")
        if not isinstance(panel.get("part_of", ""), str):
            bad("part_of が文字列ではありません")
    elif form == "area":
        m = len(series)
        x = panel.get("x")
        if not isinstance(x, list) or len(x) != n or not all(_is_num(v) and math.isfinite(v) for v in x):
            bad("x がありません")
        if any(b <= a for a, b in zip(x, x[1:])):
            bad("x が昇順ではありません")
        if not (_AREA_PARTS[0] <= m <= _AREA_PARTS[1]) or not (_AREA_PERIODS[0] <= n <= _AREA_PERIODS[1]):
            bad("内訳は 2〜6、期間は 3〜24 が必要です")
        if not all(_is_num(v) and math.isfinite(v) and v >= 0 for s in series for v in s["values"]):
            bad("0 以上の欠損のない数値が必要です")
        sums = [math.fsum(float(s["values"][j]) for s in series) for j in range(n)]
        totals = panel.get("totals")
        if not (isinstance(totals, list) and len(totals) == n and all(_is_num(v) and math.isfinite(v) for v in totals)):
            bad("totals がありません")
        # the height of the stack is the sum of the parts drawn, nothing else
        if any(abs(float(g) - t) > 1e-6 * max(1.0, abs(t)) for g, t in zip(totals, sums)):
            bad("totals が値の合計と違います")
        if any(math.fsum(float(v) for v in s["values"]) <= 0 for s in series):
            bad("すべての期間で 0 の内訳があります")
        top = panel.get("y_max")
        if not (_is_num(top) and math.isfinite(top) and top > 0 and top >= max(sums) * (1 - 1e-9)):
            bad("y_max がありません")
        d = panel.get("decimals")
        if not (isinstance(d, int) and not isinstance(d, bool) and 0 <= d <= 6):
            bad("decimals がありません")
        if not isinstance(panel.get("part_of", ""), str):
            bad("part_of が文字列ではありません")
        # the chart says what the height of the stack is (the spec writes the sentence)
        if not (panel.get("notes") and isinstance(panel["notes"][0], str) and panel["notes"][0].strip()):
            bad("積み上げの注記（notes[0]）がありません")
    elif form == "spread":
        m = len(series)
        if not (_SPREAD_ROWS[0] <= n <= _SPREAD_ROWS[1]) or not (_SPREAD_SOURCES[0] <= m <= _SPREAD_SOURCES[1]):
            bad("行は 1〜8、出典は 2〜6 が必要です")
        if not all(v is None or math.isfinite(v) for s in series for v in s["values"]):
            bad("values に数値でないものがあります")
        names = [s.get("name") for s in series]
        if not all(isinstance(v, str) and v.strip() for v in names) or len(set(names)) != m:
            bad("出典の名前が重複しているか、ありません")
        # every row and every source has at least one dot
        if any(not any(_is_num(s["values"][j]) for s in series) for j in range(n)):
            bad("値のない行があります")
        if any(not any(_is_num(v) for v in s["values"]) for s in series):
            bad("値のない出典があります")
        r = panel.get("x_range")
        if not (isinstance(r, (list, tuple)) and len(r) == 2 and all(_is_num(v) and math.isfinite(v) for v in r)
                and r[0] < r[1]):
            bad("x_range がありません")
        if any(_is_num(v) and not (r[0] <= v <= r[1]) for s in series for v in s["values"]):
            bad("x_range の外に値があります")
        chosen = panel.get("chosen")
        if not (isinstance(chosen, list) and len(chosen) == n
                and all(k is None or (isinstance(k, int) and not isinstance(k, bool) and 0 <= k < m) for k in chosen)):
            bad("chosen がありません")
        # the ring marks a dot that is drawn
        if any(k is not None and not _is_num(series[k]["values"][j]) for j, k in enumerate(chosen)):
            bad("chosen が値のない出典を指しています")
        d = panel.get("decimals")
        if not (isinstance(d, int) and not isinstance(d, bool) and 0 <= d <= 6):
            bad("decimals がありません")
        if panel.get("row_kind") not in ("entity", "period"):
            bad("row_kind がありません")
        # the chart says that nothing is computed from the dots (the spec writes the sentence)
        if not (panel.get("notes") and isinstance(panel["notes"][0], str) and panel["notes"][0].strip()):
            bad("出典ごとの値の注記（notes[0]）がありません")
    else:
        x = panel.get("x")
        if not isinstance(x, list) or len(x) != n or not all(_is_num(v) for v in x):
            bad("x がありません")
        if not any(_is_num(v) for s in series for v in s["values"]):
            bad("数値がありません")
        if form == "ridge":
            yr = panel.get("y_range")
            if not (isinstance(yr, (list, tuple)) and len(yr) == 2 and all(_is_num(v) for v in yr)
                    and yr[0] < yr[1]):
                bad("y_range がありません")
            if not isinstance(panel.get("fill"), bool):
                bad("fill がありません")


def _series_colors(series: List[Dict[str, Any]]) -> List[str]:
    """line_period / ridge: with an emphasised series, blue for it and the
    role greys for the others; without one, the category colours."""
    if any(s.get("role") == "emphasis" for s in series):
        grey = {"context": ROLE["context"], "context2": ROLE["context2"]}
        return [ROLE["emphasis"] if s.get("role") == "emphasis" else grey.get(s.get("role"), ROLE["context"])
                for s in series]
    return [CAT[i % len(CAT)] for i in range(len(series))]


def _plot_runs(ax, xs: List[float], s: Dict[str, Any], fcs: List[bool], color: str, marker: str,
               ms: float, lw: float, z: float) -> List[List[Any]]:
    """One line per stretch between gaps (a None is never bridged); a
    segment into or out of a forecast is dashed; a forecast or a value
    that is not 公表 is a hollow marker (so an isolated point still shows).
    Returns the runs as lists of (x, y, basis, forecast)."""
    basis = s.get("basis") or []
    runs: List[List[Any]] = []
    cur: List[Any] = []
    for j, v in enumerate(s.get("values") or []):
        if _is_num(v):
            cur.append((float(xs[j]), float(v), basis[j] if j < len(basis) else None,
                        bool(j < len(fcs) and fcs[j])))
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    for run in runs:
        parts: List[Any] = []
        for a, b in zip(run, run[1:]):
            dashed = a[3] or b[3]
            if parts and parts[-1][0] == dashed:
                parts[-1][1].append(b)
            else:
                parts.append((dashed, [a, b]))
        for dashed, part in parts:
            ax.plot([p[0] for p in part], [p[1] for p in part], color=color, linewidth=lw,
                    linestyle=FORECAST_DASH if dashed else "-", zorder=z)
    pts = [p for run in runs for p in run]
    solid = [(x, y) for x, y, b, f in pts if _published(b) and not f]
    hollow = [(x, y) for x, y, b, f in pts if not _published(b) or f]
    if solid:
        ax.plot(*zip(*solid), linestyle="none", marker=marker, markersize=ms, color=color, zorder=z + 0.5)
    if hollow:
        ax.plot(*zip(*hollow), linestyle="none", marker=marker, markersize=ms + 1, markerfacecolor="white",
                markeredgecolor=color, markeredgewidth=1.2, zorder=z + 0.5)
    return runs


def _spread(pos: List[float], size: List[float], lo: float, hi: float, gap: float = 0.0) -> List[float]:
    """Centres moved as little as needed so that boxes of the given sizes
    do not overlap and stay within lo..hi (the order is kept)."""
    order = sorted(range(len(pos)), key=lambda i: pos[i])
    out = list(pos)
    prev = None
    for i in order:                                  # push up from the bottom
        floor = lo + size[i] / 2 if prev is None else out[prev] + (size[prev] + size[i]) / 2 + gap
        out[i] = max(out[i], floor)
        prev = i
    prev = None
    for i in reversed(order):                        # … and back down from the top
        cap = hi - size[i] / 2 if prev is None else out[prev] - (size[prev] + size[i]) / 2 - gap
        out[i] = min(out[i], cap)
        prev = i
    return out


def _value_axis_like_line(ax, lo: float, hi: float) -> None:
    """The existing line rule: the data range (0 only when the values are
    near it); negative values stay visible with a zero line."""
    if lo < 0:
        span = (max(hi, 0.0) - lo) or abs(lo)
        ax.set_ylim(bottom=lo - 0.08 * span)
        ax.axhline(0, color="#b9b8b1", linewidth=0.8)
    else:
        ax.set_ylim(bottom=_line_floor(lo, hi))


def _plain_value_ticks(ax, L: Dict[str, Any]) -> None:
    """The existing line's value axis text: plain numbers with thousands
    separators and the decimals the tick step needs (matplotlib's own
    formatter printed '1.0 … 2.5' under a small '1e6')."""
    import matplotlib.ticker as mticker
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_step_formatter(ax.yaxis)))
    ax.tick_params(axis="y", labelsize=L["tick"])


def _period_ticks(ax, x: List[float], labels: List[Any], size: float, k: Optional[int] = None) -> None:
    """Ticks at the plotted positions, the text is the period label; only
    every k-th label from the first is printed (at most 8)."""
    k = k or max(1, math.ceil(len(labels) / 8))
    ax.set_xticks([x[j] for j in range(0, len(labels), k)])
    ax.set_xticklabels([str(labels[j]) for j in range(0, len(labels), k)], fontsize=size)


# neighbouring period labels: the space kept between them when they are
# thinned, and the space below which the layout facts count them as run
# together ('2019-012019-10'); both in units of the tick font size
_TICK_GAP_FIT = 0.4
_TICK_GAP_QA = 0.25


def _tick_gaps(ax, renderer) -> List[float]:
    """Horizontal space (px) between neighbouring drawn x tick labels."""
    boxes = [t.get_window_extent(renderer=renderer) for t in _shown_ticks(ax.xaxis, ax.get_xlim())]
    return [b.x0 - a.x1 for a, b in zip(boxes, boxes[1:])]


def _fit_period_ticks(fig, ax, x: List[float], labels: List[Any], size: float, renderer) -> None:
    """Thin the period labels further (every k-th from the first, k one
    larger at a time) until neighbours are a clear space apart in the
    final layout: 72 months under a narrow plot printed '2019-012019-10'."""
    k = max(1, math.ceil(len(labels) / 8))
    need = _TICK_GAP_FIT * size * fig.dpi / 72.0
    while k < len(labels):
        gaps = _tick_gaps(ax, renderer)
        if not gaps or min(gaps) >= need:
            return
        k += 1
        _period_ticks(ax, x, labels, size, k)
        fig.canvas.draw()


# a Latin word or a number longer than this may be cut by a line break
# (a URL); shorter ones set the narrowest line of their label
_WORD_KEPT = 24


def _word_floor(text: str) -> int:
    """Length of the longest Latin word / number in the text (at most
    ``_WORD_KEPT``): a line at least this wide never cuts one."""
    words = [len(m.group()) for m in _TOKEN.finditer(str(text)) if m.group()[0].isascii() and m.group()[0].isalnum()]
    return min(_WORD_KEPT, max(words or [0]))


def _wrap_to_fit(artist, text: str, widths, fits) -> bool:
    """Set ``text`` wrapped at the first of ``widths`` (characters per
    line) for which ``fits()`` holds; the last one stays when none does.
    The fit is measured, not counted: half-width Latin text takes about
    half the room of the same number of kana / kanji."""
    last = None
    for w in widths:
        wrapped = _wrap(text, w)
        if wrapped == last:
            continue
        artist.set_text(wrapped)
        last = wrapped
        if fits():
            return True
    return False


def _two_ticks(lo: float, hi: float) -> List[float]:
    """The first and last round number inside lo..hi (a ridge band has
    room for two tick labels)."""
    span = hi - lo
    step = 10 ** math.floor(math.log10(span * 0.8))
    step = next((m * step for m in (5, 2, 1) if m * step <= span * 0.8), step)
    first = math.ceil(lo / step - 1e-9) * step
    last = math.floor(hi / step + 1e-9) * step
    return [first] if last <= first else [first, last]


def _draw_donut(fig, panel, L, unit, forecast):
    ax = fig.add_subplot(111)
    s = panel["series"][0]
    vals = [float(v) for v in s["values"]]
    colors = [CAT[i % len(CAT)] for i in range(len(vals))]
    wedges, _ = ax.pie(vals, colors=colors, startangle=90, counterclock=False,
                       wedgeprops=dict(width=0.42, edgecolor="white", linewidth=1))
    fcs = forecast[0]
    for j, w in enumerate(wedges):
        if j < len(fcs) and fcs[j]:
            w.set(**_forecast_bar(colors[j]))
        elif not _published(s["basis"][j]):
            w.set_hatch("////")
    ax.set_aspect("auto")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if isinstance(panel.get("center"), str) and panel["center"]:
        ax.text(0, 0, panel["center"], ha="center", va="center", fontsize=L["value"] + 1.5, color="#0b0b0b")

    def place(renderer):
        # the plot is as wide as the figure: x limits keep the ring round and
        # leave both sides to the labels
        box = ax.get_window_extent(renderer=renderer)
        half_w = 1.3 * box.width / max(1.0, box.height)
        ax.set_xlim(-half_w, half_w); ax.set_ylim(-1.3, 1.3)
        unit_px = box.height / 2.6
        per_line = max(6, int((half_w - 1.2) * unit_px / (L["value"] * fig.dpi / 72.0)))
        room = (half_w - 1.12) * unit_px - 4          # px from a label's anchor to the image edge
        sides: Dict[int, List[Any]] = {1: [], -1: []}
        for j, w in enumerate(wedges):
            # (a slice of 0 has no area but is still named: 'C社 0%' at its
            # place on the ring, tied to it by a thin line)
            ang = math.radians((w.theta1 + w.theta2) / 2)
            side = 1 if math.cos(ang) >= 0 else -1
            t = ax.text(0, 0, "", ha="left" if side > 0 else "right", va="center", fontsize=L["value"],
                        color=INK)
            text = f"{panel['labels'][j]} {_fmt(vals[j], unit)}"
            # as wide as the side room allows (measured), never cutting a
            # Latin word that has room; the counted width when nothing fits
            floor = max(per_line, _word_floor(text))
            if not _wrap_to_fit(t, text, range(2 * per_line, floor - 1, -1),
                                lambda: t.get_window_extent(renderer=renderer).width <= room):
                t.set_text(_wrap(text, per_line))
            sides[side].append((t, ang, vals[j] <= 0))
        for side, items in sides.items():
            if not items:
                continue
            want = [1.12 * math.sin(a) for _t, a, _z in items]
            high = [t.get_window_extent(renderer=renderer).height / unit_px for t, _a, _z in items]
            ys = _spread(want, high, -1.28, 1.28, gap=0.02)
            for (t, ang, zero), y0, y, h in zip(items, want, ys, high):
                # a label moved up or down stays outside the ring — and so
                # does every line of it: the corner nearest the ring's centre
                # is kept clear too (a tall label near the top or the bottom
                # printed its first lines over the ring)
                near = max(0.0, abs(y) - h / 2)
                x0 = abs(1.12 * math.cos(ang))
                x = side * max(x0, math.sqrt(max(0.0, 1.12 ** 2 - y * y)),
                               math.sqrt(max(0.0, 1.05 ** 2 - near * near)))
                t.set_position((x, y))
                if zero or abs(y - y0) > 0.04 or abs(x) - x0 > 0.15:
                    ax.plot([1.01 * math.cos(ang), x - side * 0.02], [1.01 * math.sin(ang), y],
                            color="#b9b8b1", linewidth=0.6, zorder=1)
    return [ax], [], place, (0.0, sum(vals))


def _draw_slope(fig, panel, L, unit, forecast, fmt):
    ax = fig.add_subplot(111)
    series = panel["series"]
    lo, hi = _value_range(series, False)
    ends: List[Any] = []                              # (series index, left text, right text)
    for i, s in enumerate(series):
        color = _SLOPE_COLOR[s["direction"]]
        emph = s.get("role") == "emphasis"
        _plot_runs(ax, [0.0, 1.0], s, forecast[i], color, "o", 4.5, 1.6 * (1.3 if emph else 1.0),
                   3 if emph else 2)
        v0, v1 = float(s["values"][0]), float(s["values"][1])
        kw = dict(textcoords="offset points", va="center", fontsize=L["value"],
                  color="#0b0b0b" if emph else INK)
        ends.append((s, ax.annotate(fmt(v0), (0, v0), xytext=(-7, 0), ha="right", **kw),
                     ax.annotate("", (1, v1), xytext=(7, 0), ha="left", **kw), fmt(v1)))
    ax.set_xlim(-0.6, 1.6)
    ax.set_xticks([0, 1]); ax.set_xticklabels([str(l) for l in panel["labels"]], fontsize=L["tick"])
    ax.set_ylabel(unit)
    _value_axis_like_line(ax, lo, hi)
    _plain_value_ticks(ax, L)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)

    def place(renderer):
        # right labels ('name value') wrap until they fit the image (with
        # the room a moved label needs). Each label on its own, by its
        # measured width, and not narrower than its longest Latin word
        # ('Internatio / nal' was cut when a long kana name shared the chart)
        room = fig.bbox.x1 - 4 - 13 * fig.dpi / 72.0

        def wrap_all(cut_words: bool) -> float:
            for s, _l, r, value in ends:
                text = f"{s.get('name', '')} {value}"
                floor = 6 if cut_words else max(6, _word_floor(text))
                widths = list(range(28, floor - 1, -2))
                _wrap_to_fit(r, text, widths + [floor] * (widths[-1:] != [floor]),
                             lambda: r.get_window_extent(renderer=renderer).x1 <= room)
            return max(r.get_window_extent(renderer=renderer).x1 for _s, _l, r, _v in ends) - room
        over = wrap_all(False)
        if over > 0:
            # a word wider than the room: the lines give way (the right
            # end moves left, to the middle of the plot at most) …
            width = ax.get_window_extent(renderer=renderer).width
            at = width * 1.6 / 2.2 - over - 2          # px from the plot's left edge to the right end
            ax.set_xlim(-0.6, 2.6 if at <= 0 else min(2.6, max(1.6, 1.6 * width / at - 0.6)))
            if wrap_all(False) > 0:
                wrap_all(True)                       # … and only then is a word cut
        # labels of close ends are spread to a minimum gap (none is dropped)
        box = ax.get_window_extent(renderer=renderer)
        for k in (1, 2):
            texts = [e[k] for e in ends]
            boxes = [t.get_window_extent(renderer=renderer) for t in texts]
            want = [(b.y0 + b.y1) / 2 for b in boxes]
            ys = _spread(want, [b.height for b in boxes], box.y0, box.y1, gap=2.0)
            side = -1 if k == 1 else 1
            for t, b, y0, y in zip(texts, boxes, want, ys):
                dy = (y - y0) * 72.0 / fig.dpi
                if abs(y - y0) <= 0.3 * b.height:
                    t.xyann = (side * 7, dy)
                    continue
                # a label moved off its end is tied to it by a thin line
                t.xyann = (side * 20, dy)
                ax.annotate("", t.xy, xytext=(side * 18, dy), textcoords="offset points",
                            arrowprops=dict(arrowstyle="-", color="#b9b8b1", linewidth=0.6,
                                            shrinkA=0, shrinkB=4))
    return [ax], [], place, None


def _draw_line_period(fig, panel, L, unit, forecast, fmt):
    from matplotlib.lines import Line2D
    ax = fig.add_subplot(111)
    series = panel["series"]
    x = [float(v) for v in panel["x"]]
    colors = _series_colors(series)
    ms = 4.5 if len(x) <= 24 else 3.0 if len(x) <= 40 else 2.2      # many periods: small markers
    labels: List[Any] = []
    label_series: Dict[int, int] = {}
    label_moves: Dict[int, List[Any]] = {}
    protected = set()
    marks: List[Any] = []
    handles: List[Any] = []
    for i, s in enumerate(series):
        emph = s.get("role") == "emphasis" and len(series) > 1
        lw = 1.6 * (1.3 if emph else 1.0)
        marker = MARKERS[i % len(MARKERS)]
        runs = _plot_runs(ax, x, s, forecast[i], colors[i], marker, ms, lw, 3 if emph else 2)
        for run in runs:
            marks.append((i, "line", ([(p[0], p[1]) for p in run], ms + 1, lw)))
        pts = [p for run in runs for p in run]
        # the first and the last value of a series are labelled
        for px, py, _b, _f in ([pts[0], pts[-1]] if len(pts) > 1 else pts):
            up = (((0, 7), "baseline", "center"), ((0, -7), "top", "center"))
            places = list(up if py >= 0 else up[::-1]) + [((7, 0), "center", "left")]
            t = ax.annotate(fmt(py), (px, py), textcoords="offset points", xytext=places[0][0],
                            va=places[0][1], ha=places[0][2], fontsize=L["value"], color=INK)
            labels.append(t)
            label_series[id(t)] = i
            label_moves[id(t)] = places
            if s.get("role") == "emphasis":
                protected.add(id(t))
        handles.append(Line2D([0], [0], color=colors[i], marker=marker, markersize=ms, linewidth=lw,
                              label=s.get("name", "")))
    _period_ticks(ax, x, panel["labels"], L["tick"])
    ax.set_ylabel(unit)
    _value_axis_like_line(ax, *_value_range(series, False))
    _plain_value_ticks(ax, L)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ranked = sorted(labels, key=lambda t: 0 if id(t) in protected else 1)

    def place(renderer):
        _avoid_marks(fig, ax, ranked, label_series, label_moves, marks, protected, drop=False)
        _fit_value_labels(fig, ax, labels, False, False)
        _avoid_marks(fig, ax, ranked, label_series, label_moves, marks, protected, drop=True)
        _drop_overlapping(fig, ranked)
    return [ax], (handles if len(series) > 1 else []), place, None


def _draw_ridge(fig, panel, L, unit, forecast, fmt):
    import matplotlib.ticker as mticker
    series = panel["series"]
    n = len(series)
    x = [float(v) for v in panel["x"]]
    y0, y1 = float(panel["y_range"][0]), float(panel["y_range"][1])
    colors = _series_colors(series)
    axes = list(fig.subplots(n, 1, sharex=True, squeeze=False)[:, 0])
    ticks = _two_ticks(y0, y1)
    for i, (ax, s) in enumerate(zip(axes, series)):
        emph = s.get("role") == "emphasis"
        runs = _plot_runs(ax, x, s, forecast[i], colors[i], "o", 3.0, 1.4 * (1.3 if emph else 1.0), 3)
        if panel["fill"]:
            # the area is read from 0 (never from the band's bottom)
            for run in runs:
                if len(run) > 1:
                    ax.fill_between([p[0] for p in run], [p[1] for p in run], 0, color=colors[i],
                                    alpha=0.15, linewidth=0, zorder=1)
            if y0 < 0:
                ax.axhline(0, color=GRID, linewidth=0.8, zorder=1.5)
        ax.set_ylim(y0, y1)                           # the same scale on every band
        ax.yaxis.set_major_locator(mticker.FixedLocator(ticks))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(_step_formatter(ax.yaxis)))
        ax.tick_params(labelsize=L["tick"] - 1, length=2)
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        pts = [p for run in runs for p in run]
        # the band's name sits inside, top left — or bottom left when the
        # line itself runs along the top there
        near = [(p[1] - y0) / (y1 - y0) for p in pts if p[0] <= x[0] + 0.45 * (x[-1] - x[0])]
        low = bool(near) and max(near) > 0.68 and min(near) > 0.4
        ax.text(0.012, 0.07 if low else 0.94, _wrap(s.get("name", ""), 30), transform=ax.transAxes,
                ha="left", va="bottom" if low else "top", fontsize=L["value"] + 0.5,
                color="#0b0b0b" if emph else INK, zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.0))
        if pts:
            ax.annotate(fmt(pts[-1][1]), (pts[-1][0], pts[-1][1]), textcoords="offset points",
                        xytext=(6, 0), ha="left", va="center", fontsize=L["value"], color=INK)
    _period_ticks(axes[-1], x, panel["labels"], L["tick"])
    if unit:
        axes[0].annotate(unit, (1, 1), xycoords="axes fraction", textcoords="offset points", xytext=(0, 5),
                         ha="right", va="bottom", fontsize=L["tick"], color=INK)
    return axes, [], None, None


# ---------------------------------------------------------------------------
# stage-2 forms (enhanced only): scatter and heatmap. They use the stage-1
# tail (``_finish_new``). Ranges, emphasis, decimals and notes arrive in the
# panel; nothing is computed from the data here (no trend line, no totals).

def _axis_title(title: Any, unit: Any) -> str:
    title, unit = str(title or ""), str(unit or "")
    return f"{title}（{unit}）" if title and unit else (title or unit)


def _box_hit(a, b, gap: float = 0.0) -> bool:
    return not (a[2] + gap <= b[0] or b[2] + gap <= a[0] or a[3] + gap <= b[1] or b[3] + gap <= a[1])


def _box_dist(p, b) -> float:
    """Distance (px) from a point to the nearest point of a box."""
    return math.hypot(max(b[0] - p[0], 0.0, p[0] - b[2]), max(b[1] - p[1], 0.0, p[1] - b[3]))


# a scatter leader line (from a name that found no place beside its point)
_LEADER_GID = "scatter-leader"


def _place_point_labels(fig, ax, renderer, texts: List[Any], points: List[Any], radius: Any,
                        first: Optional[int]) -> Dict[str, int]:
    """Scatter: every point keeps its name, and every name reads as its
    own point's. A name first looks for a place right beside its point:
    inside the plot, clear of the other names and of every marker, and
    nearer to its own point than to any other. The point with the fewest
    such places left chooses first (after the emphasised one). A name with
    no place beside its point goes to the nearest free place in the plot
    and is tied to its point by a thin leader line. Returns the facts:
    label_on_marks (names on another point's marker), label_leaders,
    label_misattached (names nearer to another point than to their own
    WITHOUT a leader; always 0 by construction, measured all the same).
    ``radius`` is one number (scatter: every marker the same) or one per
    point (bubble: the circles are tested as circles, and 'near' is the
    distance to a circle's edge)."""
    box = ax.get_window_extent(renderer=renderer)
    pts = [tuple(float(v) for v in p) for p in ax.transData.transform(points)]
    n = len(pts)
    sizes = []
    for t in texts:
        b = t.get_window_extent(renderer=renderer)
        sizes.append((b.width, b.height))
    circles = isinstance(radius, (list, tuple))
    radii = [float(r) for r in radius] if circles else [radius] * n
    marks = [(x - r, y - r, x + r, y + r) for (x, y), r in zip(pts, radii)]
    line_h = min(h for _w, h in sizes) if sizes else 1.0
    clears = [r + 3.0 for r in radii]
    nears = [c + 0.75 * line_h for c in clears]
    reach = int(box.height / max(1.0, line_h / 2)) + 1

    def candidates(i: int) -> List[Any]:
        """(distance, …preference, box, beside): every place inside the plot
        that is off the point's own marker, nearest first, right before left."""
        (w, h), (px, py), clear = sizes[i], pts[i], clears[i]
        xs = sorted({0.0, w / 4, -w / 4, w / 2, -w / 2}
                    | {side * (w / 2 + clear + a * 8.0) for side in (1, -1) for a in range(40)})
        out = []
        for dx in xs:
            for k in range(-reach, reach + 1):
                dy = k * line_h / 2
                b = (px + dx - w / 2, py + dy - h / 2, px + dx + w / 2, py + dy + h / 2)
                d = _box_dist((px, py), b)
                if d < clear - 0.01:
                    continue                         # on its own marker
                if b[0] < box.x0 + 1 or b[2] > box.x1 - 1 or b[1] < box.y0 + 1 or b[3] > box.y1 - 1:
                    continue
                out.append((round(d, 1), 0 if dx > 0 else 1, abs(dy), 0 if dy >= 0 else 1, b, d))
        out.sort(key=lambda c: c[:4])
        return out

    def own(i: int, b, d: float) -> bool:
        """Is the box at least as near to its own point as to any other?"""
        if circles:                                  # (to the circles' edges)
            return not any(_box_dist(pts[j], b) - radii[j] < d - radii[i] - 1e-6 for j in range(n) if j != i)
        return not any(_box_dist(pts[j], b) < d - 1e-6 for j in range(n) if j != i)

    def off_marks(i: int, b) -> bool:
        if circles:
            return not any(_box_dist(pts[j], b) < radii[j] + 1.0 for j in range(n) if j != i)
        return not any(_box_hit(b, marks[j]) for j in range(n) if j != i)

    cands = [candidates(i) for i in range(n)]
    beside = [[c for c in cands[i] if c[5] <= nears[i] and off_marks(i, c[4]) and own(i, c[4], c[5])]
              for i in range(n)]
    placed: List[Any] = []
    chosen: Dict[int, Any] = {}

    def free(b) -> bool:
        return not any(_box_hit(b, q, 1.5) for q in placed)

    # 1. beside the point; the point with the fewest places left goes first
    todo = set(range(n))
    while todo:
        if first in todo:
            i, options = first, [c for c in beside[first] if free(c[4])]
        else:
            left = {j: [c for c in beside[j] if free(c[4])] for j in todo}
            i = min(todo, key=lambda j: (len(left[j]) or 10 ** 6, j))
            options = left[i]
        if not options:
            if i == first:
                first = None                         # (the emphasised name needs a leader too)
                continue
            break                                    # nobody left has a place beside its point
        chosen[i] = options[0][4]
        placed.append(chosen[i])
        todo.discard(i)

    # 2. the rest: the nearest free place anywhere in the plot, with a leader
    leaders: Dict[int, Any] = {}                     # point -> (start, end) px

    def leader(i: int, b):
        px, py = pts[i]
        ex, ey = min(max(px, b[0]), b[2]), min(max(py, b[1]), b[3])
        length = math.hypot(ex - px, ey - py) or 1.0
        k = min(1.0, radii[i] / length)
        return (px + (ex - px) * k, py + (ey - py) * k), (ex, ey)

    def crosses(seg, boxes) -> bool:
        class _B:                                    # (the shape _segment_hits reads)
            def __init__(self, q):
                self.x0, self.y0, self.x1, self.y1 = q
        return any(_segment_hits(seg[0], seg[1], _B(q), 0.5) for q in boxes)

    for i in sorted(todo, key=lambda j: (cands[j][0][0] if cands[j] else 0.0, j)):
        best = None
        for level in range(3):
            for c in cands[i]:
                b = c[4]
                if level <= 1 and (not free(b) or not off_marks(i, b)):
                    continue
                if level == 0:
                    seg = leader(i, b)
                    if crosses(seg, placed) or crosses(seg, [marks[j] for j in range(n) if pts[j] != pts[i]]) \
                            or any(crosses(other, [b]) for other in leaders.values()):
                        continue
                best = b
                break
            if best is not None or level == 1:
                break
        if best is None and cands[i]:
            # nowhere free in the whole plot: the place that covers the least
            def covered(c):
                b = c[4]
                return sum(max(0.0, min(b[2], q[2]) - max(b[0], q[0])) * max(0.0, min(b[3], q[3]) - max(b[1], q[1]))
                           for q in placed)
            best = min(cands[i], key=lambda c: (covered(c), c[:4]))[4]
        if best is None:
            continue                                 # (a label larger than the plot stays at its point)
        chosen[i] = best
        placed.append(best)
        leaders[i] = leader(i, best)

    scale = 72.0 / fig.dpi
    to_data = ax.transData.inverted()
    for i, b in chosen.items():
        px, py = pts[i]
        texts[i].xyann = (((b[0] + b[2]) / 2 - px) * scale, ((b[1] + b[3]) / 2 - py) * scale)
    for i, seg in leaders.items():
        (sx, sy), (ex, ey) = to_data.transform(list(seg))
        ax.plot([sx, ex], [sy, ey], color="#898781", linewidth=0.6, zorder=2.5, clip_on=False, gid=_LEADER_GID,
                solid_capstyle="butt", scalex=False, scaley=False)
    if circles:
        on_marks = sum(1 for i, b in chosen.items()
                       if any(_box_dist(pts[j], b) < radii[j] - 1.0 for j in range(n)))
    else:
        on_marks = sum(1 for i, b in chosen.items()
                       if any(_box_hit(b, marks[j], -1.0) for j in range(n) if j != i and pts[j] != pts[i]))
    return {
        "label_on_marks": on_marks,
        "label_leaders": len(leaders),
        "label_misattached": sum(1 for i, b in chosen.items()
                                 if i not in leaders and not own(i, b, _box_dist(pts[i], b))),
    }


def _draw_scatter(fig, panel, L, forecast):
    ax = fig.add_subplot(111)
    sx, sy = panel["series"]
    labels = list(panel["labels"])
    emphasis = panel.get("emphasis") if panel.get("emphasis") in labels else None
    ms = 5.5
    points: List[Any] = []
    texts: List[Any] = []
    for j, label in enumerate(labels):
        x, y = float(sx["values"][j]), float(sy["values"][j])
        emph = emphasis is not None and label == emphasis
        color = CAT[0] if emphasis is None else ROLE["emphasis"] if emph else ROLE["context"]
        # hollow when EITHER value is not 公表 (or is a forecast)
        hollow = (not _published(sx["basis"][j]) or not _published(sy["basis"][j])
                  or forecast[0][j] or forecast[1][j])
        if hollow:
            ax.plot([x], [y], linestyle="none", marker="o", markersize=ms + 1, markerfacecolor="white",
                    markeredgecolor=color, markeredgewidth=1.4, zorder=4 if emph else 3, clip_on=False)
        else:
            ax.plot([x], [y], linestyle="none", marker="o", markersize=ms, color=color,
                    zorder=4 if emph else 3, clip_on=False)
        points.append((x, y))
        texts.append(ax.annotate(str(label), (x, y), textcoords="offset points", xytext=(0, 0), ha="center",
                                 va="center", multialignment="center", fontsize=L["value"],
                                 color="#0b0b0b" if emph else INK, annotation_clip=False, zorder=5))
    x0, x1, y0, y1, x_title = _scatter_frame(ax, panel, L)
    facts: Dict[str, Any] = {"label_on_marks": 0, "label_leaders": 0, "label_misattached": 0,
                             "x_lim": (x0, x1), "y_lim": (y0, y1)}

    def place(renderer):
        _scatter_fit(fig, ax, renderer, L, x_title, texts, labels)
        radius = ((ms + 1) / 2 + 0.7) * fig.dpi / 72.0
        first = labels.index(emphasis) if emphasis is not None else None
        facts.update(_place_point_labels(fig, ax, renderer, texts, points, radius, first))
    return [ax], [], place, (y0, y1), facts


def _scatter_frame(ax, panel, L):
    """Scatter / bubble: both ranges exactly as the spec wrote them, a grid,
    zero lines, the two axis titles. Returns (x0, x1, y0, y1, x title)."""
    import matplotlib.ticker as mticker
    x0, x1 = float(panel["x_range"][0]), float(panel["x_range"][1])
    y0, y1 = float(panel["y_range"][0]), float(panel["y_range"][1])
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(mticker.MaxNLocator(nbins=6))
        axis.set_major_formatter(mticker.FuncFormatter(_step_formatter(axis)))
    ax.tick_params(labelsize=L["tick"])
    ax.grid(color=GRID)
    ax.set_axisbelow(True)
    if x0 < 0 < x1:
        ax.axvline(0, color="#b9b8b1", linewidth=0.8, zorder=1.5)
    if y0 < 0 < y1:
        ax.axhline(0, color="#b9b8b1", linewidth=0.8, zorder=1.5)
    # axis titles, upright: the y measure above the axis, the x measure under it
    ax.annotate(_wrap(_axis_title(panel.get("y_title"), panel.get("y_unit") or panel.get("unit")), 44),
                (0, 1), xycoords="axes fraction", textcoords="offset points", xytext=(0, 6),
                ha="left", va="bottom", fontsize=L["tick"], color=INK, annotation_clip=False)
    x_title = ax.annotate(_wrap(_axis_title(panel.get("x_title"), panel.get("x_unit")), 44),
                          (1, 0), xycoords="axes fraction", textcoords="offset points", xytext=(0, -20),
                          ha="right", va="top", fontsize=L["tick"], color=INK, annotation_clip=False)
    return x0, x1, y0, y1, x_title


def _scatter_fit(fig, ax, renderer, L, x_title, texts: List[Any], labels: List[Any]) -> None:
    """Scatter / bubble, once the plot has its place: tick labels that fit,
    the x title under them, long names wrapped."""
    _thin_value_ticks(fig, ax, True)
    _fit_axis_edges(fig, ax)
    _thin_value_ticks(fig, ax, True)
    box = ax.get_window_extent(renderer=renderer)
    # the x title sits under the tick labels, whatever their height
    ticks = [t.get_window_extent(renderer=renderer).y0 for t in _shown_ticks(ax.xaxis, ax.get_xlim())]
    x_title.xyann = (0, -((box.y0 - min(ticks or [box.y0])) * 72.0 / fig.dpi + 4))
    # a long name is wrapped (measured; a Latin word is kept whole)
    room = min(1.05 * fig.dpi, 0.45 * box.width)
    for t, label in zip(texts, labels):
        name = str(label)
        floor = max(6, _word_floor(name))
        widths = [w for w in (40, 32, 28, 24, 20, 16, 14, 12, 10, 8, 6) if w > floor] + [floor]
        _wrap_to_fit(t, name, widths, lambda: t.get_window_extent(renderer=renderer).width <= room)


# ---------------------------------------------------------------------------
# stage-4a forms (enhanced only): bubble (a scatter whose circles carry a
# third measure as their AREA) and rank (the order of the series over time).
# Ranges, ranks, decimals and notes arrive in the panel.

# a bubble's radius in px of the 1100 px wide image: the largest value
# (size_range[1]) gets _BUBBLE_R_MAX, the others r = R_MAX * sqrt(v / max)
# (the AREA is proportional to the value); a value below the panel's
# size_floor (= size_range[1] * (R_MIN / R_MAX)**2, about 1.3 % of the
# largest) is drawn at _BUBBLE_R_MIN so that it stays visible — the spec
# says so in a note, and the size key marks such a circle
_BUBBLE_R_MAX = 26.0
_BUBBLE_R_MIN = 3.0
_BUBBLE_ALPHA = 0.55
_BUBBLE_EDGE = 0.8                                   # outline (pt); a hollow bubble: _BUBBLE_EDGE_HOLLOW
_BUBBLE_EDGE_HOLLOW = 1.3
_BUBBLE_GID = "bubble"
# the size key's words for a circle drawn at the floor radius
_BUBBLE_FLOOR_MARK = "（最小サイズ）"


def _bubble_floor(panel: Dict[str, Any]) -> float:
    """The value below which a circle is drawn at the floor radius: the
    panel's size_floor, or the same number computed for a hand-built panel."""
    floor = panel.get("size_floor")
    if _is_num(floor) and math.isfinite(floor) and floor > 0:
        return float(floor)
    return float(panel["size_range"][1]) * (_BUBBLE_R_MIN / _BUBBLE_R_MAX) ** 2


def _bubble_radius_px(value: float, largest: float, floor: Optional[float] = None) -> float:
    """Radius in px of the 1100 px wide image (area proportional to the
    value; exactly _BUBBLE_R_MIN for a value below ``floor``)."""
    if floor is not None and float(value) < floor:
        return _BUBBLE_R_MIN
    return max(_BUBBLE_R_MIN, _BUBBLE_R_MAX * math.sqrt(max(0.0, float(value)) / float(largest)))


def _amount(v: float) -> str:
    """A data value as it is: thousands separators and its own decimals
    (the number's shortest decimal form — nothing is rounded)."""
    from decimal import Decimal
    text = f"{Decimal(repr(float(v))):,f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if not text.strip("-0.,") else text


# text in a categorical colour is darkened until it reads on white
_TEXT_CONTRAST = 4.5


def _luminance(rgb) -> float:
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb[:3]]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _text_tone(color: str) -> str:
    """The colour for TEXT of a categorical colour: the same hue, darkened
    in 5 % steps until its contrast on white is at least 4.5 : 1 (the
    palette has no text variants; yellow '#eda100' on white is 2.2 : 1)."""
    from matplotlib.colors import to_hex, to_rgb
    rgb = to_rgb(color)
    for step in range(21):
        tone = tuple(c * (1 - 0.05 * step) for c in rgb)
        if 1.05 / (_luminance(tone) + 0.05) >= _TEXT_CONTRAST:
            return to_hex(tone)
    return "#000000"


def _draw_bubble(fig, panel, L, forecast):
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    ax = fig.add_subplot(111)
    sx, sy, sz = panel["series"]
    labels = list(panel["labels"])
    emphasis = panel.get("emphasis") if panel.get("emphasis") in labels else None
    largest = float(panel["size_range"][1])
    to_pt = 72.0 * L["width"] / 1100.0               # px of the 1100 px image -> points
    sizes = [float(v) for v in sz["values"]]
    floor = _bubble_floor(panel)
    radii_pt = [_bubble_radius_px(v, largest, floor) * to_pt for v in sizes]
    # the largest first: a small bubble is never hidden under a large one
    order = sorted(range(len(labels)), key=lambda j: (-sizes[j], j))
    depth = {j: k for k, j in enumerate(order)}
    points: List[Any] = []
    texts: List[Any] = []
    hollows: List[bool] = []
    for j, label in enumerate(labels):
        x, y = float(sx["values"][j]), float(sy["values"][j])
        emph = emphasis is not None and label == emphasis
        color = CAT[0] if emphasis is None else ROLE["emphasis"] if emph else ROLE["context"]
        # outline only when ANY of the three values is not 公表 (or is a forecast)
        hollow = (any(not _published(s["basis"][j]) for s in (sx, sy, sz))
                  or any(forecast[i][j] for i in range(3)))
        ax.plot([x], [y], linestyle="none", marker="o", markersize=2 * radii_pt[j],
                markerfacecolor="none" if hollow else to_rgba(color, _BUBBLE_ALPHA), markeredgecolor=color,
                markeredgewidth=_BUBBLE_EDGE_HOLLOW if hollow else _BUBBLE_EDGE,
                zorder=3 + 0.01 * depth[j], clip_on=False, gid=_BUBBLE_GID)
        points.append((x, y))
        hollows.append(bool(hollow))
        texts.append(ax.annotate(str(label), (x, y), textcoords="offset points", xytext=(0, 0), ha="center",
                                 va="center", multialignment="center", fontsize=L["value"],
                                 color="#0b0b0b" if emph else INK, annotation_clip=False, zorder=5))
    x0, x1, y0, y1, x_title = _scatter_frame(ax, panel, L)
    # the size key: the largest and the smallest bubble at their drawn radii,
    # each with its REAL value (no invented reference sizes); a circle at the
    # floor radius says that its size is the smallest drawn, not its value's
    unit = str(panel.get("size_unit") or "")
    ends = [order[0]] + ([order[-1]] if sizes[order[-1]] != sizes[order[0]] else [])
    handles = [Line2D([0], [0], linestyle="none", marker="o", markersize=2 * radii_pt[j],
                      markerfacecolor=to_rgba(ROLE["context"], _BUBBLE_ALPHA), markeredgecolor=ROLE["context"],
                      markeredgewidth=_BUBBLE_EDGE,
                      label=f"{_amount(sizes[j])} {unit}".strip()
                      + (_BUBBLE_FLOOR_MARK if sizes[j] < floor else "")) for j in ends]
    px = L["dpi"] / 72.0                             # points -> px of the saved image
    facts: Dict[str, Any] = {
        "label_on_marks": 0, "label_leaders": 0, "label_misattached": 0, "x_lim": (x0, x1), "y_lim": (y0, y1),
        "bubbles": len(labels), "bubble_radii": [round(r * px, 2) for r in radii_pt],
        "bubble_floored": sum(1 for v in sizes if v < floor), "size_floor": floor,
        "bubble_hollow": sum(hollows), "bubbles_outside": 0,
        "size_key": [(round(radii_pt[j] * px, 2), sizes[j]) for j in ends]}

    def place(renderer):
        _scatter_fit(fig, ax, renderer, L, x_title, texts, labels)
        scale = fig.dpi / 72.0
        radii = [(r + _BUBBLE_EDGE_HOLLOW / 2) * scale for r in radii_pt]
        first = labels.index(emphasis) if emphasis is not None else None
        facts.update(_place_point_labels(fig, ax, renderer, texts, points, radii, first))
        # nothing is clipped: a bubble may cross the axes box, never the image edge
        fb = fig.bbox
        facts["bubbles_outside"] = sum(
            1 for (cx, cy), r in zip(ax.transData.transform(points), radii)
            if cx - r < fb.x0 or cx + r > fb.x1 or cy - r < fb.y0 or cy + r > fb.y1)
    return [ax], handles, place, (y0, y1), facts


# rank: the number of series a rank chart takes
_RANK_SERIES = (3, 8)
_RANK_LINE_GID = "rank-line"
_RANK_LEADER_GID = "rank-leader"
# a label column (names with their values) takes at most this share of the
# plot's width on each side
_RANK_SIDE = 0.27


def _draw_rank(fig, panel, L, unit, forecast):
    ax = fig.add_subplot(111)
    series = panel["series"]
    n = len(series)
    x = [float(v) for v in panel["x"]]
    decimals = int(panel["decimals"])
    emphasised = any(s.get("role") == "emphasis" for s in series)
    ms = 4.5 if len(x) <= 12 else 3.4 if len(x) <= 24 else 2.4      # many periods: small markers
    # the ranks' rows, only between the first and the last period
    ax.hlines(range(1, n + 1), x[0], x[-1], color=GRID, linewidth=0.8, zorder=1)
    ends: List[Any] = []                              # (series index, left label, right label)
    for i, s in enumerate(series):
        emph = s.get("role") == "emphasis"
        color = (ROLE["emphasis"] if emph else ROLE["context"]) if emphasised else CAT[i % len(CAT)]
        lw = 1.8 * (1.4 if emph else 1.0)
        z = 4 if emph else 2 + 0.01 * (n - i)
        before = len(ax.lines)
        # the line runs through (period, rank); the value's basis and forecast flag set the marker
        _plot_runs(ax, x, {"values": [float(k) for k in s["ranks"]], "basis": s["basis"]}, forecast[i], color,
                   "o", ms, lw, z)
        for ln in ax.lines[before:]:
            ln.set_gid(f"{_RANK_LINE_GID}-{i}")
            ln.set_clip_on(False)
        # without an emphasis a label takes its line's colour (series tied at
        # both ends are told apart by it), darkened to read as text
        ink = ("#0b0b0b" if emph else INK) if emphasised else _text_tone(color)
        kw = dict(textcoords="offset points", va="center", fontsize=L["value"],
                  color=ink, annotation_clip=False, zorder=5)
        # (rounded as the HTML page rounds: half away from zero, never '-0.00')
        texts = [f"{s.get('name', '')}  {_heat_text(float(s['values'][j]), decimals, True)}" for j in (0, -1)]
        ends.append((i, ax.annotate(texts[0], (x[0], s["ranks"][0]), xytext=(-8, 0), ha="right",
                                    multialignment="right", **kw),
                     ax.annotate(texts[1], (x[-1], s["ranks"][-1]), xytext=(8, 0), ha="left",
                                 multialignment="left", **kw), texts))
    # 1 at the top; only whole ranks on the axis
    ax.set_ylim(n + 0.5, 0.5)
    ax.set_yticks(range(1, n + 1))
    ax.set_yticklabels([f"{k}位" for k in range(1, n + 1)], fontsize=L["tick"])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    _period_ticks(ax, x, panel["labels"], L["tick"])
    pad = (x[-1] - x[0]) * 0.5
    ax.set_xlim(x[0] - pad, x[-1] + pad)
    if unit:
        # the unit of the printed values, once, above the right labels
        ax.annotate(f"（{unit}）", (1, 1), xycoords="axes fraction", textcoords="offset points", xytext=(0, 5),
                    ha="right", va="bottom", fontsize=L["tick"], color=INK, annotation_clip=False)
    facts: Dict[str, Any] = {"rank_lines": n, "rank_labels": 2 * n, "rank_periods": len(x),
                             "rank_label_leaders": 0, "x_lim": (x[0], x[-1])}

    def place(renderer):
        box = ax.get_window_extent(renderer=renderer)
        gap = 8 * fig.dpi / 72.0
        room = _RANK_SIDE * box.width - gap - 4

        def wrap_all(cut_words: bool) -> None:
            for _i, left, right, texts in ends:
                for t, text in ((left, texts[0]), (right, texts[1])):
                    floor = 6 if cut_words else max(6, _word_floor(text))
                    widths = [w for w in (40, 32, 28, 24, 20, 16, 14, 12, 10, 8) if w > floor] + [floor]
                    _wrap_to_fit(t, text, widths, lambda: t.get_window_extent(renderer=renderer).width <= room)

        def widest(k: int) -> float:
            return max(e[k].get_window_extent(renderer=renderer).width for e in ends)
        wrap_all(False)
        if max(widest(1), widest(2)) > room:
            wrap_all(True)                           # (a word wider than the column is cut)
        # labels of tied or close ends are spread apart (none is dropped);
        # at the same rank the series listed first stays on top
        moves: Dict[int, List[Any]] = {}
        side_px: Dict[int, float] = {}
        for k in (1, 2):
            boxes = [e[k].get_window_extent(renderer=renderer) for e in ends]
            want = [(bb.y0 + bb.y1) / 2 - 1e-3 * i for i, bb in enumerate(boxes)]
            ys = _spread(want, [bb.height for bb in boxes], box.y0 + 1, box.y1 - 1, gap=2.0)
            slack = 0.3 * min(bb.height for bb in boxes)
            moves[k] = [(y - y0, abs(y - y0) > slack) for y0, y in zip(want, ys)]
            # (a moved label sits 10 pt further out, behind its thin line)
            far = (10 * fig.dpi / 72.0) if any(m for _d, m in moves[k]) else 0.0
            side_px[k] = max(bb.width for bb in boxes) + gap + 4 + far
        # the lines take what the two label columns leave
        per_px = (x[-1] - x[0]) / max(1.0, box.width - side_px[1] - side_px[2])
        ax.set_xlim(x[0] - side_px[1] * per_px, x[-1] + side_px[2] * per_px)
        leaders = 0
        for k in (1, 2):
            side = -1 if k == 1 else 1
            for e, (shift, moved) in zip(ends, moves[k]):
                t, dy = e[k], shift * 72.0 / fig.dpi
                if not moved:
                    t.xyann = (side * 8, dy)
                    continue
                # a label moved off its end is tied to it by a thin line
                t.xyann = (side * 18, dy)
                leaders += 1
                ax.annotate("", t.xy, xytext=(side * 16, dy), textcoords="offset points", annotation_clip=False,
                            arrowprops=dict(arrowstyle="-", color="#898781", linewidth=0.6, shrinkA=0,
                                            shrinkB=4), gid=_RANK_LEADER_GID)
        facts["rank_label_leaders"] = leaders
    return [ax], [], place, (1.0, float(n)), facts


# heatmap colours: ONE hue from light to dark over v_range; with values on
# both sides of 0, red below and blue above, white at 0, the same depth for
# the same distance from 0
# (the stop lists are those of HEAT in prelude_forms.js; a test compares them)
_HEAT_SEQ = ("#dcebfa", "#3f86dc", "#0b3d7a")
_HEAT_POS = ("#ffffff", "#6ba3e6", "#0b3d7a")
_HEAT_NEG = ("#ffffff", "#ec7f7e", "#8f1d1c")
_HEAT_GAP = "–"
# (the renderer's own remark, printed only when the numbers had to lose
# their decimals to fit the cells)
_HEAT_ROUNDED = "セルの数値は整数に丸めて表示"


def _ramp(stops, t: float):
    """The colour at t (0..1) on evenly spaced hex stops, as (r, g, b);
    each channel is a whole 0-255 step, as prelude_forms.js rounds it."""
    t = min(1.0, max(0.0, t)) * (len(stops) - 1)
    k = min(len(stops) - 2, int(t))
    a, b = ([int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in (stops[k], stops[k + 1]))
    return tuple(math.floor(a[i] + (b[i] - a[i]) * (t - k) + 0.5) / 255.0 for i in range(3))


def _heat_color(v: float, lo: float, hi: float, diverging: bool):
    if diverging:
        top = max(abs(lo), abs(hi)) or 1.0
        return _ramp(_HEAT_NEG if v < 0 else _HEAT_POS, abs(v) / top)
    return _ramp(_HEAT_SEQ, (v - lo) / (hi - lo) if hi > lo else 0.5)


def _heat_ink(rgb) -> str:
    """Text colour on a cell: white or black, whichever has the higher
    WCAG contrast ratio against the cell (one of the two always reaches
    4.5 : 1) — the rule of textOn in prelude_forms.js."""
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return "#ffffff" if 1.05 / (lum + 0.05) > (lum + 0.05) / 0.05 else "#000000"


def _has_bold() -> bool:
    """Does the chart font come with a bold face? (IPA Gothic does not:
    matplotlib would print a warning and draw the regular one.)"""
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm
    family = plt.rcParams["font.family"]
    name = family[0] if isinstance(family, (list, tuple)) and family else family
    key = f"bold:{name}"
    if key not in _font_cache:
        def heavy(w) -> bool:
            return (w >= 600) if isinstance(w, (int, float)) else str(w).lower() in (
                "bold", "semibold", "demibold", "demi", "heavy", "extra bold", "black")
        try:
            _font_cache[key] = "y" if any(f.name == name and heavy(f.weight) for f in fm.fontManager.ttflist) else None
        except Exception:
            _font_cache[key] = None
    return bool(_font_cache[key])


def _heat_text(v: float, decimals: int, published: bool) -> str:
    """A cell's number: rounded half away from zero on the number's
    shortest decimal form (0.125 -> 0.13, 2.675 -> 2.68: the HTML page
    rounds the same way), thousands separators, never '-0.00'."""
    from decimal import Decimal, ROUND_HALF_UP
    q = Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    if q == 0:
        q = q.copy_abs()
    text = f"{q:,f}"
    return text if published else f"({text})"


def _draw_heatmap(fig, panel, L, forecast):
    from matplotlib.patches import Rectangle
    from matplotlib.patheffects import withStroke
    ax = fig.add_subplot(111)
    series = panel["series"]
    labels = [str(l) for l in panel["labels"]]
    n, m = len(series), len(labels)
    lo, hi = float(panel["v_range"][0]), float(panel["v_range"][1])
    diverging = bool(panel["diverging"])
    decimals = int(panel["decimals"])
    unit = str(panel.get("unit") or "")
    renderer = fig.canvas.get_renderer()
    px = fig.dpi / 72.0

    def measure(text: str, size: float):
        t = fig.text(0, 0, text, fontsize=size)
        b = t.get_window_extent(renderer=renderer)
        t.remove()
        return b.width, b.height

    # row names at the left: wrapped until they take at most a third of the width
    names = [str(s.get("name", "")) for s in series]
    cap = 0.32 * fig.bbox.width
    for width in (16, 14, 12, 10, 8):
        wrapped = [_wrap(name, max(width, _word_floor(name))) for name in names]
        sizes = [measure(w or " ", L["cat"]) for w in wrapped]
        if max(s[0] for s in sizes) <= cap:
            break
    name_w, name_h = max(s[0] for s in sizes), max(s[1] for s in sizes)
    left = max(0.05, (name_w + 12.0) / fig.bbox.width)
    right = 0.98
    col_w = (right - left) * fig.bbox.width / m

    # cells
    cells: List[Any] = []                            # (text artist, value, published)
    frames: List[Any] = []                           # (dashed frame, column, row)
    for i, s in enumerate(series):
        for j, v in enumerate(s["values"]):
            if not _is_num(v):
                # a gap: no colour, a dash (never an interpolated value)
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="white", edgecolor=GRID,
                                       linewidth=0.6, zorder=1))
                ax.text(j, i, _HEAT_GAP, ha="center", va="center", fontsize=L["value"] + 1, color="#898781",
                        zorder=4)
                continue
            rgb = _heat_color(float(v), lo, hi, diverging)
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=rgb, edgecolor=GRID, linewidth=0.6,
                                   zorder=2))
            if forecast[i][j]:
                # dashed frame, readable on a light and on a dark cell
                for style, color in (("-", "white"), (FORECAST_DASH, "#0b0b0b")):
                    frames.append((ax.add_patch(Rectangle((j - 0.44, i - 0.44), 0.88, 0.88, fill=False,
                                                          edgecolor=color, linewidth=0.9, linestyle=style,
                                                          zorder=3)), j, i))
            t = ax.text(j, i, "", ha="center", va="center", fontsize=L["value"], color=_heat_ink(rgb),
                        zorder=4)
            cells.append((t, float(v), _published(s["basis"][j])))
    ax.set_xlim(-0.5, m - 0.5)
    ax.set_ylim(n - 0.5, -0.5)                       # panel order = top to bottom
    ax.set_yticks(range(n))
    ax.set_yticklabels(wrapped, fontsize=L["cat"])
    for tick, s in zip(ax.get_yticklabels(), series):
        if s.get("role") == "emphasis":
            # bold; a font without a bold face gets a thin outline instead
            tick.set_color("#0b0b0b")
            if _has_bold():
                tick.set_fontweight("bold")
            else:
                tick.set_path_effects([withStroke(linewidth=0.3, foreground="#0b0b0b")])
    # period labels under the grid: upright when they fit a column, else turned
    tick_size, turned = L["tick"], False
    label_w = max(measure(l or " ", tick_size)[0] for l in labels)
    if label_w + _TICK_GAP_FIT * tick_size * px > col_w:
        turned = True
        for tick_size in (L["tick"], 8, 7.5, 7, 6.5, 6, 5.5, 5):
            if measure("0", tick_size)[1] + (_TICK_GAP_FIT + 0.1) * tick_size * px <= col_w:
                break
        label_w = max(measure(l or " ", tick_size)[0] for l in labels)
    ax.set_xticks(range(m))
    ax.set_xticklabels(labels, fontsize=tick_size, rotation=90 if turned else 0)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)

    # the numbers: every cell prints its value. Smaller type first, then
    # turned upright in taller rows; the decimals go only when nothing else fits
    def texts(d: int) -> List[str]:
        return [_heat_text(v, d, pub) for _t, v, pub in cells]
    measured: Dict[int, Any] = {}

    def extent(d: int):
        if d not in measured:
            sizes10 = [measure(text, 10.0) for text in sorted(set(texts(d)))] or [(1.0, 1.0)]
            measured[d] = (max(s[0] for s in sizes10), max(s[1] for s in sizes10))
        return measured[d]
    facts: Dict[str, Any] = {}
    # room around a number (px); a dashed frame takes its share
    inset = 2.5
    pad = 7.0 if frames else 4.0

    def fit(overhead: float):
        budget = max(n * 0.3, 10.5 - overhead) * fig.dpi
        floor = max(name_h + 5.0, 0.26 * fig.dpi)
        tries = [decimals] + ([0] if decimals > 0 else [])
        for d in tries:
            w10, h10 = extent(d)
            for size in (L["value"], 7, 6.5, 6, 5.5):
                if w10 * size / 10 + pad <= col_w:
                    row = max(floor, h10 * size / 10 + pad, min(0.5, max(0.3, 1.9 / n)) * fig.dpi)
                    return d, size, 0, row
            for size in (7, 6.5, 6, 5.5, 5):
                row = max(floor, w10 * size / 10 + pad + 2)
                if h10 * size / 10 + pad <= col_w and n * row <= budget:
                    return d, size, 90, row
        w10, _h10 = extent(tries[-1])
        return tries[-1], 5, 90, max(floor, min(w10 * 0.5 + pad, budget / n))

    def plot_h(overhead: float) -> float:
        d, size, turn, row = fit(overhead)
        for (t, _v, _pub), text in zip(cells, texts(d)):
            t.set_text(text)
            t.set_fontsize(size)
            t.set_rotation(turn)
        for frame, j, i in frames:                   # just inside the cell's edge
            dx, dy = inset / col_w, inset / row
            frame.set_bounds(j - 0.5 + dx, i - 0.5 + dy, 1 - 2 * dx, 1 - 2 * dy)
        facts.update(cell_font=size, cell_rotation=turn, cell_decimals=d, cells=len(cells))
        # (the image height is a whole number of pixels: no half row of pixels is cut)
        return math.ceil((overhead + n * row / fig.dpi) * 100 - 1e-6) / 100 - overhead

    # the colour scale, top right above the grid: lo [light → dark] hi（unit）
    cax = fig.add_axes([0.5, 0.5, 0.1, 0.02])
    steps = 128
    cax.imshow([[_heat_color(lo + (hi - lo) * k / (steps - 1), lo, hi, diverging) for k in range(steps)]],
               aspect="auto", extent=(0, 1, 0, 1), interpolation="nearest")
    cax.set_xticks([]); cax.set_yticks([])
    for sp in cax.spines.values():
        sp.set_visible(True)
        sp.set_color(GRID)
        sp.set_linewidth(0.5)
    small = L["tick"] - 1
    kw = dict(transform=cax.transAxes, va="center", fontsize=small, color=INK)
    cax.text(-0.05, 0.5, _heat_text(lo, decimals, True), ha="right", **kw)
    hi_text = cax.text(1.05, 0.5, "", ha="left", **kw)
    if diverging and lo < 0 < hi:
        zero = -lo / (hi - lo)
        cax.plot([zero, zero], [0, 1.35], color=INK, linewidth=0.6, clip_on=False, transform=cax.transAxes)
        cax.text(zero, 1.5, "0", transform=cax.transAxes, ha="center", va="bottom", fontsize=small, color=INK)

    def place(renderer):
        text = _heat_text(hi, decimals, True) + (f"（{unit}）" if unit else "")
        if facts.get("cell_decimals", decimals) != decimals:
            text += "  " + _HEAT_ROUNDED
        hi_text.set_text(text)
        pos = ax.get_position()
        w_in, h_in = fig.get_size_inches()
        bar_w, bar_h = 1.0 / w_in, 0.085 / h_in
        x1 = pos.x1 - (hi_text.get_window_extent(renderer=renderer).width + 0.05 * fig.dpi + 2) / fig.bbox.width
        cax.set_position([x1 - bar_w, pos.y1 + 0.07 / h_in, bar_w, bar_h])
    ticks_in = (label_w / fig.dpi + 0.12) if turned else 0.3
    return [ax, cax], [], place, (lo, hi), plot_h, dict(
        ticks_in=ticks_in, left=left, right=right, top_extra=0.34 if diverging else 0.22, fit_right=False,
        auto_notes=False, extra_facts=facts)


# stage 3 (enhanced only): the two-column flow chart of a published
# breakdown table (entity x part). Entities at the left, parts at the right,
# one value scale for both columns, one band per cell whose thickness at
# both ends is the cell's value. Nothing is computed here: the order, the
# node totals, the decimals, the emphasis and the notes arrive in the panel
# (the totals are only checked against the cells before drawing).
_FLOW_ENTITIES = (2, 8)
_FLOW_PARTS = (2, 6)
# (matplotlib gids: 'flow-band:<entity>:<part>', 'flow-node:L:<i>' / 'flow-node:R:<j>')
_FLOW_BAND_GID = "flow-band"
_FLOW_NODE_GID = "flow-node"
# band opacity: entity colours without an emphasis; with one, that entity's
# bands are stronger and every other band is a light context grey
_FLOW_ALPHA = {"plain": 0.45, "emphasis": 0.62, "context": 0.3}
# a band never draws thinner than this many image pixels (its place in the
# node keeps the true thickness: the nodes do not grow)
_FLOW_MIN_PX = 1.2
# node labels: line spacing (used for measuring and for drawing), and the
# extra height (inches) a wrapped label keeps free around itself
_FLOW_LINESPACING = 1.1
_FLOW_BLOCK_AIR = 0.09


def _flow_ease(u: float) -> float:
    """How far a band has moved from its left height to its right height at
    the fraction ``u`` of the way across (the cubic Bezier whose two inner
    control points sit at the middle: level at both ends, steepest halfway)."""
    u = min(1.0, max(0.0, u))
    a, b = 0.0, 1.0
    for _ in range(40):
        t = (a + b) / 2
        if 1.5 * t - 1.5 * t * t + t ** 3 < u:
            a = t
        else:
            b = t
    t = (a + b) / 2
    return 3 * t * t - 2 * t ** 3


def _flow_columns(totals: List[float], label_h: List[float], k: float, gap: float, room: float):
    """Top edge and height of each node of one column (figure pixels, top =
    0) and the column's full height. Neighbours are ``gap`` apart, or more
    when their labels (centred on the nodes) would otherwise touch."""
    hs = [t * k for t in totals]
    top = max(0.0, (label_h[0] - hs[0]) / 2)
    ys = []
    for i, h in enumerate(hs):
        ys.append(top)
        if i + 1 < len(hs):
            top += h + max(gap, (label_h[i] + label_h[i + 1]) / 2 + room - (h + hs[i + 1]) / 2)
    return ys, hs, ys[-1] + hs[-1] + max(0.0, (label_h[-1] - hs[-1]) / 2)


def _draw_flow(fig, panel, L):
    from matplotlib.colors import to_rgba
    from matplotlib.patches import PathPatch, Rectangle
    from matplotlib.path import Path as MPath
    from matplotlib.patheffects import withStroke
    ax = fig.add_subplot(111)
    series = panel["series"]
    names_l = [str(l) for l in panel["labels"]]
    names_r = [str(s.get("name", "")) for s in series]
    n, m = len(names_l), len(names_r)
    cell = [[float(s["values"][i]) for s in series] for i in range(n)]
    published = [[_published(s["basis"][i]) for s in series] for i in range(n)]
    tot_l = [float(v) for v in panel["left_totals"]]
    tot_r = [float(v) for v in panel["right_totals"]]
    total = float(panel["total"])
    decimals = int(panel["decimals"])
    unit = str(panel.get("unit") or "")
    emphasis = panel.get("emphasis") if panel.get("emphasis") in names_l else None
    renderer = fig.canvas.get_renderer()
    dpi = fig.dpi
    one_px = dpi / L["dpi"]                          # one pixel of the image, in figure pixels
    left, right = 0.02, 0.98
    width = (right - left) * fig.bbox.width
    node_w, pad, gap = 0.065 * dpi, 0.045 * dpi, 0.07 * dpi

    def number(v: float) -> str:
        return _heat_text(v, decimals, True)

    bold = emphasis is not None and _has_bold()

    def measure(text: str, size: float, heavy: bool = False):
        # exactly as the labels are drawn (line spacing, weight): a wrapped
        # label measured with another line spacing comes out shorter than it is
        t = fig.text(0, 0, text, fontsize=size, linespacing=_FLOW_LINESPACING,
                     fontweight="bold" if heavy else "normal")
        b = t.get_window_extent(renderer=renderer)
        t.remove()
        return b.width, b.height

    # node labels 'name  total' outside the columns; a long name is wrapped
    # (the total then takes its own line) so that the bands keep their room
    def node_labels(names: List[str], totals: List[float], size: float, cap: float, strong: Optional[str] = None):
        out = []
        for name, value in zip(names, totals):
            heavy = bold and name == strong
            text = f"{name}  {number(value)}"
            w, h = measure(text, size, heavy)
            if w > cap:
                for chars in (16, 14, 12, 10, 8, 6):
                    text = _wrap(name, max(chars, _word_floor(name))) + "\n" + number(value)
                    w, h = measure(text, size, heavy)
                    if w <= cap:
                        break
            out.append((text, w, h))
        return out

    def rooms(labels) -> List[float]:
        # the height a label keeps free: a wrapped one gets more air above and
        # below, so that it reads as one block (its total on the last line
        # belongs to it, not to the next node's name)
        return [h + (_FLOW_BLOCK_AIR * dpi if "\n" in text else 0.0) for text, _w, h in labels]
    for label_size in (L["cat"], 7.5, 7.0, 6.5, 6.0):
        lab_l = node_labels(names_l, tot_l, label_size, 0.28 * width, emphasis)
        lab_r = node_labels(names_r, tot_r, label_size, 0.28 * width)
        x_l = max(w for _t, w, _h in lab_l) + pad    # left edge of the left column
        x_r = width - max(w for _t, w, _h in lab_r) - pad   # right edge of the right column
        if x_r - x_l - 2 * node_w >= 0.36 * width:
            break
    xa, xb = x_l + node_w, x_r - node_w              # the bands run from xa to xb
    xm = (xa + xb) / 2

    # the unit, once, above the columns
    head = str(panel.get("part_of") or "")
    head = _wrap(head + (f"（{unit}）" if unit else ""), 44)
    top_extra = 0.1 + (0.16 * (head.count("\n") + 1) if head else 0.0)

    def colour(i: int):
        if emphasis is None:
            return CAT[i % len(CAT)], _FLOW_ALPHA["plain"]
        if names_l[i] == emphasis:
            return ROLE["emphasis"], _FLOW_ALPHA["emphasis"]
        return ROLE["context"], _FLOW_ALPHA["context"]

    facts: Dict[str, Any] = {}
    band_labels: List[Any] = []

    def plot_h(overhead: float) -> float:
        # the value scale: the taller column's values take ``values_in``; the
        # chart shrinks them before it grows past a page (10.5 in)
        values_in = 1.5 + 0.23 * max(n, m)
        budget = (10.5 - overhead) * dpi
        while True:
            k = values_in * dpi / total
            room = 0.03 * dpi
            ys_l, hs_l, end_l = _flow_columns(tot_l, rooms(lab_l), k, gap, room)
            ys_r, hs_r, end_r = _flow_columns(tot_r, rooms(lab_r), k, gap, room)
            height = max(end_l, end_r)
            if height <= budget or values_in <= 1.0:
                break
            values_in = max(1.0, values_in * 0.9)
        # (the image height is a whole number of pixels)
        plot_in = math.ceil((overhead + height / dpi) * 100 - 1e-6) / 100 - overhead
        full = plot_in * dpi
        # the shorter column is centred on the taller one
        ys_l = [y + (full - end_l) / 2 for y in ys_l]
        ys_r = [y + (full - end_r) / 2 for y in ys_r]
        ax.set_xlim(0, width)
        ax.set_ylim(full, 0)                         # figure pixels, panel order = top to bottom
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.patch.set_visible(False)

        # nodes
        min_h = 2 * one_px
        for side, x, ys, hs in (("L", x_l, ys_l, hs_l), ("R", xb, ys_r, hs_r)):
            for i, (y, h) in enumerate(zip(ys, hs)):
                shown = max(h, min_h)
                # (the parts are always the context grey: the colour belongs to the entities)
                face = colour(i)[0] if side == "L" else ROLE["context"]
                ax.add_patch(Rectangle((x, y - (shown - h) / 2), node_w, shown, facecolor=face, edgecolor="none",
                                       linewidth=0, zorder=5, gid=f"{_FLOW_NODE_GID}:{side}:{i}"))
        # labels, centred on their nodes
        for i, (text, _w, _h) in enumerate(lab_l):
            t = ax.text(x_l - pad, ys_l[i] + hs_l[i] / 2, text, ha="right", va="center", fontsize=label_size,
                        color=INK, linespacing=_FLOW_LINESPACING, zorder=6, gid=f"flow-label:L:{i}")
            if emphasis is not None and names_l[i] == emphasis:
                t.set_color("#0b0b0b")
                if _has_bold():
                    t.set_fontweight("bold")
                else:
                    t.set_path_effects([withStroke(linewidth=0.3, foreground="#0b0b0b")])
        for j, (text, _w, _h) in enumerate(lab_r):
            ax.text(x_r + pad, ys_r[j] + hs_r[j] / 2, text, ha="left", va="center", fontsize=label_size,
                    color=INK, linespacing=_FLOW_LINESPACING, zorder=6, gid=f"flow-label:R:{j}")
        if head:
            ax.text(xm, -0.06 * dpi, head, ha="center", va="bottom", fontsize=L["tick"], color=INK,
                    clip_on=False, zorder=6, gid="flow-head")

        # bands: stacked in a node in the order of the other column (they do
        # not cross inside a node); a zero cell draws nothing
        at_l = list(ys_l)
        at_r = list(ys_r)
        bands = []
        for i in range(n):
            for j in range(m):
                t = cell[i][j] * k
                if cell[i][j] > 0:
                    bands.append((i, j, at_l[i], at_r[j], t))
                at_l[i] += t
        for j in range(m):
            at = ys_r[j]
            for i in range(n):
                for b, band in enumerate(bands):
                    if band[0] == i and band[1] == j:
                        bands[b] = (i, j, band[2], at, band[4])
                at += cell[i][j] * k
        min_t = _FLOW_MIN_PX * one_px
        thin = 0
        size = L["value"]
        text_h = measure("0", size)[1]
        for rank, (i, j, y0, y1, t) in enumerate(sorted(bands, key=lambda b: -b[4])):
            shown = max(t, min_t)
            thin += shown > t
            a0, a1 = y0 + (t - shown) / 2, y1 + (t - shown) / 2      # widened around its true middle
            verts = [(xa, a0), (xm, a0), (xm, a1), (xb, a1), (xb, a1 + shown), (xm, a1 + shown),
                     (xm, a0 + shown), (xa, a0 + shown), (xa, a0)]
            codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CURVE4,
                     MPath.CURVE4, MPath.CURVE4, MPath.CLOSEPOLY]
            hue, alpha = colour(i)
            if shown < 3 * one_px:
                alpha = min(1.0, alpha + 0.3)        # a hair-thin band needs more ink to be seen
            strong = emphasis is not None and names_l[i] == emphasis
            kw = dict(facecolor=to_rgba(hue, alpha), edgecolor="none", linewidth=0,
                      zorder=(3 if strong else 2) + 0.9 * rank / max(1, len(bands)),
                      gid=f"{_FLOW_BAND_GID}:{i}:{j}")
            if not published[i][j]:
                # 換算・二次: hatched in the band's own colour
                kw.update(hatch="////", edgecolor=to_rgba(hue, min(1.0, alpha + 0.35)))
            ax.add_patch(PathPatch(MPath(verts, codes), **kw))
            # the cell's value at the entity's end of the band, where the
            # bands of a node still lie side by side — only when it fits inside
            text = number(cell[i][j])
            tw = measure(text, size)[0]
            x0 = xa + 0.04 * dpi
            if x0 + tw > xa + 0.45 * (xb - xa):
                continue
            mid0, mid1 = y0 + t / 2, y1 + t / 2
            c0 = mid0 + (mid1 - mid0) * _flow_ease((x0 - xa) / (xb - xa))
            c1 = mid0 + (mid1 - mid0) * _flow_ease((x0 + tw - xa) / (xb - xa))
            if t - abs(c1 - c0) >= text_h * 0.92:
                band_labels.append(ax.text(x0, (c0 + c1) / 2, text, ha="left", va="center", fontsize=size,
                                           color="#0b0b0b", zorder=7, gid=f"flow-value:{i}:{j}",
                                           path_effects=[withStroke(linewidth=1.4, foreground="white",
                                                                    alpha=0.75)]))
        facts.update(bands=len(bands), left_nodes=n, right_nodes=m, thin_bands=int(thin),
                     px_per_unit=k / one_px, label_font=label_size)
        return plot_in

    def place(_renderer):
        # two values never print over each other (the larger band keeps its number)
        _drop_overlapping(fig, band_labels)
        facts["band_labels"] = sum(1 for t in band_labels if t.figure is not None)
        # label_overlaps for this form: every pair of node labels (and the
        # heading) whose boxes meet at all, and any other pair of texts that
        # overlap as the shared fact counts them
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        texts = [t for t in ax.texts if t.get_visible() and t.get_text()]
        boxes = [t.get_window_extent(renderer=r) for t in texts]
        outer = [not str(t.get_gid() or "").startswith("flow-value") for t in texts]
        facts["label_overlaps"] = sum(
            1 for a in range(len(boxes)) for b in range(a + 1, len(boxes))
            if _overlaps(boxes[a], boxes[b], pad=0.0 if outer[a] and outer[b] else -1.0))
    return [ax], [], place, (0.0, total), plot_h, dict(
        ticks_in=0.1, left=left, right=right, top_extra=top_extra, fit_right=False, auto_notes=False,
        extra_facts=facts)


# ---------------------------------------------------------------------------
# stage-4b forms (enhanced only): area (one entity's published breakdown over
# time, stacked) and spread (what different sources give for the same number,
# one dot per source). Nothing is computed here: the order of the parts, the
# per-period totals, the axis ranges, the chosen source, the decimals and
# the notes arrive in the panel (the totals are only checked against the
# parts before drawing).
_AREA_PARTS = (2, 6)
_AREA_PERIODS = (3, 24)
# (matplotlib gids: 'area-band:<part>', 'area-line:<part>' — the band's upper
# boundary with its markers —, 'area-hatch:<part>:<period>', 'area-label:<part>',
# 'area-total:<period>', 'area-head', 'area-leader')
_AREA_BAND_GID = "area-band"
_AREA_LINE_GID = "area-line"
_AREA_HATCH_GID = "area-hatch"
_AREA_LABEL_GID = "area-label"
_AREA_TOTAL_GID = "area-total"
_AREA_LEADER_GID = "area-leader"
_AREA_ALPHA = 0.45                                   # the bands' fill (the boundary line is opaque)
_AREA_LINE = 1.2                                     # boundary line width (pt)
# the column of 'name  value' labels right of the last period takes at most
# this share of the image width
_AREA_SIDE = 0.3
_AREA_LINESPACING = 1.1


def _draw_area(fig, panel, L, forecast):
    from matplotlib.colors import to_rgba
    from matplotlib.patheffects import withStroke
    from matplotlib.patches import Polygon
    ax = fig.add_subplot(111)
    series = panel["series"]
    m = len(series)
    x = [float(v) for v in panel["x"]]
    n = len(x)
    decimals = int(panel["decimals"])
    unit = str(panel.get("unit") or "")
    y_max = float(panel["y_max"])
    totals = [float(v) for v in panel["totals"]]
    vals = [[float(v) for v in s["values"]] for s in series]
    # edges[i] / edges[i + 1]: the lower / upper boundary of band i (the first series is the bottom band)
    edges: List[List[float]] = [[0.0] * n]
    for row in vals:
        edges.append([a + b for a, b in zip(edges[-1], row)])
    renderer = fig.canvas.get_renderer()
    dpi = fig.dpi
    ms = 3.4 if n <= 12 else 2.8                     # many periods: small markers

    def number(v: float) -> str:
        return _heat_text(v, decimals, True)

    def measure(text: str, size: float):
        # exactly as the labels are drawn (line spacing)
        t = fig.text(0, 0, text, fontsize=size, linespacing=_AREA_LINESPACING)
        b = t.get_window_extent(renderer=renderer)
        t.remove()
        return b.width, b.height

    def mid(a: float, b: float) -> float:
        return (a + b) / 2

    hatched = 0
    for i, s in enumerate(series):
        color = CAT[i % len(CAT)]
        low, up = edges[i], edges[i + 1]
        verts = [(x[j], low[j]) for j in range(n)] + [(x[j], up[j]) for j in reversed(range(n))]
        ax.add_patch(Polygon(verts, closed=True, facecolor=to_rgba(color, _AREA_ALPHA), edgecolor="none",
                             linewidth=0, zorder=2, gid=f"{_AREA_BAND_GID}:{i}"))
        for j in range(n):
            if _published(s["basis"][j]) and not forecast[i][j]:
                continue
            # 換算・二次: the stretch next to that period (half way to each
            # neighbour) is hatched in the band's own colour
            left = [(mid(x[j - 1], x[j]), mid(low[j - 1], low[j]), mid(up[j - 1], up[j]))] if j > 0 else []
            right = [(mid(x[j], x[j + 1]), mid(low[j], low[j + 1]), mid(up[j], up[j + 1]))] if j < n - 1 else []
            pts = left + [(x[j], low[j], up[j])] + right
            ax.add_patch(Polygon([(px, lo) for px, lo, _hi in pts] + [(px, hi) for px, _lo, hi in reversed(pts)],
                                 closed=True, facecolor="none", edgecolor=to_rgba(color, 0.9), linewidth=0,
                                 hatch="////", zorder=2.2, gid=f"{_AREA_HATCH_GID}:{i}:{j}"))
            hatched += 1
        # the boundary in the band's colour: straight segments between the
        # real points, a marker at every period
        ax.plot(x, up, color=color, linewidth=_AREA_LINE, marker="o", markersize=ms, zorder=3 + 0.01 * i,
                clip_on=False, solid_joinstyle="round", gid=f"{_AREA_LINE_GID}:{i}")
    pad = 0.02 * (x[-1] - x[0])
    ax.set_xlim(x[0] - pad, x[-1] + pad)
    ax.set_ylim(0.0, y_max)
    _period_ticks(ax, x, panel["labels"], L["tick"])
    _plain_value_ticks(ax, L)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)

    # 'name  value' right of the last period; a long name is wrapped (the
    # value then takes its own line)
    cap = _AREA_SIDE * fig.bbox.width
    ends: List[Any] = []
    need = 0.0
    for i, s in enumerate(series):
        name, value = str(s.get("name", "")), number(vals[i][-1])
        text = f"{name}  {value}"
        w, h = measure(text, L["value"])
        if w > cap:
            for chars in (16, 14, 12, 10, 8, 6):
                text = _wrap(name, max(chars, _word_floor(name))) + "\n" + value
                w, h = measure(text, L["value"])
                if w <= cap:
                    break
        need += h + 2.0
        ends.append(ax.annotate(text, (x[-1], mid(edges[i][-1], edges[i + 1][-1])), textcoords="offset points",
                                xytext=(8, 0), ha="left", va="center", multialignment="left",
                                fontsize=L["value"], color=_text_tone(CAT[i % len(CAT)]),
                                linespacing=_AREA_LINESPACING, annotation_clip=False, zorder=5,
                                gid=f"{_AREA_LABEL_GID}:{i}"))
    # the total of the parts drawn, above the stack at the first and the last period
    tops = [ax.annotate(number(totals[j]), (x[j], totals[j]), textcoords="offset points", xytext=(0, 5),
                        ha=ha, va="bottom", fontsize=L["value"], color="#0b0b0b", annotation_clip=False,
                        zorder=6, gid=f"{_AREA_TOTAL_GID}:{j}") for j, ha in ((0, "left"), (n - 1, "right"))]
    for t in tops:
        # bold; a font without a bold face gets a thin outline instead
        if _has_bold():
            t.set_fontweight("bold")
        else:
            t.set_path_effects([withStroke(linewidth=0.3, foreground="#0b0b0b")])
    # what the stack is and its unit, once, above the plot
    head = str(panel.get("part_of") or "")
    head = head + (f"（{unit}）" if unit else "")
    if head:
        raw = head
        for width in (60, 52, 44, 38, 32, 26, 20):
            head = _wrap(raw, width)
            if measure(head, L["tick"])[0] <= 0.95 * fig.bbox.width:
                break
        ax.annotate(head, (0.02, 1), xycoords=("figure fraction", "axes fraction"), textcoords="offset points",
                    xytext=(0, 6), ha="left", va="bottom", fontsize=L["tick"], color=INK,
                    linespacing=_AREA_LINESPACING, annotation_clip=False, gid="area-head")
    top_extra = 0.1 + (0.15 * (head.count("\n") + 1) if head else 0.0)
    facts: Dict[str, Any] = {"area_bands": m, "area_periods": n, "area_markers": m * n, "area_hatched": hatched,
                             "area_labels": m, "area_totals": len(tops), "area_label_leaders": 0,
                             "x_lim": (x[0], x[-1])}

    def plot_h(overhead: float) -> float:
        # the labels' column sets the least height (a whole number of pixels high)
        return math.ceil((overhead + max(2.6, (need + 6.0) / dpi)) * 100 - 1e-6) / 100 - overhead

    def place(renderer):
        px = dpi / 72.0
        box = ax.get_window_extent(renderer=renderer)
        boxes = [t.get_window_extent(renderer=renderer) for t in ends]
        # each label is centred on its band's middle at the last period; close
        # ones are spread apart (none is dropped), a higher band stays on top
        want = [ax.transData.transform((x[-1], t.xy[1]))[1] + 1e-3 * i for i, t in enumerate(ends)]
        ys = _spread(want, [b.height for b in boxes], box.y0 + 1, box.y1 - 1, gap=2.0)
        slack = 0.3 * min(b.height for b in boxes)
        moved = [abs(y - y0) > slack for y0, y in zip(want, ys)]
        # the plot gives the labels' column its room
        side = max(b.width for b in boxes) + (18 if any(moved) else 8) * px + 5
        fig.subplots_adjust(right=max(fig.subplotpars.left + 0.3, 1 - side / fig.bbox.width))
        fig.canvas.draw()
        leaders = 0
        out = 18 if any(moved) else 8                # (one column: every label starts at the same x)
        for t, y0, y, far in zip(ends, want, ys, moved):
            dy = (y - y0) / px
            t.xyann = (out, dy)
            if not far:
                continue
            # a label moved off its band is tied to it by a thin line
            leaders += 1
            ax.annotate("", t.xy, xytext=(16, dy), textcoords="offset points", annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color="#898781", linewidth=0.6, shrinkA=0, shrinkB=3),
                        gid=_AREA_LEADER_GID)
        facts["area_label_leaders"] = leaders
        # a total sits above the stack's top line over its whole width
        box = ax.get_window_extent(renderer=renderer)
        line = ax.transData.transform(list(zip(x, edges[-1])))

        def top_at(at: float) -> float:
            for (xa, ya), (xb, yb) in zip(line, line[1:]):
                if xa <= at <= xb:
                    return ya + (yb - ya) * (at - xa) / ((xb - xa) or 1.0)
            return line[0][1] if at < line[0][0] else line[-1][1]
        for t, j, side in ((tops[0], 0, 1), (tops[1], n - 1, -1)):
            b = t.get_window_extent(renderer=renderer)
            x0 = line[j][0] - side * 3 * px
            x1 = x0 + side * b.width
            lo, hi = min(x0, x1), max(x0, x1)
            base = max([top_at(lo), top_at(hi)] + [py for qx, py in line if lo <= qx <= hi])
            bottom = min(base + (ms / 2 + 2.5) * px, max(line[j][1] + 2, box.y1 - b.height))
            t.xyann = (-side * 3, (bottom - line[j][1]) / px)
    return [ax], [], place, (0.0, y_max), plot_h, dict(
        ticks_in=0.4, top_extra=top_extra, fit_right=False, period_axis=ax, auto_notes=False,
        extra_facts=facts, notes_first=True)


_SPREAD_ROWS = (1, 8)
_SPREAD_SOURCES = (2, 6)
# (matplotlib gids: 'spread-dot:<row>:<source>', 'spread-ring:<row>',
# 'spread-range:<row>', 'spread-value:<row>:<source>', 'spread-unit')
_SPREAD_DOT_GID = "spread-dot"
_SPREAD_RING_GID = "spread-ring"
_SPREAD_RANGE_GID = "spread-range"
_SPREAD_VALUE_GID = "spread-value"
_SPREAD_MS = 5.5                                     # dot diameter (pt); hollow: one more, with an outline
_SPREAD_EDGE = 1.4                                   # a hollow dot's outline (pt)
_SPREAD_SOLID_EDGE = 1.0                             # a filled dot's outline, in its own colour (pt)
_SPREAD_RING_MS = 11.5                               # the ring around the chosen dot: diameter and line (pt)
_SPREAD_RING_EDGE = 1.0
_SPREAD_ROW_IN = 0.5                                 # a row's height (inches) when no dot is moved
_SPREAD_GAP = 1.5                                    # px kept between two dots of a row
_SPREAD_LEADER_GID = "spread-leader"                 # ('spread-leader:<row>:<source>': the gid of its number)
_SPREAD_OWN_GAP = 2.0                                # px a number is nearer to its own dot than to any other
_SPREAD_LEADER_MIN = 8.0                             # px a thin line from a number to its dot is at least long


def _spread_lanes(xs: List[float], radii: List[float], first: Optional[int]) -> List[float]:
    """One row of a spread chart: how far each dot is moved up (+) or down
    (-) from the row's middle, in px, so that no two dots overlap. The x
    position is the value and never moves. The chosen dot (``first``) stays
    on the middle; the others take the nearest free height, above before
    below, in the order of the sources — the lowest and the highest dot
    last, so that they end up on the outside of a pile, where their numbers
    have room."""
    rest = [i for i in range(len(xs)) if i != first]
    ends = [i for i in rest if xs[i] in (min(xs), max(xs))]
    order = ([first] if first is not None else []) + [i for i in rest if i not in ends] + ends
    out = [0.0] * len(xs)
    done: List[int] = []
    for i in order:
        for step in range(0, 400):
            for off in ((0.0,) if step == 0 else (float(step), -float(step))):
                if all(math.hypot(xs[i] - xs[j], off - out[j]) >= radii[i] + radii[j] + _SPREAD_GAP for j in done):
                    out[i] = off
                    break
            else:
                continue
            break
        done.append(i)
    return out


def _dot_gap(box, dot) -> float:
    """px between a box (x0, y0, x1, y1) and the edge of a dot (x, y, radius)."""
    return _box_dist((dot[0], dot[1]), box) - dot[2]


def _spread_misattached(rows) -> int:
    """How many printed numbers of a spread chart read as ANOTHER dot's
    value. ``rows``: per row (dots, labels); a dot is (x, y, radius) in px, a
    label (box, own, tied) — its box (x0, y0, x1, y1), the indices of the
    dots whose value it prints, and whether a thin line ties it to its dot.
    A number is attached when it is tied, or when one of its own dots is
    nearer to its box than every other dot of the row (a tie counts as not
    attached)."""
    count = 0
    for dots, labels in rows:
        for box, own, tied in labels:
            if tied:
                continue
            rest = [_dot_gap(box, d) for i, d in enumerate(dots) if i not in own]
            if rest and min(rest) <= min(_dot_gap(box, dots[i]) for i in own):
                count += 1
    return count


def _seg_dist(p, a, b) -> float:
    """Distance from a point to the segment a-b."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    span = dx * dx + dy * dy
    t = 0.0 if span <= 0 else min(1.0, max(0.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / span))
    return math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def _seg_points(a, b, step: float = 2.0) -> List[Any]:
    """Points along the segment a-b, both ends included."""
    count = max(1, int(math.ceil(math.hypot(b[0] - a[0], b[1] - a[1]) / step)))
    return [(a[0] + (b[0] - a[0]) * i / count, a[1] + (b[1] - a[1]) * i / count) for i in range(count + 1)]


def _draw_spread(fig, panel, L, forecast):
    import matplotlib.ticker as mticker
    from matplotlib.patheffects import withStroke
    from matplotlib.lines import Line2D
    ax = fig.add_subplot(111)
    series = panel["series"]
    rows = [str(l) for l in panel["labels"]]
    n, m = len(rows), len(series)
    lo, hi = float(panel["x_range"][0]), float(panel["x_range"][1])
    decimals = int(panel["decimals"])
    unit = str(panel.get("unit") or "")
    chosen = list(panel["chosen"])
    renderer = fig.canvas.get_renderer()
    px = fig.dpi / 72.0

    def measure(text: str, size: float):
        t = fig.text(0, 0, text, fontsize=size)
        b = t.get_window_extent(renderer=renderer)
        t.remove()
        return b.width, b.height

    # row names at the left: wrapped until they take at most 30 % of the width
    cap = 0.3 * fig.bbox.width
    for width in (16, 14, 12, 10, 8):
        wrapped = [_wrap(name, max(width, _word_floor(name))) for name in rows]
        if max(measure(w or " ", L["cat"])[0] for w in wrapped) <= cap:
            break
    name_w = max(measure(w or " ", L["cat"])[0] for w in wrapped)
    name_h_of = [measure(w or " ", L["cat"])[1] for w in wrapped]
    left = max(0.06, (name_w + 12.0) / fig.bbox.width)
    right = 0.97

    # (row, source, value, hollow) of every dot
    cells = [(j, k, float(s["values"][j]), not _published(s["basis"][j]) or bool(forecast[k][j]))
             for j in range(n) for k, s in enumerate(series) if _is_num(s["values"][j])]

    def radius(k: int, j: int, hollow: bool) -> float:
        """px around a dot's centre that it covers (the ring, for the chosen one)."""
        if chosen[j] == k:
            return (_SPREAD_RING_MS + _SPREAD_RING_EDGE) / 2 * px
        return ((_SPREAD_MS + 1 + _SPREAD_EDGE) if hollow else (_SPREAD_MS + _SPREAD_SOLID_EDGE)) / 2 * px

    def lanes(width: float) -> Dict[int, List[float]]:
        """Per row: the px each dot is moved up, for a plot ``width`` px wide."""
        out = {}
        for j in range(n):
            mine = [d for d in cells if d[0] == j]
            first = next((i for i, d in enumerate(mine) if chosen[j] == d[1]), None)
            out[j] = _spread_lanes([(d[2] - lo) / (hi - lo) * width for d in mine],
                                   [radius(d[1], j, d[3]) for d in mine], first)
        return out

    # a row is as tall as its dots moved apart need (and its name, and a
    # number above and below the dots); y is in px of the figure, top = 0
    text_h = max(measure(_heat_text(d[2], decimals, True), L["value"])[1] for d in cells)
    moved = lanes((right - left) * fig.bbox.width)
    heights = []
    for j in range(n):
        reach = max(abs(off) + radius(d[1], j, d[3]) for off, d in zip(moved[j], [d for d in cells if d[0] == j]))
        heights.append(max(_SPREAD_ROW_IN * fig.dpi, 2 * (reach + text_h + 5.0), name_h_of[j] + 8.0))
    if sum(heights) < 0.8 * fig.dpi:
        heights = [h * 0.8 * fig.dpi / sum(heights) for h in heights]
    total = sum(heights)
    centres = [sum(heights[:j]) + heights[j] / 2 for j in range(n)]

    # the dots: (row, source, value, hollow, artist); x is the value, the
    # height within the row is set once the plot has its final width
    dots: List[Any] = []
    rings: Dict[int, Any] = {}
    spans: Dict[int, Any] = {}
    for j in range(n):
        have = [(k, float(s["values"][j])) for k, s in enumerate(series) if _is_num(s["values"][j])]
        if len(have) > 1:
            # from the row's lowest to its highest dot: only that (no mean, no median)
            spans[j] = ax.plot([min(v for _k, v in have), max(v for _k, v in have)], [centres[j]] * 2,
                               color=ROLE["context"],
                               linewidth=1.0, solid_capstyle="butt", zorder=2, gid=f"{_SPREAD_RANGE_GID}:{j}")[0]
        for k, v in have:
            color = CAT[k % len(CAT)]
            hollow = not _published(series[k]["basis"][j]) or bool(forecast[k][j])
            z = 4 if chosen[j] == k else 3 + 0.01 * k
            if hollow:
                dot = ax.plot([v], [centres[j]], linestyle="none", marker="o", markersize=_SPREAD_MS + 1,
                              markerfacecolor="white", markeredgecolor=color, markeredgewidth=_SPREAD_EDGE,
                              zorder=z, clip_on=False, gid=f"{_SPREAD_DOT_GID}:{j}:{k}")[0]
            else:
                dot = ax.plot([v], [centres[j]], linestyle="none", marker="o", markersize=_SPREAD_MS, color=color,
                              markeredgewidth=_SPREAD_SOLID_EDGE, zorder=z, clip_on=False,
                              gid=f"{_SPREAD_DOT_GID}:{j}:{k}")[0]
            if chosen[j] == k:
                # the value the report uses elsewhere: a ring around its dot
                rings[j] = ax.plot([v], [centres[j]], linestyle="none", marker="o", markersize=_SPREAD_RING_MS,
                                   markerfacecolor="none", markeredgecolor=color,
                                   markeredgewidth=_SPREAD_RING_EDGE, zorder=z, clip_on=False,
                                   gid=f"{_SPREAD_RING_GID}:{j}")[0]
            dots.append((j, k, v, hollow, dot))
    ax.set_xlim(lo, hi)
    ax.set_ylim(total, 0.0)                          # panel order = top to bottom
    ax.set_yticks(centres)
    ax.set_yticklabels(wrapped, fontsize=L["cat"])
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=6))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(_step_formatter(ax.xaxis)))
    ax.tick_params(axis="x", labelsize=L["tick"])
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    # the rows, lightly ruled apart
    ax.hlines([centres[j] + heights[j] / 2 for j in range(n - 1)], lo, hi, color=GRID, linewidth=0.6, zorder=1)
    if lo < 0 < hi:
        ax.axvline(0, color="#b9b8b1", linewidth=0.8, zorder=1.5)
    x_title = ax.annotate(unit, (1, 0), xycoords="axes fraction", textcoords="offset points", xytext=(0, -20),
                          ha="right", va="top", fontsize=L["tick"], color=INK, annotation_clip=False,
                          gid="spread-unit")

    facts: Dict[str, Any] = {"spread_rows": n, "spread_sources": m, "spread_dots": len(dots),
                             "spread_hollow": sum(1 for d in dots if d[3]), "spread_rings": len(rings),
                             "spread_ranges": len(spans), "spread_nudged": 0, "spread_value_labels": 0,
                             "spread_labels_forced": 0, "spread_value_leaders": 0,
                             "value_labels_misattached": 0, "x_lim": (lo, hi)}

    def plot_h(overhead: float) -> float:
        # (the image height is a whole number of pixels)
        return math.ceil((overhead + total / fig.dpi) * 100 - 1e-6) / 100 - overhead

    def place(renderer):
        _thin_value_ticks(fig, ax, True)
        _fit_axis_edges(fig, ax)
        _thin_value_ticks(fig, ax, True)
        # (neighbouring tick labels keep the clear space the period labels keep)
        need = _TICK_GAP_FIT * L["tick"] * px
        for _ in range(6):
            shown = [t.get_window_extent(renderer=renderer) for t in _shown_ticks(ax.xaxis, ax.get_xlim())]
            if len(shown) <= 2 or not any(_overlaps(a, b, pad=need) for a, b in zip(shown, shown[1:])):
                break
            ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=max(2, len(shown) - 2)))
            fig.canvas.draw()
        box = ax.get_window_extent(renderer=renderer)
        # the unit sits under the tick labels, whatever their height
        ticks = [t.get_window_extent(renderer=renderer).y0 for t in _shown_ticks(ax.xaxis, ax.get_xlim())]
        x_title.xyann = (0, -((box.y0 - min(ticks or [box.y0])) / px + 4))
        scale = box.height / total                   # px per unit of the row axis
        moved = lanes(box.width)
        placed: List[Any] = []                       # boxes of the numbers printed so far
        ties: List[Any] = []                         # the thin lines drawn so far: (from, to) in px
        shown: List[Any] = []                        # per row: (its dots, [(the number, own dots, tied)])
        printed = forced = 0
        for j in range(n):
            mine = [d for d in dots if d[0] == j]
            offs = moved[j]
            # (y runs downwards in the data: up is a smaller y)
            for (_j, k, v, _hollow, dot), off in zip(mine, offs):
                dot.set_ydata([centres[j] - off / scale])
                if chosen[j] == k:
                    rings[j].set_ydata([centres[j] - off / scale])
            centre = ax.transData.transform((lo, centres[j]))[1]
            row_px = heights[j] * scale
            at = [(box.x0 + (d[2] - lo) / (hi - lo) * box.width, centre + off, radius(d[1], j, d[3]))
                  for d, off in zip(mine, offs)]
            marks = [(cx - r, cy - r, cx + r, cy + r) for cx, cy, r in at]
            band = (centre - row_px / 2 + 1, centre + row_px / 2 - 1)
            values = sorted({d[2] for d in mine})
            shown.append((at, []))
            # the lowest and the highest value; every value of a row of at most three dots
            wanted = values if len(mine) <= 3 else [values[0], values[-1]]
            order = [values[0], values[-1]] + [v for v in wanted if v not in (values[0], values[-1])]
            seen = set()
            for v in order:
                if v in seen:
                    continue
                seen.add(v)
                own = [i for i, d in enumerate(mine) if d[2] == v]
                # dots with the same value share one number
                tx0, ty0 = min(marks[i][0] for i in own), min(marks[i][1] for i in own)
                tx1, ty1 = max(marks[i][2] for i in own), max(marks[i][3] for i in own)
                text = _heat_text(v, decimals, True)
                w, h = measure(text, L["value"])
                cx, cy = (tx0 + tx1) / 2, (ty0 + ty1) / 2
                mid_x = min(max(cx - w / 2, box.x0 + 1), box.x1 - 1 - w)
                # beside the dot, above or below it (centred, or ending / starting at the dot)
                end_x, start_x = max(tx1 - w, box.x0 + 1), min(tx0, box.x1 - 1 - w)
                spots = {"left": (tx0 - 3 - w, cy - h / 2), "right": (tx1 + 3, cy - h / 2),
                         "above": (mid_x, ty1 + 2), "below": (mid_x, ty0 - 2 - h),
                         "above_l": (end_x, ty1 + 2), "below_l": (end_x, ty0 - 2 - h),
                         "above_r": (start_x, ty1 + 2), "below_r": (start_x, ty0 - 2 - h)}
                # … or over / under the whole pile of dots it belongs to
                for name, sx in (("", mid_x), ("_l", end_x), ("_r", start_x)):
                    pile = [q for q in marks if q[0] < sx + w + 1 and sx - 1 < q[2]] or [(tx0, ty0, tx1, ty1)]
                    spots["over" + name] = (sx, max(q[3] for q in pile) + 2)
                    spots["under" + name] = (sx, min(q[1] for q in pile) - 2 - h)
                up = cy >= centre                    # (the nearer side of the pile first)
                piles = [("over" if up else "under") + e for e in ("", "_l", "_r")] \
                    + [("under" if up else "over") + e for e in ("", "_l", "_r")]
                end = len(values) == 1 or v in (values[0], values[-1])
                side = -1 if v == values[0] and len(values) > 1 else 1
                if not end:
                    names = ["above", "below"]
                elif side > 0:
                    names = ["right", "above", "below", "above_r", "below_r", "left", "above_l", "below_l"]
                else:
                    names = ["left", "above", "below", "above_l", "below_l", "right", "above_r", "below_r"]
                rest = [i for i in range(len(mine)) if i not in own]
                others = [q for i, q in enumerate(marks) if i not in own] + placed
                if j in spans and len(values) > 1:
                    # (the line between the lowest and the highest dot)
                    ends = [at[i][0] for i, d in enumerate(mine) if d[2] in (values[0], values[-1])]
                    others.append((min(ends), centre - 1, max(ends), centre + 1))

                def clear(b, gap: float = 1.0) -> bool:
                    return (box.x0 + 1 <= b[0] and b[2] <= box.x1 - 1 and band[0] <= b[1] and b[3] <= band[1]
                            and not any(_box_hit(b, q, gap) for q in others)
                            and not any(_box_dist(p, b) < 1.0 for a, e in ties for p in _seg_points(a, e)))

                def own_gap(b) -> float:
                    return min(_dot_gap(b, at[i]) for i in own)

                def attached(b) -> bool:
                    """Its own dot is the nearest one, by a clear margin."""
                    near = own_gap(b) + _SPREAD_OWN_GAP
                    return all(_dot_gap(b, at[i]) >= near for i in rest)

                def around(i: int, ux: float, uy: float, gap: float):
                    """The box whose nearest point is ``gap`` px off dot i's edge, in the direction (ux, uy)."""
                    x, y = at[i][0] + ux * (at[i][2] + gap), at[i][1] + uy * (at[i][2] + gap)
                    sx = x if ux > 0.3 else x - w if ux < -0.3 else x - w / 2
                    sy = y if uy > 0.3 else y - h if uy < -0.3 else y - h / 2
                    return (sx, sy, sx + w, sy + h)
                # beside its own dot(s): the usual places first, then all around each of the dots
                tries = [(spots[name][0], spots[name][1], spots[name][0] + w, spots[name][1] + h) for name in names]
                if end:
                    d = 0.7071
                    turn = [(side, 0.0), (0.0, 1.0), (0.0, -1.0), (side * d, d), (side * d, -d),
                            (-side, 0.0), (-side * d, d), (-side * d, -d)]
                    tries += [around(i, ux, uy, 3.0) for ux, uy in turn for i in own]
                spot = next((b for b in tries if clear(b) and attached(b)), None)
                tie = None
                if spot is None and not end:
                    continue                         # a middle value is printed only beside its own dot

                def leader(b):
                    """The thin line from the number at ``b`` to the nearest of its dots: (from, to, dot)."""
                    i = min(own, key=lambda i: _dot_gap(b, at[i]))
                    x, y, r = at[i]
                    to = (min(max(x, b[0]), b[2]), min(max(y, b[1]), b[3]))
                    far = math.hypot(to[0] - x, to[1] - y) or 1.0
                    return (x + (to[0] - x) * (r + 1) / far, y + (to[1] - y) * (r + 1) / far), to, i

                def free(a, e) -> bool:
                    """The line a-e crosses no other dot, no number and no other line."""
                    pts = _seg_points(a, e)
                    return (all(_seg_dist(at[i][:2], a, e) >= at[i][2] + 1.0 for i in rest)
                            and not any(q[0] - 1 < p[0] < q[2] + 1 and q[1] - 1 < p[1] < q[3] + 1
                                        for q in placed for p in pts)
                            and not any(_seg_dist(p, a2, e2) < 2.0 for a2, e2 in ties for p in pts))
                if spot is None:
                    # no free place beside its dot: further out (over or under the pile, or in
                    # the margin beside it), tied to its dot by a thin line — the shortest one
                    best = None
                    for name in piles:
                        tries.append((spots[name][0], spots[name][1], spots[name][0] + w, spots[name][1] + h))
                    for step in range(40):
                        for turn_i in range(16):
                            ux, uy = math.cos(turn_i * math.pi / 8), math.sin(turn_i * math.pi / 8)
                            for i in own:
                                b = around(i, ux, uy, _SPREAD_LEADER_MIN + 4.0 * step)
                                sx = min(max(b[0], box.x0 + 1), box.x1 - 1 - w)
                                sy = min(max(b[1], band[0]), band[1] - h)
                                tries.append((sx, sy, sx + w, sy + h))
                    rank = None
                    for b in tries:
                        if not clear(b) or own_gap(b) < _SPREAD_LEADER_MIN \
                                or any(_dot_gap(b, at[i]) < 3.0 for i in rest):
                            continue
                        # (its own dot still the nearest one first, then well off the other
                        # dots, then the shortest line)
                        key = (not attached(b), any(_dot_gap(b, at[i]) < _SPREAD_LEADER_MIN for i in rest),
                               round(own_gap(b), 6))
                        if rank is not None and key >= rank:
                            continue
                        a, e, _i = leader(b)
                        if free(a, e):
                            best, rank = b, key
                    spot = best
                    if spot is None:
                        # no free place at all: the one inside the plot that covers the least
                        def covered(b) -> float:
                            return sum(max(0.0, min(b[2], q[2]) - max(b[0], q[0]))
                                       * max(0.0, min(b[3], q[3]) - max(b[1], q[1])) for q in others)
                        for name in names + piles:
                            sx, sy = spots[name]
                            sx = min(max(sx, box.x0 + 1), box.x1 - 1 - w)
                            sy = min(max(sy, band[0]), band[1] - h)
                            b = (sx, sy, sx + w, sy + h)
                            if best is None or covered(b) < covered(best) - 1e-9:
                                best = b
                        spot = best
                        forced += 1
                    if own_gap(spot) > 0:
                        tie = leader(spot)
                placed.append(spot)
                printed += 1
                k = mine[own[0]][1]
                dx, dy = (spot[0] + spot[2]) / 2 - at[own[0]][0], (spot[1] + spot[3]) / 2 - at[own[0]][1]
                t = ax.annotate(text, (v, centres[j] - offs[own[0]] / scale), textcoords="offset points",
                                xytext=(dx / px, dy / px), ha="center", va="center", fontsize=L["value"], color=INK,
                                annotation_clip=False, zorder=5, gid=f"{_SPREAD_VALUE_GID}:{j}:{k}",
                                path_effects=[withStroke(linewidth=1.6, foreground="white", alpha=0.8)])
                shown[-1][1].append((t, own, tie is not None))
                if tie is not None:
                    a, e, i = tie
                    ties.append((a, e))
                    ax.annotate("", (v, centres[j] - offs[i] / scale), textcoords="offset points",
                                xytext=((e[0] - at[i][0]) / px, (e[1] - at[i][1]) / px), annotation_clip=False,
                                arrowprops=dict(arrowstyle="-", color="#898781", linewidth=0.6, shrinkA=0,
                                                shrinkB=(at[i][2] + 1) / px),
                                zorder=4.5, gid=f"{_SPREAD_LEADER_GID}:{j}:{k}")
        # (measured on the numbers as they are drawn, not on the boxes planned above)
        drawn = [(at, [(tuple(t.get_window_extent(renderer=renderer).extents), own, tied) for t, own, tied in row])
                 for at, row in shown]
        facts.update(spread_nudged=sum(1 for j in range(n) for off in moved[j] if off),
                     spread_value_labels=printed, spread_labels_forced=forced, spread_value_leaders=len(ties),
                     value_labels_misattached=_spread_misattached(drawn))
    # the sources: colour and name (the dots' fill and outline are explained by the notes that follow)
    handles = [Line2D([0], [0], linestyle="none", marker="o", markersize=_SPREAD_MS + 1, color=CAT[k % len(CAT)],
                      label=str(s.get("name", ""))) for k, s in enumerate(series)]
    return [ax], handles, place, (lo, hi), plot_h, dict(
        ticks_in=0.62, left=left, right=right, top_extra=0.05, fit_right=False, extra_facts=facts,
        notes_first=True)


def _fit_legend(fig, handles: List[Any], L: Dict[str, Any], ncol: int, **kw):
    """A legend at the bottom centre that fits the image width: fewer
    columns, then wrapped names. Returns (legend, rows)."""
    renderer = fig.canvas.get_renderer()
    ncol = min(ncol, len(handles))
    wrapped = False
    while True:
        legend = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0), ncol=ncol,
                            frameon=False, fontsize=L["legend"], **kw)
        width_px = legend.get_window_extent(renderer=renderer).width
        if width_px <= fig.bbox.width * 0.97 or (ncol == 1 and wrapped):
            break
        legend.remove()
        if ncol > 1:
            ncol -= 1
            continue
        longest = max(len(h.get_label()) for h in handles) or 1
        per_line = max(8, int(longest * fig.bbox.width * 0.85 / max(1.0, width_px)))
        for h in handles:
            h.set_label(_wrap(h.get_label(), per_line))
        wrapped = True
    rows = -(-len(handles) // ncol) + sum(h.get_label().count("\n") for h in handles) // max(1, ncol)
    return legend, rows


def _render_new_form(panel: Dict[str, Any], path: Path, form: str, L: Dict[str, Any], dpi: Optional[int],
                     style: str, qa: Optional[Dict[str, Any]], embed_text: bool) -> Path:
    """Draw a stage-1 … stage-4b panel (called inside the render lock and rc context)."""
    import matplotlib.pyplot as plt
    _check_new(panel, form)
    series = panel["series"]
    labels = list(panel["labels"])
    unit = str(panel.get("unit") or "")
    signed = _signed_pct(panel)
    fmt = lambda v: _fmt(v, unit, signed)  # noqa: E731
    forecast = [forecast_flags(s, labels) for s in series]
    fig = plt.figure(figsize=(L["width"], 4.0))
    n = len(series)
    try:
        if form == "donut":
            axes, handles, place, value_lim = _draw_donut(fig, panel, L, unit, forecast)
            plot_h, kw = (lambda overhead: 2.7), dict(ticks_in=0.05, left=0.02, right=0.98, line=False)
        elif form == "slope":
            axes, handles, place, value_lim = _draw_slope(fig, panel, L, unit, forecast, fmt)
            plot_h, kw = (lambda overhead: 2.3 + 0.12 * n), dict(ticks_in=0.4, fit_right=False)
        elif form == "line_period":
            axes, handles, place, value_lim = _draw_line_period(fig, panel, L, unit, forecast, fmt)
            plot_h, kw = (lambda overhead: 2.5), dict(period_axis=axes[-1])
        elif form == "scatter":
            axes, handles, place, value_lim, facts = _draw_scatter(fig, panel, L, forecast)
            # (3.1 in, rounded up so that the image is a whole number of pixels high)
            plot_h = lambda overhead: math.ceil((overhead + 3.1) * 100 - 1e-6) / 100 - overhead  # noqa: E731
            kw = dict(ticks_in=0.62, top_extra=0.24, fit_right=False, extra_facts=facts)
        elif form == "heatmap":
            axes, handles, place, value_lim, plot_h, kw = _draw_heatmap(fig, panel, L, forecast)
        elif form == "flow":
            axes, handles, place, value_lim, plot_h, kw = _draw_flow(fig, panel, L)
        elif form == "bubble":
            axes, handles, place, value_lim, facts = _draw_bubble(fig, panel, L, forecast)
            plot_h = lambda overhead: math.ceil((overhead + 3.3) * 100 - 1e-6) / 100 - overhead  # noqa: E731
            # (the size key's largest circle is taller than a legend row)
            kw = dict(ticks_in=0.62, top_extra=0.24, fit_right=False, extra_facts=facts,
                      handle_pad=max(0.0, _BUBBLE_R_MAX * L["width"] / 1100.0 - 0.07), notes_first=True)
        elif form == "rank":
            axes, handles, place, value_lim, facts = _draw_rank(fig, panel, L, unit, forecast)
            # (a row per rank, at most a page; a whole number of pixels high)
            plot_h = lambda overhead: math.ceil(  # noqa: E731
                (overhead + min(max(2.3, 0.4 * n + 0.3), 10.4 - overhead)) * 100 - 1e-6) / 100 - overhead
            kw = dict(ticks_in=0.4, left=0.07, top_extra=0.2, fit_right=False, period_axis=axes[-1],
                      extra_facts=facts, notes_first=True)
        elif form == "area":
            axes, handles, place, value_lim, plot_h, kw = _draw_area(fig, panel, L, forecast)
        elif form == "spread":
            axes, handles, place, value_lim, plot_h, kw = _draw_spread(fig, panel, L, forecast)
        else:
            axes, handles, place, value_lim = _draw_ridge(fig, panel, L, unit, forecast, fmt)
            # a band shrinks before the chart grows past a page (10.5 in)
            plot_h = lambda overhead: n * min(0.95, max(0.55, (10.5 - overhead) / n))  # noqa: E731
            kw = dict(right=0.9, top_extra=0.2, hspace=0.14, period_axis=axes[-1])
        return _finish_new(fig, axes, panel, path, L, dpi, qa, embed_text, handles, forecast, plot_h, place,
                           value_lim, **kw)
    except Exception:
        plt.close(fig)                               # no figure is left open
        raise


def _finish_new(fig, axes, panel, path, L, dpi, qa, embed_text, handles, forecast, plot_h, place, value_lim,
                ticks_in: float = 0.45, left: float = 0.12, right: float = 0.98, top_extra: float = 0.0,
                hspace: Optional[float] = None, line: bool = True, fit_right: bool = True,
                period_axis=None, auto_notes: bool = True, extra_facts: Optional[Dict[str, Any]] = None,
                handle_pad: float = 0.0, notes_first: bool = False) -> Path:
    """The shared tail of the stage-1 forms. Top-down in inches: title,
    plot (``plot_h(overhead)``), tick labels, legend with the encoding
    notes, the panel's own notes, caption, judgment. Then the labels are
    placed (``place``), the layout facts measured and the PNG written."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    series = panel["series"]
    line_in, text_x = 0.14, 0.02
    title = None
    top_in = 0.1 + top_extra
    if embed_text and str(panel.get("title") or ""):
        title = fig.text(text_x, 0, "", fontsize=L["title"], color="#0b0b0b", va="top")
        raw = str(panel["title"])
        text = _fit_text_width(fig, title, lambda w: _wrap(raw, w), max(8, len(raw)))
        top_in += 0.2 * (text.count("\n") + 1) + 0.1
    placed: List[Any] = []                           # (artist, y in inches), bottom-up
    y_in = 0.12
    judgment_text = str(panel.get("judgment", "") or "") if embed_text else ""
    caption_text = str(panel.get("caption", "") or "") if embed_text else ""
    if judgment_text:
        t = fig.text(text_x, 0, "", fontsize=L["judgment"], color="#0b0b0b", va="bottom")
        width = int((L["width"] * (1 - text_x) - 0.15) * 72 / L["judgment"]) - 2
        text = _fit_text_width(fig, t, lambda w: _wrap("見るべき点: " + judgment_text, w), width)
        placed.append((t, y_in))
        y_in += line_in * (text.count("\n") + 1) + line_in * 0.4
    if caption_text:
        t = fig.text(text_x, 0, "", fontsize=L["caption"], color="#898781", va="bottom")
        text = _fit_text_width(fig, t, lambda w: _wrap(caption_text, w), L["wrap"])
        placed.append((t, y_in))
        y_in += line_in * (text.count("\n") + 1) + line_in * 0.6
    # the panel's own notes (written by the spec), verbatim, under the legend
    notes = [Line2D([], [], linestyle="none", label=str(note)) for note in (panel.get("notes") or []) if note]
    if notes and not notes_first:
        legend, rows = _fit_legend(fig, notes, L, 1, handlelength=0, handletextpad=0)
        placed.append((legend, y_in))
        y_in += line_in * 1.3 * rows
    handles = list(handles)
    any_forecast = any(any(f) for f in forecast)
    any_estimated = any(v is not None and not _published(b) and not (j < len(f) and f[j])
                        for s, f in zip(series, forecast)
                        for j, (v, b) in enumerate(zip(s["values"], s["basis"])))
    if any_estimated and auto_notes:
        handles.append(Line2D([0], [0], linestyle="none", marker="o", markersize=7, markerfacecolor="white",
                              markeredgecolor=INK, markeredgewidth=1.4, label=HOLLOW_NOTE) if line
                       else Patch(facecolor="white", edgecolor=INK, hatch="////", label=STRIPE_NOTE))
    if any_forecast and auto_notes:
        handles.append(Line2D([0], [0], color=INK, linestyle=FORECAST_DASH, marker="o", markersize=7,
                              markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1.4,
                              label=FORECAST_NOTE) if line
                       else Patch(label=FORECAST_NOTE, **_forecast_bar(INK)))
    if handles:
        y_in += handle_pad                           # (room under and over tall legend marks; 0 but for bubble)
        legend, rows = _fit_legend(fig, handles, L, 3)
        placed.append((legend, y_in))
        y_in += line_in * 1.3 * rows + handle_pad
    if notes and notes_first:
        # bubble / rank / area / spread: the note that says what the chart shows comes first
        # (on top), the encoding key under it
        legend, rows = _fit_legend(fig, notes, L, 1, handlelength=0, handletextpad=0)
        placed.append((legend, y_in))
        y_in += line_in * 1.3 * rows
    bottom_in = y_in + ticks_in + line_in * 0.5
    plot_in = plot_h(top_in + bottom_in)
    fig_h = top_in + plot_in + bottom_in
    fig.set_size_inches(L["width"], fig_h)
    for artist, at in placed:
        if hasattr(artist, "set_bbox_to_anchor"):
            artist.set_bbox_to_anchor((0.5, at / fig_h), transform=fig.transFigure)
        else:
            artist.set_y(at / fig_h)
    if title is not None:
        title.set_y(1 - 0.1 / fig_h)
    fig.subplots_adjust(bottom=bottom_in / fig_h, top=1 - top_in / fig_h, left=left, right=right, hspace=hspace)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # value ticks and the unit label set the left margin
    items = [t for ax in axes for t in _shown_ticks(ax.yaxis, ax.get_ylim())]
    items += [ax.yaxis.label for ax in axes if ax.yaxis.label.get_text()]
    if items:
        x0 = min(t.get_window_extent(renderer=renderer).x0 for t in items)
        if x0 < 4:
            fig.subplots_adjust(left=min(0.5, fig.subplotpars.left + (4 - x0) / fig.bbox.width))
            fig.canvas.draw()
    if place is not None:
        place(renderer)
        fig.canvas.draw()
    if fit_right:
        # a value label right of the last point must not be cut at the edge
        over = max([t.get_window_extent(renderer=renderer).x1 for ax in axes for t in ax.texts
                    if t.get_visible() and t.get_text()] or [0.0]) - (fig.bbox.x1 - 4)
        if over > 0:
            fig.subplots_adjust(right=max(fig.subplotpars.left + 0.3, fig.subplotpars.right
                                          - over / fig.bbox.width))
            fig.canvas.draw()
    if period_axis is not None:
        # period labels: thinned once the plot has its final width
        _fit_period_ticks(fig, period_axis, [float(v) for v in panel["x"]], panel["labels"], L["tick"], renderer)
    if qa is not None:
        qa.update(_facts_new(fig, axes, title, value_lim, dpi or L["dpi"]))
        qa.update(extra_facts or {})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi or L["dpi"], facecolor="white")
    plt.close(fig)
    return path


def _facts_new(fig, axes, title, value_lim, dpi: int) -> Dict[str, Any]:
    """The keys of ``_layout_facts``, measured over every axes of a
    stage-1 figure."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = [t for ax in axes for t in ax.texts if t.get_visible() and t.get_text()]
    boxes = [t.get_window_extent(renderer=renderer) for t in labels]
    overlaps = sum(1 for i in range(len(boxes)) for j in range(i + 1, len(boxes))
                   if _overlaps(boxes[i], boxes[j], pad=-1.0))
    xt = [_shown_ticks(ax.xaxis, ax.get_xlim()) for ax in axes]
    yt = [_shown_ticks(ax.yaxis, ax.get_ylim()) for ax in axes]
    # neighbours closer than a quarter of the font size read as one string
    # ('2019-012019-10'): counted, not only boxes that cross
    tick_overlaps = sum(1 for ticks in xt for a, b in zip(ticks, ticks[1:])
                        if _overlaps(a.get_window_extent(renderer=renderer),
                                     b.get_window_extent(renderer=renderer),
                                     pad=_TICK_GAP_QA * a.get_fontsize() * fig.dpi / 72.0))
    ticks = [t for group in xt + yt for t in group]
    texts = list(fig.texts) + labels + ticks + [ax.yaxis.label for ax in axes if ax.yaxis.label.get_text()]
    for leg in fig.legends:
        texts.extend(leg.get_texts())
    fb = fig.bbox
    spill = []
    for t in texts:
        b = t.get_window_extent(renderer=renderer)
        if b.x0 < fb.x0 - 1 or b.x1 > fb.x1 + 1 or b.y0 < fb.y0 - 1 or b.y1 > fb.y1 + 1:
            spill.append(t.get_text())
    tb = title.get_window_extent(renderer=renderer) if title is not None else None
    tick_boxes = [t.get_window_extent(renderer=renderer) for t in ticks]
    w, h = fig.get_size_inches()
    top = max(ax.get_position().y1 for ax in axes)
    bottom = min(ax.get_position().y0 for ax in axes)
    return {"value_lim": tuple(value_lim) if value_lim is not None else tuple(axes[0].get_ylim()),
            "label_on_title": sum(1 for b in boxes if tb is not None and _overlaps(b, tb, pad=-1.0)),
            "label_on_ticks": sum(1 for b in boxes if any(_overlaps(b, k, pad=-1.0) for k in tick_boxes)),
            "label_overlaps": overlaps, "tick_overlaps": tick_overlaps, "spill": spill,
            "size_px": (round(w * dpi), round(h * dpi)),
            "plot_in": round((top - bottom) * h, 3)}


def _step_formatter(axis):
    """Tick text with thousands separators and the decimals the tick step
    needs (0.25 steps print 1.25, 1,000 steps print 12,000)."""
    def fmt(v, _pos=None):
        locs = list(axis.get_majorticklocs())
        steps = [abs(b - a) for a, b in zip(locs, locs[1:]) if b != a]
        step = min(steps) if steps else (abs(v) or 1.0)
        d = 0
        while d < 15 and abs(step * 10 ** d - round(step * 10 ** d)) > 1e-6 * abs(step * 10 ** d):
            d += 1
        if d >= 15:                                  # no exact decimal step: significant digits
            return f"{v:.3g}"
        text = f"{v:,.{d}f}"
        return "0" if not text.strip("-0.,") else text      # never '-0'
    return fmt


def _title_artist(ax):
    """The title text actually drawn (set with loc='left')."""
    for t in (getattr(ax, "_left_title", None), ax.title, getattr(ax, "_right_title", None)):
        if t is not None and t.get_text():
            return t
    return ax.title


def _shown_ticks(axis, lim) -> List[Any]:
    """Tick labels inside the axis limits (the others are never drawn)."""
    lo, hi = sorted(lim)
    span = (hi - lo) or 1.0
    return [t for loc, t in zip(axis.get_ticklocs(), axis.get_ticklabels())
            if t.get_visible() and t.get_text() and lo - 1e-6 * span <= loc <= hi + 1e-6 * span]


def _fit_text_width(fig, artist, wrap, width: int) -> str:
    """Set ``wrap(width)`` on a figure text, narrowing ``width`` while the
    measured line runs past the image edge. Returns the text."""
    renderer = fig.canvas.get_renderer()
    limit = fig.bbox.x1 - 6
    text = wrap(width)
    for _ in range(12):
        artist.set_text(text)
        box = artist.get_window_extent(renderer=renderer)
        if box.x1 <= limit or width <= 8:
            break
        width = max(8, int(width * (limit - box.x0) / max(1.0, box.width)) - 1)
        text = wrap(width)
    return text


def _fit_left_margin(fig, ax) -> None:
    """Category names, value ticks ('12,345,678') and the unit label set
    the left margin (a fixed margin cut them off at the image edge)."""
    renderer = fig.canvas.get_renderer()
    items = _shown_ticks(ax.yaxis, ax.get_ylim())
    if ax.yaxis.label.get_text():
        items.append(ax.yaxis.label)
    if not items:
        return
    x0 = min(t.get_window_extent(renderer=renderer).x0 for t in items)
    if x0 >= 4:
        return
    sp = fig.subplotpars
    fig.subplots_adjust(left=min(0.5, sp.left + (4 - x0) / fig.bbox.width))
    fig.canvas.draw()


def _fit_title(fig, ax) -> None:
    """A title wider than the image is wrapped (and the plot moves down)."""
    renderer = fig.canvas.get_renderer()
    title = _title_artist(ax)
    text = title.get_text()
    if not text:
        return
    box = title.get_window_extent(renderer=renderer)
    avail = fig.bbox.x1 - 6 - box.x0
    if box.x1 <= fig.bbox.x1 - 2 or avail <= 0:
        return
    per_line = max(8, int(len(text) * avail / max(1.0, box.width)))
    for _ in range(6):
        title.set_text(_wrap(text, per_line))
        fig.canvas.draw()
        box = title.get_window_extent(renderer=renderer)
        if box.x1 <= fig.bbox.x1 - 2 or per_line <= 8:
            break
        per_line -= 2
    if box.y1 > fig.bbox.y1 - 2:
        sp = fig.subplotpars
        fig.subplots_adjust(top=max(sp.bottom + 0.2, sp.top - (box.y1 - fig.bbox.y1 + 6) / fig.bbox.height))
        fig.canvas.draw()


def _fit_value_labels(fig, ax, labels: List[Any], horiz: bool, fixed_max: bool) -> None:
    """Value / point labels that would be CUT (past the image edge), print
    over the title, or print over the category names / tick labels: the
    axis is extended to hold them (or, for a horizontal chart whose maximum
    the panel fixes, the plot narrows). A label inside the image is left
    where v1.5 drew it."""
    renderer = fig.canvas.get_renderer()
    for _ in range(4):
        live = [t for t in labels if t.figure is not None and t.get_visible() and t.get_text()]
        if not live:
            return
        box = ax.get_window_extent(renderer=renderer)
        ends = [t.get_window_extent(renderer=renderer) for t in live]
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        changed = False
        # right: past the image edge
        over_r = max(b.x1 for b in ends) - (fig.bbox.x1 - 2)
        if over_r > 0:
            if horiz and fixed_max:
                sp = fig.subplotpars
                fig.subplots_adjust(right=max(sp.left + 0.3, sp.right - (over_r + 4) / fig.bbox.width))
            else:
                x1 += (x1 - x0) * (over_r + 4) / max(1.0, box.width - over_r - 4)
            changed = True
        # left: over the category names / value ticks (a negative bar's label,
        # kept 4 px clear of the axis so its tick does not read as a minus)
        under_l = (box.x0 + (4 if horiz else 0)) - min(b.x0 for b in ends)
        if under_l > 1:
            x0 -= (x1 - x0) * (under_l + 4) / max(1.0, box.width - under_l - 4)
            changed = True
        if not horiz:
            # top: past the image edge, or ON the title (both ways overlapping)
            title = _title_artist(ax)
            tb = title.get_window_extent(renderer=renderer) if title.get_text() else None
            over_t = max(b.y1 for b in ends) - (fig.bbox.y1 - 2)
            if tb is not None:
                hits = [b for b in ends if _overlaps(b, tb, pad=0.0)]
                if hits:
                    over_t = max(over_t, max(b.y1 for b in hits) - (tb.y0 - 1))
            if over_t > 0:
                y1 += (y1 - y0) * (over_t + 4) / max(1.0, box.height - over_t - 4)
                changed = True
            # bottom: under the axis, over the category / tick labels
            under_b = box.y0 - min(b.y0 for b in ends)
            if under_b > 1:
                y0 -= (y1 - y0) * (under_b + 4) / max(1.0, box.height - under_b - 4)
                changed = True
        if not changed:
            return
        # never more than double the range in one pass (a stray label must
        # not shrink the bars to nothing)
        ox0, ox1 = ax.get_xlim()
        oy0, oy1 = ax.get_ylim()
        cap_x, cap_y = abs(ox1 - ox0), abs(oy1 - oy0)
        ax.set_xlim(max(x0, ox0 - cap_x), min(x1, ox1 + cap_x))
        ax.set_ylim(max(y0, oy0 - cap_y), min(y1, oy1 + cap_y))
        fig.canvas.draw()


def _fit_axis_edges(fig, ax) -> None:
    """A drawn tick label at either end of the horizontal axis ('3,000')
    must not be cut at the image edge."""
    renderer = fig.canvas.get_renderer()
    ticks = [t.get_window_extent(renderer=renderer) for t in _shown_ticks(ax.xaxis, ax.get_xlim())]
    if not ticks:
        return
    sp = fig.subplotpars
    spill_r = max(b.x1 for b in ticks) - (fig.bbox.x1 - 2)
    spill_l = (fig.bbox.x0 + 2) - min(b.x0 for b in ticks)
    if spill_r <= 0 and spill_l <= 0:
        return
    fig.subplots_adjust(right=sp.right - max(0.0, spill_r + 2) / fig.bbox.width,
                        left=sp.left + max(0.0, spill_l + 2) / fig.bbox.width)
    fig.canvas.draw()


def _thin_value_ticks(fig, ax, horiz: bool) -> None:
    """Value-axis tick labels that print over each other ('1,000,000' on a
    narrow horizontal axis) get fewer ticks."""
    import matplotlib.ticker as mticker
    renderer = fig.canvas.get_renderer()
    axis = ax.xaxis if horiz else ax.yaxis
    lim = ax.get_xlim() if horiz else ax.get_ylim()
    for _ in range(8):
        ticks = _shown_ticks(axis, lim)
        boxes = [t.get_window_extent(renderer=renderer) for t in ticks]
        if len(boxes) <= 2 or not any(_overlaps(a, b, pad=2.0) for a, b in zip(boxes, boxes[1:])):
            return
        axis.set_major_locator(mticker.MaxNLocator(nbins=max(2, len(boxes) - 2)))
        fig.canvas.draw()


def _fit_segment_labels(fig, ax, labels: List[Any]) -> None:
    """A segment label wider than its segment ('B社 3%' in a 3% slice)
    printed over the next one: it shrinks to the value alone, and is
    dropped when even that does not fit (the legend still names it)."""
    renderer = fig.canvas.get_renderer()
    for t, x0, x1, short in labels:
        # (a label that just fits its segment, as v1.5 drew it, stays)
        width = abs(ax.transData.transform((x1, 0))[0] - ax.transData.transform((x0, 0))[0]) + 2
        if t.get_window_extent(renderer=renderer).width <= width:
            continue
        t.set_text(short)
        if t.get_window_extent(renderer=renderer).width > width:
            t.remove()


def _angled_overlap(fig, ticks: List[Any]) -> bool:
    for a, b in zip(ticks, ticks[1:]):
        rot = math.radians(a.get_rotation() % 180)
        xa = a.get_transform().transform(a.get_position())[0]
        xb = b.get_transform().transform(b.get_position())[0]
        if abs(xb - xa) * math.sin(rot) < a.get_fontsize() * fig.dpi / 72.0:
            return True
    return False


def _rotate_crowded_ticks(fig, ax) -> None:
    """Category labels that print over each other are set at 30°, then
    upright, and when even that is too dense only every n-th one is
    shown; the plot moves up when the angled labels reach the legend."""
    renderer = fig.canvas.get_renderer()
    ticks = [t for t in ax.get_xticklabels() if t.get_text()]
    boxes = [t.get_window_extent(renderer=renderer) for t in ticks]
    if not any(_overlaps(a, b) for a, b in zip(boxes, boxes[1:])):
        return
    before = min(b.y0 for b in boxes)
    for t in ticks:
        t.set_rotation(30)
        t.set_ha("right")
        t.set_rotation_mode("anchor")
    fig.canvas.draw()
    if _angled_overlap(fig, ticks):
        for t in ticks:
            t.set_rotation(90)
        fig.canvas.draw()
        if _angled_overlap(fig, ticks) and len(ticks) > 1:
            xa = ticks[0].get_transform().transform(ticks[0].get_position())[0]
            xb = ticks[1].get_transform().transform(ticks[1].get_position())[0]
            gap = max(1.0, abs(xb - xa))
            every = math.ceil(ticks[0].get_fontsize() * fig.dpi / 72.0 * 1.2 / gap)
            for i, t in enumerate(ticks):
                t.set_visible(i % every == 0)
            fig.canvas.draw()
    after = min(t.get_window_extent(renderer=renderer).y0 for t in ticks if t.get_visible())
    if after < before:
        sp = fig.subplotpars
        fig.subplots_adjust(bottom=min(0.8, sp.bottom + (before - after) / fig.bbox.height))
        fig.canvas.draw()


def _qa_layout(fig, ax, style: str) -> None:
    """Last pass: a figure text still past the edge is re-wrapped; a label
    still past the edge is pulled inside. Only an enhanced chart where
    that is not enough grows wider (it then prints a little smaller)."""
    renderer = fig.canvas.get_renderer()
    fb = fig.bbox

    def out(t):
        b = t.get_window_extent(renderer=renderer)
        return b.x0 < fb.x0 - 1 or b.x1 > fb.x1 + 1
    for t in fig.texts:
        if t.get_visible() and t.get_text() and out(t):
            raw = t.get_text().replace("\n", "")
            _fit_text_width(fig, t, lambda w: _wrap(raw, w), max(8, len(raw)))
    for t in ax.texts:
        if t.get_visible() and t.get_text() and out(t):
            b = t.get_window_extent(renderer=renderer)
            t.set_ha("right" if b.x1 > fb.x1 else "left")
    fig.canvas.draw()
    if style == "enhanced" and any(t.get_visible() and t.get_text() and out(t) for t in fig.texts + ax.texts):
        w, h = fig.get_size_inches()
        fig.set_size_inches(w * 1.15, h)
        fig.canvas.draw()


def _layout_facts(fig, ax, horiz: bool, seg_row: bool, dpi: int) -> Dict[str, Any]:
    """What a reader would see go wrong, measured on the drawn figure."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = [t for t in ax.texts if t.get_visible() and t.get_text()]
    boxes = [t.get_window_extent(renderer=renderer) for t in labels]
    overlaps = sum(1 for i in range(len(boxes)) for j in range(i + 1, len(boxes))
                   if _overlaps(boxes[i], boxes[j], pad=-1.0))

    xt = _shown_ticks(ax.xaxis, ax.get_xlim())
    yt = _shown_ticks(ax.yaxis, ax.get_ylim())
    tick_overlaps = 0
    for a, b in zip(xt, xt[1:]):
        rot = math.radians(a.get_rotation() % 180)
        if rot:
            # angled labels are parallel: they collide when the gap across
            # them is below one line of text (their boxes always overlap)
            ax_a = a.get_transform().transform(a.get_position())[0]
            ax_b = b.get_transform().transform(b.get_position())[0]
            if abs(ax_b - ax_a) * math.sin(rot) < a.get_fontsize() * fig.dpi / 72.0:
                tick_overlaps += 1
        elif _overlaps(a.get_window_extent(renderer=renderer),
                       b.get_window_extent(renderer=renderer), pad=-1.0):
            tick_overlaps += 1
    texts = list(fig.texts) + labels + xt + yt + [t for t in (_title_artist(ax), ax.xaxis.label,
                                                               ax.yaxis.label)
                                                  if t.get_visible() and t.get_text()]
    for leg in fig.legends:
        texts.extend(leg.get_texts())
    fb = fig.bbox
    spill = []
    for t in texts:
        b = t.get_window_extent(renderer=renderer)
        if b.x0 < fb.x0 - 1 or b.x1 > fb.x1 + 1 or b.y0 < fb.y0 - 1 or b.y1 > fb.y1 + 1:
            spill.append(t.get_text())
    title = _title_artist(ax)
    tb = title.get_window_extent(renderer=renderer) if title.get_text() else None
    on_title = sum(1 for b in boxes if tb is not None and _overlaps(b, tb, pad=-1.0))
    tick_boxes = [t.get_window_extent(renderer=renderer) for t in yt + xt]
    on_ticks = sum(1 for b in boxes if any(_overlaps(b, k, pad=-1.0) for k in tick_boxes))
    w, h = fig.get_size_inches()
    return {"value_lim": tuple(ax.get_xlim() if (horiz or seg_row) else ax.get_ylim()),
            "label_on_title": on_title, "label_on_ticks": on_ticks,
            "label_overlaps": overlaps, "tick_overlaps": tick_overlaps, "spill": spill,
            "size_px": (round(w * dpi), round(h * dpi)),
            "plot_in": round(ax.get_position().height * h, 3)}


def layout_report(png_path: Path) -> Dict[str, Any]:
    """(for tests) image size of a rendered PNG."""
    from PIL import Image
    with Image.open(png_path) as im:
        return {"width": im.width, "height": im.height}
