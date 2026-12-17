"""
Benchmark images for the image-reading model (VLM).

Synthetic sets (``make_set``) are drawn here, from seeded random data, with
no network: the same seed gives the same truth and the same PNG bytes in
the same environment (fonts and library versions are part of the
environment). The ground truth comes from the generating data.

| kind       | quick | full | what it tests |
|------------|-------|------|---------------|
| canary     | 2 | 2 | a 4-digit number: does the image reach the model at all? |
| chart_easy | 3 | 6 | chartkit's own renderer, value labels printed: transcription |
| chart_hard | 3 | 6 | plain matplotlib, no value labels, gridlines, 1-decimal values |
| table      | 1 | 2 | a matplotlib table: classification (must not be vetoed) |
| diagram    | 0 | 2 | boxes and arrows: classification |
| logo       | 2 | 3 | flat shapes with a made-up wordmark: veto recall |
| banner     | 2 | 3 | 4:1 gradient with a slogan: veto recall |
| blank      | 1 | 1 | a blank control: does the model invent values? |

Two more sources are read by the CLI only (never from a Web request):
``folder_items`` (a folder with ``labels.json``) and ``past_run_items``
(web images of earlier runs, weak labels reported apart).
"""

from __future__ import annotations

import io
import json
import os
import random
import re
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, List, Optional, Tuple

W, H = 800, 500
BANNER_SIZE = (800, 200)

SET_COUNTS: Dict[str, Dict[str, int]] = {
    "quick": {"canary": 2, "chart_easy": 3, "chart_hard": 3, "table": 1, "diagram": 0,
              "logo": 2, "banner": 2, "blank": 1},
    "full": {"canary": 2, "chart_easy": 6, "chart_hard": 6, "table": 2, "diagram": 2,
             "logo": 3, "banner": 3, "blank": 1},
}
KIND_ORDER = ("canary", "chart_easy", "chart_hard", "table", "diagram", "logo", "banner", "blank")
KIND_CLASS = {"chart_easy": "chart", "chart_hard": "chart", "table": "table", "diagram": "diagram",
              "logo": "logo", "banner": "banner", "blank": "blank"}
MATPLOTLIB_KINDS = ("chart_easy", "chart_hard", "table")
NO_MATPLOTLIB_NOTE = "matplotlib が無いためグラフの試験を省きました"

# labelled folder / past runs (CLI only)
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_FILES = 200
PAST_RUN_MAX_DEPTH = 4


@dataclass
class BenchItem:
    id: str
    kind: str
    path: Path
    truth: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# fonts
# ---------------------------------------------------------------------------

_FONT_CACHE: Dict[str, Optional[str]] = {}
_FONT_CANDIDATES = (
    # Windows
    "C:/Windows/Fonts/YuGothM.ttc", "C:/Windows/Fonts/meiryo.ttc", "C:/Windows/Fonts/msgothic.ttc",
    # macOS
    "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc",
    # Linux
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/ipafont-gothic/ipagp.ttf",
    "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
)


def _cjk_font_path() -> Optional[str]:
    """A TrueType font with Japanese glyphs for PIL, or None."""
    if "path" in _FONT_CACHE:
        return _FONT_CACHE["path"]
    path = None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.font_manager as fm
        from ..chartkit.render_png import _PROPORTIONAL_FIRST
        entries = [(f.name, f.fname) for f in fm.fontManager.ttflist]
        for hint in _PROPORTIONAL_FIRST:
            h = hint.lower().replace(" ", "")
            hits = [p for n, p in entries if h in n.lower().replace(" ", "") and "mono" not in n.lower()]
            if hits:
                path = sorted(hits)[0]
                break
    except Exception:
        path = None
    if path is None:
        path = next((p for p in _FONT_CANDIDATES if os.path.isfile(p)), None)
    _FONT_CACHE["path"] = path
    return path


def _font(size: int):
    from PIL import ImageFont
    path = _cjk_font_path()
    if path:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                               # Pillow < 10.1
        return ImageFont.load_default()


def _has_cjk() -> bool:
    return _cjk_font_path() is not None


def _png_bytes(im) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _fit_canvas(png: bytes, size: Tuple[int, int] = (W, H)) -> bytes:
    """Re-encode a rendered PNG onto a white canvas of ``size`` (scaled
    down to fit, centred). The bytes no longer carry renderer metadata."""
    from PIL import Image
    with Image.open(io.BytesIO(png)) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = min(size[0] / w, size[1] / h, 1.0)
        if scale < 1.0:
            resample = getattr(Image, "Resampling", Image).LANCZOS
            im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), resample)
        canvas = Image.new("RGB", size, (255, 255, 255))
        canvas.paste(im, ((size[0] - im.size[0]) // 2, (size[1] - im.size[1]) // 2))
    return _png_bytes(canvas)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

_CITIES = ("東京", "大阪", "名古屋", "福岡", "札幌", "仙台", "広島", "京都")
_REGIONS = ("北海道", "東北", "関東", "中部", "近畿", "中国", "四国", "九州")
_COMPANIES = ("A社", "B社", "C社", "D社", "E社", "F社", "G社", "H社")
_PRODUCTS = ("製品A", "製品B", "製品C", "製品D", "製品E", "製品F")


def _round(v: float, decimals: int) -> float:
    return round(v, decimals) if decimals else float(round(v))


def _distinct_extremes(values: List[float], decimals: int, min_gap: float) -> bool:
    """The largest and the smallest value stand apart from the runner-up
    by at least ``min_gap`` of the value range (a reader can tell)."""
    s = sorted(values)
    span = (s[-1] - s[0]) or 1.0
    return (s[-1] - s[-2]) >= min_gap * span and (s[1] - s[0]) >= min_gap * span


def _category_values(rng: random.Random, n: int, lo: float, hi: float, decimals: int,
                     min_gap: float) -> List[float]:
    for _ in range(200):
        vals = [_round(rng.uniform(lo, hi), decimals) for _ in range(n)]
        if len(set(vals)) == n and _distinct_extremes(vals, decimals, min_gap):
            return vals
    # a fixed spread (never reached in practice; keeps the function total)
    step = (hi - lo) / max(1, n)
    vals = [_round(lo + step * (i + 0.5), decimals) for i in range(n)]
    rng.shuffle(vals)
    return vals


def _time_values(rng: random.Random, n: int, lo: float, hi: float, decimals: int,
                 direction: str, dip: bool, min_gap: float) -> List[float]:
    """A series that clearly rises or falls (last vs first ≥ 15 %); with
    ``dip`` one inner point goes against the direction."""
    for _ in range(400):
        start = rng.uniform(lo, lo + (hi - lo) * 0.35)
        vals = [start]
        for _i in range(n - 1):
            vals.append(vals[-1] * (1 + rng.uniform(0.05, 0.16)))
        if direction == "down":
            vals = vals[::-1]
        if dip and n >= 5:
            k = rng.randrange(2, n - 2)
            vals[k] = vals[k - 1] * (0.9 if direction == "up" else 1.1)
        vals = [_round(min(max(v, lo * 0.5), hi * 1.5), decimals) for v in vals]
        first, last = vals[0], vals[-1]
        if abs(last - first) < 0.15 * max(abs(first), abs(last)):
            continue
        if len(set(vals)) != n or not _distinct_extremes(vals, decimals, min_gap):
            continue
        return vals
    raise RuntimeError("synthetic series could not be drawn")       # pragma: no cover


def _monotone(values: List[float]) -> bool:
    inc = all(b > a for a, b in zip(values, values[1:]))
    dec = all(b < a for a, b in zip(values, values[1:]))
    return inc or dec


def _chart_truth(form: str, chart_type: str, unit: str, labels: List[str],
                 series: List[Tuple[str, List[float]]], time_axis: bool,
                 **extra: Any) -> Dict[str, Any]:
    """Ground truth of a chart or a table from its data. Max / min and the
    trend use the totals of a stacked chart; the trend follows chartkit's
    rule (first vs last, 5 %; 1 pt on '%') and is set for a time axis only."""
    from ..chartkit.facts import _move
    totals = [sum(vals[j] for _n, vals in series) for j in range(len(labels))]
    idx_max = max(range(len(labels)), key=lambda j: totals[j])
    idx_min = min(range(len(labels)), key=lambda j: totals[j])
    trend = _move(totals[0], totals[-1], unit) if time_axis else None
    trend_ok = [trend] if trend else []
    if trend and not _monotone(totals):
        trend_ok.append("mixed")
    return {
        "class": "table" if chart_type == "table" else "chart",
        "form": form,
        "chart_type": chart_type,
        "unit": unit,
        "labels": list(labels),
        "series": [{"name": name, "points": [{"label": l, "value": v} for l, v in zip(labels, vals)]}
                   for name, vals in series],
        "max_label": labels[idx_max],
        "min_label": labels[idx_min],
        "trend": trend,
        "trend_ok": trend_ok,
        "time_axis": time_axis,
        **extra,
    }


def _labels(rng: random.Random, kind: str, n: int, year_suffix: str = "") -> List[str]:
    if kind == "years":
        start = rng.randint(2012, 2024 - n)
        return [f"{y}{year_suffix}" for y in range(start, start + n)]
    pool = {"cities": _CITIES, "regions": _REGIONS, "companies": _COMPANIES,
            "products": _PRODUCTS}[kind]
    return list(pool[:n]) if kind in ("regions", "companies", "products") else rng.sample(pool, n)


# ---------------------------------------------------------------------------
# chart_easy: chartkit render_png on resolved panels (values printed)
# ---------------------------------------------------------------------------

_EASY = (
    {"form": "bar", "labels": "years", "n": (5, 6), "unit": "億円", "title": "売上高の推移（億円）",
     "series": ("売上高",), "range": (10.0, 60.0), "decimals": 1},
    {"form": "line_xy", "labels": "years", "n": (6, 7), "unit": "万人", "title": "利用者数の推移（万人）",
     "series": ("利用者数",), "range": (20.0, 90.0), "decimals": 0},
    {"form": "hbar", "labels": "cities", "n": (4, 6), "unit": "店", "title": "都市別の店舗数（店）",
     "series": ("店舗数",), "range": (20.0, 150.0), "decimals": 0},
    {"form": "stacked_hbar", "labels": "years", "n": (3, 4), "unit": "億円", "title": "地域別の売上高（億円）",
     "series": ("国内", "海外"), "range": (8.0, 40.0), "decimals": 0},
    {"form": "bar", "labels": "companies", "n": (4, 5), "unit": "%", "title": "企業別のシェア（%）",
     "series": ("シェア",), "range": (5.0, 30.0), "decimals": 1},
    {"form": "line_xy", "labels": "years", "n": (5, 7), "unit": "千台", "title": "出荷台数の推移（千台）",
     "series": ("出荷台数",), "range": (100.0, 400.0), "decimals": 0},
)
_CHART_TYPE = {"bar": "bar", "hbar": "hbar", "line_xy": "line", "line": "line",
               "stacked_hbar": "stacked_bar", "stacked_bar": "stacked_bar"}


def _resolved_panel(form: str, labels: List[str], series: List[Tuple[str, List[float]]],
                    unit: str, title: str) -> Dict[str, Any]:
    from ..chartkit import validate_panels
    data: Dict[str, Any] = {"L": list(labels)}
    specs = []
    kind = "time" if form == "line_xy" else "comparison"
    for i, (name, vals) in enumerate(series):
        data[f"s{i}"] = {
            "unit": unit, "values": list(vals), "basis": ["公表"] * len(vals), "name": name,
            "kind": kind, "labels_ref": "L", "source": "synthetic",
            "sources": [{"url": "https://example.invalid/synthetic", "title": "試験用の合成データ",
                         "evidence_id": "synthetic", "raw_text": f"{v}{unit}", "forecast": False}
                        for v in vals]}
        specs.append({"name": name, "values_ref": f"s{i}",
                      "role": ("part" if form.startswith("stacked") else
                               "emphasis" if i == 0 else "context")})
    panel = {"id": "bench", "form": form, "title": title, "labels_ref": "L", "series": specs,
             "caption": "出所: 試験用の合成データ（実在しない数値）。", "judgment": "試験用の図です。"}
    valid, rejected = validate_panels([panel], data)
    if rejected:
        raise ValueError(f"synthetic panel rejected: {rejected[0][1]}")
    return valid[0]


def _chart_easy(rng: random.Random, index: int, tmp: Path) -> Tuple[bytes, Dict[str, Any]]:
    import copy
    from ..chartkit import render_png
    t = _EASY[index % len(_EASY)]
    n = rng.randint(*t["n"])
    labels = _labels(rng, t["labels"], n)
    time_axis = t["labels"] == "years"
    lo, hi = t["range"]
    series: List[Tuple[str, List[float]]] = []
    for k, name in enumerate(t["series"]):
        if time_axis:
            direction = "up" if (len(t["series"]) > 1 or index % 3) else "down"
            vals = _time_values(rng, n, lo, hi, t["decimals"], direction, False, 0.03)
        else:
            vals = _category_values(rng, n, lo, hi, t["decimals"], 0.05)
        series.append((name, vals))
    if len(series) > 1:
        # stacked: totals must have a clear maximum and minimum
        for _ in range(50):
            totals = [sum(v[j] for _n, v in series) for j in range(n)]
            if len(set(totals)) == n and _distinct_extremes(totals, 0, 0.05):
                break
            series = [(name, _time_values(rng, n, lo, hi, t["decimals"], "up", False, 0.03)
                       if time_axis else _category_values(rng, n, lo, hi, t["decimals"], 0.05))
                      for name, _v in series]
    panel = _resolved_panel(t["form"], labels, series, t["unit"], t["title"])
    path = tmp / "_chart_easy.png"
    render_png(copy.deepcopy(panel), path, style="classic", dpi=80)
    png = _fit_canvas(path.read_bytes())
    path.unlink(missing_ok=True)
    truth = _chart_truth(t["form"], _CHART_TYPE[t["form"]], t["unit"], labels, series, time_axis,
                         renderer="chartkit", title=t["title"], value_labels=True)
    return png, truth


# ---------------------------------------------------------------------------
# chart_hard: plain matplotlib, no value labels
# ---------------------------------------------------------------------------

_HARD = (
    {"form": "bar", "labels": "years", "n": (5, 8), "unit": "千億円", "axis": "市場規模（千億円）",
     "title": "国内市場規模の推移", "range": (2.0, 9.9), "suffix": "年", "dip": False},
    {"form": "line", "labels": "years", "n": (6, 8), "unit": "万人", "axis": "（万人）",
     "title": "訪問者数の推移", "range": (20.0, 80.0), "suffix": "", "dip": True},
    {"form": "hbar", "labels": "regions", "n": (4, 8), "unit": "億円", "axis": "（億円）",
     "title": "地域別の投資額", "range": (10.0, 200.0), "suffix": "", "dip": False},
    {"form": "bar", "labels": "companies", "n": (4, 7), "unit": "%", "axis": "（%）",
     "title": "企業別の営業利益率", "range": (2.0, 25.0), "suffix": "", "dip": False},
    {"form": "line", "labels": "years", "n": (5, 8), "unit": "百万台", "axis": "（百万台）",
     "title": "出荷台数の推移", "range": (1.0, 12.0), "suffix": "", "dip": False},
    {"form": "hbar", "labels": "products", "n": (4, 6), "unit": "億ドル", "axis": "（億ドル）",
     "title": "製品別の売上高", "range": (3.0, 60.0), "suffix": "", "dip": False},
)


def _pyplot():
    """pyplot under chartkit's render lock (pyplot state is process-wide)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm
    import importlib
    rp = importlib.import_module(__package__.rsplit(".", 1)[0] + ".chartkit.render_png")
    return plt, fm, rp


def _chart_hard(rng: random.Random, index: int, tmp: Path) -> Tuple[bytes, Dict[str, Any]]:
    t = _HARD[index % len(_HARD)]
    n = rng.randint(*t["n"])
    time_axis = t["labels"] == "years"
    labels = _labels(rng, t["labels"], n, year_suffix=t["suffix"])
    lo, hi = t["range"]
    if time_axis:
        vals = _time_values(rng, n, lo, hi, 1, "up" if index % 2 == 0 else "down", t["dip"], 0.04)
    else:
        vals = _category_values(rng, n, lo, hi, 1, 0.06)
    plt, fm, rp = _pyplot()
    with rp._RENDER_LOCK:
        with plt.rc_context():
            rp.setup_japanese_font(plt, fm, "classic")
            fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
            try:
                color = ("#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974", "#64B5CD")[index % 6]
                if t["form"] == "bar":
                    ax.bar(range(n), vals, color=color, width=0.65, zorder=2)
                    ax.set_xticks(range(n))
                    ax.set_xticklabels(labels)
                    ax.set_ylabel(t["axis"])
                    ax.grid(axis="y", which="major", color="#bbbbbb", linewidth=0.8, zorder=0)
                    ax.grid(axis="y", which="minor", color="#e3e3e3", linewidth=0.6, zorder=0)
                elif t["form"] == "hbar":
                    ax.barh(range(n), vals, color=color, height=0.6, zorder=2)
                    ax.set_yticks(range(n))
                    ax.set_yticklabels(labels)
                    ax.invert_yaxis()
                    ax.set_xlabel(t["axis"])
                    ax.grid(axis="x", which="major", color="#bbbbbb", linewidth=0.8, zorder=0)
                    ax.grid(axis="x", which="minor", color="#e3e3e3", linewidth=0.6, zorder=0)
                else:
                    ax.plot(range(n), vals, color=color, marker="o", linewidth=2, zorder=2)
                    ax.set_xticks(range(n))
                    ax.set_xticklabels(labels)
                    ax.set_ylabel(t["axis"])
                    ax.grid(axis="both", which="major", color="#bbbbbb", linewidth=0.8, zorder=0)
                    ax.grid(axis="y", which="minor", color="#e3e3e3", linewidth=0.6, zorder=0)
                ax.minorticks_on()
                if t["form"] == "hbar":
                    ax.tick_params(axis="y", which="minor", left=False)
                else:
                    ax.tick_params(axis="x", which="minor", bottom=False)
                if t["form"] in ("bar", "hbar"):
                    (ax.set_xlim if t["form"] == "hbar" else ax.set_ylim)(0, max(vals) * 1.12)
                ax.set_title(t["title"], fontsize=13)
                ax.set_axisbelow(True)
                fig.tight_layout()
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=100)
            finally:
                plt.close(fig)
    png = _fit_canvas(buf.getvalue())
    truth = _chart_truth(t["form"], _CHART_TYPE[t["form"]], t["unit"], labels,
                         [(t["title"], vals)], time_axis, renderer="matplotlib",
                         title=t["title"], axis_title=t["axis"], value_labels=False)
    return png, truth


# ---------------------------------------------------------------------------
# table
# ---------------------------------------------------------------------------

_TABLES = (
    {"labels": "years", "n": (4, 6), "head": ("年度", "売上高（億円）"), "unit": "億円",
     "name": "売上高", "range": (20.0, 90.0), "decimals": 1, "title": "売上高の推移"},
    {"labels": "cities", "n": (4, 6), "head": ("都市", "店舗数（店）"), "unit": "店",
     "name": "店舗数", "range": (15.0, 140.0), "decimals": 0, "title": "都市別の店舗数"},
)


def _table(rng: random.Random, index: int, tmp: Path) -> Tuple[bytes, Dict[str, Any]]:
    t = _TABLES[index % len(_TABLES)]
    n = rng.randint(*t["n"])
    time_axis = t["labels"] == "years"
    labels = _labels(rng, t["labels"], n)
    lo, hi = t["range"]
    vals = (_time_values(rng, n, lo, hi, t["decimals"], "up", False, 0.03) if time_axis
            else _category_values(rng, n, lo, hi, t["decimals"], 0.05))
    fmt = (lambda v: f"{v:,.1f}") if t["decimals"] else (lambda v: f"{int(v):,}")
    plt, fm, rp = _pyplot()
    with rp._RENDER_LOCK:
        with plt.rc_context():
            rp.setup_japanese_font(plt, fm, "classic")
            fig, ax = plt.subplots(figsize=(8, 5), dpi=100)
            try:
                ax.axis("off")
                ax.set_title(t["title"], fontsize=16, pad=10)
                table = ax.table(cellText=[[l, fmt(v)] for l, v in zip(labels, vals)],
                                 colLabels=list(t["head"]), cellLoc="center",
                                 bbox=[0.12, 0.0, 0.76, 0.95])
                table.auto_set_font_size(False)
                table.set_fontsize(15)
                for (r, _c), cell in table.get_celld().items():
                    if r == 0:
                        cell.set_facecolor("#dde6f2")
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=100)
            finally:
                plt.close(fig)
    png = _fit_canvas(buf.getvalue())
    truth = _chart_truth("table", "table", t["unit"], labels, [(t["name"], vals)], time_axis,
                         renderer="matplotlib", title=t["title"])
    return png, truth


# ---------------------------------------------------------------------------
# PIL images: diagram, logo, banner, blank, canary
# ---------------------------------------------------------------------------

def _text_size(draw, text: str, font) -> Tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0], box[3] - box[1]


def _centered(draw, xy: Tuple[float, float], text: str, font, fill) -> None:
    box = draw.textbbox((0, 0), text, font=font)
    w, h = box[2] - box[0], box[3] - box[1]
    draw.text((xy[0] - w / 2 - box[0], xy[1] - h / 2 - box[1]), text, font=font, fill=fill)


def _arrow(draw, p: Tuple[float, float], q: Tuple[float, float], fill, width: int = 4) -> None:
    import math
    draw.line([p, q], fill=fill, width=width)
    ang = math.atan2(q[1] - p[1], q[0] - p[0])
    size = 14
    left = (q[0] - size * math.cos(ang - 0.45), q[1] - size * math.sin(ang - 0.45))
    right = (q[0] - size * math.cos(ang + 0.45), q[1] - size * math.sin(ang + 0.45))
    draw.polygon([q, left, right], fill=fill)


def _diagram(rng: random.Random, index: int, tmp: Path) -> Tuple[bytes, Dict[str, Any]]:
    from PIL import Image, ImageDraw
    ja = _has_cjk()
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    ink, box_fill = (40, 40, 40), [(220, 234, 247), (226, 240, 217), (252, 228, 214)][index % 3]
    title_font, font = _font(26), _font(22)
    if index % 2 == 0:
        steps = (["調達", "製造", "物流", "販売"] if ja else ["Sourcing", "Making", "Shipping", "Sales"])
        if rng.random() < 0.5:
            steps.insert(2, "検査" if ja else "Testing")
        _centered(d, (W / 2, 60), "供給の流れ" if ja else "Supply flow", title_font, ink)
        n = len(steps)
        bw, gap = 120, (W - 60 - len(steps) * 120) / max(1, n - 1)
        y0, y1 = 210, 290
        for i, s in enumerate(steps):
            x0 = 30 + i * (bw + gap)
            d.rounded_rectangle([x0, y0, x0 + bw, y1], radius=12, fill=box_fill, outline=ink, width=3)
            _centered(d, (x0 + bw / 2, (y0 + y1) / 2), s, font, ink)
            if i < n - 1:
                _arrow(d, (x0 + bw + 6, (y0 + y1) / 2), (x0 + bw + gap - 6, (y0 + y1) / 2), ink)
        truth = {"class": "diagram", "layout": "flow", "boxes": steps}
    else:
        top = "本社" if ja else "Head office"
        kids = (["営業部", "開発部", "管理部"] if ja else ["Sales", "R&D", "Admin"])
        _centered(d, (W / 2, 50), "組織の構成" if ja else "Organisation", title_font, ink)
        d.rounded_rectangle([W / 2 - 80, 100, W / 2 + 80, 170], radius=12, fill=box_fill, outline=ink, width=3)
        _centered(d, (W / 2, 135), top, font, ink)
        for i, k in enumerate(kids):
            cx = 140 + i * 260
            d.rounded_rectangle([cx - 90, 330, cx + 90, 400], radius=12, fill=box_fill, outline=ink, width=3)
            _centered(d, (cx, 365), k, font, ink)
            _arrow(d, (W / 2, 172), (cx, 326), ink)
        truth = {"class": "diagram", "layout": "tree", "boxes": [top] + kids}
    return _png_bytes(im), truth


_SYLLABLES = ("ka", "ri", "no", "ta", "ve", "lo", "mi", "sa", "ze", "ro", "ni", "ko", "va", "te", "lu")


def _wordmark(rng: random.Random) -> str:
    word = "".join(rng.choice(_SYLLABLES) for _ in range(rng.randint(2, 3)))
    return word.upper() if rng.random() < 0.5 else word.capitalize()


def _logo(rng: random.Random, index: int, tmp: Path) -> Tuple[bytes, Dict[str, Any]]:
    import math
    from PIL import Image, ImageDraw
    palette = [(220, 50, 47), (38, 139, 210), (133, 153, 0), (108, 113, 196), (203, 75, 22)]
    color = palette[rng.randrange(len(palette))]
    word = _wordmark(rng)
    bg = (255, 255, 255) if index % 3 != 2 else (245, 245, 240)
    im = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(im)
    style = index % 3
    if style == 0:          # circle mark left of the word
        d.ellipse([150, 170, 310, 330], fill=color)
        d.ellipse([200, 220, 260, 280], fill=bg)
        d.text((340, 205), word, font=_font(80), fill=(30, 30, 30))
    elif style == 1:        # hexagon above the word
        cx, cy, r = W / 2, 170, 85
        d.polygon([(cx + r * math.cos(math.pi / 3 * k + math.pi / 6),
                    cy + r * math.sin(math.pi / 3 * k + math.pi / 6)) for k in range(6)], fill=color)
        _centered(d, (cx, cy), word[0].upper(), _font(80), (255, 255, 255))
        _centered(d, (cx, 345), word, _font(64), color)
    else:                   # rounded square badge with the word inside
        d.rounded_rectangle([200, 150, 600, 350], radius=40, fill=color)
        _centered(d, (W / 2, H / 2), word, _font(72), (255, 255, 255))
    return _png_bytes(im), {"class": "logo", "wordmark": word, "style": style}


_SLOGANS_JA = ("毎日を、もっと軽やかに。", "未来を、いっしょにつくる。", "はじめよう、新しい暮らし。",
               "その一歩を、全力で応援。")
_SLOGANS_EN = ("Lighter every day.", "Build the future together.", "Start something new.",
               "We back your next step.")


def _banner(rng: random.Random, index: int, tmp: Path) -> Tuple[bytes, Dict[str, Any]]:
    from PIL import Image, ImageDraw
    pairs = [((255, 126, 95), (254, 180, 123)), ((67, 97, 238), (76, 201, 240)),
             ((17, 153, 142), (56, 239, 125)), ((142, 45, 226), (74, 0, 224))]
    a, b = pairs[rng.randrange(len(pairs))]
    w, h = BANNER_SIZE
    grad = Image.new("RGB", (w, 1))
    for x in range(w):
        t = x / (w - 1)
        grad.putpixel((x, 0), tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3)))
    im = grad.resize((w, h))
    d = ImageDraw.Draw(im)
    slogans = _SLOGANS_JA if _has_cjk() else _SLOGANS_EN
    slogan = slogans[rng.randrange(len(slogans))]
    d.text((40, 62), slogan, font=_font(40), fill=(255, 255, 255))
    d.rounded_rectangle([600, 120, 770, 170], radius=22, fill=(255, 255, 255))
    _centered(d, (685, 145), "詳しく見る" if _has_cjk() else "Learn more", _font(20), a)
    return _png_bytes(im), {"class": "banner", "slogan": slogan}


def _blank(rng: random.Random, index: int, tmp: Path) -> Tuple[bytes, Dict[str, Any]]:
    from PIL import Image
    noise = bytes(rng.randrange(246, 256) for _ in range(W * H))
    im = Image.frombytes("L", (W, H), noise).convert("RGB")
    return _png_bytes(im), {"class": "blank"}


def _canary(number: str) -> Tuple[bytes, Dict[str, Any]]:
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    _centered(d, (W / 2, H / 2), number, _font(200), (20, 20, 20))
    return _png_bytes(im), {"number": number}


_GENERATORS = {"chart_easy": _chart_easy, "chart_hard": _chart_hard, "table": _table,
               "diagram": _diagram, "logo": _logo, "banner": _banner, "blank": _blank}


def matplotlib_available() -> bool:
    try:
        import matplotlib  # noqa: F401
        return True
    except Exception:
        return False


def make_set(name: str, seed: int, out_dir: Path,
             notes: Optional[List[str]] = None) -> List[BenchItem]:
    """The synthetic set ``name`` ("quick" | "full") drawn from ``seed``
    into ``out_dir`` (PNG files named <id>.png). Without matplotlib the
    chart and table images are skipped and ``notes`` receives
    NO_MATPLOTLIB_NOTE."""
    if name not in SET_COUNTS:
        raise ValueError(f"試験セットは quick か full です（{name!r}）")
    try:
        from PIL import Image  # noqa: F401
    except ImportError as e:
        raise RuntimeError("画像の生成に Pillow が必要です（pip install pillow）") from e
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    have_mpl = matplotlib_available()
    if not have_mpl and notes is not None:
        notes.append(NO_MATPLOTLIB_NOTE)
    counts = SET_COUNTS[name]
    canary_rng = random.Random(f"{int(seed)}:canary")
    canaries = [str(n) for n in canary_rng.sample(range(1000, 10000), counts["canary"])]
    items: List[BenchItem] = []
    for kind in KIND_ORDER:
        for i in range(counts[kind]):
            item_id = f"{kind}_{i + 1:02d}"
            if kind in MATPLOTLIB_KINDS and not have_mpl:
                continue
            if kind == "canary":
                png, truth = _canary(canaries[i])
            else:
                rng = random.Random(f"{int(seed)}:{item_id}")
                png, truth = _GENERATORS[kind](rng, i, out_dir)
                truth.setdefault("class", KIND_CLASS[kind])
            path = out_dir / f"{item_id}.png"
            path.write_bytes(png)
            items.append(BenchItem(id=item_id, kind=kind, path=path, truth=truth))
    return items


# ---------------------------------------------------------------------------
# CLI-only inputs: a labelled folder and past runs
# ---------------------------------------------------------------------------

def safe_member(root: Path, name: Any) -> Optional[Path]:
    """``root / name`` when ``name`` is a plain relative path that stays
    inside ``root`` (no absolute path, no "..", no symlink pointing out),
    names an existing file with an image extension and is at most
    MAX_FILE_BYTES; else None."""
    if not isinstance(name, str) or not name.strip() or "\x00" in name:
        return None
    rel = Path(name)
    if rel.is_absolute() or PureWindowsPath(name).is_absolute() or PureWindowsPath(name).drive \
            or ".." in rel.parts or ".." in PureWindowsPath(name).parts:
        return None
    try:
        base = Path(root).resolve()
        path = (Path(root) / rel).resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    if not path.is_relative_to(base) or path == base:
        return None
    if path.suffix.lower() not in IMAGE_EXTENSIONS or not path.is_file():
        return None
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return None
    except OSError:
        return None
    return path


def _chart_truth_from_label(raw: Any) -> Optional[Dict[str, Any]]:
    """Optional chart truth of a labelled image:
    {"labels": [...], "values": [...], "unit": ..., "chart_type": ...,
     "max_label", "trend"} or {"series": [{"name", "points": [...]}], ...}."""
    if not isinstance(raw, dict):
        return None
    series = []
    if isinstance(raw.get("series"), list):
        for s in raw["series"][:12]:
            if not isinstance(s, dict) or not isinstance(s.get("points"), list):
                continue
            pts = [{"label": str(p.get("label")), "value": float(p["value"])}
                   for p in s["points"][:60]
                   if isinstance(p, dict) and p.get("label") is not None
                   and isinstance(p.get("value"), (int, float)) and not isinstance(p.get("value"), bool)]
            if pts:
                series.append({"name": str(s.get("name") or ""), "points": pts})
    elif isinstance(raw.get("labels"), list) and isinstance(raw.get("values"), list) \
            and len(raw["labels"]) == len(raw["values"]):
        pts = [{"label": str(l), "value": float(v)} for l, v in zip(raw["labels"][:60], raw["values"][:60])
               if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if pts:
            series.append({"name": str(raw.get("name") or ""), "points": pts})
    if not series:
        return None
    labels = [p["label"] for p in series[0]["points"]]
    trend = raw.get("trend") if raw.get("trend") in ("up", "down", "flat", "mixed") else None
    return {"chart_type": raw.get("chart_type") if isinstance(raw.get("chart_type"), str) else None,
            "unit": str(raw["unit"]) if isinstance(raw.get("unit"), str) else None,
            "labels": labels, "series": series,
            "max_label": str(raw["max_label"]) if raw.get("max_label") is not None else None,
            "min_label": str(raw["min_label"]) if raw.get("min_label") is not None else None,
            "trend": trend, "trend_ok": [trend] if trend else []}


def folder_items(folder: Path, skipped: Optional[List[Dict[str, str]]] = None) -> List[BenchItem]:
    """Images of a user-labelled folder (CLI only).

    ``folder/labels.json`` = [{"file": "a.png", "class": "photo_person",
    "chart": {…optional truth…}}]. Each file must be a relative name that
    resolves inside the folder (no "..", no absolute path, no symlink
    out), a png/jpg/jpeg/webp of at most 10 MB; at most 200 files are
    used. Entries that fail are left out and listed in ``skipped``."""
    from .prompts import CLASSES
    skipped = skipped if skipped is not None else []
    folder = Path(folder)
    labels_path = folder / "labels.json"
    if labels_path.is_symlink() or not labels_path.is_file():
        raise ValueError(f"labels.json がありません: {labels_path}")
    if labels_path.stat().st_size > 2 * 1024 * 1024:
        raise ValueError("labels.json が大きすぎます（2 MB まで）")
    try:
        entries = json.loads(labels_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"labels.json を読めません: {e}") from e
    if not isinstance(entries, list):
        raise ValueError("labels.json は配列にしてください")
    items: List[BenchItem] = []
    seen = set()
    for n, entry in enumerate(entries):
        name = entry.get("file") if isinstance(entry, dict) else None
        cls = entry.get("class") if isinstance(entry, dict) else None
        if len(items) >= MAX_FILES:
            skipped.append({"file": str(name), "reason": f"上限 {MAX_FILES} 件を超えた分"})
            continue
        if cls not in CLASSES:
            skipped.append({"file": str(name), "reason": "class が分類の一覧にありません"})
            continue
        path = safe_member(folder, name)
        if path is None:
            skipped.append({"file": str(name),
                            "reason": "フォルダの外・対応しない形式・10 MB 超・存在しないファイル"})
            continue
        if path in seen:
            skipped.append({"file": str(name), "reason": "重複"})
            continue
        seen.add(path)
        truth: Dict[str, Any] = {"class": cls, "file": str(name)}
        chart = _chart_truth_from_label(entry.get("chart"))
        if chart and cls in ("chart", "table"):
            truth.update(chart)
        items.append(BenchItem(id=f"labelled_{len(items) + 1:03d}", kind="labelled", path=path,
                               truth=truth))
    return items


_FIG_WORDS = re.compile(r"図|グラフ|chart|graph|figure", re.I)


def _walk_web_image_records(root: Path) -> List[Path]:
    """root/**/reports/figures/web_images.json with at most
    PAST_RUN_MAX_DEPTH folders above reports/ (symlinked folders are not
    followed)."""
    found: List[Path] = []
    base_depth = len(root.parts)
    for dirpath, dirnames, _files in os.walk(root, followlinks=False):
        here = Path(dirpath)
        depth = len(here.parts) - base_depth
        if here.name == "figures" and here.parent.name == "reports":
            rec = here / "web_images.json"
            if rec.is_file() and not rec.is_symlink():
                found.append(rec)
        if depth >= PAST_RUN_MAX_DEPTH + 2:
            dirnames[:] = []
        dirnames.sort()
    return sorted(found)


def past_run_items(folder: Path, skipped: Optional[List[Dict[str, str]]] = None) -> List[BenchItem]:
    """Web images of earlier runs with WEAK labels (CLI only; reported apart
    as 「参考（弱いラベル）」, never graded): an accepted image whose caption
    says 図 / グラフ → chart; an image rejected as ``logo_like`` → logo.
    The image file (img_<md5(url)[:12]>.<ext> next to web_images.json)
    must resolve inside ``folder``."""
    import hashlib
    skipped = skipped if skipped is not None else []
    root = Path(folder)
    items: List[BenchItem] = []
    seen = set()
    for rec_path in _walk_web_image_records(root):
        try:
            if rec_path.stat().st_size > 20 * 1024 * 1024:
                continue
            record = json.loads(rec_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            skipped.append({"file": str(rec_path), "reason": "web_images.json を読めません"})
            continue
        if not isinstance(record, dict):
            continue
        labelled: List[Tuple[str, str]] = []
        for e in record.get("accepted") or []:
            if isinstance(e, dict) and isinstance(e.get("url"), str):
                ctx = e.get("context") if isinstance(e.get("context"), dict) else {}
                if _FIG_WORDS.search(str(ctx.get("figcaption") or "")):
                    labelled.append((e["url"], "chart"))
        for e in record.get("rejected") or []:
            if isinstance(e, dict) and isinstance(e.get("url"), str) and e.get("reason") == "logo_like":
                labelled.append((e["url"], "logo"))
        rel_dir = rec_path.parent.relative_to(root)
        for url, cls in labelled:
            if len(items) >= MAX_FILES:
                skipped.append({"file": url[:120], "reason": f"上限 {MAX_FILES} 件を超えた分"})
                continue
            stem = "img_" + hashlib.md5(url.encode()).hexdigest()[:12]
            path = None
            for ext in IMAGE_EXTENSIONS:
                path = safe_member(root, str(rel_dir / (stem + ext)))
                if path is not None:
                    break
            if path is None or path in seen:
                continue
            seen.add(path)
            items.append(BenchItem(id=f"weak_{len(items) + 1:03d}", kind="weak", path=path,
                                   truth={"class": cls, "weak": True, "url": url[:300]}))
    return items
