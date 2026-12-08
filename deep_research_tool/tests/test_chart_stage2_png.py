"""
Charts, stage 2 — the PNG side (enhanced only): scatter and heatmap. The
panels are built by hand from the renderer contract (resolved panels;
ranges, emphasis, decimals and notes written by the spec).
- both forms draw: 1100 px wide, at most a page high, nothing cut or
  printed over something else, the layout facts are reported
- scatter: one marker per entity at its two values, every point named,
  the names apart from each other and inside the plot, both ranges exactly
  as given, the emphasised entity in the emphasis colour, a hollow marker
  when either value is not 公表, axis titles with units, no line through
  the points and no series legend
- heatmap: one cell per row x period, every filled cell prints its number
  (thousands separators, the panel's decimals, parentheses when not 公表),
  a gap stays uncoloured with a dash, one scale light -> dark over v_range
  (two hues around 0, white at 0, when diverging), readable text on every
  cell, a dashed frame on forecasts, a colour scale with the unit, the
  spec's notes verbatim (the renderer adds none of its own)
- the limits (15 points, near-identical points, negative values, long
  names; 4 x 3 and 12 x 24 cells, 1,250,000, decimals) still fit
- classic refuses the two forms; a broken contract is an error; the
  existing forms and the stage-1 forms never take the stage-2 code
Nothing here depends on a font's text widths: structure, counts, order
and no-overlap facts only. No paid API, no network.
"""

import copy
import importlib
import math
import random
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
from matplotlib.colors import to_hex, to_rgb  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PIL import Image  # noqa: E402

from deep_research_tool.chartkit import render_png  # noqa: E402

# (the package exports the function under the module's name)
RP = importlib.import_module("deep_research_tool.chartkit.render_png")

QA_KEYS = {"size_px", "spill", "label_overlaps", "tick_overlaps", "label_on_title", "label_on_ticks",
           "value_lim", "plot_in"}
DROPPED_NOTE = "片方の値しかない 3 件は描いていません"
BASIS_NOTE = "（ ）＝換算・導出・推定・二次"
FORECAST_NOTE = "破線の枠＝予測値"
NAMES = ["トヨタ自動車", "本田技研工業", "日産自動車", "スズキ", "マツダ", "SUBARU", "三菱自動車工業", "いすゞ自動車",
         "International Business Machines Corporation", "ダイハツ工業株式会社（トヨタグループ）", "日野自動車",
         "Volkswagen AG", "BYD", "Tesla", "現代自動車"]


def _src(n, forecast=False):
    return [{"evidence_id": "e1", "url": "https://a.example/x", "forecast": forecast} for _ in range(n)]


def scatter():
    return {"id": "s2_sc", "form": "scatter", "title": "売上高と営業利益率（2024年）", "unit": "%", "caption": "c",
            "judgment": "j", "labels": ["A社", "B社", "C社", "D社"], "x_title": "売上高 2024",
            "y_title": "営業利益率 2024", "x_unit": "億円", "y_unit": "%", "x_range": [0.0, 1296.0],
            "y_range": [0.0, 16.2], "emphasis": "A社", "notes": [],
            "series": [{"name": "売上高 2024", "role": "context", "values": [1200, 800, 450, 300],
                        "basis": ["公表", "公表", "公表", "推定"], "sources": [None] * 4},
                       {"name": "営業利益率 2024", "role": "context", "values": [12.5, 8.0, 15.0, 5.5],
                        "basis": ["公表", "公表", "公表", "公表"], "sources": [None] * 4}]}


def scatter_max():
    """15 points: four clusters of near-identical points, negative values
    on both axes, long Japanese and Latin names, a dropped-count note."""
    xs = [1250000, 820000, 815000, 818000, 400000, 395000, 120000, 118000, 121000, 119500, -50000, 640000,
          1100000, 1105000, 300000]
    ys = [8.5, 5.1, 5.0, 5.15, -2.5, -2.4, 12.0, 12.1, 11.9, 12.05, -6.0, 3.0, 8.4, 8.6, 0.2]
    basis = ["公表"] * 15
    basis[3], basis[9] = "推定", "二次"
    return {"id": "s2_scm", "form": "scatter", "title": "売上高と営業利益率（2024年度、主要 15 社）", "unit": "%",
            "caption": "c", "judgment": "j", "labels": list(NAMES), "x_title": "売上高 2024",
            "y_title": "営業利益率 2024", "x_unit": "百万円", "y_unit": "%", "x_range": [-154000.0, 1354000.0],
            "y_range": [-7.45, 13.55], "emphasis": "トヨタ自動車", "notes": [DROPPED_NOTE],
            "series": [{"name": "売上高 2024", "role": "context", "values": xs, "basis": basis,
                        "sources": _src(15)},
                       {"name": "営業利益率 2024", "role": "context", "values": ys, "basis": ["公表"] * 15,
                        "sources": _src(15)}]}


def heatmap():
    return {"id": "s2_hm", "form": "heatmap", "title": "売上高（億円）", "unit": "億円", "caption": "c",
            "judgment": "j", "labels": ["2021", "2022", "2023", "2024"], "v_range": [40.0, 130.0],
            "diverging": False, "decimals": 0, "notes": [BASIS_NOTE, FORECAST_NOTE],
            "series": [
                {"name": "A社", "role": "emphasis", "values": [100, 110, None, 130],
                 "basis": ["公表", "公表", None, "推定"],
                 "sources": [{"forecast": False}, {"forecast": False}, None, {"forecast": True}]},
                {"name": "B社", "role": "context", "values": [80, 75, 70, 60], "basis": ["公表"] * 4,
                 "sources": [None] * 4},
                {"name": "C社", "role": "context", "values": [55, 58, 61, 66],
                 "basis": ["公表", "二次", "公表", "公表"], "sources": _src(4)},
                {"name": "D社", "role": "context", "values": [40, 42, 47, 52], "basis": ["公表"] * 4,
                 "sources": _src(4)}]}


def heatmap_min():
    """4 rows x 3 periods, nothing missing, nothing estimated."""
    panel = heatmap()
    panel.update(id="s2_hm43", labels=["2021", "2022", "2023"], notes=[], v_range=[40.0, 120.0])
    for s in panel["series"]:
        for key in ("values", "basis", "sources"):
            s[key] = s[key][:3]
    panel["series"][0].update(values=[100, 110, 120], basis=["公表"] * 3, sources=_src(3))
    panel["series"][2]["basis"] = ["公表"] * 3
    return panel


def heatmap_max(top=1250000.0, decimals=0):
    """12 rows x 24 quarters: large numbers, three gaps in one row, four
    estimated values in another, the last two quarters forecast."""
    rows = []
    for i, name in enumerate(NAMES[:12]):
        base = top / (1 + i * 0.45)
        values = [round(base * (0.55 + 0.45 * q / 23) * (1 + 0.04 * math.sin(q + i)), decimals) for q in range(24)]
        if decimals == 0:
            values = [int(v) for v in values]
        basis = ["公表"] * 24
        sources = [{"forecast": q >= 22} for q in range(24)]
        if i == 4:
            for q in (3, 4, 10):
                values[q] = basis[q] = sources[q] = None
        if i == 2:
            basis[20:] = ["推定"] * 4
        rows.append({"name": name, "role": "emphasis" if i == 0 else "context", "values": values,
                     "basis": basis, "sources": sources})
    if decimals == 0:
        rows[0]["values"][21] = 1250000
    numbers = [v for s in rows for v in s["values"] if v is not None]
    return {"id": f"s2_hmm{decimals}", "form": "heatmap", "title": "四半期売上高（百万円）", "unit": "百万円",
            "caption": "c", "judgment": "j", "labels": [f"{2019 + q // 4}Q{q % 4 + 1}" for q in range(24)],
            "v_range": [float(min(numbers)), float(max(numbers))], "diverging": False, "decimals": decimals,
            "notes": [BASIS_NOTE, FORECAST_NOTE], "series": rows}


def heatmap_div():
    """Change rates on both sides of 0: 6 rows x 5 years, one decimal."""
    table = [[0.0, 10.3, -11.1, 16.3, 2.0], [16.3, None, None, -4.6, 5.2], [-11.6, -5.5, 15.5, 11.0, -7.8],
             [6.5, -8.2, -17.5, 14.1, 17.5], [-3.3, 16.8, 4.2, -5.9, 17.0], [14.8, -3.0, -1.2, -7.0, 6.1]]
    rows = []
    for i, values in enumerate(table):
        basis = [None if v is None else "公表" for v in values]
        if i == 3:
            basis[1] = "導出"
        rows.append({"name": f"{'ABCDEF'[i]}社", "role": "emphasis" if i == 2 else "context", "values": values,
                     "basis": basis,
                     "sources": [None if v is None else {"forecast": j == 4} for j, v in enumerate(values)]})
    return {"id": "s2_hmd", "form": "heatmap", "title": "営業利益の前年比（%）", "unit": "%", "caption": "c",
            "judgment": "j", "labels": ["2020", "2021", "2022", "2023", "2024"], "v_range": [-17.5, 17.5],
            "diverging": True, "decimals": 1, "notes": [BASIS_NOTE, FORECAST_NOTE], "series": rows}


EXAMPLES = {"scatter": scatter, "heatmap": heatmap}
LIMITS = {"scatter_max": scatter_max, "heatmap_min": heatmap_min, "heatmap_max": heatmap_max,
          "heatmap_max_decimals": lambda: heatmap_max(95.0, 2), "heatmap_div": heatmap_div}


@pytest.fixture
def draw(tmp_path, monkeypatch):
    """Render a panel and hand back (figure, qa, path). The figure is the
    one that was saved (caught at savefig; pyplot closes it afterwards,
    its artists stay readable)."""
    seen = []
    orig = Figure.savefig

    def spy(self, *args, **kwargs):
        seen.append(self)
        return orig(self, *args, **kwargs)
    monkeypatch.setattr(Figure, "savefig", spy)
    count = [0]

    def run(panel, style="enhanced", **kw):
        count[0] += 1
        qa = {}
        path = render_png(panel, tmp_path / f"{panel['id']}_{count[0]}.png", style=style, qa=qa, **kw)
        return seen[-1], qa, path
    return run


def _clean(qa):
    assert QA_KEYS <= set(qa)
    assert qa["spill"] == []
    assert qa["label_overlaps"] == 0 and qa["tick_overlaps"] == 0
    assert qa["label_on_title"] == 0 and qa["label_on_ticks"] == 0


def _squeeze(text):
    return text.replace("\n", "").replace(" ", "")


def _legend_texts(fig):
    return [t.get_text().replace("\n", "") for leg in fig.legends for t in leg.get_texts()]


def _box(fig, artist):
    return artist.get_window_extent(renderer=fig._get_renderer())


def _luminance(color):
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(color)]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _contrast(a, b):
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


# --- scatter helpers -------------------------------------------------------

def _points(ax):
    """The drawn markers as (x, y, face colour, edge colour)."""
    return [(float(ln.get_xdata()[0]), float(ln.get_ydata()[0]), to_hex(ln.get_markerfacecolor()),
             to_hex(ln.get_markeredgecolor()))
            for ln in ax.lines if ln.get_linestyle() == "None" and ln.get_marker() == "o"]


def _leaders(ax):
    """The thin lines that tie a moved name to its point."""
    return [ln for ln in ax.lines if ln.get_gid() == RP._LEADER_GID]


def _names(ax, panel):
    """The entity labels (the two axis titles follow them)."""
    return ax.texts[:len(panel["labels"])]


# --- heatmap helpers -------------------------------------------------------

def _cells(ax):
    """{(row, column): face colour} of the unit cells."""
    out = {}
    for p in ax.patches:
        if abs(p.get_width() - 1) < 1e-9 and abs(p.get_height() - 1) < 1e-9:
            x, y = p.get_xy()
            out[(round(y + 0.5), round(x + 0.5))] = to_hex(p.get_facecolor())
    return out


def _frames(ax):
    """Dashed forecast frames as a sorted list of (row, column)."""
    out = set()
    for p in ax.patches:
        if not p.get_fill():
            x, y = p.get_xy()
            out.add((round(y + p.get_height() / 2), round(x + p.get_width() / 2)))
    return sorted(out)


def _cell_texts(ax):
    return {(round(t.get_position()[1]), round(t.get_position()[0])): t for t in ax.texts}


def _expected(panel, i, j):
    v = panel["series"][i]["values"][j]
    if v is None:
        return "–"
    text = _rounded(v, panel["decimals"])
    return text if panel["series"][i]["basis"][j] == "公表" else f"({text})"


def _rounded(v, decimals):
    """The rule both renderers share: half away from zero on the number's
    shortest decimal form, no minus sign on a zero."""
    q = Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    return f"{abs(q) if q == 0 else q:,f}"


def _attached(fig, panel):
    """Per name: (is it at least as near to its own point as to any other,
    has it a leader line that starts at its own point)."""
    ax = fig.axes[0]
    pts = ax.transData.transform(list(zip(panel["series"][0]["values"], panel["series"][1]["values"])))
    leaders = [ax.transData.transform(list(zip(ln.get_xdata(), ln.get_ydata()))) for ln in _leaders(ax)]
    out = []
    for j, t in enumerate(_names(ax, panel)):
        b = _box(fig, t)
        dist = [math.hypot(max(b.x0 - x, 0, x - b.x1), max(b.y0 - y, 0, y - b.y1)) for x, y in pts]
        tied = False
        for (sx, sy), (ex, ey) in leaders:
            # (it starts at the marker's edge of its own point and ends at the name)
            at_point = math.hypot(sx - pts[j][0], sy - pts[j][1]) <= 8 * fig.dpi / 72.0
            at_name = b.x0 - 2 <= ex <= b.x1 + 2 and b.y0 - 2 <= ey <= b.y1 + 2
            tied = tied or (at_point and at_name)
        out.append((dist[j] <= min(dist) + 0.5, tied))
    return out


def scatter_line():
    """The review's case: 13 points on a rising line, short and long names."""
    names = ["Z", "SUBARU", "現代自動車", "BYD", "日産自動車", "Volkswagen AG", "X Corp", "いすゞ自動車", "トヨタ自動車",
             "ソニーグループ", "Tesla", "International Business Machines Corporation",
             "ダイハツ工業株式会社（トヨタグループ）"]
    panel = scatter()
    panel.update(id="s2_line", labels=names, emphasis="現代自動車", x_range=[152000.0, 848000.0],
                 y_range=[4.136, 16.664], x_unit="百万円")
    panel["series"][0].update(values=[200000 + 50000 * i for i in range(13)], basis=["公表"] * 13,
                              sources=[None] * 13)
    panel["series"][1].update(values=[round(5.0 + 0.9 * i, 1) for i in range(13)], basis=["公表"] * 13,
                              sources=[None] * 13)
    return panel


def scatter_random(seed):
    """4-15 points: spread out, in clusters, on a line or on a grid."""
    r = random.Random(seed)
    n = r.randint(4, 15)
    labels = r.sample(NAMES + ["A社", "B社", "Z", "X Corp", "ソニーグループ", "Very Long Company Name Holdings"], n)
    mode = ("uniform", "cluster", "line", "grid")[seed % 4]
    if mode == "uniform":
        xs, ys = [r.uniform(0, 100) for _ in range(n)], [r.uniform(-20, 40) for _ in range(n)]
    elif mode == "cluster":
        centres = [(r.uniform(10, 90), r.uniform(-10, 30)) for _ in range(r.randint(1, 3))]
        picks = [r.choice(centres) for _ in range(n)]
        xs, ys = [cx + r.gauss(0, 3) for cx, _cy in picks], [cy + r.gauss(0, 1.5) for _cx, cy in picks]
    elif mode == "line":
        sign = r.choice([1, -1])
        xs, ys = [10 + 80 * i / (n - 1) for i in range(n)], [sign * (5 + 2 * i) + r.gauss(0, 0.5) for i in range(n)]
    else:
        xs, ys = [20 * (i % 4) + r.uniform(0, 2) for i in range(n)], [10 * (i // 4) + r.uniform(0, 1) for i in range(n)]
    xs, ys = [round(v, 2) for v in xs], [round(v, 2) for v in ys]

    def padded(values):
        lo, hi = min(values), max(values)
        pad = 0.08 * ((hi - lo) or 1.0)
        return [lo - pad, hi + pad]
    panel = scatter()
    panel.update(id=f"s2_r{seed}", labels=labels, emphasis=r.choice([None, labels[0]]), x_range=padded(xs),
                 y_range=padded(ys))
    panel["series"][0].update(values=xs, basis=["公表"] * n, sources=[None] * n)
    panel["series"][1].update(values=ys, basis=["公表"] * n, sources=[None] * n)
    return panel


class TestBothFormsDraw:
    @pytest.mark.parametrize("form", list(EXAMPLES))
    @pytest.mark.parametrize("embed", [True, False])
    def test_the_contract_example(self, draw, form, embed):
        panel = EXAMPLES[form]()
        before = copy.deepcopy(panel)
        fig, qa, path = draw(panel, embed_text=embed)
        assert panel == before                       # the panel is only read
        with Image.open(path) as im:
            assert im.width == 1100 and 400 <= im.height <= 2100
            assert (im.width, im.height) == tuple(qa["size_px"])
        assert path.stat().st_size > 5000
        _clean(qa)
        title = [t.get_text() for t in fig.texts if t.get_text() == panel["title"]]
        assert bool(title) == embed

    @pytest.mark.parametrize("name", list(LIMITS))
    @pytest.mark.parametrize("embed", [True, False])
    def test_the_limits(self, draw, name, embed):
        fig, qa, path = draw(LIMITS[name](), embed_text=embed)
        with Image.open(path) as im:
            assert im.width == 1100 and im.height <= 2100
        _clean(qa)

    @pytest.mark.parametrize("form", list(EXAMPLES))
    def test_text_is_left_out_without_embed_text(self, draw, form):
        panel = dict(EXAMPLES[form](), caption="出典の説明", judgment="見るべき点の本文")
        fig, _qa, _ = draw(panel, embed_text=False)
        assert not any("出典の説明" in t.get_text() or "見るべき点" in t.get_text() for t in fig.texts)
        fig, _qa, _ = draw(panel)
        text = "".join(t.get_text() for t in fig.texts)
        assert "出典の説明" in text and "見るべき点: 見るべき点の本文" in text

    @pytest.mark.parametrize("form", list(EXAMPLES))
    def test_a_long_title_and_caption_stay_inside(self, draw, form):
        panel = dict(EXAMPLES[form](), caption="出典: 各社の決算資料および補足説明資料。" * 12,
                     title="国内の業務用空調機器市場における主要メーカー別の売上高と営業利益率の関係 2024 年度")
        fig, qa, _ = draw(panel)
        _clean(qa)
        assert qa["size_px"][1] <= 2100
        assert any("\n" in t.get_text() and _squeeze(t.get_text()) == _squeeze(panel["title"]) for t in fig.texts)

    @pytest.mark.parametrize("form", list(EXAMPLES))
    def test_the_specs_notes_are_printed_verbatim(self, draw, form):
        panel = EXAMPLES[form]()
        panel["notes"] = ["注記その一", DROPPED_NOTE]
        fig, _qa, _ = draw(panel)
        assert [t for t in _legend_texts(fig) if t in panel["notes"]] == panel["notes"]


class TestScatter:
    def test_one_marker_per_entity_at_its_two_values(self, draw):
        for panel in (scatter(), scatter_max()):
            fig, _qa, _ = draw(panel)
            ax = fig.axes[0]
            want = sorted(zip(map(float, panel["series"][0]["values"]), map(float, panel["series"][1]["values"])))
            assert sorted((x, y) for x, y, _f, _e in _points(ax)) == want
            assert len(fig.axes) == 1

    def test_both_ranges_are_exactly_as_given(self, draw):
        for panel in (scatter(), scatter_max()):
            fig, qa, _ = draw(panel)
            ax = fig.axes[0]
            assert tuple(ax.get_xlim()) == tuple(panel["x_range"])
            assert tuple(ax.get_ylim()) == tuple(panel["y_range"])
            assert tuple(qa["x_lim"]) == tuple(panel["x_range"]) and tuple(qa["y_lim"]) == tuple(panel["y_range"])
            assert tuple(qa["value_lim"]) == tuple(panel["y_range"])

    def test_every_point_is_named_once_and_in_panel_order(self, draw):
        for panel in (scatter(), scatter_max()):
            fig, _qa, _ = draw(panel)
            ax = fig.axes[0]
            names = _names(ax, panel)
            assert [_squeeze(t.get_text()) for t in names] == [_squeeze(l) for l in panel["labels"]]
            for j, t in enumerate(names):            # each label is tied to its own point
                assert tuple(t.xy) == (float(panel["series"][0]["values"][j]), float(panel["series"][1]["values"][j]))

    def test_names_are_apart_inside_the_plot_and_off_the_markers(self, draw):
        for panel in (scatter(), scatter_max()):
            fig, qa, _ = draw(panel)
            ax = fig.axes[0]
            assert qa["label_overlaps"] == 0 and qa["label_on_marks"] == 0
            plot = _box(fig, ax)
            boxes = [_box(fig, t) for t in _names(ax, panel)]
            for b in boxes:
                assert plot.x0 - 2 <= b.x0 and b.x1 <= plot.x1 + 2
                assert plot.y0 - 2 <= b.y0 and b.y1 <= plot.y1 + 2
            for i, a in enumerate(boxes):
                for b in boxes[i + 1:]:
                    assert a.x1 <= b.x0 + 1 or b.x1 <= a.x0 + 1 or a.y1 <= b.y0 + 1 or b.y1 <= a.y0 + 1

    def test_a_name_sits_nearest_to_its_own_point(self, draw):
        panel = scatter()
        fig, _qa, _ = draw(panel)
        ax = fig.axes[0]
        pts = ax.transData.transform(list(zip(panel["series"][0]["values"], panel["series"][1]["values"])))
        for j, t in enumerate(_names(ax, panel)):
            b = _box(fig, t)
            dist = [math.hypot(max(b.x0 - x, 0, x - b.x1), max(b.y0 - y, 0, y - b.y1)) for x, y in pts]
            assert dist.index(min(dist)) == j

    def test_every_name_reads_as_its_own_points_on_a_line_of_13(self, draw):
        """(review) 'ダイハツ…' sat beside the Tesla point and the top-right
        point looked unnamed."""
        panel = scatter_line()
        fig, qa, _ = draw(panel)
        _clean(qa)
        assert qa["label_misattached"] == 0 and qa["label_on_marks"] == 0
        assert qa["label_leaders"] == len(_leaders(fig.axes[0]))
        for j, (own, tied) in enumerate(_attached(fig, panel)):
            assert own or tied, panel["labels"][j]

    @pytest.mark.parametrize("seed", range(24))
    def test_every_name_is_attached_in_random_panels(self, draw, seed):
        panel = scatter_random(seed)
        fig, qa, _ = draw(panel, embed_text=False)
        _clean(qa)
        assert qa["label_misattached"] == 0 and qa["label_on_marks"] == 0
        assert qa["label_leaders"] == len(_leaders(fig.axes[0]))
        for j, (own, tied) in enumerate(_attached(fig, panel)):
            assert own or tied, panel["labels"][j]

    def test_a_name_with_no_place_beside_its_point_gets_a_leader(self, draw):
        panel = scatter_max()
        panel["series"][0]["values"] = [500000] * 15
        panel["series"][1]["values"] = [5.0] * 15
        panel.update(x_range=[0.0, 1000000.0], y_range=[0.0, 10.0])
        fig, qa, _ = draw(panel)
        ax = fig.axes[0]
        assert 1 <= qa["label_leaders"] == len(_leaders(ax)) < 15 and qa["label_misattached"] == 0
        for ln in _leaders(ax):                      # thin, grey, a single straight stroke
            assert len(ln.get_xdata()) == 2 and ln.get_linewidth() <= 0.8 and ln.get_linestyle() == "-"
        assert tuple(ax.get_xlim()) == (0.0, 1000000.0) and tuple(ax.get_ylim()) == (0.0, 10.0)
        # the plain example needs none
        fig, qa, _ = draw(scatter())
        assert qa["label_leaders"] == 0 and _leaders(fig.axes[0]) == [] and qa["label_misattached"] == 0

    def test_identical_points_still_get_separate_names(self, draw):
        panel = scatter_max()
        panel["series"][0]["values"] = [500000] * 15
        panel["series"][1]["values"] = [5.0] * 15
        panel.update(x_range=[0.0, 1000000.0], y_range=[0.0, 10.0])
        fig, qa, _ = draw(panel)
        _clean(qa)
        assert len(_points(fig.axes[0])) == 15
        assert len({(round(_box(fig, t).x0), round(_box(fig, t).y0)) for t in _names(fig.axes[0], panel)}) == 15

    def test_the_emphasised_entity_takes_the_emphasis_colour(self, draw):
        panel = scatter()
        fig, _qa, _ = draw(panel)
        colours = {(x, y): edge for x, y, _f, edge in _points(fig.axes[0])}
        assert colours[(1200.0, 12.5)] == RP.ROLE["emphasis"].lower()
        assert {c for p, c in colours.items() if p != (1200.0, 12.5)} == {RP.ROLE["context"].lower()}

    @pytest.mark.parametrize("emphasis", [None, "Z社"])
    def test_without_an_emphasis_every_point_is_the_first_category_colour(self, draw, emphasis):
        fig, _qa, _ = draw(dict(scatter(), emphasis=emphasis))
        assert {edge for _x, _y, _f, edge in _points(fig.axes[0])} == {RP.CAT[0].lower()}

    def test_a_point_is_hollow_when_either_value_is_not_published(self, draw):
        panel = scatter()                            # D社: x 推定
        panel["series"][1]["basis"][1] = "二次"       # B社: y 二次
        fig, _qa, _ = draw(panel)
        hollow = sorted((x, y) for x, y, face, edge in _points(fig.axes[0]) if face == "#ffffff" != edge)
        assert hollow == [(300.0, 5.5), (800.0, 8.0)]
        assert RP.HOLLOW_NOTE in _legend_texts(fig)

    def test_no_hollow_note_when_everything_is_published(self, draw):
        panel = scatter()
        panel["series"][0]["basis"] = ["公表"] * 4
        fig, _qa, _ = draw(panel)
        assert not any(face == "#ffffff" for _x, _y, face, _e in _points(fig.axes[0]))
        assert fig.legends == []

    def test_a_forecast_point_is_hollow_with_the_forecast_note(self, draw):
        panel = scatter()
        panel["series"][0].update(basis=["公表"] * 4, sources=[{"forecast": j == 2} for j in range(4)])
        fig, _qa, _ = draw(panel)
        assert [(x, y) for x, y, face, _e in _points(fig.axes[0]) if face == "#ffffff"] == [(450.0, 15.0)]
        assert _legend_texts(fig) == [RP.FORECAST_NOTE]

    def test_nothing_is_computed_no_line_and_no_series_legend(self, draw):
        for panel in (scatter(), scatter_max()):
            fig, _qa, _ = draw(panel)
            ax = fig.axes[0]
            # the only lines are the zero lines of a range that crosses 0
            lines = [ln for ln in ax.lines if ln.get_linestyle() != "None" and ln not in _leaders(ax)]
            crossing = sum(1 for lo, hi in (panel["x_range"], panel["y_range"]) if lo < 0 < hi)
            assert len(lines) == crossing
            assert all(to_hex(ln.get_color()) == "#b9b8b1" for ln in lines)
            assert not ax.collections and not ax.patches
            series_names = {s["name"] for s in panel["series"]}
            assert not series_names & set(_legend_texts(fig))

    def test_axis_titles_carry_the_measure_and_its_unit(self, draw):
        panel = scatter()
        fig, _qa, _ = draw(panel, embed_text=False)
        titles = [t.get_text() for t in fig.axes[0].texts[len(panel["labels"]):]]
        assert sorted(titles) == sorted(["売上高 2024（億円）", "営業利益率 2024（%）"])
        ax = fig.axes[0]
        plot = _box(fig, ax)
        by_text = {t.get_text(): _box(fig, t) for t in ax.texts[len(panel["labels"]):]}
        assert by_text["営業利益率 2024（%）"].y0 >= plot.y1 - 1      # above the plot
        assert by_text["売上高 2024（億円）"].y1 <= plot.y0 + 1        # under the axis
        fig, _qa, _ = draw(dict(panel, x_unit="", y_unit="", unit=""), embed_text=False)
        assert sorted(t.get_text() for t in fig.axes[0].texts[4:]) == sorted(["売上高 2024", "営業利益率 2024"])

    def test_both_axes_have_a_grid_and_plain_tick_numbers(self, draw):
        fig, qa, _ = draw(scatter_max())
        ax = fig.axes[0]
        assert any(g.get_visible() for g in ax.get_xgridlines()) and any(g.get_visible() for g in ax.get_ygridlines())
        ticks = [t.get_text() for t in ax.get_xticklabels() if t.get_text()]
        assert all(re.fullmatch(r"-?\d{1,3}(,\d{3})*", t) for t in ticks) and any("," in t for t in ticks)
        assert qa["tick_overlaps"] == 0

    def test_long_names_are_wrapped_with_latin_words_kept(self, draw):
        panel = scatter_max()
        fig, _qa, _ = draw(panel)
        words = {w for name in panel["labels"] for w in name.split()}
        wrapped = 0
        for t in _names(fig.axes[0], panel):
            wrapped += "\n" in t.get_text()
            for line in t.get_text().split("\n"):
                for w in line.split():
                    assert w in words or not any(c.isalpha() and c.isascii() for c in w), (w, t.get_text())
        assert wrapped >= 1


class TestHeatmap:
    @pytest.mark.parametrize("name", ["heatmap", "heatmap_min", "heatmap_max", "heatmap_max_decimals",
                                      "heatmap_div"])
    def test_one_cell_per_row_and_period_and_every_cell_prints_its_number(self, draw, name):
        panel = dict(EXAMPLES, **LIMITS)[name]()
        fig, qa, _ = draw(panel)
        ax = fig.axes[0]
        rows, cols = len(panel["series"]), len(panel["labels"])
        cells, texts = _cells(ax), _cell_texts(ax)
        assert set(cells) == set(texts) == {(i, j) for i in range(rows) for j in range(cols)}
        assert len(ax.texts) == rows * cols          # nothing else: no totals, no averages
        for (i, j), t in texts.items():
            assert t.get_text() == _expected(panel, i, j), (i, j)
        filled = sum(1 for s in panel["series"] for v in s["values"] if v is not None)
        assert qa["cells"] == filled and qa["cell_decimals"] == panel["decimals"]
        assert tuple(qa["value_lim"]) == tuple(panel["v_range"])

    def test_rows_run_top_to_bottom_and_periods_left_to_right(self, draw):
        for panel in (heatmap(), heatmap_max()):
            fig, _qa, _ = draw(panel)
            ax = fig.axes[0]
            assert [_squeeze(t.get_text()) for t in ax.get_yticklabels()] == \
                [_squeeze(s["name"]) for s in panel["series"]]
            assert [t.get_text() for t in ax.get_xticklabels()] == panel["labels"]
            assert ax.get_ylim()[0] > ax.get_ylim()[1]            # the first row is at the top
            assert ax.get_xlim()[0] < ax.get_xlim()[1]
            first, last = _box(fig, ax.get_yticklabels()[0]), _box(fig, ax.get_yticklabels()[-1])
            assert first.y0 > last.y1
            assert all(_box(fig, t).x1 <= _box(fig, ax).x0 + 1 for t in ax.get_yticklabels())   # names at the left

    def test_a_gap_stays_uncoloured_with_a_dash(self, draw):
        panel = heatmap()
        fig, _qa, _ = draw(panel)
        ax = fig.axes[0]
        assert _cells(ax)[(0, 2)] == "#ffffff" and _cell_texts(ax)[(0, 2)].get_text() == "–"
        assert sum(1 for c in _cells(ax).values() if c == "#ffffff") == 1
        panel = heatmap_max()
        fig, _qa, _ = draw(panel)
        gaps = sorted(k for k, t in _cell_texts(fig.axes[0]).items() if t.get_text() == "–")
        assert gaps == [(4, 3), (4, 4), (4, 10)]
        assert all(_cells(fig.axes[0])[k] == "#ffffff" for k in gaps)

    def test_one_scale_light_to_dark_over_v_range(self, draw):
        panel = heatmap()
        fig, _qa, _ = draw(panel)
        cells = _cells(fig.axes[0])
        pairs = sorted((v, _luminance(cells[(i, j)])) for i, s in enumerate(panel["series"])
                       for j, v in enumerate(s["values"]) if v is not None)
        for (v0, l0), (v1, l1) in zip(pairs, pairs[1:]):
            assert l1 < l0 if v1 > v0 else l1 == l0, (v0, v1)
        assert cells[(3, 0)] == RP._HEAT_SEQ[0] and cells[(0, 3)] == RP._HEAT_SEQ[-1]
        # one hue: blue is the strongest channel on every filled cell
        for (i, j), c in cells.items():
            if panel["series"][i]["values"][j] is not None:
                r, g, b = to_rgb(c)
                assert b >= g >= r

    def test_the_same_value_has_the_same_colour_in_every_row(self, draw):
        panel = heatmap()
        panel["series"][1]["values"] = [100, 75, 70, 52]
        fig, _qa, _ = draw(panel)
        cells = _cells(fig.axes[0])
        assert cells[(0, 0)] == cells[(1, 0)] and cells[(1, 3)] == cells[(3, 3)]

    def test_a_flat_table_still_draws(self, draw):
        panel = heatmap_min()
        for s in panel["series"]:
            s["values"] = [50, 50, 50]
        panel["v_range"] = [50.0, 50.0]
        fig, qa, _ = draw(panel)
        _clean(qa)
        assert len(set(_cells(fig.axes[0]).values())) == 1

    def test_diverging_is_two_hues_around_a_white_zero(self, draw):
        panel = heatmap_div()
        fig, _qa, _ = draw(panel)
        cells = _cells(fig.axes[0])
        assert cells[(0, 0)] == "#ffffff"                         # 0.0 is white … and still prints '0.0'
        assert _cell_texts(fig.axes[0])[(0, 0)].get_text() == "0.0"
        for i, s in enumerate(panel["series"]):
            for j, v in enumerate(s["values"]):
                if v:
                    r, _g, b = to_rgb(cells[(i, j)])
                    assert (b > r) if v > 0 else (r > b), (i, j, v)
        assert cells[(3, 4)] == RP._HEAT_POS[-1] and cells[(3, 2)] == RP._HEAT_NEG[-1]     # +17.5 / -17.5
        # deeper with the distance from 0, on both sides
        for sign in (1, -1):
            side = sorted((abs(v), _luminance(cells[(i, j)])) for i, s in enumerate(panel["series"])
                          for j, v in enumerate(s["values"]) if v and v * sign > 0)
            assert all(b[1] <= a[1] for a, b in zip(side, side[1:]))

    def test_diverging_depth_is_measured_from_zero_on_one_scale(self, draw):
        """v_range -5 … 20: -5 is a quarter as deep as 20, not the darkest red."""
        panel = heatmap_min()
        panel["series"][0]["values"] = [-5.0, 5.0, 20.0]
        for s in panel["series"][1:]:
            s["values"] = [1.0, 2.0, 3.0]
        panel.update(v_range=[-5.0, 20.0], diverging=True, decimals=1)
        fig, qa, _ = draw(panel)
        _clean(qa)
        cells = _cells(fig.axes[0])
        assert cells[(0, 2)] == RP._HEAT_POS[-1]
        assert abs(_luminance(cells[(0, 0)]) - _luminance(cells[(0, 1)])) < 0.12
        assert _luminance(cells[(0, 0)]) > 0.3 > _luminance(cells[(0, 2)])

    @pytest.mark.parametrize("name", ["heatmap", "heatmap_max", "heatmap_div"])
    def test_the_number_is_readable_on_its_cell(self, draw, name):
        panel = dict(EXAMPLES, **LIMITS)[name]()
        fig, _qa, _ = draw(panel)
        ax = fig.axes[0]
        cells = _cells(ax)
        colours = set()
        for key, t in _cell_texts(ax).items():
            if t.get_text() == "–":
                continue
            ink = to_hex(t.get_color())
            assert _contrast(ink, cells[key]) >= 4.5, key
            other = "#000000" if ink == "#ffffff" else "#ffffff"
            assert _contrast(ink, cells[key]) >= _contrast(other, cells[key]), key
            colours.add(ink)
        assert colours == {"#ffffff", "#000000"}                  # white on the dark cells, black on the light

    @pytest.mark.parametrize("diverging", [False, True])
    def test_the_ink_is_the_one_with_the_higher_contrast_over_the_whole_scale(self, diverging):
        """(review) white on the mid tones was hard to read."""
        lo, hi = (-100.0, 100.0) if diverging else (0.0, 100.0)
        inks = set()
        for k in range(201):
            v = lo + (hi - lo) * k / 200
            rgb = RP._heat_color(v, lo, hi, diverging)
            ink = RP._heat_ink(rgb)
            other = "#000000" if ink == "#ffffff" else "#ffffff"
            assert _contrast(ink, rgb) >= 4.5 and _contrast(ink, rgb) >= _contrast(other, rgb) - 1e-9, v
            inks.add(ink)
        assert inks == {"#ffffff", "#000000"}

    def test_the_colour_stops_are_those_of_the_html_page(self):
        js = (Path(RP.__file__).parent / "prelude_forms.js").read_text(encoding="utf-8")
        m = re.search(r"const HEAT = \{ seq: \[(.*?)\], pos: \[(.*?)\], neg: \[(.*?)\] \}", js)
        assert m, "HEAT is not where the PNG renderer's stops were copied from"
        seq, pos, neg = (tuple(re.findall(r"#[0-9a-f]{6}", part)) for part in m.groups())
        assert (RP._HEAT_SEQ, RP._HEAT_POS, RP._HEAT_NEG) == (seq, pos, neg)
        assert len(pos) == len(neg) == 3             # a saturated middle stop on each side
        # a colour is a whole 0-255 step per channel, as the page rounds it
        for v in (-80.0, -33.3, 12.5, 50.0, 77.7):
            assert all(abs(c * 255 - round(c * 255)) < 1e-9 for c in RP._heat_color(v, -100.0, 100.0, True))
        assert to_hex(RP._heat_color(50.0, -100.0, 100.0, True)) == pos[1]
        assert to_hex(RP._heat_color(-50.0, -100.0, 100.0, True)) == neg[1]

    @pytest.mark.parametrize("value,decimals,text", [
        (0.125, 2, "0.13"), (2.675, 2, "2.68"), (1.005, 2, "1.01"), (-0.004, 2, "0.00"), (-0.125, 2, "-0.13"),
        (0.5, 0, "1"), (2.5, 0, "3"), (-2.5, 0, "-3"), (-0.4, 0, "0"), (1249999.5, 0, "1,250,000"),
        (1234.565, 2, "1,234.57"), (12.0, 1, "12.0"), (130, 0, "130"),
    ])
    def test_numbers_round_half_away_from_zero_as_the_html_page_does(self, draw, value, decimals, text):
        assert RP._heat_text(value, decimals, True) == text == _rounded(value, decimals)
        assert RP._heat_text(value, decimals, False) == f"({text})"
        panel = heatmap_min()
        panel["series"][0]["values"][1] = value
        numbers = [v for s in panel["series"] for v in s["values"]]
        panel.update(decimals=decimals, v_range=[float(min(numbers)), float(max(value, 120))])
        fig, _qa, _ = draw(panel, embed_text=False)
        assert _cell_texts(fig.axes[0])[(0, 1)].get_text() == text

    def test_the_scale_ends_are_rounded_the_same_way(self, draw):
        panel = heatmap_min()
        panel["series"][0]["values"] = [-0.004, 2.675, 0.125]
        for s in panel["series"][1:]:
            s["values"] = [1.0, 1.5, 2.0]
        panel.update(decimals=2, v_range=[-0.004, 2.675], diverging=True)
        fig, _qa, _ = draw(panel, embed_text=False)
        assert [t.get_text() for t in fig.axes[1].texts][:2] == ["0.00", "2.68（億円）"]

    def test_values_that_are_not_published_are_in_parentheses(self, draw):
        fig, _qa, _ = draw(heatmap())
        texts = {k: t.get_text() for k, t in _cell_texts(fig.axes[0]).items()}
        assert texts[(0, 3)] == "(130)" and texts[(2, 1)] == "(58)"
        assert sorted(k for k, v in texts.items() if v.startswith("(")) == [(0, 3), (2, 1)]

    def test_forecast_cells_get_a_dashed_frame(self, draw):
        fig, _qa, _ = draw(heatmap())
        assert _frames(fig.axes[0]) == [(0, 3)]
        fig, _qa, _ = draw(heatmap_max())
        assert _frames(fig.axes[0]) == sorted((i, q) for i in range(12) for q in (22, 23))
        dashed = [p for p in fig.axes[0].patches if not p.get_fill() and p.get_linestyle() not in ("-", "solid")]
        assert len(dashed) == 24
        fig, _qa, _ = draw(heatmap_min())
        assert _frames(fig.axes[0]) == []

    def test_a_frame_stays_inside_its_cell(self, draw):
        for panel in (heatmap(), heatmap_max()):
            fig, _qa, _ = draw(panel)
            for p in fig.axes[0].patches:
                if not p.get_fill():
                    x, y = p.get_xy()
                    cx, cy = round(x + p.get_width() / 2), round(y + p.get_height() / 2)
                    assert cx - 0.5 < x and x + p.get_width() < cx + 0.5
                    assert cy - 0.5 < y and y + p.get_height() < cy + 0.5

    def test_the_renderer_adds_no_notes_of_its_own(self, draw):
        panel = heatmap()
        fig, _qa, _ = draw(panel)
        assert _legend_texts(fig) == [BASIS_NOTE, FORECAST_NOTE]
        fig, _qa, _ = draw(dict(panel, notes=[]))
        assert fig.legends == []

    def test_the_colour_scale_names_both_ends_and_the_unit(self, draw):
        panel = heatmap()
        fig, _qa, _ = draw(panel)
        assert len(fig.axes) == 2
        scale = fig.axes[1]
        assert [t.get_text() for t in scale.texts] == ["40", "130（億円）"]
        assert len(scale.images) == 1
        main, bar = _box(fig, fig.axes[0]), _box(fig, scale)
        assert bar.y0 >= main.y1 and bar.width < main.width / 2          # compact, above the grid
        fig, _qa, _ = draw(heatmap_max())
        assert [t.get_text() for t in fig.axes[1].texts][1].startswith("1,25") and \
            fig.axes[1].texts[1].get_text().endswith("（百万円）")
        fig, _qa, _ = draw(heatmap_div())
        assert [t.get_text() for t in fig.axes[1].texts] == ["-17.5", "17.5（%）", "0"]
        fig, _qa, _ = draw(dict(heatmap(), unit=""))
        assert [t.get_text() for t in fig.axes[1].texts] == ["40", "130"]

    def test_the_emphasised_row_name_stands_out(self, draw):
        fig, _qa, _ = draw(heatmap())
        ticks = fig.axes[0].get_yticklabels()
        bold = [t.get_fontweight() in ("bold", 700) or bool(t.get_path_effects()) for t in ticks]
        assert bold == [True, False, False, False]
        assert to_hex(ticks[0].get_color()) == "#0b0b0b" != to_hex(ticks[1].get_color())

    def test_large_numbers_keep_their_separators_and_decimals_their_digits(self, draw):
        panel = heatmap_max()
        fig, qa, _ = draw(panel)
        texts = [t.get_text() for t in fig.axes[0].texts]
        assert "1,250,000" in texts and qa["cell_decimals"] == 0
        panel = heatmap_max(95.0, 2)
        fig, qa, _ = draw(panel)
        numbers = [t.get_text().strip("()") for t in fig.axes[0].texts if t.get_text() != "–"]
        assert len(numbers) == 12 * 24 - 3
        assert all(len(n.split(".")[1]) == 2 for n in numbers) and qa["cell_decimals"] == 2

    @pytest.mark.parametrize("panel", [heatmap_max(), heatmap_max(95.0, 2), heatmap(), heatmap_div()],
                             ids=["12x24", "12x24_decimals", "example", "diverging"])
    def test_every_number_fits_its_cell_in_one_type_size(self, draw, panel):
        fig, qa, _ = draw(panel)
        ax = fig.axes[0]
        filled = [t for t in ax.texts if t.get_text() != "–"]
        assert {t.get_fontsize() for t in filled} == {qa["cell_font"]} and qa["cell_font"] >= 5
        assert {t.get_rotation() for t in filled} == {float(qa["cell_rotation"])}
        for t in ax.texts:
            b = _box(fig, t)
            x, y = t.get_position()
            (x0, y0), (x1, y1) = sorted(ax.transData.transform([(x - 0.5, y - 0.5), (x + 0.5, y + 0.5)]).tolist())
            y0, y1 = sorted((y0, y1))
            assert x0 - 1 <= b.x0 and b.x1 <= x1 + 1 and y0 - 1 <= b.y0 and b.y1 <= y1 + 1, t.get_text()

    def test_period_labels_do_not_run_together_at_24_columns(self, draw):
        fig, qa, _ = draw(heatmap_max())
        ax = fig.axes[0]
        assert qa["tick_overlaps"] == 0
        boxes = [_box(fig, t) for t in ax.get_xticklabels()]
        assert len(boxes) == 24                      # every period is labelled
        assert all(b.x0 > a.x1 for a, b in zip(boxes, boxes[1:]))
        assert all(b.y1 <= _box(fig, ax).y0 + 1 for b in boxes)       # under the grid

    def test_long_row_names_wrap_and_keep_the_grid_wide(self, draw):
        panel = heatmap_min()
        panel["series"][0]["name"] = "国内の業務用空調機器市場における主要メーカー（A社グループ連結）"
        panel["series"][1]["name"] = "International Business Machines Corporation"
        fig, qa, _ = draw(panel)
        _clean(qa)
        ax = fig.axes[0]
        ticks = ax.get_yticklabels()
        assert "\n" in ticks[0].get_text() and "\n" in ticks[1].get_text()
        assert set(ticks[1].get_text().split()) == set(panel["series"][1]["name"].split())    # words kept whole
        boxes = [_box(fig, t) for t in ticks]
        assert all(a.y0 >= b.y1 for a, b in zip(boxes, boxes[1:]))     # names do not run into each other
        assert _box(fig, ax).width >= 0.6 * fig.bbox.width


class TestRefusal:
    @pytest.mark.parametrize("form", list(EXAMPLES))
    def test_classic_refuses_the_new_forms(self, tmp_path, form):
        for style in ("classic", "no-such-style"):
            with pytest.raises(ValueError, match="描画できません"):
                render_png(EXAMPLES[form](), tmp_path / "c.png", style=style)
        assert not (tmp_path / "c.png").exists()

    def test_the_form_tuples(self):
        assert RP._STAGE2_FORMS == ("scatter", "heatmap")
        assert RP._NEW_FORMS[:6] == RP._STAGE1_FORMS + RP._STAGE2_FORMS      # (stage 3 adds its own after them)
        assert set(RP._STAGE1_FORMS) == {"donut", "slope", "ridge", "line_period"}
        assert RP._DRAWN_FORMS == ("bar", "hbar", "stacked_bar", "stacked_hbar", "line_xy")

    @pytest.mark.parametrize("form,change", [
        ("scatter", lambda p: p["series"].pop()),
        ("scatter", lambda p: p["series"].append(copy.deepcopy(p["series"][0]))),
        ("scatter", lambda p: p["series"][0]["values"].__setitem__(1, None)),
        ("scatter", lambda p: p["series"][1]["values"].__setitem__(1, "8.0")),
        ("scatter", lambda p: p["series"][1]["values"].pop()),
        ("scatter", lambda p: p["series"][1]["basis"].pop()),
        ("scatter", lambda p: p.pop("x_range")),
        ("scatter", lambda p: p.pop("y_range")),
        ("scatter", lambda p: p.update(x_range=[5.0, 5.0])),
        ("scatter", lambda p: p.update(y_range=[16.2, 0.0])),
        ("scatter", lambda p: p.update(emphasis=["A社"])),
        ("scatter", lambda p: p.update(notes="注記")),
        ("heatmap", lambda p: p.pop("v_range")),
        ("heatmap", lambda p: p.update(v_range=[130.0, 40.0])),
        ("heatmap", lambda p: p.pop("diverging")),
        ("heatmap", lambda p: p.update(diverging="no")),
        ("heatmap", lambda p: p.pop("decimals")),
        ("heatmap", lambda p: p.update(decimals=1.5)),
        ("heatmap", lambda p: p.update(decimals=-1)),
        ("heatmap", lambda p: p["series"][0]["values"].pop()),
        ("heatmap", lambda p: p["series"][0]["basis"].pop()),
        ("heatmap", lambda p: p["series"][1]["values"].__setitem__(0, "80")),
        ("heatmap", lambda p: [s.update(values=[None] * 4) for s in p["series"]]),
        ("heatmap", lambda p: p.update(labels=[])),
    ])
    def test_a_broken_contract_is_an_error_not_another_form(self, tmp_path, form, change):
        panel = EXAMPLES[form]()
        change(panel)
        with pytest.raises(ValueError, match="不正"):
            render_png(panel, tmp_path / "b.png", style="enhanced")
        assert not (tmp_path / "b.png").exists()

    def test_a_failed_panel_leaves_no_open_figure_state_behind(self, tmp_path):
        import matplotlib.pyplot as plt
        before = plt.get_fignums()
        for form in EXAMPLES:
            panel = EXAMPLES[form]()
            panel["series"][0]["values"].pop()
            with pytest.raises(ValueError):
                render_png(panel, tmp_path / "b.png", style="enhanced")
        assert plt.get_fignums() == before
        for form in EXAMPLES:                        # the lock is free and the next chart draws
            qa = {}
            render_png(EXAMPLES[form](), tmp_path / "ok.png", style="enhanced", qa=qa)
            _clean(qa)


def _other_panels():
    """The five existing forms and the four stage-1 forms."""
    bars = {"id": "o_bar", "form": "bar", "title": "売上高（億円）", "unit": "億円", "caption": "c",
            "judgment": "j", "labels": ["A社", "B社", "C社"],
            "series": [{"name": "売上高", "role": "emphasis", "values": [30, 20, -5],
                        "basis": ["公表", "推定", "公表"], "sources": _src(3)}]}
    stack = dict(copy.deepcopy(bars), id="o_stack", form="stacked_hbar")
    stack["series"][0]["values"] = [30, 20, 5]
    line = {"id": "o_line", "form": "line_xy", "title": "推移（%）", "unit": "%", "caption": "c",
            "judgment": "j", "labels": [],
            "series": [{"name": "A", "role": "emphasis",
                        "values": [{"x": 2020.0 + i, "y": 3.0 + i} for i in range(4)],
                        "basis": ["公表"] * 4, "sources": _src(4)}]}
    donut = {"id": "s1_d", "form": "donut", "title": "国内シェア 2024（%）", "unit": "%", "caption": "c",
             "judgment": "j", "labels": ["A社", "B社", "C社", "その他"], "center": "合計 99.8%", "notes": [],
             "series": [{"name": "国内シェア", "role": "emphasis", "values": [45.2, 30.1, 14.6, 9.9],
                         "basis": ["公表", "公表", "二次", "公表"], "sources": _src(4)}]}
    slope = {"id": "s1_s", "form": "slope", "title": "売上高（億円）", "unit": "億円", "caption": "c",
             "judgment": "j", "labels": ["2020", "2024"], "notes": ["青＝上昇、赤＝下落、灰＝横ばい"],
             "series": [{"name": "A社", "role": "emphasis", "direction": "up", "values": [100, 130],
                         "basis": ["公表", "公表"], "sources": _src(2)},
                        {"name": "B社", "role": "context", "direction": "down", "values": [80, 60],
                         "basis": ["公表", "二次"], "sources": _src(2)}]}
    period = {"id": "s1_q", "form": "line_period", "title": "出荷台数（万台）", "unit": "万台", "caption": "c",
              "judgment": "j", "labels": ["2023Q1", "2023Q2", "2023Q3", "2023Q4"],
              "x": [2023.0, 2023.25, 2023.5, 2023.75], "notes": [],
              "series": [{"name": "A社", "role": "emphasis", "values": [12, 13.5, None, 15],
                          "basis": ["公表", "公表", None, "推定"], "sources": _src(4)},
                         {"name": "B社", "role": "context", "values": [9, 9.5, 10, 11], "basis": ["公表"] * 4,
                          "sources": [{"forecast": j == 3} for j in range(4)]}]}
    ridge = dict(copy.deepcopy(period), id="s1_r", form="ridge", y_range=[0.0, 18.0], fill=True)
    old = [bars, dict(copy.deepcopy(bars), id="o_hbar", form="hbar"), stack,
           dict(copy.deepcopy(stack), id="o_sbar", form="stacked_bar"), line]
    return old, [donut, slope, period, ridge]


class TestOtherFormsUntouched:
    def test_they_never_take_the_stage_2_code(self, tmp_path, monkeypatch):
        def boom(*args, **kwargs):
            raise AssertionError("another form went through the stage-2 code")
        for name in ("_draw_scatter", "_draw_heatmap", "_place_point_labels", "_heat_color", "_heat_text"):
            monkeypatch.setattr(RP, name, boom)
        old, stage1 = _other_panels()
        for panel in old + stage1:
            for style in (("classic", "enhanced") if panel in old else ("enhanced",)):
                qa = {}
                path = render_png(copy.deepcopy(panel), tmp_path / f"{style}_{panel['id']}.png", style=style, qa=qa)
                assert path.exists() and QA_KEYS <= set(qa)
                assert not {"x_lim", "cells", "cell_font"} & set(qa)

    def test_rendering_is_repeatable_around_a_stage_2_form(self, tmp_path):
        """Drawing a scatter or a heatmap leaves no state behind (rcParams,
        pyplot, font cache): every other form gives the same bytes before
        and after it."""
        old, stage1 = _other_panels()
        for panel in old + stage1:
            for style in (("classic", "enhanced") if panel in old else ("enhanced",)):
                first = render_png(copy.deepcopy(panel), tmp_path / "a.png", style=style).read_bytes()
                for build in (scatter, heatmap, heatmap_div):
                    render_png(build(), tmp_path / "n.png", style="enhanced")
                again = render_png(copy.deepcopy(panel), tmp_path / "b.png", style=style).read_bytes()
                assert first == again, (style, panel["id"])

    def test_a_stage_2_form_draws_the_same_bytes_twice(self, tmp_path):
        for build in (scatter, scatter_max, heatmap, heatmap_div):
            a = render_png(build(), tmp_path / "a.png", style="enhanced").read_bytes()
            b = render_png(build(), tmp_path / "b.png", style="enhanced").read_bytes()
            assert a == b

    def test_an_unknown_form_is_still_refused_in_both_styles(self, tmp_path):
        old, _stage1 = _other_panels()
        for style in ("classic", "enhanced"):
            with pytest.raises(ValueError, match="描画できません"):
                render_png(dict(old[0], form="bubble"), tmp_path / "x.png", style=style)
