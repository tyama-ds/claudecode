"""
Charts, stage 1 — the PNG side (enhanced only): donut, slope, line over
sub-year periods, ridge bands. The panels are built by hand from the
renderer contract (resolved panels: labels + per-series arrays with None
at gaps; direction, y_range, fill, center and notes written by the spec).
- each form draws: 1100 px wide, at most a page high, nothing cut or
  printed over something else, the layout facts are reported
- gaps are never bridged, forecasts are dashed / hollow, a value that is
  not 公表 is hollow (line) or striped (donut)
- a slope's colour follows ``direction``, never the values
- a ridge uses one scale on every band; the area is read from 0
- the spec's notes are printed verbatim under the legend
- the largest panels (6 slices, 8 slope lines, 8 bands, 72 periods) and
  long Japanese names still fit
- classic refuses the four forms; the existing forms never take the new
  code path
- review fixes: the value axis of slope / line_period prints plain numbers
  with separators (no '1e6'); a donut slice of 0 is still named; period
  labels never run together (and the layout facts count it when they do);
  a donut label never covers the ring; a Latin word is not cut in a label
No paid API, no network.
"""

import copy
import importlib
import math

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
from matplotlib.colors import to_hex  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PIL import Image  # noqa: E402

from deep_research_tool.chartkit import render_png  # noqa: E402

# (the package exports the function under the module's name)
RP = importlib.import_module("deep_research_tool.chartkit.render_png")

QA_KEYS = {"size_px", "spill", "label_overlaps", "tick_overlaps", "label_on_title", "label_on_ticks",
           "value_lim", "plot_in"}
SLOPE_NOTE = "青＝上昇、赤＝下落、灰＝横ばい"
SLOPE_XSRC_NOTE = "薄灰＝出典の異なる2時点（増減は判定しない）"
FISCAL_NOTE = "会計年度ベースの期（暦年とずれる場合あり）"


def _src(n, forecast=False):
    return [{"evidence_id": "e1", "url": "https://a.example/x", "forecast": forecast} for _ in range(n)]


def donut():
    return {"id": "s1_d", "form": "donut", "title": "国内シェア 2024（%）", "unit": "%", "caption": "c",
            "judgment": "j", "labels": ["A社", "B社", "C社", "その他"], "center": "合計 99.8%", "notes": [],
            "series": [{"name": "国内シェア 2024（単一出典）", "role": "emphasis",
                        "values": [45.2, 30.1, 14.6, 9.9], "basis": ["公表", "公表", "二次", "公表"],
                        "sources": _src(4)}]}


def slope():
    return {"id": "s1_s", "form": "slope", "title": "売上高（億円）", "unit": "億円", "caption": "c",
            "judgment": "j", "labels": ["2020", "2024"], "notes": [SLOPE_NOTE, SLOPE_XSRC_NOTE],
            "series": [
                {"name": "A社", "role": "emphasis", "direction": "up", "values": [100, 130],
                 "basis": ["公表", "公表"], "sources": _src(2)},
                {"name": "B社", "role": "context", "direction": "down", "values": [80, 60],
                 "basis": ["公表", "公表"], "sources": _src(2)},
                {"name": "C社", "role": "context", "direction": "flat", "values": [50, 51],
                 "basis": ["二次", "二次"], "sources": [{"forecast": False}, {"forecast": True}]},
                {"name": "D社", "role": "context", "direction": "mixed_source", "values": [40, 70],
                 "basis": ["公表", "二次"], "sources": _src(2)}]}


def line_period():
    return {"id": "s1_q", "form": "line_period", "title": "出荷台数（万台）", "unit": "万台", "caption": "c",
            "judgment": "j", "labels": ["2023Q1", "2023Q2", "2023Q3", "2023Q4", "2024Q1"],
            "x": [2023.0, 2023.25, 2023.5, 2023.75, 2024.0], "notes": [],
            "series": [
                {"name": "A社", "role": "emphasis", "values": [12, 13.5, None, 15, 16],
                 "basis": ["公表", "公表", None, "公表", "推定"],
                 "sources": [{"forecast": False}, {"forecast": False}, None, {"forecast": False},
                             {"forecast": True}]},
                {"name": "B社", "role": "context", "values": [9, 9.5, 10, 10.2, None],
                 "basis": ["公表", "公表", "公表", "公表", None],
                 "sources": [{"forecast": False}] * 4 + [None]}]}


def ridge():
    return {"id": "s1_r", "form": "ridge", "title": "売上高（億円）", "unit": "億円", "caption": "c",
            "judgment": "j", "labels": ["2020", "2021", "2022", "2023"],
            "x": [2020.0, 2021.0, 2022.0, 2023.0], "y_range": [0.0, 126.4], "fill": True, "notes": [],
            "series": [
                {"name": "A社", "role": "emphasis", "values": [100, 110, None, 120],
                 "basis": ["公表", "公表", None, "推定"],
                 "sources": [{"forecast": False}, {"forecast": False}, None, {"forecast": False}]},
                {"name": "B社", "role": "context", "values": [60, 65, 70, 72], "basis": ["公表"] * 4,
                 "sources": _src(4)},
                {"name": "C社", "role": "context", "values": [None, 40, 45, 50],
                 "basis": [None, "二次", "二次", "二次"], "sources": [None] + _src(3)}]}


EXAMPLES = {"donut": donut, "slope": slope, "line_period": line_period, "ridge": ridge}


def donut_max():
    names = ["産業用ロボット・自動化機器事業", "半導体製造装置", "電子部品", "ヘルスケア・ライフサイエンス機器",
             "物流", "その他"]
    return {"id": "s1_d6", "form": "donut", "title": "事業別売上構成比 2026 見通し（%）", "unit": "%",
            "caption": "c", "judgment": "j", "labels": names, "center": None, "notes": [],
            "series": [{"name": "n", "role": "emphasis", "values": [38, 22, 17, 12, 8, 3],
                        "basis": ["推定"] * 6, "sources": _src(6, True)}]}


def slope_max():
    rows = [("アルファ・ホールディングス株式会社", "up", [10.1, 12.4]), ("B社", "down", [10.3, -2.0]),
            ("C社", "flat", [10.2, 10.25]), ("ディー・インダストリーズ", "up", [9.9, 12.5]),
            ("E社", "up", [3, 12.6]), ("F社", "down", [11, 10.0]), ("G社", "flat", [10.0, 10.1]),
            ("株式会社エイチ・テクノロジーズ・ジャパン", "mixed_source", [5, 12.3])]
    return {"id": "s1_s8", "form": "slope", "title": "営業利益率（%）", "unit": "%", "caption": "c",
            "judgment": "j", "labels": ["2023Q1", "2024Q1"], "notes": [SLOPE_NOTE, FISCAL_NOTE],
            "series": [{"name": n, "role": "emphasis" if i == 2 else "context", "direction": d, "values": v,
                        "basis": ["公表", "二次" if i == 7 else "公表"], "sources": _src(2)}
                       for i, (n, d, v) in enumerate(rows)]}


def line_period_max():
    def gap(m, k):
        return (m + k) % 17 == 5
    return {"id": "s1_m72", "form": "line_period", "title": "月次販売数量（千台）", "unit": "千台",
            "caption": "c", "judgment": "j",
            "labels": [f"{2019 + m // 12}-{m % 12 + 1:02d}" for m in range(72)],
            "x": [2019 + m / 12 for m in range(72)], "notes": [FISCAL_NOTE],
            "series": [{"name": f"シリーズ{k}の長い名前（国内向け）", "role": "part",
                        "values": [None if gap(m, k) else round(20 + 8 * k + 6 * math.sin(m / 5 + k)
                                                                 + m * 0.1 * (k - 3), 1) for m in range(72)],
                        "basis": [None if gap(m, k) else ("公表" if m < 66 else "推定") for m in range(72)],
                        "sources": [None if gap(m, k) else {"forecast": m >= 69} for m in range(72)]}
                       for k in range(8)]}


def ridge_max():
    def gap(q, k):
        return q == 7 and k == 2
    return {"id": "s1_r8", "form": "ridge",
            "title": "四半期売上高の推移（主要8社、単位は百万ドル、会計年度ベース）", "unit": "百万ドル",
            "caption": "出典: 各社の四半期決算資料。" * 4,
            "judgment": "8社とも増加傾向にあるが伸びは企業によって大きく異なる",
            "labels": [f"{2019 + q // 4}Q{q % 4 + 1}" for q in range(24)],
            "x": [2019 + q / 4 for q in range(24)], "y_range": [-146.0, 1494.0], "fill": True,
            "notes": [FISCAL_NOTE],
            "series": [{"name": f"企業{k}・ホールディングス株式会社", "role": "part",
                        "values": [None if gap(q, k) else round(1200 / (k + 1) + q * (8 - k)
                                                                 - (150 if k == 7 else 0), 1)
                                   for q in range(24)],
                        "basis": [None if gap(q, k) else ("公表" if q < 22 else "推定") for q in range(24)],
                        "sources": [None if gap(q, k) else {"forecast": q >= 22} for q in range(24)]}
                       for k in range(8)]}


LARGEST = {"donut": donut_max, "slope": slope_max, "line_period": line_period_max, "ridge": ridge_max}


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


def _legend_texts(fig):
    return [t.get_text().replace("\n", "") for leg in fig.legends for t in leg.get_texts()]


def _lines(ax):
    """Drawn line segments (not the marker-only artists, not helper lines)."""
    return [ln for ln in ax.lines if ln.get_linestyle() != "None" and len(ln.get_xdata()) > 1
            and to_hex(ln.get_color()) not in ("#b9b8b1", RP.GRID.lower())]


def _markers(ax):
    return [ln for ln in ax.lines if ln.get_linestyle() == "None" and ln.get_marker() not in ("", "None", None)]


def _y_ticks(ax):
    lo, hi = ax.get_ylim()
    return [t.get_text() for loc, t in zip(ax.get_yticks(), ax.get_yticklabels()) if lo <= loc <= hi]


def _x_tick_gaps(fig, ax):
    """Horizontal space (px) between neighbouring printed x tick labels."""
    renderer = fig._get_renderer()
    boxes = [t.get_window_extent(renderer=renderer) for t in ax.get_xticklabels()
             if t.get_visible() and t.get_text()]
    assert len(boxes) > 1
    return [b.x0 - a.x1 for a, b in zip(boxes, boxes[1:])]


def _months(n, k, value=lambda m, i: round(40 + 20 * i + 10 * math.sin(m / 6 + i), 1), form="line_period"):
    panel = {"id": f"s1_{form}_{n}", "form": form, "title": "月次の推移", "unit": "千台", "caption": "c",
             "judgment": "j", "labels": [f"{2019 + m // 12}-{m % 12 + 1:02d}" for m in range(n)],
             "x": [2019 + m / 12 for m in range(n)], "notes": [],
             "series": [{"name": f"{'ABCDEFGH'[i]}社", "role": "emphasis" if i == 0 else "context",
                         "values": [value(m, i) for m in range(n)], "basis": ["公表"] * n, "sources": _src(n)}
                        for i in range(k)]}
    if form == "ridge":
        top = max(v for s in panel["series"] for v in s["values"])
        panel.update(y_range=[0.0, top * 1.3], fill=True)
    return panel


def _words_kept(fig, names):
    """Every printed label line is made of whole words of its name (no
    'Internatio / nal')."""
    words = {w for name in names for w in name.split()}
    for t in fig.axes[0].texts:
        for line in t.get_text().split("\n"):
            for w in line.split():
                assert w in words or not any(c.isalpha() and c.isascii() for c in w), (w, t.get_text())


def _nearest_to_centre(fig, text):
    """Distance (ring radii) from the donut's centre to the nearest point
    of a label's box."""
    ax = fig.axes[0]
    box = text.get_window_extent(renderer=fig._get_renderer()).transformed(ax.transData.inverted())
    dx = max(box.x0, -box.x1, 0.0)
    dy = max(box.y0, -box.y1, 0.0)
    return math.hypot(dx, dy)


LONG_LATIN = ["International Business Machines Corporation (IBM) and subsidiaries",
              "Microsoft Corporation Cloud and AI division", "Amazon Web Services Incorporated",
              "Cloud Infrastructure", "Alphabet Incorporated Google Cloud Platform", "Other vendors"]


def _hollow_points(ax):
    return sorted((float(x), float(y)) for ln in _markers(ax) if to_hex(ln.get_markerfacecolor()) == "#ffffff"
                  for x, y in zip(ln.get_xdata(), ln.get_ydata()))


class TestEachFormDraws:
    @pytest.mark.parametrize("form", list(EXAMPLES))
    @pytest.mark.parametrize("embed", [True, False])
    def test_the_contract_example(self, draw, form, embed):
        panel = EXAMPLES[form]()
        before = copy.deepcopy(panel)
        fig, qa, path = draw(panel, embed_text=embed)
        assert panel == before                       # the panel is only read (no form_rendered)
        with Image.open(path) as im:
            assert im.width == 1100 and 400 <= im.height <= 2100
            assert (im.width, im.height) == tuple(qa["size_px"])
        assert path.stat().st_size > 5000
        _clean(qa)
        assert qa["plot_in"] >= 1.9
        title = [t.get_text() for t in fig.texts if t.get_text() == panel["title"]]
        assert bool(title) == embed

    @pytest.mark.parametrize("form", list(LARGEST))
    @pytest.mark.parametrize("embed", [True, False])
    def test_the_largest_panel_with_long_names(self, draw, form, embed):
        fig, qa, path = draw(LARGEST[form](), embed_text=embed)
        with Image.open(path) as im:
            assert im.width == 1100 and im.height <= 2100
        _clean(qa)

    def test_text_is_left_out_without_embed_text(self, draw):
        panel = dict(ridge(), caption="出典の説明", judgment="見るべき点の本文")
        fig, _qa, _ = draw(panel, embed_text=False)
        assert not any("出典の説明" in t.get_text() or "見るべき点" in t.get_text() for t in fig.texts)
        fig, _qa, _ = draw(panel)
        text = "".join(t.get_text() for t in fig.texts)
        assert "出典の説明" in text and "見るべき点: 見るべき点の本文" in text

    def test_a_long_title_wraps_inside_the_image(self, draw):
        panel = dict(donut(), title="国内の業務用空調機器市場における主要メーカー別シェアの内訳 2024 年度（単位は %）")
        fig, qa, _ = draw(panel)
        _clean(qa)
        squeeze = lambda text: text.replace("\n", "").replace(" ", "")  # noqa: E731
        assert any("\n" in t.get_text() and squeeze(t.get_text()) == squeeze(panel["title"]) for t in fig.texts)


class TestDonut:
    def test_one_wedge_per_value_in_the_category_colours(self, draw):
        fig, qa, _ = draw(donut())
        ax = fig.axes[0]
        wedges = ax.patches
        assert len(wedges) == 4
        assert [to_hex(w.get_facecolor()) for w in wedges] == RP.CAT[:4]
        # exactly the given values: the ring is a full circle of them, no remainder slice
        spans = [abs(w.theta2 - w.theta1) for w in wedges]
        assert sum(spans) == pytest.approx(360, abs=1e-3)
        assert spans[0] / 360 == pytest.approx(45.2 / 99.8, abs=1e-6)
        assert qa["value_lim"] == pytest.approx((0.0, 99.8))
        labels = [t.get_text().replace("\n", "") for t in ax.texts]
        assert {"A社 45.2%", "B社 30.1%", "C社 14.6%", "その他 9.9%"} <= set(labels)   # unsigned

    def test_a_value_that_is_not_published_is_striped(self, draw):
        fig, _qa, _ = draw(donut())
        assert [w.get_hatch() for w in fig.axes[0].patches] == [None, None, "////", None]
        assert _legend_texts(fig) == [RP.STRIPE_NOTE]

    def test_a_forecast_composition_is_hollow_and_dotted(self, draw):
        fig, _qa, _ = draw(donut_max())
        wedges = fig.axes[0].patches
        assert len(wedges) == 6
        assert all(w.get_hatch() == RP.FORECAST_HATCH and to_hex(w.get_facecolor()) == "#ffffff" for w in wedges)
        assert [to_hex(w.get_edgecolor()) for w in wedges] == RP.CAT[:6]
        assert _legend_texts(fig) == [RP.FORECAST_NOTE]                  # a forecast is not also 'striped'

    def test_centre_text_only_when_given(self, draw):
        fig, _qa, _ = draw(donut())
        centre = [t for t in fig.axes[0].texts if t.get_text() == "合計 99.8%"]
        assert len(centre) == 1 and tuple(centre[0].get_position()) == (0, 0)
        fig, _qa, _ = draw(dict(donut(), center=None))
        assert len([t for t in fig.axes[0].texts if t.get_text()]) == 4  # the four slice labels only

    def test_the_ring_is_round(self, draw):
        fig, _qa, _ = draw(donut())
        ax = fig.axes[0]
        box = ax.get_window_extent()
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        assert (x1 - x0) / box.width == pytest.approx((y1 - y0) / box.height, rel=1e-6)

    def test_a_zero_slice_is_still_named(self, draw):
        # (changed by the review: the label used to be left out, so the PNG
        # dropped an item the source lists and the HTML legend names)
        panel = dict(donut(), center=None)
        panel["series"][0]["values"] = [60.0, 40.0, 0, 0.0]
        fig, qa, _ = draw(panel)
        _clean(qa)
        ax = fig.axes[0]
        assert len(ax.patches) == 4
        texts = {t.get_text(): t for t in ax.texts if t.get_text()}
        assert set(texts) == {"A社 60%", "B社 40%", "C社 0%", "その他 0%"}
        # each of the two is tied to its place on the ring by a thin line
        ties = [ln for ln in ax.lines if to_hex(ln.get_color()) == "#b9b8b1"]
        assert len(ties) == 2
        for ln in ties:
            assert math.hypot(ln.get_xdata()[0], ln.get_ydata()[0]) == pytest.approx(1.01)
        assert all(_nearest_to_centre(fig, t) > 1.0 for t in texts.values())

    def test_a_zero_slice_between_two_others(self, draw):
        panel = dict(donut(), labels=["石炭", "原子力", "再エネ", "ガス"], center=None)
        panel["series"][0]["values"] = [55, 0, 25, 20]
        fig, qa, _ = draw(panel)
        _clean(qa)
        zero = next(t for t in fig.axes[0].texts if t.get_text() == "原子力 0%")
        # at the seam between 石炭 and 再エネ (55% clockwise from the top)
        seam = math.radians(90 - 0.55 * 360)
        x, y = zero.get_position()
        assert math.atan2(y, x) == pytest.approx(math.atan2(math.sin(seam), math.cos(seam)), abs=0.2)

    def test_a_tall_label_never_covers_the_ring(self, draw):
        for values in ([40, 30, 20, 10], [30, 20, 15, 13, 12, 10]):
            names = LONG_LATIN[:3] + LONG_LATIN[-1:] if len(values) == 4 else LONG_LATIN
            panel = dict(donut(), labels=names, center=None)
            panel["series"][0].update(values=values, basis=["公表"] * len(values), sources=_src(len(values)))
            fig, qa, _ = draw(panel)
            _clean(qa)
            for t in fig.axes[0].texts:
                assert _nearest_to_centre(fig, t) >= 1.02, t.get_text()
        # five lines at the bottom (the label's centre alone used to be kept clear)
        tall = ["International Business Machines Corporation (IBM) and its consolidated subsidiaries worldwide",
                "Microsoft Corporation Cloud and AI division including LinkedIn and GitHub and Nuance "
                "Communications", "Amazon Web Services Incorporated and affiliated companies in North America "
                "and Europe", "産業用ロボット・自動化機器事業およびその関連サービスならびに保守点検事業（国内および海外向けを含む）"]
        panel = dict(donut(), labels=tall, center=None)
        panel["series"][0]["values"] = [32, 28, 10, 30]
        fig, qa, _ = draw(panel)
        _clean(qa)
        assert max(t.get_text().count("\n") for t in fig.axes[0].texts) >= 4
        for t in fig.axes[0].texts:
            assert _nearest_to_centre(fig, t) >= 1.02, t.get_text()

    def test_a_latin_word_is_not_cut(self, draw):
        names = ["Enterprise Software", "Cloud Infrastructure", "Pharmaceuticals", "Semiconductors",
                 "Telecommunications", "Other"]
        panel = dict(donut(), labels=names, center=None)
        panel["series"][0].update(values=[30, 12, 20, 15, 13, 10], basis=["公表"] * 6, sources=_src(6))
        fig, qa, _ = draw(panel)
        _clean(qa)
        _words_kept(fig, [f"{n} {v}%" for n, v in zip(names, [30, 12, 20, 15, 13, 10])])
        assert "Cloud Infrastructure 12%" in [t.get_text().replace("\n", " ") for t in fig.axes[0].texts]
        # long Latin names take the width they measure, not one kana per letter
        panel = dict(donut(), labels=LONG_LATIN, center=None)
        panel["series"][0].update(values=[30, 20, 15, 13, 12, 10], basis=["公表"] * 6, sources=_src(6))
        fig, qa, _ = draw(panel)
        _clean(qa)
        _words_kept(fig, [f"{n} {v}%" for n, v in zip(LONG_LATIN, [30, 20, 15, 13, 12, 10])])
        assert max(t.get_text().count("\n") for t in fig.axes[0].texts) <= 2

    def test_long_japanese_names_still_wrap_inside_the_image(self, draw):
        fig, qa, _ = draw(donut_max())
        _clean(qa)
        wrapped = [t.get_text() for t in fig.axes[0].texts if "\n" in t.get_text()]
        assert wrapped and all(len(line) <= 16 for text in wrapped for line in text.split("\n"))


class TestSlope:
    def _color_of(self, fig, value_at_0):
        return next(to_hex(ln.get_color()) for ln in _lines(fig.axes[0])
                    if float(ln.get_ydata()[0]) == value_at_0)

    def test_colour_follows_direction(self, draw):
        fig, _qa, _ = draw(slope())
        assert self._color_of(fig, 100.0) == RP.ROLE["emphasis"]
        assert self._color_of(fig, 80.0) == RP.ROLE["negative"]
        assert self._color_of(fig, 50.0) == RP.ROLE["context"]
        assert self._color_of(fig, 40.0) == RP.ROLE["context2"].lower()

    def test_colour_never_comes_from_the_values(self, draw):
        panel = slope()
        panel["series"][0]["direction"] = "down"     # 100 -> 130, but the spec says 'down'
        panel["series"][1]["direction"] = "flat"     # 80 -> 60
        fig, _qa, _ = draw(panel)
        assert self._color_of(fig, 100.0) == RP.ROLE["negative"]
        assert self._color_of(fig, 80.0) == RP.ROLE["context"]

    def test_emphasis_only_thickens_the_line(self, draw):
        fig, _qa, _ = draw(slope())
        width = {float(ln.get_ydata()[0]): ln.get_linewidth() for ln in _lines(fig.axes[0])}
        assert width[100.0] == pytest.approx(1.3 * width[80.0])

    def test_axis_labels_and_end_labels(self, draw):
        fig, qa, _ = draw(slope())
        ax = fig.axes[0]
        assert ax.get_xlim() == (-0.6, 1.6)
        assert [t.get_text() for t in ax.get_xticklabels()] == ["2020", "2024"]
        assert ax.get_ylabel() == "億円"
        texts = {t.get_text().replace("\n", ""): t for t in ax.texts if t.get_text()}
        assert {"100", "80", "50", "40", "A社 130", "B社 60", "C社 51", "D社 70"} == set(texts)
        assert texts["100"].get_ha() == "right" and texts["A社 130"].get_ha() == "left"
        # the value axis follows the existing line rule (values far from 0: not from 0)
        assert qa["value_lim"][0] == pytest.approx(RP._line_floor(40, 130))

    def test_forecast_is_dashed_and_other_bases_hollow(self, draw):
        fig, _qa, _ = draw(slope())
        ax = fig.axes[0]
        dashed = [float(ln.get_ydata()[0]) for ln in _lines(ax) if ln.get_linestyle() != "-"]
        assert dashed == [50.0]
        assert _hollow_points(ax) == [(0.0, 50.0), (1.0, 51.0), (1.0, 70.0)]

    def test_notes_are_printed_in_order_after_the_encoding_notes(self, draw):
        fig, _qa, _ = draw(slope())
        # (no series legend: the lines are labelled at their ends)
        assert _legend_texts(fig) == [SLOPE_NOTE, SLOPE_XSRC_NOTE, RP.HOLLOW_NOTE, RP.FORECAST_NOTE]
        encoding, notes = fig.legends[1], fig.legends[0]
        assert encoding.get_window_extent().y0 >= notes.get_window_extent().y1 - 2    # notes come last

    def test_eight_close_lines_keep_every_label(self, draw):
        panel = slope_max()
        fig, qa, _ = draw(panel)
        _clean(qa)
        texts = [t.get_text().replace("\n", "") for t in fig.axes[0].texts if t.get_text()]
        assert len(texts) == 16
        assert "C社 +10.25%" in texts                 # the emphasised one too (a change panel: signed)
        assert "B社 -2%" in texts
        assert qa["value_lim"][0] < -2               # the negative value stays visible

    def test_a_single_series(self, draw):
        panel = slope()
        panel["series"] = panel["series"][:1]
        panel["notes"] = [SLOPE_NOTE]
        fig, qa, _ = draw(panel)
        _clean(qa)
        assert _legend_texts(fig) == [SLOPE_NOTE]

    def test_the_value_axis_prints_plain_numbers(self, draw):
        panel = slope()
        panel["unit"] = "百万円"
        panel["series"] = panel["series"][:2]
        panel["series"][0]["values"] = [1234567, 2345678]
        panel["series"][1]["values"] = [1250000, 1100000]
        fig, qa, _ = draw(panel)
        _clean(qa)
        ax = fig.axes[0]
        ticks = _y_ticks(ax)
        assert ax.yaxis.get_offset_text().get_text() == ""          # no '1e6' above the axis
        assert len(ticks) >= 3 and all("," in t and t.replace(",", "").isdigit() for t in ticks)
        assert "2,000,000" in ticks
        assert {"1,234,567", "A社 2,345,678", "1,250,000", "B社 1,100,000"} == \
            {t.get_text().replace("\n", "") for t in ax.texts if t.get_text()}
        # thousands, and a step that needs decimals
        panel["series"] = panel["series"][:1]
        panel["series"][0]["values"] = [12000, 18250]
        fig, _qa, _ = draw(panel)
        assert "14,000" in _y_ticks(fig.axes[0])
        panel["series"][0]["values"] = [1.25, 1.5]
        fig, _qa, _ = draw(panel)
        ticks = _y_ticks(fig.axes[0])
        assert len(set(ticks)) == len(ticks) and "1.25" in ticks

    NAMES = ["International Business Machines Corporation (IBM)",
             "Microsoft Corporation Cloud and AI division incl. LinkedIn",
             "アルファ・ホールディングス株式会社グループ全体", "株式会社エイチ・テクノロジーズ・ジャパン連結"]

    def _named(self, names):
        panel = dict(slope(), unit="%", notes=[SLOPE_NOTE])
        values = [[20, 22], [18, 25], [15, 12], [10, 16]]
        panel["series"] = [{"name": n, "role": "context", "direction": "up", "values": v,
                            "basis": ["公表", "公表"], "sources": _src(2)} for n, v in zip(names, values)]
        return panel

    def test_a_latin_word_is_not_cut_beside_long_japanese_names(self, draw):
        fig, qa, _ = draw(self._named(self.NAMES))
        _clean(qa)
        _words_kept(fig, [f"{n} {v}%" for n, v in zip(self.NAMES, [22, 25, 12, 16])])
        texts = [t.get_text() for t in fig.axes[0].texts if t.get_text()]
        assert any(t.replace("\n", " ") == "International Business Machines Corporation (IBM) 22%" for t in texts)
        # each label wraps on its own: the Latin ones stay short stacks
        assert max(t.count("\n") for t in texts if "Corporation" in t) <= 3
        assert fig.axes[0].get_xlim() == (-0.6, 1.6)

    def test_a_word_wider_than_the_label_room_moves_the_lines_not_the_word(self, draw):
        names = ["Pharmaceuticalsmarketing Holdings", "B社"]
        fig, qa, _ = draw(self._named(names))
        _clean(qa)
        ax = fig.axes[0]
        _words_kept(fig, [f"{names[0]} 22%", "B社 25%"])
        assert "Pharmaceuticalsmarketing\nHoldings 22%" in [t.get_text() for t in ax.texts]
        lo, hi = ax.get_xlim()
        assert lo == -0.6 and 1.6 < hi <= 2.6
        assert list(ax.get_xticks()) == [0, 1]
        # a URL longer than any line is still cut (and fits)
        fig, qa, _ = draw(self._named(["https://www.example.com/a/very/long/path/to/a/page.html", "B社"]))
        _clean(qa)


class TestLinePeriod:
    def test_points_sit_at_x_and_ticks_show_the_labels(self, draw):
        fig, qa, _ = draw(line_period())
        ax = fig.axes[0]
        assert list(ax.get_xticks()) == [2023.0, 2023.25, 2023.5, 2023.75, 2024.0]
        assert [t.get_text() for t in ax.get_xticklabels()] == line_period()["labels"]
        assert ax.get_ylabel() == "万台"
        assert qa["value_lim"][0] == pytest.approx(RP._line_floor(9, 16))

    def test_a_gap_is_never_bridged(self, draw):
        fig, _qa, _ = draw(line_period())
        ax = fig.axes[0]
        blue = [ln for ln in _lines(ax) if to_hex(ln.get_color()) == RP.ROLE["emphasis"]]
        assert sorted(list(map(float, ln.get_xdata())) for ln in blue) == [[2023.0, 2023.25], [2023.75, 2024.0]]
        grey = [ln for ln in _lines(ax) if to_hex(ln.get_color()) == RP.ROLE["context"]]
        assert [list(map(float, ln.get_xdata())) for ln in grey] == [[2023.0, 2023.25, 2023.5, 2023.75]]
        # the segment into the forecast is dashed, the forecast point hollow
        assert [ln.get_linestyle() for ln in sorted(blue, key=lambda ln: ln.get_xdata()[0])] == ["-", "--"]
        assert _hollow_points(ax) == [(2024.0, 16.0)]

    def test_an_isolated_point_is_a_marker(self, draw):
        panel = line_period()
        panel["series"][0].update(values=[12, None, 14, None, 16], basis=["公表", None, "公表", None, "公表"],
                                  sources=[{"forecast": False}, None, {"forecast": False}, None,
                                           {"forecast": False}])
        fig, _qa, _ = draw(panel)
        ax = fig.axes[0]
        assert not [ln for ln in _lines(ax) if to_hex(ln.get_color()) == RP.ROLE["emphasis"]]
        dots = [ln for ln in _markers(ax) if to_hex(ln.get_color()) == RP.ROLE["emphasis"]]
        assert sorted(map(float, dots[0].get_xdata())) == [2023.0, 2023.5, 2024.0]

    def test_legend_series_then_notes(self, draw):
        panel = dict(line_period(), notes=[FISCAL_NOTE])
        fig, _qa, _ = draw(panel)
        assert _legend_texts(fig) == [FISCAL_NOTE, "A社", "B社", RP.FORECAST_NOTE]
        one = line_period()
        one["series"] = one["series"][1:]
        fig, _qa, _ = draw(one)
        assert _legend_texts(fig) == []              # one series, all 公表: no legend at all

    def test_colours_with_and_without_an_emphasised_series(self, draw):
        fig, _qa, _ = draw(line_period())
        assert {to_hex(ln.get_color()) for ln in _lines(fig.axes[0])} == {RP.ROLE["emphasis"], RP.ROLE["context"]}
        fig, _qa, _ = draw(line_period_max())
        assert {to_hex(ln.get_color()) for ln in _lines(fig.axes[0])} == set(RP.CAT)

    def test_first_and_last_values_are_labelled(self, draw):
        fig, _qa, _ = draw(line_period())
        assert sorted(t.get_text() for t in fig.axes[0].texts) == ["10.2", "12", "16", "9"]

    def test_tick_text_is_thinned_to_eight(self, draw):
        panel = line_period_max()
        fig, qa, _ = draw(panel)
        ax = fig.axes[0]
        shown = [t.get_text() for t in ax.get_xticklabels()]
        assert shown == panel["labels"][::9] and len(shown) == 8
        assert list(ax.get_xticks()) == pytest.approx(panel["x"][::9])
        assert qa["value_lim"][0] < 0                # a negative value: the axis is not pinned at 0

    def test_the_value_axis_prints_plain_numbers(self, draw):
        big = [1234567, 1300000, 1400000, 1550000, 1700000, 1800000, 1900000, 2001234]
        panel = {"id": "s1_big", "form": "line_period", "title": "売上高（百万円）", "unit": "百万円",
                 "caption": "c", "judgment": "j", "labels": [f"{2019 + q // 4}Q{q % 4 + 1}" for q in range(8)],
                 "x": [2019 + q / 4 for q in range(8)], "notes": [],
                 "series": [{"name": "A社", "role": "emphasis", "values": big, "basis": ["公表"] * 8,
                             "sources": _src(8)}]}
        fig, qa, _ = draw(panel)
        _clean(qa)
        ax = fig.axes[0]
        ticks = _y_ticks(ax)
        assert ax.yaxis.get_offset_text().get_text() == ""          # no '1e6' above the axis
        assert len(ticks) >= 3 and all("," in t and t.replace(",", "").isdigit() for t in ticks)
        assert "2,000,000" in ticks
        panel["series"][0]["values"] = [12000 + 892 * q for q in range(8)]
        fig, _qa, _ = draw(panel)
        assert "14,000" in _y_ticks(fig.axes[0])

    def test_72_months_under_wide_value_ticks_keep_the_labels_apart(self, draw):
        # '1,800,000' on the value axis narrows the plot: eight labels no longer fit
        panel = _months(72, 3, lambda m, i: round(1250000 + 200000 * i + 100000 * math.sin(m / 6 + i)))
        fig, qa, _ = draw(panel)
        _clean(qa)
        ax = fig.axes[0]
        shown = [t.get_text() for t in ax.get_xticklabels()]
        k = panel["labels"].index(shown[1])
        assert shown == panel["labels"][::k] and k >= 9 and 6 <= len(shown) <= 8
        assert list(ax.get_xticks()) == pytest.approx(panel["x"][::k])
        assert min(_x_tick_gaps(fig, ax)) >= 0.4 * 8.5 * fig.dpi / 72

    def test_half_year_labels(self, draw):
        panel = {"id": "s1_h", "form": "line_period", "title": "受注高（億円）", "unit": "億円", "caption": "c",
                 "judgment": "j", "labels": ["2022H1", "2022H2", "2023H1", "2023H2"],
                 "x": [2022.0, 2022.5, 2023.0, 2023.5], "notes": [],
                 "series": [{"name": "A社", "role": "emphasis", "values": [1200, 1350.5, 1280, 1500],
                             "basis": ["公表"] * 4, "sources": _src(4)}]}
        fig, qa, _ = draw(panel)
        _clean(qa)
        assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == panel["labels"]
        assert _legend_texts(fig) == []


class TestRidge:
    def test_one_band_per_series_on_one_scale(self, draw):
        fig, qa, _ = draw(ridge())
        assert len(fig.axes) == 3
        assert all(ax.get_ylim() == (0.0, 126.4) for ax in fig.axes)
        assert qa["value_lim"] == (0.0, 126.4)
        assert all(len(ax.get_yticks()) <= 2 for ax in fig.axes)
        # the band order is the series order, top to bottom
        tops = [ax.get_position().y1 for ax in fig.axes]
        assert tops == sorted(tops, reverse=True)
        names = [[t.get_text() for t in ax.texts if "社" in t.get_text()] for ax in fig.axes]
        assert names == [["A社"], ["B社"], ["C社"]]
        # period labels under the bottom band only; the unit once, on the top band
        assert [t.get_text() for t in fig.axes[-1].get_xticklabels()] == ["2020", "2021", "2022", "2023"]
        assert not any(t.get_visible() and t.get_text() for ax in fig.axes[:-1] for t in ax.get_xticklabels())
        assert [sum(t.get_text() == "億円" for t in ax.texts) for ax in fig.axes] == [1, 0, 0]
        assert _legend_texts(fig) == [RP.HOLLOW_NOTE]                    # no series legend

    def test_the_line_and_the_area_stop_at_a_gap(self, draw):
        fig, _qa, _ = draw(ridge())
        top = fig.axes[0]
        assert [list(map(float, ln.get_xdata())) for ln in _lines(top)] == [[2020.0, 2021.0]]
        assert _hollow_points(top) == [(2023.0, 120.0)]                  # isolated, and not 公表
        assert len(top.collections) == 1                                 # one area, for the one run
        xs = top.collections[0].get_paths()[0].vertices[:, 0]
        assert xs.min() == 2020.0 and xs.max() == 2021.0
        assert _lines(fig.axes[2])[0].get_xdata()[0] == 2021.0

    def test_the_area_reaches_zero_not_the_band_bottom(self, draw):
        panel = ridge()
        panel["y_range"] = [-30.0, 126.4]
        panel["series"][1]["values"] = [-20, 65, 70, 72]
        fig, _qa, _ = draw(panel)
        for ax in fig.axes:
            assert ax.get_ylim() == (-30.0, 126.4)
            ys = ax.collections[0].get_paths()[0].vertices[:, 1]
            assert ys.min() >= -20.0 and 0.0 in ys                       # never down to -30
            zero = [ln for ln in ax.lines if list(ln.get_ydata()) == [0, 0]]
            assert len(zero) == 1 and to_hex(zero[0].get_color()) == RP.GRID.lower()

    def test_no_area_when_the_range_is_truncated(self, draw):
        panel = dict(ridge(), y_range=[30.0, 126.0], fill=False)
        fig, qa, _ = draw(panel)
        _clean(qa)
        assert all(not ax.collections for ax in fig.axes)
        assert all(ax.get_ylim() == (30.0, 126.0) for ax in fig.axes)
        assert all(_markers(ax) for ax in fig.axes)                      # lines and markers only

    def test_the_last_value_is_labelled(self, draw):
        fig, _qa, _ = draw(ridge())
        assert ["120" in [t.get_text() for t in fig.axes[0].texts], "72" in [t.get_text() for t in fig.axes[1].texts],
                "50" in [t.get_text() for t in fig.axes[2].texts]] == [True, True, True]

    def test_emphasis_is_blue_and_the_rest_grey(self, draw):
        fig, _qa, _ = draw(ridge())
        assert [to_hex(_lines(ax)[0].get_color()) for ax in fig.axes] == \
            [RP.ROLE["emphasis"], RP.ROLE["context"], RP.ROLE["context"]]
        fig, _qa, _ = draw(ridge_max())
        assert [to_hex(_lines(ax)[0].get_color()) for ax in fig.axes] == RP.CAT

    @pytest.mark.parametrize("n,k", [(72, 3), (64, 3), (58, 5), (72, 8)])
    def test_many_months_never_run_together(self, draw, n, k):
        panel = _months(n, k, form="ridge")
        fig, qa, _ = draw(panel)
        _clean(qa)
        ax = fig.axes[-1]
        shown = [t.get_text() for t in ax.get_xticklabels()]
        step = panel["labels"].index(shown[1])
        assert shown == panel["labels"][::step] and 6 <= len(shown) <= 8
        assert list(ax.get_xticks()) == pytest.approx(panel["x"][::step])
        # a clear space between neighbours (it was 0.6 px: '2019-012019-10')
        assert min(_x_tick_gaps(fig, ax)) >= 0.4 * 8.5 * fig.dpi / 72
        assert not any(t.get_visible() and t.get_text() for a in fig.axes[:-1] for t in a.get_xticklabels())

    def test_few_periods_keep_every_label(self, draw):
        panel = _months(8, 3, form="ridge")
        fig, qa, _ = draw(panel)
        _clean(qa)
        assert [t.get_text() for t in fig.axes[-1].get_xticklabels()] == panel["labels"]

    def test_the_layout_facts_count_labels_that_run_together(self, draw, monkeypatch):
        # (with the thinning switched off the old layout comes back: the
        # facts must report it — they counted crossing boxes only)
        monkeypatch.setattr(RP, "_fit_period_ticks", lambda *a, **k: None, raising=False)
        # how close the unthinned labels come depends on the font (0.6 px here,
        # 3.4 px with the CI font): the limit is set above both, so the test
        # checks the counting, not one font's widths
        monkeypatch.setattr(RP, "_TICK_GAP_QA", 1.0)
        fig, qa, _ = draw(_months(72, 3, form="ridge"))
        assert max(_x_tick_gaps(fig, fig.axes[-1])) < 8.5 * fig.dpi / 72
        assert qa["tick_overlaps"] >= 7
        with pytest.raises(AssertionError):
            _clean(qa)

    def test_eight_bands_fit_a_page_and_shrink_under_long_text(self, draw):
        panel = ridge_max()
        fig, qa, _ = draw(panel)
        assert len(fig.axes) == 8 and qa["size_px"][1] <= 2100
        assert _legend_texts(fig) == [FISCAL_NOTE, RP.FORECAST_NOTE]
        dashed = [ln for ln in _lines(fig.axes[1]) if ln.get_linestyle() != "-"]
        assert dashed and min(map(float, dashed[0].get_xdata())) == 2024.25      # into the first forecast
        # a very long caption takes room from the bands, never past the page
        long = dict(panel, caption="出典: 各社の四半期決算資料および補足説明資料。" * 20)
        fig, qa, _ = draw(long)
        assert qa["size_px"][1] <= 2100 and qa["spill"] == []
        assert qa["plot_in"] < 7.6


class TestRefusal:
    @pytest.mark.parametrize("form", list(EXAMPLES))
    def test_classic_refuses_the_new_forms(self, tmp_path, form):
        for style in ("classic", "no-such-style"):
            with pytest.raises(ValueError, match="描画できません"):
                render_png(EXAMPLES[form](), tmp_path / "c.png", style=style)
        assert not (tmp_path / "c.png").exists()

    def test_the_form_tuple(self):
        assert set(RP._STAGE1_FORMS) == {"donut", "slope", "ridge", "line_period"}
        assert RP._DRAWN_FORMS == ("bar", "hbar", "stacked_bar", "stacked_hbar", "line_xy")

    @pytest.mark.parametrize("form,change", [
        ("donut", lambda p: p["series"].append(copy.deepcopy(p["series"][0]))),
        ("donut", lambda p: p["series"][0]["values"].__setitem__(1, None)),
        ("donut", lambda p: p["series"][0]["values"].__setitem__(1, -3)),
        ("donut", lambda p: p.update(center=99.8)),
        ("slope", lambda p: p["series"][0].pop("direction")),
        ("slope", lambda p: p["series"][0].update(direction="sideways")),
        ("slope", lambda p: p["series"][0]["values"].__setitem__(1, None)),
        ("slope", lambda p: p["labels"].append("2025")),
        ("line_period", lambda p: p.pop("x")),
        ("line_period", lambda p: p["x"].pop()),
        ("line_period", lambda p: p["series"][0]["values"].pop()),
        ("line_period", lambda p: p["series"][0]["basis"].pop()),
        ("line_period", lambda p: p.update(notes="注記")),
        ("ridge", lambda p: p.pop("y_range")),
        ("ridge", lambda p: p.update(y_range=[10.0, 10.0])),
        ("ridge", lambda p: p.pop("fill")),
        ("ridge", lambda p: p.pop("x")),
    ])
    def test_a_broken_contract_is_an_error_not_another_form(self, tmp_path, form, change):
        panel = EXAMPLES[form]()
        change(panel)
        with pytest.raises(ValueError, match="不正"):
            render_png(panel, tmp_path / "b.png", style="enhanced")
        assert not (tmp_path / "b.png").exists()

    def test_a_failed_panel_leaves_no_open_figure_state_behind(self, tmp_path):
        panel = ridge()
        panel.pop("fill")
        with pytest.raises(ValueError):
            render_png(panel, tmp_path / "b.png", style="enhanced")
        # the lock is free and the next chart draws
        qa = {}
        render_png(ridge(), tmp_path / "ok.png", style="enhanced", qa=qa)
        _clean(qa)


def _old_panels():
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
    return [bars, dict(copy.deepcopy(bars), id="o_hbar", form="hbar"), stack,
            dict(copy.deepcopy(stack), id="o_sbar", form="stacked_bar"), line]


class TestExistingFormsUntouched:
    def test_they_never_take_the_new_code_path(self, tmp_path, monkeypatch):
        def boom(*args, **kwargs):
            raise AssertionError("an existing form went through the stage-1 path")
        for name in ("_render_new_form", "_finish_new", "_facts_new", "_check_new"):
            monkeypatch.setattr(RP, name, boom)
        for style in ("classic", "enhanced"):
            for panel in _old_panels():
                qa = {}
                path = render_png(copy.deepcopy(panel), tmp_path / f"{style}_{panel['id']}.png", style=style, qa=qa)
                assert path.exists() and QA_KEYS | {"label_on_marks"} <= set(qa)

    def test_rendering_is_repeatable_around_a_new_form(self, tmp_path):
        """Drawing a stage-1 chart leaves no state behind (rcParams, pyplot):
        an existing form gives the same bytes before and after it."""
        for style in ("classic", "enhanced"):
            for panel in _old_panels():
                first = render_png(copy.deepcopy(panel), tmp_path / "a.png", style=style).read_bytes()
                for form in EXAMPLES:
                    render_png(EXAMPLES[form](), tmp_path / "n.png", style="enhanced")
                again = render_png(copy.deepcopy(panel), tmp_path / "b.png", style=style).read_bytes()
                assert first == again, (style, panel["id"])

    def test_an_unknown_form_is_still_refused_in_both_styles(self, tmp_path):
        for style in ("classic", "enhanced"):
            with pytest.raises(ValueError, match="描画できません"):
                render_png(dict(_old_panels()[0], form="pie"), tmp_path / "x.png", style=style)
