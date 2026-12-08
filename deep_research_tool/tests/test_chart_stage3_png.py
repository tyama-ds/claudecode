"""
Charts, stage 3 — the PNG side (enhanced only): the two-column flow chart
of a published breakdown table (entity x part). The panels are built by
hand from the renderer contract (resolved panels; order, node totals,
decimals, emphasis and notes written by the spec).
- it draws: 1100 px wide, at most a page high, nothing cut or printed over
  something else, the layout facts are reported
- two columns of nodes in the panel's order on ONE value scale; a band per
  cell > 0 whose thickness at both ends is the cell's value; the bands of a
  node are stacked in the order of the other column and fill the node
- band colour by entity (with an emphasis: that entity in the emphasis
  colour, the others grey), translucent; hatched when the cell is not 公表
- labels 'name  total' outside the columns, the cell values on bands thick
  enough, 'part_of（unit）' once above, the spec's notes verbatim
- the limits (2 x 2, 8 x 6, one dominant cell with many tiny ones, zeros,
  long names, 1,250,000, decimals) still fit; a hair-thin band stays visible
  and does not change the nodes
- classic refuses the form; a broken contract is an error; the other forms
  never take the stage-3 code and draw the same bytes around it
Nothing here depends on a font's text widths: structure, counts, order,
proportions and no-overlap facts only. No paid API, no network.
"""

import copy
import importlib
import random

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
from matplotlib.colors import to_hex  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PIL import Image  # noqa: E402

from deep_research_tool.chartkit import render_png  # noqa: E402

RP = importlib.import_module("deep_research_tool.chartkit.render_png")

QA_KEYS = {"size_px", "spill", "label_overlaps", "tick_overlaps", "label_on_title", "label_on_ticks",
           "value_lim", "plot_in", "bands", "left_nodes", "right_nodes", "thin_bands", "band_labels",
           "px_per_unit"}
SUM_NOTE = "ノードの数値は、図に描いた値の合計です（出典に内訳のある項目のみ）"
BASIS_NOTE = "斜線＝換算・二次の値"
PARTIAL_NOTE = "内訳の合計は、各社の全体の値より小さい場合があります"


def build(pid, labels, parts, table, unit="億円", decimals=0, emphasis=None, basis=None, notes=None,
          title="地域別売上高（2024年）", part_of="売上高 2024"):
    n, m = len(labels), len(parts)
    series = [{"name": name, "role": "context", "values": [float(table[i][j]) for i in range(n)],
               "basis": [(basis or {}).get((i, j), "公表") for i in range(n)], "sources": [None] * n}
              for j, name in enumerate(parts)]
    return {"id": pid, "form": "flow", "title": title, "unit": unit, "caption": "c", "judgment": "j",
            "labels": list(labels), "part_of": part_of, "decimals": decimals, "emphasis": emphasis,
            "left_totals": [float(sum(r)) for r in table],
            "right_totals": [float(sum(table[i][j] for i in range(n))) for j in range(m)],
            "total": float(sum(sum(r) for r in table)),
            "notes": notes or ([SUM_NOTE] + ([BASIS_NOTE] if basis else [])), "series": series}


def flow(emphasis=None):
    return build("s3_fl", ["A社", "B社", "C社"], ["国内", "北米", "欧州"],
                 [[400, 300, 200], [300, 200, 100], [100, 100, 100]], basis={(2, 1): "二次"}, emphasis=emphasis)


def flow_2x2():
    return build("s3_22", ["A社", "B社"], ["海外", "国内"], [[7.25, 12.5], [9.5, 3.75]], unit="兆円", decimals=2)


def flow_max(emphasis=None):
    """8 entities x 6 parts: long Japanese and Latin names, large numbers,
    two zero cells, three cells that are not 公表."""
    labels = ["トヨタ自動車", "International Business Machines Corporation", "ダイハツ工業株式会社（トヨタグループ）",
              "本田技研工業", "日産自動車", "SUBARU", "三菱自動車工業", "いすゞ自動車"]
    parts = ["日本", "北米", "欧州", "アジア（中国を除く）", "中南米・オセアニア", "その他"]
    rnd = random.Random(7)
    scale = [1250000, 900000, 640000, 420000, 300000, 180000, 90000, 40000]
    share = [0.34, 0.27, 0.16, 0.12, 0.07, 0.04]
    table = [[round(scale[i] * share[j] * rnd.uniform(0.6, 1.4)) for j in range(6)] for i in range(8)]
    table[5][4] = 0
    table[7][2] = 0
    table.sort(key=lambda r: -sum(r))
    return build("s3_max", labels, parts, table, unit="百万円", emphasis=emphasis, part_of="売上高 2024年度",
                 basis={(1, 1): "換算", (3, 0): "二次", (6, 3): "二次"}, title="地域別売上高（2024年度、主要 8 社）",
                 notes=[SUM_NOTE, BASIS_NOTE, PARTIAL_NOTE])


def flow_tiny():
    """One dominant cell, many tiny ones, three zeros."""
    table = [[1250000, 3, 1, 2], [5, 900, 2, 0], [2, 1, 400, 3], [1, 0, 2, 150], [0, 2, 1, 1]]
    return build("s3_tiny", ["A社", "B社", "C社", "D社", "E社"], ["国内", "北米", "欧州", "その他"], table,
                 unit="百万円")


def flow_decimals():
    return build("s3_dec", ["Alpha Holdings", "ベータ", "Gamma"], ["自動車", "金融", "その他"],
                 [[12.34, 5.6, 0.07], [8.0, 0.0, 2.25], [0.5, 1.75, 0.0]], unit="兆円", decimals=2,
                 emphasis="ベータ", basis={(1, 0): "換算"}, title="事業別売上高（2024年）")


LIMITS = {"flow": flow, "flow_emphasis": lambda: flow("A社"), "flow_2x2": flow_2x2, "flow_max": flow_max,
          "flow_max_emphasis": lambda: flow_max("本田技研工業"), "flow_tiny": flow_tiny,
          "flow_decimals": flow_decimals}


@pytest.fixture
def draw(tmp_path, monkeypatch):
    """Render a panel and hand back (figure, qa, path); the figure is the
    one that was saved (its artists stay readable after pyplot closes it)."""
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


def _by_gid(ax, prefix):
    """{(index…): artist} of the patches / texts whose gid starts with prefix."""
    out = {}
    for a in list(ax.patches) + list(ax.texts):
        gid = a.get_gid() or ""
        if gid.startswith(prefix + ":"):
            out[tuple(int(p) if p.isdigit() else p for p in gid.split(":")[1:])] = a
    return out


def _nodes(ax, side):
    """[(top, bottom, x0, x1)] of a column, by index (axes data = pixels, top = 0)."""
    found = {k[1]: r for k, r in _by_gid(ax, "flow-node").items() if k[0] == side}
    return [(found[i].get_y(), found[i].get_y() + found[i].get_height(), found[i].get_x(),
             found[i].get_x() + found[i].get_width()) for i in sorted(found)]


def _bands(ax):
    """{(i, j): (left top, left bottom, right top, right bottom, patch)}"""
    out = {}
    for key, patch in _by_gid(ax, "flow-band").items():
        v = patch.get_path().vertices
        out[key] = (v[0][1], v[7][1], v[3][1], v[4][1], patch)
    return out


def _cells(panel):
    return {(i, j): float(s["values"][i]) for j, s in enumerate(panel["series"])
            for i in range(len(panel["labels"]))}


def _number(v, decimals):
    return f"{v:,.{decimals}f}"


def _legend_texts(fig):
    return [t.get_text() for leg in fig.legends for t in leg.get_texts()]


def _box(fig, artist):
    return artist.get_window_extent(renderer=fig._get_renderer())


class TestItDraws:
    @pytest.mark.parametrize("name", list(LIMITS))
    @pytest.mark.parametrize("embed", [True, False])
    def test_every_limit_fits_the_page_with_nothing_cut_or_overprinted(self, draw, name, embed):
        panel = LIMITS[name]()
        fig, qa, path = draw(panel, embed_text=embed)
        _clean(qa)
        with Image.open(path) as im:
            assert im.size == tuple(qa["size_px"])
        assert qa["size_px"][0] == 1100 and 300 <= qa["size_px"][1] <= 2100
        cells = _cells(panel)
        assert qa["bands"] == sum(1 for v in cells.values() if v > 0)
        assert qa["left_nodes"] == len(panel["labels"]) and qa["right_nodes"] == len(panel["series"])
        assert tuple(qa["value_lim"]) == (0.0, panel["total"])
        assert 0 <= qa["band_labels"] <= qa["bands"]

    def test_the_title_caption_and_judgment_are_embedded_or_left_out(self, draw):
        fig, _qa, _p = draw(flow())
        texts = [t.get_text() for t in fig.texts]
        assert any("地域別売上高" in t for t in texts) and any(t.startswith("見るべき点") for t in texts)
        fig2, qa2, _p = draw(flow(), embed_text=False)
        assert [t.get_text() for t in fig2.texts if t.get_text()] == []
        assert _legend_texts(fig2) == [SUM_NOTE, BASIS_NOTE]      # the notes stay
        _clean(qa2)

    def test_the_chart_grows_with_the_number_of_nodes(self, draw):
        small = draw(flow_2x2())[1]["size_px"][1]
        middle = draw(flow())[1]["size_px"][1]
        large = draw(flow_max())[1]["size_px"][1]
        assert small < middle < large

    def test_it_draws_the_same_bytes_twice(self, tmp_path):
        for build_ in (flow, flow_max, flow_tiny):
            a = render_png(build_(), tmp_path / "a.png", style="enhanced").read_bytes()
            b = render_png(build_(), tmp_path / "b.png", style="enhanced").read_bytes()
            assert a == b

    def test_the_panel_is_not_changed_by_drawing(self, tmp_path):
        panel = flow_max("本田技研工業")
        before = copy.deepcopy(panel)
        render_png(panel, tmp_path / "a.png", style="enhanced")
        assert panel == before


class TestNodesAndBands:
    @pytest.mark.parametrize("name", list(LIMITS))
    def test_two_columns_in_panel_order_on_one_value_scale(self, draw, name):
        panel = LIMITS[name]()
        fig, qa, _p = draw(panel)
        ax = fig.axes[0]
        left, right = _nodes(ax, "L"), _nodes(ax, "R")
        assert len(left) == len(panel["labels"]) and len(right) == len(panel["series"])
        for column in (left, right):                 # top to bottom, apart from each other
            for a, b in zip(column, column[1:]):
                assert a[1] < b[0]
            assert len({round(c[2], 6) for c in column}) == 1
        assert left[0][3] < right[0][2]              # entities left, parts right
        # heights: total x the one scale (a hair-thin node may be drawn a little taller)
        k = qa["px_per_unit"] * fig.dpi / 200.0      # axes units per value
        floor = 2 * fig.dpi / 200.0 + 1e-6
        for column, totals in ((left, panel["left_totals"]), (right, panel["right_totals"])):
            for (top, bottom, _x0, _x1), total in zip(column, totals):
                true = total * k
                assert bottom - top == pytest.approx(max(true, floor), rel=1e-6, abs=1e-5)
        # so both columns are equally tall apart from the gaps
        assert sum(panel["left_totals"]) * k == pytest.approx(sum(panel["right_totals"]) * k)

    @pytest.mark.parametrize("name", list(LIMITS))
    def test_one_band_per_cell_above_zero_as_thick_as_its_value_at_both_ends(self, draw, name):
        panel = LIMITS[name]()
        fig, qa, _p = draw(panel)
        bands = _bands(fig.axes[0])
        cells = _cells(panel)
        assert set(bands) == {key for key, v in cells.items() if v > 0}      # a zero cell: no band
        k = qa["px_per_unit"] * fig.dpi / 200.0
        one_px = RP._FLOW_MIN_PX * fig.dpi / 200.0   # the thinnest band drawn (about one image pixel)
        thin = 0
        for key, (l0, l1, r0, r1, _patch) in bands.items():
            assert l1 - l0 == pytest.approx(r1 - r0, abs=1e-6)               # the same at both ends
            true = cells[key] * k
            if true >= one_px:
                assert l1 - l0 == pytest.approx(true, rel=1e-6, abs=1e-6)    # proportional to the value
            else:
                thin += 1
                assert l1 - l0 == pytest.approx(one_px, abs=1e-6)            # still visible
        assert thin == qa["thin_bands"]

    @pytest.mark.parametrize("name", list(LIMITS))
    def test_bands_are_stacked_in_the_order_of_the_other_column_and_fill_the_node(self, draw, name):
        panel = LIMITS[name]()
        fig, qa, _p = draw(panel)
        ax = fig.axes[0]
        bands = _bands(ax)
        cells = _cells(panel)
        k = qa["px_per_unit"] * fig.dpi / 200.0
        slack = RP._FLOW_MIN_PX * 0.5 * fig.dpi / 200.0 + 1e-6    # a widened hair-thin band, each way
        for side, column, own, lo, hi in (("L", _nodes(ax, "L"), 0, 0, 1), ("R", _nodes(ax, "R"), 1, 2, 3)):
            totals = panel["left_totals"] if side == "L" else panel["right_totals"]
            for index, (top, bottom, _x0, _x1) in enumerate(column):
                mine = sorted((key for key in bands if key[own] == index), key=lambda key: key[1 - own])
                mids = [(bands[key][lo] + bands[key][hi]) / 2 for key in mine]
                assert mids == sorted(mids)                                   # other column's order
                centre = (top + bottom) / 2
                at = centre - totals[index] * k / 2                           # the node's true top
                for key in mine:                                              # side by side, no gap
                    true = cells[key] * k
                    assert bands[key][lo] == pytest.approx(at + true / 2 - (bands[key][hi] - bands[key][lo]) / 2,
                                                           abs=1e-6)
                    assert bands[key][lo] >= at - slack and bands[key][hi] <= at + totals[index] * k + slack
                    at += true
                assert at == pytest.approx(centre + totals[index] * k / 2, abs=1e-6)

    def test_bands_start_and_end_at_the_columns_and_are_smooth(self, draw):
        from matplotlib.path import Path as MPath
        fig, _qa, _p = draw(flow())
        ax = fig.axes[0]
        left, right = _nodes(ax, "L"), _nodes(ax, "R")
        for (_l0, _l1, _r0, _r1, patch) in _bands(ax).values():
            path = patch.get_path()
            v = path.vertices
            assert v[0][0] == pytest.approx(left[0][3]) and v[3][0] == pytest.approx(right[0][2])
            assert list(path.codes).count(MPath.CURVE4) == 6                  # two cubic Beziers
            # level at both ends: the control points share the end's height
            assert v[1][1] == v[0][1] and v[2][1] == v[3][1]
            assert v[0][0] < v[1][0] == v[2][0] < v[3][0]

    def test_a_dominant_cell_leaves_the_tiny_ones_visible_without_growing_the_nodes(self, draw):
        panel = flow_tiny()
        fig, qa, path = draw(panel)
        assert qa["thin_bands"] == 16 and qa["bands"] == 17
        ax = fig.axes[0]
        top, bottom, _x0, _x1 = _nodes(ax, "L")[0]
        k = qa["px_per_unit"] * fig.dpi / 200.0
        assert bottom - top == pytest.approx(panel["left_totals"][0] * k, rel=1e-6)
        # the thin bands leave ink in the image between the columns
        box = ax.get_window_extent()
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            scale = rgb.size[0] / fig.bbox.width
            e_top, e_bottom, _a, x1 = _nodes(ax, "L")[4]                     # E社: 4 in total
            x = int((box.x0 + x1 + 6) * scale)
            y_mid = (rgb.size[1] - (box.y1 - (e_top + e_bottom) / 2) * scale)
            column = [rgb.getpixel((x, int(y_mid) + d)) for d in range(-4, 5)]
        assert any(min(p) < 235 for p in column)


class TestColoursAndBasis:
    def test_without_an_emphasis_each_entity_has_its_category_colour(self, draw):
        panel = flow_max()
        fig, _qa, _p = draw(panel)
        ax = fig.axes[0]
        for (i, _j), (_a, _b, _c, _d, patch) in _bands(ax).items():
            face = patch.get_facecolor()
            assert to_hex(face[:3]) == RP.CAT[i % 8].lower()
            assert 0.2 < face[3] <= 1.0
        nodes = {k[1]: r for k, r in _by_gid(ax, "flow-node").items() if k[0] == "L"}
        assert [to_hex(nodes[i].get_facecolor()[:3]) for i in range(8)] == [c.lower() for c in RP.CAT]
        parts = [r for k, r in _by_gid(ax, "flow-node").items() if k[0] == "R"]
        assert {to_hex(r.get_facecolor()[:3]) for r in parts} == {RP.ROLE["context"]}
        assert 0.9 <= RP._FLOW_MIN_PX <= 1.5

    def test_wide_bands_are_translucent(self, draw):
        fig, _qa, _p = draw(flow())
        assert all(0.2 < patch.get_facecolor()[3] < 0.8 for *_x, patch in _bands(fig.axes[0]).values())

    @pytest.mark.parametrize("build_,name,index", [(flow, "A社", 0), (flow_max, "本田技研工業", 3)])
    def test_with_an_emphasis_that_entity_is_blue_and_the_others_grey(self, draw, build_, name, index):
        panel = build_(name)
        assert panel["labels"][index] == name
        fig, _qa, _p = draw(panel)
        ax = fig.axes[0]
        strong, weak = [], []
        for (i, _j), (*_x, patch) in _bands(ax).items():
            face = patch.get_facecolor()
            assert to_hex(face[:3]) == (RP.ROLE["emphasis"] if i == index else RP.ROLE["context"])
            (strong if i == index else weak).append(patch)
        assert strong and weak
        assert min(p.get_zorder() for p in strong) > max(p.get_zorder() for p in weak)   # drawn on top
        nodes = {k[1]: r for k, r in _by_gid(ax, "flow-node").items() if k[0] == "L"}
        assert [to_hex(nodes[i].get_facecolor()[:3]) for i in sorted(nodes)] == [
            RP.ROLE["emphasis"] if i == index else RP.ROLE["context"] for i in sorted(nodes)]

    def test_an_emphasis_that_is_no_entity_changes_nothing(self, tmp_path):
        a = render_png(flow(), tmp_path / "a.png", style="enhanced").read_bytes()
        b = render_png(flow("Z社"), tmp_path / "b.png", style="enhanced").read_bytes()
        assert a == b

    @pytest.mark.parametrize("build_", [flow, flow_max, flow_decimals])
    def test_only_cells_that_are_not_published_are_hatched(self, draw, build_):
        panel = build_()
        fig, _qa, _p = draw(panel)
        hatched = {key for key, (*_x, patch) in _bands(fig.axes[0]).items() if patch.get_hatch()}
        expected = {(i, j) for j, s in enumerate(panel["series"]) for i, b in enumerate(s["basis"])
                    if b != "公表" and s["values"][i] > 0}
        assert hatched == expected and expected

    def test_the_notes_are_the_specs_and_no_note_or_series_legend_is_added(self, draw):
        panel = flow_max()
        fig, _qa, _p = draw(panel)
        assert _legend_texts(fig) == [SUM_NOTE, BASIS_NOTE, PARTIAL_NOTE]
        plain = build("s3_p", ["A社", "B社"], ["国内", "北米"], [[5, 3], [2, 4]])
        fig, _qa, _p = draw(plain)
        assert _legend_texts(fig) == [SUM_NOTE]


class TestLabels:
    @pytest.mark.parametrize("name", list(LIMITS))
    def test_every_node_is_named_with_its_total_outside_the_columns(self, draw, name):
        panel = LIMITS[name]()
        fig, _qa, _p = draw(panel)
        ax = fig.axes[0]
        d = panel["decimals"]
        labels = _by_gid(ax, "flow-label")
        node_px = {(k[0], k[1]): _box(fig, r) for k, r in _by_gid(ax, "flow-node").items()}
        names = {"L": panel["labels"], "R": [s["name"] for s in panel["series"]]}
        totals = {"L": panel["left_totals"], "R": panel["right_totals"]}
        assert len(labels) == len(names["L"]) + len(names["R"])
        for (side, i), text in labels.items():
            assert _squeeze(text.get_text()) == _squeeze(names[side][i] + _number(totals[side][i], d))
            box, node = _box(fig, text), node_px[(side, i)]
            if side == "L":
                assert text.get_ha() == "right" and box.x1 <= node.x0 + 0.5
            else:
                assert text.get_ha() == "left" and box.x0 >= node.x1 - 0.5
            # beside its node
            assert (box.y0 + box.y1) / 2 == pytest.approx((node.y0 + node.y1) / 2, abs=max(2.0, box.height * 0.2))
        for side in ("L", "R"):                      # in order, never over each other
            boxes = [_box(fig, labels[(side, i)]) for i in range(len(names[side]))]
            for a, b in zip(boxes, boxes[1:]):
                assert a.y0 >= b.y1 - 0.5

    def test_large_numbers_and_decimals_are_printed_as_given(self, draw):
        fig, _qa, _p = draw(flow_tiny())
        texts = [_squeeze(t.get_text()) for t in fig.axes[0].texts]
        assert "A社1,250,006" in texts and "国内1,250,008" in texts and "1,250,000" in texts
        fig, _qa, _p = draw(flow_decimals())
        texts = [_squeeze(t.get_text()) for t in fig.axes[0].texts]
        assert "AlphaHoldings18.01" in texts and "その他2.32" in texts and "12.34" in texts and "8.00" in texts

    @pytest.mark.parametrize("name", list(LIMITS))
    def test_a_value_is_printed_only_inside_a_band_thick_enough_for_it(self, draw, name):
        panel = LIMITS[name]()
        fig, qa, _p = draw(panel)
        ax = fig.axes[0]
        values = _by_gid(ax, "flow-value")
        bands = _bands(ax)
        cells = _cells(panel)
        assert len(values) == qa["band_labels"]
        to_px = ax.transData.transform
        for key, text in values.items():
            assert key in bands and text.get_text() == _number(cells[key], panel["decimals"])
            box = _box(fig, text)
            l0, l1, _r0, _r1, _patch = bands[key]
            # thick enough: the band is at least about as tall as the digits
            assert (l1 - l0) >= 0.6 * box.height
            # and the number sits at the entity's end of its band
            top, bottom = to_px((0, l0))[1], to_px((0, l1))[1]
            assert min(top, bottom) - box.height <= (box.y0 + box.y1) / 2 <= max(top, bottom) + box.height
            assert box.x0 >= _box(fig, _by_gid(ax, "flow-node")[("L", key[0])]).x1 - 0.5

    def test_every_value_of_a_small_table_is_printed_and_none_of_a_hair_thin_band(self, draw):
        fig, qa, _p = draw(flow())
        assert qa["band_labels"] == 9
        fig, qa, _p = draw(flow_tiny())
        assert set(_by_gid(fig.axes[0], "flow-value")) == {(0, 0)}

    def test_the_metric_and_the_unit_are_shown_once_above_the_columns(self, draw):
        panel = flow_max()
        fig, _qa, _p = draw(panel, embed_text=False)
        ax = fig.axes[0]
        heads = [t for t in ax.texts if t.get_gid() == "flow-head"]
        assert len(heads) == 1 and _squeeze(heads[0].get_text()) == _squeeze("売上高 2024年度（百万円）")
        assert sum("百万円" in t.get_text() for t in ax.texts) == 1
        top = max(_box(fig, r).y1 for r in _by_gid(ax, "flow-node").values())
        assert _box(fig, heads[0]).y0 >= top - 0.5
        no_unit = dict(flow(), unit="", part_of="")
        fig, qa, _p = draw(no_unit)
        assert [t for t in fig.axes[0].texts if t.get_gid() == "flow-head"] == []
        _clean(qa)

    def test_no_axis_is_drawn(self, draw):
        fig, _qa, _p = draw(flow())
        ax = fig.axes[0]
        assert len(fig.axes) == 1 and list(ax.get_xticks()) == [] and list(ax.get_yticks()) == []
        assert not any(sp.get_visible() for sp in ax.spines.values())


class TestRandomTables:
    @pytest.mark.parametrize("seed", range(16))
    def test_any_table_within_the_limits_draws_cleanly(self, draw, seed):
        rnd = random.Random(seed)
        n, m = rnd.randint(2, 8), rnd.randint(2, 6)
        top = rnd.choice([9.5, 800, 1250000])
        decimals = 2 if top < 10 else 0
        table = [[round(top * rnd.random() ** rnd.choice([1, 3, 6]), decimals) if rnd.random() > 0.15 else 0.0
                  for _j in range(m)] for _i in range(n)]
        for i in range(n):
            table[i][i % m] = max(table[i][i % m], round(top / 50, decimals) or 0.01)
        for j in range(m):
            table[j % n][j] = max(table[j % n][j], round(top / 50, decimals) or 0.01)
        table.sort(key=lambda r: -sum(r))
        order = sorted(range(m), key=lambda j: -sum(r[j] for r in table))
        table = [[r[j] for j in order] for r in table]
        names = ["トヨタ自動車", "Honda", "日産自動車株式会社", "スズキ", "International Business Machines",
                 "SUBARU", "三菱自動車工業", "いすゞ"]
        parts = ["日本", "北米", "欧州", "アジア（中国を除く）", "中南米", "その他"]
        basis = {(rnd.randrange(n), rnd.randrange(m)): "換算"}
        panel = build(f"s3_r{seed}", names[:n], parts[:m], table, decimals=decimals, basis=basis,
                      emphasis=rnd.choice([None, names[0], names[n - 1]]))
        fig, qa, _p = draw(panel)
        _clean(qa)
        assert qa["size_px"][0] == 1100 and qa["size_px"][1] <= 2100
        assert qa["bands"] == sum(1 for r in table for v in r if v > 0)
        assert len(_bands(fig.axes[0])) == qa["bands"]


LONG_NAMES = ["株式会社あいうえおかきくけこさしすせそたちつてとなにぬねの", "ダイハツ工業株式会社（トヨタグループ）",
              "International Business Machines Corporation", "三菱UFJフィナンシャル・グループ株式会社", "A社",
              "日本電信電話株式会社（NTTグループ連結）", "Toyota Motor Corporation and subsidiaries",
              "いすゞ自動車株式会社北米事業部"]
LONG_PARTS = ["アジア・オセアニア（中国および日本を除く）", "北米・中南米（米国を含む）", "欧州・中東・アフリカ地域", "日本",
              "その他の地域および調整額", "Latin America and Caribbean"]


def _label_boxes(fig):
    """The boxes of the node labels and the heading, read from the figure."""
    return [_box(fig, t) for t in fig.axes[0].texts
            if str(t.get_gid() or "").startswith(("flow-label", "flow-head"))]


def _meeting_pairs(boxes):
    """Pairs of boxes that share any area (measured here, not by the renderer)."""
    return sum(1 for a in range(len(boxes)) for b in range(a + 1, len(boxes))
               if not (boxes[a].x1 <= boxes[b].x0 or boxes[b].x1 <= boxes[a].x0
                       or boxes[a].y1 <= boxes[b].y0 or boxes[b].y1 <= boxes[a].y0))


def flow_wrapped_thin():
    """6 x 4, one cell of 1,250,000 and the rest 1-5: hair-thin neighbours
    whose names wrap."""
    table = [[random.Random(i * 7 + j).randint(1, 5) for j in range(4)] for i in range(6)]
    table[0][0] = 1250000
    return build("s3_wt", LONG_NAMES[:6], LONG_PARTS[:4], table, unit="百万円")


def flow_wrapped_all(emphasis=None):
    """8 x 6 with every name long."""
    table = [[100 + 13 * ((i * 5 + j * 3) % 7) for j in range(6)] for i in range(8)]
    return build("s3_wa", LONG_NAMES, LONG_PARTS, table, emphasis=emphasis)


class TestWrappedLabels:
    """A wrapped label is one block, apart from its neighbours (it was
    measured without its line spacing and drawn taller than its room)."""

    @pytest.mark.parametrize("build_", [flow_wrapped_thin, flow_wrapped_all,
                                        lambda: flow_wrapped_all(LONG_NAMES[1]), flow_max],
                             ids=["thin", "all", "all_emphasis", "max"])
    def test_wrapped_neighbours_do_not_touch(self, draw, build_):
        fig, qa, _p = draw(build_())
        _clean(qa)
        assert qa["size_px"][1] <= 2100
        assert _meeting_pairs(_label_boxes(fig)) == 0
        labels = _by_gid(fig.axes[0], "flow-label")
        assert any("\n" in t.get_text() for t in labels.values())          # (the scenario does wrap)
        for side in ("L", "R"):
            column = [labels[key] for key in sorted(k for k in labels if k[0] == side)]
            for a, b in zip(column, column[1:]):
                gap = _box(fig, a).y0 - _box(fig, b).y1
                assert gap > 0
                if "\n" in a.get_text() or "\n" in b.get_text():
                    # more air around a wrapped block than between its own lines
                    lines = max(a.get_text().count("\n"), b.get_text().count("\n")) + 1
                    tallest = max(_box(fig, a).height, _box(fig, b).height)
                    assert gap >= 0.25 * tallest / lines

    def test_a_label_is_measured_as_it_is_drawn(self, draw):
        fig, _qa, _p = draw(flow_wrapped_all())
        for text in _by_gid(fig.axes[0], "flow-label").values():
            assert text._linespacing == RP._FLOW_LINESPACING

    @pytest.mark.parametrize("seed", range(40))
    def test_random_tables_with_long_names_have_no_overlapping_labels(self, draw, seed):
        rnd = random.Random(1000 + seed)
        n, m = rnd.randint(2, 8), rnd.randint(2, 6)
        table = [[rnd.choice([1, 2, 5, 40, 900, 1250000]) if rnd.random() > 0.1 else 0 for _j in range(m)]
                 for _i in range(n)]
        for i in range(n):
            table[i][i % m] = max(table[i][i % m], 1)
        for j in range(m):
            table[j % n][j] = max(table[j % n][j], 1)
        table.sort(key=lambda r: -sum(r))
        order = sorted(range(m), key=lambda j: -sum(r[j] for r in table))
        table = [[r[j] for j in order] for r in table]
        names = rnd.sample(LONG_NAMES, n)
        panel = build(f"s3_w{seed}", names, rnd.sample(LONG_PARTS, m), table,
                      emphasis=rnd.choice([None, names[rnd.randrange(n)]]))
        fig, qa, _p = draw(panel)
        assert _meeting_pairs(_label_boxes(fig)) == 0
        _clean(qa)
        assert qa["size_px"][0] == 1100 and qa["size_px"][1] <= 2100

    def test_the_overlap_fact_counts_every_pair_of_label_boxes_that_meet(self, draw, monkeypatch):
        """Labels pushed into each other on purpose: the QA fact reports
        exactly the pairs an independent measurement finds."""
        monkeypatch.setattr(RP, "_FLOW_BLOCK_AIR", -0.6)
        fig, qa, _p = draw(flow_wrapped_thin())
        found = _meeting_pairs(_label_boxes(fig))
        assert found >= 3
        assert qa["label_overlaps"] == found
        monkeypatch.setattr(RP, "_FLOW_BLOCK_AIR", -0.035)                   # boxes that overlap by half a pixel
        fig, qa, _p = draw(flow_wrapped_thin())
        found = _meeting_pairs(_label_boxes(fig))
        assert found >= 1 and qa["label_overlaps"] == found


class TestRefusal:
    def test_classic_refuses_the_form(self, tmp_path):
        with pytest.raises(ValueError, match="この形式は描画できません"):
            render_png(flow(), tmp_path / "c.png", style="classic")
        assert not (tmp_path / "c.png").exists()

    @pytest.mark.parametrize("change", [
        lambda p: p.pop("left_totals"),
        lambda p: p.pop("right_totals"),
        lambda p: p.pop("total"),
        lambda p: p.pop("decimals"),
        lambda p: p.update(decimals=1.5),
        lambda p: p.update(decimals=-1),
        lambda p: p.update(emphasis=3),
        lambda p: p.update(part_of=2024),
        lambda p: p.update(left_totals=[900.0, 600.0]),
        lambda p: p.update(left_totals=[900.0, 600.0, 301.0]),          # not the sum of its bands
        lambda p: p.update(right_totals=[800.0, 600.0, 500.0]),
        lambda p: p.update(total=2000.0),
        lambda p: p["series"][0]["values"].__setitem__(0, None),         # a gap is never 0
        lambda p: p["series"][0]["values"].__setitem__(0, -400.0),
        lambda p: p["series"][0]["values"].__setitem__(0, float("nan")),
        lambda p: p["series"][0]["values"].__setitem__(0, "400"),
        lambda p: p["series"][0]["values"].pop(),
        lambda p: p["series"][0]["basis"].pop(),
        lambda p: p.update(labels=[]),
        lambda p: p.update(notes="x"),
        lambda p: p.update(series=p["series"][:1], right_totals=[800.0], left_totals=[400.0, 300.0, 100.0],
                           total=800.0),                                   # one part only
        lambda p: (p["series"][2].update(values=[0.0, 0.0, 0.0]),
                   p.update(left_totals=[700.0, 500.0, 200.0], right_totals=[800.0, 600.0, 0.0],
                            total=1400.0)),                                # an empty node
    ])
    def test_a_broken_contract_is_an_error_not_another_form(self, tmp_path, change):
        panel = flow()
        change(panel)
        with pytest.raises(ValueError, match="不正"):
            render_png(panel, tmp_path / "b.png", style="enhanced")
        assert not (tmp_path / "b.png").exists()

    def test_too_many_nodes_are_refused(self, tmp_path):
        for n, m in ((9, 3), (3, 7)):
            panel = build("s3_big", [f"{i}社" for i in range(n)], [f"p{j}" for j in range(m)],
                          [[10 + i + j for j in range(m)] for i in range(n)])
            with pytest.raises(ValueError, match="不正"):
                render_png(panel, tmp_path / "b.png", style="enhanced")

    def test_a_failed_panel_leaves_no_open_figure_behind(self, tmp_path):
        import matplotlib.pyplot as plt
        before = plt.get_fignums()
        panel = flow()
        panel["series"][0]["values"].pop()
        with pytest.raises(ValueError):
            render_png(panel, tmp_path / "b.png", style="enhanced")
        assert plt.get_fignums() == before
        qa = {}
        render_png(flow(), tmp_path / "ok.png", style="enhanced", qa=qa)
        _clean(qa)


def _other_panels():
    """The five existing forms, the four stage-1 forms, the two stage-2 forms."""
    def src(n):
        return [{"evidence_id": "e1", "url": "https://a.example/x", "forecast": False} for _ in range(n)]
    bars = {"id": "o_bar", "form": "bar", "title": "売上高（億円）", "unit": "億円", "caption": "c",
            "judgment": "j", "labels": ["A社", "B社", "C社"],
            "series": [{"name": "売上高", "role": "emphasis", "values": [30, 20, -5],
                        "basis": ["公表", "推定", "公表"], "sources": src(3)}]}
    stack = dict(copy.deepcopy(bars), id="o_stack", form="stacked_hbar")
    stack["series"][0]["values"] = [30, 20, 5]
    line = {"id": "o_line", "form": "line_xy", "title": "推移（%）", "unit": "%", "caption": "c",
            "judgment": "j", "labels": [],
            "series": [{"name": "A", "role": "emphasis",
                        "values": [{"x": 2020.0 + i, "y": 3.0 + i} for i in range(4)],
                        "basis": ["公表"] * 4, "sources": src(4)}]}
    donut = {"id": "s1_d", "form": "donut", "title": "国内シェア 2024（%）", "unit": "%", "caption": "c",
             "judgment": "j", "labels": ["A社", "B社", "C社", "その他"], "center": "合計 99.8%", "notes": [],
             "series": [{"name": "国内シェア", "role": "emphasis", "values": [45.2, 30.1, 14.6, 9.9],
                         "basis": ["公表", "公表", "二次", "公表"], "sources": src(4)}]}
    slope = {"id": "s1_s", "form": "slope", "title": "売上高（億円）", "unit": "億円", "caption": "c",
             "judgment": "j", "labels": ["2020", "2024"], "notes": ["青＝上昇、赤＝下落、灰＝横ばい"],
             "series": [{"name": "A社", "role": "emphasis", "direction": "up", "values": [100, 130],
                         "basis": ["公表", "公表"], "sources": src(2)},
                        {"name": "B社", "role": "context", "direction": "down", "values": [80, 60],
                         "basis": ["公表", "二次"], "sources": src(2)}]}
    period = {"id": "s1_q", "form": "line_period", "title": "出荷台数（万台）", "unit": "万台", "caption": "c",
              "judgment": "j", "labels": ["2023Q1", "2023Q2", "2023Q3", "2023Q4"],
              "x": [2023.0, 2023.25, 2023.5, 2023.75], "notes": [],
              "series": [{"name": "A社", "role": "emphasis", "values": [12, 13.5, None, 15],
                          "basis": ["公表", "公表", None, "推定"], "sources": src(4)},
                         {"name": "B社", "role": "context", "values": [9, 9.5, 10, 11], "basis": ["公表"] * 4,
                          "sources": [{"forecast": j == 3} for j in range(4)]}]}
    ridge = dict(copy.deepcopy(period), id="s1_r", form="ridge", y_range=[0.0, 18.0], fill=True)
    scatter = {"id": "s2_sc", "form": "scatter", "title": "売上高と営業利益率（2024年）", "unit": "%",
               "caption": "c", "judgment": "j", "labels": ["A社", "B社", "C社", "D社"], "x_title": "売上高 2024",
               "y_title": "営業利益率 2024", "x_unit": "億円", "y_unit": "%", "x_range": [0.0, 1296.0],
               "y_range": [0.0, 16.2], "emphasis": "A社", "notes": [],
               "series": [{"name": "売上高 2024", "role": "context", "values": [1200, 800, 450, 300],
                           "basis": ["公表", "公表", "公表", "推定"], "sources": [None] * 4},
                          {"name": "営業利益率 2024", "role": "context", "values": [12.5, 8.0, 15.0, 5.5],
                           "basis": ["公表"] * 4, "sources": [None] * 4}]}
    heat = {"id": "s2_hm", "form": "heatmap", "title": "売上高の推移（億円）", "unit": "億円", "caption": "c",
            "judgment": "j", "labels": ["2021", "2022", "2023", "2024"], "v_range": [40.0, 130.0],
            "diverging": False, "decimals": 0, "notes": [],
            "series": [{"name": "A社", "role": "emphasis", "values": [100, 110, None, 130],
                        "basis": ["公表", "公表", None, "推定"], "sources": [None] * 4},
                       {"name": "B社", "role": "context", "values": [80, 70, 60, 40], "basis": ["公表"] * 4,
                        "sources": [None] * 4}]}
    old = [bars, dict(copy.deepcopy(bars), id="o_hbar", form="hbar"), stack,
           dict(copy.deepcopy(stack), id="o_sbar", form="stacked_bar"), line]
    return old, [donut, slope, period, ridge, scatter, heat]


class TestOtherFormsUntouched:
    def test_the_form_lists(self):
        assert RP._STAGE3_FORMS == ("flow",)
        assert RP._NEW_FORMS[:7] == RP._STAGE1_FORMS + RP._STAGE2_FORMS + RP._STAGE3_FORMS   # (stage 4 adds its own)
        assert RP._DRAWN_FORMS == ("bar", "hbar", "stacked_bar", "stacked_hbar", "line_xy")

    def test_they_never_take_the_stage_3_code(self, tmp_path, monkeypatch):
        def boom(*args, **kwargs):
            raise AssertionError("another form went through the stage-3 code")
        for name in ("_draw_flow", "_flow_columns", "_flow_ease"):
            monkeypatch.setattr(RP, name, boom)
        old, new = _other_panels()
        for panel in old + new:
            for style in (("classic", "enhanced") if panel in old else ("enhanced",)):
                qa = {}
                path = render_png(copy.deepcopy(panel), tmp_path / f"{style}_{panel['id']}.png", style=style, qa=qa)
                assert path.exists()
                assert not {"bands", "left_nodes", "right_nodes", "thin_bands", "band_labels"} & set(qa)

    def test_rendering_is_repeatable_around_a_flow_chart(self, tmp_path):
        """Drawing a flow chart leaves no state behind (rcParams, pyplot,
        font cache): every other form gives the same bytes before and after."""
        old, new = _other_panels()
        for panel in old + new:
            for style in (("classic", "enhanced") if panel in old else ("enhanced",)):
                first = render_png(copy.deepcopy(panel), tmp_path / "a.png", style=style).read_bytes()
                for build_ in (flow, flow_max):
                    render_png(build_(), tmp_path / "n.png", style="enhanced")
                again = render_png(copy.deepcopy(panel), tmp_path / "b.png", style=style).read_bytes()
                assert first == again, (style, panel["id"])

    def test_an_unknown_form_is_still_refused_in_both_styles(self, tmp_path):
        for style in ("classic", "enhanced"):
            with pytest.raises(ValueError, match="描画できません"):
                render_png(dict(flow(), form="sankey"), tmp_path / "x.png", style=style)

    def test_the_renderer_does_not_import_the_gates(self):
        import inspect
        source = inspect.getsource(RP)
        assert "from .forms" not in source and "import forms" not in source and "chartkit.forms" not in source
