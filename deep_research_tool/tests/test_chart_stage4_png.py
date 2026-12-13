"""
Charts, stage 4a — the PNG side (enhanced only): bubble and rank. The
panels are built by hand from the renderer contract (resolved panels;
ranges, ranks, decimals and notes written by the spec).
- both forms draw: 1100 px wide, at most a page high, nothing cut or
  printed over something else, the layout facts are reported
- bubble: one circle per entity at its two values, its AREA proportional
  to the third value (largest = the fixed top radius, a visibility floor
  for the tiny ones), translucent, the largest drawn first, hollow when
  any of the three values is not 公表 or is a forecast, every circle named
  beside it or tied to it by a thin line, a size key with the largest and
  the smallest circle at their drawn radii and their real values
- rank: one line per series through (period, rank), 1 at the top, ticks
  '1位' … 'n位', a marker at every period, hollow markers and dashed
  forecast segments, 'name  value' at both ends, labels apart, no legend
  of series
- classic refuses the two forms; a broken contract is an error; the other
  forms never take the stage-4 code
Nothing here depends on a font's text widths: structure, counts, order,
proportions and no-overlap facts measured on the figure. No paid API, no
network.
"""

import copy
import importlib
import math
import random
from decimal import ROUND_HALF_UP, Decimal

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
from matplotlib.colors import to_hex, to_rgba  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PIL import Image  # noqa: E402

from deep_research_tool.chartkit import render_png  # noqa: E402

RP = importlib.import_module("deep_research_tool.chartkit.render_png")

QA_KEYS = {"size_px", "spill", "label_overlaps", "tick_overlaps", "label_on_title", "label_on_ticks",
           "value_lim", "plot_in"}
SIZE_NOTE = "円の面積＝従業員数 2024（人）"
FLOOR_NOTE = "値が最大の約 1.3% に満たない円は、見える最小の大きさで描いています（面積は値に比例していません）"
FLOOR_MARK = "（最小サイズ）"
DROPPED_NOTE = "片方の値しかない 3 件は描いていません"
RANK_NOTE = "順位は、図に載せた {n} 系列の中での値の大きい順です（プログラムが計算）"
TIE_NOTE = "同じ値は同じ順位です"
NAMES = ["トヨタ自動車", "本田技研工業", "日産自動車", "スズキ", "マツダ", "SUBARU", "三菱自動車工業", "いすゞ自動車",
         "International Business Machines Corporation", "ダイハツ工業株式会社（トヨタグループ）", "日野自動車",
         "Volkswagen AG"]


def _pad(values, share=0.14):
    lo, hi = min(values), max(values)
    d = (hi - lo) * share
    return [lo - d, hi + d]


def bubble():
    return {"id": "s4_bb", "form": "bubble", "title": "売上高と営業利益率（2024年）", "unit": "%", "caption": "c",
            "judgment": "j", "labels": ["A社", "B社", "C社", "D社"], "x_title": "売上高 2024",
            "y_title": "営業利益率 2024", "x_unit": "億円", "y_unit": "%", "x_range": [174.0, 1326.0],
            "y_range": [4.17, 16.33], "emphasis": "A社", "size_title": "従業員数 2024", "size_unit": "人",
            "size_range": [900.0, 12000.0], "notes": [SIZE_NOTE],
            "series": [{"name": "売上高 2024", "role": "context", "values": [1200, 800, 450, 300],
                        "basis": ["公表", "公表", "公表", "推定"], "sources": [None] * 4},
                       {"name": "営業利益率 2024", "role": "context", "values": [12.5, 8.0, 15.0, 5.5],
                        "basis": ["公表"] * 4, "sources": [None] * 4},
                       {"name": "従業員数 2024", "role": "context", "values": [12000, 7000, 2500, 900],
                        "basis": ["公表"] * 4, "sources": [None] * 4}]}


def _bubble_of(pid, labels, xs, ys, zs, emphasis=None, notes=None):
    panel = bubble()
    n = len(labels)
    # (as the spec writes them: the floor value, and its note right after
    # notes[0] when a value is below it)
    floor = float(max(zs)) * (3 / 26) ** 2
    notes = list(notes or [SIZE_NOTE])
    if min(zs) < floor:
        notes.insert(1, FLOOR_NOTE)
    panel.update(id=pid, labels=list(labels), x_range=_pad(xs), y_range=_pad(ys), emphasis=emphasis,
                 size_range=[float(min(zs)), float(max(zs))], size_floor=floor, notes=notes)
    for s, values in zip(panel["series"], (xs, ys, zs)):
        s.update(values=list(values), basis=["公表"] * n, sources=[None] * n)
    return panel


def bubble_max(emphasis="トヨタ自動車", hollow=False):
    """12 entities: sizes spanning 1 : 17,800 (four at the floor), small
    circles inside large ones, negative x and y, long names."""
    xs = [1250000, 820000, 815000, 818000, 400000, 395000, 120000, 118000, -50000, 640000, 1100000, 1105000]
    ys = [8.5, 5.1, 5.0, 5.4, -2.5, -2.4, 12.0, 12.1, -6.0, 3.0, 8.4, 8.9]
    zs = [370000, 190000, 130000, 70000, 48000, 37, 14000, 90, 3000, 250000, 660000, 500]
    panel = _bubble_of("s4_bbm", NAMES, xs, ys, zs, emphasis, [SIZE_NOTE, DROPPED_NOTE])
    panel["x_unit"] = "百万円"
    if hollow:
        panel["series"][1]["basis"] = ["推定"] * 12
    else:
        panel["series"][0]["basis"][3] = "推定"
        panel["series"][2]["basis"][9] = "二次"
    return panel


def bubble_overlap():
    """Circles on top of each other, two of them forecasts."""
    xs = [100, 104, 108, 103, 140, 141, 60, 62]
    ys = [10, 10.4, 9.8, 11, 20, 20.3, 5, 5.1]
    zs = [900, 800, 700, 50, 1000, 20, 400, 390]
    panel = _bubble_of("s4_bbo", NAMES[:8], xs, ys, zs)
    for s in panel["series"]:
        s["sources"] = [{"forecast": j in (1, 5)} for j in range(8)]
    return panel


def bubble_wide():
    """Sizes 1 : 10,000 exactly."""
    return _bubble_of("s4_bbw", ["A社", "B社", "C社", "D社", "E社"], [10, 20, 30, 40, 50], [5, -3, 8, 1, 4],
                      [10000, 2500, 100, 4, 1], "C社")


def bubble_random(seed):
    r = random.Random(seed)
    n = r.randint(4, 12)
    labels = r.sample(NAMES + ["A社", "B社", "Z", "X Corp", "ソニーグループ"], n)
    if seed % 3 == 0:
        xs, ys = [r.uniform(-50, 100) for _ in range(n)], [r.uniform(-20, 40) for _ in range(n)]
    elif seed % 3 == 1:
        centres = [(r.uniform(10, 90), r.uniform(-10, 30)) for _ in range(r.randint(1, 3))]
        picks = [r.choice(centres) for _ in range(n)]
        xs, ys = [cx + r.gauss(0, 4) for cx, _cy in picks], [cy + r.gauss(0, 2) for _cx, cy in picks]
    else:
        xs = [10 + 80 * i / (n - 1) for i in range(n)]
        ys = [5 + 2 * i + r.gauss(0, 0.5) for i in range(n)]
    zs = [round(10 ** r.uniform(0, 4), 1) for _ in range(n)]
    panel = _bubble_of(f"s4_bbr{seed}", labels, [round(v, 2) for v in xs], [round(v, 2) for v in ys], zs,
                       r.choice([None, labels[0]]))
    for j in range(n):
        if r.random() < 0.2:
            panel["series"][r.randrange(3)]["basis"][j] = "推定"
    return panel


def _ranks(table):
    return [[1 + sum(1 for other in table if other[j] > row[j]) for j in range(len(row))] for row in table]


def _rank_of(pid, names, table, labels, x, decimals=0, emphasis=None, unit="万台", estimated=(), forecasts=0):
    ranks = _ranks(table)
    n = len(labels)
    order = sorted(range(len(names)), key=lambda i: (ranks[i][-1], ranks[i][0], i))
    tie = any(len({r[j] for r in ranks}) < len(ranks) for j in range(n))
    series = []
    for i in order:
        basis = ["公表"] * n
        for a, b in estimated:
            if a == i:
                basis[b] = "推定"
        series.append({"name": names[i], "role": "emphasis" if names[i] == emphasis else "context",
                       "values": list(table[i]), "ranks": ranks[i], "basis": basis,
                       "sources": [{"forecast": j >= n - forecasts} for j in range(n)]})
    return {"id": pid, "form": "rank", "title": f"出荷台数（{unit}）", "unit": unit, "caption": "c", "judgment": "j",
            "labels": list(labels), "x": list(x), "n": len(names), "decimals": decimals,
            "notes": [RANK_NOTE.format(n=len(names))] + ([TIE_NOTE] if tie else []), "series": series}


def rank():
    return _rank_of("s4_rk", ["A社", "B社", "C社", "D社"],
                    [[120, 118, 115, 112], [80, 95, 110, 130], [90, 92, 94, 96], [40, 45, 60, 70]],
                    ["2021", "2022", "2023", "2024"], [2021.0, 2022.0, 2023.0, 2024.0], emphasis="B社",
                    estimated=[(0, 3)])


def rank_tie_ends(emphasis=None):
    """The review's case: two series tied at BOTH ends that cross in between."""
    return _rank_of("s4_rkt", ["A社", "B社", "C社"], [[100, 120, 80, 100], [100, 80, 120, 100], [50, 100, 100, 50]],
                    ["2021", "2022", "2023", "2024"], [2021.0, 2022.0, 2023.0, 2024.0], emphasis=emphasis)


def rank_rounding():
    """Values that a binary float rounds the wrong way at 2 decimals."""
    return _rank_of("s4_rkh", ["A社", "B社", "C社"], [[2.675, 1.5, 1.115], [0.125, 2.5, 1.005], [-0.004, 0.5, 0.045]],
                    ["2022", "2023", "2024"], [2022.0, 2023.0, 2024.0], decimals=2)


def rank_min():
    """3 series, 3 periods, ties at both ends."""
    return _rank_of("s4_rk3", ["A社", "B社", "C社"], [[10, 10, 12], [10, 11, 11], [5, 12, 12]],
                    ["2022", "2023", "2024"], [2022.0, 2023.0, 2024.0])


def rank_max(emphasis=None, seed=3, pid="s4_rkm", series=8, periods=24):
    """8 series over 24 quarters: many crossings, a tie at each end, long
    names, values that are not 公表, three forecast quarters."""
    r = random.Random(seed)
    labels = [f"{2019 + q // 4}Q{q % 4 + 1}" for q in range(periods)]
    x = [2019 + q / 4 for q in range(periods)]
    table = []
    for i in range(series):
        v = 1250000 / (1 + 0.25 * i)
        row = []
        for _q in range(periods):
            v *= 1 + r.uniform(-0.12, 0.14)
            row.append(round(v, 1))
        table.append(row)
    table[1][0] = table[2][0]
    table[-1][-1] = table[-2][-1]
    names = (NAMES[:5] + NAMES[8:10] + ["Volkswagen AG"])[:series]
    return _rank_of(pid, names, table, labels, x, decimals=1, emphasis=emphasis, unit="百万円",
                    estimated=[(2, 1), (2, 2), (0, periods - 1)], forecasts=min(3, periods - 2))


EXAMPLES = {"bubble": bubble, "rank": rank}
LIMITS = {"bubble_max": bubble_max, "bubble_max_plain": lambda: bubble_max(None),
          "bubble_hollow": lambda: bubble_max(hollow=True), "bubble_overlap": bubble_overlap,
          "bubble_wide": bubble_wide, "rank_min": rank_min, "rank_max": rank_max, "rank_tie_ends": rank_tie_ends,
          "rank_rounding": rank_rounding,
          "rank_max_emphasis": lambda: rank_max("日産自動車"),
          "rank_8x3": lambda: rank_max(periods=3, pid="s4_rk83"),
          "rank_3x24": lambda: rank_max(series=3, pid="s4_rk324")}


@pytest.fixture
def draw(tmp_path, monkeypatch):
    """Render a panel and hand back (figure, qa, path); the figure is the
    one that was saved."""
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
    """The text's box as it is drawn (its own size, weight and line spacing)."""
    return artist.get_window_extent(renderer=fig._get_renderer())


def _crossing(a, b):
    return min(a.x1, b.x1) - max(a.x0, b.x0) > 1 and min(a.y1, b.y1) - max(a.y0, b.y0) > 1


# --- bubble helpers --------------------------------------------------------

def _bubbles(ax):
    return [ln for ln in ax.lines if ln.get_gid() == RP._BUBBLE_GID]


def _radius_px(fig, ln):
    return ln.get_markersize() / 2 * fig.dpi / 72.0


def _edge_dist(b, x, y, r):
    """px from a box to a circle's edge (0 when they touch or cross)."""
    return max(0.0, math.hypot(max(b.x0 - x, 0, x - b.x1), max(b.y0 - y, 0, y - b.y1)) - r)


def _bubble_layout(fig, panel):
    """Measured on the figure, per name: (nearest to its own circle,
    tied to it by a leader, lies on some circle)."""
    ax = fig.axes[0]
    n = len(panel["labels"])
    marks = _bubbles(ax)
    pts = ax.transData.transform(list(zip(panel["series"][0]["values"], panel["series"][1]["values"])))
    radii = [_radius_px(fig, ln) for ln in marks]
    leaders = [ax.transData.transform(list(zip(ln.get_xdata(), ln.get_ydata())))
               for ln in ax.lines if ln.get_gid() == RP._LEADER_GID]
    out = []
    for j, t in enumerate(ax.texts[:n]):
        b = _box(fig, t)
        dist = [_edge_dist(b, x, y, r) for (x, y), r in zip(pts, radii)]
        tied = False
        for (sx, sy), (ex, ey) in leaders:
            at_point = math.hypot(sx - pts[j][0], sy - pts[j][1]) <= radii[j] + 3
            at_name = b.x0 - 2 <= ex <= b.x1 + 2 and b.y0 - 2 <= ey <= b.y1 + 2
            tied = tied or (at_point and at_name)
        on = any(math.hypot(max(b.x0 - x, 0, x - b.x1), max(b.y0 - y, 0, y - b.y1)) < r - 1.5
                 for (x, y), r in zip(pts, radii))
        out.append((dist[j] <= min(dist) + 0.5, tied, on))
    return out


def _check_bubble_names(fig, qa, panel):
    ax = fig.axes[0]
    n = len(panel["labels"])
    names = ax.texts[:n]
    assert [_squeeze(t.get_text()) for t in names] == [_squeeze(str(v)) for v in panel["labels"]]
    boxes = [_box(fig, t) for t in names]
    plot = ax.get_window_extent(renderer=fig._get_renderer())
    for b in boxes:
        assert plot.x0 - 1 <= b.x0 and b.x1 <= plot.x1 + 1 and plot.y0 - 1 <= b.y0 and b.y1 <= plot.y1 + 1
    assert not any(_crossing(boxes[a], boxes[b]) for a in range(n) for b in range(a + 1, n))
    layout = _bubble_layout(fig, panel)
    # every name reads as its own circle's: nearest to it, or tied to it by a line
    assert all(near or tied for near, tied, _on in layout)
    assert qa["label_misattached"] == 0
    assert qa["label_leaders"] == sum(1 for ln in ax.lines if ln.get_gid() == RP._LEADER_GID)
    assert sum(1 for _n, tied, _o in layout if tied) == qa["label_leaders"]
    return layout


# --- rank helpers ----------------------------------------------------------

def _rank_parts(ax, i):
    lines = [ln for ln in ax.lines if ln.get_gid() == f"{RP._RANK_LINE_GID}-{i}"]
    return ([ln for ln in lines if ln.get_linestyle() != "None"], [ln for ln in lines if ln.get_linestyle() == "None"])


def _rank_labels(ax, panel):
    n = len(panel["series"])
    return ax.texts[0:2 * n:2], ax.texts[1:2 * n:2]


def _rounded(v, decimals):
    """The rule both renderers share: half away from zero on the number's
    shortest decimal form, no minus sign on a zero."""
    q = Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    return f"{abs(q) if q == 0 else q:,f}"


def _rank_text(panel, i, j):
    s = panel["series"][i]
    return _squeeze(s["name"] + _rounded(s["values"][j], panel["decimals"]))


def _luminance(color):
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgba(color)[:3]]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _on_white(color):
    return 1.05 / (_luminance(color) + 0.05)


class TestBothFormsDraw:
    @pytest.mark.parametrize("form", list(EXAMPLES))
    @pytest.mark.parametrize("embed", [True, False])
    def test_the_contract_example(self, draw, form, embed):
        panel = EXAMPLES[form]()
        before = copy.deepcopy(panel)
        fig, qa, path = draw(panel, embed_text=embed)
        _clean(qa)
        assert panel == before                       # the panel is read, never changed
        with Image.open(path) as im:
            assert im.size == tuple(qa["size_px"])
            assert im.size[0] == 1100 and im.size[1] <= 2100
        assert len(fig.axes) == 1

    @pytest.mark.parametrize("name", list(LIMITS))
    @pytest.mark.parametrize("embed", [True, False])
    def test_the_limits(self, draw, name, embed):
        fig, qa, path = draw(LIMITS[name](), embed_text=embed)
        _clean(qa)
        with Image.open(path) as im:
            assert im.size[0] == 1100 and im.size[1] <= 2100

    @pytest.mark.parametrize("form", list(EXAMPLES))
    def test_text_is_left_out_without_embed_text(self, draw, form):
        panel = EXAMPLES[form]()
        panel.update(title="図の題名ですよ", caption="出所の説明文", judgment="見どころの文")
        fig, _qa, _path = draw(panel, embed_text=False)
        texts = " ".join(t.get_text() for t in fig.texts)
        assert "図の題名" not in texts and "出所の説明文" not in texts and "見どころ" not in texts
        fig, _qa, _path = draw(panel, embed_text=True)
        texts = _squeeze(" ".join(t.get_text() for t in fig.texts))
        assert "図の題名ですよ" in texts and "出所の説明文" in texts and "見どころの文" in texts

    @pytest.mark.parametrize("form", list(EXAMPLES))
    def test_a_long_title_and_caption_stay_inside(self, draw, form):
        panel = EXAMPLES[form]()
        panel.update(title="とても長い題名を持つ図の表題がここに入りますそして続きます" * 2,
                     caption="出所: International Organization of Motor Vehicle Manufacturers " * 3,
                     judgment="読み取りの要点を長く書いた文です。" * 4)
        _fig, qa, _path = draw(panel)
        _clean(qa)

    @pytest.mark.parametrize("name", ["bubble", "bubble_max", "rank", "rank_max"])
    def test_the_specs_notes_are_printed_verbatim_and_first(self, draw, name):
        panel = {**EXAMPLES, **LIMITS}[name]()
        fig, _qa, _path = draw(panel)
        got = [_squeeze(t) for t in _legend_texts(fig)]
        for note in panel["notes"]:
            assert _squeeze(note) in got
        # the notes are one block in the spec's order, printed FIRST: over the encoding key
        fig.draw(fig._get_renderer())                # (a legend lays its rows out when it is drawn)
        block = fig.legends[-1]
        assert [_squeeze(t.get_text()) for t in block.get_texts()] == [_squeeze(n) for n in panel["notes"]]
        rows = [_box(fig, t) for t in block.get_texts()]
        assert all(a.y0 > b.y1 - 1 for a, b in zip(rows, rows[1:]))          # notes[0] on top
        # (compared text to text: the legends' invisible frames carry padding
        # whose size depends on the font, and may touch by a pixel or two)
        lowest_note = min(r.y0 for r in rows)
        for other in fig.legends[:-1]:
            for t in other.get_texts():
                assert _box(fig, t).y1 <= lowest_note + 1
        assert len(fig.legends) == 2                 # (all four have an encoding key)


class TestBubble:
    @pytest.mark.parametrize("build", [bubble, bubble_max, bubble_overlap, bubble_wide])
    def test_one_circle_per_entity_at_its_two_values(self, draw, build):
        panel = build()
        fig, qa, _path = draw(panel)
        marks = _bubbles(fig.axes[0])
        assert len(marks) == len(panel["labels"]) == qa["bubbles"]
        for j, ln in enumerate(marks):
            assert ln.get_marker() == "o" and ln.get_linestyle() == "None"
            assert float(ln.get_xdata()[0]) == panel["series"][0]["values"][j]
            assert float(ln.get_ydata()[0]) == panel["series"][1]["values"][j]

    @pytest.mark.parametrize("build", [bubble, bubble_max, bubble_overlap, bubble_wide])
    def test_the_area_is_proportional_to_the_value(self, draw, build):
        panel = build()
        fig, qa, _path = draw(panel)
        marks = _bubbles(fig.axes[0])
        sizes = panel["series"][2]["values"]
        top = panel["size_range"][1]
        to_px = 200 / 72.0                           # points -> px of the 1100 px image
        radii = [ln.get_markersize() / 2 * to_px for ln in marks]
        assert max(radii) == pytest.approx(RP._BUBBLE_R_MAX) and radii[sizes.index(top)] == max(radii)
        floored = 0
        for r, v in zip(radii, sizes):
            exact = RP._BUBBLE_R_MAX * math.sqrt(v / top)
            if exact >= RP._BUBBLE_R_MIN:
                assert r == pytest.approx(exact)
                assert (r / max(radii)) ** 2 == pytest.approx(v / top)      # area, not radius
            else:
                floored += 1
                assert r == pytest.approx(RP._BUBBLE_R_MIN)
        assert qa["bubble_floored"] == floored
        assert qa["bubble_radii"] == [pytest.approx(r, abs=0.006) for r in radii]

    def test_sizes_spanning_1_to_10000_keep_the_small_ones_visible(self, draw):
        panel = bubble_wide()
        fig, qa, _path = draw(panel)
        assert qa["bubble_radii"] == [26.0, 13.0, 3.0, 3.0, 3.0] and qa["bubble_floored"] == 3
        assert qa["bubble_radii"][2] != pytest.approx(26.0 * math.sqrt(100 / 10000))     # (2.6 px: the floor)

    @pytest.mark.parametrize("build", [bubble, bubble_max, bubble_overlap])
    def test_the_largest_is_drawn_first_and_all_are_translucent(self, draw, build):
        panel = build()
        fig, _qa, _path = draw(panel)
        marks = _bubbles(fig.axes[0])
        sizes = panel["series"][2]["values"]
        by_depth = sorted(range(len(marks)), key=lambda j: marks[j].get_zorder())
        assert [sizes[j] for j in by_depth] == sorted(sizes, reverse=True)
        assert len({ln.get_zorder() for ln in marks}) == len(marks)
        names = fig.axes[0].texts[:len(marks)]
        assert min(t.get_zorder() for t in names) > max(ln.get_zorder() for ln in marks)
        for ln in marks:
            face = ln.get_markerfacecolor()
            if face != "none":
                assert to_rgba(face)[3] == pytest.approx(RP._BUBBLE_ALPHA) and 0.4 <= RP._BUBBLE_ALPHA <= 0.7
                assert to_hex(face) == to_hex(ln.get_markeredgecolor())      # outline in the same colour
            assert to_rgba(ln.get_markeredgecolor())[3] == 1.0
            assert not ln.get_clip_on()              # nothing is clipped at the axes box

    def test_a_circle_is_hollow_when_any_of_the_three_values_is_not_published(self, draw):
        for k in range(3):
            panel = bubble()
            for s in panel["series"]:
                s["basis"] = ["公表"] * 4
            panel["series"][k]["basis"][2] = "二次"
            fig, qa, _path = draw(panel)
            faces = [ln.get_markerfacecolor() for ln in _bubbles(fig.axes[0])]
            assert [f == "none" for f in faces] == [False, False, True, False]
            assert qa["bubble_hollow"] == 1
            assert RP.HOLLOW_NOTE in _legend_texts(fig)

    def test_a_forecast_is_hollow_with_the_forecast_note(self, draw):
        for k in range(3):
            panel = bubble()
            for s in panel["series"]:
                s["basis"] = ["公表"] * 4
            panel["series"][k]["sources"] = [{"forecast": j == 1} for j in range(4)]
            fig, _qa, _path = draw(panel)
            faces = [ln.get_markerfacecolor() for ln in _bubbles(fig.axes[0])]
            assert [f == "none" for f in faces] == [False, True, False, False]
            assert RP.FORECAST_NOTE in _legend_texts(fig) and RP.HOLLOW_NOTE not in _legend_texts(fig)

    def test_no_hollow_note_when_everything_is_published(self, draw):
        panel = bubble()
        panel["series"][0]["basis"] = ["公表"] * 4
        fig, qa, _path = draw(panel)
        assert qa["bubble_hollow"] == 0
        assert RP.HOLLOW_NOTE not in _legend_texts(fig) and RP.FORECAST_NOTE not in _legend_texts(fig)

    def test_all_hollow_still_draws_every_circle(self, draw):
        panel = bubble_max(hollow=True)
        fig, qa, _path = draw(panel)
        assert qa["bubble_hollow"] == 12
        assert all(ln.get_markerfacecolor() == "none" for ln in _bubbles(fig.axes[0]))
        _check_bubble_names(fig, qa, panel)

    def test_colours_follow_the_emphasis(self, draw):
        fig, _qa, _path = draw(bubble())
        edges = [to_hex(ln.get_markeredgecolor()) for ln in _bubbles(fig.axes[0])]
        assert edges == [RP.ROLE["emphasis"]] + [RP.ROLE["context"]] * 3
        for emphasis in (None, "載っていない会社"):
            fig, _qa, _path = draw(dict(bubble(), emphasis=emphasis))
            assert {to_hex(ln.get_markeredgecolor()) for ln in _bubbles(fig.axes[0])} == {RP.CAT[0]}

    @pytest.mark.parametrize("build", [bubble, bubble_max, bubble_overlap])
    def test_both_ranges_are_exactly_as_given_and_the_circles_stay_in_the_image(self, draw, build):
        panel = build()
        fig, qa, _path = draw(panel)
        ax = fig.axes[0]
        assert tuple(ax.get_xlim()) == tuple(panel["x_range"]) == qa["x_lim"]
        assert tuple(ax.get_ylim()) == tuple(panel["y_range"]) == qa["y_lim"]
        assert qa["bubbles_outside"] == 0
        w, h = fig.bbox.width, fig.bbox.height
        for ln in _bubbles(ax):
            x, y = ax.transData.transform((ln.get_xdata()[0], ln.get_ydata()[0]))
            r = _radius_px(fig, ln)
            assert r <= x <= w - r and r <= y <= h - r

    def test_a_circle_at_the_corner_of_the_ranges_is_not_cut(self, draw):
        panel = bubble()
        panel.update(x_range=[300.0, 1200.0], y_range=[5.5, 15.0])      # (no padding at all)
        fig, qa, _path = draw(panel)
        assert qa["bubbles_outside"] == 0 and qa["spill"] == []
        assert all(not ln.get_clip_on() for ln in _bubbles(fig.axes[0]))

    @pytest.mark.parametrize("build,big_text,small_text", [
        (bubble, "12,000 人", "900 人"),
        (bubble_max, "660,000 人", "37 人（最小サイズ）"),
        (bubble_overlap, "1,000 人", "20 人"),
        (bubble_wide, "10,000 人", "1 人（最小サイズ）"),
    ])
    def test_the_size_key_shows_the_largest_and_the_smallest_circle_with_real_values(self, draw, build, big_text,
                                                                                    small_text):
        panel = build()
        fig, qa, _path = draw(panel)
        marks = _bubbles(fig.axes[0])
        sizes = panel["series"][2]["values"]
        # (the notes on top, under them the two key circles and the encoding notes)
        key_legend, note_legend = fig.legends
        keys = [(h, t.get_text()) for h, t in zip(key_legend.legend_handles, key_legend.get_texts())
                if t.get_text() not in (RP.HOLLOW_NOTE, RP.FORECAST_NOTE)]
        assert len(keys) == 2
        assert all(h.get_marker() == "o" and to_rgba(h.get_markerfacecolor())[3] == pytest.approx(RP._BUBBLE_ALPHA)
                   for h, _t in keys)
        (big, big_label), (small, small_label) = keys
        assert big.get_markersize() == pytest.approx(marks[sizes.index(max(sizes))].get_markersize())
        assert small.get_markersize() == pytest.approx(marks[sizes.index(min(sizes))].get_markersize())
        assert (big_label, small_label) == (big_text, small_text)
        assert [v for _r, v in qa["size_key"]] == [max(sizes), min(sizes)]
        # the key sits right under the note that says what the area means
        fig.draw(fig._get_renderer())                # (a legend lays its rows out when it is drawn)
        assert _squeeze(note_legend.get_texts()[0].get_text()) == _squeeze(panel["notes"][0])
        kb, nb = _box(fig, key_legend), _box(fig, note_legend)
        assert kb.y1 <= nb.y0 + 2
        # … and its tall circle reaches neither the notes nor the caption under it
        half = big.get_markersize() / 2 * fig.dpi / 72.0
        mid = (kb.y0 + kb.y1) / 2
        below = max(_box(fig, t).y1 for t in fig.texts if _box(fig, t).y1 < mid)
        assert mid + half < min(_box(fig, t).y0 for t in note_legend.get_texts()) and mid - half > below

    def test_a_value_below_the_floor_is_drawn_at_the_smallest_radius_and_marked(self, draw):
        panel = bubble()
        floor = 12000.0 * (3 / 26) ** 2              # 159.76…
        panel["series"][2]["values"] = [12000, 7000, 160, 159]
        panel.update(size_range=[159.0, 12000.0], size_floor=floor, notes=[SIZE_NOTE, FLOOR_NOTE])
        fig, qa, _path = draw(panel)
        _clean(qa)
        assert qa["bubble_floored"] == 1 and qa["size_floor"] == floor
        assert qa["bubble_radii"][3] == 3.0 and qa["bubble_radii"][2] == pytest.approx(3.0, abs=0.01)
        assert qa["bubble_radii"][2] >= 3.0
        key = [t.get_text() for t in fig.legends[0].get_texts()]
        assert key[:2] == ["12,000 人", "159 人（最小サイズ）"]
        assert [_squeeze(t.get_text()) for t in fig.legends[1].get_texts()] == [_squeeze(SIZE_NOTE),
                                                                              _squeeze(FLOOR_NOTE)]
        # a hand-built panel without size_floor: the same circles and the same key
        del panel["size_floor"]
        fig2, qa2, _path = draw(panel)
        assert qa2["bubble_radii"] == qa["bubble_radii"] and qa2["bubble_floored"] == 1
        assert [t.get_text() for t in fig2.legends[0].get_texts()][:2] == key[:2]
        # nothing below the floor: no mark
        panel["series"][2]["values"] = [12000, 7000, 160, 160]
        panel.update(size_range=[160.0, 12000.0], notes=[SIZE_NOTE])
        fig3, qa3, _path = draw(panel)
        assert qa3["bubble_floored"] == 0
        assert [t.get_text() for t in fig3.legends[0].get_texts()][:2] == ["12,000 人", "160 人"]
        assert FLOOR_MARK not in "".join(_legend_texts(fig3))

    def test_the_size_key_keeps_a_decimal_value_as_it_is(self, draw):
        panel = bubble()
        panel["series"][2]["values"] = [1234.5, 700, 250, 0.25]
        panel["size_range"] = [0.25, 1234.5]
        fig, _qa, _path = draw(panel)
        texts = _legend_texts(fig)
        assert "1,234.5 人" in texts and "0.25 人（最小サイズ）" in texts
        # nothing is rounded: the value's own digits
        for value, text in ((1234567.891, "1,234,567.891 人"), (2.675, "2.675 人"), (1.0000005, "1.0000005 人"),
                            (1250000, "1,250,000 人")):
            panel["series"][2]["values"] = [value, value / 2, value / 3, value / 4]
            panel["size_range"] = [value / 4, value]
            fig, _qa, _path = draw(panel)
            assert _legend_texts(fig)[0] == text

    @pytest.mark.parametrize("build", [bubble, bubble_max, lambda: bubble_max(None), bubble_overlap, bubble_wide])
    def test_every_circle_is_named_and_the_name_reads_as_its_own(self, draw, build):
        panel = build()
        fig, qa, _path = draw(panel)
        layout = _check_bubble_names(fig, qa, panel)
        # no name lies on a circle (there is room in all of these)
        assert not any(on for _n, _t, on in layout) and qa["label_on_marks"] == 0

    def test_a_name_beside_a_large_circle_clears_its_radius(self, draw):
        panel = bubble()
        fig, _qa, _path = draw(panel)
        ax = fig.axes[0]
        for ln, t in zip(_bubbles(ax), ax.texts[:4]):
            x, y = ax.transData.transform((ln.get_xdata()[0], ln.get_ydata()[0]))
            b = _box(fig, t)
            gap = math.hypot(max(b.x0 - x, 0, x - b.x1), max(b.y0 - y, 0, y - b.y1)) - _radius_px(fig, ln)
            assert 1.0 <= gap <= 0.3 * fig.dpi          # beside its own circle, off it

    def test_a_small_circle_inside_a_large_one_gets_a_leader(self, draw):
        panel = bubble_overlap()
        fig, qa, _path = draw(panel)
        layout = _check_bubble_names(fig, qa, panel)
        assert qa["label_leaders"] >= 1 and layout[5][1]             # (the 20 inside the 1,000)

    @pytest.mark.parametrize("seed", range(12))
    def test_names_are_attached_and_apart_in_random_panels(self, draw, seed):
        panel = bubble_random(seed)
        fig, qa, _path = draw(panel)
        _clean(qa)
        layout = _check_bubble_names(fig, qa, panel)
        assert sum(1 for _n, _t, on in layout if on) == 0 == qa["label_on_marks"]
        assert qa["bubbles_outside"] == 0

    def test_nothing_is_computed_no_line_and_no_series_legend(self, draw):
        panel = bubble_max()
        fig, _qa, _path = draw(panel)
        ax = fig.axes[0]
        n = len(panel["labels"])
        others = [ln for ln in ax.lines if ln.get_gid() not in (RP._BUBBLE_GID, RP._LEADER_GID)]
        # (only the two zero lines)
        assert all(ln.get_linestyle() == "-" and len(set(ln.get_xdata())) * len(set(ln.get_ydata())) == 1
                   or len(ln.get_xdata()) == 2 for ln in others) and len(others) <= 2
        texts = _legend_texts(fig)
        assert not any(s["name"] in texts for s in panel["series"])
        assert len(ax.texts) == n + 2                # the names and the two axis titles

    def test_axis_titles_carry_the_measure_and_its_unit(self, draw):
        panel = bubble()
        fig, _qa, _path = draw(panel)
        titles = [_squeeze(t.get_text()) for t in fig.axes[0].texts[4:]]
        assert titles == ["営業利益率2024（%）", "売上高2024（億円）"]

    def test_long_names_are_wrapped_with_latin_words_kept(self, draw):
        panel = bubble_max()
        fig, _qa, _path = draw(panel)
        texts = {_squeeze(t.get_text()): t.get_text() for t in fig.axes[0].texts[:12]}
        ibm = texts["InternationalBusinessMachinesCorporation"]
        assert "\n" in ibm
        assert all(line.strip() in ("International", "Business", "Machines", "Corporation", "International Business",
                                    "Business Machines", "Machines Corporation") for line in ibm.split("\n"))


class TestRank:
    @pytest.mark.parametrize("build", [rank, rank_min, rank_max])
    def test_one_line_per_series_through_period_and_rank(self, draw, build):
        panel = build()
        fig, qa, _path = draw(panel)
        ax = fig.axes[0]
        n, periods = len(panel["series"]), len(panel["labels"])
        assert qa["rank_lines"] == n and qa["rank_periods"] == periods
        for i, s in enumerate(panel["series"]):
            segments, markers = _rank_parts(ax, i)
            assert segments and markers
            got = sorted((float(x), float(y)) for ln in markers for x, y in zip(ln.get_xdata(), ln.get_ydata()))
            assert got == sorted(zip(map(float, panel["x"]), map(float, s["ranks"])))      # a marker at every period
            joined = {(float(a), float(b)) for ln in segments for a, b in zip(ln.get_xdata(), ln.get_ydata())}
            assert joined == set(got)
            assert all(ln.get_marker() == "o" for ln in markers)
        assert not [ln for ln in ax.lines if (ln.get_gid() or "").startswith(RP._RANK_LINE_GID)
                    and int(ln.get_gid().rsplit("-", 1)[1]) >= n]

    @pytest.mark.parametrize("build", [rank, rank_min, rank_max])
    def test_rank_1_is_at_the_top_with_whole_rank_ticks_only(self, draw, build):
        panel = build()
        fig, qa, _path = draw(panel)
        ax = fig.axes[0]
        n = panel["n"]
        lo, hi = ax.get_ylim()
        assert lo > hi and lo == n + 0.5 and hi == 0.5
        assert list(ax.get_yticks()) == list(range(1, n + 1))
        assert [t.get_text() for t in ax.get_yticklabels()] == [f"{k}位" for k in range(1, n + 1)]
        assert qa["value_lim"] == (1.0, float(n))
        # y is the rank: the same distance between neighbouring ranks, 1 highest on the page
        ys = [ax.transData.transform((panel["x"][0], k))[1] for k in range(1, n + 1)]
        steps = [a - b for a, b in zip(ys, ys[1:])]
        assert min(steps) > 0 and max(steps) - min(steps) < 1e-6

    def test_colours_by_series_order_without_an_emphasis(self, draw):
        panel = rank_max()
        fig, _qa, _path = draw(panel)
        ax = fig.axes[0]
        for i in range(8):
            segments, markers = _rank_parts(ax, i)
            assert {to_hex(ln.get_color()) for ln in segments} == {RP.CAT[i % 8]}
            assert {to_hex(ln.get_markeredgecolor()) for ln in markers} == {RP.CAT[i % 8]}

    def test_an_emphasised_series_is_blue_thicker_and_on_top(self, draw):
        panel = rank_max("日産自動車")
        fig, _qa, _path = draw(panel)
        ax = fig.axes[0]
        at = [s["role"] for s in panel["series"]].index("emphasis")
        width, depth = {}, {}
        for i in range(8):
            segments, _markers = _rank_parts(ax, i)
            assert {to_hex(ln.get_color()) for ln in segments} == {RP.ROLE["emphasis" if i == at else "context"]}
            width[i] = segments[0].get_linewidth()
            depth[i] = max(ln.get_zorder() for ln in segments)
        assert all(width[at] > width[i] and depth[at] > depth[i] for i in range(8) if i != at)
        left, right = _rank_labels(ax, panel)
        assert left[at].get_color() == right[at].get_color() == "#0b0b0b"

    def test_a_value_that_is_not_published_is_a_hollow_marker(self, draw):
        panel = rank()
        fig, _qa, _path = draw(panel)
        ax = fig.axes[0]
        hollow = []
        for i, s in enumerate(panel["series"]):
            for ln in _rank_parts(ax, i)[1]:
                if to_hex(ln.get_markerfacecolor()) == "#ffffff":
                    hollow += [(s["name"], float(x)) for x in ln.get_xdata()]
        assert hollow == [("A社", 2024.0)]
        assert RP.HOLLOW_NOTE in _legend_texts(fig) and RP.FORECAST_NOTE not in _legend_texts(fig)

    def test_segments_into_a_forecast_are_dashed_and_its_markers_hollow(self, draw):
        panel = rank()
        for s in panel["series"]:
            s["basis"] = ["公表"] * 4
            s["sources"] = [{"forecast": j == 3} for j in range(4)]
        fig, _qa, _path = draw(panel)
        ax = fig.axes[0]
        for i in range(4):
            segments, markers = _rank_parts(ax, i)
            dashed = [ln for ln in segments if ln.get_linestyle() != "-"]
            solid = [ln for ln in segments if ln.get_linestyle() == "-"]
            assert [list(map(float, ln.get_xdata())) for ln in dashed] == [[2023.0, 2024.0]]
            assert [list(map(float, ln.get_xdata())) for ln in solid] == [[2021.0, 2022.0, 2023.0]]
            hollow = [float(x) for ln in markers if to_hex(ln.get_markerfacecolor()) == "#ffffff"
                      for x in ln.get_xdata()]
            assert hollow == [2024.0]
        assert RP.FORECAST_NOTE in _legend_texts(fig)

    @pytest.mark.parametrize("build", [rank, rank_min, rank_max, lambda: rank_max(periods=3, pid="s4_rk83")])
    def test_both_ends_print_the_name_and_the_real_value(self, draw, build):
        panel = build()
        fig, qa, _path = draw(panel)
        ax = fig.axes[0]
        n = len(panel["series"])
        left, right = _rank_labels(ax, panel)
        assert qa["rank_labels"] == 2 * n == len(left) + len(right)
        assert [_squeeze(t.get_text()) for t in left] == [_rank_text(panel, i, 0) for i in range(n)]
        assert [_squeeze(t.get_text()) for t in right] == [_rank_text(panel, i, -1) for i in range(n)]
        if panel["id"] == "s4_rk":
            assert [t.get_text() for t in left] == ["B社  80", "A社  120", "C社  90", "D社  40"]
            assert [t.get_text() for t in right] == ["B社  130", "A社  112", "C社  96", "D社  70"]
        if panel["id"] == "s4_rk3":
            assert [t.get_text() for t in left] == ["A社  10", "C社  5", "B社  10"]
            assert [t.get_text() for t in right] == ["A社  12", "C社  12", "B社  11"]
        for i, s in enumerate(panel["series"]):
            assert left[i].xy == (panel["x"][0], s["ranks"][0]) and right[i].xy == (panel["x"][-1], s["ranks"][-1])

    def test_values_round_half_away_from_zero_as_the_html_page_does(self, draw):
        panel = rank_rounding()
        assert [s["name"] for s in panel["series"]] == ["A社", "B社", "C社"]
        fig, qa, _path = draw(panel)
        _clean(qa)
        left, right = _rank_labels(fig.axes[0], panel)
        assert [t.get_text() for t in left] == ["A社  2.68", "B社  0.13", "C社  0.00"]      # (never '-0.00')
        assert [t.get_text() for t in right] == ["A社  1.12", "B社  1.01", "C社  0.05"]

    @pytest.mark.parametrize("decimals,texts", [
        (0, ["A社  1,235", "B社  3", "C社  0"]),          # 1234.5 -> 1,235; 2.5 -> 3
        (1, ["A社  1,234.5", "B社  2.5", "C社  0.3"]),      # 0.25 -> 0.3
        (3, ["A社  1,234.500", "B社  2.500", "C社  0.250"]),
        (4, ["A社  1,234.5000", "B社  2.5000", "C社  0.2500"]),
    ])
    def test_decimals_0_to_4_are_drawn(self, draw, decimals, texts):
        panel = _rank_of(f"s4_rkd{decimals}", ["A社", "B社", "C社"], [[1234.5, 3, 9], [2.5, 2, 8], [0.25, 1, 7]],
                         ["2022", "2023", "2024"], [2022.0, 2023.0, 2024.0], decimals=decimals)
        fig, qa, _path = draw(panel)
        _clean(qa)
        assert [t.get_text() for t in _rank_labels(fig.axes[0], panel)[0]] == texts

    def test_four_decimals_tell_close_values_apart(self, draw):
        panel = _rank_of("s4_rkc", ["A社", "B社", "C社"], [[0.12345, 3, 9], [0.1234, 2, 8], [0.12335, 1, 7]],
                         ["2022", "2023", "2024"], [2022.0, 2023.0, 2024.0], decimals=4)
        fig, _qa, _path = draw(panel)
        assert [t.get_text() for t in _rank_labels(fig.axes[0], panel)[0]] == ["A社  0.1235", "B社  0.1234",
                                                                              "C社  0.1234"]

    def test_series_tied_at_both_ends_are_told_apart_by_colour(self, draw):
        panel = rank_tie_ends()
        assert [(s["name"], s["ranks"][0], s["ranks"][-1]) for s in panel["series"]] == [
            ("A社", 1, 1), ("B社", 1, 1), ("C社", 3, 3)]
        fig, qa, _path = draw(panel)
        _clean(qa)
        self._check_labels(fig, qa, panel)
        ax = fig.axes[0]
        left, right = _rank_labels(ax, panel)
        assert [t.get_text() for t in left] == ["A社  100", "B社  100", "C社  50"]
        tones = []
        for i in range(3):
            segments, _markers = _rank_parts(ax, i)
            line = to_hex(segments[0].get_color())
            assert line == RP.CAT[i]
            tone = to_hex(left[i].get_color())
            assert tone == to_hex(right[i].get_color())          # the name and the value, at both ends
            # the line's own hue (the same or a darker shade of it), readable as text
            ratio = [t / c for t, c in zip(to_rgba(tone)[:3], to_rgba(line)[:3]) if c > 0.02]
            assert max(ratio) - min(ratio) < 0.05 and 0.5 < min(ratio) <= 1.0
            assert _on_white(tone) >= 4.5
            tones.append(tone)
        assert len(set(tones)) == 3

    def test_every_categorical_colour_reads_as_text(self, draw):
        panel = rank_max()
        fig, _qa, _path = draw(panel)
        left, right = _rank_labels(fig.axes[0], panel)
        tones = [to_hex(t.get_color()) for t in left]
        assert tones == [to_hex(t.get_color()) for t in right] and len(set(tones)) == 8
        assert all(_on_white(tone) >= 4.5 for tone in tones)
        assert _on_white(RP.CAT[3]) < 3                  # (the yellow as it is would not read)

    def test_with_an_emphasis_the_labels_stay_ink(self, draw):
        panel = rank_tie_ends("B社")
        fig, _qa, _path = draw(panel)
        left, right = _rank_labels(fig.axes[0], panel)
        for i, s in enumerate(panel["series"]):
            want = "#0b0b0b" if s["role"] == "emphasis" else RP.INK
            assert left[i].get_color() == right[i].get_color() == want

    def test_values_keep_their_decimals_and_separators(self, draw):
        panel = rank_max()
        fig, _qa, _path = draw(panel)
        left, _right = _rank_labels(fig.axes[0], panel)
        s = panel["series"][0]
        assert _rounded(s["values"][0], 1) in left[0].get_text().replace("\n", " ") and "," in left[0].get_text()
        panel = rank()
        fig, _qa, _path = draw(panel)
        assert _rank_labels(fig.axes[0], panel)[1][0].get_text() == "B社  130"

    @pytest.mark.parametrize("build", list(LIMITS[k] for k in LIMITS if k.startswith("rank")) + [rank])
    def test_labels_sit_outside_the_lines_apart_and_in_rank_order(self, draw, build):
        panel = build()
        fig, qa, _path = draw(panel)
        self._check_labels(fig, qa, panel)

    @staticmethod
    def _check_labels(fig, qa, panel):
        ax = fig.axes[0]
        n = len(panel["series"])
        left, right = _rank_labels(ax, panel)
        first = ax.transData.transform((panel["x"][0], 1))[0]
        last = ax.transData.transform((panel["x"][-1], 1))[0]
        assert first < last
        image = fig.bbox
        row = abs(ax.transData.transform((0, 1))[1] - ax.transData.transform((0, 2))[1])
        leaders = 0
        for side, labels, j in ((-1, left, 0), (1, right, -1)):
            boxes = [_box(fig, t) for t in labels]
            for b in boxes:
                assert (b.x1 < first - 2) if side < 0 else (b.x0 > last + 2)        # never on the lines
                assert image.x0 <= b.x0 and b.x1 <= image.x1 and image.y0 <= b.y0 and b.y1 <= image.y1
            assert not any(_crossing(boxes[a], boxes[b]) for a in range(n) for b in range(a + 1, n))
            # top to bottom the labels follow the ranks (ties: the series listed first on top)
            by_height = sorted(range(n), key=lambda i: -(boxes[i].y0 + boxes[i].y1))
            assert by_height == sorted(range(n), key=lambda i: (panel["series"][i]["ranks"][j], i))
            for i, b in enumerate(boxes):
                at = ax.transData.transform((panel["x"][j], panel["series"][i]["ranks"][j]))[1]
                moved = abs((b.y0 + b.y1) / 2 - at)
                gap = (first - b.x1) if side < 0 else (b.x0 - last)
                if gap > 14 * fig.dpi / 72.0:
                    leaders += 1                     # moved off its end: tied to it by a thin line
                else:
                    assert moved <= 0.3 * b.height + 1 and moved < row / 2
        drawn = [t for t in ax.texts if t.get_gid() == RP._RANK_LEADER_GID]
        assert leaders == len(drawn) == qa["rank_label_leaders"]
        ends = {(panel["x"][j], s["ranks"][j]) for s in panel["series"] for j in (0, -1)}
        assert all(tuple(t.xy) in ends and t.arrow_patch is not None for t in drawn)

    def test_tied_series_get_separate_labels(self, draw):
        panel = rank_min()
        assert [s["ranks"][0] for s in panel["series"]].count(1) == 2
        fig, qa, _path = draw(panel)
        _clean(qa)
        self._check_labels(fig, qa, panel)
        assert qa["rank_label_leaders"] >= 2         # one at each end
        assert _squeeze(TIE_NOTE) in [_squeeze(t) for t in _legend_texts(fig)]

    @pytest.mark.parametrize("seed", range(10))
    def test_random_panels_keep_their_labels_apart(self, draw, seed):
        r = random.Random(100 + seed)
        series, periods = r.randint(3, 8), r.choice([3, 4, 6, 12, 24])
        names = r.sample(NAMES + ["A社", "B社", "Z", "X Corp"], series)
        table = [[r.choice([10, 20, 30, 40, 50, 60]) + (0 if r.random() < 0.5 else r.random())
                  for _ in range(periods)] for _ in range(series)]
        panel = _rank_of(f"s4_rkr{seed}", names, table, [str(2000 + j) for j in range(periods)],
                         [2000.0 + j for j in range(periods)], decimals=r.randint(0, 2),
                         emphasis=r.choice([None, names[0]]), forecasts=r.randint(0, 1))
        fig, qa, _path = draw(panel)
        _clean(qa)
        self._check_labels(fig, qa, panel)

    def test_no_legend_of_series_and_the_unit_once(self, draw):
        panel = rank_max()
        fig, _qa, _path = draw(panel)
        texts = _legend_texts(fig)
        assert not any(_squeeze(s["name"]) in _squeeze(t) for s in panel["series"] for t in texts)
        ax = fig.axes[0]
        units = [t for t in ax.texts if t.get_text() == "（百万円）"]
        assert len(units) == 1
        assert _box(fig, units[0]).y0 >= ax.get_window_extent(renderer=fig._get_renderer()).y1
        assert not ax.yaxis.label.get_text()         # (the axis is the rank, never the unit)
        fig, _qa, _path = draw(dict(rank(), unit=""))
        assert len(fig.axes[0].texts) == 8

    def test_period_ticks_are_thinned_like_the_other_time_forms(self, draw):
        panel = rank_max()
        fig, qa, _path = draw(panel)
        ax = fig.axes[0]
        shown = [t.get_text() for t in ax.get_xticklabels() if t.get_text()]
        assert 2 <= len(shown) <= 8 and shown[0] == panel["labels"][0]
        at = [panel["labels"].index(t) for t in shown]
        assert len({b - a for a, b in zip(at, at[1:])}) == 1          # every k-th period
        assert [float(v) for v in ax.get_xticks()] == [panel["x"][j] for j in at]
        assert qa["tick_overlaps"] == 0
        fig, _qa, _path = draw(rank())
        assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == ["2021", "2022", "2023", "2024"]

    def test_the_lines_keep_most_of_the_width_with_short_names(self, draw):
        panel = rank()
        fig, _qa, _path = draw(panel)
        ax = fig.axes[0]
        first = ax.transData.transform((panel["x"][0], 1))[0]
        last = ax.transData.transform((panel["x"][-1], 1))[0]
        assert last - first >= 0.6 * fig.bbox.width
        panel = rank_max()
        fig, _qa, _path = draw(panel)
        ax = fig.axes[0]
        first = ax.transData.transform((panel["x"][0], 1))[0]
        last = ax.transData.transform((panel["x"][-1], 1))[0]
        assert last - first >= 0.3 * fig.bbox.width      # (long names on both sides)


class TestRefusal:
    @pytest.mark.parametrize("form", list(EXAMPLES))
    def test_classic_refuses_the_new_forms(self, tmp_path, form):
        for style in ("classic", "no-such-style"):
            with pytest.raises(ValueError, match="描画できません"):
                render_png(EXAMPLES[form](), tmp_path / "c.png", style=style)
        assert not (tmp_path / "c.png").exists()

    def test_the_form_tuples(self):
        assert RP._STAGE4_FORMS == ("bubble", "rank")
        assert RP._NEW_FORMS[:9] == RP._STAGE1_FORMS + RP._STAGE2_FORMS + RP._STAGE3_FORMS + RP._STAGE4_FORMS   # (stage 4b adds its own)
        assert RP._DRAWN_FORMS == ("bar", "hbar", "stacked_bar", "stacked_hbar", "line_xy")

    @pytest.mark.parametrize("form,change", [
        ("bubble", lambda p: p["series"].pop()),
        ("bubble", lambda p: p["series"].append(copy.deepcopy(p["series"][0]))),
        ("bubble", lambda p: p["series"][2]["values"].__setitem__(1, None)),
        ("bubble", lambda p: p["series"][2]["values"].__setitem__(1, 0)),
        ("bubble", lambda p: p["series"][2]["values"].__setitem__(1, -5)),
        ("bubble", lambda p: p["series"][2]["values"].__setitem__(1, "7000")),
        ("bubble", lambda p: p["series"][2]["values"].pop()),
        ("bubble", lambda p: p["series"][2]["basis"].pop()),
        ("bubble", lambda p: p.pop("size_range")),
        ("bubble", lambda p: p.update(size_range=[12000.0, 900.0])),
        ("bubble", lambda p: p.update(size_range=[0.0, 12000.0])),
        ("bubble", lambda p: p.update(size_range=[900.0, 20000.0])),
        ("bubble", lambda p: p.update(size_range=[100.0, 12000.0])),
        ("bubble", lambda p: p.update(size_unit=3)),
        ("bubble", lambda p: p.update(size_floor=900.0)),
        ("bubble", lambda p: p.update(size_floor="159.76")),
        ("bubble", lambda p: p.update(size_floor=None)),
        ("bubble", lambda p: p.pop("x_range")),
        ("bubble", lambda p: p.update(y_range=[16.2, 0.0])),
        ("bubble", lambda p: p.update(emphasis=["A社"])),
        ("bubble", lambda p: p.update(notes=[])),
        ("bubble", lambda p: p.pop("notes")),
        ("bubble", lambda p: p.update(notes="注記")),
        ("rank", lambda p: p.pop("x")),
        ("rank", lambda p: p["x"].pop()),
        ("rank", lambda p: p.update(series=p["series"][:2], n=2)),
        ("rank", lambda p: p.update(series=p["series"] * 3, n=12)),
        ("rank", lambda p: p.update(n=5)),
        ("rank", lambda p: p.pop("n")),
        ("rank", lambda p: p.pop("decimals")),
        ("rank", lambda p: p.update(decimals=1.5)),
        ("rank", lambda p: p.update(decimals=-1)),
        ("rank", lambda p: p["series"][0]["values"].__setitem__(1, None)),
        ("rank", lambda p: p["series"][0].pop("ranks")),
        ("rank", lambda p: p["series"][0]["ranks"].pop()),
        ("rank", lambda p: p["series"][0]["ranks"].__setitem__(0, 0)),
        ("rank", lambda p: p["series"][0]["ranks"].__setitem__(0, 5)),
        ("rank", lambda p: p["series"][0]["ranks"].__setitem__(0, 1.0)),
        ("rank", lambda p: [p["series"][0]["ranks"].__setitem__(3, 2), p["series"][1]["ranks"].__setitem__(3, 1)]),
        ("rank", lambda p: p.update(notes=[])),
        ("rank", lambda p: p.update(notes=[""])),
        ("rank", lambda p: p["series"][1]["basis"].pop()),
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
        for form in EXAMPLES:
            qa = {}
            render_png(EXAMPLES[form](), tmp_path / "ok.png", style="enhanced", qa=qa)
            _clean(qa)


def _other_panels():
    """The five existing forms and the seven forms of stages 1-3."""
    t3 = importlib.import_module("deep_research_tool.tests.test_chart_stage3_png")
    old, new = t3._other_panels()
    return old, new + [t3.flow()]


STAGE4_FACTS = {"bubbles", "bubble_radii", "bubble_floored", "bubble_hollow", "bubbles_outside", "size_key",
                "size_floor",
                "rank_lines", "rank_labels", "rank_periods", "rank_label_leaders"}


class TestOtherFormsUntouched:
    def test_they_never_take_the_stage_4_code(self, tmp_path, monkeypatch):
        def boom(*args, **kwargs):
            raise AssertionError("another form went through the stage-4 code")
        for name in ("_draw_bubble", "_draw_rank", "_bubble_radius_px", "_bubble_floor", "_amount", "_text_tone"):
            monkeypatch.setattr(RP, name, boom)
        old, new = _other_panels()
        assert {p["form"] for p in old + new} == set(RP._DRAWN_FORMS + RP._NEW_FORMS[:9]) - set(RP._STAGE4_FORMS)
        for panel in old + new:
            for style in (("classic", "enhanced") if panel in old else ("enhanced",)):
                qa = {}
                path = render_png(copy.deepcopy(panel), tmp_path / f"{style}_{panel['id']}.png", style=style, qa=qa)
                assert path.exists() and not STAGE4_FACTS & set(qa)

    def test_rendering_is_repeatable_around_a_stage_4_form(self, tmp_path):
        old, new = _other_panels()
        for panel in old + new:
            for style in (("classic", "enhanced") if panel in old else ("enhanced",)):
                first = render_png(copy.deepcopy(panel), tmp_path / "a.png", style=style).read_bytes()
                for build in (bubble, rank):
                    render_png(build(), tmp_path / "n.png", style="enhanced")
                again = render_png(copy.deepcopy(panel), tmp_path / "b.png", style=style).read_bytes()
                assert first == again, (style, panel["id"])

    def test_a_stage_4_form_draws_the_same_bytes_twice(self, tmp_path):
        for build in (bubble, bubble_max, rank, rank_max):
            a = render_png(build(), tmp_path / "a.png", style="enhanced").read_bytes()
            b = render_png(build(), tmp_path / "b.png", style="enhanced").read_bytes()
            assert a == b

    def test_the_scatter_facts_are_those_of_stage_2(self, tmp_path):
        t2 = importlib.import_module("deep_research_tool.tests.test_chart_stage2_png")
        qa = {}
        render_png(t2.scatter_max(), tmp_path / "s.png", style="enhanced", qa=qa)
        assert not STAGE4_FACTS & set(qa)
        assert qa["label_misattached"] == 0 and {"label_on_marks", "label_leaders", "x_lim", "y_lim"} <= set(qa)

    def test_an_unknown_form_is_still_refused_in_both_styles(self, tmp_path):
        for style in ("classic", "enhanced"):
            with pytest.raises(ValueError, match="描画できません"):
                render_png(dict(bubble(), form="sankey"), tmp_path / "x.png", style=style)

    def test_the_renderer_does_not_import_the_gates(self):
        import inspect
        source = inspect.getsource(RP)
        assert "from .forms" not in source and "import forms" not in source and "chartkit.forms" not in source
