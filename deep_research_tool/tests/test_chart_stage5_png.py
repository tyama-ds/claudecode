"""
Charts, stage 4b — the PNG side (enhanced only): area and spread. The
panels are built by hand from the renderer contract (resolved panels; the
order of the parts, the totals, the ranges, the chosen source, the
decimals and the notes are written by the spec).
- both forms draw: 1100 px wide, at most a page high, nothing cut or
  printed over something else, the layout facts are reported, the notes
  block comes first
- area: the parts stacked from 0 in the panel's order (the first series
  at the bottom), straight segments between the real points, a marker on
  every boundary at every period, translucent bands with the boundary in
  the same colour, hatching next to a period whose value is not 公表,
  'name  value' at the right end of each band (apart, tied by a thin line
  when moved), the total above the stack at the first and the last
  period, the heading 'part_of（unit）', no legend of series
- spread: one row per label from the top, one dot per source value at its
  value on the x axis (x_range), coloured by source, a thin line from the
  row's lowest to its highest dot, a ring around the chosen dot, hollow
  dots for values that are not 公表 or are forecasts, the lowest and the
  highest value printed beside their dots, dots that coincide moved apart
  vertically (never horizontally), a legend of the sources
- classic refuses the two forms; a broken contract is an error; the other
  forms never take the stage-4b code
Nothing here depends on a font's text widths: structure, counts, order,
geometry and no-overlap facts measured on the figure. No paid API, no
network.
"""

import copy
import importlib
import math
import random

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
AREA_FACTS = {"area_bands", "area_periods", "area_markers", "area_hatched", "area_labels", "area_totals",
              "area_label_leaders"}
SPREAD_FACTS = {"spread_rows", "spread_sources", "spread_dots", "spread_hollow", "spread_rings", "spread_ranges",
                "spread_nudged", "spread_value_labels", "spread_labels_forced", "spread_value_leaders",
                "value_labels_misattached"}
AREA_NOTE = "積み上げた高さは、図に描いた内訳の合計です（出典に内訳のある項目のみ）"
HATCH_NOTE = "斜線＝換算・二次の値"
PARTIAL_NOTE = "内訳の合計は、全体の値より小さい期があります"
SPREAD_NOTE = "点は出典ごとの値です。平均や中央値などは計算していません（出典によって定義や範囲が異なる場合があります）"
CHOSEN_NOTE = "二重丸＝本文と他の図で使っている値"
LEFT_NOTE = "出典が 1 つしかない 3 行は描いていません"
PARTS = ["国内", "北米", "欧州", "中国", "アジア太平洋（中国を除く）", "その他", "North America and Latin America",
         "日本国内（個人向け・法人向けの合計）", "EMEA", "新規事業"]
SOURCES = ["International Energy Agency World Energy Outlook 2024", "調査会社A（グローバル自動車市場レポート 2024 年版）",
           "example.org", "BloombergNEF", "富士経済", "矢野経済研究所"]
ROWS = ["トヨタ自動車", "本田技研工業", "日産自動車", "スズキ", "International Business Machines Corporation",
        "ダイハツ工業株式会社（トヨタグループ）", "マツダ", "SUBARU"]
YEARS5 = (["2020", "2021", "2022", "2023", "2024"], [2020.0, 2021.0, 2022.0, 2023.0, 2024.0])


# --- panels ----------------------------------------------------------------

def area_of(pid, names, table, labels, x, decimals=0, unit="億円", part_of="A社 売上高", estimated=(), notes=None):
    """table[i][j]: part i's value at period j (the first part is the bottom band)."""
    n = len(labels)
    series = [{"name": name, "role": "context", "values": list(values),
               "basis": ["二次" if (i, j) in estimated else "公表" for j in range(n)], "sources": [None] * n}
              for i, (name, values) in enumerate(zip(names, table))]
    totals = [math.fsum(float(s["values"][j]) for s in series) for j in range(n)]
    notes = list(notes or [AREA_NOTE]) + ([HATCH_NOTE] if estimated else [])
    return {"id": pid, "form": "area", "title": "A社の地域別売上高（億円）", "unit": unit, "caption": "c",
            "judgment": "j", "labels": list(labels), "x": list(x), "part_of": part_of, "decimals": decimals,
            "totals": totals, "y_max": max(totals) * 1.08, "notes": notes, "series": series}


def area():
    """The design's example (北米 2024 is 二次)."""
    return area_of("s5_ar", ["国内", "北米", "欧州"], [[400, 410, 400, 400], [200, 230, 270, 300],
                                                   [100, 120, 150, 200]],
                   ["2021", "2022", "2023", "2024"], [2021.0, 2022.0, 2023.0, 2024.0], estimated={(1, 3)})


def area_min():
    """2 parts x 3 periods, two decimals."""
    return area_of("s5_arn", ["国内", "海外"], [[12.5, 13.25, 14.0], [3.5, 3.75, 4.5]], ["2022", "2023", "2024"],
                   [2022.0, 2023.0, 2024.0], decimals=2, unit="兆円")


def _quarters(n, start=2019):
    return [f"{start + q // 4}-Q{q % 4 + 1}" for q in range(n)], [start + q / 4 + 0.125 for q in range(n)]


def area_max(seed=5, pid="s5_arm", parts=6, periods=24):
    """6 parts x 24 quarters: large numbers, long names, tiny parts, 二次 cells."""
    r = random.Random(seed)
    names = ["日本国内（個人向け・法人向けの合計）", "North America and Latin America", "欧州・中東・アフリカ", "中国",
             "アジア太平洋（中国を除く）", "その他の地域"][:parts]
    labels, x = _quarters(periods)
    base = [1250000, 400000, 180000, 60000, 9000, 1200][:parts]
    table = [[round(b * (1 + 0.03 * j) * r.uniform(0.9, 1.1)) for j in range(periods)] for b in base]
    est = {(1, 5), (1, 6), (0, 0), (parts - 1, periods - 1)}
    return area_of(pid, names, table, labels, x, unit="百万円", part_of="A社 連結売上高（地域別）", estimated=est,
                   notes=[AREA_NOTE, PARTIAL_NOTE])


def area_dominant():
    """One part is almost everything; four hair-thin ones."""
    return area_of("s5_ard", ["火力", "水力", "太陽光", "風力", "地熱"],
                   [[9000, 9100, 9300, 9200, 9500], [40, 42, 41, 45, 44], [5, 9, 14, 20, 28], [2, 3, 5, 6, 8],
                    [1, 1, 1, 2, 2]], *YEARS5, unit="億kWh", part_of="国内 発電量")


def area_zero():
    """A part that is 0 at the first periods, and one that is 0 at the last."""
    return area_of("s5_arz", ["既存事業", "新規事業", "海外事業"],
                   [[50, 52, 55, 53, 51], [0, 0, 4, 12, 30], [20, 10, 0, 0, 0]], *YEARS5, decimals=1,
                   estimated={(1, 2)})


def area_big():
    return area_of("s5_arb", ["国内", "海外"], [[1250000, 1300000, 1250000], [250000.4, 260000, 270000.5]],
                   ["2022", "2023", "2024"], [2022.0, 2023.0, 2024.0], unit="百万円")


def area_rounding():
    return area_of("s5_arh", ["甲", "乙"], [[2.5, 2.6, 2.675], [0.1, 0.12, 0.125]], ["2022", "2023", "2024"],
                   [2022.0, 2023.0, 2024.0], decimals=2)


def area_random(seed):
    r = random.Random(seed)
    m, n = r.randint(2, 6), r.randint(3, 24)
    names = r.sample(PARTS, m)
    scale = 10 ** r.uniform(0, 6)
    decimals = r.choice([0, 0, 1, 2])
    table = []
    for _ in range(m):
        size = scale * 10 ** r.uniform(-3, 0)
        row = [round(size * r.uniform(0.5, 1.5), decimals) for _ in range(n)]
        if r.random() < 0.25:
            for j in r.sample(range(n), r.randint(1, n - 1)):
                row[j] = 0.0
        if not any(row):
            row[0] = round(scale, decimals) or 1.0
        table.append(row)
    # (the contract's order: the largest at the last period first)
    order = sorted(range(m), key=lambda i: (-table[i][-1], -sum(table[i]), i))
    table = [table[i] for i in order]
    if n % 4 == 0 and r.random() < 0.5:
        labels, x = _quarters(n)
    else:
        labels, x = [str(2000 + j) for j in range(n)], [2000.0 + j for j in range(n)]
    est = {(r.randrange(m), r.randrange(n)) for _ in range(r.randint(0, 4))}
    return area_of(f"s5_arr{seed}", names, table, labels, x, decimals=decimals, estimated=est)


def _range(values, pad=0.08):
    lo, hi = min(values), max(values)
    d = (hi - lo) * pad or abs(hi) * pad or 1.0
    return [lo - d, hi + d]


def spread_of(pid, rows, names, table, chosen, decimals=0, unit="万台", row_kind="period", basis=None,
              forecast=None, notes=None):
    """table[k][j]: source k's value for row j (None: that source has none).
    ``forecast``: True (every value) or the set of (source, row)."""
    series = []
    for k, (name, values) in enumerate(zip(names, table)):
        series.append({
            "name": name, "role": "context", "values": list(values),
            "basis": [None if v is None else (basis or {}).get((k, j), "公表") for j, v in enumerate(values)],
            "sources": [None if v is None else {"forecast": bool(forecast and (forecast is True or (k, j) in forecast))}
                        for j, v in enumerate(values)]})
    dots = [v for values in table for v in values if v is not None]
    return {"id": pid, "form": "spread", "title": "世界のEV販売台数の予測（万台）", "unit": unit, "caption": "c",
            "judgment": "j", "labels": list(rows), "row_kind": row_kind, "chosen": list(chosen),
            "x_range": _range(dots), "decimals": decimals, "notes": list(notes or [SPREAD_NOTE, CHOSEN_NOTE]),
            "series": series}


def spread():
    """The design's example: every value is a forecast."""
    return spread_of("s5_sp", ["2025", "2030", "2035"], ["IEA", "調査会社A", "example.org"],
                     [[1700, 4000, None], [1500, 3600, 6000], [1900, None, 5200]], [0, 0, 1],
                     basis={(2, 0): "二次", (2, 2): "二次"}, forecast=True)


def spread_min():
    """1 row, 2 sources, no chosen source."""
    return spread_of("s5_spn", ["2030年の市場規模"], ["調査会社A", "調査会社B"], [[12.5], [18.25]], [None],
                     decimals=2, unit="兆円", row_kind="entity")


def spread_max():
    """8 rows x 6 sources: dots on top of each other, a row with a single
    source, negative values, long names, a row whose chosen source was left out."""
    table = [[1200, 800, -300, 40, 1500, 0.4, 610, None],
             [1200, 820, -310, 40, None, None, 600, None],
             [1200, None, -150, 41, 1480, None, 640, 95],
             [1210, 790, None, None, None, None, 605, 100],
             [1200, 805, None, 40, None, None, None, 97],
             [1195, None, -305, None, None, None, 2400, None]]
    return spread_of("s5_spm", ROWS, SOURCES, table, [0, 1, 2, 0, 0, 0, None, 2], row_kind="entity", unit="億円",
                     basis={(2, 0): "推定", (3, 6): "二次"}, forecast={(4, 0), (4, 7)},
                     notes=[SPREAD_NOTE, CHOSEN_NOTE, LEFT_NOTE])


def spread_wide():
    """1 : 1000 between the rows."""
    return spread_of("s5_spw", ["A社", "B社", "C社", "D社"], ["出典X", "出典Y", "出典Z"],
                     [[1.2, 30, 400, 1250], [1.5, 28, 380, 1200], [1.2, None, 420, None]], [0, 1, 2, 0],
                     decimals=1, unit="億円", row_kind="entity")


def spread_same():
    """Every source gives the same number in the first row."""
    return spread_of("s5_sps", ["A社", "B社"], ["出典X", "出典Y", "出典Z", "出典W"],
                     [[100, 80], [100, 120], [100, None], [100, 90]], [2, None], row_kind="entity")


def spread_rounding():
    return spread_of("s5_sph", ["甲", "乙"], ["出典X", "出典Y"], [[0.125, -0.004], [2.675, 3.0]], [0, 1],
                     decimals=2, row_kind="entity")


def spread_equal():
    """What the spec hands over when every dot of the chart has one value:
    an x range widened around it, and sources named 「title（host）」."""
    panel = spread_of("s5_spe", ["A社", "B社", "C社"],
                      ["EV 市場の見通し 2024（example.com）", "自動車販売統計（stats.example.org）", "年次報告（example.net）"],
                      [[250, 250, 250], [250, None, 250], [250, None, None]], [1, 0, None], row_kind="entity")
    panel["x_range"] = [230.0, 270.0]
    return panel


def spread_random(seed):
    r = random.Random(seed)
    n, m = r.randint(1, 8), r.randint(2, 6)
    rows = r.sample(ROWS + ["2025", "2030", "A社", "世界"], n)
    names = r.sample(SOURCES + ["出典X", "IEA", "example.com"], m)
    decimals = r.choice([0, 0, 1, 2])
    kind = seed % 4
    table = [[None] * n for _ in range(m)]
    for j in range(n):
        centre = r.uniform(-200, 1000) if kind != 1 else 10 ** r.uniform(0, 3)
        for k in r.sample(range(m), r.randint(1, m)):
            if kind == 2:
                v = centre                           # every source says the same
            elif kind == 3:
                v = centre + r.choice([0, 0, 1, -1]) * r.uniform(0, 3)
            else:
                v = centre * r.uniform(0.7, 1.3)
            table[k][j] = round(v, decimals)
    for k in range(m):
        if all(v is None for v in table[k]):
            table[k][r.randrange(n)] = round(r.uniform(0, 500), decimals)
    chosen = [r.choice([k for k in range(m) if table[k][j] is not None] + [None]) for j in range(n)]
    basis = {(k, j): "二次" for k in range(m) for j in range(n) if r.random() < 0.15}
    forecast = {(k, j) for k in range(m) for j in range(n) if r.random() < 0.15}
    return spread_of(f"s5_spr{seed}", rows, names, table, chosen, decimals=decimals, basis=basis,
                     forecast=forecast, row_kind="entity")


EXAMPLES = {"area": area, "spread": spread}
LIMITS = {"area_min": area_min, "area_max": area_max, "area_dominant": area_dominant, "area_zero": area_zero,
          "area_big": area_big, "area_2x24": lambda: area_max(parts=2, pid="s5_ar224"),
          "area_6x3": lambda: area_max(periods=3, pid="s5_ar63"),
          "spread_min": spread_min, "spread_max": spread_max, "spread_wide": spread_wide,
          "spread_same": spread_same, "spread_equal": spread_equal}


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


# --- helpers ---------------------------------------------------------------

def _clean(qa):
    assert QA_KEYS <= set(qa)
    assert qa["spill"] == []
    assert qa["label_overlaps"] == 0 and qa["tick_overlaps"] == 0
    assert qa["label_on_title"] == 0 and qa["label_on_ticks"] == 0


def _squeeze(text):
    return text.replace("\n", "").replace(" ", "")


def _box(fig, artist):
    """The text's box as it is drawn (its own size, weight and line spacing)."""
    return artist.get_window_extent(renderer=fig._get_renderer())


def _crossing(a, b):
    return min(a.x1, b.x1) - max(a.x0, b.x0) > 1 and min(a.y1, b.y1) - max(a.y0, b.y0) > 1


def _gid(ax, gid, kind="lines"):
    found = [a for a in getattr(ax, kind) if a.get_gid() == gid]
    assert len(found) == 1, (gid, len(found))
    return found[0]


def _gids(ax, prefix, kind="lines"):
    return [a for a in getattr(ax, kind) if str(a.get_gid() or "").startswith(prefix)]


def _legends(fig):
    """(texts, box) of every figure legend, top one first."""
    r = fig._get_renderer()
    out = [([t.get_text().replace("\n", "") for t in leg.get_texts()], leg.get_window_extent(renderer=r), leg)
           for leg in fig.legends]
    return sorted(out, key=lambda item: -item[1].y1)


def _luminance(color):
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgba(color)[:3]]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _on_white(color):
    return 1.05 / (_luminance(color) + 0.05)


def _edges(panel):
    """The band boundaries, added up here: edges[i] / edges[i + 1] = bottom / top of band i."""
    n = len(panel["labels"])
    out = [[0.0] * n]
    for s in panel["series"]:
        out.append([a + float(v) for a, v in zip(out[-1], s["values"])])
    return out


def _check_area(fig, qa, panel):
    """The geometry every area chart keeps, measured on the figure."""
    ax = fig.axes[0]
    series, x = panel["series"], panel["x"]
    m, n = len(series), len(x)
    edges = _edges(panel)
    assert ax.get_ylim() == (0.0, panel["y_max"])
    y0, y1 = (ax.transData.transform((x[0], v))[1] for v in (0.0, panel["y_max"]))
    per_unit = (y1 - y0) / panel["y_max"]
    for i in range(m):
        band = _gid(ax, f"{RP._AREA_BAND_GID}:{i}", "patches")
        verts = [tuple(v) for v in band.get_xy()[:2 * n]]
        assert verts[:n] == [(x[j], pytest.approx(edges[i][j])) for j in range(n)]
        assert verts[n:] == [(x[j], pytest.approx(edges[i + 1][j])) for j in reversed(range(n))]
        # a band's height on the value scale is the part's value
        px = ax.transData.transform(band.get_xy()[:2 * n])
        for j in range(n):
            assert px[2 * n - 1 - j][1] - px[j][1] == pytest.approx(series[i]["values"][j] * per_unit, abs=1e-6)
        line = _gid(ax, f"{RP._AREA_LINE_GID}:{i}")
        assert list(line.get_xdata()) == x and list(line.get_ydata()) == pytest.approx(edges[i + 1])
        assert line.get_marker() == "o" and line.get_linestyle() == "-" and line.get_markersize() > 0
        assert to_hex(line.get_color()) == RP.CAT[i % 8]
        assert tuple(band.get_facecolor()) == to_rgba(RP.CAT[i % 8], RP._AREA_ALPHA)
    # the stack's top is the total of the parts drawn
    assert list(_gid(ax, f"{RP._AREA_LINE_GID}:{m - 1}").get_ydata()) == pytest.approx(panel["totals"])
    assert len(_gids(ax, RP._AREA_BAND_GID, "patches")) == m == qa["area_bands"]
    assert qa["area_markers"] == m * n and qa["area_periods"] == n
    # hatching: exactly the cells that are not 公表
    want = {(i, j) for i, s in enumerate(series) for j, b in enumerate(s["basis"]) if b != "公表"}
    got = {tuple(int(v) for v in p.get_gid().split(":")[1:]) for p in _gids(ax, RP._AREA_HATCH_GID, "patches")}
    assert got == want and qa["area_hatched"] == len(want)
    # labels: one per band, in the band's text tone, right of the last period, in the bands' order, apart
    labels = [_gid(ax, f"{RP._AREA_LABEL_GID}:{i}", "texts") for i in range(m)]
    boxes = [_box(fig, t) for t in labels]
    last = ax.transData.transform((x[-1], 0.0))[0]
    plot = ax.get_window_extent(renderer=fig._get_renderer())
    for i, (t, b) in enumerate(zip(labels, boxes)):
        assert to_hex(t.get_color()) == RP._text_tone(RP.CAT[i % 8]) and _on_white(t.get_color()) >= 4.5
        assert b.x0 > last + 2 and b.x0 > plot.x1 - 1
        assert t.xy == (x[-1], pytest.approx((edges[i][-1] + edges[i + 1][-1]) / 2))
    assert len({round(b.x0, 3) for b in boxes}) == 1                 # one column
    assert not any(_crossing(boxes[a], boxes[b]) for a in range(m) for b in range(a + 1, m))
    centres = [(b.y0 + b.y1) / 2 for b in boxes]
    assert centres == sorted(centres)
    # a label is centred on its band's middle, or tied to it by a thin line
    leaders = _gids(ax, RP._AREA_LEADER_GID, "texts")
    tied = [a.xy for a in leaders]
    assert qa["area_label_leaders"] == len(leaders) and all(a.get_text() == "" for a in leaders)
    for t, b, c in zip(labels, boxes, centres):
        middle = ax.transData.transform(t.xy)[1]
        if abs(c - middle) > 0.5 * min(q.height for q in boxes):
            assert t.xy in tied
        elif t.xy not in tied:
            assert abs(c - middle) <= 0.3 * min(q.height for q in boxes) + 0.5
    # the totals sit above the stack's top line over their whole width
    top = ax.transData.transform(list(zip(x, panel["totals"])))

    def top_at(at):
        for (xa, ya), (xb, yb) in zip(top, top[1:]):
            if xa <= at <= xb:
                return ya + (yb - ya) * (at - xa) / (xb - xa)
        return top[0][1] if at < top[0][0] else top[-1][1]
    for j in (0, n - 1):
        t = _gid(ax, f"{RP._AREA_TOTAL_GID}:{j}", "texts")
        b = _box(fig, t)
        assert t.xy == (x[j], pytest.approx(panel["totals"][j]))
        assert b.x0 - 6 <= top[j][0] <= b.x1 + 6
        assert all(b.y0 >= top_at(b.x0 + (b.x1 - b.x0) * k / 20) - 0.5 for k in range(21))
        assert b.y1 <= plot.y1 + 1
        assert not any(_crossing(b, q) for q in boxes)
    assert qa["area_totals"] == 2 and len(_gids(ax, RP._AREA_TOTAL_GID, "texts")) == 2
    return labels


def _dot_radius(fig, ln):
    return (ln.get_markersize() + ln.get_markeredgewidth()) / 2 * fig.dpi / 72.0


def _spread_dots(fig, panel):
    """{(row, source): (artist, x px, y px, radius px — the ring's for the chosen dot)}"""
    ax = fig.axes[0]
    out = {}
    for j in range(len(panel["labels"])):
        for k, s in enumerate(panel["series"]):
            found = [a for a in ax.lines if a.get_gid() == f"{RP._SPREAD_DOT_GID}:{j}:{k}"]
            if s["values"][j] is None:
                assert found == []
                continue
            assert len(found) == 1
            ln = found[0]
            px, py = ax.transData.transform((ln.get_xdata()[0], ln.get_ydata()[0]))
            r = _dot_radius(fig, ln)
            if panel["chosen"][j] == k:
                r = _dot_radius(fig, _gid(ax, f"{RP._SPREAD_RING_GID}:{j}"))
            out[(j, k)] = (ln, px, py, r)
    return out


def _dot_gap(box, dot):
    """px between a number's box and the edge of a dot (as _spread_dots gives it)."""
    _ln, px, py, r = dot
    return math.hypot(max(box.x0 - px, 0, px - box.x1), max(box.y0 - py, 0, py - box.y1)) - r


def _spread_numbers(fig, panel, dots=None):
    """Every printed number, measured on the figure: (text artist, row, the
    px to the nearest dot with ITS value, the px to the nearest other dot of
    the row (inf: none), the thin line that ties it to its dot or None)."""
    ax = fig.axes[0]
    dots = dots or _spread_dots(fig, panel)
    out = []
    for t in _gids(ax, RP._SPREAD_VALUE_GID, "texts"):
        j, k = (int(v) for v in t.get_gid().split(":")[1:])
        box = _box(fig, t)
        value = panel["series"][k]["values"][j]
        row = {kk: d for (jj, kk), d in dots.items() if jj == j}
        own = [_dot_gap(box, d) for kk, d in row.items() if panel["series"][kk]["values"][j] == value]
        rest = [_dot_gap(box, d) for kk, d in row.items() if panel["series"][kk]["values"][j] != value]
        lines = [a for a in ax.texts if a.get_gid() == f"{RP._SPREAD_LEADER_GID}:{j}:{k}"]
        assert len(lines) <= 1
        out.append((t, j, min(own), min(rest, default=math.inf), lines[0] if lines else None))
    return out


def _check_spread(fig, qa, panel):
    """The geometry every spread chart keeps, measured on the figure."""
    ax = fig.axes[0]
    series, rows = panel["series"], panel["labels"]
    n, m = len(rows), len(series)
    plot = ax.get_window_extent(renderer=fig._get_renderer())
    assert ax.get_xlim() == tuple(panel["x_range"])
    centres = list(ax.get_yticks())
    assert len(centres) == n and centres == sorted(centres)
    assert ax.get_ylim()[0] > ax.get_ylim()[1]                       # the first row at the top
    assert [_squeeze(t.get_text()) for t in ax.get_yticklabels()] == [_squeeze(str(v)) for v in rows]
    row_px = [ax.transData.transform((panel["x_range"][0], c))[1] for c in centres]
    # the rows' bands (px, bottom and top): between the rules drawn between the rows
    rules = sorted(float(seg[0][1]) for c in ax.collections for seg in c.get_segments())
    assert len(rules) == n - 1
    cuts = [ax.transData.transform((panel["x_range"][0], y))[1] for y in [ax.get_ylim()[1]] + rules + [ax.get_ylim()[0]]]
    bands = [(cuts[j + 1], cuts[j]) for j in range(n)]
    assert all(lo < c < hi for (lo, hi), c in zip(bands, row_px))
    dots = _spread_dots(fig, panel)
    assert len(dots) == qa["spread_dots"] == sum(1 for s in series for v in s["values"] if v is not None)
    assert len(_gids(ax, RP._SPREAD_DOT_GID)) == len(dots)
    nudged = 0
    for (j, k), (ln, px, py, r) in dots.items():
        # x is the value, exactly; the dot stays in its own row and inside the image
        assert list(ln.get_xdata()) == [float(series[k]["values"][j])]
        assert bands[j][0] <= py - r and py + r <= bands[j][1]
        assert plot.y0 - 0.5 <= py - r and py + r <= plot.y1 + 0.5
        nudged += abs(py - row_px[j]) > 1e-6
        hollow = series[k]["basis"][j] != "公表" or bool(series[k]["sources"][j]["forecast"])
        assert to_hex(ln.get_markeredgecolor()) == RP.CAT[k % 8]
        assert to_hex(ln.get_markerfacecolor()) == ("#ffffff" if hollow else RP.CAT[k % 8])
        assert ln.get_marker() == "o"
    assert nudged == qa["spread_nudged"]
    assert qa["spread_hollow"] == sum(1 for (ln, *_r) in dots.values() if to_hex(ln.get_markerfacecolor()) == "#ffffff")
    for j in range(n):
        mine = {k: d for (jj, k), d in dots.items() if jj == j}
        # no two dots of a row overlap, and they were only moved up or down
        ks = sorted(mine)
        for a in ks:
            for b in ks:
                if a < b:
                    assert math.hypot(mine[a][1] - mine[b][1], mine[a][2] - mine[b][2]) >= mine[a][3] + mine[b][3]
        # the ring: around the chosen dot, and only there
        rings = _gids(ax, f"{RP._SPREAD_RING_GID}:{j}")
        k = panel["chosen"][j]
        if k is None:
            assert rings == []
        else:
            ring, dot = rings[0], mine[k][0]
            assert len(rings) == 1
            assert (ring.get_xdata()[0], ring.get_ydata()[0]) == (dot.get_xdata()[0], dot.get_ydata()[0])
            assert ring.get_markersize() >= dot.get_markersize() + 4
            assert to_rgba(ring.get_markerfacecolor())[3] == 0 and to_hex(ring.get_markeredgecolor()) == RP.CAT[k % 8]
            assert mine[k][2] == pytest.approx(row_px[j])            # the chosen dot stays on the row's middle
        # the line: from the lowest to the highest dot of the row, on the row's middle
        values = [float(s["values"][j]) for s in series if s["values"][j] is not None]
        spans = _gids(ax, f"{RP._SPREAD_RANGE_GID}:{j}")
        if len(values) < 2:
            assert spans == []
        else:
            assert len(spans) == 1 and list(spans[0].get_xdata()) == [min(values), max(values)]
            assert list(spans[0].get_ydata()) == [centres[j]] * 2
            assert spans[0].get_marker() in ("None", None, "") and to_hex(spans[0].get_color()) == "#888780"
    assert qa["spread_rings"] == sum(1 for k in panel["chosen"] if k is not None)
    assert qa["spread_rows"] == n and qa["spread_sources"] == m
    # the numbers: inside the plot, apart, off every dot, beside their own dot
    texts = _gids(ax, RP._SPREAD_VALUE_GID, "texts")
    boxes = [_box(fig, t) for t in texts]
    assert qa["spread_value_labels"] == len(texts) and qa["spread_labels_forced"] == 0
    for t, b in zip(texts, boxes):
        j, k = (int(v) for v in t.get_gid().split(":")[1:])
        assert plot.x0 <= b.x0 and b.x1 <= plot.x1 and plot.y0 - 1 <= b.y0 and b.y1 <= plot.y1 + 1
        assert bands[j][0] <= b.y0 and b.y1 <= bands[j][1]               # in its own row
        for _key, (_ln, px, py, r) in dots.items():
            assert math.hypot(max(b.x0 - px, 0, px - b.x1), max(b.y0 - py, 0, py - b.y1)) >= r - 0.5
    # each number reads as its own dot's: that dot is nearer to it than any other dot of the
    # row — or a thin line ties the number to its dot
    numbers = _spread_numbers(fig, panel, dots)
    assert [t for t, *_r in numbers] == texts
    tied = 0
    for t, j, own, rest, line in numbers:
        if line is None:
            assert own < rest, (t.get_text(), own, rest)
            continue
        tied += 1
        k = int(t.get_gid().split(":")[2])
        same = [d for (jj, kk), d in dots.items() if jj == j and series[kk]["values"][j] == series[k]["values"][j]]
        # the line: thin, from the number's box to one of the dots with that value
        assert line.get_text() == "" and line.arrow_patch is not None and line.arrow_patch.get_linewidth() < 1
        assert any((line.xy[0], line.xy[1]) == (d[0].get_xdata()[0], d[0].get_ydata()[0]) for d in same)
        at = ax.transData.transform(line.xy)
        x, y = (at[i] + line.xyann[i] * fig.dpi / 72.0 for i in (0, 1))
        b = _box(fig, t)
        assert b.x0 - 1 <= x <= b.x1 + 1 and b.y0 - 1 <= y <= b.y1 + 1
        # (it crosses no other dot of the row)
        for (jj, kk), (_ln, px, py, r) in dots.items():
            if jj == j and series[kk]["values"][j] != series[k]["values"][j]:
                assert RP._seg_dist((px, py), tuple(at), (x, y)) >= r
    leaders = _gids(ax, RP._SPREAD_LEADER_GID, "texts")
    assert qa["spread_value_leaders"] == len(leaders) == tied
    assert qa["value_labels_misattached"] == 0
    assert not any(_crossing(boxes[a], boxes[b]) for a in range(len(boxes)) for b in range(a + 1, len(boxes)))
    return dots, texts


def _row_values(texts, j):
    return sorted(t.get_text() for t in texts if t.get_gid().startswith(f"{RP._SPREAD_VALUE_GID}:{j}:"))


# --- tests -----------------------------------------------------------------

class TestBothFormsDraw:
    @pytest.mark.parametrize("name", list(EXAMPLES) + list(LIMITS))
    def test_draws_clean_at_the_printed_width(self, draw, name):
        panel = {**EXAMPLES, **LIMITS}[name]()
        fig, qa, path = draw(panel)
        _clean(qa)
        with Image.open(path) as im:
            assert im.size == qa["size_px"] and im.size[0] == 1100 and im.size[1] <= 2100
        assert (AREA_FACTS if panel["form"] == "area" else SPREAD_FACTS) <= set(qa)
        assert not (SPREAD_FACTS if panel["form"] == "area" else AREA_FACTS) & set(qa)
        (_check_area if panel["form"] == "area" else _check_spread)(fig, qa, panel)

    @pytest.mark.parametrize("name", list(EXAMPLES))
    def test_without_the_text_block(self, draw, name):
        panel = EXAMPLES[name]()
        _fig, with_text, _p = draw(panel)
        fig, qa, _path = draw(EXAMPLES[name](), embed_text=False)
        _clean(qa)
        assert qa["size_px"][1] < with_text["size_px"][1]
        assert [t.get_text() for t in fig.texts] == []
        # the notes stay in the image
        assert _squeeze(_legends(fig)[0][0][0]) == _squeeze(panel["notes"][0])

    def test_the_notes_block_comes_first(self, draw):
        # area: the notes are the only legend (no legend of series, no encoding key of its own)
        panel = area()
        fig, _qa, _path = draw(panel)
        legends = _legends(fig)
        assert len(legends) == 1
        assert [_squeeze(t) for t in legends[0][0]] == [_squeeze(t) for t in panel["notes"]] \
            == [_squeeze(AREA_NOTE), _squeeze(HATCH_NOTE)]
        # spread: the notes on top, the sources (and the existing encoding notes) under them
        panel = spread_max()
        fig, _qa, _path = draw(panel)
        notes, key = _legends(fig)
        assert [_squeeze(t) for t in notes[0]] == [_squeeze(t) for t in panel["notes"]]
        assert notes[1].y0 >= key[1].y1 - 1
        names = [s["name"] for s in panel["series"]]
        assert [_squeeze(t) for t in key[0]] == [_squeeze(t) for t in names + [RP.HOLLOW_NOTE, RP.FORECAST_NOTE]]
        ax = fig.axes[0].get_window_extent(renderer=fig._get_renderer())
        assert notes[1].y1 < ax.y0

    def test_a_long_note_is_wrapped_inside_the_image(self, draw):
        for build in (area, spread):
            panel = build()
            panel["notes"].append("出典によって対象とする範囲（連結・単体、暦年・会計年度）が異なるため、値をそのまま比べることはできません" * 2)
            _fig, qa, _path = draw(panel)
            _clean(qa)


class TestArea:
    def test_the_example(self, draw):
        panel = area()
        fig, qa, _path = draw(panel)
        ax = fig.axes[0]
        _clean(qa)
        labels = _check_area(fig, qa, panel)
        # the boundaries, added up by hand: 国内, + 北米, + 欧州
        assert [list(_gid(ax, f"area-line:{i}").get_ydata()) for i in range(3)] == [
            [400.0, 410.0, 400.0, 400.0], [600.0, 640.0, 670.0, 700.0], [700.0, 760.0, 820.0, 900.0]]
        assert [_squeeze(t.get_text()) for t in labels] == ["国内400", "北米300", "欧州200"]
        assert [t.get_text() for t in labels] == ["国内  400", "北米  300", "欧州  200"]
        assert _gid(ax, "area-total:0", "texts").get_text() == "700"
        assert _gid(ax, "area-total:3", "texts").get_text() == "900"
        assert qa["area_label_leaders"] == 0 and qa["value_lim"] == (0.0, panel["y_max"])
        # the totals stand out: bold, or outlined where the font has no bold face
        for j in (0, 3):
            total = _gid(ax, f"area-total:{j}", "texts")
            assert total.get_fontweight() == "bold" or total.get_path_effects()
        assert qa["x_lim"] == (2021.0, 2024.0)

    def test_the_first_series_is_the_bottom_band(self, draw):
        panel = area()
        fig, _qa, _path = draw(panel)
        ax = fig.axes[0]
        bottoms = [min(v[1] for v in _gid(ax, f"area-band:{i}", "patches").get_xy()) for i in range(3)]
        assert bottoms == [0.0, 400.0, 600.0]
        # … whatever the order of the values: nothing is sorted here
        panel = area()
        panel["series"].reverse()
        fig, qa, _path = draw(panel)
        _check_area(fig, qa, panel)
        assert list(_gid(fig.axes[0], "area-line:0").get_ydata()) == [100.0, 120.0, 150.0, 200.0]

    def test_straight_segments_between_the_real_points_only(self, draw):
        panel = area_max()
        fig, _qa, _path = draw(panel)
        ax = fig.axes[0]
        for i in range(6):
            line = _gid(ax, f"area-line:{i}")
            assert len(line.get_xdata()) == 24 and line.get_drawstyle() == "default"
            assert len(_gid(ax, f"area-band:{i}", "patches").get_xy()) in (48, 49)      # (closed: the first again)
        # nothing else is drawn as a line: no smoothed curve, no total line of its own
        assert sorted(ln.get_gid() for ln in ax.lines) == [f"area-line:{i}" for i in range(6)]

    def test_the_header_names_the_whole_and_the_unit(self, draw):
        fig, _qa, _path = draw(area())
        ax = fig.axes[0]
        head = _gid(ax, "area-head", "texts")
        assert head.get_text() == "A社 売上高（億円）"
        box, plot = _box(fig, head), ax.get_window_extent(renderer=fig._get_renderer())
        assert box.y0 >= plot.y1 and ax.get_ylabel() == ""
        panel = area()
        panel["unit"] = ""
        fig, _qa, _path = draw(panel)
        assert _gid(fig.axes[0], "area-head", "texts").get_text() == "A社 売上高"
        panel = area()
        panel["part_of"] = "日本国内の全事業者を合計した電源別の年間発電電力量（自家発電を含む、送電端ベース、暦年）" * 2
        fig, qa, _path = draw(panel)
        _clean(qa)
        assert "\n" in _gid(fig.axes[0], "area-head", "texts").get_text()

    def test_hatching_next_to_a_value_that_is_not_published(self, draw):
        panel = area()
        fig, qa, _path = draw(panel)
        ax = fig.axes[0]
        patch = _gid(ax, "area-hatch:1:3", "patches")
        assert patch.get_hatch() == "////" and to_rgba(patch.get_facecolor())[3] == 0
        assert to_hex(patch.get_edgecolor()) == RP.CAT[1]
        # from half way to the neighbouring period up to the period itself, between the band's two boundaries
        verts = sorted({tuple(round(float(c), 6) for c in v) for v in patch.get_xy()})
        assert verts == [(2023.5, 400.0), (2023.5, 685.0), (2024.0, 400.0), (2024.0, 700.0)]
        # a period in the middle: half way to both neighbours
        panel = area()
        panel["series"][2]["basis"] = ["公表", "推定", "公表", "公表"]
        fig, qa, _path = draw(panel)
        xs = sorted({round(float(v[0]), 6) for v in _gid(fig.axes[0], "area-hatch:2:1", "patches").get_xy()})
        assert xs == [2021.5, 2022.0, 2022.5] and qa["area_hatched"] == 2
        # all 公表: none
        panel = area()
        panel["series"][1]["basis"] = ["公表"] * 4
        fig, qa, _path = draw(panel)
        assert _gids(fig.axes[0], "area-hatch", "patches") == [] and qa["area_hatched"] == 0

    def test_no_encoding_key_is_added_by_the_renderer(self, draw):
        # (the hatch note is the spec's, in notes; a panel without it gets none)
        panel = area()
        panel["notes"] = [AREA_NOTE]
        fig, _qa, _path = draw(panel)
        assert [_squeeze(t) for texts, _b, _l in _legends(fig) for t in texts] == [_squeeze(AREA_NOTE)]

    def test_numbers_are_rounded_half_away_from_zero(self, draw):
        fig, qa, _path = draw(area_rounding())
        ax = fig.axes[0]
        _clean(qa)
        assert [_squeeze(_gid(ax, f"area-label:{i}", "texts").get_text()) for i in range(2)] == ["甲2.68", "乙0.13"]
        assert _gid(ax, "area-total:0", "texts").get_text() == "2.60"
        assert _gid(ax, "area-total:2", "texts").get_text() == "2.80"
        fig, qa, _path = draw(area_big())
        ax = fig.axes[0]
        _clean(qa)
        assert [_squeeze(_gid(ax, f"area-label:{i}", "texts").get_text()) for i in range(2)] == [
            "国内1,250,000", "海外270,001"]
        assert _gid(ax, "area-total:0", "texts").get_text() == "1,500,000"
        assert _gid(ax, "area-total:2", "texts").get_text() == "1,520,001"
        fig, _qa, _path = draw(area_zero())
        assert _squeeze(_gid(fig.axes[0], "area-label:2", "texts").get_text()) == "海外事業0.0"

    def test_thin_bands_keep_their_labels_apart_with_leaders(self, draw):
        panel = area_dominant()
        fig, qa, _path = draw(panel)
        _clean(qa)
        labels = _check_area(fig, qa, panel)
        assert [_squeeze(t.get_text()) for t in labels] == ["火力9,500", "水力44", "太陽光28", "風力8", "地熱2"]
        assert qa["area_label_leaders"] >= 3
        leaders = _gids(fig.axes[0], RP._AREA_LEADER_GID, "texts")
        assert all(a.arrow_patch is not None and a.arrow_patch.get_linewidth() < 1 for a in leaders)

    def test_a_part_that_is_zero_draws_no_height_and_keeps_its_markers(self, draw):
        panel = area_zero()
        fig, qa, _path = draw(panel)
        _clean(qa)
        _check_area(fig, qa, panel)
        ax = fig.axes[0]
        assert list(_gid(ax, "area-line:1").get_ydata())[:2] == [50.0, 52.0]          # on the boundary below
        assert list(_gid(ax, "area-line:2").get_ydata())[2:] == [59.0, 65.0, 81.0]
        assert qa["area_markers"] == 15

    def test_long_names_wrap_and_leave_the_plot_its_room(self, draw):
        panel = area_max()
        fig, qa, _path = draw(panel)
        _clean(qa)
        labels = _check_area(fig, qa, panel)
        assert "\n" in labels[0].get_text()
        assert _squeeze(labels[0].get_text()) == _squeeze(panel["series"][0]["name"]) + "1,959,879"
        plot = fig.axes[0].get_window_extent(renderer=fig._get_renderer())
        assert plot.width >= 0.3 * fig.bbox.width
        assert all(_box(fig, t).x1 <= fig.bbox.x1 for t in labels)

    @pytest.mark.parametrize("periods,most", [(3, 3), (8, 8), (9, 5), (24, 8)])
    def test_period_ticks_are_thinned_as_on_a_period_line(self, draw, periods, most):
        panel = area_max(parts=3, periods=periods, pid=f"s5_art{periods}")
        fig, qa, _path = draw(panel)
        ax = fig.axes[0]
        ticks = list(ax.get_xticks())
        shown = [t.get_text() for t in ax.get_xticklabels()]
        assert qa["tick_overlaps"] == 0 and len(ticks) <= most
        assert ticks[0] == panel["x"][0] and shown[0] == panel["labels"][0]
        assert all(panel["labels"][panel["x"].index(v)] == text for v, text in zip(ticks, shown))
        steps = {panel["x"].index(b) - panel["x"].index(a) for a, b in zip(ticks, ticks[1:])}
        assert len(steps) <= 1                                        # every k-th from the first

    def test_the_value_axis_starts_at_zero_and_prints_plain_numbers(self, draw):
        fig, qa, _path = draw(area_big())
        ax = fig.axes[0]
        assert ax.get_ylim()[0] == 0.0
        texts = [t.get_text() for t in ax.get_yticklabels() if t.get_text()]
        assert texts[0] == "0" and all("e" not in t and "." not in t for t in texts)
        assert any("," in t for t in texts)

    @pytest.mark.parametrize("seed", range(24))
    def test_random_panels_keep_the_geometry_and_stay_clean(self, draw, seed):
        panel = area_random(seed)
        fig, qa, _path = draw(panel)
        _clean(qa)
        assert qa["size_px"][0] == 1100 and qa["size_px"][1] <= 2100
        _check_area(fig, qa, panel)


class TestSpread:
    def test_the_example(self, draw):
        panel = spread()
        fig, qa, _path = draw(panel)
        ax = fig.axes[0]
        _clean(qa)
        dots, texts = _check_spread(fig, qa, panel)
        assert sorted(dots) == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (2, 1), (2, 2)]
        assert [ax.transData.inverted().transform((d[1], d[2]))[0] for d in (dots[(0, 1)], dots[(0, 0)], dots[(0, 2)])] \
            == pytest.approx([1500.0, 1700.0, 1900.0])
        # (every value is a forecast: all hollow)
        assert qa["spread_hollow"] == 7 and qa["spread_rings"] == 3 and qa["spread_ranges"] == 3
        assert qa["spread_nudged"] == 0
        assert list(_gid(ax, "spread-range:0").get_xdata()) == [1500.0, 1900.0]
        assert list(_gid(ax, "spread-range:1").get_xdata()) == [3600.0, 4000.0]
        assert list(_gid(ax, "spread-range:2").get_xdata()) == [5200.0, 6000.0]
        # the lowest and the highest of each row (the middle one of a row of three only when it fits)
        assert {"1,500", "1,900"} <= set(_row_values(texts, 0)) <= {"1,500", "1,700", "1,900"}
        assert _row_values(texts, 1) == ["3,600", "4,000"]
        assert _row_values(texts, 2) == ["5,200", "6,000"]
        assert qa["x_lim"] == qa["value_lim"] == tuple(panel["x_range"])

    def test_rows_run_from_the_top_in_the_panels_order(self, draw):
        panel = spread_max()
        fig, qa, _path = draw(panel)
        ax = fig.axes[0]
        _check_spread(fig, qa, panel)
        ys = [_box(fig, t).y1 for t in ax.get_yticklabels()]
        assert ys == sorted(ys, reverse=True)
        # (nothing is sorted here)
        panel = spread()
        panel["labels"].reverse()
        panel["chosen"].reverse()
        for s in panel["series"]:
            for key in ("values", "basis", "sources"):
                s[key].reverse()
        fig, qa, _path = draw(panel)
        _check_spread(fig, qa, panel)
        assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == ["2035", "2030", "2025"]

    def test_the_unit_is_the_axis_title_under_the_ticks(self, draw):
        fig, _qa, _path = draw(spread())
        ax = fig.axes[0]
        unit = _gid(ax, "spread-unit", "texts")
        assert unit.get_text() == "万台"
        ticks = [_box(fig, t) for t in ax.get_xticklabels() if t.get_text()]
        assert _box(fig, unit).y1 <= min(b.y0 for b in ticks) + 0.5
        texts = [t.get_text() for t in ax.get_xticklabels() if t.get_text()]
        assert all("e" not in t for t in texts) and any("," in t for t in texts)

    def test_colour_is_the_source_and_fill_is_the_basis(self, draw):
        panel = spread_max()
        fig, qa, _path = draw(panel)
        dots, _texts = _check_spread(fig, qa, panel)
        hollow = {key for key, (ln, *_r) in dots.items() if to_hex(ln.get_markerfacecolor()) == "#ffffff"}
        assert hollow == {(0, 2), (6, 3), (0, 4), (7, 4)}                 # 推定, 二次, two forecasts
        assert {to_hex(dots[(0, k)][0].get_markeredgecolor()) for k in range(6)} == set(RP.CAT[:6])
        # one marker shape for every source; a hollow dot is a little larger with an outline
        assert {ln.get_marker() for ln, *_r in dots.values()} == {"o"}
        assert dots[(0, 2)][0].get_markersize() > dots[(0, 1)][0].get_markersize()

    def test_the_ring_marks_the_chosen_dot_only(self, draw):
        panel = spread_max()
        fig, qa, _path = draw(panel)
        ax = fig.axes[0]
        _check_spread(fig, qa, panel)
        assert qa["spread_rings"] == 7
        assert _gids(ax, "spread-ring:6") == []                           # its chosen source was left out
        ring = _gid(ax, "spread-ring:1")
        assert list(ring.get_xdata()) == [820.0] and to_hex(ring.get_markeredgecolor()) == RP.CAT[1]
        # a hollow chosen dot: two circles, both outlines
        panel = spread()
        fig, _qa, _path = draw(panel)
        ax = fig.axes[0]
        dot, ring = _gid(ax, "spread-dot:0:0"), _gid(ax, "spread-ring:0")
        assert to_hex(dot.get_markerfacecolor()) == "#ffffff" and to_rgba(ring.get_markerfacecolor())[3] == 0
        assert ring.get_markersize() - ring.get_markeredgewidth() > dot.get_markersize() + dot.get_markeredgewidth()

    def test_nothing_is_computed_from_the_dots(self, draw):
        panel = spread_max()
        fig, qa, _path = draw(panel)
        ax = fig.axes[0]
        drawn = len(_gids(ax, "spread-dot")) + len(_gids(ax, "spread-ring")) + len(_gids(ax, "spread-range"))
        # (besides them only the zero line: no mean, no median, no band)
        extra = [ln for ln in ax.lines if not str(ln.get_gid() or "").startswith("spread-")]
        assert len(ax.lines) == drawn + len(extra) and len(extra) == 1
        assert list(extra[0].get_xdata()) == [0, 0]
        assert not ax.patches
        printed = {t.get_text() for t in _gids(ax, "spread-value", "texts")}
        values = {RP._heat_text(float(v), 0, True) for s in panel["series"] for v in s["values"] if v is not None}
        assert printed <= values

    def test_the_lowest_and_the_highest_value_of_a_row_are_printed(self, draw):
        panel = spread_max()
        fig, qa, _path = draw(panel)
        _dots, texts = _check_spread(fig, qa, panel)
        assert _row_values(texts, 0) == ["1,195", "1,210"]                # six dots: the two ends only
        assert _row_values(texts, 1) == ["790", "820"]
        assert _row_values(texts, 2) == ["-150", "-310"]
        assert _row_values(texts, 3) == ["40", "41"]                      # 40 three times: printed once
        assert {"1,480", "1,500"} == set(_row_values(texts, 4))
        assert _row_values(texts, 5) == ["0"]                             # a single source (0.4 at 0 decimals)
        assert _row_values(texts, 6) == ["2,400", "600"]
        assert {"100", "95"} <= set(_row_values(texts, 7)) <= {"100", "95", "97"}

    def test_numbers_are_rounded_half_away_from_zero_and_never_minus_zero(self, draw):
        panel = spread_rounding()
        fig, qa, _path = draw(panel)
        _clean(qa)
        _dots, texts = _check_spread(fig, qa, panel)
        assert _row_values(texts, 0) == ["0.13", "2.68"]
        assert _row_values(texts, 1) == ["0.00", "3.00"]

    def test_dots_that_coincide_move_apart_vertically_never_horizontally(self, draw):
        panel = spread_same()
        fig, qa, _path = draw(panel)
        ax = fig.axes[0]
        _clean(qa)
        dots, texts = _check_spread(fig, qa, panel)
        row = [dots[(0, k)] for k in range(4)]
        assert {ln.get_xdata()[0] for ln, *_r in row} == {100.0}
        assert len({round(py, 3) for _ln, _px, py, _r in row}) == 4
        centre = ax.transData.transform((100.0, ax.get_yticks()[0]))[1]
        assert row[2][2] == pytest.approx(centre)                         # the chosen one stays
        assert qa["spread_nudged"] == 3
        assert _row_values(texts, 0) == ["100"]                           # one number for the pile
        # the line of a row whose dots all coincide has no length, and the row without them is untouched
        assert list(_gid(ax, "spread-range:0").get_xdata()) == [100.0, 100.0]
        assert all(dots[(1, k)][2] == pytest.approx(dots[(1, 0)][2]) for k in (1, 3))
        assert _row_values(texts, 1) == ["120", "80", "90"] or _row_values(texts, 1) == ["120", "80"]

    def test_a_row_grows_with_its_pile_of_dots(self, draw):
        fig, _qa, _path = draw(spread_max())
        ax = fig.axes[0]
        ys = list(ax.get_yticks())
        top = ax.get_ylim()[1]
        heights = [2 * (ys[0] - top)]
        for y in ys[1:]:
            heights.append(2 * (y - top - sum(heights)))
        # six dots on one value take more room than a single dot
        assert heights[0] > heights[5] and min(heights) > 0
        assert sum(heights) == pytest.approx(ax.get_ylim()[0] - top)

    def test_the_legend_lists_the_sources_by_colour(self, draw):
        panel = spread()
        fig, _qa, _path = draw(panel)
        _notes, key = _legends(fig)
        assert key[0] == ["IEA", "調査会社A", "example.org", RP.FORECAST_NOTE]
        handles = key[2].legend_handles
        assert [to_hex(h.get_color()) for h in handles[:3]] == RP.CAT[:3]
        assert all(h.get_marker() == "o" for h in handles[:3])
        # no forecast, nothing but 公表: only the sources
        fig, _qa, _path = draw(spread_min())
        assert _legends(fig)[1][0] == ["調査会社A", "調査会社B"]
        # 二次 without a forecast: the existing hollow note
        panel = spread_min()
        panel["series"][0]["basis"] = ["二次"]
        fig, _qa, _path = draw(panel)
        assert _legends(fig)[1][0] == ["調査会社A", "調査会社B", RP.HOLLOW_NOTE]

    def test_long_source_names_stay_inside_the_image(self, draw):
        panel = spread_max()
        fig, qa, _path = draw(panel)
        _clean(qa)
        _notes, key = _legends(fig)
        assert key[1].x0 >= fig.bbox.x0 and key[1].x1 <= fig.bbox.x1
        assert _squeeze(key[0][0]) == _squeeze(SOURCES[0])

    def test_one_row_and_a_single_source_in_a_row(self, draw):
        panel = spread_min()
        fig, qa, _path = draw(panel)
        _clean(qa)
        _dots, texts = _check_spread(fig, qa, panel)
        assert _row_values(texts, 0) == ["12.50", "18.25"]
        assert qa["spread_rings"] == 0 and qa["spread_ranges"] == 1
        panel = spread_max()
        fig, qa, _path = draw(panel)
        assert _gids(fig.axes[0], "spread-range:5") == [] and qa["spread_ranges"] == 7

    def test_a_wide_range_keeps_every_dot_and_number_readable(self, draw):
        panel = spread_wide()
        fig, qa, _path = draw(panel)
        _clean(qa)
        _dots, texts = _check_spread(fig, qa, panel)
        assert _row_values(texts, 0) == ["1.2", "1.5"]
        assert _row_values(texts, 1) == ["28.0", "30.0"]
        assert {"380.0", "420.0"} <= set(_row_values(texts, 2))
        assert _row_values(texts, 3) == ["1,200.0", "1,250.0"]

    @pytest.mark.parametrize("seed", range(32))
    def test_random_panels_keep_the_geometry_and_stay_clean(self, draw, seed):
        panel = spread_random(seed)
        fig, qa, _path = draw(panel)
        _clean(qa)
        assert qa["size_px"][0] == 1100 and qa["size_px"][1] <= 2100
        _dots, texts = _check_spread(fig, qa, panel)
        for j in range(len(panel["labels"])):
            values = sorted({float(s["values"][j]) for s in panel["series"] if s["values"][j] is not None})
            count = sum(1 for s in panel["series"] if s["values"][j] is not None)
            got = len(_row_values(texts, j))
            # the two ends always; every value of a row of at most three dots when it fits
            assert got >= min(2, len(values))
            assert got <= (len(values) if count <= 3 else 2)


class TestNumbersBelongToTheirDots:
    """A printed number must read as ITS dot's value: nearer to that dot than
    to any other dot of the row, or tied to it by a thin line."""

    # (seed, how the row is found): the two panels of the review
    @pytest.mark.parametrize("seed,row", [(68, 7), (112, "世界")])
    def test_the_reviewed_panels(self, draw, seed, row):
        panel = spread_random(seed)
        j = row if isinstance(row, int) else panel["labels"].index(row)
        fig, qa, _path = draw(panel)
        _clean(qa)
        dots, texts = _check_spread(fig, qa, panel)
        assert qa["value_labels_misattached"] == 0 and qa["spread_labels_forced"] == 0
        mine = [(t, own, rest, line) for t, jj, own, rest, line in _spread_numbers(fig, panel, dots) if jj == j]
        assert all(line is not None or own < rest for _t, own, rest, line in mine)
        # the row's lowest and highest value are still printed
        values = sorted(float(s["values"][j]) for s in panel["series"] if s["values"][j] is not None)
        decimals = panel["decimals"]
        printed = {t.get_text() for t, *_r in mine}
        assert {RP._heat_text(values[0], decimals, True), RP._heat_text(values[-1], decimals, True)} <= printed

    @pytest.mark.parametrize("seed", range(32, 192))
    def test_random_panels_never_print_a_number_at_another_dot(self, draw, seed):
        panel = spread_random(seed)
        fig, qa, _path = draw(panel)
        _clean(qa)
        assert qa["value_labels_misattached"] == 0 and qa["spread_labels_forced"] == 0
        _dots, texts = _check_spread(fig, qa, panel)
        for j in range(len(panel["labels"])):
            values = {float(s["values"][j]) for s in panel["series"] if s["values"][j] is not None}
            assert len(_row_values(texts, j)) >= min(2, len(values))      # the two ends are never left out

    def test_a_pile_of_nearly_equal_values_keeps_each_number_at_its_own_dot(self, draw):
        # six dots piled on nearly one value at the right edge of the plot
        panel = spread_of("s5_spt", ["A社", "B社"], ["出典X", "出典Y", "出典Z", "出典W", "出典V", "出典U"],
                          [[100000.0, 10.0], [100001.0, 20.0], [100002.0, None], [100003.0, None],
                           [100004.0, None], [100005.0, None]], [2, None], row_kind="entity")
        fig, qa, _path = draw(panel)
        _clean(qa)
        dots, texts = _check_spread(fig, qa, panel)
        assert _row_values(texts, 0) == ["100,000", "100,005"]
        assert qa["value_labels_misattached"] == 0
        for _t, _j, own, rest, line in _spread_numbers(fig, panel, dots):
            assert line is not None or own < rest

    def test_one_value_in_every_row_with_a_widened_range(self, draw):
        panel = spread_equal()
        fig, qa, _path = draw(panel)
        _clean(qa)
        dots, texts = _check_spread(fig, qa, panel)
        assert [_row_values(texts, j) for j in range(3)] == [["250"], ["250"], ["250"]]
        assert qa["value_labels_misattached"] == 0 and qa["spread_value_leaders"] == 0
        assert {ln.get_xdata()[0] for ln, *_r in dots.values()} == {250.0}
        assert [_squeeze(v) for v in _legends(fig)[1][0]] == [_squeeze(s["name"]) for s in panel["series"]]

    def test_the_fact_counts_a_number_placed_at_another_dot(self):
        # two dots of one row, 40 px apart, radius 5; a number 30 x 10 px
        dots = [(100.0, 50.0, 5.0), (140.0, 50.0, 5.0)]

        def right_of(i, gap=3.0):
            x = dots[i][0] + dots[i][2] + gap
            return (x, 45.0, x + 30.0, 55.0)

        def left_of(i, gap=3.0):
            x = dots[i][0] - dots[i][2] - gap
            return (x - 30.0, 45.0, x, 55.0)
        count = RP._spread_misattached
        assert count([(dots, [(left_of(0), [0], False), (right_of(1), [1], False)])]) == 0
        # the first dot's number printed right of the SECOND dot: wrong dot
        assert count([(dots, [(right_of(1), [0], False)])]) == 1
        # ... unless a thin line ties it to its own dot
        assert count([(dots, [(right_of(1), [0], True)])]) == 0
        # between the two, nearer to the other one; exactly halfway (a tie) is not attached either
        assert count([(dots, [((116.0, 45.0, 133.0, 55.0), [0], False)])]) == 1
        assert count([(dots, [((110.0, 45.0, 130.0, 55.0), [0], False)])]) == 1
        assert count([(dots, [((108.0, 45.0, 126.0, 55.0), [0], False)])]) == 0
        # one number for two dots with the same value: either of them may be the nearest
        assert count([(dots, [(right_of(1), [0, 1], False)])]) == 0
        # a row with one dot; rows are counted separately and summed
        assert count([(dots[:1], [(right_of(0), [0], False)])]) == 0
        assert count([(dots, [(right_of(1), [0], False), (left_of(0), [1], False)]),
                      (dots, [(right_of(1), [0], False)]), (dots, [])]) == 3
        assert count([]) == 0

    def test_the_gap_is_measured_from_the_box_to_the_dots_edge(self):
        assert RP._dot_gap((10.0, 0.0, 20.0, 10.0), (0.0, 5.0, 4.0)) == pytest.approx(6.0)
        assert RP._dot_gap((10.0, 0.0, 20.0, 10.0), (15.0, 5.0, 4.0)) == pytest.approx(-4.0)     # the dot is under it
        assert RP._dot_gap((3.0, 4.0, 20.0, 10.0), (0.0, 0.0, 1.0)) == pytest.approx(4.0)        # (a corner)


class TestLanes:
    def test_far_dots_stay_where_they_are(self):
        assert RP._spread_lanes([0.0, 40.0, 90.0], [5.0, 5.0, 5.0], None) == [0.0, 0.0, 0.0]

    @pytest.mark.parametrize("seed", range(40))
    def test_no_two_dots_overlap_and_the_first_stays(self, seed):
        r = random.Random(seed)
        n = r.randint(1, 6)
        xs = [r.choice([10.0, 10.0, 12.0, 30.0, r.uniform(0, 60)]) for _ in range(n)]
        radii = [r.choice([4.5, 5.5, 9.0]) for _ in range(n)]
        first = r.choice([None] + list(range(n)))
        out = RP._spread_lanes(xs, radii, first)
        assert len(out) == n and (first is None or out[first] == 0.0)
        for a in range(n):
            for b in range(a + 1, n):
                assert math.hypot(xs[a] - xs[b], out[a] - out[b]) >= radii[a] + radii[b]
        # (moved no further than the pile needs)
        assert max(abs(v) for v in out) <= 2 * sum(radii) + 2 * n


class TestRefusal:
    @pytest.mark.parametrize("form", list(EXAMPLES))
    def test_classic_refuses_the_new_forms(self, tmp_path, form):
        for style in ("classic", "no-such-style"):
            with pytest.raises(ValueError, match="描画できません"):
                render_png(EXAMPLES[form](), tmp_path / "c.png", style=style)
        assert not (tmp_path / "c.png").exists()

    def test_the_form_tuples(self):
        assert RP._STAGE5_FORMS == ("area", "spread")
        assert RP._NEW_FORMS == (RP._STAGE1_FORMS + RP._STAGE2_FORMS + RP._STAGE3_FORMS + RP._STAGE4_FORMS
                                 + RP._STAGE5_FORMS)
        assert RP._STAGE4_FORMS == ("bubble", "rank")
        assert RP._DRAWN_FORMS == ("bar", "hbar", "stacked_bar", "stacked_hbar", "line_xy")

    @pytest.mark.parametrize("form,change", [
        ("area", lambda p: p.pop("x")),
        ("area", lambda p: p["x"].pop()),
        ("area", lambda p: p["x"].reverse()),
        ("area", lambda p: p.update(series=p["series"][:1], totals=[400.0, 410.0, 400.0, 400.0])),
        ("area", lambda p: p.update(series=p["series"] * 3)),
        ("area", lambda p: [p["labels"].pop(), p["labels"].pop(), p["x"].pop(), p["x"].pop(), p["totals"].pop(),
                            p["totals"].pop()] + [s[k].pop() for s in p["series"]
                                                  for k in ("values", "values", "basis", "basis")]),
        ("area", lambda p: p["series"][0]["values"].__setitem__(1, None)),
        ("area", lambda p: p["series"][0]["values"].__setitem__(1, -5)),
        ("area", lambda p: p["series"][0]["values"].__setitem__(1, float("nan"))),
        ("area", lambda p: p["series"][0]["values"].__setitem__(1, "410")),
        ("area", lambda p: p["series"][2].update(values=[0, 0, 0, 0])),
        ("area", lambda p: p["series"][1]["basis"].pop()),
        ("area", lambda p: p.pop("totals")),
        ("area", lambda p: p["totals"].pop()),
        ("area", lambda p: p["totals"].__setitem__(0, 800.0)),
        ("area", lambda p: p.pop("y_max")),
        ("area", lambda p: p.update(y_max=850.0)),
        ("area", lambda p: p.update(y_max=float("inf"))),
        ("area", lambda p: p.pop("decimals")),
        ("area", lambda p: p.update(decimals=1.0)),
        ("area", lambda p: p.update(part_of=None)),
        ("area", lambda p: p.update(notes=[])),
        ("area", lambda p: p.update(notes=[""])),
        ("area", lambda p: p.update(notes="注記")),
        ("spread", lambda p: p.update(series=p["series"][:1], chosen=[0, 0, None])),
        ("spread", lambda p: p.update(series=p["series"] * 3)),
        ("spread", lambda p: p.update(labels=p["labels"] * 3, chosen=p["chosen"] * 3,
                                      series=[{**s, "values": s["values"] * 3, "basis": s["basis"] * 3,
                                               "sources": s["sources"] * 3} for s in p["series"]])),
        ("spread", lambda p: p["series"][1].update(name="IEA")),
        ("spread", lambda p: p["series"][1].update(name="")),
        ("spread", lambda p: p["series"][0]["values"].__setitem__(0, "1700")),
        ("spread", lambda p: p["series"][0]["values"].__setitem__(0, float("inf"))),
        ("spread", lambda p: p["series"][0].update(values=[None, None, None])),
        ("spread", lambda p: [s["values"].__setitem__(1, None) for s in p["series"]]),
        ("spread", lambda p: p["series"][0]["basis"].pop()),
        ("spread", lambda p: p.pop("x_range")),
        ("spread", lambda p: p.update(x_range=[6360.0, 1140.0])),
        ("spread", lambda p: p.update(x_range=[1600.0, 6360.0])),
        ("spread", lambda p: p.pop("chosen")),
        ("spread", lambda p: p["chosen"].pop()),
        ("spread", lambda p: p.update(chosen=[0, 0, 3])),
        ("spread", lambda p: p.update(chosen=[0, 0, 0])),
        ("spread", lambda p: p.update(chosen=[0, 0, True])),
        ("spread", lambda p: p.update(chosen=[0, 0, 1.0])),
        ("spread", lambda p: p.pop("decimals")),
        ("spread", lambda p: p.update(decimals=-1)),
        ("spread", lambda p: p.update(row_kind="rows")),
        ("spread", lambda p: p.pop("row_kind")),
        ("spread", lambda p: p.update(notes=[])),
        ("spread", lambda p: p.pop("notes")),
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

    def test_the_input_panel_is_not_changed(self, tmp_path):
        for build in list(EXAMPLES.values()) + list(LIMITS.values()):
            panel = build()
            before = copy.deepcopy(panel)
            render_png(panel, tmp_path / "p.png", style="enhanced")
            assert panel == before


def _other_panels():
    """The five existing forms and the nine forms of stages 1-4a."""
    t4 = importlib.import_module("deep_research_tool.tests.test_chart_stage4_png")
    old, new = t4._other_panels()
    return old, new + [t4.bubble(), t4.rank()]


class TestOtherFormsUntouched:
    def test_they_never_take_the_stage_4b_code(self, tmp_path, monkeypatch):
        def boom(*args, **kwargs):
            raise AssertionError("another form went through the stage-4b code")
        for name in ("_draw_area", "_draw_spread", "_spread_lanes", "_spread_misattached"):
            monkeypatch.setattr(RP, name, boom)
        old, new = _other_panels()
        assert {p["form"] for p in old + new} == set(RP._DRAWN_FORMS + RP._NEW_FORMS) - set(RP._STAGE5_FORMS)
        for panel in old + new:
            for style in (("classic", "enhanced") if panel in old else ("enhanced",)):
                qa = {}
                path = render_png(copy.deepcopy(panel), tmp_path / f"{style}_{panel['id']}.png", style=style, qa=qa)
                assert path.exists() and not (AREA_FACTS | SPREAD_FACTS) & set(qa)

    def test_rendering_is_repeatable_around_a_stage_4b_form(self, tmp_path):
        old, new = _other_panels()
        for panel in old + new:
            for style in (("classic", "enhanced") if panel in old else ("enhanced",)):
                first = render_png(copy.deepcopy(panel), tmp_path / "a.png", style=style).read_bytes()
                for build in (area, spread):
                    render_png(build(), tmp_path / "n.png", style="enhanced")
                again = render_png(copy.deepcopy(panel), tmp_path / "b.png", style=style).read_bytes()
                assert first == again, (style, panel["id"])

    def test_a_stage_4b_form_draws_the_same_bytes_twice(self, tmp_path):
        for build in (area, area_max, spread, spread_max):
            a = render_png(build(), tmp_path / "a.png", style="enhanced").read_bytes()
            b = render_png(build(), tmp_path / "b.png", style="enhanced").read_bytes()
            assert a == b

    def test_an_unknown_form_is_still_refused_in_both_styles(self, tmp_path):
        for style in ("classic", "enhanced"):
            for form in ("sankey", "stacked_area", "dot"):
                with pytest.raises(ValueError, match="描画できません"):
                    render_png(dict(area(), form=form), tmp_path / "x.png", style=style)

    def test_the_renderer_does_not_import_the_gates(self):
        import inspect
        source = inspect.getsource(RP)
        assert "from .forms" not in source and "import forms" not in source and "chartkit.forms" not in source
        # … and prints the notes it is given: none of the stage-4b sentences is written in the renderer
        for note in (AREA_NOTE, PARTIAL_NOTE, SPREAD_NOTE, CHOSEN_NOTE):
            assert note not in source
