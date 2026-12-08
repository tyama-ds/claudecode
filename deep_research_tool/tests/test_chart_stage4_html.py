"""
Charts, stage 4a — the HTML side (enhanced only): bubble (the scatter with a
third measure as the circle's AREA) and rank (lines of computed ranks, 1 at
the top, on the shared period axis). The panels are built by hand from the
renderer contract.
- a page without a new-form panel is the page it always was (same bytes);
  the panels of the earlier stages keep their spec and markup
- SPEC1 carries what the spec decided (size_title / size_unit / size_range;
  n / decimals / ranks; notes); no "<" from the data reaches the script
- under node (when installed): the chart configs (ranges, colours, drawing
  order, radii, hollow rule, tooltips, reversed rank axis, ticks), the size
  key, the legends, the hidden table, rounding, escaping, broken contracts
- in a browser (when Playwright + Chromium are installed): drawn offline
  without a console error at 900 px and 390 px in light and dark mode;
  measured from the chart objects over a seeded random set: radius² is
  proportional to the size value, the y position to the rank, no label box
  on another, the page never scrolls sideways (also with one long word)
No paid API, no network.
"""

import importlib
import json
import math
import os
import random
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from deep_research_tool.chartkit import render_html

RH = importlib.import_module("deep_research_tool.chartkit.render_html")
HERE = Path(RH.__file__).resolve().parent
PRELUDE = HERE / "prelude.js"
FORMS_JS = HERE / "prelude_forms.js"

BUBBLE_SIZE_NOTE = "円の面積＝{title}（{unit}）"
RANK_NOTE = "順位は、図に載せた {n} 系列の中での値の大きい順です（プログラムが計算）"
RANK_TIE_NOTE = "同じ値は同じ順位です"
NOTE_HOLLOW = "白抜き＝換算・導出・推定・二次"
NOTE_FORECAST = "破線・白抜き＝予測値"
SCATTER_DROPPED = "片方の値しかない 3 件は描いていません"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUE, GREY = "#2a78d6", "#888780"
CLEAR = "rgba(0,0,0,0)"
ALPHA, LEAST = 0.55, 3 / 26           # (the smallest circle: 3/26 of the largest radius, at every width)
BUBBLE_FLOOR_NOTE = "値が最大の約 1.3% に満たない円は、見える最小の大きさで描いています（面積は値に比例していません）"
SMALLEST = "（最小サイズ）"
EVIL = '</script><img src=x onerror="window.__x=1">\'"&<b>'
LONG_WORD = "Supercalifragilisticexpialidocious_International_Holdings_Corporation_Limited"


def rmax(width):
    """The largest bubble's radius at a chart width (26 px wide, 18 px on a phone)."""
    return max(18.0, min(26.0, 18 + (width - 318) * 8 / 510))


def radius(big, value, top):
    """A bubble's radius: the area is the value; below (3/26)² of the largest value, the smallest circle."""
    return big * max(LEAST, math.sqrt(value / top))


def _ser(name, values, basis=None, forecast=None, role="context"):
    n = len(values)
    return {"name": name, "role": role, "values": list(values), "basis": list(basis or ["公表"] * n),
            "sources": [{"evidence_id": "e%d" % i, "forecast": bool(forecast and forecast[i])} for i in range(n)]}


def _pad(values, share=0.14):
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1.0
    return [round(lo - share * span, 6), round(hi + share * span, 6)]


def bubble(pid, labels, xs, ys, zs, *, emphasis=None, basis=None, forecast=None, notes=None,
           size_title="従業員数 2024", size_unit="人", x_unit="億円", y_unit="%"):
    """A bubble panel as the spec writes it: the ranges padded by 14 % of the
    span, size_range = the smallest and the largest size value, notes[0] says
    what the area means."""
    basis, forecast = basis or [None] * 3, forecast or [None] * 3
    return {"id": pid, "form": "bubble", "title": "売上高と営業利益率（2024年）", "unit": y_unit, "caption": "c",
            "judgment": "j", "labels": list(labels), "x_title": "売上高 2024", "y_title": "営業利益率 2024",
            "x_unit": x_unit, "y_unit": y_unit, "x_range": _pad(xs), "y_range": _pad(ys), "emphasis": emphasis,
            "size_title": size_title, "size_unit": size_unit, "size_range": [float(min(zs)), float(max(zs))],
            "size_floor": float(max(zs)) * LEAST ** 2,
            "notes": [BUBBLE_SIZE_NOTE.format(title=size_title, unit=size_unit)]
            + ([BUBBLE_FLOOR_NOTE] if min(zs) < max(zs) * LEAST ** 2 else []) + list(notes or []),
            "series": [_ser("売上高 2024", xs, basis[0], forecast[0]), _ser("営業利益率 2024", ys, basis[1], forecast[1]),
                       _ser(size_title, zs, basis[2], forecast[2])]}


def bubble_example():
    """The contract's example."""
    return {"id": "s4_bb", "form": "bubble", "title": "売上高と営業利益率（2024年）", "unit": "%", "caption": "c",
            "judgment": "j", "labels": ["A社", "B社", "C社", "D社"], "x_title": "売上高 2024",
            "y_title": "営業利益率 2024", "x_unit": "億円", "y_unit": "%", "x_range": [174.0, 1326.0],
            "y_range": [4.17, 16.33], "emphasis": "A社", "size_title": "従業員数 2024", "size_unit": "人",
            "size_range": [900.0, 12000.0], "notes": ["円の面積＝従業員数 2024（人）"],
            "series": [_ser("売上高 2024", [1200, 800, 450, 300], ["公表", "公表", "公表", "推定"]),
                       _ser("営業利益率 2024", [12.5, 8.0, 15.0, 5.5]),
                       _ser("従業員数 2024", [12000, 7000, 2500, 900])]}


def bubble12():
    xs = [1200, 950, 870, 640, 610, 480, 455, 330, 300, 210, 150, 90]
    ys = [12.5, 6.1, 9.4, 15.2, 4.8, 11.0, 7.7, 13.9, 3.2, 8.8, 5.5, 10.4]
    zs = [52000, 31000, 44000, 9000, 27000, 12000, 18500, 4200, 15000, 2600, 7000, 1100]
    return bubble("bb12", [f"企業{c}" for c in "ABCDEFGHIJKL"], xs, ys, zs, emphasis="企業D")


def bubble_span():
    """Sizes spanning 1 : 10,000 (the small ones are drawn at the floor radius)."""
    return bubble("bbspan", ["巨大", "大", "中", "小", "極小", "最小"], [900, 700, 520, 380, 250, 120],
                  [8.0, 12.0, 5.0, 14.0, 9.5, 11.0], [5000000, 800000, 90000, 6000, 1200, 500])


def bubble_overlap():
    """Bubbles on each other: a small one inside a large one, two near twins."""
    return bubble("bbover", ["甲社", "乙社", "丙社", "丁社", "戊社", "己社", "庚社"], [500, 505, 520, 498, 900, 905, 200],
                  [10.0, 10.2, 9.8, 10.6, 5.0, 5.1, 14.0], [9000, 800, 5000, 300, 7000, 6800, 2500], emphasis="乙社")


def bubble_long():
    return bubble("bblong", ["株式会社グローバル・ホールディングス・ジャパン", "Very Long Company Name International Inc.", "短",
                             "中くらいの名前の会社", "もうひとつ長い名前のグループ本社", "X"],
                  [200, 950, 400, 430, 940, 100], [12.5, 30.2, 5, 6.5, 27, 2], [3000, 15000, 800, 6000, 9000, 400],
                  emphasis="短")


def bubble_negative():
    return bubble("bbneg", ["A社", "B社", "C社", "D社", "E社", "F社"], [-420, -80, 150, 300, 610, 900],
                  [-6.5, 3.0, -1.2, 8.4, -3.8, 12.0], [4000, 9000, 1500, 12000, 700, 6000],
                  x_unit="百万円", size_title="店舗数 2024", size_unit="店")


def bubble_hollow():
    """Every bubble is open: each for another reason."""
    return bubble("bbopen", ["A社", "B社", "C社", "D社", "E社"], [300, 520, 610, 780, 900], [5.0, 9.0, 6.5, 12.0, 8.0],
                  [900, 4000, 2500, 12000, 7000],
                  basis=[["推定", "公表", "公表", "公表", "公表"], ["公表", "二次", "公表", "公表", "公表"],
                         ["公表", "公表", "換算", "公表", "導出"]],
                  forecast=[None, None, [False, False, False, True, False]])


def bubble_tiny():
    """Size values far below 1: printed as they are, never as 0."""
    return bubble("bbtiny", ["A社", "B社", "C社", "D社"], [300, 520, 780, 900], [5.0, 9.0, 12.0, 8.0],
                  [0.00001, 0.00002, 0.00003, 0.00004], size_title="時価総額 2024", size_unit="兆円")


def bubble_gallery():
    return [bubble_tiny(), bubble_example(), dict(bubble_example(), id="bbnoem", emphasis=None), bubble12(),
            dict(bubble12(), id="bb12n", emphasis=None), bubble_span(), bubble_overlap(), bubble_long(),
            bubble_negative(), bubble_hollow()]


def ranks_of(columns):
    """Ranks per period, 1 = the largest; equal values share the better rank."""
    return [[1 + sum(o > v for o in col) for v in col] for col in columns]


def rank(pid, labels, x, rows, *, emphasis=None, decimals=0, basis=None, forecast=None, unit="万台",
         title="出荷台数（万台）", notes=None):
    """A rank panel as the spec writes it, from rows {name: values}: ranks per
    period, series ordered by the rank at the last period (ties: by the rank
    at the first, then the original order), the notes."""
    names = list(rows)
    cols = [[rows[k][j] for k in names] for j in range(len(labels))]
    rk = ranks_of(cols)                                          # rk[period][series]
    order = sorted(range(len(names)), key=lambda i: (rk[-1][i], rk[0][i], i))
    tie = any(len(set(col)) < len(col) for col in cols)
    series = []
    for i in order:
        s = _ser(names[i], rows[names[i]], (basis or {}).get(names[i]), (forecast or {}).get(names[i]),
                 role="emphasis" if names[i] == emphasis else "context")
        s["ranks"] = [rk[j][i] for j in range(len(labels))]
        series.append(s)
    n = len(names)
    return {"id": pid, "form": "rank", "title": title, "unit": unit, "caption": "c", "judgment": "j",
            "labels": list(labels), "x": [float(v) for v in x], "n": n, "decimals": decimals,
            "notes": [RANK_NOTE.format(n=n)] + ([RANK_TIE_NOTE] if tie else []) + list(notes or []),
            "series": series}


def rank_example():
    """The contract's example."""
    return {"id": "s4_rk", "form": "rank", "title": "出荷台数（万台）", "unit": "万台", "caption": "c", "judgment": "j",
            "labels": ["2021", "2022", "2023", "2024"], "x": [2021.0, 2022.0, 2023.0, 2024.0], "n": 4, "decimals": 0,
            "notes": ["順位は、図に載せた 4 系列の中での値の大きい順です（プログラムが計算）"],
            "series": [dict(_ser("B社", [80, 95, 110, 130], role="emphasis"), ranks=[3, 2, 2, 1]),
                       dict(_ser("A社", [120, 118, 115, 112], ["公表", "公表", "公表", "推定"]), ranks=[1, 1, 1, 2]),
                       dict(_ser("C社", [90, 92, 94, 96]), ranks=[2, 3, 3, 3]),
                       dict(_ser("D社", [40, 45, 60, 70]), ranks=[4, 4, 4, 4])]}


def rank3():
    return rank("rk3", ["2022", "2023", "2024"], [2022, 2023, 2024],
                {"A社": [120, 110, 95], "B社": [100, 115, 130], "C社": [60, 70, 98]})


def quarters(n, start=2019):
    labels = [f"{start + k // 4}Q{k % 4 + 1}" for k in range(n)]
    return labels, [start + k // 4 + (k % 4) * 0.25 for k in range(n)]


def rank8x24(pid="rk8", emphasis=None, seed=7):
    """8 series over 24 quarters, the order changing all the time."""
    rnd = random.Random(seed)
    labels, x = quarters(24)
    rows = {}
    for i in range(8):
        v, vals = 100 + rnd.uniform(-20, 20), []
        for _ in range(24):
            v += rnd.uniform(-9, 9)
            vals.append(round(v, 1))
        rows[f"メーカー{'ABCDEFGH'[i]}"] = vals
    return rank(pid, labels, x, rows, emphasis=emphasis, decimals=1)


def rank_ties():
    """Shared ranks at both ends and in the middle (1, 1, 3 and 2, 2, 2)."""
    return rank("rktie", ["2020", "2021", "2022", "2023", "2024"], range(2020, 2025),
                {"A社": [100, 100, 90, 80, 120], "B社": [100, 90, 90, 95, 120], "C社": [80, 110, 90, 95, 60],
                 "D社": [80, 70, 120, 60, 60], "E社": [50, 60, 40, 60, 60]})


def rank_long():
    return rank("rklong", ["2021", "2022", "2023", "2024"], range(2021, 2025),
                {"株式会社グローバル・ホールディングス・ジャパン": [1234567.5, 1300000.25, 1250000, 1420000.75],
                 "International Business Corporation of America": [1500000, 1280000.5, 1310000, 1290000],
                 "東日本総合エンジニアリング": [900000, 1100000, 1320000.5, 1100000], "D社": [400000, 450000, 600000, 700000.25]},
                decimals=2, unit="百万円", title="売上高（百万円）")


def rank_uncertain():
    """Forecast periods at the end and values that are not 公表."""
    fc = [False, False, False, False, True, True]
    return rank("rkfc", ["2021", "2022", "2023", "2024", "2025", "2026"], range(2021, 2027),
                {"A社": [50, 55, 61, 70, 82, 95], "B社": [80, 78, 75, 73, 70, 68], "C社": [60, 66, 59, 71, 69, 80],
                 "D社": [30, 35, 62, 50, 55, 60]},
                basis={"B社": ["公表", "推定", "公表", "二次", "公表", "公表"], "D社": ["換算"] + ["公表"] * 5},
                forecast={k: fc for k in ("A社", "B社", "C社", "D社")}, emphasis="A社")


def rank_gallery():
    return [rank_example(), rank3(), rank8x24(), rank8x24("rk8e", emphasis="メーカーC"), rank_ties(), rank_long(),
            rank_uncertain()]


def old_panels():
    bar = {"id": "o_b", "form": "bar", "title": "売上 <b>", "unit": "億円", "caption": "c", "judgment": "j",
           "labels": ["A", "B", "C"],
           "series": [dict(_ser("s", [10, 12, 15]), role="emphasis")]}
    line = {"id": "o_l", "form": "line_xy", "title": "推移", "unit": "%", "caption": "c", "judgment": "j",
            "series": [{"name": "s", "role": "emphasis", "basis": ["公表", "二次", "公表"],
                        "values": [{"x": 2020, "y": 1.0}, {"x": 2021, "y": 2.0}, {"x": 2022, "y": 3.5}],
                        "sources": [{"forecast": False}] * 3}]}
    return [bar, line]


def scatter():
    return {"id": "s2_sc", "form": "scatter", "title": "売上高と営業利益率（2024年）", "unit": "%", "caption": "c",
            "judgment": "j", "labels": ["A社", "B社", "C社", "D社"], "x_title": "売上高 2024",
            "y_title": "営業利益率 2024", "x_unit": "億円", "y_unit": "%", "x_range": [0.0, 1296.0],
            "y_range": [0.0, 16.2], "emphasis": "A社", "notes": [],
            "series": [_ser("売上高 2024", [1200, 800, 450, 300], ["公表", "公表", "公表", "推定"]),
                       _ser("営業利益率 2024", [12.5, 8.0, 15.0, 5.5])]}


def line_period():
    labels, x = quarters(8, 2023)
    return {"id": "s1_lp", "form": "line_period", "title": "四半期売上高（億円）", "unit": "億円", "caption": "c",
            "judgment": "j", "labels": labels, "x": x, "notes": [],
            "series": [_ser("A社", [10, 12, 11, 14, 15, 17, 16, 19], role="emphasis"),
                       _ser("B社", [9, 9.5, 10, 10.5, 12, 11, 13, 13.5])]}


def _spec1(page):
    m = re.search(r"^const SPEC1 = (.*);$", page, re.M)
    return json.loads(m.group(1)) if m else None


# --------------------------------------------------------------------------
# the page (pure Python)
# --------------------------------------------------------------------------

class TestPage:

    def test_a_page_without_new_forms_is_unchanged(self):
        panels, kpis = old_panels(), [{"label": "l", "value": "v", "sub": "s"}]
        page = render_html(panels, kpis=kpis, title="t", subtitle="s")
        fills = {"TITLE": "t", "SUBTITLE": "s", "KPIS": RH.kpi_card(kpis[0]),
                 "PANELS": "".join(RH.panel_html(p) for p in panels),
                 "CHARTJS": RH.VENDOR_CHARTJS.read_text(encoding="utf-8"),
                 "SPEC": RH._spec_json(panels), "PRELUDE": PRELUDE.read_text(encoding="utf-8")}
        expected = re.sub(r"\{\{(\w+)\}\}", lambda m: fills[m.group(1)],
                          (HERE / "template.html").read_text(encoding="utf-8"))
        assert page == expected
        for word in ("SPEC1", "renderPanel1", "bubbleRadius", "rankLabels", "s4_css", "STAGE4_CSS"):
            assert word not in page

    def test_the_form_lists(self):
        assert RH._STAGE4_FORMS == ("bubble", "rank")
        assert RH._NEW_FORMS[:9] == RH._STAGE1_FORMS + RH._STAGE2_FORMS + RH._STAGE3_FORMS + RH._STAGE4_FORMS   # (stage 5 adds its own after them)
        assert RH._STAGE1_FORMS == ("donut", "slope", "ridge", "line_period")
        assert RH._STAGE2_FORMS == ("scatter", "heatmap") and RH._STAGE3_FORMS == ("flow",)

    def test_earlier_panels_keep_their_spec_and_markup(self):
        # a stage-4 key on a panel of another form is not passed on
        extra = dict(size_title="x", size_unit="u", size_range=[1.0, 2.0], n=4)
        assert RH._spec_json_stage1([dict(scatter(), **extra)]) == RH._spec_json_stage1([scatter()])
        assert RH._spec_json_stage1([dict(line_period(), **extra)]) == RH._spec_json_stage1([line_period()])
        with_ranks = line_period()
        with_ranks["series"][0]["ranks"] = [1] * 8
        assert RH._spec_json_stage1([with_ranks]) == RH._spec_json_stage1([line_period()])
        assert set(json.loads(RH._spec_json_stage1([scatter()]))[0]) == \
            {"id", "form", "title", "labels", "series", "unit", "notes", "y_range", "x_title", "y_title", "x_unit",
             "y_unit", "x_range", "emphasis"}
        old = old_panels()
        page = render_html(old + [scatter(), bubble_example(), line_period(), rank_example()], title="t")
        assert f"<script>const SPEC = {RH._spec_json(old)};\n" in page
        for p in old + [scatter(), line_period()]:
            assert RH.panel_html(p) in page
        assert page.index(PRELUDE.read_text(encoding="utf-8")) < page.index("const SPEC1 = ")
        assert page.rstrip().endswith(FORMS_JS.read_text(encoding="utf-8").rstrip() + "\n</script>\n</body>\n</html>")
        assert [p["id"] for p in _spec1(page)] == ["s2_sc", "s4_bb", "s1_lp", "s4_rk"]

    def test_spec1_carries_what_the_spec_decided(self):
        bb, rk = _spec1(render_html([bubble_example(), rank_example()], title="t"))
        assert bb["form"] == "bubble" and bb["labels"] == ["A社", "B社", "C社", "D社"]
        assert bb["x_range"] == [174.0, 1326.0] and bb["y_range"] == [4.17, 16.33] and bb["emphasis"] == "A社"
        assert (bb["x_title"], bb["x_unit"], bb["y_title"], bb["y_unit"]) == ("売上高 2024", "億円", "営業利益率 2024", "%")
        assert (bb["size_title"], bb["size_unit"], bb["size_range"]) == ("従業員数 2024", "人", [900.0, 12000.0])
        assert bb["notes"] == ["円の面積＝従業員数 2024（人）"]
        assert [s["values"] for s in bb["series"]] == [[1200, 800, 450, 300], [12.5, 8.0, 15.0, 5.5], [12000, 7000, 2500, 900]]
        assert bb["series"][0]["basis"][3] == "推定"
        for s in bb["series"]:
            assert set(s) == {"name", "role", "values", "basis", "forecast"}
        assert rk["form"] == "rank" and rk["labels"] == ["2021", "2022", "2023", "2024"]
        assert rk["x"] == [2021.0, 2022.0, 2023.0, 2024.0] and rk["n"] == 4 and rk["decimals"] == 0
        assert rk["unit"] == "万台" and rk["notes"] == [RANK_NOTE.format(n=4)]
        assert [s["name"] for s in rk["series"]] == ["B社", "A社", "C社", "D社"]
        assert [s["ranks"] for s in rk["series"]] == [[3, 2, 2, 1], [1, 1, 1, 2], [2, 3, 3, 3], [4, 4, 4, 4]]
        assert rk["series"][0]["role"] == "emphasis" and rk["series"][1]["basis"][3] == "推定"
        for s in rk["series"]:
            assert set(s) == {"name", "role", "values", "basis", "forecast", "ranks"}
        for q in (bb, rk):
            assert not {"caption", "judgment", "highlight", "y_max", "sources", "v_range"} & set(q)
        # a forecast flag per value, from the sources
        fc, = _spec1(render_html([rank_uncertain()], title="t"))
        assert all(s["forecast"] == [False] * 4 + [True] * 2 for s in fc["series"])

    def test_panel_markup(self):
        h = RH.panel_html(bubble_example())
        assert h.startswith('<section class="panel"><p class="lb">売上高と営業利益率（2024年）</p><div class="lg" id="lg_s4_bb"></div>')
        # the axis titles are page text with their units, as for a scatter
        assert re.search(r'<p id="yt_s4_bb" style="[^"]*">営業利益率 2024（%）</p><div style="position:relative;width:100%;height:360px">'
                         r'<canvas id="cv_s4_bb" role="img" aria-label="売上高と営業利益率（2024年）"></canvas></div>'
                         r'<p id="xt_s4_bb" style="[^"]*text-align:right">売上高 2024（億円）</p>', h)
        assert "height:360px" in RH.panel_html(dict(bubble_example(), height=120))       # never squeezed
        assert "height:500px" in RH.panel_html(dict(bubble_example(), height="500px"))
        assert h.endswith('<p class="cap">c</p><p class="jd">j</p></section>')
        r = RH.panel_html(rank_example())
        assert re.search(r'<div class="lg" id="lg_s4_rk"></div><div style="position:relative;width:100%;height:280px">'
                         r'<canvas id="cv_s4_rk" role="img" aria-label="出荷台数（万台）"></canvas></div>'
                         r'<div id="rt_s4_rk" style="position:relative"></div><p class="cap">c</p>', r)
        # a row per rank: the more series, the taller
        assert "height:352px" in RH.panel_html(rank8x24()) and "height:352px" in RH.panel_html(dict(rank8x24(), height=100))
        assert "height:600px" in RH.panel_html(dict(rank_example(), height=600))

    def test_no_markup_from_the_data_reaches_the_page(self):
        b, r = bubble_example(), rank_example()
        b.update(title=EVIL, caption=EVIL, judgment=EVIL, notes=[EVIL, "<!-- n -->"], x_unit=EVIL, y_unit=EVIL,
                 x_title=EVIL, y_title=EVIL, size_title=EVIL, size_unit=EVIL, emphasis=EVIL)
        b["labels"][0] = EVIL
        b["series"][2]["basis"][1] = EVIL
        r.update(title=EVIL, caption=EVIL, judgment=EVIL, notes=[EVIL, "<!-- n -->"], unit=EVIL)
        r["labels"][0] = EVIL
        r["series"][0]["name"] = EVIL
        r["series"][0]["basis"][1] = EVIL
        page = render_html([b, r], title=EVIL, subtitle=EVIL)
        line = next(ln for ln in page.splitlines() if ln.startswith("const SPEC1 = "))
        assert "<" not in line
        got = _spec1(page)
        assert got[0]["size_title"] == EVIL and got[0]["notes"] == [EVIL, "<!-- n -->"] and got[0]["labels"][0] == EVIL
        assert got[1]["series"][0]["name"] == EVIL and got[1]["unit"] == EVIL
        assert page.count("</script>") == 2 and "<img" not in page and "<b>" not in page
        assert 'onerror="' not in page

    def test_unknown_forms_are_still_refused(self):
        for form in ("bubbles", "bump", "ranking", "sankey"):
            with pytest.raises(ValueError, match="描画できません"):
                render_html([dict(rank_example(), form=form)], title="t")

    def test_offline_and_small(self):
        page = render_html(old_panels() + bubble_gallery() + rank_gallery(), title="t")
        assert len(page.encode("utf-8")) < 1_000_000
        assert not re.search(r"""(?:src|href)\s*=\s*["']https?://""", page)
        js = FORMS_JS.read_text(encoding="utf-8")
        assert "</script" not in js and "<!--" not in js and "fetch(" not in js and "import" not in js
        # the note words come from the panel, never from this script
        for words in ("円の面積", "図に載せた", "プログラムが計算", RANK_TIE_NOTE):
            assert words not in js

    def test_sections_group_the_new_panels_too(self):
        page = render_html(old_panels() + [bubble_example(), rank_example()], title="t",
                           sections=[{"title": "第1章", "panel_ids": ["o_b", "s4_rk"]},
                                     {"title": "第2章", "panel_ids": ["s4_bb"]}])
        assert page.index('id="cv_s4_rk"') < page.index("第2章") < page.index('id="cv_s4_bb"')
        assert 'id="cv_o_l"' not in page


# --------------------------------------------------------------------------
# prelude_forms.js under node (chart configs, legends, the hidden table; no browser)
# --------------------------------------------------------------------------

HARNESS = """
const captured = {}, elements = {}, errors = [], styles = [];
globalThis.matchMedia = () => ({ matches: false });
globalThis.document = {
  getElementById: (id) => id.endsWith('_css') ? (styles.find(s => s.id === id) || null)
    : (elements[id] = elements[id] || { id, innerHTML: '', style: {} }),
  createElement: () => ({ getContext: () => ({ fillRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
    stroke() {}, arc() {}, fill() {}, createPattern: () => 'pattern' }) }),
  head: { appendChild: (el) => styles.push(el) },
};
globalThis.Chart = function (el, cfg) { captured[el.id.slice(3)] = cfg; };
Chart.defaults = { font: {} };
console.error = (...a) => errors.push(a.map(String).join(' '));
const SPEC = [];
%s
const SPEC1 = %s;
%s
const out = { errors, styles: styles.map(s => [s.id, s.textContent]), panels: {} };
for (const p of SPEC1) {
  const lg = (elements['lg_' + p.id] || {}).innerHTML, cfg = captured[p.id]; if (!cfg) continue;
  const tt = cfg.options.plugins.tooltip.callbacks, sc = cfg.options.scales, d = cfg.data.datasets[0];
  const o = out.panels[p.id] = { type: cfg.type, plugins: cfg.plugins.map(q => q.id), legend: lg, names: cfg.data.$names,
    legendPlugin: cfg.options.plugins.legend.display, n: cfg.data.datasets.length, align: (elements['lg_' + p.id].style || {}).alignItems };
  if (p.form === 'bubble') {
    const at = (w) => d.data.map(q => d.pointRadius({ raw: q, chart: { width: w } }));
    Object.assign(o, { scales: Object.fromEntries(Object.entries(sc).map(([k, v]) => [k, { type: v.type, min: v.min, max: v.max,
        title: v.title.display, bounds: v.ticks.includeBounds, zero: v.grid.color({ tick: { value: 0 } }), other: v.grid.color({ tick: { value: 5 } }) }])),
      points: d.data.map((q, i) => ({ x: q.x, y: q.y, name: q.name, size: q.size, fill: d.pointBackgroundColor[i],
        hover: d.pointHoverBackgroundColor[i], edge: d.pointBorderColor[i], line: d.pointBorderWidth[i] })),
      r828: at(828), r318: at(318), r600: at(600), hover828: d.data.map(q => d.pointHoverRadius({ raw: q, chart: { width: 828 } })),
      showLine: d.showLine, style: d.pointStyle, clip: d.clip,
      key18: cfg.data.$key(18).head.join(''), head: cfg.data.$head, tail: cfg.data.$items,
      tips: d.data.map(q => ({ title: tt.title([{ raw: q }]), label: tt.label({ raw: q }) })) });
  } else {
    const axis = {}; sc.y.afterBuildTicks(axis);
    Object.assign(o, { y: { type: sc.y.type, reverse: sc.y.reverse, min: sc.y.min, max: sc.y.max, ticks: axis.ticks.map(t => t.value),
        text: axis.ticks.map(t => sc.y.ticks.callback(t.value)), skip: sc.y.ticks.autoSkip, position: sc.y.position },
      x: { type: sc.x.type, min: sc.x.min, max: sc.x.max },
      xticks: (() => { const a = {}; sc.x.afterBuildTicks(a); return a.ticks.map(t => sc.x.ticks.callback(t.value)); })(),
      sets: cfg.data.datasets.map(s => ({ label: s.label, data: s.data, color: s.borderColor, width: s.borderWidth, order: s.order,
        style: s.pointStyle, fills: s.pointBackgroundColor, edge: s.pointBorderColor, shown: s.shown, tension: s.tension, gaps: s.spanGaps,
        dash: s.data.slice(1).map((_, j) => !!s.segment.borderDash({ p0DataIndex: j, p1DataIndex: j + 1 })) })),
      tips: cfg.data.datasets.map(s => s.data.map((q, j) => tt.label({ dataset: s, dataIndex: j, raw: q }))),
      tipTitle: tt.title([{ dataIndex: 0 }]),
      table: (elements['rt_' + p.id] || {}).innerHTML });
  }
}
console.log(JSON.stringify(out));
"""


def _node(tmp_path, panels):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    script = tmp_path / "harness.js"
    script.write_text(HARNESS % (PRELUDE.read_text(encoding="utf-8"), RH._spec_json_stage1(panels),
                                 FORMS_JS.read_text(encoding="utf-8")), encoding="utf-8")
    res = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)


def _unesc(t):
    import html
    return html.unescape(t)


def _spans(legend):
    """The legend's items as text (the size key: its values, in order)."""
    return [_unesc(re.sub(r"<svg.*?</svg>", "○", x)) for x in
            (re.sub(r"<(?!/?svg|circle)[^>]+>", "", y) for y in re.split(r"</span>(?=<span)(?![^<]*</span></span>)", legend))]


def _key(html_text):
    """[(radius, text)] of the size key."""
    return [(float(r), _unesc(t)) for r, t in re.findall(r'<circle [^>]*r="([\d.]+)"/></svg><span>(.*?)</span>', html_text)]


def _tint(hex_color, alpha=ALPHA):
    return "rgba(%d,%d,%d,%s)" % (int(hex_color[1:3], 16), int(hex_color[3:5], 16), int(hex_color[5:7], 16), alpha)


class TestBubbleConfig:

    def test_the_contract_example(self, tmp_path):
        out = _node(tmp_path, [bubble_example()])
        assert out["errors"] == []
        d = out["panels"]["s4_bb"]
        assert d["type"] == "scatter" and d["plugins"] == ["bkey", "names"] and d["n"] == 1
        assert d["showLine"] is False and d["style"] == "circle" and d["legendPlugin"] is False
        # the ranges are the spec's, exactly; the axis titles are page text
        assert (d["scales"]["x"]["min"], d["scales"]["x"]["max"]) == (174.0, 1326.0)
        assert (d["scales"]["y"]["min"], d["scales"]["y"]["max"]) == (4.17, 16.33)
        assert d["scales"]["x"]["bounds"] is False and d["scales"]["x"]["title"] is False
        # the largest first (drawn below), the smallest last (on top)
        assert [q["name"] for q in d["points"]] == ["A社", "B社", "C社", "D社"]
        assert [(q["x"], q["y"], q["size"]) for q in d["points"]] == \
            [(1200, 12.5, 12000), (800, 8.0, 7000), (450, 15.0, 2500), (300, 5.5, 900)]
        # the AREA is the value: radius = R * sqrt(value / largest), R = 26 px wide, 18 px on a phone
        for key, big in (("r828", 26.0), ("r318", 18.0), ("r600", rmax(600))):
            assert d[key] == pytest.approx([big * math.sqrt(v / 12000) for v in (12000, 7000, 2500, 900)])
        assert 18 < rmax(600) < 26
        assert d["hover828"] == pytest.approx([r + 1 for r in d["r828"]])
        # translucent in the entity's colour with an outline in the same colour; the emphasised one blue
        pts = {q["name"]: q for q in d["points"]}
        assert pts["A社"]["fill"] == pts["A社"]["hover"] == _tint(BLUE) and pts["A社"]["edge"] == BLUE
        assert pts["B社"]["fill"] == _tint(GREY) and pts["B社"]["edge"] == GREY and pts["C社"]["fill"] == _tint(GREY)
        assert pts["A社"]["line"] > pts["B社"]["line"] and pts["B社"]["line"] <= 1.5
        # D: its x value is 推定 -> the outline alone
        assert pts["D社"]["fill"] == CLEAR and pts["D社"]["edge"] == GREY
        assert pts["B社"]["line"] < pts["D社"]["line"] <= pts["A社"]["line"]          # (the outline alone: a little thicker)
        tip = {q["title"]: q["label"] for q in d["tips"]}
        assert tip["A社"] == ["売上高 2024: 1,200 億円", "営業利益率 2024: 12.5%", "従業員数 2024: 12,000 人"]
        assert tip["D社"] == ["売上高 2024: 300 億円", "営業利益率 2024: 5.5%", "従業員数 2024: 900 人"]
        # the legend: what the area means, the size key (the largest and the smallest circle at their drawn
        # radius with their real values and the unit), then the encoding note; no legend of series
        assert _spans(d["legend"]) == ["円の面積＝従業員数 2024（人）", "○12,000 人○900 人", NOTE_HOLLOW]
        assert _key(d["legend"]) == [(26.0, "12,000 人"), (pytest.approx(26 * math.sqrt(900 / 12000), abs=0.006), "900 人")]
        assert _key(d["key18"]) == [(18.0, "12,000 人"), (pytest.approx(18 * math.sqrt(900 / 12000), abs=0.006), "900 人")]
        assert [re.sub(r"<[^>]+>", "", x) for x in d["names"]] == ["A社", "B社", "C社", "D社"]
        assert [k for k, _ in out["styles"]] == ["s4_css"]

    def test_without_emphasis_every_bubble_has_one_colour(self, tmp_path):
        a, b = bubble_example(), bubble_example()
        a.update(id="none", emphasis=None)
        b.update(id="stranger", emphasis="Z社")                          # not one of the labels
        a["series"][0]["basis"] = ["公表"] * 4
        out = _node(tmp_path, [a, b])
        for k in ("none", "stranger"):
            d = out["panels"][k]
            assert {q["edge"] for q in d["points"]} == {CAT[0]}
            assert len({q["line"] for q in d["points"] if q["fill"] != CLEAR}) == 1
        assert all(q["fill"] == _tint(CAT[0]) for q in out["panels"]["none"]["points"])
        assert _spans(out["panels"]["none"]["legend"]) == ["円の面積＝従業員数 2024（人）", "○12,000 人○900 人"]
        assert len(out["styles"]) == 1                                   # the CSS is added once

    def test_largest_first_and_the_floor_radius(self, tmp_path):
        d = _node(tmp_path, [bubble_span(), bubble_overlap()])["panels"]
        sp = d["bbspan"]
        sizes = [q["size"] for q in sp["points"]]
        assert sizes == sorted(sizes, reverse=True) and sizes[0] / sizes[-1] == 10000
        want = [26 * math.sqrt(v / 5000000) for v in sizes]
        assert sp["r828"] == pytest.approx([max(3, r) for r in want])
        assert sum(r < 3 for r in want) == 3 and sp["r828"][-3:] == pytest.approx([3] * 3)   # 6,000 / 1,200 / 500: visible
        # the same values are at the floor at every width: the floor is 3/26 of the largest radius
        assert sp["r318"] == pytest.approx([radius(18, v, 5000000) for v in sizes])
        assert sp["r318"][-3:] == pytest.approx([18 * 3 / 26] * 3) and sp["r318"][2] > 18 * 3 / 26
        assert [a / b for a, b in zip(sp["r318"], sp["r828"])] == pytest.approx([18 / 26] * 6)
        # the key shows the smallest at the radius it is drawn with (the floor), its real value, and says so
        assert _key(sp["legend"]) == [(26.0, "5,000,000 人"), (3.0, "500 人" + SMALLEST)]
        assert _key(sp["key18"]) == [(18.0, "5,000,000 人"), (2.08, "500 人" + SMALLEST)]
        assert _spans(sp["legend"])[:2] == ["円の面積＝従業員数 2024（人）", BUBBLE_FLOOR_NOTE]
        ov = d["bbover"]
        sizes = [q["size"] for q in ov["points"]]
        assert sizes == sorted(sizes, reverse=True)                      # (the emphasised one is not moved to the end)
        assert [q["name"] for q in ov["points"]].index("乙社") == 5 and ov["points"][5]["edge"] == BLUE

    def test_equal_sizes_keep_the_emphasised_bubble_on_top(self, tmp_path):
        p = bubble("eq", ["A社", "B社", "C社", "D社"], [1, 2, 3, 4], [1, 3, 2, 4], [50, 50, 80, 50], emphasis="A社")
        d = _node(tmp_path, [p])["panels"]["eq"]
        assert [q["name"] for q in d["points"]] == ["C社", "B社", "D社", "A社"]

    def test_hollow_when_any_of_the_three_values_is_uncertain(self, tmp_path):
        d = _node(tmp_path, [bubble_hollow(), bubble12()])["panels"]
        op = d["bbopen"]
        assert all(q["fill"] == CLEAR and q["hover"] == CLEAR and q["edge"] == CAT[0] for q in op["points"])
        assert _spans(op["legend"]) == ["円の面積＝従業員数 2024（人）", "○12,000 人○900 人", NOTE_HOLLOW, NOTE_FORECAST]
        assert all(q["fill"] != CLEAR for q in d["bb12"]["points"])
        assert _spans(d["bb12"]["legend"]) == ["円の面積＝従業員数 2024（人）", "○52,000 人○1,100 人"]
        # the size value alone: 換算 -> open; a forecast alone -> open, with the forecast note only
        p = bubble("sz", ["A社", "B社", "C社", "D社"], [1, 2, 3, 4], [1, 3, 2, 4], [10, 20, 30, 40],
                   basis=[None, None, ["公表", "換算", "公表", "公表"]])
        q = bubble("fc", ["A社", "B社", "C社", "D社"], [1, 2, 3, 4], [1, 3, 2, 4], [10, 20, 30, 40],
                   forecast=[None, None, [True, False, False, False]],
                   notes=[SCATTER_DROPPED, NOTE_FORECAST])           # a note is never printed twice
        d = _node(tmp_path, [p, q])["panels"]
        assert {x["name"]: x["fill"] == CLEAR for x in d["sz"]["points"]} == {"A社": False, "B社": True, "C社": False, "D社": False}
        assert {x["name"]: x["fill"] == CLEAR for x in d["fc"]["points"]} == {"A社": True, "B社": False, "C社": False, "D社": False}
        assert _spans(d["sz"]["legend"])[2:] == [NOTE_HOLLOW]
        assert _spans(d["fc"]["legend"]) == ["円の面積＝従業員数 2024（人）", SCATTER_DROPPED, NOTE_FORECAST, "○40 人○10 人"]

    def test_negative_ranges_units_and_exact_values(self, tmp_path):
        p = bubble_negative()
        d = _node(tmp_path, [p])["panels"]["bbneg"]
        assert (d["scales"]["x"]["min"], d["scales"]["x"]["max"]) == tuple(p["x_range"])
        assert (d["scales"]["y"]["min"], d["scales"]["y"]["max"]) == tuple(p["y_range"])
        assert p["x_range"][0] < -420 and p["y_range"][0] < -6.5
        assert d["scales"]["x"]["zero"] != d["scales"]["x"]["other"]     # the zero lines are told from the grid
        tip = {q["title"]: q["label"] for q in d["tips"]}
        assert tip["A社"] == ["売上高 2024: -420 百万円", "営業利益率 2024: -6.5%", "店舗数 2024: 4,000 店"]
        # the values as they are (own precision, thousands separators), units and titles may be missing
        q = bubble_example()
        q["series"][0]["values"] = [1234567.891, 0.05, -1234.5, 1e-7]
        q["series"][2]["values"] = [12000.5, 7000.25, 2500.125, 0.75]
        q.update(x_range=[-2000.0, 1300000.0], size_range=[0.75, 12000.5], size_unit="", x_title=None, emphasis=None)
        del q["size_title"]
        d = _node(tmp_path, [q])["panels"]["s4_bb"]
        tip = {x["title"]: x["label"] for x in d["tips"]}
        assert tip["A社"] == ["1,234,567.891 億円", "営業利益率 2024: 12.5%", "12,000.5"]
        assert tip["D社"] == ["0.0000001 億円", "営業利益率 2024: 5.5%", "0.75"]
        assert [t for _, t in _key(d["legend"])] == ["12,000.5", "0.75" + SMALLEST]

    def test_a_broken_contract_is_refused_per_panel(self, tmp_path):
        def broken(pid, **kw):
            p = bubble_example()
            p.update(id=pid, **kw)
            return p
        two, zero, neg, none_, text = (broken(f"b{k}") for k in range(5))
        two["series"] = two["series"][:2]
        zero["series"][2]["values"][3] = 0
        neg["series"][2]["values"][1] = -7000
        none_["series"][2]["values"][0] = None
        text["series"][1]["values"][0] = "12.5"
        bad = [two, zero, neg, none_, text, broken("b_sr", size_range=[900.0, 9000.0]),       # a value above the range
               broken("b_lo", size_range=[1000.0, 12000.0]), broken("b_s0", size_range=[0.0, 12000.0]),
               broken("b_s1", size_range=[12000.0]), broken("b_xr", x_range=[5.0, 5.0]), broken("b_len", labels=["A社", "B社"])]
        no_range = bubble_example()
        del no_range["size_range"]
        no_range["id"] = "b_nr"
        bad.append(no_range)
        out = _node(tmp_path, bad[:5] + [bubble_example()] + bad[5:] + [rank_example()])
        assert sorted(out["panels"]) == ["s4_bb", "s4_rk"]
        assert len(out["errors"]) == len(bad) and all("形式が不正です" in e for e in out["errors"])
        for q in bad:
            assert sum(f"panel {q['id']} " in e for e in out["errors"]) == 1

    def test_the_floor_is_the_specs_and_is_disclosed(self, tmp_path):
        # size_floor = the largest value x (3/26)²: a value is floored exactly when it is below it
        top = 10000.0
        floor = top * LEAST ** 2
        zs = [top, floor * 1.001, floor * 0.999, 1.0]
        p = bubble("fl", ["A社", "B社", "C社", "D社"], [1, 2, 3, 4], [1, 3, 2, 4], zs)
        assert p["size_floor"] == floor and p["notes"][1] == BUBBLE_FLOOR_NOTE
        assert json.loads(RH._spec_json_stage1([p]))[0]["size_floor"] == floor
        assert "size_floor" not in json.loads(RH._spec_json_stage1([dict(scatter(), size_floor=1.0)]))[0]
        hand = dict(p, id="hand")                                         # a hand-built panel without the key
        del hand["size_floor"]
        own = dict(p, id="own", size_floor=floor * 1.01)                  # the spec's floor decides, not the script's
        above = bubble("ab", ["A社", "B社", "C社", "D社"], [1, 2, 3, 4], [1, 3, 2, 4], [top, 5000, 900, floor * 1.5])
        d = _node(tmp_path, [p, hand, own, above])["panels"]
        for k in ("fl", "hand"):
            for key, big in (("r828", 26.0), ("r318", 18.0), ("r600", rmax(600))):
                assert d[k][key] == pytest.approx([big, big * math.sqrt(zs[1] / top), big * LEAST, big * LEAST])
                assert d[k][key][1] > d[k][key][2]
            assert _key(d[k]["legend"])[1] == (3.0, "1 人" + SMALLEST)
            assert _spans(d[k]["legend"])[:2] == ["円の面積＝従業員数 2024（人）", BUBBLE_FLOOR_NOTE]
        assert d["own"]["r828"] == pytest.approx([26.0, 3.0, 3.0, 3.0])
        # nothing below the floor: no word about it (the note is the spec's, the mark the script's)
        assert SMALLEST not in d["ab"]["legend"] and BUBBLE_FLOOR_NOTE not in d["ab"]["legend"]
        assert d["ab"]["r318"][-1] > 18 * LEAST
        js = FORMS_JS.read_text(encoding="utf-8")
        assert "約 1.3%" not in js and "比例していません" not in js
        bad = [dict(p, id=f"bad{k}", size_floor=v) for k, v in enumerate((0, -1.0, "14", top))]
        out = _node(tmp_path, bad + [p])
        assert sorted(out["panels"]) == ["fl"] and len(out["errors"]) == 4

    def test_small_values_are_never_printed_as_zero(self, tmp_path):
        p = bubble("tiny", ["A社", "B社", "C社", "D社"], [0.00012, 0.5, 1234.56789, -0.000034], [1e-7, 2.5, 3.25, 4.0],
                   [0.00001, 0.00002, 0.00003, 0.00004], size_title="時価総額 2024", size_unit="兆円")
        d = _node(tmp_path, [p])["panels"]["tiny"]
        assert _key(d["legend"]) == [(26.0, "0.00004 兆円"), (13.0, "0.00001 兆円")]
        tip = {q["title"]: q["label"] for q in d["tips"]}
        assert tip["A社"] == ["売上高 2024: 0.00012 億円", "営業利益率 2024: 0.0000001%", "時価総額 2024: 0.00001 兆円"]
        assert tip["C社"] == ["売上高 2024: 1,234.57 億円", "営業利益率 2024: 3.25%", "時価総額 2024: 0.00003 兆円"]
        assert tip["D社"] == ["売上高 2024: -0.000034 億円", "営業利益率 2024: 4%", "時価総額 2024: 0.00004 兆円"]
        # up to 6 significant digits, thousands separators, no exponent, no padding zeros
        q = bubble("sig", ["A社", "B社", "C社", "D社"], [1, 2, 3, 4], [1, 3, 2, 4], [1234567.891, 0.123456789, 1e-9, 98765.4321],
                   size_unit="")
        d = _node(tmp_path, [q])["panels"]["sig"]
        assert {x["title"]: x["label"][2] for x in d["tips"]} == \
            {"A社": "従業員数 2024: 1,234,567.891", "B社": "従業員数 2024: 0.123457", "C社": "従業員数 2024: 0.000000001",
             "D社": "従業員数 2024: 98,765.4321"}
        assert [t for _, t in _key(d["legend"])] == ["1,234,567.891", "0.000000001" + SMALLEST]

    def test_one_size_for_all_draws_one_key_circle(self, tmp_path):
        p = bubble("one", ["A社", "B社", "C社", "D社"], [1, 2, 3, 4], [1, 3, 2, 4], [50, 50, 50, 50])
        d = _node(tmp_path, [p])["panels"]["one"]
        assert d["r828"] == [26.0] * 4 and _key(d["legend"]) == [(26.0, "50 人")]


def _cells(table):
    """caption, column heads, {series name: [cell text]}, {series name: [data-rank]}."""
    cap = _unesc(re.search(r"<caption>(.*?)</caption>", table).group(1))
    head = [_unesc(x) for x in re.findall(r'<th scope="col">(.*?)</th>', table)]
    rows, ranks = {}, {}
    for name, tr in re.findall(r'<tr><th scope="row">(.*?)</th>(.*?)</tr>', table):
        rows[_unesc(name)] = [_unesc(x) for x in re.findall(r"<td[^>]*>(.*?)</td>", tr)]
        ranks[_unesc(name)] = [int(x) for x in re.findall(r'<td data-rank="(\d+)">', tr)]
    return cap, head, rows, ranks


class TestRankConfig:

    def test_the_contract_example(self, tmp_path):
        out = _node(tmp_path, [rank_example()])
        assert out["errors"] == []
        d = out["panels"]["s4_rk"]
        assert d["type"] == "line" and d["plugins"] == ["rank"] and d["n"] == 4 and d["legendPlugin"] is False
        # rank 1 at the top: a reversed axis with one tick per rank and nothing else
        assert d["y"] == {"type": "linear", "reverse": True, "min": 0.5, "max": 4.5, "ticks": [1, 2, 3, 4],
                          "text": ["1位", "2位", "3位", "4位"], "skip": False, "position": "left"}
        assert d["x"]["type"] == "linear" and d["x"]["min"] < 2021 < 2024 < d["x"]["max"]
        assert d["xticks"] == ["2021", "2022", "2023", "2024"]
        # one line per series through (period, rank), a point at every period
        by = {s["label"]: s for s in d["sets"]}
        assert list(by) == ["B社", "A社", "C社", "D社"]
        assert by["B社"]["data"] == [{"x": 2021.0, "y": 3}, {"x": 2022.0, "y": 2}, {"x": 2023.0, "y": 2}, {"x": 2024.0, "y": 1}]
        assert [q["y"] for q in by["A社"]["data"]] == [1, 1, 1, 2]
        assert all(s["style"] == "circle" and s["tension"] == 0 and s["gaps"] is False for s in d["sets"])
        # the emphasised series: blue, thicker, on top; the others grey
        assert by["B社"]["color"] == BLUE and by["B社"]["width"] > by["A社"]["width"] and by["B社"]["order"] < by["A社"]["order"]
        assert {by[k]["color"] for k in ("A社", "C社", "D社")} == {GREY}
        # A社 2024 is 推定: hollow; nothing dashed (no forecast)
        assert by["A社"]["fills"] == [GREY, GREY, GREY, "#fcfcfb"] and by["B社"]["fills"] == [BLUE] * 4
        assert not any(any(s["dash"]) for s in d["sets"])
        # the real values of the first and the last period stand beside the lines
        assert by["B社"]["shown"] == ["80", "130"] and by["D社"]["shown"] == ["40", "70"]
        # tooltip per point: entity, period: value unit（rank）
        assert d["tipTitle"] == ""
        assert d["tips"][0] == ["B社, 2021: 80 万台（3位）", "B社, 2022: 95 万台（2位）", "B社, 2023: 110 万台（2位）",
                                "B社, 2024: 130 万台（1位）"]
        assert d["tips"][1][3] == "A社, 2024: 112 万台（2位）"
        # the legend: the spec's note first, the unit, the encoding note; no legend of series
        assert _spans(d["legend"]) == [RANK_NOTE.format(n=4), "単位：万台", NOTE_HOLLOW]
        assert [re.sub(r"<[^>]+>", "", x) for x in d["names"]][1:] == ["B社 130", "A社 112", "C社 96", "D社 70"]
        # every value and rank as a table for a screen reader
        cap, head, rows, ranks = _cells(d["table"])
        assert cap == "出荷台数（万台）（万台）" and head == ["2021", "2022", "2023", "2024"]
        assert rows == {"B社": ["80（3位）", "95（2位）", "110（2位）", "130（1位）"],
                        "A社": ["120（1位）", "118（1位）", "115（1位）", "112（2位・推定）"],
                        "C社": ["90（2位）", "92（3位）", "94（3位）", "96（3位）"],
                        "D社": ["40（4位）", "45（4位）", "60（4位）", "70（4位）"]}
        assert ranks["B社"] == [3, 2, 2, 1] and d["table"].startswith('<div class="rkv"><table>')
        assert ".rkv{position:absolute" in out["styles"][0][1] and "clip-path:inset(50%)" in out["styles"][0][1]

    def test_colours_by_series_order_without_emphasis(self, tmp_path):
        d = _node(tmp_path, [rank3(), rank8x24()])["panels"]
        assert [s["color"] for s in d["rk3"]["sets"]] == CAT[:3]
        assert [s["color"] for s in d["rk8"]["sets"]] == CAT
        assert len({s["width"] for s in d["rk8"]["sets"]}) == 1
        assert d["rk8"]["y"]["ticks"] == list(range(1, 9)) and d["rk8"]["y"]["text"][-1] == "8位"
        assert d["rk8"]["y"]["max"] == 8.5
        # 24 periods: the tick labels are thinned (every third), the points are not
        assert d["rk8"]["xticks"] == [f"{2019 + k // 4}Q{k % 4 + 1}" for k in range(0, 24, 3)]
        assert all(len(s["data"]) == 24 for s in d["rk8"]["sets"])
        p = rank8x24()
        for s, got in zip(p["series"], d["rk8"]["sets"]):
            assert [q["y"] for q in got["data"]] == s["ranks"] and [q["x"] for q in got["data"]] == p["x"]
        assert _spans(d["rk8"]["legend"]) == [RANK_NOTE.format(n=8), "単位：万台"]

    def test_forecast_periods_and_values_that_are_not_published(self, tmp_path):
        p = rank_uncertain()
        d = _node(tmp_path, [p])["panels"]["rkfc"]
        by = {s["label"]: s for s in d["sets"]}
        # a segment into a forecast period is dashed; a forecast point, or one that is not 公表, is hollow
        assert all(s["dash"] == [False, False, False, True, True] for s in d["sets"])
        assert by["A社"]["fills"] == [BLUE] * 4 + ["#fcfcfb"] * 2
        assert by["B社"]["fills"] == [GREY, "#fcfcfb", GREY, "#fcfcfb", "#fcfcfb", "#fcfcfb"]
        assert by["D社"]["fills"][0] == "#fcfcfb" and by["D社"]["fills"][1] == GREY
        assert all(s["edge"] == s["color"] for s in d["sets"])
        assert _spans(d["legend"]) == [RANK_NOTE.format(n=4), "単位：万台", NOTE_HOLLOW, NOTE_FORECAST]
        _, _, rows, _ = _cells(d["table"])
        assert rows["B社"][1] == "78（1位・推定）" and rows["B社"][4] == "70（2位・予測）" and rows["D社"][0] == "30（4位・換算）"
        assert rows["A社"][5] == "95（1位・予測）"
        # the spec's own notes are printed once, in its order, before what the script adds
        q = dict(rank_uncertain(), id="own", notes=[RANK_NOTE.format(n=4), NOTE_FORECAST, "会計年度は各社の決算期"])
        assert _spans(_node(tmp_path, [q])["panels"]["own"]["legend"]) == \
            [RANK_NOTE.format(n=4), NOTE_FORECAST, "会計年度は各社の決算期", "単位：万台", NOTE_HOLLOW]

    def test_ties_share_a_rank(self, tmp_path):
        p = rank_ties()
        assert [s["ranks"][0] for s in p["series"]] == [1, 1, 3, 3, 5] and [s["ranks"][-1] for s in p["series"]] == [1, 1, 3, 3, 3]
        d = _node(tmp_path, [p])["panels"]["rktie"]
        assert _spans(d["legend"]) == [RANK_NOTE.format(n=5), RANK_TIE_NOTE, "単位：万台"]
        assert [s["data"][0]["y"] for s in d["sets"]] == [1, 1, 3, 3, 5]
        assert d["tips"][0][0] == "A社, 2020: 100 万台（1位）" and d["tips"][1][0] == "B社, 2020: 100 万台（1位）"
        assert d["y"]["ticks"] == [1, 2, 3, 4, 5]                          # every rank has its tick, used or not

    def test_values_are_rounded_half_away_from_zero(self, tmp_path):
        rows = {"A社": [0.125, 1.005, 1234567.891], "B社": [-0.125, 0.5, 2.675], "C社": [-0.004, -1.005, 1000.0]}
        for dec, want in ((2, {"A社": ["0.13", "1,234,567.89"], "B社": ["-0.13", "2.68"], "C社": ["0.00", "1,000.00"]}),
                          (1, {"A社": ["0.1", "1,234,567.9"], "B社": ["-0.1", "2.7"], "C社": ["0.0", "1,000.0"]}),
                          (0, {"A社": ["0", "1,234,568"], "B社": ["0", "3"], "C社": ["0", "1,000"]})):
            p = rank("rnd", ["2022", "2023", "2024"], [2022, 2023, 2024], rows, decimals=dec, unit="%")
            d = _node(tmp_path, [p])["panels"]["rnd"]
            assert {s["label"]: s["shown"] for s in d["sets"]} == want
            _, _, cells, _ = _cells(d["table"])
            assert cells["A社"][1].startswith({2: "1.01", 1: "1.0", 0: "1"}[dec] + "（")
            assert cells["C社"][1].startswith({2: "-1.01", 1: "-1.0", 0: "-1"}[dec] + "（")
        # the tooltip keeps the value's own precision (never fewer decimals than the labels), "%" without a space
        tips = {t.split(",")[0]: t for row in d["tips"] for t in row if ", 2024" in t}
        assert tips["A社"] == "A社, 2024: 1,234,567.891%（1位）" and tips["C社"] == "C社, 2024: 1,000%（2位）"
        p = rank("rnd", ["2022", "2023", "2024"], [2022, 2023, 2024], rows, decimals=2, unit="")
        tips = [t for row in _node(tmp_path, [p])["panels"]["rnd"]["tips"] for t in row]
        assert "C社, 2024: 1,000.00（2位）" in tips and "A社, 2022: 0.125（1位）" in tips and "C社, 2022: -0.004（2位）" in tips

    def test_up_to_four_decimals(self, tmp_path):
        # values of one period that have different ranks print differently
        rows = {"A社": [0.0125, 0.0131, 0.01234], "B社": [0.0124, 0.0139, 0.01236], "C社": [0.5, 0.25, 0.125]}
        for dec, want in ((3, ["0.012", "0.012"]), (4, ["0.0123", "0.0124"])):
            p = rank("d4", ["2022", "2023", "2024"], [2022, 2023, 2024], rows, decimals=dec, unit="兆円")
            out = _node(tmp_path, [p])
            assert out["errors"] == []
            d = out["panels"]["d4"]
            shown = {s["label"]: s["shown"] for s in d["sets"]}
            assert [shown["A社"][1], shown["B社"][1]] == want and shown["C社"][1] == ("0.125" if dec == 3 else "0.1250")
            assert "A社, 2024: 0.01234 兆円（3位）" in d["tips"][2] + d["tips"][1]
        _, _, cells, _ = _cells(d["table"])
        assert cells["A社"] == ["0.0125（2位）", "0.0131（3位）", "0.0123（3位）"]

    def test_the_notes_stay_first_when_the_names_are_listed(self, tmp_path):
        r, b = rank_uncertain(), bubble_span()
        out = _node(tmp_path, [r, b])["panels"]
        strip = lambda items: [_unesc(re.sub(r"<[^>]+>", "", x)) for x in items]
        assert strip(out["rkfc"]["names"])[1:] == ["A社 95", "C社 80", "B社 68", "D社 60"]
        # (the page puts the list of names between these two parts, never before the first)
        assert _spans(out["rkfc"]["legend"]) == [RANK_NOTE.format(n=4), "単位：万台", NOTE_HOLLOW, NOTE_FORECAST]
        assert strip(out["bbspan"]["head"])[:2] == ["円の面積＝従業員数 2024（人）", BUBBLE_FLOOR_NOTE]
        assert out["bbspan"]["tail"] == [] and len(out["bbspan"]["head"]) == 3

    def test_a_broken_contract_is_refused_per_panel(self, tmp_path):
        def broken(pid, fn=None, **kw):
            p = rank_example()
            p.update(id=pid, **kw)
            if fn:
                fn(p)
            return p
        bad = [broken("r_n", n=3), broken("r_d", decimals=5), broken("r_dm", decimals=-1), broken("r_x", x=[2021.0, 2022.0, 2023.0]),
               broken("r_nx", fn=lambda p: p.pop("x")),
               broken("r_none", fn=lambda p: p["series"][2]["values"].__setitem__(1, None)),      # a gap is never bridged
               broken("r_miss", fn=lambda p: p["series"][1].pop("ranks")),
               broken("r_short", fn=lambda p: p["series"][1].__setitem__("ranks", [1, 1, 1])),
               broken("r_zero", fn=lambda p: p["series"][3].__setitem__("ranks", [4, 4, 4, 0])),
               broken("r_big", fn=lambda p: p["series"][3].__setitem__("ranks", [4, 4, 4, 5])),
               broken("r_half", fn=lambda p: p["series"][3].__setitem__("ranks", [4, 4, 4, 3.5])),
               # ranks that contradict the values (B社 130 > A社 112 in 2024)
               broken("r_swap", fn=lambda p: (p["series"][0]["ranks"].__setitem__(3, 2), p["series"][1]["ranks"].__setitem__(3, 1)))]
        out = _node(tmp_path, bad[:6] + [rank_example()] + bad[6:] + [bubble_example()])
        assert sorted(out["panels"]) == ["s4_bb", "s4_rk"]
        assert len(out["errors"]) == len(bad) and all("形式が不正です" in e for e in out["errors"])
        for q in bad:
            assert sum(f"panel {q['id']} " in e for e in out["errors"]) == 1

    def test_markup_in_names_is_escaped(self, tmp_path):
        r, b = rank_example(), bubble_example()
        r.update(title=EVIL, unit=EVIL, notes=[EVIL])
        r["labels"][0] = EVIL
        r["series"][0]["name"] = EVIL
        r["series"][1]["basis"][0] = EVIL
        b.update(notes=[EVIL, EVIL + "2"], size_unit=EVIL, size_title=EVIL)
        b["labels"][0] = EVIL
        out = _node(tmp_path, [r, b])
        assert out["errors"] == []
        d, e = out["panels"]["s4_rk"], out["panels"]["s4_bb"]
        for text in (d["legend"], d["table"], "".join(d["names"]), e["legend"], "".join(e["names"]), e["key18"]):
            assert "<img" not in text and "<b>" not in text and "</script" not in text and 'onerror="' not in text
        assert _spans(d["legend"]) == [EVIL, "単位：" + EVIL, NOTE_HOLLOW]
        cap, head, rows, _ = _cells(d["table"])
        assert cap == EVIL + "（" + EVIL + "）" and head[0] == EVIL and list(rows)[0] == EVIL
        assert rows["A社"][0] == "120（1位・" + EVIL + "）"
        assert d["tips"][0][0] == EVIL + ", " + EVIL + ": 80 " + EVIL + "（3位）"     # (canvas text: drawn as it is)
        assert _spans(e["legend"])[:2] == [EVIL, EVIL + "2"]
        assert [t for _, t in _key(e["legend"])] == ["12,000 " + EVIL, "900 " + EVIL]


# --------------------------------------------------------------------------
# the page in a browser (offline)
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def browser():
    sync_api = pytest.importorskip("playwright.sync_api")
    exe = "/opt/pw-browsers/chromium"
    pw = sync_api.sync_playwright().start()
    try:
        b = pw.chromium.launch(**({"executable_path": exe} if os.path.exists(exe) else {}),
                               args=["--no-sandbox"])
    except Exception as e:                       # no browser installed here
        pw.stop()
        pytest.skip(f"chromium not available: {e}")
    yield b
    b.close()
    pw.stop()


def _open(browser, tmp_path, panels, width=900, scheme="light"):
    path = tmp_path / "page.html"
    path.write_text(render_html(panels, title="stage 4"), encoding="utf-8")
    page = browser.new_page(viewport={"width": width, "height": 900}, color_scheme=scheme)
    errors, requests = [], []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: requests.append(r.url))
    page.route("**/*", lambda r: r.continue_() if r.request.url.startswith("file:") else r.abort())
    page.goto(path.as_uri())
    page.wait_for_function("typeof SPEC1 !== 'undefined'")
    page.wait_for_timeout(1300)                  # the draw animation (1 s) has ended
    return page, errors, requests


FITS = "document.documentElement.scrollWidth <= window.innerWidth"

BUBBLE_JS = """id => { const c = Chart.getChart('cv_' + id), cv = c.canvas, k = cv.width / c.width;
  const g = cv.getContext('2d'), at = (x, y) => Array.from(g.getImageData(Math.round(x * k), Math.round(y * k), 1, 1).data);
  const ds = c.data.datasets[0], els = c.getDatasetMeta(0).data, a = c.chartArea, lg = document.getElementById('lg_' + id);
  const box = (el) => { const b = el.getBoundingClientRect(); return { l: b.left, r: b.right, t: b.top, b: b.bottom, w: b.width, h: b.height }; };
  return { type: c.config.type, w: c.width, h: c.height, area: [a.left, a.top, a.right, a.bottom],
    x: [c.scales.x.min, c.scales.x.max], y: [c.scales.y.min, c.scales.y.max],
    xt: (document.getElementById('xt_' + id) || {}).innerText, yt: (document.getElementById('yt_' + id) || {}).innerText,
    points: els.map((e, i) => ({ name: ds.data[i].name, size: ds.data[i].size, x: e.x, y: e.y, r: e.options.radius,
      fill: e.options.backgroundColor, edge: e.options.borderColor, line: e.options.borderWidth,
      vx: c.scales.x.getValueForPixel(e.x), vy: c.scales.y.getValueForPixel(e.y), inside: at(e.x + 4, e.y + 3),
      // (the clearest pixel near the centre: a grid line may cross the centre itself)
      clear: Math.min(...[[0, 0], [2, 1], [-2, -1], [1, -2]].map(([dx, dy]) => at(e.x + dx, e.y + dy)[3])) })),
    surface: at(a.left + 3, a.top + 3), placed: c.$placed, legend: lg.innerText, section: box(cv.closest('section')), lg: box(lg),
    key: Array.from(lg.querySelectorAll('.bbk circle')).map(e => Object.assign(box(e), { r: +e.getAttribute('r'),
      text: e.closest('svg').nextElementSibling.innerText, fill: getComputedStyle(e).fill, stroke: getComputedStyle(e).stroke })),
    order: Array.from(lg.children).map(e => e.classList.contains('bbk') ? 'key' : e.querySelector('.sw') ? 'name' : 'note'),
    keys: lg.querySelectorAll('.bbk').length, styles: document.querySelectorAll('#s4_css').length }; }"""


def _overlap(a, b):
    return max(0, min(a["r"], b["r"]) - max(a["l"], b["l"])) * max(0, min(a["b"], b["b"]) - max(a["t"], b["t"]))


def _gap(b, pt):
    """How far a box is from a point."""
    return (max(b["l"] - pt["x"], 0, pt["x"] - b["r"]) ** 2 + max(b["t"] - pt["y"], 0, pt["y"] - b["b"]) ** 2) ** 0.5


def _check_bubbles(p, f):
    """The measured drawing against the panel: positions, areas, order, the
    key, and the names (on no name, on no bubble, tied to their own bubble)."""
    assert f["type"] == "scatter" and f["styles"] == 1 and f["keys"] == 1
    assert f["x"] == p["x_range"] and f["y"] == p["y_range"]                   # exactly the spec's ranges
    xs, ys, zs = (s["values"] for s in p["series"])
    want = {str(n): (x, y, z) for n, x, y, z in zip(p["labels"], xs, ys, zs)}
    assert sorted(q["name"] for q in f["points"]) == sorted(want)
    big, top = rmax(f["w"]), max(zs)
    floor = p.get("size_floor", top * LEAST ** 2)                              # (a hand-built panel may leave it out)
    for q in f["points"]:
        x, y, z = want[q["name"]]
        assert q["vx"] == pytest.approx(x, abs=(p["x_range"][1] - p["x_range"][0]) / 200)
        assert q["vy"] == pytest.approx(y, abs=(p["y_range"][1] - p["y_range"][0]) / 200)
        # the area is the value: r² / value is the same for every bubble (above the 3 px floor)
        # ... above the spec's floor; below it, the smallest circle (3/26 of the largest radius at every width)
        assert q["r"] == pytest.approx(radius(big, z, top), abs=0.01), q
        if z >= floor:
            assert q["r"] ** 2 / z == pytest.approx(big ** 2 / top, rel=1e-3)
        else:
            assert q["r"] == pytest.approx(big * LEAST, abs=0.01)
        # the whole circle is inside the plot's box (the ranges are padded for it)
        assert f["area"][0] - 1 <= q["x"] - q["r"] and q["x"] + q["r"] <= f["w"] and q["y"] - q["r"] >= 0
        assert q["y"] + q["r"] <= f["area"][3] + 1
    sizes = [q["size"] for q in f["points"]]
    assert sizes == sorted(sizes, reverse=True)                                # the largest first: small ones on top
    assert max(q["r"] for q in f["points"]) == pytest.approx(big, abs=0.01)
    # the key: the largest and the smallest bubble at the radius they are drawn with, the real values
    lo, hi = min(zs), max(zs)
    assert [k["r"] for k in f["key"]] == pytest.approx([big, radius(big, lo, hi)][:len(f["key"])], abs=0.006)
    assert all(k["text"].endswith(SMALLEST) == (i == 1 and lo < floor) for i, k in enumerate(f["key"]))
    for k in f["key"]:
        assert k["w"] == pytest.approx(2 * k["r"], abs=0.1) and k["h"] == pytest.approx(2 * k["r"], abs=0.1)   # true size on the page
        assert f["lg"]["l"] - 0.5 <= k["l"] and k["r"] > 0 and k["l"] + k["w"] <= f["lg"]["r"] + 0.5
    # the names
    placed = f["placed"]
    assert sorted(q["name"] for q in placed) == sorted(want)
    drawn = [q for q in placed if not q["omitted"]]
    by = {pt["name"]: pt for pt in f["points"]}
    for i, a in enumerate(drawn):
        b = a["box"]
        assert f["area"][0] <= b["l"] and b["r"] <= f["w"] and 0 <= b["t"] and b["b"] <= f["area"][3], a
        assert all(_overlap(b, o["box"]) == 0 for o in drawn[i + 1:]), a
        for pt in f["points"]:                                                 # on no bubble: its own or another
            assert _gap(b, pt) >= pt["r"] + 0.5, (a, pt)
        own = by[a["name"]]
        if a["line"]:
            x0, y0, x1, y1 = a["line"]
            assert ((x0 - own["x"]) ** 2 + (y0 - own["y"]) ** 2) ** 0.5 == pytest.approx(own["r"] + 2, abs=0.6), a   # from its bubble's edge
            assert b["l"] - 3 <= x1 <= b["r"] + 3 and b["t"] - 3 <= y1 <= b["b"] + 3, a                               # to its own name
            for o in drawn:
                if o is not a:
                    for k in range(21):
                        px, py = x0 + (x1 - x0) * k / 20, y0 + (y1 - y0) * k / 20
                        assert not (o["box"]["l"] < px < o["box"]["r"] and o["box"]["t"] < py < o["box"]["b"]), (a, o)
        else:
            # next to its own bubble, and nearer to it than to any other
            mine = _gap(b, own) - own["r"]
            assert mine <= 16.5 and all(_gap(b, pt) - pt["r"] > mine for n, pt in by.items() if n != a["name"]), a
    for q in placed:
        assert q["omitted"] == (q["box"] is None)
    # the spec's notes come first, then the key; a name that is cut or left out on the plot is in the
    # list of full names after them
    listed, names = f["legend"].split("\n"), [str(x) for x in p["labels"]]
    assert listed[:len(p["notes"])] == p["notes"]
    assert f["order"][:len(p["notes"]) + 1] == ["note"] * len(p["notes"]) + ["key"]
    assert f["order"].count("name") == (len(names) if any(q["omitted"] or q["text"] != q["name"] for q in placed) else 0)
    rest = f["order"][len(p["notes"]) + 1:]
    assert rest == sorted(rest, key=lambda k: k != "name")                      # the names, then the encoding notes
    if "name" in rest:
        at = _find(listed, names)
        assert at >= len(p["notes"])
    return placed


def _find(lines, part):
    """Where a run of lines starts in a list of lines (-1: nowhere)."""
    return next((i for i in range(len(lines) - len(part) + 1) if lines[i:i + len(part)] == part), -1)


def _rgba(hex_color, alpha=ALPHA):
    """A canvas pixel inside a translucent disc of this colour."""
    return [int(hex_color[i:i + 2], 16) for i in (1, 3, 5)] + [alpha * 255]


class TestBubbleBrowser:

    @pytest.mark.parametrize("width,scheme", [(900, "light"), (390, "light"), (900, "dark"), (390, "dark")])
    def test_the_gallery_is_drawn_as_the_contract_says(self, browser, tmp_path, width, scheme):
        panels = bubble_gallery()
        page, errors, requests = _open(browser, tmp_path, panels, width, scheme)
        assert errors == []
        assert all(u.startswith("file:") for u in requests) and len(requests) == 1
        assert page.evaluate(FITS)
        got = {}
        for p in panels:
            f = got[p["id"]] = page.evaluate(BUBBLE_JS, p["id"])
            assert f["w"] == pytest.approx(width - 72, abs=1)
            placed = _check_bubbles(p, f)
            if p["id"] != "bblong":
                assert all(q["text"] == q["name"] and not q["omitted"] for q in placed)   # short names: all on the plot
            assert f["xt"] == p["x_title"] + "（" + p["x_unit"] + "）" and f["yt"] == "営業利益率 2024（%）"
        assert rmax(got["s4_bb"]["w"]) == (26 if width == 900 else 18)
        # the example: A社 emphasised (blue, translucent: the surface shows through), D社 open
        f = got["s4_bb"]
        # (the canvas is clear where nothing is drawn: the panel's surface shows through a bubble)
        pix = {q["name"]: q for q in f["points"]}
        assert f["surface"] == [0, 0, 0, 0]
        assert pix["A社"]["inside"] == pytest.approx(_rgba(BLUE), abs=3)
        assert pix["B社"]["inside"] == pytest.approx(_rgba(GREY), abs=3)
        assert pix["D社"]["clear"] == 0 and pix["A社"]["clear"] > 100
        assert pix["D社"]["fill"] == "rgba(0,0,0,0)" and pix["D社"]["edge"] == GREY
        assert pix["A社"]["edge"] == BLUE and pix["A社"]["fill"] == _tint(BLUE)
        assert got["bbnoem"]["points"][0]["inside"] == pytest.approx(_rgba(CAT[0]), abs=3)
        # every bubble open: nothing is filled
        assert all(q["fill"] == "rgba(0,0,0,0)" for q in got["bbopen"]["points"])
        assert got["bbopen"]["legend"].split("\n")[-2:] == [NOTE_HOLLOW, NOTE_FORECAST]
        # 1 : 10,000 — the small ones are drawn at the floor, and the key says so with the real value
        span = got["bbspan"]
        least = rmax(span["w"]) * LEAST
        assert least == pytest.approx(3 if width == 900 else 18 * 3 / 26)
        assert sorted(q["r"] for q in span["points"])[:4] == pytest.approx([least] * 3 + [rmax(span["w"]) * math.sqrt(90000 / 5000000)], abs=0.01)
        assert [k["text"] for k in span["key"]] == ["5,000,000 人", "500 人" + SMALLEST]
        assert span["key"][1]["r"] == pytest.approx(least, abs=0.006)
        assert span["legend"].split("\n")[:2] == ["円の面積＝従業員数 2024（人）", BUBBLE_FLOOR_NOTE]
        tiny = got["bbtiny"]
        assert [k["text"] for k in tiny["key"]] == ["0.00004 兆円", "0.00001 兆円"]
        assert [k["text"] for k in f["key"]] == ["12,000 人", "900 人"]
        # overlapping bubbles: every name is still outside every circle (checked above), some on leaders
        assert any(q["line"] for q in got["bbover"]["placed"])
        # the key reads in both modes: a grey ring on the panel's surface
        assert all(k["stroke"] == "rgb(136, 135, 128)" for k in f["key"])
        if width == 390:
            long = got["bblong"]["placed"]
            assert any(q["text"].endswith("…") and q["name"].startswith(q["text"][:-1]) for q in long)
        page.close()

    @pytest.mark.parametrize("width", [900, 390])
    def test_a_seeded_random_set(self, browser, tmp_path, width):
        rnd = random.Random(20240 + width)
        panels = []
        for k in range(14):
            n = rnd.choice([4, 5, 7, 9, 12, 12])
            xs = [round(rnd.uniform(-300, 1500), 1) for _ in range(n)]
            ys = [round(rnd.uniform(-8, 30), 2) for _ in range(n)]
            if k % 3 == 0:                                         # a crowd: half of them almost on one spot
                xs[: n // 2] = [round(600 + rnd.uniform(-25, 25), 1) for _ in range(n // 2)]
                ys[: n // 2] = [round(10 + rnd.uniform(-0.6, 0.6), 2) for _ in range(n // 2)]
            zs = [round(10 ** rnd.uniform(0, 4), 2) for _ in range(n)]
            panels.append(bubble(f"rb{k}", [f"企業{rnd.randrange(100, 999)}-{i}" for i in range(n)], xs, ys, zs,
                                 emphasis=None if k % 2 else f"x{k}"))
            if not k % 2:
                panels[-1]["emphasis"] = panels[-1]["labels"][rnd.randrange(n)]
        page, errors, _ = _open(browser, tmp_path, panels, width)
        assert errors == [] and page.evaluate(FITS)
        left_out = 0
        for p in panels:
            placed = _check_bubbles(p, page.evaluate(BUBBLE_JS, p["id"]))
            left_out += sum(q["omitted"] for q in placed)
        # (a name with no free place goes to the list of names: rare even in the crowds)
        assert left_out <= 2 * len(panels)
        page.close()

    def test_resizing_keeps_the_key_at_the_bubbles_size(self, browser, tmp_path):
        p = bubble_example()
        page, errors, _ = _open(browser, tmp_path, [p], 900)
        assert page.evaluate(BUBBLE_JS, "s4_bb")["key"][0]["r"] == 26
        for width in (390, 640, 900):
            page.set_viewport_size({"width": width, "height": 900})
            page.wait_for_timeout(700)
            f = page.evaluate(BUBBLE_JS, "s4_bb")
            assert f["w"] == pytest.approx(width - 72, abs=1) and page.evaluate(FITS)
            _check_bubbles(p, f)
        assert errors == []
        page.close()

    def test_tooltip(self, browser, tmp_path):
        page, errors, _ = _open(browser, tmp_path, [bubble_example()], 900, "dark")
        f = page.evaluate(BUBBLE_JS, "s4_bb")
        box = page.locator("#cv_s4_bb").bounding_box()
        a = next(q for q in f["points"] if q["name"] == "A社")
        page.mouse.move(box["x"] + a["x"] + 12, box["y"] + a["y"] - 10)      # inside the bubble, off its centre
        page.wait_for_timeout(500)
        tip = page.evaluate("""() => { const t = Chart.getChart('cv_s4_bb').tooltip;
          return { title: t.title, body: t.body.map(b => b.lines), opacity: t.opacity }; }""")
        assert tip["title"] == ["A社"] and tip["opacity"] > 0
        assert tip["body"] == [["売上高 2024: 1,200 億円", "営業利益率 2024: 12.5%", "従業員数 2024: 12,000 人"]]
        assert errors == []
        page.close()


RANK_JS = """id => { const c = Chart.getChart('cv_' + id), cv = c.canvas, k = cv.width / c.width, a = c.chartArea;
  const g = cv.getContext('2d'), at = (x, y) => Array.from(g.getImageData(Math.round(x * k), Math.round(y * k), 1, 1).data);
  const box = (el) => { const b = el.getBoundingClientRect(); return { l: b.left, r: b.right, t: b.top, b: b.bottom, w: b.width, h: b.height }; };
  const hid = document.querySelector('#rt_' + id + ' .rkv'), y = c.scales.y, o = cv.getBoundingClientRect();
  return { type: c.config.type, w: c.width, h: c.height, area: [a.left, a.top, a.right, a.bottom],
    y: { reverse: y.options.reverse, min: y.min, max: y.max, ticks: y.ticks.map(t => t.value), text: y.ticks.map(t => t.label),
      px: y.ticks.map(t => y.getPixelForValue(t.value)), right: y.right, shown: y.options.ticks.display !== false && y.options.display !== false },
    xticks: c.scales.x.ticks.map(t => ({ text: t.label, px: c.scales.x.getPixelForValue(t.value) })),
    sets: c.data.datasets.map((d, i) => ({ label: d.label, color: d.borderColor, order: d.order,
      width: c.getDatasetMeta(i).dataset.options.borderWidth,
      points: c.getDatasetMeta(i).data.map((e, j) => ({ x: e.x, y: e.y, r: e.options.radius, fill: e.options.backgroundColor,
        vx: c.scales.x.getValueForPixel(e.x), rank: d.data[j].y, centre: at(e.x, e.y) })) })),
    labels: c.$rank, legend: document.getElementById('lg_' + id).innerText, canvas: { l: o.left, t: o.top },
    section: box(cv.closest('section')),
    hidden: Object.assign(box(hid), { ths: Array.from(hid.querySelectorAll('th')).map(t => t.textContent),
      tds: Array.from(hid.querySelectorAll('td[data-rank]')).map(t => t.textContent), caption: hid.querySelector('caption').textContent }),
    styles: document.querySelectorAll('#s4_css').length }; }"""


def _fixed(v, d):
    """The script's rounding: half away from zero on the shortest decimal form, no minus zero."""
    from decimal import Decimal, ROUND_HALF_UP
    q = Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    return f"{q + 0:,.{d}f}" if q != 0 else f"{0:.{d}f}"


def _check_ranks(p, f, width):
    n, periods = p["n"], len(p["labels"])
    assert f["type"] == "line" and f["styles"] == 1 and f["w"] == pytest.approx(width - 72, abs=1)
    # rank 1 at the top, one tick per rank, evenly spaced: the y position is proportional to the rank
    y = f["y"]
    assert y["reverse"] is True and y["ticks"] == list(range(1, n + 1)) and y["text"] == [f"{k}位" for k in range(1, n + 1)]
    assert y["shown"] and (y["min"], y["max"]) == (0.5, n + 0.5)
    step = (f["area"][3] - f["area"][1]) / n
    assert y["px"] == pytest.approx([f["area"][1] + (k + 0.5) * step for k in range(n)], abs=0.01)
    assert step >= 28
    assert [s["label"] for s in f["sets"]] == [s["name"] for s in p["series"]]
    x0 = None
    for s, got in zip(p["series"], f["sets"]):
        assert len(got["points"]) == periods                                   # a point at every period
        for j, q in enumerate(got["points"]):
            assert q["rank"] == s["ranks"][j]
            assert q["y"] == pytest.approx(y["px"][0] + (s["ranks"][j] - 1) * step, abs=0.01), (s["name"], j)
            assert q["vx"] == pytest.approx(p["x"][j], abs=1e-6 + (p["x"][-1] - p["x"][0]) / 2000)
            assert f["area"][0] - 0.5 <= q["x"] <= f["area"][2] + 0.5
        xs = [q["x"] for q in got["points"]]
        assert xs == sorted(xs) and (x0 is None or xs == pytest.approx(x0))
        x0 = xs
    if periods > 2:
        gaps = [b - a for a, b in zip(x0, x0[1:])]
        want = [b - a for a, b in zip(p["x"], p["x"][1:])]
        assert [g / gaps[0] for g in gaps] == pytest.approx([w / want[0] for w in want], rel=1e-3, abs=1e-3)
    # the period labels: thinned, each under its own period, not on each other
    assert f["xticks"] and all(t["text"] in p["labels"] for t in f["xticks"])
    assert all(t["px"] == pytest.approx(x0[p["labels"].index(t["text"])], abs=0.01) for t in f["xticks"])
    # the labels: one per series and side, with the real value of that period, never cut
    labels = f["labels"]
    assert sorted((q["side"], q["i"]) for q in labels) == [(side, i) for side in (0, 1) for i in range(n)]
    for q in labels:
        s, b = p["series"][q["i"]], q["box"]
        value = _fixed(s["values"][-1 if q["side"] else 0], p["decimals"])
        assert q["name"] == s["name"] and q["text"].endswith(value), q
        head = q["text"][: len(q["text"]) - len(value)].rstrip()
        assert head == s["name"] or (head.endswith("…") and s["name"].startswith(head[:-1])) or (head == "" and q["side"] == 0 and width < 520), q
        if q["side"] == 1:
            assert q["text"] == s["name"] + "  " + value or "…" in q["text"]
            assert b["l"] >= x0[-1] + 5 and b["r"] <= f["w"] + 0.5, q            # right of the last period, inside the canvas
        else:
            assert b["r"] <= x0[0] - 5 and b["l"] >= y["right"] - 0.5, q         # between the rank numbers and the first period
        # at the height of its own point (a shared rank: set apart by at most the group's size)
        at = y["px"][0] + (s["ranks"][-1 if q["side"] else 0] - 1) * step
        assert q["at"] == pytest.approx(at, abs=0.01) and abs((b["t"] + b["b"]) / 2 - at) <= 7 * (n - 1) + 0.01, q
        assert b["t"] >= 0 and b["b"] <= f["h"]
    for side in (0, 1):
        col = [q for q in labels if q["side"] == side]
        for i, a in enumerate(col):
            assert all(_overlap(a["box"], o["box"]) == 0 for o in col[i + 1:]), a        # tied labels are set apart
        # the order of the labels down the page is the order of the ranks
        down = sorted(col, key=lambda q: q["box"]["t"])
        ranks = [p["series"][q["i"]]["ranks"][-1 if side else 0] for q in down]
        assert ranks == sorted(ranks)
        alone = [q for q in col if ranks.count(p["series"][q["i"]]["ranks"][-1 if side else 0]) == 1]
        if len(alone) == len(col):
            assert all((q["box"]["t"] + q["box"]["b"]) / 2 == pytest.approx(q["at"], abs=0.01) for q in col)
    # a cut name is listed in full above the notes
    # the spec's notes first (the first says what the ranks are), the unit, then the full names while one is cut
    listed, head = f["legend"].split("\n"), p["notes"] + ["単位：" + p["unit"]]
    assert listed[:len(head)] == head
    full = [s["name"] + " " + _fixed(s["values"][-1], p["decimals"]) for s in p["series"]]
    if any("…" in q["text"] and "…" not in q["name"] for q in labels):
        assert listed[len(head) + 1:len(head) + 1 + n] == full
    else:
        assert not set(full) & set(listed)
    # the hidden table: every value with its rank, one pixel on the page
    h = f["hidden"]
    assert h["w"] <= 1.5 and h["h"] <= 1.5 and h["caption"].startswith(p["title"])
    assert h["ths"] == p["labels"] + [s["name"] for s in p["series"]]
    cells = [(_fixed(v, p["decimals"]), r) for s in p["series"] for v, r in zip(s["values"], s["ranks"])]
    assert len(h["tds"]) == len(cells)
    assert all(t.startswith(f"{v}（{r}位") for t, (v, r) in zip(h["tds"], cells))
    return labels


class TestRankBrowser:

    @pytest.mark.parametrize("width,scheme", [(900, "light"), (390, "light"), (900, "dark"), (390, "dark")])
    def test_the_gallery_is_drawn_as_the_contract_says(self, browser, tmp_path, width, scheme):
        panels = rank_gallery()
        page, errors, requests = _open(browser, tmp_path, panels, width, scheme)
        assert errors == []
        assert all(u.startswith("file:") for u in requests) and len(requests) == 1
        assert page.evaluate(FITS)
        got = {}
        for p in panels:
            f = got[p["id"]] = page.evaluate(RANK_JS, p["id"])
            _check_ranks(p, f, width)
        hollow = [0xfc, 0xfc, 0xfb] if scheme == "light" else [0x1a, 0x1a, 0x19]
        # the example: B社 emphasised (blue, thicker), A社 2024 is 推定 -> a ring
        by = {s["label"]: s for s in got["s4_rk"]["sets"]}
        assert by["B社"]["color"] == BLUE and by["B社"]["width"] > by["A社"]["width"] and by["A社"]["color"] == GREY
        assert by["B社"]["points"][0]["centre"][:3] == [0x2a, 0x78, 0xd6]
        assert by["A社"]["points"][0]["centre"][:3] == [0x88, 0x87, 0x80]
        assert by["A社"]["points"][3]["centre"][:3] == hollow
        texts = {(q["side"], q["name"]): q["text"] for q in got["s4_rk"]["labels"]}
        assert texts[(0, "B社")] == "B社  80" and texts[(1, "B社")] == "B社  130" and texts[(1, "D社")] == "D社  70"
        assert got["s4_rk"]["legend"].split("\n") == [RANK_NOTE.format(n=4), "単位：万台", NOTE_HOLLOW]
        # 8 series over 24 periods: every point is there, the period labels are thinned
        big = got["rk8"]
        assert len(big["xticks"]) <= 8 and all(len(s["points"]) == 24 for s in big["sets"])
        assert [s["color"] for s in big["sets"]] == CAT
        assert {s["color"] for s in got["rk8e"]["sets"]} == {BLUE, GREY}
        assert [s["label"] for s in got["rk8e"]["sets"] if s["color"] == BLUE] == ["メーカーC"]
        # ties: the labels of one point stand one above the other, around its height
        tie = {(q["side"], q["name"]): q for q in got["rktie"]["labels"]}
        a, b = tie[(0, "A社")]["box"], tie[(0, "B社")]["box"]
        assert a["b"] <= b["t"] + 0.01 and tie[(0, "A社")]["at"] == tie[(0, "B社")]["at"]
        assert (a["t"] + b["b"]) / 2 == pytest.approx(tie[(0, "A社")]["at"], abs=0.6)
        three = sorted((tie[(1, n)]["box"]["t"], n) for n in ("C社", "D社", "E社"))
        assert [n for _, n in three] == ["C社", "D社", "E社"]
        # forecast periods: hollow points (the dashes are in the config test)
        fc = {s["label"]: s for s in got["rkfc"]["sets"]}
        assert fc["A社"]["points"][5]["centre"][:3] == hollow and fc["A社"]["points"][0]["centre"][:3] == [0x2a, 0x78, 0xd6]
        assert got["rkfc"]["legend"].split("\n")[-2:] == [NOTE_HOLLOW, NOTE_FORECAST]
        # long names: cut on the drawing (the value never), listed in full
        long = got["rklong"]["labels"]
        assert any("…" in q["text"] for q in long) and all(q["text"].endswith(("0", "5")) for q in long)
        assert {(q["side"], q["name"]): q["text"] for q in long}[(1, "D社")] == "D社  700,000.25"
        if width == 390:
            assert all(q["text"] == _fixed(v, 2) for q, v in ((q, rank_long()["series"][q["i"]]["values"][0]) for q in long if q["side"] == 0))
        page.close()

    @pytest.mark.parametrize("width", [900, 390])
    def test_a_seeded_random_set(self, browser, tmp_path, width):
        rnd = random.Random(4100 + width)
        panels = []
        for k in range(14):
            n, periods = rnd.choice([3, 4, 5, 6, 8, 8]), rnd.choice([3, 4, 6, 12, 24])
            if periods > 6:
                labels, x = quarters(periods, 2015 + k)
            else:
                labels, x = [str(2018 + j) for j in range(periods)], [2018 + j for j in range(periods)]
            dec = k % 3
            if k % 2:                                                # few different values: many shared ranks
                rows = {f"系列{i}": [float(rnd.randrange(1, 5) * 10) for _ in range(periods)] for i in range(n)}
            else:
                rows = {f"系列{i}": [round(rnd.uniform(-50, 5000), dec) for _ in range(periods)] for i in range(n)}
            if k % 5 == 0:
                rows[LONG_WORD[: 20 + k]] = rows.pop("系列0")
            panels.append(rank(f"rr{k}", labels, x, rows, decimals=dec, emphasis=f"系列{rnd.randrange(1, n)}" if k % 4 == 0 else None))
        page, errors, _ = _open(browser, tmp_path, panels, width)
        assert errors == [] and page.evaluate(FITS)
        for p in panels:
            _check_ranks(p, page.evaluate(RANK_JS, p["id"]), width)
        page.close()

    def test_tooltip_and_resize(self, browser, tmp_path):
        p = rank_example()
        page, errors, _ = _open(browser, tmp_path, [p], 900)
        f = page.evaluate(RANK_JS, "s4_rk")
        q = f["sets"][0]["points"][1]                                     # B社, 2022
        page.mouse.move(f["canvas"]["l"] + q["x"], f["canvas"]["t"] + q["y"])
        page.wait_for_timeout(500)
        tip = page.evaluate("""() => { const t = Chart.getChart('cv_s4_rk').tooltip;
          return { title: t.title, body: t.body.map(b => b.lines), opacity: t.opacity }; }""")
        assert tip["opacity"] > 0 and tip["title"] == [] and tip["body"] == [["B社, 2022: 95 万台（2位）"]]
        for width in (390, 640, 900):
            page.set_viewport_size({"width": width, "height": 900})
            page.wait_for_timeout(700)
            assert page.evaluate(FITS)
            _check_ranks(p, page.evaluate(RANK_JS, "s4_rk"), width)
        assert errors == []
        page.close()


class TestBothBrowser:

    @pytest.mark.parametrize("width", [900, 390])
    def test_no_markup_from_the_data_is_executed(self, browser, tmp_path, width):
        b, r = bubble_example(), rank_example()
        b.update(title=EVIL, caption=EVIL, judgment=EVIL, notes=[EVIL, "<!-- n -->"], x_unit=EVIL, y_unit=EVIL,
                 x_title=EVIL, y_title=EVIL, size_title=EVIL, size_unit=EVIL)
        b["labels"][0] = EVIL
        b["series"][2]["basis"][1] = EVIL
        r.update(title=EVIL, caption=EVIL, judgment=EVIL, notes=[EVIL, "<!-- n -->"], unit=EVIL)
        r["labels"][0] = EVIL
        r["series"][0]["name"] = EVIL
        r["series"][1]["basis"][0] = EVIL
        page, errors, requests = _open(browser, tmp_path, [b, r], width)
        assert errors == [] and len(requests) == 1 and page.evaluate(FITS)
        assert page.evaluate("typeof window.__x") == "undefined"
        assert page.evaluate("document.querySelectorAll('img, b, section script').length") == 0
        fb, fr = page.evaluate(BUBBLE_JS, "s4_bb"), page.evaluate(RANK_JS, "s4_rk")
        assert EVIL in [q["name"] for q in fb["placed"]] and fb["legend"].split("\n")[0] in (EVIL, "A社", EVIL.strip())
        assert EVIL in fb["legend"] and "<!-- n -->" in fb["legend"] and fb["key"][0]["text"] == "12,000 " + EVIL
        assert fb["xt"] == EVIL + "（" + EVIL + "）"
        assert EVIL in fr["legend"] and "<!-- n -->" in fr["legend"] and "単位：" + EVIL in fr["legend"]
        assert fr["hidden"]["ths"][0] == EVIL and fr["hidden"]["ths"][4] == EVIL and fr["hidden"]["caption"].startswith(EVIL)
        assert fr["hidden"]["tds"][4] == "120（1位・" + EVIL + "）"
        assert fr["sets"][0]["label"] == EVIL
        page.close()

    def test_a_broken_panel_stops_nothing(self, browser, tmp_path):
        bad_b = dict(bubble_example(), id="bad_b", size_range=[900.0, 9000.0])
        bad_r = rank_example()
        bad_r["id"] = "bad_r"
        bad_r["series"][0]["ranks"][3], bad_r["series"][1]["ranks"][3] = 2, 1
        panels = old_panels() + [bad_b, bubble_example(), scatter(), bad_r, rank_example(), line_period()]
        page, errors, _ = _open(browser, tmp_path, panels, 900)
        assert len(errors) == 2 and sum("panel bad_b" in e for e in errors) == 1 and sum("panel bad_r" in e for e in errors) == 1
        drawn = page.evaluate("""() => ['o_b', 'o_l', 'bad_b', 's4_bb', 's2_sc', 'bad_r', 's4_rk', 's1_lp']
          .map(id => !!Chart.getChart('cv_' + id))""")
        assert drawn == [True, True, False, True, True, False, True, True]
        _check_bubbles(bubble_example(), page.evaluate(BUBBLE_JS, "s4_bb"))
        _check_ranks(rank_example(), page.evaluate(RANK_JS, "s4_rk"), 900)
        # the scatter beside them is the scatter it was: fixed radii, opaque points, two tooltip lines
        sc = page.evaluate("""() => { const c = Chart.getChart('cv_s2_sc'), els = c.getDatasetMeta(0).data;
          return { r: els.map(e => e.options.radius), fill: els.map(e => e.options.backgroundColor), plugins: c.config.plugins.map(p => p.id),
            placed: c.$placed.length, tip: c.options.plugins.tooltip.callbacks.label({ raw: c.data.datasets[0].data[0] }) }; }""")
        assert sc["r"] == [5, 5, 5, 6] and sc["plugins"] == ["names"] and sc["placed"] == 4 and len(sc["tip"]) == 2
        assert sc["fill"] == [GREY, GREY, "#fcfcfb", BLUE]
        page.close()


class TestALongWordNeverWidensThePage:

    @pytest.mark.parametrize("width,scheme", [(390, "light"), (390, "dark"), (900, "light")])
    def test_one_long_unbreakable_name(self, browser, tmp_path, width, scheme):
        b = bubble_example()
        b["labels"][1] = LONG_WORD
        b.update(id="lw_b", size_title=LONG_WORD, size_unit=LONG_WORD, x_title=LONG_WORD, y_unit=LONG_WORD,
                 notes=[BUBBLE_SIZE_NOTE.format(title=LONG_WORD, unit=LONG_WORD), LONG_WORD], emphasis=LONG_WORD)
        r = rank_example()
        r["series"][0]["name"] = LONG_WORD
        r.update(id="lw_r", unit=LONG_WORD, notes=[RANK_NOTE.format(n=4), LONG_WORD])
        r["labels"][3] = LONG_WORD[:30]
        r2 = rank_long()
        r2["series"][1]["name"] = LONG_WORD
        page, errors, _ = _open(browser, tmp_path, [b, r, r2, bubble_long()], width, scheme)
        assert errors == [] and page.evaluate(FITS)
        fb = page.evaluate(BUBBLE_JS, "lw_b")
        _check_bubbles(b, fb)
        cut = next(q for q in fb["placed"] if q["name"] == LONG_WORD)
        assert cut["omitted"] or cut["text"].endswith("…")
        assert _find(fb["legend"].split("\n"), b["labels"]) >= 2               # the full names, the long word whole
        fr = page.evaluate(RANK_JS, "lw_r")
        _check_ranks(r, fr, width)
        texts = {q["side"]: q["text"] for q in fr["labels"] if q["name"] == LONG_WORD}
        assert texts[1].endswith("…  130") and LONG_WORD + " 130" in fr["legend"].split("\n")
        _check_ranks(r2, page.evaluate(RANK_JS, "rklong"), width)
        # every legend box and every piece of text stays inside its panel
        inside = page.evaluate("""() => Array.from(document.querySelectorAll('section.panel')).every(s => {
          const o = s.getBoundingClientRect();
          return Array.from(s.querySelectorAll('.lg, .lg > span, p, canvas')).every(e => { const b = e.getBoundingClientRect();
            return b.left >= o.left - 0.5 && b.right <= o.right + 0.5; }); })""")
        assert inside
        page.close()
