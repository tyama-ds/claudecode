"""
Charts, stage 2 — the HTML side (enhanced only): scatter (two measures of
the same year, one labelled point per entity) and heatmap (entity x period,
drawn as a real table: every filled cell prints its number). The panels are
built by hand from the renderer contract.
- a page without a new-form panel is the page it always was (same bytes);
  a stage-1 panel's spec is what it was
- SPEC1 carries what the spec decided (ranges, titles, units, emphasis,
  v_range, diverging, decimals, notes); no "<" from the data reaches the script
- under node (when installed): the scatter config (exact ranges, no line,
  hollow points, tooltip, notes) and the heatmap table (headers, numbers,
  colours, gaps, parentheses, forecast cells, scale legend, escaping)
- in a browser (when Playwright + Chromium are installed): drawn offline
  without a console error at 900 px and 390 px, names inside the canvas and
  not on each other, the table readable in light and dark mode and scrolling
  inside its panel (never the page), no markup from the data is executed
No paid API, no network.
"""

import importlib
import json
import os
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

NOTE_HOLLOW, NOTE_FORECAST = "白抜き＝換算・導出・推定・二次", "破線・白抜き＝予測値"
SCATTER_DROPPED = "片方の値しかない 3 件は描いていません"
HEATMAP_BASIS_NOTE, HEATMAP_FORECAST_NOTE = "（ ）＝換算・導出・推定・二次", "破線の枠＝予測値"
BLUE, GREY, CAT0, HOLLOW = "#2a78d6", "#888780", "#2a78d6", "#fcfcfb"
SEQ_LOW, SEQ_HIGH = "rgb(220,235,250)", "rgb(11,61,122)"
EVIL = '</script><img src=x onerror="window.__x=1">\'"&<b>'


def _ser(name, values, basis=None, forecast=None, role="context"):
    n = len(values)
    basis = basis or ["公表"] * n
    return {"name": name, "role": role, "values": list(values),
            "basis": [None if v is None else b for v, b in zip(values, basis)],
            "sources": [None if v is None else {"evidence_id": "e1", "forecast": bool(forecast and forecast[j])}
                        for j, v in enumerate(values)]}


def scatter():
    """The contract's example."""
    return {"id": "s2_sc", "form": "scatter", "title": "売上高と営業利益率（2024年）", "unit": "%", "caption": "c",
            "judgment": "j", "labels": ["A社", "B社", "C社", "D社"], "x_title": "売上高 2024",
            "y_title": "営業利益率 2024", "x_unit": "億円", "y_unit": "%", "x_range": [0.0, 1296.0],
            "y_range": [0.0, 16.2], "emphasis": "A社", "notes": [],
            "series": [_ser("売上高 2024", [1200, 800, 450, 300], ["公表", "公表", "公表", "推定"]),
                       _ser("営業利益率 2024", [12.5, 8.0, 15.0, 5.5])]}


def scatter15():
    """15 points spread over the plot, negative values on both axes."""
    xs = [-400 + 380 * (i % 5) + 37 * (i // 5) for i in range(15)]
    ys = [-6 + 9 * (i // 5) + 1.7 * (i % 5) for i in range(15)]
    p = scatter()
    p.update(id="s2_15", labels=[f"企業{c}" for c in "ABCDEFGHIJKLMNO"], emphasis="企業C",
             x_range=[-560.0, 1354.0], y_range=[-8.0, 21.0], notes=[SCATTER_DROPPED],
             series=[_ser("売上高 2024", xs), _ser("営業利益率 2024", ys)])
    return p


def heatmap():
    """4 x 5 with gaps, a 推定 cell, forecast cells, one emphasised row."""
    return {"id": "s2_hm", "form": "heatmap", "title": "売上高（億円）", "unit": "億円", "caption": "c",
            "judgment": "j", "labels": ["2021", "2022", "2023", "2024", "2025"], "v_range": [40.0, 140.0],
            "diverging": False, "decimals": 0, "notes": [HEATMAP_BASIS_NOTE, HEATMAP_FORECAST_NOTE],
            "series": [
                _ser("A社", [100, 110, None, 130, 140], ["公表", "公表", None, "推定", "公表"],
                     [False, False, False, False, True], role="emphasis"),
                _ser("B社", [80, 75, 70, 60, None]),
                _ser("C社", [None, 40, 45, 50, 58], [None, "二次", "二次", "公表", "公表"]),
                _ser("D社", [90, 95, 99, 101, 104], forecast=[False, False, False, False, True])]}


def heatmap_big():
    """12 rows x 24 quarters."""
    rows = [_ser(f"事業会社{i + 1}",
                 [None if (i * 7 + j) % 17 == 0 else 20 + i * 6 + j * (1 + i % 3) for j in range(24)],
                 forecast=[j >= 22 for j in range(24)], role="emphasis" if i == 2 else "context")
            for i in range(12)]
    vals = [v for r in rows for v in r["values"] if v is not None]
    return {"id": "s2_big", "form": "heatmap", "title": "売上高（億円）", "unit": "億円", "caption": "c",
            "judgment": "j", "labels": [f"{2019 + q // 4}Q{q % 4 + 1}" for q in range(24)],
            "v_range": [float(min(vals)), float(max(vals))], "diverging": False, "decimals": 0,
            "notes": [HEATMAP_FORECAST_NOTE], "series": rows}


def heatmap_div():
    rows = [_ser("北米", [12.5, -3.25, 0, 30]), _ser("欧州", [-15, 4.5, 7.75, -1]),
            _ser("日本", [2, 2.5, -7.5, 15]), _ser("中国", [30, 22, -15, 8])]
    return {"id": "s2_div", "form": "heatmap", "title": "売上高成長率（%）", "unit": "%", "caption": "c",
            "judgment": "j", "labels": ["2021", "2022", "2023", "2024"], "v_range": [-15.0, 30.0],
            "diverging": True, "decimals": 2, "notes": [], "series": rows}


def heatmap_large():
    rows = [_ser(n, [round(1250000 * f * (1 + 0.1 * j)) for j in range(3)])
            for n, f in (("A社", 1), ("B社", 0.5), ("C社", 0.25), ("D社", 0.004))]
    return {"id": "s2_lg", "form": "heatmap", "title": "出荷台数（千台）", "unit": "千台", "caption": "c",
            "judgment": "j", "labels": ["2022", "2023", "2024"], "v_range": [5000.0, 1500000.0],
            "diverging": False, "decimals": 0, "notes": [], "series": rows}


def old_panels():
    bar = {"id": "o_b", "form": "bar", "title": "売上 <b>", "unit": "億円", "caption": "c", "judgment": "j",
           "labels": ["A", "B", "C"],
           "series": [_ser("s", [10, 12, 15], role="emphasis")]}
    line = {"id": "o_l", "form": "line_xy", "title": "推移", "unit": "%", "caption": "c", "judgment": "j",
            "series": [{"name": "s", "role": "emphasis", "basis": ["公表", "二次", "公表"],
                        "values": [{"x": 2020, "y": 1.0}, {"x": 2021, "y": 2.0}, {"x": 2022, "y": 3.5}],
                        "sources": [{"forecast": False}] * 3}]}
    return [bar, line]


def donut():
    return {"id": "s1_d", "form": "donut", "title": "国内シェア 2024（%）", "unit": "%", "caption": "c",
            "judgment": "j", "labels": ["A社", "B社", "C社", "その他"], "center": "合計 99.8%", "notes": [],
            "series": [_ser("国内シェア 2024", [45.2, 30.1, 14.6, 9.9], role="emphasis")]}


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
        for word in ("SPEC1", "renderPanel1", "heatColor", "pointNames", "hm_css"):
            assert word not in page

    def test_a_stage1_panel_keeps_its_spec(self):
        # a key of the new forms on an old-form panel is not passed on
        p = dict(donut(), emphasis="A社", v_range=[0, 1], x_title="x", decimals=1)
        assert RH._spec_json_stage1([p]) == RH._spec_json_stage1([donut()])
        assert set(json.loads(RH._spec_json_stage1([donut()]))[0]) == \
            {"id", "form", "title", "labels", "series", "unit", "center", "notes"}
        assert RH.panel_html(donut()).count("height:280px") == 1

    def test_old_panels_are_the_same_next_to_a_new_form(self):
        old = old_panels()
        page = render_html(old + [scatter(), heatmap()], title="t")
        assert f"<script>const SPEC = {RH._spec_json(old)};\n" in page
        for p in old:
            assert RH.panel_html(p) in page
        assert page.index(PRELUDE.read_text(encoding="utf-8")) < page.index("const SPEC1 = ")
        assert page.rstrip().endswith(FORMS_JS.read_text(encoding="utf-8").rstrip() + "\n</script>\n</body>\n</html>")
        assert [p["id"] for p in _spec1(page)] == ["s2_sc", "s2_hm"]
        assert [p["id"] for p in json.loads(RH._spec_json(old))] == ["o_b", "o_l"]

    def test_spec1_carries_what_the_spec_decided(self):
        sc, hm = _spec1(render_html([scatter(), heatmap()], title="t"))
        assert sc["form"] == "scatter" and sc["labels"] == ["A社", "B社", "C社", "D社"]
        assert (sc["x_title"], sc["y_title"], sc["x_unit"], sc["y_unit"]) == ("売上高 2024", "営業利益率 2024", "億円", "%")
        assert sc["x_range"] == [0.0, 1296.0] and sc["y_range"] == [0.0, 16.2] and sc["emphasis"] == "A社"
        assert [s["values"] for s in sc["series"]] == [[1200, 800, 450, 300], [12.5, 8.0, 15.0, 5.5]]
        assert sc["series"][0]["basis"][3] == "推定" and sc["series"][0]["forecast"] == [False] * 4
        assert hm["form"] == "heatmap" and hm["v_range"] == [40.0, 140.0]
        assert hm["diverging"] is False and hm["decimals"] == 0
        assert hm["notes"] == [HEATMAP_BASIS_NOTE, HEATMAP_FORECAST_NOTE]
        assert hm["series"][0]["values"] == [100, 110, None, 130, 140]
        assert hm["series"][0]["forecast"] == [False, False, False, False, True]
        assert hm["series"][1]["forecast"] == [False] * 5              # a gap is never a forecast
        for p in (sc, hm):
            assert not {"caption", "judgment", "highlight", "y_max", "sources"} & set(p)
            for s in p["series"]:
                assert set(s) == {"name", "role", "values", "basis", "forecast"}
        assert not {"v_range", "diverging", "decimals"} & set(sc)
        assert not {"x_range", "y_range", "x_title", "emphasis"} & set(hm)

    def test_panel_markup(self):
        def h(p):
            return int(re.search(r"height:(\d+)px", RH.panel_html(p)).group(1))
        sc = RH.panel_html(scatter())
        assert '<canvas id="cv_s2_sc" role="img"' in sc and h(scatter()) == 340
        # the axis titles are text outside the canvas, whole, with the unit:
        # y above the plot (left), x below it (right)
        assert re.search(r'<p id="yt_s2_sc" style="[^"]*">営業利益率 2024（%）</p><div style="position:relative', sc)
        assert re.search(r'</canvas></div><p id="xt_s2_sc" style="[^"]*text-align:right">売上高 2024（億円）</p><p class="cap">', sc)
        long_t = "調整後営業利益率（のれん償却前・一時費用控除後）2024年度通期実績"
        assert f">{long_t}（%）</p>" in RH.panel_html(dict(scatter(), y_title=long_t))
        bare = dict(scatter(), x_unit="", y_unit=None, x_title="売上高")
        del bare["y_title"]
        assert 'id="yt_' not in RH.panel_html(bare) and ">売上高</p>" in RH.panel_html(bare)
        # a written height never squeezes the labelled points; a larger one is kept
        assert h(dict(scatter(), height=120)) == 340 and h(dict(scatter(), height="420px")) == 420
        hm = RH.panel_html(heatmap())
        assert '<div class="hm" id="hm_s2_hm"></div>' in hm and '<div class="lg" id="lg_s2_hm"></div>' in hm
        assert "<canvas" not in hm and "height:" not in hm            # the table takes the room its rows need
        assert RH.panel_html(dict(heatmap(), height=200)) == hm
        assert '<p class="cap">c</p><p class="jd">j</p></section>' in hm

    def test_no_markup_from_the_data_reaches_the_page(self):
        sc, hm = scatter(), heatmap()
        for p in (sc, hm):
            p.update(title=EVIL, caption=EVIL, judgment=EVIL, notes=[EVIL, "<!-- n -->"], unit=EVIL)
            p["labels"][0] = EVIL
            p["series"][0]["name"] = EVIL
        sc.update(x_title=EVIL, y_title=EVIL, x_unit=EVIL, y_unit=EVIL, emphasis=EVIL)
        page = render_html([sc, hm], title=EVIL, subtitle=EVIL)
        line = next(ln for ln in page.splitlines() if ln.startswith("const SPEC1 = "))
        assert "<" not in line
        got = _spec1(page)
        assert got[0]["x_title"] == EVIL and got[1]["notes"] == [EVIL, "<!-- n -->"] and got[1]["labels"][0] == EVIL
        assert page.count("</script>") == 2 and "<img" not in page and "<b>" not in page
        assert 'onerror="' not in page

    def test_unknown_forms_are_still_refused(self):
        for form in ("matrix", "bubbles", "treemap"):                    # (bubble itself is a form since stage 4)
            with pytest.raises(ValueError, match="描画できません"):
                render_html([dict(scatter(), form=form)], title="t")

    def test_offline_and_small(self):
        page = render_html(old_panels() + [scatter(), scatter15(), heatmap(), heatmap_big()], title="t")
        assert len(page.encode("utf-8")) < 1_000_000
        assert not re.search(r"""(?:src|href)\s*=\s*["']https?://""", page)
        js = FORMS_JS.read_text(encoding="utf-8")
        assert "</script" not in js and "<!--" not in js and "fetch(" not in js and "import" not in js
        # the note words come from the panel (or the old prelude constants), never from this script
        for words in (HEATMAP_BASIS_NOTE, HEATMAP_FORECAST_NOTE, "描いていません"):
            assert words not in js

    def test_sections_group_new_forms_too(self):
        page = render_html(old_panels() + [scatter(), heatmap()], title="t",
                           sections=[{"title": "第1章", "panel_ids": ["o_b", "s2_hm"]},
                                     {"title": "第2章", "panel_ids": ["s2_sc"]}])
        assert page.index('id="hm_s2_hm"') < page.index("第2章") < page.index('id="cv_s2_sc"')
        assert 'id="cv_o_l"' not in page


# --------------------------------------------------------------------------
# prelude_forms.js under node (chart configs and the table's markup, no browser)
# --------------------------------------------------------------------------

HARNESS = """
const captured = {}, elements = {}, errors = [], styles = [];
globalThis.matchMedia = () => ({ matches: false });
globalThis.document = {
  getElementById: (id) => id === 'hm_css' ? (styles.length ? styles[0] : null)
    : (elements[id] = elements[id] || { id, innerHTML: '' }),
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
const out = { errors, styles: styles.map(s => s.textContent), panels: {} };
for (const p of SPEC1) {
  const lg = (elements['lg_' + p.id] || {}).innerHTML;
  if (p.form === 'heatmap') { out.panels[p.id] = { table: (elements['hm_' + p.id] || {}).innerHTML, legend: lg }; continue; }
  const cfg = captured[p.id]; if (!cfg) continue;
  const d = cfg.data.datasets[0], tt = cfg.options.plugins.tooltip.callbacks, sc = cfg.options.scales;
  out.panels[p.id] = { type: cfg.type, plugins: cfg.plugins.map(q => q.id), legend: lg, names: cfg.data.$names,
    legendPlugin: cfg.options.plugins.legend.display, n: cfg.data.datasets.length,
    scales: Object.fromEntries(Object.entries(sc).map(([k, v]) => [k, { type: v.type, min: v.min, max: v.max,
      title: v.title.display, bounds: v.ticks.includeBounds,
      zero: v.grid.color({ tick: { value: 0 } }), other: v.grid.color({ tick: { value: 5 } }) }])),
    points: d.data.map((q, i) => ({ x: q.x, y: q.y, name: q.name, fill: d.pointBackgroundColor[i],
      edge: d.pointBorderColor[i], r: d.pointRadius[i] })),
    showLine: d.showLine, style: d.pointStyle,
    tips: d.data.map(q => ({ title: tt.title([{ raw: q }]), label: tt.label({ raw: q }) })) };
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


def _cells(table):
    """[[(class, style, text), ...] per body row], the row names, the column heads."""
    head = re.findall(r'<th scope="col">(.*?)</th>', table)
    rows, names = [], []
    for tr in re.findall(r"<tr>(<th scope=\"row\".*?)</tr>", table):
        bold, name = re.match(r'<th scope="row"( class="hme")?>(.*?)</th>', tr).groups()
        names.append((bold or "", name))
        rows.append(re.findall(r'<td class="([^"]*)"(?: style="([^"]*)")?>(.*?)</td>', tr))
    return rows, names, head


def _spans(legend):
    return [re.sub(r"<[^>]+>", "", x) for x in re.split(r"</span>(?=<span)", legend)]


class TestScatterConfig:

    def test_the_contract_example(self, tmp_path):
        out = _node(tmp_path, [scatter()])
        assert out["errors"] == []
        d = out["panels"]["s2_sc"]
        assert d["type"] == "scatter" and d["plugins"] == ["names"] and d["n"] == 1
        assert d["showLine"] is False and d["style"] == "circle" and d["legendPlugin"] is False
        # the ranges are the spec's, exactly (and the library adds no tick at a ragged bound)
        assert (d["scales"]["x"]["min"], d["scales"]["x"]["max"]) == (0.0, 1296.0)
        assert (d["scales"]["y"]["min"], d["scales"]["y"]["max"]) == (0.0, 16.2)
        assert d["scales"]["x"]["type"] == d["scales"]["y"]["type"] == "linear"
        assert d["scales"]["x"]["bounds"] is False and d["scales"]["y"]["bounds"] is False
        # (the axis titles are page text, not canvas text that a long title would overflow)
        assert d["scales"]["x"]["title"] is False and d["scales"]["y"]["title"] is False
        # one point per entity at (x, y); the emphasised one is last (drawn on top), blue, larger
        pts = {q["name"]: q for q in d["points"]}
        assert [q["name"] for q in d["points"]] == ["B社", "C社", "D社", "A社"]
        assert [(pts[n]["x"], pts[n]["y"]) for n in ("A社", "B社", "C社", "D社")] == \
            [(1200, 12.5), (800, 8.0), (450, 15.0), (300, 5.5)]
        assert pts["A社"]["edge"] == pts["A社"]["fill"] == BLUE and pts["A社"]["r"] > pts["B社"]["r"]
        assert pts["B社"]["edge"] == pts["B社"]["fill"] == GREY and pts["C社"]["fill"] == GREY
        # D: its x value is 推定 -> hollow, in its own colour
        assert pts["D社"]["fill"] == HOLLOW and pts["D社"]["edge"] == GREY
        tip = {q["title"]: q["label"] for q in d["tips"]}
        assert tip["A社"] == ["売上高 2024: 1,200 億円", "営業利益率 2024: 12.5%"]
        assert tip["D社"] == ["売上高 2024: 300 億円", "営業利益率 2024: 5.5%"]
        assert _spans(d["legend"]) == [NOTE_HOLLOW]                      # no legend of series
        assert [re.sub(r"<[^>]+>", "", x) for x in d["names"]] == ["A社", "B社", "C社", "D社"]

    def test_without_emphasis_every_point_has_one_colour(self, tmp_path):
        a, b = scatter(), scatter()
        a.update(id="none", emphasis=None)
        b.update(id="stranger", emphasis="Z社")                          # not one of the labels
        a["series"][0]["basis"] = ["公表"] * 4
        out = _node(tmp_path, [a, b])
        for k in ("none", "stranger"):
            d = out["panels"][k]
            assert {q["edge"] for q in d["points"]} == {CAT0} and len({q["r"] for q in d["points"]}) == 1
            assert [q["name"] for q in d["points"]] == ["A社", "B社", "C社", "D社"]
        assert out["panels"]["none"]["legend"] == "" and all(q["fill"] == CAT0 for q in out["panels"]["none"]["points"])

    def test_hollow_when_either_value_is_not_published_or_a_forecast(self, tmp_path):
        p = scatter15()
        p["series"][0]["basis"][1] = "二次"                                # x only
        p["series"][1]["basis"][2] = "導出"                                # y only (the emphasised point)
        p["series"][1]["sources"][4]["forecast"] = True
        p["notes"] = [SCATTER_DROPPED, NOTE_HOLLOW]                       # a note is never printed twice
        d = _node(tmp_path, [p])["panels"]["s2_15"]
        pts = {q["name"]: q for q in d["points"]}
        assert [n for n, q in pts.items() if q["fill"] == HOLLOW] == ["企業B", "企業E", "企業C"]
        assert pts["企業C"]["edge"] == BLUE and pts["企業B"]["edge"] == GREY and len(pts) == 15
        assert _spans(d["legend"]) == [NOTE_HOLLOW, NOTE_FORECAST, SCATTER_DROPPED]
        # negative ranges: exact, and the zero lines are told from the grid
        assert (d["scales"]["x"]["min"], d["scales"]["x"]["max"]) == (-560.0, 1354.0)
        assert (d["scales"]["y"]["min"], d["scales"]["y"]["max"]) == (-8.0, 21.0)
        assert d["scales"]["x"]["zero"] != d["scales"]["x"]["other"]
        ok = _node(tmp_path, [scatter()])["panels"]["s2_sc"]["scales"]["y"]
        assert ok["zero"] == ok["other"]                                 # an axis from 0: 0 is its edge

    def test_units_and_titles_may_be_missing(self, tmp_path):
        p = scatter()
        p.update(x_unit="", y_unit=None, x_title="売上高", notes=["n1", "n2"])
        del p["y_title"]
        d = _node(tmp_path, [p])["panels"]["s2_sc"]
        assert d["tips"][-1]["label"] == ["売上高: 1,200", "12.5"]
        assert _spans(d["legend"]) == [NOTE_HOLLOW, "n1", "n2"]

    def test_the_tooltip_shows_each_value_as_it_is(self, tmp_path):
        p = scatter()
        p["series"][0]["values"] = [1234567.891, 0.05, -1234.5, 1e-7]
        p["series"][1]["values"] = [12.55, 0.123456, -0.00004, 100.0]
        p.update(x_range=[-2000.0, 1300000.0], y_range=[-1.0, 110.0], emphasis=None)
        tip = {q["title"]: q["label"] for q in _node(tmp_path, [p])["panels"]["s2_sc"]["tips"]}
        assert tip["A社"] == ["売上高 2024: 1,234,567.891 億円", "営業利益率 2024: 12.55%"]
        assert tip["B社"] == ["売上高 2024: 0.05 億円", "営業利益率 2024: 0.1235%"]      # at most 4 decimals
        assert tip["C社"] == ["売上高 2024: -1,234.5 億円", "営業利益率 2024: 0%"]        # never "-0"
        assert tip["D社"] == ["売上高 2024: 0 億円", "営業利益率 2024: 100%"]

    def test_a_broken_contract_is_refused_per_panel(self, tmp_path):
        one, none_, flat, short, text = scatter(), scatter(), scatter(), scatter(), scatter()
        one["series"] = one["series"][:1]
        none_["series"][1]["values"][2] = None
        flat["x_range"] = [5.0, 5.0]
        del short["y_range"]
        text["series"][0]["values"][0] = "1200"
        for k, p in enumerate((one, none_, flat, short, text)):
            p["id"] = f"bad{k}"
        out = _node(tmp_path, [one, none_, flat, short, text, scatter()])
        assert list(out["panels"]) == ["s2_sc"]
        assert len(out["errors"]) == 5 and all("形式が不正です" in e for e in out["errors"])


class TestHeatmapTable:

    def test_every_cell_prints_its_number(self, tmp_path):
        out = _node(tmp_path, [heatmap()])
        assert out["errors"] == [] and len(out["styles"]) == 1
        t = out["panels"]["s2_hm"]["table"]
        rows, names, head = _cells(t)
        assert t.startswith("<table ") and 'aria-label="売上高（億円）"' in t and t.count("<canvas") == 0
        assert head == ["2021", "2022", "2023", "2024", "2025"]
        # the emphasised row's name is bold; the others are not
        assert names == [(' class="hme"', "A社"), ("", "B社"), ("", "C社"), ("", "D社")]
        text = [[c[2] for c in r] for r in rows]
        assert text == [["100", "110", "–", "(130)", "140"],            # 推定 in parentheses, the gap a dash
                        ["80", "75", "70", "60", "–"],
                        ["–", "(40)", "(45)", "50", "58"],
                        ["90", "95", "99", "101", "104"]]
        cls = [[c[0] for c in r] for r in rows]
        assert cls[0] == ["hmv", "hmv", "hmg", "hmv", "hmv hmf"]         # forecast: its own class (dashed frame)
        assert cls[3] == ["hmv"] * 4 + ["hmv hmf"] and cls[1][4] == "hmg" and cls[2][0] == "hmg"
        # a gap has no colour at all
        assert all(c[1] == "" for r in rows for c in r if c[0] == "hmg")
        assert all(c[1].startswith("background:rgb(") for r in rows for c in r if c[0] != "hmg")

    def test_one_sequential_scale_over_v_range(self, tmp_path):
        t = _node(tmp_path, [heatmap()])["panels"]["s2_hm"]["table"]
        rows, _, _ = _cells(t)
        bg = {}
        for r, s in zip(rows, heatmap()["series"]):
            for c, v in zip(r, s["values"]):
                if v is not None:
                    got = tuple(int(x) for x in re.match(r"background:rgb\((\d+),(\d+),(\d+)\)", c[1]).groups())
                    assert bg.setdefault(v, (got, c[1].split("color:")[1]))[0] == got   # one value, one colour
        assert "background:" + SEQ_LOW in rows[2][1][1] and "background:" + SEQ_HIGH in rows[0][4][1]   # 40 and 140
        # light -> dark as the value grows (luminance falls), single hue (blue stays the strongest channel)
        order = [bg[v][0] for v in sorted(bg)]
        lum = [0.2126 * r + 0.7152 * g + 0.0722 * b for r, g, b in order]
        assert all(a > b for a, b in zip(lum, lum[1:]))
        assert all(b >= g >= r for r, g, b in order)
        # the number's tone is the one that contrasts: dark on the light end, white on the dark end
        assert bg[40][1] == "#000000" and bg[140][1] == "#ffffff"
        assert {tone for _, tone in bg.values()} == {"#000000", "#ffffff"}

    def test_scale_legend_and_notes(self, tmp_path):
        lg = _node(tmp_path, [heatmap()])["panels"]["s2_hm"]["legend"]
        assert _spans(lg) == ["40140（億円）", HEATMAP_BASIS_NOTE, HEATMAP_FORECAST_NOTE]
        assert re.search(r'^<span class="hml">40<span class="hmb" style="width:72px;background:linear-gradient\(90deg,'
                         r'rgb\(220,235,250\),.*rgb\(11,61,122\)\)"></span>140（億円）</span>', lg)
        p = heatmap()
        p.update(notes=[], unit="")
        assert _spans(_node(tmp_path, [p])["panels"]["s2_hm"]["legend"]) == ["40140"]

    def test_diverging_is_centred_on_zero(self, tmp_path):
        d = _node(tmp_path, [heatmap_div()])["panels"]["s2_div"]
        rows, _, _ = _cells(d["table"])
        text = [[c[2] for c in r] for r in rows]
        assert text[0] == ["12.50", "-3.25", "0.00", "30.00"] and text[1] == ["-15.00", "4.50", "7.75", "-1.00"]
        rgb = lambda c: tuple(int(x) for x in re.match(r"background:rgb\((\d+),(\d+),(\d+)\)", c[1]).groups())
        assert rgb(rows[0][2]) == (255, 255, 255)                        # 0 is white
        pos, neg = rgb(rows[0][3]), rgb(rows[1][0])                      # +30 and -15
        assert pos == (11, 61, 122)
        assert neg[0] > neg[1] and neg[0] > neg[2]                       # negatives: the red hue
        for r, s in zip(rows, heatmap_div()["series"]):
            for c, v in zip(r, s["values"]):
                red, _, blue = rgb(c)
                assert (blue > red) if v > 0 else (red > blue) if v < 0 else red == blue
        # equal distance from 0 = equal depth: -15 is as deep as +15, not as deep as +30
        lum = lambda c: 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
        assert lum(rgb(rows[2][3])) > lum(pos) and abs(lum(rgb(rows[2][3])) - lum(neg)) < 40
        assert _spans(d["legend"]) == ["-15.00030.00（%）"]
        assert d["legend"].count('class="hmb"') == 2

    def test_large_numbers_and_decimals(self, tmp_path):
        d = _node(tmp_path, [heatmap_large()])["panels"]["s2_lg"]
        rows, _, _ = _cells(d["table"])
        assert [c[2] for c in rows[0]] == ["1,250,000", "1,375,000", "1,500,000"]
        assert [c[2] for c in rows[3]] == ["5,000", "5,500", "6,000"]
        assert _spans(d["legend"]) == ["5,0001,500,000（千台）"]
        p = heatmap()
        p["decimals"] = 1
        p["series"][1]["values"][0] = 1234.56
        rows, _, _ = _cells(_node(tmp_path, [p])["panels"]["s2_hm"]["table"])
        assert rows[1][0][2] == "1,234.6" and rows[0][0][2] == "100.0" and rows[0][3][2] == "(130.0)"

    def test_rounding_is_half_away_from_zero_on_the_decimal_form(self, tmp_path):
        # the PNG's rule (Decimal(repr(v)), ROUND_HALF_UP on the magnitude); a zero has no minus sign
        p = heatmap_div()
        p["series"] = [_ser("a", [0.125, 2.675, 1.005, -0.004]), _ser("b", [-0.0, -0.125, 1234.565, -1234.565]),
                       _ser("c", [0.004, 0.005, -0.005, 0.995]), _ser("d", [-2.675, 1e-7, -1e-7, 999.995])]
        p["v_range"] = [-1234.565, 1234.565]
        d = _node(tmp_path, [p])["panels"]["s2_div"]
        rows, _, _ = _cells(d["table"])
        assert [[c[2] for c in r] for r in rows] == [["0.13", "2.68", "1.01", "0.00"],
                                                      ["0.00", "-0.13", "1,234.57", "-1,234.57"],
                                                      ["0.00", "0.01", "-0.01", "1.00"],
                                                      ["-2.68", "0.00", "0.00", "1,000.00"]]
        assert _spans(d["legend"]) == ["-1,234.5701,234.57（%）"]
        for dec, want, ends in ((0, ["0", "3", "1", "0"], "003（%）"), (1, ["0.1", "2.7", "1.0", "0.0"], "0.002.7（%）")):
            q = dict(p, decimals=dec, v_range=[-0.004, 2.675])
            got = _node(tmp_path, [q])["panels"]["s2_div"]
            assert [c[2] for c in _cells(got["table"])[0][0]] == want
            assert _spans(got["legend"]) == [ends]
        end = _node(tmp_path, [dict(p, v_range=[-0.004, 2.675])])["panels"]["s2_div"]["legend"]
        assert re.sub(r"<[^>]+>", "", end) == "0.0002.68（%）"                    # the legend's ends too

    def test_twelve_by_twentyfour_and_a_flat_panel(self, tmp_path):
        flat = heatmap()
        flat.update(id="flat", v_range=[7.0, 7.0])
        flat["series"] = [_ser(f"r{i}", [7, 7, 7, 7, 7]) for i in range(4)]
        out = _node(tmp_path, [heatmap_big(), flat])
        assert out["errors"] == [] and len(out["styles"]) == 1           # the style sheet is added once
        rows, names, head = _cells(out["panels"]["s2_big"]["table"])
        assert len(rows) == 12 and all(len(r) == 24 for r in rows) and len(head) == 24
        want = [["–" if v is None else f"{v:,}" for v in s["values"]] for s in heatmap_big()["series"]]
        assert [[c[2] for c in r] for r in rows] == want
        assert [n for bold, n in names if bold] == ["事業会社3"]
        assert all(c[0] in ("hmv hmf", "hmg") for r in rows for c in r[22:])
        assert 'class="hmt hmd"' in out["panels"]["s2_big"]["table"]     # the dense size
        rows, _, _ = _cells(out["panels"]["flat"]["table"])
        assert len({c[1] for r in rows for c in r}) == 1                 # no range: one colour, still a number
        assert [c[2] for c in rows[0]] == ["7"] * 5

    def test_text_from_the_data_is_escaped(self, tmp_path):
        p = heatmap()
        p.update(title=EVIL, unit=EVIL, notes=[EVIL])
        p["labels"][0] = EVIL
        p["series"][0]["name"] = EVIL
        s = scatter()
        s.update(notes=[EVIL])
        s["labels"][1] = EVIL
        out = _node(tmp_path, [p, s])
        assert out["errors"] == []
        safe = "&lt;/script&gt;&lt;img src=x onerror=&quot;window.__x=1&quot;&gt;&#39;&quot;&amp;&lt;b&gt;"
        d = out["panels"]["s2_hm"]
        assert d["table"].count(safe) == 3 and d["legend"].count(safe) == 2    # title, column, row / unit, note
        for markup in (d["table"], d["legend"], out["panels"]["s2_sc"]["legend"], "".join(out["panels"]["s2_sc"]["names"])):
            assert "<img" not in markup and "<b>" not in markup and "</script" not in markup
        assert safe in out["panels"]["s2_sc"]["legend"] and safe in "".join(out["panels"]["s2_sc"]["names"])

    def test_a_broken_contract_is_refused_per_panel(self, tmp_path):
        no_range, no_div, dec, text, short = heatmap(), heatmap(), heatmap(), heatmap(), heatmap()
        del no_range["v_range"]
        no_div["diverging"] = "no"
        dec["decimals"] = 3
        text["series"][0]["values"][0] = "100"
        short["series"][1]["values"] = [1, 2]
        for k, p in enumerate((no_range, no_div, dec, text, short)):
            p["id"] = f"bad{k}"
        out = _node(tmp_path, [no_range, no_div, dec, text, short, heatmap()])
        assert len(out["errors"]) == 5 and all("形式が不正です" in e for e in out["errors"])
        assert [k for k, v in out["panels"].items() if v.get("table")] == ["s2_hm"]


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
    path.write_text(render_html(panels, title="stage 2"), encoding="utf-8")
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


SCATTER_JS = """id => { const c = Chart.getChart('cv_' + id), cv = c.canvas, k = cv.width / c.width;
  const g = cv.getContext('2d'), at = (x, y) => Array.from(g.getImageData(Math.round(x * k), Math.round(y * k), 1, 1).data);
  const ds = c.data.datasets[0], els = c.getDatasetMeta(0).data, a = c.chartArea;
  // is anything drawn on the straight way between two neighbouring points (a line through the points)?
  const between = els.slice(1).map((e, i) => at((e.x + els[i].x) / 2, (e.y + els[i].y) / 2));
  return { type: c.config.type, w: c.width, h: c.height, area: [a.left, a.top, a.right, a.bottom],
    x: [c.scales.x.min, c.scales.x.max], y: [c.scales.y.min, c.scales.y.max],
    xt: (document.getElementById('xt_' + id) || {}).innerText, yt: (document.getElementById('yt_' + id) || {}).innerText,
    canvasTitles: [c.scales.x.options.title.display, c.scales.y.options.title.display],
    xticks: c.scales.x.ticks.map(t => t.value), yticks: c.scales.y.ticks.map(t => t.value),
    points: els.map((e, i) => ({ name: ds.data[i].name, x: e.x, y: e.y, vx: c.scales.x.getValueForPixel(e.x),
      vy: c.scales.y.getValueForPixel(e.y), centre: at(e.x, e.y), // (the darkest pixel across the point's left edge: its outline)
      ring: [-7, -6, -5, -4, -3].map(d => at(e.x + d, e.y)).filter(p => p[3] > 200).sort((p, q) => p[0] - q[0])[0] })),
    showLine: c.getDatasetMeta(0).controller.options.showLine, between,
    placed: c.$placed, legend: document.getElementById('lg_' + id).innerText }; }"""


def _clean(f, placed):
    """No name on another name or on another entity's point, every name inside
    the plot, and every name tied to its own point: right next to it and
    nearer to it than to any other point, or joined to it by a leader that
    starts at the point and ends at the name."""
    drawn = [q for q in placed if not q["omitted"]]
    by = {pt["name"]: pt for pt in f["points"]}

    def gap(b, pt):
        return (max(b["l"] - pt["x"], 0, pt["x"] - b["r"]) ** 2 + max(b["t"] - pt["y"], 0, pt["y"] - b["b"]) ** 2) ** 0.5
    for i, a in enumerate(drawn):
        b = a["box"]
        assert f["area"][0] <= b["l"] and b["r"] <= f["w"] and 0 <= b["t"] and b["b"] <= f["area"][3], a
        assert all(_overlap(b, o["box"]) == 0 for o in drawn[i + 1:]), a
        own, others = by[a["name"]], [pt for n, pt in by.items() if n != a["name"]]
        assert all(_overlap(b, {"l": pt["x"] - 5, "r": pt["x"] + 5, "t": pt["y"] - 5, "b": pt["y"] + 5}) == 0
                   for pt in others), a
        if a["line"]:
            x0, y0, x1, y1 = a["line"]
            assert ((x0 - own["x"]) ** 2 + (y0 - own["y"]) ** 2) ** 0.5 <= 8, a          # from its own point
            assert b["l"] - 3 <= x1 <= b["r"] + 3 and b["t"] - 3 <= y1 <= b["b"] + 3, a   # to its own name
            # the leader runs across no other name
            for o in drawn:
                if o is not a:
                    for k in range(21):
                        px, py = x0 + (x1 - x0) * k / 20, y0 + (y1 - y0) * k / 20
                        assert not (o["box"]["l"] < px < o["box"]["r"] and o["box"]["t"] < py < o["box"]["b"]), (a, o)
        else:
            assert gap(b, own) <= 16.5 and all(gap(b, pt) > gap(b, own) for pt in others), a
    for q in placed:
        assert q["omitted"] == (q["box"] is None)


def _overlap(a, b):
    return max(0, min(a["r"], b["r"]) - max(a["l"], b["l"])) * max(0, min(a["b"], b["b"]) - max(a["t"], b["t"]))


class TestScatterBrowser:

    @pytest.mark.parametrize("width", [900, 390])
    def test_points_names_and_axes(self, browser, tmp_path, width):
        panels = [scatter(), scatter15()]
        page, errors, requests = _open(browser, tmp_path, panels, width)
        assert errors == []
        assert all(u.startswith("file:") for u in requests) and len(requests) == 1
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        for p in panels:
            f = page.evaluate(SCATTER_JS, p["id"])
            assert f["type"] == "scatter" and f["showLine"] is False
            assert f["x"] == p["x_range"] and f["y"] == p["y_range"]               # exactly the spec's ranges
            assert all(p["x_range"][0] <= t <= p["x_range"][1] for t in f["xticks"])
            assert f["xt"] == "売上高 2024（億円）" and f["yt"] == "営業利益率 2024（%）"
            assert f["canvasTitles"] == [False, False]
            # one point per entity, at its two values
            want = {n: (x, y) for n, x, y in zip(p["labels"], p["series"][0]["values"], p["series"][1]["values"])}
            assert {q["name"] for q in f["points"]} == set(want) and len(f["points"]) == len(want)
            for q in f["points"]:
                assert q["vx"] == pytest.approx(want[q["name"]][0], abs=(p["x_range"][1] - p["x_range"][0]) / 200)
                assert q["vy"] == pytest.approx(want[q["name"]][1], abs=(p["y_range"][1] - p["y_range"][0]) / 200)
            # every point has its name, inside the canvas, right of the axis numbers, above the axis
            placed = f["placed"]
            assert sorted(q["name"] for q in placed) == sorted(p["labels"])
            assert all(q["text"] == q["name"] and not q["omitted"] for q in placed)   # short names: never cut, none left out
            for q in placed:
                b = q["box"]
                assert f["area"][0] <= b["l"] and b["r"] <= f["w"] and 0 <= b["t"] and b["b"] <= f["area"][3], q
            _clean(f, placed)
            assert not any(q["line"] for q in placed) or width == 390   # room for every name next to its point
            # a name stays next to its own point
            by = {pt["name"]: pt for pt in f["points"]}
            for q in placed:
                b, pt = q["box"], by[q["name"]]
                dx = max(b["l"] - pt["x"], 0, pt["x"] - b["r"])
                dy = max(b["t"] - pt["y"], 0, pt["y"] - b["b"])
                assert (dx * dx + dy * dy) ** 0.5 <= 40 or q["line"], q
        f = page.evaluate(SCATTER_JS, "s2_sc")
        pix = {q["name"]: q for q in f["points"]}
        assert pix["A社"]["centre"][:3] == [0x2a, 0x78, 0xd6]                      # emphasis blue, filled
        assert pix["B社"]["centre"][:3] == [0x88, 0x87, 0x80]
        hollow = pix["D社"]                                                        # 推定: a ring, not a disc
        assert hollow["centre"][:3] == [0xfc, 0xfc, 0xfb]
        assert abs(hollow["ring"][0] - 0x88) < 40 and hollow["ring"][2] < 0xd0
        # no line through the points: nothing grey or blue is drawn half-way between neighbours
        assert all(c[3] == 0 or c[:3] not in ([0x88, 0x87, 0x80], [0x2a, 0x78, 0xd6]) for c in f["between"])
        g = page.evaluate(SCATTER_JS, "s2_15")
        assert f["legend"].split("\n") == [NOTE_HOLLOW]
        assert g["legend"].split("\n") == [SCATTER_DROPPED]
        page.close()

    @pytest.mark.parametrize("width", [900, 390])
    def test_crowded_near_identical_and_long_names(self, browser, tmp_path, width):
        near = scatter()
        near.update(id="near", labels=[f"近接{i}" for i in range(8)], emphasis=None, x_range=[0.0, 1600.0],
                    y_range=[-4.0, 11.0],
                    series=[_ser("売上高 2024", [500, 502, 505, 501, 498, 1500, 1502, 300]),
                            _ser("営業利益率 2024", [10, 10.1, 9.9, 10.05, 10.2, 4, 4.05, -3])])
        long = scatter()
        long.update(id="long", emphasis="短", x_range=[-292.0, 1042.0], y_range=[-16.0, 34.0],
                    labels=["とても長い会社名ホールディングス株式会社", "Very Long Company Name International Inc.", "短",
                            "中くらいの名前の会社", "もうひとつ長い名前のグループ本社", "X"],
                    series=[_ser("売上高 2024", [-200, 950, 400, 420, 940, 100]),
                            _ser("営業利益率 2024", [-12.5, 30.2, 5, 5.5, 29, -2])])
        clump = scatter()
        clump.update(id="clump", labels=[f"セグメント事業{i:02d}" for i in range(15)], emphasis="セグメント事業07",
                     x_range=[95.0, 167.0], y_range=[4.9, 7.0],
                     series=[_ser("売上高 2024", [100 + (i % 5) * 12 + i for i in range(15)]),
                             _ser("営業利益率 2024", [5 + (i % 3) * 0.6 + i * 0.05 for i in range(15)])])
        page, errors, _ = _open(browser, tmp_path, [near, long, clump], width)
        assert errors == []
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        for p in (near, long, clump):
            f = page.evaluate(SCATTER_JS, p["id"])
            placed = f["placed"]
            assert sorted(q["name"] for q in placed) == sorted(p["labels"])
            assert not any(q["omitted"] for q in placed)                             # none is left out
            _clean(f, placed)
            if p is long:
                # a name too long for the plot is cut there and listed in full above it
                cut = [q for q in placed if q["text"] != q["name"]]
                assert all(q["text"].endswith("…") and q["name"].startswith(q["text"][:-1]) for q in cut)
                listed = f["legend"].split("\n")
                assert (listed == p["labels"]) if cut else (listed == [""])
                if width == 390:
                    assert cut
        page.close()

    @pytest.mark.parametrize("width,scheme", [(900, "light"), (390, "light"), (900, "dark"), (390, "dark")])
    def test_a_tight_cluster_and_long_axis_titles(self, browser, tmp_path, width, scheme):
        # 11 of 12 points within a few pixels of each other, in a corner of the plot
        tight = scatter()
        tight.update(id="tight", emphasis="SUBARU", x_range=[0.0, 0.551664], y_range=[0.0, 11.3292],
                     labels=["SUBARU", "いすゞ自動車", "Volkswagen AG", "本田技研工業", "NTT", "KDDI", "Tesla",
                             "株式会社ロングネーム・ホールディングス・ジャパン", "International Business Machines Corporation",
                             "三井", "三菱自動車工業", "日野自動車"],
                     series=[_ser("売上高 2024", [0.05, 0.4824, 0.5105, 0.5108, 0.5092, 0.5101, 0.4889, 0.4803, 0.4921,
                                                 0.4702, 0.4707, 0.5059], ["公表", "推定"] + ["公表"] * 3 + ["推定"] + ["公表"] * 6),
                             _ser("営業利益率 2024", [1.0, 10.48, 10.2, 10.44, 10.49, 10.41, 10.18, 10.49, 9.58, 10.08,
                                                   9.59, 9.6])])
        y_long = "調整後営業利益率（のれん償却前・一時費用控除後）2024年度通期実績"
        x_long = "連結売上高（セグメント間取引消去後・為替影響調整後）2024年度通期実績"
        titled = dict(scatter(), id="titled", y_title=y_long, x_title=x_long)
        page, errors, _ = _open(browser, tmp_path, [tight, titled], width, scheme)
        assert errors == []
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        f = page.evaluate(SCATTER_JS, "tight")
        placed = f["placed"]
        assert sorted(q["name"] for q in placed) == sorted(tight["labels"])
        _clean(f, placed)
        drawn = [q for q in placed if not q["omitted"]]
        assert len(drawn) >= 10 and any(q["line"] for q in drawn)                    # the crowd's names stand off, on leaders
        # a name that is cut or left out on the plot is in the list of full names
        listed = f["legend"].split("\n")
        if any(q["omitted"] or q["text"] != q["name"] for q in placed):
            assert listed[:12] == tight["labels"]
        else:
            assert listed == [NOTE_HOLLOW]
        # both axis titles are whole, with their unit, inside the panel, in readable type
        t = page.evaluate("""() => ['yt_titled', 'xt_titled'].map(id => { const e = document.getElementById(id),
          r = e.getBoundingClientRect(), s = e.closest('section').getBoundingClientRect(), cs = getComputedStyle(e);
          const cv = document.getElementById('cv_titled').getBoundingClientRect();
          return { text: e.innerText, inside: r.left >= s.left && r.right <= s.right + 0.5, clipped: e.scrollWidth > e.clientWidth + 1,
            font: parseFloat(cs.fontSize), above: r.bottom <= cv.top + 1, below: r.top >= cv.bottom - 1,
            hidden: cs.overflow !== 'visible' || cs.textOverflow === 'ellipsis' }; })""")
        assert [x["text"] for x in t] == [y_long + "（%）", x_long + "（億円）"]
        assert all(x["inside"] and not x["clipped"] and not x["hidden"] and x["font"] >= 12 for x in t)
        assert t[0]["above"] and t[1]["below"]
        page.close()

    def test_tooltip_and_dark_mode(self, browser, tmp_path):
        page, errors, _ = _open(browser, tmp_path, [scatter()], 900, "dark")
        assert errors == []
        f = page.evaluate(SCATTER_JS, "s2_sc")
        d = next(q for q in f["points"] if q["name"] == "D社")
        assert d["centre"][:3] == [0x1a, 0x1a, 0x19]                               # hollow = the dark surface
        box = page.locator("#cv_s2_sc").bounding_box()
        a = next(q for q in f["points"] if q["name"] == "A社")
        page.mouse.move(box["x"] + a["x"], box["y"] + a["y"])
        page.wait_for_timeout(500)
        tip = page.evaluate("""() => { const t = Chart.getChart('cv_s2_sc').tooltip;
          return { title: t.title, body: t.body.map(b => b.lines), opacity: t.opacity }; }""")
        assert tip["title"] == ["A社"] and tip["opacity"] > 0
        assert tip["body"] == [["売上高 2024: 1,200 億円", "営業利益率 2024: 12.5%"]]
        assert errors == []
        page.close()


HEAT_JS = """id => { const box = document.getElementById('hm_' + id), t = box.querySelector('table');
  const lum = (c) => { const [r, g, b] = c.match(/[\\d.]+/g).slice(0, 3).map(Number).map(v => { v /= 255;
    return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); }); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
  const ratio = (a, b) => { const [hi, lo] = [lum(a), lum(b)].sort((x, y) => y - x); return (hi + 0.05) / (lo + 0.05); };
  const panel = box.closest('section').getBoundingClientRect(), br = box.getBoundingClientRect();
  const surface = getComputedStyle(box.closest('section')).backgroundColor;
  return { tag: t.tagName, colHeads: Array.from(t.querySelectorAll('thead th')).map(e => [e.textContent, e.scope]),
    rowHeads: Array.from(t.querySelectorAll('tbody th')).map(e => [e.textContent, e.scope, getComputedStyle(e).fontWeight,
      e.getBoundingClientRect().left - br.left, e.getBoundingClientRect().width]),
    rows: Array.from(t.querySelectorAll('tbody tr')).map(tr => Array.from(tr.querySelectorAll('td')).map(td => {
      const s = getComputedStyle(td), r = td.getBoundingClientRect(); return { text: td.textContent, bg: s.backgroundColor,
        contrast: ratio(s.color, s.backgroundColor.includes('0, 0, 0, 0') ? surface : s.backgroundColor),
        border: s.borderTopStyle, font: parseFloat(s.fontSize), w: r.width, h: r.height, sw: td.scrollWidth, cw: td.clientWidth }; })),
    box: [br.left, br.right, panel.left, panel.right], scroll: [box.scrollWidth, box.clientWidth],
    overflow: getComputedStyle(box).overflowX, legend: document.getElementById('lg_' + id).innerText,
    pageFits: document.documentElement.scrollWidth <= window.innerWidth, styles: document.querySelectorAll('#hm_css').length }; }"""


class TestHeatmapBrowser:

    @pytest.mark.parametrize("width,scheme", [(900, "light"), (390, "light"), (900, "dark"), (390, "dark")])
    def test_the_table_is_readable(self, browser, tmp_path, width, scheme):
        panels = [heatmap(), heatmap_big(), heatmap_div(), heatmap_large()]
        page, errors, requests = _open(browser, tmp_path, panels, width, scheme)
        assert errors == []
        assert all(u.startswith("file:") for u in requests) and len(requests) == 1
        for p in panels:
            f = page.evaluate(HEAT_JS, p["id"])
            assert f["tag"] == "TABLE" and f["styles"] == 1
            assert f["colHeads"] == [[str(x), "col"] for x in p["labels"]]
            assert [(n, sc) for n, sc, *_ in f["rowHeads"]] == [(s["name"], "row") for s in p["series"]]
            assert len(f["rows"]) == len(p["series"]) and all(len(r) == len(p["labels"]) for r in f["rows"])
            # the page never scrolls sideways; the table scrolls inside its panel when it must
            assert f["pageFits"] and f["overflow"] == "auto"
            assert f["box"][2] <= f["box"][0] and f["box"][1] <= f["box"][3]
            for r, s in zip(f["rows"], p["series"]):
                for cell, v in zip(r, s["values"]):
                    if v is None:
                        assert cell["text"] == "–" and "0, 0, 0, 0" in cell["bg"], cell   # a gap has no colour
                    else:
                        assert re.search(r"\d", cell["text"]) and "0, 0, 0, 0" not in cell["bg"]
                        assert cell["contrast"] >= 4.5, cell                         # the number is readable on its cell
                    assert cell["font"] >= 11 and cell["sw"] <= cell["cw"] + 1, cell  # nothing is clipped in a cell
            # names stay readable (not squeezed to a sliver) and bold only for the emphasised row
            assert all(w >= 30 for *_, w in f["rowHeads"])
            assert [int(wt) >= 600 for _, _, wt, *_ in f["rowHeads"]] == [s["role"] == "emphasis" for s in p["series"]]
        f = page.evaluate(HEAT_JS, "s2_hm")
        assert [c["text"] for c in f["rows"][0]] == ["100", "110", "–", "(130)", "140"]
        assert [c["border"] for c in f["rows"][0]] == ["solid", "solid", "solid", "solid", "dashed"]
        assert f["rows"][3][4]["border"] == "dashed" and f["rows"][1][4]["border"] == "solid"
        assert f["rows"][2][1]["bg"] == "rgb(220, 235, 250)" and f["rows"][0][4]["bg"] == "rgb(11, 61, 122)"
        assert f["legend"].split("\n") == ["40140（億円）", HEATMAP_BASIS_NOTE, HEATMAP_FORECAST_NOTE]
        assert [c["text"] for c in page.evaluate(HEAT_JS, "s2_lg")["rows"][0]] == ["1,250,000", "1,375,000", "1,500,000"]
        assert page.evaluate(HEAT_JS, "s2_div")["rows"][0][2]["bg"] == "rgb(255, 255, 255)"

        big = page.evaluate(HEAT_JS, "s2_big")
        assert sum(len(r) for r in big["rows"]) == 288
        if width == 390:
            # 24 periods do not fit a phone: the panel scrolls, the names stay in view
            assert big["scroll"][0] > big["scroll"][1]
            page.evaluate("document.getElementById('hm_s2_big').scrollLeft = 100000")
            after = page.evaluate(HEAT_JS, "s2_big")
            assert all(abs(left) < 2 for _, _, _, left, _ in after["rowHeads"])
            assert after["pageFits"]
        page.close()

    def test_markup_in_the_data_is_text_and_a_broken_panel_stops_nothing(self, browser, tmp_path):
        hm, sc, bad, bad2 = heatmap(), scatter(), dict(heatmap(), id="bad"), dict(scatter(), id="bad2")
        del bad["v_range"]
        del bad2["x_range"]
        for p in (hm, sc):
            p.update(title=EVIL, unit=EVIL, notes=[EVIL])
            p["labels"][0] = EVIL
            p["series"][0]["name"] = EVIL
        sc.update(x_title=EVIL, y_title=EVIL, x_unit=EVIL, emphasis=EVIL)
        page, errors, _ = _open(browser, tmp_path, [bad, hm, bad2, sc, donut(), old_panels()[0]])
        assert sorted(errors) == sorted(e for e in errors if "panel bad" in e) and len(errors) == 2
        assert page.evaluate("window.__x") is None
        assert page.evaluate("document.querySelectorAll('section img, section b').length") == 0
        f = page.evaluate(HEAT_JS, "s2_hm")
        assert f["colHeads"][0][0] == EVIL and f["rowHeads"][0][0] == EVIL
        assert f["legend"].split("\n") == ["40140（" + EVIL + "）", EVIL]
        assert page.evaluate("document.querySelector('#hm_s2_hm table').getAttribute('aria-label')") == EVIL
        assert page.evaluate("document.getElementById('hm_bad').innerHTML") == ""
        s = page.evaluate(SCATTER_JS, "s2_sc")
        assert s["xt"] == EVIL + "（" + EVIL + "）" and EVIL in [q["name"] for q in s["placed"]]
        assert EVIL in s["legend"]
        assert page.evaluate("Chart.getChart('cv_bad2')") is None
        # the forms of the earlier stages are drawn next to them as before
        for cid in ("s1_d", "o_b"):
            assert page.evaluate("""id => { const cv = document.getElementById('cv_' + id);
              const px = cv.getContext('2d').getImageData(0, 0, cv.width, cv.height).data;
              let n = 0; for (let i = 3; i < px.length; i += 4) if (px[i]) n++; return n; }""", cid) > 1000
        page.close()
