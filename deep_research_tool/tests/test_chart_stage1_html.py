"""
Charts, stage 1 — the HTML side (enhanced only): donut, slope, line over
sub-year periods, ridge bands. The panels are built by hand from the
renderer contract (resolved panels: labels + per-series arrays with None
at gaps; direction, y_range, fill, center and notes written by the spec).
- a page without such a panel is the page it always was (same bytes:
  template + SPEC + prelude.js, nothing appended)
- SPEC1 carries what the spec decided; no "<" from the data reaches the script
- under node (when installed): chart type, gaps kept as null, bands on one
  range, the fill target, tick text, legend and notes
- in a browser (when Playwright + Chromium are installed): every form is
  drawn offline without a console error, gaps are not bridged, a broken
  panel is refused without stopping the others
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

# (the package exports the function under the module's name)
RH = importlib.import_module("deep_research_tool.chartkit.render_html")
HERE = Path(RH.__file__).resolve().parent
PRELUDE = HERE / "prelude.js"
FORMS_JS = HERE / "prelude_forms.js"

SLOPE_NOTE = "青＝上昇、赤＝下落、灰＝横ばい"
SLOPE_XSRC_NOTE = "薄灰＝出典の異なる2時点（増減は判定しない）"
NOTE_STRIPE, NOTE_HOLLOW, NOTE_FORECAST = "斜線＝換算・導出・推定・二次", "白抜き＝換算・導出・推定・二次", "破線・白抜き＝予測値"
BLUE, RED, GREY, GREY2 = "#2a78d6", "#e34948", "#888780", "#B4B2A9"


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


def old_panels():
    bar = {"id": "o_b", "form": "bar", "title": "売上 <b>", "unit": "億円", "caption": "c", "judgment": "j",
           "labels": ["A", "B", "C"],
           "series": [{"name": "s", "role": "emphasis", "values": [10, 12, 15], "basis": ["公表"] * 3,
                       "sources": _src(3)}]}
    line = {"id": "o_l", "form": "line_xy", "title": "推移", "unit": "%", "caption": "c", "judgment": "j",
            "series": [{"name": "s", "role": "emphasis", "basis": ["公表", "二次", "公表"],
                        "values": [{"x": 2020, "y": 1.0}, {"x": 2021, "y": 2.0}, {"x": 2022, "y": 3.5}],
                        "sources": _src(3)}]}
    return [bar, line]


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
        assert "SPEC1" not in page and "renderPanel1" not in page
        # the old forms keep their heights and their spec keys
        assert RH.panel_html(panels[0]).count("height:260px") == 1
        assert set(json.loads(RH._spec_json(panels))[0]) == {"id", "form", "title", "labels", "series", "unit"}

    def test_old_panels_are_the_same_next_to_a_new_form(self):
        old = old_panels()
        page = render_html(old + [donut()], title="t")
        assert f"<script>const SPEC = {RH._spec_json(old)};\n" in page
        for p in old:
            assert RH.panel_html(p) in page
        assert page.index(PRELUDE.read_text(encoding="utf-8")) < page.index("const SPEC1 = ")
        assert page.rstrip().endswith(FORMS_JS.read_text(encoding="utf-8").rstrip() + "\n</script>\n</body>\n</html>")
        assert [p["id"] for p in _spec1(page)] == ["s1_d"]

    def test_spec1_carries_what_the_spec_decided(self):
        page = render_html([f() for f in EXAMPLES.values()], title="t")
        d, s, q, r = _spec1(page)
        assert d["form"] == "donut" and d["center"] == "合計 99.8%" and d["notes"] == []
        assert [x["direction"] for x in s["series"]] == ["up", "down", "flat", "mixed_source"]
        assert s["notes"] == [SLOPE_NOTE, SLOPE_XSRC_NOTE]
        assert s["series"][2]["forecast"] == [False, True]
        assert q["x"] == line_period()["x"] and q["series"][0]["values"][2] is None
        assert q["series"][0]["forecast"] == [False, False, False, False, True]
        assert r["y_range"] == [0.0, 126.4] and r["fill"] is True and r["x"] == ridge()["x"]
        for p in (d, s, q, r):
            assert not {"caption", "judgment", "highlight", "y_max"} & set(p)
            for x in p["series"]:
                assert set(x) <= {"name", "role", "values", "basis", "forecast", "direction"}
        assert "direction" not in q["series"][0]

    def test_no_lt_from_the_data_reaches_the_script(self):
        p = slope()
        p["labels"] = ["2020</script>", "2024"]
        p["notes"] = ["<!-- n -->"]
        p["series"][0]["name"] = "<img src=x>"
        page = render_html([p], title="t")
        line = next(ln for ln in page.splitlines() if ln.startswith("const SPEC1 = "))
        assert "<" not in line and _spec1(page)[0]["notes"] == ["<!-- n -->"]
        assert page.count("</script>") == 2

    def test_heights(self):
        def h(p):
            return int(re.search(r"height:(\d+)px", RH.panel_html(p)).group(1))
        assert [h(f()) for f in EXAMPLES.values()] == [280, 300, 280, 84 * 3 + 60]
        big = ridge()
        big["series"] = big["series"] * 2 + big["series"][:2]
        assert h(big) == 84 * 8 + 60
        # a written height never squeezes the bands; a larger one is kept
        assert h(dict(big, height=200)) == 84 * 8 + 60 and h(dict(donut(), height="400px")) == 400

    def test_unknown_forms_are_still_refused(self):
        with pytest.raises(ValueError, match="描画できません"):
            render_html([dict(donut(), form="pie")], title="t")

    def test_offline_and_small(self):
        page = render_html(old_panels() + [f() for f in EXAMPLES.values()], title="t")
        assert len(page.encode("utf-8")) < 1_000_000
        assert not re.search(r"""(?:src|href)\s*=\s*["']https?://""", page)
        js = FORMS_JS.read_text(encoding="utf-8")
        assert "</script" not in js and "<!--" not in js and "fetch(" not in js and "import" not in js

    def test_sections_group_new_forms_too(self):
        page = render_html(old_panels() + [ridge()], title="t",
                           sections=[{"title": "第1章", "panel_ids": ["o_b", "s1_r"]}])
        assert 'id="cv_s1_r"' in page and 'id="cv_o_l"' not in page


# --------------------------------------------------------------------------
# prelude_forms.js under node (chart configs, no browser)
# --------------------------------------------------------------------------

HARNESS = """
const captured = {}, elements = {}, errors = [];
globalThis.matchMedia = () => ({ matches: false });
globalThis.document = {
  getElementById: (id) => (elements[id] = elements[id] || { id, innerHTML: '' }),
  createElement: () => ({ getContext: () => ({ fillRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
    stroke() {}, arc() {}, fill() {}, createPattern: () => 'pattern' }) }),
};
globalThis.Chart = function (el, cfg) { captured[el.id.slice(3)] = cfg; };
Chart.defaults = { font: {} };
console.error = (...a) => errors.push(a.map(String).join(' '));
const SPEC = [];
%s
const SPEC1 = %s;
%s
const out = { errors, panels: {} };
for (const p of SPEC1) {
  const cfg = captured[p.id]; if (!cfg) continue;
  const scales = cfg.options.scales || {}, sx = scales.x || {};
  let ticks = null;
  if (sx.afterBuildTicks) { const axis = { ticks: [] }; sx.afterBuildTicks(axis);
    ticks = axis.ticks.map(t => sx.ticks.callback(t.value)); }
  out.panels[p.id] = { type: cfg.type, cutout: cfg.options.cutout, plugins: cfg.plugins.map(q => q.id),
    legend: elements['lg_' + p.id].innerHTML, ticks, xType: sx.type, xRange: [sx.min, sx.max],
    // the value-axis ticks a band sets itself (ridge): [value, text lines]
    bandTicks: Object.entries(scales).filter(([k, v]) => k !== 'x' && v.afterBuildTicks).map(([k, v]) => {
      const axis = { ticks: [] }; v.afterBuildTicks(axis);
      return axis.ticks.map(t => [t.value, [].concat(v.ticks.callback(t.value))]); }),
    scales: Object.fromEntries(Object.entries(scales).map(([k, v]) =>
      [k, { min: v.min, max: v.max, stack: v.stack, beginAtZero: v.beginAtZero, title: v.title && v.title.text }])),
    datasets: cfg.data.datasets.map(d => {
      const o = {};
      for (const [k, v] of Object.entries(d)) if (typeof v !== 'function' && k !== 'segment') o[k] = v;
      if (d.segment) o.dash = d.data.slice(1).map((_, j) => d.segment.borderDash({ p0DataIndex: j, p1DataIndex: j + 1 }) || null);
      return o; }) };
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


class TestConfigs:

    def test_donut(self, tmp_path):
        fc = donut()
        fc.update(id="s1_f", center=None)
        fc["series"][0].update(basis=["推定"] * 4, sources=_src(4, True))
        out = _node(tmp_path, [donut(), fc])
        assert out["errors"] == []
        d = out["panels"]["s1_d"]
        assert d["type"] == "doughnut" and d["cutout"] == "58%" and d["scales"] == {}
        assert d["plugins"] == ["arc", "ctr"]
        ds, = d["datasets"]
        assert ds["data"] == [45.2, 30.1, 14.6, 9.9]                       # exactly the values, no remainder
        assert ds["edge"] == ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
        assert ds["backgroundColor"] == ["#2a78d6", "#eb6834", "pattern", "#eda100"]   # 二次: hatched
        # every slice in the legend with its (unsigned) value, then the note
        assert [re.sub(r"<[^>]+>", "", x) for x in d["legend"].split("</span><span>")] == \
            ["A社 45.2%", "B社 30.1%", "C社 14.6%", "その他 9.9%", NOTE_STRIPE]
        f = out["panels"]["s1_f"]
        assert f["datasets"][0]["backgroundColor"] == ["pattern"] * 4
        assert NOTE_FORECAST in f["legend"] and NOTE_STRIPE not in f["legend"]

    def test_slope_colour_follows_direction_not_the_values(self, tmp_path):
        p = slope()
        p["series"][0]["direction"] = "down"         # the values rise: the spec's word still wins
        d = _node(tmp_path, [p])["panels"]["s1_s"]
        assert d["type"] == "line" and d["xType"] == "category" and d["plugins"] == ["ends"]
        assert [x["borderColor"] for x in d["datasets"]] == [RED, RED, GREY, GREY2]
        assert [x["borderWidth"] for x in d["datasets"]] == [2.6, 2, 2, 2]
        assert [x["data"] for x in d["datasets"]] == [[100, 130], [80, 60], [50, 51], [40, 70]]
        # C: 二次 + a forecast end -> hollow points, dashed; D: only the 二次 end is hollow
        assert d["datasets"][2]["pointBackgroundColor"] == ["#fcfcfb", "#fcfcfb"] and d["datasets"][2]["dash"] == [[6, 4]]
        assert d["datasets"][3]["pointBackgroundColor"] == [GREY2, "#fcfcfb"] and d["datasets"][3]["dash"] == [None]
        assert d["scales"]["y"]["title"] == "億円"
        # no series legend; encoding notes first, then the spec's notes in order
        assert re.findall(r"<span>([^<]*)</span>", d["legend"]) == \
            [NOTE_HOLLOW, NOTE_FORECAST, SLOPE_NOTE, SLOPE_XSRC_NOTE]

    def test_line_period_keeps_gaps_and_period_ticks(self, tmp_path):
        d = _node(tmp_path, [line_period()])["panels"]["s1_q"]
        assert d["type"] == "line" and d["xType"] == "linear" and d["plugins"] == []
        a, b = d["datasets"]
        assert a["data"] == [{"x": 2023.0, "y": 12}, {"x": 2023.25, "y": 13.5}, {"x": 2023.5, "y": None},
                             {"x": 2023.75, "y": 15}, {"x": 2024.0, "y": 16}]
        assert b["data"][4] == {"x": 2024.0, "y": None}
        assert a["spanGaps"] is False and b["spanGaps"] is False
        assert (a["borderColor"], b["borderColor"]) == (BLUE, GREY) and a["borderWidth"] == 2.6
        assert a["dash"] == [None, None, None, [6, 4]] and a["pointBackgroundColor"][4] == "#fcfcfb"
        assert d["ticks"] == line_period()["labels"]
        assert d["xRange"] == [2023.0 - 0.125, 2024.0 + 0.125]
        assert d["scales"]["y"]["beginAtZero"] is False and d["scales"]["y"]["title"] == "万台"
        assert re.findall(r"</span>([^<]+)</span>", d["legend"])[:2] == ["A社", "B社"]
        assert NOTE_FORECAST in d["legend"] and NOTE_HOLLOW not in d["legend"]

    def test_period_ticks_are_thinned_and_colours_without_emphasis(self, tmp_path):
        p = line_period()
        p["labels"] = [f"{2020 + m // 12}-{m % 12 + 1:02d}" for m in range(30)]
        p["x"] = [2020 + m / 12 for m in range(30)]
        for k, s in enumerate(p["series"]):
            s.update(role="part", values=[float(m + k) for m in range(30)], basis=["公表"] * 30,
                     sources=[{"forecast": False}] * 30)
        d = _node(tmp_path, [p])["panels"]["s1_q"]
        assert d["ticks"] == p["labels"][::4]                    # k = ceil(30 / 8)
        assert [x["borderColor"] for x in d["datasets"]] == ["#2a78d6", "#eb6834"]
        assert d["scales"]["y"]["beginAtZero"] is True

    def test_ridge_bands_share_one_range(self, tmp_path):
        nofill = ridge()
        nofill.update(id="s1_n", y_range=[30.0, 126.4], fill=False, notes=["会計年度ベースの期（暦年とずれる場合あり）"])
        out = _node(tmp_path, [ridge(), nofill])
        assert out["errors"] == []
        d = out["panels"]["s1_r"]
        assert d["type"] == "line" and d["plugins"] == ["bands"]
        assert [x["yAxisID"] for x in d["datasets"]] == ["y0", "y1", "y2"]
        bands = {k: v for k, v in d["scales"].items() if k != "x"}
        assert set(bands) == {"y0", "y1", "y2"}
        assert all(v == {"min": 0.0, "max": 126.4, "stack": "bands"} for v in bands.values())
        assert all(x["fill"] == {"value": 0} for x in d["datasets"])       # from 0, never the band bottom
        assert [x["borderColor"] for x in d["datasets"]] == [BLUE, GREY, GREY]
        assert d["datasets"][0]["data"][2] == {"x": 2022.0, "y": None} and d["datasets"][0]["spanGaps"] is False
        assert d["datasets"][2]["data"][0]["y"] is None
        assert d["ticks"] == ["2020", "2021", "2022", "2023"]
        assert re.findall(r"<span>([^<]*)</span>", d["legend"]) == ["単位：億円", NOTE_HOLLOW]
        n = out["panels"]["s1_n"]
        assert all(x["fill"] is False for x in n["datasets"])
        assert all(v["min"] == 30.0 and v["max"] == 126.4 for k, v in n["scales"].items() if k != "x")
        assert n["legend"].endswith("<span>会計年度ベースの期（暦年とずれる場合あり）</span>")

    def test_ridge_ticks_are_the_two_round_numbers_of_the_png(self, tmp_path):
        # the ticks come from y_range with the PNG's rule (not from what the
        # library happens to place in a short band, which left one tick)
        from deep_research_tool.chartkit.render_png import _two_ticks
        ranges = [[-62.8, 122.8], [97.8, 123.76], [54.5, 60.4], [-8.56, 0.56], [0.0, 126.4], [0.0, 0.956],
                  [0.0, 5736.0], [14.55, 19.86], [0.0, 100.0], [-4.36, 15.36]]
        panels = [dict(ridge(), id=f"t{k}", y_range=r, fill=r[0] <= 0 <= r[1]) for k, r in enumerate(ranges)]
        out = _node(tmp_path, panels)
        assert out["errors"] == []
        got = {}
        for k, r in enumerate(ranges):
            bands = out["panels"][f"t{k}"]["bandTicks"]
            assert len(bands) == 3 and bands[0] == bands[1] == bands[2]         # one scale, every band
            assert [v for v, _ in bands[0]] == pytest.approx(_two_ticks(*r)), r
            got[tuple(r)] = ["".join(lines) for _, lines in bands[0]]
            # the text is the tick's number on one line (an empty line only moves it off its line)
            assert all(sorted(lines)[0] in ("", lines[0]) and len(lines) <= 2 for _, lines in bands[0])
        assert got[(-62.8, 122.8)] == ["0", "100"]
        assert got[(97.8, 123.76)] == ["100", "120"]
        assert got[(54.5, 60.4)] == ["56", "60"]
        assert got[(-8.56, 0.56)] == ["-5", "0"]
        assert got[(0.0, 0.956)] == ["0", "0.5"]
        assert got[(0.0, 5736.0)] == ["0", "4,000"]
        # ticks at both ends of the range: the bands touch, so the lower text
        # goes above its line and the upper text below it (never on each other)
        assert out["panels"]["t8"]["bandTicks"][0] == [[0, ["0", ""]], [100, ["", "100"]]]
        assert out["panels"]["t0"]["bandTicks"][0] == [[0, ["0"]], [100, ["100"]]]

    def test_a_broken_contract_is_refused_per_panel(self, tmp_path):
        no_x, no_range, no_dir, short = line_period(), ridge(), slope(), donut()
        del no_x["x"]
        del no_range["y_range"]
        del no_dir["series"][1]["direction"]
        short["series"][0]["values"] = [50, 50]
        ok = dict(ridge(), id="ok")
        out = _node(tmp_path, [no_x, no_range, no_dir, short, ok])
        assert list(out["panels"]) == ["ok"]
        assert len(out["errors"]) == 4 and all("形式が不正です" in e for e in out["errors"])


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


FACTS_JS = """() => {
  const out = {};
  for (const p of (typeof SPEC1 === 'undefined' ? [] : SPEC1).concat(SPEC)) {
    const cv = document.getElementById('cv_' + p.id), c = Chart.getChart(cv);
    if (!c) { out[p.id] = null; continue; }
    const px = cv.getContext('2d').getImageData(0, 0, cv.width, cv.height).data;
    let inked = 0; for (let i = 3; i < px.length; i += 4) if (px[i]) inked++;
    const k = cv.width / c.width;
    const at = (x, y) => Array.from(cv.getContext('2d').getImageData(Math.round(x * k), Math.round(y * k), 1, 1).data);
    out[p.id] = { type: c.config.type, inked, area: cv.width * cv.height,
      scales: Object.fromEntries(Object.entries(c.scales).map(([n, s]) => [n, { min: s.min, max: s.max,
        top: s.top, bottom: s.bottom, ticks: s.ticks.map(t => t.label) }])),
      datasets: c.data.datasets.map((d, i) => { const m = c.getDatasetMeta(i);
        return { n: d.data.length, color: d.borderColor,
          segments: m.dataset ? m.dataset.segments.map(s => [s.start, s.end]) : null,
          points: m.data.map(e => [e.x, e.y, !!e.skip]) }; }),
      fits: c.chartArea.left >= 0 && c.chartArea.right <= c.width && c.chartArea.bottom <= c.height,
      legend: document.getElementById('lg_' + p.id).innerText,
      // the pixel half-way between the two points around A's gap (index 2)
      gapPixel: p.gapProbe ? (m => at((m[1].x + m[3].x) / 2, (m[1].y + m[3].y) / 2))(c.getDatasetMeta(0).data) : null,
      linePixel: p.gapProbe ? (m => at((m[0].x + m[1].x) / 2, (m[0].y + m[1].y) / 2))(c.getDatasetMeta(0).data) : null };
  }
  return out;
}"""


def _open(browser, tmp_path, panels, width=900):
    path = tmp_path / "page.html"
    path.write_text(render_html(panels, title="stage 1"), encoding="utf-8")
    page = browser.new_page(viewport={"width": width, "height": 900})
    errors, requests = [], []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: requests.append(r.url))
    page.route("**/*", lambda r: r.continue_() if r.request.url.startswith("file:") else r.abort())
    page.goto(path.as_uri())
    page.wait_for_function("document.querySelectorAll('canvas').length > 0 && "
                           "Array.from(document.querySelectorAll('canvas')).some(c => Chart.getChart(c))")
    page.wait_for_timeout(1300)                  # the draw animation (1 s) has ended
    return page, errors, requests


class TestBrowser:

    def _facts(self, browser, tmp_path, panels, width=900):
        page, errors, requests = _open(browser, tmp_path, panels, width)
        # (gapProbe is test-only: it is not a spec key, so it is set on the page)
        page.evaluate("ids => SPEC1.forEach(p => { p.gapProbe = ids.includes(p.id); })",
                      [p["id"] for p in panels if p.get("form") in ("line_period", "ridge")])
        facts = page.evaluate(FACTS_JS)
        return page, facts, errors, requests

    @pytest.mark.parametrize("width", [900, 390])
    def test_every_form_is_drawn_offline(self, browser, tmp_path, width):
        panels = old_panels() + [f() for f in EXAMPLES.values()]
        page, facts, errors, requests = self._facts(browser, tmp_path, panels, width)
        assert errors == []
        assert all(u.startswith("file:") for u in requests) and len(requests) == 1
        for p in panels:
            f = facts[p["id"]]
            assert f is not None and f["inked"] > 0.01 * f["area"], p["id"]
            assert f["fits"], p["id"]

        d = facts["s1_d"]
        assert d["type"] == "doughnut" and d["scales"] == {} and [x["n"] for x in d["datasets"]] == [4]
        assert d["legend"].split()[:2] == ["A社", "45.2%"] and NOTE_STRIPE in d["legend"]

        s = facts["s1_s"]
        assert s["type"] == "line" and set(s["scales"]) == {"x", "y"} and len(s["datasets"]) == 4
        assert s["scales"]["x"]["ticks"] == ["2020", "2024"]
        assert [x["color"] for x in s["datasets"]] == [BLUE, RED, GREY, GREY2]
        assert s["legend"].index(NOTE_HOLLOW) < s["legend"].index(NOTE_FORECAST) \
            < s["legend"].index(SLOPE_NOTE) < s["legend"].index(SLOPE_XSRC_NOTE)

        q = facts["s1_q"]
        assert set(q["scales"]) == {"x", "y"} and len(q["datasets"]) == 2
        if width == 900:
            assert q["scales"]["x"]["ticks"] == line_period()["labels"]
        # the gap is not bridged: two runs, and nothing is drawn across it
        assert q["datasets"][0]["segments"] == [[0, 1], [3, 4]] and q["datasets"][0]["points"][2][2]
        assert q["datasets"][1]["segments"] == [[0, 3]]
        assert q["gapPixel"][3] == 0 or q["gapPixel"][:3] != q["linePixel"][:3]
        assert q["linePixel"][:3] == [0x2a, 0x78, 0xd6]
        assert "A社" in q["legend"] and "B社" in q["legend"] and NOTE_FORECAST in q["legend"]

        r = facts["s1_r"]
        assert set(r["scales"]) == {"x", "y0", "y1", "y2"} and len(r["datasets"]) == 3
        bands = [r["scales"][f"y{i}"] for i in range(3)]
        assert all((b["min"], b["max"]) == (0, 126.4) for b in bands)
        # list order = top to bottom, no band on another, equal heights
        assert bands[0]["top"] < bands[1]["top"] < bands[2]["top"]
        assert all(abs(bands[i]["bottom"] - bands[i + 1]["top"]) < 1 for i in range(2))
        heights = [b["bottom"] - b["top"] for b in bands]
        assert max(heights) - min(heights) < 1.5 and min(heights) > 60
        assert all(len(b["ticks"]) == 2 for b in bands)
        assert r["datasets"][0]["segments"] == [[0, 1]]
        assert [k[2] for k in r["datasets"][0]["points"]] == [False, False, True, False]   # the lone point stays a marker
        assert r["datasets"][2]["segments"] == [[1, 3]]
        assert r["gapPixel"][3] == 0 or r["gapPixel"][:3] != r["linePixel"][:3]
        # every point sits inside its own band
        for i, ds in enumerate(r["datasets"]):
            assert all(bands[i]["top"] - 0.5 <= y <= bands[i]["bottom"] + 0.5 for _, y, skip in ds["points"] if not skip)
        assert "単位：億円" in r["legend"] and NOTE_HOLLOW in r["legend"]
        page.close()

    def test_a_broken_panel_does_not_stop_the_others(self, browser, tmp_path):
        bad = ridge()
        bad["id"] = "bad"
        del bad["y_range"]
        page, facts, errors, _ = self._facts(browser, tmp_path, [bad, slope(), old_panels()[0]])
        assert len(errors) == 1 and "panel bad" in errors[0]
        assert facts["bad"] is None and facts["s1_s"]["inked"] > 0 and facts["o_b"]["inked"] > 0
        page.close()

    def test_negative_ridge_and_dark_mode(self, browser, tmp_path):
        p = ridge()
        p["y_range"] = [-30.0, 126.4]
        p["series"][1]["values"] = [-20, 65, 70, 72]
        path = tmp_path / "neg.html"
        path.write_text(render_html([p, donut()], title="t"), encoding="utf-8")
        page = browser.new_page(viewport={"width": 900, "height": 900}, color_scheme="dark")
        errors = []
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(path.as_uri())
        page.wait_for_timeout(1300)
        facts = page.evaluate(FACTS_JS)
        assert errors == []
        assert all((facts["s1_r"]["scales"][f"y{i}"]["min"], facts["s1_r"]["scales"][f"y{i}"]["max"]) == (-30, 126.4)
                   for i in range(3))
        assert facts["s1_d"]["inked"] > 0
        page.close()

    @pytest.mark.parametrize("width", [900, 390])
    def test_ridge_bands_show_two_ticks_for_any_range(self, browser, tmp_path, width):
        from deep_research_tool.chartkit.render_png import _two_ticks
        ranges = [[-62.8, 122.8], [97.8, 123.76], [54.5, 60.4], [-8.56, 0.56], [0.0, 100.0]]
        want = [["0", "100"], ["100", "120"], ["56", "60"], ["-5", "0"], ["0", "100"]]
        panels = []
        for k, r in enumerate(ranges):
            for n in (3, 8):
                p = dict(ridge(), id=f"t{k}_{n}", y_range=r, fill=r[0] <= 0 <= r[1])
                p["series"] = [dict(ridge()["series"][1], name=f"s{i}",
                                    values=[r[0] + (r[1] - r[0]) * f for f in (0.2, 0.4, 0.6, 0.8)])
                               for i in range(n)]
                panels.append(p)
        page, errors, _ = _open(browser, tmp_path, panels, width)
        assert errors == []
        shown = page.evaluate("""() => Object.fromEntries(SPEC1.map(p => { const c = Chart.getChart('cv_' + p.id);
          return [p.id, Object.keys(c.scales).filter(k => k !== 'x').map(k => { const s = c.scales[k];
            return { top: s.top, bottom: s.bottom, items: s.getLabelItems().map(it => ({
              text: [].concat(it.label).join(''), lines: [].concat(it.label),
              y: it.options.translation[1] + it.textOffset })) }; })]; }))""")
        for k, r in enumerate(ranges):
            assert len(_two_ticks(*r)) == 2
            for n in (3, 8):
                bands = sorted(shown[f"t{k}_{n}"], key=lambda b: b["top"])
                assert len(bands) == n
                assert all([i["text"] for i in b["items"]] == want[k] for b in bands), (r, n, bands)
                # no tick text prints on the text of the band above (12 px type)
                centres = sorted(i["y"] + (i["lines"].index(i["text"]) if len(i["lines"]) > 1 else 0) * 14.4
                                 for b in bands for i in b["items"])
                assert all(b - a >= 12 for a, b in zip(centres, centres[1:])), (r, n, centres)
        page.close()

    @pytest.mark.parametrize("width", [900, 390])
    def test_cut_names_are_listed_in_full(self, browser, tmp_path, width):
        long_r, long_s = dict(ridge(), id="long_r"), dict(slope(), id="long_s")
        long_r["series"] = [dict(ridge()["series"][1], name=f"長い名前の事業セグメント系列その{i}") for i in range(8)]
        long_s["series"] = [dict(slope()["series"][0], name=f"とても長い会社名ホールディングス{i}", role="context",
                                 values=[100 + i, 101 + 1.5 * i]) for i in range(8)]
        page, errors, _ = _open(browser, tmp_path, [long_r, long_s, ridge(), slope()], width)
        assert errors == []
        lg = lambda i: page.evaluate("id => document.getElementById('lg_' + id).innerText", i).split("\n")
        # ridge: 8 names with a common head do not fit beside the bands at either width
        assert lg("long_r") == ["帯は上から順："] + [s["name"] for s in long_r["series"]] + ["単位：億円"]
        # slope: on a phone the names are cut -> full name + value, top line first
        names = ["右端の値が大きい順："] + [f"とても長い会社名ホールディングス{i} {v}" for i, v in
                                 zip(range(7, -1, -1), ["111.5", "110", "108.5", "107", "105.5", "104", "102.5", "101"])]
        assert lg("long_s") == (names if width == 390 else []) + [SLOPE_NOTE, SLOPE_XSRC_NOTE]
        # names that fit are on the chart only: the legend is what it was
        assert lg("s1_r") == ["単位：億円", NOTE_HOLLOW]
        assert lg("s1_s") == [NOTE_HOLLOW, NOTE_FORECAST, SLOPE_NOTE, SLOPE_XSRC_NOTE]
        if width == 900:
            # the list follows the room: it appears when the page gets narrow and goes when it is wide again
            page.set_viewport_size({"width": 390, "height": 900})
            page.wait_for_timeout(700)
            assert lg("long_s") == names + [SLOPE_NOTE, SLOPE_XSRC_NOTE]
            page.set_viewport_size({"width": 900, "height": 900})
            page.wait_for_timeout(700)
            assert lg("long_s") == [SLOPE_NOTE, SLOPE_XSRC_NOTE]
        page.close()
