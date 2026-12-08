"""
Charts, stage 3 — the HTML side (enhanced only): flow, a published breakdown
table (entity x part) drawn as two columns of nodes joined by bands, built
as an inline SVG by the page's script. The panels are built by hand from the
renderer contract.
- a page without a new-form panel is the page it always was (same bytes);
  the panels of the earlier stages keep their spec and markup
- SPEC1 carries what the spec decided (totals, decimals, emphasis, part_of,
  notes); no "<" from the data reaches the script
- under node (when installed): the geometry (one scale, band thickness =
  value at both ends, stacking order, no band for a zero cell, thin bands),
  colours, stripes, labels, tooltips, the hidden table, notes, escaping
- in a browser (when Playwright + Chromium are installed): drawn offline
  without a console error at 900 px and 390 px in light and dark mode, the
  labels inside the panel and not on each other, the page never scrolls
  sideways, no markup from the data is executed, a broken panel stops nothing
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

FLOW_SUM_NOTE = "ノードの数値は、図に描いた値の合計です（出典に内訳のある項目のみ）"
FLOW_BASIS_NOTE = "斜線＝換算・二次の値"
FLOW_PARTIAL_NOTE = "内訳の合計は、各社の全体の値より小さい場合があります"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUE, GREY = "#2a78d6", "#888780"
EVIL = '</script><img src=x onerror="window.__x=1">\'"&<b>'


def _ser(name, values, basis=None):
    n = len(values)
    return {"name": name, "role": "context", "values": list(values), "basis": list(basis or ["公表"] * n),
            "sources": [{"evidence_id": "e%d" % i, "forecast": False} for i in range(n)]}


def make(pid, labels, parts, rows, *, basis=None, decimals=0, emphasis=None, unit="億円",
         part_of="売上高 2024", title="地域別売上高（2024年）", notes=None):
    """A flow panel from a table rows[i][j] (entity i, part j), as the spec
    writes it: both columns ordered by total, the totals computed once."""
    order_i = sorted(range(len(labels)), key=lambda i: -sum(rows[i]))
    order_j = sorted(range(len(parts)), key=lambda j: -sum(r[j] for r in rows))
    series = [_ser(parts[j], [rows[i][j] for i in order_i],
                   [basis[i][j] for i in order_i] if basis else None) for j in order_j]
    lt = [float(sum(rows[i])) for i in order_i]
    rt = [float(sum(s["values"])) for s in series]
    hatched = any(b != "公表" for s in series for b in s["basis"])
    return {"id": pid, "form": "flow", "title": title, "unit": unit, "caption": "c", "judgment": "j",
            "labels": [labels[i] for i in order_i], "part_of": part_of, "decimals": decimals,
            "emphasis": emphasis, "left_totals": lt, "right_totals": rt, "total": float(sum(lt)),
            "notes": list(notes) if notes is not None else [FLOW_SUM_NOTE] + ([FLOW_BASIS_NOTE] if hatched else []),
            "series": series}


def example():
    """The contract's example."""
    return {"id": "s3_fl", "form": "flow", "title": "地域別売上高（2024年）", "unit": "億円", "caption": "c",
            "judgment": "j", "labels": ["A社", "B社", "C社"], "part_of": "売上高 2024", "decimals": 0,
            "emphasis": "A社", "left_totals": [900.0, 600.0, 300.0], "right_totals": [800.0, 600.0, 400.0],
            "total": 1800.0, "notes": [FLOW_SUM_NOTE, FLOW_BASIS_NOTE],
            "series": [_ser("国内", [400, 300, 100]),
                       _ser("北米", [300, 200, 100], ["公表", "公表", "二次"]),
                       _ser("欧州", [200, 100, 100])]}


def two_by_two():
    return make("s3_22", ["A社", "B社"], ["国内", "海外"], [[70, 30], [20, 40]])


def eight_by_six():
    rows = [[(9 - i) * (7 - j) * 11 + (i * 13 + j * 7) % 17 for j in range(6)] for i in range(8)]
    return make("s3_86", [f"企業{c}" for c in "ABCDEFGH"], ["国内", "北米", "欧州", "中国", "東南アジア", "その他"], rows)


def dominant():
    """One huge cell, many tiny ones (down to 1/2500 of it)."""
    rows = [[5000, 3, 2, 2], [4, 3, 2, 2], [3, 2, 2, 2], [2, 2, 2, 2], [2, 2, 2, 3]]
    return make("s3_dom", ["A社", "B社", "C社", "D社", "E社"], ["国内", "北米", "欧州", "アジア"], rows)


def zeros():
    return make("s3_zero", ["A社", "B社", "C社"], ["国内", "北米", "欧州"],
                [[400, 0, 200], [0, 300, 100], [150, 50, 0]])


def long_names():
    return make("s3_long", ["株式会社グローバル・ホールディングス・ジャパン", "International Business Corporation of America",
                            "東日本総合エンジニアリング", "D社"],
                ["再生可能エネルギー関連事業（国内・洋上風力を含む）", "Industrial Automation & Robotics", "金融"],
                [[420, 310, 150], [300, 280, 90], [120, 60, 200], [40, 30, 20]])


def large_numbers():
    return make("s3_big", ["A社", "B社", "C社"], ["国内", "北米", "欧州"],
                [[1250000, 830000, 410000], [640000, 505000, 120500], [98000, 45000, 12345]],
                unit="百万円", emphasis="B社")


def decimal_values():
    return make("s3_dec", ["A社", "B社", "C社"], ["自動車", "金融", "その他"],
                [[12.345, 3.105, 0.675], [8.5, 2.25, 0.125], [1.005, 0.4, 0.004]], decimals=2, unit="兆円",
                part_of="売上高 2024", title="事業別売上高（2024年）")


def non_published():
    basis = [["公表", "換算", "公表"], ["二次", "公表", "公表"], ["公表", "公表", "二次"], ["換算", "換算", "換算"]]
    return make("s3_np", ["A社", "B社", "C社", "D社"], ["国内", "北米", "欧州"],
                [[400, 300, 200], [300, 200, 100], [100, 100, 100], [60, 50, 2]], basis=basis,
                notes=[FLOW_SUM_NOTE, FLOW_BASIS_NOTE, FLOW_PARTIAL_NOTE])


def gallery():
    return [example(), dict(example(), id="s3_noem", emphasis=None), two_by_two(), eight_by_six(),
            dict(eight_by_six(), id="s3_86e", emphasis="企業C"), dominant(), zeros(), long_names(),
            large_numbers(), decimal_values(), non_published()]


def old_panels():
    bar = {"id": "o_b", "form": "bar", "title": "売上 <b>", "unit": "億円", "caption": "c", "judgment": "j",
           "labels": ["A", "B", "C"],
           "series": [dict(_ser("s", [10, 12, 15]), role="emphasis")]}
    line = {"id": "o_l", "form": "line_xy", "title": "推移", "unit": "%", "caption": "c", "judgment": "j",
            "series": [{"name": "s", "role": "emphasis", "basis": ["公表", "二次", "公表"],
                        "values": [{"x": 2020, "y": 1.0}, {"x": 2021, "y": 2.0}, {"x": 2022, "y": 3.5}],
                        "sources": [{"forecast": False}] * 3}]}
    return [bar, line]


def donut():
    return {"id": "s1_d", "form": "donut", "title": "国内シェア 2024（%）", "unit": "%", "caption": "c",
            "judgment": "j", "labels": ["A社", "B社", "C社", "その他"], "center": "合計 99.8%", "notes": [],
            "series": [dict(_ser("国内シェア 2024", [45.2, 30.1, 14.6, 9.9]), role="emphasis")]}


def heatmap():
    return {"id": "s2_hm", "form": "heatmap", "title": "売上高（億円）", "unit": "億円", "caption": "c",
            "judgment": "j", "labels": ["2021", "2022", "2023"], "v_range": [40.0, 140.0],
            "diverging": False, "decimals": 0, "notes": [],
            "series": [_ser("A社", [100, 110, 140]), _ser("B社", [80, 75, 40])]}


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
        for word in ("SPEC1", "renderPanel1", "flowDraw", "fl_css", "FLOW_CSS"):
            assert word not in page

    def test_the_form_lists(self):
        assert RH._STAGE3_FORMS == ("flow",)
        assert RH._NEW_FORMS[:7] == RH._STAGE1_FORMS + RH._STAGE2_FORMS + RH._STAGE3_FORMS   # (stage 4 adds its own after them)
        assert RH._STAGE1_FORMS == ("donut", "slope", "ridge", "line_period")
        assert RH._STAGE2_FORMS == ("scatter", "heatmap")

    def test_earlier_panels_keep_their_spec_and_markup(self):
        # a flow key on a panel of another form is not passed on
        extra = dict(left_totals=[1.0], right_totals=[1.0], total=1.0, part_of="x")
        assert RH._spec_json_stage1([dict(donut(), **extra)]) == RH._spec_json_stage1([donut()])
        assert RH._spec_json_stage1([dict(heatmap(), **extra)]) == RH._spec_json_stage1([heatmap()])
        assert set(json.loads(RH._spec_json_stage1([heatmap()]))[0]) == \
            {"id", "form", "title", "labels", "series", "unit", "notes", "v_range", "diverging", "decimals"}
        old = old_panels()
        page = render_html(old + [donut(), example(), heatmap()], title="t")
        assert f"<script>const SPEC = {RH._spec_json(old)};\n" in page
        for p in old + [donut(), heatmap()]:
            assert RH.panel_html(p) in page
        assert page.index(PRELUDE.read_text(encoding="utf-8")) < page.index("const SPEC1 = ")
        assert page.rstrip().endswith(FORMS_JS.read_text(encoding="utf-8").rstrip() + "\n</script>\n</body>\n</html>")
        assert [p["id"] for p in _spec1(page)] == ["s1_d", "s3_fl", "s2_hm"]

    def test_spec1_carries_what_the_spec_decided(self):
        fl, = _spec1(render_html([example()], title="t"))
        assert fl["form"] == "flow" and fl["labels"] == ["A社", "B社", "C社"]
        assert fl["left_totals"] == [900.0, 600.0, 300.0] and fl["right_totals"] == [800.0, 600.0, 400.0]
        assert fl["total"] == 1800.0 and fl["decimals"] == 0 and fl["emphasis"] == "A社"
        assert fl["part_of"] == "売上高 2024" and fl["unit"] == "億円"
        assert fl["notes"] == [FLOW_SUM_NOTE, FLOW_BASIS_NOTE]
        assert [s["name"] for s in fl["series"]] == ["国内", "北米", "欧州"]
        assert [s["values"] for s in fl["series"]] == [[400, 300, 100], [300, 200, 100], [200, 100, 100]]
        assert fl["series"][1]["basis"] == ["公表", "公表", "二次"]
        assert not {"caption", "judgment", "highlight", "y_max", "sources", "v_range", "x_range"} & set(fl)
        for s in fl["series"]:
            assert set(s) == {"name", "role", "values", "basis", "forecast"}
        none, = _spec1(render_html([dict(example(), emphasis=None)], title="t"))
        assert none["emphasis"] is None

    def test_panel_markup(self):
        h = RH.panel_html(example())
        assert h.startswith('<section class="panel"><p class="lb">地域別売上高（2024年）</p><div class="lg" id="lg_s3_fl"></div>')
        # what the bands add up to, with the unit, once, above the columns
        assert re.search(r'<p id="ft_s3_fl" style="[^"]*">売上高 2024（億円）</p><div class="fl" id="fl_s3_fl"></div>', h)
        assert h.count("億円") == 1
        assert "<canvas" not in h and ";height:" not in h             # the SVG takes the room its nodes need
        assert RH.panel_html(dict(example(), height=120)) == h
        assert h.endswith('<p class="cap">c</p><p class="jd">j</p></section>')
        assert ">売上高 2024</p>" in RH.panel_html(dict(example(), unit=""))
        bare = dict(example(), unit=None)
        del bare["part_of"]
        assert 'id="ft_' not in RH.panel_html(bare)

    def test_no_markup_from_the_data_reaches_the_page(self):
        p = example()
        p.update(title=EVIL, caption=EVIL, judgment=EVIL, notes=[EVIL, "<!-- n -->"], unit=EVIL, part_of=EVIL,
                 emphasis=EVIL)
        p["labels"][0] = EVIL
        p["series"][0]["name"] = EVIL
        p["series"][0]["basis"][1] = EVIL
        page = render_html([p], title=EVIL, subtitle=EVIL)
        line = next(ln for ln in page.splitlines() if ln.startswith("const SPEC1 = "))
        assert "<" not in line
        got, = _spec1(page)
        assert got["part_of"] == EVIL and got["notes"] == [EVIL, "<!-- n -->"] and got["labels"][0] == EVIL
        assert page.count("</script>") == 2 and "<img" not in page and "<b>" not in page
        assert 'onerror="' not in page

    def test_unknown_forms_are_still_refused(self):
        for form in ("sankey", "alluvial", "flows"):
            with pytest.raises(ValueError, match="描画できません"):
                render_html([dict(example(), form=form)], title="t")

    def test_offline_and_small(self):
        page = render_html(old_panels() + gallery(), title="t")
        assert len(page.encode("utf-8")) < 1_000_000
        assert not re.search(r"""(?:src|href)\s*=\s*["']https?://""", page)
        js = FORMS_JS.read_text(encoding="utf-8")
        assert "</script" not in js and "<!--" not in js and "fetch(" not in js and "import" not in js
        # the note words come from the panel, never from this script
        for words in (FLOW_SUM_NOTE, FLOW_BASIS_NOTE, FLOW_PARTIAL_NOTE, "図に描いた値", "内訳の合計"):
            assert words not in js

    def test_sections_group_the_flow_panel_too(self):
        page = render_html(old_panels() + [example(), two_by_two()], title="t",
                           sections=[{"title": "第1章", "panel_ids": ["o_b", "s3_22"]},
                                     {"title": "第2章", "panel_ids": ["s3_fl"]}])
        assert page.index('id="fl_s3_22"') < page.index("第2章") < page.index('id="fl_s3_fl"')
        assert 'id="cv_o_l"' not in page


# --------------------------------------------------------------------------
# prelude_forms.js under node (the SVG's markup, no browser)
# --------------------------------------------------------------------------

HARNESS = """
const elements = {}, errors = [], styles = [];
globalThis.matchMedia = () => ({ matches: false });
globalThis.document = {
  getElementById: (id) => id === 'fl_css' || id === 'hm_css' ? (styles.find(s => s.id === id) || null)
    : (elements[id] = elements[id] || { id, innerHTML: '', clientWidth: %d }),
  // (no text measuring here: the script falls back to counting characters)
  createElement: () => ({ getContext: () => ({ fillRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
    stroke() {}, arc() {}, fill() {}, createPattern: () => 'pattern' }) }),
  head: { appendChild: (el) => styles.push(el) },
};
globalThis.Chart = function () {};
Chart.defaults = { font: {} };
console.error = (...a) => errors.push(a.map(String).join(' '));
const SPEC = [];
%s
const SPEC1 = %s;
%s
const out = { errors, styles: styles.map(s => [s.id, s.textContent]), panels: {} };
for (const p of SPEC1) out.panels[p.id] = { box: (elements['fl_' + p.id] || {}).innerHTML, legend: (elements['lg_' + p.id] || {}).innerHTML };
console.log(JSON.stringify(out));
"""


def _node(tmp_path, panels, width=640):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    script = tmp_path / "harness.js"
    script.write_text(HARNESS % (width, PRELUDE.read_text(encoding="utf-8"), RH._spec_json_stage1(panels),
                                 FORMS_JS.read_text(encoding="utf-8")), encoding="utf-8")
    res = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)


def _unesc(t):
    import html
    return html.unescape(t)


def _parse(box):
    """The drawn SVG as numbers: bands (ends, thickness, fill, class, tip),
    nodes, labels, values, patterns, and the hidden table."""
    svg = re.search(r"<svg .*?</svg>", box, re.S).group(0)
    head = re.match(r"<svg [^>]*>", svg).group(0)
    out = {"w": float(re.search(r' width="([\d.]+)"', head).group(1)),
           "h": float(re.search(r' height="([\d.]+)"', head).group(1)),
           "above": 'data-labels="above"' in head, "aria": _unesc(re.search(r'aria-label="([^"]*)"', head).group(1)),
           "bands": [], "nodes": {0: {}, 1: {}}, "labels": {0: {}, 1: {}}, "values": {}, "patterns": {}}
    num = r"(-?[\d.]+)"
    for cls, i, j, fill, stroke, d, tip in re.findall(
            r'<path class="([^"]*)" data-i="(\d+)" data-j="(\d+)" fill="([^"]*)" stroke="([^"]*)" d="([^"]*)"><title>(.*?)</title></path>', svg):
        m = re.fullmatch(rf"M{num},{num}C{num},{num} {num},{num} {num},{num}L{num},{num}C{num},{num} {num},{num} {num},{num}Z", d)
        v = [float(x) for x in m.groups()]
        x0, s0, c1x, c1y, c2x, s1b, x1, s1, x1b, e1, c3x, c3y, c4x, e0b, x0b, e0 = v
        assert (x0b, x1b, c1y, s1b, c3y, e0b) == (x0, x1, s0, s1, e1, e0)
        assert c1x == c2x == c3x == c4x and x0 < c1x < x1                # an S: level at both ends
        out["bands"].append({"i": int(i), "j": int(j), "cls": cls.split(), "fill": fill, "stroke": stroke,
                             "x0": x0, "x1": x1, "l": (s0, e0), "r": (s1, e1), "tip": _unesc(tip)})
    for side, n, x, y, w, h, fill in re.findall(
            r'<rect class="flr" data-side="(\d)" data-n="(\d+)" x="([\d.]+)" y="([\d.-]+)" width="(\d+)" height="([\d.]+)" rx="2" fill="([^"]*)"/>', svg):
        out["nodes"][int(side)][int(n)] = {"x": float(x), "y": float(y), "w": float(w), "h": float(h), "fill": fill}
    for cls, side, n, x, y, anchor, name, total in re.findall(
            r'<text( class="[^"]*")? data-side="(\d)" data-n="(\d+)" x="([\d.]+)" y="([\d.-]+)" text-anchor="(\w+)"[^>]*>(.*?)<tspan class="flt" dx="\d+">(.*?)</tspan></text>', svg):
        out["labels"][int(side)][int(n)] = {"x": float(x), "y": float(y), "anchor": anchor, "name": _unesc(name),
                                            "total": total, "cls": cls}
    for i, j, x, y, t in re.findall(r'<text class="flx" data-i="(\d+)" data-j="(\d+)" x="([\d.]+)" y="([\d.]+)"[^>]*>(.*?)</text>', svg):
        out["values"][(int(i), int(j))] = {"x": float(x), "y": float(y), "text": t}
    for pid, body in re.findall(r'<pattern id="([^"]*)"[^>]*>(.*?)</pattern>', svg):
        out["patterns"][pid] = body
    table = re.search(r'<div class="flv"><table>.*?</table></div>', box, re.S)
    out["table"] = table.group(0) if table else None
    out["rest"] = box.replace(svg, "").replace(out["table"] or "", "")
    return out


def _spans(legend):
    return [re.sub(r"<[^>]+>", "", x) for x in re.split(r"</span>(?=<span)", legend)] if legend else []


def _geometry(p, f, thin_ok=False):
    """One scale for both columns; a band is as thick as its value at both
    ends and the bands of a node are stacked in the other column's order."""
    nl, nr = len(p["labels"]), len(p["series"])
    scale = sum(n["h"] for n in f["nodes"][0].values()) / p["total"] if not thin_ok else None
    if thin_ok:
        big = max(range(nl), key=lambda i: p["left_totals"][i])
        scale = f["nodes"][0][big]["h"] / p["left_totals"][big]
    for side, totals in ((0, p["left_totals"]), (1, p["right_totals"])):
        nodes = [f["nodes"][side][k] for k in range(len(totals))]
        for n, t in zip(nodes, totals):
            assert n["h"] == pytest.approx(max(t * scale, 2), abs=0.11)
        for a, b in zip(nodes, nodes[1:]):
            assert b["y"] >= a["y"] + a["h"] + 12                       # in list order, a clear gap between nodes
        assert len({n["x"] for n in nodes}) == 1
    lx, rx = f["nodes"][0][0], f["nodes"][1][0]
    assert lx["x"] + lx["w"] < rx["x"]
    cells = {(i, j): p["series"][j]["values"][i] for i in range(nl) for j in range(nr)}
    assert sorted((b["i"], b["j"]) for b in f["bands"]) == sorted(k for k, v in cells.items() if v > 0)
    for b in f["bands"]:
        v = cells[(b["i"], b["j"])]
        want = max(v * scale, 1.2)
        assert b["l"][1] - b["l"][0] == pytest.approx(want, abs=0.21)
        assert b["r"][1] - b["r"][0] == pytest.approx(want, abs=0.21)
        assert b["x0"] == pytest.approx(lx["x"] + lx["w"], abs=0.11) and b["x1"] == pytest.approx(rx["x"], abs=0.11)
    for side, key, other, end in ((0, "i", "j", "l"), (1, "j", "i", "r")):
        for k, node in f["nodes"][side].items():
            mine = sorted((b for b in f["bands"] if b[key] == k), key=lambda b: b[other])
            y = node["y"] if node["h"] > 2 or not thin_ok else None
            for b in mine:
                v = cells[(b["i"], b["j"])] * scale
                mid = (b[end][0] + b[end][1]) / 2
                if y is not None:
                    assert mid == pytest.approx(y + v / 2, abs=0.6)        # stacked from the node's top, no gap
                    y += v
            if y is not None:
                assert y == pytest.approx(node["y"] + node["h"], abs=0.8)
    return scale


class TestFlowSvg:

    def test_the_contract_example(self, tmp_path):
        p = example()
        out = _node(tmp_path, [p])
        assert out["errors"] == []
        f = _parse(out["panels"]["s3_fl"]["box"])
        assert f["w"] == 640 and f["aria"] == "地域別売上高（2024年）" and not f["above"]
        assert len(f["bands"]) == 9 and len(f["nodes"][0]) == 3 and len(f["nodes"][1]) == 3
        scale = _geometry(p, f)
        # both columns are equally tall apart from the gaps
        assert sum(n["h"] for n in f["nodes"][0].values()) == pytest.approx(1800 * scale, abs=0.3)
        assert sum(n["h"] for n in f["nodes"][1].values()) == pytest.approx(1800 * scale, abs=0.3)
        # the emphasised entity in the emphasis colour, the others context grey; the parts neutral
        assert [f["nodes"][0][i]["fill"] for i in range(3)] == [BLUE, GREY, GREY]
        assert {n["fill"] for n in f["nodes"][1].values()} == {GREY}
        by = {(b["i"], b["j"]): b for b in f["bands"]}
        assert all(b["stroke"] == (BLUE if i == 0 else GREY) for (i, _), b in by.items())
        assert by[(0, 0)]["fill"] == BLUE and by[(0, 0)]["cls"] == ["flb", "flh"]
        assert by[(1, 0)]["fill"] == GREY and by[(1, 0)]["cls"] == ["flb", "flc"]
        # the 二次 cell is striped in its entity's colour
        assert by[(2, 1)]["cls"] == ["flb", "flc", "fls"]
        pid = re.fullmatch(r"url\(#(flp\d+_2)\)", by[(2, 1)]["fill"]).group(1)
        assert list(f["patterns"]) == [pid] and f["patterns"][pid].count(f'fill="{GREY}"') == 2
        assert sum("fls" in b["cls"] for b in f["bands"]) == 1
        # the emphasised bands are drawn last (on top)
        assert [b["i"] for b in f["bands"]][-3:] == [0, 0, 0]
        # tooltips: "entity → part: value unit"
        assert by[(0, 0)]["tip"] == "A社 → 国内: 400 億円" and by[(2, 1)]["tip"] == "C社 → 北米: 100 億円"
        assert by[(1, 2)]["tip"] == "B社 → 欧州: 100 億円"
        # labels "name  total" outside the columns, at the node's middle
        for side, names, totals in ((0, ["A社", "B社", "C社"], ["900", "600", "300"]),
                                    (1, ["国内", "北米", "欧州"], ["800", "600", "400"])):
            for k in range(3):
                lab, node = f["labels"][side][k], f["nodes"][side][k]
                assert (lab["name"], lab["total"]) == (names[k], totals[k])
                assert lab["y"] == pytest.approx(node["y"] + node["h"] / 2, abs=0.11)
                if side == 0:
                    assert lab["anchor"] == "end" and lab["x"] < node["x"]
                else:
                    assert lab["anchor"] == "start" and lab["x"] > node["x"] + node["w"]
        assert "fle" in f["labels"][0][0]["cls"] and "fle" not in f["labels"][0][1]["cls"]
        # the value on a band thick enough for it, at the entity's end, inside the band
        assert f["values"][(0, 0)]["text"] == "400" and f["values"][(1, 1)]["text"] == "200"
        for (i, j), v in f["values"].items():
            b = by[(i, j)]
            assert b["l"][0] + 6 <= v["y"] <= b["l"][1] - 6 and b["x0"] < v["x"] < b["x0"] + 10
        for (i, j), b in by.items():
            assert ((i, j) in f["values"]) == (b["l"][1] - b["l"][0] >= 14)
        # the legend box: the spec's notes, verbatim, and nothing else
        assert _spans(out["panels"]["s3_fl"]["legend"]) == [FLOW_SUM_NOTE, FLOW_BASIS_NOTE]
        assert f["rest"] == ""
        assert [s[0] for s in out["styles"]] == ["fl_css"]

    def test_without_emphasis_each_entity_has_its_colour(self, tmp_path):
        p = eight_by_six()
        ten = make("s3_x", [f"E{i}" for i in range(8)], ["a", "b"], [[10 - i, 5] for i in range(8)])
        out = _node(tmp_path, [dict(example(), emphasis=None), p, dict(example(), id="s3_ghost", emphasis="Z社"), ten])
        assert out["errors"] == []
        f = _parse(out["panels"]["s3_fl"]["box"])
        assert [f["nodes"][0][i]["fill"] for i in range(3)] == CAT[:3]
        assert all(b["stroke"] == CAT[b["i"]] and "flh" not in b["cls"] and "flc" not in b["cls"] for b in f["bands"])
        assert all("fle" not in (lab["cls"] or "") for lab in f["labels"][0].values())
        g = _parse(out["panels"]["s3_86"]["box"])
        assert len(g["bands"]) == 48 and [g["nodes"][0][i]["fill"] for i in range(8)] == CAT
        assert {b["fill"] for b in g["bands"] if b["i"] == 7} == {CAT[7]}
        _geometry(p, g)
        # an emphasis that names no entity emphasises nothing
        assert _parse(out["panels"]["s3_ghost"]["box"])["nodes"][0][0]["fill"] == CAT[0]
        # pattern ids never clash between panels
        ids = [i for q in out["panels"].values() for i in re.findall(r'<pattern id="([^"]*)"', q["box"])]
        assert len(ids) == len(set(ids)) == 2

    def test_limits_keep_the_geometry(self, tmp_path):
        panels = [two_by_two(), zeros(), large_numbers(), decimal_values(), non_published(),
                  dict(eight_by_six(), id="s3_86e", emphasis="企業C")]
        for width in (860, 318):
            out = _node(tmp_path, panels, width)
            assert out["errors"] == []
            for p in panels:
                f = _parse(out["panels"][p["id"]]["box"])
                assert f["w"] == width
                _geometry(p, f, thin_ok=p["id"] in ("s3_dec", "s3_np"))
                # every label is inside the drawing
                for side in (0, 1):
                    for lab in f["labels"][side].values():
                        assert 0 <= lab["x"] <= width and 8 <= lab["y"] <= f["h"]
                bottom = max(n["y"] + n["h"] for s in (0, 1) for n in f["nodes"][s].values())
                assert bottom <= f["h"] - 6

    def test_zero_cells_draw_no_band(self, tmp_path):
        p = zeros()
        f = _parse(_node(tmp_path, [p])["panels"]["s3_zero"]["box"])
        cells = {(i, j) for i in range(3) for j in range(3) if p["series"][j]["values"][i] > 0}
        assert len(cells) == 6 and {(b["i"], b["j"]) for b in f["bands"]} == cells
        assert "<td>0</td>" in f["table"]                              # the table still says 0

    def test_thin_bands_stay_visible(self, tmp_path):
        p = dominant()
        for width in (860, 318):
            f = _parse(_node(tmp_path, [p], width)["panels"]["s3_dom"]["box"])
            assert len(f["bands"]) == 20
            _geometry(p, f, thin_ok=True)
            thin = [b for b in f["bands"] if (b["i"], b["j"]) != (0, 0)]
            for b in thin:
                assert 1.1 <= b["l"][1] - b["l"][0] <= 1.4 and "flm" in b["cls"]
            big = next(b for b in f["bands"] if (b["i"], b["j"]) == (0, 0))
            assert "flm" not in big["cls"] and big["l"][1] - big["l"][0] > 100
            # the node sizes are the values' (a tiny node is at least 2 px), labels never on each other
            for side in (0, 1):
                ys = sorted(lab["y"] for lab in f["labels"][side].values())
                assert all(b - a >= 14 for a, b in zip(ys, ys[1:]))
            assert list(f["values"]) == [(0, 0)] and f["values"][(0, 0)]["text"] == "5,000"

    def test_numbers(self, tmp_path):
        out = _node(tmp_path, [large_numbers(), decimal_values()], 900)
        big = _parse(out["panels"]["s3_big"]["box"])
        assert [big["labels"][0][i]["total"] for i in range(3)] == ["2,490,000", "1,265,500", "155,345"]
        assert [big["labels"][1][j]["total"] for j in range(3)] == ["1,988,000", "1,380,000", "542,845"]
        assert big["values"][(0, 0)]["text"] == "1,250,000"
        assert {b["tip"] for b in big["bands"]} >= {"A社 → 国内: 1,250,000 百万円", "C社 → 欧州: 12,345 百万円"}
        assert [big["nodes"][0][i]["fill"] for i in range(3)] == [GREY, BLUE, GREY]
        dec = _parse(out["panels"]["s3_dec"]["box"])
        # two decimals everywhere, rounded half away from zero on the decimal form
        tips = {(b["i"], b["j"]): b["tip"] for b in dec["bands"]}
        assert tips[(0, 0)] == "A社 → 自動車: 12.35 兆円"               # 12.345
        assert tips[(0, 1)] == "A社 → 金融: 3.11 兆円"                  # 3.105
        assert tips[(0, 2)] == "A社 → その他: 0.68 兆円"                # 0.675
        assert tips[(1, 2)] == "B社 → その他: 0.13 兆円"                # 0.125
        assert tips[(2, 0)] == "C社 → 自動車: 1.01 兆円"                # 1.005
        assert tips[(2, 2)] == "C社 → その他: 0.00 兆円"                # 0.004: drawn (it is not zero), printed as it rounds
        assert [dec["labels"][0][i]["total"] for i in range(3)] == ["16.13", "10.88", "1.41"]
        assert dec["values"][(0, 0)]["text"] == "12.35"
        no_unit = _parse(_node(tmp_path, [dict(two_by_two(), unit="")])["panels"]["s3_22"]["box"])
        assert no_unit["bands"][0]["tip"] == "A社 → 国内: 70"

    def test_stripes_for_cells_that_are_not_published(self, tmp_path):
        p = non_published()
        out = _node(tmp_path, [p])
        f = _parse(out["panels"]["s3_np"]["box"])
        for b in f["bands"]:
            basis = p["series"][b["j"]]["basis"][b["i"]]
            assert ("fls" in b["cls"]) == (basis != "公表")
            assert b["fill"] == (CAT[b["i"]] if basis == "公表" else b["fill"]) and b["stroke"] == CAT[b["i"]]
            if basis != "公表":
                body = f["patterns"][re.fullmatch(r"url\(#(.*)\)", b["fill"]).group(1)]
                assert body.count(f'fill="{CAT[b["i"]]}"') == 2
        assert len(f["patterns"]) == 4
        # the notes are the spec's, in its order; the script adds none of its own
        assert _spans(out["panels"]["s3_np"]["legend"]) == [FLOW_SUM_NOTE, FLOW_BASIS_NOTE, FLOW_PARTIAL_NOTE]
        bare = _node(tmp_path, [dict(p, notes=[])])
        assert bare["panels"]["s3_np"]["legend"] == ""

    def test_the_whole_table_is_there_as_text(self, tmp_path):
        p = example()
        t = _parse(_node(tmp_path, [p])["panels"]["s3_fl"]["box"])["table"]
        assert "<caption>地域別売上高（2024年） 売上高 2024（億円）</caption>" in t
        assert re.findall(r'<th scope="col">(.*?)</th>', t) == ["国内", "北米", "欧州", "計"]
        rows = re.findall(r'<tr><th scope="row">(.*?)</th>(.*?)</tr>', t)
        assert [(n, re.findall(r"<td>(.*?)</td>", r)) for n, r in rows] == [
            ("A社", ["400", "300", "200", "900"]), ("B社", ["300", "200", "100", "600"]),
            ("C社", ["100", "100（二次）", "100", "300"]), ("計", ["800", "600", "400", "1,800"])]

    def test_long_names_are_cut_and_listed(self, tmp_path):
        p = long_names()
        wide = _node(tmp_path, [p], 860)["panels"]["s3_long"]
        f = _parse(wide["box"])
        assert not f["above"]
        cut = [lab["name"] for side in (0, 1) for lab in f["labels"][side].values() if lab["name"].endswith("…")]
        assert cut and all(p_name.startswith(c[:-1]) for c in cut
                           for p_name in [next(n for n in p["labels"] + [s["name"] for s in p["series"]] if n.startswith(c[:-1]))])
        assert f["labels"][0][3]["name"] == "D社" and f["labels"][1][2]["name"] == "金融"   # a short name is whole
        assert [lab["total"] for lab in f["labels"][0].values()] == ["880", "670", "380", "90"]   # a total is never cut
        # the bands keep at least a third of the width
        assert f["nodes"][1][0]["x"] - f["nodes"][0][0]["x"] >= 0.36 * 860
        # the full names (with the totals) are listed in the legend box, in the drawn order, then the notes
        assert [_unesc(x) for x in _spans(wide["legend"])] == [f"{n} {t}" for n, t in zip(p["labels"], ["880", "670", "380", "90"])] + \
            [f"{s['name']} {t}" for s, t in zip(p["series"], ["880", "680", "460"])] + [FLOW_SUM_NOTE]
        assert wide["legend"].count('class="sw"') == 7 and wide["legend"].count(f"background:{GREY}") == 3
        # a narrow panel: the labels go above their nodes, from the outer edges inwards
        narrow = _node(tmp_path, [p, example()], 318)["panels"]
        g = _parse(narrow["s3_long"]["box"])
        assert g["above"] and g["w"] == 318
        for k, lab in g["labels"][0].items():
            assert lab["anchor"] == "start" and lab["x"] == 0 and lab["y"] < g["nodes"][0][k]["y"]
        for k, lab in g["labels"][1].items():
            assert lab["anchor"] == "end" and lab["x"] == 318 and lab["y"] < g["nodes"][1][k]["y"]
        assert g["nodes"][0][0]["x"] == 0 and g["nodes"][1][0]["x"] + g["nodes"][1][0]["w"] == 318
        assert _spans(narrow["s3_long"]["legend"])[0] == f"{p['labels'][0]} 880"
        # short names fit beside the columns even there: nothing is cut, nothing is listed
        e = _parse(narrow["s3_fl"]["box"])
        assert not e["above"] and [lab["name"] for lab in e["labels"][0].values()] == ["A社", "B社", "C社"]
        assert _spans(narrow["s3_fl"]["legend"]) == [FLOW_SUM_NOTE, FLOW_BASIS_NOTE]

    def test_text_from_the_data_is_escaped(self, tmp_path):
        p = example()
        p.update(title=EVIL, unit=EVIL, notes=[EVIL], part_of=EVIL, emphasis=EVIL)
        p["labels"][0] = EVIL
        p["series"][0]["name"] = EVIL
        p["series"][1]["basis"][0] = EVIL
        for width in (900, 318):
            out = _node(tmp_path, [p], width)
            assert out["errors"] == []
            box, legend = out["panels"]["s3_fl"]["box"], out["panels"]["s3_fl"]["legend"]
            for markup in (box, legend):
                assert "<img" not in markup and "<b>" not in markup and "</script" not in markup
                assert 'onerror="' not in markup
            f = _parse(box)
            assert f["aria"] == EVIL
            assert f["bands"][-3]["tip"] == f"{EVIL} → {EVIL}: 400 {EVIL}"
            assert f["nodes"][0][0]["fill"] == BLUE                    # the emphasis is matched as text
            assert _unesc(_spans(legend)[-1]) == EVIL
            assert _unesc(re.search(r"<caption>(.*?)</caption>", f["table"]).group(1)) == f"{EVIL} {EVIL}（{EVIL}）"
            assert _unesc(re.findall(r'<th scope="row">(.*?)</th>', f["table"])[0]) == EVIL
            assert f"300（{_unesc(EVIL)}）" in _unesc(f["table"])

    def test_a_broken_contract_is_refused_per_panel(self, tmp_path):
        def broken(pid, **change):
            q = dict(example(), id=pid)
            q.update(change)
            return q
        neg = broken("b_neg")
        neg["series"] = [dict(s, values=list(s["values"])) for s in neg["series"]]
        neg["series"][0]["values"][0] = -400
        gap = broken("b_gap")
        gap["series"] = [dict(s, values=list(s["values"])) for s in gap["series"]]
        gap["series"][1]["values"][2] = None
        no_dec = broken("b_dec")
        del no_dec["decimals"]
        bad = [neg, gap, no_dec, broken("b_lt", left_totals=[900.0, 600.0, 301.0]),
               broken("b_rt", right_totals=[800.0, 600.0]), broken("b_tot", total=1900.0),
               broken("b_len", labels=["A社", "B社"]), broken("b_d3", decimals=3)]
        out = _node(tmp_path, bad[:4] + [example()] + bad[4:] + [two_by_two()])
        assert len(out["errors"]) == len(bad)
        for q in bad:
            assert sum(f"panel {q['id']} " in e for e in out["errors"]) == 1
            assert out["panels"][q["id"]] == {"box": "", "legend": ""} or not out["panels"][q["id"]].get("box")
        assert len(_parse(out["panels"]["s3_fl"]["box"])["bands"]) == 9
        assert len(_parse(out["panels"]["s3_22"]["box"])["bands"]) == 4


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
    path.write_text(render_html(panels, title="stage 3"), encoding="utf-8")
    page = browser.new_page(viewport={"width": width, "height": 900}, color_scheme=scheme)
    errors, requests = [], []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: requests.append(r.url))
    page.route("**/*", lambda r: r.continue_() if r.request.url.startswith("file:") else r.abort())
    page.goto(path.as_uri())
    page.wait_for_function("typeof SPEC1 !== 'undefined'")
    page.wait_for_timeout(300)
    return page, errors, requests


FLOW_JS = """id => { const box = document.getElementById('fl_' + id), svg = box.querySelector('svg');
  const sec = box.closest('section').getBoundingClientRect(), r = (el) => { const b = el.getBoundingClientRect();
    return { l: b.left, r: b.right, t: b.top, b: b.bottom }; };
  const hid = box.querySelector('.flv'), cs = (el) => getComputedStyle(el);
  const label = (t) => Object.assign(r(t), { side: +t.dataset.side, n: +t.dataset.n, text: t.textContent,
    fill: cs(t).fill, size: parseFloat(cs(t).fontSize) });
  return { svg: r(svg), section: { l: sec.left, r: sec.right, t: sec.top, b: sec.bottom }, box: r(box),
    width: +svg.getAttribute('width'), above: svg.dataset.labels === 'above', aria: svg.getAttribute('aria-label'), role: svg.getAttribute('role'),
    bands: Array.from(svg.querySelectorAll('path.flb')).map(e => Object.assign(r(e), { i: +e.dataset.i, j: +e.dataset.j,
      tip: e.querySelector('title').textContent, opacity: +cs(e).fillOpacity, fill: cs(e).fill })),
    nodes: Array.from(svg.querySelectorAll('rect.flr')).map(e => Object.assign(r(e), { side: +e.dataset.side, n: +e.dataset.n, fill: cs(e).fill })),
    labels: Array.from(svg.querySelectorAll('text[data-side]')).map(label),
    values: Array.from(svg.querySelectorAll('text.flx')).map(t => Object.assign(r(t), { i: +t.dataset.i, j: +t.dataset.j, text: t.textContent })),
    patterns: svg.querySelectorAll('pattern').length,
    hidden: Object.assign(r(hid), { ths: Array.from(hid.querySelectorAll('th')).map(t => t.textContent),
      tds: Array.from(hid.querySelectorAll('tbody td')).map(t => t.textContent), caption: hid.querySelector('caption').textContent }),
    legend: document.getElementById('lg_' + id).innerText, head: (document.getElementById('ft_' + id) || {}).innerText,
    headBottom: document.getElementById('ft_' + id) ? document.getElementById('ft_' + id).getBoundingClientRect().bottom : null,
    styles: document.querySelectorAll('#fl_css').length,
    pageFits: document.documentElement.scrollWidth <= window.innerWidth }; }"""


def _hit(a, b, slack=0.5):
    return a["l"] < b["r"] - slack and b["l"] < a["r"] - slack and a["t"] < b["b"] - slack and b["t"] < a["b"] - slack


def _check_drawing(p, f, width):
    cells = {(i, j): p["series"][j]["values"][i] for i in range(len(p["labels"])) for j in range(len(p["series"]))}
    assert sorted((b["i"], b["j"]) for b in f["bands"]) == sorted(k for k, v in cells.items() if v > 0)
    assert f["role"] == "img" and f["aria"] == p["title"] and f["styles"] == 1 and f["pageFits"]
    assert f["head"] == f"{p['part_of']}（{p['unit']}）" and f["headBottom"] <= f["svg"]["t"] + 0.5
    # the drawing fills the panel's width and never leaves it
    assert f["svg"]["l"] >= f["section"]["l"] + 15 and f["svg"]["r"] <= f["section"]["r"] - 15
    assert f["svg"]["r"] - f["svg"]["l"] == pytest.approx(f["box"]["r"] - f["box"]["l"], abs=1.5)
    left = [n for n in f["nodes"] if n["side"] == 0]
    right = [n for n in f["nodes"] if n["side"] == 1]
    assert len(left) == len(p["labels"]) and len(right) == len(p["series"])
    # one scale: a node's height is its total (a tiny node keeps 2 px)
    scale = max(n["b"] - n["t"] for n in left) / max(p["left_totals"])
    for nodes, totals in ((left, p["left_totals"]), (right, p["right_totals"])):
        for n in nodes:
            assert n["b"] - n["t"] == pytest.approx(max(totals[n["n"]] * scale, 2), abs=0.6)
    for b in f["bands"]:
        assert b["b"] - b["t"] >= 1.1 and b["r"] - b["l"] >= 100          # visible, and the bands keep their room
    # every text is inside the drawing, readable, and on no other label
    texts = f["labels"] + f["values"]
    for t in texts:
        assert t["l"] >= f["svg"]["l"] - 2.5 and t["r"] <= f["svg"]["r"] + 2.5, t
        assert t["t"] >= f["svg"]["t"] - 2 and t["b"] <= f["svg"]["b"] + 2, t
    assert all(t["size"] >= 11 for t in f["labels"])
    for k, a in enumerate(texts):
        for b in texts[k + 1:]:
            assert not _hit(a, b), (a, b)
    # a label never lies on a node; beside the columns it is outside them
    for t in f["labels"]:
        assert not any(_hit(t, n, 1.5) for n in f["nodes"]), t
        own = next(n for n in f["nodes"] if (n["side"], n["n"]) == (t["side"], t["n"]))
        if f["above"]:
            assert t["b"] <= own["t"] + 1
        elif t["side"] == 0:
            assert t["r"] <= own["l"] - 3
        else:
            assert t["l"] >= own["r"] + 3
    totals = {0: p["left_totals"], 1: p["right_totals"]}
    for t in f["labels"]:
        from decimal import ROUND_HALF_UP, Decimal
        want = Decimal(repr(totals[t["side"]][t["n"]])).quantize(Decimal(1).scaleb(-p["decimals"]), ROUND_HALF_UP)
        assert t["text"].replace(",", "").endswith(str(want)), t
    # the whole table as text, hidden from the eye only
    assert f["hidden"]["r"] - f["hidden"]["l"] <= 1.5 and f["hidden"]["b"] - f["hidden"]["t"] <= 1.5
    names = [s["name"] for s in p["series"]]
    assert f["hidden"]["ths"] == names + ["計"] + p["labels"] + ["計"]
    assert len(f["hidden"]["tds"]) == len(p["labels"]) * (len(names) + 1)
    assert p["title"] in f["hidden"]["caption"]
    for note in p["notes"]:
        assert note in f["legend"]


class TestFlowBrowser:

    @pytest.mark.parametrize("width", [900, 390])
    @pytest.mark.parametrize("scheme", ["light", "dark"])
    def test_every_limit_is_drawn_and_readable(self, browser, tmp_path, width, scheme):
        panels = gallery()
        page, errors, requests = _open(browser, tmp_path, panels, width, scheme)
        assert errors == [] and all(u.startswith("file:") for u in requests)
        ink = None
        for p in panels:
            f = page.evaluate(FLOW_JS, p["id"])
            _check_drawing(p, f, width)
            ink = ink or f["labels"][1]["fill"]
            if p["id"] == "s3_long":
                assert any(t["text"].count("…") for t in f["labels"])
                assert all(n in f["legend"] for n in p["labels"] + [s["name"] for s in p["series"]])
                assert f["above"] == (width == 390)
            else:
                assert not f["above"] and not any("…" in t["text"] for t in f["labels"])
                assert f["legend"].split("\n") == p["notes"]
            if p["id"] == "s3_fl":
                by = {(b["i"], b["j"]): b for b in f["bands"]}
                assert by[(0, 0)]["fill"] == "rgb(42, 120, 214)" and by[(1, 0)]["fill"] == "rgb(136, 135, 128)"
                assert by[(0, 0)]["opacity"] > by[(1, 0)]["opacity"] > 0.2
                assert by[(2, 1)]["fill"].startswith("url(") and f["patterns"] == 1
                assert by[(0, 0)]["tip"] == "A社 → 国内: 400 億円"
                assert [n["fill"] for n in f["nodes"] if n["side"] == 0] == ["rgb(42, 120, 214)"] + ["rgb(136, 135, 128)"] * 2
            if p["id"] == "s3_noem":
                assert [n["fill"] for n in f["nodes"] if n["side"] == 0] == \
                    ["rgb(42, 120, 214)", "rgb(235, 104, 52)", "rgb(27, 175, 122)"]
                assert {b["opacity"] for b in f["bands"] if not b["fill"].startswith("url(")} == {0.45}
            if p["id"] == "s3_big":
                assert [t["text"] for t in f["labels"] if t["side"] == 0][0].endswith("2,490,000")
            if p["id"] == "s3_dom":
                assert len(f["bands"]) == 20 and all(b["opacity"] >= 0.45 for b in f["bands"])
        # the text takes the page's text colour of the mode
        assert ink == ("rgb(195, 194, 183)" if scheme == "dark" else "rgb(82, 81, 78)")
        assert page.evaluate("getComputedStyle(document.querySelector('.fl text .flt')).fill") == \
            ("rgb(240, 239, 236)" if scheme == "dark" else "rgb(11, 11, 11)")
        page.close()

    def test_the_drawing_follows_the_panel_width(self, browser, tmp_path):
        panels = [example(), long_names(), eight_by_six()]
        page, errors, _ = _open(browser, tmp_path, panels, 900)
        wide = {p["id"]: page.evaluate(FLOW_JS, p["id"]) for p in panels}
        for w in (390, 320, 1280):
            page.set_viewport_size({"width": w, "height": 900})
            page.wait_for_timeout(250)
            for p in panels:
                f = page.evaluate(FLOW_JS, p["id"])
                _check_drawing(p, f, w)
                assert f["width"] == pytest.approx(f["box"]["r"] - f["box"]["l"], abs=1)
                assert f["width"] != wide[p["id"]]["width"]
                if w != 320:
                    assert f["above"] == (p["id"] == "s3_long" and w == 390)
        assert errors == []
        page.close()

    def test_a_band_shows_its_value_on_hover(self, browser, tmp_path):
        page, errors, _ = _open(browser, tmp_path, [dict(example(), emphasis=None)])
        f = page.evaluate(FLOW_JS, "s3_fl")
        band = next(b for b in f["bands"] if (b["i"], b["j"]) == (0, 0))
        page.mouse.move(band["l"] + 40, band["t"] + 8)
        got = page.evaluate("""() => { const e = document.querySelector('#fl_s3_fl path.flb:hover');
          return e && [e.dataset.i, e.dataset.j, e.querySelector('title').textContent, +getComputedStyle(e).fillOpacity]; }""")
        assert got[:3] == ["0", "0", "A社 → 国内: 400 億円"] and got[3] > 0.45
        # the value printed on the band does not take the pointer away from it
        v = next(t for t in f["values"] if (t["i"], t["j"]) == (0, 0))
        page.mouse.move((v["l"] + v["r"]) / 2, (v["t"] + v["b"]) / 2)
        assert page.evaluate("document.querySelector('#fl_s3_fl path.flb:hover').dataset.j") == "0"
        assert errors == []
        page.close()

    @pytest.mark.parametrize("width", [900, 390])
    def test_markup_in_the_data_is_text_and_a_broken_panel_stops_nothing(self, browser, tmp_path, width):
        evil, bad = example(), dict(example(), id="bad", total=5.0)
        evil.update(title=EVIL, unit=EVIL, notes=[EVIL], part_of=EVIL, emphasis=EVIL, caption=EVIL)
        evil["labels"][0] = EVIL
        evil["series"][0]["name"] = EVIL
        evil["series"][1]["basis"][0] = EVIL
        page, errors, _ = _open(browser, tmp_path, [bad, evil, donut(), heatmap(), two_by_two(), old_panels()[0]], width)
        assert len(errors) == 1 and "panel bad" in errors[0]
        assert page.evaluate("window.__x") is None
        assert page.evaluate("document.querySelectorAll('section img, section b, section script').length") == 0
        f = page.evaluate(FLOW_JS, "s3_fl")
        assert f["aria"] == EVIL and f["head"] == f"{EVIL}（{EVIL}）" and f["pageFits"]
        assert f["legend"].split("\n")[-1] == EVIL and EVIL in f["hidden"]["ths"] and EVIL in f["hidden"]["caption"]
        assert next(b for b in f["bands"] if (b["i"], b["j"]) == (0, 0))["tip"] == f"{EVIL} → {EVIL}: 400 {EVIL}"
        assert f"300（{EVIL}）" in f["hidden"]["tds"]
        # the long name is cut on the drawing and whole in the legend box
        assert any(t["text"].endswith("…900") or "…" in t["text"] for t in f["labels"]) and f"{EVIL} 900" in f["legend"]
        for t in f["labels"]:
            assert t["l"] >= f["svg"]["l"] - 2.5 and t["r"] <= f["svg"]["r"] + 2.5
        assert page.evaluate("document.getElementById('fl_bad').innerHTML") == ""
        assert len(page.evaluate(FLOW_JS, "s3_22")["bands"]) == 4
        # the forms of the earlier stages are drawn next to it as before
        assert page.evaluate("document.querySelectorAll('#hm_s2_hm td.hmv').length") == 6
        page.wait_for_timeout(1100)
        for cid in ("s1_d", "o_b"):
            assert page.evaluate("""id => { const cv = document.getElementById('cv_' + id);
              const px = cv.getContext('2d').getImageData(0, 0, cv.width, cv.height).data;
              let n = 0; for (let i = 3; i < px.length; i += 4) if (px[i]) n++; return n; }""", cid) > 1000
        page.close()


# --------------------------------------------------------------------------
# review findings: a band's number stays inside its band; a name that is one
# long word never widens the page
# --------------------------------------------------------------------------

LONG_WORD = "Supercalifragilisticexpialidocious_International_Holdings_Corporation_Limited"


def steep():
    """3 entities x 6 parts, two decimals, values around 1,250,000.25: thick
    bands that climb or fall steeply, with long numbers."""
    rows = [[1250000.25, 2600000.5, 310000.75, 905000.25, 120000.5, 1480000.25],
            [2600000.5, 150000.25, 1900000.75, 420000.5, 1250000.25, 60000.75],
            [480000.25, 990000.5, 75000.25, 1700000.75, 640000.5, 1250000.25]]
    return make("s3_steep", ["A社", "B社", "C社"], [f"P{j}" for j in range(6)], rows, decimals=2, unit="千円")


def random_panels(seed, count):
    import random
    rnd = random.Random(seed)
    out = []
    for k in range(count):
        n, m, d = rnd.randint(2, 8), rnd.randint(2, 6), rnd.choice([0, 0, 1, 2])
        top = rnd.choice([90, 4000, 1250000, 26000000])
        rows = [[round(rnd.choice([0, 1, 1, 1]) * top * rnd.random() ** rnd.choice([1, 3]), d) for _ in range(m)]
                for _ in range(n)]
        for i in range(n):                                    # no empty node
            rows[i][i % m] = rows[i][i % m] or round(top / 3, d)
        for j in range(m):
            rows[j % n][j] = rows[j % n][j] or round(top / 5, d)
        out.append(make(f"s3_r{seed}_{k}", [f"企業{i + 1}" for i in range(n)], [f"区分{j + 1}" for j in range(m)],
                        rows, decimals=d, emphasis=rnd.choice([None, "企業2"])))
    return out


VALUES_IN_BANDS_JS = """id => { const svg = document.querySelector('#fl_' + id + ' svg'), o = svg.getBoundingClientRect();
  const k = svg.viewBox.baseVal.width / o.width, out = [];
  svg.querySelectorAll('text.flx').forEach(t => {
    const b = t.getBoundingClientRect(), path = svg.querySelector('path.flb[data-i="' + t.dataset.i + '"][data-j="' + t.dataset.j + '"]');
    // the digits' ink: the text's width, 4.5 px above and below its middle line
    const cy = (b.top + b.bottom) / 2, pts = [];
    for (const x of [b.left, (b.left + b.right) / 2, b.right]) for (const y of [cy - 4.5, cy, cy + 4.5]) pts.push([x, y]);
    const inside = pts.map(([x, y]) => { const q = svg.createSVGPoint(); q.x = (x - o.left) * k; q.y = (y - o.top) * k; return path.isPointInFill(q); });
    out.push({ i: +t.dataset.i, j: +t.dataset.j, text: t.textContent, inside, w: b.right - b.left });
  });
  return out; }"""


class TestBandNumbersStayInsideTheirBand:

    def test_a_steep_band_prints_no_number_that_would_leave_it(self, tmp_path):
        p = steep()
        out = _node(tmp_path, [p], 318)
        f = _parse(out["panels"]["s3_steep"]["box"])
        by = {(b["i"], b["j"]): b for b in f["bands"]}
        assert len(by) == 18 and out["errors"] == []
        printed = 0
        for (i, j), b in by.items():
            t = b["l"][1] - b["l"][0]
            mid0, mid1 = sum(b["l"]) / 2, sum(b["r"]) / 2
            v = f["values"].get((i, j))
            if v is None:
                continue
            printed += 1
            # the centre line under the text moves less than the room the band leaves
            assert t >= 14 and min(mid0, mid1) - 0.2 <= v["y"] <= max(mid0, mid1) + 0.2
            assert abs(v["y"] - mid0) <= (t - 14) / 2 + 0.2
        # a thick band that leaves its node steeply has no number (tooltip and table keep it)
        thick = {k: abs(sum(b["r"]) / 2 - sum(b["l"]) / 2) for k, b in by.items() if b["l"][1] - b["l"][0] >= 14}
        dropped = {k for k in thick if k not in f["values"]}
        assert printed and dropped and min(thick[k] for k in dropped) > max([thick[k] for k in f["values"]] + [0]) * 0.5
        assert "2,600,000.50" in f["table"] and any("2,600,000.50" in b["tip"] for b in by.values())
        # a level band keeps its number where it always was: the middle of its left end
        e = _parse(_node(tmp_path, [two_by_two()], 640)["panels"]["s3_22"]["box"])
        b = next(b for b in e["bands"] if (b["i"], b["j"]) == (0, 0))
        assert e["values"][(0, 0)]["y"] == pytest.approx(sum(b["l"]) / 2, abs=1.0)
        assert len(e["values"]) == 4

    @pytest.mark.parametrize("width", [900, 390])
    def test_every_printed_number_lies_inside_its_band(self, browser, tmp_path, width):
        panels = [steep()] + random_panels(7, 30) + gallery()
        page, errors, _ = _open(browser, tmp_path, panels, width)
        assert errors == []
        printed = 0
        for p in panels:
            for v in page.evaluate(VALUES_IN_BANDS_JS, p["id"]):
                assert all(v["inside"]), (p["id"], v)
                printed += 1
        assert printed >= (150 if width == 900 else 60)          # (the check is not empty)
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        page.close()


class TestALongWordNeverWidensThePage:

    @pytest.mark.parametrize("width", [390, 430, 900])
    def test_flow(self, browser, tmp_path, width):
        p = make("s3_word", [LONG_WORD, "B社"], ["国内", "海外"], [[70, 30], [20, 40]])
        q = make("s3_word2", ["A社", "B社"], [LONG_WORD, "海外"], [[70, 30], [20, 40]])
        page, errors, _ = _open(browser, tmp_path, [p, q], width)
        assert errors == []
        assert page.evaluate("document.documentElement.scrollWidth") <= width
        for pid in ("s3_word", "s3_word2"):
            f = page.evaluate(FLOW_JS, pid)
            assert f["pageFits"] and any("…" in t["text"] for t in f["labels"])
            # the full name is in the legend box, whole (broken over lines), inside the panel
            assert LONG_WORD + " " in f["legend"].replace("\n", "")
            box = page.evaluate("""id => Array.from(document.getElementById('lg_' + id).children).map(e => {
              const b = e.getBoundingClientRect(); return [b.left, b.right]; })""", pid)
            assert all(l >= f["section"]["l"] and r <= f["section"]["r"] - 15 for l, r in box)
        page.close()

    def test_the_other_new_forms_that_list_full_names(self, browser, tmp_path):
        T1 = importlib.import_module("deep_research_tool.tests.test_chart_stage1_html")
        T2 = importlib.import_module("deep_research_tool.tests.test_chart_stage2_html")
        sl, rg, sc = T1.slope(), T1.ridge(), T2.scatter()
        sl["series"][0]["name"] = rg["series"][0]["name"] = LONG_WORD
        sc["labels"][0] = LONG_WORD
        sc["emphasis"] = None
        page, errors, _ = _open(browser, tmp_path, [sl, rg, sc], 390)
        page.wait_for_timeout(1300)
        assert errors == []
        for p in (sl, rg, sc):
            legend = page.evaluate("id => document.getElementById('lg_' + id).innerText", p["id"])
            assert LONG_WORD in legend.replace("\n", ""), p["id"]
        assert page.evaluate("document.documentElement.scrollWidth") <= 390
        page.close()
