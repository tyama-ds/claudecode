"""
Charts, stage 4b — the HTML side (enhanced only): area (the parts of one
whole over the periods, stacked) and spread (what different sources say about
the same number: one row per item, one dot per source). The panels are built
by hand from the renderer contract.
- a page without a new-form panel is the page it always was (same bytes);
  the panels of the earlier stages keep their spec and markup
- SPEC1 carries what the spec decided (totals / part_of / decimals / y_max;
  chosen / x_range / row_kind; notes); no "<" from the data reaches the script
- under node (when installed): the chart configs (stacked scale from 0 to
  y_max, colours, stripes, tooltips; the row axis, dots in value order, the
  hollow rule), the legends, the hidden tables, rounding, escaping, broken
  contracts
- in a browser (when Playwright + Chromium are installed): drawn offline
  without a console error at 900 px and 390 px in light and dark mode;
  measured from the chart objects over a seeded random set: a band is as
  thick as its value and the stack ends at the total, a dot stands at
  (value, row), no label box on another, the hidden tables are the data, the
  page never scrolls sideways (also with one long word)
- spread, sources that nearly agree: the dots stand in lanes by the PNG's
  rule (none on another, each inside its row's band, the chosen one on the
  row's line), the row and the canvas grow with the lanes, every number is
  nearest its own dot; area: the period texts never touch at 390 / 520 /
  900 px, the first and the last period are kept (boxes measured in the page)
No paid API, no network.
"""

import html as html_lib
import importlib
import json
import os
import random
import re
import shutil
import subprocess
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pytest

from deep_research_tool.chartkit import render_html

RH = importlib.import_module("deep_research_tool.chartkit.render_html")
HERE = Path(RH.__file__).resolve().parent
PRELUDE = HERE / "prelude.js"
FORMS_JS = HERE / "prelude_forms.js"

AREA_SUM_NOTE = "積み上げた高さは、図に描いた内訳の合計です（出典に内訳のある項目のみ）"
AREA_PARTIAL_NOTE = "内訳の合計は、全体の値より小さい期があります"
HATCH_NOTE = "斜線＝換算・二次の値"
SPREAD_NOTE = "点は出典ごとの値です。平均や中央値などは計算していません（出典によって定義や範囲が異なる場合があります）"
SPREAD_CHOSEN_NOTE = "二重丸＝本文と他の図で使っている値"
NOTE_STRIPE = "斜線＝換算・導出・推定・二次"
NOTE_HOLLOW = "白抜き＝換算・導出・推定・二次"
NOTE_FORECAST = "破線・白抜き＝予測値"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GREY = "#888780"
SURFACE = {"light": "#fcfcfb", "dark": "#1a1a19"}
ALPHA = 0.45                          # (the fill of a band)
DOT, RING = 5, 3.5                    # (a dot's radius; the ring stands 3.5 px outside it)
LANE_GAP = 1.5                        # (the px kept between two dots of a row)
ROW, HEAD = 54, 18                    # (a row's least height; the line of its name above it on a narrow chart)
AREA_TICK_GAP = 6                     # (the px kept between two period texts under an area)
EVIL = '</script><img src=x onerror="window.__x=1">\'"&<b>'
LONG_WORD = "Supercalifragilisticexpialidocious_International_Holdings_Corporation_Limited"


def fixed(v, d):
    """The number text of the page: d decimals, half away from zero on the
    shortest decimal form, thousands separators, never "-0"."""
    q = Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    if q == 0:
        q = abs(q)
    return f"{q:,.{d}f}"


def _rgb(hex_color):
    return [int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]


def _tint(hex_color, alpha):
    return "rgba(%d,%d,%d,%s)" % (*_rgb(hex_color), alpha)


def quarters(n, start=2019):
    labels = [f"{start + k // 4}Q{k % 4 + 1}" for k in range(n)]
    return labels, [start + k // 4 + (k % 4) / 4 for k in range(n)]


def years(n, start=2021):
    return [str(start + k) for k in range(n)], [float(start + k) for k in range(n)]


def area(pid, labels, x, parts, *, basis=None, unit="億円", part_of="A社 売上高", decimals=0, notes=None,
         title="A社の地域別売上高（億円）"):
    """An area panel as the spec writes it: the parts in the order given (the
    spec sorts them by the last value), totals = the sums, y_max = the largest
    total x 1.08, notes[0] says what the height is."""
    n = len(labels)
    totals = [float(sum(vals[j] for _, vals in parts)) for j in range(n)]
    hatch = any(b != "公表" for bs in (basis or {}).values() for b in bs)
    return {"id": pid, "form": "area", "title": title, "unit": unit, "caption": "c", "judgment": "j",
            "labels": list(labels), "x": list(x), "part_of": part_of, "decimals": decimals, "totals": totals,
            "y_max": max(totals) * 1.08,
            "notes": [AREA_SUM_NOTE] + ([HATCH_NOTE] if hatch else []) + list(notes or []),
            "series": [{"name": name, "role": "context", "values": list(vals),
                        "basis": list((basis or {}).get(name) or ["公表"] * n), "sources": [None] * n}
                       for name, vals in parts]}


def area_example():
    """The contract's example."""
    return {"id": "s5_ar", "form": "area", "title": "A社の地域別売上高（億円）", "unit": "億円", "caption": "c", "judgment": "j",
            "labels": ["2021", "2022", "2023", "2024"], "x": [2021.0, 2022.0, 2023.0, 2024.0], "part_of": "A社 売上高",
            "decimals": 0, "totals": [700.0, 760.0, 820.0, 900.0], "y_max": 972.0, "notes": [AREA_SUM_NOTE],
            "series": [{"name": "国内", "role": "context", "values": [400, 410, 400, 400], "basis": ["公表"] * 4, "sources": [None] * 4},
                       {"name": "北米", "role": "context", "values": [200, 230, 270, 300],
                        "basis": ["公表", "公表", "公表", "二次"], "sources": [None] * 4},
                       {"name": "欧州", "role": "context", "values": [100, 120, 150, 200], "basis": ["公表"] * 4, "sources": [None] * 4}]}


def area2x3():
    labels, x = years(3, 2022)
    return area("ar2", labels, x, [("国内", [620, 640, 655]), ("海外", [310, 350, 420])])


def area6x24(pid="ar6", seed=5):
    rnd = random.Random(seed)
    labels, x = quarters(24)
    names = ["日本", "北米", "欧州", "中国", "アジア（中国除く）", "その他地域"]
    parts = []
    for k, name in enumerate(names):
        v, vals = 400.0 / (k + 1), []
        for _ in range(24):
            v = max(5.0, v * (1 + rnd.uniform(-0.08, 0.12)))
            vals.append(round(v, 1))
        parts.append((name, vals))
    parts.sort(key=lambda q: -q[1][-1])
    return area(pid, labels, x, parts, decimals=1, part_of="A社 四半期売上高")


def area_dominant():
    labels, x = years(5, 2020)
    return area("ardom", labels, x, [("国内", [9800, 9900, 10100, 10400, 10900]), ("北米", [40, 45, 52, 60, 71]),
                                     ("欧州", [30, 28, 35, 41, 44]), ("アジア", [12, 15, 14, 20, 25]),
                                     ("中南米", [8, 9, 9, 10, 12]), ("その他", [3, 2, 4, 4, 5])], part_of="B社 売上高")


def area_zero():
    """A part that is 0 at some periods (the first two, and one in the middle)."""
    labels, x = years(6, 2019)
    return area("arzero", labels, x, [("既存事業", [500, 520, 510, 530, 540, 560]), ("新規事業", [0, 0, 40, 90, 150, 210]),
                                      ("受託", [60, 50, 0, 45, 55, 70])], part_of="C社 売上高")


def area_long():
    labels, x = years(4)
    return area("arlong", labels, x, [("国内向け産業用ロボット・自動化システム事業", [400, 410, 400, 420]),
                                      ("North America Enterprise Cloud Services", [200, 230, 270, 300]),
                                      ("欧州・中東・アフリカ（EMEA）向けライセンス", [100, 120, 150, 200]),
                                      ("短", [80, 85, 90, 95])])


def area_large():
    labels, x = years(4)
    return area("arbig", labels, x, [("国内", [1234567890, 1300000000, 1280000000, 1345678901]),
                                     ("海外", [234567890, 300000000, 480000000, 545678901.5])],
                unit="円", part_of="D社 売上高", decimals=1)


def area_basis():
    """Values that are not 公表: at the first period, in the middle, at the last period."""
    labels, x = years(6, 2019)
    return area("arbasis", labels, x, [("国内", [400, 410, 400, 420, 430, 450]), ("北米", [200, 230, 270, 300, 310, 330]),
                                       ("欧州", [100, 120, 150, 200, 190, 210])],
                basis={"国内": ["換算", "公表", "公表", "公表", "公表", "公表"], "北米": ["公表", "公表", "二次", "二次", "公表", "公表"],
                       "欧州": ["公表", "公表", "公表", "公表", "公表", "二次"]})


def area_small():
    """Small numbers with two decimals (and a value that rounds half away from zero)."""
    labels, x = years(3)
    return area("arsmall", labels, x, [("甲", [0.125, 0.135, 1.005]), ("乙", [0.005, 0.115, 0.004])], unit="兆円",
                decimals=2, part_of="E社 受注高")


def area_gallery():
    return [area_example(), area2x3(), area6x24(), area_dominant(), area_zero(), area_long(), area_large(), area_basis(),
            area_small()]


def scatter_range(values, pad=0.08):
    """The scatter range rule of the spec."""
    lo, hi = min(values), max(values)
    if 0 <= lo <= 0.2 * hi:
        return [0.0, float(f"{hi + pad * hi:.6g}")]
    span = (hi - lo) or abs(hi) or 1
    return [float(f"{lo - pad * span:.6g}"), float(f"{hi + pad * span:.6g}")]


def spread(pid, labels, sources, chosen, *, unit="万台", decimals=0, basis=None, forecast=None, row_kind="entity",
           notes=None, title="各社の出荷台数 2024（万台）"):
    """A spread panel as the spec writes it: one series per source (values
    None where the source has no value for the row)."""
    n = len(labels)
    dots = [v for _, vals in sources for v in vals if v is not None]
    series = []
    for name, vals in sources:
        bs = (basis or {}).get(name) or ["公表"] * n
        fs = (forecast or {}).get(name) or [False] * n
        series.append({"name": name, "role": "context", "values": list(vals),
                       "basis": [None if v is None else b for v, b in zip(vals, bs)],
                       "sources": [None if v is None else {"forecast": bool(f)} for v, f in zip(vals, fs)]})
    return {"id": pid, "form": "spread", "title": title, "unit": unit, "caption": "c", "judgment": "j",
            "labels": list(labels), "row_kind": row_kind, "chosen": list(chosen), "x_range": scatter_range(dots),
            "decimals": decimals, "notes": [SPREAD_NOTE, SPREAD_CHOSEN_NOTE] + list(notes or []), "series": series}


def spread_example():
    """The contract's example."""
    return {"id": "s5_sp", "form": "spread", "title": "世界のEV販売台数の予測（万台）", "unit": "万台", "caption": "c",
            "judgment": "j", "labels": ["2025", "2030", "2035"], "row_kind": "period", "chosen": [0, 0, 1],
            "x_range": [1200.0, 6500.0], "decimals": 0, "notes": [SPREAD_NOTE, SPREAD_CHOSEN_NOTE],
            "series": [{"name": "IEA", "role": "context", "values": [1700, 4000, None], "basis": ["公表", "公表", None],
                        "sources": [{"forecast": True}, {"forecast": True}, None]},
                       {"name": "調査会社A", "role": "context", "values": [1500, 3600, 6000], "basis": ["公表"] * 3,
                        "sources": [{"forecast": True}] * 3},
                       {"name": "example.org", "role": "context", "values": [1900, None, 5200], "basis": ["二次", None, "二次"],
                        "sources": [{"forecast": True}, None, {"forecast": True}]}]}


def spread1():
    return spread("sp1", ["世界市場 2030"], [("調査会社A", [5200]), ("調査会社B", [4750])], [1], unit="億ドル",
                  title="世界市場規模の予測（億ドル）", forecast={"調査会社A": [True], "調査会社B": [True]})


def spread8x6(pid="sp8", seed=11):
    rnd = random.Random(seed)
    names = ["会社四季報", "有価証券報告書", "調査会社A", "調査会社B", "業界団体統計", "example.org"]
    labels = [f"{c}社" for c in "ABCDEFGH"]
    cols = [[None] * 8 for _ in names]
    for i in range(8):
        base = rnd.uniform(40, 400)
        ks = [k for k in range(6) if k < 2 or rnd.random() < 0.6]
        for k in ks:
            cols[k][i] = round(base * (1 + rnd.uniform(-0.15, 0.15)), 1)
    chosen = [min(k for k in range(6) if cols[k][i] is not None) for i in range(8)]
    return spread(pid, labels, list(zip(names, cols)), chosen, decimals=1,
                  basis={"example.org": ["二次"] * 8, "調査会社B": ["推定"] * 8})


def spread_coincide():
    """Dots on each other: two, three and six sources with the same value, two near values."""
    names = ["出典A", "出典B", "出典C", "出典D", "出典E", "出典F"]
    rows = [[120, 120, None, None, None, None], [200, 200, 200, None, 310, None], [150, 150, 150, 150, 150, 150],
            [100, 101, None, 260, None, 262], [300, None, 300, 90, None, None]]
    cols = [[r[k] for r in rows] for k in range(6)]
    return spread("spco", ["甲社", "乙社", "丙社", "丁社", "戊社"], list(zip(names, cols)), [0, 1, 3, 5, 2],
                  basis={"出典B": ["公表", "推定", "公表", "公表", "公表"]})


def spread_single():
    """Rows with a single source among rows with several."""
    return spread("spsingle", ["2023", "2024", "2025", "2026", "2027"],
                  [("白書", [310, 330, 352, 371, 395]), ("調査会社A", [None, 340, None, 402, None]),
                   ("調査会社B", [None, None, None, 366, 430])], [0, 0, 0, 0, 0], row_kind="period", unit="億円",
                  title="国内市場規模（億円）", forecast={"白書": [False, False, True, True, True],
                                                 "調査会社A": [False, False, True, True, True],
                                                 "調査会社B": [False, False, True, True, True]})


def spread_long():
    return spread("splong", ["株式会社グローバル・ホールディングス・ジャパン", "Very Long Company Name International Inc.", "短", "中くらいの名前の会社"],
                  [("経済産業省 生産動態統計調査 年報（確報）", [820, 410, 95, 300]),
                   ("Global Market Insights Annual Outlook Report 2025", [790, None, 102, 322]),
                   ("research.very-long-subdomain.example-institute.org", [None, 455, 99, None]),
                   ("四季報", [805, 430, None, 310])], [0, 3, 1, 0])


def spread_negative():
    return spread("spneg", ["A社", "B社", "C社", "D社"],
                  [("決算短信", [-12.5, 3.2, -0.4, 8.0]), ("調査会社A", [-10.0, 2.8, 0.6, None]), ("調査会社B", [-14.2, None, -0.004, 7.1])],
                  [0, 0, 0, 0], unit="%", decimals=1, title="営業利益率の見通し（%）")


def spread_range():
    """Values spanning 1 : 1000."""
    return spread("sprange", ["大手", "中堅", "中小", "零細"],
                  [("統計A", [52000, 4100, 380, 52]), ("統計B", [48500, 3650, 410, 55]), ("推計C", [50200, None, 395, 61.5])],
                  [0, 0, 1, 0], unit="百万円", decimals=1, basis={"推計C": ["推定"] * 4}, title="規模別の平均売上高（百万円）")


def spread_nochosen():
    """A row whose chosen source was left out (None), and 2 sources only."""
    return spread("spnone", ["2025", "2030"], [("調査会社A", [1500, 3600]), ("調査会社B", [1900, 4400])], [None, 1],
                  row_kind="period", notes=["単位を換算できない値 1 件は描いていません"])


def spread_gallery():
    return [spread_example(), spread1(), spread8x6(), spread_coincide(), spread_single(), spread_long(), spread_negative(),
            spread_range(), spread_nochosen()]


def old_panels():
    bar = {"id": "o_b", "form": "bar", "title": "売上 <b>", "unit": "億円", "caption": "c", "judgment": "j",
           "labels": ["A", "B", "C"],
           "series": [{"name": "s", "role": "emphasis", "values": [10, 12, 15], "basis": ["公表"] * 3,
                       "sources": [{"forecast": False}] * 3}]}
    line = {"id": "o_l", "form": "line_xy", "title": "推移", "unit": "%", "caption": "c", "judgment": "j",
            "series": [{"name": "s", "role": "emphasis", "basis": ["公表", "二次", "公表"],
                        "values": [{"x": 2020, "y": 1.0}, {"x": 2021, "y": 2.0}, {"x": 2022, "y": 3.5}],
                        "sources": [{"forecast": False}] * 3}]}
    return [bar, line]


def scatter():
    ser = lambda name, vals: {"name": name, "role": "context", "values": vals, "basis": ["公表"] * 4,
                              "sources": [{"forecast": False}] * 4}
    return {"id": "s2_sc", "form": "scatter", "title": "売上高と営業利益率（2024年）", "unit": "%", "caption": "c",
            "judgment": "j", "labels": ["A社", "B社", "C社", "D社"], "x_title": "売上高 2024",
            "y_title": "営業利益率 2024", "x_unit": "億円", "y_unit": "%", "x_range": [0.0, 1296.0],
            "y_range": [0.0, 16.2], "emphasis": "A社", "notes": [],
            "series": [ser("売上高 2024", [1200, 800, 450, 300]), ser("営業利益率 2024", [12.5, 8.0, 15.0, 5.5])]}


def line_period():
    labels, x = quarters(8, 2023)
    ser = lambda name, vals, role: {"name": name, "role": role, "values": vals, "basis": ["公表"] * 8,
                                    "sources": [{"forecast": False}] * 8}
    return {"id": "s1_lp", "form": "line_period", "title": "四半期売上高（億円）", "unit": "億円", "caption": "c",
            "judgment": "j", "labels": labels, "x": x, "notes": [],
            "series": [ser("A社", [10, 12, 11, 14, 15, 17, 16, 19], "emphasis"),
                       ser("B社", [9, 9.5, 10, 10.5, 12, 11, 13, 13.5], "context")]}


def _spec1(page):
    m = re.search(r"^const SPEC1 = (.*);$", page, re.M)
    return json.loads(m.group(1)) if m else None


def tone(hex_color, scheme="light"):
    """The text colour of a band's label: the band's hue, darkened (dark mode:
    lightened) in 5 % steps until its contrast on the panel is 4.5 : 1."""
    def lum(c):
        r, g, b = [v / 255 / 12.92 if v / 255 <= 0.03928 else ((v / 255 + 0.055) / 1.055) ** 2.4 for v in c]
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    rgb, back = _rgb(hex_color), lum(_rgb(SURFACE[scheme]))
    for k in range(21):
        c = [int(v + (255 - v) * 0.05 * k + 0.5) if scheme == "dark" else int(v * (1 - 0.05 * k) + 0.5) for v in rgb]
        if (max(lum(c), back) + 0.05) / (min(lum(c), back) + 0.05) >= 4.5:
            return c
    raise AssertionError("no tone")


def contrast(c, back):
    def lum(c):
        r, g, b = [v / 255 / 12.92 if v / 255 <= 0.03928 else ((v / 255 + 0.055) / 1.055) ** 2.4 for v in c]
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    a, b = lum(c), lum(back)
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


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
        for word in ("SPEC1", "renderPanel1", "areaBands", "spreadMarks", "s5_css", "STAGE5_CSS"):
            assert word not in page

    def test_the_form_lists(self):
        assert RH._STAGE5_FORMS == ("area", "spread")
        assert RH._NEW_FORMS == (RH._STAGE1_FORMS + RH._STAGE2_FORMS + RH._STAGE3_FORMS + RH._STAGE4_FORMS
                                 + RH._STAGE5_FORMS)
        assert RH._STAGE1_FORMS == ("donut", "slope", "ridge", "line_period")
        assert RH._STAGE2_FORMS == ("scatter", "heatmap") and RH._STAGE3_FORMS == ("flow",)
        assert RH._STAGE4_FORMS == ("bubble", "rank")

    def test_earlier_panels_keep_their_spec_and_markup(self):
        # a stage-5 key on a panel of another form is not passed on
        extra = dict(totals=[1.0], part_of="x", chosen=[0], row_kind="entity", y_max=9.0, decimals=1)
        assert RH._spec_json_stage1([dict(scatter(), **extra)]) == RH._spec_json_stage1([scatter()])
        assert RH._spec_json_stage1([dict(line_period(), **extra)]) == RH._spec_json_stage1([line_period()])
        assert set(json.loads(RH._spec_json_stage1([line_period()]))[0]) == \
            {"id", "form", "title", "labels", "series", "unit", "notes", "x"}
        assert RH.panel_html(dict(scatter(), **extra)) == RH.panel_html(scatter())
        old = old_panels()
        page = render_html(old + [scatter(), area_example(), line_period(), spread_example()], title="t")
        assert f"<script>const SPEC = {RH._spec_json(old)};\n" in page
        for p in old + [scatter(), line_period()]:
            assert RH.panel_html(p) in page
        assert page.index(PRELUDE.read_text(encoding="utf-8")) < page.index("const SPEC1 = ")
        assert page.rstrip().endswith(FORMS_JS.read_text(encoding="utf-8").rstrip() + "\n</script>\n</body>\n</html>")
        assert [p["id"] for p in _spec1(page)] == ["s2_sc", "s5_ar", "s1_lp", "s5_sp"]

    def test_spec1_carries_what_the_spec_decided(self):
        ar, sp = _spec1(render_html([area_example(), spread_example()], title="t"))
        assert ar["form"] == "area" and ar["labels"] == ["2021", "2022", "2023", "2024"]
        assert ar["x"] == [2021.0, 2022.0, 2023.0, 2024.0] and ar["totals"] == [700.0, 760.0, 820.0, 900.0]
        assert (ar["part_of"], ar["unit"], ar["decimals"], ar["y_max"]) == ("A社 売上高", "億円", 0, 972.0)
        assert ar["notes"] == [AREA_SUM_NOTE]
        assert [s["name"] for s in ar["series"]] == ["国内", "北米", "欧州"]
        assert [s["values"] for s in ar["series"]] == [[400, 410, 400, 400], [200, 230, 270, 300], [100, 120, 150, 200]]
        assert ar["series"][1]["basis"] == ["公表", "公表", "公表", "二次"]
        assert sp["form"] == "spread" and sp["labels"] == ["2025", "2030", "2035"] and sp["chosen"] == [0, 0, 1]
        assert (sp["x_range"], sp["decimals"], sp["row_kind"], sp["unit"]) == ([1200.0, 6500.0], 0, "period", "万台")
        assert sp["notes"] == [SPREAD_NOTE, SPREAD_CHOSEN_NOTE]
        assert [s["name"] for s in sp["series"]] == ["IEA", "調査会社A", "example.org"]
        assert [s["values"] for s in sp["series"]] == [[1700, 4000, None], [1500, 3600, 6000], [1900, None, 5200]]
        assert sp["series"][2]["basis"] == ["二次", None, "二次"]
        # a forecast flag per value, from the sources (a gap has none)
        assert [s["forecast"] for s in sp["series"]] == [[True, True, False], [True, True, True], [True, False, True]]
        assert all(s["forecast"] == [False] * 4 for s in ar["series"])
        for q in (ar, sp):
            for s in q["series"]:
                assert set(s) == {"name", "role", "values", "basis", "forecast"}
            assert not {"caption", "judgment", "highlight", "sources", "v_range", "size_range", "n"} & set(q)
        assert "y_max" not in sp and "x_range" not in ar and "chosen" not in ar and "totals" not in sp

    def test_panel_markup(self):
        h = RH.panel_html(area_example())
        assert h.startswith('<section class="panel"><p class="lb">A社の地域別売上高（億円）</p><div class="lg" id="lg_s5_ar"></div>')
        # what the bands add up to is page text with the unit, above the plot
        assert re.search(r'<p id="at_s5_ar" style="[^"]*overflow-wrap:anywhere[^"]*">A社 売上高（億円）</p>'
                         r'<div style="position:relative;width:100%;height:300px">'
                         r'<canvas id="cv_s5_ar" role="img" aria-label="A社の地域別売上高（億円）"></canvas></div>'
                         r'<div id="rt_s5_ar" style="position:relative"></div><p class="cap">c</p><p class="jd">j</p></section>$', h)
        assert "height:300px" in RH.panel_html(dict(area_example(), height=120))       # never squeezed
        assert "height:500px" in RH.panel_html(dict(area_example(), height="500px"))
        assert ">（億円）</p>" in RH.panel_html(dict(area_example(), part_of=None))
        assert 'id="at_' not in RH.panel_html(dict(area_example(), part_of=None, unit=""))
        s = RH.panel_html(spread_example())
        assert re.search(r'<div class="lg" id="lg_s5_sp"></div><div style="position:relative;width:100%;height:226px">'
                         r'<canvas id="cv_s5_sp" role="img" aria-label="世界のEV販売台数の予測（万台）"></canvas></div>'
                         r'<p id="xt_s5_sp" style="[^"]*text-align:right">万台</p>'
                         r'<div id="rt_s5_sp" style="position:relative"></div><p class="cap">c</p>', s)
        # a row per item: the more rows, the taller; one row keeps a least height
        assert "height:496px" in RH.panel_html(spread8x6()) and "height:496px" in RH.panel_html(dict(spread8x6(), height=100))
        assert "height:150px" in RH.panel_html(spread1()) and "height:600px" in RH.panel_html(dict(spread1(), height=600))
        assert 'id="xt_' not in RH.panel_html(dict(spread_example(), unit=None))

    def test_no_markup_from_the_data_reaches_the_page(self):
        a, s = _evil_panels()
        page = render_html([a, s], title=EVIL, subtitle=EVIL)
        line = next(ln for ln in page.splitlines() if ln.startswith("const SPEC1 = "))
        assert "<" not in line
        got = _spec1(page)
        assert got[0]["part_of"] == EVIL and got[0]["notes"] == [EVIL, "<!-- n -->"] and got[0]["labels"][0] == EVIL
        assert got[0]["series"][0]["name"] == EVIL and got[0]["unit"] == EVIL
        assert got[1]["series"][0]["name"] == EVIL and got[1]["unit"] == EVIL and got[1]["labels"][0] == EVIL
        assert page.count("</script>") == 2 and "<img" not in page and "<b>" not in page
        assert 'onerror="' not in page

    def test_unknown_forms_are_still_refused(self):
        for form in ("areas", "stacked_area", "dotplot", "spreads", "range"):
            with pytest.raises(ValueError, match="描画できません"):
                render_html([dict(area_example(), form=form)], title="t")

    def test_offline_and_small(self):
        page = render_html(old_panels() + area_gallery() + spread_gallery(), title="t")
        assert len(page.encode("utf-8")) < 1_000_000
        assert not re.search(r"""(?:src|href)\s*=\s*["']https?://""", page)
        js = FORMS_JS.read_text(encoding="utf-8")
        assert "</script" not in js and "<!--" not in js and "fetch(" not in js and "import" not in js
        # the note words come from the panel, never from this script
        for words in ("積み上げた高さ", "内訳の合計", "平均や中央値", "二重丸", "本文と他の図", "出典ごとの値"):
            assert words not in js

    def test_sections_group_the_new_panels_too(self):
        page = render_html(old_panels() + [area_example(), spread_example()], title="t",
                           sections=[{"title": "第1章", "panel_ids": ["o_b", "s5_sp"]},
                                     {"title": "第2章", "panel_ids": ["s5_ar"]}])
        assert page.index('id="cv_s5_sp"') < page.index("第2章") < page.index('id="cv_s5_ar"')
        assert 'id="cv_o_l"' not in page


def _evil_panels():
    a, s = area_example(), spread_example()
    a.update(title=EVIL, caption=EVIL, judgment=EVIL, notes=[EVIL, "<!-- n -->"], unit=EVIL, part_of=EVIL)
    a["labels"][0] = EVIL
    a["series"][0]["name"] = EVIL
    a["series"][2]["basis"][1] = EVIL
    s.update(title=EVIL, caption=EVIL, judgment=EVIL, notes=[EVIL, "<!-- n -->"], unit=EVIL)
    s["labels"][0] = EVIL
    s["series"][0]["name"] = EVIL
    s["series"][1]["basis"][0] = EVIL
    return a, s


# --------------------------------------------------------------------------
# prelude_forms.js under node (chart configs, legends, the hidden tables; no browser)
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
const out = { errors, styles: styles.map(s => [s.id, s.textContent]), panels: {},
  fixed: %s.map(([v, d]) => fixedText(v, d)), atLeast: %s.map(([v, d]) => atLeast(v, d)) };
for (const p of SPEC1) {
  const lg = (elements['lg_' + p.id] || {}).innerHTML, cfg = captured[p.id]; if (!cfg) continue;
  const tt = cfg.options.plugins.tooltip, cb = tt.callbacks, sc = cfg.options.scales, sets = cfg.data.datasets;
  const o = out.panels[p.id] = { type: cfg.type, plugins: cfg.plugins.map(q => q.id), legend: lg, names: cfg.data.$names,
    head: cfg.data.$head, tail: cfg.data.$items, legendPlugin: cfg.options.plugins.legend.display, n: sets.length,
    table: (elements['rt_' + p.id] || {}).innerHTML, parsing: cfg.options.parsing };
  if (p.form === 'area') {
    const axis = {}; sc.x.afterBuildTicks(axis);
    Object.assign(o, { y: { type: sc.y.type, stacked: sc.y.stacked, min: sc.y.min, max: sc.y.max, bounds: sc.y.ticks.includeBounds,
        title: sc.y.title.display }, x: { type: sc.x.type, min: sc.x.min, max: sc.x.max },
      xticks: axis.ticks.map(t => sc.x.ticks.callback(t.value)), interaction: cfg.options.interaction, totals: cfg.data.$totals,
      sets: sets.map(s => ({ label: s.label, data: s.data, color: s.borderColor, band: s.band, striped: s.striped, hatch: s.hatch,
        width: s.borderWidth, radius: s.pointRadius, fills: s.pointBackgroundColor, tone: s.tone, shown: s.shown, fill: s.fill,
        tension: s.tension, gaps: s.spanGaps, line: s.showLine, style: s.pointStyle })),
      tips: p.labels.map((_, j) => ({ title: cb.title([{ dataIndex: j }]), footer: cb.footer([{ dataIndex: j }]),
        lines: sets.map(s => cb.label({ dataset: s, dataIndex: j })) })),
      sort: tt.itemSort({ datasetIndex: 0 }, { datasetIndex: 1 }) });
  } else if (p.form === 'spread') {
    Object.assign(o, { x: { type: sc.x.type, min: sc.x.min, max: sc.x.max, title: sc.x.title.display, bounds: sc.x.ticks.includeBounds,
        zero: sc.x.grid.color({ tick: { value: 0 } }), other: sc.x.grid.color({ tick: { value: 5 } }) },
      y: { type: sc.y.type, reverse: sc.y.reverse, min: sc.y.min, max: sc.y.max, ticks: sc.y.ticks.display, grid: sc.y.grid.display },
      sets: sets.map(s => ({ label: s.label, data: s.data, color: s.borderColor, fills: s.pointBackgroundColor, edge: s.pointBorderColor,
        hover: s.pointHoverBackgroundColor, radius: s.pointRadius, style: s.pointStyle, line: s.showLine, width: s.pointBorderWidth })),
      tips: sets.map(s => s.data.map(q => cb.label({ raw: q, dataset: s }))), tipTitle: cb.title([]), meta: cfg.data.$spread });
  }
}
console.log(JSON.stringify(out));
"""
ROUNDING = [(0.125, 2), (1.005, 2), (-0.125, 2), (-0.004, 2), (-0.5, 0), (0.5, 0), (2.5, 0), (-2.5, 0), (1234567.891, 1),
            (1234567890.0, 0), (-0.0, 1), (0.045, 2), (999.995, 2), (-1234.5, 0), (0.0, 2), (12, 2)]
AT_LEAST = [(1700, 0), (12.5, 0), (12.5, 2), (-0.004, 1), (1234567.891, 1), (0.00001, 2), (-0.0, 1), (3600.0, 1), (0.125, 2)]


def _node(tmp_path, panels):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    script = tmp_path / "harness.js"
    script.write_text(HARNESS % (PRELUDE.read_text(encoding="utf-8"), RH._spec_json_stage1(panels),
                                 FORMS_JS.read_text(encoding="utf-8"), json.dumps([list(q) for q in ROUNDING]),
                                 json.dumps([list(q) for q in AT_LEAST])), encoding="utf-8")
    res = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert res.returncode == 0, res.stderr
    return json.loads(res.stdout)


def _spans(legend):
    """The legend's items as text, in order."""
    return [html_lib.unescape(re.sub(r"<[^>]+>", "", x)) for x in re.split(r"</span>(?=<span)(?![^<]*</span></span>)", legend)]


def _cells(table):
    """(caption, column headers, [(row header, [cells])]) of a hidden table."""
    un = lambda t: html_lib.unescape(re.sub(r"<[^>]+>", "", t))
    cap = un(re.search(r"<caption>(.*?)</caption>", table, re.S).group(1))
    cols = [un(t) for t in re.findall(r'<th scope="col">(.*?)</th>', table, re.S)]
    rows = [(un(th), [un(td) for td in re.findall(r"<td[^>]*>(.*?)</td>", tds, re.S)])
            for th, tds in re.findall(r'<tr><th scope="row">(.*?)</th>(.*?)</tr>', table, re.S)]
    return cap, cols, rows


def area_table(p):
    """The hidden table of an area panel, from the data."""
    d = p["decimals"]
    rows = [(s["name"], [fixed(v, d) + ("" if b in (None, "公表") else f"（{b}）") for v, b in zip(s["values"], s["basis"])])
            for s in p["series"]]
    head = (p.get("part_of") or "") + (f"（{p['unit']}）" if p.get("unit") else "")
    return (p["title"] + (" " + head if head else ""), list(p["labels"]), rows + [("計", [fixed(t, d) for t in p["totals"]])])


def spread_table(p):
    """The hidden table of a spread panel, from the data: rows x sources."""
    rows = []
    for i, label in enumerate(p["labels"]):
        cells = []
        for k, s in enumerate(p["series"]):
            v = s["values"][i]
            if v is None:
                cells.append("–")
                continue
            marks = ([] if s["basis"][i] in (None, "公表") else [s["basis"][i]]) \
                + (["予測"] if (s["sources"][i] or {}).get("forecast") else [])
            cells.append(fixed(v, p["decimals"]) + (f"（{'・'.join(marks)}）" if marks else "")
                         + (" ◎" if p["chosen"][i] == k else ""))
        rows.append((label, cells))
    return (p["title"] + (f"（{p['unit']}）" if p.get("unit") else ""), [s["name"] for s in p["series"]], rows)


def _plain(v):
    """A whole number without its ".0" (a tooltip prints the value as it is)."""
    return f"{v:,}" if float(v) != int(v) else f"{int(v):,}"


class TestNumbers:

    def test_half_away_from_zero_and_never_minus_zero(self, tmp_path):
        out = _node(tmp_path, [area_example()])
        assert out["fixed"] == ["0.13", "1.01", "-0.13", "0.00", "-1", "1", "3", "-3", "1,234,567.9", "1,234,567,890", "0.0",
                                "0.05", "1,000.00", "-1,235", "0.00", "12.00"]
        assert out["fixed"] == [fixed(v, d) for v, d in ROUNDING]
        # a tooltip: the value as it is, with at least the panel's decimals
        assert out["atLeast"] == ["1,700", "12.5", "12.50", "-0.004", "1,234,567.891", "0.00001", "0.0", "3,600.0", "0.125"]


class TestAreaConfig:

    def test_the_example(self, tmp_path):
        p = area_example()
        out = _node(tmp_path, [p])
        assert out["errors"] == []
        o = out["panels"]["s5_ar"]
        assert o["type"] == "line" and o["plugins"] == ["areabands", "area"] and o["legendPlugin"] is False and o["n"] == 3
        # the y scale stacks the parts from 0 to the spec's y_max; no number is made up at the top
        assert o["y"] == {"type": "linear", "stacked": True, "min": 0, "max": 972.0, "bounds": False, "title": False}
        assert o["x"]["type"] == "linear" and o["x"]["min"] < 2021 < 2024 < o["x"]["max"]
        assert o["x"]["max"] - 2024 == pytest.approx(0.09) and 2021 - o["x"]["min"] == pytest.approx(0.09)
        assert o["xticks"] == ["2021", "2022", "2023", "2024"]
        for i, (s, q) in enumerate(zip(p["series"], o["sets"])):
            assert q["label"] == s["name"] and q["data"] == [{"x": x, "y": v} for x, v in zip(p["x"], s["values"])]
            assert q["color"] == CAT[i] and q["band"] == _tint(CAT[i], ALPHA) and q["fills"] == CAT[i]
            assert (q["width"], q["radius"], q["fill"], q["tension"], q["gaps"], q["line"], q["style"]) == \
                (1.5, 3, False, 0, False, True, "circle")
            assert q["tone"] == "rgb(%d,%d,%d)" % tuple(tone(CAT[i]))
        assert [q["shown"] for q in o["sets"]] == ["400", "300", "200"] and o["totals"] == ["700", "760", "820", "900"]
        # stripes: only next to the value that is not 公表
        assert [q["striped"] for q in o["sets"]] == [[False] * 4, [False, False, False, True], [False] * 4]
        assert [q["hatch"] for q in o["sets"]] == [None, "pattern", None]
        # the legend box: the spec's note first, then the note of the stripes (the spec wrote none); no series legend
        assert _spans(o["legend"]) == [AREA_SUM_NOTE, NOTE_STRIPE]
        assert _spans("".join(o["names"])) == ["帯は下から順：", "国内 400", "北米 300", "欧州 200"]
        # the tooltip: per period every part (the top band first) and the total
        assert o["interaction"] == {"mode": "index", "intersect": False} and o["sort"] > 0
        assert o["tips"][0] == {"title": "2021", "footer": "計: 700 億円", "lines": ["国内: 400 億円", "北米: 200 億円", "欧州: 100 億円"]}
        assert o["tips"][3] == {"title": "2024", "footer": "計: 900 億円", "lines": ["国内: 400 億円", "北米: 300 億円（二次）", "欧州: 200 億円"]}
        assert _cells(o["table"]) == area_table(p)
        assert out["styles"] and out["styles"][0][0] == "s5_css" and ".s5v{" in out["styles"][0][1]
        assert 'class="s5v"' in o["table"]

    def test_the_spec_note_of_the_stripes_is_not_doubled(self, tmp_path):
        p = area_basis()
        assert p["notes"] == [AREA_SUM_NOTE, HATCH_NOTE]
        twice = dict(area_example(), id="tw", notes=[AREA_SUM_NOTE, AREA_PARTIAL_NOTE, AREA_SUM_NOTE])
        plain = dict(area2x3(), id="pl")
        out = _node(tmp_path, [p, twice, plain])
        assert _spans(out["panels"]["arbasis"]["legend"]) == [AREA_SUM_NOTE, HATCH_NOTE]
        assert _spans(out["panels"]["tw"]["legend"]) == [AREA_SUM_NOTE, AREA_PARTIAL_NOTE, NOTE_STRIPE]      # (a note once)
        assert _spans(out["panels"]["pl"]["legend"]) == [AREA_SUM_NOTE]
        o = out["panels"]["arbasis"]
        assert [q["striped"] for q in o["sets"]] == [[True] + [False] * 5, [False, False, True, True, False, False],
                                                     [False] * 5 + [True]]
        assert _cells(o["table"]) == area_table(p)
        assert _cells(o["table"])[2][0][1][0] == "400（換算）"

    def test_the_limits(self, tmp_path):
        panels = area_gallery()
        out = _node(tmp_path, panels)
        assert out["errors"] == [] and set(out["panels"]) == {p["id"] for p in panels}
        for p in panels:
            o = out["panels"][p["id"]]
            assert o["y"]["min"] == 0 and o["y"]["max"] == p["y_max"] and o["n"] == len(p["series"])
            assert [q["color"] for q in o["sets"]] == [CAT[i] for i in range(len(p["series"]))]
            assert o["totals"] == [fixed(t, p["decimals"]) for t in p["totals"]]
            assert [q["shown"] for q in o["sets"]] == [fixed(s["values"][-1], p["decimals"]) for s in p["series"]]
            assert _cells(o["table"]) == area_table(p)
            assert all(q["radius"] == (2 if len(p["labels"]) > 12 else 3) for q in o["sets"])
        # 24 quarters: every third period has its tick text
        ticks = out["panels"]["ar6"]["xticks"]
        assert ticks == ["2019Q1", "2019Q4", "2020Q3", "2021Q2", "2022Q1", "2022Q4", "2023Q3", "2024Q2"]
        # large numbers and two decimals, rounded half away from zero
        big = out["panels"]["arbig"]
        assert big["totals"][0] == "1,469,135,780.0" and big["sets"][1]["shown"] == "545,678,901.5"
        assert big["tips"][3]["lines"] == ["国内: 1,345,678,901.0 円", "海外: 545,678,901.5 円"]
        assert big["tips"][3]["footer"] == "計: 1,891,357,802.5 円"
        small = out["panels"]["arsmall"]
        assert small["totals"] == ["0.13", "0.25", "1.01"] and [q["shown"] for q in small["sets"]] == ["1.01", "0.00"]
        assert small["tips"][2]["lines"] == ["甲: 1.005 兆円", "乙: 0.004 兆円"]

    def test_a_percent_unit_and_no_unit(self, tmp_path):
        out = _node(tmp_path, [dict(area_example(), id="a", unit="%"), dict(area_example(), id="b", unit=None, part_of=None)])
        assert out["panels"]["a"]["tips"][0]["lines"][0] == "国内: 400%" and out["panels"]["a"]["tips"][0]["footer"] == "計: 700%"
        assert out["panels"]["b"]["tips"][0]["lines"][0] == "国内: 400" and out["panels"]["b"]["tips"][0]["footer"] == "計: 700"
        assert _cells(out["panels"]["b"]["table"])[0] == "A社の地域別売上高（億円）"

    def test_markup_in_the_data_is_text(self, tmp_path):
        a, _ = _evil_panels()
        out = _node(tmp_path, [a])
        o = out["panels"]["s5_ar"]
        assert out["errors"] == []
        for h in (o["legend"], o["table"], "".join(o["names"])):
            assert "<img" not in h and "<b>" not in h and "</script" not in h and "<!--" not in h
        assert _spans(o["legend"])[:2] == [EVIL, "<!-- n -->"]
        cap, cols, rows = _cells(o["table"])
        assert cap == EVIL + " " + EVIL + "（" + EVIL + "）" and cols[0] == EVIL and rows[0][0] == EVIL
        assert rows[2][1][1] == "120（" + EVIL + "）"
        assert o["tips"][0]["title"] == EVIL and o["tips"][0]["lines"][0] == EVIL + ": 400 " + EVIL

    @pytest.mark.parametrize("change,what", [
        (lambda p: p.update(totals=[700.0, 760.0, 820.0, 901.0]), "totals"),
        (lambda p: p.update(totals=[700.0, 760.0, 820.0]), "totals"),
        (lambda p: p.pop("totals"), "totals"),
        (lambda p: p.update(y_max=850.0), "y_max"),
        (lambda p: p.update(y_max=None), "y_max"),
        (lambda p: p.update(decimals=3), "decimals"),
        (lambda p: p["series"][1]["values"].__setitem__(2, None), "values"),
        (lambda p: p["series"][1]["values"].__setitem__(2, -5), "values"),
        (lambda p: p["series"][1]["values"].pop(), "values"),
        (lambda p: p.update(x=[2021.0, 2022.0, 2022.0, 2024.0]), "x"),
        (lambda p: p.update(x=[2021.0, 2022.0, 2023.0]), "x"),
        (lambda p: p.pop("x"), "x"),
    ])
    def test_a_broken_contract_is_not_drawn(self, tmp_path, change, what):
        bad = area_example()
        bad["id"] = "bad"
        change(bad)
        out = _node(tmp_path, [bad, area_example()])
        assert "bad" not in out["panels"] and "s5_ar" in out["panels"]
        assert len(out["errors"]) == 1 and out["errors"][0].startswith("panel bad") and what in out["errors"][0]


class TestSpreadConfig:

    def test_the_example(self, tmp_path):
        p = spread_example()
        out = _node(tmp_path, [p])
        assert out["errors"] == []
        o = out["panels"]["s5_sp"]
        assert o["type"] == "scatter" and o["plugins"] == ["spread"] and o["legendPlugin"] is False and o["n"] == 3
        assert o["parsing"] is False
        # the value axis is the spec's range, exactly; one row per label, the first at the top
        assert o["x"] == {"type": "linear", "min": 1200.0, "max": 6500.0, "title": False, "bounds": False,
                          "zero": "#e1e0d9", "other": "#e1e0d9"}
        assert o["y"] == {"type": "linear", "reverse": True, "min": -0.5, "max": 2.5, "ticks": False, "grid": False}
        want = [[(1700, 0), (4000, 1)], [(1500, 0), (3600, 1), (6000, 2)], [(1900, 0), (5200, 2)]]
        for k, q in enumerate(o["sets"]):
            assert q["label"] == p["series"][k]["name"] and q["color"] == q["edge"] == CAT[k]
            assert [(d["x"], d["row"]) for d in q["data"]] == want[k]                    # (a gap has no dot)
            assert all(d["y"] == d["row"] and d["k"] == k and d["dy"] == 0 for d in q["data"])
            assert (q["radius"], q["style"], q["line"], q["width"]) == (DOT, "circle", False, 1.5)
            # every value here is a forecast: hollow
            assert q["fills"] == ["#fcfcfb"] * len(q["data"]) == q["hover"]
        assert [[d["chosen"] for d in q["data"]] for q in o["sets"]] == [[True, True], [False, False, True], [False, False]]
        assert [[d["text"] for d in q["data"]] for q in o["sets"]] == [["1,700", "4,000"], ["1,500", "3,600", "6,000"], ["1,900", "5,200"]]
        # the legend box: the spec's notes, the sources, then the note of the hollow dots
        assert _spans(o["legend"]) == [SPREAD_NOTE, SPREAD_CHOSEN_NOTE, "IEA", "調査会社A", "example.org", NOTE_FORECAST]
        for k in range(3):
            assert f'<span class="sw" style="background:{CAT[k]};border-radius:50%"></span>' in o["legend"]
        assert _spans("".join(o["names"])) == ["行は上から順：", "2025", "2030", "2035"]
        assert o["tipTitle"] == ""
        assert o["tips"] == [["2025 — IEA: 1,700 万台", "2030 — IEA: 4,000 万台"],
                             ["2025 — 調査会社A: 1,500 万台", "2030 — 調査会社A: 3,600 万台", "2035 — 調査会社A: 6,000 万台"],
                             ["2025 — example.org: 1,900 万台", "2035 — example.org: 5,200 万台"]]
        assert _cells(o["table"]) == spread_table(p)
        assert _cells(o["table"])[2][0] == ("2025", ["1,700（予測） ◎", "1,500（予測）", "1,900（二次・予測）"])
        assert _cells(o["table"])[2][2] == ("2035", ["–", "6,000（予測） ◎", "5,200（二次・予測）"])
        assert o["table"].count('data-chosen="1"') == 3 and 'class="s5v"' in o["table"]

    def test_filled_and_hollow_dots(self, tmp_path):
        p = spread_coincide()
        single = spread_single()
        out = _node(tmp_path, [p, single, spread_nochosen()])
        o = out["panels"]["spco"]
        # 出典B's value of 乙社 is an estimate: that dot alone is hollow
        fills = {(d["k"], d["row"]): f for q in o["sets"] for d, f in zip(q["data"], q["fills"])}
        assert fills[(1, 1)] == "#fcfcfb" and all(f == CAT[k] for (k, r), f in fills.items() if (k, r) != (1, 1))
        assert _spans(o["legend"]) == [SPREAD_NOTE, SPREAD_CHOSEN_NOTE] + [s["name"] for s in p["series"]] + [NOTE_HOLLOW]
        # the dots of a source are in value order (ties: the upper row first)
        for q in o["sets"]:
            assert [(d["x"], d["row"]) for d in q["data"]] == sorted((d["x"], d["row"]) for d in q["data"])
        s = out["panels"]["spsingle"]
        assert _spans(s["legend"])[-1] == NOTE_FORECAST and NOTE_HOLLOW not in s["legend"]
        assert s["sets"][0]["fills"] == [CAT[0]] * 2 + ["#fcfcfb"] * 3
        # no chosen source for a row: no dot of that row is marked; the spec's extra note is printed
        n = out["panels"]["spnone"]
        assert [[d["chosen"] for d in q["data"]] for q in n["sets"]] == [[False, False], [False, True]]
        assert _spans(n["legend"]) == [SPREAD_NOTE, SPREAD_CHOSEN_NOTE, "単位を換算できない値 1 件は描いていません", "調査会社A", "調査会社B"]
        assert n["table"].count('data-chosen="1"') == 1

    def test_the_limits(self, tmp_path):
        panels = spread_gallery()
        out = _node(tmp_path, panels)
        assert out["errors"] == [] and set(out["panels"]) == {p["id"] for p in panels}
        for p in panels:
            o = out["panels"][p["id"]]
            assert [o["x"]["min"], o["x"]["max"]] == p["x_range"] and o["y"]["max"] == len(p["labels"]) - 0.5
            assert o["n"] == len(p["series"]) and [q["color"] for q in o["sets"]] == [CAT[k] for k in range(o["n"])]
            dots = {(d["k"], d["row"]): d for q in o["sets"] for d in q["data"]}
            want = {(k, i): v for k, s in enumerate(p["series"]) for i, v in enumerate(s["values"]) if v is not None}
            assert {key: d["x"] for key, d in dots.items()} == want
            assert all(d["text"] == fixed(d["x"], p["decimals"]) for d in dots.values())
            assert all(d["chosen"] == (p["chosen"][i] == k) for (k, i), d in dots.items())
            assert _cells(o["table"]) == spread_table(p)
            assert o["meta"]["names"] == p["labels"]
        # negative values: a darker zero line; "-0.004" at one decimal is "0.0", never "-0.0"
        neg = out["panels"]["spneg"]
        assert neg["x"]["zero"] == "#898781" and neg["x"]["other"] == "#e1e0d9"
        assert "0.0" in [d["text"] for d in neg["sets"][2]["data"]] and all(d["text"] != "-0.0" for q in neg["sets"] for d in q["data"])
        assert neg["tips"][0][0] == "A社 — 決算短信: -12.5%" and "C社 — 調査会社B: -0.004%" in neg["tips"][2]
        assert out["panels"]["sprange"]["tips"][0][-1] == "大手 — 統計A: 52,000.0 百万円"

    def test_markup_in_the_data_is_text(self, tmp_path):
        _, s = _evil_panels()
        out = _node(tmp_path, [s])
        o = out["panels"]["s5_sp"]
        assert out["errors"] == []
        for h in (o["legend"], o["table"], "".join(o["names"])):
            assert "<img" not in h and "<b>" not in h and "</script" not in h and "<!--" not in h
        assert _spans(o["legend"])[:3] == [EVIL, "<!-- n -->", EVIL]
        cap, cols, rows = _cells(o["table"])
        assert cap == EVIL + "（" + EVIL + "）" and cols[0] == EVIL and rows[0][0] == EVIL
        assert rows[0][1][1] == "1,500（" + EVIL + "・予測）"
        assert o["tips"][0][0] == EVIL + " — " + EVIL + ": 1,700 " + EVIL

    @pytest.mark.parametrize("change,what", [
        (lambda p: p.update(chosen=[0, 0, 0]), "chosen"),              # (IEA has no value for 2035)
        (lambda p: p.update(chosen=[0, 0]), "chosen"),
        (lambda p: p.update(chosen=[0, 0, 3]), "chosen"),
        (lambda p: p.update(chosen=[0, 0, 1.5]), "chosen"),
        (lambda p: p.pop("chosen"), "chosen"),
        (lambda p: p.update(x_range=[1600.0, 6500.0]), "x_range"),      # (a dot outside the axis)
        (lambda p: p.update(x_range=[6500.0, 1200.0]), "x_range"),
        (lambda p: p.pop("x_range"), "x_range"),
        (lambda p: p.update(decimals=None), "decimals"),
        (lambda p: p["series"][0]["values"].__setitem__(0, "1700"), "values"),
        (lambda p: [s["values"].__setitem__(1, None) for s in p["series"]], "values"),      # (a row without a dot)
        (lambda p: p["series"][2]["values"].pop(), "values"),
    ])
    def test_a_broken_contract_is_not_drawn(self, tmp_path, change, what):
        bad = spread_example()
        bad["id"] = "bad"
        change(bad)
        out = _node(tmp_path, [bad, spread_example()])
        assert "bad" not in out["panels"] and "s5_sp" in out["panels"]
        assert len(out["errors"]) == 1 and out["errors"][0].startswith("panel bad") and what in out["errors"][0]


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
    path.write_text(render_html(panels, title="stage 5"), encoding="utf-8")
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
INSIDE = """() => Array.from(document.querySelectorAll('section.panel')).every(s => {
  const o = s.getBoundingClientRect();
  return Array.from(s.querySelectorAll('.lg, .lg > span, p, canvas')).every(e => { const b = e.getBoundingClientRect();
    return b.left >= o.left - 0.5 && b.right <= o.right + 0.5; }); })"""

TABLE_JS = """(el) => { const t = el.querySelector('table'), b = el.querySelector('.s5v').getBoundingClientRect();
  return { caption: t.querySelector('caption').textContent, cols: Array.from(t.querySelectorAll('thead th')).map(e => e.textContent),
    rows: Array.from(t.querySelectorAll('tbody tr, tfoot tr')).map(r => [r.querySelector('th').textContent, Array.from(r.querySelectorAll('td')).map(e => e.textContent)]),
    w: b.width, h: b.height, scopes: Array.from(t.querySelectorAll('th')).every(e => e.getAttribute('scope')) }; }"""

AREA_JS = """id => { const c = Chart.getChart('cv_' + id), cv = c.canvas, k = cv.width / c.width, a = c.chartArea, sy = c.scales.y, sx = c.scales.x;
  const g = cv.getContext('2d'), lg = document.getElementById('lg_' + id), head = document.getElementById('at_' + id);
  // (the pixels of a small patch around a spot)
  const patch = (x, y) => { const d = g.getImageData(Math.round((x - 4) * k), Math.round((y - 3) * k), Math.round(9 * k), Math.round(7 * k)).data, out = [];
    for (let i = 0; i < d.length; i += 4) out.push([d[i], d[i + 1], d[i + 2], d[i + 3]]); return out; };
  const pts = c.data.datasets.map((ds, i) => c.getDatasetMeta(i).data.map(e => e.getProps(['x', 'y'], true)));
  const y0 = sy.getPixelForValue(0), spots = [];
  pts.forEach((top, i) => top.forEach((q, j) => { if (!j) return; const p0 = top[j - 1], low = i ? pts[i - 1] : top.map(o => ({ x: o.x, y: y0 }));
    [0.25, 0.75].forEach(f => { const x = p0.x + (q.x - p0.x) * f, t = p0.y + (q.y - p0.y) * f, b = low[j - 1].y + (low[j].y - low[j - 1].y) * f;
      if (b - t >= 14 && q.x - p0.x >= 40) spots.push({ i, j: f < 0.5 ? j - 1 : j, x, y: (t + b) / 2, px: patch(x, (t + b) / 2) }); }); }));
  return { type: c.config.type, w: c.width, h: c.height, area: [a.left, a.top, a.right, a.bottom], y: [sy.min, sy.max], y0, top: sy.getPixelForValue(sy.max),
    yaxis: [sy.left, sy.right], yticks: sy.ticks.map(t => t.label), xticks: sx.ticks.map(t => sx.options.ticks.callback(t.value)),
    // (the period texts under the plot: where each one stands, measured in the axis' font)
    ticks: (() => { g.save(); g.font = Chart.defaults.font.size + 'px ' + Chart.defaults.font.family;
      const box = v => { const text = String(sx.options.ticks.callback(v)), w = g.measureText(text).width, at = sx.getPixelForValue(v);
        return { value: v, text, l: at - w / 2, r: at + w / 2 }; };
      const out = { drawn: sx.ticks.map(t => box(t.value)), all: c.data.datasets[0].data.map(q => box(q.x)) }; g.restore(); return out; })(),
    skip: sx.options.ticks.autoSkip,
    sets: c.data.datasets.map((ds, i) => ({ label: ds.label, color: ds.borderColor, pts: c.getDatasetMeta(i).data.map((e, j) => {
      const q = e.getProps(['x', 'y'], true); return { x: q.x, y: q.y, v: sy.getValueForPixel(q.y), at: sx.getPixelForValue(ds.data[j].x), r: e.options.radius,
        fill: e.options.backgroundColor }; }) })),
    labels: c.$area.labels, totals: c.$area.totals, legend: lg.innerText, head: head ? head.innerText : null, spots,
    kinds: Array.from(lg.children).map(e => e.querySelector('.sw') ? 'name' : 'note'),
    table: (%s)(document.getElementById('rt_' + id)), styles: document.querySelectorAll('#s5_css').length }; }""" % TABLE_JS

SPREAD_JS = """id => { const c = Chart.getChart('cv_' + id), cv = c.canvas, k = cv.width / c.width, a = c.chartArea, sy = c.scales.y, sx = c.scales.x;
  const g = cv.getContext('2d'), lg = document.getElementById('lg_' + id), xt = document.getElementById('xt_' + id);
  const at = (x, y) => Array.from(g.getImageData(Math.round(x * k), Math.round(y * k), 1, 1).data).slice(0, 3);
  const dots = [];
  c.data.datasets.forEach((ds, n) => c.getDatasetMeta(n).data.forEach((e, j) => { const q = e.getProps(['x', 'y'], true), d = ds.data[j];
    dots.push({ k: n, row: d.row, v: d.x, x: q.x, y: q.y, px: sx.getPixelForValue(d.x), r: e.options.radius, fill: e.options.backgroundColor,
      edge: e.options.borderColor, chosen: d.chosen, open: d.open, dy: d.dy, centre: at(q.x, q.y), ring: at(q.x + 6, q.y - 6) }); }));
  const L = c.$spread;
  return { type: c.config.type, w: c.width, h: c.height, area: [a.left, a.top, a.right, a.bottom], x: [sx.min, sx.max],
    rows: L.rows.map(r => r.cy), bands: L.rows, least: c.$least, box: parseFloat(cv.parentNode.style.height), dots, above: L.above,
    names: L.names, labels: L.labels, lines: L.lines,
    legend: lg.innerText, xt: xt ? xt.innerText : null,
    kinds: Array.from(lg.children).map(e => e.querySelector('.sw') ? 'source' : 'text'),
    swatches: Array.from(lg.querySelectorAll('.sw')).map(e => [getComputedStyle(e).backgroundColor, getComputedStyle(e).borderRadius]),
    table: (%s)(document.getElementById('rt_' + id)), styles: document.querySelectorAll('#s5_css').length }; }""" % TABLE_JS


def _overlap(a, b):
    return max(0, min(a["r"], b["r"]) - max(a["l"], b["l"])) * max(0, min(a["b"], b["b"]) - max(a["t"], b["t"]))


def _gap(b, pt):
    """How far a box is from a point."""
    return (max(b["l"] - pt["x"], 0, pt["x"] - b["r"]) ** 2 + max(b["t"] - pt["y"], 0, pt["y"] - b["b"]) ** 2) ** 0.5


def _blend(top, back, alpha):
    return [alpha * t + (1 - alpha) * b for t, b in zip(top, back)]


def _far(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def _table(f):
    t = f["table"]
    return t["caption"], t["cols"], [(name, cells) for name, cells in t["rows"]]


def _check_area(p, f, width, scheme="light"):
    n, m, d = len(p["labels"]), len(p["series"]), p["decimals"]
    left, top, right, bottom = f["area"]
    assert f["type"] == "line" and f["w"] <= width and f["styles"] == 1
    # the y scale: from 0 to the spec's y_max, the whole plot
    assert f["y"] == [0, pytest.approx(p["y_max"])] and f["y0"] == pytest.approx(bottom) and f["top"] == pytest.approx(top)
    unit = (bottom - top) / p["y_max"]                              # pixels per unit of value
    assert unit > 0 and right - left > 60
    for j in range(n):
        below = bottom
        for i, s in enumerate(p["series"]):
            q = f["sets"][i]["pts"][j]
            # a point on every boundary at every period, at its period
            assert q["x"] == pytest.approx(q["at"], abs=0.01) and left - 0.5 <= q["x"] <= right + 0.5
            assert q["r"] == (2 if n > 12 else 3) and q["fill"] == CAT[i]
            # the band is as thick as its value
            assert below - q["y"] == pytest.approx(s["values"][j] * unit, abs=0.02)
            assert q["v"] == pytest.approx(sum(t["values"][j] for t in p["series"][:i + 1]), rel=1e-9, abs=p["y_max"] * 1e-9)
            below = q["y"]
        # the stack ends at the total
        assert f["sets"][m - 1]["pts"][j]["v"] == pytest.approx(p["totals"][j], rel=1e-9)
        assert bottom - below == pytest.approx(p["totals"][j] * unit, abs=0.02)
    xs = [q["x"] for q in f["sets"][0]["pts"]]
    span = (p["x"][-1] - p["x"][0]) or 1
    for j in range(n):
        assert xs[j] - xs[0] == pytest.approx((p["x"][j] - p["x"][0]) / span * (xs[-1] - xs[0]), abs=0.01)
    assert all(f["sets"][i]["pts"][j]["x"] == pytest.approx(xs[j], abs=0.01) for i in range(m) for j in range(n))
    # "name  value" at the right end of each band; none on another, none outside the canvas
    labels = sorted(f["labels"], key=lambda q: q["i"])
    assert [q["i"] for q in labels] == list(range(m))
    cut = False
    for i, (q, s) in enumerate(zip(labels, p["series"])):
        tail = "  " + fixed(s["values"][-1], d)
        assert q["text"].endswith(tail) and q["name"] == s["name"]
        shown = q["text"][:-len(tail)]
        if shown != s["name"]:
            cut = True
            assert shown.endswith("…") and s["name"].startswith(shown[:-1]) and len(shown) >= 2
        lo = f["sets"][i - 1]["pts"][-1]["y"] if i else bottom
        assert q["at"] == pytest.approx((f["sets"][i]["pts"][-1]["y"] + lo) / 2, abs=0.01)
        mid = (q["box"]["t"] + q["box"]["b"]) / 2
        assert q["moved"] == (abs(mid - q["at"]) > 3)                 # (a label that was moved has its leader)
        assert q["box"]["l"] >= xs[-1] + 13 and q["box"]["r"] <= f["w"] - 1 and q["box"]["t"] >= 0 and q["box"]["b"] <= f["h"]
    for a in range(m):
        for b in range(a + 1, m):
            assert _overlap(labels[a]["box"], labels[b]["box"]) == 0, (labels[a], labels[b])
            # (the order of the labels is the order of the bands: the first part is the lowest)
            assert labels[a]["box"]["t"] >= labels[b]["box"]["b"] - 0.01
    # the totals above the stack at the first and the last period
    totals = {q["j"]: q for q in f["totals"]}
    assert sorted(totals) == sorted({0, n - 1})
    for j, q in totals.items():
        assert q["text"] == fixed(p["totals"][j], d)
        peak = f["sets"][m - 1]["pts"][j]
        assert q["box"]["b"] <= peak["y"] - 5 and q["box"]["t"] >= 0 and q["box"]["l"] >= left and q["box"]["r"] <= f["w"]
        assert q["box"]["l"] - 12 <= peak["x"] <= q["box"]["r"] + 12
        assert all(_overlap(q["box"], o["box"]) == 0 for o in labels)
    assert n == 1 or _overlap(totals[0]["box"], totals[n - 1]["box"]) == 0
    # the numbers of the axis are whole (never cut at the canvas' edge)
    assert f["yaxis"][0] >= 0 and all(t for t in f["yticks"])
    _check_area_ticks(p, f)
    # the header, the legend box (the spec's notes first; the full names while one is cut)
    head = (p.get("part_of") or "") + (f"（{p['unit']}）" if p.get("unit") else "")
    assert (f["head"] or "") == head.strip()
    lines = f["legend"].split("\n")
    notes = list(dict.fromkeys(p["notes"]))
    assert lines[:len(notes)] == [t.strip() for t in notes]
    full = [s["name"].strip() + " " + fixed(s["values"][-1], d) for s in p["series"]]
    assert ("name" in f["kinds"]) == cut
    if cut:
        assert lines[len(notes) + 1:len(notes) + 1 + m] == full
    assert _table(f) == area_table(p) and f["table"]["w"] <= 1 and f["table"]["h"] <= 1 and f["table"]["scopes"]
    # the fill: the band's colour, translucent; stripes only on the half-way stretch beside a value that is not 公表
    # (the canvas is clear where nothing is drawn: a pixel of the fill is the colour at the fill's alpha)
    for spot in f["spots"]:
        if any(_gap(q["box"], spot) < 9 for q in f["totals"]):      # (a total's text stands there)
            continue
        col = _rgb(CAT[spot["i"]])
        plain = sum(1 for px in spot["px"] if _far(px[:3], col) <= 12 and abs(px[3] - 255 * ALPHA) <= 12) / len(spot["px"])
        marked = sum(1 for px in spot["px"] if _far(px[:3], col) <= 30 and px[3] >= 200) / len(spot["px"])
        if p["series"][spot["i"]]["basis"][spot["j"]] in (None, "公表"):
            assert plain >= 0.5 and marked <= 0.1, (spot["i"], spot["j"], plain, marked)
        else:
            assert 0.15 <= marked <= 0.7 and plain >= 0.15, (spot["i"], spot["j"], plain, marked)


def _check_area_ticks(p, f):
    """The period texts under an area: the first and the last period, between
    them every k-th from the first, k as small as the texts' widths allow; a
    text that would touch the last one is left out. No text touches its
    neighbour (whatever the font: the boxes are measured in the page)."""
    n, ticks, boxes = len(p["labels"]), f["ticks"]["drawn"], f["ticks"]["all"]
    assert f["skip"] is False and ticks and len(boxes) == n               # (the thinning is the page's own, from the width)
    idx = [p["x"].index(t["value"]) for t in ticks]
    assert idx == sorted(set(idx))
    for a, b in zip(ticks, ticks[1:]):
        assert b["l"] - a["r"] >= AREA_TICK_GAP - 0.01, (a, b)

    def free(i, j):
        return boxes[j]["l"] - boxes[i]["r"] >= AREA_TICK_GAP
    want = [0]
    for k in range(-(-n // 8), n):
        some = list(range(0, n - 1, k))
        while len(some) > 1 and not free(some[-1], n - 1):
            some.pop()
        some.append(n - 1)
        if all(free(a, b) for a, b in zip(some, some[1:])):
            want = some
            break
    # (a width at the very edge of the rule may fall on either side of it: then only what must hold is asked)
    edge = any(abs(boxes[j]["l"] - boxes[i]["r"] - AREA_TICK_GAP) < 0.05 for i in range(n) for j in range(i + 1, n))
    if not edge:
        assert idx == want, (idx, want)
    assert idx[0] == 0 and (idx[-1] == n - 1 or (len(idx) == 1 and not free(0, n - 1)))
    if len(idx) > 2:
        steps = {b - a for a, b in zip(idx[:-1], idx[1:-1])}
        assert len(steps) <= 1                                            # (an even step from the first)
    return idx


def lanes(xs, radii, first):
    """The lane rule of the PNG renderer (render_png._spread_lanes), written
    again: the px each dot of a row is moved up (+) or down (-)."""
    rest = [i for i in range(len(xs)) if i != first]
    ends = [i for i in rest if xs[i] in (min(xs), max(xs))]
    order = ([first] if first is not None else []) + [i for i in rest if i not in ends] + ends
    out, done = [0.0] * len(xs), []
    for i in order:
        for off in [0.0] + [sign * float(step) for step in range(1, 400) for sign in (1, -1)]:
            if all(((xs[i] - xs[j]) ** 2 + (off - out[j]) ** 2) ** 0.5 >= radii[i] + radii[j] + LANE_GAP for j in done):
                out[i] = off
                break
        done.append(i)
    return out


def _rad(q):
    """The px around a dot's centre that it covers (the ring, for the chosen one)."""
    return DOT + 1 + (RING if q["chosen"] else 0)


def _check_spread(p, f, width, scheme="light"):
    n, m, d = len(p["labels"]), len(p["series"]), p["decimals"]
    left, top, right, bottom = f["area"]
    assert f["type"] == "scatter" and f["w"] <= width and f["styles"] == 1 and f["above"] == (f["w"] < 520)
    assert f["x"] == p["x_range"] and right - left > 60
    # one row per label, top to bottom: the bands fill the plot, one after the other; a narrow chart keeps a
    # line for the name on top of each band, and the row's line is the middle of what is left
    bands, head = f["bands"], (HEAD if f["above"] else 0)
    assert len(bands) == n and bands[0]["top"] == pytest.approx(top, abs=0.01) and bands[-1]["bottom"] == pytest.approx(bottom, abs=0.01)
    for i, r in enumerate(bands):
        assert i == 0 or r["top"] == pytest.approx(bands[i - 1]["bottom"], abs=0.01)
        assert r["cy"] == pytest.approx((r["top"] + head + r["bottom"]) / 2, abs=0.01) and f["rows"][i] == r["cy"]
    want = {(k, i): v for k, s in enumerate(p["series"]) for i, v in enumerate(s["values"]) if v is not None}
    dots = {(q["k"], q["row"]): q for q in f["dots"]}
    assert set(dots) == set(want) and len(f["dots"]) == len(want)
    lo, hi = p["x_range"]
    for (k, i), q in dots.items():
        s = p["series"][k]
        # x is the value, exactly; y is the row (set apart inside the row only where dots meet)
        assert q["v"] == want[(k, i)] and q["x"] == pytest.approx(q["px"], abs=0.01)
        assert q["x"] == pytest.approx(left + (q["v"] - lo) / (hi - lo) * (right - left), abs=0.05)
        assert q["y"] == pytest.approx(f["rows"][i] + q["dy"], abs=0.01)
        # every dot (with its ring) inside its row's band, below the name's line
        assert bands[i]["top"] + head <= q["y"] - _rad(q) and q["y"] + _rad(q) <= bands[i]["bottom"], (q, bands[i])
        # the dot of the value the report uses stands on the row's line
        assert not q["chosen"] or q["dy"] == 0
        assert q["r"] == DOT and q["edge"] == CAT[k % 8] and q["chosen"] == (p["chosen"][i] == k)
        is_open = s["basis"][i] not in (None, "公表") or bool((s["sources"][i] or {}).get("forecast"))
        assert q["open"] == is_open and q["fill"] == (SURFACE[scheme] if is_open else CAT[k % 8])
    need = 0
    for i in range(n):
        row = sorted((q for q in f["dots"] if q["row"] == i), key=lambda q: q["k"])
        for a in row:
            for b in row:
                if b is a:
                    continue
                # no two dots of a row overlap (rings included): LANE_GAP px stay between them
                assert ((a["x"] - b["x"]) ** 2 + (a["y"] - b["y"]) ** 2) ** 0.5 >= _rad(a) + _rad(b) + LANE_GAP - 0.01, (a, b)
            if all(abs(b["x"] - a["x"]) >= _rad(a) + _rad(b) + LANE_GAP for b in row if b is not a):
                assert a["dy"] == 0                                    # (a dot that meets no other stays on its row's line)
        # the lanes are the PNG's rule: the chosen dot first, the lowest and the highest last, the nearest free
        # height above before below (dy is measured downwards)
        first = next((j for j, q in enumerate(row) if q["chosen"]), None)
        want_dy = lanes([q["px"] for q in row], [_rad(q) for q in row], first)
        assert [-q["dy"] for q in row] == pytest.approx(want_dy, abs=0.01), (i, row)
        # the row is as tall as its lanes need (a number has room above and below the outermost dot)
        reach = max(abs(q["dy"]) + _rad(q) for q in row)
        least = head + 2 * max(ROW / 2, reach + 17)
        assert bands[i]["bottom"] - bands[i]["top"] >= least - 0.01
        need += least
    # the canvas is as tall as its rows need at this width (never lower than the height the page gave it)
    given = max(150, ROW * n + 64)
    assert f["least"] == given and f["h"] == f["box"] == max(given, -(-(need + f["h"] - (bottom - top)) // 1))
    # the thin line: from the row's lowest to its highest dot, nothing else
    lines = {q["row"]: q for q in f["lines"]}
    for i in range(n):
        xs = [q["x"] for q in f["dots"] if q["row"] == i]
        if len(xs) < 2:
            assert i not in lines
        else:
            assert lines[i]["x0"] == pytest.approx(min(xs)) and lines[i]["x1"] == pytest.approx(max(xs))
            assert lines[i]["y"] == pytest.approx(f["rows"][i])
    # the numbers: the lowest and the highest of each row (one number when all say the same)
    boxes = []
    for i in range(n):
        vals = sorted(v for (k, r), v in want.items() if r == i)
        got = {q["kind"]: q for q in f["labels"] if q["row"] == i}
        assert len(got) == len([q for q in f["labels"] if q["row"] == i])
        row = [q for q in f["dots"] if q["row"] == i]
        value = {"all": vals[0], "hi": vals[-1], "lo": vals[0], "mid": vals[1] if len(vals) == 3 else None}
        if vals[0] == vals[-1]:
            assert set(got) == ({"all"} if len(vals) > 1 else {"hi"})
        else:
            assert {"lo", "hi"} <= set(got) <= {"lo", "hi", "mid"}
            assert "mid" not in got or (len(vals) == 3 and vals[0] < vals[1] < vals[2])
        for kind, q in got.items():
            b = q["box"]
            own = [o for o in row if o["v"] == value[kind]]
            rest = [o for o in row if o["v"] != value[kind]]
            assert q["text"] == fixed(value[kind], d) and q["k"] in [o["k"] for o in own]
            # every number stands nearest its own dot: nearer than to any other dot of the row
            assert min(_gap(b, o) for o in own) < min([_gap(b, o) for o in rest] or [float("inf")]), (q, row)
            # ... right beside, above or below it (the dots of one value share one number)
            assert min(_gap(b, o) - _rad(o) for o in own) <= 5, (q, own)
            # the lowest stands at the left of its dot and the highest at the right, wherever the plot keeps its side room
            if kind in ("hi", "all"):
                assert b["l"] >= max(o["x"] for o in own) + DOT
            elif kind == "lo":
                assert b["r"] <= min(o["x"] for o in own) - DOT
            else:
                assert b["l"] <= own[0]["x"] <= b["r"]
            # inside the canvas and inside its row's band (below the name's line)
            assert b["l"] >= 0 and b["r"] <= f["w"] and b["t"] >= bands[i]["top"] + head and b["b"] <= bands[i]["bottom"]
    for q in f["labels"]:
        b = q["box"]
        for o in f["dots"]:
            assert _gap(b, o) >= _rad(o) + 1 - 0.01, (q, o)
        boxes.append(b)
    # the names of the rows: beside the plot, or above each row on a narrow chart
    cut = False
    assert [q["i"] for q in f["names"]] == list(range(n))
    for q, label in zip(f["names"], p["labels"]):
        b = q["box"]
        if q["text"] != label:
            cut = True
            assert q["text"].endswith("…") and label.startswith(q["text"][:-1])
        assert b["l"] >= 0 and b["r"] <= f["w"] and b["t"] >= -3
        mid = (b["t"] + b["b"]) / 2
        if f["above"]:
            # (on the line kept for it at the top of its row's band: no dot and no number reaches it)
            assert b["t"] >= bands[q["i"]]["top"] and b["b"] <= bands[q["i"]]["top"] + HEAD
        else:
            assert mid == pytest.approx(f["rows"][q["i"]], abs=0.01) and b["r"] <= left
        for o in f["dots"]:
            assert _gap(b, o) >= _rad(o) - 0.01, (q, o)
        boxes.append(b)
    for a in range(len(boxes)):
        for b in range(a + 1, len(boxes)):
            assert _overlap(boxes[a], boxes[b]) == 0, (boxes[a], boxes[b])
    # the legend box: the spec's notes, the sources (a round swatch each), the rows' names while one is cut, the hollow notes
    lines = f["legend"].split("\n")
    notes = list(dict.fromkeys(p["notes"]))
    assert lines[:len(notes)] == [t.strip() for t in notes]
    assert lines[len(notes):len(notes) + m] == [s["name"].strip() for s in p["series"]]
    assert f["kinds"][:len(notes) + m] == ["text"] * len(notes) + ["source"] * m and "source" not in f["kinds"][len(notes) + m:]
    assert [c for c, _ in f["swatches"]] == ["rgb(%d, %d, %d)" % tuple(_rgb(CAT[k % 8])) for k in range(m)]
    assert all(r == "50%" for _, r in f["swatches"])
    rest = lines[len(notes) + m:]
    if cut:
        assert rest[1:1 + n] == [str(t).strip() for t in p["labels"]]
    flags = [(s["basis"][i] not in (None, "公表"), bool((s["sources"][i] or {}).get("forecast")))
             for s in p["series"] for i in range(n) if s["values"][i] is not None]
    assert (NOTE_HOLLOW in rest) == any(b and not fc for b, fc in flags)
    assert (NOTE_FORECAST in rest) == any(fc for _, fc in flags)
    assert (f["xt"] or "") == (p.get("unit") or "").strip()
    assert _table(f) == spread_table(p) and f["table"]["w"] <= 1 and f["table"]["h"] <= 1 and f["table"]["scopes"]
    # the pixels: a filled dot wears its source's colour, a hollow one the panel's; the chosen dot has its ring
    back = _rgb(SURFACE[scheme])
    for q in f["dots"]:
        others = [o for o in f["dots"] if o is not q and ((o["x"] - q["x"]) ** 2 + (o["y"] - q["y"]) ** 2) ** 0.5 < 22]
        if others:
            continue
        col = _rgb(CAT[q["k"] % 8])
        assert _far(q["centre"], back if q["open"] else col) <= 6, q
        if q["chosen"]:
            assert _far(q["ring"], col) < _far(q["ring"], back), q
        elif not any(_gap(b, {"x": q["x"] + 6, "y": q["y"] - 6}) < 2 for b in boxes):
            assert _far(q["ring"], col) > 60, q


def random_area(rnd, k):
    m, n = rnd.randint(2, 6), rnd.choice([3, 4, 5, 8, 12, 24])
    labels, x = years(n, 2001) if n <= 8 else quarters(n)
    d = rnd.choice([0, 0, 1, 2])
    scale = 10 ** rnd.uniform(0, 6)
    words = ["国内", "北米", "欧州", "アジア太平洋地域", "Latin America & Caribbean", "その他"]
    parts = []
    for i in range(m):
        v, vals = scale * rnd.uniform(0.05, 1), []
        for _ in range(n):
            v = max(0.0, v * (1 + rnd.uniform(-0.25, 0.3)))
            vals.append(0.0 if rnd.random() < 0.06 else round(v, rnd.choice([0, 1, 3])))
        parts.append((words[i], vals))
    parts.sort(key=lambda q: -q[1][-1])
    if max(sum(vals[j] for _, vals in parts) for j in range(n)) <= 0:
        parts[0][1][0] = 5.0
    basis = {name: [rnd.choice(["公表"] * 8 + ["二次", "換算"]) for _ in range(n)] for name, _ in parts}
    return area(f"ra{k}", labels, x, parts, basis=basis, decimals=d, part_of=f"会社{k} 売上高")


def random_spread(rnd, k):
    n, m = rnd.randint(1, 8), rnd.randint(2, 6)
    d = rnd.choice([0, 1, 2])
    names = ["白書", "調査会社A", "調査会社B", "example.org", "業界団体", "四季報"][:m]
    cols = [[None] * n for _ in range(m)]
    sign = rnd.choice([1, 1, -1])
    for i in range(n):
        base = sign * rnd.uniform(5, 5000) * rnd.choice([1, 1, 0.01])
        ks = rnd.sample(range(m), rnd.randint(1 if n > 1 else 2, m))
        for k2 in ks:
            mode = rnd.random()
            v = base if mode < 0.3 else base * (1 + rnd.uniform(-0.003, 0.003)) if mode < 0.45 else base * (1 + rnd.uniform(-0.6, 0.6))
            cols[k2][i] = round(v, rnd.choice([0, 1, 2]))
    if len({v for c in cols for v in c if v is not None}) < 2:
        cols[0][0] = (cols[0][0] or 0) + 7.0
    chosen = [rnd.choice([None] + [k2 for k2 in range(m) if cols[k2][i] is not None]) for i in range(n)]
    basis = {name: [rnd.choice(["公表"] * 5 + ["推定"]) for _ in range(n)] for name in names}
    forecast = {name: [rnd.random() < 0.2 for _ in range(n)] for name in names}
    return spread(f"rs{k}", [f"項目{i + 1}" for i in range(n)], list(zip(names, cols)), chosen, decimals=d, basis=basis,
                  forecast=forecast)


class TestAreaBrowser:

    @pytest.mark.parametrize("width,scheme", [(900, "light"), (390, "light"), (900, "dark"), (390, "dark")])
    def test_the_limits_are_drawn_as_measured(self, browser, tmp_path, width, scheme):
        panels = area_gallery()
        page, errors, requests = _open(browser, tmp_path, panels, width, scheme)
        assert errors == [] and len(requests) == 1 and page.evaluate(FITS) and page.evaluate(INSIDE)
        got = {p["id"]: page.evaluate(AREA_JS, p["id"]) for p in panels}
        for p in panels:
            _check_area(p, got[p["id"]], width, scheme)
        # the stripes were looked at (three parts have values that are not 公表)
        striped = [(s["i"], s["j"]) for s in got["arbasis"]["spots"]
                   if area_basis()["series"][s["i"]]["basis"][s["j"]] != "公表"]
        assert {(0, 0), (1, 2), (1, 3), (2, 5)} <= set(striped) or width < 500
        if width == 900:
            assert {(1, 2), (1, 3)} <= set(striped) and len(got["s5_ar"]["spots"]) >= 12
            # the example at a wide page: nothing is cut, no label had to move, the ticks are the periods
            ex = got["s5_ar"]
            assert [q["text"] for q in sorted(ex["labels"], key=lambda q: q["i"])] == ["国内  400", "北米  300", "欧州  200"]
            assert not any(q["moved"] for q in ex["labels"]) and ex["xticks"] == ["2021", "2022", "2023", "2024"]
            assert sorted(q["text"] for q in ex["totals"]) == ["700", "900"]
            assert got["ar6"]["xticks"][:3] == ["2019Q1", "2019Q4", "2020Q3"]
            # one dominant part with tiny ones: the labels of the tiny bands were moved apart
            assert sum(q["moved"] for q in got["ardom"]["labels"]) >= 3
        # long names are cut on the drawing and whole in the legend box
        long = got["arlong"]
        assert any(q["text"].endswith("…  420") for q in long["labels"]) and "name" in long["kinds"]
        assert "国内向け産業用ロボット・自動化システム事業 420" in long["legend"].split("\n")
        # the text of a label wears a tone of its band that reads on the panel
        back = _rgb(SURFACE[scheme])
        for c in CAT:
            t = page.evaluate("c => textTone(c)", c)
            assert t == "rgb(%d,%d,%d)" % tuple(tone(c, scheme)) and contrast(tone(c, scheme), back) >= 4.5
        page.close()

    @pytest.mark.parametrize("width", [900, 390])
    def test_a_seeded_random_set(self, browser, tmp_path, width):
        rnd = random.Random(20250 + width)
        panels = [random_area(rnd, k) for k in range(8)]
        page, errors, _ = _open(browser, tmp_path, panels, width)
        assert errors == [] and page.evaluate(FITS) and page.evaluate(INSIDE)
        for p in panels:
            _check_area(p, page.evaluate(AREA_JS, p["id"]), width)
        page.close()

    def test_the_tooltip_of_a_period(self, browser, tmp_path):
        p = area_example()
        page, errors, _ = _open(browser, tmp_path, [p], 900)
        f = page.evaluate(AREA_JS, "s5_ar")
        box = page.evaluate("(() => { const b = document.getElementById('cv_s5_ar').getBoundingClientRect(); return [b.left, b.top]; })()")
        q = f["sets"][0]["pts"][3]
        page.mouse.move(box[0] + q["x"] - 6, box[1] + q["y"] + 30)        # (inside the lowest band, near the last period)
        page.wait_for_timeout(500)
        tip = page.evaluate("""(() => { const t = Chart.getChart('cv_s5_ar').tooltip;
          return { on: t.opacity > 0, title: t.title, body: t.body.map(b => b.lines.join('|')), footer: t.footer }; })()""")
        assert tip == {"on": True, "title": ["2024"], "body": ["欧州: 200 億円", "北米: 300 億円（二次）", "国内: 400 億円"],
                       "footer": ["計: 900 億円"]}
        assert errors == []
        page.close()


class TestSpreadBrowser:

    @pytest.mark.parametrize("width,scheme", [(900, "light"), (390, "light"), (900, "dark"), (390, "dark")])
    def test_the_limits_are_drawn_as_measured(self, browser, tmp_path, width, scheme):
        panels = spread_gallery()
        page, errors, requests = _open(browser, tmp_path, panels, width, scheme)
        assert errors == [] and len(requests) == 1 and page.evaluate(FITS) and page.evaluate(INSIDE)
        got = {p["id"]: page.evaluate(SPREAD_JS, p["id"]) for p in panels}
        for p in panels:
            _check_spread(p, got[p["id"]], width, scheme)
        # dots on each other: two, three and six sources with one value stand apart vertically, at the same x —
        # the chosen one on the row's line, the others in lanes above and below it (above first), none on another
        co = got["spco"]
        for i, count, offs in ((0, 2, [0, 17]), (1, 3, [17, 0, -17]), (2, 6, [17, -17, 31, 0, -31, 45])):
            same = sorted((q for q in co["dots"] if q["row"] == i and q["v"] in (120, 200, 150)), key=lambda q: q["k"])
            assert len(same) == count and len({round(q["x"], 2) for q in same}) == 1
            assert [co["rows"][i] - q["y"] for q in same] == pytest.approx(offs, abs=0.01)
            ys = sorted(q["y"] for q in same)
            assert all(b - a >= 2 * DOT + 2 + LANE_GAP for a, b in zip(ys, ys[1:]))
        assert [q["kind"] for q in co["labels"] if q["row"] == 2] == ["all"]
        # (the row of six is taller than the row of two: its lanes need the room)
        tall = [r["bottom"] - r["top"] for r in co["bands"]]
        assert tall[2] > tall[0] + 40 and tall[2] == max(tall)
        # a single source in a row: its dot, its number, no line
        single = got["spsingle"]
        assert [q["text"] for q in single["labels"] if q["row"] == 0] == ["310"] and 0 not in [q["row"] for q in single["lines"]]
        if width == 900:
            # the example: three dots in the first row, all three numbers
            ex = got["s5_sp"]
            assert sorted((q["kind"], q["text"]) for q in ex["labels"] if q["row"] == 0) == [("hi", "1,900"), ("lo", "1,500"), ("mid", "1,700")]
            assert [q["text"] for q in ex["names"]] == ["2025", "2030", "2035"]
        # long names: the sources are whole in the legend; a row name that is cut is listed in full
        long = got["splong"]
        assert "research.very-long-subdomain.example-institute.org" in long["legend"].split("\n")
        if any(q["text"].endswith("…") for q in long["names"]):
            assert "株式会社グローバル・ホールディングス・ジャパン" in long["legend"].split("\n")
        page.close()

    @pytest.mark.parametrize("width", [900, 390])
    def test_a_seeded_random_set(self, browser, tmp_path, width):
        rnd = random.Random(50520 + width)
        panels = [random_spread(rnd, k) for k in range(10)]
        page, errors, _ = _open(browser, tmp_path, panels, width)
        assert errors == [] and page.evaluate(FITS) and page.evaluate(INSIDE)
        for p in panels:
            _check_spread(p, page.evaluate(SPREAD_JS, p["id"]), width)
        page.close()

    def test_the_tooltip_of_a_dot(self, browser, tmp_path):
        page, errors, _ = _open(browser, tmp_path, [spread_example()], 900)
        f = page.evaluate(SPREAD_JS, "s5_sp")
        box = page.evaluate("(() => { const b = document.getElementById('cv_s5_sp').getBoundingClientRect(); return [b.left, b.top]; })()")
        q = next(d for d in f["dots"] if d["k"] == 2 and d["row"] == 2)
        page.mouse.move(box[0] + q["x"], box[1] + q["y"])
        page.wait_for_timeout(500)
        tip = page.evaluate("""(() => { const t = Chart.getChart('cv_s5_sp').tooltip;
          return { on: t.opacity > 0, title: t.title, body: t.body.map(b => b.lines.join('|')) }; })()""")
        assert tip == {"on": True, "title": [], "body": ["2035 — example.org: 5,200 万台"]}
        assert errors == []
        page.close()

    def test_a_resize_lays_the_rows_out_again(self, browser, tmp_path):
        p = spread_coincide()
        page, errors, _ = _open(browser, tmp_path, [p], 900)
        _check_spread(p, page.evaluate(SPREAD_JS, "spco"), 900)
        page.set_viewport_size({"width": 390, "height": 900})
        page.wait_for_timeout(1500)
        _check_spread(p, page.evaluate(SPREAD_JS, "spco"), 390)
        page.set_viewport_size({"width": 700, "height": 900})
        page.wait_for_timeout(1500)
        _check_spread(p, page.evaluate(SPREAD_JS, "spco"), 700)
        assert errors == [] and page.evaluate(FITS)
        page.close()


class TestBothBrowser:

    @pytest.mark.parametrize("width", [900, 390])
    def test_no_markup_from_the_data_is_executed(self, browser, tmp_path, width):
        a, s = _evil_panels()
        page, errors, requests = _open(browser, tmp_path, [a, s], width)
        assert errors == [] and len(requests) == 1 and page.evaluate(FITS)
        assert page.evaluate("typeof window.__x") == "undefined"
        assert page.evaluate("document.querySelectorAll('img, b, section script').length") == 0
        fa, fs = page.evaluate(AREA_JS, "s5_ar"), page.evaluate(SPREAD_JS, "s5_sp")
        _check_area(a, fa, width)
        _check_spread(s, fs, width)
        assert fa["head"] == EVIL + "（" + EVIL + "）" and fa["legend"].split("\n")[:2] == [EVIL, "<!-- n -->"]
        assert fa["table"]["cols"][0] == EVIL and fa["table"]["rows"][0][0] == EVIL
        assert fa["table"]["rows"][2][1][1] == "120（" + EVIL + "）"
        assert fs["legend"].split("\n")[:3] == [EVIL, "<!-- n -->", EVIL] and fs["xt"] == EVIL
        assert fs["table"]["cols"][0] == EVIL and fs["table"]["rows"][0][0] == EVIL
        page.close()

    def test_a_broken_panel_stops_nothing(self, browser, tmp_path):
        bad_a = dict(area_example(), id="bad_a", totals=[700.0, 760.0, 820.0, 950.0])
        bad_s = dict(spread_example(), id="bad_s", chosen=[0, 0, 0])
        panels = old_panels() + [bad_a, area_example(), scatter(), bad_s, spread_example(), line_period()]
        page, errors, _ = _open(browser, tmp_path, panels, 900)
        assert len(errors) == 2 and sum("panel bad_a" in e for e in errors) == 1 and sum("panel bad_s" in e for e in errors) == 1
        drawn = page.evaluate("""() => ['o_b', 'o_l', 'bad_a', 's5_ar', 's2_sc', 'bad_s', 's5_sp', 's1_lp']
          .map(id => !!Chart.getChart('cv_' + id))""")
        assert drawn == [True, True, False, True, True, False, True, True]
        _check_area(area_example(), page.evaluate(AREA_JS, "s5_ar"), 900)
        _check_spread(spread_example(), page.evaluate(SPREAD_JS, "s5_sp"), 900)
        # the scatter and the period line beside them are what they were
        sc = page.evaluate("""() => { const c = Chart.getChart('cv_s2_sc'), els = c.getDatasetMeta(0).data, l = Chart.getChart('cv_s1_lp');
          return { r: els.map(e => e.options.radius), plugins: c.config.plugins.map(p => p.id), placed: c.$placed.length,
            parsing: c.options.parsing, line: [l.config.type, l.options.scales.y.stacked, l.config.plugins.length, l.options.parsing] }; }""")
        assert sc["r"] == [5, 5, 5, 6] and sc["plugins"] == ["names"] and sc["placed"] == 4 and sc["parsing"] is not False
        assert sc["line"][0] == "line" and not sc["line"][1] and sc["line"][2] == 0 and sc["line"][3] is not False
        page.close()


class TestALongWordNeverWidensThePage:

    @pytest.mark.parametrize("width,scheme", [(390, "light"), (390, "dark"), (900, "light")])
    def test_one_long_unbreakable_name(self, browser, tmp_path, width, scheme):
        a = area_example()
        a["series"][1]["name"] = LONG_WORD
        a.update(id="lw_a", unit=LONG_WORD, part_of=LONG_WORD, notes=[AREA_SUM_NOTE, LONG_WORD])
        a["labels"][3] = LONG_WORD[:30]
        s = spread_example()
        s["series"][1]["name"] = LONG_WORD
        s["labels"][1] = LONG_WORD
        s.update(id="lw_s", unit=LONG_WORD, notes=[SPREAD_NOTE, LONG_WORD])
        page, errors, _ = _open(browser, tmp_path, [a, s, area_long(), spread_long(), area_large()], width, scheme)
        assert errors == [] and page.evaluate(FITS) and page.evaluate(INSIDE)
        fa = page.evaluate(AREA_JS, "lw_a")
        _check_area(a, fa, width, scheme)
        cut = next(q for q in fa["labels"] if q["name"] == LONG_WORD)
        assert cut["text"].endswith("…  300") and LONG_WORD + " 300" in fa["legend"].split("\n")
        # (a period's text that is far too long is cut on the axis; the table has it whole)
        # (on a narrow chart the axis may leave that tick out altogether)
        assert all(len(t) <= 14 for t in fa["xticks"]) and fa["table"]["cols"][3] == LONG_WORD[:30]
        assert width < 500 or fa["xticks"][-1] == LONG_WORD[:13] + "…"
        fs = page.evaluate(SPREAD_JS, "lw_s")
        _check_spread(s, fs, width, scheme)
        assert fs["names"][1]["text"].endswith("…") and fs["legend"].split("\n").count(LONG_WORD) >= 2
        _check_area(area_long(), page.evaluate(AREA_JS, "arlong"), width, scheme)
        _check_spread(spread_long(), page.evaluate(SPREAD_JS, "splong"), width, scheme)
        _check_area(area_large(), page.evaluate(AREA_JS, "arbig"), width, scheme)
        page.close()


# --------------------------------------------------------------------------
# spread: sources that say nearly the same (a pile of dots); area: many periods
# --------------------------------------------------------------------------

PILE_NAMES = ["白書", "調査会社Aの年次レポート（a.example.com）", "調査会社B", "業界団体統計（stat.example.org）", "四季報", "example.org"]


def spread_pile():
    """Five sources within about 1 % of each other and one far away (the
    chosen one is in the pile); a pile with the outlier inside the group's
    reach; a row where every source says the same."""
    return spread("pile", ["世界市場 2030", "国内市場 2030", "全出典が同じ値"],
                  [(PILE_NAMES[0], [5010, 300, 150]), (PILE_NAMES[1], [5000, 300, 150]), (PILE_NAMES[2], [5030, 304, 150]),
                   (PILE_NAMES[3], [4990, 620, 150]), (PILE_NAMES[4], [5020, None, 150]), (PILE_NAMES[5], [7400, 298, None])],
                  [1, 0, 2], unit="億ドル", title="世界市場規模の予測（億ドル）")


def spread_agree():
    """Every source of the panel says the same: the spec widens the range
    (lo < hi), the dots stand in lanes and the number is printed once."""
    p = spread("agree", ["2030"], [(PILE_NAMES[1], [1200.0]), (PILE_NAMES[3], [1200.0]), (PILE_NAMES[0], [1200.0]),
                                   (PILE_NAMES[5], [1200.0])], [0], row_kind="period", decimals=1)
    assert p["x_range"][0] < 1200.0 < p["x_range"][1]
    return p


def random_pile(rnd, k):
    """Rows whose sources mostly agree to within a percent or so (some
    exactly), now and then with one far away; any of them may be the chosen one."""
    n, m, d = rnd.randint(1, 6), rnd.randint(2, 6), rnd.choice([0, 1, 2])
    cols = [[None] * n for _ in range(m)]
    for i in range(n):
        base = rnd.choice([1, 1, -1]) * rnd.uniform(20, 9000)
        ks = rnd.sample(range(m), rnd.randint(2, m))
        tight = rnd.choice([0.0, 0.002, 0.01, 0.03])
        for k2 in ks:
            cols[k2][i] = round(base * (1 + rnd.uniform(-tight, tight)), rnd.choice([0, 1, 2]))
        if rnd.random() < 0.5:
            cols[rnd.choice(ks)][i] = round(base * rnd.choice([0.4, 0.7, 1.5, 2.2]), 1)
    chosen = [rnd.choice([None] + [k2 for k2 in range(m) if cols[k2][i] is not None] * 2) for i in range(n)]
    basis = {name: [rnd.choice(["公表"] * 4 + ["推定"]) for _ in range(n)] for name in PILE_NAMES[:m]}
    return spread(f"rp{k}", [f"項目{i + 1}" for i in range(n)], list(zip(PILE_NAMES[:m], cols)), chosen, decimals=d, basis=basis)


class TestSpreadPiles:

    @pytest.mark.parametrize("width,scheme", [(390, "light"), (390, "dark"), (520, "light"), (900, "light"), (900, "dark")])
    def test_close_values_stand_in_lanes(self, browser, tmp_path, width, scheme):
        panels = [spread_pile(), spread_agree()]
        page, errors, _ = _open(browser, tmp_path, panels, width, scheme)
        assert errors == [] and page.evaluate(FITS) and page.evaluate(INSIDE)
        got = {p["id"]: page.evaluate(SPREAD_JS, p["id"]) for p in panels}
        for p in panels:
            # (no two dots overlap, every dot inside its band, the chosen one on the line, every number nearest its own dot)
            _check_spread(p, got[p["id"]], width, scheme)
        f = got["pile"]
        row = sorted((q for q in f["dots"] if q["row"] == 0), key=lambda q: q["k"])
        pile, far = row[:5], row[5]
        # the five that nearly agree would stand on each other: five heights, the chosen one on the row's line
        assert max(q["x"] for q in pile) - min(q["x"] for q in pile) < 2 * DOT
        assert len({round(q["y"], 1) for q in pile}) == 5 and pile[1]["chosen"] and pile[1]["y"] == pytest.approx(f["rows"][0], abs=0.01)
        assert far["dy"] == 0
        # the lowest of the pile: its number beside its own dot, at that dot's height — not beside the ringed one
        lo = next(q for q in f["labels"] if q["row"] == 0 and q["kind"] == "lo")
        assert lo["text"] == "4,990" and lo["k"] == 3
        assert (lo["box"]["t"] + lo["box"]["b"]) / 2 == pytest.approx(pile[3]["y"], abs=0.01)
        assert 0 < pile[3]["x"] - lo["box"]["r"] <= DOT + 1 + RING + 3.01
        assert _gap(lo["box"], pile[3]) < min(_gap(lo["box"], q) for q in row if q is not pile[3])
        hi = next(q for q in f["labels"] if q["row"] == 0 and q["kind"] == "hi")
        assert hi["text"] == "7,400" and (hi["box"]["t"] + hi["box"]["b"]) / 2 == pytest.approx(far["y"], abs=0.01)
        # four or five dots: the lowest and the highest only
        assert sorted(q["kind"] for q in f["labels"] if q["row"] == 1) == ["hi", "lo"]
        # the rows are as tall as their lanes need: the canvas grew with them
        tall = [r["bottom"] - r["top"] for r in f["bands"]]
        assert min(tall) > ROW + 20 and f["h"] > max(150, ROW * 3 + 64) and f["h"] == f["box"]
        # every source says the same: the dots in lanes at one x, one number at the right of them
        for g, i, count in ((f, 2, 5), (got["agree"], 0, 4)):
            same = [q for q in g["dots"] if q["row"] == i]
            assert len(same) == count and len({round(q["x"], 2) for q in same}) == 1 and len({round(q["y"], 1) for q in same}) == count
            only = [q for q in g["labels"] if q["row"] == i]
            assert [q["kind"] for q in only] == ["all"] and only[0]["box"]["l"] >= same[0]["x"] + DOT
            assert g["lines"] and all(q["x0"] == q["x1"] for q in g["lines"] if q["row"] == i)
        assert got["agree"]["labels"][0]["text"] == "1,200.0"
        # (long source names 「title（host）」 are whole in the legend box)
        assert PILE_NAMES[1] in f["legend"].split("\n") and PILE_NAMES[3] in f["legend"].split("\n")
        page.close()

    @pytest.mark.parametrize("width", [390, 520, 900])
    def test_a_sweep_of_piles(self, browser, tmp_path, width):
        rnd = random.Random(7700 + width)
        panels = [random_pile(rnd, k) for k in range(24)]
        moved = rings = numbers = 0
        for part in (panels[:12], panels[12:]):
            page, errors, _ = _open(browser, tmp_path, part, width)
            assert errors == [] and page.evaluate(FITS) and page.evaluate(INSIDE)
            for p in part:
                f = page.evaluate(SPREAD_JS, p["id"])
                _check_spread(p, f, width)
                moved += sum(1 for q in f["dots"] if q["dy"])
                rings += sum(1 for q in f["dots"] if q["chosen"])
                numbers += len(f["labels"])
            page.close()
        # (the sweep did look at piles, at chosen dots and at numbers)
        assert moved >= 40 and rings >= 20 and numbers >= 60

    def test_a_resize_lays_the_lanes_out_again(self, browser, tmp_path):
        p = spread_pile()
        page, errors, _ = _open(browser, tmp_path, [p], 900)
        first = page.evaluate(SPREAD_JS, "pile")
        _check_spread(p, first, 900)
        page.set_viewport_size({"width": 390, "height": 900})
        page.wait_for_timeout(1500)
        narrow = page.evaluate(SPREAD_JS, "pile")
        _check_spread(p, narrow, 390)
        # (a narrow chart keeps a line for each name above its row: the canvas is taller)
        assert narrow["above"] and narrow["h"] >= first["h"] + 3 * HEAD - 1
        page.set_viewport_size({"width": 900, "height": 900})
        page.wait_for_timeout(1500)
        again = page.evaluate(SPREAD_JS, "pile")
        _check_spread(p, again, 900)
        assert again["h"] == first["h"] and [q["dy"] for q in again["dots"]] == [q["dy"] for q in first["dots"]]
        assert errors == [] and page.evaluate(FITS)
        page.close()

    def test_a_height_written_by_hand_is_the_least(self, browser, tmp_path):
        # (a panel height larger than the rows need is kept: the rows share it)
        p = dict(spread_example(), height=520)
        page, errors, _ = _open(browser, tmp_path, [p], 900)
        f = page.evaluate("""id => { const c = Chart.getChart('cv_' + id); return { h: c.height, least: c.$least,
          rows: c.$spread.rows.map(r => r.bottom - r.top), dy: c.$spread.dots.map(q => q.dy) }; }""", "s5_sp")
        assert errors == [] and f["h"] == f["least"] == 520 and min(f["rows"]) > 140 and max(f["rows"]) - min(f["rows"]) < 0.01
        assert f["dy"] == [0] * 7
        page.close()


def area_periods(pid, labels, x):
    n = len(labels)
    return area(pid, labels, x, [("国内", [100 + 5 * j for j in range(n)]), ("海外", [60 + 3 * j for j in range(n)]),
                                 ("その他", [20 + j for j in range(n)])])


def area_tick_gallery():
    months = [f"{2019 + k // 12}年{k % 12 + 1}月" for k in range(36)]
    return [area_periods("tk12", *quarters(12)), area_periods("tk24", *quarters(24)), area_periods("tk16", *quarters(16)),
            area_periods("tk8", *years(8)), area_periods("tk36", months, [2019 + k / 12 for k in range(36)]),
            area_periods("tk2", *years(2)), area_periods("tk1", *years(1)),
            area_periods("tklong", [f"{2015 + k}年度（第{k + 1}期）" for k in range(10)], [float(2015 + k) for k in range(10)])]


class TestAreaTicks:

    @pytest.mark.parametrize("width,scheme", [(390, "light"), (390, "dark"), (520, "light"), (900, "light")])
    def test_the_period_texts_never_touch(self, browser, tmp_path, width, scheme):
        panels = area_tick_gallery() + [area6x24("tk6")]
        page, errors, _ = _open(browser, tmp_path, panels, width, scheme)
        assert errors == [] and page.evaluate(FITS) and page.evaluate(INSIDE)
        shown = {}
        for p in panels:
            f = page.evaluate(AREA_JS, p["id"])
            _check_area(p, f, width, scheme)
            # (measured boxes: no two texts closer than the gap; the first and the last period are there)
            idx = shown[p["id"]] = _check_area_ticks(p, f)
            boxes = f["ticks"]["drawn"]
            assert all(b["l"] - a["r"] >= AREA_TICK_GAP - 0.01 for a, b in zip(boxes, boxes[1:]))
            assert idx[0] == 0 and idx[-1] == len(p["labels"]) - 1
            assert boxes[0]["text"] == p["labels"][0] and boxes[-1]["text"] == p["labels"][-1]
            # (the texts stay on the canvas)
            assert boxes[0]["l"] >= 0 and boxes[-1]["r"] <= f["w"]
        assert shown["tk2"] == [0, 1] and shown["tk1"] == [0]
        # never more than the periods allow, and not thinned to nothing on a wide page
        assert all(len(v) <= 9 for v in shown.values())
        if width == 900:
            assert len(shown["tk12"]) >= 5 and len(shown["tk24"]) >= 5 and shown["tk8"] == list(range(8))
        page.close()

    @pytest.mark.parametrize("width", [390, 520, 900])
    def test_a_seeded_random_set(self, browser, tmp_path, width):
        rnd = random.Random(31300 + width)
        panels = []
        for k in range(10):
            n = rnd.choice([5, 9, 12, 13, 16, 20, 24, 30])
            kind = rnd.choice(["q", "y", "m"])
            if kind == "q":
                labels, x = quarters(n, rnd.randint(1998, 2020))
            elif kind == "y":
                labels, x = years(n, rnd.randint(1990, 2010))
            else:
                labels, x = [f"{2020 + j // 12}-{j % 12 + 1:02d}" for j in range(n)], [2020 + j / 12 for j in range(n)]
            panels.append(area_periods(f"tr{k}", labels, x))
        page, errors, _ = _open(browser, tmp_path, panels, width)
        assert errors == [] and page.evaluate(FITS)
        for p in panels:
            idx = _check_area_ticks(p, page.evaluate(AREA_JS, p["id"]))
            assert idx[0] == 0 and idx[-1] == len(p["labels"]) - 1
        page.close()

    def test_a_resize_thins_the_texts_again(self, browser, tmp_path):
        p = area_periods("tk24", *quarters(24))
        page, errors, _ = _open(browser, tmp_path, [p], 900)
        wide = _check_area_ticks(p, page.evaluate(AREA_JS, "tk24"))
        page.set_viewport_size({"width": 390, "height": 900})
        page.wait_for_timeout(1500)
        narrow = _check_area_ticks(p, page.evaluate(AREA_JS, "tk24"))
        assert len(narrow) < len(wide) and narrow[0] == 0 and narrow[-1] == 23
        page.set_viewport_size({"width": 900, "height": 900})
        page.wait_for_timeout(1500)
        assert _check_area_ticks(p, page.evaluate(AREA_JS, "tk24")) == wide
        assert errors == [] and page.evaluate(FITS)
        page.close()
