"""
Chart stage 1, end to end: one chapter through the path main uses
(``DeepResearchTool._spec_charts``: catalog from evidence, fake chart
designer, validate_panels, apply_facts, both renderers, chart_yield.json).

- each new form (donut, slope, ridge, line_period) is drawn by BOTH
  renderers, in the same form, from the very panel the spec made;
- the automatic replacements happen and are recorded with
  form_requested / form / form_reason; rejected panels keep their reason;
  a bar is drawn only when asked for or as the recorded donut fallback;
- with the switch off, and with the classic style, the prompt, the
  accepted forms, the yield keys and the page of old forms are today's;
- the renderers' form tuples and the slope note agree with forms.py;
  chart_census counts what forms.candidate_counts counts;
- a report embeds the new charts as any other (title, alt text, caption
  block, Word, Appendix D).

No paid API, no network: a fake LLM only.
"""

import importlib
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("matplotlib")

import deep_research_tool.chartkit as CK                                    # noqa: E402
from deep_research_tool.chartkit import STAGE1_FORMS, forms, render_png, spec  # noqa: E402
from deep_research_tool.evidence.numerical_extractor import (                # noqa: E402
    NumericalDataPoint, NumericalDataStore)
from deep_research_tool.scripts import chart_census                         # noqa: E402

# the package exports the two render functions under the modules' names
RH = importlib.import_module("deep_research_tool.chartkit.render_html")
RP = importlib.import_module("deep_research_tool.chartkit.render_png")

HERE = Path(RH.__file__).parent
REPO = HERE.parent.parent
GOV = "https://www.meti.go.jp/statistics/a"
FIRM, FIRM2 = "https://firm.example.com/report", "https://other.example.net/note"
BARS = ("bar", "hbar", "stacked_bar", "stacked_hbar")
MARKER = "値は含めない）:\n"


def _dp(subject, metric, year, value, unit="億円", url=GOV, **kw):
    kw.setdefault("raw_text", f"{value}{unit}")
    kw.setdefault("section_id", "1")
    return NumericalDataPoint(value=value, unit=unit, metric_name=metric, subject=subject, year=year,
                              source_url=url, source_title=url.split("/")[2], **kw)


def _store():
    """One chapter's evidence with every new form's shape in it."""
    # a market share: one research firm reports the whole, a ministry
    # page has another number for A社 (the comparison mixes two sources)
    pts = [_dp(e, "国内シェア", 2024, v, "%", FIRM, evidence_id="ev_firm")
           for e, v in (("A社", 45.2), ("B社", 30.1), ("C社", 14.6), ("その他", 10.1))]
    pts.append(_dp("A社", "国内シェア", 2024, 47.0, "%", GOV, evidence_id="ev_gov"))
    # two periods only; B社's two points come from two research firms
    pts += [_dp("A社", "売上高", 2020, 100), _dp("A社", "売上高", 2024, 130),
            _dp("B社", "売上高", 2020, 80, url=FIRM), _dp("B社", "売上高", 2024, 60, url=FIRM2)]
    # five companies, four years, one metric
    for i, e in enumerate("PQRST"):
        pts += [_dp(f"{e}社", "生産量", y, 50 + 20 * i + (y - 2020) * (i + 1), "万トン")
                for y in (2020, 2021, 2022, 2023)]
    # quarters (B社 has no 2024Q1: a gap at the end)
    pts += [_dp("A社", "出荷台数", 2023 + (q > 4), v, "万台", quarter=f"Q{(q - 1) % 4 + 1}")
            for q, v in ((1, 12), (2, 13.5), (3, 15), (4, 14), (5, 16))]
    pts += [_dp("B社", "出荷台数", 2023, v, "万台", quarter=f"Q{q}")
            for q, v in ((1, 9), (2, 9.5), (3, 10), (4, 10.2))]
    pts += [_dp(e, "従業員数", 2024, v, "人") for e, v in (("A社", 1200), ("B社", 800))]
    store = NumericalDataStore(research_topic="市場")
    for p in pts:
        store.add(p)
    return store


class _LLM:
    """Fake chart designer: ``plan`` = [(id, form, selector)], where the
    selector picks catalog items (a metric name = its time series, or a
    series name)."""

    def __init__(self, plan):
        self.plan, self.calls = plan, []

    def generate(self, prompt, system_prompt=None, **kw):
        cat = json.loads(prompt.split(MARKER, 1)[1])
        self.calls.append((system_prompt, cat))
        panels = []
        for pid, form, pick in self.plan:
            its = [it for it in cat if it["name"] == pick] or \
                [it for it in cat if it["kind"] == "時系列" and it["metric"] == pick]
            if isinstance(pick, tuple):
                its = [it for it in cat if it["name"] in pick]
            panels.append({
                "id": pid, "form": form, "title": f"{its[0]['name']}（{its[0]['unit']}）",
                "labels_ref": its[0]["labels_ref"],
                "series": [{"name": it["name"], "values_ref": it["values_ref"],
                            "role": "emphasis" if i == 0 else "context"} for i, it in enumerate(its)],
                "caption": "出所は各社の公表資料。", "judgment": "各社の水準の違いを見る。",
                "form_reason": "LLM", "form_rendered": "bar"})
        return SimpleNamespace(content=json.dumps(panels, ensure_ascii=False))


SHARE, SHARE1 = "国内シェア 2024", "国内シェア 2024（単一出典）"
# old forms over data in the new forms' shape, a donut the data cannot
# take (falls back to hbar), and two panels nothing can draw
AUTO = [("slope", "line_xy", "売上高"), ("share", "bar", SHARE1), ("ridge", "line_xy", "生産量"),
        ("ship", "line_xy", "出荷台数"), ("prod", "donut", "生産量 2023"),
        ("bad", "ridge", SHARE1), ("emp", "donut", "従業員数 2024")]
AUTO_OFF = [(pid, form, SHARE if pick == SHARE1 else pick) for pid, form, pick in AUTO]
# the new forms asked for by name
ASKED = [("slope", "slope", "売上高"), ("share", "donut", SHARE1), ("ridge", "ridge", "生産量"),
         ("ship", "line_period", "出荷台数")]
# panels that are old forms with the switch on or off
OLD = [("bars", "bar", "生産量 2023"), ("lines", "line_xy", ("P社 生産量", "Q社 生産量", "R社 生産量"))]
EXPECTED = {"slope": "slope", "share": "donut", "ridge": "ridge", "ship": "line_period"}


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run the chart step of one chapter; returns a namespace with the
    figures, chart_yield.json, the chapter's chart data, the fake LLM,
    the resolved panels handed to the page and the page itself."""
    count = [0]

    def go(plan, **report):
        from deep_research_tool.config import create_config
        from deep_research_tool.evidence.locker import EvidenceLocker
        from deep_research_tool.main import DeepResearchTool
        count[0] += 1
        out = tmp_path / f"run{count[0]}"
        cfg = create_config(provider="openai", openai_api_key="t", output_dir=str(out),
                            auto_figures=True, chart_max_per_section=8, **report)
        llm = _LLM(plan)
        tool = DeepResearchTool.__new__(DeepResearchTool)
        tool.config, tool.llm_client, tool.stage_llm_clients = cfg, llm, {}
        session = SimpleNamespace(query="市場", research_plan=None,
                                  section_contents={"1": {"title": "市場", "content": "本文", "sources": []}})
        seen = []
        real = RH.render_html

        def spy(panels, **kw):
            seen.extend(panels)
            return real(panels, **kw)
        monkeypatch.setattr(CK, "render_html", spy)
        figs = tool._spec_charts(session, EvidenceLocker(research_id="r", output_dir=out / "ev"),
                                 _store(), out / "figures")
        fdir = out / "figures"
        y = json.loads((fdir / "chart_yield.json").read_text(encoding="utf-8"))
        return SimpleNamespace(
            figs=figs, y=y, ch=y["chapters"]["1"], dir=fdir, llm=llm, panels={p["id"]: p for p in seen},
            data=json.loads((fdir / "chart_data_1.json").read_text(encoding="utf-8")),
            page=(fdir / "charts.html").read_text(encoding="utf-8"),
            records={p["id"]: p for p in y["chapters"]["1"]["panels"]})
    return go


def _spec1(page):
    m = re.search(r"^const SPEC1 = (.*);$", page, re.M)
    return {p["id"]: p for p in json.loads(m.group(1))} if m else {}


def _spec_old(page):
    m = re.search(r"^<script>const SPEC = (.*);$", page, re.M)
    return {p["id"]: p for p in json.loads(m.group(1))}


def _is_png(path):
    return Path(path).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# ----------------------------------------------------------------------
# both renderers, the same form
# ----------------------------------------------------------------------

class TestBothRenderers:

    @pytest.mark.parametrize("plan", [AUTO, ASKED], ids=["replaced", "asked"])
    def test_each_new_form_is_drawn_by_both(self, run, plan, tmp_path):
        r = run(plan)
        assert r.y["style"] == "enhanced" and r.y["new_forms"] is True
        new, old = _spec1(r.page), _spec_old(r.page)
        for pid, form in EXPECTED.items():
            rec, panel = r.records["s1_" + pid], r.panels["s1_" + pid]
            # the spec's form, the yield's form, the page's form and the image
            assert rec["form"] == panel["form"] == new["s1_" + pid]["form"] == form
            assert rec["rendered"] is True and rec["form_rendered"] is None
            assert "form_rendered" not in panel and "s1_" + pid not in old
            assert _is_png(r.dir / f"chart_s1_{pid}.png")
            assert f'id="cv_s1_{pid}"' in r.page
            # what the spec decided reaches the page as it is
            for key in ("labels", "notes", "x", "y_range", "fill", "center"):
                assert new["s1_" + pid].get(key) == panel.get(key), (pid, key)
            assert [s["values"] for s in new["s1_" + pid]["series"]] == [s["values"] for s in panel["series"]]
            assert [s.get("direction") for s in new["s1_" + pid]["series"]] == \
                [s.get("direction") for s in panel["series"]]
            # the same panel again, with the layout facts: a clean image
            qa = {}
            render_png(panel, tmp_path / f"again_{pid}.png", style="enhanced", qa=qa, embed_text=False)
            assert qa["size_px"][0] == 1100 and qa["spill"] == [], (pid, qa)
            assert qa["label_overlaps"] == 0 and qa["tick_overlaps"] == 0, (pid, qa)
            # classic never draws it
            with pytest.raises(ValueError, match="描画できません"):
                render_png(panel, tmp_path / f"classic_{pid}.png", style="classic")
            assert not (tmp_path / f"classic_{pid}.png").exists()
        assert sorted(p["form"] for p in new.values()) == sorted(STAGE1_FORMS)
        assert "renderPanel1" in r.page
        assert r.y["form_counts"] == {**dict.fromkeys(STAGE1_FORMS, 1),
                                      **({"hbar": 1} if plan is AUTO else {})}
        assert r.y["charts"] == len(r.figs) == r.ch["rendered"] == len(r.records)
        assert r.ch["render_failed"] == 0 and not r.y["warnings"]

    def test_the_panels_carry_the_contract(self, run):
        p = run(AUTO).panels
        slope, donut, ridge, ship = p["s1_slope"], p["s1_share"], p["s1_ridge"], p["s1_ship"]
        assert slope["labels"] == ["2020", "2024"]
        assert [s["direction"] for s in slope["series"]] == ["up", "mixed_source"]
        assert slope["notes"] == [forms.SLOPE_NOTE, forms.SLOPE_XSRC_NOTE]
        assert donut["labels"] == ["A社", "B社", "C社", "その他"] and donut["center"] is None
        assert donut["series"][0]["values"] == [45.2, 30.1, 14.6, 10.1] and donut["notes"] == []
        assert ridge["labels"] == ["2020", "2021", "2022", "2023"] and ridge["x"] == [2020.0, 2021.0, 2022.0, 2023.0]
        assert len(ridge["series"]) == 5 and ridge["series"][0]["role"] == "emphasis"
        assert ridge["y_range"][0] == 0.0 and ridge["y_range"][1] > 145 and ridge["fill"] is True
        assert ship["labels"] == ["2023Q1", "2023Q2", "2023Q3", "2023Q4", "2024Q1"]
        assert ship["x"] == [2023.0, 2023.25, 2023.5, 2023.75, 2024.0]
        b = ship["series"][1]
        assert b["values"][-1] is None and b["basis"][-1] is None and b["sources"][-1] is None
        for q in (slope, donut, ridge, ship):
            assert "highlight" not in q and "y_max" not in q
            assert all(len(s["values"]) == len(s["basis"]) == len(s["sources"]) == len(q["labels"])
                       for s in q["series"])

    def test_the_page_draws_in_a_browser(self, run):
        sync_api = pytest.importorskip("playwright.sync_api")
        r = run(AUTO)
        exe = "/opt/pw-browsers/chromium"
        with sync_api.sync_playwright() as pw:
            try:
                browser = pw.chromium.launch(**({"executable_path": exe} if os.path.exists(exe) else {}),
                                             args=["--no-sandbox"])
            except Exception as e:                       # no browser installed here
                pytest.skip(f"chromium not available: {e}")
            page = browser.new_page(viewport={"width": 900, "height": 900})
            problems, requests = [], []
            page.on("console", lambda m: problems.append(m.text) if m.type in ("error", "warning") else None)
            page.on("pageerror", lambda e: problems.append(str(e)))
            page.on("request", lambda q: requests.append(q.url))
            page.goto((r.dir / "charts.html").as_uri())
            page.wait_for_timeout(400)
            drawn = page.evaluate("""() => Object.fromEntries([...document.querySelectorAll('canvas')].map(c => {
                const ch = Chart.getChart(c);
                return [c.id.slice(3), ch ? [ch.config.type, ch.data.datasets.length] : null]; }))""")
            legend = page.evaluate("() => document.getElementById('lg_s1_slope').innerText")
            browser.close()
        assert problems == [] and all(u.startswith("file:") for u in requests)
        assert drawn == {"s1_slope": ["line", 2], "s1_share": ["doughnut", 1], "s1_ridge": ["line", 5],
                         "s1_ship": ["line", 2], "s1_prod": ["bar", 1]}
        assert forms.SLOPE_NOTE in legend and forms.SLOPE_XSRC_NOTE in legend


# ----------------------------------------------------------------------
# chart_yield.json: replacements, rejections, no silent bars
# ----------------------------------------------------------------------

class TestRecording:

    def test_replacements_are_recorded(self, run):
        r = run(AUTO)
        got = {pid[3:]: (p["form_requested"], p["form"], p["form_reason"]) for pid, p in r.records.items()}
        assert got == {"slope": ("line_xy", "slope", "two_periods"),
                       "share": ("bar", "donut", "composition_100"),
                       "ridge": ("line_xy", "ridge", "many_series"),
                       "ship": ("line_xy", "line_period", "subyear_labels"),
                       "prod": ("donut", "hbar", "donut_unfit:unit_not_percent")}
        assert r.records["s1_slope"]["slope_cross_source"] == 1
        assert all("slope_cross_source" not in p for pid, p in r.records.items() if pid != "s1_slope")
        # the LLM's own form_reason / form_rendered never reach the file
        assert "LLM" not in json.dumps(r.y, ensure_ascii=False)
        # the prompt offered the nine forms and the per-series hints
        system, cat = r.llm.calls[0]
        assert system == spec.STYLE_GUIDE_ENHANCED_JA.replace("{max_panels}", "8")
        assert all("forms" in it for it in cat)
        assert any(it.get("ridge_group") for it in cat)

    def test_a_cross_source_slope_is_not_judged_in_the_text_either(self, run):
        # B社: 2020 from one research firm, 2024 from another (both 二次)
        r = run([("one", "line_xy", "B社 売上高"), ("own", "line_xy", "A社 売上高")])
        assert r.records["s1_one"]["form"] == "slope" and r.records["s1_one"]["slope_cross_source"] == 1
        assert forms.SLOPE_XSRC_NOTE in r.panels["s1_one"]["notes"]
        by = {f.figure_id: f for f in r.figs}
        for text in (by["s1_one"].caption, by["s1_one"].alt_text, r.panels["s1_one"]["judgment"]):
            assert "2020→2024で80億円→60億円（出典が異なるため増減は判定しない）" in text
            assert not any(w in text for w in ("減少", "増加", "横ばい", "-25%"))
        # one source for both points: the direction is stated, as the colour shows it
        assert r.panels["s1_own"]["series"][0]["direction"] == "up"
        assert "2020→2024で100億円→130億円（増加、+30%）" in by["s1_own"].caption

    def test_a_form_asked_for_by_name_has_no_reason(self, run):
        r = run(ASKED)
        assert {pid[3:]: (p["form_requested"], p["form"], p["form_reason"]) for pid, p in r.records.items()} == \
            {pid: (form, form, None) for pid, form in EXPECTED.items()}
        assert r.ch["rejected"] == []

    def test_rejected_panels_keep_their_reason(self, run):
        r = run(AUTO)
        rej = {x["id"]: x for x in r.ch["rejected"]}
        assert set(rej) == {"s1_bad", "s1_emp"} and r.ch["valid"] == 5 and r.ch["proposed"] == 7
        assert rej["s1_bad"] == {"id": "s1_bad", "form_requested": "ridge",
                                 "reason": "s1_bad: ridge の条件を満たしません（series_count）"}
        # the fallback of a donut was tried and its own rule refused it
        assert rej["s1_emp"]["form_requested"] == "donut"
        assert rej["s1_emp"]["reason"].startswith("donut→hbar（donut_unfit:unit_not_percent）: s1_emp: ")
        assert "3 項目以上" in rej["s1_emp"]["reason"]
        assert not (r.dir / "chart_s1_bad.png").exists() and not (r.dir / "chart_s1_emp.png").exists()
        assert "cv_s1_bad" not in r.page and "cv_s1_emp" not in r.page

    @pytest.mark.parametrize("plan", [AUTO, ASKED, OLD], ids=["replaced", "asked", "old"])
    def test_no_bar_is_drawn_silently(self, run, plan):
        r = run(plan)
        new, old = _spec1(r.page), _spec_old(r.page)
        assert set(new) | set(old) == set(r.records) == {f.figure_id for f in r.figs}
        for pid, rec in r.records.items():
            drawn = (new.get(pid) or old.get(pid))["form"]
            # the page and the image draw the form the yield names
            assert drawn == (rec["form_rendered"] or rec["form"])
            assert r.panels[pid]["form"] == rec["form"]
            if drawn in BARS:
                assert rec["form_requested"] in BARS or str(rec["form_reason"]).startswith("donut_unfit:"), rec
            if rec["form"] != rec["form_requested"]:
                assert rec["form_reason"], rec
            else:
                assert rec["form_reason"] is None, rec

    def test_census_counts_what_the_gates_count(self, run):
        r = run(AUTO)
        want = {"donut": 1, "slope": 2, "line_period": 2, "ridge": 1, "scatter": 0, "heatmap": 1, "flow": 0,
                "bubble": 0, "rank": 0, "area": 0, "spread": 1}
        assert r.ch["candidates"] == chart_census.census_stage1(r.data) == forms.candidate_counts(r.data) == want
        assert set(want) == set(forms.NEW_FORMS)
        # the file is the extended catalog the validator read
        assert all({"metric_key", "base_unit", "fiscal"} <= set(s) for s in r.data.values()
                   if isinstance(s, dict) and "values" in s)
        assert r.ch["catalog"]["single_source_composition"] == 1
        # the existing census still reads the run
        assert chart_census.census_run(r.dir)["chapters"] == 1


# ----------------------------------------------------------------------
# switched off / classic: today's output
# ----------------------------------------------------------------------

YIELD_KEYS = {"style", "new_forms", "data_points", "chapters", "points_without_chapter", "total_cap",
              "warnings", "charts", "form_counts"}
PANEL_KEYS = {"id", "form", "form_requested", "form_rendered", "form_reason", "name_fixes", "grounding",
              "over_total", "rendered"}
OFF = [{"chart_new_forms": False}, {"chart_style": "classic"},
       {"chart_style": "classic", "chart_new_forms": False}]


def _old_page(page):
    """The page is the template with prelude.js only."""
    return "SPEC1" not in page and "renderPanel1" not in page and \
        (HERE / "prelude.js").read_text(encoding="utf-8") in page


class TestSwitchedOff:

    @pytest.mark.parametrize("report", OFF, ids=["off", "classic", "classic_off"])
    def test_data_in_the_new_shapes_is_handled_as_before(self, run, report):
        r = run(AUTO_OFF, **report)
        assert r.y["new_forms"] is False and set(r.y) == YIELD_KEYS
        assert r.y["style"] == report.get("chart_style", "enhanced")
        system, cat = r.llm.calls[0]
        assert system == spec.STYLE_GUIDE_JA.replace("{max_panels}", "8")
        assert not any({"forms", "ridge_group"} & set(it) for it in cat)
        assert "candidates" not in r.ch and "single_source_composition" not in r.ch["catalog"]
        assert not any(k.startswith("cmp") and k.endswith("s") for k in r.data)
        assert not any({"metric_key", "base_unit", "fiscal"} & set(s) for s in r.data.values()
                       if isinstance(s, dict))
        # the bar over the (mixed-source) share and the five lines on one
        # plot are drawn as asked; no new form
        assert all(set(p) == PANEL_KEYS for p in r.records.values())
        assert {pid[3:]: (p["form"], p["form_requested"], p["form_reason"]) for pid, p in r.records.items()} == \
            {"share": ("bar", "bar", None), "ridge": ("line_xy", "line_xy", None)}
        rej = {x["id"][3:]: x for x in r.ch["rejected"]}
        assert set(rej) == {"slope", "ship", "prod", "bad", "emp"}
        assert all(set(x) == {"id", "reason", "form_requested"} for x in rej.values())
        assert "3 時点以上" in rej["slope"]["reason"]
        assert "ラベルが数値（年）" in rej["ship"]["reason"]
        for pid in ("prod", "bad", "emp"):
            assert "form が不正" in rej[pid]["reason"], rej[pid]
        assert "→" not in "".join(x["reason"] for x in rej.values())
        assert r.y["form_counts"] == {"bar": 1, "line_xy": 1} and _old_page(r.page)
        assert [p["form"] for p in _spec_old(r.page).values()] == ["bar", "line_xy"]
        assert sorted(f.name for f in r.dir.glob("*.png")) == ["chart_s1_ridge.png", "chart_s1_share.png"]

    def test_old_forms_are_the_same_with_the_switch_on_and_off(self, run):
        on, off = run(OLD), run(OLD, chart_new_forms=False)
        assert on.y["new_forms"] is True and off.y["new_forms"] is False
        assert {pid: p["form"] for pid, p in on.records.items()} == {"s1_bars": "bar", "s1_lines": "line_xy"}
        # the page and the images, byte for byte
        assert on.page == off.page and _old_page(on.page)
        for name in ("chart_s1_bars.png", "chart_s1_lines.png"):
            assert (on.dir / name).read_bytes() == (off.dir / name).read_bytes(), name
        # the yield differs only by the stage-1 additions
        y_on, y_off = json.loads(json.dumps(on.y)), json.loads(json.dumps(off.y))
        assert y_on.pop("new_forms") is True and y_off.pop("new_forms") is False
        ch_on, ch_off = y_on["chapters"]["1"], y_off["chapters"]["1"]
        assert ch_on.pop("candidates") and ch_on["catalog"].pop("single_source_composition") == 1
        assert ch_on.pop("series") == ch_off.pop("series") + 1          # the single-source composition
        assert ch_on["catalog"].pop("series") == ch_off["catalog"].pop("series") + 1
        assert y_on == y_off
        # every series the off run wrote is in the on run under the same key
        for k, v in off.data.items():
            w = on.data[k]
            assert v == ({kk: vv for kk, vv in w.items() if kk not in ("metric_key", "base_unit", "fiscal", "period",
                                                                           "alternatives")}
                         if isinstance(w, dict) else w), k
        assert [f.caption for f in on.figs] == [f.caption for f in off.figs]
        assert [f.chart_data for f in on.figs] == [f.chart_data for f in off.figs]

    def test_classic_old_forms(self, run):
        r = run(OLD, chart_style="classic")
        assert {pid: (p["form"], p["form_reason"]) for pid, p in r.records.items()} == \
            {"s1_bars": ("bar", None), "s1_lines": ("line_xy", None)}
        assert r.ch["rejected"] == [] and _old_page(r.page)
        assert r.llm.calls[0][0] == spec.STYLE_GUIDE_JA.replace("{max_panels}", "8")


# ----------------------------------------------------------------------
# parity of the three files that name the forms
# ----------------------------------------------------------------------

class TestParity:

    def test_form_tuples(self):
        assert RP._STAGE1_FORMS == RH._STAGE1_FORMS == forms.STAGE1_FORMS == STAGE1_FORMS
        assert RP._DRAWN_FORMS == RH._DRAWN_FORMS == spec.FORMS
        assert spec.FORMS_BY_STYLE == {"classic": spec.FORMS, "enhanced": spec.FORMS + forms.NEW_FORMS}
        js = (HERE / "prelude_forms.js").read_text(encoding="utf-8")
        for form in forms.STAGE1_FORMS:
            assert f"'{form}'" in js, form

    def test_notes_come_from_forms_only(self, run, tmp_path, monkeypatch):
        from matplotlib.figure import Figure
        # the renderers print panel.notes; they do not carry the texts
        for src in ("render_png.py", "render_html.py", "prelude_forms.js"):
            text = (HERE / src).read_text(encoding="utf-8")
            for note in (forms.SLOPE_NOTE, forms.SLOPE_XSRC_NOTE, forms.FISCAL_NOTE):
                assert note not in text, (src, note)
        assert forms.SLOPE_NOTE == "青＝上昇、赤＝下落、灰＝横ばい"
        panel = run(AUTO).panels["s1_slope"]
        seen, orig = [], Figure.savefig

        def spy(self, *a, **kw):
            seen.append(self)
            return orig(self, *a, **kw)
        monkeypatch.setattr(Figure, "savefig", spy)
        render_png(panel, tmp_path / "s.png", style="enhanced")
        png_notes = [t.get_text().replace("\n", "") for leg in seen[-1].legends for t in leg.get_texts()]
        html_notes = json.loads(RH._spec_json_stage1([panel]))[0]["notes"]
        assert html_notes == panel["notes"] == [forms.SLOPE_NOTE, forms.SLOPE_XSRC_NOTE]
        assert [n for n in png_notes if n in html_notes] == html_notes
        # the slope colours the note names: the same in both renderers
        js = (HERE / "prelude.js").read_text(encoding="utf-8") + (HERE / "prelude_forms.js").read_text(encoding="utf-8")
        for direction, role in (("up", "emphasis"), ("down", "negative"), ("flat", "context"),
                                ("mixed_source", "context2")):
            assert RP._SLOPE_COLOR[direction] == RP.ROLE[role]
            assert RP.ROLE[role].lower() in js.lower(), role

    def test_the_script_and_the_tests_are_shipped(self):
        pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8")
        line = next(ln for ln in pyproject.splitlines() if ln.startswith('"deep_research_tool.chartkit"'))
        assert '"prelude_forms.js"' in line and '"prelude.js"' in line
        workflow = REPO / ".github" / "workflows" / "chart-tests.yml"
        if workflow.exists():
            text = workflow.read_text(encoding="utf-8")
            for name in ("forms", "png", "html", "e2e"):
                assert f"deep_research_tool/tests/test_chart_stage1_{name}.py" in text, name


# ----------------------------------------------------------------------
# the report embeds the new charts as any other
# ----------------------------------------------------------------------

MD = """# 調査レポート

## 1. 市場

本文。

## References

[^1]: 出典
"""


class TestReport:

    def _collection(self, r):
        from deep_research_tool.report.figure_table_generator import FigureTableCollection
        return FigureTableCollection(charts=list(r.figs))

    def test_figures(self, run):
        from deep_research_tool.report.figure_table_generator import FigureType
        r = run(AUTO)
        by = {f.figure_id: f for f in r.figs}
        assert list(by) == ["s1_slope", "s1_share", "s1_ridge", "s1_ship", "s1_prod"]
        for pid, f in by.items():
            panel = r.panels[pid]
            assert f.figure_type == FigureType.CHART and f.section_id == "1"
            assert f.title == panel["title"] and f.alt_text == f"{panel['title']}: {panel['judgment']}"
            assert f.caption.startswith(panel["caption"]) and f.caption.count("見るべき点: ") == 1
            assert f.caption.endswith(panel["judgment"]) and "各社の水準の違いを見る。" in f.caption
            assert Path(f.image_path) == r.dir / f"chart_{pid}.png" and _is_png(f.image_path)
            assert f.chart_data["form"] == panel["form"] and f.chart_data["labels"] == panel["labels"]
            assert f.source_url
        assert by["s1_ship"].chart_data["series"]["B社 出荷台数（四半期）"] == [9.0, 9.5, 10.0, 10.2, None]
        assert by["s1_share"].chart_data["series_detail"][0]["values_ref"] == "cmp1s"

    def test_markdown_and_appendix(self, run, tmp_path):
        from deep_research_tool.report.figure_table_generator import FigureTableGenerator
        from deep_research_tool.report.semantic_manifest import (
            build_semantic_manifest, check_artifact, figure_semantics_markdown)
        r = run(AUTO)
        coll = self._collection(r)
        out = FigureTableGenerator(llm_client=None, output_dir=tmp_path, language="ja").add_figures_to_markdown(MD, coll)
        for n, f in enumerate(r.figs, 1):
            assert out.index(f"**図{n}　{f.title}**") < out.index(f"![{f.title}]")
        assert out.index("本文。") < out.index("**図1　") < out.index("**図5　") < out.index("## References")
        assert out.count("*見るべき点: ") == 5
        path = tmp_path / "r.md"
        path.write_text(out, encoding="utf-8")
        res = check_artifact(build_semantic_manifest({"1": "本文。"}, figure_collection=coll), path)
        assert res["status"] == "pass", res
        # Appendix D: the values as label=value, a gap left out
        app = figure_semantics_markdown(coll, language="ja", section_id="付録D")
        assert "None" not in app
        assert "- A社 売上高: 2020=100.0; 2024=130.0" in app
        assert "- B社 出荷台数（四半期）: 2023Q1=9.0; 2023Q2=9.5; 2023Q3=10.0; 2023Q4=10.2\n" in app
        assert "A社=45.2; B社=30.1; C社=14.6; その他=10.1" in app
        assert "- T社 生産量: 2020=130.0; 2021=135.0; 2022=140.0; 2023=145.0" in app

    def test_word(self, run, tmp_path):
        docx = pytest.importorskip("docx")
        from docx.text.paragraph import Paragraph
        from deep_research_tool.report.figure_table_generator import FigureTableGenerator
        from deep_research_tool.report.semantic_manifest import build_semantic_manifest, check_artifact
        r = run(AUTO)
        coll = self._collection(r)
        doc = docx.Document()
        doc.add_heading("調査レポート", 0)
        doc.add_heading("1. 市場", level=1)
        doc.add_paragraph("本文。")
        doc.add_heading("References", level=1)
        src = tmp_path / "r.docx"
        doc.save(src)
        out = FigureTableGenerator(llm_client=None, output_dir=tmp_path, language="ja").add_figures_to_docx(
            docx_path=src, collection=coll)
        d = docx.Document(str(out))
        rows = [(Paragraph(el, d).text, bool(el.xpath(".//pic:pic"))) for el in d.element.body
                if el.tag.endswith("}p")]
        texts = [t for t, _ in rows]
        assert sum(img for _t, img in rows) == 5
        for n, f in enumerate(r.figs, 1):
            i = texts.index(f"図{n}　{f.title}")
            assert texts.index("本文。") < i < texts.index("References")
            assert rows[i + 1][1] and "見るべき点: " in texts[i + 2]
        res = check_artifact(build_semantic_manifest({"1": "本文。"}, figure_collection=coll), out)
        assert res["status"] == "pass", res
