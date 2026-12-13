"""
Chart stage 2, end to end: one chapter through the path main uses
(``DeepResearchTool._spec_charts``) with a fake chart designer.

- scatter and heatmap are drawn by BOTH renderers, in the same form, from
  the very panel the spec made; classic never draws them;
- the automatic replacements (two measures in a bar -> scatter, more
  than eight lines -> heatmap) are recorded with form_requested / form /
  form_reason; a scatter the data cannot take is rejected, not a bar;
- with the switch off the two forms are not offered and not accepted;
- the renderers' form tuples agree with forms.py, the notes come from
  forms.py, the new test files are in the CI list.

No paid API, no network: a fake LLM only.
"""

import importlib
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("matplotlib")

import deep_research_tool.chartkit as CK                                    # noqa: E402
from deep_research_tool.chartkit import forms, render_png                   # noqa: E402
from deep_research_tool.evidence.numerical_extractor import NumericalDataStore  # noqa: E402
from deep_research_tool.tests.test_chart_stage1_e2e import (                 # noqa: E402
    BARS, REPO, _LLM, _dp, _is_png, _spec1, _spec_old)

RH = importlib.import_module("deep_research_tool.chartkit.render_html")
RP = importlib.import_module("deep_research_tool.chartkit.render_png")
FIRMS = [f"{c}社" for c in "ABCDEFGHIJ"]


def _store():
    """Two measures of one year for six companies (F社 has only one of
    them), and one metric over four years for ten companies (C社 lacks a
    year: a blank cell)."""
    pts = []
    for i, e in enumerate(FIRMS[:6]):
        pts.append(_dp(e, "売上高", 2024, 1200 - 150 * i))
        if e != "F社":
            pts.append(_dp(e, "営業利益率", 2024, [12.5, 8.0, 15.0, 5.5, 9.5][i], "%"))
    for i, e in enumerate(FIRMS):
        pts += [_dp(e, "生産量", y, 50 + 12 * i + (y - 2020) * (i - 4), "万トン")
                for y in (2020, 2021, 2022, 2023) if not (e == "C社" and y == 2021)]
    store = NumericalDataStore(research_topic="市場")
    for p in pts:
        store.add(p)
    return store


@pytest.fixture
def run(tmp_path, monkeypatch):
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
        page = fdir / "charts.html"
        return SimpleNamespace(
            figs=figs, y=y, ch=y["chapters"]["1"], dir=fdir, llm=llm, panels={p["id"]: p for p in seen},
            page=page.read_text(encoding="utf-8") if page.exists() else "",
            records={p["id"]: p for p in y["chapters"]["1"]["panels"]},
            rejected={p["id"]: p for p in y["chapters"]["1"].get("rejected", [])})
    return go


SALES, MARGIN = "売上高 2024", "営業利益率 2024"
ASKED = [("sc", "scatter", (SALES, MARGIN)), ("hm", "heatmap", "生産量")]
AUTO = [("sc", "bar", (SALES, MARGIN)), ("hm", "line_xy", "生産量")]


class TestBothRenderers:

    @pytest.mark.parametrize("plan,reasons", [(ASKED, (None, None)), (AUTO, ("two_measures", "many_series"))],
                             ids=["asked", "replaced"])
    def test_scatter_and_heatmap_are_drawn_by_both(self, run, plan, reasons, tmp_path):
        r = run(plan)
        assert r.y["new_forms"] is True and not r.y["warnings"], r.y
        new, old = _spec1(r.page), _spec_old(r.page)
        for pid, form, reason in (("s1_sc", "scatter", reasons[0]), ("s1_hm", "heatmap", reasons[1])):
            rec, panel = r.records[pid], r.panels[pid]
            assert rec["form"] == panel["form"] == new[pid]["form"] == form and pid not in old
            assert rec["form_requested"] == dict((p[0], p[1]) for p in plan)[pid[3:]]
            assert rec["form_reason"] == reason and rec["rendered"] is True
            assert _is_png(r.dir / f"chart_{pid}.png")
            for key in ("labels", "notes", "x_range", "y_range", "x_title", "y_title", "x_unit", "y_unit",
                        "emphasis", "v_range", "diverging", "decimals"):
                assert new[pid].get(key) == panel.get(key), (pid, key)
            assert [s["values"] for s in new[pid]["series"]] == [s["values"] for s in panel["series"]]
            qa = {}
            render_png(panel, tmp_path / f"again_{pid}.png", style="enhanced", qa=qa, embed_text=False)
            assert qa["size_px"][0] == 1100 and qa["spill"] == [] and qa["label_overlaps"] == 0, (pid, qa)
            with pytest.raises(ValueError, match="描画できません"):
                render_png(panel, tmp_path / f"classic_{pid}.png", style="classic")
        assert r.y["form_counts"] == {"scatter": 1, "heatmap": 1}
        assert r.ch["candidates"]["scatter"] >= 1 and r.ch["candidates"]["heatmap"] == 1

    def test_the_panels_carry_the_contract(self, run):
        p = run(ASKED).panels
        sc, hm = p["s1_sc"], p["s1_hm"]
        # only the five companies with both values; nothing computed
        assert sc["labels"] == FIRMS[:5] and len(sc["series"]) == 2
        assert sc["series"][0]["values"] == [1200, 1050, 900, 750, 600]
        assert sc["series"][1]["values"] == [12.5, 8.0, 15.0, 5.5, 9.5]
        assert (sc["x_unit"], sc["y_unit"], sc["unit"]) == ("億円", "%", "%")
        assert sc["x_range"][0] < 600 and sc["x_range"][1] > 1200 and sc["y_range"][1] > 15
        assert sc["notes"] == [forms.SCATTER_DROPPED_NOTE.format(n=1)]
        # ten rows, four years, the missing year is a blank cell
        assert hm["labels"] == ["2020", "2021", "2022", "2023"] and len(hm["series"]) == 10
        c = next(s for s in hm["series"] if s["name"].startswith("C社"))
        assert c["values"][1] is None and c["basis"][1] is None and c["values"][0] is not None
        nums = [v for s in hm["series"] for v in s["values"] if v is not None]
        assert hm["v_range"] == [min(nums), max(nums)] and hm["diverging"] is False
        assert "x" not in hm and "y_range" not in hm

    def test_the_page_draws_both_in_a_browser(self, run):
        sync_api = pytest.importorskip("playwright.sync_api")
        r = run(ASKED)
        errors = []
        with sync_api.sync_playwright() as pw:
            try:
                browser = pw.chromium.launch(executable_path="/opt/pw-browsers/chromium", args=["--no-sandbox"])
            except Exception:
                try:
                    browser = pw.chromium.launch(args=["--no-sandbox"])
                except Exception as e:                       # no browser on this machine
                    pytest.skip(f"no Chromium: {e}")
            page = browser.new_page(viewport={"width": 900, "height": 900})
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto((r.dir / "charts.html").as_uri())
            page.wait_for_timeout(500)
            cells = [c for c in page.locator("#hm_s1_hm tbody td").all_inner_texts() if c.strip()]
            points = page.evaluate("Chart.getChart('cv_s1_sc').data.datasets.reduce((n, d) => n + d.data.length, 0)")
            browser.close()
        assert errors == [], errors
        assert points == 5 and len(cells) == 40 and cells.count("–") == 1


class TestSelection:
    def test_a_scatter_the_data_cannot_take_is_rejected_not_a_bar(self, run):
        r = run([("bad", "scatter", (SALES, "生産量 2023")), ("ok", "bar", SALES)])
        assert "s1_bad" not in r.records
        rej = r.rejected["s1_bad"]
        assert rej["form_requested"] == "scatter" and "year_mismatch" in rej["reason"]
        assert r.records["s1_ok"]["form"] in BARS and r.records["s1_ok"]["form_reason"] is None

    def test_no_bar_is_drawn_that_nobody_asked_for(self, run):
        r = run(AUTO + [("bars", "hbar", MARGIN)])
        for rec in r.records.values():
            if rec["form"] in BARS:
                assert rec["form_requested"] in BARS or str(rec["form_reason"]).startswith("donut_unfit:")

    @pytest.mark.parametrize("report", [{"chart_new_forms": False}, {"chart_style": "classic"}],
                             ids=["off", "classic"])
    def test_off_and_classic_know_neither_form(self, run, report):
        r = run(ASKED, **report)
        assert r.records == {} and set(r.rejected) == {"s1_sc", "s1_hm"}
        # (refused with today's messages: an unknown form, or series that do not share one label array)
        assert {x["form_requested"] for x in r.rejected.values()} == {"scatter", "heatmap"}
        system, cat = r.llm.calls[0]
        assert "scatter" not in system and "heatmap" not in system
        assert not any("forms" in it or "scatter_with" in it for it in cat)
        assert "candidates" not in r.ch and "renderPanel1" not in r.page


class TestParity:
    def test_form_names_and_notes_come_from_one_place(self):
        assert forms.STAGE2_FORMS == ("scatter", "heatmap")
        assert forms.NEW_FORMS == forms.STAGE1_FORMS + forms.STAGE2_FORMS + forms.STAGE3_FORMS + forms.STAGE4_FORMS + forms.STAGE5_FORMS
        for module in (RP, RH):
            known = {f for name in dir(module) if name.startswith("_STAGE") and name.endswith("_FORMS")
                     for f in getattr(module, name)}
            assert known == set(forms.NEW_FORMS), module.__name__
        for path in (RP.__file__, RH.__file__, str(REPO / "deep_research_tool/chartkit/prelude_forms.js")):
            text = open(path, encoding="utf-8").read()
            for note in (forms.HEATMAP_BASIS_NOTE, forms.HEATMAP_FORECAST_NOTE,
                         forms.SCATTER_DROPPED_NOTE.split("{")[0]):
                assert note not in text, (path, note)

    def test_the_tests_run_in_ci(self):
        workflow = (REPO / ".github/workflows/chart-tests.yml").read_text(encoding="utf-8")
        for name in ("forms", "png", "html", "e2e"):
            assert f"test_chart_stage2_{name}.py" in workflow
