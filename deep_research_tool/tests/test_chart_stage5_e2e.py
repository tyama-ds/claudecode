"""
Chart stage 4b, end to end: stacked area and source-spread charts through
the path main uses (``DeepResearchTool._spec_charts``) with a fake chart
designer, drawn by BOTH real renderers.

- the panel the spec made reaches the PNG and the page unchanged;
- an area chart's bands are the evidence's values and its totals are their
  sums; a spread chart's dots are the values the different sources gave,
  nothing averaged, the value used elsewhere marked;
- a stacked bar over a breakdown through time becomes an area chart
  (recorded); a spread the data cannot take is refused, never a bar;
- with the switch off, and with the classic style, neither form exists;
- the renderers' form tuples and notes agree with forms.py; the new test
  files run in CI.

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
YEARS = (2021, 2022, 2023, 2024)
REGIONS = {"国内": (400, 410, 400, 400), "北米": (200, 230, 270, 300), "欧州": (100, 120, 150, 200)}
IR = "https://a.example.com/ir"
FORECASTS = {"https://iea.example.org/outlook": {2025: 1700, 2030: 4000},
             "https://research-a.example.com/ev": {2025: 1500, 2030: 3600, 2035: 6000},
             "https://news.example.net/ev": {2025: 1900, 2035: 5200}}


def _store():
    pts = []
    for region, values in REGIONS.items():
        pts += [_dp("A社", f"売上高（{region}）", y, v, url=IR) for y, v in zip(YEARS, values)]
    pts += [_dp("A社", "売上高", y, sum(v[i] for v in REGIONS.values()) + 30, url=IR) for i, y in enumerate(YEARS)]
    for url, table in FORECASTS.items():
        pts += [_dp("世界", "EV販売台数", y, v, "万台", url=url) for y, v in table.items()]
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


def _parts(cat):
    return tuple(it["name"] for it in cat if it["kind"] == "時系列" and "売上高" in it["name"]
                 and any(r in it["name"] for r in REGIONS))


class _Plan(_LLM):
    """Picks the breakdown's part series and the forecast series by what
    the catalog shows (their names carry the entity and the qualifier)."""

    def generate(self, prompt, system_prompt=None, **kw):
        cat = json.loads(prompt.split("値は含めない）:\n", 1)[1])
        parts = _parts(cat)
        ev = tuple(it["name"] for it in cat if it["kind"] == "時系列" and "EV販売台数" in it["name"])
        self.plan = [(pid, form, parts if pick == "PARTS" else ev if pick == "EV" else pick)
                     for pid, form, pick in self.spec]
        return super().generate(prompt, system_prompt=system_prompt, **kw)


@pytest.fixture
def go(run, monkeypatch):
    def start(spec, **report):
        import deep_research_tool.tests.test_chart_stage5_e2e as me

        class Bound(_Plan):
            pass
        Bound.spec = spec
        monkeypatch.setattr(me, "_LLM", lambda plan: Bound(plan))
        return run(spec, **report)
    return start


ASKED = [("ar", "area", "PARTS"), ("sp", "spread", "EV")]


class TestBothRenderers:

    def test_area_and_spread_are_drawn_by_both(self, go, tmp_path):
        r = go(ASKED)
        assert r.y["new_forms"] is True and not r.y["warnings"], (r.y, r.rejected)
        new, old = _spec1(r.page), _spec_old(r.page)
        for pid, form in (("s1_ar", "area"), ("s1_sp", "spread")):
            rec, panel = r.records[pid], r.panels[pid]
            assert rec["form"] == panel["form"] == new[pid]["form"] == form and pid not in old
            assert rec["form_requested"] == form and rec["form_reason"] is None and rec["rendered"] is True
            assert _is_png(r.dir / f"chart_{pid}.png")
            for key in ("labels", "notes", "x", "totals", "part_of", "decimals", "y_max",
                        "chosen", "x_range", "row_kind"):
                assert new[pid].get(key) == panel.get(key), (pid, key)
            assert [s["values"] for s in new[pid]["series"]] == [s["values"] for s in panel["series"]]
            qa = {}
            render_png(panel, tmp_path / f"again_{pid}.png", style="enhanced", qa=qa, embed_text=False)
            assert qa["size_px"][0] == 1100 and qa["spill"] == [] and qa["label_overlaps"] == 0, (pid, qa)
            with pytest.raises(ValueError, match="描画できません"):
                render_png(panel, tmp_path / f"classic_{pid}.png", style="classic")
        assert r.y["form_counts"] == {"area": 1, "spread": 1}
        assert r.ch["candidates"]["area"] == 1 and r.ch["candidates"]["spread"] >= 1

    def test_the_panels_say_only_what_the_evidence_says(self, go):
        p = go(ASKED).panels
        ar, sp = p["s1_ar"], p["s1_sp"]
        # the three regions of one company; the totals are the sums of the bands, nothing else
        assert ar["labels"] == [str(y) for y in YEARS]
        by = {s["name"]: s["values"] for s in ar["series"]}
        assert {k: tuple(v) for k, v in by.items()} == {k: tuple(float(x) for x in v) for k, v in REGIONS.items()}
        assert [s["name"] for s in ar["series"]] == ["国内", "北米", "欧州"]            # by the last period
        assert ar["totals"] == [700.0, 760.0, 820.0, 900.0] and ar["notes"][0] == forms.AREA_SUM_NOTE
        assert "A社" in ar["part_of"] and "売上高" in ar["part_of"]
        # one dot per source and period, exactly the values the sources gave; no source twice in a row
        assert sp["row_kind"] == "period" and sp["labels"] == ["2025", "2030", "2035"]
        assert sp["notes"][0] == forms.SPREAD_NOTE and len(sp["series"]) == 3
        got = sorted(tuple(v for v in col if v is not None)
                     for col in ([s["values"][j] for s in sp["series"]] for j in range(3)))
        want = sorted(tuple(sorted(t[y] for t in FORECASTS.values() if y in t)) for y in (2025, 2030, 2035))
        assert sorted(tuple(sorted(g)) for g in got) == want
        for j, c in enumerate(sp["chosen"]):
            assert c is None or sp["series"][c]["values"][j] is not None
        lo, hi = sp["x_range"]
        assert lo <= 1500 and hi >= 6000

    def test_the_page_draws_both_in_a_browser(self, go):
        sync_api = pytest.importorskip("playwright.sync_api")
        r = go(ASKED)
        errors = []
        with sync_api.sync_playwright() as pw:
            try:
                browser = pw.chromium.launch(executable_path="/opt/pw-browsers/chromium", args=["--no-sandbox"])
            except Exception:
                try:
                    browser = pw.chromium.launch(args=["--no-sandbox"])
                except Exception as e:                       # no browser on this machine
                    pytest.skip(f"no Chromium: {e}")
            page = browser.new_page(viewport={"width": 900, "height": 1200})
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto((r.dir / "charts.html").as_uri())
            page.wait_for_timeout(600)
            bands = page.evaluate("Chart.getChart('cv_s1_ar').data.datasets.length")
            dots = page.evaluate("Chart.getChart('cv_s1_sp').data.datasets.reduce((n, d) => n + d.data.length, 0)")
            wide = page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            browser.close()
        assert errors == [], errors
        assert bands >= 3 and dots >= 7 and wide


class TestSelection:
    def test_a_stacked_bar_over_a_breakdown_through_time_becomes_an_area(self, go):
        r = go([("ar", "stacked_bar", "PARTS")])
        rec = r.records["s1_ar"]
        assert rec["form"] == "area" and rec["form_requested"] == "stacked_bar"
        assert rec["form_reason"] == "breakdown_over_time"

    def test_a_spread_the_data_cannot_take_is_refused_not_a_bar(self, go):
        # the regional sales have one source each: nothing to spread
        r = go([("sp", "spread", "PARTS"), ("ok", "line_xy", "EV")])
        assert "s1_sp" not in r.records and r.rejected["s1_sp"]["form_requested"] == "spread"
        assert all(rec["form"] not in BARS for rec in r.records.values())

    @pytest.mark.parametrize("report", [{"chart_new_forms": False}, {"chart_style": "classic"}],
                             ids=["off", "classic"])
    def test_off_and_classic_know_neither_form(self, go, report):
        r = go(ASKED, **report)
        assert r.records == {} and {x["form_requested"] for x in r.rejected.values()} == {"area", "spread"}
        system, cat = r.llm.calls[0]
        assert "spread" not in system and "area_group" not in system
        assert not any("area_group" in it or "alternatives" in it for it in cat)
        assert "candidates" not in r.ch and "renderPanel1" not in r.page


class TestParity:
    def test_form_names_and_notes_come_from_one_place(self):
        assert forms.STAGE5_FORMS == ("area", "spread")
        assert forms.NEW_FORMS[-2:] == forms.STAGE5_FORMS
        for module in (RP, RH):
            known = {f for name in dir(module) if name.startswith("_STAGE") and name.endswith("_FORMS")
                     for f in getattr(module, name)}
            assert known == set(forms.NEW_FORMS), module.__name__
        for path in (RP.__file__, RH.__file__, str(REPO / "deep_research_tool/chartkit/prelude_forms.js")):
            text = open(path, encoding="utf-8").read()
            for note in (forms.AREA_SUM_NOTE, forms.SPREAD_NOTE, forms.SPREAD_CHOSEN_NOTE):
                assert note not in text, (path, note)

    def test_the_tests_run_in_ci(self):
        workflow = (REPO / ".github/workflows/chart-tests.yml").read_text(encoding="utf-8")
        for name in ("forms", "png", "html", "e2e"):
            assert f"test_chart_stage5_{name}.py" in workflow
