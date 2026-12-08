"""
Chart stage 3, end to end: a breakdown table (company x region) through
the path main uses (``DeepResearchTool._spec_charts``) with a fake chart
designer, drawn by BOTH real renderers as a two-column flow chart.

- the panel the spec made reaches the PNG and the page unchanged, every
  cell is a value of the evidence, the only added numbers are the sums;
- a stacked bar over the table becomes a flow chart and that is recorded;
  a total stacked with its parts is refused, never drawn;
- with the switch off, and with the classic style, the form is unknown;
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
REGIONS = ("国内", "北米", "欧州")
TABLE = {"A社": (400, 300, 200), "B社": (300, 200, 100), "C社": (100, 100, 100), "D社": (50, 40, None)}


def _store():
    """Each company's revenue by region from its own report (D社 has no
    欧州 figure), and each company's total."""
    pts = []
    for e, cells in TABLE.items():
        url = f"https://{e[0].lower()}.example.com/ir"
        pts += [_dp(e, f"売上高（{r}）", 2024, v, url=url) for r, v in zip(REGIONS, cells) if v is not None]
        pts.append(_dp(e, "売上高", 2024, sum(v for v in cells if v is not None) + 50, url=url))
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


def _names(cat, *regions):
    return tuple(it["name"] for it in cat if it["kind"] != "時系列" and any(f"｜{r}" in it.get("metric", "") or
                                                                        r in it["name"] for r in regions))


PARTS = tuple(f"売上高（{r}） 2024" for r in REGIONS)


class TestBothRenderers:

    @pytest.mark.parametrize("form,reason", [("flow", None), ("stacked_hbar", "breakdown_table")],
                             ids=["asked", "replaced"])
    def test_the_table_is_drawn_by_both(self, run, form, reason, tmp_path):
        r = run([("fl", form, PARTS)])
        assert r.y["new_forms"] is True and not r.y["warnings"], (r.y, r.rejected)
        rec, panel, new = r.records["s1_fl"], r.panels["s1_fl"], _spec1(r.page)["s1_fl"]
        assert rec["form"] == panel["form"] == new["form"] == "flow" and "s1_fl" not in _spec_old(r.page)
        assert rec["form_requested"] == form and rec["form_reason"] == reason and rec["rendered"] is True
        assert _is_png(r.dir / "chart_s1_fl.png")
        for key in ("labels", "notes", "left_totals", "right_totals", "total", "decimals", "emphasis", "part_of"):
            assert new.get(key) == panel.get(key), key
        assert [s["values"] for s in new["series"]] == [s["values"] for s in panel["series"]]
        qa = {}
        render_png(panel, tmp_path / "again.png", style="enhanced", qa=qa, embed_text=False)
        assert qa["size_px"][0] == 1100 and qa["spill"] == [] and qa["label_overlaps"] == 0, qa
        assert qa["bands"] == 9 and (qa["left_nodes"], qa["right_nodes"]) == (3, 3)
        with pytest.raises(ValueError, match="描画できません"):
            render_png(panel, tmp_path / "classic.png", style="classic")
        assert r.y["form_counts"] == {"flow": 1} and r.ch["candidates"]["flow"] == 1

    def test_every_number_is_the_evidence_or_a_sum_of_it(self, run):
        p = run([("fl", "flow", PARTS)]).panels["s1_fl"]
        # D社 has no 欧州 figure: it is not a node (a missing cell is not 0)
        assert p["labels"] == ["A社", "B社", "C社"] and [s["name"] for s in p["series"]] == list(REGIONS)
        for j, s in enumerate(p["series"]):
            assert s["values"] == [float(TABLE[e][j]) for e in p["labels"]]
        assert p["left_totals"] == [900.0, 600.0, 300.0] and p["right_totals"] == [800.0, 600.0, 400.0]
        assert p["total"] == 1800.0 and p["unit"] == "億円" and "売上高" in p["part_of"]
        # the reported totals are 50 higher than the parts: said in a note, not drawn
        assert p["notes"][0] == forms.FLOW_SUM_NOTE and forms.FLOW_PARTIAL_NOTE not in p["notes"][:1]

    def test_the_page_draws_it_in_a_browser(self, run):
        sync_api = pytest.importorskip("playwright.sync_api")
        r = run([("fl", "flow", PARTS)])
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
            tips = page.locator("#fl_s1_fl svg title").all_text_contents()
            browser.close()
        assert errors == [], errors
        assert len(tips) == 9 and any("A社" in t and "国内" in t and "400" in t for t in tips)


class TestSelection:
    def test_a_total_is_never_stacked_with_its_parts(self, run):
        r = run([("bad", "flow", ("売上高 2024",) + PARTS[:2]), ("ok", "hbar", "売上高 2024")])
        assert "s1_bad" not in r.records
        assert r.rejected["s1_bad"]["form_requested"] == "flow" and "not_breakdown" in r.rejected["s1_bad"]["reason"]
        assert r.records["s1_ok"]["form"] in BARS

    @pytest.mark.parametrize("report", [{"chart_new_forms": False}, {"chart_style": "classic"}],
                             ids=["off", "classic"])
    def test_off_and_classic_do_not_know_the_form(self, run, report):
        r = run([("fl", "flow", PARTS)], **report)
        assert r.records == {} and r.rejected["s1_fl"]["form_requested"] == "flow"
        system, cat = r.llm.calls[0]
        assert "flow" not in system and not any("flow_group" in it for it in cat)
        assert "candidates" not in r.ch and "renderPanel1" not in r.page

    def test_a_stacked_bar_is_not_replaced_with_the_switch_off(self, run):
        # (here the three regions do not share one label array — D社 has no
        # 欧州 figure — so today's rules refuse the stack; either way no flow)
        r = run([("fl", "stacked_hbar", PARTS)], chart_new_forms=False)
        assert all(rec["form"] != "flow" and rec["form_reason"] is None for rec in r.records.values())
        assert "s1_fl" in r.records or r.rejected["s1_fl"]["form_requested"] == "stacked_hbar"


class TestParity:
    def test_form_names_and_notes_come_from_one_place(self):
        assert forms.STAGE3_FORMS == ("flow",)
        assert forms.NEW_FORMS == forms.STAGE1_FORMS + forms.STAGE2_FORMS + forms.STAGE3_FORMS + forms.STAGE4_FORMS + forms.STAGE5_FORMS
        for module in (RP, RH):
            known = {f for name in dir(module) if name.startswith("_STAGE") and name.endswith("_FORMS")
                     for f in getattr(module, name)}
            assert known == set(forms.NEW_FORMS), module.__name__
        for path in (RP.__file__, RH.__file__, str(REPO / "deep_research_tool/chartkit/prelude_forms.js")):
            text = open(path, encoding="utf-8").read()
            for note in (forms.FLOW_SUM_NOTE, forms.FLOW_BASIS_NOTE, forms.FLOW_PARTIAL_NOTE):
                assert note not in text, (path, note)

    def test_the_tests_run_in_ci(self):
        workflow = (REPO / ".github/workflows/chart-tests.yml").read_text(encoding="utf-8")
        for name in ("forms", "png", "html", "e2e"):
            assert f"test_chart_stage3_{name}.py" in workflow
