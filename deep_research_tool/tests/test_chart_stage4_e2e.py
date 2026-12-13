"""
Chart stage 4a, end to end: bubble and rank charts through the path main
uses (``DeepResearchTool._spec_charts``) with a fake chart designer, drawn
by BOTH real renderers.

- the panel the spec made reaches the PNG and the page unchanged;
- a bubble's three measures are the evidence's values for the entities
  that have all three; a rank chart's ranks follow its values and the
  chart says they are computed among the series drawn;
- a bubble whose size measure does not fit becomes a scatter (recorded),
  a rank chart whose order never changes becomes lines (recorded);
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
    REPO, _LLM, _dp, _is_png, _spec1, _spec_old)

RH = importlib.import_module("deep_research_tool.chartkit.render_html")
RP = importlib.import_module("deep_research_tool.chartkit.render_png")
FIRMS = [f"{c}社" for c in "ABCDE"]
SALES = dict(zip(FIRMS, (1200, 1050, 900, 750, 600)))
MARGIN = dict(zip(FIRMS, (12.5, 8.0, 15.0, 5.5, 9.5)))
STAFF = dict(zip(FIRMS[:4], (12000, 7000, 2500, 900)))          # E社 has no head count
SHIP = {"A社": (120, 118, 115, 112), "B社": (80, 95, 110, 130), "C社": (90, 92, 94, 96), "D社": (40, 45, 60, 70)}
FLAT = {"P社": (50, 55, 60, 65), "Q社": (40, 44, 48, 52), "R社": (30, 33, 36, 39)}


def _store():
    pts = [_dp(e, "売上高", 2024, v) for e, v in SALES.items()]
    pts += [_dp(e, "営業利益率", 2024, v, "%") for e, v in MARGIN.items()]
    pts += [_dp(e, "従業員数", 2024, v, "人") for e, v in STAFF.items()]
    for metric, table in (("出荷台数", SHIP), ("生産量", FLAT)):
        for e, values in table.items():
            pts += [_dp(e, metric, y, v, "万台") for y, v in zip((2021, 2022, 2023, 2024), values)]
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
        llm = _OrderedLLM(plan)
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


X, Y, SIZE = "売上高 2024", "営業利益率 2024", "従業員数 2024"
ASKED = [("bb", "bubble", (X, Y, SIZE)), ("rk", "rank", "出荷台数")]


class _OrderedLLM(_LLM):
    """The shared fake lists a panel's series in catalog order; a bubble
    needs them as asked (x, y, size)."""

    def generate(self, prompt, system_prompt=None, **kw):
        reply = super().generate(prompt, system_prompt=system_prompt, **kw)
        panels = json.loads(reply.content)
        for panel, (_pid, _form, pick) in zip(panels, self.plan):
            if isinstance(pick, tuple):
                panel["series"].sort(key=lambda s: pick.index(s["name"]))
                for i, s in enumerate(panel["series"]):
                    s["role"] = "emphasis" if i == 0 else "context"
        return SimpleNamespace(content=json.dumps(panels, ensure_ascii=False))


class TestBothRenderers:

    def test_bubble_and_rank_are_drawn_by_both(self, run, tmp_path):
        r = run(ASKED)
        assert r.y["new_forms"] is True and not r.y["warnings"], (r.y, r.rejected)
        new, old = _spec1(r.page), _spec_old(r.page)
        for pid, form in (("s1_bb", "bubble"), ("s1_rk", "rank")):
            rec, panel = r.records[pid], r.panels[pid]
            assert rec["form"] == panel["form"] == new[pid]["form"] == form and pid not in old
            assert rec["form_requested"] == form and rec["form_reason"] is None and rec["rendered"] is True
            assert _is_png(r.dir / f"chart_{pid}.png")
            for key in ("labels", "notes", "x_range", "y_range", "x_title", "y_title", "x_unit", "y_unit",
                        "emphasis", "size_title", "size_unit", "size_range", "x", "n", "decimals"):
                assert new[pid].get(key) == panel.get(key), (pid, key)
            assert [s["values"] for s in new[pid]["series"]] == [s["values"] for s in panel["series"]]
            assert [s.get("ranks") for s in new[pid]["series"]] == [s.get("ranks") for s in panel["series"]]
            qa = {}
            render_png(panel, tmp_path / f"again_{pid}.png", style="enhanced", qa=qa, embed_text=False)
            assert qa["size_px"][0] == 1100 and qa["spill"] == [] and qa["label_overlaps"] == 0, (pid, qa)
            with pytest.raises(ValueError, match="描画できません"):
                render_png(panel, tmp_path / f"classic_{pid}.png", style="classic")
        assert r.y["form_counts"] == {"bubble": 1, "rank": 1}
        assert r.ch["candidates"]["bubble"] >= 1 and r.ch["candidates"]["rank"] >= 1

    def test_the_panels_say_only_what_the_evidence_says(self, run):
        p = run(ASKED).panels
        bb, rk = p["s1_bb"], p["s1_rk"]
        # three measures, the four companies that have all of them
        names = [s["name"] for s in bb["series"]]
        assert names == [X, Y, SIZE] and len(bb["labels"]) == 4 and "E社" not in bb["labels"]
        assert (bb["x_title"], bb["y_title"], bb["size_title"]) == (X, Y, SIZE)
        by = {s["name"]: dict(zip(bb["labels"], s["values"])) for s in bb["series"]}
        size_name = bb["size_title"]
        for e in bb["labels"]:
            got = {n: by[n][e] for n in names}
            assert got[X] == SALES[e] and got[Y] == MARGIN[e] and got[SIZE] == STAFF[e]
        sizes = bb["series"][2]["values"]
        assert bb["size_range"] == [min(sizes), max(sizes)] and min(sizes) > 0
        assert bb["notes"][0] == forms.bubble_size_note(size_name, bb["size_unit"])
        # ranks: the largest value is first, among the four series drawn — and the note says so
        assert rk["labels"] == ["2021", "2022", "2023", "2024"] and rk["n"] == 4
        assert rk["notes"][0] == forms.RANK_NOTE.format(n=4)
        for j in range(4):
            order = sorted(rk["series"], key=lambda s: -s["values"][j])
            assert [s["ranks"][j] for s in order] == [1, 2, 3, 4]
        top = rk["series"][0]
        assert top["name"].startswith("B社") and top["ranks"] == [3, 2, 2, 1] and top["values"] == [80, 95, 110, 130]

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
            page = browser.new_page(viewport={"width": 900, "height": 1200})
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto((r.dir / "charts.html").as_uri())
            page.wait_for_timeout(600)
            bubbles = page.evaluate("Chart.getChart('cv_s1_bb').data.datasets.reduce((n, d) => n + d.data.length, 0)")
            lines = page.evaluate("Chart.getChart('cv_s1_rk').data.datasets.length")
            wide = page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            browser.close()
        assert errors == [], errors
        assert bubbles == 4 and lines == 4 and wide


class TestSelection:
    def test_a_size_that_is_a_rate_leaves_a_scatter(self, run):
        # 営業利益率 cannot be an area: the two other measures are still an honest scatter
        r = run([("bb", "bubble", (X, SIZE, Y))])
        rec = r.records["s1_bb"]
        assert rec["form"] == "scatter" and rec["form_requested"] == "bubble"
        assert rec["form_reason"] == "bubble_unfit:not_additive"
        panel = r.panels["s1_bb"]
        assert [s["name"] for s in panel["series"]] == [X, SIZE] and "size_range" not in panel

    def test_an_order_that_never_changes_is_drawn_as_lines(self, run):
        r = run([("rk", "rank", "生産量")])
        rec = r.records["s1_rk"]
        assert rec["form"] == "line_xy" and rec["form_requested"] == "rank"
        assert rec["form_reason"] == "rank_unfit:no_rank_change"
        assert "ranks" not in r.panels["s1_rk"]["series"][0]

    @pytest.mark.parametrize("report", [{"chart_new_forms": False}, {"chart_style": "classic"}],
                             ids=["off", "classic"])
    def test_off_and_classic_know_neither_form(self, run, report):
        r = run(ASKED, **report)
        assert r.records == {} and {x["form_requested"] for x in r.rejected.values()} == {"bubble", "rank"}
        system, cat = r.llm.calls[0]
        assert "bubble" not in system and "rank" not in system
        assert not any("bubble_size" in it for it in cat)
        assert "candidates" not in r.ch and "renderPanel1" not in r.page


class TestParity:
    def test_form_names_and_notes_come_from_one_place(self):
        assert forms.STAGE4_FORMS == ("bubble", "rank")
        assert forms.NEW_FORMS[-4:-2] == forms.STAGE4_FORMS
        for module in (RP, RH):
            known = {f for name in dir(module) if name.startswith("_STAGE") and name.endswith("_FORMS")
                     for f in getattr(module, name)}
            assert known == set(forms.NEW_FORMS), module.__name__
        for path in (RP.__file__, RH.__file__, str(REPO / "deep_research_tool/chartkit/prelude_forms.js")):
            text = open(path, encoding="utf-8").read()
            for note in (forms.RANK_NOTE.split("{")[0], forms.RANK_TIE_NOTE, forms.BUBBLE_SIZE_NOTE.split("{")[0]):
                assert note not in text, (path, note)

    def test_the_tests_run_in_ci(self):
        workflow = (REPO / ".github/workflows/chart-tests.yml").read_text(encoding="utf-8")
        for name in ("forms", "png", "html", "e2e"):
            assert f"test_chart_stage4_{name}.py" in workflow
