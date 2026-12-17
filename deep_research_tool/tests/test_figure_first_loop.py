"""
The two-phase research loop of a figure-first run (Researcher with a
figure-first coordinator): research every chapter, plan the figures,
write every chapter with its figure brief.

Fake LLM, fake search, fake coordinator: nothing leaves the process.
"""

import hashlib
import json
import re
from collections import Counter

import pytest

from deep_research_tool import report_scale as rs
from deep_research_tool.claims_ledger import ClaimsLedger
from deep_research_tool.config import CrawlMode, ResearchSourceMode
from deep_research_tool.research.content_extractor import ContentExtractor
from deep_research_tool.research.researcher import (Researcher, ResearchSession,
                                                    ResearchState)
from deep_research_tool.tests.test_claims_ledger import market_catalogs
from deep_research_tool.tests.test_e2e_pipeline import FakeLLM, FakeSearchClient
from deep_research_tool.tests.test_report_scale import FakeClock, ScaleLLM, settings
from deep_research_tool.utils.cancellation import RunCancelled
from deep_research_tool.utils.helpers import ResearchWarnings

QUERY = "炭素繊維の市場調査"
REQUIREMENTS = "目次は2章構成でよい"
TITLES = {"市場規模の推移": "1", "主要メーカーの動向": "2"}

# sha256 of the writer / scoring / summary prompts of a run WITHOUT a
# coordinator, recorded on the commit before figure first existed
# (d297ea4) with the same fakes and parallel_max_workers=1. The URLs of
# the fake search depend on the hash seed and are normalized.
GOLDEN_OWN_PROMPTS = {
    "pro": "af914acdfdffcff09b35ee1cae1a7a056f98afeeb8cbaa134c8f1fe59c1a5686",
    "saving": "46941fe8dd6e783a469ab1dd73832a8f47a28e0d1a29676c26506752a4d4983c",
    "neutral": "46941fe8dd6e783a469ab1dd73832a8f47a28e0d1a29676c26506752a4d4983c",
}


def kind_of(prompt):
    """What a recorded prompt is: (kind, chapter id or None)."""
    if "estimated_complexity" in prompt:
        return ("plan", None)
    if "===SECTION_META===" in prompt:
        title = re.search(r"【セクション】(.+)", prompt)
        return ("write", TITLES.get(title.group(1).strip()) if title else None)
    if '"scores"' in prompt:
        target = re.search(r"【対象セクション】(\S+?)\.", prompt)
        return ("score", target.group(1) if target else None)
    if "executive_summary" in prompt:
        return ("summary", None)
    if "processed_content" in prompt:
        return ("extract", None)
    return ("other", None)


def own_prompts(prompts):
    """The prompts built by the researcher and the writer, URLs normalized."""
    keep = [p for p in prompts if kind_of(p)[0] in ("write", "score", "summary")]
    return [re.sub(r"example\.com/\d+/", "example.com/N/", p) for p in keep]


def digest(prompts):
    return hashlib.sha256("\n\x00".join(prompts).encode("utf-8")).hexdigest()


class RecLLM(ScaleLLM):
    """ScaleLLM that also writes every call into a shared event list."""

    def __init__(self, events=None, **kw):
        super().__init__(**kw)
        self.events = events if events is not None else []

    def generate(self, prompt, system_prompt=None, **kwargs):
        self.events.append(kind_of(prompt))
        return super().generate(prompt, system_prompt=system_prompt, **kwargs)


class FakeCoordinator:
    """The FigureFirst interface, recording what it is asked and when."""

    def __init__(self, events, catalogs=None, fail_in=None, cancel_in=None):
        self.events = events
        self._catalogs = catalogs
        self.catalogs = None            # known only after prepare()
        self.fail_in, self.cancel_in = fail_in, cancel_in
        self.targets = None
        self.parts = None
        self.written_at_prepare = None
        self.ledger_calls = []
        self.texts = {}
        self.numbered = False

    def _maybe(self, step):
        if self.cancel_in == step:
            raise RunCancelled("cancelled by the test")
        if self.fail_in == step:
            raise RuntimeError(f"{step} broke")

    def set_ledger(self, ledger):
        self.ledger_calls.append(ledger)

    def prepare(self, session, evidence_locker, parts_by_section, targets):
        self.events.append(("prepare", None))
        self._maybe("prepare")
        self.parts = {sid: list(parts) for sid, parts in parts_by_section.items()}
        self.targets = dict(targets)
        self.written_at_prepare = {sid: bool((c.get("content") or "").strip())
                                   for sid, c in session.section_contents.items()}
        self.catalogs = self._catalogs

    def pick(self, sid):
        self.events.append(("pick", sid))
        self._maybe("pick")
        return {"section": sid, "chosen": [f"ch_{sid}"]}

    def assign_numbers(self):
        self.events.append(("assign_numbers", None))
        self._maybe("assign_numbers")
        self.numbered = True

    def brief(self, sid):
        assert self.numbered, "brief() before assign_numbers()"
        return f"図{sid} 炭素繊維の指標（第{sid}章）\n- 2024年: {sid}00億円（出典: 統計局）"

    def after_write(self, sid, text):
        self.events.append(("after_write", sid))
        self._maybe(f"after_write:{sid}")
        self.texts[sid] = text
        return []

    def summary_inputs(self):
        return {"figures": [
            {"id": "ch_1", "number": 1, "title": "炭素繊維の指標（第1章）", "score": 0.4},
            {"id": "ch_2", "number": 2, "title": "炭素繊維の指標（第2章）", "score": 0.9},
        ]}


def make(tmp_path, scale="saving", coordinator=None, llm=None, body=1000, workers=1,
         events=None, progress=None, **kw):
    ResearchWarnings.reset()
    events = events if events is not None else []
    llm = llm or RecLLM(events)
    search = FakeSearchClient()
    budget = None
    if scale:
        budget = rs.ScaleBudget(settings(scale, body_chars=body, time_budget_minutes=40),
                                clock=FakeClock())
    opts = dict(source_mode=ResearchSourceMode.WEB, crawl_mode=CrawlMode.STANDARD,
                use_enhanced_synthesis=False, filter_mode="none", max_gap_fill_rounds=1,
                max_queries_per_iteration=2, max_pages_per_query=2, section_workers=workers,
                parallel_max_workers=1 if workers == 1 else 4)
    opts.update(kw)
    if coordinator is not None:
        opts["figure_first"] = coordinator
    if progress is not None:
        opts["progress_callback"] = progress
    r = Researcher(llm_client=llm, search_client=search, output_dir=tmp_path,
                   scale=budget, **opts)
    return r, llm, search, budget


def run(tmp_path, **kw):
    r, llm, search, budget = make(tmp_path, **kw)
    session = r.conduct_research(query=QUERY, requirements=REQUIREMENTS)
    return r, session, llm, search, budget


def steps(events, kinds=("extract", "score", "write", "prepare", "pick", "assign_numbers",
                         "after_write", "summary")):
    return [e for e in events if e[0] in kinds]


# ---------------------------------------------------------------------------
# no coordinator: the loop of before
# ---------------------------------------------------------------------------

class TestWithoutACoordinatorNothingChanges:

    @pytest.mark.parametrize("scale", ["pro", "saving", "neutral"])
    def test_the_prompts_are_those_of_the_commit_before(self, tmp_path, scale):
        llm = FakeLLM() if scale == "pro" else ScaleLLM()
        r, session, llm, _s, _b = run(tmp_path, scale=None if scale == "pro" else scale, llm=llm)
        assert session.state == ResearchState.COMPLETED
        assert digest(own_prompts(llm.calls)) == GOLDEN_OWN_PROMPTS[scale]

    @pytest.mark.parametrize("scale", [None, "saving"])
    def test_chapters_are_researched_and_written_one_after_the_other(self, tmp_path, scale):
        events = []
        # (without a scale a gap-fill round would score and write again)
        r, session, llm, _s, _b = run(tmp_path, scale=scale, events=events,
                                      max_gap_fill_rounds=0)
        order = [e for e in events if e[0] in ("score", "write")]
        assert order == [("score", "1"), ("write", "1"), ("score", "2"), ("write", "2")]
        first_write = events.index(("write", "1"))
        assert ("extract", None) in events[first_write:]          # chapter 2 is researched after
        assert r.claims_ledger is None and r.figure_first is None
        stages = [c["stage"] for c in session.checkpoints]
        assert "section_researched" not in stages and "figures_planned" not in stages

    def test_the_session_file_has_no_new_key(self, tmp_path):
        r, session, *_ = run(tmp_path)
        saved = json.loads((tmp_path / f"session_{session.session_id}.json").read_text("utf-8"))
        assert "researched_sections" not in saved
        for sid in ("1", "2"):
            assert set(saved["section_contents"][sid]["extracted_content"][0]) == {
                "title", "url", "content", "raw_content", "key_points", "relevance_score"}
        assert "key_numbers" not in saved["section_contents"]["_executive_summary"]

    def test_the_writer_prompts_are_unchanged_without_a_brief(self):
        calls = []

        class Rec(FakeLLM):
            def generate(self, prompt, system_prompt=None, **kwargs):
                calls.append(prompt)
                return super().generate(prompt, system_prompt=system_prompt, **kwargs)

        for language in ("ja", "en"):
            extractor = ContentExtractor(Rec(), language)
            extractor.synthesize_section_content("章", "説明", [], "要件")
            extractor.synthesize_section_content("章", "説明", [], "要件", figure_brief="")
            parts = [{"title": "論点", "content": "下書き"}]
            extractor._integrate_content("章", "説明", parts, "Write in Japanese.")
            extractor._integrate_content("章", "説明", parts, "Write in Japanese.",
                                         figure_brief="  ")
        assert len(calls) == 8
        for a, b in zip(calls[0::2], calls[1::2]):
            assert a == b and "図" not in a.replace("図表", "") and "Figure" not in a


# ---------------------------------------------------------------------------
# with a coordinator: research -> prepare -> pick -> numbers -> write
# ---------------------------------------------------------------------------

class TestTwoPhaseOrder:

    @pytest.mark.parametrize("scale", ["saving", "neutral", None])
    def test_research_everything_then_plan_then_write(self, tmp_path, scale):
        events = []
        coord = FakeCoordinator(events)
        r, session, llm, _s, budget = run(tmp_path, scale=scale, coordinator=coord, events=events,
                                          max_gap_fill_rounds=0 if scale is None else 1)
        assert session.state == ResearchState.COMPLETED
        seq = steps(events, ("score", "prepare", "pick", "assign_numbers", "write",
                             "after_write", "summary"))
        assert seq == [("score", "1"), ("score", "2"),
                       ("prepare", None), ("pick", "1"), ("pick", "2"), ("assign_numbers", None),
                       ("write", "1"), ("after_write", "1"),
                       ("write", "2"), ("after_write", "2"),
                       ("summary", None)]
        # every extraction happened before the plan
        assert ("extract", None) not in events[events.index(("prepare", None)):]
        # nothing was written when the coordinator was asked to prepare
        assert coord.written_at_prepare == {"1": False, "2": False}
        assert set(coord.parts) == {"1", "2"} and all(coord.parts.values())
        for sid in ("1", "2"):
            assert session.section_contents[sid]["content"].strip()
            assert coord.texts[sid] == session.section_contents[sid]["content"]
        assert session.completed_sections == ["1", "2"]

    def test_the_llm_calls_of_saving_are_those_of_the_one_phase_loop(self, tmp_path):
        one_events, two_events = [], []
        run(tmp_path / "one", scale="saving", events=one_events)
        run(tmp_path / "two", scale="saving", events=two_events,
            coordinator=FakeCoordinator(two_events))
        llm_kinds = ("plan", "extract", "score", "write", "summary", "other")
        one = Counter(e[0] for e in one_events if e[0] in llm_kinds)
        two = Counter(e[0] for e in two_events if e[0] in llm_kinds)
        assert one == two and sum(one.values()) > 0
        assert one["write"] == 2 and one["summary"] == 1

    def test_the_targets_come_from_the_reweighted_shares(self, tmp_path):
        events = []
        coord = FakeCoordinator(events)
        r, session, llm, _s, budget = run(tmp_path, scale="neutral", coordinator=coord,
                                          events=events, body=1000)
        recs = {rec.section_id: rec for rec in budget.sections()}
        assert sum(rec.share_chars for rec in recs.values()) == 1000
        assert coord.targets == {sid: rec.target_chars for sid, rec in recs.items()}
        assert r.figure_targets == coord.targets
        d = budget.to_dict()
        assert d["shares_reweighted"] is True
        assert all("share_weight" in s and s["share_chars_before"] == 500 for s in d["sections"])
        assert all(rec.actual_chars for rec in recs.values())

    def test_the_ledger_is_built_and_handed_over(self, tmp_path):
        events = []
        coord = FakeCoordinator(events)
        r, session, *_ = run(tmp_path, coordinator=coord, events=events)
        assert isinstance(r.claims_ledger, ClaimsLedger)
        assert r.claims_ledger.statements() and not r.claims_ledger.numeric()
        assert set(r.claims_ledger.weights()) == {"1", "2"}
        assert coord.ledger_calls == [r.claims_ledger]
        path = r.claims_ledger.save(tmp_path / f"claims_{session.session_id}.json")
        assert ClaimsLedger.load(path).claims == r.claims_ledger.claims

    def test_numeric_claims_are_added_once_the_coordinator_has_catalogs(self, tmp_path):
        events = []
        coord = FakeCoordinator(events, catalogs=market_catalogs())
        r, session, *_ = run(tmp_path, coordinator=coord, events=events)
        first, second = coord.ledger_calls
        assert not first.numeric() and second.numeric() and second is r.claims_ledger
        # the statements kept their ids
        assert [(c["id"], c["text"]) for c in second.statements()] == \
            [(c["id"], c["text"]) for c in first.claims]

    def test_progress_never_goes_back(self, tmp_path):
        seen = []
        events = []
        run(tmp_path, coordinator=FakeCoordinator(events), events=events,
            progress=lambda m, p: seen.append((m, p)))
        values = [p for _m, p in seen]
        assert values == sorted(values) and values[-1] == 100
        loop = [(m, p) for m, p in seen if 10 < p < 85 or m.startswith(("Researching", "Writing"))]
        assert all(10 <= p <= 80 for _m, p in loop)
        research = [p for m, p in seen if m.startswith("Researching")]
        writing = [p for m, p in seen if m.startswith("Writing")]
        planning = [p for m, p in seen if m.startswith("Planning figures")]
        assert len(research) == 2 and len(writing) == 2 and len(planning) == 1
        assert max(research) < planning[0] < min(writing)

    def test_the_checkpoints_tell_the_phases_apart(self, tmp_path):
        events = []
        r, session, *_ = run(tmp_path, coordinator=FakeCoordinator(events), events=events)
        stages = [c["stage"] for c in session.checkpoints]
        assert stages == ["section_researched", "section_researched", "figures_planned",
                          "section_completed", "section_completed", "completed"]
        assert session.researched_sections == ["1", "2"]
        saved = ResearchSession.load(tmp_path / f"session_{session.session_id}.json")
        assert saved.researched_sections == ["1", "2"]
        record = saved.section_contents["1"]["extracted_content"][0]
        assert "importance_score" in record and "images" in record

    def test_a_setter_attaches_the_coordinator(self, tmp_path):
        events = []
        r, llm, _s, _b = make(tmp_path, events=events)
        coord = FakeCoordinator(events)
        r.set_figure_first(coord)
        r.conduct_research(query=QUERY, requirements=REQUIREMENTS)
        assert ("prepare", None) in events and coord.texts

    def test_two_chapters_at_once_keep_the_order_of_the_phases(self, tmp_path):
        events = []
        coord = FakeCoordinator(events)
        r, session, llm, _s, budget = run(tmp_path, scale="saving", coordinator=coord,
                                          events=events, workers=2)
        assert session.state == ResearchState.COMPLETED
        at = events.index(("prepare", None))
        before, after = events[:at], events[at:]
        assert {e for e in before if e[0] == "score"} == {("score", "1"), ("score", "2")}
        assert not [e for e in before if e[0] in ("write", "pick", "after_write")]
        assert not [e for e in after if e[0] in ("extract", "score")]
        planned = [e for e in after if e[0] in ("prepare", "pick", "assign_numbers")]
        assert planned == [("prepare", None), ("pick", "1"), ("pick", "2"),
                           ("assign_numbers", None)]
        numbered = after.index(("assign_numbers", None))
        assert sorted(e for e in after[numbered:] if e[0] == "write") == \
            [("write", "1"), ("write", "2")]
        for sid in ("1", "2"):
            assert after.index(("write", sid)) < after.index(("after_write", sid))
        assert sorted(session.completed_sections) == ["1", "2"]
        assert sorted(session.researched_sections) == ["1", "2"]
        assert all(rec.actual_chars for rec in budget.sections())
        # the same work as one chapter at a time
        seq_events = []
        run(tmp_path / "seq", scale="saving", coordinator=FakeCoordinator(seq_events),
            events=seq_events)
        llm_kinds = ("plan", "extract", "score", "write", "summary")
        assert Counter(e[0] for e in events if e[0] in llm_kinds) == \
            Counter(e[0] for e in seq_events if e[0] in llm_kinds)

    def test_the_time_budget_is_still_checked_between_the_steps(self, tmp_path):
        events = []
        coord = FakeCoordinator(events)
        r, llm, search, budget = make(tmp_path, scale="saving", coordinator=coord, events=events,
                                      max_gap_fill_rounds=0)
        clock = budget._clock
        real, started = r._run_section, []

        def late(*a, **k):
            if started:
                clock.advance_minutes(41)          # the budget runs out before chapter 2
            started.append(1)
            return real(*a, **k)

        r._run_section = late
        session = r.conduct_research(query=QUERY, requirements=REQUIREMENTS)
        first, second = budget.sections()
        assert first.minimal_pass is False and second.minimal_pass is True
        assert second.stop_reason == "time" and budget.time_exceeded_at == "section 2"
        assert len([it for it in session.iterations if it.section == "2"][0].queries_executed) \
            == rs.TIME_EXCEEDED_QUERIES
        # the plan and both chapters are still done
        assert ("assign_numbers", None) in events
        assert [e for e in events if e[0] == "write"] == [("write", "1"), ("write", "2")]
        assert all(session.section_contents[sid]["content"].strip() for sid in ("1", "2"))

    def test_without_a_scale_the_gap_fill_round_stays_with_the_writing(self, tmp_path):
        events = []
        coord = FakeCoordinator(events)
        r, session, llm, *_ = run(tmp_path, scale=None, coordinator=coord, events=events,
                                  max_gap_fill_rounds=1, min_high_importance_sources=99)
        assert session.state == ResearchState.COMPLETED
        at = events.index(("prepare", None))
        assert not [e for e in events[:at] if e[0] == "write"]
        writes = [p for p in llm.calls if kind_of(p)[0] == "write"]
        assert len(writes) >= 2 and all("【この章の図】" in p for p in writes)
        assert [e for e in events if e[0] == "after_write"] == \
            [("after_write", "1"), ("after_write", "2")]

    def test_a_chapter_without_sources_is_one_line_and_still_checked(self, tmp_path):
        events = []
        coord = FakeCoordinator(events)
        r, llm, search, budget = make(tmp_path, scale="saving", coordinator=coord, events=events)
        search.search = lambda query, max_results=10: []
        session = r.conduct_research(query=QUERY, requirements=REQUIREMENTS)
        assert coord.targets == {"1": 0, "2": 0}
        assert not [e for e in events if e[0] == "write"]
        assert coord.texts["1"] == rs.no_evidence_text("ja")
        assert session.completed_sections == ["1", "2"]

    def test_a_failing_figure_plan_does_not_stop_the_report(self, tmp_path):
        events = []
        coord = FakeCoordinator(events, fail_in="pick")
        r, session, llm, *_ = run(tmp_path, coordinator=coord, events=events)
        assert session.state == ResearchState.COMPLETED
        assert r.figure_first_error and "pick broke" in r.figure_first_error
        writes = [p for p in llm.calls if kind_of(p)[0] == "write"]
        assert len(writes) == 2 and not any("【この章の図】" in p for p in writes)
        assert not coord.texts                                   # nothing to check
        notes = [w["message"] for w in ResearchWarnings.get_instance().get_all()
                 if w.get("source") == "FigureFirst"]
        assert len(notes) == 1 and "図の指定なし" in notes[0]


# ---------------------------------------------------------------------------
# the brief reaches the writer
# ---------------------------------------------------------------------------

class TestFigureBrief:

    def test_the_writer_prompt_has_the_figures_and_the_rule(self, tmp_path):
        events = []
        r, session, llm, *_ = run(tmp_path, coordinator=FakeCoordinator(events), events=events)
        for prompt in llm.calls:
            kind, sid = kind_of(prompt)
            if kind != "write":
                assert "【この章の図】" not in prompt and "【図のルール】" not in prompt
                continue
            assert prompt.count("【この章の図】") == 1
            assert f"図{sid} 炭素繊維の指標（第{sid}章）" in prompt
            assert f"- 2024年: {sid}00億円（出典: 統計局）" in prompt
            assert "【図のルール】" in prompt and "150字以上" in prompt
            assert "挙げていない値を作らない" in prompt and "挙げていない図には言及しない" in prompt
            # the block sits between the sources and the writing rules
            assert prompt.index("【情報源】") < prompt.index("【この章の図】") \
                < prompt.index("【執筆ルール】")

    def test_removing_the_block_gives_the_prompt_without_figures(self):
        calls = []

        class Rec(FakeLLM):
            def generate(self, prompt, system_prompt=None, **kwargs):
                calls.append(prompt)
                return super().generate(prompt, system_prompt=system_prompt, **kwargs)

        for language in ("ja", "en"):
            extractor = ContentExtractor(Rec(), language)
            block = extractor._figure_block("図1 市場規模\n- 2024年: 60億円")
            extractor.synthesize_section_content("章", "説明", [], "要件")
            extractor.synthesize_section_content("章", "説明", [], "要件",
                                                 figure_brief="図1 市場規模\n- 2024年: 60億円")
            assert block and block in calls[-1]
            assert calls[-1].replace(block, "") == calls[-2]

    def test_the_integration_pass_gets_the_brief_too(self):
        calls = []

        class Rec(FakeLLM):
            def generate(self, prompt, system_prompt=None, **kwargs):
                calls.append(prompt)
                return super().generate(prompt, system_prompt=system_prompt, **kwargs)

        extractor = ContentExtractor(Rec(), "ja")
        parts = [{"title": "論点", "content": "下書き"}]
        extractor._integrate_content("章", "説明", parts, "", figure_brief="図2 売上高\n- Toray: 300億円")
        prompt = calls[-1]
        assert "【この章の図】\n図2 売上高\n- Toray: 300億円" in prompt
        assert "統合ルール4の例外" in prompt
        assert prompt.index("【下書き断片】") < prompt.index("【この章の図】") \
            < prompt.index("【統合ルール】")

    def test_a_brief_with_its_own_heading_is_not_headed_twice(self):
        extractor = ContentExtractor(FakeLLM(), "ja")
        block = extractor._figure_block("【この章の図】\n図1 市場規模")
        assert block.count("【この章の図】") == 1
        assert extractor._figure_block("") == "" and extractor._figure_block(None) == ""

    def test_the_enhanced_writer_passes_the_brief_on(self):
        seen = {}
        extractor = ContentExtractor(FakeLLM(), "ja")
        extractor._generate_section_outline = lambda *a, **k: [{"title": "論点", "key_facts": []}]
        extractor._generate_point_content = lambda *a, **k: "下書き" * 60

        def integrate(*a, **k):
            seen.update(k)
            return "本文", "要約"

        extractor._integrate_content = integrate
        extractor.synthesize_section_content_enhanced("章", "説明", [], "要件", figure_brief="図1 X")
        assert seen["figure_brief"] == "図1 X"
        seen.clear()
        extractor.synthesize_section_content_enhanced("章", "説明", [], "要件")
        assert "figure_brief" not in seen


# ---------------------------------------------------------------------------
# resume
# ---------------------------------------------------------------------------

class TestResume:

    def _interrupted(self, tmp_path, cancel_in):
        events = []
        coord = FakeCoordinator(events, cancel_in=cancel_in)
        r, llm, search, budget = make(tmp_path, coordinator=coord, events=events)
        with pytest.raises(RunCancelled):
            r.conduct_research(query=QUERY, requirements=REQUIREMENTS)
        session = r.session
        return session, tmp_path / f"session_{session.session_id}.json", events

    def test_an_empty_chapter_is_researched_but_not_done(self, tmp_path):
        session, path, events = self._interrupted(tmp_path, "prepare")
        saved = ResearchSession.load(path)
        assert saved.state == ResearchState.CANCELLED
        assert saved.researched_sections == ["1", "2"] and saved.completed_sections == []
        for sid in ("1", "2"):
            entry = saved.section_contents[sid]
            assert entry["content"] == "" and entry["sources"] and entry["extracted_content"]
            assert saved.is_section_researched(sid) and not saved.is_section_done(sid)
        assert not [e for e in events if e[0] == "write"]

    def test_after_the_research_phase_nothing_is_researched_again(self, tmp_path):
        session, path, _events = self._interrupted(tmp_path, "prepare")
        events = []
        coord = FakeCoordinator(events)
        r, llm, search, budget = make(tmp_path, coordinator=coord, events=events)
        resumed = r.resume_research(path)
        assert resumed.state == ResearchState.COMPLETED
        assert search.search_calls == 0 and search.fetch_calls == 0
        assert not [e for e in events if e[0] in ("extract", "score", "plan")]
        assert steps(events) == [("prepare", None), ("pick", "1"), ("pick", "2"),
                                 ("assign_numbers", None),
                                 ("write", "1"), ("after_write", "1"),
                                 ("write", "2"), ("after_write", "2"), ("summary", None)]
        assert r.resume_plan == {"reused": [], "to_process": ["1", "2"]}
        assert resumed.completed_sections == ["1", "2"]
        for sid in ("1", "2"):
            assert resumed.section_contents[sid]["content"].strip()
            assert len(coord.parts[sid]) == len(session.section_contents[sid]["extracted_content"])
            assert coord.parts[sid][0].key_points
            assert coord.parts[sid][0].importance_score > 0
        assert all(rec.target_chars and rec.actual_chars for rec in budget.sections())
        assert "【この章の図】" in [p for p in llm.calls if kind_of(p)[0] == "write"][0]

    def test_a_written_chapter_is_kept_and_the_rest_is_written(self, tmp_path):
        session, path, _events = self._interrupted(tmp_path, "after_write:2")
        saved = ResearchSession.load(path)
        assert saved.completed_sections == ["1"]
        kept = saved.section_contents["1"]["content"]
        assert kept.strip() and saved.is_section_done("1") and not saved.is_section_done("2")
        events = []
        coord = FakeCoordinator(events)
        r, llm, search, budget = make(tmp_path, coordinator=coord, events=events)
        resumed = r.resume_research(path)
        assert search.search_calls == 0
        assert steps(events) == [("prepare", None), ("pick", "2"), ("assign_numbers", None),
                                 ("write", "2"), ("after_write", "2"), ("summary", None)]
        assert resumed.section_contents["1"]["content"] == kept
        assert resumed.completed_sections == ["1", "2"]
        # the kept chapter's sources still count for the ledger
        assert set(coord.parts) == {"1", "2"} and coord.parts["1"]
        assert set(coord.targets) == {"2"}
        assert budget.section("1").reused is True

    def test_a_ledger_handed_in_before_the_resume_is_not_recomputed(self, tmp_path):
        session, path, _events = self._interrupted(tmp_path, "prepare")
        events = []
        r, llm, search, budget = make(tmp_path, coordinator=FakeCoordinator(events), events=events)
        mine = ClaimsLedger([{"id": "c0001", "kind": "statement", "origin_section": "1",
                              "sections": ["1"], "text": "保存済みの主張", "importance": 0.9}])
        r.claims_ledger = mine
        r.resume_research(path)
        assert r.claims_ledger is mine

    def test_without_a_coordinator_a_researched_chapter_is_researched_again(self, tmp_path):
        session, path, _events = self._interrupted(tmp_path, "prepare")
        events = []
        r, llm, search, budget = make(tmp_path, events=events)
        resumed = r.resume_research(path)
        assert resumed.state == ResearchState.COMPLETED and search.search_calls > 0
        assert [e for e in events if e[0] in ("score", "write")] == \
            [("score", "1"), ("write", "1"), ("score", "2"), ("write", "2")]

    @pytest.mark.parametrize("scale", ["saving", None])
    def test_a_chapter_whose_scoring_a_cancel_cut_short_is_not_researched(self, tmp_path, scale):
        """The scoring falls back to the relevance when its call fails: a
        cancel during it must not leave the chapter checkpointed as
        researched with those fallback values."""
        events = []
        cancelled = {"at": False}

        class CancelAtScoring(RecLLM):
            def generate(self, prompt, system_prompt=None, **kwargs):
                if kind_of(prompt) == ("score", "2"):
                    cancelled["at"] = True
                if cancelled["at"]:
                    raise RunCancelled("cancelled by the test")
                return super().generate(prompt, system_prompt=system_prompt, **kwargs)

        r, llm, search, budget = make(tmp_path, scale=scale, coordinator=FakeCoordinator(events),
                                      llm=CancelAtScoring(events), events=events)

        def cancel_check():
            if cancelled["at"]:
                raise RunCancelled("cancelled by the test")
        r.cancel_check = cancel_check
        with pytest.raises(RunCancelled):
            r.conduct_research(query=QUERY, requirements=REQUIREMENTS)
        saved = ResearchSession.load(tmp_path / f"session_{r.session.session_id}.json")
        assert cancelled["at"] and saved.researched_sections == ["1"]
        assert not saved.is_section_researched("2")
        scored = saved.section_contents["1"]["extracted_content"]
        assert scored and all(e["importance_score"] != e["relevance_score"] for e in scored)

    def test_an_old_session_loads_without_the_key(self, tmp_path):
        s = ResearchSession(query="q")
        s.section_contents["1"] = {"title": "t", "content": "本文"}
        s.save(tmp_path / "s.json")
        loaded = ResearchSession.load(tmp_path / "s.json")
        assert loaded.researched_sections == [] and loaded.is_section_done("1")
        assert not loaded.is_section_researched("1")


# ---------------------------------------------------------------------------
# the executive summary picks key numbers and the key figure by id
# ---------------------------------------------------------------------------

class SummaryLLM(RecLLM):
    """Answers the summary with the SECOND offered number, an id that
    does not exist, and a figure id that does not exist."""

    def __init__(self, events=None, reply=None, **kw):
        super().__init__(events, **kw)
        self.reply = reply

    def _answer(self, prompt):
        if kind_of(prompt)[0] == "summary":
            if self.reply is not None:
                return self.reply
            offered = re.findall(r"^- (c\d{4}): ", prompt, flags=re.M)
            return json.dumps({
                "executive_summary": "要約。", "key_findings": ["発見"], "recommendations": [],
                "overall_confidence": "high",
                "key_number_ids": [offered[1], "c9999", offered[1]] if len(offered) > 1 else [],
                "key_figure_id": "ch_missing"}, ensure_ascii=False)
        return super()._answer(prompt)


class TestSummaryKeys:

    def _run(self, tmp_path, llm=None, catalogs=True, **kw):
        events = []
        coord = FakeCoordinator(events, catalogs=market_catalogs() if catalogs else None)
        llm = llm or SummaryLLM(events)
        llm.events = events
        r, session, llm, *_ = run(tmp_path, coordinator=coord, events=events, llm=llm, **kw)
        return r, session, llm, [p for p in llm.calls if kind_of(p)[0] == "summary"]

    def test_the_prompt_offers_numbers_and_figures_with_ids(self, tmp_path):
        r, session, llm, summaries = self._run(tmp_path)
        assert len(summaries) == 1                           # no extra call
        prompt = summaries[0]
        offered = re.findall(r"^- (c\d{4}): (.+)$", prompt, flags=re.M)
        assert 0 < len(offered) <= 8
        assert [cid for cid, _t in offered] == [n["id"] for n in r.claims_ledger.key_numbers(8)]
        assert any("市場規模 2024: 60億円" in text and "出典" in text for _c, text in offered)
        assert "- ch_1: 図1 炭素繊維の指標（第1章）" in prompt
        assert "- ch_2: 図2 炭素繊維の指標（第2章）" in prompt
        assert "key_number_ids" in prompt and "key_figure_id" in prompt and "3〜5個" in prompt

    def test_ids_are_resolved_by_the_program(self, tmp_path):
        r, session, llm, summaries = self._run(tmp_path)
        summary = session.section_contents["_executive_summary"]
        candidates = r.claims_ledger.key_numbers(8)
        chosen = [n["id"] for n in summary["key_numbers"]]
        # the valid id first (once), the unknown one dropped, then filled by importance
        assert chosen == [candidates[1]["id"], candidates[0]["id"], candidates[2]["id"]]
        for shown in summary["key_numbers"]:
            claim = r.claims_ledger.get(shown["id"])
            assert shown["value"] == claim["value"] and shown["unit"] == claim["unit"]
            assert shown["label"] and shown["source"] and shown["source_url"] == claim["source_urls"][0]
        assert "key_number_ids" not in summary
        assert summary["key_figure_id"] == "ch_2"            # unknown id: the best-scored figure
        assert summary["executive_summary"] == "要約。"

    def test_valid_choices_are_kept_and_capped_at_five(self, tmp_path):
        class Greedy(SummaryLLM):
            def _answer(self, prompt):
                if kind_of(prompt)[0] == "summary":
                    offered = re.findall(r"^- (c\d{4}): ", prompt, flags=re.M)
                    return json.dumps({"executive_summary": "要約。", "key_findings": [],
                                       "recommendations": [], "overall_confidence": "high",
                                       "key_number_ids": list(reversed(offered)),
                                       "key_figure_id": "ch_1"})
                return super()._answer(prompt)

        r, session, llm, summaries = self._run(tmp_path, llm=Greedy())
        summary = session.section_contents["_executive_summary"]
        offered = [n["id"] for n in r.claims_ledger.key_numbers(8)]
        assert [n["id"] for n in summary["key_numbers"]] == list(reversed(offered))[:5]
        assert summary["key_figure_id"] == "ch_1"

    def test_an_unreadable_reply_still_gets_numbers_and_a_figure(self, tmp_path):
        r, session, llm, summaries = self._run(tmp_path, llm=SummaryLLM(reply="これはJSONではない"))
        summary = session.section_contents["_executive_summary"]
        assert summary["executive_summary"] == "Summary generation failed"
        assert [n["id"] for n in summary["key_numbers"]] == \
            [n["id"] for n in r.claims_ledger.key_numbers(3)]
        assert summary["key_figure_id"] == "ch_2"

    def test_without_numbers_only_the_figure_is_chosen(self, tmp_path):
        r, session, llm, summaries = self._run(tmp_path, catalogs=False)
        prompt = summaries[0]
        assert "【主要な数値の候補】" not in prompt and "key_number_ids" not in prompt
        assert "【図の候補】" in prompt and "key_figure_id" in prompt
        summary = session.section_contents["_executive_summary"]
        assert summary["key_numbers"] == [] and summary["key_figure_id"] == "ch_2"

    def test_with_nothing_to_choose_the_prompt_is_the_old_one_and_the_keys_are_empty(self, tmp_path):
        events = []
        coord = FakeCoordinator(events)
        coord.summary_inputs = lambda: {"figures": []}
        r, session, llm, *_ = run(tmp_path, coordinator=coord, events=events)
        plain_events = []
        _r, _s, plain, *_ = run(tmp_path / "plain", events=plain_events)
        ours = [p for p in llm.calls if kind_of(p)[0] == "summary"][0]
        theirs = [p for p in plain.calls if kind_of(p)[0] == "summary"][0]
        assert "key_number_ids" not in ours and "key_figure_id" not in ours
        assert ours.split("【各セクションの要約】")[0] == theirs.split("【各セクションの要約】")[0]
        assert ours.split("上記をもとに")[1] == theirs.split("上記をもとに")[1]
        summary = session.section_contents["_executive_summary"]
        assert summary["key_numbers"] == [] and summary["key_figure_id"] is None

    def test_without_a_coordinator_the_summary_is_the_old_one(self, tmp_path):
        events = []
        r, session, llm, *_ = run(tmp_path, events=events)
        prompt = [p for p in llm.calls if kind_of(p)[0] == "summary"][0]
        assert "key_number_ids" not in prompt and "key_figure_id" not in prompt
        assert "【主要な数値の候補】" not in prompt and "【図の候補】" not in prompt
        summary = session.section_contents["_executive_summary"]
        assert "key_numbers" not in summary and "key_figure_id" not in summary
