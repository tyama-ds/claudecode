"""
Report scale (レポートの規模): saving / neutral / pro.

- pro: nothing changes (plan rules, config knobs, no ledger, no result key)
- neutral: flat 5-6 section plan, evidence quota per section, research
  stops on the quota or on saturation, one writing pass to
  min(the section's share, what its evidence supports), verification edits
  never lengthen, hard max = 1.2 x the body budget
- saving: neutral + a time budget checked between steps (a fake clock is
  injected; nothing here sleeps)
- the budget file, the recommended scale per provider, the CLI flags, and
  the inheritance by a re-research

No test contacts an LLM server or the Web: the LLM and the search client
are the fakes of the existing pipeline tests.
"""

import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from deep_research_tool import report_scale as rs
from deep_research_tool.api.base import TokenUsage, record_usage
from deep_research_tool.config import CrawlMode, ResearchSourceMode, create_config
from deep_research_tool.presets import (PRO_REPORT_SCALE, RECOMMENDED, REPORT_SCALES,
                                        apply_recommended, recommended_params)
from deep_research_tool.report.finalization import (FinalizationController, LoopBudget,
                                                    count_body_chars)
from deep_research_tool.research.content_extractor import ContentExtractor
from deep_research_tool.research.query_generator import (QueryGenerator, ResearchPlan,
                                                         TableOfContents, TableOfContentsItem)
from deep_research_tool.research.researcher import Researcher, ResearchState
from deep_research_tool.revision import inherit_report_scale
from deep_research_tool.tests.test_e2e_pipeline import FakeLLM, FakeSearchClient
from deep_research_tool.tests import test_finalization_integration as fi
from deep_research_tool.utils.helpers import ResearchWarnings


class FakeClock:
    """A clock the test moves by hand (seconds)."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance_minutes(self, minutes):
        self.t += minutes * 60.0


def cfg(**kw):
    kw.setdefault("openai_api_key", "sk-test")
    return create_config(**kw)


def settings(scale="neutral", **kw):
    return rs.ScaleSettings(scale=scale, **kw)


def part(points, url="https://example.com/a", score=0.8):
    return SimpleNamespace(key_points=list(points), processed_content="本文", source_url=url,
                           importance_score=score, relevance_score=score)


def distinct_points(n, start=0):
    topics = ["航空機向け需要の回復", "原料価格の上昇圧力", "風力発電ブレードの採用拡大",
              "自動車の軽量化ニーズ", "リサイクル技術の商用化", "国内生産能力の増強投資",
              "海外メーカーとの価格競争", "水素タンク用途の立ち上がり", "建築補強材としての利用",
              "スポーツ用品市場の成熟", "研究開発費の推移と重点領域", "輸出比率と為替の影響"]
    return [f"{topics[(start + i) % len(topics)]}（論点{start + i}）" for i in range(n)]


# ---------------------------------------------------------------------------
# pro: nothing changes
# ---------------------------------------------------------------------------

ORIGINAL_RULES = {
    "ja_point": "各メインセクションには必ず2-3個のサブセクションを含める",
    "ja_required": "- 最低5つのメインセクション\n- 各メインセクションに2-3個のサブセクション\n- 25個以上の検索クエリ",
    "en_point": "Each main section MUST have 2-3 subsections",
    "en_required": "- Generate at least 5 main sections\n- Each main section MUST have 2-3 subsections\n"
                   "- Generate at least 25 search queries",
}

SCALE_KNOBS = [("report", "hard_max_body_chars"), ("report", "hard_min_body_chars"),
               ("research", "max_queries_per_iteration"), ("research", "max_gap_fill_rounds"),
               ("research", "crawl_mode"), ("research", "min_iterations"),
               ("research", "max_iterations"), ("research", "verification_profile"),
               ("research", "extraction_max_chunks"), ("research", "extraction_max_tokens"),
               ("research", "imozuru_max_rounds"), ("research", "imozuru_max_sources"),
               ("research", "imozuru_max_seconds")]


def knobs(config):
    return {(p, n): getattr(getattr(config, p), n) for p, n in SCALE_KNOBS}


class TestFullChangesNothing:

    def test_the_default_is_pro_with_the_documented_budgets(self):
        rc = cfg().research
        assert rc.report_scale == "pro"
        assert (rc.scale_body_chars, rc.scale_time_budget_minutes) == (30000, 40)
        assert (rc.scale_chars_per_evidence, rc.scale_relevance_rate,
                rc.scale_compression_rate) == (200, 0.7, 0.8)

    def test_the_plan_rules_are_the_original_text(self):
        gen = QueryGenerator(Mock(), language="ja")
        assert gen.scale_plan is None
        assert gen._structure_rules() == ORIGINAL_RULES
        assert gen._max_flat_sections() is None

    def test_apply_leaves_every_knob_alone(self):
        config = cfg()
        before = knobs(config)
        out = rs.apply_report_scale(config)
        assert out.active is False and knobs(config) == before

    def test_an_external_engine_ignores_the_scale(self):
        config = cfg(report_scale="saving")
        config.research.research_engine = "some_engine"
        before = knobs(config)
        assert rs.apply_report_scale(config).scale == "pro"
        assert knobs(config) == before

    def test_a_researcher_without_a_scale_keeps_its_settings(self, tmp_path):
        r = Researcher(llm_client=FakeLLM(), search_client=FakeSearchClient(), output_dir=tmp_path,
                       max_queries_per_iteration=3, max_gap_fill_rounds=1)
        assert r.scale is None and r.query_generator.scale_plan is None
        assert (r.max_queries_per_iteration, r.max_gap_fill_rounds) == (3, 1)
        assert r.use_enhanced_synthesis is True

    def test_a_pro_run_has_no_scale_key_and_no_budget_file(self, tmp_path):
        ResearchWarnings.reset()
        tool = fi.build_tool(tmp_path, fi.make_llm(), fi.FakeSearch())
        seen = {}

        def factory(**kw):
            seen.update(kw)
            return fi.FakeResearcher(session, locker)

        plan = fi.make_plan([("1", "市場シェア", "A社のシェアを明らかにする")])
        session = fi.make_session(plan, {"1": {
            "title": "市場シェア", "content": fi.long_body("1", "市場シェア", fi.CLAIM_SENTENCE),
            "evidence": fi.SUPPORTED_EVIDENCE}})
        locker = fi.make_locker(tmp_path, fi.SUPPORTED_EVIDENCE)
        with fi.patch("deep_research_tool.main.Researcher", new=factory):
            result = tool.run(query="市場調査")
        assert "scale" not in result and seen["scale"] is None
        assert tool.scale_budget is None
        assert not list(Path(tmp_path).rglob("budget_*.json"))
        assert "report_scale" not in json.dumps(tool._run_config_snapshot())


# ---------------------------------------------------------------------------
# the settings and the knobs a scaled run tightens
# ---------------------------------------------------------------------------

class TestSettings:

    def test_quota_and_target_follow_the_named_constants(self):
        s = settings()
        net = 200 * 0.7 * 0.8
        assert s.chars_per_evidence_net == pytest.approx(net)
        share = 30000 // 6
        assert s.evidence_quota(share) == math.ceil(share / net) == 45
        assert s.hard_max_chars == 36000
        # target = min(share, what the evidence supports)
        assert s.writing_target(share, 20) == int(20 * net) == 2240
        assert s.writing_target(share, 500) == share
        # very thin: a short paragraph, never the share
        assert s.writing_target(share, 1) == rs.MIN_SECTION_TARGET_CHARS

    def test_the_constants_are_configurable(self):
        s = rs.ScaleSettings.from_config(cfg(
            report_scale="neutral", scale_body_chars=12000, scale_chars_per_evidence=100,
            scale_relevance_rate=0.5, scale_compression_rate=0.5))
        assert s.body_chars == 12000 and s.chars_per_evidence_net == pytest.approx(25)
        assert s.evidence_quota(2000) == 80

    def test_neutral_tightens_the_cap_queries_and_gap_fill_only(self):
        config = cfg(report_scale="neutral", max_queries_per_iteration=3, max_gap_fill_rounds=2)
        before = knobs(config)
        s = rs.apply_report_scale(config)
        assert s.active and not s.timed and s.gap_fill_rounds == 1 and s.max_crawl_steps == 3
        assert config.report.hard_max_body_chars == 36000
        assert config.research.max_queries_per_iteration == 2
        assert config.research.max_gap_fill_rounds == 1
        changed = {k for k, v in knobs(config).items() if v != before[k]}
        assert changed == {("report", "hard_max_body_chars"),
                           ("research", "max_queries_per_iteration"),
                           ("research", "max_gap_fill_rounds")}

    def test_a_smaller_value_of_the_user_is_kept(self):
        config = cfg(report_scale="neutral", max_queries_per_iteration=1, max_gap_fill_rounds=0,
                     hard_max_body_chars=20000)
        rs.apply_report_scale(config)
        assert config.research.max_queries_per_iteration == 1
        assert config.research.max_gap_fill_rounds == 0
        assert config.report.hard_max_body_chars == 20000

    def test_saving_also_goes_fast(self):
        config = cfg(report_scale="saving", scale_time_budget_minutes=25, imozuru=True)
        s = rs.apply_report_scale(config)
        rc = config.research
        assert s.timed and s.time_budget_minutes == 25 and s.gap_fill_rounds == 0
        assert s.max_crawl_steps == 1
        assert rc.crawl_mode == CrawlMode.FAST_BATCH
        assert (rc.min_iterations, rc.max_iterations) == (1, 1)
        assert rc.verification_profile == "fast" and rc.max_gap_fill_rounds == 0
        assert rc.extraction_max_chunks == rs.SAVING_EXTRACTION_MAX_CHUNKS
        assert rc.extraction_max_tokens == rs.SAVING_EXTRACTION_MAX_TOKENS
        assert (rc.imozuru_max_rounds, rc.imozuru_max_sources, rc.imozuru_max_seconds) == (2, 6, 180)

    def test_applying_twice_or_after_a_change_equals_applying_once(self):
        config = cfg(report_scale="saving")
        original = knobs(cfg())
        rs.apply_report_scale(config)
        once = knobs(config)
        rs.apply_report_scale(config)
        assert knobs(config) == once
        config.research.report_scale = "pro"
        rs.apply_report_scale(config)
        assert knobs(config) == original

    @pytest.mark.parametrize("kw", [
        {"report_scale": "huge"}, {"report_scale": "neutral", "scale_body_chars": 10},
        {"report_scale": "saving", "scale_time_budget_minutes": 0},
        {"scale_relevance_rate": 1.5}, {"scale_chars_per_evidence": 1}])
    def test_bad_values_are_refused(self, kw):
        with pytest.raises(ValueError):
            cfg(**kw)

    def test_validate_reports_a_bad_scale_set_afterwards(self):
        config = cfg()
        config.research.report_scale = "huge"
        assert any("report_scale" in e for e in config.validate())
        assert not any("scale" in e for e in cfg(report_scale="neutral").validate())


# ---------------------------------------------------------------------------
# the ledger: quota, saturation, time, gap-fill
# ---------------------------------------------------------------------------

class TestLedger:

    def _budget(self, scale="neutral", clock=None, body=1000, sections=2, **kw):
        b = rs.ScaleBudget(settings(scale, body_chars=body, **kw), clock=clock or FakeClock())
        b.plan_sections([(str(i + 1), f"第{i + 1}章") for i in range(sections)])
        return b

    def test_the_budget_is_split_evenly(self):
        b = self._budget(body=30000, sections=6)
        assert [r.share_chars for r in b.sections()] == [5000] * 6
        assert [r.quota for r in b.sections()] == [45] * 6

    def test_research_stops_on_the_quota(self):
        b = self._budget()                       # share 500 -> quota 5
        assert b.section("1").quota == 5
        assert b.note_step("1", [part(distinct_points(3))]) is None
        assert b.note_step("1", [part(distinct_points(3)), part(distinct_points(3, 3))]) == "quota"
        assert b.section("1").stop_reason == "quota" and b.section("1").crawl_steps == 2

    def test_research_stops_on_saturation(self):
        b = self._budget()
        first = [part(distinct_points(2))]
        assert b.note_step("1", first) is None
        # a step that brings only reposts of what is known adds nothing
        assert b.note_step("1", first + [part(distinct_points(2), url="https://example.com/b")]) \
            == "saturated"
        rec = b.section("1")
        assert rec.evidence_found == 4 and rec.distinct_evidence == 2

    def test_the_steps_run_out(self):
        b = self._budget(body=20000)             # a quota far away
        parts = []
        reasons = []
        for step in range(3):
            parts.append(part(distinct_points(1, step)))
            reasons.append(b.note_step("1", list(parts)))
        assert reasons == [None, None, "exhausted"]

    def test_neutral_has_no_time_limit(self):
        clock = FakeClock()
        b = self._budget(clock=clock)
        clock.advance_minutes(10000)
        assert b.time_exceeded("x") is False and b.time_exceeded_at is None
        assert b.begin_section("1").minimal_pass is False

    def test_saving_after_the_budget_gives_a_minimal_pass(self):
        clock = FakeClock()
        b = self._budget("saving", clock=clock, time_budget_minutes=40)
        assert b.begin_section("1").minimal_pass is False
        assert b.note_step("1", [part(distinct_points(1))]) == "exhausted"   # one pass per section
        clock.advance_minutes(39)
        assert b.time_exceeded("x") is False
        clock.advance_minutes(2)
        rec = b.begin_section("2")
        assert rec.minimal_pass is True and rec.quota == 3           # 5 halved, rounded up
        assert b.note_step("2", [part(distinct_points(1))]) == "time"
        assert b.time_exceeded_at == "section 2"
        assert "時間の目安（約40分）" in b.section_note("2")

    def test_gap_fill_only_under_half_the_quota_and_once(self):
        b = self._budget()                       # quota 5
        b.note_step("1", [part(distinct_points(2))])
        assert b.needs_gap_fill("1") is True     # 2 < 2.5
        b.section("1").gap_fill = True
        assert b.needs_gap_fill("1") is False    # at most one round
        b.note_step("2", [part(distinct_points(3))])
        assert b.needs_gap_fill("2") is False    # 3 >= 2.5

    def test_saving_never_gap_fills(self):
        b = self._budget("saving")
        b.note_step("1", [part(distinct_points(1))])
        assert b.needs_gap_fill("1") is False

    def test_the_target_is_never_padded_and_a_thin_section_says_so(self):
        b = self._budget(body=30000, sections=6)
        parts = [part(distinct_points(10))]
        assert b.set_target("1", parts) == int(10 * 112) == 1120      # < share 5000
        assert b.section("1").thin is True
        note = b.section_note("1")
        assert "根拠が少なかった" in note and "10 件／目安 45 件" in note
        rich = [part([f"{p}・観点{i}" for p in distinct_points(12)], url=f"https://e.example/{i}")
                for i in range(40)]
        target = b.set_target("2", rich)
        assert target <= 5000 and target == min(5000, int(b.section("2").distinct_evidence * 112))

    def test_the_ledger_dict(self):
        b = self._budget()
        b.note_step("1", [part(distinct_points(6))])
        b.set_target("1", [part(distinct_points(6))])
        b.set_actual("1", 480)
        d = b.to_dict(llm_calls={"plan": 1, "writing": 2, "other": 3})
        assert d["scale"] == "neutral" and d["body_budget_chars"] == 1000
        assert d["hard_max_body_chars"] == 1200 and d["time_budget_minutes"] is None
        assert set(rs.LLM_STAGES) <= set(d["llm_calls"]["by_stage"])
        assert d["llm_calls"]["total"] == 6 and d["llm_calls"]["by_stage"]["other"] == 3
        s1 = d["sections"][0]
        assert {"quota", "evidence_found", "distinct_evidence", "target_chars", "actual_chars",
                "stop_reason", "gap_fill"} <= set(s1)
        assert s1["stop_reason"] == "quota" and s1["actual_chars"] == 480
        assert d["stop_reasons"] == {"quota": 1}
        assert d["measured"]["relevance_rate"] == 1.0
        assert d["measured"]["compression_rate"] == round(480 / (6 * 200), 3)
        json.dumps(d)


# ---------------------------------------------------------------------------
# the plan of a scaled report
# ---------------------------------------------------------------------------

def big_plan(chapters=8, subs=2):
    items = []
    for i in range(chapters):
        item = TableOfContentsItem(section=str(i + 1), title=f"論点{i + 1}の分析", description="説明")
        item.subsections = [TableOfContentsItem(section=f"{i + 1}.{k + 1}", title=f"細目{i + 1}-{k + 1}",
                                                description="d") for k in range(subs)]
        items.append(item)
    return ResearchPlan(title="t", summary="s", table_of_contents=TableOfContents(title="t", items=items),
                        search_queries=[f"q{i}" for i in range(30)])


class TestPlan:

    def _generator(self, tmp_path, scale="neutral"):
        budget = rs.ScaleBudget(settings(scale))
        r = Researcher(llm_client=FakeLLM(), search_client=FakeSearchClient(), output_dir=tmp_path,
                       scale=budget)
        return r

    def test_the_rules_ask_for_five_or_six_flat_sections(self, tmp_path):
        gen = self._generator(tmp_path).query_generator
        rules = gen._structure_rules()
        assert "メインセクションは5〜6個" in rules["ja_required"]
        assert "サブセクションは作らない" in rules["ja_required"]
        assert "各セクションにつき2個" in rules["ja_required"]
        assert "5-6 main sections" in rules["en_required"]
        assert "Do NOT create subsections" in rules["en_required"]
        for text in ORIGINAL_RULES.values():
            assert text not in rules.values()

    def test_subsections_are_folded_and_chapters_capped(self, tmp_path):
        gen = self._generator(tmp_path).query_generator
        plan = gen._fit_plan_to_scale(big_plan(8, 2))
        items = plan.table_of_contents.items
        assert len(items) == 6 and all(not it.subsections for it in items)
        assert "細目1-1" in items[0].description and "細目1-2" in items[0].description
        # the budget fitting of the classic plan delegates to it
        plan = gen._fit_plan_to_budget(big_plan(7, 3))
        assert len(plan.table_of_contents.items) == 6
        assert all(not it.subsections for it in plan.table_of_contents.items)

    def test_a_small_plan_is_not_padded(self, tmp_path):
        gen = self._generator(tmp_path).query_generator
        assert len(gen._fit_plan_to_scale(big_plan(3, 0)).table_of_contents.items) == 3

    def test_the_researcher_takes_the_scale_settings(self, tmp_path):
        r = self._generator(tmp_path)
        assert r.max_queries_per_iteration == 2 and r.max_gap_fill_rounds == 1
        assert r.use_enhanced_synthesis is True               # neutral keeps the writer
        t = self._generator(tmp_path, "saving")
        assert t.max_gap_fill_rounds == 0 and t.use_enhanced_synthesis is False


# ---------------------------------------------------------------------------
# the research loop under a scale (fake LLM / fake search)
# ---------------------------------------------------------------------------

class ScaleLLM(FakeLLM):
    """FakeLLM whose extraction returns ``points`` key points per page:
    distinct ones (a counter) or always the same. It counts its calls in
    the run's usage statistics like a real client does."""

    def __init__(self, points=3, distinct=True):
        super().__init__()
        self.points, self.distinct, self.n = points, distinct, 0
        self.model = "fake"

    def generate(self, prompt, system_prompt=None, **kwargs):
        record_usage(self, TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2))
        return super().generate(prompt, system_prompt=system_prompt, **kwargs)

    def _answer(self, prompt):
        if "processed_content" in prompt and "estimated_complexity" not in prompt:
            if self.distinct:
                points = distinct_points(self.points, self.n)
                self.n += self.points
            else:
                points = ["年率10%成長"]
            return json.dumps({"processed_content": "炭素繊維市場は成長している。" + "".join(points),
                               "key_points": points, "quotes": [], "relevance_score": 0.8,
                               "extraction_notes": ""}, ensure_ascii=False)
        return super()._answer(prompt)


def run_scaled(tmp_path, scale="neutral", llm=None, clock=None, body=1000, minutes=40,
               before_section=None, **researcher_kw):
    ResearchWarnings.reset()
    llm = llm or ScaleLLM()
    search = FakeSearchClient()
    budget = rs.ScaleBudget(settings(scale, body_chars=body, time_budget_minutes=minutes),
                            clock=clock or FakeClock())
    kw = dict(source_mode=ResearchSourceMode.WEB, crawl_mode=CrawlMode.STANDARD,
              use_enhanced_synthesis=False, filter_mode="none", max_gap_fill_rounds=1,
              max_queries_per_iteration=2, max_pages_per_query=2, section_workers=1)
    kw.update(researcher_kw)
    researcher = Researcher(llm_client=llm, search_client=search, output_dir=tmp_path,
                            scale=budget, **kw)
    if before_section is not None:
        real = researcher._run_section

        def wrapped(*a, **k):
            before_section(budget)
            return real(*a, **k)
        researcher._run_section = wrapped
    session = researcher.conduct_research(query="炭素繊維の市場調査", requirements="目次は2章構成でよい")
    return researcher, session, llm, search, budget


class TestResearchLoop:

    def test_the_quota_stops_the_research(self, tmp_path):
        # share 500 -> quota 5; the first step brings 4 pages x 3 distinct points
        r, session, llm, search, budget = run_scaled(tmp_path)
        assert session.state == ResearchState.COMPLETED
        for rec in budget.sections():
            assert rec.quota == 5 and rec.stop_reason == "quota" and rec.crawl_steps == 1
            assert rec.distinct_evidence >= 5 and rec.gap_fill is False
            assert rec.target_chars == 500                     # min(share, supported)
            assert rec.actual_chars and rec.actual_chars > 0
        stops = [it.stop_reason for it in session.iterations]
        assert stops and all(s == "scale_quota" for s in stops)
        assert not [w for w in ResearchWarnings.get_instance().get_all()
                    if w.get("source") == "ReportScale"]

    def test_saturation_stops_the_research_and_the_section_stays_short(self, tmp_path):
        # every page repeats one statement: the second step adds nothing
        r, session, llm, search, budget = run_scaled(
            tmp_path, llm=ScaleLLM(distinct=False), body=20000)
        assert session.state == ResearchState.COMPLETED
        for rec in budget.sections():
            assert rec.distinct_evidence == 1 and rec.quota == 90
            assert rec.stop_reason in ("saturated", "exhausted")
            assert rec.crawl_steps <= rs.NEUTRAL_MAX_CRAWL_STEPS
            assert rec.target_chars == rs.MIN_SECTION_TARGET_CHARS      # not the 10,000 share
            assert rec.thin is True
        assert "saturated" in budget.stop_reasons()
        notes = [w["message"] for w in ResearchWarnings.get_instance().get_all()
                 if w.get("source") == "ReportScale"]
        assert len(notes) == 2 and all("水増しせず短くまとめています" in n for n in notes)

    def test_gap_fill_runs_at_most_once_and_only_when_under_half(self, tmp_path):
        r, session, llm, search, budget = run_scaled(
            tmp_path, llm=ScaleLLM(distinct=False), body=20000)
        assert all(rec.gap_fill is True for rec in budget.sections())
        # enough evidence: no gap-fill at all
        r2, s2, llm2, search2, budget2 = run_scaled(tmp_path / "b")
        assert all(rec.gap_fill is False for rec in budget2.sections())

    def test_the_writer_is_told_the_section_target(self, tmp_path):
        extractor = ContentExtractor(FakeLLM())
        default = extractor._target()
        assert default == extractor.target_chars_per_section
        with extractor.section_target(777):
            assert extractor._target() == 777
            assert "777" in extractor._length_rule()
        assert extractor._target() == default
        # the research loop writes each section under its own target
        ResearchWarnings.reset()
        budget = rs.ScaleBudget(settings(body_chars=1000), clock=FakeClock())
        r = Researcher(llm_client=ScaleLLM(), search_client=FakeSearchClient(),
                       output_dir=tmp_path, scale=budget,
                       source_mode=ResearchSourceMode.WEB, crawl_mode=CrawlMode.STANDARD,
                       use_enhanced_synthesis=False, filter_mode="none",
                       max_queries_per_iteration=2, max_pages_per_query=2, section_workers=1)
        seen = []
        real = r.content_extractor.synthesize_section_content

        def spy(*a, **k):
            seen.append(r.content_extractor._target())
            return real(*a, **k)

        r.content_extractor.synthesize_section_content = spy
        r.conduct_research(query="炭素繊維の市場調査", requirements="目次は2章構成でよい")
        assert seen == [rec.target_chars for rec in budget.sections()] == [500, 500]

    def test_saving_gives_late_sections_one_minimal_pass(self, tmp_path):
        clock = FakeClock()
        started = []

        def before_section(budget):
            # the first section starts in time; the budget runs out while it is written
            if started:
                clock.advance_minutes(41)
            started.append(1)

        r, session, llm, search, budget = run_scaled(
            tmp_path, scale="saving", clock=clock, before_section=before_section,
            crawl_mode=CrawlMode.STANDARD, max_gap_fill_rounds=0)
        assert session.state == ResearchState.COMPLETED
        first, second = budget.sections()
        assert first.minimal_pass is False and first.stop_reason == "quota"
        assert second.minimal_pass is True and second.stop_reason == "time"
        assert second.quota == 3 and second.crawl_steps == 1 and second.gap_fill is False
        assert budget.time_exceeded_at == "section 2"
        # one query only for the late section
        late = [it for it in session.iterations if it.section == "2"]
        assert len(late) == 1 and len(late[0].queries_executed) == rs.TIME_EXCEEDED_QUERIES
        notes = [w["message"] for w in ResearchWarnings.get_instance().get_all()
                 if w.get("source") == "ReportScale"]
        assert len(notes) == 1 and "調査を最小限で打ち切りました" in notes[0]
        # both sections are written all the same
        assert session.section_contents["2"]["content"]


# ---------------------------------------------------------------------------
# verification under a scale: never longer, hard max respected
# ---------------------------------------------------------------------------

def verdict(body_chars, issues=None):
    from deep_research_tool.tests.test_finalization import make_verdict
    return make_verdict(body_chars=body_chars, issues=issues or [])


class TestVerificationNeverLengthens:

    def _controller(self, **kw):
        return FinalizationController(verify_fn=lambda ch: verdict(100),
                                      validate_citations_fn=lambda s, t: True, **kw)

    def test_a_longer_edit_is_rejected_a_shorter_one_applied(self):
        ctrl = self._controller(no_expand=True)
        before = "市場は拡大している [SOURCE 1]。" * 10
        chapters = {"1": before}
        assert ctrl._apply_edit(chapters, "1", before + "さらに詳しい説明を追加する。" * 5) is False
        assert chapters["1"] == before
        shorter = "市場は拡大している [SOURCE 1]。" * 6
        assert ctrl._apply_edit(chapters, "1", shorter) is True and chapters["1"] == shorter
        assert ctrl._apply_edit(chapters, "1", shorter) is True          # the same size is kept

    def test_a_hedge_may_add_a_few_words_only(self):
        ctrl = self._controller(no_expand=True)
        before = "A社のシェアは52%である [SOURCE 1]。" * 10
        chapters = {"1": before}
        hedged = before + "（未確認）"
        assert ctrl._apply_edit(chapters, "1", hedged, hedge=True) is True
        much = hedged + "補足。" * 200
        assert ctrl._apply_edit(chapters, "1", much, hedge=True) is False

    def test_without_the_scale_edits_may_grow_as_before(self):
        ctrl = self._controller()
        chapters = {"1": "短い本文 [SOURCE 1]。"}
        assert ctrl._apply_edit(chapters, "1", "短い本文 [SOURCE 1]。" + "増補。" * 50) is True

    def test_a_rewrite_round_never_grows_the_body(self):
        from deep_research_tool.report.finalization import (ISSUE_INSUFFICIENT_EXPLANATION,
                                                            VerificationIssue)
        body = "初稿の本文である [SOURCE 1]。" * 20
        state = {"n": 0}

        def verify_fn(chapters):
            state["n"] += 1
            issues = [VerificationIssue(section_id="1", type=ISSUE_INSUFFICIENT_EXPLANATION,
                                        severity="important", reason="浅い")] if state["n"] == 1 else []
            return verdict(count_body_chars(chapters["1"]), issues)

        ctrl = FinalizationController(
            verify_fn=verify_fn, validate_citations_fn=lambda s, t: True, no_expand=True,
            rewrite_fn=lambda sid, issues: body + "大幅に増補した説明。" * 30)
        out = ctrl.run({"1": body})
        assert out["chapters"]["1"] == body

    def test_a_body_over_the_hard_max_is_fitted(self):
        # 1.2 x budget = the ceiling; the fit pass runs without a fixed target
        long_text = "市場は拡大している [SOURCE 1]。" * 100
        short_text = "市場は拡大している [SOURCE 1]。" * 30
        ceiling = count_body_chars(short_text) + 50

        def verify_fn(chapters):
            return verdict(count_body_chars(chapters["1"]))

        asked = []

        def length_fn(sid, issues):
            asked.append(sid)
            return short_text

        ctrl = FinalizationController(
            verify_fn=verify_fn, validate_citations_fn=lambda s, t: True, length_fn=length_fn,
            no_expand=True, fit_ceiling_chars=ceiling, hard_max_body_chars=ceiling,
            budget=LoopBudget(max_final_research_rounds=0, max_final_revision_rounds=0))
        out = ctrl.run({"1": long_text})
        assert asked == ["1"]
        assert count_body_chars(out["chapters"]["1"]) <= ceiling

    def test_without_a_ceiling_the_fit_pass_stays_off(self):
        asked = []
        ctrl = FinalizationController(
            verify_fn=lambda ch: verdict(count_body_chars(ch["1"])),
            validate_citations_fn=lambda s, t: True,
            length_fn=lambda sid, issues: asked.append(sid))
        ctrl.run({"1": "本文 [SOURCE 1]。" * 100})
        assert asked == []

    def test_the_time_budget_closes_the_extra_rounds(self):
        up = {"v": False}
        b = LoopBudget(stop_fn=lambda: up["v"])
        assert b.research_allowed() and b.revision_allowed()
        up["v"] = True
        assert not b.research_allowed() and not b.revision_allowed()

    def test_the_runner_of_a_scaled_run_is_no_expand_with_the_hard_max(self, tmp_path):
        tool = fi.build_tool(tmp_path, fi.make_llm(), fi.FakeSearch(), report_scale="neutral",
                             scale_body_chars=2000)
        rs.apply_report_scale(tool.config)
        assert tool.config.report.hard_max_body_chars == 2400
        full = fi.build_tool(tmp_path, fi.make_llm(), fi.FakeSearch())
        assert full.config.report.hard_max_body_chars is None


# ---------------------------------------------------------------------------
# the whole run: budget file, result key, skipped stages (fake clock)
# ---------------------------------------------------------------------------

class LedgerResearcher(fi.FakeResearcher):
    """FakeResearcher that fills the run's ledger the way the research
    loop does (the loop itself is tested above)."""

    def __init__(self, session, locker, scale, clock=None, minutes_spent=0):
        super().__init__(session, locker)
        self.scale, self.clock, self.minutes_spent = scale, clock, minutes_spent

    def conduct_research(self, **kwargs):
        if self.scale is not None:
            plan = self.session.research_plan
            self.scale.plan_sections([(it.section, it.title) for it in plan.table_of_contents.items])
            for it in plan.table_of_contents.items:
                parts = [part(distinct_points(12))]
                self.scale.begin_section(it.section)
                self.scale.note_step(it.section, parts)
                self.scale.set_target(it.section, parts)
        if self.clock is not None:
            self.clock.advance_minutes(self.minutes_spent)
        return self.session


class CountingLLM(fi.RoutedLLM):
    model = "fake"

    def generate(self, prompt, **kwargs):
        record_usage(self, TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2))
        return super().generate(prompt, **kwargs)


def run_scaled_tool(tmp_path, clock=None, minutes_spent=0, **config_kwargs):
    ResearchWarnings.reset()
    llm = (CountingLLM().on("extract", fi.default_extract).on("judge", fi.support_if_evidence)
           .on("coverage", fi.all_answered_coverage))
    tool = fi.build_tool(tmp_path, llm, fi.FakeSearch(), **config_kwargs)
    if clock is not None:
        tool.scale_clock = clock
    plan = fi.make_plan([("1", "市場シェア", "A社のシェアを明らかにする")])
    session = fi.make_session(plan, {"1": {
        "title": "市場シェア", "content": fi.long_body("1", "市場シェア", fi.CLAIM_SENTENCE),
        "evidence": fi.SUPPORTED_EVIDENCE}})
    locker = fi.make_locker(tmp_path, fi.SUPPORTED_EVIDENCE)
    seen = {}

    def factory(**kw):
        seen.update(kw)
        return LedgerResearcher(session, locker, kw.get("scale"), clock, minutes_spent)

    with fi.patch("deep_research_tool.main.Researcher", new=factory):
        result = tool.run(query="市場調査")
    return tool, result, llm, seen


class TestWholeRun:

    def test_the_budget_file_and_the_result_key(self, tmp_path):
        tool, result, llm, seen = run_scaled_tool(tmp_path, report_scale="neutral",
                                                  scale_body_chars=2000)
        assert seen["scale"] is tool.scale_budget
        scale = result["scale"]
        path = Path(scale["budget_file"])
        assert path.name.startswith("budget_") and path.suffix == ".json" and path.is_file()
        assert path.parent == Path(tool.config.report.output_dir)
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["scale"] == "neutral" and data["body_budget_chars"] == 2000
        assert data["hard_max_body_chars"] == 2400 and data["time_budget_minutes"] is None
        assert data["time_exceeded"] is False
        (s1,) = data["sections"]
        assert s1["section"] == "1" and s1["quota"] == math.ceil(2000 / 112)
        assert s1["distinct_evidence"] == 12 and s1["evidence_found"] == 12
        assert s1["target_chars"] == min(2000, int(12 * 112))
        assert s1["stop_reason"] == "exhausted" and s1["gap_fill"] is False
        assert s1["actual_chars"] and s1["actual_chars"] > 0          # the final body's size
        assert set(data["measured"]) == {"relevance_rate", "compression_rate"}
        calls = data["llm_calls"]
        assert set(rs.LLM_STAGES) <= set(calls["by_stage"])
        assert calls["by_stage"]["verification"] >= 1
        assert calls["total"] == sum(calls["by_stage"].values()) >= 1
        # V1 evidence enhancement is off under a scale
        assert "evidence_enhancement" in data["skipped_stages"]
        # the run snapshot records the scale (a re-research inherits it)
        snap = tool._run_config_snapshot()
        assert snap["report_scale"] == "neutral" and snap["scale_body_chars"] == 2000

    def test_saving_skips_the_optional_stages_after_the_budget(self, tmp_path):
        clock = FakeClock()
        tool, result, llm, seen = run_scaled_tool(
            tmp_path, clock=clock, minutes_spent=45, report_scale="saving",
            scale_time_budget_minutes=40, verification_profile="strict")
        budget = tool.scale_budget
        assert budget.settings.timed and budget.elapsed_minutes() >= 45
        assert tool.config.research.verification_profile == "fast"
        # the verification pass itself ran; no extra round may start any more
        assert llm.prompts("extract")
        assert result["scale"]["time_budget_minutes"] == 40
        assert result["scale"]["elapsed_minutes"] >= 45

    def test_the_time_budget_reaches_the_finalization_loop(self, tmp_path):
        clock = FakeClock()
        tool = fi.build_tool(tmp_path, fi.make_llm(), fi.FakeSearch(), report_scale="saving",
                             verification_profile="strict")
        tool.config.research.verification_profile = "strict"   # rounds to close
        tool.scale_budget = rs.ScaleBudget(rs.ScaleSettings.from_config(tool.config), clock=clock)
        plan = fi.make_plan([("1", "市場シェア", "A社のシェアを明らかにする")])
        session = fi.make_session(plan, {"1": {"title": "市場シェア", "content": "本文",
                                               "evidence": fi.SUPPORTED_EVIDENCE}})
        locker = fi.make_locker(tmp_path, fi.SUPPORTED_EVIDENCE)
        runner = tool._build_finalization_runner(session, locker, "q")
        assert runner.no_expand is True and runner.budget.stop_fn is not None
        assert runner.budget.max_final_research_rounds > 0
        assert runner.budget.research_allowed() and runner.budget.revision_allowed()
        clock.advance_minutes(41)
        assert not runner.budget.research_allowed() and not runner.budget.revision_allowed()
        assert "verification_extra_rounds" in tool.scale_budget.skipped_stages
        assert tool.scale_budget.time_exceeded_at == "verification"
        # neutral: no time limit on the loop; pro: edits may grow as before
        tool.config.research.report_scale = "neutral"
        tool.scale_budget = rs.ScaleBudget(rs.ScaleSettings.from_config(tool.config), clock=clock)
        neutral = tool._build_finalization_runner(session, locker, "q")
        assert neutral.no_expand is True and neutral.budget.stop_fn is None
        tool.config.research.report_scale = "pro"
        tool.scale_budget = None
        full = tool._build_finalization_runner(session, locker, "q")
        assert full.no_expand is False and full.budget.stop_fn is None

    def test_chart_number_extraction_is_capped_after_the_budget(self, tmp_path):
        import deep_research_tool.main as main_module
        src = Path(main_module.__file__).read_text(encoding="utf-8")
        assert "TIME_EXCEEDED_NUMERIC_EVIDENCE" in src
        clock = FakeClock()
        b = rs.ScaleBudget(settings("saving"), clock=clock)
        assert b.time_exceeded("figures") is False
        clock.advance_minutes(41)
        assert b.time_exceeded("figures") is True and b.time_exceeded_at == "figures"
        assert rs.TIME_EXCEEDED_NUMERIC_EVIDENCE < 80


# ---------------------------------------------------------------------------
# the LLM stage label
# ---------------------------------------------------------------------------

class TestStageLabel:

    def test_calls_are_counted_under_the_current_label(self):
        from deep_research_tool.api.base import TokenUsageStats
        from deep_research_tool.utils.timing import current_llm_stage, llm_stage
        stats = TokenUsageStats()
        assert current_llm_stage() is None
        stats.add_usage(TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2))
        with llm_stage("plan"):
            stats.add_usage(TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2))
            with llm_stage("writing"):
                assert current_llm_stage() == "writing"
                stats.add_usage(TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2))
            assert current_llm_stage() == "plan"
        assert current_llm_stage() is None
        assert stats.stage_calls() == {"other": 1, "plan": 1, "writing": 1}
        assert "calls_by_stage" not in stats.to_dict()         # the saved shape is unchanged
        stats.reset()
        assert stats.stage_calls() == {}

    def test_a_sticky_label_wins_over_an_inner_one(self):
        from deep_research_tool.utils.timing import current_llm_stage, llm_stage
        with llm_stage("gap_fill", sticky=True):
            with llm_stage("extraction"):
                assert current_llm_stage() == "gap_fill"
        assert current_llm_stage() is None


# ---------------------------------------------------------------------------
# recommended settings, CLI, inheritance
# ---------------------------------------------------------------------------

class TestRecommendedScale:

    def test_per_provider(self):
        assert RECOMMENDED["local"]["report_scale"] == "saving"
        assert RECOMMENDED["cloud"]["report_scale"] == "neutral"
        assert recommended_params("local")["report_scale"] == "saving"
        assert recommended_params("openai")["report_scale"] == "neutral"
        assert recommended_params("anthropic")["report_scale"] == "neutral"
        assert PRO_REPORT_SCALE == "pro" and set(REPORT_SCALES) == {"saving", "neutral", "pro"}

    def test_simple_mode_keeps_a_chosen_scale(self):
        base = {"query": "x", "provider": "openai", "use_recommended": True}
        assert apply_recommended(dict(base))["report_scale"] == "neutral"
        assert apply_recommended(dict(base, report_scale="pro"))["report_scale"] == "pro"
        assert apply_recommended(dict(base, report_scale="saving"))["report_scale"] == "saving"
        assert apply_recommended(dict(base, report_scale="bogus"))["report_scale"] == "neutral"
        assert apply_recommended(dict(base, provider="local"))["report_scale"] == "saving"


class TestCli:

    def _invoke(self, monkeypatch, args):
        from click.testing import CliRunner
        import deep_research_tool.cli as cli_module
        captured = {}
        real_create_config = cli_module.create_config

        def spy(**kwargs):
            captured["kwargs"] = kwargs
            captured["config"] = real_create_config(**kwargs)
            return captured["config"]

        monkeypatch.setattr(cli_module, "create_config", spy)
        result = CliRunner().invoke(
            cli_module.cli, ["research", "テスト", "--openai-key", "sk-test", *args], input="n\n")
        return result, captured

    def test_the_default_is_pro_and_not_in_the_summary(self, monkeypatch):
        result, captured = self._invoke(monkeypatch, [])
        assert result.exit_code == 0, result.output
        assert captured["config"].research.report_scale == "pro"
        assert "Report Scale" not in result.output

    def test_the_flags_reach_the_config(self, monkeypatch):
        result, captured = self._invoke(monkeypatch, [
            "--report-scale", "saving", "--scale-body-chars", "20000", "--scale-time-budget", "25"])
        assert result.exit_code == 0, result.output
        rc = captured["config"].research
        assert (rc.report_scale, rc.scale_body_chars, rc.scale_time_budget_minutes) \
            == ("saving", 20000, 25)
        assert "Report Scale" in result.output

    @pytest.mark.parametrize("args", [["--report-scale", "huge"], ["--scale-body-chars", "10"],
                                      ["--scale-time-budget", "0"]])
    def test_bad_values_are_usage_errors(self, monkeypatch, args):
        result, captured = self._invoke(monkeypatch, args)
        assert result.exit_code == 2 and "config" not in captured


class TestInheritance:

    SNAP = {"report_scale": "saving", "scale_body_chars": 20000, "scale_time_budget_minutes": 25}

    def test_a_revision_takes_the_scale_of_the_original(self):
        for mode in ("add", "revise", "full"):
            config = cfg()
            assert inherit_report_scale(config, dict(self.SNAP), mode) is True
            rc = config.research
            assert (rc.report_scale, rc.scale_body_chars, rc.scale_time_budget_minutes) \
                == ("saving", 20000, 25)

    def test_a_pro_original_stays_pro_when_chapters_are_kept(self):
        # the kept chapters of a pro report must never meet a body budget
        for mode in ("add", "revise"):
            config = cfg(report_scale="neutral")
            assert inherit_report_scale(config, {}, mode) is True
            assert config.research.report_scale == "pro"
        config = cfg()
        assert inherit_report_scale(config, {}, "add") is False

    def test_research_from_scratch_keeps_a_scale_chosen_now(self):
        config = cfg(report_scale="neutral")
        assert inherit_report_scale(config, dict(self.SNAP), "full") is False
        assert config.research.report_scale == "neutral"

    def test_an_unknown_value_in_the_snapshot_is_pro(self):
        config = cfg()
        assert inherit_report_scale(config, {"report_scale": "weird", "scale_body_chars": "x"}, "add") \
            is False
        assert config.research.report_scale == "pro" and config.research.scale_body_chars == 30000

    def test_the_knobs_follow_the_inherited_scale(self):
        config = cfg()
        rs.apply_report_scale(config)
        inherit_report_scale(config, dict(self.SNAP), "add")
        rs.apply_report_scale(config)
        assert config.research.verification_profile == "fast"
        assert config.report.hard_max_body_chars == 24000

    def test_auto_research_runs_take_the_scale_of_the_connection(self):
        from deep_research_tool.webui.server import resolve_ui_mode
        conn = {"provider": "openai", "openai_api_key": "sk-test"}
        base = dict(query="テーマ", use_recommended=True, source_mode="web", output_format="docx")
        params, error = resolve_ui_mode(dict(conn, **base))
        assert error is None and params["report_scale"] == "neutral"       # the recommended one
        params, error = resolve_ui_mode(dict(conn, report_scale="saving", **base))
        assert error is None and params["report_scale"] == "saving"


# ===========================================================================
# Review fixes (one regression test per finding)
# ===========================================================================

def _saved_session(tmp_path, run_config=None, body_chars=800):
    """A finished research on disk (session + evidence), with the given
    recorded run_config."""
    from deep_research_tool.tests.test_verify_only import _saved_research
    path = _saved_research(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["run_config"] = dict(run_config or {})
    if body_chars != 800:
        data["section_contents"]["1"]["content"] = fi.long_body(
            "1", "市場シェア", fi.CLAIM_SENTENCE, chars=body_chars)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


class TestVerifyOnlyTakesTheScaleOfTheReport:
    """Finding 1: 検証のみ in the simple mode got the recommended scale, so a
    report that was never scaled was compressed to the scale's hard max."""

    def _verify(self, tmp_path, run_config, body_chars=800, **tool_kw):
        ResearchWarnings.reset()
        session_path = _saved_session(tmp_path, run_config, body_chars)
        edits = []

        def edit(prompt):
            edits.append(prompt)
            return f"## 1. 市場シェア\n\n{fi.CLAIM_SENTENCE} [SOURCE 1]。"

        llm = fi.make_llm().on("edit", edit)
        tool = fi.build_tool(tmp_path / "out", llm, fi.FakeSearch(), **tool_kw)
        rs.apply_report_scale(tool.config)            # what DeepResearchTool.__init__ does
        built = []
        real = tool._build_finalization_runner

        def spy(*a, **k):
            built.append(real(*a, **k))
            return built[-1]

        tool._build_finalization_runner = spy
        result = tool.verify_report(session_path=str(session_path))
        return tool, result, built, edits

    @pytest.mark.parametrize("scale", ["neutral", "saving"])
    def test_an_unscaled_report_is_verified_as_pro(self, tmp_path, scale):
        # the request (the simple mode's recommended settings) says 1,000
        # chars: hard max 1,200 — the 3,000-char report must stay as it is
        tool, result, built, edits = self._verify(
            tmp_path, {}, body_chars=3000, report_scale=scale, scale_body_chars=1000)
        rc = tool.config.research
        assert rc.report_scale == "pro" and tool.config.report.hard_max_body_chars is None
        assert built and all(r.no_expand is False for r in built)
        assert tool.scale_budget is None and "scale" not in result
        assert edits == []                                           # nothing was compressed
        body = tool.finalization_outcome["chapters"]["1"]
        assert count_body_chars(body) >= 2500
        assert rc.verification_profile != "fast" or scale != "saving"   # saving knobs undone

    def test_a_scaled_report_keeps_its_own_scale_and_budgets(self, tmp_path):
        tool, result, built, edits = self._verify(
            tmp_path, {"report_scale": "neutral", "scale_body_chars": 60000})
        rc = tool.config.research
        assert (rc.report_scale, rc.scale_body_chars) == ("neutral", 60000)
        assert tool.config.report.hard_max_body_chars == 72000
        assert built and all(r.no_expand is True for r in built)
        assert tool.scale_budget is None                             # no research: no ledger

    def test_an_external_report_file_is_pro(self, tmp_path):
        report = tmp_path / "report.md"
        report.write_text("# レポート\n\n## 1. 市場シェア\n\n" + fi.long_body(
            "1", "市場シェア", fi.CLAIM_SENTENCE, chars=1500), encoding="utf-8")
        tool = fi.build_tool(tmp_path / "out", fi.make_llm(), fi.FakeSearch(),
                             report_scale="neutral", scale_body_chars=1000)
        rs.apply_report_scale(tool.config)
        tool._seed_evidence_for_report = lambda *a, **k: 0
        tool.verify_report(report_path=str(report), query="A社の市場シェア")
        assert tool.config.research.report_scale == "pro"
        assert tool.config.report.hard_max_body_chars is None

    def test_the_cli_verify_command_has_no_scale(self):
        import deep_research_tool.cli as cli_module
        names = {p.name for p in cli_module.verify.params}
        assert not {n for n in names if "scale" in n}


class TestCorrectionsAreApplied:
    """Finding 2: with zero tolerance a correction a few characters longer
    was rejected and the wrong figure stayed."""

    def _issue(self, kind=None, section="1"):
        from deep_research_tool.report.finalization import (ISSUE_CONTRADICTED,
                                                            VerificationIssue)
        return VerificationIssue(section_id=section, claim_id="C-1", type=kind or ISSUE_CONTRADICTED,
                                 severity="critical", claim="市場規模は100億円である",
                                 reason="根拠は約120.5億円", search_queries=["q"])

    def _controller(self, **kw):
        return FinalizationController(verify_fn=lambda ch: verdict(100),
                                      validate_citations_fn=lambda s, t: True, no_expand=True, **kw)

    def test_a_slightly_longer_correction_of_a_wrong_figure_is_applied(self):
        before = "国内の市場規模は100億円である [SOURCE 1]。" + "市場は拡大している。" * 20
        after = before.replace("100億円", "約120.5億円")
        assert count_body_chars(after) > count_body_chars(before)
        ctrl = self._controller()
        chapters = {"1": before}
        assert ctrl._apply_edit(chapters, "1", after) is False              # not a correction
        assert ctrl._apply_edit(chapters, "1", after, issues=[self._issue()]) is True
        assert "約120.5億円" in chapters["1"]

    def test_the_allowance_is_small_and_only_for_corrections(self):
        from deep_research_tool.report.finalization import ISSUE_INSUFFICIENT_EXPLANATION
        before = "国内の市場規模は100億円である [SOURCE 1]。" * 10
        ctrl = self._controller()
        much = before + "大幅な加筆。" * 100
        assert ctrl._apply_edit({"1": before}, "1", much, issues=[self._issue()]) is False
        # an expansion request is not a correction: no growth at all
        longer = before + "補足。"
        assert ctrl._apply_edit({"1": before}, "1", longer,
                                issues=[self._issue(ISSUE_INSUFFICIENT_EXPLANATION)]) is False
        # an issue of another section gives this one no allowance
        assert ctrl._apply_edit({"1": before}, "1", longer,
                                issues=[self._issue(section="2")]) is False
        n = count_body_chars(before)
        assert FinalizationController.correction_allowance(n, 0) == 0
        assert FinalizationController.correction_allowance(n, 1) == 120
        assert FinalizationController.correction_allowance(n, 5) == 300
        assert FinalizationController.correction_allowance(10000, 1) == 500

    def test_the_report_level_hard_maximum_still_bounds_it(self):
        before = "国内の市場規模は100億円である [SOURCE 1]。" * 10
        after = before.replace("100億円", "約120.5億円", 1)
        total = count_body_chars(before)
        tight = self._controller(hard_max_body_chars=total + 2, fit_ceiling_chars=total + 2)
        assert tight._apply_edit({"1": before}, "1", after, issues=[self._issue()]) is False
        roomy = self._controller(hard_max_body_chars=total + 500, fit_ceiling_chars=total + 500)
        assert roomy._apply_edit({"1": before}, "1", after, issues=[self._issue()]) is True

    def test_the_rewrite_after_verification_research_corrects_the_figure(self):
        before = "国内の市場規模は100億円である [SOURCE 1]。" + "市場は拡大している。" * 20
        fixed = before.replace("100億円", "約120.5億円")
        state = {"n": 0}

        def verify_fn(chapters):
            state["n"] += 1
            wrong = "100億円" in chapters["1"]
            v = verdict(count_body_chars(chapters["1"]), [self._issue()] if wrong else [])
            v.metrics.claim_support_score = 0.4 if wrong else 1.0
            v.metrics.unsupported_critical_claims = 1 if wrong else 0
            return v

        ctrl = FinalizationController(
            verify_fn=verify_fn, validate_citations_fn=lambda s, t: True, no_expand=True,
            research_fn=lambda issues, queries: {"new_sources": 1, "changed_sections": ["1"]},
            rewrite_fn=lambda sid, issues: fixed)
        out = ctrl.run({"1": before})
        assert "約120.5億円" in out["chapters"]["1"] and out["decision"] == "accept"

    def test_the_editor_is_told_the_allowance(self):
        text = (Path(rs.__file__).parent / "report" / "finalization_runner.py").read_text(encoding="utf-8")
        assert "誤りと指摘された記述は必ず訂正する" in text and "correction_allowance" in text
        assert "元の文より長くしないこと" not in text


class TestResumedRunsKeepTheirLedger:
    """Finding 3: a resumed / revised run listed every kept chapter as thin
    and a saving resume got a fresh 40 minutes."""

    def test_reused_sections_are_marked_and_never_thin(self):
        b = rs.ScaleBudget(settings(body_chars=30000), clock=FakeClock())
        b.plan_sections([("1", "前回の章"), ("2", "新しい章")])
        b.mark_reused("1", 4200)
        rec = b.section("1")
        assert rec.reused is True and rec.thin is False and rec.stop_reason == "reused"
        assert b.section_note("1") is None
        d = b.to_dict()
        assert d["sections"][0]["reused"] is True and d["sections"][0]["thin"] is False
        assert d["sections"][0]["actual_chars"] == 4200
        assert d["sections"][1]["reused"] is False
        assert d["stop_reasons"] == {"reused": 1}
        assert rs.STOP_LABELS_JA["reused"]

    def _resume(self, tmp_path, drop_second=True):
        r, session, llm, search, budget = run_scaled(tmp_path)
        saved = r._checkpoint("research")
        path = Path(saved["session"])
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["run_config"]["scale_elapsed_minutes"] == 0     # persisted with the session
        if drop_second:
            data["state"] = "researching"
            data["completed_sections"] = ["1"]
            data["section_contents"].pop("2")
            path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        ResearchWarnings.reset()
        budget2 = rs.ScaleBudget(settings(body_chars=1000), clock=FakeClock())
        r2 = Researcher(llm_client=ScaleLLM(), search_client=FakeSearchClient(), output_dir=tmp_path,
                        scale=budget2, source_mode=ResearchSourceMode.WEB,
                        crawl_mode=CrawlMode.STANDARD, use_enhanced_synthesis=False,
                        filter_mode="none", max_queries_per_iteration=2, max_pages_per_query=2,
                        section_workers=1)
        r2.resume_research(path)
        return budget2

    def test_a_resumed_run_lists_the_kept_chapter_as_reused(self, tmp_path):
        budget = self._resume(tmp_path)
        first, second = budget.sections()
        assert first.reused is True and first.thin is False and first.stop_reason == "reused"
        assert first.actual_chars and first.actual_chars > 0 and first.evidence_found == 0
        assert second.reused is False and second.stop_reason == "quota"
        notes = [w for w in ResearchWarnings.get_instance().get_all() if w.get("source") == "ReportScale"]
        assert notes == []                                           # no 根拠が少ない for the kept chapter

    def test_a_finished_session_resumed_lists_every_chapter_as_reused(self, tmp_path):
        budget = self._resume(tmp_path, drop_second=False)
        assert [r.reused for r in budget.sections()] == [True, True]
        assert all(not r.thin and r.actual_chars for r in budget.sections())

    def test_the_clock_continues_on_resume(self, tmp_path):
        clock = FakeClock()
        b = rs.ScaleBudget(settings("saving", time_budget_minutes=40), clock=clock,
                           elapsed_minutes=35)
        assert b.elapsed_minutes() == 35 and b.time_exceeded("x") is False
        clock.advance_minutes(6)
        assert b.elapsed_minutes() == 41 and b.time_exceeded("x") is True

    def _resume_tool(self, tmp_path, run_config, **tool_kw):
        ResearchWarnings.reset()
        session_path = _saved_session(tmp_path, run_config)
        tool = fi.build_tool(tmp_path, fi.make_llm(), fi.FakeSearch(), **tool_kw)
        rs.apply_report_scale(tool.config)
        clock = FakeClock()
        tool.scale_clock = clock
        seen = {}
        from deep_research_tool.research.researcher import ResearchSession

        class Resumed(fi.FakeResearcher):
            resume_plan = None

            def resume_research(self, path, **kw):
                return self.session

        def factory(**kw):
            seen.update(kw)
            return Resumed(ResearchSession.load(session_path),
                           fi.make_locker(tmp_path, fi.SUPPORTED_EVIDENCE))

        with fi.patch("deep_research_tool.main.Researcher", new=factory):
            tool.run(query="市場調査", resume_from=str(session_path))
        return tool, seen

    def test_a_resumed_tool_run_takes_the_recorded_scale_and_time(self, tmp_path):
        tool, seen = self._resume_tool(tmp_path, {
            "report_scale": "saving", "scale_body_chars": 20000,
            "scale_time_budget_minutes": 40, "scale_elapsed_minutes": 35.5})
        budget = tool.scale_budget
        assert seen["scale"] is budget and budget.settings.scale == "saving"
        assert budget.settings.body_chars == 20000
        assert budget.elapsed_minutes() == pytest.approx(35.5)       # not a fresh 40 minutes

    def test_a_resumed_pro_run_stays_pro_whatever_the_request_says(self, tmp_path):
        tool, seen = self._resume_tool(tmp_path, {}, report_scale="neutral")
        assert tool.scale_budget is None and seen["scale"] is None
        assert tool.config.research.report_scale == "pro"

    def test_a_revision_starts_its_own_clock(self, tmp_path):
        from deep_research_tool import revision
        src = Path(revision.__file__).read_text(encoding="utf-8")
        assert 'session.run_config.pop("scale_elapsed_minutes", None)' in src


class TestOptionalStagesAfterTheBudget:
    """Finding 4: only section starts, extra verification rounds and the
    chart-number cap reacted to the time budget."""

    def _tool(self, tmp_path, minutes, scale="saving"):
        ResearchWarnings.reset()
        tool = fi.build_tool(tmp_path, fi.make_llm(), fi.FakeSearch(), report_scale=scale)
        clock = FakeClock()
        settings_ = rs.apply_report_scale(tool.config)
        tool.scale_budget = rs.ScaleBudget(settings_, clock=clock) if settings_.active else None
        clock.advance_minutes(minutes)
        return tool

    def test_the_gate_skips_and_says_so_once(self, tmp_path):
        tool = self._tool(tmp_path, 41)
        for stage in ("deep_think", "fermi", "table_extraction", "web_image_collection"):
            assert tool._scale_time_skip(stage) is True
            assert tool._scale_time_skip(stage) is True
        assert tool.scale_budget.skipped_stages == [
            "deep_think", "fermi", "table_extraction", "web_image_collection"]
        notes = [w["message"] for w in ResearchWarnings.get_instance().get_all()
                 if w.get("source") == "ReportScale"]
        assert len(notes) == 4 and all("時間の目安（約40分）を超えたため" in n for n in notes)
        assert any("DeepThink" in n for n in notes) and any("フェルミ推定" in n for n in notes)

    def test_nothing_is_skipped_in_time_or_without_a_time_budget(self, tmp_path):
        assert self._tool(tmp_path, 39)._scale_time_skip("deep_think") is False
        assert self._tool(tmp_path / "n", 999, "neutral")._scale_time_skip("fermi") is False
        full = self._tool(tmp_path / "f", 999, "pro")
        assert full.scale_budget is None and full._scale_time_skip("fermi") is False

    def _run(self, tmp_path, minutes_spent):
        clock = FakeClock()
        calls = []
        ResearchWarnings.reset()
        llm = (CountingLLM().on("extract", fi.default_extract).on("judge", fi.support_if_evidence)
               .on("coverage", fi.all_answered_coverage))
        tool = fi.build_tool(tmp_path, llm, fi.FakeSearch(), report_scale="saving",
                             deep_think=True, fermi_estimation=True, auto_figures=True,
                             numerical_extraction=False)
        tool.scale_clock = clock
        tool.deep_think_processor = object()
        tool._apply_deep_think = lambda session, **k: (calls.append("deep_think") or (session, {}))
        tool._run_fermi_estimation = lambda **k: (calls.append("fermi") or (None, ""))
        import deep_research_tool.main as main_module

        class Generator:
            def __init__(self, **kw):
                pass

            def generate_figures_and_tables(self, **kw):
                calls.append(("figures", kw["include_images"], kw["include_tables"]))
                raise RuntimeError("stop here")           # the stage reports and goes on

        plan = fi.make_plan([("1", "市場シェア", "A社のシェアを明らかにする")])
        session = fi.make_session(plan, {"1": {
            "title": "市場シェア", "content": fi.long_body("1", "市場シェア", fi.CLAIM_SENTENCE),
            "evidence": fi.SUPPORTED_EVIDENCE}})
        locker = fi.make_locker(tmp_path, fi.SUPPORTED_EVIDENCE)
        with fi.patch("deep_research_tool.main.Researcher",
                      new=lambda **kw: LedgerResearcher(session, locker, kw.get("scale"),
                                                        clock, minutes_spent)), \
                fi.patch.object(main_module, "FigureTableGenerator", Generator):
            result = tool.run(query="市場調査")
        return calls, result

    def test_a_run_past_its_budget_drops_the_optional_stages(self, tmp_path):
        calls, result = self._run(tmp_path, 45)
        assert "deep_think" not in calls and "fermi" not in calls
        assert ("figures", False, False) in calls        # no table extraction, no Web images
        skipped = result["scale"]["skipped_stages"]
        for stage in ("deep_think", "fermi", "table_extraction", "web_image_collection"):
            assert stage in skipped, stage
        assert result["scale"]["time_exceeded"] is True

    def test_a_run_in_time_keeps_them(self, tmp_path):
        calls, result = self._run(tmp_path, 5)
        assert "deep_think" in calls and "fermi" in calls
        assert ("figures", True, True) in calls
        assert not {"deep_think", "fermi", "table_extraction", "web_image_collection"} \
            & set(result["scale"]["skipped_stages"])

    def test_waiting_for_the_plan_review_does_not_count(self):
        clock = FakeClock()
        b = rs.ScaleBudget(settings("saving", time_budget_minutes=40), clock=clock)
        clock.advance_minutes(10)
        with b.paused():
            clock.advance_minutes(120)                    # a person reads the plan
            assert b.elapsed_minutes() == 10
            with b.paused():                              # nested waits count once
                clock.advance_minutes(5)
        assert b.elapsed_minutes() == 10 and b.time_exceeded("x") is False
        clock.advance_minutes(31)
        assert b.elapsed_minutes() == 41 and b.time_exceeded("x") is True

    def test_the_research_loop_pauses_the_clock_for_the_review(self, tmp_path):
        clock = FakeClock()
        budget = rs.ScaleBudget(settings("saving", body_chars=1000, time_budget_minutes=40),
                                clock=clock)
        ResearchWarnings.reset()

        def review(plan, revise):
            clock.advance_minutes(90)                     # the wait for a person
            return None

        r = Researcher(llm_client=ScaleLLM(), search_client=FakeSearchClient(), output_dir=tmp_path,
                       scale=budget, source_mode=ResearchSourceMode.WEB,
                       crawl_mode=CrawlMode.STANDARD, use_enhanced_synthesis=False,
                       filter_mode="none", max_queries_per_iteration=2, max_pages_per_query=2,
                       section_workers=1, plan_review_callback=review)
        r.conduct_research(query="炭素繊維の市場調査", requirements="目次は2章構成でよい")
        assert clock.t == 90 * 60 and budget.elapsed_minutes() == 0
        assert all(not rec.minimal_pass for rec in budget.sections())
        assert budget.time_exceeded_at is None


class TestSmallFixes:

    def test_equal_scales_still_take_the_budgets_of_the_original(self):
        """Finding 7: a neutral 60,000 report was revised against 30,000."""
        snap = {"report_scale": "neutral", "scale_body_chars": 60000, "scale_time_budget_minutes": 90}
        for mode in ("add", "revise"):
            config = cfg(report_scale="neutral")
            assert inherit_report_scale(config, dict(snap), mode) is True
            assert config.research.scale_body_chars == 60000
            assert config.research.scale_time_budget_minutes == 90
            rs.apply_report_scale(config)
            assert config.report.hard_max_body_chars == 72000
            assert inherit_report_scale(config, dict(snap), mode) is False      # nothing left to change
        # research from scratch with a scale chosen now keeps that run's budgets
        config = cfg(report_scale="neutral")
        assert inherit_report_scale(config, dict(snap), "full") is False
        assert config.research.scale_body_chars == 30000

    def test_the_restore_keeps_what_the_user_changed_afterwards(self):
        """Finding 11: saving -> max_iterations=5 by hand -> pro gave 3."""
        config = cfg(report_scale="saving")
        original = knobs(cfg())
        rs.apply_report_scale(config)
        assert config.research.max_iterations == 1
        config.research.max_iterations = 5                 # the user's own edit
        config.research.report_scale = "pro"
        rs.apply_report_scale(config)
        assert config.research.max_iterations == 5
        untouched = {k: v for k, v in knobs(config).items() if k != ("research", "max_iterations")}
        assert untouched == {k: v for k, v in original.items() if k != ("research", "max_iterations")}

    def test_no_evidence_means_no_padding(self, tmp_path):
        """Finding 12: zero evidence gave a 300-character target."""
        s = settings()
        assert s.writing_target(5000, 0) == 0
        assert s.writing_target(5000, 1) == rs.MIN_SECTION_TARGET_CHARS
        b = rs.ScaleBudget(s, clock=FakeClock())
        b.plan_sections([("1", "空の章")])
        assert b.set_target("1", []) == 0
        note = b.section_note("1")
        assert "根拠となる情報が見つからなかった" in note and "水増し" not in note
        assert rs.no_evidence_text("ja") == "この章については、根拠となる情報が見つかりませんでした。"
        assert "No supporting evidence" in rs.no_evidence_text("en")

    def test_a_section_without_evidence_is_one_line_and_no_writer_call(self, tmp_path):
        class NoResults(FakeSearchClient):
            def search(self, query, max_results=10):
                self.search_calls += 1
                return []

        ResearchWarnings.reset()
        llm = ScaleLLM()
        budget = rs.ScaleBudget(settings(body_chars=1000), clock=FakeClock())
        r = Researcher(llm_client=llm, search_client=NoResults(), output_dir=tmp_path, scale=budget,
                       source_mode=ResearchSourceMode.WEB, crawl_mode=CrawlMode.STANDARD,
                       use_enhanced_synthesis=False, filter_mode="none", max_gap_fill_rounds=0,
                       max_queries_per_iteration=2, max_pages_per_query=2, section_workers=1)
        session = r.conduct_research(query="炭素繊維の市場調査", requirements="目次は2章構成でよい")
        for rec in budget.sections():
            assert rec.distinct_evidence == 0 and rec.target_chars == 0
            content = session.section_contents[rec.section_id]["content"]
            assert content == rs.no_evidence_text("ja")
            assert rec.actual_chars == count_body_chars(content) < 40
        assert not [p for p in llm.calls if "===SECTION_META===" in p]      # the writer was not asked
        notes = [w["message"] for w in ResearchWarnings.get_instance().get_all()
                 if w.get("source") == "ReportScale"]
        assert len(notes) == 2 and all("その旨だけを記しています" in n for n in notes)

    def test_sources_without_any_evidence_are_not_written_up_either(self, tmp_path):
        budget = rs.ScaleBudget(settings(body_chars=1000), clock=FakeClock())
        r = Researcher(llm_client=FakeLLM(), search_client=FakeSearchClient(), output_dir=tmp_path,
                       scale=budget, use_enhanced_synthesis=False, filter_mode="none",
                       max_gap_fill_rounds=0)
        budget.plan_sections([("1", "章")])
        r._score_importance = lambda *a, **k: None
        r._set_phase = lambda *a, **k: None
        r._synthesize_parts = lambda *a, **k: pytest.fail("the writer must not be called")
        section = TableOfContentsItem(section="1", title="章", description="d")
        empty = [SimpleNamespace(importance_score=0.0, relevance_score=0.0, source_url="u",
                                 processed_content="  ", key_points=[], source_title="t")]
        out = r._scale_write_section(section, empty)
        assert out["content"] == rs.no_evidence_text("ja") and out["no_evidence"] is True
        assert budget.section("1").target_chars == 0

    def test_the_sticky_gap_fill_label_is_popped_on_an_exception(self, tmp_path):
        from deep_research_tool.utils.timing import current_llm_stage
        r = Researcher(llm_client=FakeLLM(), search_client=FakeSearchClient(), output_dir=tmp_path,
                       use_enhanced_synthesis=False, filter_mode="none", max_gap_fill_rounds=1)
        r.session = SimpleNamespace(section_contents={}, query="q")
        r._score_importance = lambda *a, **k: None
        r._synthesize_parts = lambda *a, **k: {"content": "本文" * 40}
        r._set_phase = lambda *a, **k: None

        def boom(*a, **k):
            assert current_llm_stage() == "gap_fill"
            raise RuntimeError("search failed")

        r._needs_gap_fill = boom
        section = TableOfContentsItem(section="1", title="章", description="d")
        parts = [SimpleNamespace(importance_score=0.9, relevance_score=0.9, source_url="u",
                                 processed_content="p", key_points=["k"], images=[],
                                 source_title="t", raw_content="r")]
        with pytest.raises(RuntimeError):
            r._generate_and_save_section_content(section, parts)
        assert current_llm_stage() is None                 # not left on for the calls that follow


# ---------------------------------------------------------------------------
# the names the scales had before (full / timesaver) are still accepted,
# and nothing written carries them
# ---------------------------------------------------------------------------

class TestOldNamesAreAliases:

    @pytest.mark.parametrize("old, new", [("full", "pro"), ("timesaver", "saving"),
                                          (" TimeSaver ", "saving"), ("FULL", "pro")])
    def test_the_normaliser_maps_them(self, old, new):
        assert rs.normalize_scale(old) == new
        assert rs.scale_or_default(old) == new
        assert rs.ScaleSettings(scale=old).scale == new

    def test_the_names_and_labels(self):
        assert rs.REPORT_SCALES == ("pro", "neutral", "saving") and rs.DEFAULT_REPORT_SCALE == "pro"
        assert rs.SCALE_LABELS_JA == {"pro": "pro", "neutral": "neutral", "saving": "saving"}
        assert rs.normalize_scale(None) == rs.normalize_scale("") == "pro"
        assert rs.scale_or_default("huge") == "pro" and rs.scale_or_default("huge", "") == ""
        with pytest.raises(ValueError):
            rs.normalize_scale("huge")

    def test_create_config_stores_the_new_names(self):
        assert cfg(report_scale="timesaver").research.report_scale == "saving"
        assert cfg(report_scale="full").research.report_scale == "pro"
        with pytest.raises(ValueError, match="'saving', 'neutral' or 'pro'"):
            cfg(report_scale="huge")

    def test_a_config_object_with_an_old_name_is_valid_and_runs_as_the_new_one(self):
        config = cfg()
        config.research.report_scale = "timesaver"
        assert not [e for e in config.validate() if "report_scale" in e]
        applied = rs.apply_report_scale(config)
        assert applied.scale == "saving" and applied.timed
        assert config.research.report_scale == "saving"
        config.research.report_scale = "full"
        assert rs.apply_report_scale(config).scale == "pro"
        assert config.research.report_scale == "pro"
        config.research.report_scale = "huge"
        assert [e for e in config.validate() if "report_scale" in e]

    def test_the_run_snapshot_and_the_ledger_carry_the_new_names(self, tmp_path):
        tool = fi.build_tool(tmp_path, fi.make_llm(), fi.FakeSearch())
        tool.config.research.report_scale = "timesaver"
        snap = tool._run_config_snapshot()
        assert snap["report_scale"] == "saving"
        assert "timesaver" not in json.dumps(snap)
        ledger = rs.ScaleBudget(rs.ScaleSettings(scale="timesaver"), clock=FakeClock()).to_dict()
        assert ledger["scale"] == "saving" and "timesaver" not in json.dumps(ledger)

    @pytest.mark.parametrize("old, new", [("timesaver", "saving"), ("full", "pro")])
    def test_a_recorded_run_config_with_an_old_name_is_inherited_as_the_new_one(self, old, new):
        config = cfg(report_scale="neutral")
        inherit_report_scale(config, {"report_scale": old, "scale_body_chars": 12000,
                                      "scale_time_budget_minutes": 20}, "add")
        assert config.research.report_scale == new
        if new == "saving":
            assert (config.research.scale_body_chars,
                    config.research.scale_time_budget_minutes) == (12000, 20)
        # the revision mode "full" with an old-named setting: the setting wins
        config = cfg()
        config.research.report_scale = "timesaver"
        assert inherit_report_scale(config, {"report_scale": "neutral"}, "full") is False

    def test_the_recommended_settings_take_an_old_name_as_the_choice(self):
        base = {"provider": "openai", "use_recommended": True}
        out = apply_recommended(dict(base, report_scale="timesaver"))
        assert out["report_scale"] == "saving" and out["report_scale_chosen"] is True
        assert apply_recommended(dict(base, report_scale="full"))["report_scale"] == "pro"
        assert set(REPORT_SCALES) == {"saving", "neutral", "pro"}
        assert {v["label"] for v in REPORT_SCALES.values()} == set(REPORT_SCALES)

    @pytest.mark.parametrize("old, new", [("timesaver", "saving"), ("full", "pro")])
    def test_the_cli_accepts_the_old_names(self, monkeypatch, old, new):
        result, captured = TestCli()._invoke(monkeypatch, ["--report-scale", old])
        assert result.exit_code == 0, result.output
        assert captured["kwargs"]["report_scale"] == new
        assert captured["config"].research.report_scale == new
        assert "timesaver" not in result.output
        if new == "saving":
            assert "saving (body about" in result.output

    def test_the_cli_help_names_the_new_scales_only(self):
        from click.testing import CliRunner
        import deep_research_tool.cli as cli_module
        out = CliRunner().invoke(cli_module.cli, ["research", "--help"]).output
        assert "[saving|neutral|pro]" in out
        assert "timesaver" not in out
