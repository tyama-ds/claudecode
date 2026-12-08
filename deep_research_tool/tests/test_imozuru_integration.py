"""
芋づる式 (imozuru) wiring: config / CLI / Researcher hook / tool result.

Fakes only — no network, no real LLM. The tracer itself is a stub injected
through the seam ``deep_research_tool.main.build_imozuru_tracer`` (the real
class is exercised at the end when its module is present).
"""

import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import deep_research_tool.main as main_module
from deep_research_tool.config import (
    CrawlMode, ResearchSourceMode, create_config)
from deep_research_tool.evidence.locker import EvidenceType
from deep_research_tool.research.researcher import Researcher, ResearchState
from deep_research_tool.tests.test_e2e_pipeline import FakeLLM, LOCAL_DOCS
from deep_research_tool.tests.test_finalization_integration import build_tool
from deep_research_tool.utils.cancellation import RunCancelled
from deep_research_tool.utils.helpers import ResearchWarnings

QUERY = "炭素繊維の市場調査"
REQUIREMENTS = "目次は2章構成でよい"
NO_WEB_WARNING = "Webを使わない資料モードでは芋づる式は実行しません"
ENGINE_WARNING = "外部の調査エンジンでは芋づる式は実行しません"

IMOZURU_DOCS = [
    {"title": "炭素繊維 市場規模の原典", "url": "https://imo.example.org/market",
     "text": "炭素繊維の国内市場規模の推移を示す原文である。市場規模は拡大している。" * 20,
     "file": "sources/001-imo-example-org.md"},
    {"title": "炭素繊維 メーカーの原典", "url": "https://imo.example.org/makers",
     "text": "炭素繊維の主要メーカーの動向と戦略を述べた原文である。増産投資が続く。" * 20,
     "file": "sources/002-imo-example-org.md"},
]


# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------

class RecordingLLM(FakeLLM):
    """The rule-based fake LLM, writing every prompt to a shared log."""

    def __init__(self, log):
        super().__init__()
        self.log = log

    def generate(self, prompt, system_prompt=None, **kwargs):
        self.log.append(("llm", prompt, system_prompt or ""))
        return Mock(content=self._answer(prompt))


class RecordingSearch:
    """Deterministic canned search (no hash()), writing to a shared log."""

    def __init__(self, log):
        self.log = log

    def search(self, query, max_results=10):
        self.log.append(("search", query, max_results))
        slug = "-".join(f"{ord(c):x}" for c in query[:6])
        return [SimpleNamespace(url=f"https://example.com/{slug}/{i}",
                                title=f"検索結果 {i}: {query[:20]}",
                                snippet="炭素繊維に関する情報")
                for i in range(min(2, max_results))]

    def get_page_content(self, url):
        self.log.append(("fetch", url))
        return SimpleNamespace(
            url=url, title="炭素繊維市場レポート",
            text_content="炭素繊維の国内市場は拡大を続けている。" * 30,
            html_content="<html><body></body></html>",
            images=[], links=[], metadata={})

    def count(self, kind):
        return sum(1 for e in self.log if e[0] == kind)


class StubTracer:
    """Anything with run / documents / summary is a tracer for the wiring."""

    def __init__(self, log, out_dir=None, docs=None, on_run=None, skipped=None):
        self.log = log
        self.out_dir = Path(out_dir) if out_dir else None
        self.docs = IMOZURU_DOCS if docs is None else docs
        self.on_run = on_run
        self.skipped = skipped
        self.run_args = None

    def run(self, query, requirements, plan):
        self.log.append(("imozuru_run", query))
        self.run_args = (query, requirements, plan)
        if self.on_run:
            self.on_run()
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            (self.out_dir / "state.json").write_text(
                json.dumps({"done": True}), encoding="utf-8")
        return SimpleNamespace(stop_reason="all_points_located")

    def documents(self):
        return list(self.docs)

    def summary(self):
        out = {"stop_reason": "all_points_located", "rounds": 2, "searches": 9,
               "fetches": len(self.docs), "llm_calls": 4, "sources": len(self.docs),
               "points_located": 3, "points_total": 4,
               "folder": str(self.out_dir) if self.out_dir else ""}
        if self.skipped:
            out["skipped"] = self.skipped
        return out


def make_tool(tmp_path, log, **config_kwargs):
    """A whole DeepResearchTool run on fakes, sequential (one worker) so
    the call order is deterministic."""
    kwargs = dict(enable_verification=False, auto_figures=False,
                  use_enhanced_synthesis=False, max_gap_fill_rounds=0,
                  max_queries_per_iteration=2, max_pages_per_query=2,
                  content_filter_mode="none", parallel_max_workers=1,
                  cache_reuse=False)
    kwargs.update(config_kwargs)
    return build_tool(tmp_path, RecordingLLM(log), RecordingSearch(log), **kwargs)


def install_stub(monkeypatch, log, **stub_kwargs):
    """Replace the tracer factory; returns the list of built stubs and the
    keyword arguments each build received."""
    built, calls = [], []

    def factory(llm, search, out_dir, **kwargs):
        calls.append({"llm": llm, "search": search, "out_dir": Path(out_dir), **kwargs})
        stub = StubTracer(log, out_dir=out_dir, **stub_kwargs)
        built.append(stub)
        return stub

    monkeypatch.setattr(main_module, "build_imozuru_tracer", factory)
    return built, calls


def run(tool, **kwargs):
    return tool.run(query=QUERY, requirements=REQUIREMENTS, **kwargs)


def warnings_of(result, source="Imozuru"):
    return [w for w in result["warnings"] if w.get("source") == source]


def source_url(source):
    """A section source as its URL (plain string or {"url": ...})."""
    return source.get("url") if isinstance(source, dict) else str(source)


def imozuru_paths(tmp_path):
    return [p for p in Path(tmp_path).rglob("*") if p.name.startswith("imozuru")]


@pytest.fixture(autouse=True)
def _fresh_warnings():
    ResearchWarnings.reset_if_idle()
    yield
    ResearchWarnings.reset_if_idle()


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

class TestConfig:

    def test_defaults_are_off(self):
        rc = create_config(provider="openai", openai_api_key="sk-test").research
        assert rc.imozuru is False
        assert (rc.imozuru_max_rounds, rc.imozuru_max_sources,
                rc.imozuru_chunks_per_section, rc.imozuru_max_seconds) == (3, 12, 2, 600)

    def test_values_reach_the_config(self):
        rc = create_config(
            provider="openai", openai_api_key="sk-test", imozuru=True,
            imozuru_max_rounds=4, imozuru_max_sources=30,
            imozuru_chunks_per_section=6, imozuru_max_seconds=3600).research
        assert rc.imozuru is True
        assert (rc.imozuru_max_rounds, rc.imozuru_max_sources,
                rc.imozuru_chunks_per_section, rc.imozuru_max_seconds) == (4, 30, 6, 3600)

    def test_none_means_default_and_numeric_strings_are_accepted(self):
        rc = create_config(
            provider="openai", openai_api_key="sk-test", imozuru=None,
            imozuru_max_rounds=None, imozuru_max_sources="5").research
        assert rc.imozuru is False
        assert rc.imozuru_max_rounds == 3 and rc.imozuru_max_sources == 5

    @pytest.mark.parametrize("name,value", [
        ("imozuru_max_rounds", 0), ("imozuru_max_rounds", 5),
        ("imozuru_max_sources", 0), ("imozuru_max_sources", 31),
        ("imozuru_chunks_per_section", 0), ("imozuru_chunks_per_section", 7),
        ("imozuru_max_seconds", 29), ("imozuru_max_seconds", 3601),
        ("imozuru_max_rounds", "many"), ("imozuru_max_rounds", 2.5),
        ("imozuru_max_sources", True),
    ])
    def test_out_of_range_values_are_rejected(self, name, value):
        with pytest.raises(ValueError, match=name):
            create_config(provider="openai", openai_api_key="sk-test", **{name: value})

    def test_a_non_boolean_switch_is_rejected(self):
        with pytest.raises(ValueError, match="imozuru"):
            create_config(provider="openai", openai_api_key="sk-test", imozuru="yes")

    def test_bounds_are_checked_even_when_off(self):
        with pytest.raises(ValueError):
            create_config(provider="openai", openai_api_key="sk-test",
                          imozuru=False, imozuru_max_rounds=9)

    def test_run_research_forwards_the_option(self, monkeypatch):
        seen = {}

        class StopHere(Exception):
            pass

        def fake_create_config(**kwargs):
            seen.update(kwargs)
            raise StopHere()

        import deep_research_tool.config as config_module
        monkeypatch.setattr(config_module, "create_config", fake_create_config)
        with pytest.raises(StopHere):
            main_module.run_research(
                "q", api_key="sk-test", imozuru=True, imozuru_max_rounds=2,
                imozuru_max_sources=7, imozuru_chunks_per_section=3,
                imozuru_max_seconds=120)
        assert seen["imozuru"] is True
        assert (seen["imozuru_max_rounds"], seen["imozuru_max_sources"],
                seen["imozuru_chunks_per_section"], seen["imozuru_max_seconds"]) == (2, 7, 3, 120)
        seen.clear()
        with pytest.raises(StopHere):
            main_module.run_research("q", api_key="sk-test")
        assert seen["imozuru"] is False


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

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
        # answer "n" at the confirmation: nothing is researched
        result = CliRunner().invoke(
            cli_module.cli, ["research", "テスト", "--openai-key", "sk-test", *args],
            input="n\n")
        return result, captured

    def test_flag_off_by_default_and_not_in_the_summary(self, monkeypatch):
        result, captured = self._invoke(monkeypatch, [])
        assert result.exit_code == 0, result.output
        assert captured["config"].research.imozuru is False
        assert "Imozuru" not in result.output

    def test_flag_and_numbers_reach_the_config(self, monkeypatch):
        result, captured = self._invoke(monkeypatch, [
            "--imozuru", "--imozuru-max-rounds", "2", "--imozuru-max-sources", "8",
            "--imozuru-chunks-per-section", "3", "--imozuru-max-seconds", "120"])
        assert result.exit_code == 0, result.output
        rc = captured["config"].research
        assert rc.imozuru is True
        assert (rc.imozuru_max_rounds, rc.imozuru_max_sources,
                rc.imozuru_chunks_per_section, rc.imozuru_max_seconds) == (2, 8, 3, 120)
        assert "Imozuru" in result.output and "max 2 rounds" in result.output

    def test_no_imozuru_switches_it_off(self, monkeypatch):
        result, captured = self._invoke(monkeypatch, ["--imozuru", "--no-imozuru"])
        assert result.exit_code == 0, result.output
        assert captured["config"].research.imozuru is False

    def test_out_of_range_number_is_a_usage_error(self, monkeypatch):
        result, captured = self._invoke(monkeypatch, ["--imozuru-max-rounds", "9"])
        assert result.exit_code == 2
        assert "config" not in captured


# ---------------------------------------------------------------------------
# option OFF: nothing changes
# ---------------------------------------------------------------------------

class TestOffChangesNothing:

    def _run(self, tmp_path, monkeypatch, **config_kwargs):
        log = []

        def forbidden(*a, **k):
            raise AssertionError("the tracer factory must not be called when off")

        monkeypatch.setattr(main_module, "build_imozuru_tracer", forbidden)
        tool = make_tool(tmp_path, log, **config_kwargs)
        result = run(tool)
        return tool, result, log

    def test_absent_and_explicit_false_make_identical_calls(self, tmp_path, monkeypatch):
        monkeypatch.delitem(sys.modules, "deep_research_tool.research.imozuru", raising=False)
        tool_a, res_a, log_a = self._run(tmp_path / "absent", monkeypatch)
        tool_b, res_b, log_b = self._run(
            tmp_path / "false", monkeypatch, imozuru=False, imozuru_max_rounds=4,
            imozuru_max_sources=30, imozuru_chunks_per_section=6, imozuru_max_seconds=3600)
        assert log_a and log_a == log_b            # same calls, same order, same prompts
        assert not any(e[0] == "imozuru_run" for e in log_a)
        # the tracer module is never imported
        assert "deep_research_tool.research.imozuru" not in sys.modules
        for tmp, tool, res in ((tmp_path / "absent", tool_a, res_a),
                               (tmp_path / "false", tool_b, res_b)):
            assert res["run_status"] == "completed"
            assert imozuru_paths(tmp) == []                    # no folder, no file
            assert "imozuru" not in res                        # no result key
            assert tool.researcher.imozuru is None
            assert tool.researcher.imozuru_factory is None
            session = json.loads(Path(res["saved_artifacts"]["session"]).read_text("utf-8"))
            assert not [k for k in session["run_config"] if k.startswith("imozuru")]
            assert "imozuru" not in json.dumps(session, ensure_ascii=False)
            for state_file in tmp.glob("run_state_*.json"):
                assert "imozuru" not in state_file.read_text("utf-8")
            assert not [e for e in tool.researcher.evidence_locker.get_all_evidence()
                        if e.access_method == "imozuru"]
            assert warnings_of(res) == []
        # the same report (the session id is the only run-specific text)
        body_a = Path(res_a["report_path"]).read_text("utf-8").replace(res_a["session_id"], "ID")
        body_b = Path(res_b["report_path"]).read_text("utf-8").replace(res_b["session_id"], "ID")
        strip = lambda text: "\n".join(                         # noqa: E731
            line for line in text.splitlines()
            if not any(mark in line for mark in ("生成日", "Generated", "日時", "Date")))
        assert strip(body_a) == strip(body_b)

    def test_off_local_store_retrieval_is_unchanged(self, tmp_path):
        """top_k of a local-document run does not depend on the new knob."""
        r = Researcher(llm_client=FakeLLM(), search_client=RecordingSearch([]),
                       output_dir=tmp_path, source_mode=ResearchSourceMode.LOCAL,
                       crawl_mode=CrawlMode.STANDARD, use_enhanced_synthesis=False,
                       filter_mode="none", max_gap_fill_rounds=0,
                       max_queries_per_iteration=2, max_pages_per_query=2)
        r.imozuru_chunks_per_section = 1
        seen = []
        real_search = r.local_store.search
        r.local_store.search = lambda **kw: (seen.append(kw["top_k"]), real_search(**kw))[1]
        r.conduct_research(query=QUERY, requirements=REQUIREMENTS,
                           additional_documents=LOCAL_DOCS)
        assert seen and set(seen) == {4}
        assert not r._imozuru_only_store()


# ---------------------------------------------------------------------------
# option ON
# ---------------------------------------------------------------------------

class TestOn:

    def test_tracer_runs_once_between_plan_and_sections(self, tmp_path, monkeypatch):
        log = []
        built, calls = install_stub(monkeypatch, log)
        tool = make_tool(tmp_path, log, imozuru=True, imozuru_max_rounds=2,
                         imozuru_max_sources=5, imozuru_chunks_per_section=1,
                         imozuru_max_seconds=90)
        messages = []
        result = run(tool, progress_callback=lambda m, p: messages.append(m))

        assert result["run_status"] == "completed"
        # built once, with the configured bounds and the session's folder
        assert len(built) == 1 and len(calls) == 1
        call = calls[0]
        assert call["out_dir"] == Path(tmp_path) / f"imozuru_{result['session_id']}"
        assert (call["max_rounds"], call["max_sources"], call["max_seconds"],
                call["chunks_per_section"]) == (2, 5, 90, 1)
        assert call["llm"] is tool.researcher.planning_llm
        assert call["search"] is tool.researcher.search
        assert callable(call["cancel_check"]) and callable(call["progress"])
        # run once, with the query / requirements / reviewed plan
        stub = built[0]
        assert [e[0] for e in log].count("imozuru_run") == 1
        assert stub.run_args[0] == QUERY and stub.run_args[1] == REQUIREMENTS
        assert stub.run_args[2] is tool.researcher.session.research_plan
        # after the plan, before any section work (search / fetch / extraction)
        kinds = [e[0] for e in log]
        at = kinds.index("imozuru_run")
        plan_at = next(i for i, e in enumerate(log)
                       if e[0] == "llm" and "estimated_complexity" in e[1])
        assert plan_at < at
        assert "search" not in kinds[:at] and "fetch" not in kinds[:at]
        assert sum(1 for e in log[:at] if e[0] == "llm") == 1          # the plan only
        assert "search" in kinds[at:]                                  # the sections still search the Web
        assert any("芋づる式" in str(m) for m in messages)

    def test_documents_become_cited_evidence(self, tmp_path, monkeypatch):
        log = []
        install_stub(monkeypatch, log)
        tool = make_tool(tmp_path, log, imozuru=True)
        result = run(tool)
        r = tool.researcher
        evidence = [e for e in r.evidence_locker.get_all_evidence()
                    if e.access_method == "imozuru"]
        assert evidence
        urls = {d["url"] for d in IMOZURU_DOCS}
        titles = {d["title"] for d in IMOZURU_DOCS}
        for e in evidence:
            assert e.url in urls and e.title in titles          # the document's own URL / title
            assert e.evidence_type == EvidenceType.WEB_PAGE
            assert e.search_query == "imozuru"
            assert e.section_reference in ("1", "2")
            assert e.access_method == "imozuru"
            assert e.metadata.get("source") == "imozuru"
            assert e.extracted_text                             # the saved original, not a summary
        # at most imozuru_chunks_per_section (default 2) chunks per section;
        # a chunk two sections use is one evidence entry (content-hash dedup)
        assert 1 <= len(evidence) <= 4
        # ... and the sections cite them next to their Web sources
        session = r.session
        cited = {source_url(s) for num in ("1", "2")
                 for s in session.section_contents[num]["sources"]}
        assert cited & urls
        assert any(str(u).startswith("https://example.com/") for u in cited)
        # nothing of it is registered as a user-provided document
        assert not [e for e in r.evidence_locker.get_all_evidence()
                    if e.evidence_type == EvidenceType.USER_PROVIDED]
        assert result["imozuru"]["evidence_count"] == len(evidence)

    def test_chunks_per_section_bounds_retrieval(self, tmp_path, monkeypatch):
        log = []
        install_stub(monkeypatch, log)
        tool = make_tool(tmp_path, log, imozuru=True, imozuru_chunks_per_section=1)
        run(tool)
        r = tool.researcher
        assert r._imozuru_only_store() and r.imozuru_chunks_per_section == 1
        urls = {d["url"] for d in IMOZURU_DOCS}
        for num in ("1", "2"):                       # one chunk = one original per section
            cited = {source_url(s) for s in r.session.section_contents[num]["sources"]}
            assert len(cited & urls) == 1

    def test_result_and_snapshot_carry_the_summary(self, tmp_path, monkeypatch):
        log = []
        built, _ = install_stub(monkeypatch, log)
        tool = make_tool(tmp_path, log, imozuru=True, imozuru_max_sources=9)
        result = run(tool)
        summary = result["imozuru"]
        for key, value in built[0].summary().items():
            assert summary[key] == value
        assert summary["folder"] == str(Path(tmp_path) / f"imozuru_{result['session_id']}")
        assert summary["evidence_count"] >= 1
        assert "skipped" not in summary
        assert warnings_of(result) == []
        session = json.loads(Path(result["saved_artifacts"]["session"]).read_text("utf-8"))
        cfg = session["run_config"]
        assert cfg["imozuru"] is True and cfg["imozuru_max_sources"] == 9
        assert (cfg["imozuru_max_rounds"], cfg["imozuru_chunks_per_section"],
                cfg["imozuru_max_seconds"]) == (3, 2, 600)
        json.dumps(summary)                                    # plain data for the Web UI

    def test_hybrid_mode_runs_and_keeps_the_local_top_k(self, tmp_path, monkeypatch):
        log = []
        built, _ = install_stub(monkeypatch, log)
        doc = tmp_path / "internal.txt"
        doc.write_text(LOCAL_DOCS[0]["content"], encoding="utf-8")
        tool = make_tool(tmp_path / "out", log, imozuru=True, source_mode="hybrid")
        result = run(tool, additional_documents=[str(doc)])
        assert len(built) == 1 and "skipped" not in result["imozuru"]
        assert not tool.researcher._imozuru_only_store()       # user files share the store
        methods = {e.access_method for e in tool.researcher.evidence_locker.get_all_evidence()}
        assert "local" in methods

    def test_a_tracer_that_reports_a_skip_is_a_low_warning(self, tmp_path, monkeypatch):
        log = []
        install_stub(monkeypatch, log, docs=[], skipped="検索結果が得られませんでした")
        tool = make_tool(tmp_path, log, imozuru=True)
        result = run(tool)
        assert result["run_status"] == "completed"
        assert result["imozuru"]["skipped"] == "検索結果が得られませんでした"
        warns = warnings_of(result)
        assert len(warns) == 1 and warns[0]["severity"] == "LOW"
        assert tool.researcher.local_store.is_empty()


# ---------------------------------------------------------------------------
# skips
# ---------------------------------------------------------------------------

class TestSkips:

    def _forbid(self, monkeypatch):
        def forbidden(*a, **k):
            raise AssertionError("the tracer must not be built in this mode")
        monkeypatch.setattr(main_module, "build_imozuru_tracer", forbidden)

    def _assert_skipped(self, tmp_path, tool, result, text):
        assert result["run_status"] == "completed"
        assert result["imozuru"] == {"skipped": text}
        warns = warnings_of(result)
        assert len(warns) == 1
        assert warns[0]["severity"] == "LOW" and warns[0]["message"] == text
        assert imozuru_paths(tmp_path) == []
        locker = tool.researcher.get_evidence_locker()
        assert not [e for e in locker.get_all_evidence() if e.access_method == "imozuru"]

    def test_local_mode_skips_with_the_warning(self, tmp_path, monkeypatch):
        self._forbid(monkeypatch)
        doc = tmp_path / "internal.txt"
        doc.write_text(LOCAL_DOCS[0]["content"], encoding="utf-8")
        log = []
        tool = make_tool(tmp_path / "out", log, imozuru=True, source_mode="local")
        result = run(tool, additional_documents=[str(doc)])
        self._assert_skipped(tmp_path / "out", tool, result, NO_WEB_WARNING)
        assert not [e for e in log if e[0] in ("search", "fetch")]
        assert tool.researcher.imozuru_factory is None

    def test_urls_mode_skips_with_the_warning(self, tmp_path, monkeypatch):
        self._forbid(monkeypatch)
        log = []
        tool = make_tool(tmp_path, log, imozuru=True, source_mode="urls",
                         source_urls=["https://named.example.com/page"])
        result = run(tool)
        self._assert_skipped(tmp_path, tool, result, NO_WEB_WARNING)
        assert not [e for e in log if e[0] == "search"]

    def test_urls_web_mode_runs(self, tmp_path, monkeypatch):
        log = []
        built, _ = install_stub(monkeypatch, log)
        tool = make_tool(tmp_path, log, imozuru=True, source_mode="urls_web",
                         source_urls=["https://named.example.com/page"])
        result = run(tool)
        assert len(built) == 1 and "skipped" not in result["imozuru"]
        methods = {e.access_method for e in tool.researcher.evidence_locker.get_all_evidence()}
        assert {"url", "imozuru"} <= methods

    def test_external_engine_skips_with_the_warning(self, tmp_path, monkeypatch):
        self._forbid(monkeypatch)
        log = []
        tool = make_tool(tmp_path, log, imozuru=True, research_engine="mock-fast",
                         engine_options={"delay": 0.0})
        result = tool.run(query="炭素繊維市場")
        assert result["research_engine"] == "mock-fast"
        self._assert_skipped(tmp_path, tool, result, ENGINE_WARNING)


# ---------------------------------------------------------------------------
# failure / cancel
# ---------------------------------------------------------------------------

class TestFailureAndCancel:

    def test_a_tracer_that_raises_does_not_fail_the_research(self, tmp_path, monkeypatch):
        log = []

        def boom():
            raise RuntimeError("tracer exploded")

        install_stub(monkeypatch, log, on_run=boom)
        tool = make_tool(tmp_path, log, imozuru=True)
        result = run(tool)
        assert result["run_status"] == "completed"
        assert Path(result["report_path"]).exists()
        assert "tracer exploded" in result["imozuru"]["skipped"]
        warns = warnings_of(result)
        assert len(warns) == 1 and warns[0]["severity"] == "LOW"
        assert "芋づる式" in warns[0]["message"]
        assert tool.researcher.local_store.is_empty()
        # the sections were researched as usual
        assert [e for e in log if e[0] == "search"]
        for num in ("1", "2"):
            assert tool.researcher.session.section_contents[num]["content"]

    def test_a_factory_that_raises_does_not_fail_the_research(self, tmp_path, monkeypatch):
        def broken(*a, **k):
            raise ImportError("no tracer module")
        monkeypatch.setattr(main_module, "build_imozuru_tracer", broken)
        log = []
        tool = make_tool(tmp_path, log, imozuru=True)
        result = run(tool)
        assert result["run_status"] == "completed"
        assert "no tracer module" in result["imozuru"]["skipped"]
        assert len(warnings_of(result)) == 1

    def test_broken_documents_do_not_fail_the_research(self, tmp_path, monkeypatch):
        log = []
        install_stub(monkeypatch, log, docs=[
            {"title": "空", "url": "https://imo.example.org/empty", "text": "", "file": "a"},
            {"url": "https://imo.example.org/untitled",
             "text": "炭素繊維の市場規模の推移に関する原文。" * 20},
        ])
        tool = make_tool(tmp_path, log, imozuru=True)
        result = run(tool)
        assert result["run_status"] == "completed"
        assert tool.researcher.local_store.document_count == 1      # the empty one is dropped

    @pytest.mark.parametrize("how", ["event", "raise"])
    def test_cancel_during_the_tracer_cancels_cleanly(self, tmp_path, monkeypatch, how):
        log = []
        holder = {}

        def cancel():
            holder["tool"].request_cancel()
            if how == "raise":
                raise RunCancelled("cancelled by user")

        install_stub(monkeypatch, log, on_run=cancel)
        tool = make_tool(tmp_path, log, imozuru=True)
        holder["tool"] = tool
        with pytest.raises(RunCancelled):
            run(tool, cancel_event=threading.Event())
        session = tool.researcher.get_session()
        assert session.state == ResearchState.CANCELLED
        # nothing new started after the cancel: no section search / fetch
        at = [e[0] for e in log].index("imozuru_run")
        assert [e for e in log[at + 1:] if e[0] in ("search", "fetch", "llm")] == []
        assert session.completed_sections == []
        # the checkpoint was written and is exposed as a partial artifact
        saved = json.loads(Path(tool.partial_artifacts["session"]).read_text("utf-8"))
        assert saved["state"] == "cancelled" and saved["stage"] == "cancelled"
        assert warnings_of({"warnings": ResearchWarnings.get_instance().to_dict_list()}) == []


# ---------------------------------------------------------------------------
# resume
# ---------------------------------------------------------------------------

class TestResume:

    def _cancelled_run(self, tmp_path, monkeypatch):
        """A flag-on run cancelled when section 2 starts (the tracer and
        section 1 are finished)."""
        log = []
        built, _ = install_stub(monkeypatch, log)
        tool = make_tool(tmp_path, log, imozuru=True)

        def progress(message, pct):
            if str(message).startswith("Researching: 2"):
                tool.request_cancel()

        with pytest.raises(RunCancelled):
            run(tool, progress_callback=progress)
        assert [e[0] for e in log].count("imozuru_run") == 1
        session = tool.researcher.get_session()
        assert session.completed_sections == ["1"]
        return tool.partial_artifacts["session"], session.session_id

    def test_resume_reloads_a_finished_tracer_without_running_it(self, tmp_path, monkeypatch):
        session_path, session_id = self._cancelled_run(tmp_path, monkeypatch)
        out_dir = Path(tmp_path) / f"imozuru_{session_id}"
        assert (out_dir / "state.json").exists()

        def forbidden(*a, **k):
            raise AssertionError("a finished tracer must not be rebuilt on resume")
        monkeypatch.setattr(main_module, "build_imozuru_tracer", forbidden)
        log, loads = [], []

        def loader(self, folder):
            loads.append(Path(folder))
            return StubTracer(log, out_dir=folder)           # run() would be logged

        monkeypatch.setattr(Researcher, "_load_imozuru", loader)
        tool = make_tool(tmp_path, log, imozuru=True)
        result = run(tool, resume_from=session_path)

        assert loads == [out_dir]
        assert not [e for e in log if e[0] == "imozuru_run"]        # zero tracer calls
        assert result["resume_plan"]["reused"] == ["1"]
        assert result["resume_plan"]["to_process"] == ["2"]
        assert result["imozuru"]["stop_reason"] == "all_points_located"
        assert warnings_of(result) == []
        # the reloaded originals are sources of the section still to research
        r = tool.researcher
        assert r.local_store.document_count == len(IMOZURU_DOCS)
        cited = {source_url(s) for s in r.session.section_contents["2"]["sources"]}
        assert cited & {d["url"] for d in IMOZURU_DOCS}
        assert any(e.access_method == "imozuru"
                   for e in r.evidence_locker.get_all_evidence())
        # everything the resumed run did belongs to section 2 and later stages
        assert not [e for e in log if e[0] == "llm" and "estimated_complexity" in e[1]]

    def test_resume_runs_the_tracer_again_when_it_had_not_finished(self, tmp_path, monkeypatch):
        session_path, session_id = self._cancelled_run(tmp_path, monkeypatch)
        monkeypatch.setattr(Researcher, "_load_imozuru", lambda self, folder: None)
        log = []
        built, calls = install_stub(monkeypatch, log)
        tool = make_tool(tmp_path, log, imozuru=True)
        result = run(tool, resume_from=session_path)
        assert len(built) == 1
        assert calls[0]["out_dir"] == Path(tmp_path) / f"imozuru_{session_id}"
        assert [e[0] for e in log].count("imozuru_run") == 1
        assert log[0][0] == "imozuru_run"                           # before section 2 starts
        assert built[0].run_args[2] is not None                     # the saved plan
        assert "skipped" not in result["imozuru"]

    def test_default_loader_without_a_folder_touches_nothing(self, tmp_path, monkeypatch):
        r = Researcher(llm_client=FakeLLM(), search_client=RecordingSearch([]),
                       output_dir=tmp_path)
        monkeypatch.delitem(sys.modules, "deep_research_tool.research.imozuru", raising=False)
        assert r._load_imozuru(tmp_path / "imozuru_missing") is None
        assert "deep_research_tool.research.imozuru" not in sys.modules

    def test_resume_with_the_option_off_ignores_an_existing_folder(self, tmp_path, monkeypatch):
        session_path, session_id = self._cancelled_run(tmp_path, monkeypatch)

        def forbidden(*a, **k):
            raise AssertionError("off means off")
        monkeypatch.setattr(main_module, "build_imozuru_tracer", forbidden)
        monkeypatch.setattr(Researcher, "_load_imozuru", forbidden)
        log = []
        tool = make_tool(tmp_path, log)
        result = run(tool, resume_from=session_path)
        assert "imozuru" not in result
        assert tool.researcher.local_store.is_empty()

    def test_a_feedback_revision_session_never_runs_the_tracer(self, tmp_path, monkeypatch):
        session_path, _ = self._cancelled_run(tmp_path, monkeypatch)
        data = json.loads(Path(session_path).read_text("utf-8"))
        data["run_config"]["parent_session_id"] = "parent00"
        Path(session_path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

        def forbidden(*a, **k):
            raise AssertionError("a revision does not re-run the tracer")
        monkeypatch.setattr(main_module, "build_imozuru_tracer", forbidden)
        monkeypatch.setattr(Researcher, "_load_imozuru", forbidden)
        log = []
        tool = make_tool(tmp_path, log, imozuru=True)
        result = run(tool, resume_from=session_path)
        assert result["run_status"] == "completed"
        assert result["imozuru"] is None


# ---------------------------------------------------------------------------
# the Researcher seam on its own
# ---------------------------------------------------------------------------

class TestResearcherSeam:

    def _researcher(self, tmp_path, log):
        return Researcher(
            llm_client=RecordingLLM(log), search_client=RecordingSearch(log),
            output_dir=tmp_path, source_mode=ResearchSourceMode.WEB,
            crawl_mode=CrawlMode.STANDARD, use_enhanced_synthesis=False,
            filter_mode="none", max_gap_fill_rounds=0,
            max_queries_per_iteration=2, max_pages_per_query=2,
            parallel_max_workers=1)

    def test_an_injected_object_is_enough(self, tmp_path):
        log = []
        r = self._researcher(tmp_path, log)
        r.imozuru = StubTracer(log)                 # no factory, no folder
        session = r.conduct_research(query=QUERY, requirements=REQUIREMENTS)
        assert session.state == ResearchState.COMPLETED
        assert [e[0] for e in log].count("imozuru_run") == 1
        assert r.imozuru_summary["points_total"] == 4
        assert any(e.access_method == "imozuru"
                   for e in r.evidence_locker.get_all_evidence())
        assert imozuru_paths(tmp_path) == []        # the wiring itself writes nothing

    def test_plan_review_happens_before_the_tracer(self, tmp_path):
        log = []
        r = self._researcher(tmp_path, log)
        r.imozuru = StubTracer(log)

        def review(plan, revise):
            log.append(("review",))
            return None
        r.plan_review_callback = review
        r.conduct_research(query=QUERY, requirements=REQUIREMENTS)
        kinds = [e[0] for e in log]
        assert kinds.index("review") < kinds.index("imozuru_run")


# ---------------------------------------------------------------------------
# the real tracer (when the core module is in the tree)
# ---------------------------------------------------------------------------

class TestRealTracer:

    @pytest.fixture(autouse=True)
    def _needs_core(self):
        pytest.importorskip("deep_research_tool.research.imozuru")

    def test_factory_builds_the_real_class_with_the_limits(self, tmp_path):
        from deep_research_tool.research.imozuru import ImozuruTracer
        tracer = main_module.build_imozuru_tracer(
            RecordingLLM([]), RecordingSearch([]), tmp_path / "imozuru_x",
            max_rounds=2, max_sources=5, max_seconds=90, chunks_per_section=1)
        assert isinstance(tracer, ImozuruTracer)
        for name in ("run", "documents", "summary"):
            assert callable(getattr(tracer, name))
        assert callable(ImozuruTracer.load)

    @pytest.fixture
    def offline_dns(self, monkeypatch):
        """The tracer's URL guard resolves every host: answer with a
        public address instead of asking a resolver (no network)."""
        import socket
        from deep_research_tool.utils import url_guard
        lookups = []

        def fake_getaddrinfo(host, port, *args, **kwargs):
            lookups.append(host)
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 0))]

        monkeypatch.setattr(url_guard.socket, "getaddrinfo", fake_getaddrinfo)
        return lookups

    def test_whole_run_with_the_real_tracer(self, tmp_path, offline_dns):
        """The rule-based fake LLM answers the tracer's prompts with text
        it cannot use: the tracer degrades and the research completes,
        with the saved originals as evidence."""
        log = []
        tool = make_tool(tmp_path, log, imozuru=True, imozuru_max_rounds=1,
                         imozuru_max_sources=3, imozuru_max_seconds=60)
        messages = []
        result = run(tool, progress_callback=lambda m, p: messages.append(str(m)))
        assert result["run_status"] == "completed"
        summary = result["imozuru"]
        json.dumps(summary, ensure_ascii=False)
        for key in ("stop_reason", "rounds", "searches", "fetches", "llm_calls",
                    "sources", "points_located", "points_total", "folder"):
            assert key in summary
        out_dir = Path(tmp_path) / f"imozuru_{result['session_id']}"
        assert summary["folder"] == str(out_dir)
        assert summary["limits"]["max_rounds"] == 1 and summary["limits"]["max_sources"] == 3
        assert 1 <= summary["sources"] <= 3 and summary["fetches"] <= 3
        assert json.loads((out_dir / "state.json").read_text("utf-8"))["done"] is True
        assert (out_dir / "map.md").exists() and (out_dir / "log.md").exists()
        saved = sorted(p.name for p in (out_dir / "sources").iterdir())
        assert len(saved) == summary["sources"]
        r = tool.researcher
        assert r.local_store.document_count == summary["sources"]
        evidence = [e for e in r.evidence_locker.get_all_evidence()
                    if e.access_method == "imozuru"]
        assert evidence and summary["evidence_count"] == len(evidence)
        assert all(e.url.startswith("https://example.com/") for e in evidence)
        assert not any(m.startswith("芋づる式: 芋づる式") for m in messages)
        assert any(m.startswith("芋づる式") for m in messages)
        # the tracer ran between the plan and the first section
        first_section = next(i for i, m in enumerate(messages) if m.startswith("Researching: 1"))
        assert any(m.startswith("芋づる式") for m in messages[:first_section])

    def test_resume_reloads_the_real_folder_without_network_or_llm(
            self, tmp_path, monkeypatch, offline_dns):
        log = []
        tool = make_tool(tmp_path, log, imozuru=True, imozuru_max_rounds=1,
                         imozuru_max_sources=3, imozuru_max_seconds=60)

        def progress(message, pct):
            if str(message).startswith("Researching: 2"):
                tool.request_cancel()

        with pytest.raises(RunCancelled):
            run(tool, progress_callback=progress)
        first = dict(tool.researcher.imozuru_summary)
        assert first["sources"] >= 1
        session = tool.researcher.get_session()
        out_dir = Path(tmp_path) / f"imozuru_{session.session_id}"
        before = {p.name: p.read_bytes() for p in out_dir.rglob("*") if p.is_file()}

        def forbidden(*a, **k):
            raise AssertionError("a finished tracer must not be rebuilt on resume")
        monkeypatch.setattr(main_module, "build_imozuru_tracer", forbidden)
        del offline_dns[:]
        log2 = []
        tool2 = make_tool(tmp_path, log2, imozuru=True)
        loaded = []
        real_load = Researcher._load_imozuru

        def spy(self, folder):
            mark = len(log2)
            tracer = real_load(self, folder)
            loaded.append((tracer, len(log2) - mark))
            return tracer

        monkeypatch.setattr(Researcher, "_load_imozuru", spy)
        result = run(tool2, resume_from=tool.partial_artifacts["session"])
        assert result["run_status"] == "completed"
        assert len(loaded) == 1 and loaded[0][0] is not None
        assert loaded[0][1] == 0                         # load: no search / fetch / LLM call
        assert offline_dns == []                         # the URL guard was never consulted
        assert result["resume_plan"]["to_process"] == ["2"]
        summary = result["imozuru"]
        for key in ("stop_reason", "rounds", "searches", "fetches", "llm_calls", "sources"):
            assert summary[key] == first[key]
        assert tool2.researcher.local_store.document_count == first["sources"]
        after = {p.name: p.read_bytes() for p in out_dir.rglob("*") if p.is_file()}
        assert after == before                           # the folder is only read

    def test_a_cancelled_real_tracer_is_run_again_on_resume(
            self, tmp_path, monkeypatch, offline_dns):
        log = []
        tool = make_tool(tmp_path, log, imozuru=True, imozuru_max_rounds=1,
                         imozuru_max_sources=3, imozuru_max_seconds=60)

        seen = []

        def progress(message, pct):
            # the second note comes from inside the tracer's own run
            if str(message).startswith("芋づる式"):
                seen.append(str(message))
                if len(seen) == 2:
                    tool.request_cancel()

        with pytest.raises(RunCancelled):
            run(tool, progress_callback=progress)
        session = tool.researcher.get_session()
        assert session.state == ResearchState.CANCELLED and session.completed_sections == []
        assert len(seen) == 2                            # nothing was reported after the cancel
        state_file = Path(tmp_path) / f"imozuru_{session.session_id}" / "state.json"
        if state_file.exists():      # written as done, with the cancel as the stop reason
            assert json.loads(state_file.read_text("utf-8"))["state"]["stop_code"] == "cancelled"
        log2 = []
        built, _ = install_stub(monkeypatch, log2)
        tool2 = make_tool(tmp_path, log2, imozuru=True)
        result = run(tool2, resume_from=tool.partial_artifacts["session"])
        assert result["run_status"] == "completed"
        assert len(built) == 1 and [e[0] for e in log2].count("imozuru_run") == 1
