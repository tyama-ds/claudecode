"""
Fixes from the review of PR #95 / PR #97 (v1.15.3):
- think stripping only at the start of a reply; a too-small extraction cap
  retries the chunk once without it; max_chunks 0 is refused
- the extraction disk key: the extracting model, a cap only where it binds
  for the page, the chunk size when a content budget changes it
- the Fermi job's local client gets the local settings
- enhanced charts: mixed periods by year range (not raw text), also for
  points with a year; LLM-written form_rendered / form_requested dropped;
  the HTML height of a bar chart turned horizontal
- chart_census: scatter needs one period, one metric across display
  scales, odd files skipped, stale chapter files ignored
No LLM server, no network.
"""

import json
from types import SimpleNamespace

import pytest

from deep_research_tool.api.local_client import LocalLLMClient
from deep_research_tool.chartkit import build_section_catalog, render_html, render_png, validate_panels
from deep_research_tool.evidence.numerical_extractor import DataType, MetricCategory, NumericalDataPoint
from deep_research_tool.research.content_extractor import ContentExtractor
from deep_research_tool.research.fetch_cache import FetchCache
from deep_research_tool.scripts import chart_census

strip = LocalLLMClient._strip_think


class TestThinkStripping:
    @pytest.mark.parametrize("reply,want", [
        ("<think>考え中</think>\n答え", "答え"),
        ("  <THINK>a</THINK><think>b</think> 答え", "答え"),
        ("考えた内容</think>答え", "答え"),                       # the template opened the block
        ("<think>終わらない", ""),
        ("答え", "答え"),
    ])
    def test_a_leading_block_is_removed(self, reply, want):
        assert strip(reply) == want

    @pytest.mark.parametrize("reply", [
        "The model emits <think> tags before answering. More text here.",
        '{"processed_content": "reasoning ends with </think> in the template", "relevance_score": 0.8}',
        "Qwen3 は <think>…</think> で思考を出力します。以上。",
        "```json\n{\"a\": \"</think>\"}\n```",
    ])
    def test_tags_inside_the_answer_are_left_alone(self, reply):
        assert strip(reply) == reply


GOOD = json.dumps({"processed_content": "炭素繊維の需要は航空機向けが中心である。" * 3,
                   "key_points": ["k"], "quotes": [], "relevance_score": 0.8, "extraction_notes": ""},
                  ensure_ascii=False)


class CapLLM:
    """Cut JSON whenever max_tokens is given, complete JSON without it."""
    model = "eval-1"

    def __init__(self):
        self.calls = []

    def generate(self, prompt, **kw):
        self.calls.append(kw)
        return SimpleNamespace(content=GOOD[:40] if kw.get("max_tokens") else GOOD)


class TestExtraction:
    def test_a_reply_cut_at_the_cap_is_retried_without_it(self):
        llm = CapLLM()
        ext = ContentExtractor(llm, "ja", extraction_max_tokens=50)
        out = ext.extract_relevant_content("短いページ。炭素繊維の需要。", "u", "t", "炭素繊維", "q")
        assert llm.calls == [{"max_tokens": 50}, {}]
        assert out.metadata["extraction_complete"] is True and out.key_points == ["k"]

    @pytest.mark.parametrize("bad", [0, -1, True])
    def test_max_chunks_below_one_is_refused(self, bad):
        with pytest.raises(ValueError):
            ContentExtractor(CapLLM(), "ja", max_chunks=bad)

    def test_cache_shape_only_where_the_setting_binds(self):
        short, long_ = "あ" * 5000, "あ" * 60000                 # 1 chunk / 11 chunks
        assert ContentExtractor(CapLLM(), "ja").cache_shape(long_) == (None, None) or \
            ContentExtractor(CapLLM(), "ja").cache_shape(long_) == (8, None)
        ext3 = ContentExtractor(CapLLM(), "ja", max_chunks=3)
        assert ext3.cache_shape(short) == (None, None)            # same result under any cap
        assert ext3.cache_shape(long_) == (3, None)
        ext3.max_selected_chars = 50000                           # the researcher's default budget
        assert ext3.cache_shape(short) == (None, None)
        small = ContentExtractor(CapLLM(), "ja")
        small.max_selected_chars = 3000                           # another chunk size
        assert small.cache_shape(short) == (1, 3000)

    def test_disk_key(self, tmp_path):
        cache = FetchCache(tmp_path / "c")
        base = cache.extraction_key("t", "s", "q", "m")
        assert cache.extraction_key("t", "s", "q", "m", max_chunks=None, window=None) == base
        assert cache.extraction_key("t", "s", "q", "m", max_chunks=8) == base
        assert cache.extraction_key("t", "s", "q", "m", window=3000) != base
        assert cache.extraction_key("t", "s", "q", "other") != base

    def test_researcher_keys_on_the_extracting_model(self, tmp_path):
        from unittest.mock import MagicMock
        from deep_research_tool.research.researcher import Researcher

        def run(eval_model, **kw):
            llm = CapLLM()
            llm.model = eval_model
            writer = MagicMock()
            writer.model = "writer"
            r = Researcher(llm_client=writer, search_client=MagicMock(), output_dir=tmp_path / "o",
                           language="ja", fetch_cache=FetchCache(tmp_path / "cache"), **kw)
            r.content_extractor.eval_llm = llm
            out = r._extract_cached("短いページ。炭素繊維の需要。", "u", "t", "1. 章", "q")
            return llm.calls, out
        calls, _ = run("eval-1")
        assert len(calls) == 1
        calls, out = run("eval-1")
        assert calls == [] and "[cache]" in out.extraction_notes
        calls, _ = run("eval-2")                                  # another extracting model: not reused
        assert len(calls) == 1
        calls, out = run("eval-1", extraction_max_chunks=3)       # a one-chunk page: the cap cannot bind
        assert calls == [] and "[cache]" in out.extraction_notes


def test_fermi_client_gets_the_local_settings():
    from deep_research_tool.webui.server import JobManager
    got = JobManager._fermi_local_settings({"local_think": "false", "local_num_ctx": "8192",
                                            "local_timeout": 120, "local_concurrency": "", "x": 1})
    assert got == {"local_think": False, "local_num_ctx": 8192, "local_timeout": 120}
    assert JobManager._fermi_local_settings({}) == {}


def test_ollama_v1_url_says_what_is_not_sent(capsys):
    LocalLLMClient(model="m", backend="ollama", base_url="http://127.0.0.1:9/v1", think=False, num_ctx=8192)
    out = capsys.readouterr().out
    assert "local_num_ctx" in out and "local_think" in out
    LocalLLMClient(model="m", backend="ollama", base_url="http://127.0.0.1:9", think=False, num_ctx=8192)
    LocalLLMClient(model="m", backend="ollama", base_url="http://127.0.0.1:9/v1")
    assert capsys.readouterr().out == ""


def _rate(subject, value, year=None, ctx="", url="https://example.co.jp/a"):
    return NumericalDataPoint(value=value, raw_text=f"{subject} CAGR {value}% {ctx}", normalized_value=value / 100,
                              unit="%", metric_name="市場規模 CAGR", subject=subject, data_type=DataType.RATE,
                              category=MetricCategory.GROWTH_RATE, year=year, date_context=ctx,
                              source_url=url, section_id="1")


def _has_cagr(cat):
    return any("CAGR" in s.name for s in cat.series.values())


class TestMixedPeriods:
    def test_one_period_written_differently_stays(self):
        pts = [_rate("A社", 5, ctx="2024-2030"), _rate("B社", 7, ctx="2024〜2030年"), _rate("C社", 6, ctx="FY2024-FY2030")]
        cat = build_section_catalog(pts, "1", drop_mixed_periods=True)
        assert _has_cagr(cat) and cat.stats["period_mixed"] == 0
        pts = [_rate("A社", 5, ctx=""), _rate("B社", 7, ctx="通期"), _rate("C社", 6, ctx="最新")]
        assert _has_cagr(build_section_catalog(pts, "1", drop_mixed_periods=True))

    def test_different_ranges_are_left_out_also_with_a_year(self):
        pts = [_rate("A社", 5, year=2024, ctx="2024-2030"), _rate("B社", 7, year=2024, ctx="2024-2028")]
        cat = build_section_catalog(pts, "1", drop_mixed_periods=True)
        assert not _has_cagr(cat) and cat.stats["period_mixed"] == 1
        assert _has_cagr(build_section_catalog(pts, "1"))          # classic: as before

    def test_a_consistent_pair_is_used_when_there_is_one(self):
        pts = [_rate("A社", 5, ctx="2019-2024"), _rate("B社", 9, ctx="2015-2024", url="https://example.co.jp/0"),
               _rate("B社", 7, ctx="2019-2024", url="https://example.co.jp/z")]
        cat = build_section_catalog(pts, "1", drop_mixed_periods=True)
        s = next(s for s in cat.series.values() if "CAGR" in s.name)
        assert sorted(s.values) == [5.0, 7.0] and cat.stats["period_mixed"] == 0


def _data(n=20):
    return {"L": [f"会社{i}" for i in range(n)],
            "s1": {"unit": "億円", "values": list(range(n, 0, -1)), "basis": ["公表"] * n,
                   "name": "売上高 2024", "kind": "comparison", "labels_ref": "L", "source": "s",
                   "sources": [{"url": "https://www.meti.go.jp/x", "title": "経産省", "evidence_id": "e",
                                "raw_text": "x"}] * n}}


def _panel(**extra):
    return dict({"id": "p1", "form": "bar", "title": "売上高（億円）", "labels_ref": "L",
                 "series": [{"name": "売上高 2024", "values_ref": "s1", "role": "emphasis"}],
                 "caption": "経産省（公表）", "judgment": "会社0が最大"}, **extra)


class TestChartKeys:
    def test_llm_written_internal_keys_are_dropped(self, tmp_path):
        valid, _ = validate_panels([_panel(form_rendered="pie", form_requested="donut")], _data(3), style="classic")
        p = valid[0]
        assert "form_rendered" not in p and p["form_requested"] == "bar"
        render_png(p, tmp_path / "c.png", style="classic", embed_text=False)
        assert '"form": "bar"' in render_html([p], title="t")

    def test_a_bar_chart_turned_horizontal_gets_the_row_height(self, tmp_path):
        valid, _ = validate_panels([_panel(height=200)], _data(20), style="enhanced")
        p = valid[0]
        render_png(p, tmp_path / "e.png", style="enhanced", embed_text=False)
        assert p["form_rendered"] == "hbar"
        assert "height:880px" in render_html([p], title="t")       # 20 rows x 40 + 80, not 200
        # an hbar the LLM asked for keeps its own height
        valid, _ = validate_panels([_panel(form="hbar", height=300)], _data(20), style="enhanced")
        assert "height:300px" in render_html(valid, title="t")


class TestCensus:
    def test_scatter_needs_two_metrics_of_one_period(self):
        ent = ["A", "B", "C", "D"]
        cmp_ = lambda name, unit="億円": {"kind": "comparison", "unit": unit, "values": [4, 3, 2, 1],
                                         "labels_ref": "E", "name": name, "year": 2024}
        c = chart_census.census_chapter({"E": ent, "a": cmp_("売上高 2024Q1"), "b": cmp_("売上高 2024Q2")})
        assert c["scatter"] == 0
        c = chart_census.census_chapter({"E": ent, "a": cmp_("売上高 2024"), "b": cmp_("営業利益率 2024", "%")})
        assert c["scatter"] == 1

    def test_one_metric_across_display_scales(self):
        data = {"Y": ["2021", "2022", "2023"]}
        for e, unit in (("A社", "兆円"), ("B社", "兆円"), ("C社", "億円"), ("D社", "億円")):
            data[e] = {"kind": "time", "unit": unit, "values": [1, 2, 3], "labels_ref": "Y",
                       "name": f"{e} 売上高", "entity": e}
        c = chart_census.census_chapter(data)
        assert c["ridge"] == 1 and c["heatmap"] == 1

    def test_odd_and_stale_files(self, tmp_path):
        fig = tmp_path / "figures"
        fig.mkdir()
        share = {"E": ["a", "b", "c"], "s": {"kind": "comparison", "unit": "%", "values": [50, 30, 20],
                                              "labels_ref": "E", "name": "x 2024", "year": 2024}}
        (fig / "chart_data_1.json").write_text(json.dumps(share), encoding="utf-8")
        (fig / "chart_data_2.json").write_text("[1, 2]", encoding="utf-8")                 # not a catalog
        (fig / "chart_data_3.json").write_text(json.dumps({"s": {"values": [1], "labels_ref": ["x"]}}),
                                               encoding="utf-8")
        r = chart_census.census_run(fig)
        assert r["chapters"] == 2 and r["candidates"]["donut"] == 1
        # with a yield file: only that run's chapters (chapter 9 is a leftover of an earlier run)
        (fig / "chart_data_9.json").write_text(json.dumps(share), encoding="utf-8")
        (fig / "chart_yield.json").write_text(json.dumps({"chapters": {"1": {}}}), encoding="utf-8")
        r = chart_census.census_run(fig)
        assert r["chapters"] == 1 and r["candidates"]["donut"] == 1
