"""
Figure first, end to end through ``DeepResearchTool.run`` (stage B wiring).

A saving-scale run with the real Researcher, the real figure planning,
the real renderers and the real finalization loop; only the LLM and the
Web are fakes (rule based, counted per stage).

- the figures are planned before the chapters are written; every figure
  that stays in the body has a paragraph that names it (図N) right before
  it, in every format, with one numbering
- unused figures go to the appendix; a figure whose paragraph disappears
  in the verification is moved there by the check before the freeze
- the summary shows the key numbers and the key figure
- figure_plan.json / figure_registry.json / claims_<session>.json exist
- LLM calls: one pick per chapter that has candidates, the number
  extraction once
- resume after the research phase, and a revision, keep the numbers
- figure_first off, and the pro scale: the prompts, the call sequence and
  the files of the run without the coordinator (recorded on d297ea4)

No test contacts an LLM server or the Web: every socket to a network
address fails the test.
"""

import hashlib
import json
import re
import socket
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("matplotlib")

from deep_research_tool.api.base import TokenUsage, record_usage            # noqa: E402
from deep_research_tool.config import create_config                         # noqa: E402
from deep_research_tool.figure_first import FIGURE_PICK_PROMPT_JA           # noqa: E402
from deep_research_tool.main import DeepResearchTool                        # noqa: E402
from deep_research_tool.utils.helpers import ResearchWarnings               # noqa: E402
from deep_research_tool.utils.timing import current_llm_stage               # noqa: E402

QUERY = "炭素繊維の市場調査"
REQUIREMENTS = "目次は2章構成でよい"
IR = "https://a.example.com/ir"
OUTLOOK = "https://iea.example.org/outlook"
YEARS = (2021, 2022, 2023, 2024)
SALES = {"A社": (400, 410, 430, 460), "B社": (200, 230, 270, 300), "C社": (100, 120, 150, 200)}
SHIPMENTS = {"国内": (30, 34, 39, 45), "北米": (20, 26, 33, 41), "欧州": (15, 18, 22, 27)}
CHAPTERS = {"1": "売上高の推移", "2": "出荷量の動向"}

PLAN_JSON = json.dumps({
    "title": "炭素繊維市場の調査レポート",
    "summary": "国内炭素繊維市場の概観",
    "table_of_contents": [
        {"section": "1", "title": "売上高の推移", "description": "主要メーカーの売上高の推移",
         "subsections": []},
        {"section": "2", "title": "出荷量の動向", "description": "地域別の出荷量の動向",
         "subsections": []},
    ],
    # two queries per chapter: every chapter gets its own page (the order
    # of the pages, and so the figure numbers, is the same in every run)
    "search_queries": ["炭素繊維 売上高 推移", "炭素繊維 売上高 企業別",
                       "炭素繊維 出荷量 地域", "炭素繊維 出荷量 推移"],
    "key_terms": ["炭素繊維"],
    "suggested_sources": [],
    "methodology_notes": "",
    "estimated_complexity": "low",
}, ensure_ascii=False)

# a revision: chapter 1 is kept, chapter 2 is revised
REVISION_JSON = json.dumps({
    "items": [{"section": "1", "action": "keep"},
              {"section": "2", "action": "revise", "instructions": "地域別に詳しく",
               "queries": ["炭素繊維 出荷量 地域"], "reason": "読者の指摘"}],
    "additions": [], "requirements_addendum": "", "acknowledged": [], "notes": "",
}, ensure_ascii=False)

SALES_TEXT = "".join(
    f"{name}の売上高は" + "、".join(f"{y}年に{v}億円" for y, v in zip(YEARS, values)) + "であった。"
    for name, values in SALES.items())
SHIPMENT_TEXT = "".join(
    f"{name}の出荷量は" + "、".join(f"{y}年に{v}千トン" for y, v in zip(YEARS, values)) + "であった。"
    for name, values in SHIPMENTS.items())
FILLER = "本章では市場の構造と需要の動向について、集めた根拠に基づいて順に述べる。"
KEEP_LINE = "本文中の図への参照（図N）と、その図を説明している段落は残すこと。"


def _points(table, metric, unit):
    return [{"value": v, "raw_text": f"{v}{unit}", "unit": unit, "metric_name": metric, "subject": name,
             "year": y, "is_forecast": False, "data_type": "currency" if unit == "億円" else "count",
             "category": "revenue" if unit == "億円" else "other", "confidence": 0.95}
            for name, values in table.items() for y, v in zip(YEARS, values)]


class Search:
    """Two pages: the sales page for chapter 1, the shipment page for
    chapter 2 (chosen by the query's words)."""

    def __init__(self):
        self.searched, self.fetched = [], []

    def search(self, query, max_results=10, **kw):
        self.searched.append(query)
        url = OUTLOOK if ("出荷" in query or "地域" in query) else IR
        return [SimpleNamespace(url=url, title="炭素繊維の統計", snippet="炭素繊維に関する統計")]

    def get_page_content(self, url, **kw):
        self.fetched.append(url)
        text = SHIPMENT_TEXT if url == OUTLOOK else SALES_TEXT
        return SimpleNamespace(url=url, title="炭素繊維の統計", text_content=text + FILLER * 20,
                               html_content="<html><body></body></html>", images=[], links=[], metadata={})


class FigureLLM:
    """Rule based fake of every LLM call of a run; each call is recorded
    as (kind, stage label, prompt, system prompt).

    ``silent``: figure numbers the writer never names. ``drop_on_edit``:
    a figure number whose paragraph the verification's section edit
    removes (every claim is unsupported until such an edit happened)."""

    model = "fake"
    VERIFY = {
        "extract": ("検証が必要な事実主張", "Extract factual claims"),
        "judge": ("次の主張を、提示されたエビデンス", "Verify the claim using ONLY"),
        "coverage": ("実質的に回答しているか", "SUBSTANTIVELY ANSWERS"),
        "edit": ("あなたはレポート編集者です", "You are a report editor."),
    }

    def __init__(self, picks=2, silent=(), drop_on_edit=None):
        self.calls = []
        self.picks = picks              # figures chosen per chapter
        self.silent = set(silent)
        self.drop_on_edit = drop_on_edit
        self.dropped = False
        self._lock = threading.Lock()

    # -- bookkeeping ---------------------------------------------------
    def kinds(self, kind):
        return [c for c in self.calls if c[0] == kind]

    def prompts(self, kind):
        return [c[2] for c in self.calls if c[0] == kind]

    def count(self, kind):
        return len(self.kinds(kind))

    def kind_of(self, prompt, system):
        if system and system.startswith(FIGURE_PICK_PROMPT_JA[:30]):
            return "pick"
        if "グラフや表の作成に使える数値データ" in prompt:
            return "numbers"
        if "表形式で表現すべき数値データ" in prompt:
            return "tables"
        if "estimated_complexity" in prompt:
            return "plan"
        if "修正計画" in prompt and "JSON のみを出力" in prompt:
            return "revision"
        if "=== PAGE 1 ===" in prompt:
            return "batch"
        if "===SECTION_META===" in prompt:
            return "write"
        if "===CHAPTER_META===" in prompt or "【現在執筆中のセクション】" in prompt:
            return "chapter"
        for kind, markers in self.VERIFY.items():
            if any(m in prompt for m in markers):
                return kind
        if '"scores"' in prompt:
            return "scores"
        if "executive_summary" in prompt:
            return "summary"
        if "processed_content" in prompt:
            return "page"
        return "other"

    def generate(self, prompt, system_prompt=None, **kwargs):
        record_usage(self, TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2))
        kind = self.kind_of(prompt, system_prompt or "")
        with self._lock:
            self.calls.append((kind, current_llm_stage(), prompt, system_prompt or ""))
        return Mock(content=getattr(self, "_" + kind)(prompt))

    # -- answers -------------------------------------------------------
    def _plan(self, prompt):
        return PLAN_JSON

    def _revision(self, prompt):
        return REVISION_JSON

    def _page(self, prompt):
        text = SHIPMENT_TEXT if "出荷量は" in prompt else SALES_TEXT
        return json.dumps({"processed_content": text, "key_points": [text[:40]], "quotes": [],
                           "relevance_score": 0.9, "extraction_notes": ""}, ensure_ascii=False)

    def _batch(self, prompt):
        pages = re.split(r"=== PAGE (\d+) ===", prompt)[1:]
        return json.dumps([{
            "page": int(n), "relevance_score": 0.9,
            "key_points": ["出荷量の推移" if "出荷量は" in body else "売上高の推移"],
            "processed_content": SHIPMENT_TEXT if "出荷量は" in body else SALES_TEXT,
        } for n, body in zip(pages[0::2], pages[1::2])], ensure_ascii=False)

    def _tables(self, prompt):
        return "[]"

    def _scores(self, prompt):
        return json.dumps({"scores": [{"index": i, "importance": 0.9} for i in range(1, 9)]})

    def _numbers(self, prompt):
        text = prompt.split("テキスト:", 1)[-1]
        out = []
        if "売上高は" in text:
            out += _points(SALES, "売上高", "億円")
        if "出荷量は" in text:
            out += _points(SHIPMENTS, "出荷量", "千トン")
        return json.dumps(out, ensure_ascii=False)

    def _pick(self, prompt):
        rows = json.loads(prompt.split("図の候補（点数の高い順）:\n", 1)[1])
        return json.dumps({"figures": [{"id": r["id"], "reason": "推移を読み取らせるため"}
                                       for r in rows[:self.picks]]}, ensure_ascii=False)

    @staticmethod
    def figure_lines(prompt):
        """[(number, title)] of the figure block of a writer prompt."""
        if "【この章の図】" not in prompt:
            return []
        block = prompt.split("【この章の図】", 1)[1].split("【図のルール】", 1)[0]
        return [(int(n), t) for n, t in re.findall(r"^- 図(\d+)「([^」]*)」", block, re.M)]

    @staticmethod
    def figure_paragraph(number, title):
        return (f"図{number}は{title}を示している。この図からは、各系列が調査期間を通じてどのように変化したかを"
                "一目で読み取ることができ、伸びの大きい系列と小さい系列の差も確認できる。"
                "本章の議論はこの図に示した傾向を前提として進めるため、読者はまずこの図で全体像を"
                "つかんだうえで、続く段落の説明を読み進めるとよい。図の値は出典の統計に基づいている。[SOURCE 1]")

    def _chapter(self, prompt):
        # V2 / V3 write every chapter again from its sources
        number = re.search(r"セクション番号: (\S+)", prompt)
        title = re.search(r"タイトル: (.+)", prompt)
        paragraphs = ["炭素繊維の市場は拡大を続けている。[SOURCE 1] 主要メーカーは増産投資を進めている。[SOURCE 1]"]
        for n, t in self.figure_lines(prompt):
            if n not in self.silent:
                paragraphs.append(self.figure_paragraph(n, t))
        head = f"## {number.group(1) if number else ''}. {title.group(1).strip() if title else ''}"
        return (head + "\n\n" + "\n\n".join(paragraphs) + "\n\n===CHAPTER_META===\n"
                '{"key_points": ["拡大"], "terms_used": ["炭素繊維"], "facts_stated": []}')

    def _write(self, prompt):
        paragraphs = ["炭素繊維の市場は拡大を続けている。[SOURCE 1] 主要メーカーは増産投資を進めており、"
                      "需要の回復が背景にある。一方で原料価格の上昇が収益を圧迫する懸念も残る。[SOURCE 1]"]
        for number, title in self.figure_lines(prompt):
            if number not in self.silent:
                paragraphs.append(self.figure_paragraph(number, title))
        return ("\n\n".join(paragraphs) + "\n\n===SECTION_META===\n"
                '{"summary": "市場は拡大傾向にある。", "information_gaps": [], "confidence_level": "high"}')

    def _summary(self, prompt):
        numbers = re.findall(r"^- (\S+?): ", prompt.split("【主要な数値の候補】", 1)[-1], re.M) \
            if "【主要な数値の候補】" in prompt else []
        data = {"executive_summary": "本調査では炭素繊維市場の拡大を確認した。", "key_findings": ["市場拡大"],
                "recommendations": ["継続調査"], "overall_confidence": "high"}
        if numbers:
            data["key_number_ids"] = numbers[:3]
        return json.dumps(data, ensure_ascii=False)

    def _extract(self, prompt):
        # one claim per chunk: a sentence of the chunk that carries a
        # citation when there is one (the body parser is the citation
        # authority, so no source numbers are reported here)
        m = re.search(r"([^。\n\]]{8,}?)。?\s*\[SOURCE \d+\]", prompt)
        if m:
            return json.dumps({"claims": [{"claim": m.group(1).strip(), "importance": "important"}]},
                              ensure_ascii=False)
        return json.dumps({"claims": [{"claim": "本調査では炭素繊維市場の拡大を確認した", "importance": "minor"}]},
                          ensure_ascii=False)

    def _judge(self, prompt):
        if self.drop_on_edit is not None and not self.dropped:
            return json.dumps({"status": "unsupported", "reason": "根拠が見当たらない",
                               "supporting_source_ids": []}, ensure_ascii=False)
        ids = re.findall(r"^\[([^\]]+)\]", prompt.split("【エビデンス】")[-1], re.M)
        return json.dumps({"status": "supported", "reason": "一致", "supporting_source_ids": ids},
                          ensure_ascii=False)

    def _coverage(self, prompt):
        return json.dumps({"coverage": [{"question": i, "answered": True, "section_id": "1"}
                                        for i in range(15)]})

    def _edit(self, prompt):
        if self.drop_on_edit is None or "【対象セクション本文】\n" not in prompt:
            return "{}"
        # a section edit: the paragraph of 図<drop_on_edit> is lost
        text = prompt.split("【対象セクション本文】\n", 1)[1].split("\n\n【エビデンス】", 1)[0]
        paragraphs = text.split("\n\n")
        kept = [p for p in paragraphs if f"図{self.drop_on_edit}" not in p]
        self.dropped = True
        return "\n\n".join(kept)

    def _other(self, prompt):
        return "0.7"


@pytest.fixture(scope="module", autouse=True)
def no_web():
    """No test may reach the Web: the page / image / table fetches of the
    figure stage are stubbed and any socket to a network address fails."""
    from deep_research_tool.report import figure_table_generator as ftg

    def blocked(*a, **k):
        raise AssertionError("a test tried to reach the Web")

    real_connect = socket.socket.connect

    def guarded(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6):
            raise AssertionError(f"network connection attempted: {address!r}")
        return real_connect(self, address)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ftg.FigureTableGenerator, "_extract_html_tables", lambda self, *a, **k: [])
        mp.setattr(ftg.FigureTableGenerator, "_fetch_page_html", lambda self, url: None)
        mp.setattr(ftg.requests, "get", blocked)
        mp.setattr(socket.socket, "connect", guarded)
        yield


def build_tool(out, llm=None, search=None, **config_kwargs):
    ResearchWarnings.reset()
    defaults = dict(provider="openai", openai_api_key="sk-test", output_dir=str(out), plan_review=False,
                    auto_figures=True, report_scale="saving", output_format="markdown",
                    research_section_workers=1)
    defaults.update(config_kwargs)
    tool = DeepResearchTool.__new__(DeepResearchTool)
    tool.config = create_config(**defaults)
    tool.llm_client = llm or FigureLLM()
    tool.stage_llm_clients = {}
    tool.search_client = search or Search()
    tool.researcher = None
    tool.verifier = None
    tool.report_generator = None
    tool.deep_think_processor = None
    # the number extraction passes of the run (the LLM pass over the evidence)
    tool.extraction_passes = 0
    real = tool._extract_numerical_data

    def counted(*a, **k):
        tool.extraction_passes += 1
        return real(*a, **k)
    tool._extract_numerical_data = counted
    return tool


def run(out, llm=None, **config_kwargs):
    tool = build_tool(out, llm, **config_kwargs)
    result = tool.run(query=QUERY, requirements=REQUIREMENTS)
    return tool, result, tool.llm_client


# --------------------------------------------------------------------------
# reading the outputs
# --------------------------------------------------------------------------

def figures_dir(out):
    return Path(out) / "reports" / "figures"


def registry_of(out):
    return json.loads((figures_dir(out) / "figure_registry.json").read_text(encoding="utf-8"))


def plan_of(out):
    return json.loads((figures_dir(out) / "figure_plan.json").read_text(encoding="utf-8"))


def titles_of(out):
    """{figure id: title} of the plan's candidates."""
    return {c["id"]: c.get("title", "") for c in plan_of(out)["candidates"]}


def numbered(out, placement=None):
    """{number: (title, section, placement)} of the run's registry."""
    titles = titles_of(out)
    return {int(r["number"]): (titles.get(cid, ""), str(r.get("section", "")), r.get("placement"))
            for cid, r in registry_of(out).items()
            if r.get("number") and (placement is None or r.get("placement") == placement)}


def squeeze(text):
    return re.sub(r"\s+", "", text)


def flat_text(path):
    from deep_research_tool.report.semantic_manifest import extract_artifact_text
    text = extract_artifact_text(path)
    assert text, f"cannot read {path}"
    return squeeze(text)


def _need_japanese_pdf():
    pytest.importorskip("reportlab")
    from deep_research_tool.utils.fonts import register_japanese_font
    if not register_japanese_font():
        pytest.skip("no Japanese font for the PDF on this machine")


def assert_paragraphs_next_to_figures(flat, body):
    """Every body figure: its paragraph (図Nは…) and right after it the
    figure's title, before the next figure paragraph and before the
    appendix. Returns where the appendix starts."""
    appendix = flat.index("付録：本文で使わなかった図")
    paragraphs = sorted((flat.index(f"図{n}は"), n) for n in body)
    for i, (start, n) in enumerate(paragraphs):
        caption = flat.index(f"図{n}{squeeze(body[n][0])}", start)
        end = paragraphs[i + 1][0] if i + 1 < len(paragraphs) else appendix
        assert start < caption < end, f"図{n}: the figure is not next to its paragraph"
    return appendix


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """One saving run per (format, options), shared by the tests."""
    cache = {}

    def get(fmt="markdown", **kw):
        key = (fmt,) + tuple(sorted(kw.items()))
        if key not in cache:
            out = tmp_path_factory.mktemp(fmt)
            tool, result, llm = run(out, output_format=fmt, **kw)
            cache[key] = SimpleNamespace(out=out, tool=tool, result=result, llm=llm)
        return cache[key]
    return get


# --------------------------------------------------------------------------
# a saving run
# --------------------------------------------------------------------------

class TestSavingRun:

    def test_the_figures_are_planned_before_the_chapters_are_written(self, runs):
        r = runs("markdown")
        calls = r.llm.calls
        first_write = next(i for i, c in enumerate(calls) if c[0] == "write")
        for kind in ("pick", "numbers"):
            idx = [i for i, c in enumerate(calls) if c[0] == kind]
            assert idx and max(idx) < first_write, kind
            assert {c[1] for c in r.llm.kinds(kind)} == {"figures"}, kind
        # one pick per chapter that has candidates
        with_candidates = {c["section"] for c in plan_of(r.out)["candidates"]}
        assert with_candidates == set(CHAPTERS)
        assert r.llm.count("pick") == len(with_candidates) == r.result["figure_first"]["picks"]
        # the number extraction: one pass over the evidence, never again
        assert r.tool.extraction_passes == 1
        assert len(set(r.llm.prompts("numbers"))) == r.llm.count("numbers")
        # every writer prompt lists the figures of its chapter
        body = numbered(r.out, "body")
        listed = {n for p in r.llm.prompts("write") for n, _t in FigureLLM.figure_lines(p)}
        assert body and set(body) <= listed

    def test_files_and_records(self, runs):
        r = runs("markdown")
        sid = r.result["session_id"]
        ff = r.result["figure_first"]
        for key, path in (("figure_plan", figures_dir(r.out) / "figure_plan.json"),
                          ("figure_registry", figures_dir(r.out) / "figure_registry.json"),
                          ("claims", r.out / f"claims_{sid}.json")):
            assert path.is_file(), key
            assert r.result["saved_artifacts"][key] == str(path) == ff[key]
        assert ff["planned"] and ff["enabled"] and ff["error"] is None and ff["placement"] == "inline"
        assert ff["body_figures"] == len(numbered(r.out, "body")) >= 2
        assert ff["appendix_figures"] == len(numbered(r.out, "appendix")) >= 1
        assert plan_of(r.out)["session_id"] == sid
        assert json.loads((r.out / f"claims_{sid}.json").read_text(encoding="utf-8"))
        # the LLM calls of the "figures" stage: performance and budget records
        figure_calls = sum(1 for c in r.llm.calls if c[1] == "figures")
        perf = json.loads((r.out / f"performance_{sid}.json").read_text(encoding="utf-8"))
        assert perf["llm_calls_by_stage"]["figures"] == figure_calls == ff["llm_calls_figures"]
        assert perf["figure_first"]["picks"] == ff["picks"]
        budget = json.loads((r.out / f"budget_{sid}.json").read_text(encoding="utf-8"))
        assert budget["llm_calls"]["by_stage"]["figures"] == figure_calls
        # the run's record says how it was made (resume / revision follow it)
        session = json.loads((r.out / f"session_{sid}.json").read_text(encoding="utf-8"))
        assert session["run_config"]["figure_first"] == "on"
        assert session["run_config"]["figure_placement"] == "inline"

    def test_the_checks_pass(self, runs):
        res = runs("markdown").result
        assert res["run_status"] == "completed"
        assert res["semantic_artifact_check"] == "pass"
        assert res["semantic_manifest_hash_at_freeze"] == res["semantic_manifest_hash_at_output"]
        assert res["status"]["artifact_check"] == "pass"

    def test_markdown_paragraphs_numbering_appendix_and_summary(self, runs):
        r = runs("markdown")
        text = Path(r.result["report_path"]).read_text(encoding="utf-8")
        everything, body = numbered(r.out), numbered(r.out, "body")
        # one numbering: 1..N without a gap, every number in the report
        assert sorted(everything) == list(range(1, len(everything) + 1))
        for n, (title, _sid, _pl) in everything.items():
            assert f"**図{n}　{title}**" in text, n
        # the body figures come first, in the order of their chapters
        assert sorted(body) == list(range(1, len(body) + 1))
        assert [body[n][1] for n in sorted(body)] == sorted(body[n][1] for n in body)
        flat = squeeze(text)
        appendix = assert_paragraphs_next_to_figures(flat, body)
        # the appendix: after the last chapter; the unused figures are
        # there, and no paragraph names them
        assert flat.rindex(f"2.{CHAPTERS['2']}") < appendix
        for n, (title, _sid, _pl) in numbered(r.out, "appendix").items():
            assert flat.find(f"**図{n}{squeeze(title)}**", appendix) > appendix
            assert f"図{n}は" not in flat
        # the verified figure list (付録D) names the figures by the same
        # numbers, in number order
        listed = [int(n) for n in re.findall(r"^### 図(\d+): ", text, re.M)]
        assert listed == sorted(everything)
        for n, (title, _sid, _pl) in everything.items():
            assert f"### 図{n}: {title}" in text, n
        # the summary: the key numbers (a table) and the key figure
        summary = text[text.index("## Executive Summary"):text.index("## Table of Contents")]
        assert "### 主要な数値" in summary and "| 項目 | 値 | 出典 |" in summary
        rows = re.findall(r"^\| (?!項目|---)(.+?) \| (.+?) \| ", summary, re.M)
        assert rows and all(re.search(r"\d", v) for _k, v in rows)
        key = re.search(r"### 主要な図\s+\*\*図(\d+)　", summary)
        assert key and int(key.group(1)) in body

    @pytest.mark.parametrize("fmt", ["html", "pdf", "docx"])
    def test_every_format_has_the_same_numbers_and_the_paragraphs(self, runs, fmt):
        if fmt == "pdf":
            _need_japanese_pdf()
        md, r = runs("markdown"), runs(fmt)
        assert r.result["run_status"] == "completed"
        assert r.result["semantic_artifact_check"] == "pass"
        # the same figures under the same numbers as the Markdown report
        assert numbered(r.out) == numbered(md.out)
        body = numbered(r.out, "body")
        path = Path(r.result["report_path"])
        assert path.suffix == {"html": ".html", "pdf": ".pdf", "docx": ".docx"}[fmt]
        flat = flat_text(path)
        appendix = assert_paragraphs_next_to_figures(flat, body)
        for n, (title, _sid, _pl) in numbered(r.out, "appendix").items():
            assert flat.find(f"図{n}{squeeze(title)}", appendix) > appendix, n
        assert "主要な数値" in flat and "主要な図" in flat
        if fmt == "html":
            html = path.read_text(encoding="utf-8")
            for n in body:
                assert f'<a class="fig-ref" href="#fig-{n}">図{n}</a>' in html, n
                assert f'id="fig-{n}"' in html, n
        if fmt == "docx":
            docx = pytest.importorskip("docx")
            paragraphs = [p.text for p in docx.Document(str(path)).paragraphs]
            for n in body:
                ref = next(i for i, t in enumerate(paragraphs) if t.startswith(f"図{n}は"))
                caption = next(i for i, t in enumerate(paragraphs)
                               if i > ref and t.startswith(f"図{n}　"))
                assert not any(re.match(r"^図\d+は", t) for t in paragraphs[ref + 1:caption]), n

    def test_page_top_pdf(self, runs):
        _need_japanese_pdf()
        pymupdf = pytest.importorskip("pymupdf")
        r = runs("pdf", figure_placement="page_top")
        assert r.result["figure_first"]["placement"] == "page_top"
        assert r.result["semantic_artifact_check"] == "pass"
        body = numbered(r.out, "body")
        pages = []
        with pymupdf.open(r.result["report_path"]) as doc:
            for page in doc:
                lines = []
                for block in page.get_text("dict")["blocks"]:
                    for line in block.get("lines", []):
                        text = "".join(span["text"] for span in line["spans"]).strip()
                        if text:
                            lines.append((line["bbox"][1], text))
                pages.append((page.rect.height, sorted(lines), len(page.get_image_info())))
        summary = r.tool.researcher.get_session().section_contents["_executive_summary"]
        key = int(registry_of(r.out)[summary["key_figure_id"]]["number"])
        for n, (title, _sid, _pl) in body.items():
            # the figure's title: at the top of its page, above the text
            # (the key figure is printed for the summary too, first)
            found = [(i, y) for i, (_h, lines, _img) in enumerate(pages)
                     for y, t in lines if re.match(rf"^図\s*{n}[\s　]", t) and title[:4] in t]
            assert len(found) == (2 if n == key else 1), (n, found)
            if n == key:
                # the summary's heading stays with its figure
                head = next(i for i, (_h, lines, _img) in enumerate(pages)
                            if any(t == "主要な図" for _y, t in lines))
                assert head == found[0][0], (head, found)
            page, y = found[-1]
            height, lines, images = pages[page]
            assert images >= 1 and y < 0.35 * height, (n, y, height)
            assert not [t for by, t in lines if by < y and t.startswith("炭素繊維の市場は")], n
            # its paragraph: on that page or on the page before
            ref = next(i for i, (_h, lines, _img) in enumerate(pages)
                       if any(t.startswith(f"図{n}は") for _y, t in lines))
            assert 0 <= page - ref <= 1, (n, page, ref)


# --------------------------------------------------------------------------
# the check before the freeze
# --------------------------------------------------------------------------

def test_a_figure_whose_paragraph_the_verification_removed_moves_to_the_appendix(tmp_path):
    tool, result, llm = run(tmp_path, FigureLLM(drop_on_edit=2))
    assert llm.dropped
    reg = numbered(tmp_path)
    assert reg[2][2] == "appendix" and reg[1][2] == "body"     # the number stays, the place changes
    demoted = result["figure_first"]["demoted"]
    assert [(d["section"], d["at"]) for d in demoted] == [("2", "verify")]
    assert "図2" in demoted[0]["reason"]
    # the section edits were told to keep the figure references
    section_edits = [p for p in llm.prompts("edit") if "【対象セクション本文】" in p]
    assert section_edits and all(KEEP_LINE in p for p in section_edits)
    text = Path(result["report_path"]).read_text(encoding="utf-8")
    appendix = text.index("付録：本文で使わなかった図")
    assert "図2は" not in text and text.index("**図2　") > appendix
    assert "図1は" in text and text.index("**図1　", text.index("図1は")) < appendix
    assert result["semantic_artifact_check"] == "pass" and result["run_status"] == "completed"


@pytest.mark.parametrize("version, fmt", [("v2", "markdown"), ("v3", "docx")])
def test_the_v2_and_v3_writers_get_the_brief_and_keep_the_numbers(runs, version, fmt):
    md, r = runs("markdown"), runs(fmt, report_generator_version=version)
    assert r.result["run_status"] == "completed" and r.result["semantic_artifact_check"] == "pass"
    # the chapters are written again from their sources: each prompt
    # lists the chapter's figures, the same numbers as the V1 report
    chapter_prompts = r.llm.prompts("chapter")
    assert chapter_prompts and all("【図のルール】" in p for p in chapter_prompts)
    assert numbered(r.out) == numbered(md.out)
    body = numbered(r.out, "body")
    assert r.result["figure_first"]["demoted"] == []
    flat = flat_text(r.result["report_path"])
    assert_paragraphs_next_to_figures(flat, body)
    assert "主要な数値" in flat


def test_the_report_wide_chart_limit_keeps_the_best_scored_charts_in_the_text(tmp_path):
    tool, result, llm = run(tmp_path, chart_max_total=1)
    plan = plan_of(tmp_path)
    score = {c["id"]: float(c.get("score") or 0) for c in plan["candidates"]}
    reg = registry_of(tmp_path)
    body = [cid for cid, r in reg.items() if r["placement"] == "body"]
    capped = [d for d in result["figure_first"]["demoted"] if d["at"] == "total_cap"]
    assert len(body) == 1 and len(capped) >= 1
    assert all(score[body[0]] >= score[d["id"]] for d in capped)
    assert all("チャート上限（1件）" in d["reason"] for d in capped)
    for d in capped:                         # an appendix figure the writer was never given
        assert reg[d["id"]]["placement"] == "appendix"
        number = reg[d["id"]]["number"]
        assert not any(n == number for p in llm.prompts("write") for n, _t in FigureLLM.figure_lines(p))
    assert result["semantic_artifact_check"] == "pass"


# --------------------------------------------------------------------------
# resume after the research phase
# --------------------------------------------------------------------------

def test_resume_after_the_research_phase_neither_researches_nor_plans_again(tmp_path):
    from deep_research_tool.utils.cancellation import RunCancelled
    tool = build_tool(tmp_path)
    cancel = threading.Event()

    def progress(message, pct):
        if str(message).startswith("Writing:"):
            cancel.set()
    with pytest.raises(RunCancelled):
        tool.run(query=QUERY, requirements=REQUIREMENTS, progress_callback=progress, cancel_event=cancel)
    sid = tool.partial_session_id
    progress_ = tool.partial_research
    assert progress_["researched"] == ["1", "2"] and progress_["written"] == []
    assert progress_["figures_planned"] and progress_["unwritten"] and progress_["message"]
    session_path = tmp_path / f"session_{sid}.json"
    assert session_path.is_file() and (tmp_path / f"claims_{sid}.json").is_file()
    plan_before = plan_of(tmp_path)
    body_before = numbered(tmp_path, "body")
    assert body_before and (figures_dir(tmp_path) / "numerical_data.json").is_file()

    search = Search()
    tool2 = build_tool(tmp_path, FigureLLM(), search)
    result = tool2.run(query=QUERY, requirements=REQUIREMENTS, resume_from=str(session_path))
    llm = tool2.llm_client
    assert search.searched == [] and search.fetched == []
    assert llm.count("pick") == 0 and llm.count("numbers") == 0 and tool2.extraction_passes == 0
    assert llm.count("write") == 2
    # the plan is the one of the interrupted run, the numbers stay
    plan_after = plan_of(tmp_path)
    for key in ("candidates", "sections", "section_order"):
        assert plan_after[key] == plan_before[key], key
    assert [c.get("chosen") for c in plan_after["chapters"]] == \
        [c.get("chosen") for c in plan_before["chapters"]]
    assert numbered(tmp_path, "body") == body_before
    text = Path(result["report_path"]).read_text(encoding="utf-8")
    for n, (title, _sid, _pl) in body_before.items():
        assert f"図{n}は{title}" in text and f"**図{n}　{title}**" in text
    # the numbers of the interrupted attempt feed the summary tables
    assert "本章の主要数値" in text
    assert result["run_status"] == "completed" and result["semantic_artifact_check"] == "pass"


# --------------------------------------------------------------------------
# revision
# --------------------------------------------------------------------------

def test_a_revision_keeps_the_figure_numbers_of_the_kept_chapters(tmp_path):
    _tool, parent, _llm = run(tmp_path)
    parent_reg = registry_of(tmp_path)
    kept = {cid: r for cid, r in parent_reg.items()
            if r["placement"] == "body" and str(r["section"]) == "1"}
    assert kept
    top = max(int(r["number"]) for r in parent_reg.values())

    tool = build_tool(tmp_path)
    child = tool.revise_report(parent_session_path=parent["saved_artifacts"]["session"],
                               feedback="第2章を地域別に詳しく", mode="revise")
    llm = tool.llm_client
    reg = registry_of(tmp_path)
    for cid, r in kept.items():                          # same figure, same number
        assert reg[cid]["number"] == r["number"] and reg[cid]["placement"] == "body"
    new_body = [r for r in reg.values() if r["placement"] == "body" and str(r["section"]) == "2"]
    assert new_body and all(int(r["number"]) > top for r in new_body)
    # only the revised chapter is picked
    assert llm.count("pick") == 1 and child["figure_first"]["picks"] == 1
    text = Path(child["report_path"]).read_text(encoding="utf-8")
    titles = titles_of(tmp_path)
    for cid, r in kept.items():
        assert f"**図{r['number']}　{titles[cid]}**" in text
    assert child["run_status"] == "completed" and child["semantic_artifact_check"] == "pass"


def test_a_revision_of_a_report_without_a_plan_does_not_plan(tmp_path):
    _tool, parent, _llm = run(tmp_path, figure_first="off")
    tool = build_tool(tmp_path)                          # this request: auto (= on for saving)
    child = tool.revise_report(parent_session_path=parent["saved_artifacts"]["session"],
                               feedback="第2章を地域別に詳しく", mode="revise")
    assert "figure_first" not in child and tool.llm_client.count("pick") == 0
    assert not (figures_dir(tmp_path) / "figure_plan.json").exists()


# --------------------------------------------------------------------------
# verify-only of a figure-first report
# --------------------------------------------------------------------------

def test_verify_only_of_a_figure_first_report_keeps_the_references(tmp_path):
    _tool, parent, _llm = run(tmp_path)
    plan = (figures_dir(tmp_path) / "figure_plan.json").read_bytes()
    tool = build_tool(tmp_path, FigureLLM(drop_on_edit=99))     # every claim unsupported once
    result = tool.verify_report(session_path=parent["saved_artifacts"]["session"])
    llm = tool.llm_client
    assert llm.count("pick") == 0 and llm.count("write") == 0 and tool.figure_first is None
    assert "figure_first" not in result
    section_edits = [p for p in llm.prompts("edit") if "【対象セクション本文】" in p]
    assert section_edits and all(KEEP_LINE in p for p in section_edits)
    assert (figures_dir(tmp_path) / "figure_plan.json").read_bytes() == plan


# --------------------------------------------------------------------------
# off / pro: the run without the coordinator
# --------------------------------------------------------------------------

# sha256 of a run WITHOUT a coordinator, recorded on d297ea4 (before figure
# first existed) with these fakes: the sorted LLM calls (kind, stage,
# prompt, system prompt), the sequence of (kind, stage) of the calls and
# the files the run wrote. The output folder, dates and hex ids (session
# ids) are normalized.
GOLDEN_CLASSIC = {
    "saving": {"prompts": "577aa07d042cf722e9bbcef73d11b961c4983ddfee4d18002e1f3c831bb5b0b3",
               "sequence": "fa1858563797a6a0b2e97d6d443c450947b8110887f73c38f6e9413d11b8e1da",
               "files": "31d124d791bb75d5f642f97692ee4912b2ab16a7cf59465f09c820070e50057e"},
    "pro": {"prompts": "cb8894c8b5af51f21e38175f4043ad6d4751c35df97fe52f12983ed272e9e522",
            "sequence": "298d9f53f5ddbd3f978c17a3a531d95e2c152055b6b63bb7987db23743713a16",
            "files": "0bea1b34a67f7006e13c6e906cb174fa59800845254f1e7ba0d73cf303b1fce9"},
}


def normalized(text, out):
    text = text.replace(str(out), "<OUT>")
    text = re.sub(r"\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?", "<DATE>", text)
    text = re.sub(r"\d{4}年\d{1,2}月\d{1,2}日", "<DATE>", text)
    return re.sub(r"[0-9a-f]{8,}", "<ID>", text)


def classic_digests(llm, out):
    """(digests, files) of a run: see GOLDEN_CLASSIC."""
    calls = sorted(normalized("\x01".join((c[0], str(c[1]), c[2], c[3])), out) for c in llm.calls)
    sequence = [f"{c[0]}/{c[1]}" for c in llm.calls]
    files = sorted(normalized(p.relative_to(out).as_posix(), out) for p in Path(out).rglob("*") if p.is_file())

    def digest(items):
        return hashlib.sha256("\n\x00".join(items).encode("utf-8")).hexdigest()
    return {"prompts": digest(calls), "sequence": digest(sequence), "files": digest(files)}, files


@pytest.mark.parametrize("scale, setting", [("saving", "off"), ("pro", "auto")])
def test_off_and_pro_run_without_the_coordinator(tmp_path, monkeypatch, scale, setting):
    from deep_research_tool.figure_first import FigureFirst
    from deep_research_tool.research.researcher import Researcher

    def never(*a, **k):
        raise AssertionError("the figure-first path was entered")
    monkeypatch.setattr(FigureFirst, "__init__", never)
    monkeypatch.setattr(Researcher, "_conduct_two_phase_loop", never)
    tool, result, llm = run(tmp_path, report_scale=scale, figure_first=setting,
                            parallel_max_workers=1)
    assert result["run_status"] == "completed" and tool.figure_first is None
    sid = result["session_id"]
    # nothing of figure first: no files, no keys, no figure block, no pick
    assert not (figures_dir(tmp_path) / "figure_plan.json").exists()
    assert not (figures_dir(tmp_path) / "figure_registry.json").exists()
    assert not list(tmp_path.glob("claims_*.json"))
    assert "figure_first" not in result
    for key in ("figure_plan", "figure_registry", "claims"):
        assert key not in result["saved_artifacts"]
    perf = json.loads((tmp_path / f"performance_{sid}.json").read_text(encoding="utf-8"))
    assert "figure_first" not in perf and "llm_calls_by_stage" not in perf
    session = json.loads((tmp_path / f"session_{sid}.json").read_text(encoding="utf-8"))
    assert "figure_first" not in session["run_config"] and "figure_placement" not in session["run_config"]
    assert llm.count("pick") == 0
    assert not any("【この章の図】" in c[2] for c in llm.calls)
    # the classic order: the numbers are extracted after the chapters
    first_numbers = next(i for i, c in enumerate(llm.calls) if c[0] == "numbers")
    assert max(i for i, c in enumerate(llm.calls) if c[0] == "write") < first_numbers
    # the prompts, the call sequence and the files of the run before
    # figure first existed
    digests, files = classic_digests(llm, tmp_path)
    assert digests == GOLDEN_CLASSIC[scale], files


# --------------------------------------------------------------------------
# a cancel at an awkward moment, a revision run twice or resumed on its
# own, the re-output of a partly written report
# --------------------------------------------------------------------------

class CancelOn(FigureLLM):
    """The user cancels when the first call of ``kind`` starts; from then
    on every call raises RunCancelled (the real client checks the cancel
    event before each call)."""

    def __init__(self, kind, event, **kw):
        super().__init__(**kw)
        self.cancel_kind, self.event = kind, event

    def generate(self, prompt, system_prompt=None, **kwargs):
        from deep_research_tool.utils.cancellation import RunCancelled
        if self.kind_of(prompt, system_prompt or "") == self.cancel_kind:
            self.event.set()
        if self.event.is_set():
            raise RunCancelled("cancelled by user")
        return super().generate(prompt, system_prompt=system_prompt, **kwargs)


def cancel_at(message_start):
    """(event, progress callback) that cancels at the first progress
    message starting with ``message_start``."""
    event = threading.Event()

    def progress(message, pct):
        if str(message).startswith(message_start):
            event.set()
    return event, progress


def test_a_cancel_during_the_number_extraction_saves_no_plan(tmp_path):
    from deep_research_tool.utils.cancellation import RunCancelled
    event = threading.Event()
    tool = build_tool(tmp_path, CancelOn("numbers", event))
    with pytest.raises(RunCancelled):
        tool.run(query=QUERY, requirements=REQUIREMENTS, cancel_event=event)
    # the extraction the cancel cut short is neither the plan nor the numbers
    assert not (figures_dir(tmp_path) / "figure_plan.json").exists()
    assert not (figures_dir(tmp_path) / "numerical_data.json").exists()
    assert tool.partial_research["researched"] == ["1", "2"]

    tool2 = build_tool(tmp_path)
    result = tool2.run(query=QUERY, requirements=REQUIREMENTS,
                       resume_from=str(tmp_path / f"session_{tool.partial_session_id}.json"))
    llm = tool2.llm_client
    assert tool2.extraction_passes == 1 and llm.count("numbers") > 0 and llm.count("pick") == 2
    body = numbered(tmp_path, "body")
    assert {s for _t, s, _p in body.values()} == {"1", "2"}
    assert result["run_status"] == "completed" and result["semantic_artifact_check"] == "pass"


@pytest.mark.parametrize("scale, setting", [("saving", "off"), ("pro", "auto")])
def test_a_cancel_without_figure_first_reports_no_research_progress(tmp_path, scale, setting):
    from deep_research_tool.utils.cancellation import RunCancelled
    tool = build_tool(tmp_path, report_scale=scale, figure_first=setting)
    event = threading.Event()

    def progress(message, pct):
        if pct and pct > 30:
            event.set()
    with pytest.raises(RunCancelled):
        tool.run(query=QUERY, requirements=REQUIREMENTS, progress_callback=progress, cancel_event=event)
    # as before figure first: the Web UI's job result gets no new key
    assert tool.figure_first is None and tool.partial_research is None


def test_a_cancel_in_the_research_phase_says_what_a_resume_researches(tmp_path):
    from deep_research_tool.utils.cancellation import RunCancelled
    event, progress = cancel_at("Researching: 2")
    tool = build_tool(tmp_path)
    with pytest.raises(RunCancelled):
        tool.run(query=QUERY, requirements=REQUIREMENTS, progress_callback=progress, cancel_event=event)
    progress_ = tool.partial_research
    assert progress_["researched"] == ["1"] and progress_["pending"] == ["2"] and progress_["unwritten"]
    assert "残りの1章を調べてから本文の執筆に進みます" in progress_["message"]
    assert "調べ直さずに本文の執筆から続けます" not in progress_["message"]
    search = Search()
    tool2 = build_tool(tmp_path, FigureLLM(), search)
    tool2.run(query=QUERY, requirements=REQUIREMENTS,
              resume_from=str(tmp_path / f"session_{tool.partial_session_id}.json"))
    assert search.searched                                   # chapter 2 is researched on resume


def test_a_second_revision_of_the_same_report_keeps_the_numbers_again(tmp_path):
    _tool, parent, _llm = run(tmp_path)
    parent_reg = registry_of(tmp_path)
    titles = titles_of(tmp_path)
    kept = {cid: r for cid, r in parent_reg.items()
            if r["placement"] == "body" and str(r["section"]) == "1"}
    assert kept
    # the parent's plan has a copy under its session id
    assert (figures_dir(tmp_path) / f"figure_plan_{parent['session_id']}.json").is_file()
    for feedback in ("第2章を地域別に詳しく", "第2章をもっと詳しく"):
        # both revisions write into the parent's folder
        tool = build_tool(tmp_path)
        child = tool.revise_report(parent_session_path=parent["saved_artifacts"]["session"],
                                   feedback=feedback, mode="revise")
        assert child["figure_first"]["picks"] == 1 and tool.llm_client.count("pick") == 1
        reg = registry_of(tmp_path)
        text = Path(child["report_path"]).read_text(encoding="utf-8")
        for cid, r in kept.items():
            assert reg[cid]["number"] == r["number"] and reg[cid]["placement"] == "body"
            assert f"**図{r['number']}　{titles[cid]}**" in text
        assert child["run_status"] == "completed" and child["semantic_artifact_check"] == "pass"


@pytest.mark.parametrize("message", ["Researching: 2", "Planning figures"])
def test_a_revision_resumed_on_its_own_keeps_the_kept_figures(tmp_path, message):
    from deep_research_tool.utils.cancellation import RunCancelled
    _tool, parent, _llm = run(tmp_path)
    parent_reg = registry_of(tmp_path)
    titles = titles_of(tmp_path)
    kept = {cid: r for cid, r in parent_reg.items()
            if r["placement"] == "body" and str(r["section"]) == "1"}
    top = max(int(r["number"]) for r in parent_reg.values())
    event, progress = cancel_at(message)
    tool = build_tool(tmp_path)
    with pytest.raises(RunCancelled):
        tool.revise_report(parent_session_path=parent["saved_artifacts"]["session"],
                           feedback="第2章を地域別に詳しく", mode="revise",
                           progress_callback=progress, cancel_event=event)
    session_path = tmp_path / f"session_{tool.partial_session_id}.json"
    saved = json.loads(session_path.read_text(encoding="utf-8"))
    assert saved["run_config"]["figure_parent"]["kept"] == ["1"]
    # resumed as the history's 中断箇所から再開 does with a session path
    tool2 = build_tool(tmp_path)
    result = tool2.run(query=QUERY, requirements=REQUIREMENTS, resume_from=str(session_path))
    reg = registry_of(tmp_path)
    text = Path(result["report_path"]).read_text(encoding="utf-8")
    for cid, r in kept.items():
        assert reg[cid]["number"] == r["number"] and reg[cid]["placement"] == "body"
        assert text.count(f"図{r['number']}は") == 1 and f"**図{r['number']}　{titles[cid]}**" in text
    new_body = [r for r in reg.values() if r["placement"] == "body" and str(r["section"]) == "2"]
    assert new_body and all(int(r["number"]) > top for r in new_body)
    assert tool2.llm_client.count("pick") == 1
    assert result["run_status"] == "completed" and result["semantic_artifact_check"] == "pass"


def test_a_partly_written_report_is_re_output_with_its_missing_chapters_named(tmp_path):
    from deep_research_tool.main import regenerate_from_session
    from deep_research_tool.utils.cancellation import RunCancelled
    from deep_research_tool.webui.server import JobManager, ResearchJob
    tool = build_tool(tmp_path)
    event = threading.Event()
    writing = []

    def progress(message, pct):
        if str(message).startswith("Writing:"):
            writing.append(message)
            if len(writing) >= 2:
                event.set()
    with pytest.raises(RunCancelled):
        tool.run(query=QUERY, requirements=REQUIREMENTS, progress_callback=progress, cancel_event=event)
    session_path = tmp_path / f"session_{tool.partial_session_id}.json"
    out = regenerate_from_session(str(session_path), output_format="markdown", mode="full")
    assert out["chapters"] == ["1"] and out["unwritten_sections"] == ["2"] and out["note"]
    assert out["status"]["process"] == "partial"
    text = Path(out["report_path"]).read_text(encoding="utf-8")
    chapter2 = text[text.index("## 2. 出荷量の動向"):]
    assert chapter2.split("\n")[1] == "（この章は本文がまだ書かれていません。「中断箇所から再開」すると執筆されます。）"

    # the Web UI's 再出力 job says so: a warning, the note, the message
    manager = JobManager.__new__(JobManager)
    manager.record = lambda *a, **k: None
    manager._pump_queue = lambda: None
    job = ResearchJob("job-r", "再出力", params={})
    manager._run(job, {"regenerate": {"session_path": str(session_path), "output_format": "markdown",
                                      "mode": "full"}, "output_dir": str(tmp_path)})
    assert job.state == "completed"
    assert job.result["unwritten_sections"] == ["2"] and job.result["note"] == out["note"]
    assert job.result["status"]["process"] == "partial"
    assert any("未執筆: 第2章" in w["message"] for w in job.result["warnings"])
    assert "一部の章のみ" in job.message
