"""
Figure first, end to end through ``DeepResearchTool.run`` (stage B wiring).

A saving-scale run with the real Researcher, the real figure planning,
the real renderers and the real finalization loop; only the LLM and the
Web are fakes (rule based, counted per stage).

- the figures are planned before the chapters are written; every figure
  that stays in the body has a paragraph that names it (図N), in every
  format, with one numbering
- unused figures go to the appendix; a figure whose paragraph disappears
  is moved there by the check before the freeze
- the summary shows the key numbers and the key figure
- figure_plan.json / figure_registry.json / claims_<session>.json exist
- LLM calls: one pick per chapter that has candidates, number extraction
  once
- resume after the research phase, and a revision, keep the numbers
- figure_first off, and the pro scale, write none of this

No test contacts an LLM server or the Web.
"""

import json
import re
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

PLAN_JSON = json.dumps({
    "title": "炭素繊維市場の調査レポート",
    "summary": "国内炭素繊維市場の概観",
    "table_of_contents": [
        {"section": "1", "title": "売上高の推移", "description": "主要メーカーの売上高の推移",
         "subsections": []},
        {"section": "2", "title": "出荷量の動向", "description": "地域別の出荷量の動向",
         "subsections": []},
    ],
    "search_queries": ["炭素繊維 売上高 推移", "炭素繊維 出荷量 地域"],
    "key_terms": ["炭素繊維"],
    "suggested_sources": [],
    "methodology_notes": "",
    "estimated_complexity": "low",
}, ensure_ascii=False)

SALES_TEXT = "".join(
    f"{name}の売上高は" + "、".join(f"{y}年に{v}億円" for y, v in zip(YEARS, values)) + "であった。"
    for name, values in SALES.items())
SHIPMENT_TEXT = "".join(
    f"{name}の出荷量は" + "、".join(f"{y}年に{v}千トン" for y, v in zip(YEARS, values)) + "であった。"
    for name, values in SHIPMENTS.items())
FILLER = "本章では市場の構造と需要の動向について、集めた根拠に基づいて順に述べる。"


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
    as (kind, stage label, prompt, system prompt)."""

    model = "fake"
    VERIFY = {
        "extract": ("検証が必要な事実主張", "Extract factual claims"),
        "judge": ("次の主張を、提示されたエビデンス", "Verify the claim using ONLY"),
        "coverage": ("実質的に回答しているか", "SUBSTANTIVELY ANSWERS"),
        "edit": ("あなたはレポート編集者です", "You are a report editor."),
    }

    def __init__(self, picks=2, silent=(), drop_on_edit=False):
        self.calls = []
        self.picks = picks              # figures chosen per chapter
        self.silent = set(silent)       # figure numbers the writer never names
        self.drop_on_edit = drop_on_edit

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
        self.calls.append((kind, current_llm_stage(), prompt, system_prompt or ""))
        return Mock(content=getattr(self, "_" + kind)(prompt))

    # -- answers -------------------------------------------------------
    def _plan(self, prompt):
        return PLAN_JSON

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

    def figure_paragraph(self, number, title):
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
        ids = re.findall(r"^\[([^\]]+)\]", prompt.split("【エビデンス】")[-1], re.M)
        return json.dumps({"status": "supported", "reason": "一致", "supporting_source_ids": ids},
                          ensure_ascii=False)

    def _coverage(self, prompt):
        return json.dumps({"coverage": [{"question": i, "answered": True, "section_id": "1"}
                                        for i in range(15)]})

    def _edit(self, prompt):
        return "{}"

    def _other(self, prompt):
        return "0.7"


@pytest.fixture(autouse=True)
def no_web(monkeypatch):
    """The table stage reads HTML tables from the source URLs; no test
    may reach the Web."""
    from deep_research_tool.report.figure_table_generator import FigureTableGenerator
    monkeypatch.setattr(FigureTableGenerator, "_extract_html_tables", lambda self, *a, **k: [])


def build_tool(out, llm=None, search=None, **config_kwargs):
    ResearchWarnings.reset()
    defaults = dict(provider="openai", openai_api_key="sk-test", output_dir=str(out), plan_review=False,
                    auto_figures=True, report_scale="saving", output_format="markdown")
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
    return tool


def run(out, llm=None, **config_kwargs):
    tool = build_tool(out, llm, **config_kwargs)
    result = tool.run(query=QUERY, requirements=REQUIREMENTS)
    return tool, result, tool.llm_client
