"""
The 考察 chapter (insight/chapter.py, insight/labels.py): the fixed
Markdown of the stage C design §8.2 (golden ja / en), validate_layers
(§8.3, one negative case per rule), the size cap, the headings the
finalizer must not take for reference or limitation blocks, the section
key, and the text surviving the renderers' normalisation. No LLM, no Web:
hand-made records over the calculations of insight.calc / crosscheck.
"""

import copy
import re

import pytest

from deep_research_tool.insight import calc as C
from deep_research_tool.insight import crosscheck as X
from deep_research_tool.insight.chapter import (FIGURE_REF, chapter_heading, insight_section_key,
                                                render_insight_chapter, validate_layers)
from deep_research_tool.insight.checker import new_check
from deep_research_tool.insight.labels import (CONTINUATIONS, HEADINGS, INTRO, LABELS, clean_inline,
                                               lens_display)
from deep_research_tool.insight.models import VERDICT_LABEL
from deep_research_tool.tests.test_insight_crosscheck import F, GOV, NEWS, YEAR

NEWS2 = "https://news.example.org/b-revised"
POLICY = "https://www.mlit.go.jp/policy/charging"
WEB1 = "https://research.example.org/charging"
WEB2 = "https://research.example.org/forecasts"

TEXT = {
    "ja": {
        "sales": "国内EV販売台数", "sales_unit": "万台", "company": "B社", "revenue": "売上高", "rev_unit": "億円",
        "titles": {GOV: "EV販売の統計", NEWS: "B社 決算速報", NEWS2: "B社 決算の修正"},
        "statement": "政府は2025年度に充電設備の補助金を縮小する方針である", "policy_title": "充電設備の整備方針",
        "web1": "充電インフラ調査", "web2": "長期見通しの達成度",
        "h": [
            ("充電設備の整備の遅れが2027年以降の伸びを抑えるのではないか", "充電設備 整備計画 進捗",
             "見通しの伸びは前提より低くなる", "充電設備の整備が販売の伸びを上回っているという記述",
             "充電設備の設置数は販売台数の伸びを上回るペースで増えている"),
            ("長期の見通しは実績より楽観的になりやすく、見通しの値は下方修正されるのではないか",
             "長期見通し 下方修正 傾向", "見通しの値が下がる", "長期見通しがおおむね達成されているという統計",
             "業界の長期見通しは実績より楽観的になりやすく、下方修正される例が多い"),
            ("補助金の縮小が購入の前倒しを生み、2025年の販売を一時的に押し上げるのではないか",
             "補助金 縮小 駆け込み", "", "", ""),
            ("初期の購入者層が一巡すると、伸び率が鈍る時期が来るのではないか", "初期 購入者 一巡", "", "", ""),
            ("電池の価格の下落が普及を早めるのではないか", "電池 価格", "", "", ""),
            ("競合の参入でシェアが下がるのではないか", "競合 参入", "", "", ""),
        ],
    },
    "en": {
        "sales": "EV sales in Japan", "sales_unit": "thousand units", "company": "Company B", "revenue": "revenue",
        "rev_unit": "USD million",
        "titles": {GOV: "EV sales statistics", NEWS: "Company B results", NEWS2: "Company B restated results"},
        "statement": "The government plans to cut subsidies for charging stations in fiscal 2025",
        "policy_title": "Charging station policy", "web1": "Charging infrastructure survey",
        "web2": "How long-term outlooks fare",
        "h": [
            ("Slow charging station build-out may hold back growth after 2027", "charging stations build-out",
             "growth falls short of the outlook", "charging stations grow faster than sales",
             "The number of charging stations is growing faster than EV sales"),
            ("Long-term outlooks tend to be optimistic, so the outlook value may be revised down",
             "long-term outlook revisions", "the outlook value falls", "long-term outlooks are mostly met",
             "Long-term industry outlooks tend to be optimistic and are often revised down"),
            ("The subsidy cut may pull purchases forward and lift sales in 2025 for a while",
             "subsidy cut pull forward", "", "", ""),
            ("Growth may slow once the early adopters have all bought", "early adopters saturation", "", "", ""),
            ("Cheaper batteries may speed up adoption", "battery prices", "", "", ""),
            ("New entrants may lower the share", "new entrants share", "", "", ""),
        ],
    },
}


def golden_record(language="ja", scale="pro"):
    """A record as the runner leaves it: calculations of insight.calc /
    crosscheck over five facts and one statement, and six hypotheses
    (supported, refuted, two unconfirmed, one not selected, one rejected)."""
    t = TEXT[language]
    facts = [
        F("f001", "", t["sales"], 2020, 6.1 if language == "ja" else 61, t["sales_unit"], importance=0.8),
        F("f002", "", t["sales"], 2024, 12.0 if language == "ja" else 120, t["sales_unit"], importance=0.8),
        F("f003", "", t["sales"], 2030, 60.0 if language == "ja" else 600, t["sales_unit"], forecast=True,
          importance=0.8),
        F("f004", t["company"], t["revenue"], 2023, 120, t["rev_unit"], url=NEWS, sections=("2",),
          published="2023-05-01"),
        F("f005", t["company"], t["revenue"], 2023, 150, t["rev_unit"], url=NEWS2, sections=("4",),
          published="2024-02-01"),
    ]
    for f in facts:
        f["title"] = t["titles"][f["url"]]
    statements = [{"id": "c0001", "layer": "fact", "text": t["statement"], "sections": ["3"], "urls": [POLICY],
                   "evidence_ids": ["e-c0001"], "importance": 0.9,
                   "source": {"evidence_id": "e-c0001", "url": POLICY, "title": t["policy_title"]}}]
    calcs, findings, refusals = C.compute(facts, current_year=YEAR)
    extra, more = X.cross_check(facts, statements, [], calcs, body_texts={}, current_year=YEAR)
    calcs = calcs + extra
    findings = X.rank_findings(findings + more, facts, body_texts={})
    by_kind = {}
    for x in findings:
        by_kind.setdefault(x["kind"], []).append(x["id"])
    forecast_growth = next(x["id"] for x in findings if x["kind"] == "growth"
                           and any(facts[2]["id"] in c["inputs"] for c in calcs if c["id"] in x["calcs"]))
    discrepancy = by_kind["discrepancy"][0]

    def hyp(i, hid, lens, *, rank, status="selected", verdict=None, reason=None, pages=(), searched=True,
            because=(), quote_page=None, effect="breaks_premise"):
        statement, query, if_true, disconfirm, quote = t["h"][i]
        h = {"id": hid, "layer": "hypothesis", "lens": lens, "statement": statement, "because": list(because),
             "if_true": if_true, "disconfirm": disconfirm, "query": query, "effect": effect,
             "status": status, "rank": rank, "reject_reason": None, "check": None,
             "scores": {"total": round(1.0 - 0.1 * (rank or 9), 4)}}
        if verdict:
            ck = new_check(language, query)
            ck.update({"verdict": verdict, "label": VERDICT_LABEL[language][verdict], "reason": reason,
                       "searched": searched, "pages": [dict(p) for p in pages], "judged": bool(pages),
                       "fetches": sum(1 for p in pages if p["origin"] == "search")})
            if quote_page:
                ck["quote"] = {"pid": quote_page["pid"], "text": quote, "evidence_id": quote_page["evidence_id"],
                               "url": quote_page["url"], "title": quote_page["title"]}
            h["check"] = ck
        return h

    page1 = {"pid": "P1", "origin": "search", "url": WEB1, "title": t["web1"], "evidence_id": "e-w1",
             "span_chars": 900}
    page2 = {"pid": "P2", "origin": "locker", "url": POLICY, "title": t["policy_title"], "evidence_id": "e-c0001",
             "span_chars": 400}
    page3 = {"pid": "P1", "origin": "search", "url": WEB2, "title": t["web2"], "evidence_id": "e-w2",
             "span_chars": 700}
    hyps = [
        hyp(0, "h01", "engineering", rank=1, verdict="refuted", reason="quote_verified", pages=[page1, page2],
            because=[forecast_growth, "c0001"], quote_page=page1),
        hyp(1, "h02", "base_rate", rank=2, verdict="supported", reason="quote_verified", pages=[page3],
            because=[forecast_growth], quote_page=page3, effect="reverses"),
        hyp(2, "h03", "regulation", rank=3, verdict="unconfirmed", reason="insufficient", pages=[page2],
            searched=False, because=["c0001"], effect="shifts_number"),
        hyp(3, "h04", "history", rank=4, verdict="unconfirmed", reason="deadline", searched=False,
            because=[discrepancy]),
        hyp(4, "h05", "economics", rank=None, status="not_selected", because=["c0001"]),
        hyp(5, "h06", "competition", rank=None, status="rejected", because=[]),
    ]
    hyps[5]["reject_reason"] = "no_basis"
    runs = [{"lens": lens, "reason": "", "status": "ok", "parsed": 1, "kept": 1, "dropped": [], "seconds": 1.0,
             "error": None} for lens in ("engineering", "base_rate", "regulation", "history", "economics",
                                         "competition")]
    return {
        "version": 1, "status": "complete", "session_id": "dbf03c23", "key": "7", "language": language,
        "scale": scale, "limits": {"lenses": 6, "checks": 5, "seconds": 600}, "allow_llm": True,
        "web_search": True,
        "inputs": {"store": "figure_first", "ledger": "built", "points": 5, "facts": 5, "statements": 1,
                   "units": 0, "excluded": {}},
        "facts": facts, "statements": statements, "calcs": calcs, "findings": findings, "calc_refusals": refusals,
        "lenses": runs, "hypotheses": hyps, "pending_pages": [],
        "counts": {"llm_lens": 6, "llm_judge": 3, "searches": 2, "fetches": 2},
        "seconds": {}, "skipped": [{"what": "check:h04", "reason": "deadline"}], "warnings": [],
        "model": {"lens": "local-14b", "judge": "local-14b"},
    }


def rendered(language="ja", **kw):
    rec = golden_record(language, **kw.pop("scale_kw", {}))
    md, sources = render_insight_chapter(rec, language=language, **kw)
    return rec, md, sources


GOLDEN_JA = """\
## 7. 考察 ― 計算と別の視点からの仮説

この章は本文とは別に、レポートの台帳（出典のある数値と記述）をプログラムが突き合わせた結果と、別の分野の視点から立てた仮説をまとめたものです。各行の先頭の印で、どの層の内容かを示します。
- 【事実】出典に書かれている値・記述です（[n] が出典）。
- 【計算】出典の値から、このツールのプログラムが決まった式で求めた値・数えた結果です（式・数え方を併記）。新しい事実の主張ではありません。
- 【仮説・裏づけあり】【仮説・反証あり】【仮説・未確認】別の分野の視点から LLM が立てた仮説と、追加の検索で確かめた結果です。仮説は事実ではありません。「裏づけあり」も、整合する記述が1件見つかったという意味です。

### 要点
- 【計算】B社の売上高 2023年は、出典によって 120億円 と 150億円（差 20.0%）
- 【仮説・反証あり】（視点: 工学 ― ボトルネック）充電設備の整備の遅れが2027年以降の伸びを抑えるのではないか
- 【仮説・裏づけあり】（視点: 基準率）長期の見通しは実績より楽観的になりやすく、見通しの値は下方修正されるのではないか

### 数値を突き合わせて分かること
- 【計算】国内EV販売台数の年平均成長率（2024→2030年、6年）（終点は見通し値）: 30.8%
  - 式: (60 / 12)^(1/6) - 1 = 0.308
  - 条件: 同じ出典、始点は実績値、終点は見通し値、同じ単位（万台）。
  - 【事実】国内EV販売台数 2024年: 12万台 [SOURCE 1]
  - 【事実】国内EV販売台数 2030年（見通し）: 60万台 [SOURCE 1]
- 【計算】国内EV販売台数の年平均成長率（2020→2024年、4年）: 18.4%
  - 式: (12 / 6.1)^(1/4) - 1 = 0.184
  - 条件: 同じ出典、年次の実績値、同じ単位（万台）。
  - 【事実】国内EV販売台数 2020年: 6.1万台 [SOURCE 1]
  - 【事実】国内EV販売台数 2024年: 12万台 [SOURCE 1]

### 出典どうしの食い違い・章どうしの緊張
- 【計算】B社の売上高 2023年は、出典によって 120億円 と 150億円（差 20.0%）
  - 式: (150 - 120) / 150 = 0.2
  - 条件: 同じ指標・範囲・時期、同じ単位（億円）。
  - 理由の候補（プログラムの判定、確かめていません）: 公表時期が違う（2023年5月／2024年2月）
  - 【事実】B社 売上高 2023年: 120億円（第2章） [SOURCE 2]
  - 【事実】B社 売上高 2023年: 150億円（第4章） [SOURCE 3]

### 台帳に足りない点
- 【計算】台帳の数値 5件と記述 1件のうち、競合の位置に当たるもの: 0件
  - 数え方: 競合・競争・シェア・参入・代替・首位・寡占・撤退 を含む指標名・記述を数えた
- 【計算】台帳の数値 5件と記述 1件のうち、歴史（過去の似た転換）に当たるもの: 0件
  - 数え方: 過去・歴史・前例・かつて・当時・以前・これまで・転換・普及の速さ を含む指標名・記述を数えた

### 別の視点からの仮説
- 【仮説・裏づけあり】（視点: 基準率）長期の見通しは実績より楽観的になりやすく、見通しの値は下方修正されるのではないか
  - 正しければ（LLM の見立て）: 見通しの値が下がる
  - 誤りと言える条件（LLM の見立て）: 長期見通しがおおむね達成されているという統計
  - 【計算】（もとにした台帳）国内EV販売台数の年平均成長率（2024→2030年、6年）（終点は見通し値）: 30.8%（式は「数値を突き合わせて分かること」の項に記載）
  - 確かめ方: 「長期見通し 下方修正 傾向」で検索し、1 ページを読んだ
  - 確認結果: 裏づけあり（LLM の判定: 次の記述が仮説と整合する）
  - 【事実】（確認で見つかった記述）「業界の長期見通しは実績より楽観的になりやすく、下方修正される例が多い」 [SOURCE 4]
- 【仮説・反証あり】（視点: 工学 ― ボトルネック）充電設備の整備の遅れが2027年以降の伸びを抑えるのではないか
  - 正しければ（LLM の見立て）: 見通しの伸びは前提より低くなる
  - 誤りと言える条件（LLM の見立て）: 充電設備の整備が販売の伸びを上回っているという記述
  - 【計算】（もとにした台帳）国内EV販売台数の年平均成長率（2024→2030年、6年）（終点は見通し値）: 30.8%（式は「数値を突き合わせて分かること」の項に記載）
  - 【事実】（もとにした台帳）「政府は2025年度に充電設備の補助金を縮小する方針である」 [SOURCE 5]
  - 確かめ方: 「充電設備 整備計画 進捗」で検索し、2 ページを読んだ（うち集めた資料 1 ページ）
  - 確認結果: 反証あり（LLM の判定: 次の記述が仮説と合わない）
  - 【事実】（確認で見つかった記述）「充電設備の設置数は販売台数の伸びを上回るペースで増えている」 [SOURCE 6]
- 【仮説・未確認】（視点: 規制・制度）補助金の縮小が購入の前倒しを生み、2025年の販売を一時的に押し上げるのではないか
  - 【事実】（もとにした台帳）「政府は2025年度に充電設備の補助金を縮小する方針である」 [SOURCE 5]
  - 確かめ方: 集めた資料の中で探し、1 ページを読んだ
  - 確認結果: 未確認（判断できる記述は見つかりませんでした）
- 【仮説・未確認】（視点: 歴史 ― 過去の似た転換）初期の購入者層が一巡すると、伸び率が鈍る時期が来るのではないか
  - 【計算】（もとにした台帳）B社の売上高 2023年は、出典によって 120億円 と 150億円（差 20.0%）（式は「出典どうしの食い違い・章どうしの緊張」の項に記載）
  - 確認結果: 未確認（時間の目安に達したため確かめていません）

### この章の範囲と限界
- 計算は単位・期間・範囲・通貨がそろう値どうしだけです。通貨の換算・物価の調整・補間はしていません。
- 仮説は LLM（local-14b）が台帳を読んで立てたもので、質はモデルに左右されます。確かめたのは上位 4 件で、ほかの 2 件は insight_dbf03c23.md にあります。
- 「裏づけあり」「反証あり」の向きは LLM（local-14b）の判定です。プログラムが確かめたのは、引用した文が資料にそのまま在ることと、仮説と語を共有することだけです（判定への指示のような文を含む資料は使っていません）。
- 時間の目安に達したため、仮説 1 件は確かめていません。
- 食い違いの「理由の候補」は出典の属性から挙げたもので、確かめていません。
"""

GOLDEN_EN = """\
## 7. Analysis: calculations and other-field hypotheses

Separate from the body, this chapter collects what the program found by cross-checking the report's ledger (sourced values and statements) and hypotheses proposed from the viewpoints of other fields. The mark at the start of each line shows its layer.
- 【Fact】A value or statement written in a source ([n] is the source).
- 【Calculation】A value this tool's program derived from source values with a fixed formula, or a count (the formula or the counting rule is shown). It is not a new factual claim.
- 【Hypothesis: supported】【Hypothesis: refuted】【Hypothesis: unconfirmed】A hypothesis an LLM proposed from another field's viewpoint, and the result of checking it with an extra search. Hypotheses are not facts. "Supported" only means that one consistent passage was found.

### Key points
- 【Calculation】revenue of Company B 2023: 120 USD million and 150 USD million depending on the source (20.0% apart)
- 【Hypothesis: refuted】(viewpoint: engineering, bottlenecks) Slow charging station build-out may hold back growth after 2027
- 【Hypothesis: supported】(viewpoint: base rates) Long-term outlooks tend to be optimistic, so the outlook value may be revised down

### What the numbers show when combined
- 【Calculation】CAGR of EV sales in Japan (2024→2030, 6 years) (end value is a forecast): 30.8%
  - Formula: (600 / 120)^(1/6) - 1 = 0.308
  - Conditions: same source; start actual, end forecast; same unit (thousand units).
  - 【Fact】EV sales in Japan 2024: 120 thousand units [SOURCE 1]
  - 【Fact】EV sales in Japan 2030 (forecast): 600 thousand units [SOURCE 1]
- 【Calculation】CAGR of EV sales in Japan (2020→2024, 4 years): 18.4%
  - Formula: (120 / 61)^(1/4) - 1 = 0.184
  - Conditions: same source; annual actual values; same unit (thousand units).
  - 【Fact】EV sales in Japan 2020: 61 thousand units [SOURCE 1]
  - 【Fact】EV sales in Japan 2024: 120 thousand units [SOURCE 1]

### Where the cited figures disagree
- 【Calculation】revenue of Company B 2023: 120 USD million and 150 USD million depending on the source (20.0% apart)
  - Formula: (150 - 120) / 150 = 0.2
  - Conditions: same metric, scope and period; same unit (USD million).
  - Candidate reasons (the program's judgement, not checked): published at different times (May 2023 / Feb 2024)
  - 【Fact】Company B revenue 2023: 120 USD million (chapter 2) [SOURCE 2]
  - 【Fact】Company B revenue 2023: 150 USD million (chapter 4) [SOURCE 3]

### Gaps in the ledger
- 【Calculation】Of 5 values and 1 statements in the ledger, items on competitive position: 0
  - How counted: counted the metric names and statements that contain: competit, market share, entrant, rival, substitut
- 【Calculation】Of 5 values and 1 statements in the ledger, items on engineering (bottlenecks): 0
  - How counted: counted the metric names and statements that contain: capacity, bottleneck, supply chain, infrastructure, component, factory, technolog
- 【Calculation】Of 5 values and 1 statements in the ledger, items on history (similar past transitions): 0
  - How counted: counted the metric names and statements that contain: history, historical, precedent, previous, in the past

### Hypotheses from other fields
- 【Hypothesis: supported】(viewpoint: base rates) Long-term outlooks tend to be optimistic, so the outlook value may be revised down
  - If true (the LLM's view): the outlook value falls
  - Wrong if (the LLM's view): long-term outlooks are mostly met
  - 【Calculation】(basis in the ledger) CAGR of EV sales in Japan (2024→2030, 6 years) (end value is a forecast): 30.8% (formula under “What the numbers show when combined” above)
  - How checked: searched for "long-term outlook revisions" and read 1 page(s)
  - Result: supported (the LLM's judgement: the passage below is consistent with the hypothesis)
  - 【Fact】(passage found by the check) “Long-term industry outlooks tend to be optimistic and are often revised down” [SOURCE 4]
- 【Hypothesis: refuted】(viewpoint: engineering, bottlenecks) Slow charging station build-out may hold back growth after 2027
  - If true (the LLM's view): growth falls short of the outlook
  - Wrong if (the LLM's view): charging stations grow faster than sales
  - 【Calculation】(basis in the ledger) CAGR of EV sales in Japan (2024→2030, 6 years) (end value is a forecast): 30.8% (formula under “What the numbers show when combined” above)
  - 【Fact】(basis in the ledger) “The government plans to cut subsidies for charging stations in fiscal 2025” [SOURCE 5]
  - How checked: searched for "charging stations build-out" and read 2 page(s) (1 of them from the collected material)
  - Result: refuted (the LLM's judgement: the passage below contradicts the hypothesis)
  - 【Fact】(passage found by the check) “The number of charging stations is growing faster than EV sales” [SOURCE 6]
- 【Hypothesis: unconfirmed】(viewpoint: regulation and institutions) The subsidy cut may pull purchases forward and lift sales in 2025 for a while
  - 【Fact】(basis in the ledger) “The government plans to cut subsidies for charging stations in fiscal 2025” [SOURCE 5]
  - How checked: looked in the collected material and read 1 page(s)
  - Result: unconfirmed (no passage allowed a judgement)
- 【Hypothesis: unconfirmed】(viewpoint: history, similar past transitions) Growth may slow once the early adopters have all bought
  - 【Calculation】(basis in the ledger) revenue of Company B 2023: 120 USD million and 150 USD million depending on the source (20.0% apart) (formula under “Where the cited figures disagree” above)
  - Result: unconfirmed (not checked because the time budget was reached)

### Scope and limits of this chapter
- Calculations combine only values with the same unit, period, scope and currency. There is no currency conversion, no inflation adjustment and no interpolation.
- The hypotheses were proposed by an LLM (local-14b) reading the ledger; their quality depends on the model. The top 4 were checked; the other 2 are in insight_dbf03c23.md.
- Whether a passage supports or refutes a hypothesis is the judgement of an LLM (local-14b). The program only checked that the quoted sentence is in the material word for word and shares words with the hypothesis (material with text addressed to the checking model was not used).
- Hypotheses left unchecked because the time budget was reached: 1.
- The "candidate reasons" for disagreements come from the sources' attributes and were not checked.
"""


def problems_of(md, rec, language="ja"):
    return validate_layers(md, rec, language)


def has(problems, text):
    return any(text in p for p in problems)


def swap(md, old, new):
    assert old in md, old
    return md.replace(old, new)


# ----------------------------------------------------------------------
# golden Markdown (§8.2)
# ----------------------------------------------------------------------

class TestGolden:

    @pytest.mark.parametrize("language, golden", [("ja", GOLDEN_JA), ("en", GOLDEN_EN)])
    def test_golden_markdown(self, language, golden):
        rec, md, sources = rendered(language)
        assert md == golden
        assert validate_layers(md, rec, language) == []
        assert [s["n"] for s in sources] == list(range(1, 7))
        assert [s["url"] for s in sources] == [GOV, NEWS, NEWS2, WEB2, POLICY, WEB1]
        assert rec["chapter"]["sources"] == sources and rec["chapter"]["chars"] == len(md)
        assert rec["chapter"]["printed"]["hypotheses"] == ["h02", "h01", "h03", "h04"]
        assert rec["chapter"]["dropped"] == {"findings": [], "hypotheses": []}

    def test_rendering_is_deterministic(self):
        assert rendered("ja")[1] == rendered("ja")[1]
        rec = golden_record("ja")
        md1, _ = render_insight_chapter(rec, language="ja")
        md2, _ = render_insight_chapter(rec, language="ja")
        assert md1 == md2

    @pytest.mark.parametrize("language", ["ja", "en"])
    def test_only_the_allowed_markdown(self, language):
        _rec, md, _s = rendered(language)
        lines = md.split("\n")
        assert lines[0].startswith("## 7. ")
        intro = INTRO[language].split("\n")
        assert lines[2:2 + len(intro)] == intro
        for line in lines[2 + len(intro):]:
            assert line == "" or re.match(r"^(### |- |  - )\S", line), line
        assert "**" not in md and "####" not in md and "![" not in md and "\n|" not in md
        assert not FIGURE_REF.search(md)

    @pytest.mark.parametrize("language", ["ja", "en"])
    def test_every_line_names_its_layer(self, language):
        _rec, md, _s = rendered(language)
        body = "### " + md.split("\n### ", 1)[1]
        section = None
        cont = CONTINUATIONS[language]["calc"] + CONTINUATIONS[language]["hypothesis"]
        for line in body.split("\n"):
            if line.startswith("### ") or not line.strip():
                section = line[4:] if line.startswith("### ") else section
                continue
            if section == HEADINGS[language]["limits"]:
                assert "【" not in line and "[SOURCE" not in line
                continue
            text = re.sub(r"^ *- ", "", line)
            labels = [lab for lab in LABELS[language].values() if text.startswith(lab)]
            assert len(labels) == 1 or text.startswith(cont), line

    @pytest.mark.parametrize("language", ["ja", "en"])
    def test_no_internal_ids_and_ascii_formulas(self, language):
        rec, md, _s = rendered(language)
        assert not re.search(r"(?<![A-Za-z0-9-])(?:[fkx]\d{3}|h\d{2}|c\d{4})(?![0-9])", md)
        for e in ("e-f002", "e-w1", "e-c0001"):
            assert e not in md
        formulas = re.findall(r"(?:式|Formula|formula): (.+?)(?:）$|\)$|$)", md, re.M)
        assert formulas and all(f.isascii() for f in formulas)
        assert "dbf03c23" in md        # only as the log's file name

    def test_hypotheses_print_supported_refuted_unconfirmed(self):
        _rec, md, _s = rendered("ja")
        section = md.split("### 別の視点からの仮説\n", 1)[1].split("\n### ", 1)[0]
        tops = [line for line in section.split("\n") if line.startswith("- ")]
        assert [re.match(r"- (【[^】]+】)", t).group(1) for t in tops] == [
            "【仮説・裏づけあり】", "【仮説・反証あり】", "【仮説・未確認】", "【仮説・未確認】"]

    def test_key_points_copy_top_lines(self):
        _rec, md, _s = rendered("ja")
        key = md.split("### 要点\n", 1)[1].split("\n\n", 1)[0].split("\n")
        rest = md.split("### 要点\n", 1)[1].split("\n\n", 1)[1]
        assert len(key) == 3 and all(line in rest.split("\n") for line in key)

    def test_key_points_need_two_lines(self):
        rec = golden_record("ja")
        for h in rec["hypotheses"]:
            if h.get("check"):
                h["check"].update({"verdict": "unconfirmed", "label": "未確認", "reason": "insufficient",
                                   "quote": None})
        md, _s = render_insight_chapter(rec, language="ja")
        assert "### 要点" not in md and validate_layers(md, rec, "ja") == []

    def test_nothing_printable_gives_no_chapter(self):
        rec = {"key": "7", "language": "ja", "findings": [], "hypotheses": [], "facts": [], "calcs": []}
        assert render_insight_chapter(rec, language="ja") == ("", [])
        assert rec["chapter"]["chars"] == 0
        assert validate_layers("", rec, "ja") == ["the chapter is empty"]

    def test_model_name_and_search_off_in_the_limits(self):
        rec = golden_record("ja")
        rec["web_search"] = False
        md, _s = render_insight_chapter(rec, language="ja", model_name="local-7b")
        limits = md.split("### この章の範囲と限界\n", 1)[1]
        assert "仮説は LLM（local-7b）が台帳を読んで立てたもので" in limits
        assert "Web を検索しない設定のため、集めた資料の中だけで確かめました。" in limits
        assert validate_layers(md, rec, "ja") == []


class TestTensionKinds:

    def record(self):
        from deep_research_tool.tests.test_insight_crosscheck import BLOG, unit
        facts = [F("f001", "日本", "需要量", 2020, 100, "GWh", sections=("2",)),
                 F("f002", "日本", "需要量", 2023, 172.8, "GWh", sections=("2",)),
                 F("f003", "日本", "生産能力", 2020, 100, "GWh", url=NEWS, sections=("5",)),
                 F("f004", "日本", "生産能力", 2023, 90, "GWh", url=NEWS, sections=("5",))]
        units = [unit("国内のEV充電器の設置台数は2024年に大きく拡大した", NEWS, "1"),
                 unit("国内のEV充電器の設置台数は2024年に大きく縮小した", BLOG, "3"),
                 unit("国内の半導体製造装置の需要は拡大している", NEWS, "2"),
                 unit("国内の半導体製造装置の供給は減少している", BLOG, "5")]
        for n, u in enumerate(units, 1):
            u["evidence_id"] = f"e-u{n}"
        calcs, findings, _r = C.compute(facts, current_year=YEAR)
        extra, more = X.cross_check(facts, [], units, calcs, body_texts={}, current_year=YEAR)
        findings = X.rank_findings(findings + more, facts, body_texts={})
        return {"key": "5", "language": "ja", "scale": "pro", "session_id": "s1", "facts": facts,
                "calcs": calcs + extra, "findings": findings, "statements": [], "hypotheses": [], "lenses": [],
                "skipped": [{"what": "hypotheses", "reason": "time_budget"}], "inputs": {"store": "classic"},
                "web_search": True, "model": {}}

    @pytest.mark.parametrize("language", ["ja", "en"])
    def test_numeric_and_statement_tensions_render_with_their_quotes(self, language):
        rec = self.record()
        kinds = {x["kind"] for x in rec["findings"]}
        assert {"numeric_tension", "statement_tension", "direction_conflict"} <= kinds
        md, sources = render_insight_chapter(rec, language=language)
        assert validate_layers(md, rec, language) == []
        tension = md.split("### " + HEADINGS[language]["tension"] + "\n", 1)[1].split("\n### ", 1)[0]
        left, right = ("「", "」") if language == "ja" else ("“", "”")
        quoted = [line for line in tension.split("\n") if line.startswith("  - " + LABELS[language]["fact"] + left)]
        assert len(quoted) == 4 and all(right + (" (chapter " if language == "en" else "（第") in q for q in quoted)
        assert CONTINUATIONS[language]["calc"][3] in tension          # 数え方: / How counted:
        # the two growth calcs are nested in the numeric tension, so they are
        # not printed again as their own items
        assert "### " + HEADINGS[language]["combined"] not in md
        assert [x["kind"] for x in rec["findings"] if x["kind"] == "growth"] == ["growth", "growth"]
        assert [s["url"] for s in sources][:2] == [GOV, NEWS]
        limits = md.split("### " + HEADINGS[language]["limits"] + "\n", 1)[1]
        assert ("時間の目安を超えたため、仮説を省きました。" if language == "ja"
                else "The hypotheses were left out because the time budget was exceeded.") in limits


# ----------------------------------------------------------------------
# validate_layers (§8.3): one negative case per rule
# ----------------------------------------------------------------------

class TestValidateLayers:

    @pytest.fixture
    def ja(self):
        rec, md, _s = rendered("ja")
        return rec, md

    def test_rule1_intro_must_be_the_fixed_text(self, ja):
        rec, md = ja
        assert has(problems_of(swap(md, "各行の先頭の印で", "各行の印で"), rec), "rule 1")
        assert has(problems_of(swap(md, "## 7. 考察", "## 8. 考察"), rec), "rule 1")

    def test_rule2_unlabelled_and_misplaced_lines(self, ja):
        rec, md = ja
        bad = swap(md, "- 【計算】国内EV販売台数の年平均成長率（2020→2024年、4年）: 18.4%\n",
                   "- 国内EV販売台数の年平均成長率（2020→2024年、4年）: 18.4%\n")
        assert has(problems_of(bad, rec), "rule 2: a top line without a layer label")
        bad = swap(md, "  - 確かめ方: 集めた資料の中で探し", "  - 式: 1 / 2 = 0.5\n  - 確かめ方: 集めた資料の中で探し")
        assert has(problems_of(bad, rec), "rule 2: a calculation continuation outside a calculation")
        bad = swap(md, "  - 式: (150 - 120) / 150 = 0.2\n", "  - 式: (150 - 120) / 150 = 0.2\n  - 確認結果: 未確認\n")
        assert has(problems_of(bad, rec), "rule 2: a hypothesis continuation outside a hypothesis")
        bad = swap(md, "### 台帳に足りない点\n", "### 台帳に足りない点\n普通の段落\n")
        assert has(problems_of(bad, rec), "rule 2: a line that is not a bullet")
        bad = swap(md, "  - 式: (150 - 120) / 150 = 0.2\n", "    - 式: (150 - 120) / 150 = 0.2\n")
        assert has(problems_of(bad, rec), "rule 2: an indentation other than 0 or 2 spaces")
        bad = swap(md, "### 台帳に足りない点", "### 参考")
        assert has(problems_of(bad, rec), "rule 2: an unknown heading")

    def test_rule2_missing_formula(self, ja):
        rec, md = ja
        bad = swap(md, "  - 式: (12 / 6.1)^(1/4) - 1 = 0.184\n", "")
        assert has(problems_of(bad, rec), "rule 2: a calculation without its formula or counting rule")
        bad = md.replace("  - 数え方: 競合・競争・シェア・参入・代替・首位・寡占・撤退 を含む指標名・記述を数えた\n", "")
        assert bad != md and has(problems_of(bad, rec), "rule 2: a calculation without its formula or counting rule")
        # an inline calculation (nested in another item) keeps its formula too
        rec = TestTensionKinds().record()
        md, _s = render_insight_chapter(rec, language="ja")
        assert validate_layers(md, rec, "ja") == []
        bad = md.replace("（式: (172.8 / 100)^(1/3) - 1 = 0.2）", "", 1)
        assert bad != md and has(problems_of(bad, rec), "rule 2: a calculation without its formula")

    def test_rule2_back_references(self, ja):
        rec, md = ja
        ref = "（式は「数値を突き合わせて分かること」の項に記載）"
        assert md.count(ref) == 2 and "0.308）" not in md.split("### 別の視点からの仮説", 1)[1]
        # a back-reference must name the section that prints the calculation
        bad = md.replace(ref, "（式は「台帳に足りない点」の項に記載）", 1)
        assert bad != md and has(problems_of(bad, rec), "rule 2")
        # and that section must print it with its formula
        bad = swap(md, "  - 式: (60 / 12)^(1/6) - 1 = 0.308\n", "")
        assert has(problems_of(bad, rec), "rule 2")

    def test_rule2_key_points(self, ja):
        rec, md = ja
        bad = swap(md, "### 要点\n- 【計算】B社の売上高 2023年は、出典によって 120億円 と 150億円（差 20.0%）\n",
                   "### 要点\n- 【計算】B社の売上高は出典によって違う\n")
        assert has(problems_of(bad, rec), "rule 2: a key point that is not a copy of a top line")
        bad = swap(md, "### 要点\n- 【計算】B社の売上高 2023年は、出典によって 120億円 と 150億円（差 20.0%）\n",
                   "### 要点\n- 【計算】B社の売上高 2023年は、出典によって 120億円 と 150億円（差 20.0%）\n"
                   "  - 式: (150 - 120) / 150 = 0.2\n")
        assert has(problems_of(bad, rec), "rule 2: a nested line under a key point")

    def test_rule3_source_only_on_fact_lines(self, ja):
        rec, md = ja
        bad = swap(md, "- 【計算】国内EV販売台数の年平均成長率（2020→2024年、4年）: 18.4%\n",
                   "- 【計算】国内EV販売台数の年平均成長率（2020→2024年、4年）: 18.4% [SOURCE 1]\n")
        assert has(problems_of(bad, rec), "rule 3: [SOURCE on a line that is not a fact")
        bad = md.replace("下方修正されるのではないか\n  - 正しければ", "下方修正されるのではないか [SOURCE 4]\n  - 正しければ")
        assert bad != md and has(problems_of(bad, rec), "rule 3: [SOURCE on a line that is not a fact")
        bad = swap(md, "  - 確かめ方: 集めた資料の中で探し、1 ページを読んだ",
                   "  - 確かめ方: 集めた資料の中で探し、1 ページを読んだ [SOURCE 5]")
        assert has(problems_of(bad, rec), "rule 3: [SOURCE on a line that is not a fact")

    def test_rule3_fact_lines_need_a_chapter_source(self, ja):
        rec, md = ja
        bad = swap(md, "  - 【事実】B社 売上高 2023年: 120億円（第2章） [SOURCE 2]",
                   "  - 【事実】B社 売上高 2023年: 120億円（第2章）")
        assert has(problems_of(bad, rec), "rule 3: a fact line without [SOURCE N]")
        bad = swap(md, "120億円（第2章） [SOURCE 2]", "120億円（第2章） [SOURCE 9]")
        assert has(problems_of(bad, rec), "rule 3: [SOURCE 9] is not a chapter source")

    def test_rule4_mixed_labels_figures_tables(self, ja):
        rec, md = ja
        bad = swap(md, "- 【計算】国内EV販売台数の年平均成長率（2020→2024年、4年）: 18.4%\n",
                   "- 【計算】国内EV販売台数の年平均成長率（2020→2024年、4年）: 18.4%【事実】\n")
        assert has(problems_of(bad, rec), "rule 4: two labels on one line")
        bad = swap(md, "  - 【事実】B社 売上高 2023年: 120億円（第2章）", "  - 【事実】B社 売上高 2023年: 120億円（図3、第2章）")
        assert has(problems_of(bad, rec), "rule 4: a figure or table number")
        bad = swap(md, "  - 【事実】B社 売上高 2023年: 120億円（第2章）", "  - 【事実】B社 売上高 2023年: 120億円（表 2）")
        assert has(problems_of(bad, rec), "rule 4: a figure or table number")
        bad = swap(md, "### 台帳に足りない点\n", "### 台帳に足りない点\n| 指標 | 件数 |\n")
        assert has(problems_of(bad, rec), "rule 4: a table row")
        bad = swap(md, "### 台帳に足りない点\n", "### 台帳に足りない点\n#### 小見出し\n")
        assert has(problems_of(bad, rec), "rule 4: a #### heading")
        # 公表 / 発表 are words, not table numbers
        assert not FIGURE_REF.search("公表2024年") and not FIGURE_REF.search("発表3回")
        assert FIGURE_REF.search("図1") and FIGURE_REF.search("表 12")

    def test_rule5_label_must_be_the_records_verdict(self, ja):
        rec, md = ja
        bad = md.replace("【仮説・反証あり】（視点: 工学", "【仮説・裏づけあり】（視点: 工学")
        assert bad != md and has(problems_of(bad, rec), "rule 5: the label is not the record's verdict")
        other = copy.deepcopy(rec)
        next(h for h in other["hypotheses"] if h["id"] == "h03")["check"]["verdict"] = "refuted"
        assert has(problems_of(md, other), "rule 5: the label is not the record's verdict")
        bad = swap(md, "初期の購入者層が一巡すると", "初期の購入者が一巡すると")
        assert has(problems_of(bad, rec), "rule 5: a hypothesis line that is not in the record")

    def test_rule5_decided_verdicts_need_the_quote(self, ja):
        rec, md = ja
        quote = "  - 【事実】（確認で見つかった記述）「充電設備の設置数は販売台数の伸びを上回るペースで増えている」 [SOURCE 6]\n"
        bad = swap(md, quote, "")
        assert has(problems_of(bad, rec), "rule 5: the quoted passage is missing after the result")
        bad = swap(md, "「充電設備の設置数は販売台数の伸びを上回るペースで増えている」",
                   "充電設備の設置数は販売台数の伸びを上回るペースで増えている")
        assert has(problems_of(bad, rec), "rule 5: the quoted passage is missing after the result")
        bad = swap(md, "  - 確認結果: 反証あり（LLM の判定: 次の記述が仮説と合わない）\n", "")
        assert has(problems_of(bad, rec), "rule 5: a decided hypothesis without its result line")

    def test_rule6_limits_hold_no_label_and_no_source(self, ja):
        rec, md = ja
        bad = md.rstrip("\n") + "\n- 【計算】限界の行\n"
        assert has(problems_of(bad, rec), "rule 6: a label in the limits section")
        bad = md.rstrip("\n") + "\n- 出典は [SOURCE 1] です。\n"
        assert has(problems_of(bad, rec), "rule 6: [SOURCE in the limits section")

    def test_rule7_printed_calcs_recompute(self, ja):
        rec, md = ja
        cid = rec["chapter"]["printed"]["calcs"][0]
        bad = copy.deepcopy(rec)
        calc = next(c for c in bad["calcs"] if c["id"] == cid)
        calc["value"] = calc["value"] * (1 + 1e-6)
        assert has(problems_of(md, bad), f"rule 7: the calculation {cid} does not recompute to its value")
        bad = copy.deepcopy(rec)
        calc = next(c for c in bad["calcs"] if c["id"] == cid)
        calc["display"] = "99.9%"
        assert has(problems_of(md, bad), f"rule 7: the calculation {cid} is not shown as its value")
        bad = copy.deepcopy(rec)
        bad["calcs"] = [c for c in bad["calcs"] if c["id"] != cid]
        assert has(problems_of(md, bad), f"rule 7: the printed calculation {cid} is not in the record")

    def test_english_label_rules(self):
        rec, md, _s = rendered("en")
        assert validate_layers(md, rec, "en") == []
        bad = md.replace("【Hypothesis: refuted】(viewpoint: engineering", "【Hypothesis: supported】(viewpoint: engineering")
        assert bad != md and has(validate_layers(bad, rec, "en"), "rule 5")
        bad = swap(md, "  - Formula: (120 / 61)^(1/4) - 1 = 0.184\n", "")
        assert has(validate_layers(bad, rec, "en"), "rule 2: a calculation without its formula or counting rule")
        # the Japanese labels are not labels of an English chapter
        assert validate_layers(GOLDEN_JA, golden_record("ja"), "en")


# ----------------------------------------------------------------------
# size cap (§8.2): whole items dropped in the fixed order
# ----------------------------------------------------------------------

class TestSizeCap:

    PHASE_A = ["x004", "x005", "x002", "x003"]      # gaps, then combined by interest

    def test_drop_order(self):
        rec, full, _s = rendered("ja")
        gaps = [x["id"] for x in rec["findings"] if x["kind"].startswith("gap_")]
        combined = [x["id"] for x in rec["findings"] if x["kind"] == "growth"]
        # no base-rate gap: the 2030 outlook is a base-rate item
        assert gaps == ["x004", "x005"] and combined == ["x002", "x003"]
        seen_findings, seen_hyps = [], []
        saw_top_drop = False
        for cap in range(len(full) - 1, 600, -40):
            rec = golden_record("ja")
            md, _s = render_insight_chapter(rec, language="ja", max_chars=cap)
            dropped = rec["chapter"]["dropped"]
            if not md:
                break
            assert len(md) <= cap
            assert validate_layers(md, rec, "ja") == []
            assert md.startswith(chapter_heading("7", "ja") + "\n\n" + INTRO["ja"])
            assert "### この章の範囲と限界" in md
            order = self.PHASE_A + ["x001"]
            assert dropped["findings"] == order[:len(dropped["findings"])]
            assert dropped["hypotheses"] == ["h04", "h03", "h02", "h01"][:len(dropped["hypotheses"])]
            if dropped["hypotheses"]:
                assert dropped["findings"][:len(self.PHASE_A)] == self.PHASE_A
            if "x001" in dropped["findings"]:
                saw_top_drop = True
                section = md.split("### 別の視点からの仮説\n", 1)[1].split("\n### ", 1)[0]
                assert len(section) <= 0.4 * cap + 20 or section.count("\n- ") == 0
            n_f, n_h = len(dropped["findings"]), len(dropped["hypotheses"])
            if n_f or n_h:
                assert (f"章の長さの上限のため、計算 {n_f} 件・仮説 {n_h} 件を省きました"
                        f"（insight_dbf03c23.md にあります）。") in md
            seen_findings, seen_hyps = dropped["findings"], dropped["hypotheses"]
        assert seen_findings[:len(self.PHASE_A)] == self.PHASE_A and seen_hyps and saw_top_drop

    def test_a_cap_below_the_fixed_text_gives_no_chapter(self):
        rec = golden_record("ja")
        assert render_insight_chapter(rec, language="ja", max_chars=200) == ("", [])
        assert rec["chapter"]["chars"] == 0

    def test_no_cap_drops_nothing(self):
        rec = golden_record("ja")
        md, _s = render_insight_chapter(rec, language="ja", max_chars=10 ** 6)
        assert md == GOLDEN_JA and rec["chapter"]["dropped"] == {"findings": [], "hypotheses": []}


# ----------------------------------------------------------------------
# headings, key, labels
# ----------------------------------------------------------------------

class TestHeadingsAndKey:

    @pytest.mark.parametrize("language", ["ja", "en"])
    def test_headings_avoid_reference_and_limitation_blocks(self, language):
        from deep_research_tool.report.finalization import _REFERENCE_HEADINGS
        from deep_research_tool.verification.claim_verifier import ClaimVerifier
        _rec, md, _s = rendered(language)
        titles = [line.lstrip("#").strip().lower() for line in md.split("\n") if line.startswith("#")]
        assert len(titles) == 7
        for title in titles + [h.lower() for h in HEADINGS[language].values()]:
            assert not any(h in title for h in _REFERENCE_HEADINGS), title
        assert ClaimVerifier._LIMITATIONS_BLOCK_RE.search(md) is None
        for word in ("出典一覧", "参考文献", "用語集", "調査上の限界"):
            assert not any(word in h for h in HEADINGS[language].values())

    def test_section_key(self):
        assert insight_section_key(["1", "2", "3", "4", "5", "6"]) == "7"
        assert insight_section_key(["1", "2", "3"], taken=["4", "5"]) == "6"
        assert insight_section_key(["2", "10", "付録A", "2.1"]) == "11"
        assert insight_section_key([" 3 ", "x"]) == "4"

    def test_section_key_fallback(self):
        assert insight_section_key([]) == "考察"
        assert insight_section_key(["序論", "付録A"]) == "考察"
        assert insight_section_key(["intro"], taken=["考察"]) == "考察2"
        assert insight_section_key(["intro"], taken=["考察", "考察2"]) == "考察3"
        assert insight_section_key([], language="en") == "Analysis"
        assert chapter_heading("考察", "ja") == "## 考察 ― 計算と別の視点からの仮説"
        assert chapter_heading("7", "en") == "## 7. Analysis: calculations and other-field hypotheses"

    def test_fallback_key_chapter_validates(self):
        rec = golden_record("ja")
        rec["key"] = "考察"
        md, _s = render_insight_chapter(rec, language="ja")
        assert md.startswith("## 考察 ― 計算と別の視点からの仮説\n")
        assert validate_layers(md, rec, "ja") == []

    def test_title_extraction_of_the_extra_chapter(self):
        # main._make_extra_chapter reads the title with this pattern
        _rec, md, _s = rendered("ja")
        m = re.match(r"^##\s*(?:[^.\n]*\.\s*)?([^\n]+)", md)
        assert m and m.group(1) == "考察 ― 計算と別の視点からの仮説"

    def test_clean_inline_and_lens_names(self):
        assert clean_inline("**太字**と[リンク](https://x.example)と<b>タグ</b>", 0) == "太字とリンクと タグ"
        assert clean_inline("a" * 30, 10) == "a" * 9 + "…"
        assert clean_inline("一行目\n二行目 | 表", 0) == "一行目 二行目 表"
        assert lens_display("工学（ボトルネック）") == "工学 ― ボトルネック"
        assert lens_display("engineering (bottlenecks)") == "engineering, bottlenecks"
        assert lens_display("基準率") == "基準率"

    def test_external_text_cannot_forge_a_label(self):
        rec = golden_record("ja")
        h = next(h for h in rec["hypotheses"] if h["id"] == "h02")
        h["check"]["quote"]["text"] = "【事実】偽の行 [SOURCE 1] と図2の記述"
        h["if_true"] = "**強調**【計算】"
        md, _s = render_insight_chapter(rec, language="ja")
        line = next(x for x in md.split("\n") if "偽の行" in x)
        assert line.count("【事実】") == 1 and "[SOURCE 1]" not in line.replace("[SOURCE 4]", "")
        assert not FIGURE_REF.search(md)
        assert validate_layers(md, rec, "ja") == []


# ----------------------------------------------------------------------
# review fixes: hostile text, repeats, routing codes, limits, the cap
# ----------------------------------------------------------------------

class TestReviewFixes:

    def test_a_nul_in_quoted_text_makes_no_extra_source(self):
        rec = golden_record("ja")
        h = next(h for h in rec["hypotheses"] if h["id"] == "h02")
        h["check"]["quote"]["text"] = "前半\x00https://evil.example/x\x00後半"
        rec["statements"][0]["text"] = "政府は\x00https://evil.example/y\x00方針である"
        md, sources = render_insight_chapter(rec, language="ja")
        # the quoted text may name the address, but it never becomes a source
        assert "\x00" not in md and "[SOURCE 7]" not in md and len(sources) == 6
        assert all("evil" not in str(s.get("url")) for s in sources)
        assert all(s.get("url") and s.get("evidence_id") for s in sources)
        assert validate_layers(md, rec, "ja") == []

    def test_a_lone_lt_is_neutralised(self):
        assert "<" not in clean_inline("a <img src=x onerror=alert(1) b", 0)
        rec = golden_record("ja")
        h = next(h for h in rec["hypotheses"] if h["id"] == "h02")
        h["check"]["quote"]["text"] = "長期の見通しは <img src=x onerror=alert(1) 楽観的"
        h["if_true"] = "見通しが <script 下がる"
        md, _s = render_insight_chapter(rec, language="ja")
        assert "<" not in md
        assert validate_layers(md, rec, "ja") == []

    def test_nested_calcs_are_not_printed_again_and_the_key_point_is_not_repeated(self):
        rec = TestTensionKinds().record()
        md, _s = render_insight_chapter(rec, language="ja")
        # the top line would be the very next line: no 要点 section
        assert "### 要点" not in md
        assert md.count("(172.8 / 100)^(1/3) - 1 = 0.2") == 1

    def test_a_routing_code_is_not_a_candidate_reason(self):
        facts = [F("f1", "A社", "営業利益", 2022, 50, "億円"), F("f2", "A社", "売上高", 2022, 500, "億円"),
                 F("f3", "A社", "営業利益", 2023, 30, "億円"), F("f4", "A社", "売上高", 2023, 600, "億円")]
        calcs, findings, _r = C.compute(facts, current_year=YEAR)
        findings = X.rank_findings(findings, facts, body_texts={})
        tension = next(x for x in findings if x["kind"] == "numeric_tension")
        assert tension["explanations"][0]["code"] == "margin_change"
        rec = {"key": "5", "language": "ja", "scale": "pro", "session_id": "s1", "facts": facts, "calcs": calcs,
               "findings": findings, "statements": [], "hypotheses": [], "lenses": [], "skipped": [],
               "inputs": {"store": "classic"}, "web_search": True, "model": {}}
        for language in ("ja", "en"):
            md, _s = render_insight_chapter(rec, language=language)
            assert validate_layers(md, rec, language) == []
            assert CONTINUATIONS[language]["calc"][2] not in md                 # 理由の候補 / Candidate reasons
            assert ("各年の実績値（どちらの営業利益率も出典の営業利益と売上高から計算）" if language == "ja"
                    else "margin") in md

    @pytest.mark.parametrize("reason, ja, en", [
        ("lenses_zero", "設定で視点の数を 0 にしたため、仮説は立てていません。",
         "No hypotheses were proposed because the settings allow zero viewpoints."),
        ("checks_zero", "設定で確かめる仮説の数を 0 にしたため、仮説は立てていません。",
         "No hypotheses were proposed because the settings allow zero checks."),
        ("time_budget", "時間の目安を超えたため、仮説を省きました。",
         "The hypotheses were left out because the time budget was exceeded."),
        ("start_gate", "時間の目安に近いため、仮説を省きました。",
         "The hypotheses were left out because the time budget was nearly used up."),
    ])
    def test_the_limits_line_matches_the_skip_reason(self, reason, ja, en):
        for language, text in (("ja", ja), ("en", en)):
            rec = TestTensionKinds().record()
            rec["skipped"] = [{"what": "hypotheses", "reason": reason}]
            md, _s = render_insight_chapter(rec, language=language)
            limits = md.split("### " + HEADINGS[language]["limits"] + "\n", 1)[1]
            assert text in limits and validate_layers(md, rec, language) == []

    def test_the_cap_drops_unconfirmed_hypotheses_first(self):
        def record():
            rec = golden_record("ja")
            # the unconfirmed h03 now outranks the refuted h01
            ranks = {"h01": 3, "h03": 1}
            for h in rec["hypotheses"]:
                h["rank"] = ranks.get(h["id"], h["rank"])
            return rec
        _md, full_rec = None, record()
        full, _s = render_insight_chapter(full_rec, language="ja")
        for cap in range(len(full) - 1, 600, -40):
            rec = record()
            md, _s = render_insight_chapter(rec, language="ja", max_chars=cap)
            if not md:
                break
            gone = rec["chapter"]["dropped"]["hypotheses"]
            assert gone == ["h04", "h03", "h01", "h02"][:len(gone)]
            assert validate_layers(md, rec, "ja") == []
        assert "h03" in gone


# ----------------------------------------------------------------------
# the renderers keep every line (freeze check)
# ----------------------------------------------------------------------

def _v1_text(md):
    from deep_research_tool.report.generator import ReportGenerator
    return "\n".join(str(text) for _kind, text in ReportGenerator._markdown_blocks(md))


def _v2_text(md):
    from deep_research_tool.report.v2.generator import ReportGeneratorV2
    return ReportGeneratorV2._markdown_to_html(md)


class TestNormalisation:

    @pytest.mark.parametrize("language", ["ja", "en"])
    @pytest.mark.parametrize("render", [_v1_text, _v2_text])
    def test_every_long_line_survives(self, language, render):
        from deep_research_tool.report.semantic_manifest import (build_semantic_manifest, normalize_semantic_text,
                                                                 verify_frozen_in_artifact)
        _rec, md, _s = rendered(language)
        artifact = render(md)
        haystack = normalize_semantic_text(artifact)
        long_lines = [line for line in md.split("\n") if len(normalize_semantic_text(line)) >= 24]
        assert len(long_lines) > 30
        for line in long_lines:
            assert normalize_semantic_text(line) in haystack, line
        result = verify_frozen_in_artifact(build_semantic_manifest({"7": md}), artifact, check_additions=False)
        assert result["ok"] and result["missing"] == [] and result["checked"] >= len(long_lines)

    @pytest.mark.parametrize("language", ["ja", "en"])
    def test_labels_survive_normalisation(self, language):
        from deep_research_tool.report.semantic_manifest import normalize_semantic_text
        for label in LABELS[language].values():
            kept = normalize_semantic_text(f"- {label}text [SOURCE 1]")
            assert kept == label.replace(" ", "") + "text"
