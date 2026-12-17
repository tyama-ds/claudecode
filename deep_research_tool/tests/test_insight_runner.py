"""
The insight pass (insight/runner.py) and its record helpers
(insight/record.py): call counts per setting, the deadline, cancellation,
registration at the end, the deterministic re-check, the summary and the
log. Fakes only: a scripted LLM (視点ID: / 仮説ID: markers), a scripted
search client, fake DNS and a real EvidenceLocker in tmp_path.
"""

import copy
import json
import re
import socket
import time
from collections import Counter

import pytest

from deep_research_tool.claims_ledger import ClaimsLedger
from deep_research_tool.evidence.locker import EvidenceLocker
from deep_research_tool.evidence.numerical_extractor import NumericalDataPoint
from deep_research_tool.insight import checker as insight_checker
from deep_research_tool.insight import record as insight_record
from deep_research_tool.insight import runner as insight_runner
from deep_research_tool.insight.chapter import render_insight_chapter, validate_layers
from deep_research_tool.insight.runner import InsightInputs, run_insight_pass
from deep_research_tool.search.base import PageContent, SearchResult
from deep_research_tool.utils.cancellation import RunCancelled
from deep_research_tool.utils.timing import current_llm_stage

GOV = "https://www.meti.go.jp/stats/ev-sales"
NEWS1 = "https://news.example.com/b-2023"
NEWS2 = "https://news.example.org/b-revised"
POLICY = "https://www.mlit.go.jp/policy/charging"
TRADE = "https://trade.example.net/ev-market"
SESSION = "s20261217"

# (url, title, chapter, importance, published, text)
PAGES = [
    (GOV, "EV関連企業の売上高の推移", "1", 0.9, "",
     "A社の売上高は2020年に432億円、2023年に600億円、2024年に650億円だった。"
     "A社は2030年に売上高2,600億円を見込む。国内のEV関連市場規模は2023年に2,000億円だった。"),
    (NEWS1, "B社 決算速報", "2", 0.6, "2023-05-10",
     "B社の売上高は2023年に120億円だった。部材の調達が生産能力の制約になっている。"),
    (NEWS2, "B社 決算の修正", "4", 0.6, "2024-02-15",
     "B社の売上高は2023年に150億円に修正された。競合各社が国内市場への参入を相次いで表明している。"),
    (POLICY, "充電設備の整備方針", "3", 0.8, "",
     "政府は2025年度に充電設備の補助金を縮小する方針である。EVの平均価格は2024年に前年より下がった。"),
    (TRADE, "業界団体の市場概況", "5", 0.5, "",
     "過去の普及期には補助金の終了後に販売が落ち込んだ例がある。"),
]

# (ledger id, text, chapter, url, importance)
STATEMENTS = [
    ("c0001", "政府は2025年度に充電設備の補助金を縮小する方針である", "3", POLICY, 0.9),
    ("c0002", "EVの平均価格は2024年に前年より下がった", "3", POLICY, 0.8),
    ("c0003", "部材の調達が生産能力の制約になっている", "2", NEWS1, 0.7),
    ("c0004", "競合各社が国内市場への参入を相次いで表明している", "4", NEWS2, 0.6),
    ("c0005", "過去の普及期には補助金の終了後に販売が落ち込んだ例がある", "5", TRADE, 0.5),
]


def H(statement, query, disconfirm, if_true, effect, because, verdict, title, sentence):
    return {"statement": statement, "query": query, "disconfirm": disconfirm, "if_true": if_true,
            "effect": effect, "because": because, "verdict": verdict, "title": title, "sentence": sentence}


# two hypotheses per lens; the finding ids are those of the fixture
# (x001 pace, x002 discrepancy, x003 / x004 shares); the judge answers
# with "verdict" and quotes "sentence" from the page found for "query"
HYPS = {
    "ja": {
        "economics": [
            H("補助金の縮小で購入者の負担が増え、販売の伸びが鈍るのではないか", "補助金 縮小 購入者 負担",
              "補助金の縮小後も販売が伸び続けているという統計", "見通しの前提が崩れる", "reverses",
              ["c0001", "x001"], "supported", "購入支援策の効果検証",
              "補助金の縮小で購入者の負担が増え、購入を先送りする動きが広がったと報告されている。"),
            H("平均価格の低下は値引き競争によるもので、各社の採算を圧迫しているのではないか", "値引き 採算 圧迫",
              "値引きをせずに価格が下がったという記述", "利益率の低下が続く", "strengthens", ["c0002"], "refuted",
              "EV 価格動向レポート",
              "平均価格の低下は電池の調達費用の下落によるもので、値引き競争によるものではないとされる。"),
        ],
        "history": [
            H("家電の普及の歴史と同じく、価格が下がる局面で買い替え需要が先に動くのではないか", "家電 普及 買い替え",
              "価格の低下後も買い替えが増えていないという記述", "伸びの山が前倒しになる", "minor", ["c0002"],
              "insufficient", "耐久財の普及史", "家電の普及では、買い替えの時期は製品ごとに大きく異なった。"),
            H("初期の購入者層が一巡すると、伸び率が鈍る時期が来るのではないか", "初期 購入者 一巡",
              "購入者層が広がり続けているという調査", "見通しの達成が遅れる", "breaks_premise", ["x001"],
              "supported", "購入者調査の結果",
              "初期の購入者層が一巡したあと、伸び率が鈍る時期があったと指摘されている。"),
        ],
        "engineering": [
            H("充電設備の整備が販売の伸びに追いつかず、地方での普及を抑えるのではないか", "充電設備 整備 地方",
              "地方でも充電設備が十分に足りているという統計", "地方の販売が伸びない", "breaks_premise", ["c0001"],
              "supported", "地方の充電インフラ調査",
              "充電設備の整備が地方で遅れており、地方での普及の妨げになっている。"),
            H("部材の調達制約がA社の見通しの達成を難しくしているのではないか", "部材 調達 制約 生産",
              "部材の調達が順調だという記述", "見通しが下方修正される", "reverses", ["c0003", "x001"],
              "insufficient", "部材市況", "部材の調達価格は落ち着きつつあると業界紙が伝えている。"),
        ],
        "regulation": [
            H("補助金の要件が厳しくなり、対象となる車種が絞られるのではないか", "補助金 要件 対象車種",
              "要件が変わっていないという告示", "対象外の車種の販売が落ちる", "strengthens", ["c0001"], "refuted",
              "補助制度の改定概要", "補助金の要件は据え置かれ、対象車種は前年度と同じとされた。"),
            H("充電設備の設置基準の見直しで、集合住宅への導入が進むのではないか", "設置基準 集合住宅",
              "集合住宅での導入が進んでいないという調査", "都市部の需要が増える", "minor", ["c0001"], "supported",
              "設置基準の改正", "設置基準の見直しにより、集合住宅への充電設備の導入が進んでいる。"),
        ],
        "competition": [
            H("新規参入が増えると、B社の売上高の伸びは市場全体より小さくなるのではないか", "新規参入 競争 シェア",
              "B社のシェアが上がっているという記述", "B社の比率が下がる", "strengthens", ["c0004", "x003"],
              "insufficient", "参入動向", "新規参入の発表は相次いだが、量産の時期はまだ示されていない。"),
            H("A社の見通しは競合の参入を織り込んでいないのではないか", "見通し 競合 織り込み",
              "見通しが競合の参入を前提にしているという記述", "見通しが過大になる", "breaks_premise",
              ["c0004", "x001"], "refuted", "A社の中期計画",
              "A社の見通しは競合の参入による価格の低下を織り込んで作られている。"),
        ],
        "base_rate": [
            H("企業の長期見通しは実績より楽観的になりやすく、A社の見通しも下方修正されるのではないか",
              "長期見通し 下方修正 傾向", "長期見通しがおおむね達成されているという統計", "見通しの値が下がる",
              "reverses", ["x001"], "supported", "長期計画の達成度調査",
              "企業の長期見通しは実績より楽観的になりやすく、下方修正される例が多い。"),
            H("市場規模の推計は調査会社ごとの差が大きく、売上高の合計と食い違うのではないか",
              "市場規模 推計 調査会社", "推計どうしの差が小さいという比較", "比率の解釈が変わる", "minor",
              ["x003", "x004"], "insufficient", "市場推計の比較", "市場規模の推計は調査会社ごとに定義が異なる。"),
        ],
    },
    "en": {
        "economics": [
            H("Smaller purchase subsidies may raise the buyer's cost and slow the growth of sales",
              "subsidy cut buyer cost", "sales kept growing after the subsidy cut", "the outlook premise fails",
              "reverses", ["c0001", "x001"], "supported", "Effect of purchase support",
              "Smaller purchase subsidies raised the buyer's cost, and many buyers postponed purchases."),
            H("Lower average prices may come from discounting that squeezes the makers' margins",
              "discounting margins squeeze", "prices fell without discounting", "margins keep falling",
              "strengthens", ["c0002"], "refuted", "EV price report",
              "Average prices fell because battery costs dropped, not because of discounting."),
        ],
        "history": [
            H("As with home appliances, replacement demand may move first when prices fall",
              "appliances adoption replacement", "replacement did not rise after prices fell",
              "the peak of growth comes earlier", "minor", ["c0002"], "insufficient", "Durable goods history",
              "For home appliances, the timing of replacement differed widely between products."),
            H("Growth may slow once the early adopters have all bought",
              "early adopters saturation slowdown", "the buyer base keeps widening", "the outlook is reached later",
              "breaks_premise", ["x001"], "supported", "Buyer survey",
              "Growth slowed for a while once the early adopters had all bought."),
        ],
        "engineering": [
            H("Charging stations may not keep up with sales and hold back adoption outside cities",
              "charging stations rural shortage", "rural areas have enough charging stations",
              "rural sales stall", "breaks_premise", ["c0001"], "supported", "Rural charging survey",
              "Charging stations lag behind in rural areas and hold back adoption there."),
            H("Parts supply limits may make the outlook of company A hard to reach",
              "parts supply limits production", "parts supply is smooth", "the outlook is revised down",
              "reverses", ["c0003", "x001"], "insufficient", "Parts market",
              "Parts prices are settling down, trade papers report."),
        ],
        "regulation": [
            H("Stricter subsidy rules may narrow the eligible models",
              "subsidy rules eligible models", "the rules did not change", "sales of other models fall",
              "strengthens", ["c0001"], "refuted", "Subsidy rule update",
              "The subsidy rules were kept, and the eligible models are the same as last year."),
            H("Revised installation standards may bring chargers to apartment buildings",
              "installation standards apartments", "apartments still lack chargers", "urban demand rises",
              "minor", ["c0001"], "supported", "Revised standards",
              "Revised installation standards are bringing chargers to apartment buildings."),
        ],
        "competition": [
            H("More entrants may make the sales of company B grow slower than the market",
              "new entrants competition share", "the share of company B is rising", "the share of company B falls",
              "strengthens", ["c0004", "x003"], "insufficient", "Market entry news",
              "Several new entrants were announced, but no mass production dates were given."),
            H("The outlook of company A may not account for new competitors",
              "outlook competitors entry", "the outlook assumes new competitors", "the outlook is too high",
              "breaks_premise", ["c0004", "x001"], "refuted", "Company A mid-term plan",
              "The outlook of company A already accounts for lower prices from new competitors."),
        ],
        "base_rate": [
            H("Long-term company outlooks tend to be optimistic, so the outlook of company A may be cut",
              "long-term outlook revised down", "long-term outlooks are mostly met", "the outlook value falls",
              "reverses", ["x001"], "supported", "How long-term plans fare",
              "Long-term company outlooks tend to be optimistic and are often revised down."),
            H("Market size estimates may differ widely between research firms",
              "market size estimates firms", "the estimates are close", "the share reading changes", "minor",
              ["x003", "x004"], "insufficient", "Comparing market estimates",
              "Research firms define the market size differently."),
        ],
    },
}

FILLER = {"ja": "背景の説明です。この段落は本文の長さを満たすための文で、判定には関係しない。",
          "en": "This paragraph only adds background so that the page is long enough to read. "}


def web_pages(language="ja"):
    """{query: (url, title, text, verdict, sentence)} of the pages the search finds."""
    out = {}
    n = 0
    for lens, items in HYPS[language].items():
        for h in items:
            n += 1
            url = f"https://research.example.org/{lens}/{n}"
            out[h["query"]] = (url, h["title"], h["sentence"] + FILLER[language] * 6, h["verdict"], h["sentence"])
    return out


class Reply:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    """Lens replies by the 視点ID: / Lens ID: line, judge replies by the
    仮説ID: / Hypothesis ID: line; counts calls per LLM stage."""

    def __init__(self, language="ja", *, fail_lenses=(), on_call=None):
        self.language = language
        self.hyps = HYPS[language]
        self.pages = web_pages(language)
        self.calls = []
        self.stages = Counter()
        self.fail_lenses = set(fail_lenses)
        self.on_call = on_call

    def generate(self, prompt, system_prompt=None, **kwargs):
        self.stages[current_llm_stage()] += 1
        m = re.search(r"^(?:視点ID|Lens ID): (\S+)", prompt, re.M)
        kind = "lens" if m else "judge"
        if self.on_call is not None:
            self.on_call(kind, prompt)
        if m:
            lens = m.group(1)
            self.calls.append(("lens", lens))
            if lens in self.fail_lenses:
                raise ConnectionError("model offline")
            out = [{k: h[k] for k in ("statement", "because", "if_true", "disconfirm", "query", "effect")}
                   for h in self.hyps[lens]]
            return Reply(json.dumps({"hypotheses": out}, ensure_ascii=False))
        hid = re.search(r"^(?:仮説ID|Hypothesis ID): (\S+)", prompt, re.M).group(1)
        self.calls.append(("judge", hid))
        for _url, _title, _text, verdict, sentence in self.pages.values():
            for block in re.finditer(r"^\[(P\d)\] .*\n<<<\n([\s\S]*?)\n>>>", prompt, re.M):
                if sentence in block.group(2):
                    v = {"supported": "supports", "refuted": "refutes"}.get(verdict, verdict)
                    return Reply(json.dumps({"verdict": v, "page": block.group(1), "quote": sentence.rstrip("。."),
                                             "reason": "資料の記述"}, ensure_ascii=False))
        return Reply(json.dumps({"verdict": "insufficient", "page": "P1", "quote": "", "reason": "記述なし"},
                                ensure_ascii=False))


class FakeSearch:
    """Query → the scripted page whose first two query words it holds."""

    def __init__(self, language="ja"):
        self.pages = web_pages(language)
        self.queries = []
        self.fetched = []

    def _match(self, query):
        for key, page in self.pages.items():
            if all(w in query for w in key.split()[:2]):
                return page
        return None

    def search(self, query, max_results=None, **kw):
        self.queries.append(query)
        page = self._match(query)
        return [SearchResult(title=page[1], url=page[0], snippet="")] if page else []

    def get_page_content(self, url, url_check=None, **kw):
        self.fetched.append(url)
        for page in self.pages.values():
            if page[0] == url:
                return PageContent(url=url, title=page[1], text_content=page[2])
        return None


@pytest.fixture
def fake_dns(monkeypatch):
    from deep_research_tool.utils import url_guard
    monkeypatch.setattr(url_guard.socket, "getaddrinfo",
                        lambda host, port, *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "",
                                                      ("93.184.216.34", 0))])


def build_locker(tmp_path):
    locker = EvidenceLocker(research_id="t", output_dir=tmp_path / "ev")
    evs = {}
    for url, title, section, importance, published, text in PAGES:
        kw = {"published_date": published} if published else {}
        ev = locker.add_evidence(url=url, title=title, content_excerpt=text[:40], extracted_text=text,
                                 section_reference=section, **kw)
        locker.update_importance(ev.id, importance)
        evs[url] = ev
    return locker, evs


def dp(ev, subject, metric, year, value, unit, raw, section, **kw):
    return NumericalDataPoint(value=value, unit=unit, metric_name=metric, subject=subject, year=year,
                              raw_text=raw, evidence_id=ev.id, section_id=section, source_url=ev.url, **kw)


def build_points(evs):
    g, n1, n2 = evs[GOV], evs[NEWS1], evs[NEWS2]
    return [
        dp(g, "A社", "売上高", 2020, 432, "億円", "2020年に432億円", "1"),
        dp(g, "A社", "売上高", 2023, 600, "億円", "2023年に600億円", "1"),
        dp(g, "A社", "売上高", 2024, 650, "億円", "2024年に650億円", "1"),
        dp(g, "A社", "売上高", 2030, 2600, "億円", "2030年に売上高2,600億円を見込む", "1", is_forecast=True),
        dp(g, "", "市場規模", 2023, 2000, "億円", "市場規模は2023年に2,000億円", "1"),
        dp(n1, "B社", "売上高", 2023, 120, "億円", "2023年に120億円", "2"),
        dp(n2, "B社", "売上高", 2023, 150, "億円", "2023年に150億円", "4"),
    ]


def build_ledger(evs, statements=None):
    return ClaimsLedger([
        {"id": cid, "kind": "statement", "text": text, "sections": [sec], "source_urls": [url],
         "evidence_ids": [evs[url].id], "importance": imp}
        for cid, text, sec, url, imp in (STATEMENTS if statements is None else statements)],
        sections=["1", "2", "3", "4", "5"])


BODY = {"1": "A社の売上高は伸びている。", "2": "B社の業績。", "3": "政策の動き。", "4": "B社の修正。",
        "5": "市場の概況。"}

LIMITS = {"saving": {"lenses": 3, "checks": 3, "seconds": 240},
          "neutral": {"lenses": 6, "checks": 5, "seconds": 600},
          "max": {"lenses": 6, "checks": 8, "seconds": 600}}


def make_inputs(tmp_path, *, scale="neutral", limits=None, language="ja", allow_llm=True, allow_search=True,
                llm=None, search=None, deadline=None, points=True, statements=None, progress=None,
                cancel_check=None, checkpoint=None, key="6", llm_skip_reason="", local_small_context=False,
                workers=1):
    locker, evs = build_locker(tmp_path)
    llm = llm if llm is not None else FakeLLM(language)
    search = search if search is not None else FakeSearch(language)
    return InsightInputs(
        query="国内EV市場の見通し", language=language, key=key, scale="saving" if scale == "saving" else "pro",
        session_id=SESSION, store_points=build_points(evs) if points else None,
        store_source="figure_first" if points else "none", ledger=build_ledger(evs, statements),
        ledger_source="built", units=[], locker=locker, policy=None, body_texts=dict(BODY), key_number_ids=[],
        limits=dict(limits or LIMITS[scale]), allow_llm=allow_llm, allow_search=allow_search,
        deadline=deadline if deadline is not None else time.time() + 3600, current_year=2025,
        lens_llm=llm, judge_llm=llm, search_client=search, content_filter=None,
        local_small_context=local_small_context, workers=workers, progress=progress or (lambda s: None),
        cancel_check=cancel_check or (lambda: None), checkpoint=checkpoint, llm_skip_reason=llm_skip_reason)


def run(tmp_path, **kw):
    inp = make_inputs(tmp_path, **kw)
    return inp, run_insight_pass(inp)


def chapter_of(rec):
    md, _sources = render_insight_chapter(rec, language=rec["language"])
    return md


def web_urls(locker):
    return sorted(ev.url for ev in locker.get_all_evidence() if "research.example.org" in ev.url)


# ----------------------------------------------------------------------
# call counts (stage C design §12)
# ----------------------------------------------------------------------

class TestCallCounts:

    @pytest.mark.parametrize("scale, lenses, checks", [("saving", 3, 3), ("neutral", 6, 5), ("max", 6, 8)])
    def test_lens_and_judge_calls_per_setting(self, tmp_path, fake_dns, scale, lenses, checks):
        inp, rec = run(tmp_path, scale=scale)
        llm, search = inp.lens_llm, inp.search_client
        assert dict(llm.stages) == {"insight": lenses + checks}
        assert sum(1 for kind, _ in llm.calls if kind == "lens") == lenses
        assert sum(1 for kind, _ in llm.calls if kind == "judge") == checks
        assert rec["counts"] == {"llm_lens": lenses, "llm_judge": checks, "searches": len(search.queries),
                                 "fetches": len(search.fetched)}
        assert len(search.queries) <= checks and len(search.fetched) <= 2 * checks
        assert rec["status"] == "complete" and rec["skipped"] == [] and rec["warnings"] == []
        selected = [h for h in rec["hypotheses"] if h["status"] == "selected"]
        assert len(selected) == checks and sorted(h["rank"] for h in selected) == list(range(1, checks + 1))
        assert max(Counter(h["lens"] for h in selected).values()) <= 2
        md = chapter_of(rec)
        assert validate_layers(md, rec, "ja") == []

    @pytest.mark.parametrize("case", ["allow_llm", "start_gate", "checks_zero", "lenses_zero", "small_digest",
                                      "no_llm"])
    def test_no_llm_call_when_the_hypotheses_are_skipped(self, tmp_path, fake_dns, case):
        kw = {}
        reason = case
        if case == "allow_llm":
            kw, reason = {"allow_llm": False}, "time_budget"
        elif case == "start_gate":
            kw = {"allow_llm": False, "llm_skip_reason": "start_gate"}
        elif case == "checks_zero":
            kw = {"limits": {"lenses": 6, "checks": 0, "seconds": 600}}
        elif case == "lenses_zero":
            kw = {"limits": {"lenses": 0, "checks": 5, "seconds": 600}}
        elif case == "small_digest":
            kw = {"points": False, "statements": STATEMENTS[:2]}
        llm = FakeLLM()
        search = FakeSearch()
        inp = make_inputs(tmp_path, llm=llm, search=search, **kw)
        if case == "no_llm":
            inp.lens_llm = None
        rec = run_insight_pass(inp)
        assert llm.calls == [] and sum(llm.stages.values()) == 0
        assert search.queries == [] and search.fetched == []
        assert rec["counts"] == {"llm_lens": 0, "llm_judge": 0, "searches": 0, "fetches": 0}
        assert rec["skipped"] == [{"what": "hypotheses", "reason": reason}]
        assert rec["hypotheses"] == [] and rec["lenses"] == []
        if case == "small_digest":
            assert rec["digest"]["items"] < 5
            assert rec["status"] == "empty" and chapter_of(rec) == ""
            assert any("考察の章は作りませんでした" in w for w in rec["warnings"])
        else:
            assert rec["status"] == "calc_only"
            md = chapter_of(rec)
            assert "【計算】" in md and "【仮説" not in md.split("### ", 1)[1]
            assert validate_layers(md, rec, "ja") == []

    def test_digest_cap_follows_the_scale_and_the_local_context(self, tmp_path, fake_dns):
        _inp, rec = run(tmp_path / "a")
        assert rec["digest"]["cap"] == 5000
        _inp, rec = run(tmp_path / "b", scale="saving")
        assert rec["digest"]["cap"] == 3500
        _inp, rec = run(tmp_path / "c", local_small_context=True)
        assert rec["digest"]["cap"] == 3500

    def test_progress_lines(self, tmp_path, fake_dns):
        said = []
        run(tmp_path, progress=said.append, scale="saving")
        assert said[0] == "台帳の数値を計算で突き合わせています"
        assert all(s.startswith("台帳の数値を計算で突き合わせ") for s in said)
        assert "台帳の数値を計算で突き合わせ、別の視点の仮説を確かめています（視点 3/3・確認 3/3）" in said

    def test_english_run(self, tmp_path, fake_dns):
        inp, rec = run(tmp_path, language="en")
        assert dict(inp.lens_llm.stages) == {"insight": 11} and rec["status"] == "complete"
        md = chapter_of(rec)
        assert md.startswith("## 6. Analysis: calculations and other-field hypotheses\n")
        assert "【Hypothesis: supported】" in md and "【事実】" not in md
        assert validate_layers(md, rec, "en") == []

    def test_the_record_is_json_with_the_design_keys(self, tmp_path, fake_dns):
        _inp, rec = run(tmp_path)
        json.dumps(rec, ensure_ascii=False, allow_nan=False)
        assert {"version", "status", "session_id", "key", "language", "scale", "limits", "allow_llm",
                "web_search", "inputs", "facts", "statements", "calcs", "findings", "lenses", "hypotheses",
                "chapter", "pending_pages", "counts", "seconds", "skipped", "warnings", "model"} <= set(rec)
        assert rec["limits"] == {"lenses": 6, "checks": 5, "seconds": 600}
        assert rec["inputs"]["store"] == "figure_first" and rec["inputs"]["facts"] == 7
        assert set(rec["seconds"]) == {"facts", "calc", "lenses", "checks", "render", "total"}
        assert rec["pending_pages"] == []
        assert {"chars", "printed", "sources"} <= set(rec["chapter"])
        assert rec["chapter"]["chars"] == len(chapter_of(rec))


# ----------------------------------------------------------------------
# registration, search off, errors
# ----------------------------------------------------------------------

class TestRegistrationAndErrors:

    def test_quoted_pages_are_registered_at_the_end(self, tmp_path, fake_dns):
        saved = []
        inp, rec = run(tmp_path, checkpoint=lambda: saved.append(1))
        decided = [h for h in rec["hypotheses"] if (h.get("check") or {}).get("verdict") in ("supported", "refuted")]
        assert decided and saved == [1]
        urls = web_urls(inp.locker)
        assert urls == sorted(h["check"]["quote"]["url"] for h in decided)
        for h in decided:
            ev = inp.locker.get_evidence(h["check"]["quote"]["evidence_id"])
            assert ev is not None and ev.url == h["check"]["quote"]["url"]
        assert insight_record.evidence_present(rec, inp.locker)

    def test_search_off_checks_the_collected_material_only(self, tmp_path, fake_dns):
        inp, rec = run(tmp_path, allow_search=False)
        assert inp.search_client.queries == [] and web_urls(inp.locker) == []
        assert rec["counts"]["searches"] == 0
        assert any("Web を検索しない設定" in w for w in rec["warnings"])
        md = chapter_of(rec)
        assert "Web を検索しない設定のため、集めた資料の中だけで確かめました。" in md
        assert validate_layers(md, rec, "ja") == []

    def test_failed_lens_calls_leave_the_calculation_layer(self, tmp_path, fake_dns):
        llm = FakeLLM(fail_lenses=set(HYPS["ja"]))
        inp, rec = run(tmp_path, llm=llm)
        assert rec["counts"]["llm_lens"] == 6 and rec["counts"]["llm_judge"] == 0
        assert rec["status"] == "calc_only"
        assert "考察の仮説を LLM から得られませんでした。計算の層だけを載せます。" in rec["warnings"]
        md = chapter_of(rec)
        assert "仮説を LLM から得られなかったため、計算の層だけを載せました。" in md
        assert validate_layers(md, rec, "ja") == []

    def test_an_error_in_the_hypothesis_step_keeps_the_calculation_layer(self, tmp_path, fake_dns, monkeypatch):
        def boom(*a, **k):
            raise ValueError("broken ranking")
        monkeypatch.setattr(insight_runner, "rank_hypotheses", boom)
        inp, rec = run(tmp_path)
        assert rec["status"] == "failed"
        assert any(w.startswith("考察の仮説の段階でエラーが起きたため") and "broken ranking" in w
                   for w in rec["warnings"])
        md = chapter_of(rec)
        assert "【計算】" in md and validate_layers(md, rec, "ja") == []
        assert web_urls(inp.locker) == []

    def test_no_store_points(self, tmp_path, fake_dns):
        _inp, rec = run(tmp_path, points=False)
        assert rec["inputs"]["store"] == "none" and rec["facts"] == []
        assert "数値の抽出が行われていないため、考察の計算の層は記述の突き合わせだけです。" in rec["warnings"]


# ----------------------------------------------------------------------
# the deadline and cancellation
# ----------------------------------------------------------------------

class Clock:
    def __init__(self, start=1000.0):
        self.t = start

    def __call__(self):
        return self.t


class TestDeadlineAndCancel:

    @pytest.fixture
    def clock(self, monkeypatch):
        c = Clock()
        monkeypatch.setattr(insight_runner, "_now", c)
        monkeypatch.setattr(insight_checker, "_now", c)
        return c

    def test_deadline_keeps_the_calculation_layer(self, tmp_path, fake_dns, clock):
        lens_starts = []

        def tick(kind, prompt):
            if kind == "lens":
                lens_starts.append(clock.t)
                clock.t += 10
            else:
                clock.t += 20
        llm = FakeLLM(on_call=tick)
        inp, rec = run(tmp_path, llm=llm, deadline=1100.0)
        # lenses start only in the first half of the stage time (t0 + 50 s)
        assert len(lens_starts) == 5 and max(lens_starts) < 1050.0
        assert {"what": "lens:economics", "reason": "deadline"} in rec["skipped"]
        late = [h for h in rec["hypotheses"] if h["status"] == "selected" and h["check"]["reason"] == "deadline"]
        assert len(late) == 2 and all(h["check"]["verdict"] == "unconfirmed" for h in late)
        assert rec["counts"]["llm_judge"] == 3 and rec["status"] == "partial"
        md = chapter_of(rec)
        assert validate_layers(md, rec, "ja") == []
        assert "### 数値を突き合わせて分かること" in md
        assert md.count("確認結果: 未確認（時間の目安に達したため確かめていません）") == 2
        assert "時間の目安に達したため、仮説 2 件は確かめていません。" in md
        assert "時間の目安に達したため、視点 1 件は使っていません。" in md

    def test_deadline_already_passed(self, tmp_path, fake_dns, clock):
        inp, rec = run(tmp_path, deadline=999.0)
        assert inp.lens_llm.calls == [] and rec["status"] == "calc_only"
        assert len([s for s in rec["skipped"] if s["what"].startswith("lens:")]) == 6
        md = chapter_of(rec)
        assert "【計算】" in md and validate_layers(md, rec, "ja") == []

    @pytest.mark.parametrize("at", ["lens", "judge"])
    def test_cancel_propagates_and_registers_nothing(self, tmp_path, fake_dns, at):
        state = {"cancel": False}

        def on_call(kind, prompt):
            if kind == at:
                state["cancel"] = True

        def cancel_check():
            if state["cancel"]:
                raise RunCancelled("insight")
        saved = []
        inp = make_inputs(tmp_path, llm=FakeLLM(on_call=on_call), cancel_check=cancel_check,
                          checkpoint=lambda: saved.append(1))
        before = len(inp.locker.get_all_evidence())
        with pytest.raises(RunCancelled):
            run_insight_pass(inp)
        assert len(inp.locker.get_all_evidence()) == before and saved == []


    def test_a_cancel_after_the_pages_are_saved_keeps_the_pass(self, tmp_path, fake_dns):
        # the stop arrives while the registered pages are being saved: the
        # finished pass is returned (saved and marked by the caller), so
        # its pages are never left uncited by a rerun
        state = {"cancel": False}

        def cancel_check():
            if state["cancel"]:
                raise RunCancelled("insight")

        def checkpoint():
            state["cancel"] = True
        inp = make_inputs(tmp_path, cancel_check=cancel_check, checkpoint=checkpoint)
        rec = run_insight_pass(inp)
        assert state["cancel"] is True and rec["status"] == "complete"
        cited = {s["evidence_id"] for s in rec["chapter"]["sources"]}
        checks = [e for e in inp.locker.get_all_evidence() if (e.metadata or {}).get("layer") == "hypothesis_check"]
        assert checks and {e.id for e in checks} <= cited


# ----------------------------------------------------------------------
# record helpers: recheck, summary, log
# ----------------------------------------------------------------------

class TestRecord:

    def test_recheck_of_an_untouched_record_drops_nothing(self, tmp_path, fake_dns):
        inp, rec = run(tmp_path)
        again = copy.deepcopy(rec)
        assert insight_record.recheck(again, inp.locker) == []
        assert again["recheck"] == {"dropped": [], "downgraded": []}
        assert again["facts"] == rec["facts"] and again["calcs"] == rec["calcs"]
        assert insight_record.recheck_note([], "ja") == ""

    def test_recheck_drops_a_tampered_calc_and_what_uses_it(self, tmp_path, fake_dns):
        inp, rec = run(tmp_path)
        share = next(c for c in rec["calcs"] if c["rule"] == "share")
        share["value"] *= 1.5
        users = sorted(x["id"] for x in rec["findings"] if share["id"] in x["calcs"])
        ids = insight_record.recheck(rec, inp.locker)
        assert share["id"] in ids and set(users) <= set(ids)
        assert share["id"] not in {c["id"] for c in rec["calcs"]}
        assert not set(users) & {x["id"] for x in rec["findings"]}
        md = chapter_of(rec)
        assert validate_layers(md, rec, "ja") == []
        assert share["id"] not in rec["chapter"]["printed"]["calcs"]
        note = insight_record.recheck_note(ids, "ja")
        assert note.startswith("考察の章の再確認で、出典と合わなくなった項目を外しました") and "計算 1件" in note

    def test_recheck_drops_a_fact_whose_value_is_not_in_its_quote(self, tmp_path, fake_dns):
        inp, rec = run(tmp_path)
        f = next(f for f in rec["facts"] if f["entity"] == "B社" and f["value"] == 120)
        f["value"], f["base_value"] = 125.0, 125.0 * f["factor"]
        ids = insight_record.recheck(rec, inp.locker)
        assert f["id"] in ids and f["id"] not in {x["id"] for x in rec["facts"]}
        assert all(f["id"] not in c["inputs"] for c in rec["calcs"])

    def test_recheck_downgrades_a_tampered_quote(self, tmp_path, fake_dns):
        inp, rec = run(tmp_path)
        h = next(h for h in rec["hypotheses"] if h["status"] == "selected"
                 and h["check"]["verdict"] == "supported")
        h["check"]["quote"]["text"] = "この文はどのページにも書かれていない言い換えである"
        ids = insight_record.recheck(rec, inp.locker)
        assert ids == [h["id"]] and rec["recheck"]["downgraded"] == [h["id"]]
        assert h["check"]["verdict"] == "unconfirmed" and h["check"]["reason"] == "quote_not_found"
        assert h["check"]["quote"] is None and h["check"]["label"] == "未確認"
        md = chapter_of(rec)
        assert validate_layers(md, rec, "ja") == []
        assert "確認結果: 未確認（判定の根拠の文が資料の中に見つかりませんでした）" in md

    def test_recheck_downgrades_a_quote_whose_evidence_is_gone(self, tmp_path, fake_dns):
        inp, rec = run(tmp_path)
        h = next(h for h in rec["hypotheses"] if h["status"] == "selected"
                 and h["check"]["verdict"] == "refuted")
        h["check"]["quote"]["evidence_id"] = "missing"
        assert not insight_record.evidence_present(rec, inp.locker)
        assert insight_record.recheck(rec, inp.locker) == [h["id"]]
        assert h["check"]["verdict"] == "unconfirmed"

    def test_summary_shape(self, tmp_path, fake_dns):
        _inp, rec = run(tmp_path)
        s = insight_record.summary(rec)
        assert set(s) == {"status", "key", "chapter_chars", "findings_printed", "calcs", "hypotheses",
                          "hypotheses_printed", "llm_calls", "searches", "fetches", "skipped", "record", "log"}
        hp = s["hypotheses_printed"]
        assert hp["total"] == len(rec["chapter"]["printed"]["hypotheses"])
        assert hp["supported"] + hp["refuted"] + hp["unconfirmed"] == hp["total"]
        assert set(s["hypotheses"]) == {"proposed", "rejected", "selected", "supported", "refuted", "unconfirmed"}
        assert s["status"] == "complete" and s["key"] == "6"
        assert s["llm_calls"] == 11 and s["hypotheses"]["proposed"] == 12 and s["hypotheses"]["selected"] == 5
        hy = s["hypotheses"]
        assert hy["supported"] + hy["refuted"] + hy["unconfirmed"] == hy["selected"]
        assert s["chapter_chars"] == rec["chapter"]["chars"] > 0
        assert s["findings_printed"] == len(rec["chapter"]["printed"]["findings"])
        assert s["record"] == f"insight_{SESSION}.json" and s["log"] == f"insight_{SESSION}.md"
        json.dumps(s, ensure_ascii=False)

    def test_log_is_written_and_deterministic(self, tmp_path, fake_dns):
        _inp, rec = run(tmp_path)
        path = insight_record.write_log(tmp_path / "out", rec)
        assert path.name == f"insight_{SESSION}.md" and path.exists()
        text = path.read_text(encoding="utf-8")
        again = insight_record.write_log(tmp_path / "again.md", copy.deepcopy(rec)).read_text(encoding="utf-8")
        assert text == again
        for heading in ("## 概要", "## 入力と除外", "## 計算を断った理由", "## 突き合わせで見つかったこと",
                        "## 視点の選択と実行", "## 視点ごとの仮説", "## 順位", "## 確認"):
            assert heading in text
        for h in rec["hypotheses"]:
            assert h["id"] in text and h["statement"] in text
        for x in rec["findings"]:
            assert x["id"] in text
