"""
Lenses of the insight pass (insight/lenses.py): lens selection, the
ledger digest, the lens prompt, reply parsing and the parallel lens calls.
Fakes only: a scripted LLM keyed by the 視点ID: marker; no real LLM, no Web.
"""

import json
import re
import threading
import time
from collections import Counter

import pytest

from deep_research_tool.insight import lenses as L
from deep_research_tool.insight.models import LENS_IDS, LENS_KEYWORDS
from deep_research_tool.research.imozuru import UNTRUSTED_NOTE
from deep_research_tool.utils.cancellation import RunCancelled
from deep_research_tool.utils.timing import current_llm_stage

GOV = "https://www.meti.go.jp/a"
NEWS = "https://news.example.com/b"


# ----------------------------------------------------------------------
# fixtures
# ----------------------------------------------------------------------

def fact(fid, entity, metric, year, value, unit, *, forecast=False, importance=0.5, key_number=False,
         basis="公表", sections=("1",), entity_key=None):
    return {"id": fid, "layer": "fact", "ledger_id": None, "key_number": key_number, "entity": entity,
            "entity_key": entity_key if entity_key is not None else (entity.lower() if entity else "市場"),
            "metric": metric, "metric_key": metric, "base_metric": metric, "scope": "",
            "period": str(year), "year": year, "granularity": "annual", "fiscal": False, "span": None,
            "forecast": forecast, "value": value, "unit": unit, "base_unit": unit, "factor": 1.0,
            "base_value": value, "basis": basis, "evidence_id": "e" + fid, "url": GOV, "canonical_url": GOV,
            "title": "", "raw_text": "", "published_date": "", "sections": list(sections),
            "importance": importance}


def finding(xid, kind, title, *, interest=0.5, calcs=(), facts=(), statements=(), lens_hint=None,
            explanations=()):
    return {"id": xid, "layer": "calc", "key": "key-" + xid, "kind": kind, "title": title,
            "title_en": "EN " + title, "facts": list(facts), "statements": list(statements),
            "calcs": list(calcs), "quotes": [], "explanations": list(explanations), "severity": "medium",
            "surprise": 0.5, "weight": 0.5, "confidence": 1.0, "interest": interest, "sections": ["1"],
            "cross_chapter": False, "uncombined": False, "lens_hint": lens_hint}


def calc(cid, label, display, *, rule="growth", inputs=()):
    return {"id": cid, "layer": "calc", "key": "key-" + cid, "rule": rule, "label": label,
            "label_en": "EN " + label, "value": 0.1, "unit": "%", "display": display, "display_en": display,
            "formula": "", "args": {}, "inputs": list(inputs), "sections": ["1"]}


def statement(sid, text, *, importance=0.5, sections=("2",)):
    return {"id": sid, "layer": "fact", "text": text, "sections": list(sections), "urls": [NEWS],
            "evidence_ids": [], "importance": importance}


def ledger():
    facts = [fact("f001", "", "国内EV販売台数", 2020, 6.1, "万台", importance=0.8),
             fact("f002", "", "国内EV販売台数", 2024, 12.0, "万台", importance=0.8, key_number=True),
             fact("f003", "A社", "売上高", 2023, 432, "億円", importance=0.3),
             fact("f004", "B社", "売上高", 2023, 150, "億円", importance=0.2)]
    calcs = [calc("k001", "国内EV販売台数の年平均成長率（2020→2024年、4年）", "18.4%", inputs=("f001", "f002")),
             calc("k002", "見通しと実績の比", "1.9倍", rule="pace", inputs=("f002",)),
             calc("k003", "台帳の数値の件数", "0件", rule="count")]
    findings = [finding("x001", "pace", "予測の伸び 35.0% は過去の伸び 18.4% の 1.9倍", interest=0.9,
                        calcs=("k001", "k002"), facts=("f002",)),
                finding("x002", "discrepancy", "B社の売上高 2023年は出典によって 120億円 と 150億円", interest=0.4,
                        facts=("f004",), explanations=({"code": "publication_dates_differ",
                                                        "text": "公表時期が違う"},)),
                finding("x003", "gap_viewpoint", "台帳の数値 4件と記述 2件のうち、規制に当たるもの: 0件", interest=0.2,
                        calcs=("k003",), lens_hint="regulation")]
    statements = [statement("c0003", "補助金の縮小が2025年に予定されている", importance=0.7),
                  statement("c0004", "充電設備の整備が販売の伸びに追いついていない", importance=0.6)]
    return facts, statements, calcs, findings


# ----------------------------------------------------------------------
# the fixed lens set
# ----------------------------------------------------------------------

class TestLensSet:

    def test_six_lenses_with_every_field(self):
        assert tuple(L.LENSES) == LENS_IDS
        for lens_id, lens in L.LENSES.items():
            assert set(lens) == {"name_ja", "name_en", "questions_ja", "questions_en", "vocabulary", "hooks",
                                 "always"}
            assert lens["vocabulary"] == LENS_KEYWORDS[lens_id]
            assert len(lens["questions_ja"]) == len(lens["questions_en"]) >= 2
            assert lens["hooks"]

    def test_hooks_follow_the_design_table(self):
        assert L.LENSES["economics"]["hooks"] == ("per_unit", "per_unit_spread", "ratio", "numeric_tension")
        assert L.LENSES["competition"]["hooks"] == ("share", "share_change", "sum_vs_total")
        assert "gap_viewpoint" in L.LENSES["regulation"]["hooks"]


# ----------------------------------------------------------------------
# selection
# ----------------------------------------------------------------------

def ids(selected):
    return [lens_id for lens_id, _reason in selected]


class TestSelectLenses:

    def test_empty_ledger_keeps_only_the_always_lenses_in_tie_order(self):
        assert ids(L.select_lenses([], [], [], {}, 6)) == ["economics", "engineering", "regulation"]

    def test_max_lenses_caps_and_zero_selects_nothing(self):
        assert ids(L.select_lenses([], [], [], {}, 2)) == ["economics", "engineering"]
        assert L.select_lenses([], [], [], {}, 0) == []

    def test_competition_needs_two_entities_a_hook_or_its_vocabulary(self):
        one = [fact("f001", "A社", "売上高", 2023, 1, "億円")]
        assert "competition" not in ids(L.select_lenses([], one, [], {}, 6))
        two = one + [fact("f002", "B社", "売上高", 2023, 2, "億円")]
        assert "competition" in ids(L.select_lenses([], two, [], {}, 6))
        hooked = [finding("x001", "share", "A社のシェア")]
        assert "competition" in ids(L.select_lenses(hooked, one, [], {}, 6))
        words = [statement("c0001", "首位の企業がシェアを伸ばした")]
        assert "competition" in ids(L.select_lenses([], one, words, {}, 6))

    def test_history_and_base_rate_need_growth_or_forecast(self):
        plain = [fact("f001", "A社", "売上高", 2023, 1, "億円")]
        chosen = ids(L.select_lenses([], plain, [], {}, 6))
        assert "history" not in chosen and "base_rate" not in chosen
        fc = [fact("f001", "A社", "売上高", 2030, 1, "億円", forecast=True)]
        chosen = ids(L.select_lenses([], fc, [], {}, 6))
        assert "history" in chosen and "base_rate" in chosen
        rate = [fact("f001", "", "市場規模 年平均成長率", 2023, 5, "%")]
        assert "history" in ids(L.select_lenses([], rate, [], {}, 6))
        growth = [finding("x001", "growth", "A社の売上高の年平均成長率")]
        assert "base_rate" in ids(L.select_lenses(growth, plain, [], {}, 6))

    def test_hooked_findings_add_their_interest(self):
        f = [finding("x001", "per_unit", "1台あたり", interest=0.9),
             finding("x002", "ratio", "比", interest=0.3)]
        chosen = L.select_lenses(f, [], [], {}, 6)
        assert ids(chosen)[0] == "economics"
        assert "関連する突き合わせ x001, x002" in dict(chosen)["economics"]
        assert "点数 2.70" in dict(chosen)["economics"]      # 1 + 0.9 + 0.3 + 0.5 (silent body)

    def test_only_the_top_three_hooked_findings_count(self):
        f = [finding(f"x00{i}", "per_unit", "単価", interest=0.5) for i in range(1, 6)]
        reason = dict(L.select_lenses(f, [], [], {}, 6))["economics"]
        assert "点数 3.00" in reason                           # 1 + 3 * 0.5 + 0.5

    def test_gap_viewpoint_bonus_goes_to_its_lens(self):
        gap = [finding("x001", "gap_viewpoint", "規制に当たるもの: 0件", interest=0.0, lens_hint="regulation")]
        chosen = L.select_lenses(gap, [], [], {}, 6)
        assert ids(chosen)[0] == "regulation"
        assert "台帳に無い視点" in dict(chosen)["regulation"]
        assert "台帳に無い視点" not in dict(chosen)["economics"]

    def test_body_silence_bonus(self):
        body = {"1": "価格とコストの話が本文に十分ある。"}
        chosen = L.select_lenses([], [], [], body, 6)
        assert ids(chosen) == ["engineering", "regulation", "economics"]
        assert "本文に関連語なし" not in dict(chosen)["economics"]
        assert "本文に関連語なし" in dict(chosen)["engineering"]

    def test_vocabulary_in_the_ledger_makes_a_lens_applicable(self):
        words = [statement("c0001", "過去の前例では普及が遅れた")]
        assert "history" in ids(L.select_lenses([], [], words, {}, 6))

    def test_deterministic(self):
        facts, statements, calcs, findings = ledger()
        first = L.select_lenses(findings, facts, statements, {"1": "本文"}, 6)
        assert first == L.select_lenses(list(reversed(findings)), facts, statements, {"1": "本文"}, 6)


# ----------------------------------------------------------------------
# the digest
# ----------------------------------------------------------------------

class TestDigest:

    def test_block_order_ids_and_numbers(self):
        facts, statements, calcs, findings = ledger()
        d = L.ledger_digest(facts, statements, calcs, findings, language="ja", max_chars=5000)
        text = d["text"]
        heads = [text.index(h) for h in ("[説明が必要な点]", "[計算]", "[台帳]", "[記述]")]
        assert heads == sorted(heads)
        assert text.splitlines()[1].startswith("x001 予測の伸び 35.0% は過去の伸び 18.4% の 1.9倍 [k001,k002]")
        assert d["ids"] == {"x001", "x002", "x003", "k001", "k002", "k003", "f001", "f002", "f003", "f004",
                            "c0003", "c0004"}
        # count calcs are told by their finding: no own line
        assert not any(line.startswith("k003") for line in text.splitlines())
        assert {"35", "18.4", "18", "1.9", "2", "120", "150", "6.1", "12", "432", "2020", "2024", "2025"} <= d["numbers"]
        # digits of ids are not numbers
        assert "001" not in d["numbers"] and "0003" not in d["numbers"]
        assert d["items"] == len(d["lines"]) == 11
        assert d["lines"]["c0003"] == "c0003 「補助金の縮小が2025年に予定されている」（第2章）"

    def test_fact_order_findings_first_then_key_numbers_then_importance(self):
        facts, statements, calcs, findings = ledger()
        d = L.ledger_digest(facts, statements, calcs, findings, language="ja", max_chars=5000)
        fact_lines = [line.split()[0] for line in d["text"].splitlines() if re.match(r"f\d{3} ", line)]
        # x001 -> f002, x002 -> f004, the calcs of x001 -> f001, then f003 by importance
        assert fact_lines == ["f002", "f004", "f001", "f003"]
        assert "f002 国内EV販売台数 2024年 12万台（公表、実績）" in d["text"]

    def test_finding_line_carries_the_explanation_candidates(self):
        facts, statements, calcs, findings = ledger()
        d = L.ledger_digest(facts, statements, calcs, findings, language="ja", max_chars=5000)
        assert "x002 B社の売上高 2023年は出典によって 120億円 と 150億円（理由の候補: 公表時期が違う）" in d["text"]

    def test_lines_are_at_most_120_characters(self):
        facts, statements, calcs, findings = ledger()
        statements.append(statement("c0009", "長い記述" * 60))
        findings.append(finding("x009", "growth", "長い見出し" * 40, interest=0.1, calcs=("k001",)))
        d = L.ledger_digest(facts, statements, calcs, findings, language="ja", max_chars=5000)
        assert max(len(line) for line in d["text"].splitlines()) <= 120
        assert d["lines"]["x009"].endswith("… [k001]")

    @pytest.mark.parametrize("cap", [200, 600, 1500, 3500])
    def test_the_cap_is_respected(self, cap):
        facts, statements, calcs, findings = ledger()
        many = findings + [finding(f"x1{i:02d}", "growth", f"成長の発見その{i}の説明文です", interest=0.3)
                           for i in range(60)]
        d = L.ledger_digest(facts, statements, calcs, many, language="ja", max_chars=cap)
        assert len(d["text"]) <= cap

    def test_every_block_keeps_its_share_when_findings_are_many(self):
        facts, statements, calcs, findings = ledger()
        many = findings + [finding(f"x1{i:02d}", "growth", f"成長の発見その{i}の説明文ですがとても長い説明になっている",
                                   interest=0.3) for i in range(80)]
        d = L.ledger_digest(facts, statements, calcs, many, language="ja", max_chars=3500)
        for header in ("[説明が必要な点]", "[計算]", "[台帳]", "[記述]"):
            assert header in d["text"]
        assert "f002" in d["ids"] and "c0003" in d["ids"]

    def test_digest_caps(self):
        assert L.digest_cap() == 5000
        assert L.digest_cap(saving=True) == 3500
        assert L.digest_cap(local_small_context=True) == 3500
        assert L.small_context(True, None) is True
        assert L.small_context(True, 4096) is True
        assert L.small_context(True, 8192) is False
        assert L.small_context(False, None) is False

    def test_empty_ledger(self):
        d = L.ledger_digest([], [], [], [], language="ja", max_chars=5000)
        assert d == {"text": "", "ids": set(), "numbers": set(), "lines": {}, "items": 0}
        assert L.digest_items(d) == 0
        assert L.digest_items(None) == 0

    def test_english_headers_and_labels(self):
        facts, statements, calcs, findings = ledger()
        d = L.ledger_digest(facts, statements, calcs, findings, language="en", max_chars=5000)
        assert d["text"].startswith("[Points to explain] (found by cross-checking)\nx001 EN 予測の伸び")
        assert "[Calculations] (computed by the program)" in d["text"]
        assert "(published, actual)" in d["text"]
        assert 'c0003 "補助金の縮小が2025年に予定されている" (chapter 2)' in d["text"]

    def test_number_normalisation(self):
        assert L.normalize_number("12,300") == "12300"
        assert L.normalize_number("12.0") == "12"
        assert L.normalize_number("0.50") == "0.5"
        assert L.normalize_number("007") == "7"
        assert L.number_tokens("x002 と k013 は 1,520 と ３５.０%") == ["1520", "35"]


# ----------------------------------------------------------------------
# the prompt
# ----------------------------------------------------------------------

class TestPrompt:

    def test_japanese_prompt(self):
        system, user = L.lens_prompt("engineering", "国内EV市場", "x001 予測の伸び", "ja")
        assert system.startswith("あなたは工学（ボトルネック）の専門家です。")
        assert "台帳にない数字は書きません。" in system and system.endswith(UNTRUSTED_NOTE)
        assert user.splitlines()[0] == "視点ID: engineering"
        assert "テーマ: 国内EV市場" in user
        assert "少なくとも1つは、台帳の主な見立てと逆向きの仮説にしてください。" in user
        for q in L.LENSES["engineering"]["questions_ja"]:
            assert f"- {q}" in user
        for n in range(1, 9):
            assert f"\n{n}. " in user
        assert "# 例（別のテーマ）\n{\"hypotheses\":[{\"statement\":\"宅配便の取扱個数" in user
        json.loads(user.split("# 例（別のテーマ）\n")[1].split("\n")[0])      # the example is valid JSON
        assert "# 台帳\nx001 予測の伸び\n" in user
        assert user.endswith('JSON だけ: {"hypotheses":[...]}')

    def test_english_prompt(self):
        system, user = L.lens_prompt("base_rate", "EV market", "x001 pace", "en")
        assert system.startswith("You are an expert in base rates.") and UNTRUSTED_NOTE in system
        assert user.splitlines()[0] == "Lens ID: base_rate"
        assert "At least one of them must run against the ledger's main view." in user
        json.loads(user.split("# Example (another topic)\n")[1].split("\n")[0])


# ----------------------------------------------------------------------
# parsing
# ----------------------------------------------------------------------

ONE = {"statement": "充電設備の不足が伸びを抑えるのではないか", "because": ["x001", "f002"],
       "if_true": "見通しは下がる", "disconfirm": "設備が足りているという統計", "query": "充電設備 整備 進捗",
       "effect": "breaks_premise"}


class TestParse:

    def test_plain_object(self):
        hyps, dropped = L.parse_lens_reply(json.dumps({"hypotheses": [ONE]}, ensure_ascii=False), "engineering", {})
        assert dropped == []
        (h,) = hyps
        assert h["lens"] == "engineering" and h["layer"] == "hypothesis" and h["id"] == ""
        assert h["statement"] == ONE["statement"] and h["because"] == ["x001", "f002"]
        assert h["effect"] == "breaks_premise" and h["status"] is None and h["check"] is None

    def test_fenced_with_text_around(self):
        text = "以下です。\n```json\n" + json.dumps({"hypotheses": [ONE]}, ensure_ascii=False) + "\n```\n以上"
        hyps, _d = L.parse_lens_reply(text, "engineering", {})
        assert len(hyps) == 1

    def test_list_form(self):
        text = json.dumps([ONE, dict(ONE, statement="別の仮説ではないか")], ensure_ascii=False)
        hyps, _d = L.parse_lens_reply(text, "history", {})
        assert [h["statement"] for h in hyps] == [ONE["statement"], "別の仮説ではないか"]

    def test_japanese_key_aliases(self):
        item = {"仮説": "補助金が\n終わると需要が落ちるのではないか", "根拠": "x001, c0003", "検索語": "補助金 終了 需要"}
        hyps, _d = L.parse_lens_reply(json.dumps({"仮説": [item]}, ensure_ascii=False), "regulation", {})
        (h,) = hyps
        assert h["statement"] == "補助金が 終わると需要が落ちるのではないか"
        assert h["because"] == ["x001", "c0003"] and h["query"] == "補助金 終了 需要"
        assert h["effect"] == "minor"

    def test_nfkc_and_case(self):
        item = dict(ONE, statement="ＥＶの伸びが鈍るのではないか", because=["X001", "Ｆ002"])
        (h,), _d = L.parse_lens_reply(json.dumps([item], ensure_ascii=False), "economics", {})
        assert h["statement"] == "EVの伸びが鈍るのではないか" and h["because"] == ["x001", "f002"]

    @pytest.mark.parametrize("garbage", ["", "了解しました。仮説は思いつきません。", "{not json", "[1, 2",
                                         '{"answer": 42}', None])
    def test_garbage_is_no_json(self, garbage):
        hyps, dropped = L.parse_lens_reply(garbage, "economics", {})
        assert hyps == [] and [d["reason"] for d in dropped] == ["no_json"]

    def test_at_most_three_per_lens_and_empty_items(self):
        items = [dict(ONE, statement=f"仮説{i}ではないか") for i in range(5)] + [{"because": ["x001"]}, "text"]
        hyps, dropped = L.parse_lens_reply(json.dumps({"hypotheses": items}, ensure_ascii=False), "economics", {})
        assert len(hyps) == 3
        assert [d["reason"] for d in dropped] == ["over_limit", "over_limit", "empty", "not_object"]

    def test_think_blocks_are_ignored(self):
        text = "<think>{\"hypotheses\": []} 考え中</think>" + json.dumps({"hypotheses": [ONE]}, ensure_ascii=False)
        hyps, _d = L.parse_lens_reply(text, "economics", {})
        assert len(hyps) == 1

    def test_single_object_without_list(self):
        hyps, _d = L.parse_lens_reply(json.dumps(ONE, ensure_ascii=False), "economics", {})
        assert len(hyps) == 1


# ----------------------------------------------------------------------
# the lens calls
# ----------------------------------------------------------------------

class Reply:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    """Scripted by the 視点ID: / Lens ID: marker; counts calls per LLM stage."""

    def __init__(self, replies=None, delay=0.0):
        self.replies = replies or {}
        self.delay = delay
        self.calls = []
        self.stages = Counter()
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0

    def generate(self, prompt, system_prompt=None, **kwargs):
        m = re.search(r"^(?:視点ID|Lens ID): (\S+)", prompt, re.M)
        lens = m.group(1) if m else "?"
        with self.lock:
            self.calls.append({"lens": lens, "system": system_prompt, "kwargs": kwargs,
                               "thread": threading.current_thread().name})
            self.stages[current_llm_stage()] += 1
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if self.delay:
                time.sleep(self.delay)
            reply = self.replies.get(lens, {"hypotheses": [dict(ONE, statement=f"{lens}の仮説ではないか")]})
            if callable(reply):
                reply = reply(prompt)
            if isinstance(reply, BaseException):
                raise reply
            return Reply(reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False))
        finally:
            with self.lock:
                self.active -= 1


def digest_of(n=6):
    facts, statements, calcs, findings = ledger()
    d = L.ledger_digest(facts, statements, calcs, findings, language="ja", max_chars=5000)
    assert d["items"] >= n
    return d


LENS_LIST = [(lid, "理由") for lid in ("economics", "engineering", "regulation", "history")]


class TestRunLenses:

    def test_one_call_per_lens_under_the_insight_stage_in_parallel(self):
        llm = FakeLLM(delay=0.05)
        hyps, runs = L.run_lenses(llm, LENS_LIST, "国内EV", digest_of(), language="ja", workers=4,
                                  should_stop=lambda: False)
        assert len(llm.calls) == 4
        assert llm.stages == Counter({"insight": 4})
        assert llm.max_active >= 2                       # really parallel
        assert all(c["kwargs"] == {"temperature": 0.5, "max_tokens": 900} for c in llm.calls)
        assert [r["lens"] for r in runs] == [lid for lid, _ in LENS_LIST]
        assert [r["status"] for r in runs] == ["ok"] * 4
        assert [h["id"] for h in hyps] == ["h01", "h02", "h03", "h04"]
        assert [h["lens"] for h in hyps] == [lid for lid, _ in LENS_LIST]
        assert all(r["parsed"] == r["kept"] == 1 and r["reason"] == "理由" for r in runs)

    def test_results_follow_lens_order_whatever_finishes_first(self):
        def slow(prompt):
            time.sleep(0.1)
            return {"hypotheses": [dict(ONE, statement="遅い仮説ではないか"), dict(ONE, statement="二つ目ではないか")]}
        llm = FakeLLM({"economics": slow})
        hyps, _runs = L.run_lenses(llm, LENS_LIST, "q", digest_of(), language="ja", workers=4,
                                   should_stop=lambda: False)
        assert [(h["id"], h["lens"]) for h in hyps[:3]] == [("h01", "economics"), ("h02", "economics"),
                                                            ("h03", "engineering")]

    def test_workers_one_is_serial(self):
        llm = FakeLLM(delay=0.02)
        L.run_lenses(llm, LENS_LIST, "q", digest_of(), language="ja", workers=1, should_stop=lambda: False)
        assert llm.max_active == 1 and len(llm.calls) == 4

    def test_failed_and_no_json_lenses_without_retry(self):
        llm = FakeLLM({"economics": RuntimeError("backend down"), "engineering": "仮説はありません"})
        hyps, runs = L.run_lenses(llm, LENS_LIST, "q", digest_of(), language="ja", workers=2,
                                  should_stop=lambda: False)
        assert len(llm.calls) == 4                       # no parse retry
        by = {r["lens"]: r for r in runs}
        assert by["economics"]["status"] == "failed" and "RuntimeError: backend down" in by["economics"]["error"]
        assert by["engineering"]["status"] == "no_json" and by["engineering"]["dropped"][0]["reason"] == "no_json"
        assert [h["lens"] for h in hyps] == ["regulation", "history"]
        assert [h["id"] for h in hyps] == ["h01", "h02"]

    def test_should_stop_before_each_submission(self):
        asked = []

        def stop():
            asked.append(1)
            return len(asked) > 2
        llm = FakeLLM()
        hyps, runs = L.run_lenses(llm, LENS_LIST, "q", digest_of(), language="ja", workers=1, should_stop=stop)
        assert len(llm.calls) == 2
        assert [r["status"] for r in runs] == ["ok", "ok", "skipped_time", "skipped_time"]
        assert len(hyps) == 2

    def test_small_digest_skips_every_lens(self):
        small = L.ledger_digest([], [statement("c0001", "記述")], [], [], language="ja", max_chars=5000)
        llm = FakeLLM()
        hyps, runs = L.run_lenses(llm, LENS_LIST, "q", small, language="ja", workers=2, should_stop=lambda: False)
        assert hyps == [] and llm.calls == []
        assert {r["status"] for r in runs} == {"skipped_small"}

    def test_cancel_propagates(self):
        llm = FakeLLM({"engineering": RunCancelled("stop")})
        with pytest.raises(RunCancelled):
            L.run_lenses(llm, LENS_LIST, "q", digest_of(), language="ja", workers=1, should_stop=lambda: False)
        assert len(llm.calls) == 2                       # nothing submitted after the cancel

    def test_unknown_lens_ids_are_ignored(self):
        llm = FakeLLM()
        hyps, runs = L.run_lenses(llm, [("astrology", "x"), ("economics", "y")], "q", digest_of(),
                                  language="ja", workers=2, should_stop=lambda: False)
        assert [r["lens"] for r in runs] == ["economics"] and len(llm.calls) == 1

    def test_english_marker(self):
        llm = FakeLLM()
        L.run_lenses(llm, [("economics", "")], "q", digest_of(), language="en", workers=1,
                     should_stop=lambda: False)
        assert llm.calls[0]["lens"] == "economics"
        assert llm.calls[0]["system"].startswith("You are an expert in economics")
