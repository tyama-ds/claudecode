"""
Screening and ranking of the lens hypotheses (insight/rank.py): every
reject code, the field cleaning, the score formula, lens diversity, the
per-lens cap and the swap-in rule. No LLM, no Web.
"""

import pytest

from deep_research_tool.insight import rank as R
from deep_research_tool.insight.lenses import ledger_digest, new_hypothesis

GOV = "https://www.meti.go.jp/a"


def fact(fid, entity, metric, year, value, unit, *, key_number=False, ledger_id=None, importance=0.5):
    return {"id": fid, "layer": "fact", "ledger_id": ledger_id, "key_number": key_number, "entity": entity,
            "entity_key": entity.lower() if entity else "市場", "metric": metric, "metric_key": metric,
            "base_metric": metric, "scope": "", "period": str(year), "year": year, "granularity": "annual",
            "fiscal": False, "span": None, "forecast": False, "value": value, "unit": unit, "base_unit": unit,
            "factor": 1.0, "base_value": value, "basis": "公表", "evidence_id": "e" + fid, "url": GOV,
            "canonical_url": GOV, "title": "", "raw_text": "", "published_date": "", "sections": ["1"],
            "importance": importance}


def finding(xid, kind, title, interest, calcs=(), facts=()):
    return {"id": xid, "layer": "calc", "key": "key-" + xid, "kind": kind, "title": title, "title_en": title,
            "facts": list(facts), "statements": [], "calcs": list(calcs), "quotes": [], "explanations": [],
            "severity": "medium", "surprise": 0.5, "interest": interest, "sections": ["1"], "lens_hint": None}


def calc(cid, label, display, inputs=()):
    return {"id": cid, "layer": "calc", "key": "key-" + cid, "rule": "growth", "label": label, "label_en": label,
            "value": 0.1, "unit": "%", "display": display, "display_en": display, "formula": "", "args": {},
            "inputs": list(inputs), "sections": ["1"]}


FACTS = [fact("f001", "", "国内EV販売台数", 2020, 6.1, "万台"),
         fact("f002", "", "国内EV販売台数", 2024, 12.0, "万台", key_number=True),
         fact("f003", "A社", "売上高", 2023, 432, "億円"),
         fact("f004", "B社", "売上高", 2023, 150, "億円", ledger_id="c0101")]
CALCS = [calc("k001", "国内EV販売台数の年平均成長率（2020→2024年、4年）", "18.4%", ("f001", "f002"))]
FINDINGS = [finding("x001", "pace", "予測の伸び 35.0% は過去の伸び 18.4% の 1.9倍", 0.9, ("k001",), ("f002",)),
            finding("x002", "discrepancy", "B社の売上高は出典によって 120億円 と 150億円", 0.6, (), ("f004",)),
            finding("x003", "growth", "A社の売上高が拡大した", 0.4, (), ("f003",)),
            finding("x004", "ratio", "A社とB社の売上高の比", 0.1, (), ("f003", "f004"))]
STATEMENTS = [{"id": "c0003", "layer": "fact", "text": "補助金の縮小が2025年に予定されている", "sections": ["3"],
               "urls": [GOV], "evidence_ids": [], "importance": 0.7}]
DIGEST = ledger_digest(FACTS, STATEMENTS, CALCS, FINDINGS, language="ja", max_chars=5000)
KNOWN = ["補助金の縮小が2025年に予定されている。充電設備の整備が進んでいる。"] + [f["title"] for f in FINDINGS]


def hyp(statement, because=("x001",), *, lens="engineering", if_true="見通しの伸びは前提より低くなる",
        disconfirm="充電設備の整備が販売の伸びを上回っているという記述", query="充電設備 整備計画 進捗", effect="breaks_premise"):
    return new_hypothesis(lens, statement, because=list(because), if_true=if_true, disconfirm=disconfirm,
                          query=query, effect=effect)


GOOD = "充電設備の整備の遅れが2027年以降の伸びを抑えるのではないか"


def screened(*hyps, known=KNOWN, digest=DIGEST):
    kept, rejected = R.screen(list(hyps), digest=digest, known_texts=list(known))
    return kept, rejected


def reason(h):
    _kept, rejected = screened(h)
    return rejected[0]["reject_reason"] if rejected else None


# ----------------------------------------------------------------------
# screening
# ----------------------------------------------------------------------

class TestRejectCodes:

    def test_a_good_hypothesis_is_kept(self):
        kept, rejected = screened(hyp(GOOD))
        assert rejected == [] and kept[0]["status"] is None
        assert set(kept[0]["scores"]) == {"novelty", "checkable", "grounding", "contrarian"}

    def test_no_basis(self):
        assert reason(hyp(GOOD, because=())) == "no_basis"
        assert reason(hyp(GOOD, because=("f999", "x777"))) == "no_basis"

    def test_ids_in_the_statement_move_to_because(self):
        kept, _r = screened(hyp("充電設備の整備の遅れ（x001）が2027年以降の伸びを抑えるのではないか", because=()))
        (h,) = kept
        assert h["because"] == ["x001"]
        assert h["statement"] == "充電設備の整備の遅れが2027年以降の伸びを抑えるのではないか"

    def test_because_keeps_only_digest_ids(self):
        kept, _r = screened(hyp(GOOD, because=("x001", "f999", "k001")))
        assert kept[0]["because"] == ["x001", "k001"]

    def test_new_number(self):
        assert reason(hyp("充電設備の不足で伸びが 25% 下がるのではないか")) == "new_number"
        assert reason(hyp(GOOD, if_true="販売は 30万台 にとどまる")) == "new_number"

    def test_years_small_integers_and_shown_numbers_are_allowed(self):
        assert reason(hyp("2030年までに充電設備の整備が3倍にならなければ伸びが鈍るのではないか")) is None
        assert reason(hyp("見通しの 35.0% は過去の 18.4% より高すぎる可能性がある")) is None
        # a rounded shown value is not a new number
        assert reason(hyp("見通しの伸びは過去の約18%の倍に近く、補助金の終了で鈍る可能性がある")) is None

    @pytest.mark.parametrize("text", ["図3の通り充電設備が不足しているのではないか",
                                      "表 2 にある設備の不足が伸びを抑えるのではないか",
                                      "[SOURCE 3] の設備不足が伸びを抑えるのではないか",
                                      "https://example.com の統計では設備不足ではないか"])
    def test_figure_or_citation(self, text):
        assert reason(hyp(text)) == "figure_or_citation"

    def test_announcement_is_not_a_table(self):
        assert reason(hyp("政府の発表2030年目標に対して充電設備の整備が遅れているのではないか")) is None

    def test_too_long_is_never_truncated(self):
        long = "充電設備の整備の遅れが" + "地方の" * 40 + "伸びを抑えるのではないか"
        _k, rejected = screened(hyp(long))
        assert rejected[0]["reject_reason"] == "too_long"
        assert rejected[0]["statement"] == long

    @pytest.mark.parametrize("word", ["確実に", "必ず", "明らかに", "証明"])
    def test_assertive(self, word):
        assert reason(hyp(f"充電設備の整備の遅れが{word}伸びを抑えるのではないか")) == "assertive"

    def test_restates_ledger(self):
        assert reason(hyp("補助金の縮小が2025年に予定されているのではないか", because=("c0003",))) == "restates_ledger"
        assert reason(hyp("予測の伸び 35.0% は過去の伸び 18.4% の 1.9倍ではないか")) == "restates_ledger"

    def test_restates_a_body_sentence(self):
        body = "国内の充電設備は2030年に向けて整備が急がれている。別の話題。"
        assert reason(hyp("国内の充電設備は2030年に向けて整備が急がれているのではないか")) is None
        _k, rejected = screened(hyp("国内の充電設備は2030年に向けて整備が急がれているのではないか"), known=[body])
        assert rejected[0]["reject_reason"] == "restates_ledger"

    def test_duplicate_keeps_the_higher_scored(self):
        a = hyp(GOOD, effect="minor")
        b = hyp("充電設備の整備の遅れが2027年以降の伸びを強く抑えるのではないか", effect="reverses")
        kept, rejected = screened(a, b)
        assert kept == [b] and rejected == [a]
        assert a["reject_reason"] == "duplicate" and a["status"] == "rejected"

    def test_the_first_failing_code_is_reported(self):
        # no basis AND a figure reference: no_basis comes first in the table
        assert reason(hyp("図3の通り設備が不足しているのではないか", because=())) == "no_basis"

    def test_kept_and_rejected_keep_input_order(self):
        hs = [hyp(GOOD, lens="economics"), hyp("図1の通りではないか"),
              hyp("補助金の終了が地方の需要を冷やすのではないか", because=("c0003",), lens="regulation")]
        kept, rejected = screened(*hs)
        assert kept == [hs[0], hs[2]] and rejected == [hs[1]]


class TestCleaning:

    def test_long_if_true_and_disconfirm_are_emptied(self):
        kept, _r = screened(hyp(GOOD, if_true="結論が" + "とても" * 50 + "変わる", disconfirm="x" * 101))
        assert kept[0]["if_true"] == "" and kept[0]["disconfirm"] == ""
        assert kept[0]["scores"]["checkable"] == 0.5

    def test_query_sanitising(self):
        kept, _r = screened(hyp(GOOD, query='site:example.com "充電設備" https://x.example/y 「整備計画」 進捗 国内 '
                                          '設置台数 補助金 自治体 公共 急速充電器 普及率'))
        q = kept[0]["query"]
        assert "site:" not in q and "http" not in q and '"' not in q and "「" not in q
        assert len(q) <= 40 and q.startswith("充電設備 整備計画 進捗")

    def test_empty_query_becomes_keywords(self):
        kept, _r = screened(hyp(GOOD, query=""))
        assert kept[0]["query"] and len(kept[0]["query"]) <= 40

    def test_invalid_effect_becomes_minor(self):
        h = hyp(GOOD)
        h["effect"] = "huge"
        kept, _r = screened(h)
        assert kept[0]["effect"] == "minor"

    def test_markdown_is_removed(self):
        kept, _r = screened(hyp("**充電設備**の整備の遅れが # 2027年以降の伸びを抑えるのではないか"))
        assert kept[0]["statement"] == "充電設備の整備の遅れが 2027年以降の伸びを抑えるのではないか"

    def test_contrarian_against_the_digest_line(self):
        # x001 reads "予測の伸び … 過去の伸び": "up"
        down = hyp("充電設備の不足で販売台数が減少し、市場が縮小するのではないか", because=("x001",))
        up = hyp("充電設備の整備で販売台数がさらに拡大するのではないか", because=("x001",))
        kept, _r = screened(down, up)
        assert down["scores"]["contrarian"] == 1.0 and up["scores"]["contrarian"] == 0.0


# ----------------------------------------------------------------------
# ranking
# ----------------------------------------------------------------------

def ranked(hyps, k=3, per_lens=2, findings=FINDINGS, key_number_ids=()):
    return R.rank_hypotheses(hyps, findings, FACTS, k=k, per_lens=per_lens, key_number_ids=key_number_ids)


def scored(because, *, effect="breaks_premise", novelty=0.5, query="q", disconfirm="d", contrarian=0.0,
           lens="economics", statement="仮説ではないか"):
    h = new_hypothesis(lens, statement, because=list(because), disconfirm=disconfirm, query=query, effect=effect)
    h["scores"] = {"novelty": novelty, "contrarian": contrarian}
    return h


class TestScores:

    def test_formula(self):
        h = scored(["x001", "f003"], effect="reverses", novelty=0.7, contrarian=1.0)
        ranked([h])
        sc = h["scores"]
        assert sc["anchor"] == 1.0 and sc["effect"] == 1.0 and sc["checkable"] == 1.0
        assert sc["grounding"] == pytest.approx(0.8)
        assert sc["total"] == pytest.approx(0.30 + 0.20 + 0.20 * 0.7 + 0.15 + 0.10 * 0.8 + 0.05)

    @pytest.mark.parametrize("because,anchor", [(["x002"], 1.0), (["x004"], 0.5), (["k001"], 0.5),
                                                (["f002"], 1.0), (["f003"], 0.0), (["c0003"], 0.0),
                                                (["f004"], 1.0)])
    def test_anchor(self, because, anchor):
        h = scored(because)
        ranked([h], key_number_ids=("c0101",))
        assert h["scores"]["anchor"] == anchor

    def test_checkable_and_grounding(self):
        h = scored(["x001"], query="", disconfirm="")
        ranked([h])
        assert h["scores"]["checkable"] == 0.0 and h["scores"]["grounding"] == pytest.approx(0.6)
        many = scored(["x001", "x002", "f001", "f002", "k001"])
        ranked([many])
        assert many["scores"]["grounding"] == 1.0

    def test_effect_weights(self):
        assert R.EFFECT_WEIGHT == {"reverses": 1.0, "breaks_premise": 0.8, "shifts_number": 0.7, "minor": 0.2}

    def test_contrarian_from_the_finding_title_when_not_screened(self):
        h = new_hypothesis("history", "A社の売上高はこの先縮小するのではないか", because=["x003"], query="q",
                           disconfirm="d", effect="minor")
        ranked([h])
        assert h["scores"]["contrarian"] == 1.0


class TestSelection:

    def test_diversity_first_then_by_total(self):
        e1 = scored(["x001"], lens="economics", effect="reverses", novelty=0.9)
        e2 = scored(["x001"], lens="economics", effect="reverses", novelty=0.8)
        g1 = scored(["f003"], lens="engineering", effect="minor", novelty=0.1)
        r1 = scored(["f003"], lens="regulation", effect="minor", novelty=0.2)
        out = ranked([e1, e2, g1, r1], k=3)
        assert out == [e1, e2, g1, r1]
        assert [h["status"] for h in out] == ["selected", "not_selected", "selected", "selected"]
        assert (e1["rank"], r1["rank"], g1["rank"]) == (1, 2, 3)
        assert e2["rank"] is None

    def test_the_weakest_lens_is_left_out_when_k_is_short(self):
        # six lenses, five checks: the lens listed last holds the best one
        hs = [scored(["f003"], lens=lens, effect="minor", novelty=0.1 * i)
              for i, lens in enumerate(("engineering", "regulation", "history", "competition", "base_rate"), 1)]
        best = scored(["x002"], lens="economics", effect="reverses", novelty=0.9)    # no swap-in
        out = ranked(hs + [best], k=5)
        assert best["status"] == "selected" and best["rank"] == 1
        assert [h["lens"] for h in out if h["status"] == "not_selected"] == ["engineering"]

    def test_fill_by_total_with_the_per_lens_cap(self):
        hs = [scored(["x001"], lens="economics", novelty=0.9 - i * 0.01) for i in range(4)]
        hs.append(scored(["f003"], lens="engineering", effect="minor", novelty=0.0))
        ranked(hs, k=4, per_lens=2)
        assert [h["status"] for h in hs] == ["selected", "selected", "not_selected", "not_selected", "selected"]
        ranked(hs, k=4, per_lens=3)
        assert [h["status"] for h in hs] == ["selected", "selected", "selected", "not_selected", "selected"]

    def test_swap_in_for_the_top_finding(self):
        a = scored(["x002"], lens="economics", effect="reverses", novelty=0.9)
        b = scored(["x002"], lens="engineering", effect="reverses", novelty=0.8)
        top = scored(["x001"], lens="economics", effect="breaks_premise", novelty=0.5)
        ranked([a, b, top], k=2, per_lens=1)
        # per_lens 1: top (economics) was blocked; it replaces the lowest economics one
        assert top["scores"]["total"] >= 0.8 * b["scores"]["total"]
        assert (a["status"], b["status"], top["status"]) == ("not_selected", "selected", "selected")
        assert top["scores"]["swap_in"] == 1.0

    def test_swap_in_replaces_the_kth(self):
        a = scored(["x002"], lens="economics", effect="reverses", novelty=0.9)
        b = scored(["x002"], lens="engineering", effect="reverses", novelty=0.8)
        c = scored(["x002"], lens="regulation", effect="reverses", novelty=0.7)
        top = scored(["x001"], lens="history", effect="minor", novelty=0.9)
        ranked([a, b, c, top], k=3, per_lens=2)
        # a 0.89, b 0.87, c 0.85 fill the three places; top (0.73 >= 0.8 x 0.85) replaces c
        assert top["scores"]["total"] == pytest.approx(0.73)
        assert c["scores"]["total"] == pytest.approx(0.85)
        assert [h["status"] for h in (a, b, c, top)] == ["selected", "selected", "not_selected", "selected"]
        assert [h["rank"] for h in (a, b, c, top)] == [1, 2, None, 3]

    def test_no_swap_when_too_weak(self):
        a = scored(["x002"], lens="economics", effect="reverses", novelty=1.0)
        b = scored(["x002"], lens="engineering", effect="reverses", novelty=1.0)
        weak = scored(["x001"], lens="economics", effect="minor", novelty=0.0, query="", disconfirm="")
        ranked([a, b, weak], k=2, per_lens=1)
        assert weak["scores"]["total"] < 0.8 * b["scores"]["total"]
        assert weak["status"] == "not_selected" and a["status"] == b["status"] == "selected"

    def test_no_swap_when_the_top_finding_is_already_addressed(self):
        a = scored(["x001"], lens="economics", effect="reverses", novelty=0.9)
        b = scored(["x002"], lens="engineering", effect="reverses", novelty=0.8)
        c = scored(["x001"], lens="engineering", effect="minor", novelty=0.1)
        ranked([a, b, c], k=2)
        assert (a["status"], b["status"], c["status"]) == ("selected", "selected", "not_selected")

    def test_k_zero_and_rejected_hypotheses(self):
        a = scored(["x001"])
        r = scored(["x001"])
        r["status"], r["reject_reason"] = "rejected", "duplicate"
        out = ranked([a, r], k=0)
        assert a["status"] == "not_selected" and r["status"] == "rejected" and "total" not in r["scores"]
        assert out == [a, r]

    def test_equal_hypotheses_are_told_apart_by_identity(self):
        a = scored(["x001"], lens="economics")
        b = scored(["x001"], lens="economics")
        ranked([a, b], k=2, per_lens=2)
        assert a["status"] == b["status"] == "selected" and {a["rank"], b["rank"]} == {1, 2}

    def test_deterministic(self):
        def build():
            return [scored(["x001"], lens=lens, novelty=n) for lens, n in
                    (("economics", 0.5), ("engineering", 0.5), ("economics", 0.7), ("regulation", 0.5))]
        one, two = build(), build()
        ranked(one, k=3)
        ranked(two, k=3)
        assert [(h["status"], h["rank"]) for h in one] == [(h["status"], h["rank"]) for h in two]


class TestKnownTexts:

    def test_known_texts_for(self):
        texts = R.known_texts_for(STATEMENTS, FINDINGS, {"2": "本文二。", "1": "本文一。"})
        assert texts[0] == STATEMENTS[0]["text"] and FINDINGS[0]["title"] in texts
        assert texts[-2:] == ["本文一。", "本文二。"]

    def test_clean_inline_fallback(self):
        assert R._fallback_clean_inline("[リンク](https://x.y) の **太字** | # 見出し", 100) == "リンク の 太字 見出し"
        assert R._fallback_clean_inline("あ" * 10, 5) == "ああああ…"
