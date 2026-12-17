"""
The report-level claims ledger (claims_ledger.py) and the reweighting of
the chapters' budget shares (ScaleBudget.reweight_shares).

No LLM, no Web: the ledger is built from parts and chapter catalogs.
"""

import json
from types import SimpleNamespace

import pytest

from deep_research_tool import report_scale as rs
from deep_research_tool.chartkit import build_section_catalog
from deep_research_tool.claims_ledger import (CHAPTER_SUPPORT_BONUS, KEY_NUMBERS_EXCLUDED_BASIS,
                                              PRIMARY_BASIS_BONUS, SHARED_CLAIM_WEIGHT, ClaimsLedger,
                                              build_ledger, statement_units)
from deep_research_tool.evidence.locker import EvidenceLocker
from deep_research_tool.evidence.numerical_extractor import NumericalDataPoint

GOV = "https://www.stat.go.jp/x"
NEWS = "https://news.example.com/y"
BLOG = "https://blog.example.com/z"


def part(points, url=NEWS, score=0.8, text="本文", title="資料"):
    return SimpleNamespace(key_points=list(points), processed_content=text, source_url=url,
                           source_title=title, importance_score=score, relevance_score=score)


def dp(subject, metric, year, value, unit, url=NEWS, **kw):
    kw.setdefault("raw_text", f"{value}{unit}")
    return NumericalDataPoint(value=value, unit=unit, metric_name=metric, subject=subject,
                              year=year, source_url=url, source_title=url.split("/")[2], **kw)


def locker_with(tmp_path, rows):
    """rows: (url, section, importance) -> locker, {(url, section): id}"""
    locker = EvidenceLocker(research_id="t", output_dir=tmp_path)
    ids = {}
    for url, section, importance in rows:
        ev = locker.add_evidence(url=url, title=url.split("/")[2], content_excerpt="x",
                                 extracted_text=f"{url} {section}", section_reference=section)
        locker.update_importance(ev.id, importance)
        ids[(url, section)] = ev.id
    return locker, ids


def market_catalogs(with_alternative=True, new_forms=True):
    """Chapter 1 and chapter 2 both use the market size 2022-2024."""
    points = [
        dp("炭素繊維市場", "市場規模", 2022, 50, "億円", GOV, section_id="1", evidence_id="ev-gov"),
        dp("炭素繊維市場", "市場規模", 2023, 55, "億円", GOV, section_id="1", evidence_id="ev-gov"),
        dp("炭素繊維市場", "市場規模", 2024, 60, "億円", GOV, section_id="1", evidence_id="ev-gov"),
        dp("Toray", "売上高", 2024, 300, "億円", NEWS, section_id="2", evidence_id="ev-news"),
        dp("Teijin", "売上高", 2024, 200, "億円", NEWS, section_id="2", evidence_id="ev-news"),
    ]
    if with_alternative:
        points.append(dp("炭素繊維市場", "市場規模", 2024, 58, "億円", BLOG,
                         section_id="1", evidence_id="ev-blog"))
    return {
        "1": build_section_catalog(points, "1", new_forms=new_forms),
        # chapter 2 also cites the government page
        "2": build_section_catalog(points, "2", section_evidence_ids=["ev-gov"],
                                   new_forms=new_forms),
    }


class TestStatementClaims:

    def test_a_statement_two_chapters_share_is_one_claim_with_both_chapters(self):
        parts = {
            "1": [part(["航空機向け需要の回復が市場を押し上げている", "原料価格が上昇している"])],
            "2": [part(["航空機向け需要の回復が市場を押し上げている", "風力発電向けの採用が広がる"],
                       url=BLOG)],
        }
        ledger = build_ledger(parts, None, None)
        texts = [c["text"] for c in ledger.claims]
        assert texts == ["航空機向け需要の回復が市場を押し上げている", "原料価格が上昇している",
                         "風力発電向けの採用が広がる"]
        shared = ledger.claims[0]
        assert shared["kind"] == "statement"
        assert shared["origin_section"] == "1" and shared["sections"] == ["1", "2"]
        assert shared["source_urls"] == [NEWS, BLOG]
        assert ledger.claims[1]["sections"] == ["1"] and ledger.claims[2]["sections"] == ["2"]
        assert [c["id"] for c in ledger.claims] == ["c0001", "c0002", "c0003"]

    def test_a_near_identical_statement_counts_once(self):
        parts = {
            "1": [part(["国内の炭素繊維市場は2024年に2,000億円へ拡大した"])],
            "2": [part(["国内の炭素繊維市場は2024年に2,000億円に拡大した"], url=BLOG)],
        }
        ledger = build_ledger(parts, None, None)
        assert len(ledger.claims) == 1 and ledger.claims[0]["sections"] == ["1", "2"]

    def test_a_paraphrase_stays_separate(self):
        # the match is lexical (a documented limit)
        parts = {"1": [part(["需要は回復基調にある"])],
                 "2": [part(["引き合いが持ち直してきた"])]}
        assert len(build_ledger(parts, None, None).claims) == 2

    def test_importance_is_the_source_score_raised_for_more_chapters(self):
        parts = {"1": [part(["共通の事実である点A"], score=0.6), part(["章1だけの点B"], score=0.6)],
                 "2": [part(["共通の事実である点A"], url=BLOG, score=0.4)]}
        ledger = build_ledger(parts, None, None)
        shared, single = ledger.claims
        assert single["importance"] == pytest.approx(0.6)
        assert shared["importance"] == pytest.approx(0.6 + CHAPTER_SUPPORT_BONUS)

    def test_the_locker_gives_the_evidence_ids(self, tmp_path):
        locker, ids = locker_with(tmp_path, [(NEWS, "1", 0.9), (BLOG, "2", 0.3)])
        parts = {"1": [part(["点A についての記述"], url=NEWS, score=0)],
                 "2": [part(["点A についての記述"], url=BLOG, score=0)]}
        claim = build_ledger(parts, locker, None).claims[0]
        assert claim["evidence_ids"] == [ids[(NEWS, "1")], ids[(BLOG, "2")]]
        # a part without a score takes the locker's
        assert claim["importance"] == pytest.approx(0.9 + CHAPTER_SUPPORT_BONUS)

    def test_a_source_without_key_points_counts_once(self):
        ledger = build_ledger({"1": [part([], text="要点のない資料の本文。" * 40)]}, None, None)
        assert len(ledger.claims) == 1 and len(ledger.claims[0]["text"]) <= 200

    def test_stored_dicts_are_accepted(self):
        # a resumed run reads the parts back from the session
        stored = {"title": "資料", "url": NEWS, "content": "本文", "key_points": ["点A の記述"],
                  "relevance_score": 0.7, "importance_score": 0.5}
        claim = build_ledger({"1": [stored]}, None, None).claims[0]
        assert claim["text"] == "点A の記述" and claim["importance"] == pytest.approx(0.5)
        assert claim["source_urls"] == [NEWS]

    def test_no_parts_and_no_catalogs_is_an_empty_ledger(self):
        ledger = build_ledger({"1": [], "2": []}, None, None)
        assert ledger.claims == [] and ledger.weights() == {"1": 0.0, "2": 0.0}
        assert ledger.key_numbers() == [] and ledger.profile_texts("1") == []
        assert build_ledger(None, None, None).claims == []


class TestNumericClaims:

    def test_a_value_two_chapters_use_is_one_claim(self):
        ledger = build_ledger({"1": [], "2": []}, None, market_catalogs())
        market = [c for c in ledger.numeric() if c["metric"] == "市場規模"]
        assert sorted(c["period"] for c in market) == ["2022", "2023", "2024"]
        for claim in market:
            assert claim["origin_section"] == "1" and claim["sections"] == ["1", "2"]
            assert claim["unit"] == "億円" and claim["basis"] == "公表"
            assert claim["evidence_ids"] == ["ev-gov"] and claim["source_urls"] == [GOV]
            assert claim["series_ref"]["section"] == "1"
            assert claim["series_ref"]["key"].startswith("ts")
            assert claim["derived_from"] == []
        by_period = {c["period"]: c for c in market}
        assert by_period["2024"]["value"] == 60
        assert by_period["2024"]["series_ref"]["index"] == 2
        assert "60" in by_period["2024"]["text"] and "億円" in by_period["2024"]["text"]

    def test_the_other_sources_value_is_kept_as_an_alternative(self):
        ledger = build_ledger({"1": [], "2": []}, None, market_catalogs())
        claim = next(c for c in ledger.numeric()
                     if c["metric"] == "市場規模" and c["period"] == "2024")
        assert claim["value"] == 60                      # the primary source's value
        assert claim["alternatives"] == [
            {"value": 58.0, "unit": "億円", "evidence_id": "ev-blog", "url": BLOG, "basis": "二次"}]
        # the years with one source have none
        other = next(c for c in ledger.numeric()
                     if c["metric"] == "市場規模" and c["period"] == "2022")
        assert other["alternatives"] == []

    def test_without_the_new_forms_there_are_no_alternatives_but_the_claims_exist(self):
        ledger = build_ledger({"1": [], "2": []}, None, market_catalogs(new_forms=False))
        assert len([c for c in ledger.numeric() if c["metric"] == "市場規模"]) == 3
        assert all(c["alternatives"] == [] for c in ledger.numeric())

    def test_a_comparison_gives_one_claim_per_entity(self):
        ledger = build_ledger({"1": [], "2": []}, None, market_catalogs())
        sales = {c["entity"]: c for c in ledger.numeric() if c["metric"] == "売上高"}
        assert set(sales) == {"Toray", "Teijin"}
        assert sales["Toray"]["value"] == 300 and sales["Toray"]["period"] == "2024"
        assert sales["Toray"]["sections"] == ["2"]
        assert sales["Toray"]["series_ref"]["key"].startswith("cmp")

    def test_importance_rises_for_a_primary_basis_and_for_more_chapters(self, tmp_path):
        locker = EvidenceLocker(research_id="t", output_dir=tmp_path)
        cats = market_catalogs()
        gov_part = part(["政府統計の要点"], url=GOV, score=0.5)
        news_part = part(["報道の要点"], url=NEWS, score=0.5)
        ledger = build_ledger({"1": [gov_part], "2": [news_part]}, locker, cats)
        market = next(c for c in ledger.numeric() if c["metric"] == "市場規模")
        sales = next(c for c in ledger.numeric() if c["metric"] == "売上高")
        assert market["importance"] == pytest.approx(
            0.5 + PRIMARY_BASIS_BONUS + CHAPTER_SUPPORT_BONUS)
        assert sales["importance"] == pytest.approx(0.5)       # 二次, one chapter
        assert all(0.0 <= c["importance"] <= 1.0 for c in ledger.claims)

    def test_statement_ids_do_not_move_when_the_catalogs_arrive(self):
        parts = {"1": [part(["点A の記述", "点B の記述"])], "2": [part(["点C の記述"], url=BLOG)]}
        before = build_ledger(parts, None, None)
        after = build_ledger(parts, None, market_catalogs())
        assert [(c["id"], c["text"]) for c in after.statements()] == \
            [(c["id"], c["text"]) for c in before.claims]
        assert all(c["id"] > "c0003" for c in after.numeric())

    def test_catalogs_may_be_a_list(self):
        cats = market_catalogs()
        a = build_ledger({}, None, cats)
        b = build_ledger({}, None, list(cats.values()))
        assert [c["text"] for c in a.claims] == [c["text"] for c in b.claims]
        assert a.section_order == ["1", "2"]


class TestUses:

    def _ledger(self):
        parts = {"1": [part(["点A の記述", "共通の点 S の記述"], score=0.8)],
                 "2": [part(["共通の点 S の記述"], url=BLOG, score=0.8)],
                 "3": []}
        return build_ledger(parts, None, market_catalogs())

    def test_weights_name_every_chapter_and_follow_the_claims(self):
        ledger = self._ledger()
        w = ledger.weights()
        assert list(w) == ["1", "2", "3"] and w["3"] == 0.0
        assert w["1"] > w["2"] > 0
        # a shared claim counts in full for its origin and in part elsewhere
        only = build_ledger({"1": [part(["共通の点 S の記述"], score=0.5)],
                             "2": [part(["共通の点 S の記述"], url=BLOG, score=0.5)]}, None, None)
        importance = only.claims[0]["importance"]
        assert only.weights() == {"1": pytest.approx(importance),
                                  "2": pytest.approx(importance * SHARED_CLAIM_WEIGHT)}

    def test_profile_texts_are_the_chapters_claims_most_important_first(self):
        ledger = self._ledger()
        texts = ledger.profile_texts("2")
        assert texts and all(isinstance(t, str) and isinstance(s, float) for t, s in texts)
        assert [s for _t, s in texts] == sorted((s for _t, s in texts), reverse=True)
        shown = [t for t, _s in texts]
        assert "共通の点 S の記述" in shown                          # a statement of both chapters
        assert any("市場規模" in t for t in shown)                  # a number chapter 1 also has
        assert any("Toray" in t for t in shown)
        assert "点A の記述" not in shown
        assert ledger.profile_texts("9") == []

    def test_key_numbers_are_numeric_ranked_and_carry_value_and_source(self):
        ledger = self._ledger()
        numbers = ledger.key_numbers(8)
        assert len(numbers) == 5 and all(ledger.get(n["id"])["kind"] == "numeric" for n in numbers)
        assert [n["importance"] for n in numbers] == \
            sorted((n["importance"] for n in numbers), reverse=True)
        assert {"id", "label", "value", "unit", "source", "source_url", "text"} <= set(numbers[0])
        market = [n for n in numbers if n["metric"] == "市場規模"]
        assert [n["period"] for n in market] == ["2024", "2023", "2022"]   # the latest among equals
        assert market[0]["label"] == "炭素繊維市場 市場規模 2024"
        assert market[0]["value"] == 60 and market[0]["unit"] == "億円"
        assert market[0]["source_url"] == GOV and market[0]["source"]
        assert len(ledger.key_numbers(2)) == 2 and ledger.key_numbers(0) == []

    def test_key_numbers_do_not_spend_every_slot_on_one_series(self):
        # the government page is the most important source: its three
        # market values lead, but only two of them take a slot
        parts = {"1": [part(["政府統計の要点"], url=GOV, score=0.9)],
                 "2": [part(["報道の要点"], url=NEWS, score=0.8)]}
        ledger = build_ledger(parts, None, market_catalogs())
        top3 = ledger.key_numbers(3)
        assert [n["metric"] for n in top3] == ["市場規模", "市場規模", "売上高"]
        assert [n["period"] for n in top3[:2]] == ["2024", "2023"]
        # with slots left the third value is still offered
        assert len([n for n in ledger.key_numbers(8) if n["metric"] == "市場規模"]) == 3

    def test_save_and_load_round_trip(self, tmp_path):
        ledger = self._ledger()
        path = ledger.save(tmp_path / "out" / "claims_abc.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["version"] == 1 and len(data["claims"]) == len(ledger.claims)
        assert {"id", "kind", "origin_section", "sections", "text", "entity", "metric", "period",
                "value", "unit", "basis", "forecast", "evidence_ids", "source_urls", "importance",
                "alternatives", "derived_from", "series_ref"} <= set(data["claims"][-1])
        assert not list((tmp_path / "out").glob("*.tmp"))
        loaded = ClaimsLedger.load(path)
        assert loaded.claims == ledger.claims
        assert loaded.weights() == ledger.weights()
        assert loaded.key_numbers() == ledger.key_numbers()
        assert loaded.profile_texts("2") == ledger.profile_texts("2")


class TestStatementUnits:
    """statement_units: the statements BEFORE the report-wide dedupe (the
    insight cross-checks read them); the ledger itself is unchanged."""

    SAME_UP = "国内の炭素繊維市場は2024年に2,000億円へ拡大した"
    SAME_UP_2 = "国内の炭素繊維市場は2024年に2,000億円に拡大した"

    def _parts(self):
        return {"1": [part([self.SAME_UP, "点A の記述"], url=NEWS, score=0)],
                "2": [part([self.SAME_UP_2], url=BLOG, score=0.4),
                      part([], url=GOV, score=0.5, text="要点のない資料の本文。" * 40)]}

    def test_every_statement_with_its_source_in_report_order(self, tmp_path):
        locker, ids = locker_with(tmp_path, [(NEWS, "1", 0.9), (BLOG, "2", 0.3)])
        units = statement_units(self._parts(), locker)
        assert [(u["text"][:12], u["section"], u["url"]) for u in units] == [
            (self.SAME_UP[:12], "1", NEWS), ("点A の記述", "1", NEWS),
            (self.SAME_UP_2[:12], "2", BLOG), (("要点のない資料の本文。" * 2)[:12], "2", GOV)]
        assert units[0]["text"] == self.SAME_UP and units[2]["text"] == self.SAME_UP_2
        # a part without a score takes the locker's; the part's own score wins
        assert units[0]["score"] == pytest.approx(0.9) and units[2]["score"] == pytest.approx(0.4)
        assert units[0]["evidence_id"] == ids[(NEWS, "1")] and units[3]["evidence_id"] == ""
        assert len(units[3]["text"]) <= 200
        assert set(units[0]) == {"text", "section", "url", "title", "score", "evidence_id"}
        # the ledger merged the two near-identical statements; the units keep both
        ledger = build_ledger(self._parts(), locker, None)
        assert len(ledger.statements()) == 3
        assert statement_units(None) == [] and statement_units({}) == []

    def test_the_ledger_is_the_same_with_or_without_them(self, tmp_path):
        from deep_research_tool.report.length_planner import dedupe_units
        locker, _ids = locker_with(tmp_path, [(NEWS, "1", 0.9), (BLOG, "2", 0.3)])
        parts, cats = self._parts(), market_catalogs()
        before = build_ledger(parts, locker, cats).to_dict()
        units = statement_units(parts, locker)
        units[0]["text"] = "書き換え"                   # the units are copies
        after = build_ledger(parts, locker, cats)
        assert after.to_dict() == before
        # the ledger's statements are the deduped units, in their order
        assert [c["text"] for c in after.statements()] == \
            dedupe_units([u["text"] for u in statement_units(parts, locker)])


class TestKeyNumberBasis:
    """D9: a value the program worked out (導出 / 推定) is never a key number."""

    @staticmethod
    def claim(cid, metric, period, basis, importance):
        return {"id": cid, "kind": "numeric", "text": f"A社 {metric} {period}", "entity": "A社",
                "metric": metric, "period": period, "value": 1.0, "unit": "億円", "basis": basis,
                "sections": ["1"], "source_urls": [NEWS], "importance": importance}

    def test_derived_and_estimated_values_are_skipped(self):
        ledger = ClaimsLedger([
            self.claim("c0001", "売上高 年平均成長率", "2020-2024", "導出", 1.0),
            self.claim("c0002", "売上高", "2022", "推定", 0.95),
            self.claim("c0003", "売上高", "2024", "公表", 0.9),
            self.claim("c0004", "営業利益", "2024", "二次", 0.5)])
        assert KEY_NUMBERS_EXCLUDED_BASIS == ("導出", "推定")
        assert [n["id"] for n in ledger.key_numbers(8)] == ["c0003", "c0004"]
        assert [n["id"] for n in ledger.key_numbers(8, exclude_basis=())] == \
            ["c0001", "c0002", "c0003", "c0004"]
        assert [n["id"] for n in ledger.key_numbers(1)] == ["c0003"]

    def test_an_interpolated_catalog_value_is_left_out(self):
        points = [
            dp("炭素繊維市場", "市場規模", 2022, 50, "億円", GOV, section_id="1", evidence_id="ev-gov"),
            dp("炭素繊維市場", "市場規模", 2024, 60, "億円", GOV, section_id="1", evidence_id="ev-gov"),
            dp("炭素繊維市場", "市場規模", 2023, 55, "億円", GOV, section_id="1", evidence_id="ev-gov",
               is_derived=True, raw_text="interpolated between 2022 and 2024"),
        ]
        ledger = build_ledger({"1": []}, None, {"1": build_section_catalog(points, "1", new_forms=True)})
        estimated = [c for c in ledger.numeric() if c["basis"] == "推定"]
        assert [c["period"] for c in estimated] == ["2023"]
        assert [n["period"] for n in ledger.key_numbers(8)] == ["2024", "2022"]
        assert "2023" in [n["period"] for n in ledger.key_numbers(8, exclude_basis=())]


# ---------------------------------------------------------------------------
# the budget shares follow the ledger's weights
# ---------------------------------------------------------------------------

def budget(sections=4, body=4000, keep=1.0):
    b = rs.ScaleBudget(rs.ScaleSettings(scale="neutral", body_chars=body))
    b.plan_sections([(str(i), f"章{i}") for i in range(1, sections + 1)], keep=keep)
    return b


def shares(b):
    return {r.section_id: r.share_chars for r in b.sections()}


class TestReweightShares:

    def test_the_shares_follow_the_weights_and_keep_their_sum(self):
        b = budget()
        quotas = [r.quota for r in b.sections()]
        b.reweight_shares({"1": 3.0, "2": 1.0, "3": 1.0, "4": 1.0})
        s = shares(b)
        assert sum(s.values()) == 4000
        assert s == {"1": 2000, "2": 667, "3": 667, "4": 666}
        assert [r.quota for r in b.sections()] == quotas          # quotas are not touched

    @pytest.mark.parametrize("weights", [
        {"1": 100.0, "2": 1.0, "3": 1.0, "4": 1.0},
        {"1": 0.0, "2": 0.0, "3": 0.0, "4": 5.0},
        {"1": 1.0, "2": 2.0, "3": 3.0, "4": 4.0},
        {"1": 0.01, "2": 7.0, "3": 7.0, "4": 7.0},
        {"1": 5.0, "2": 0.0},
        {"1": 0.3, "3": 0.9},
    ])
    @pytest.mark.parametrize("floor,ceil", [(0.5, 2.0), (0.8, 1.2), (1.0, 1.0), (0.0, 4.0)])
    def test_sum_and_bounds_hold_for_any_weights(self, weights, floor, ceil):
        b = budget()
        b.reweight_shares(weights, floor=floor, ceil=ceil)
        s = shares(b)
        assert sum(s.values()) == 4000
        for sid, share in s.items():
            assert 1000 * floor - 1 <= share <= 1000 * ceil + 1
            if sid not in weights:
                assert share == 1000                       # not named: the even share

    def test_a_larger_weight_never_gets_a_smaller_share(self):
        b = budget(sections=5, body=5000)
        b.reweight_shares({"1": 0.2, "2": 0.9, "3": 1.4, "4": 6.0, "5": 0.0})
        s = shares(b)
        assert s["5"] <= s["1"] <= s["2"] <= s["3"] <= s["4"]
        assert s["5"] == 500 and s["4"] == 2000 and sum(s.values()) == 5000

    def test_without_a_usable_weight_nothing_changes(self):
        for weights in (None, {}, {"1": 0, "2": 0}, {"x": 3.0}, {"1": "abc"},
                        {"1": float("nan")}, {"1": -2.0}):
            b = budget()
            before = b.to_dict()["sections"]
            b.reweight_shares(weights)
            assert shares(b) == {"1": 1000, "2": 1000, "3": 1000, "4": 1000}
            assert b.to_dict()["sections"] == before
            assert "shares_reweighted" not in b.to_dict()

    def test_the_kept_part_of_a_share_stays_kept(self):
        # DeepThink keeps a quarter of every share free: the reweighted
        # shares sum to what the even ones summed to
        b = budget(keep=0.75)
        assert sum(shares(b).values()) == 3000
        b.reweight_shares({"1": 2.0, "2": 1.0, "3": 1.0, "4": 1.0})
        assert sum(shares(b).values()) == 3000

    def test_the_budget_file_shows_the_share_before_after_and_the_weight(self):
        b = budget()
        b.reweight_shares({"1": 3.0, "2": 1.0, "3": 1.0})
        d = b.to_dict()
        assert d["shares_reweighted"] is True
        first, last = d["sections"][0], d["sections"][3]
        assert first["share_chars_before"] == 1000 and first["share_weight"] == 3.0
        assert first["share_chars"] == 1800                 # 3/5 of the 3,000 of the named three
        assert last["share_chars_before"] == 1000 and last["share_chars"] == 1000
        assert last["share_weight"] is None
        json.dumps(d)

    def test_reweighting_again_starts_from_the_even_shares(self):
        b = budget()
        b.reweight_shares({"1": 3.0, "2": 1.0, "3": 1.0, "4": 1.0})
        b.reweight_shares({"1": 1.0, "2": 1.0, "3": 1.0, "4": 1.0})
        assert shares(b) == {"1": 1000, "2": 1000, "3": 1000, "4": 1000}
        assert all(r.even_share_chars == 1000 for r in b.sections())

    def test_the_writing_target_uses_the_new_share(self):
        b = budget(sections=2, body=2000)
        rich = [part([f"論点{i}：{t}" for i, t in enumerate(
            ["航空機向け需要", "原料価格", "風力発電ブレード", "自動車の軽量化", "リサイクル技術",
             "生産能力の増強", "価格競争の激化", "水素タンク用途", "建築補強材", "スポーツ用品",
             "研究開発費", "輸出比率と為替", "炭素税の影響", "設備稼働率", "人材確保の課題",
             "供給網の再編", "規制の動向", "代替素材の台頭", "顧客の内製化", "品質認証の取得"])])]
        even = b.set_target("1", rich)
        b.reweight_shares({"1": 3.0, "2": 1.0})
        assert b.section("1").share_chars == 1500
        assert b.set_target("1", rich) >= even
        assert b.set_target("1", rich) <= 1500

    def test_the_ledgers_weights_fit(self):
        ledger = build_ledger({"1": [part(["点A の記述", "点B の内容", "点C の話題"])],
                               "2": [part(["点D の説明"], url=BLOG)], "3": []}, None, None)
        b = budget(sections=3, body=3000)
        b.reweight_shares(ledger.weights())
        s = shares(b)
        assert sum(s.values()) == 3000 and s["1"] > s["2"] > s["3"] == 500
