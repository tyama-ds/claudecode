"""
The insight pass's fact table (insight/facts.py): grounded points of the
raw numeric store only, one fact per page and cell, report-wide aliases,
ledger links. No LLM, no Web: NumericalDataPoint fixtures and a real
EvidenceLocker in tmp_path.
"""

import json
import math
import random

import pytest

from deep_research_tool.chartkit import build_section_catalog
from deep_research_tool.claims_ledger import ClaimsLedger, build_ledger
from deep_research_tool.evidence.locker import EvidenceLocker
from deep_research_tool.evidence.numerical_extractor import NumericalDataPoint, NumericalDataStore
from deep_research_tool.insight import facts as insight_facts
from deep_research_tool.insight.facts import AGGREGATE_ENTITY, EXCLUDED_KEYS, build_facts, build_statements

GOV = "https://www.meti.go.jp/stats/a"
NEWS = "https://news.example.com/b"
BLOG = "https://blog.example.com/c"


@pytest.fixture
def locker(tmp_path):
    return EvidenceLocker(research_id="t", output_dir=tmp_path)


def page(locker, url, text, section="1", importance=0.0, **kw):
    ev = locker.add_evidence(url=url, title=url.split("/")[2], content_excerpt=text[:40],
                             extracted_text=text, section_reference=section, **kw)
    if importance:
        locker.update_importance(ev.id, importance)
    return ev


def dp(ev, subject, metric, year, value, unit, raw, section="1", **kw):
    kw.setdefault("source_url", ev.url if ev is not None else "")
    return NumericalDataPoint(value=value, unit=unit, metric_name=metric, subject=subject, year=year,
                              raw_text=raw, evidence_id=ev.id if ev is not None else "",
                              section_id=section, **kw)


def by_key(facts):
    return {(f["entity_key"], f["metric_key"], f["period"], f["canonical_url"]): f for f in facts}


class TestExclusions:

    def test_every_left_out_point_is_counted_by_reason(self, locker):
        ev = page(locker, GOV, "A社の売上高は2023年に120億円。B社は2024年に80億円。市場規模は2023年に1,000億円。"
                               "第1四半期は30億円。")
        points = [
            dp(ev, "A社", "売上高", 2023, 120, "億円", "2023年に120億円"),                       # kept
            dp(ev, "A社", "売上高", 2024, 140, "億円", "CAGR 2023-2024", is_derived=True),        # derived
            dp(ev, "A社", "売上高", 2025, 150, "億円", "Fermi estimate: 150億円"),                # fermi
            dp(ev, "A社", "売上高", 2022, 110, "億円", "interpolated between 2021 and 2023"),     # interpolated
            dp(ev, "B社", "売上高", 2024, 90, "億円", "2024年に80億円"),                          # value not in quote
            dp(ev, "B社", "売上高", 2024, 75, "億円", "2024年に75億円"),                          # quote not in page
            dp(None, "B社", "売上高", 2024, 80, "億円", "2024年に80億円"),                        # no evidence id
            NumericalDataPoint(value=80, unit="億円", metric_name="売上高", subject="B社", year=2024,
                               raw_text="2024年に80億円", evidence_id="nope", source_url=GOV),  # not in locker
            dp(ev, "", "売上高", 2024, 80, "億円", "2024年に80億円"),                             # no subject
            dp(ev, "", "市場規模", 2023, 1000, "億円", "2023年に1,000億円"),                       # aggregate: kept
            dp(ev, "A社", "", 2023, 120, "億円", "2023年に120億円"),                              # no metric
            dp(ev, "A社", "売上高", 2023, float("nan"), "億円", "2023年に120億円"),               # bad value
            dp(ev, "A社", "売上高", 2023, 120, "", "2023年に120億円"),                            # bad unit
            dp(ev, "A社", "売上高", 2024, 30, "億円", "第1四半期は30億円", date_context="四半期"),  # period unknown
        ]
        facts, excluded = build_facts(points, locker, None)
        assert set(excluded) == set(EXCLUDED_KEYS)
        assert excluded["derived"] == 1 and excluded["fermi"] == 2
        assert excluded["not_grounded"] == 2 and excluded["no_evidence"] == 2
        assert excluded["no_subject"] == 1 and excluded["no_metric"] == 1
        assert excluded["bad_value"] == 1 and excluded["bad_unit"] == 1
        assert excluded["period_unknown"] == 1
        assert excluded["same_source_conflict"] == 0 and excluded["cap"] == 0
        assert len(facts) == 2
        market = next(f for f in facts if f["metric_key"] == "市場規模")
        assert market["entity_key"] == AGGREGATE_ENTITY and market["entity"] == ""
        a = next(f for f in facts if f["entity_key"] == "a社")
        assert a["layer"] == "fact" and a["basis"] == "公表" and a["url"] == GOV
        assert a["evidence_id"] == ev.id and a["raw_text"] == "2023年に120億円"

    def test_the_excerpt_is_the_page_text_when_nothing_was_extracted(self, locker):
        ev = locker.add_evidence(url=NEWS, title="b", content_excerpt="A社の売上高は2023年に120億円。")
        facts, excluded = build_facts([dp(ev, "A社", "売上高", 2023, 120, "億円", "2023年に120億円")], locker, None)
        assert len(facts) == 1 and excluded["not_grounded"] == 0
        assert insight_facts.source_text(ev) == "A社の売上高は2023年に120億円。"


class TestUnits:

    def test_parse_unit_gives_the_base_value_never_normalized_value(self, locker):
        ev = page(locker, GOV, "市場規模は2024年に1.2千億円。A社の売上高は35億円。"
                               "犯罪は人口10万人当たり12.3人。")
        points = [
            dp(ev, "", "市場規模", 2024, 1.2, "千億円", "1.2千億円", normalized_value=999.0),
            dp(ev, "A社", "売上高", 2024, 3.5, "十億円", "35億円", normalized_value=1.0),
            dp(ev, "日本", "被害者数", 2024, 12.3, "人/10万人", "人口10万人当たり12.3人", normalized_value=5.0),
        ]
        facts, _ex = build_facts(points, locker, None)
        got = {f["metric_key"]: f for f in facts}
        m = got["市場規模"]
        assert (m["base_unit"], m["factor"]) == ("円", 1e11)
        assert m["base_value"] == pytest.approx(1.2e11)
        s = got["売上高"]
        assert (s["base_unit"], s["factor"]) == ("円", 1e9) and s["base_value"] == pytest.approx(3.5e9)
        r = got["被害者数"]
        assert (r["base_unit"], r["factor"]) == ("人/10万人", 1.0) and r["base_value"] == pytest.approx(12.3)
        assert r["value"] == 12.3 and r["unit"] == "人/10万人"


class TestDedupAndAliases:

    def test_the_same_page_with_two_values_for_one_cell_is_left_out(self, locker):
        ev = page(locker, NEWS, "A社の売上高は2023年に120億円、別の表では2023年に150億円。")
        ok = page(locker, BLOG, "B社の売上高は2023年に200億円。同年の売上高は200.5億円。")
        points = [
            dp(ev, "A社", "売上高", 2023, 120, "億円", "2023年に120億円"),
            dp(ev, "A社", "売上高", 2023, 150, "億円", "2023年に150億円"),
            dp(ok, "B社", "売上高", 2023, 200, "億円", "2023年に200億円"),
            dp(ok, "B社", "売上高", 2023, 200.5, "億円", "200.5億円", section="2"),
        ]
        facts, excluded = build_facts(points, locker, None)
        assert excluded["same_source_conflict"] == 2
        assert [(f["entity_key"], f["value"]) for f in facts] == [("b社", 200.0)]
        # the same value twice is one fact that knows both chapters
        assert facts[0]["sections"] == ["1", "2"]

    def test_katakana_and_latin_spellings_are_one_entity_report_wide(self, locker):
        a = page(locker, GOV, "トヨタの売上高は2023年に45兆円。", section="1")
        b = page(locker, NEWS, "Toyota revenue was 45兆円 in 2023 and 47兆円 in 2024.", section="3")
        points = [dp(a, "トヨタ", "売上高", 2023, 45, "兆円", "2023年に45兆円", section="1"),
                  dp(b, "Toyota", "revenue", 2023, 45, "兆円", "45兆円 in 2023", section="3"),
                  dp(b, "Toyota", "revenue", 2024, 47, "兆円", "47兆円 in 2024", section="3")]
        facts, _ex = build_facts(points, locker, None)
        assert {f["entity_key"] for f in facts} == {"toyota"}
        assert {f["metric_key"] for f in facts} == {"売上高"}
        # the spelling the sources use most
        assert {f["entity"] for f in facts} == {"Toyota"}

    def test_a_prefix_with_other_amounts_is_another_company(self, locker):
        a = page(locker, GOV, "Toyota revenue was 45兆円 in 2023.")
        b = page(locker, NEWS, "Toyota Tsusho revenue was 10兆円 in 2023.")
        points = [dp(a, "Toyota", "revenue", 2023, 45, "兆円", "45兆円 in 2023"),
                  dp(b, "Toyota Tsusho", "revenue", 2023, 10, "兆円", "10兆円 in 2023")]
        facts, _ex = build_facts(points, locker, None)
        assert sorted(f["entity_key"] for f in facts) == ["toyota", "toyota tsusho"]


class TestLedgerAndIds:

    def _points(self, locker):
        gov = page(locker, GOV, "炭素繊維市場の市場規模は2022年に50億円、2023年に55億円、2024年に60億円。", importance=0.9)
        news = page(locker, NEWS, "Torayの売上高は2024年に300億円。Teijinは200億円。", section="2", importance=0.6)
        blog = page(locker, BLOG, "市場規模は2024年に58億円との推計。", importance=0.3)
        return [
            dp(gov, "炭素繊維市場", "市場規模", 2022, 50, "億円", "2022年に50億円"),
            dp(gov, "炭素繊維市場", "市場規模", 2023, 55, "億円", "2023年に55億円"),
            dp(gov, "炭素繊維市場", "市場規模", 2024, 60, "億円", "2024年に60億円"),
            dp(blog, "炭素繊維市場", "市場規模", 2024, 58, "億円", "2024年に58億円"),
            dp(news, "Toray", "売上高", 2024, 300, "億円", "2024年に300億円", section="2"),
            dp(news, "Teijin", "売上高", 2024, 200, "億円", "Teijinは200億円", section="2"),
        ]

    def test_facts_link_to_the_ledger_claim_of_their_cell_and_value(self, locker):
        points = self._points(locker)
        cats = {"1": build_section_catalog(points, "1", new_forms=True),
                "2": build_section_catalog(points, "2", new_forms=True)}
        ledger = build_ledger({"1": [], "2": []}, locker, cats)
        market_2024 = next(c for c in ledger.numeric() if c["metric"] == "市場規模" and c["period"] == "2024")
        facts, _ex = build_facts(points, locker, None, ledger=ledger, key_number_ids=[market_2024["id"]])
        f = by_key(facts)
        gov_2024 = f[("炭素繊維市場", "市場規模", "2024", GOV)]
        blog_2024 = f[("炭素繊維市場", "市場規模", "2024", BLOG)]
        assert gov_2024["ledger_id"] == market_2024["id"] and gov_2024["key_number"] is True
        # another source's value is not the claim (it is an alternative)
        assert blog_2024["ledger_id"] is None and blog_2024["key_number"] is False
        toray = f[("toray", "売上高", "2024", NEWS)]
        assert toray["ledger_id"] and toray["key_number"] is False
        assert ledger.get(toray["ledger_id"])["entity"] == "Toray"

    def test_order_ids_and_importance(self, locker):
        points = self._points(locker)
        facts, _ex = build_facts(points, locker, None)
        assert [f["id"] for f in facts] == [f"f{n:03d}" for n in range(1, len(facts) + 1)]
        # chapter order first, then entity, metric, period, page
        assert [f["sections"][0] for f in facts] == sorted(f["sections"][0] for f in facts)
        gov_facts = [f for f in facts if f["url"] == GOV]
        assert all(f["importance"] == pytest.approx(1.0) for f in gov_facts)        # 0.9 + 0.1 (公表)
        blog_fact = next(f for f in facts if f["url"] == BLOG)
        assert blog_fact["importance"] == pytest.approx(0.3) and blog_fact["basis"] == "二次"

    def test_ids_do_not_depend_on_the_store_order_or_the_run(self, locker):
        points = self._points(locker)
        first, ex1 = build_facts(points, locker, None)
        again, ex2 = build_facts(points, locker, None)
        shuffled = list(points)
        random.Random(7).shuffle(shuffled)
        third, ex3 = build_facts(shuffled, locker, None)
        assert first == again == third and ex1 == ex2 == ex3

    def test_the_cap_keeps_the_most_important_facts(self, locker):
        points = self._points(locker)
        facts, excluded = build_facts(points, locker, None, max_facts=3)
        assert len(facts) == 3 and excluded["cap"] == 3
        assert all(f["url"] == GOV for f in facts)
        assert [f["id"] for f in facts] == ["f001", "f002", "f003"]

    def test_the_store_file_fallback_gives_the_same_facts(self, locker, tmp_path):
        points = self._points(locker) + [
            NumericalDataPoint(value=9.5, unit="%", metric_name="CAGR", subject="炭素繊維市場", year=2024,
                               raw_text="CAGR 9.5%", is_derived=True, source_url=GOV)]
        store = NumericalDataStore(data_points=points, research_topic="炭素繊維")
        path = tmp_path / "numerical_data.json"
        store.save_to_json(path)
        loaded = NumericalDataStore.load_from_json(path)
        # the resume path drops derived points before building facts
        kept = [p for p in loaded.data_points if not p.is_derived]
        direct, _ = build_facts(points, locker, None)
        from_file, ex_file = build_facts(kept, locker, None)
        assert from_file == direct and ex_file["derived"] == 0
        # plain dicts (the JSON shape) are accepted too
        raw = json.loads(path.read_text(encoding="utf-8"))
        as_dicts, ex_dicts = build_facts(raw["data_points"], locker, None)
        assert as_dicts == direct and ex_dicts["derived"] == 1

    def test_a_point_without_a_chapter_takes_the_lockers_chapters(self, locker):
        ev = page(locker, NEWS, "A社の売上高は2023年に120億円。", section="3")
        locker.add_evidence(url=NEWS, title="b", content_excerpt="A社の売上高は2023年に120億円。"[:40],
                            extracted_text="A社の売上高は2023年に120億円。", section_reference="5")
        facts, _ex = build_facts([dp(ev, "A社", "売上高", 2023, 120, "億円", "2023年に120億円", section="")],
                                 locker, None)
        assert facts[0]["sections"] == ["3", "5"]

    def test_facts_are_json_and_finite(self, locker):
        facts, excluded = build_facts(self._points(locker), locker, None)
        json.dumps({"facts": facts, "excluded": excluded}, ensure_ascii=False)
        assert all(math.isfinite(f["base_value"]) for f in facts)
        assert {"id", "layer", "ledger_id", "key_number", "entity", "entity_key", "metric", "metric_key",
                "base_metric", "scope", "period", "year", "granularity", "fiscal", "span", "forecast",
                "value", "unit", "base_unit", "factor", "base_value", "basis", "evidence_id", "url",
                "canonical_url", "title", "raw_text", "published_date", "sections",
                "importance"} <= set(facts[0])


class TestStatements:

    def test_statement_claims_by_importance_keep_their_ledger_ids(self):
        ledger = ClaimsLedger([
            {"id": "c0001", "kind": "statement", "text": "需要が拡大している", "sections": ["1"],
             "source_urls": [NEWS], "evidence_ids": ["e1"], "importance": 0.4},
            {"id": "c0002", "kind": "statement", "text": "供給が減っている", "sections": ["2"],
             "source_urls": [BLOG], "evidence_ids": [], "importance": 0.9},
            {"id": "c0003", "kind": "numeric", "text": "A 売上高 2024: 1億円", "sections": ["1"],
             "importance": 1.0},
        ])
        out = build_statements(ledger)
        assert [s["id"] for s in out] == ["c0002", "c0001"]
        assert out[0] == {"id": "c0002", "layer": "fact", "text": "供給が減っている", "sections": ["2"],
                          "urls": [BLOG], "evidence_ids": [], "importance": 0.9}
        assert [s["id"] for s in build_statements(ledger, max_statements=1)] == ["c0002"]
        assert build_statements(None) == []
