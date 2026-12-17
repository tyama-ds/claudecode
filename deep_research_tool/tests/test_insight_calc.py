"""
The 【計算】 layer of the insight pass (insight/calc.py): the
comparability gate and its refusal counts, every calc rule, ASCII
formulas, and recompute() giving back every computed value. No LLM, no
Web: facts are built the way build_facts builds them (data layer keys and
units), plus one end-to-end case from NumericalDataPoint fixtures and a
real EvidenceLocker.
"""

import math

import pytest

from deep_research_tool.chartkit import data_layer as dl
from deep_research_tool.chartkit import forms
from deep_research_tool.evidence.locker import EvidenceLocker
from deep_research_tool.evidence.numerical_extractor import NumericalDataPoint
from deep_research_tool.insight import calc as C
from deep_research_tool.insight.facts import AGGREGATE_ENTITY, build_facts
from deep_research_tool.insight.models import facts_by_id

GOV = "https://www.meti.go.jp/a"
NEWS = "https://news.example.com/b"
YEAR = 2025


def F(fid, entity, metric, year, value, unit, *, url=GOV, forecast=False, fiscal=False, span=None,
      granularity="annual", sections=("1",), importance=0.5, basis="公表"):
    """A fact dict as build_facts writes it."""
    mkey = dl.metric_key(metric)
    base_metric, qualifier = forms.split_metric_key(mkey)
    base_unit, factor, _l = dl.parse_unit(unit)
    ekey = dl.entity_base_key(entity) or AGGREGATE_ENTITY
    period = str(year) if granularity == "annual" else f"{year}Q1"
    return {
        "id": fid, "layer": "fact", "ledger_id": None, "key_number": False,
        "entity": entity, "entity_key": ekey, "metric": metric, "metric_key": mkey,
        "base_metric": base_metric, "scope": qualifier[1:] if qualifier.startswith("｜") else qualifier,
        "period": period, "year": year, "granularity": granularity, "fiscal": fiscal,
        "span": list(span) if span else None, "forecast": forecast,
        "value": value, "unit": unit, "base_unit": base_unit, "factor": factor,
        "base_value": value * factor, "basis": basis, "evidence_id": "e-" + fid, "url": url,
        "canonical_url": forms.canonical_url(url), "title": "", "raw_text": "", "published_date": "",
        "sections": list(sections), "importance": importance,
    }


def run(*facts):
    calcs, findings, refusals = C.compute(list(facts), current_year=YEAR)
    return calcs, findings, refusals


def kinds(findings):
    return sorted(f["kind"] for f in findings)


def assert_recompute(calcs, facts):
    fb = facts_by_id(list(facts))
    for c in calcs:
        again = C.recompute(c, fb)
        assert again is not None and again == pytest.approx(c["value"], rel=1e-12), c["label"]
        # ASCII operators; a per-unit formula names its base units (§5.3:
        # '1,520,000,000,000 円 / 124,000,000 人 = 12,258 円/人')
        text = c["formula"]
        if c["rule"] == "per_unit" and c["args"].get("op") != "spread":
            for u in sorted({c["unit"], *c["unit"].split("/")}, key=len, reverse=True):
                text = text.replace(u, "")
        assert text and text.isascii(), c["formula"]


# ----------------------------------------------------------------------
# the gate
# ----------------------------------------------------------------------

class TestGate:

    def test_other_currencies_are_never_combined(self):
        yen = F("f1", "A社", "売上高", 2020, 100, "億円")
        usd = F("f2", "A社", "売上高", 2023, 1, "億ドル")
        assert C.comparable(yen, usd, "growth") == "currency"
        aud = F("f3", "A社", "売上高", 2023, 1, "豪ドル")
        dollar = F("f4", "A社", "売上高", 2020, 1, "ドル")
        assert C.comparable(dollar, aud, "growth") == "currency"
        assert C.comparable(F("f5", "A社", "販売台数", 2020, 1, "万台"), yen, "growth") == "unit"

    def test_rates_and_indices_have_no_growth_or_share(self):
        r0 = F("f1", "A社", "営業利益率", 2020, 5, "%")
        r1 = F("f2", "A社", "営業利益率", 2023, 8, "%")
        assert C.comparable(r0, r1, "growth") == "rate"
        i0 = F("f3", "", "物価指数", 2020, 100, "2015年=100")
        i1 = F("f4", "", "物価指数", 2023, 108, "2015年=100")
        assert C.is_rate(i0) and C.comparable(i0, i1, "growth") == "rate"
        whole = F("f5", "", "市場規模", 2023, 1000, "億円")
        assert C.comparable(r1, whole, "share") in ("rate", "unit")

    def test_scope_period_fiscal_span_and_source(self):
        a = F("f1", "A社", "売上高", 2020, 100, "億円")
        assert C.comparable(a, F("f2", "A社", "国内売上高", 2023, 80, "億円"), "growth") == "scope"
        assert C.comparable(a, F("f3", "A社", "売上高", 2023, 30, "億円", granularity="quarter"),
                            "growth") == "period"
        assert C.comparable(a, F("f4", "A社", "売上高", 2023, 120, "億円", fiscal=True), "growth") == "period"
        assert C.comparable(a, F("f5", "A社", "売上高", 2023, 120, "億円", span=(2021, 2023)),
                            "growth") == "period"
        assert C.comparable(a, F("f6", "A社", "売上高", 2023, 120, "億円", url=NEWS), "growth") == "source"
        assert C.comparable(F("f7", "A社", "売上高", 2023, 1, "億円"), a, "growth") == "period"
        assert C.comparable(a, F("f8", "A社", "売上高", 2023, 120, "億円"), "growth") is None

    def test_forecasts_are_refused_where_actual_values_are_needed(self):
        part = F("f1", "A社", "売上高", 2023, 300, "億円")
        whole_fc = F("f2", "", "市場規模", 2023, 1000, "億円", forecast=True)
        assert C.comparable(part, whole_fc, "share") == "forecast"
        num_fc = F("f3", "A社", "売上高", 2023, 300, "億円", forecast=True)
        den = F("f4", "A社", "従業員数", 2023, 1000, "人")
        assert C.comparable(num_fc, den, "per_unit") == "forecast"
        start_fc = F("f5", "A社", "売上高", 2022, 100, "億円", forecast=True)
        assert C.comparable(start_fc, F("f6", "A社", "売上高", 2024, 120, "億円"), "growth") == "forecast"
        # a forecast END is allowed (the label says so)
        assert C.comparable(part, F("f7", "A社", "売上高", 2026, 400, "億円", forecast=True), "growth") is None

    def test_refusals_are_counted_once_per_pair(self):
        _c, _f, refusals = run(F("f1", "A社", "売上高", 2020, 100, "億円"),
                               F("f2", "A社", "売上高", 2023, 1, "億ドル"),
                               F("f3", "B社", "売上高", 2020, 100, "億円"),
                               F("f4", "B社", "売上高", 2023, 130, "億円", url=NEWS),
                               F("f5", "C社", "売上高", 2020, 1, "豪ドル"),
                               F("f6", "C社", "売上高", 2023, 1, "ドル"))
        assert refusals == {"currency": 2, "source": 1}
        assert list(refusals) == sorted(refusals)


# ----------------------------------------------------------------------
# growth
# ----------------------------------------------------------------------

class TestGrowth:

    def test_cagr_formula_conditions_and_unit_conversion(self):
        s = F("f1", "", "市場規模", 2020, 6100, "億円")
        e = F("f2", "", "市場規模", 2024, 1.2, "兆円")
        calcs, findings, refusals = run(s, e)
        assert refusals == {}
        (g,) = calcs
        assert g["id"] == "k001" and g["rule"] == "growth" and g["unit"] == "%"
        assert g["value"] == pytest.approx((12000 / 6100) ** 0.25 - 1)
        assert g["formula"] == "(12,000 / 6,100)^(1/4) - 1 = 0.184"
        assert g["display"] == "18.4%"
        assert "1.2兆円 = 12,000億円（単位の換算のみ）" in g["conditions"]
        assert "同じ出典" in g["conditions"] and "年次の実績値" in g["conditions"]
        assert g["label"] == "市場規模の年平均成長率（2020→2024年、4年）"
        assert g["label_en"].startswith("CAGR of 市場規模")
        assert g["args"] == {"start": 6100e8, "end": 1.2e12, "n": 4}
        assert g["inputs"] == ["f1", "f2"] and g["same_source"] and not g["includes_forecast"]
        assert kinds(findings) == ["growth"] and findings[0]["calcs"] == ["k001"]
        assert_recompute(calcs, [s, e])

    def test_one_year_is_a_year_on_year_change(self):
        calcs, _f, _r = run(F("f1", "A社", "売上高", 2023, 100, "億円"),
                            F("f2", "A社", "売上高", 2024, 108, "億円"))
        (g,) = calcs
        assert g["label"].startswith("A社の売上高の前年比（2023→2024年）")
        assert g["formula"] == "108 / 100 - 1 = 0.08"

    def test_the_longest_actual_span_of_one_source_and_the_outlook(self):
        facts = [F("f1", "A社", "売上高", 2019, 100, "億円"),
                 F("f2", "A社", "売上高", 2021, 110, "億円"),
                 F("f3", "A社", "売上高", 2023, 121, "億円"),
                 F("f4", "A社", "売上高", 2028, 200, "億円")]   # after YEAR: a forecast
        calcs, _f, _r = run(*facts)
        labels = sorted(c["label"] for c in calcs if c["rule"] == "growth")
        assert labels == ["A社の売上高の年平均成長率（2019→2023年、4年）",
                          "A社の売上高の年平均成長率（2023→2028年、5年）（終点は見通し値）"]
        fc = next(c for c in calcs if "見通し" in c["label"])
        assert fc["includes_forecast"] and "始点は実績値、終点は見通し値" in fc["conditions"]
        # the stored facts are not changed by the forecast view
        assert facts[3]["forecast"] is False
        assert_recompute(calcs, facts)

    def test_a_non_positive_value_has_no_growth(self):
        calcs, _f, refusals = run(F("f1", "A社", "営業利益", 2020, -5, "億円"),
                                  F("f2", "A社", "営業利益", 2023, 10, "億円"))
        assert calcs == [] and refusals == {"value": 1}


# ----------------------------------------------------------------------
# stated vs implied
# ----------------------------------------------------------------------

class TestStatedVsImplied:

    def test_the_stated_market_cagr_against_its_own_values(self):
        st = F("f1", "", "市場規模 年平均成長率", 2024, 8.0, "%", span=(2020, 2024))
        v0 = F("f2", "", "市場規模", 2020, 100, "億円")
        v1 = F("f3", "", "市場規模", 2024, 120, "億円")
        calcs, findings, _r = run(st, v0, v1)
        (fnd,) = [f for f in findings if f["kind"] == "stated_vs_implied"]
        diff = next(c for c in calcs if c["rule"] == "stated_vs_implied")
        implied = 1.2 ** 0.25 - 1
        assert diff["value"] == pytest.approx(0.08 - implied)
        assert diff["unit"] == "pt" and diff["display"] == "+3.3 pt"
        assert diff["formula"] == "0.08 - ((120 / 100)^(1/4) - 1) = 0.0334"
        assert fnd["severity"] == "high" and fnd["facts"] == ["f1", "f2", "f3"]
        assert fnd["title"] == ("市場規模の年平均成長率は、記載では 8.0%、2020年と2024年の値から計算すると "
                                "4.7%（差 3.3 pt）")
        assert fnd["explanations"] == []
        assert_recompute(calcs, [st, v0, v1])

    def test_counting_the_start_year_too_is_named_as_the_explanation(self):
        st = F("f1", "", "市場規模 年平均成長率", 2024, 26.0, "%", span=(2022, 2024))
        v0 = F("f2", "", "市場規模", 2022, 100, "億円")
        v1 = F("f3", "", "市場規模", 2024, 200, "億円")
        _c, findings, _r = run(st, v0, v1)
        (fnd,) = [f for f in findings if f["kind"] == "stated_vs_implied"]
        assert [e["code"] for e in fnd["explanations"]] == ["period_count_convention"]

    def test_the_level_metric_and_scope_named_inside_the_rate(self):
        st = F("f1", "", "国内市場規模 年平均成長率", 2024, 8.0, "%", span=(2020, 2024))
        assert st["base_metric"] == "国内市場規模 年平均成長率" and st["scope"] == ""
        assert C.growth_target(st) == ("市場規模", "国内")
        assert C.growth_target(F("f2", "", "年平均成長率", 2024, 8.0, "%", span=(2020, 2024))) == ("", "")
        v0 = F("f3", "", "国内市場規模", 2020, 100, "億円")
        v1 = F("f4", "", "国内市場規模", 2024, 120, "億円")
        world = F("f5", "", "世界市場規模", 2020, 50, "億円")
        _c, findings, _r = run(st, v0, v1, world)
        (fnd,) = [f for f in findings if f["kind"] == "stated_vs_implied"]
        assert fnd["facts"] == ["f1", "f3", "f4"]

    def test_a_small_gap_and_another_sources_values(self):
        st = F("f1", "", "市場規模 年平均成長率", 2024, 5.0, "%", span=(2020, 2024))
        close = run(st, F("f2", "", "市場規模", 2020, 100, "億円"), F("f3", "", "市場規模", 2024, 121, "億円"))
        assert "stated_vs_implied" not in kinds(close[1])
        other = run(st, F("f2", "", "市場規模", 2020, 100, "億円", url=NEWS),
                    F("f3", "", "市場規模", 2024, 140, "億円", url=NEWS))
        diff = next(c for c in other[0] if c["rule"] == "stated_vs_implied")
        assert diff["caveat_codes"] == ["rate_source"]


# ----------------------------------------------------------------------
# pace
# ----------------------------------------------------------------------

class TestPace:

    def test_an_outlook_far_above_the_past(self):
        facts = [F("f1", "A社", "売上高", 2020, 100, "億円"),
                 F("f2", "A社", "売上高", 2023, 106.1208, "億円"),
                 F("f3", "A社", "売上高", 2026, 141.2468, "億円", forecast=True)]
        calcs, findings, _r = run(*facts)
        (fnd,) = [f for f in findings if f["kind"] == "pace"]
        gap = next(c for c in calcs if c["rule"] == "growth_gap")
        assert gap["value"] == pytest.approx(5.0, rel=1e-3) and gap["unit"] == "倍"
        assert gap["formula"] == "0.1 / 0.02 = 5"
        assert gap["args"] == {"hist": ["f1", "f2"], "fc": ["f2", "f3"], "op": "ratio"}
        assert fnd["severity"] == "high" and fnd["calcs"][0] == gap["id"]
        assert fnd["title"] == "A社の売上高の見通し（2023→2026年）の年平均成長率 10.0% は、実績（2020→2023年）の 2.0% の約5倍"
        assert_recompute(calcs, facts)

    def test_a_sign_flip_and_a_stated_outlook_rate(self):
        facts = [F("f1", "A社", "売上高", 2020, 100, "億円"),
                 F("f2", "A社", "売上高", 2023, 90, "億円"),
                 F("f3", "A社", "売上高 年平均成長率", 2023, 4.0, "%", span=(2023, 2030), url=NEWS)]
        calcs, findings, _r = run(*facts)
        (fnd,) = [f for f in findings if f["kind"] == "pace"]
        assert "符号が逆" in fnd["title"] and fnd["severity"] == "high"
        gap = next(c for c in calcs if c["rule"] == "growth_gap")
        assert gap["args"]["fc"] == ["f3"] and gap["caveat_codes"] == ["pace_source"]
        assert_recompute(calcs, facts)

    def test_a_similar_pace_is_no_finding(self):
        facts = [F("f1", "A社", "売上高", 2020, 100, "億円"),
                 F("f2", "A社", "売上高", 2023, 115.76, "億円"),
                 F("f3", "A社", "売上高", 2026, 140, "億円", forecast=True)]
        assert "pace" not in kinds(run(*facts)[1])


# ----------------------------------------------------------------------
# shares
# ----------------------------------------------------------------------

class TestShares:

    def test_share_sum_over_the_whole_and_share_change(self):
        facts = [F("f1", "", "市場規模", 2022, 1000, "億円"),
                 F("f2", "", "市場規模", 2023, 1000, "億円"),
                 F("f3", "A社", "売上高", 2022, 200, "億円"),
                 F("f4", "A社", "売上高", 2023, 600, "億円"),
                 F("f5", "B社", "売上高", 2023, 500, "億円")]
        calcs, findings, _r = run(*facts)
        shares = {c["label"]: c for c in calcs if c["rule"] == "share"}
        a23 = shares["A社の売上高が市場規模に占める割合（2023年）"]
        assert a23["value"] == pytest.approx(0.6) and a23["display"] == "60.0%"
        assert a23["formula"] == "600 / 1,000 = 0.6"
        assert a23["caveat_codes"] == ["definition"]
        assert a23["caveats"] == ["会社の売上高は市場の定義と一致しない場合があります"]
        total = next(c for c in calcs if c["rule"] == "sum_vs_total")
        assert total["value"] == pytest.approx(1.1) and total["display"] == "1.1倍"
        assert total["formula"] == "(600 + 500) / 1,000 = 1.1"
        assert total["inputs"] == ["f2", "f4", "f5"]
        change = next(c for c in calcs if c["rule"] == "share_change")
        assert change["value"] == pytest.approx(0.4) and change["display"] == "+40.0 pt"
        assert set(kinds(findings)) >= {"share", "sum_vs_total", "share_change"}
        assert_recompute(calcs, facts)

    def test_a_part_larger_than_the_whole_is_a_scope_question(self):
        facts = [F("f1", "", "市場規模", 2023, 1000, "億円"), F("f2", "A社", "売上高", 2023, 1200, "億円")]
        calcs, findings, _r = run(*facts)
        (fnd,) = [f for f in findings if f["kind"] == "share"]
        (c,) = [c for c in calcs if c["rule"] == "share"]
        assert c["unit"] == "倍" and c["display"] == "1.2倍" and "scope" in c["caveat_codes"]
        assert [e["code"] for e in fnd["explanations"]] == ["scope"]
        assert "上回る" in fnd["title"]

    def test_a_stated_share_is_not_computed_again(self):
        facts = [F("f1", "", "市場規模", 2023, 1000, "億円"), F("f2", "A社", "売上高", 2023, 300, "億円"),
                 F("f3", "A社", "シェア", 2023, 30, "%")]
        assert "share" not in kinds(run(*facts)[1])

    def test_nested_scopes_and_refused_parts(self):
        world = F("f1", "", "世界市場規模", 2023, 1000, "億円")
        domestic = F("f2", "A社", "国内売上高", 2023, 100, "億円")
        calcs, _f, _r = run(world, domestic)
        assert [c["rule"] for c in calcs] == ["share"]
        jp = F("f1", "", "国内市場規模", 2023, 1000, "億円")
        asia = F("f2", "A社", "アジア売上高", 2023, 100, "億円")
        calcs, _f, refusals = run(jp, asia)
        assert calcs == [] and refusals == {"scope": 1}
        fc = F("f2", "A社", "売上高", 2023, 100, "億円", forecast=True)
        calcs, _f, refusals = run(F("f1", "", "市場規模", 2023, 1000, "億円"), fc)
        assert calcs == [] and refusals == {"forecast": 1}


# ----------------------------------------------------------------------
# review fixes: which stated rates are CAGRs, disputed values, peers
# ----------------------------------------------------------------------

class TestReviewFixes:

    def test_a_cumulative_growth_rate_is_not_read_as_a_cagr(self):
        facts = [F("f1", "A社", "売上高", 2019, 100, "億円"), F("f2", "A社", "売上高", 2024, 150, "億円"),
                 F("f3", "A社", "売上高 成長率", 2024, 50, "%", span=(2019, 2024))]
        assert C.is_stated_growth(facts[2]) and not C.is_stated_cagr(facts[2])
        assert not {"stated_vs_implied", "pace"} & set(kinds(run(*facts)[1]))
        assert C.is_stated_cagr(F("f4", "A社", "売上高 年平均成長率", 2024, 5, "%", span=(2019, 2024)))
        assert C.is_stated_cagr(F("f5", "A社", "売上高 成長率", 2024, 5, "%", span=(2023, 2024)))
        assert C.is_stated_cagr(F("f6", "A社", "売上高 CAGR", 2024, 5, "%", span=(2019, 2024)))

    def test_an_unnamed_rate_needs_its_metric_in_its_own_sentence(self):
        facts = [F("f1", "A社", "従業員数", 2019, 1000, "人"), F("f2", "A社", "従業員数", 2024, 1100, "人"),
                 F("f3", "A社", "年平均成長率", 2024, 10, "%", span=(2019, 2024))]
        assert C.growth_target(facts[2]) == ("", "")
        assert "stated_vs_implied" not in kinds(run(*facts)[1])
        facts[2]["raw_text"] = "A社の従業員数の年平均成長率は10%だった"
        assert "stated_vs_implied" in kinds(run(*facts)[1])

    def test_a_fiscal_rate_is_not_set_against_calendar_values(self):
        facts = [F("f1", "A社", "売上高", 2019, 100, "億円"), F("f2", "A社", "売上高", 2024, 160, "億円"),
                 F("f3", "A社", "売上高 年平均成長率", 2024, 5, "%", span=(2019, 2024), fiscal=True)]
        assert "stated_vs_implied" not in kinds(run(*facts)[1])
        facts[2]["fiscal"] = False
        assert "stated_vs_implied" in kinds(run(*facts)[1])

    def test_a_past_rate_is_not_the_outlook(self):
        def facts(span, metric="売上高 伸び率"):
            return [F("f1", "A社", "売上高", 2019, 100, "億円"), F("f2", "A社", "売上高", 2024, 128, "億円"),
                    F("f3", "A社", metric, 2024, 15, "%", span=span, url=NEWS)]
        for span in ((2023, 2024), (2024, 2025)):        # one-year rates: annual, but already past
            assert C.is_stated_cagr(facts(span)[2])
            assert "pace" not in kinds(C.compute(facts(span), current_year=2026)[1]), span
        calcs, findings, _r = C.compute(facts((2024, 2028), "売上高 年平均成長率"), current_year=2026)
        (fnd,) = [f for f in findings if f["kind"] == "pace"]
        assert "見通し（2024→2028年）" in fnd["title"] and "実績（2019→2024年）" in fnd["title"]

    def test_a_disputed_part_is_chosen_by_date_and_named(self):
        blog = "https://blog.example.com/c"
        facts = [F("f1", "", "市場規模", 2023, 1000, "億円"),
                 F("f2", "A社", "売上高", 2023, 600, "億円", url=NEWS),
                 F("f3", "A社", "売上高", 2023, 400, "億円", url=blog),
                 F("f4", "B社", "売上高", 2023, 500, "億円")]
        facts[1]["published_date"], facts[2]["published_date"] = "2023-05-01", "2024-02-01"
        for order in (facts, facts[::-1]):
            calcs, findings, _r = run(*order)
            a = next(c for c in calcs if c["rule"] == "share" and "f3" in c["inputs"])
            assert a["display"] == "40.0%" and not any("f2" in c["inputs"] for c in calcs)
            assert "A社の売上高（2023年）は出典によって 400億円・600億円 と異なります。ここでは 400億円 で計算しました" \
                in a["caveats"]
            # 400 + 500 is within the whole whichever value is right: no sum finding
            assert "sum_vs_total" not in kinds(findings)

    def test_a_share_uses_the_market_on_the_parts_own_page(self):
        facts = [F("f1", "", "市場規模", 2023, 800, "億円", url=GOV), F("f2", "", "市場規模", 2023, 5, "兆円", url=NEWS),
                 F("f3", "A社", "売上高", 2023, 300, "億円", url=GOV)]
        calcs, _f, _r = run(*facts)
        (share,) = [c for c in calcs if c["rule"] == "share"]
        assert share["formula"] == "300 / 800 = 0.375" and "disputed0" in share["caveat_codes"]

    def test_printed_operands_reproduce_the_result(self):
        assert C.fmt_operands(lambda a, b: a / b, 0.25992 / 0.10753, 0.25992, 0.10753) == ["0.2599", "0.1075"]
        assert C.fmt_operands(lambda a, b: a - b, 0.1447 + 0.0286, 0.1447, -0.0286) == ["0.1447", "(-0.0286)"]
        assert C.fmt_operands(lambda a, b: a / b, 0.1 / 0.02, 0.1, 0.02) == ["0.1", "0.02"]

    def test_growth_rates_rank_by_their_distance_from_their_peers(self):
        facts = [F("a0", "A社", "売上高", 2020, 100, "億円"), F("a1", "A社", "売上高", 2023, 110, "億円"),
                 F("b0", "B社", "売上高", 2020, 100, "億円"), F("b1", "B社", "売上高", 2023, 112, "億円"),
                 F("c0", "C社", "売上高", 2020, 100, "億円"), F("c1", "C社", "売上高", 2023, 200, "億円")]
        _c, findings, _r = run(*facts)
        surprise = {f["facts"][0][0]: f["surprise"] for f in findings if f["kind"] == "growth"}
        assert surprise["c"] == 1.0 and surprise["b"] == 0.5 and 0.5 < surprise["a"] < 1.0


# ----------------------------------------------------------------------
# ratios and per-unit values
# ----------------------------------------------------------------------

class TestRatios:

    def test_operating_margin_and_its_change(self):
        facts = [F("f1", "A社", "営業利益", 2022, 50, "億円"), F("f2", "A社", "売上高", 2022, 500, "億円"),
                 F("f3", "A社", "営業利益", 2023, 30, "億円"), F("f4", "A社", "売上高", 2023, 600, "億円")]
        calcs, findings, _r = run(*facts)
        ratios = sorted((c for c in calcs if c["rule"] == "ratio" and c["unit"] == "%"),
                        key=lambda c: c["label"])
        assert [c["display"] for c in ratios] == ["10.0%", "5.0%"]
        assert ratios[0]["label"] == "A社の営業利益率（2022年、営業利益 / 売上高）"
        assert ratios[0]["formula"] == "50 / 500 = 0.1"
        change = next(c for c in calcs if c["args"].get("op") == "change")
        assert change["value"] == pytest.approx(-0.05) and change["display"] == "-5.0 pt"
        tension = [f for f in findings if f["kind"] == "numeric_tension"]
        assert len(tension) == 1 and tension[0]["explanations"][0]["code"] == "margin_change"
        assert_recompute(calcs, facts)

    def test_a_stated_margin_is_no_ratio_finding(self):
        facts = [F("f1", "A社", "営業利益", 2023, 50, "億円"), F("f2", "A社", "売上高", 2023, 500, "億円"),
                 F("f3", "A社", "営業利益率", 2023, 10, "%")]
        _c, findings, _r = run(*facts)
        assert "ratio" not in kinds(findings)


class TestPerUnit:

    def test_japan_population_joins_a_domestic_value(self):
        pop = F("f1", "日本", "人口", 2023, 1.24, "億人")
        dom = F("f2", "", "国内市場規模", 2023, 1.5, "兆円")
        calcs, findings, _r = run(pop, dom)
        (c,) = [c for c in calcs if c["rule"] == "per_unit"]
        assert c["unit"] == "円/人" and c["value"] == pytest.approx(1.5e12 / 1.24e8)
        assert c["display"] == "約1.21万円/人"
        assert c["formula"] == "1,500,000,000,000 円 / 124,000,000 人 = 12,097 円/人"
        assert kinds(findings) == ["per_unit"]
        assert_recompute(calcs, [pop, dom])

    def test_asia_or_the_world_never_join_japan(self):
        pop = F("f1", "日本", "人口", 2023, 1.24, "億人")
        asia = F("f2", "A社", "アジア売上高", 2023, 100, "億円")
        world_pop = F("f3", "世界", "人口", 2023, 80, "億人")
        dom = F("f4", "", "国内市場規模", 2023, 1.5, "兆円")
        calcs, _f, _r = run(pop, asia)
        assert not [c for c in calcs if c["rule"] == "per_unit"]
        calcs, _f, _r = run(world_pop, dom)
        assert not [c for c in calcs if c["rule"] == "per_unit"]

    def test_per_unit_units_are_refused(self):
        num = F("f1", "A社", "売上高", 2023, 500, "円/人")
        den = F("f2", "A社", "従業員数", 2023, 1000, "人")
        assert C.comparable(num, den, "per_unit") == "per_unit"
        calcs, _f, refusals = run(num, den)
        assert calcs == [] and refusals.get("per_unit") == 1
        assert C.comparable(F("f3", "A社", "売上高", 2023, 5, "億円"),
                            F("f4", "A社", "従業員数", 2023, 1, "億円"), "per_unit") == "dimension"

    def test_the_spread_across_companies(self):
        facts = [F("f1", "A社", "売上高", 2023, 100, "億円"), F("f2", "A社", "従業員数", 2023, 1000, "人"),
                 F("f3", "B社", "売上高", 2023, 30, "億円"), F("f4", "B社", "従業員数", 2023, 1000, "人")]
        calcs, findings, _r = run(*facts)
        spread = next(c for c in calcs if c["args"].get("op") == "spread")
        assert spread["value"] == pytest.approx(100 / 30) and spread["display"] == "3.33倍"
        assert spread["inputs"] == ["f1", "f2", "f3", "f4"]
        (fnd,) = [f for f in findings if f["kind"] == "per_unit_spread"]
        assert "A社 が B社 の 3.33倍" in fnd["title"]
        assert_recompute(calcs, facts)


# ----------------------------------------------------------------------
# ids, recompute, end to end
# ----------------------------------------------------------------------

class TestRecompute:

    def test_recompute_dispatches_on_the_rule_not_the_formula(self):
        s = F("f1", "A社", "売上高", 2020, 100, "億円")
        e = F("f2", "A社", "売上高", 2024, 200, "億円")
        (g,) = run(s, e)[0]
        broken = dict(g, formula="__import__('os').system('false')")
        assert C.recompute(broken, facts_by_id([s, e])) == pytest.approx(g["value"])
        assert C.recompute(g, facts_by_id([s])) is None
        assert C.recompute(dict(g, rule="nope"), facts_by_id([s, e])) is None
        assert C.recompute({"rule": "count", "args": {"count": 3}}, {}) == 3.0

    def test_display_helpers(self):
        assert C.fmt_sig(0.08512) == "0.0851" and C.fmt_sig(12345) == "12,300" and C.fmt_sig(1.9) == "1.9"
        assert C.fmt_plain(1.52e12) == "1,520,000,000,000" and C.fmt_plain(6.1) == "6.1"
        assert C.display_value(0.184, "%") == "18.4%" and C.display_value(-0.05, "pt") == "-5.0 pt"
        assert C.display_value(2.5, "倍", "en") == "2.5x"


@pytest.fixture
def locker(tmp_path):
    return EvidenceLocker(research_id="t", output_dir=tmp_path)


def test_end_to_end_from_store_points_is_deterministic(locker):
    gov = locker.add_evidence(url=GOV, title="gov", extracted_text=(
        "国内の市場規模は2020年に6,100億円、2024年に1.2兆円。2020年から2024年の年平均成長率は12%。"
        "A社の売上高は2024年に3,000億円、B社は2024年に1兆円。"), section_reference="1")
    news = locker.add_evidence(url=NEWS, title="news", extracted_text="A社の売上高は2024年に3,100億円。",
                               section_reference="2")
    pts = [
        NumericalDataPoint(value=6100, unit="億円", metric_name="国内市場規模", subject="", year=2020,
                           raw_text="2020年に6,100億円", evidence_id=gov.id, source_url=GOV, section_id="1"),
        NumericalDataPoint(value=1.2, unit="兆円", metric_name="国内市場規模", subject="", year=2024,
                           raw_text="2024年に1.2兆円", evidence_id=gov.id, source_url=GOV, section_id="1"),
        NumericalDataPoint(value=12, unit="%", metric_name="国内市場規模 年平均成長率", subject="", year=2024,
                           raw_text="年平均成長率は12%", date_context="2020-2024", evidence_id=gov.id,
                           source_url=GOV, section_id="1"),
        NumericalDataPoint(value=3000, unit="億円", metric_name="国内売上高", subject="A社", year=2024,
                           raw_text="2024年に3,000億円", evidence_id=gov.id, source_url=GOV, section_id="1"),
        NumericalDataPoint(value=1, unit="兆円", metric_name="国内売上高", subject="B社", year=2024,
                           raw_text="2024年に1兆円", evidence_id=gov.id, source_url=GOV, section_id="1"),
        NumericalDataPoint(value=3100, unit="億円", metric_name="国内売上高", subject="A社", year=2024,
                           raw_text="2024年に3,100億円", evidence_id=news.id, source_url=NEWS, section_id="2"),
    ]
    facts, excluded = build_facts(pts, locker, None)
    assert len(facts) == 6 and sum(excluded.values()) == 0
    first = C.compute(facts, current_year=YEAR)
    second = C.compute(build_facts(list(reversed(pts)), locker, None)[0], current_year=YEAR)
    assert first == second
    calcs, findings, refusals = first
    assert [c["id"] for c in calcs] == [f"k{n:03d}" for n in range(1, len(calcs) + 1)]
    assert [c["key"] for c in calcs] == sorted(c["key"] for c in calcs)
    assert [f["key"] for f in findings] == sorted(f["key"] for f in findings)
    assert all(f["id"] == "" for f in findings)
    rules = {c["rule"] for c in calcs}
    assert {"growth", "stated_vs_implied", "share", "sum_vs_total"} <= rules
    assert_recompute(calcs, facts)
    for c in calcs:
        assert math.isfinite(c["value"])
