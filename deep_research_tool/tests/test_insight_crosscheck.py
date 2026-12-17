"""
Cross-checks and the interest ranking of the insight pass
(insight/crosscheck.py): source discrepancies with their explanation
ladder and severity, numeric tension between complementary series,
statement direction (claims_ledger.statement_units, before the ledger's
dedupe), gaps, rank_findings and the printed caps. No LLM, no Web.
"""

from types import SimpleNamespace

import pytest

from deep_research_tool.chartkit import data_layer as dl
from deep_research_tool.chartkit import forms
from deep_research_tool.claims_ledger import build_ledger, statement_units
from deep_research_tool.evidence.locker import EvidenceLocker
from deep_research_tool.evidence.numerical_extractor import NumericalDataPoint
from deep_research_tool.insight import calc as C
from deep_research_tool.insight import crosscheck as X
from deep_research_tool.insight.facts import AGGREGATE_ENTITY, build_facts, build_statements
from deep_research_tool.insight.models import facts_by_id

GOV = "https://www.meti.go.jp/a"
NEWS = "https://news.example.com/b"
BLOG = "https://blog.example.com/c"
YEAR = 2025


def F(fid, entity, metric, year, value, unit, *, url=GOV, forecast=False, fiscal=False, span=None,
      sections=("1",), importance=0.5, basis="公表", published="", key_number=False):
    mkey = dl.metric_key(metric)
    base_metric, qualifier = forms.split_metric_key(mkey)
    base_unit, factor, _l = dl.parse_unit(unit)
    return {
        "id": fid, "layer": "fact", "ledger_id": None, "key_number": key_number,
        "entity": entity, "entity_key": dl.entity_base_key(entity) or AGGREGATE_ENTITY,
        "metric": metric, "metric_key": mkey, "base_metric": base_metric,
        "scope": qualifier[1:] if qualifier.startswith("｜") else qualifier,
        "period": str(year), "year": year, "granularity": "annual", "fiscal": fiscal,
        "span": list(span) if span else None, "forecast": forecast,
        "value": value, "unit": unit, "base_unit": base_unit, "factor": factor,
        "base_value": value * factor, "basis": basis, "evidence_id": "e-" + fid, "url": url,
        "canonical_url": forms.canonical_url(url), "title": "", "raw_text": "",
        "published_date": published, "sections": list(sections), "importance": importance,
    }


def check(facts, statements=(), units=(), calcs=(), body=None):
    return X.cross_check(list(facts), list(statements), list(units), list(calcs),
                         body_texts=body or {}, current_year=YEAR)


def of_kind(findings, kind):
    return [f for f in findings if f["kind"] == kind]


def unit(text, url, section, score=0.5):
    return {"text": text, "section": section, "url": url, "title": "", "score": score, "evidence_id": ""}


# ----------------------------------------------------------------------
# source discrepancy
# ----------------------------------------------------------------------

class TestDiscrepancy:

    def test_the_five_percent_threshold(self):
        a = F("f1", "A社", "売上高", 2023, 100, "億円")
        _x, found = check([a, F("f2", "A社", "売上高", 2023, 104.9, "億円", url=NEWS)])
        assert of_kind(found, "discrepancy") == []
        extra, found = check([a, F("f2", "A社", "売上高", 2023, 106, "億円", url=NEWS)])
        (d,) = of_kind(found, "discrepancy")
        (calc,) = [c for c in extra if c["rule"] == "rel_diff"]
        assert calc["value"] == pytest.approx(6 / 106)
        assert calc["formula"] == "(106 - 100) / 106 = 0.0566"
        assert d["title"] == "A社の売上高 2023年は、出典によって 100億円 と 106億円（差 5.7%）"
        assert d["facts"] == ["f1", "f2"] and d["severity"] == "low"

    def test_the_one_point_threshold_of_percentages(self):
        a = F("f1", "A社", "営業利益率", 2023, 10.0, "%")
        assert of_kind(check([a, F("f2", "A社", "営業利益率", 2023, 10.9, "%", url=NEWS)])[1],
                       "discrepancy") == []
        extra, found = check([a, F("f2", "A社", "営業利益率", 2023, 11.2, "%", url=NEWS)])
        (d,) = of_kind(found, "discrepancy")
        (calc,) = [c for c in extra if c["rule"] == "rel_diff"]
        assert calc["unit"] == "pt" and calc["display"] == "+1.2 pt"
        assert calc["formula"] == "11.2 - 10 = 1.2"

    def test_the_explanation_ladder(self):
        lo = F("f1", "A社", "売上高", 2023, 12, "万円", basis="二次", published="2023-01-10")
        hi = F("f2", "A社", "売上高", 2023, 12, "億円", url=NEWS, forecast=True, fiscal=True,
               published="2024-03-01")
        codes = [e["code"] for e in X.explanations_for(lo, hi)]
        assert codes == ["scale_suspect", "forecast_vs_actual", "fiscal_vs_calendar",
                         "publication_dates_differ", "basis_differs"]
        texts = X.explanations_for(lo, hi)
        assert texts[0]["text"] == "桁の読み違いの可能性（抽出の誤りを含む）"
        assert texts[3]["text"] == "公表時期が違う（2023年1月／2024年3月）"
        plain = X.explanations_for(F("f1", "A社", "売上高", 2023, 100, "億円"),
                                   F("f2", "A社", "売上高", 2023, 130, "億円", url=NEWS))
        assert [e["code"] for e in plain] == ["unexplained"]
        # 10^4 apart (12万円 / 12億円) is a scale suspect; 3x is not
        assert [e["code"] for e in X.explanations_for(F("f1", "A社", "売上高", 2023, 12, "万円"),
                                                      F("f2", "A社", "売上高", 2023, 12, "億円"))] \
            == ["scale_suspect"]
        assert "scale_suspect" not in [e["code"] for e in X.explanations_for(
            F("f1", "A社", "売上高", 2023, 100, "億円"), F("f2", "A社", "売上高", 2023, 300, "億円"))]

    def test_severity(self):
        assert X.discrepancy_severity(0.25, False, ["unexplained"]) == "high"
        assert X.discrepancy_severity(0.25, False, ["publication_dates_differ", "basis_differs"]) == "high"
        assert X.discrepancy_severity(0.25, False, ["forecast_vs_actual"]) == "medium"
        assert X.discrepancy_severity(0.12, False, ["unexplained"]) == "medium"
        assert X.discrepancy_severity(0.06, False, ["unexplained"]) == "low"
        assert X.discrepancy_severity(0.06, False, ["fiscal_vs_calendar"]) == "low"
        assert X.discrepancy_severity(0.9999, False, ["scale_suspect"]) == "medium"
        assert X.discrepancy_severity(3.5, True, ["unexplained"]) == "high"
        assert X.discrepancy_severity(2.5, True, ["unexplained"]) == "medium"
        assert X.discrepancy_severity(1.5, True, ["unexplained"]) == "low"
        _x, found = check([F("f1", "A社", "売上高", 2023, 12, "万円"),
                           F("f2", "A社", "売上高", 2023, 12, "億円", url=NEWS)])
        (d,) = of_kind(found, "discrepancy")
        assert d["severity"] == "medium" and d["surprise"] == pytest.approx(0.3)

    def test_fiscal_and_forecast_are_explanations_not_other_cells(self):
        _x, found = check([F("f1", "A社", "売上高", 2023, 100, "億円"),
                           F("f2", "A社", "売上高", 2023, 130, "億円", url=NEWS, fiscal=True)])
        (d,) = of_kind(found, "discrepancy")
        assert [e["code"] for e in d["explanations"]] == ["fiscal_vs_calendar"]
        assert d["severity"] == "medium"

    def test_domestic_and_world_are_never_a_discrepancy(self):
        _x, found = check([F("f1", "", "国内市場規模", 2023, 1000, "億円"),
                           F("f2", "", "世界市場規模", 2023, 3, "兆円", url=NEWS),
                           F("f3", "", "市場規模", 2023, 2, "兆円", url=BLOG)])
        assert of_kind(found, "discrepancy") == []

    def test_one_page_is_no_discrepancy_and_three_pages_are_one(self):
        _x, found = check([F("f1", "A社", "売上高", 2023, 100, "億円"),
                           F("f2", "A社", "売上高", 2023, 130, "億円", url=NEWS),
                           F("f3", "A社", "売上高", 2023, 115, "億円", url=BLOG)])
        (d,) = of_kind(found, "discrepancy")
        assert d["facts"] == ["f1", "f3", "f2"]
        assert "100億円 から 130億円（3件、差 23.1%）" in d["title"]


# ----------------------------------------------------------------------
# numeric tension
# ----------------------------------------------------------------------

class TestNumericTension:

    def series(self, cap_end):
        return [F("f1", "日本", "需要量", 2020, 100, "GWh", sections=("2",)),
                F("f2", "日本", "需要量", 2023, 172.8, "GWh", sections=("2",)),
                F("f3", "日本", "生産能力", 2020, 100, "GWh", url=NEWS, sections=("5",)),
                F("f4", "日本", "生産能力", 2023, cap_end, "GWh", url=NEWS, sections=("5",))]

    def test_demand_against_capacity_growth_gap(self):
        facts = self.series(109.2727)
        extra, found = check(facts)
        (t,) = of_kind(found, "numeric_tension")
        assert t["title"] == ("第2章の出典では日本の需要量の年平均成長率 20.0%（2020→2023年）、"
                              "第5章の出典では日本の生産能力の 3.0%（2020→2023年、差 17.0 pt）")
        assert t["cross_chapter"] is True and t["severity"] == "medium"
        gap = next(c for c in extra if c["rule"] == "growth_gap")
        assert gap["value"] == pytest.approx(0.17, abs=1e-4)
        assert gap["args"]["a"] == ["f1", "f2"] and gap["args"]["b"] == ["f3", "f4"]
        assert C.recompute(gap, facts_by_id(facts)) == pytest.approx(gap["value"])

    def test_opposite_directions(self):
        _x, found = check(self.series(90))
        (t,) = of_kind(found, "numeric_tension")
        assert t["title"].endswith("。向きが逆") and t["severity"] == "high"
        assert t["surprise"] == pytest.approx(0.9)

    def test_a_similar_pace_or_one_year_of_overlap_is_none(self):
        assert of_kind(check(self.series(160))[1], "numeric_tension") == []
        facts = self.series(90)
        facts[3] = F("f4", "日本", "生産能力", 2021, 90, "GWh", url=NEWS, sections=("5",))
        facts[2] = F("f3", "日本", "生産能力", 2019, 100, "GWh", url=NEWS, sections=("5",))
        assert of_kind(check(facts)[1], "numeric_tension") == []

    def test_other_scopes_are_not_paired(self):
        facts = self.series(90)
        facts[2] = F("f3", "日本", "世界生産能力", 2020, 100, "GWh", url=NEWS, sections=("5",))
        facts[3] = F("f4", "日本", "世界生産能力", 2023, 90, "GWh", url=NEWS, sections=("5",))
        assert facts[2]["scope"] == "世界"
        assert of_kind(check(facts)[1], "numeric_tension") == []


# ----------------------------------------------------------------------
# statement direction
# ----------------------------------------------------------------------

def part(points, url, score=0.6):
    return SimpleNamespace(key_points=list(points), processed_content="", source_url=url,
                           source_title=url.split("/")[2], importance_score=score, relevance_score=score)


class TestStatements:

    UP = "国内のEV充電器の設置台数は2024年に大きく拡大した"
    DOWN = "国内のEV充電器の設置台数は2024年に大きく縮小した"

    def test_opposite_statements_the_ledger_merged_are_found_in_the_units(self):
        parts = {"1": [part([self.UP], NEWS)], "3": [part([self.DOWN], BLOG)]}
        ledger = build_ledger(parts, None, None)
        assert len(ledger.statements()) == 1            # dedupe merged the two
        units = statement_units(parts)
        assert [u["text"] for u in units] == [self.UP, self.DOWN]
        statements = build_statements(ledger)
        extra, found = check([], statements, units)
        (d,) = of_kind(found, "direction_conflict")
        assert d["title"] == "同じ話題（共通の語: 国内、EV、充電器、設置台数）で向きが逆の記述が2件（判定: 方向語の対）"
        assert [q["direction"] for q in d["quotes"]] == ["up", "down"]
        assert [q["text"] for q in d["quotes"]] == [self.UP, self.DOWN]
        assert d["statements"] == [statements[0]["id"]]
        (calc,) = [c for c in extra if c["id"] in d["calcs"]]
        assert calc["rule"] == "count" and calc["value"] == 2 and calc["formula"] == ""
        assert "拡大／縮小" in calc["method"] and "文字の重なり 100% で判定" in calc["method"]

    def test_the_same_page_and_negated_words_are_skipped(self):
        same_page = [unit(self.UP, NEWS, "1"), unit(self.DOWN, NEWS + "?utm_source=x", "3")]
        assert of_kind(check([], [], same_page)[1], "direction_conflict") == []
        negated = [unit("国内のEV充電器の設置台数は2024年に大きく拡大していない", NEWS, "1"),
                   unit(self.DOWN, BLOG, "3")]
        assert of_kind(check([], [], negated)[1], "direction_conflict") == []
        both = [unit("国内のEV充電器の設置台数は減少から回復へ", NEWS, "1"), unit(self.DOWN, BLOG, "3")]
        assert of_kind(check([], [], both)[1], "direction_conflict") == []

    def test_complementary_subjects_across_chapters(self):
        units = [unit("国内の半導体製造装置の需要は拡大している", NEWS, "2"),
                 unit("国内の半導体製造装置の供給は減少している", BLOG, "5")]
        extra, found = check([], [], units)
        (t,) = of_kind(found, "statement_tension")
        # different subjects: not one topic in two directions
        assert of_kind(found, "direction_conflict") == []
        assert t["title"].startswith("第2章に需要の増加、第5章に供給の減少を述べる記述（共通の語: ")
        assert t["cross_chapter"] is True and t["lens_hint"] == "engineering"
        assert [q["section"] for q in t["quotes"]] == ["2", "5"]

    def test_a_statement_tension_needs_two_chapters_and_shared_words(self):
        same_chapter = [unit("国内の半導体製造装置の需要は拡大している", NEWS, "2"),
                        unit("国内の半導体製造装置の供給は減少している", BLOG, "2")]
        assert of_kind(check([], [], same_chapter)[1], "statement_tension") == []
        unrelated = [unit("国内の半導体製造装置の需要は拡大している", NEWS, "2"),
                     unit("欧州の電力の供給は減少している", BLOG, "5")]
        assert of_kind(check([], [], unrelated)[1], "statement_tension") == []


# ----------------------------------------------------------------------
# gaps
# ----------------------------------------------------------------------

class TestGaps:

    def statements(self, *texts):
        return [{"id": f"c{n:04d}", "layer": "fact", "text": t, "sections": ["1"], "urls": [NEWS],
                 "evidence_ids": [], "importance": 0.5} for n, t in enumerate(texts, 1)]

    def test_a_viewpoint_nobody_mentions(self):
        texts = ("需要が拡大している", "生産能力の増強が続く", "価格が下がっている", "過去の転換と似ている",
                 "競合の参入が相次ぐ")
        _x, found = check([], self.statements(*texts))
        lenses = sorted(f["lens_hint"] for f in of_kind(found, "gap_viewpoint"))
        assert lenses == ["base_rate", "regulation"]
        reg = next(f for f in of_kind(found, "gap_viewpoint") if f["lens_hint"] == "regulation")
        assert reg["title"] == "台帳の数値 0件と記述 5件のうち、規制・制度に当たるもの: 0件"
        _x, found = check([], self.statements(*texts, "補助金の規制が変わる"))
        assert "regulation" not in [f["lens_hint"] for f in of_kind(found, "gap_viewpoint")]
        # too few items: no viewpoint gap
        assert of_kind(check([], self.statements(*texts[:4]))[1], "gap_viewpoint") == []

    def test_a_metric_most_peers_report(self):
        facts = []
        n = 0
        for e in ("A社", "B社", "C社", "D社"):
            for metric, value in (("営業利益", 10), ("従業員数", 100)) + ((("売上高", 100),) if e != "D社" else ()):
                n += 1
                facts.append(F(f"f{n:02d}", e, metric, 2023, value, "人" if metric == "従業員数" else "億円"))
        _x, found = check(facts)
        (g,) = of_kind(found, "gap_matrix")
        assert g["title"] == "2023年の売上高は 3者（A社、B社、C社）の値が台帳にあり、D社には無い"
        assert len(g["facts"]) == 3

    def test_a_stale_key_number_and_forecasts_only(self):
        facts = [F("f1", "A社", "売上高", 2019, 100, "億円", key_number=True),
                 F("f2", "A社", "売上高", 2020, 110, "億円"),
                 F("f3", "B社", "売上高", 2020, 50, "億円"),                       # not a key number
                 F("f4", "C社", "販売台数", 2027, 30, "万台", forecast=True),
                 F("f5", "C社", "販売台数", 2030, 50, "万台", forecast=True),
                 F("f6", "C社", "シェア", 2030, 12, "%", forecast=True)]           # a rate: no gap
        extra, found = check(facts)
        (stale,) = of_kind(found, "gap_stale")
        assert stale["title"] == "主要な数値（A社の売上高）の最新の実績は 2020年（2025年の5年前）"
        stale_calc = next(c for c in extra if c["id"] in stale["calcs"])
        assert stale_calc["display"] == "5年"
        (only,) = of_kind(found, "gap_forecast_only")
        assert only["title"] == "C社の販売台数は見通し値だけで、実績値が台帳に無い（見通し 2件）"
        assert only["facts"] == ["f4", "f5"]


# ----------------------------------------------------------------------
# ranking, caps, ids
# ----------------------------------------------------------------------

def finding(kind, facts, surprise=0.5, key="k", values=(), caveats=(), explanations=()):
    calc = {"key": key, "display": values[0] if values else "", "caveat_codes": list(caveats), "id": ""}
    fnd = C.new_finding(kind, title=("t", "t"), calcs=[calc] if values else [], facts=facts,
                        surprise=surprise, explanations=explanations, key_extra=(key,))
    fnd["caveat_codes"] = list(caveats)
    return fnd


class TestRanking:

    def test_the_interest_formula(self):
        a = F("f1", "A社", "売上高", 2023, 100, "億円", importance=0.6)
        b = F("f2", "A社", "売上高", 2024, 120, "億円", importance=0.4)
        fnd = finding("growth", [a, b], surprise=0.5, values=("20.0%",))
        (out,) = X.rank_findings([fnd], [a, b], body_texts={})
        assert out["weight"] == pytest.approx(0.6) and out["confidence"] == pytest.approx(1.0)
        assert out["interest"] == pytest.approx(0.4 * 0.5 * 0.6)
        assert out["id"] == "x001" and out["uncombined"] is False and out["in_body"] is False
        # a key number raises the weight; a secondary source and a definition caveat lower the confidence
        k = dict(a, key_number=True, basis="二次")
        fnd = finding("share", [k, b], surprise=0.8, values=("30.0%",), caveats=("definition",))
        (out,) = X.rank_findings([fnd], [k, b], body_texts={})
        assert out["weight"] == pytest.approx(0.8)
        assert out["confidence"] == pytest.approx(0.8 * 0.7)
        assert out["interest"] == pytest.approx(0.85 * 0.8 * 0.8 * 0.56)

    def test_an_uncombined_pair_rises_and_a_told_value_falls(self):
        a = F("f1", "A社", "売上高", 2023, 100, "億円", sections=("1",), importance=0.5)
        b = F("f2", "A社", "売上高", 2023, 130, "億円", url=NEWS, sections=("3",), importance=0.5)
        c = F("f3", "A社", "売上高", 2023, 130, "億円", sections=("1",), importance=0.5)
        apart = finding("discrepancy", [a, b], key="apart", values=("23.1%",))
        together = finding("discrepancy", [a, c], key="together", values=("23.1%",))
        ranked = X.rank_findings([together, apart], [a, b, c], body_texts={})
        assert [f["key"] for f in ranked] == [apart["key"], together["key"]]
        assert apart["uncombined"] is True and together["uncombined"] is False
        assert apart["interest"] == pytest.approx(together["interest"] * 1.25)
        told = finding("discrepancy", [a, b], key="told", values=("23.1%",))
        X.rank_findings([told], [a, b], body_texts={"2": "A社の売上高は出典により23.1%違う。別の文。"})
        assert told["in_body"] is True
        assert told["interest"] == pytest.approx(apart["interest"] * 0.5, abs=1e-6)
        other = finding("discrepancy", [a, b], key="other", values=("23.1%",))
        X.rank_findings([other], [a, b], body_texts={"2": "B社は23.1%。A社は別。"})
        assert other["in_body"] is False

    def test_ties_sort_by_key_and_ids_follow(self):
        a = F("f1", "A社", "売上高", 2023, 100, "億円")
        fs = [finding("growth", [a], key=k, values=("1.0%",)) for k in ("b", "a", "c")]
        ranked = X.rank_findings(fs, [a], body_texts={})
        assert [f["key"] for f in ranked] == sorted(f["key"] for f in fs)
        assert [f["id"] for f in ranked] == ["x001", "x002", "x003"]

    def test_printed_caps_per_scale(self):
        fs = []
        for n in range(4):
            fs.append({"kind": "growth", "interest": 0.9 - n * 0.01, "key": f"g{n}", "severity": "medium"})
            fs.append({"kind": "discrepancy", "interest": 0.8 - n * 0.01, "key": f"d{n}",
                       "severity": "low" if n == 0 else "high"})
            fs.append({"kind": "gap_matrix" if n % 2 else "gap_stale", "interest": 0.7 - n * 0.01,
                       "key": f"z{n}", "severity": "medium"})
            fs.append({"kind": "share", "interest": 0.6 - n * 0.01, "key": f"s{n}", "severity": "medium"})
        saving = X.select_printed(fs, "saving")
        assert [f["key"] for f in saving] == ["g0", "d1", "d2", "z0", "z1"]
        neutral = X.select_printed(fs, "neutral")
        assert [f["key"] for f in neutral] == ["g0", "g1", "d1", "d2", "d3", "z0", "z1", "s0"]
        pro = X.select_printed(fs, "pro")
        assert [f["key"] for f in pro] == ["g0", "g1", "d1", "d2", "d3", "z0", "z1", "z2",
                                           "s0", "s1", "s2", "s3"]
        assert all(f["key"] != "d0" for f in pro)                     # a low discrepancy is never printed
        assert X.PRINT_CAPS["saving"] == {"findings": 5, "growth": 1, "discrepancy": 2, "gaps": 2}


class TestReviewFixes:

    def test_two_unnamed_markets_of_different_pages_are_a_scope_question(self):
        _x, found = check([F("f1", "", "市場規模", 2023, 800, "億円", sections=("2",)),
                           F("f2", "", "市場規模", 2023, 5, "兆円", url=NEWS, sections=("4",))])
        (d,) = of_kind(found, "discrepancy")
        assert [e["code"] for e in d["explanations"]] == ["market_scope"] and d["severity"] == "medium"

    def test_a_percent_discrepancy_title_is_unsigned(self):
        _x, found = check([F("f1", "A社", "営業利益率", 2023, 12, "%"),
                           F("f2", "A社", "営業利益率", 2023, 15, "%", url=NEWS)])
        (d,) = of_kind(found, "discrepancy")
        assert d["title"] == "A社の営業利益率 2023年は、出典によって 12% と 15%（差 3.0 pt）"
        assert d["title_en"].endswith("(3.0 pt apart)")

    def test_a_negative_operand_is_in_parentheses(self):
        extra, _f = check(TestNumericTension().series(90))
        gap = next(c for c in extra if c["rule"] == "growth_gap")
        assert gap["formula"] == "0.2 - (-0.0345) = 0.235"

    def test_forecasts_and_stated_rates_count_as_base_rate_material(self):
        texts = ("需要が拡大している", "生産能力の増強が続く", "価格が下がっている", "過去の転換と似ている",
                 "競合の参入が相次ぐ")
        statements = TestGaps().statements(*texts)
        for fact, gap in ((F("f1", "A社", "販売台数", 2023, 50, "万台"), True),
                          (F("f1", "A社", "販売台数", 2030, 50, "万台", forecast=True), False),
                          (F("f1", "A社", "販売台数 年平均成長率", 2024, 5, "%", span=(2020, 2024)), False)):
            _x, found = check([fact], statements)
            assert ("base_rate" in [f["lens_hint"] for f in of_kind(found, "gap_viewpoint")]) is gap
        extra, found = check([F("f1", "A社", "販売台数", 2023, 50, "万台")], statements)
        g = next(f for f in of_kind(found, "gap_viewpoint") if f["lens_hint"] == "base_rate")
        calc = next(c for c in extra if c["id"] in g["calcs"])
        assert calc["method"].endswith("を含む指標名・記述と、見通しの値・記載の成長率を数えた")

    def test_a_repeat_takes_no_place_under_the_caps(self):
        fs = [{"id": "x1", "kind": "pace", "calcs": ["k3", "k1", "k2"], "interest": 0.9, "key": "a"},
              {"id": "x2", "kind": "growth", "calcs": ["k1"], "interest": 0.8, "key": "b"},
              {"id": "x3", "kind": "growth", "calcs": ["k2"], "interest": 0.7, "key": "c"},
              {"id": "x4", "kind": "growth", "calcs": ["k4"], "interest": 0.6, "key": "d"},
              {"id": "x5", "kind": "growth", "calcs": ["k5"], "interest": 0.5, "key": "e"},
              {"id": "x6", "kind": "share", "calcs": ["k5"], "interest": 0.4, "key": "f"}]
        assert [f["id"] for f in X.select_printed(fs, "pro")] == ["x1", "x4", "x5"]
        # one growth at saving: x5 is not printed, so x6 is no repeat of it
        assert [f["id"] for f in X.select_printed(fs, "saving")] == ["x1", "x4", "x6"]


def test_keys_and_ids_are_stable_across_runs(tmp_path):
    locker = EvidenceLocker(research_id="t", output_dir=tmp_path)
    gov = locker.add_evidence(url=GOV, title="gov", section_reference="1", extracted_text=(
        "A社の売上高は2022年に100億円、2023年に110億円。需要量は2020年に100GWh、2023年に172.8GWh。"))
    news = locker.add_evidence(url=NEWS, title="news", section_reference="2", extracted_text=(
        "A社の売上高は2023年に130億円。生産能力は2020年に100GWh、2023年に90GWh。"))
    pts = [NumericalDataPoint(value=v, unit=u, metric_name=m, subject=s, year=y, raw_text=r,
                              evidence_id=ev.id, source_url=ev.url, section_id=sec)
           for v, u, m, s, y, r, ev, sec in (
               (100, "億円", "売上高", "A社", 2022, "2022年に100億円", gov, "1"),
               (110, "億円", "売上高", "A社", 2023, "2023年に110億円", gov, "1"),
               (100, "GWh", "需要量", "日本", 2020, "2020年に100GWh", gov, "1"),
               (172.8, "GWh", "需要量", "日本", 2023, "2023年に172.8GWh", gov, "1"),
               (130, "億円", "売上高", "A社", 2023, "2023年に130億円", news, "2"),
               (100, "GWh", "生産能力", "日本", 2020, "2020年に100GWh", news, "2"),
               (90, "GWh", "生産能力", "日本", 2023, "2023年に90GWh", news, "2"))]
    units = [unit(TestStatements.UP, NEWS, "1"), unit(TestStatements.DOWN, BLOG, "2")]

    def once(points):
        facts, _ex = build_facts(points, locker, None)
        calcs, findings, _r = C.compute(facts, current_year=YEAR)
        extra, more = X.cross_check(facts, [], units, calcs, body_texts={"1": "本文。"}, current_year=YEAR)
        ranked = X.rank_findings(findings + more, facts, body_texts={"1": "本文。"})
        return calcs + extra, ranked

    calcs1, ranked1 = once(pts)
    calcs2, ranked2 = once(list(reversed(pts)))
    assert calcs1 == calcs2 and ranked1 == ranked2
    kinds = {f["kind"] for f in ranked1}
    assert {"discrepancy", "numeric_tension", "direction_conflict", "growth"} <= kinds
    ids = [c["id"] for c in calcs1]
    assert ids == [f"k{n:03d}" for n in range(1, len(ids) + 1)]
    assert len(set(c["key"] for c in calcs1)) == len(calcs1)
    known = {c["id"] for c in calcs1}
    assert all(set(f["calcs"]) <= known and f["calcs"] for f in ranked1)
    assert [f["id"] for f in ranked1] == [f"x{n:03d}" for n in range(1, len(ranked1) + 1)]
    assert all("_calc_objs" not in f for f in ranked1)
