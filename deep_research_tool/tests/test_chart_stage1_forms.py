"""
Charts, stage 1 (new forms for the enhanced style: donut, slope, ridge,
line_period) — the program side: eligibility gates, the common period
axis, the final form of a panel (fallback / replacement), resolve and
validate of each new form, the prompt and the catalog hints, the
single-source composition in the data layer, chart_yield.json and the
off switch (config + CLI only).

Everything keeps today's behaviour for classic and for enhanced with
the switch off (every chartkit keyword defaults to off).
No paid API, no network.
"""

import hashlib
import json
from types import SimpleNamespace

import pytest

from deep_research_tool.chartkit import STAGE1_FORMS, build_section_catalog, forms, spec
from deep_research_tool.chartkit.data_layer import SourcePolicy
from deep_research_tool.chartkit.spec import SpecError, resolve, validate, validate_panels
from deep_research_tool.evidence.numerical_extractor import NumericalDataPoint
from deep_research_tool.scripts import chart_census

CLASSIC_PROMPT_SHA = {
    "ja": "ec44ee6f917431dde4a1df47d57de4a7711ff2baddc67a11f7d17192b29a6aab",
    "en": "6ab97a37192f464b3d270b097848c7598c1db0a836093aebfb5accd06d3e98fc",
}
FIVE = ("bar", "hbar", "stacked_bar", "stacked_hbar", "line_xy")
GOV = "https://www.stat.go.jp/x"


# ----------------------------------------------------------------------
# hand-made chapter data (the shape of SectionCatalog.to_data(extended=True))
# ----------------------------------------------------------------------

def _src(eid="e1", forecast=False, url=None):
    return {"evidence_id": eid, "url": url or f"https://{eid}.example/x", "title": eid,
            "raw_text": "x", "forecast": forecast}


def _ts(labels, values, entity="A社", unit="億円", metric="売上高", base="円", fiscal=None,
        sources=None, basis=None):
    return {"_labels": list(labels), "kind": "time", "entity": entity, "year": None,
            "name": f"{entity} {metric}", "unit": unit, "metric_key": metric, "base_unit": base,
            "values": list(values),
            "basis": basis or [None if v is None else "公表" for v in values],
            "sources": sources or [None if v is None else _src() for v in values],
            "fiscal": fiscal if fiscal is not None else [False] * len(values)}


def _cmp(labels, values, year=2024, unit="%", metric="シェア｜国内", sources=None, basis=None):
    return {"_labels": list(labels), "kind": "comparison", "entity": "", "year": year,
            "name": f"{metric} {year}", "unit": unit, "metric_key": metric, "base_unit": unit,
            "values": list(values), "basis": basis or ["公表"] * len(values),
            "sources": sources or [_src() for _ in values], "fiscal": [False] * len(values)}


def _data(**series):
    data = {"_meta": {"section": "1"}}
    for key, s in series.items():
        s = dict(s)
        data[f"L_{key}"] = s.pop("_labels")
        s["labels_ref"] = f"L_{key}"
        data[key] = s
    return data


def _panel(form, *keys, pid="p1", role="emphasis", **extra):
    p = {"id": pid, "form": form, "title": "題（億円）", "labels_ref": f"L_{keys[0]}",
         "series": [{"name": k, "values_ref": k, "role": role if i == 0 else "context"}
                    for i, k in enumerate(keys)],
         "caption": "出所（公表）", "judgment": "推移を見る。"}
    p.update(extra)
    return p


SHARE = (["A社", "B社", "C社", "その他"], [45.2, 30.1, 14.6, 9.9])
YEARS = ["2020", "2021", "2022", "2023"]


def _five_series():
    return {f"t{i}": _ts(YEARS, [10 * i + j for j in range(4)], entity=f"E{i}") for i in range(1, 6)}


# ----------------------------------------------------------------------
# periods
# ----------------------------------------------------------------------

class TestPeriods:
    def test_parse_and_sort_key(self):
        assert forms.parse_period_label("2024") == ("annual", 2024)
        assert forms.parse_period_label("2024H2") == ("half", 4049)
        assert forms.parse_period_label("2024Q3") == ("quarter", 8098)
        assert forms.parse_period_label("2024-03") == ("month", 24290)
        for bad in ("2024Q5", "2024H3", "2024-13", "2024-3", "FY2024", "24Q1", "2024年", "", None, 2024):
            assert forms.parse_period_label(bad) is None, bad
        labels = ["2024Q1", "2023Q4", "2023Q2"]
        assert sorted(labels, key=lambda x: forms.parse_period_label(x)[1]) == ["2023Q2", "2023Q4", "2024Q1"]

    def test_period_x(self):
        assert [forms.period_x(x) for x in ("2023", "2023Q2", "2023H2", "2024-01", "2023-07")] == \
            [2023.0, 2023.25, 2023.5, 2024.0, 2023.5]
        with pytest.raises(ValueError):
            forms.period_x("上期")

    def test_axis_union_and_gcd_fill(self):
        assert forms.period_axis([["2023Q4", "2023Q1"], ["2024Q1"]], fill=False) == ["2023Q1", "2023Q4", "2024Q1"]
        assert forms.period_axis([["2023Q4", "2023Q1"], ["2024Q1"]], fill=True) == \
            ["2023Q1", "2023Q2", "2023Q3", "2023Q4", "2024Q1"]
        # every second year: the lattice keeps the step, nothing is invented between
        assert forms.period_axis([["2018", "2020", "2024"]], fill=True) == ["2018", "2020", "2022", "2024"]
        assert forms.period_axis([["2015", "2020", "2025"]], fill=True) == ["2015", "2020", "2025"]
        assert forms.period_axis([], fill=True) == []

    def test_sub_year_axes_fill_every_period(self):
        # evenly spaced missing quarters / months are still missing: the
        # axis never becomes a coarser lattice (only years keep their step)
        assert forms.period_axis([["2023Q1", "2023Q3", "2024Q1", "2024Q3"]], fill=True) == \
            ["2023Q1", "2023Q2", "2023Q3", "2023Q4", "2024Q1", "2024Q2", "2024Q3"]
        assert forms.period_axis([["2021Q1", "2022Q1", "2023Q1"]], fill=True) == \
            [f"{y}Q{q}" for y in (2021, 2022) for q in (1, 2, 3, 4)] + ["2023Q1"]
        assert forms.period_axis([["2023-01", "2023-03", "2023-05"]], fill=True) == \
            ["2023-01", "2023-02", "2023-03", "2023-04", "2023-05"]
        assert forms.period_axis([["2023-11", "2024-02"]], fill=True) == ["2023-11", "2023-12", "2024-01", "2024-02"]
        assert forms.period_axis([["2023H2"], ["2024H2"]], fill=True) == ["2023H2", "2024H1", "2024H2"]
        # unfilled (the slope's two periods) is as it was
        assert forms.period_axis([["2023Q1", "2024Q1"]], fill=False) == ["2023Q1", "2024Q1"]

    def test_evenly_spaced_missing_quarters_are_gaps_not_a_line(self):
        every_second = ["2023Q1", "2023Q3", "2024Q1", "2024Q3"]
        d = _data(q=_ts(every_second, [10, 14, 12, 18]), q1=_ts(["2021Q1", "2022Q1", "2023Q1"], [1, 2, 3]),
                  m=_ts(["2023-01", "2023-03", "2023-05"], [1, 2, 3]),
                  holed=_ts(["2023Q1", "2023Q2", "2023Q4", "2024Q1", "2024Q2", "2024Q4"], [1, 2, 3, 4, 5, 6]),
                  **{f"r{i}": _ts(every_second, [1, 2, 3, 4], entity=f"E{i}") for i in range(3)})
        for key in ("q", "q1", "m"):
            assert forms.gate_line_period(d, [key]) == "too_sparse", key
            assert forms.choose_form("line_period", [key], d) == ("line_period", None, "too_sparse")
            assert "line_period" not in forms.drawable_forms(d)[key]["forms"]
        assert forms.gate_ridge(d, ["r0", "r1", "r2"]) == "too_sparse"
        # every Q3 missing: drawn, and the missing quarters are None (the line is cut)
        assert forms.gate_line_period(d, ["holed"]) is None
        p = _one(_panel("line_period", "holed"), d)
        assert p["labels"][:4] == ["2023Q1", "2023Q2", "2023Q3", "2023Q4"] and len(p["labels"]) == 8
        assert p["series"][0]["values"] == [1.0, 2.0, None, 3.0, 4.0, 5.0, None, 6.0]

    def test_axis_errors(self):
        with pytest.raises(ValueError, match="mixed_gran"):
            forms.period_axis([["2023"], ["2023Q1"]], fill=True)
        with pytest.raises(ValueError, match="not_period"):
            forms.period_axis([["A社"]], fill=False)
        long = ["2015-01", "2015-02", "2021-02"]
        with pytest.raises(ValueError, match="axis_too_long"):
            forms.period_axis([long], fill=True)
        assert forms.period_axis([long], fill=False) == long
        months = [f"{y}-{m:02d}" for y in range(2018, 2024) for m in range(1, 13)]
        assert len(forms.period_axis([months], fill=True)) == forms.MAX_AXIS == 72


# ----------------------------------------------------------------------
# gates
# ----------------------------------------------------------------------

class TestDonutGate:
    def _gate(self, s):
        return forms.gate_donut(_data(c=s), ["c"])

    def test_the_example_passes(self):
        assert self._gate(_cmp(*SHARE)) is None

    @pytest.mark.parametrize("n, code", [(2, "item_count"), (3, None), (6, None), (7, "item_count")])
    def test_item_count(self, n, code):
        vals = [100 - 10 * (n - 1)] + [10] * (n - 1)
        assert self._gate(_cmp([f"E{i}" for i in range(n)], vals)) == code

    @pytest.mark.parametrize("values, code", [
        ([50, 30, 19], None), ([50, 30, 21], None),             # whole numbers: ±1.5
        ([50, 30, 18], "sum_off"), ([50, 30, 22], "sum_off"),
        ([50, 30, 18.5], "sum_off"),                            # one decimal: ±0.2 for 3 items
        ([45.2, 30.1, 14.6, 9.9], None),                        # 99.8
        ([45.2, 30.1, 14.6, 9.3], "sum_off"),                   # 99.2
        ([60, 30, None], "missing_value"), ([70, 40, -10], "negative")])
    def test_numbers(self, values, code):
        assert forms.donut_numbers_ok(values) == code
        assert self._gate(_cmp(["A", "B", "C", "D"][:len(values)], values)) == code

    def test_tolerance_by_precision(self):
        assert forms.donut_tolerance([50, 30, 20]) == 1.5
        assert forms.donut_tolerance([16.7] * 6) == pytest.approx(0.35)
        assert forms.donut_tolerance([33.33, 33.33, 33.34]) == pytest.approx(0.065)

    def test_each_condition(self):
        ok = _cmp(*SHARE)
        assert forms.gate_donut(_data(c=ok, d=ok), ["c", "d"]) == "multi_series"
        assert self._gate(_ts(YEARS[:3], [50, 30, 20], unit="%", metric="シェア")) == "not_comparison"
        assert self._gate(_cmp(*SHARE, year=None)) == "undated"
        assert self._gate(_cmp(*SHARE, unit="億円")) == "unit_not_percent"
        assert self._gate(_cmp(*SHARE, unit=" ％ ")) is None
        srcs = [_src("e1"), _src("e1"), _src("e2"), _src("e1")]
        assert self._gate(_cmp(*SHARE, sources=srcs)) == "multi_source"
        assert self._gate(_cmp(*SHARE, sources=[_src(), _src(), None, _src()])) == "no_source"
        mixed = [_src(), _src(), _src(forecast=True), _src()]
        assert self._gate(_cmp(*SHARE, sources=mixed)) == "mixed_forecast"
        assert self._gate(_cmp(*SHARE, sources=[_src(forecast=True)] * 4)) is None

    @pytest.mark.parametrize("metric, ok", [
        ("シェア｜国内", True), ("売上構成比", True), ("セグメント別売上内訳", True), ("revenue mix", True),
        ("Market Share", True),
        ("普及率", False), ("回答割合", False), ("シェアの変化", False), ("営業利益率", False),
        ("share growth", False), ("", False), (None, False),
        # 'シェア' inside a sharing service is not a market share; a rate
        # of separate groups is not a composition
        ("カーシェア利用率", False), ("カーシェア会員数構成", False), ("ライドシェア利用", False),
        ("シェアリングサービス", False), ("シェアハウス入居", False), ("shareholder return", False),
        ("サービス利用率の内訳", False), ("シェア別回答", False), ("女性比率の内訳", False),
        ("usage share", False), ("カーシェア市場シェア", True), ("売上構成比率", True), ("EV新車販売シェア", True)])
    def test_only_compositions(self, metric, ok):
        assert forms.is_composition_metric(metric) is ok
        s = _cmp(["A", "B", "C"], [50, 30, 20], metric=metric)
        assert self._gate(s) == (None if ok else "not_composition")

    def test_data_without_metric_key_never_passes(self):
        s = _cmp(*SHARE)
        del s["metric_key"]
        assert self._gate(s) == "not_composition"

    @pytest.mark.parametrize("basis", [["導出"] * 3, ["公表", "導出", "公表"], ["推定"] * 3, ["公表", "公表", "換算"]])
    def test_values_the_program_worked_out_are_not_a_reported_whole(self, basis):
        s = _cmp(["A社", "B社", "C社"], [50, 30, 20], basis=basis)
        assert self._gate(s) == "derived_values"
        d = _data(c=s)
        assert forms.choose_form("hbar", ["c"], d) == ("hbar", None, None)
        assert forms.choose_form("donut", ["c"], d) == ("hbar", "donut_unfit:derived_values", None)
        assert "donut" not in forms.drawable_forms(d)["c"]["forms"]
        assert forms.candidate_counts(d)["donut"] == 0
        assert self._gate(_cmp(["A社", "B社", "C社"], [50, 30, 20], basis=["公表", "二次", "公表"])) is None

    @pytest.mark.parametrize("labels", [["上位3社", "A社", "その他"], ["A社", "B社", "合計"], ["Top 3", "A", "Others"],
                                        ["大手3社", "A社", "B社"]])
    def test_a_row_that_contains_other_rows_is_not_a_slice(self, labels):
        d = _data(c=_cmp(labels, [60, 30, 10]))
        assert forms.gate_donut(d, ["c"]) == "overlapping_rows"
        assert forms.choose_form("hbar", ["c"], d) == ("hbar", None, None)
        assert forms.choose_form("donut", ["c"], d) == ("hbar", "donut_unfit:overlapping_rows", None)

    def test_a_product_name_is_not_a_top_n_row(self):
        # 'Laptop 15' is not 'top 15'; 'シェア比率' is still a share
        d = _data(c=_cmp(["Laptop 15", "Desktop 27", "Tablet 11"], [60, 30, 10]))
        assert forms.gate_donut(d, ["c"]) is None
        assert forms.is_composition_metric("市場シェア比率")
        assert not forms.is_composition_metric("女性比率の内訳")

    @pytest.mark.parametrize("labels, values, strict", [
        (["ノルウェー", "中国", "米国"], [62, 27, 10], "weak_evidence"),        # 99: rates that happen to be near 100
        (["20代", "30代", "40代"], [45, 35, 21], "weak_evidence"),              # 101
        (["A", "B", "C"], [33.3, 33.3, 33.3], "weak_evidence"),                # 99.9 as written
        (["A社", "B社", "C社"], [50, 30, 20], None),                            # exactly 100 as written
        (["A", "B", "C"], [45.2, 30.1, 24.7], None),
        (["A社", "B社", "その他"], [62, 27, 10], None),                         # the source's own remainder row
        (["A", "B", "Others"], [62, 27, 10], None), (["A社", "B社", "C社", "その他"], SHARE[1], None)])
    def test_a_ring_nobody_asked_for_needs_strong_evidence(self, labels, values, strict):
        d = _data(c=_cmp(labels, values))
        assert forms.gate_donut(d, ["c"]) is None                      # a donut the LLM asks for: about 100
        assert forms.gate_donut(d, ["c"], strict=True) == strict
        assert forms.choose_form("donut", ["c"], d) == ("donut", None, None)
        for bars in ("bar", "hbar", "stacked_hbar"):
            want = (bars, None, None) if strict else ("donut", "composition_100", None)
            assert forms.choose_form(bars, ["c"], d) == want


class TestSlopeGate:
    def test_two_annual_periods(self):
        d = _data(a=_ts(["2020", "2024"], [100, 130]), b=_ts(["2020", "2024"], [80, 60], entity="B社"))
        assert forms.gate_slope(d, ["a", "b"]) is None and forms.gate_slope(d, ["a"]) is None

    def test_season(self):
        g = lambda labels: forms.gate_slope(_data(a=_ts(labels, [1, 2])), ["a"])     # noqa: E731
        assert g(["2023Q4", "2024Q1"]) == "season_mismatch"
        assert g(["2024H1", "2024H2"]) == "season_mismatch"
        assert g(["2023-03", "2024-04"]) == "season_mismatch"
        assert g(["2023Q1", "2024Q1"]) is None and g(["2022H2", "2024H2"]) is None
        assert g(["2023-03", "2025-03"]) is None

    def test_codes(self):
        two = ["2020", "2024"]
        d = _data(a=_ts(two, [1, 2]), c=_cmp(*SHARE), three=_ts(YEARS[:3], [1, 2, 3]),
                  q=_ts(["2020Q1", "2021Q1"], [1, 2]), late=_ts(["2021", "2024"], [1, 2]),
                  half=_ts(two, [1, None]), pct=_ts(two, [1, 2], unit="%"),
                  f1=_ts(["2020Q1", "2021Q1"], [1, 2], fiscal=[True, False]),
                  f2=_ts(["2020Q1", "2021Q1"], [1, 2], fiscal=[True, True]))
        assert forms.gate_slope(d, ["a", "c"]) == "not_time"
        assert forms.gate_slope(d, ["a"] * 9) == "not_time"
        assert forms.gate_slope(d, ["a", "q"]) == "mixed_gran"
        assert forms.gate_slope(d, ["three"]) == "period_count"
        assert forms.gate_slope(d, ["a", "late"]) == "period_count"
        assert forms.gate_slope(d, ["half"]) == "period_count"
        assert forms.gate_slope(d, ["a", "half"]) == "missing_endpoint"
        assert forms.gate_slope(d, ["a", "pct"]) == "unit_mixed"
        assert forms.gate_slope(d, ["f1"]) == "fiscal_mixed"
        assert forms.gate_slope(d, ["f2"]) is None and forms.gate_slope(d, ["q", "f2"]) == "fiscal_mixed"


QUARTERS = ["2023Q1", "2023Q2", "2023Q3", "2023Q4", "2024Q1"]


class TestLineGates:
    def test_line_period(self):
        d = _data(q=_ts(QUARTERS, [12, 13.5, None, 15, 16]), y=_ts(YEARS, [1, 2, 3, 4]),
                  c=_cmp(*SHARE), two=_ts(QUARTERS[:2], [1, 2]), pct=_ts(QUARTERS, [1, 2, 3, 4, 5], unit="%"),
                  far=_ts(["2015-01", "2015-02", "2021-02"], [1, 2, 3]),
                  dots=_ts(["2023Q1", "2023Q3", "2024Q2"], [1, 2, 3]),
                  fis=_ts(QUARTERS, [1, 2, 3, 4, 5], fiscal=[True] * 5))
        assert forms.gate_line_period(d, ["q"]) is None
        assert forms.gate_line_period(d, ["y"]) == "annual_labels"
        assert forms.gate_line_period(d, ["q", "y"]) == "mixed_gran"
        assert forms.gate_line_period(d, ["q", "c"]) == "not_time"
        assert forms.gate_line_period(d, ["q", "pct"]) == "unit_mixed"
        assert forms.gate_line_period(d, ["two"]) == "too_few_periods"
        assert forms.gate_line_period(d, ["far"]) == "axis_too_long"
        assert forms.gate_line_period(d, ["dots"]) == "too_sparse"
        assert forms.gate_line_period(d, ["fis"]) is None
        assert forms.gate_line_period(d, ["q", "fis"]) == "fiscal_mixed"

    def test_sparse_series_are_not_lines(self):
        def ridge(*year_sets, strict=False):
            series = {f"s{i}": _ts(ys, list(range(1, len(ys) + 1)), entity=f"E{i}")
                      for i, ys in enumerate(year_sets)}
            return forms.gate_ridge(_data(**series), list(series), strict=strict)
        full = ["2018", "2019", "2020", "2021", "2022", "2023", "2024"]
        assert ridge(full, full, full) is None
        assert ridge(full, full, ["2019", "2021", "2024"]) == "too_sparse"
        assert ridge(full, full, ["2015", "2020", "2024"]) == "too_sparse"
        even, odd = ["2018", "2020", "2022"], ["2019", "2021", "2023"]
        assert ridge(even, even, odd) == "too_sparse"       # the common lattice is yearly
        assert ridge(even, even, even) is None              # a two-year step is a line
        # most points in runs, one period missing: drawn with a gap, but never
        # put in place of a line that is valid today
        holed = ["2018", "2019", "2020", "2022", "2023", "2024"]
        assert ridge(full, full, holed) is None
        assert ridge(full, full, holed, strict=True) == "has_gap"
        assert ridge(full, full, full[2:], strict=True) is None     # a later start is no gap

    def test_ridge_codes(self):
        base = _five_series()
        d = _data(**base, c=_cmp(*SHARE), q=_ts(QUARTERS, [1, 2, 3, 4, 5], entity="Q社"),
                  other=_ts(YEARS, [1, 2, 3, 4], entity="X社", metric="営業利益"),
                  scaled=_ts(YEARS, [1, 2, 3, 4], entity="Y社", unit="兆円"),
                  dup=_ts(YEARS, [1, 2, 3, 4], entity="E1"),
                  short=_ts(YEARS[:2], [1, 2], entity="S社"),
                  fis=_ts(YEARS, [1, 2, 3, 4], entity="F社", fiscal=[True] * 4))
        assert forms.gate_ridge(d, ["t1", "t2", "t3"]) is None
        assert forms.gate_ridge(d, ["t1", "t2"]) == "series_count"
        assert forms.gate_ridge(d, ["t1", "t2", "t3", "t4", "t5", "other", "scaled", "fis", "q"]) == "series_count"
        assert forms.gate_ridge(d, ["t1", "t2", "c"]) == "not_time"
        assert forms.gate_ridge(d, ["t1", "t2", "q"]) == "mixed_gran"
        assert forms.gate_ridge(d, ["t1", "t2", "other"]) == "metric_mixed"
        assert forms.gate_ridge(d, ["t1", "t2", "scaled"]) == "unit_mixed"
        assert forms.gate_ridge(d, ["t1", "t2", "dup"]) == "duplicate_entity"
        assert forms.gate_ridge(d, ["t1", "t2", "fis"]) == "fiscal_mixed"
        two = _data(**{f"s{i}": _ts(YEARS[:2], [1, 2], entity=f"E{i}") for i in range(3)})
        assert forms.gate_ridge(two, ["s0", "s1", "s2"]) == "too_few_periods"
        plain = _data(**{k: {x: v for x, v in s.items() if x != "metric_key"} for k, s in base.items()})
        assert forms.gate_ridge(plain, ["t1", "t2", "t3"]) == "metric_unknown"


class TestTotality:
    BAD = [None, {}, [], "x", {"s": 5}, {"s": {"values": 3}}, {"s": {"values": [1, 2]}},
           {"s": {"values": [{"x": 1, "y": 2}], "kind": "time"}},
           {"L": ["2020"], "s": {"values": [1, 2], "labels_ref": "L", "kind": "time"}},
           {"L": [["2020"], 5], "s": {"values": [1, float("nan")], "labels_ref": "L", "kind": "time",
                                      "metric_key": ["x"], "sources": "no", "fiscal": 3}}]

    @pytest.mark.parametrize("data", BAD)
    def test_gates_never_raise(self, data):
        for keys in (["s"], ["missing"], [], None, [None, 3], "s"):
            for gate in (forms.gate_donut, forms.gate_slope, forms.gate_line_period, forms.gate_ridge):
                assert isinstance(gate(data, keys), str)
            for form in STAGE1_FORMS + FIVE + ("pie", None):
                assert len(forms.choose_form(form, keys, data)) == 3
        assert forms.ridge_groups(data) == []
        assert set(forms.candidate_counts(data).values()) == {0}
        assert isinstance(forms.drawable_forms(data), dict)

    def test_unresolved_code(self):
        d = _data(a=_ts(YEARS, [1, 2, 3, 4]))
        assert forms.gate_ridge(d, ["a", "nope", "a"]) == "unresolved"
        assert forms.gate_slope({"xy": {"values": [{"x": 2020, "y": 1}]}}, ["xy"]) == "unresolved"


class TestHints:
    def _d(self):
        return _data(**_five_series(), two=_ts(["2020", "2024"], [1, 2], entity="Z社", metric="生産量"),
                     q=_ts(QUARTERS, [1, 2, 3, 4, 5], entity="Q社", metric="出荷量"),
                     c=_cmp(*SHARE), big=_cmp(["A", "B", "C"], [300, 200, 100], unit="億円", metric="売上高"),
                     pair=_cmp(["A", "B"], [3, 2], unit="億円", metric="売上高"))

    def test_ridge_groups(self):
        d = self._d()
        assert forms.ridge_groups(d) == [["t1", "t2", "t3", "t4", "t5"]]
        assert forms.ridge_groups(d, ["t1", "t2", "q"]) == []          # fewer than 3 listed members
        assert forms.ridge_groups(d, ["t1", "t3", "t5", "c"]) == [["t1", "t3", "t5"]]
        nine = _data(**{f"t{i}": _ts(YEARS, [1, 2, 3, 4], entity=f"E{i}") for i in range(9)})
        # more than 8: the set is offered and a panel takes 3-8 of it (the
        # gate refuses nine). Before: no hint at all for any of the nine
        assert forms.ridge_groups(nine) == [[f"t{i}" for i in range(9)]]
        assert forms.gate_ridge(nine, [f"t{i}" for i in range(9)]) == "series_count"
        assert forms.gate_ridge(nine, [f"t{i}" for i in range(1, 9)]) is None
        assert forms.candidate_counts(nine)["ridge"] == 1
        assert all(h.get("ridge_group") == "r1" and "ridge" in h["forms"]
                   for h in forms.drawable_forms(nine).values())

    def test_a_series_that_cannot_be_a_band_does_not_cost_the_others_the_ridge(self):
        years = ["2019", "2020", "2021", "2022", "2023", "2024"]
        full = {f"ts{i}": _ts(years, [10 * i + j for j in range(6)], entity=f"E{i}") for i in range(1, 5)}
        # E5 has two points only; E6 is every second year (dots on the yearly axis)
        d = _data(**full, ts5=_ts(["2019", "2024"], [1, 2], entity="E5"))
        four = ["ts1", "ts2", "ts3", "ts4"]
        assert forms.gate_ridge(d, four + ["ts5"]) == "too_sparse"
        assert forms.ridge_groups(d) == [four] and forms.candidate_counts(d)["ridge"] == 1
        hints = forms.drawable_forms(d)
        assert all(hints[k].get("ridge_group") == "r1" and "ridge" in hints[k]["forms"] for k in four)
        assert "ridge" not in hints["ts5"]["forms"] and "ridge_group" not in hints["ts5"]
        d = _data(**full, ts6=_ts(["2019", "2021", "2023"], [1, 2, 3], entity="E6"),
                  ts7=_ts(["2020", "2022", "2024"], [1, 2, 3], entity="E7"))
        assert forms.gate_ridge(d, four + ["ts6", "ts7"]) == "too_sparse"
        assert forms.ridge_groups(d) == [four]
        # whoever is left must still be 3 series that pass together
        d = _data(ts1=full["ts1"], ts2=full["ts2"], ts5=_ts(["2019", "2024"], [1, 2], entity="E5"))
        assert forms.ridge_groups(d) == []
        even, odd = ["2018", "2020", "2022"], ["2019", "2021", "2023"]
        d = _data(a=_ts(even, [1, 2, 3], entity="A"), b=_ts(even, [1, 2, 3], entity="B"),
                  c=_ts(odd, [1, 2, 3], entity="C"))
        assert forms.ridge_groups(d) == []
        # a group that fails for another reason is not rescued
        d = _data(**full, dup=_ts(years, [1, 2, 3, 4, 5, 6], entity="E1"))
        assert forms.ridge_groups(d) == []

    def test_drawable_forms_table(self):
        hints = forms.drawable_forms(self._d())
        stacked = ["stacked_bar", "stacked_hbar"]
        # five series of one metric over four years: also a heatmap (stage 2)
        assert hints["t1"] == {"forms": ["line_xy", "bar", "ridge", "heatmap"] + stacked, "ridge_group": "r1"}
        assert hints["two"] == {"forms": ["slope", "bar"] + stacked}
        assert hints["q"] == {"forms": ["line_period", "bar"] + stacked}
        assert hints["c"] == {"forms": ["bar", "hbar", "donut"] + stacked}
        assert hints["big"] == {"forms": ["bar", "hbar"] + stacked}
        # two items: a grouped bar of two such series is valid, so bars are listed
        assert hints["pair"] == {"forms": ["bar", "hbar"] + stacked}
        assert not any(k.startswith(("L_", "_")) for k in hints)

    def test_every_listed_bar_is_a_panel_validation_accepts(self):
        d = _data(c20=_cmp(["A社", "B社"], [3, 2], unit="億円", metric="売上高", year=2020),
                  c24=_cmp(["A社", "B社"], [5, 4], unit="億円", metric="売上高", year=2024),
                  one=_cmp(["A社"], [3], unit="億円", metric="売上高", year=2019),
                  ta=_ts(["2020", "2024"], [3, 5], entity="A社"), tb=_ts(["2020", "2024"], [2, 4], entity="B社"))
        d["L_c24"] = d["L_c20"]
        d["c24"]["labels_ref"] = "L_c20"
        hints = forms.drawable_forms(d)
        assert hints["c20"]["forms"][:2] == hints["c24"]["forms"][:2] == ["bar", "hbar"]
        assert hints["ta"]["forms"][:2] == ["slope", "bar"]
        assert hints["one"] == {"forms": []}
        for form in ("bar", "hbar"):
            valid, rejected = validate_panels([_panel(form, "c20", "c24")], d, style="enhanced", new_forms=True)
            assert [p["form"] for p in valid] == [form] and not rejected

    def test_candidate_counts(self):
        assert forms.candidate_counts(self._d()) == {"donut": 1, "slope": 1, "line_period": 1, "ridge": 1,
                                                     "scatter": 0, "heatmap": 1, "flow": 0,
                                                     "bubble": 0, "rank": 0, "area": 0, "spread": 0}
        assert chart_census.census_stage1(self._d()) == forms.candidate_counts(self._d())
        # the stage-0 census is as it was
        assert set(chart_census.census_chapter(self._d())) == set(chart_census.SHAPES)


# ----------------------------------------------------------------------
# the final form
# ----------------------------------------------------------------------

class TestChooseForm:
    def _d(self):
        return _data(**_five_series(), c=_cmp(*SHARE), big=_cmp(["A", "B", "C"], [300, 200, 100], unit="億円",
                                                               metric="売上高"),
                     two=_ts(["2020", "2024"], [1, 2], entity="Z社"),
                     two_b=_ts(["2020", "2024"], [5, 2], entity="W社"),
                     q=_ts(QUARTERS, [1, 2, 3, 4, 5], entity="Q社"),
                     q2=_ts(["2023Q1", "2023Q2"], [1, 2], entity="R社"),
                     qdots=_ts(["2023Q1", "2023Q3", "2024Q2"], [1, 2, 3], entity="S社"))

    @pytest.mark.parametrize("requested, keys, expected", [
        # a new form whose gate passes stays
        ("donut", ["c"], ("donut", None, None)),
        ("slope", ["two", "two_b"], ("slope", None, None)),
        ("line_period", ["q"], ("line_period", None, None)),
        ("ridge", ["t1", "t2", "t3"], ("ridge", None, None)),
        # fallbacks
        ("donut", ["big"], ("hbar", "donut_unfit:unit_not_percent", None)),
        ("donut", ["c", "big"], ("hbar", "donut_unfit:multi_series", None)),
        ("slope", ["t1", "t2"], ("line_xy", "slope_unfit:period_count", None)),
        ("slope", ["q"], ("line_period", "slope_unfit:period_count", None)),
        ("line_period", ["t1"], ("line_xy", "line_period_unfit:annual_labels", None)),
        ("ridge", ["t1", "t2"], ("line_xy", "ridge_unfit:series_count", None)),
        ("ridge", ["q"], ("line_period", "ridge_unfit:series_count", None)),
        # no form shows the data: fail with the gate's code
        ("slope", ["q2"], ("slope", None, "season_mismatch")),
        ("slope", ["c"], ("slope", None, "not_time")),
        ("slope", ["qdots"], ("slope", None, "period_count")),
        ("slope", ["t1", "q"], ("slope", None, "mixed_gran")),
        ("line_period", ["q", "t1"], ("line_period", None, "mixed_gran")),
        ("line_period", ["qdots"], ("line_period", None, "too_sparse")),
        ("ridge", ["t1", "t2", "c"], ("ridge", None, "not_time")),
        ("ridge", ["qdots"], ("ridge", None, "series_count")),
        # old forms over data in a new form's exact shape
        ("line_xy", ["two"], ("slope", "two_periods", None)),
        ("line_xy", ["two", "two_b"], ("slope", "two_periods", None)),
        ("line_xy", ["t1", "t2", "t3", "t4", "t5"], ("ridge", "many_series", None)),
        ("line_xy", ["q"], ("line_period", "subyear_labels", None)),
        ("bar", ["c"], ("donut", "composition_100", None)),
        ("hbar", ["c"], ("donut", "composition_100", None)),
        ("stacked_hbar", ["c"], ("donut", "composition_100", None)),
        # not replaced
        ("line_xy", ["t1", "t2", "t3", "t4"], ("line_xy", None, None)),
        ("line_xy", ["t1"], ("line_xy", None, None)),
        ("bar", ["two"], ("bar", None, None)),
        ("bar", ["big"], ("bar", None, None)),
        ("stacked_bar", ["c"], ("stacked_bar", None, None)),
        ("stacked_hbar", ["c", "big"], ("stacked_hbar", None, None)),
        ("bar", ["nope"], ("bar", None, None)),
        ("ridge", ["nope"], ("ridge", None, None)),
        ("pie", ["c"], ("pie", None, None)),
    ])
    def test_table(self, requested, keys, expected):
        assert forms.choose_form(requested, keys, self._d()) == expected

    def test_highlight_keeps_the_bars(self):
        assert forms.choose_form("bar", ["c"], self._d(), has_highlight=True) == ("bar", None, None)

    @pytest.mark.parametrize("text", ["2022年にE2がE1を逆転", "E3が首位", "E2 overtakes E1", "Lines Cross in 2022"])
    def test_a_crossing_judgment_keeps_the_lines_on_one_plot(self, text):
        keys = ["t1", "t2", "t3", "t4", "t5"]
        assert forms.choose_form("line_xy", keys, self._d(), text=text) == ("line_xy", None, None)

    @pytest.mark.parametrize("text", ["E2がE1を追い越した時期を見る。", "E2とE1の順位の入れ替わりを見る。",
                                      "E2がE1を追い抜く。", "E2がE1に並ぶ。", "E2 catches up with E1"])
    def test_more_crossing_words(self, text):
        keys = ["t1", "t2", "t3", "t4", "t5"]
        assert forms.choose_form("line_xy", keys, self._d(), text=text) == ("line_xy", None, None)
        assert forms.choose_form("line_xy", keys, self._d(), text="5社の推移を並べて見る。")[0] == "ridge"

    def test_an_emphasised_series_that_changes_rank_keeps_the_lines(self):
        d = _data(a=_ts(YEARS, [50, 50, 48, 47], entity="A社"), b=_ts(YEARS, [30, 40, 52, 60], entity="B社"),
                  c=_ts(YEARS, [20, 21, 22, 23], entity="C社"), d=_ts(YEARS, [10, 11, 12, 13], entity="D社"),
                  e=_ts(YEARS, [5, 6, 7, 8], entity="E社"))
        keys = ["a", "b", "c", "d", "e"]
        assert forms.choose_form("line_xy", keys, d) == ("ridge", "many_series", None)
        for emphasis in ("a", "b"):                     # B社 passes A社 in 2022
            assert forms.choose_form("line_xy", keys, d, emphasis=emphasis) == ("line_xy", None, None)
        for emphasis in ("c", "e", "nope", None):
            assert forms.choose_form("line_xy", keys, d, emphasis=emphasis) == ("ridge", "many_series", None)

    def test_a_gap_keeps_the_line(self):
        d = _data(**_five_series(), holed=_ts(["2020", "2021", "2023"], [1, 2, 3], entity="H社"))
        keys = ["t1", "t2", "t3", "t4", "holed"]
        assert forms.gate_ridge(d, keys) is None
        assert forms.choose_form("line_xy", keys, d) == ("line_xy", None, None)


# ----------------------------------------------------------------------
# resolve + validate
# ----------------------------------------------------------------------

def _one(panel, data):
    """Resolved + validated the way the pipeline does it (switch on)."""
    valid, rejected = validate_panels([panel], data, style="enhanced", new_forms=True)
    assert not rejected, rejected
    return valid[0]


class TestResolveDonut:
    def test_contract(self):
        d = _data(c=_cmp(["B社", "A社", "その他", "C社"], [30.1, 45.2, 9.9, 14.6],
                         basis=["公表", "公表", "公表", "二次"]))
        p = _one(_panel("donut", "c", highlight=["A社"], y_max=100), d)
        assert p["form"] == "donut" == p["form_requested"] and "form_reason" not in p
        assert p["labels"] == ["A社", "B社", "C社", "その他"]            # largest first
        s = p["series"][0]
        assert s["values"] == [45.2, 30.1, 14.6, 9.9] and s["basis"] == ["公表", "公表", "二次", "公表"]
        assert len(s["sources"]) == 4 and all(x["evidence_id"] == "e1" for x in s["sources"])
        assert p["center"] == "合計 99.8%" and p["notes"] == [] and p["unit"] == "%"
        assert "highlight" not in p and "y_max" not in p

    @pytest.mark.parametrize("values, center", [([50, 30, 20], None), ([50, 30, 19], "合計 99%"),
                                                ([50.0, 30.5, 19.5], None), ([45.25, 30.1, 24.6], "合計 99.95%")])
    def test_center_states_the_true_total(self, values, center):
        p = _one(_panel("donut", "c"), _data(c=_cmp(["A", "B", "C"], values)))
        assert p["center"] == center

    def test_structure_is_validated(self):
        d = _data(c=_cmp(*SHARE))
        good = resolve([_panel("donut", "c")], d, new_forms=True)
        validate(good, "enhanced", new_forms=True)
        for change, why in (({"center": 5}, "center"), ({"notes": None}, "notes"),
                            ({"labels": good[0]["labels"][:2]}, "不一致")):
            with pytest.raises(SpecError, match="donut の形式が不正です.*" + why):
                validate([dict(good[0], **change)], "enhanced", new_forms=True)
        neg = dict(good[0], series=[dict(good[0]["series"][0], values=[45.2, 30.1, 14.6, -1])])
        with pytest.raises(SpecError, match="0 以上"):
            validate([neg], "enhanced", new_forms=True)


class TestResolveSlope:
    def _d(self):
        two = ["2020", "2024"]
        return _data(
            a=_ts(two, [100, 130], sources=[_src("e1"), _src("e2")]),                       # both 公表
            b=_ts(two, [80, 60], entity="B社", sources=[_src("e3"), _src("e3")]),
            c=_ts(two, [50, 51], entity="C社", basis=["二次", "二次"],
                  sources=[_src("e4"), _src("e4", forecast=True)]),
            x=_ts(two, [40, 70], entity="D社", basis=["公表", "二次"], sources=[_src("e5"), _src("e6")]))

    def test_contract_and_direction(self):
        p = _one(_panel("slope", "a", "b", "c", "x"), self._d())
        assert p["labels"] == ["2020", "2024"] and "x" not in p
        assert [s["direction"] for s in p["series"]] == ["up", "down", "flat", "mixed_source"]
        assert p["notes"] == [forms.SLOPE_NOTE, forms.SLOPE_XSRC_NOTE]
        for s in p["series"]:
            assert len(s["values"]) == len(s["basis"]) == len(s["sources"]) == 2
            assert all(isinstance(v, float) for v in s["values"])
        assert p["series"][2]["sources"][1]["forecast"] is True

    def test_small_moves_are_flat_and_one_source_is_comparable(self):
        two = ["2020", "2024"]
        d = _data(a=_ts(two, [100, 102]), b=_ts(two, [100, 110], entity="B社", basis=["二次", "二次"]),
                  pct=_ts(two, [0.4, 0.9], unit="%"), pt=_ts(two, [10.0, 11.2], unit="%", entity="P社"))
        p = _one(_panel("slope", "a", "b"), d)
        assert [s["direction"] for s in p["series"]] == ["flat", "up"]
        assert p["notes"] == [forms.SLOPE_NOTE]
        q = _one(_panel("slope", "pct", "pt", pid="p2"), d)
        assert [s["direction"] for s in q["series"]] == ["up", "up"]

    def test_series_under_different_label_arrays_meet_on_one_axis(self):
        d = _data(a=_ts(["2020", "2024"], [1, 2]), b=_ts(["2020", "2022", "2024"], [5, None, 3], entity="B社"))
        assert d["a"]["labels_ref"] != d["b"]["labels_ref"]
        p = _one(_panel("slope", "a", "b"), d)
        assert p["labels"] == ["2020", "2024"] and p["series"][1]["values"] == [5.0, 3.0]

    def test_structure_is_validated(self):
        good = resolve([_panel("slope", "a", "b")], self._d(), new_forms=True)
        validate(good, "enhanced", new_forms=True)
        broken = dict(good[0], series=[{k: v for k, v in good[0]["series"][0].items() if k != "direction"}])
        with pytest.raises(SpecError, match="direction"):
            validate([broken], "enhanced", new_forms=True)
        three = resolve([_panel("slope", "t")], _data(t=_ts(YEARS[:3], [1, 2, 3])), new_forms=True)
        with pytest.raises(SpecError, match="slope の形式が不正です.*3 時点"):
            validate(three, "enhanced", new_forms=True)
        flat = _data(t=_ts(["2020", "2024"], [5, 5]))
        _valid, rejected = validate_panels([_panel("slope", "t")], flat, style="enhanced", new_forms=True)
        assert "値がすべて同じ" in rejected[0][1]


class TestResolveLines:
    def test_line_period_contract(self):
        d = _data(a=_ts(["2023Q1", "2023Q2", "2023Q4", "2024Q1"], [12, 13.5, 15, 16],
                        basis=["公表", "公表", "公表", "推定"],
                        sources=[_src(), _src(), _src(), _src(forecast=True)]),
                  b=_ts(QUARTERS[:4], [9, 9.5, 10, 10.2], entity="B社"))
        p = _one(_panel("line_period", "a", "b"), d)
        assert p["labels"] == QUARTERS and p["x"] == [2023.0, 2023.25, 2023.5, 2023.75, 2024.0]
        a, b = p["series"]
        assert a["values"] == [12.0, 13.5, None, 15.0, 16.0] and a["basis"] == ["公表", "公表", None, "公表", "推定"]
        assert a["sources"][2] is None and a["sources"][4]["forecast"] is True
        assert b["values"] == [9.0, 9.5, 10.0, 10.2, None] and b["basis"][4] is None and b["sources"][4] is None
        assert p["notes"] == [] and p["unit"] == "億円" and "y_range" not in p

    def test_fiscal_note(self):
        d = _data(a=_ts(QUARTERS, [1, 2, 3, 4, 5], fiscal=[True] * 5))
        assert _one(_panel("line_period", "a"), d)["notes"] == [forms.FISCAL_NOTE]
        two = _data(a=_ts(["2023Q1", "2024Q1"], [1, 2], fiscal=[True, True]))
        assert _one(_panel("slope", "a"), two)["notes"] == [forms.SLOPE_NOTE, forms.FISCAL_NOTE]

    def test_ridge_contract(self):
        d = _data(a=_ts(["2020", "2021", "2023"], [100, 110, 120], basis=["公表", "公表", "推定"]),
                  b=_ts(YEARS, [60, 65, 70, 72], entity="B社"),
                  c=_ts(YEARS[1:], [40, 45, 50], entity="C社", basis=["二次"] * 3))
        p = _one(_panel("ridge", "b", "a", "c", role="context") | {
            "series": [{"name": "B社", "values_ref": "b", "role": "context"},
                       {"name": "A社", "values_ref": "a", "role": "emphasis"},
                       {"name": "C社", "values_ref": "c", "role": "context"}], "y_max": 500}, d)
        assert [s["values_ref"] for s in p["series"]] == ["a", "b", "c"]       # emphasis on top
        assert p["labels"] == YEARS and p["x"] == [2020.0, 2021.0, 2022.0, 2023.0]
        assert p["series"][0]["values"] == [100.0, 110.0, None, 120.0]
        assert p["series"][0]["basis"] == ["公表", "公表", None, "推定"]
        assert p["series"][2]["values"] == [None, 40.0, 45.0, 50.0] and p["series"][2]["sources"][0] is None
        assert p["y_range"] == [0.0, 126.4] and p["fill"] is True and "y_max" not in p

    @pytest.mark.parametrize("rows, y_range, fill", [
        ([[40, 60, 120], [50, 70, 90], [45, 65, 85]], [0.0, 126.4], True),
        ([[90, 95, 100], [92, 96, 99], [91, 94, 98]], [89.0, 100.8], False),       # far from zero: cut, no area
        ([[-10, 5, 30], [2, 4, 6], [1, 3, 5]], [-13.2, 33.2], True),
        ([[-30, -20, -10], [-5, -4, -3], [-9, -8, -7]], [-32.16, 2.16], True)])
    def test_ridge_range_and_fill(self, rows, y_range, fill):
        d = _data(**{f"s{i}": _ts(YEARS[:3], r, entity=f"E{i}") for i, r in enumerate(rows)})
        p = _one(_panel("ridge", "s0", "s1", "s2"), d)
        assert p["y_range"] == pytest.approx(y_range) and p["fill"] is fill

    def test_structure_is_validated(self):
        d = _data(**_five_series())
        good = resolve([_panel("ridge", "t1", "t2", "t3")], d, new_forms=True)
        validate(good, "enhanced", new_forms=True)
        for change, why in (({"y_range": [5, 5]}, "y_range"), ({"fill": 1}, "fill"), ({"x": [1.0]}, "時間軸"),
                            ({"series": good[0]["series"][:2]}, "3〜8")):
            with pytest.raises(SpecError, match="ridge の形式が不正です.*" + why):
                validate([dict(good[0], **change)], "enhanced", new_forms=True)
        # resolve alone never gates, but a mixed axis cannot be built
        mixed = _data(a=_ts(YEARS, [1, 2, 3, 4]), q=_ts(QUARTERS, [1, 2, 3, 4, 5]))
        with pytest.raises(SpecError, match="mixed_gran"):
            resolve([_panel("line_period", "a", "q")], mixed, new_forms=True)

    def test_facts_grounding_and_semantics_read_the_labelled_shape(self):
        from deep_research_tool.chartkit.facts import apply_facts
        from deep_research_tool.chartkit.grounding import ground_panel
        from deep_research_tool.chartkit.render_png import forecast_flags
        d = _data(**_five_series(), c=_cmp(*SHARE), two=_ts(["2020", "2024"], [1, 2]),
                  q=_ts(QUARTERS, [1, 2, None, 4, 5]))
        for panel in (_panel("donut", "c"), _panel("slope", "two", pid="p2"),
                      _panel("line_period", "q", pid="p3"), _panel("ridge", "t1", "t2", "t3", pid="p4")):
            p = _one(panel, d)
            assert isinstance(apply_facts(p, "enhanced"), dict)
            assert isinstance(ground_panel(p, lambda *_a: None), dict)
            sem = spec.panel_semantics(p)
            assert sem["form"] == p["form"] and sem["labels"] == p["labels"]
            for s in p["series"]:
                assert len(forecast_flags(s, p["labels"])) == len(p["labels"])


class TestValidatePanels:
    def _d(self):
        return _data(**_five_series(), c=_cmp(*SHARE), two=_ts(["2020", "2024"], [1, 2], entity="Z社"),
                     q=_ts(QUARTERS, [1, 2, 3, 4, 5], entity="Q社"),
                     q2=_ts(["2023Q1", "2023Q2"], [1, 2], entity="R社"),
                     pair=_cmp(["A", "B"], [3, 2], unit="億円", metric="売上高"))

    def _run(self, *panels, **kw):
        kw.setdefault("style", "enhanced")
        kw.setdefault("new_forms", True)
        return validate_panels(list(panels), self._d(), **kw)

    def test_replacement_is_recorded(self):
        valid, rejected = self._run(
            _panel("line_xy", "two", pid="a", form_reason="LLM", form_rendered="pie"),
            _panel("bar", "c", pid="b"),
            _panel("line_xy", "t1", "t2", "t3", "t4", "t5", pid="c"),
            _panel("line_xy", "q", pid="d"),
            _panel("donut", "t1", pid="e"),
            _panel("line_xy", "t1", pid="f", form_reason="LLM"))
        assert not rejected
        got = {p["id"]: (p["form"], p["form_requested"], p.get("form_reason")) for p in valid}
        assert got == {"a": ("slope", "line_xy", "two_periods"), "b": ("donut", "bar", "composition_100"),
                       "c": ("ridge", "line_xy", "many_series"), "d": ("line_period", "line_xy", "subyear_labels"),
                       "e": ("hbar", "donut", "donut_unfit:not_comparison"), "f": ("line_xy", "line_xy", None)}
        assert all("form_rendered" not in p for p in valid)

    def test_gate_failure_and_prefixed_reasons(self):
        valid, rejected = self._run(
            _panel("slope", "q2", pid="a"),             # no form shows a season pair
            _panel("ridge", "two", pid="b"),            # falls back to a line that is too short
            _panel("donut", "pair", pid="c"),           # falls back to two bars
            _panel("ridge", "t1", "nope", "t2", pid="d"),
            _panel("pie", "c", pid="e"),
            _panel("bar", "pair", pid="f"))
        assert not valid
        reasons = {p["id"]: r for p, r in rejected}
        assert reasons["a"] == "a: slope の条件を満たしません（season_mismatch）"
        assert reasons["b"].startswith("ridge→line_xy（ridge_unfit:series_count）: b: 折れ線（時系列）には 3 時点以上")
        assert reasons["c"].startswith("donut→hbar（donut_unfit:unit_not_percent）: c: 単一系列の棒グラフには 3 項目以上")
        assert reasons["d"] == "d/nope: values_ref 'nope' がデータにありません"
        assert reasons["e"] == "e: form が不正です（'pie'）"
        assert "3 項目以上" in reasons["f"] and "→" not in reasons["f"]
        assert rejected[0][0]["form"] == "slope"                    # the LLM's panel, untouched

    def test_duplicates_are_judged_on_the_final_form(self):
        valid, rejected = self._run(_panel("bar", "c", pid="a"), _panel("donut", "c", pid="b"),
                                    _panel("hbar", "c", pid="c", highlight=["A社"]))
        assert [(p["id"], p["form"]) for p in valid] == [("a", "donut"), ("c", "hbar")]
        assert rejected[0][1] == "b: 同じ系列・同じ形式のパネルが重複しています"

    def test_a_crossing_judgment_and_a_highlight_block_replacement(self):
        valid, _ = self._run(_panel("line_xy", "t1", "t2", "t3", "t4", "t5", judgment="E2がE1を上回る。"),
                             _panel("bar", "c", pid="p2", highlight=["A社"]))
        assert [p["form"] for p in valid] == ["line_xy", "bar"]
        assert all("form_reason" not in p for p in valid)

    def test_a_crossing_title_or_an_overtaking_emphasis_blocks_the_ridge(self):
        keys = ("t1", "t2", "t3", "t4", "t5")
        valid, _ = self._run(_panel("line_xy", *keys))
        assert valid[0]["form"] == "ridge"
        # the crossing is named in the title only
        valid, _ = self._run(_panel("line_xy", *keys, title="E2がE1を逆転（億円）", judgment="2021年以降の伸びに注目。"))
        assert valid[0]["form"] == "line_xy" and "form_reason" not in valid[0]
        # nobody names it, but the emphasised series passes another in the data
        d = _data(a=_ts(YEARS, [50, 50, 48, 47], entity="A社"), b=_ts(YEARS, [30, 40, 52, 60], entity="B社"),
                  c=_ts(YEARS, [20, 21, 22, 23], entity="C社"), d=_ts(YEARS, [10, 11, 12, 13], entity="D社"),
                  e=_ts(YEARS, [5, 6, 7, 8], entity="E社"))
        valid, _ = validate_panels([_panel("line_xy", "b", "a", "c", "d", "e")], d, style="enhanced", new_forms=True)
        assert valid[0]["form"] == "line_xy"
        valid, _ = validate_panels([_panel("line_xy", "c", "a", "b", "d", "e")], d, style="enhanced", new_forms=True)
        assert valid[0]["form"] == "ridge" and valid[0]["form_reason"] == "many_series"

    def test_bars_of_separate_rates_stay_bars(self):
        cases = [(["ノルウェー", "中国", "米国"], [62, 27, 10], "EV新車販売シェア"),
                 (["上位3社", "A社", "その他"], [60, 30, 10], "国内シェア"),
                 (["20代", "30代", "40代"], [45, 35, 21], "カーシェア利用率")]
        for labels, values, metric in cases:
            d = _data(c=_cmp(labels, values, metric=metric))
            valid, rejected = validate_panels([_panel("hbar", "c", title="題（%）")], d, style="enhanced", new_forms=True)
            assert [p["form"] for p in valid] == ["hbar"] and not rejected, metric
            assert "form_reason" not in valid[0] and "center" not in valid[0]

    def test_a_cross_source_slope_states_no_direction(self):
        from deep_research_tool.chartkit import facts
        d = _data(x=_ts(["2020", "2024"], [80, 60], entity="B社", basis=["二次", "二次"],
                        sources=[_src("e1"), _src("e2")]),
                  same=_ts(["2020", "2024"], [80, 60], entity="C社", basis=["二次", "二次"]))
        (p,), _ = validate_panels([_panel("line_xy", "x")], d, style="enhanced", new_forms=True)
        assert p["form"] == "slope" and p["series"][0]["direction"] == "mixed_source"
        record = facts.apply_facts(p, "enhanced")
        assert record["fact_added"] == "2020→2024で80億円→60億円（出典が異なるため増減は判定しない）"
        assert p["judgment"].endswith(f"データ: {record['fact_added']}。")
        assert not any(w in p["judgment"] for w in ("減少", "増加", "横ばい", "-25%"))
        # one source: judged, as before
        (p,), _ = validate_panels([_panel("line_xy", "same")], d, style="enhanced", new_forms=True)
        assert p["series"][0]["direction"] == "down"
        assert facts.apply_facts(p, "enhanced")["fact_added"] == "2020→2024で80億円→60億円（減少、-25%）"

    @pytest.mark.parametrize("style, new_forms", [("enhanced", False), ("classic", True), ("classic", False),
                                                  (None, True), (None, False)])
    def test_off_is_today(self, style, new_forms):
        panels = [_panel("line_xy", "two", pid="a"), _panel("bar", "c", pid="b"), _panel("line_xy", "q", pid="c"),
                  _panel("line_xy", "t1", "t2", "t3", "t4", "t5", pid="d"), _panel("bar", "pair", pid="e"),
                  *[_panel(f, "c", pid=f"n{i}") for i, f in enumerate(STAGE1_FORMS)]]
        valid, rejected = self._run(*panels, style=style, new_forms=new_forms)
        base_valid, base_rejected = validate_panels(panels, self._d(), style=style)
        assert valid == base_valid and rejected == base_rejected
        assert [(p["id"], p["form"]) for p in valid] == [("b", "bar"), ("d", "line_xy")]
        reasons = {p["id"]: r for p, r in rejected}
        assert "3 時点以上" in reasons["a"] and "数値（年）" in reasons["c"] and "3 項目以上" in reasons["e"]
        assert all("form が不正" in reasons[f"n{i}"] for i in range(4))
        assert all("form_reason" not in p and "notes" not in p for p in valid)
        for form in STAGE1_FORMS:
            with pytest.raises(SpecError, match="form が不正"):
                validate(resolve([_panel(form, "c")], self._d()), style, new_forms=new_forms)

    def test_max_panels_and_stats_still_apply(self):
        stats = {}
        valid, rejected = self._run(_panel("bar", "c", pid="a"), _panel("line_xy", "q", pid="b"),
                                    _panel("line_xy", "two", pid="c"), max_panels=2, stats=stats)
        assert [p["form"] for p in valid] == ["donut", "line_period"] and stats["over_limit"] == 1


# ----------------------------------------------------------------------
# prompt and catalog
# ----------------------------------------------------------------------

def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class TestPrompt:
    def test_forms_per_style(self):
        assert STAGE1_FORMS == ("donut", "slope", "ridge", "line_period") == forms.STAGE1_FORMS
        assert spec.FORMS == FIVE == spec.FORMS_BY_STYLE["classic"]
        assert spec.FORMS_BY_STYLE["enhanced"] == FIVE + STAGE1_FORMS + forms.STAGE2_FORMS + forms.STAGE3_FORMS + forms.STAGE4_FORMS + forms.STAGE5_FORMS
        assert spec.forms_for("enhanced", new_forms=True) == FIVE + STAGE1_FORMS + forms.STAGE2_FORMS + forms.STAGE3_FORMS + forms.STAGE4_FORMS + forms.STAGE5_FORMS
        for style, on in (("enhanced", False), ("classic", True), ("classic", False), (None, True), ("x", True)):
            assert spec.forms_for(style, on) == FIVE
        assert spec.forms_for("enhanced") == FIVE

    @pytest.mark.parametrize("lang", ["ja", "en"])
    def test_classic_and_switched_off_texts_are_unchanged(self, lang):
        old = spec.STYLE_GUIDES["classic"][lang]
        assert _sha(old) == CLASSIC_PROMPT_SHA[lang]
        assert spec.STYLE_GUIDES["enhanced"][lang] == old
        want = old.replace("{max_panels}", "3")
        for kw in ({"style": "classic"}, {"style": "classic", "new_forms": True}, {"style": "enhanced"},
                   {"style": "enhanced", "new_forms": False}, {}, {"new_forms": True}):
            assert spec.build_messages("1. 章", "目的", [], max_panels=3, language=lang, **kw)["system"] == want

    @pytest.mark.parametrize("lang", ["ja", "en"])
    def test_enhanced_prompt_offers_the_nine_forms(self, lang):
        cat = [{"values_ref": "ts1", "forms": ["slope"]}]
        on = spec.build_messages("1. 章", "目的", cat, max_panels=4, language=lang, style="enhanced", new_forms=True)
        off = spec.build_messages("1. 章", "目的", cat, max_panels=4, language=lang, style="enhanced")
        guide = spec.STYLE_GUIDES["enhanced_forms"][lang]
        assert on["system"] == guide.replace("{max_panels}", "4") and on["system"] != off["system"]
        assert on["user"] == off["user"]                    # the same marker, the same catalog JSON
        assert "bar|hbar|stacked_bar|stacked_hbar|line_xy|donut|slope|ridge|line_period" in guide
        for word in ("ridge_group", "forms", "{max_panels}") + FIVE + STAGE1_FORMS:
            assert word in guide, word
        assert "同じ labels_ref を持つものだけ" not in guide and "3 時点未満の折れ線" not in guide
        assert "Only combine series that share one labels_ref" not in guide
        assert "a line with fewer than 3 points" not in guide


def _dp(subject, metric, year, value, unit="億円", url=GOV, **kw):
    kw.setdefault("raw_text", f"{value}{unit}")
    kw.setdefault("section_id", "1")
    return NumericalDataPoint(value=value, unit=unit, metric_name=metric, subject=subject, year=year,
                              source_url=url, source_title=url.split("/")[2], **kw)


def _build(points, **kw):
    kw.setdefault("primary_domains", SourcePolicy.for_style("enhanced"))
    kw.setdefault("drop_mixed_periods", True)
    return build_section_catalog(points, "1", **kw)


FIRM, FIRM2 = "https://firm.example.com/report", "https://other.example.net/note"


def _share_points(year=2024):
    """One research firm reports the whole market; a ministry page has a
    better number for A社 only (so the comparison mixes two sources)."""
    pts = [_dp(e, "国内シェア", year, v, "%", FIRM, evidence_id="ev_firm")
           for e, v in (("A社", 45.2), ("B社", 30.1), ("C社", 14.6), ("その他", 10.1))]
    return pts + [_dp("A社", "国内シェア", year, 47.0, "%", GOV, evidence_id="ev_gov")]


class TestCatalogPrompt:
    def _points(self):
        pts = [_dp(f"E{e}", "売上高", y, 10 * e + y - 2020) for e in (1, 2, 3) for y in (2021, 2022, 2023)]
        pts += [_dp("Z社", "生産量", y, v, "トン") for y, v in ((2020, 5), (2024, 9))]
        return pts + _share_points()

    def test_without_forms_the_items_are_as_today(self):
        off, on = _build(self._points()), _build(self._points(), new_forms=True)
        assert off.catalog_for_prompt() == off.catalog_for_prompt(forms=False)
        plain = {it["values_ref"]: it for it in on.catalog_for_prompt()}
        hinted = {it["values_ref"]: it for it in on.catalog_for_prompt(forms=True)}
        assert all("forms" not in it and "ridge_group" not in it for it in plain.values())
        assert {k: {x: v for x, v in it.items() if x not in ("forms", "ridge_group")}
                for k, it in hinted.items()} == plain
        # the switch adds series, it never changes the ones that were there
        base = {it["values_ref"]: it for it in off.catalog_for_prompt()}
        assert {k: plain[k] for k in base} == base
        (added,) = set(plain) - set(base)
        assert added.startswith("cmp") and added[:-1] in base and plain[added]["name"].endswith("（単一出典）")

    def test_hints(self):
        cat = _build(self._points(), new_forms=True)
        hinted = {it["name"]: it for it in cat.catalog_for_prompt(forms=True)}
        assert hinted["E1 売上高"]["forms"][:3] == ["line_xy", "bar", "ridge"]
        assert {hinted[f"E{e} 売上高"]["ridge_group"] for e in (1, 2, 3)} == {"r1"}
        assert hinted["Z社 生産量"]["forms"] == ["slope", "bar", "stacked_bar", "stacked_hbar"]
        assert "donut" in hinted["国内シェア 2024（単一出典）"]["forms"]
        assert "donut" not in hinted["国内シェア 2024"]["forms"]          # two sources
        assert all("values" not in it for it in hinted.values())

    def test_hints_cover_only_the_listed_series(self):
        # 40 series with more points come first: two members of the ridge
        # group are cut from the list, so the group is not offered
        pts = [_dp("E1", "売上高", y, y - 2000) for y in range(2018, 2024)]
        pts += [_dp(f"E{e}", "売上高", y, 10 * e + y - 2000) for e in (2, 3) for y in (2021, 2022, 2023)]
        pts += [_dp(f"F{k}", f"指標{k}", y, k + y - 2000, "件") for k in range(40) for y in range(2019, 2024)]
        cat = _build(pts, new_forms=True)
        data = cat.to_data(extended=True)
        ts = {s.entity: k for k, s in cat.series.items() if s.kind == "time"}
        assert "ridge_group" in forms.drawable_forms(data)[ts["E1"]]
        items = cat.catalog_for_prompt(forms=True)
        listed = {it["values_ref"]: it for it in items}
        assert len(items) == 40 and ts["E1"] in listed and ts["E2"] not in listed and ts["E3"] not in listed
        assert all("ridge_group" not in it and "ridge" not in it["forms"] for it in items)
        assert listed[ts["E1"]]["forms"][:2] == ["line_xy", "bar"]


# ----------------------------------------------------------------------
# data layer
# ----------------------------------------------------------------------

class TestDataLayer:
    def test_defaults_are_today(self):
        pts = _share_points() + [_dp("A社", "売上高", y, v) for y, v in ((2022, 1), (2023, 2), (2024, 3))]
        off = _build(pts)
        assert off.to_data() == off.to_data(extended=False)
        assert all(not ({"metric_key", "base_unit", "fiscal"} & set(s)) for s in off.to_data().values()
                   if isinstance(s, dict))
        assert "single_source_composition" not in off.stats
        assert all(s.metric_key == "" and s.fiscal == [] for s in off.series.values())
        assert not any(k.endswith("s") for k in off.series)

    def test_single_source_composition_is_a_separate_series(self):
        pts = _share_points() + [_dp("A社", "売上高", y, v) for y, v in ((2022, 1), (2023, 2), (2024, 3))] \
            + [_dp(e, "生産能力", 2024, v, "トン") for e, v in (("A社", 9), ("B社", 5))]
        off, on = _build(pts), _build(pts, new_forms=True)
        added = set(on.series) - set(off.series)
        assert len(added) == 1 and list(off.series) == list(on.series)[:len(off.series)]
        key = added.pop()
        parent_key = key[:-1]
        assert key.endswith("s") and off.series[parent_key].kind == "comparison"
        # the comparison it comes from, and every other series, are byte-equal
        off_data, on_data = off.to_data(), on.to_data()
        for k in off.series:
            assert json.dumps(off_data[k], ensure_ascii=False, sort_keys=True) == \
                json.dumps(on_data[k], ensure_ascii=False, sort_keys=True), k
        assert {k: v for k, v in on.labels.items() if k in off.labels} == off.labels
        assert on.stats == {**off.stats, "series": len(on.series), "single_source_composition": 1}

        parent, single = on.series[parent_key], on.series[key]
        assert parent.values == [47.0, 30.1, 14.6, 10.1]                       # mixes two sources
        assert single.name == parent.name + "（単一出典）" and single.year == 2024 == parent.year
        assert on.labels[single.labels_ref] == ["A社", "B社", "C社", "その他"]     # the source's own その他
        assert single.values == [45.2, 30.1, 14.6, 10.1] and single.unit == "%"
        assert {s["evidence_id"] for s in single.sources} == {"ev_firm"}
        data = on.to_data(extended=True)
        assert data[key]["metric_key"] == "シェア｜国内" and data[key]["base_unit"] == "%"
        assert data[key]["fiscal"] == [False] * 4
        assert forms.gate_donut(data, [key]) is None
        assert forms.gate_donut(data, [parent_key]) == "sum_off"
        assert forms.candidate_counts(data)["donut"] == 1

    def test_computed_shares_are_not_a_composition_a_source_reports(self):
        # part / total x 100 worked out by the program (is_derived), filed
        # under the parts' page: no source states these shares
        derived = [_dp(e, "国内シェア", 2024, v, "%", FIRM, is_derived=True, raw_text="A / total")
                   for e, v in (("A社", 50.0), ("B社", 30.0), ("C社", 20.0))]
        cat = _build(derived, new_forms=True)
        data = cat.to_data(extended=True)
        (key,) = [k for k, s in cat.series.items() if s.kind == "comparison"]
        assert cat.series[key].basis == ["導出"] * 3 and cat.stats["single_source_composition"] == 0
        assert forms.gate_donut(data, [key]) == "derived_values"
        assert forms.candidate_counts(data)["donut"] == 0
        panel = {"id": "p", "form": "hbar", "title": "国内シェア（%）", "labels_ref": cat.series[key].labels_ref,
                 "series": [{"name": "国内シェア 2024", "values_ref": key, "role": "emphasis"}],
                 "caption": "出所", "judgment": "見る。"}
        valid, _ = validate_panels([panel], data, style="enhanced", new_forms=True)
        assert valid[0]["form"] == "hbar" and "form_reason" not in valid[0]
        valid, _ = validate_panels([dict(panel, form="donut")], data, style="enhanced", new_forms=True)
        assert valid[0]["form"] == "hbar" and valid[0]["form_reason"] == "donut_unfit:derived_values"
        # computed rows next to another page's reported ones never make a
        # single-source whole (here the firm's page would otherwise be one)
        mixed = derived + [_dp(e, "国内シェア", 2024, v, "%", GOV, evidence_id="ev_gov")
                           for e, v in (("A社", 48.0), ("B社", 29.0))]
        cat = _build(mixed, new_forms=True)
        assert cat.stats["single_source_composition"] == 0 and not any(k.endswith("s") for k in cat.series)

    def test_nothing_is_added_when_the_comparison_is_the_set(self):
        pts = [_dp(e, "国内シェア", 2024, v, "%", FIRM, evidence_id="ev_firm")
               for e, v in (("A社", 50), ("B社", 30), ("C社", 20))]
        on = _build(pts, new_forms=True)
        assert list(on.series) == ["cmp1"] and on.stats["single_source_composition"] == 0
        assert forms.gate_donut(on.to_data(extended=True), ["cmp1"]) is None

    def test_the_better_source_wins(self):
        firm = [_dp(e, "国内シェア", 2024, v, "%", FIRM, evidence_id="ev_firm")
                for e, v in (("A社", 44), ("B社", 30), ("C社", 16), ("その他", 10))]
        gov = [_dp(e, "国内シェア", 2024, v, "%", GOV, evidence_id="ev_gov")
               for e, v in (("A社", 50), ("B社", 30), ("C社", 20))]
        fc = [_dp(e, "国内シェア", 2024, v, "%", GOV + "2", evidence_id="ev_fc", is_forecast=True)
              for e, v in (("A社", 40), ("B社", 35), ("C社", 25))]
        for order in (firm + gov + fc, fc + gov + firm):
            on = _build(order, new_forms=True)
            single = next(s for k, s in on.series.items() if k.endswith("s"))
            assert single.values == [50.0, 30.0, 20.0] and single.basis == ["公表"] * 3
            assert {s["evidence_id"] for s in single.sources} == {"ev_gov"}

    def test_no_candidate_no_series(self):
        cases = {
            "not 100": [("A社", 40), ("B社", 30), ("C社", 20)],
            "two items": [("A社", 60), ("B社", 40)],
        }
        for name, rows in cases.items():
            pts = [_dp(e, "国内シェア", 2024, v, "%", FIRM, evidence_id="ev_firm") for e, v in rows]
            pts.append(_dp("A社", "国内シェア", 2024, 61, "%", GOV, evidence_id="ev_gov"))
            assert _build(pts, new_forms=True).stats["single_source_composition"] == 0, name
        # a rate is no composition, an undated set has no whole, mixed forecast flags are two sets
        rate = [_dp(e, "普及率", 2024, v, "%", FIRM, evidence_id="ev_firm") for e, v in (("A", 50), ("B", 30), ("C", 20))]
        rate.append(_dp("A", "普及率", 2024, 55, "%", GOV, evidence_id="ev_gov"))
        undated = [_dp(e, "国内シェア", None, v, "%", FIRM, evidence_id="ev_firm")
                   for e, v in (("A", 50), ("B", 30), ("C", 20))]
        undated.append(_dp("A", "国内シェア", None, 55, "%", GOV, evidence_id="ev_gov"))
        mixed = [_dp(e, "国内シェア", 2024, v, "%", FIRM, evidence_id="ev_firm", is_forecast=(e == "C"))
                 for e, v in (("A", 50), ("B", 30), ("C", 20))]
        mixed.append(_dp("A", "国内シェア", 2024, 55, "%", GOV, evidence_id="ev_gov"))
        for pts in (rate, undated, mixed):
            assert _build(pts, new_forms=True).stats["single_source_composition"] == 0

    def test_the_cap_is_kept(self):
        on = _build(_share_points(), new_forms=True, max_series=1)
        assert list(on.series) == ["cmp1"] and on.stats["capped"] == 1
        assert on.stats["single_source_composition"] == 0

    def test_fiscal_flags_and_quarter_series(self):
        cal = [_dp("A社", "出荷台数", 2023, v, "万台", quarter=f"Q{q}") for q, v in ((1, 12), (2, 13), (3, 15))]
        fis = [_dp("B社", "出荷台数", 2023, v, "万台", date_context=f"FY2023 Q{q}") for q, v in ((1, 9), (2, 10), (3, 11))]
        ann = [_dp("C社", "出荷台数", y, v, "万台", date_context=f"{y}年度") for y, v in ((2021, 1), (2022, 2), (2023, 3))]
        on = _build(cal + fis + ann, new_forms=True)
        by = {s.entity: s for s in on.series.values() if s.kind == "time"}
        assert on.labels[by["A社"].labels_ref] == ["2023Q1", "2023Q2", "2023Q3"]
        assert by["A社"].fiscal == [False] * 3 and by["B社"].fiscal == [True] * 3
        assert by["C社"].fiscal == [False] * 3                  # annual series are not flagged
        assert all(len(s.fiscal) == len(s.values) and s.metric_key for s in on.series.values())
        data = on.to_data(extended=True)
        a, b = by["A社"].key, by["B社"].key
        assert forms.gate_line_period(data, [a]) is None and forms.gate_line_period(data, [b]) is None
        assert forms.gate_line_period(data, [a, b]) == "fiscal_mixed"
        p = _one(_panel("line_xy", b, labels_ref=by["B社"].labels_ref), data)
        assert p["form"] == "line_period" and p["notes"] == [forms.FISCAL_NOTE]

    def test_fiscal_mark_is_narrow(self):
        from deep_research_tool.chartkit.data_layer import _fiscal_marked
        mark = lambda **kw: _fiscal_marked(SimpleNamespace(**kw))             # noqa: E731
        assert mark(date_context="FY2024 Q2") and mark(date_context="2024年度 第2四半期")
        assert mark(period="Fiscal 2024 Q1") and mark(year="ＦＹ2024 Q1")
        assert not mark(date_context="2024年4-6月期") and not mark(quarter="Q2", date_context="2024")
        assert not mark(date_context="2024年第2四半期") and not mark()


# ----------------------------------------------------------------------
# the off switch: config + CLI only
# ----------------------------------------------------------------------

def _cfg(tmp_path, **kw):
    from deep_research_tool.config import create_config
    return create_config(provider="openai", openai_api_key="t", output_dir=str(tmp_path), **kw)


class TestSwitch:
    def test_config(self, tmp_path):
        from deep_research_tool.config import ReportConfig
        assert ReportConfig().chart_new_forms is True
        assert _cfg(tmp_path).report.chart_new_forms is True
        assert _cfg(tmp_path, chart_new_forms=False).report.chart_new_forms is False
        assert _cfg(tmp_path, chart_new_forms=False, chart_style="classic").report.chart_style == "classic"

    def test_cli(self, monkeypatch, tmp_path):
        from click.testing import CliRunner
        from deep_research_tool import cli as cli_mod
        real = cli_mod.create_config

        def run(*args):
            seen = {}

            def spy(**kw):
                seen.update(kw)
                return real(**kw)
            monkeypatch.setattr(cli_mod, "create_config", spy)
            res = CliRunner().invoke(cli_mod.cli, ["research", "テーマ", "--openai-key", "sk-t", "--auto-figures",
                                                   "--output-dir", str(tmp_path), *args], input="n\n")
            assert res.exit_code == 0, res.output
            return seen, res.output
        seen, out = run()
        assert seen["chart_new_forms"] is True and "new forms on" in out
        # classic has no new forms: the summary does not say they are on
        seen, out = run("--chart-style", "classic")
        assert seen["chart_new_forms"] is True and "classic, max" in out and "new forms" not in out
        seen, out = run("--chart-style", "classic", "--no-chart-new-forms")
        assert "new forms" not in out
        seen, out = run("--no-chart-new-forms")
        assert seen["chart_new_forms"] is False and "new forms off" in out
        assert run("--chart-new-forms")[0]["chart_new_forms"] is True
        help_text = CliRunner().invoke(cli_mod.cli, ["research", "--help"]).output
        assert "--chart-new-forms / --no-chart-new-forms" in help_text

    def test_not_a_web_ui_setting(self):
        from pathlib import Path

        from deep_research_tool.webui import server
        assert "chart_new_forms" not in server._CONFIG_PARAM_MAP
        assert "chart_new_forms" not in server._CONFIG_PARAM_MAP.values()
        page = (Path(server.__file__).parent / "static" / "index.html")
        if page.exists():
            assert "chart_new_forms" not in page.read_text(encoding="utf-8")


# ----------------------------------------------------------------------
# pipeline: chart_yield.json
# ----------------------------------------------------------------------

class _Resp:
    def __init__(self, content):
        self.content = content


class _FormsLLM:
    """Fake chart designer: asks for old forms over data in the new
    forms' shape, and for one form the data cannot take."""

    def __init__(self):
        self.calls = []

    def generate(self, prompt, system_prompt=None, **kw):
        cat = json.loads(prompt.split("値は含めない）:\n", 1)[1])
        self.calls.append((system_prompt, cat))
        by = {it["name"]: it for it in cat}

        def panel(pid, form, *names):
            its = [by[n] for n in names]
            return {"id": pid, "form": form, "title": f"{its[0]['name']}（{its[0]['unit']}）",
                    "labels_ref": its[0]["labels_ref"],
                    "series": [{"name": it["name"], "values_ref": it["values_ref"],
                                "role": "emphasis" if i == 0 else "context"} for i, it in enumerate(its)],
                    "caption": "出所 1 件", "judgment": "推移を見る。", "form_reason": "LLM"}
        share = next(n for n in by if n.startswith("国内シェア 2024"))
        panels = [panel("slope", "line_xy", "A社 売上高", "B社 売上高"),
                  panel("share", "bar", "国内シェア 2024（単一出典）" if "国内シェア 2024（単一出典）" in by else share),
                  panel("bad", "ridge", share)]
        return _Resp(json.dumps(panels, ensure_ascii=False))


def _store():
    from deep_research_tool.evidence.numerical_extractor import NumericalDataStore
    store = NumericalDataStore(research_topic="市場")
    for dp in _share_points():
        store.add(dp)
    store.add(_dp("A社", "売上高", 2020, 100))
    store.add(_dp("A社", "売上高", 2024, 130))
    store.add(_dp("B社", "売上高", 2020, 80, url=FIRM))            # two research firms: not compared
    store.add(_dp("B社", "売上高", 2024, 60, url=FIRM2))
    return store


def _run_pipeline(tmp_path, **report):
    from deep_research_tool.config import create_config
    from deep_research_tool.evidence.locker import EvidenceLocker
    from deep_research_tool.main import DeepResearchTool
    cfg = create_config(provider="openai", openai_api_key="t", output_dir=str(tmp_path),
                        auto_figures=True, chart_max_per_section=3, **report)
    llm = _FormsLLM()
    tool = DeepResearchTool.__new__(DeepResearchTool)
    tool.config, tool.llm_client, tool.stage_llm_clients = cfg, llm, {}
    session = SimpleNamespace(query="市場", research_plan=None,
                              section_contents={"1": {"title": "市場", "content": "本文", "sources": []}})
    figs = tool._spec_charts(session, EvidenceLocker(research_id="r", output_dir=tmp_path / "ev"),
                             _store(), tmp_path / "figures")
    y = json.loads((tmp_path / "figures" / "chart_yield.json").read_text(encoding="utf-8"))
    data = json.loads((tmp_path / "figures" / "chart_data_1.json").read_text(encoding="utf-8"))
    return figs, y, data, llm


class TestPipeline:
    def test_new_forms_are_recorded(self, tmp_path):
        pytest.importorskip("matplotlib")
        _figs, y, data, llm = _run_pipeline(tmp_path)
        assert y["style"] == "enhanced" and y["new_forms"] is True
        ch = y["chapters"]["1"]
        assert ch["candidates"] == chart_census.census_stage1(data) == \
            {"donut": 1, "slope": 2, "line_period": 0, "ridge": 0, "scatter": 0, "heatmap": 0, "flow": 0,
             "bubble": 0, "rank": 0, "area": 0, "spread": 1}
        assert ch["catalog"]["single_source_composition"] == 1
        panels = {p["id"]: p for p in ch["panels"]}
        slope, share = panels["s1_slope"], panels["s1_share"]
        assert (slope["form"], slope["form_requested"], slope["form_reason"]) == ("slope", "line_xy", "two_periods")
        assert slope["slope_cross_source"] == 1
        assert (share["form"], share["form_requested"], share["form_reason"]) == ("donut", "bar", "composition_100")
        assert "slope_cross_source" not in share
        assert ch["rejected"] == [{"id": "s1_bad", "reason": "s1_bad: ridge の条件を満たしません（series_count）",
                                   "form_requested": "ridge"}]
        # the prompt offered the new forms, with hints on every series
        system, cat = llm.calls[0]
        assert "line_period" in system and all("forms" in it for it in cat)
        assert all("metric_key" in s for s in data.values() if isinstance(s, dict) and "values" in s)

    @pytest.mark.parametrize("report", [{"chart_new_forms": False},
                                        {"chart_style": "classic"},
                                        {"chart_style": "classic", "chart_new_forms": False}])
    def test_switched_off_is_today(self, tmp_path, report):
        pytest.importorskip("matplotlib")
        _figs, y, data, llm = _run_pipeline(tmp_path, **report)
        assert y["new_forms"] is False
        ch = y["chapters"]["1"]
        assert "candidates" not in ch and "single_source_composition" not in ch["catalog"]
        system, cat = llm.calls[0]
        assert system == spec.STYLE_GUIDE_JA.replace("{max_panels}", "3")
        assert all("forms" not in it for it in cat) and not any(k.endswith("s") and k.startswith("cmp") for k in data)
        assert not any("metric_key" in s for s in data.values() if isinstance(s, dict))
        panels = {p["id"]: p for p in ch["panels"]}
        assert set(panels) == {"s1_share"}
        assert (panels["s1_share"]["form"], panels["s1_share"]["form_reason"]) == ("bar", None)
        reasons = {r["id"]: (r["reason"], r["form_requested"]) for r in ch["rejected"]}
        assert "3 時点以上" in reasons["s1_slope"][0] and reasons["s1_slope"][1] == "line_xy"
        assert "form が不正" in reasons["s1_bad"][0] and reasons["s1_bad"][1] == "ridge"
