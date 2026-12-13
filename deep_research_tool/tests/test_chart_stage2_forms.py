"""
Charts, stage 2 (two more forms for the enhanced style: scatter and
heatmap) — the program side: eligibility gates, hints and candidate
counts, the final form of a panel (fallback / replacement), resolve and
validate of both forms (the panel contract the two renderers draw), the
prompt, the computed facts and chart_yield.json.

Both forms sit under the stage-1 switch: classic, and enhanced with the
switch off, are exactly as before. No paid API, no network.
"""

import hashlib
import json
from types import SimpleNamespace

import pytest

from deep_research_tool.chartkit import NEW_FORMS, STAGE1_FORMS, STAGE2_FORMS, build_section_catalog, forms, spec
from deep_research_tool.chartkit.data_layer import SourcePolicy
from deep_research_tool.chartkit.facts import apply_facts, panel_facts
from deep_research_tool.chartkit.grounding import ground_panel
from deep_research_tool.chartkit.spec import SpecError, panel_semantics, resolve, validate, validate_panels
from deep_research_tool.evidence.numerical_extractor import NumericalDataPoint
from deep_research_tool.scripts import chart_census

CLASSIC_PROMPT_SHA = {
    "ja": "ec44ee6f917431dde4a1df47d57de4a7711ff2baddc67a11f7d17192b29a6aab",
    "en": "6ab97a37192f464b3d270b097848c7598c1db0a836093aebfb5accd06d3e98fc",
}
FIVE = ("bar", "hbar", "stacked_bar", "stacked_hbar", "line_xy")
GOV = "https://www.stat.go.jp/x"
FIRM = "https://firm.example.com/report"


# ----------------------------------------------------------------------
# hand-made chapter data (the shape of SectionCatalog.to_data(extended=True))
# ----------------------------------------------------------------------

def _src(eid="e1", forecast=False):
    return {"evidence_id": eid, "url": f"https://{eid}.example/x", "title": eid, "raw_text": "x",
            "forecast": forecast}


def _ts(labels, values, entity="A社", unit="億円", metric="売上高", base="円", fiscal=None,
        sources=None, basis=None):
    return {"_labels": list(labels), "kind": "time", "entity": entity, "year": None,
            "name": f"{entity} {metric}", "unit": unit, "metric_key": metric, "base_unit": base,
            "values": list(values),
            "basis": basis or [None if v is None else "公表" for v in values],
            "sources": sources or [None if v is None else _src() for v in values],
            "fiscal": fiscal if fiscal is not None else [False] * len(values)}


def _cmp(labels, values, year=2024, unit="億円", metric="売上高", base=None, sources=None, basis=None,
         period=None):
    d = {"_labels": list(labels), "kind": "comparison", "entity": "", "year": year,
         "name": f"{metric} {period or year}", "unit": unit, "metric_key": metric,
         "base_unit": base or unit, "values": list(values), "basis": basis or ["公表"] * len(values),
         "sources": sources or [_src() for _ in values], "fiscal": [False] * len(values)}
    if period:
        d["period"] = period
    return d


def _data(**series):
    data = {"_meta": {"section": "1"}}
    for key, s in series.items():
        s = dict(s)
        data[f"L_{key}"] = s.pop("_labels")
        s["labels_ref"] = f"L_{key}"
        data[key] = s
    return data


def _panel(form, *keys, pid="p1", **extra):
    p = {"id": pid, "form": form, "title": "売上高と営業利益率（2024年）", "labels_ref": f"L_{keys[0]}",
         "series": [{"name": k, "values_ref": k, "role": "emphasis" if i == 0 else "context"}
                    for i, k in enumerate(keys)],
         "caption": "出所（公表）", "judgment": "各社の位置を見る。"}
    p.update(extra)
    return p


def _one(panel, data):
    """Resolved + validated the way the pipeline does it (switch on)."""
    valid, rejected = validate_panels([panel], data, style="enhanced", new_forms=True)
    assert not rejected, rejected
    return valid[0]


def _reason(panel, data):
    valid, rejected = validate_panels([panel], data, style="enhanced", new_forms=True)
    assert not valid
    return rejected[0][1]


FIRMS = ["A社", "B社", "C社", "D社"]
SALES = _cmp(FIRMS + ["E社"], [1200, 800, 450, 300, 90])
MARGIN = _cmp(["C社", "A社", "B社", "D社", "F社"], [15.0, 12.5, 8.0, 5.5, 3.0], unit="%", metric="営業利益率")
YEARS = ["2021", "2022", "2023", "2024"]


def _pair(**kw):
    return _data(x=SALES, y=MARGIN, **kw)


def _grid(rows=4, labels=YEARS, **kw):
    """``rows`` time series of one metric, every cell filled."""
    return {f"t{i}": _ts(labels, [10 * i + j for j in range(len(labels))], entity=f"E{i}", **kw)
            for i in range(1, rows + 1)}


def _keys(rows):
    return [f"t{i}" for i in range(1, rows + 1)]


# ----------------------------------------------------------------------
# scatter gate
# ----------------------------------------------------------------------

class TestScatterGate:
    def test_two_measures_of_one_year(self):
        d = _pair()
        assert forms.gate_scatter(d, ["x", "y"]) is None
        assert forms.gate_scatter(d, ["y", "x"]) is None            # either may be the x measure

    def test_series_count(self):
        d = _pair(z=_cmp(FIRMS, [1, 2, 3, 4], unit="人", metric="従業員数"))
        assert forms.gate_scatter(d, ["x"]) == "series_count"
        assert forms.gate_scatter(d, ["x", "y", "z"]) == "series_count"

    def test_not_comparison(self):
        d = _pair(t=_ts(YEARS, [1, 2, 3, 4]))
        assert forms.gate_scatter(d, ["x", "t"]) == "not_comparison"
        assert forms.gate_scatter(d, ["t", "x"]) == "not_comparison"

    def test_undated_and_year_mismatch(self):
        d = _pair(u=dict(MARGIN, year=None), old=dict(MARGIN, year=2023))
        assert forms.gate_scatter(d, ["x", "u"]) == "undated"
        assert forms.gate_scatter(d, ["x", "old"]) == "year_mismatch"

    def test_one_year_is_not_always_one_period(self):
        # the first and the second quarter of 2024 are both 'year 2024'
        d = _data(q1=_cmp(FIRMS, [4, 3, 2, 1], period="2024Q1"),
                  q2=_cmp(FIRMS, [4, 6, 8, 5], unit="%", metric="営業利益率", period="2024Q2"),
                  q1b=_cmp(FIRMS, [4, 6, 8, 5], unit="%", metric="営業利益率", period="2024Q1"))
        assert forms.gate_scatter(d, ["q1", "q2"]) == "year_mismatch"
        assert forms.gate_scatter(d, ["q1", "q1b"]) is None

    def test_same_metric(self):
        d = _pair(x2=_cmp(FIRMS, [5, 4, 3, 2]),                       # 売上高 again, other values
                  x3=_cmp(FIRMS, [5, 4, 3, 2], unit="兆円", base="億円"),
                  usd=_cmp(FIRMS, [5, 4, 3, 2], unit="億ドル", base="ドル"),
                  bare={k: v for k, v in MARGIN.items() if k != "metric_key"})
        assert forms.gate_scatter(d, ["x", "x"]) == "same_metric"
        assert forms.gate_scatter(d, ["x", "x2"]) == "same_metric"
        assert forms.gate_scatter(d, ["x", "x3"]) == "same_metric"     # one measure in two display scales
        # one metric in another currency is still one measure (the points
        # would lie on the exchange-rate line)
        assert forms.gate_scatter(d, ["x", "usd"]) == "same_metric"
        # data without metric keys (not the extended catalog): not known to differ
        assert forms.gate_scatter(d, ["x", "bare"]) == "same_metric"

    def test_mixed_forecast(self):
        fc = [_src(forecast=True) for _ in range(5)]
        d = _pair(yf=dict(MARGIN, sources=fc), xf=dict(SALES, sources=fc))
        assert forms.gate_scatter(d, ["x", "yf"]) == "mixed_forecast"
        assert forms.gate_scatter(d, ["xf", "yf"]) is None             # two forecasts of one year
        # one forecast point among actual ones is still an actual against a forecast
        one = [_src(forecast=(i == 1)) for i in range(5)]
        assert forms.gate_scatter(_pair(y1=dict(MARGIN, sources=one)), ["x", "y1"]) == "mixed_forecast"

    def test_duplicate_entity(self):
        d = _pair(dup=_cmp(["A社", "A社", "B社", "C社", "D社"], [1, 2, 3, 4, 5], unit="%", metric="営業利益率"))
        assert forms.gate_scatter(d, ["x", "dup"]) == "duplicate_entity"
        assert forms.gate_scatter(d, ["dup", "x"]) == "duplicate_entity"

    def test_point_count(self):
        names = [f"E{i}" for i in range(16)]
        d = _data(x=SALES, y3=_cmp(["A社", "B社", "C社", "X社"], [3, 2, 1, 9], unit="%", metric="営業利益率"),
                  gap=_cmp(FIRMS, [3, None, 2, 1], unit="%", metric="営業利益率"),
                  x15=_cmp(names[:15], list(range(15))), y15=_cmp(names[:15], list(range(15, 0, -1)), unit="%",
                                                                  metric="営業利益率"),
                  x16=_cmp(names, list(range(16))), y16=_cmp(names, list(range(16, 0, -1)), unit="%",
                                                             metric="営業利益率"))
        assert forms.gate_scatter(d, ["x", "y3"]) == "too_few_common"
        assert forms.gate_scatter(d, ["x", "gap"]) == "too_few_common"   # a missing value is not a point
        assert forms.gate_scatter(d, ["x15", "y15"]) is None
        assert forms.gate_scatter(d, ["x16", "y16"]) == "too_many"

    def test_no_spread(self):
        d = _pair(flat=_cmp(FIRMS, [5, 5, 5, 5], unit="%", metric="営業利益率"),
                  # the entity that differs is not one both series have
                  flat2=_cmp(FIRMS + ["Z社"], [5, 5, 5, 5, 9], unit="%", metric="営業利益率"))
        assert forms.gate_scatter(d, ["x", "flat"]) == "no_spread"
        assert forms.gate_scatter(d, ["flat", "x"]) == "no_spread"
        assert forms.gate_scatter(d, ["x", "flat2"]) == "no_spread"

    def test_a_composition_and_two_sources_are_fine(self):
        d = _data(x=dict(SALES, sources=[_src(f"e{i}") for i in range(5)]),
                  s=_cmp(FIRMS, [45.2, 30.1, 14.6, 10.1], unit="%", metric="シェア｜国内",
                         basis=["公表", "二次", "推定", "公表"]))
        assert forms.gate_scatter(d, ["x", "s"]) is None

    def test_negative_values_and_near_identical_points(self):
        d = _data(x=_cmp(FIRMS, [-5.0, 3.0, 3.0, 3.01], unit="%", metric="成長率"),
                  y=_cmp(FIRMS, [-120, 40, 40, 40.5], metric="営業利益"))
        assert forms.gate_scatter(d, ["x", "y"]) is None

    def test_totality(self):
        d = _pair()
        assert forms.gate_scatter(d, ["x", "nope"]) == "unresolved"
        assert forms.gate_scatter(d, []) == "unresolved"
        assert forms.gate_scatter(None, ["x", "y"]) == "unresolved"
        assert forms.gate_scatter({"x": {"values": [{"x": 1, "y": 2}]}}, ["x", "x"]) == "unresolved"
        unhashable = _data(x=_cmp([["a"], "B", "C", "D"], [1, 2, 3, 4]),
                           y=_cmp([["a"], "B", "C", "D"], [1, 2, 3, 5], unit="%", metric="m"))
        assert forms.gate_scatter(unhashable, ["x", "y"]) == "unresolved"


# ----------------------------------------------------------------------
# heatmap gate
# ----------------------------------------------------------------------

MONTHS24 = [f"{y}-{m:02d}" for y in (2023, 2024) for m in range(1, 13)]


class TestHeatmapGate:
    def test_series_count(self):
        d = _data(**_grid(13))
        assert forms.gate_heatmap(d, _keys(4)) is None
        assert forms.gate_heatmap(d, _keys(12)) is None
        assert forms.gate_heatmap(d, _keys(3)) == "series_count"
        assert forms.gate_heatmap(d, _keys(13)) == "series_count"

    def test_limits(self):
        assert forms.gate_heatmap(_data(**_grid(4, ["2022", "2023", "2024"])), _keys(4)) is None      # 4 x 3
        assert forms.gate_heatmap(_data(**_grid(12, MONTHS24)), _keys(12)) is None                    # 12 x 24
        assert forms.gate_heatmap(_data(**_grid(4, ["2023", "2024"])), _keys(4)) == "too_few_periods"
        assert forms.gate_heatmap(_data(**_grid(4, MONTHS24 + ["2025-01"])), _keys(4)) == "axis_too_long"
        years25 = [str(y) for y in range(2000, 2025)]
        assert forms.gate_heatmap(_data(**_grid(4, years25)), _keys(4)) == "axis_too_long"
        assert forms.gate_heatmap(_data(**_grid(4, years25[1:])), _keys(4)) is None
        # beyond what any time axis takes
        months = [f"{y}-{m:02d}" for y in range(2015, 2025) for m in range(1, 13)]
        assert forms.gate_heatmap(_data(**_grid(4, months)), _keys(4)) == "axis_too_long"

    def test_the_ridge_conditions(self):
        g = _grid(4)
        quarters = ["2023Q1", "2023Q2", "2023Q3", "2023Q4"]

        def gate(**replace):
            return forms.gate_heatmap(_data(**{**g, **replace}), _keys(4))
        assert gate(t4=_cmp(YEARS, [1, 2, 3, 4])) == "not_time"
        assert gate(t4=_ts(["上期", "下期", "通期", "翌期"], [1, 2, 3, 4], entity="E4")) == "not_time"
        assert gate(t4=_ts(quarters, [1, 2, 3, 4], entity="E4")) == "mixed_gran"
        assert gate(t4={k: v for k, v in g["t4"].items() if k != "metric_key"}) == "metric_unknown"
        assert gate(t4=_ts(YEARS, [1, 2, 3, 4], entity="E4", metric="営業利益")) == "metric_mixed"
        assert gate(t4=_ts(YEARS, [1, 2, 3, 4], entity="E4", unit="兆円")) == "unit_mixed"
        assert gate(t4=_ts(YEARS, [1, 2, 3, 4], entity="E1")) == "duplicate_entity"

    def test_too_sparse(self):
        five = ["2020", "2021", "2022", "2023", "2024"]
        g = _grid(4, five)
        # a row with one number
        lone = _data(**{**g, "t4": _ts(five, [None, None, 7, None, None], entity="E4")})
        assert forms.gate_heatmap(lone, _keys(4)) == "too_sparse"
        # every row has two numbers, but more than 40 % of the grid is empty
        thin = _data(**{f"t{i}": _ts(five, [1, None, None, None, 2] if i % 2 else [None, 3, None, 4, None],
                                     entity=f"E{i}") for i in range(1, 5)})
        assert forms.gate_heatmap(thin, _keys(4)) == "too_sparse"
        # 12 of 20 cells: exactly 60 %
        edge = _data(**{f"t{i}": _ts(five, [1, 2, 3, None, None] if i % 2 else [None, None, 3, 4, 5],
                                     entity=f"E{i}") for i in range(1, 5)})
        assert forms.gate_heatmap(edge, _keys(4)) is None

    def test_gaps_are_allowed_unless_strict(self):
        d = _data(**{**_grid(4), "t2": _ts(YEARS, [1, None, 3, 4], entity="E2")})
        assert forms.gate_heatmap(d, _keys(4)) is None
        assert forms.gate_heatmap(d, _keys(4), strict=True) == "has_gap"
        assert forms.gate_heatmap(_data(**_grid(4)), _keys(4), strict=True) is None

    def test_fiscal_mixed(self):
        quarters = ["2023Q1", "2023Q2", "2023Q3", "2023Q4"]
        g = _grid(4, quarters)
        d = _data(**{**g, "t4": _ts(quarters, [1, 2, 3, 4], entity="E4", fiscal=[True] * 4)})
        assert forms.gate_heatmap(d, _keys(4)) == "fiscal_mixed"
        assert forms.gate_heatmap(_data(**_grid(4, quarters, fiscal=[True] * 4)), _keys(4)) is None

    def test_totality(self):
        d = _data(**_grid(4))
        assert forms.gate_heatmap(d, ["t1", "t2", "t3", "nope"]) == "unresolved"
        assert forms.gate_heatmap(None, _keys(4)) == "unresolved"
        assert forms.gate_heatmap(d, None) == "unresolved"


# ----------------------------------------------------------------------
# hints and counts
# ----------------------------------------------------------------------

class TestHints:
    def _d(self):
        return _data(**_grid(5), x=SALES, y=MARGIN,
                     hc=_cmp(FIRMS, [900, 700, 300, 200], unit="人", metric="従業員数"),
                     old=_cmp(FIRMS, [9, 7, 3, 2], unit="人", metric="従業員数", year=2023),
                     share=_cmp(["A社", "B社", "C社", "その他"], [45.2, 30.1, 14.6, 10.1], unit="%",
                                metric="シェア｜国内"))

    def test_scatter_partners(self):
        d = self._d()
        assert forms.scatter_pairs(d) == [("x", "y"), ("x", "hc"), ("y", "hc")]
        hints = forms.drawable_forms(d)
        stacked = ["stacked_bar", "stacked_hbar"]
        # (stage 4: 従業員数 can also be the bubble size of 売上高 x 営業利益率)
        assert hints["x"] == {"forms": ["bar", "hbar", "scatter", "bubble"] + stacked, "scatter_with": ["y", "hc"],
                              "bubble_size": ["hc"]}
        assert hints["hc"]["scatter_with"] == ["x", "y"]
        # no partner (another year; three common entities): no hint, as before
        assert hints["old"] == {"forms": ["bar", "hbar"] + stacked}
        assert hints["share"] == {"forms": ["bar", "hbar", "donut"] + stacked}
        # every named pair passes the gate
        for key, h in hints.items():
            for other in h.get("scatter_with", []):
                assert forms.gate_scatter(d, [key, other]) is None

    def test_partners_are_limited_to_the_listed_series_and_to_five(self):
        d = self._d()
        hints = forms.drawable_forms(d, ["x", "hc", "t1"])
        assert hints["x"]["scatter_with"] == ["hc"] and "y" not in hints
        assert "scatter" not in forms.drawable_forms(d, ["x", "t1"])["x"]["forms"]
        many = _data(x=SALES, **{f"m{i}": _cmp(FIRMS, [i + 1, 2, 3, 4], unit="件", metric=f"指標{i}")
                                 for i in range(7)})
        assert len(forms.drawable_forms(many)["x"]["scatter_with"]) == forms.SCATTER_PARTNERS_MAX == 5

    def test_heatmap_shares_the_ridge_group(self):
        hints = forms.drawable_forms(self._d())
        assert hints["t1"] == {"forms": ["line_xy", "bar", "ridge", "heatmap", "stacked_bar", "stacked_hbar"],
                               "ridge_group": "r1"}
        assert forms.heatmap_groups(self._d()) == forms.ridge_groups(self._d()) == [_keys(5)]
        # three series: bands, not a grid
        three = forms.drawable_forms(_data(**_grid(3)))
        assert all("ridge" in h["forms"] and "heatmap" not in h["forms"] for h in three.values())
        assert forms.heatmap_groups(_data(**_grid(3))) == []
        # 9-12 series: more than a ridge panel takes, exactly what the grid is for
        twelve = _data(**_grid(12))
        assert forms.heatmap_groups(twelve) == [_keys(12)]
        assert all(h["forms"][:4] == ["line_xy", "bar", "ridge", "heatmap"] and h["ridge_group"] == "r1"
                   for h in forms.drawable_forms(twelve).values())
        thirteen = _data(**_grid(13))
        assert forms.heatmap_groups(thirteen) == [] and forms.ridge_groups(thirteen) == [_keys(13)]
        # only the listed members count
        assert "heatmap" not in forms.drawable_forms(self._d(), ["t1", "t2", "t3"])["t1"]["forms"]

    def test_candidate_counts(self):
        d = self._d()
        assert forms.candidate_counts(d) == {"donut": 1, "slope": 0, "line_period": 0, "ridge": 1,
                                             "scatter": 3, "heatmap": 1, "flow": 0, "bubble": 2, "rank": 0,
                                             "area": 0, "spread": 0}
        assert chart_census.census_stage1(d) == forms.candidate_counts(d)
        assert list(forms.candidate_counts({})) == list(NEW_FORMS[:2]) + ["line_period", "ridge", "scatter",
                                                                         "heatmap", "flow", "bubble", "rank",
                                                                         "area", "spread"]
        # the older, loose census is as it was
        assert set(chart_census.census_chapter(d)) == set(chart_census.SHAPES)
        assert chart_census.SHAPES == ("donut", "donut_part", "ridge", "slope", "quarterly", "scatter", "heatmap")


# ----------------------------------------------------------------------
# the final form
# ----------------------------------------------------------------------

class TestChooseForm:
    def _d(self):
        return _data(**_grid(13), x=SALES, y=MARGIN, x2=_cmp(FIRMS, [5, 4, 3, 2]),
                     profit=_cmp(FIRMS, [50, 40, 30, 20], metric="営業利益"),
                     flat=_cmp(FIRMS, [5, 5, 5, 5], unit="%", metric="営業利益率"),
                     q1=_ts(["2023Q1", "2023Q2", "2023Q3"], [1, 2, 3], entity="Q1社", metric="出荷量"),
                     q2=_ts(["2023Q1", "2023Q2", "2023Q3"], [2, 3, 4], entity="Q2社", metric="出荷量"),
                     o1=_ts(YEARS, [1, 2, 3, 4], entity="O1", metric="生産量"),
                     o2=_ts(YEARS, [1, 2, 3, 4], entity="O2", metric="生産量"),
                     o3=_ts(YEARS, [1, 2, 3, 4], entity="O3", metric="利益"))

    @pytest.mark.parametrize("requested, keys, expected", [
        # a requested form whose gate passes is never replaced
        ("scatter", ["x", "y"], ("scatter", None, None)),
        ("scatter", ["x", "profit"], ("scatter", None, None)),          # two measures in one unit
        ("heatmap", _keys(4), ("heatmap", None, None)),
        ("heatmap", _keys(8), ("heatmap", None, None)),
        ("heatmap", _keys(12), ("heatmap", None, None)),
        # scatter: no fallback (two measures have no honest bar)
        ("scatter", ["x"], ("scatter", None, "series_count")),
        ("scatter", ["x", "x2"], ("scatter", None, "same_metric")),
        ("scatter", ["x", "flat"], ("scatter", None, "no_spread")),
        ("scatter", ["x", "t1"], ("scatter", None, "not_comparison")),
        # heatmap: 3 series are bands, 1-2 a line, anything else fails
        ("heatmap", _keys(3), ("ridge", "heatmap_unfit:series_count", None)),
        ("heatmap", _keys(2), ("line_xy", "heatmap_unfit:series_count", None)),
        ("heatmap", ["t1"], ("line_xy", "heatmap_unfit:series_count", None)),
        ("heatmap", ["q1", "q2"], ("line_period", "heatmap_unfit:series_count", None)),
        ("heatmap", ["o1", "o2", "o3"], ("heatmap", None, "series_count")),      # no ridge either
        ("heatmap", _keys(13), ("heatmap", None, "series_count")),
        ("heatmap", ["t1", "t2", "t3", "o1"], ("heatmap", None, "metric_mixed")),
        ("heatmap", ["x", "y", "x2", "profit"], ("heatmap", None, "not_time")),
        # bars of two measures in two units (rejected before): a scatter
        ("bar", ["x", "y"], ("scatter", "two_measures", None)),
        ("hbar", ["y", "x"], ("scatter", "two_measures", None)),
        ("stacked_bar", ["x", "y"], ("scatter", "two_measures", None)),
        ("stacked_hbar", ["x", "y"], ("scatter", "two_measures", None)),
        # 9-12 lines or bands (rejected before for the count): a grid
        ("line_xy", _keys(9), ("heatmap", "many_series", None)),
        ("line_xy", _keys(12), ("heatmap", "many_series", None)),
        ("ridge", _keys(9), ("heatmap", "many_series", None)),
        ("ridge", _keys(12), ("heatmap", "many_series", None)),
        # nothing else is replaced by the stage-2 forms
        ("bar", ["x", "profit"], ("bar", None, None)),                  # one unit: grouped bars as before
        ("bar", ["x", "flat"], ("bar", None, None)),                    # the scatter gate fails: as before
        ("bar", ["x"], ("bar", None, None)),
        ("bar", ["x", "y", "profit"], ("bar", None, None)),
        ("line_xy", _keys(4), ("line_xy", None, None)),
        ("line_xy", _keys(8), ("ridge", "many_series", None)),          # the stage-1 rule, unchanged
        ("ridge", _keys(8), ("ridge", None, None)),
        ("ridge", _keys(4), ("ridge", None, None)),
        ("line_xy", _keys(13), ("line_xy", None, None)),
        ("ridge", _keys(13), ("ridge", None, "series_count")),
        ("stacked_bar", _keys(9), ("stacked_bar", None, None)),
        # unresolved keys and unknown forms come back unchanged
        ("scatter", ["x", "nope"], ("scatter", None, None)),
        ("heatmap", ["nope"], ("heatmap", None, None)),
        ("pie", ["x", "y"], ("pie", None, None)),
        # (stage 4 knows the bubble: without a size series it is the scatter of its pair)
        ("bubble", ["x", "y"], ("scatter", "bubble_unfit:series_count", None)),
    ])
    def test_table(self, requested, keys, expected):
        assert forms.choose_form(requested, keys, self._d()) == expected

    @pytest.mark.parametrize("text", ["E2がE1を逆転", "E3が首位", "Lines cross in 2022"])
    def test_a_crossing_story_does_not_keep_nine_lines(self, text):
        # more than 8 lines cannot be drawn whatever the panel is about
        assert forms.choose_form("line_xy", _keys(9), self._d(), text=text, emphasis="t1") == \
            ("heatmap", "many_series", None)
        # …while 5-8 lines stay on one plot, as in stage 1
        assert forms.choose_form("line_xy", _keys(8), self._d(), text=text) == ("line_xy", None, None)

    def test_highlight_does_not_stop_the_scatter(self):
        assert forms.choose_form("bar", ["x", "y"], self._d(), has_highlight=True) == \
            ("scatter", "two_measures", None)

    def test_two_unit_bars_were_a_rejection_before(self):
        d = self._d()
        _valid, rejected = validate_panels([_panel("bar", "x", "y")], d, style="enhanced")
        assert len(rejected) == 1
        d["L_y"] = d["L_x"]
        d["y"]["values"] = [15.0, 12.5, 8.0, 5.5, 3.0]
        _valid, rejected = validate_panels([_panel("bar", "x", "y")], d, style="enhanced")
        assert "単位の違う系列が混在" in rejected[0][1]
        _valid, rejected = validate_panels([_panel("line_xy", *_keys(9), labels_ref="L_t1")], d, style="enhanced")
        assert "系列数は 1〜8 です（9）" in rejected[0][1]


# ----------------------------------------------------------------------
# resolve + validate: the panel contract
# ----------------------------------------------------------------------

class TestResolveScatter:
    def test_the_contract(self):
        d = _data(x=dict(SALES, basis=["公表", "公表", "公表", "推定", "公表"],
                         sources=[None] * 5),
                  y=dict(MARGIN, sources=[None] * 5))
        p = _one(_panel("scatter", "x", "y", highlight=["A社"], y_max=5, unit="億円"), d)
        contract = {k: p[k] for k in ("id", "form", "title", "unit", "caption", "judgment", "labels", "x_title",
                                      "y_title", "x_unit", "y_unit", "x_range", "y_range", "emphasis", "notes")}
        assert contract == {
            "id": "p1", "form": "scatter", "title": "売上高と営業利益率（2024年）", "unit": "%",
            "caption": "出所（公表）", "judgment": "各社の位置を見る。",
            "labels": ["A社", "B社", "C社", "D社"],
            "x_title": "売上高 2024", "y_title": "営業利益率 2024", "x_unit": "億円", "y_unit": "%",
            "x_range": [228.0, 1272.0], "y_range": [4.74, 15.76], "emphasis": "A社",
            "notes": ["片方の値しかない 2 件は描いていません"]}
        assert [{k: s[k] for k in ("name", "role", "values", "basis", "sources")} for s in p["series"]] == [
            {"name": "売上高 2024", "role": "context", "values": [1200.0, 800.0, 450.0, 300.0],
             "basis": ["公表", "公表", "公表", "推定"], "sources": [None] * 4},
            {"name": "営業利益率 2024", "role": "context", "values": [12.5, 8.0, 15.0, 5.5],
             "basis": ["公表"] * 4, "sources": [None] * 4}]
        assert "highlight" not in p and "y_max" not in p
        assert p["form_requested"] == "scatter" and "form_reason" not in p
        assert all(type(v) is float for s in p["series"] for v in s["values"])
        assert [s["unit"] for s in p["series"]] == ["億円", "%"]         # each series keeps its own unit

    def test_the_first_series_is_the_x_measure(self):
        p = _one(_panel("scatter", "y", "x"), _pair())
        assert (p["x_title"], p["x_unit"], p["y_title"], p["y_unit"], p["unit"]) == \
            ("営業利益率 2024", "%", "売上高 2024", "億円", "億円")
        assert p["labels"] == ["C社", "A社", "B社", "D社"]               # the order of the x series
        assert p["series"][0]["values"] == [15.0, 12.5, 8.0, 5.5]
        assert p["series"][1]["values"] == [450.0, 1200.0, 800.0, 300.0]

    def test_sources_stay_with_their_values(self):
        d = _data(x=dict(SALES, sources=[_src(f"x{i}") for i in range(5)]),
                  y=dict(MARGIN, sources=[_src(f"y{i}") for i in range(5)],
                         basis=["二次", "公表", "公表", "公表", "公表"]))
        p = _one(_panel("scatter", "x", "y"), d)
        assert [s["evidence_id"] for s in p["series"][0]["sources"]] == ["x0", "x1", "x2", "x3"]
        assert [s["evidence_id"] for s in p["series"][1]["sources"]] == ["y1", "y2", "y0", "y3"]
        assert p["series"][1]["basis"] == ["公表", "公表", "二次", "公表"]

    def test_names_and_titles_are_the_datas(self):
        # the LLM named the measures the wrong way round: the axis titles
        # and the series names are the data's
        panel = _panel("scatter", "x", "y")
        panel["series"][0]["name"], panel["series"][1]["name"] = "営業利益率", "売上高"
        p = _one(panel, _pair())
        assert [s["name"] for s in p["series"]] == [p["x_title"], p["y_title"]] == ["売上高 2024", "営業利益率 2024"]

    def test_the_title_names_no_single_unit(self):
        # two units: neither is forced into the title's parentheses, and
        # a unit the LLM wrote there (one axis only) is taken out
        for title, want in (("売上高と営業利益率（億円）", "売上高と営業利益率"), ("売上高と営業利益率(%)", "売上高と営業利益率"),
                            ("売上高と営業利益率（2024年）", "売上高と営業利益率（2024年）"),
                            ("売上高と営業利益率", "売上高と営業利益率")):
            assert _one(_panel("scatter", "x", "y", title=title), _pair())["title"] == want

    @pytest.mark.parametrize("highlight, expected", [
        (["B社"], "B社"), (["Z社", "C社"], "C社"), ("D社", "D社"), (["E社"], None), (["Z社"], None),
        ([], None), (None, None), ([["x"]], None), (7, None)])
    def test_emphasis(self, highlight, expected):
        # E社 has no margin: it is not drawn, so it cannot be emphasised
        assert _one(_panel("scatter", "x", "y", highlight=highlight), _pair())["emphasis"] == expected

    @pytest.mark.parametrize("values, expected", [
        ([1200, 800, 450, 100], [0.0, 1296.0]),             # near 0: from 0
        ([1200, 800, 450, 240], [0.0, 1296.0]),             # exactly a fifth
        ([1200, 800, 450, 300], [228.0, 1272.0]),           # far from 0: the data range ± 8 %
        ([0, 10, 20, 30], [0.0, 32.4]),
        ([-5.0, 3.0, 3.0, 3.01], [-5.6408, 3.6508]),        # a negative value: never from 0
        ([-40, -30, -20, -10], [-42.4, -7.6]),
        ([1250000, 900000, 400000, 100000], [0.0, 1350000.0]),
        ([0.31, 0.32, 0.33, 0.35], [0.3068, 0.3532]),
    ])
    def test_ranges(self, values, expected):
        d = _data(x=_cmp(FIRMS, values), y=MARGIN)
        p = _one(_panel("scatter", "x", "y"), d)
        assert p["x_range"] == pytest.approx(expected)
        assert p["x_range"][0] <= min(values) and p["x_range"][1] > max(values)   # no point on the frame's far edge
        assert spec._scatter_range(values) == p["x_range"]

    def test_dropped_note(self):
        both = _data(x=_cmp(FIRMS, [4, 3, 2, 1]), y=_cmp(FIRMS, [1, 3, 2, 5], unit="%", metric="営業利益率"))
        assert _one(_panel("scatter", "x", "y"), both)["notes"] == []
        # a missing value on one side counts like a missing entity
        gap = _data(x=_cmp(FIRMS + ["E社", "F社"], [4, 3, 2, 1, None, 7]),
                    y=_cmp(FIRMS + ["E社"], [1, 3, 2, 5, 9], unit="%", metric="営業利益率"))
        p = _one(_panel("scatter", "x", "y"), gap)
        assert p["labels"] == FIRMS and p["notes"] == [forms.SCATTER_DROPPED_NOTE.format(n=2)]

    def test_limits(self):
        names = [f"とても長い会社名の株式会社その{i}ホールディングス" for i in range(15)]
        d = _data(x=_cmp(names, [1250000 - 7 * i for i in range(15)]),
                  y=_cmp(names, [-3.5 + i * 0.25 for i in range(15)], unit="%", metric="営業利益率"))
        p = _one(_panel("scatter", "x", "y"), d)
        assert p["labels"] == names and len(p["series"][0]["values"]) == 15
        assert p["y_range"][0] < -3.5 and p["y_range"][1] > 0

    def test_gate_failures_are_rejected_with_the_code(self):
        d = _pair(x2=_cmp(FIRMS, [5, 4, 3, 2]), t=_ts(YEARS, [1, 2, 3, 4]))
        assert _reason(_panel("scatter", "x", "x2"), d) == "p1: scatter の条件を満たしません（same_metric）"
        assert _reason(_panel("scatter", "x"), d) == "p1: scatter の条件を満たしません（series_count）"
        assert _reason(_panel("scatter", "x", "t"), d) == "p1: scatter の条件を満たしません（not_comparison）"
        # an unknown key is today's reason text
        assert "values_ref 'nope' がデータにありません" in _reason(_panel("scatter", "x", "nope"), d)
        assert "labels_ref 'L_nope' がデータにありません" in _reason(_panel("scatter", "x", "y", labels_ref="L_nope"), d)

    def test_replacement_is_recorded(self):
        p = _one(_panel("bar", "x", "y", form_reason="LLM", form_rendered="pie", highlight=["B社"]), _pair())
        assert (p["form"], p["form_requested"], p["form_reason"]) == ("scatter", "bar", "two_measures")
        assert p["emphasis"] == "B社" and "form_rendered" not in p

    def test_validate_structure(self):
        good = _one(_panel("scatter", "x", "y"), _pair())

        def broken(**change):
            q = json.loads(json.dumps(good))
            q.update(change)
            with pytest.raises(SpecError) as e:
                validate([q], "enhanced", new_forms=True)
            return str(e.value)
        validate([json.loads(json.dumps(good))], "enhanced", new_forms=True)
        assert "scatter の形式が不正" in broken(x_range=[5, 5])
        assert "scatter の形式が不正" in broken(y_range=None)
        assert "scatter の形式が不正" in broken(x_title=None)
        assert "scatter の形式が不正" in broken(emphasis="Z社")
        assert "scatter の形式が不正" in broken(notes=None)
        assert "scatter の形式が不正" in broken(labels=good["labels"][:3])
        assert "系列は 2 本" in broken(series=good["series"][:1])
        short = json.loads(json.dumps(good["series"]))
        short[1]["values"][2] = None
        assert "値は数値だけ" in broken(series=short)
        # resolve of a panel the gate never saw: refused by validate, not a crash
        r = resolve([_panel("scatter", "x")], _pair(), new_forms=True)
        with pytest.raises(SpecError):
            validate(r, "enhanced", new_forms=True)

    def test_off_and_classic_know_no_scatter(self):
        for kw in ({"style": "enhanced"}, {"style": "classic", "new_forms": True}, {"style": "classic"}, {}):
            valid, rejected = validate_panels([_panel("scatter", "x", "y")], _pair(), **kw)
            assert not valid and len(rejected) == 1, kw
        d = _pair()
        d["L_y"], d["y"]["values"] = d["L_x"], [15.0, 12.5, 8.0, 5.5, 3.0]
        for kw in ({"style": "enhanced"}, {"style": "classic", "new_forms": True}):
            _valid, rejected = validate_panels([_panel("scatter", "x", "y")], d, **kw)
            assert "form が不正です（'scatter'）" in rejected[0][1], kw
            _valid, rejected = validate_panels([_panel("bar", "x", "y")], d, **kw)
            assert "単位の違う系列が混在" in rejected[0][1], kw


def _heat():
    return _data(a=_ts(YEARS, [100, 110, None, 130], basis=["公表", "公表", None, "推定"],
                       sources=[None] * 4),
                 b=_ts(YEARS, [80, 75, 70, 60], entity="B社", sources=[None] * 4),
                 c=_ts(["2022", "2023", "2024"], [50, 55, 58], entity="C社", sources=[None] * 3),
                 d=_ts(YEARS, [40, 42, 45, 47], entity="D社", sources=[None] * 4))


def _heat_panel(*keys, **extra):
    extra.setdefault("title", "売上高（億円）")
    return _panel(extra.pop("form", "heatmap"), *(keys or ("a", "b", "c", "d")), **extra)


class TestResolveHeatmap:
    def test_the_contract(self):
        p = _one(_heat_panel(highlight=["2024"], y_max=500), _heat())
        contract = {k: p[k] for k in ("id", "form", "title", "unit", "caption", "judgment", "labels", "v_range",
                                      "diverging", "decimals", "notes")}
        assert contract == {
            "id": "p1", "form": "heatmap", "title": "売上高（億円）", "unit": "億円", "caption": "出所（公表）",
            "judgment": "各社の位置を見る。", "labels": ["2021", "2022", "2023", "2024"],
            "v_range": [40.0, 130.0], "diverging": False, "decimals": 0,
            "notes": ["（ ）＝換算・導出・推定・二次"]}
        assert [{k: s[k] for k in ("name", "role", "values", "basis", "sources")} for s in p["series"]] == [
            {"name": "a", "role": "emphasis", "values": [100.0, 110.0, None, 130.0],
             "basis": ["公表", "公表", None, "推定"], "sources": [None] * 4},
            {"name": "b", "role": "context", "values": [80.0, 75.0, 70.0, 60.0], "basis": ["公表"] * 4,
             "sources": [None] * 4},
            # C社 starts in 2022: re-indexed onto the common axis, blank before
            {"name": "c", "role": "context", "values": [None, 50.0, 55.0, 58.0],
             "basis": [None, "公表", "公表", "公表"], "sources": [None] * 4},
            {"name": "d", "role": "context", "values": [40.0, 42.0, 45.0, 47.0], "basis": ["公表"] * 4,
             "sources": [None] * 4}]
        assert not {"highlight", "y_max", "x", "y_range", "fill"} & set(p)
        assert type(p["decimals"]) is int and type(p["diverging"]) is bool

    def test_rows_keep_the_panel_order(self):
        # (ridge moves the emphasised band to the top; the grid does not)
        panel = _heat_panel("d", "c", "b", "a")
        for s in panel["series"]:
            s["role"] = "emphasis" if s["values_ref"] == "a" else "context"
        p = _one(panel, _heat())
        assert [s["values_ref"] for s in p["series"]] == ["d", "c", "b", "a"]
        assert [s["role"] for s in p["series"]] == ["context", "context", "context", "emphasis"]

    def test_gaps_are_never_filled_in(self):
        d = _data(**{**_grid(4, ["2020", "2021", "2022", "2023", "2024"]),
                     "t2": _ts(["2020", "2021", "2024"], [5, 6, 9], entity="E2")})
        p = _one(_heat_panel(*_keys(4)), d)
        assert p["labels"] == ["2020", "2021", "2022", "2023", "2024"]
        row = p["series"][1]
        assert row["values"] == [5.0, 6.0, None, None, 9.0]
        assert row["basis"] == ["公表", "公表", None, None, "公表"] and row["sources"][2] is None

    def test_diverging_and_range(self):
        def of(*rows):
            d = _data(**{f"t{i}": _ts(YEARS, r, entity=f"E{i}", unit="%", metric="成長率", base="%")
                         for i, r in enumerate(rows, 1)})
            p = _one(_heat_panel(*_keys(len(rows)), title="成長率（%）"), d)
            return p["v_range"], p["diverging"], p["decimals"]
        flat = [1, 2, 3, 4]
        assert of([-3.5, 2, 4, 6], flat, flat, flat) == ([-3.5, 6.0], True, 1)
        assert of([0, 2, 4, 6], flat, flat, flat) == ([0.0, 6.0], False, 0)           # 0 is not a sign
        assert of([-6, -2, -4, -1], [-1, -2, -3, -4], [-1, -2, -3, -4], [-1, -2, -3, -4]) == \
            ([-6.0, -1.0], False, 0)
        assert of([-6, -2, -4, 0], [-1, -2, -3, -4], [-1, -2, -3, -4], [-1, -2, -3, -4]) == \
            ([-6.0, 0.0], False, 0)
        assert of([1.25, 2.5, 3, 4], flat, flat, flat)[2] == 2
        assert of([1.2345, 2, 3, 4], flat, flat, flat)[2] == 2                          # never more than 2
        assert of([1250000, 900000, 3, 4], flat, flat, flat) == ([1.0, 1250000.0], False, 0)

    def test_notes(self):
        fc = [_src(forecast=(i == 3)) for i in range(4)]
        quarters = ["2023Q1", "2023Q2", "2023Q3", "2023Q4"]
        plain = _one(_heat_panel(*_keys(4)), _data(**_grid(4)))
        assert plain["notes"] == []
        d = _data(**{**_grid(4), "t3": _ts(YEARS, [1, 2, 3, 4], entity="E3", sources=fc)})
        assert _one(_heat_panel(*_keys(4)), d)["notes"] == [forms.HEATMAP_FORECAST_NOTE] == ["破線の枠＝予測値"]
        d = _data(**{**_grid(4), "t3": _ts(YEARS, [1, 2, 3, 4], entity="E3", sources=fc,
                                           basis=["公表", "二次", "公表", "公表"])})
        assert _one(_heat_panel(*_keys(4)), d)["notes"] == [forms.HEATMAP_BASIS_NOTE, forms.HEATMAP_FORECAST_NOTE]
        d = _data(**_grid(4, quarters, fiscal=[True] * 4))
        p = _one(_heat_panel(*_keys(4)), d)
        assert p["notes"] == [forms.FISCAL_NOTE] and p["labels"] == quarters

    def test_limits(self):
        p = _one(_heat_panel(*_keys(12)), _data(**_grid(12, MONTHS24)))
        assert len(p["series"]) == 12 and p["labels"] == MONTHS24
        assert all(len(s[k]) == 24 for s in p["series"] for k in ("values", "basis", "sources"))
        p = _one(_heat_panel(*_keys(4)), _data(**_grid(4, ["2022", "2023", "2024"])))
        assert len(p["series"]) == 4 and len(p["labels"]) == 3

    def test_fallbacks_and_replacements_are_recorded(self):
        d = _data(**_grid(12))
        got = {}
        for pid, form, n in (("a", "heatmap", 3), ("b", "heatmap", 2), ("c", "line_xy", 9), ("d", "ridge", 12),
                             ("e", "heatmap", 5)):
            p = _one(_heat_panel(*_keys(n), pid=pid, form=form, form_reason="LLM"), d)
            got[pid] = (p["form"], p["form_requested"], p.get("form_reason"))
        assert got == {"a": ("ridge", "heatmap", "heatmap_unfit:series_count"),
                       "b": ("line_xy", "heatmap", "heatmap_unfit:series_count"),
                       "c": ("heatmap", "line_xy", "many_series"), "d": ("heatmap", "ridge", "many_series"),
                       "e": ("heatmap", "heatmap", None)}

    def test_rejections(self):
        d = _data(**_grid(13), o=_ts(YEARS, [1, 2, 3, 4], entity="O", metric="利益"))
        assert _reason(_heat_panel(*_keys(13)), d) == "p1: heatmap の条件を満たしません（series_count）"
        assert _reason(_heat_panel("t1", "t2", "t3", "o"), d) == "p1: heatmap の条件を満たしません（metric_mixed）"
        same = _data(**{f"t{i}": _ts(YEARS, [5, 5, 5, 5], entity=f"E{i}") for i in range(1, 5)})
        assert _reason(_heat_panel(*_keys(4)), same) == "p1: 値がすべて同じです"

    def test_validate_structure(self):
        good = _one(_heat_panel(), _heat())

        def broken(**change):
            q = json.loads(json.dumps(good))
            q.update(change)
            with pytest.raises(SpecError) as e:
                validate([q], "enhanced", new_forms=True)
            return str(e.value)
        validate([json.loads(json.dumps(good))], "enhanced", new_forms=True)
        for change in ({"v_range": None}, {"v_range": [130, 40]}, {"diverging": None}, {"decimals": 3},
                       {"decimals": None}, {"notes": "x"}, {"labels": good["labels"][:3]},
                       {"series": good["series"][:3]}):
            assert "heatmap の形式が不正" in broken(**change), change
        assert "系列数は 1〜12 です（13）" in broken(series=good["series"] * 3 + good["series"][:1])
        # the other forms keep their limit of 8
        nine = resolve([_panel("bar", *_keys(9), labels_ref="L_t1")], _data(**_grid(9)))
        with pytest.raises(SpecError, match="系列数は 1〜8 です（9）"):
            validate(nine, "enhanced", new_forms=True)

    def test_off_and_classic_know_no_heatmap(self):
        d = _data(**_grid(9))
        d.update({f"L_t{i}": d["L_t1"] for i in range(1, 10)})
        for kw in ({"style": "enhanced"}, {"style": "classic", "new_forms": True}, {"style": "classic"}, {}):
            _valid, rejected = validate_panels([_heat_panel(*_keys(4))], d, **kw)
            assert "form が不正です（'heatmap'）" in rejected[0][1], kw
            _valid, rejected = validate_panels([_panel("line_xy", *_keys(9))], d, **kw)
            assert "系列数は 1〜8 です（9）" in rejected[0][1], kw


# ----------------------------------------------------------------------
# facts, captions, the verified text
# ----------------------------------------------------------------------

_TREND = ("増加", "減少", "横ばい", "→", "相関", "傾向")


class TestFacts:
    def test_scatter_gets_no_computed_sentence(self):
        d = _data(x=dict(SALES, sources=[_src("x", forecast=(i == 1)) for i in range(5)]),
                  y=dict(MARGIN, sources=[_src("y", forecast=(i == 2)) for i in range(5)],
                         basis=["公表", "公表", "二次", "公表", "公表"]))
        p = _one(_panel("scatter", "x", "y"), d)
        assert panel_facts(p)["kind"] == "multi"
        before = (p["title"], p["judgment"])
        record = apply_facts(p, "enhanced")
        # no trend, no change, nothing computed; the title keeps no single unit
        assert (p["title"], p["judgment"]) == before and "fact_added" not in record and "conflict" not in record
        assert not any(w in p["judgment"] + p["caption"] for w in _TREND)
        # the data's own account of sources, certainty and forecasts
        assert p["caption"] == "出所（公表）　出所（データ）: x、y（公表7・二次1）。予測値: B社。"
        classic = _one(_panel("scatter", "x", "y"), d)
        assert apply_facts(classic, "classic") == {} and classic["caption"] == "出所（公表）"

    def test_a_judgment_naming_an_entity_is_not_checked_against_one_axis(self):
        p = _one(_panel("scatter", "x", "y", judgment="D社が最大。"), _pair())
        assert apply_facts(p, "enhanced").get("conflict") is None and p["judgment"] == "D社が最大。"

    def test_heatmap_gets_no_computed_sentence(self):
        p = _one(_heat_panel(title="売上高"), _heat())
        record = apply_facts(p, "enhanced")
        assert "fact_added" not in record and p["judgment"] == "各社の位置を見る。"
        assert p["title"] == "売上高（億円）"                           # one unit: added as for any form
        assert not any(w in p["judgment"] + p["caption"] for w in _TREND)

    def test_semantics(self):
        p = _one(_panel("scatter", "x", "y", highlight=["A社"]), _pair())
        sem = panel_semantics(p)
        assert sem["form"] == "scatter" and sem["labels"] == FIRMS and sem["highlight"] == ["A社"]
        assert sem["series"] == {"売上高 2024": [1200.0, 800.0, 450.0, 300.0],
                                 "営業利益率 2024": [12.5, 8.0, 15.0, 5.5]}
        # each axis names its own unit; no single unit for both measures
        assert (sem["unit"], sem["x_axis"], sem["y_axis"]) == (None, "売上高 2024（億円）", "営業利益率 2024（%）")
        from deep_research_tool.report.semantic_manifest import _series_lines
        assert _series_lines(sem, "ja") == ["- 売上高 2024: A社=1200.0; B社=800.0; C社=450.0; D社=300.0",
                                           "- 営業利益率 2024: A社=12.5; B社=8.0; C社=15.0; D社=5.5"]
        heat = panel_semantics(_one(_heat_panel(), _heat()))
        assert heat["unit"] == "億円" and "x_axis" not in heat
        assert heat["series"]["a"] == [100.0, 110.0, None, 130.0]
        assert _series_lines(heat, "ja")[0] == "- a: 2021=100.0; 2022=110.0; 2024=130.0"   # the gap is left out
        # an old form's semantics have the keys they had
        bar = panel_semantics(resolve([_panel("bar", "x")], _pair())[0])
        assert list(bar) == ["form", "title", "unit", "labels", "series", "series_detail", "highlight",
                             "caption", "judgment"]

    def test_grounding_reads_each_series_in_its_own_unit(self):
        def quoted(text):
            return dict(_src(), raw_text=text)
        d = _data(x=dict(SALES, sources=[quoted(f"売上高は{v}億円") for v in (1200, 800, 450, 300, 90)]),
                  y=dict(MARGIN, sources=[quoted(f"営業利益率は{v}%") for v in (15.0, 12.5, 8.0, 5.5, 3.0)]))
        g = ground_panel(_one(_panel("scatter", "x", "y"), d), lambda _e, _u: None)
        assert g == {"checked": 8, "issues": []}
        g = ground_panel(_one(_heat_panel(), _heat()), lambda _e, _u: None)
        assert g["issues"] == []


# ----------------------------------------------------------------------
# prompt
# ----------------------------------------------------------------------

def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class TestPrompt:
    def test_forms_per_style(self):
        assert STAGE2_FORMS == ("scatter", "heatmap") == forms.STAGE2_FORMS
        assert STAGE1_FORMS == ("donut", "slope", "ridge", "line_period")
        assert NEW_FORMS == forms.NEW_FORMS == STAGE1_FORMS + STAGE2_FORMS + forms.STAGE3_FORMS + forms.STAGE4_FORMS + forms.STAGE5_FORMS
        assert spec.FORMS == FIVE == spec.FORMS_BY_STYLE["classic"]
        assert spec.FORMS_BY_STYLE == {"classic": FIVE, "enhanced": FIVE + NEW_FORMS}
        assert spec.forms_for("enhanced", new_forms=True) == FIVE + NEW_FORMS
        for style, on in (("enhanced", False), ("classic", True), ("classic", False), (None, True), ("x", True)):
            assert spec.forms_for(style, on) == FIVE

    @pytest.mark.parametrize("lang", ["ja", "en"])
    def test_classic_and_switched_off_texts_are_byte_identical(self, lang):
        old = spec.STYLE_GUIDES["classic"][lang]
        assert _sha(old) == CLASSIC_PROMPT_SHA[lang]
        assert spec.STYLE_GUIDES["enhanced"][lang] == old
        assert "scatter" not in old and "heatmap" not in old
        want = old.replace("{max_panels}", "3")
        for kw in ({"style": "classic"}, {"style": "classic", "new_forms": True}, {"style": "enhanced"},
                   {"style": "enhanced", "new_forms": False}, {}, {"new_forms": True}):
            assert spec.build_messages("1. 章", "目的", [], max_panels=3, language=lang, **kw)["system"] == want

    @pytest.mark.parametrize("lang", ["ja", "en"])
    def test_enhanced_prompt_offers_both_forms(self, lang):
        guide = spec.STYLE_GUIDES["enhanced_forms"][lang]
        on = spec.build_messages("1. 章", "目的", [], max_panels=4, language=lang, style="enhanced", new_forms=True)
        assert on["system"] == guide.replace("{max_panels}", "4")
        assert "bar|hbar|stacked_bar|stacked_hbar|line_xy|donut|slope|ridge|line_period|scatter|heatmap" in guide
        for word in ("scatter_with", "ridge_group", "highlight", "{max_panels}") + FIVE + NEW_FORMS:
            assert word in guide, word
        assert "12" in guide                                # a heatmap may take 12 series
        assert guide.count("{") == guide.count("}")

    def test_what_the_rules_say(self):
        ja, en = (spec.STYLE_GUIDES["enhanced_forms"][k] for k in ("ja", "en"))
        assert "同じ年の 2 つの指標で各社の位置を見る=scatter" in ja and "1 本目が横軸、2 本目が縦軸" in ja
        assert "傾向線や相関は描かれない" in ja and "no trend line or correlation is drawn" in en
        assert "4〜12 系列" in ja and "4-12 series" in en
        assert "the first is the x axis, the second the y axis" in en


# ----------------------------------------------------------------------
# data layer: what the scatter gate reads
# ----------------------------------------------------------------------

def _dp(subject, metric, year, value, unit="億円", url=GOV, **kw):
    kw.setdefault("raw_text", f"{value}{unit}")
    kw.setdefault("section_id", "1")
    return NumericalDataPoint(value=value, unit=unit, metric_name=metric, subject=subject, year=year,
                              source_url=url, source_title=url.split("/")[2], **kw)


SALES_PTS = (("A社", 1200), ("B社", 800), ("C社", 450), ("D社", 300), ("E社", 90))
MARGIN_PTS = (("A社", 12.5), ("B社", 8.0), ("C社", 15.0), ("D社", 5.5))
MAKERS = [f"{c}社" for c in "GHJKLMNPQ"]


def _points():
    """Two measures of 2024 for the same companies (E社 has no margin)
    and nine makers' production over four years."""
    pts = [_dp(e, "売上高", 2024, v) for e, v in SALES_PTS]
    pts += [_dp(e, "営業利益率", 2024, v, "%", FIRM if e == "D社" else GOV) for e, v in MARGIN_PTS]
    for i, e in enumerate(MAKERS):
        pts += [_dp(e, "生産量", y, 50 + 20 * i + (y - 2020) * (i + 1), "万トン") for y in (2020, 2021, 2022, 2023)]
    return pts


def _build(points, **kw):
    kw.setdefault("primary_domains", SourcePolicy.for_style("enhanced"))
    kw.setdefault("drop_mixed_periods", True)
    return build_section_catalog(points, "1", **kw)


class TestDataLayer:
    def test_the_period_of_a_comparison_is_in_the_extended_data_only(self):
        off, on = _build(_points()), _build(_points(), new_forms=True)
        assert all(s.period == "" for s in off.series.values())
        assert all("period" not in s for s in on.to_data().values() if isinstance(s, dict))
        assert on.to_data() == off.to_data() and list(on.series) == list(off.series)
        ext = on.to_data(extended=True)
        by_name = {s["name"]: s for s in ext.values() if isinstance(s, dict) and "values" in s}
        assert by_name["売上高 2024"]["period"] == by_name["営業利益率 2024"]["period"] == "2024"
        assert by_name["G社 生産量"]["period"] == ""
        assert by_name["売上高 2024"]["metric_key"] != by_name["営業利益率 2024"]["metric_key"]

    def test_quarters_of_one_year_are_not_paired(self):
        pts = [_dp(e, "売上高", 2024, v, quarter="Q1") for e, v in SALES_PTS]
        pts += [_dp(e, "営業利益率", 2024, v, "%", quarter="Q2") for e, v in MARGIN_PTS]
        pts += [_dp(e, "受注高", 2024, v + 1, quarter="Q1") for e, v in SALES_PTS]
        cat = _build(pts, new_forms=True)
        data = cat.to_data(extended=True)
        key = {s.name: k for k, s in cat.series.items()}
        q1, q2, q1b = (next(k for n, k in key.items() if n.startswith(m)) for m in ("売上高", "営業利益率", "受注高"))
        assert data[q1]["year"] == data[q2]["year"] == 2024
        assert (data[q1]["period"], data[q2]["period"]) == ("2024Q1", "2024Q2")
        assert forms.gate_scatter(data, [q1, q2]) == "year_mismatch"
        assert forms.gate_scatter(data, [q1, q1b]) is None
        assert forms.scatter_pairs(data) == [tuple(sorted((q1, q1b), key=list(cat.series).index))]

    def test_catalog_hints(self):
        cat = _build(_points(), new_forms=True)
        plain = {it["name"]: it for it in cat.catalog_for_prompt()}
        hinted = {it["name"]: it for it in cat.catalog_for_prompt(forms=True)}
        assert all(not {"forms", "ridge_group", "scatter_with"} & set(it) for it in plain.values())
        assert {n: {k: v for k, v in it.items() if k not in ("forms", "ridge_group", "scatter_with")}
                for n, it in hinted.items()} == plain
        sales, margin = hinted["売上高 2024"], hinted["営業利益率 2024"]
        assert sales["scatter_with"] == [margin["values_ref"]] and margin["scatter_with"] == [sales["values_ref"]]
        assert "scatter" in sales["forms"] and "scatter" in margin["forms"]
        makers = [hinted[f"{e} 生産量"] for e in MAKERS]
        assert all("heatmap" in it["forms"] and "ridge" in it["forms"] for it in makers)
        assert len({it["ridge_group"] for it in makers}) == 1
        assert "scatter" not in hinted["生産量 2023"]["forms"] and "scatter_with" not in hinted["生産量 2023"]
        assert all("values" not in it for it in hinted.values())


# ----------------------------------------------------------------------
# pipeline: chart_yield.json through the real chart step
# ----------------------------------------------------------------------

class _FormsLLM:
    """Fake chart designer: asks for old forms over data in the two new
    forms' shape, for both forms by name, and for one scatter the data
    cannot take."""

    def __init__(self):
        self.calls = []

    def generate(self, prompt, system_prompt=None, **kw):
        cat = json.loads(prompt.split("値は含めない）:\n", 1)[1])
        self.calls.append((system_prompt, cat))
        by = {it["name"]: it for it in cat}

        def panel(pid, form, *names, **extra):
            its = [by[n] for n in names]
            return {"id": pid, "form": form, "title": f"{its[0]['name']}（{its[0]['unit']}）",
                    "labels_ref": its[0]["labels_ref"],
                    "series": [{"name": it["name"], "values_ref": it["values_ref"],
                                "role": "emphasis" if i == 0 else "context"} for i, it in enumerate(its)],
                    "caption": "出所は各社の公表資料。", "judgment": "各社の位置を見る。", "form_reason": "LLM",
                    **extra}
        makers = [f"{e} 生産量" for e in MAKERS]
        panels = [panel("sc", "bar", "売上高 2024", "営業利益率 2024", highlight=["A社"]),
                  panel("hm", "line_xy", *makers),
                  panel("sc2", "scatter", "営業利益率 2024", "売上高 2024", title="利益率と売上高（2024年）"),
                  panel("hm2", "heatmap", *makers[:5]),
                  panel("bad", "scatter", "売上高 2024", "生産量 2023")]
        return SimpleNamespace(content=json.dumps(panels, ensure_ascii=False))


def _run_pipeline(tmp_path, **report):
    from deep_research_tool.config import create_config
    from deep_research_tool.evidence.locker import EvidenceLocker
    from deep_research_tool.evidence.numerical_extractor import NumericalDataStore
    from deep_research_tool.main import DeepResearchTool
    cfg = create_config(provider="openai", openai_api_key="t", output_dir=str(tmp_path),
                        auto_figures=True, chart_max_per_section=6, **report)
    llm = _FormsLLM()
    tool = DeepResearchTool.__new__(DeepResearchTool)
    tool.config, tool.llm_client, tool.stage_llm_clients = cfg, llm, {}
    session = SimpleNamespace(query="市場", research_plan=None,
                              section_contents={"1": {"title": "市場", "content": "本文", "sources": []}})
    store = NumericalDataStore(research_topic="市場")
    for dp in _points():
        store.add(dp)
    tool._spec_charts(session, EvidenceLocker(research_id="r", output_dir=tmp_path / "ev"),
                      store, tmp_path / "figures")
    y = json.loads((tmp_path / "figures" / "chart_yield.json").read_text(encoding="utf-8"))
    data = json.loads((tmp_path / "figures" / "chart_data_1.json").read_text(encoding="utf-8"))
    return y, data, llm


class TestPipeline:
    def test_both_forms_are_recorded(self, tmp_path):
        pytest.importorskip("matplotlib")
        y, data, llm = _run_pipeline(tmp_path)
        assert y["style"] == "enhanced" and y["new_forms"] is True
        ch = y["chapters"]["1"]
        assert ch["candidates"] == chart_census.census_stage1(data) == forms.candidate_counts(data) == \
            {"donut": 0, "slope": 0, "line_period": 0, "ridge": 1, "scatter": 1, "heatmap": 1, "flow": 0,
             "bubble": 0, "rank": 0, "area": 0, "spread": 0}
        assert ch["proposed"] == 5 and ch["valid"] == 4
        got = {p["id"]: (p["form"], p["form_requested"], p["form_reason"]) for p in ch["panels"]}
        assert got == {"s1_sc": ("scatter", "bar", "two_measures"), "s1_hm": ("heatmap", "line_xy", "many_series"),
                       "s1_sc2": ("scatter", "scatter", None), "s1_hm2": ("heatmap", "heatmap", None)}
        assert all("slope_cross_source" not in p for p in ch["panels"])
        assert ch["rejected"] == [{"id": "s1_bad", "reason": "s1_bad: scatter の条件を満たしません（year_mismatch）",
                                   "form_requested": "scatter"}]
        # the prompt offered both forms, with the hints on the series
        system, cat = llm.calls[0]
        assert system == spec.STYLE_GUIDE_ENHANCED_JA.replace("{max_panels}", "6")
        assert "scatter" in system and "heatmap" in system
        by = {it["name"]: it for it in cat}
        assert by["売上高 2024"]["scatter_with"] == [by["営業利益率 2024"]["values_ref"]]
        assert all("heatmap" in by[f"{e} 生産量"]["forms"] for e in MAKERS)
        # the file is the extended catalog the validator read
        assert all({"metric_key", "base_unit", "fiscal", "period"} <= set(s) for s in data.values()
                   if isinstance(s, dict) and "values" in s)

    @pytest.mark.parametrize("report", [{"chart_new_forms": False},
                                        {"chart_style": "classic"},
                                        {"chart_style": "classic", "chart_new_forms": False}])
    def test_switched_off_is_as_before(self, tmp_path, report):
        pytest.importorskip("matplotlib")
        y, data, llm = _run_pipeline(tmp_path, **report)
        assert y["new_forms"] is False
        ch = y["chapters"]["1"]
        assert "candidates" not in ch and ch["valid"] == 0 and ch["panels"] == []
        system, cat = llm.calls[0]
        assert system == spec.STYLE_GUIDE_JA.replace("{max_panels}", "6")
        assert all(not {"forms", "ridge_group", "scatter_with"} & set(it) for it in cat)
        assert not any({"metric_key", "period"} & set(s) for s in data.values() if isinstance(s, dict))
        reasons = {r["id"]: (r["reason"], r["form_requested"]) for r in ch["rejected"]}
        assert set(reasons) == {"s1_sc", "s1_hm", "s1_sc2", "s1_hm2", "s1_bad"}
        assert reasons["s1_sc"][1] == "bar" and "→" not in "".join(r for r, _f in reasons.values())
        assert "系列数は 1〜8 です（9）" in reasons["s1_hm"][0]
        for pid, form in (("s1_sc2", "scatter"), ("s1_hm2", "heatmap"), ("s1_bad", "scatter")):
            assert reasons[pid][1] == form
        assert "form が不正です（'heatmap'）" in reasons["s1_hm2"][0]


# ---- found by the review of the first version -------------------------------

class TestReviewFixes:
    def test_one_measure_written_twice_is_not_two_measures(self):
        five = FIRMS + ["E社"]
        d = _data(x=_cmp(five, [1200, 800, 450, 300, 90]),
                  # the same numbers under another name, and each value's share of the total
                  same=_cmp(five, [1200, 800, 450, 300, 90], unit="人", metric="社員数"),
                  share=_cmp(five, [42.25, 28.17, 15.85, 10.56, 3.17], unit="%", metric="売上高シェア"),
                  y=_cmp(five, [12.5, 8.0, 15.0, 5.5, 3.0], unit="%", metric="営業利益率"))
        assert forms.gate_scatter(d, ["x", "same"]) == "same_metric"
        assert forms.gate_scatter(d, ["x", "share"]) == "same_metric"
        assert forms.gate_scatter(d, ["x", "y"]) is None
        assert ("x", "share") not in forms.scatter_pairs(d) and ("share", "x") not in forms.scatter_pairs(d)
        assert forms.choose_form("bar", ["x", "share"], d)[0] == "bar"          # no automatic scatter either

    def test_totals_and_averages_are_not_entities(self):
        names = FIRMS + ["E社", "合計", "その他", "業界平均"]
        d = _data(x=_cmp(names, [1200, 800, 450, 300, 90, 5000, 2160, 568]),
                  y=_cmp(names, [12.5, 8.0, 15.0, 5.5, 3.0, 9.0, 7.0, 8.8], unit="%", metric="営業利益率"))
        assert forms.gate_scatter(d, ["x", "y"]) is None
        p = _one(_panel("scatter", "x", "y"), d)
        assert p["labels"] == FIRMS + ["E社"] and p["x_range"][1] < 1400       # not stretched to the total
        assert p["notes"] == [forms.SCATTER_AGGREGATE_NOTE.format(n=3)]
        # with only three real companies there is no scatter
        d3 = _data(x=_cmp(names[:3] + ["合計"], [1, 2, 3, 6]),
                   y=_cmp(names[:3] + ["合計"], [3, 1, 2, 6], unit="%", metric="営業利益率"))
        assert forms.gate_scatter(d3, ["x", "y"]) == "too_few_common"
        for name, want in (("合計", True), ("上位3社", True), ("業界平均", True), ("その他", True), ("Total", True),
                           ("A社", False), ("平和不動産", False), ("トータルエナジーズ", False)):
            assert forms.is_aggregate_label(name) is want, name

    def test_a_total_row_is_not_a_heatmap_row(self):
        d = _data(**{f"t{i}": _ts(YEARS, [10 + i, 12 + i, 14 + i, 16 + i], entity=e)
                     for i, e in enumerate(["A社", "B社", "C社", "D社", "合計"])})
        keys = [f"t{i}" for i in range(5)]
        assert forms.gate_heatmap(d, keys) == "aggregate_row"
        assert forms.gate_heatmap(d, keys[:4]) is None
        assert forms.heatmap_groups(d) == [keys[:4]]
        assert "heatmap" in forms.drawable_forms(d)["t0"]["forms"]
        assert "heatmap" not in forms.drawable_forms(d)["t4"]["forms"]

    def test_a_heatmap_needs_three_periods_that_have_data(self):
        # Q1 and Q3 only: the filled axis has three columns, the data two
        d = _data(**{f"t{i}": _ts(["2023Q1", "2023Q3"], [10 + i, 12 + 2 * i], entity=f"{c}社")
                     for i, c in enumerate("ABCD")})
        assert forms.gate_heatmap(d, [f"t{i}" for i in range(4)]) == "too_few_periods"
        assert forms.heatmap_groups(d) == []

    def test_nan_and_infinity_are_not_numbers(self):
        nan, inf = float("nan"), float("inf")
        d = _data(x=_cmp(FIRMS + ["E社", "F社"], [1200, 800, 450, 300, nan, inf]),
                  y=_cmp(FIRMS + ["E社", "F社"], [12.5, 8.0, 15.0, 5.5, 3.0, 2.0], unit="%", metric="営業利益率"))
        p = _one(_panel("scatter", "x", "y"), d)
        assert p["labels"] == FIRMS and all(v == v and abs(v) != inf for r in (p["x_range"], p["y_range"]) for v in r)
        g = _data(**{f"t{i}": _ts(YEARS, [10 + i, nan if i == 0 else 12 + i, 14 + i, 16 + 2 * i], entity=f"{c}社")
                     for i, c in enumerate("ABCD")})
        h = _one(_panel("heatmap", "t0", "t1", "t2", "t3"), g)
        assert h["series"][0]["values"][1] is None and h["series"][0]["basis"][1] is None
        assert h["v_range"] == [10.0, 22.0]

    def test_very_small_values(self):
        tiny = _data(x=_cmp(FIRMS, [1e-8, 2e-8, 3e-8, 4e-8]),
                     y=_cmp(FIRMS, [12.5, 8.0, 15.0, 5.5], unit="%", metric="営業利益率"))
        p = _one(_panel("scatter", "x", "y"), tiny)
        assert p["x_range"][0] < 1e-8 and 4e-8 < p["x_range"][1] < 5e-8
        # cells print two decimals at most: 0.001 … 0.007 would all read 0.00
        g = _data(**{f"t{i}": _ts(YEARS, [0.001 * (i + 1), 0.002, 0.003 + 0.001 * i, 0.004], entity=f"{c}社")
                     for i, c in enumerate("ABCD")})
        assert "書き分けられません" in _reason(_panel("heatmap", "t0", "t1", "t2", "t3"), g)
