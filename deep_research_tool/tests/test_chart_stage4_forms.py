"""
Charts, stage 4a (two more forms for the enhanced style: the bubble
chart — a scatter with a third measure as the circle's area — and the
rank chart, the order of the entities over time) — the program side:
both eligibility gates with every code, hints and candidate counts, the
final form of a panel (fallbacks, no automatic replacement), resolve and
validate (the panel contracts the two renderers draw), the ranks the
program computes, the prompt, the computed facts, the verified text and
chart_yield.json through the real chart step.

Both forms sit under the stage-1 switch: classic, and enhanced with the
switch off, are exactly as before. No paid API, no network.
"""

import json
import math
from types import SimpleNamespace

import pytest

from deep_research_tool.chartkit import NEW_FORMS, STAGE1_FORMS, STAGE2_FORMS, STAGE3_FORMS, STAGE4_FORMS, forms, spec
from deep_research_tool.chartkit.facts import apply_facts, panel_facts
from deep_research_tool.chartkit.grounding import ground_panel
from deep_research_tool.chartkit.spec import SpecError, panel_semantics, validate, validate_panels
from deep_research_tool.scripts import chart_census
from deep_research_tool.tests.test_chart_stage2_forms import (CLASSIC_PROMPT_SHA, FIVE, _build, _cmp, _data, _dp,
                                                              _sha, _src, _ts)

SIZE_NOTE = "円の面積＝従業員数 2024（人）"
RANK_NOTE = "順位は、図に載せた {n} 系列の中での値の大きい順です（プログラムが計算）"
TIE_NOTE = "同じ値は同じ順位です"
STACKED = ["stacked_bar", "stacked_hbar"]
ZERO = dict.fromkeys(("donut", "slope", "line_period", "ridge", "scatter", "heatmap", "flow", "bubble", "rank",
                      "area", "spread"), 0)
# the keys of a resolved panel the renderers read (the contract)
BUBBLE_KEYS = {"id", "form", "title", "unit", "caption", "judgment", "labels", "series", "notes",
               "x_title", "y_title", "x_unit", "y_unit", "x_range", "y_range", "emphasis",
               "size_title", "size_unit", "size_range", "size_floor"}
RANK_KEYS = {"id", "form", "title", "unit", "caption", "judgment", "labels", "series", "notes",
             "x", "n", "decimals"}
SERIES_KEYS = {"name", "role", "values", "basis", "sources"}
PIPELINE_KEYS = {"labels_ref", "form_requested"}            # what the pipeline adds for its own records


# ----------------------------------------------------------------------
# hand-made chapter data (the shape of SectionCatalog.to_data(extended=True))
# ----------------------------------------------------------------------

FIRMS = ["A社", "B社", "C社", "D社"]
SALES = _cmp(FIRMS, [1200, 800, 450, 300], basis=["公表", "公表", "公表", "推定"])
MARGIN = _cmp(FIRMS, [12.5, 8.0, 15.0, 5.5], unit="%", metric="営業利益率")
HEADS = _cmp(FIRMS, [12000, 7000, 2500, 900], unit="人", metric="従業員数")
XYZ = ["x", "y", "z"]
YEARS = ["2021", "2022", "2023", "2024"]
SHIPPED = {"A社": [120, 118, 115, 112], "B社": [80, 95, 110, 130], "C社": [90, 92, 94, 96], "D社": [40, 45, 60, 70]}
ABCD = ["a", "b", "c", "d"]


def _three(**more):
    return _data(x=SALES, y=MARGIN, z=HEADS, **more)


def _size(values, labels=FIRMS, unit="人", metric="従業員数", **kw):
    return _data(x=SALES, y=MARGIN, z=_cmp(labels, values, unit=unit, metric=metric, **kw))


def _units(labels, values, entity, **kw):
    kw.setdefault("metric", "出荷台数")
    kw.setdefault("unit", "万台")
    kw.setdefault("base", "台")
    return _ts(labels, values, entity=entity, **kw)


def _maker_series(table=None, labels=YEARS, prefix="", **kw):
    """One time series per maker (keys a, b, c, …), not yet a chapter."""
    table = SHIPPED if table is None else table
    return {prefix + "abcdefghijkl"[i]: _units(labels, values, entity, **kw)
            for i, (entity, values) in enumerate(table.items())}


def _makers(table=None, labels=YEARS, **kw):
    return _data(**_maker_series(table, labels, **kw))


def _panel(form, *keys, pid="p1", emphasis=None, **extra):
    p = {"id": pid, "form": form, "title": "各社の比較", "labels_ref": f"L_{keys[0]}",
         "series": [{"name": k, "values_ref": k, "role": "emphasis" if k == emphasis else "context"}
                    for k in keys],
         "caption": "出所（公表）", "judgment": "各社の位置を見る。"}
    p.update(extra)
    return p


def _resolved(panel, data):
    return validate_panels([panel], data, style="enhanced", new_forms=True)


def _one(panel, data):
    """Resolved + validated the way the pipeline does it (switch on)."""
    valid, rejected = _resolved(panel, data)
    assert not rejected, rejected
    return valid[0]


def _reason(panel, data):
    valid, rejected = _resolved(panel, data)
    assert not valid
    return rejected[0][1]


# ----------------------------------------------------------------------
# bubble gate
# ----------------------------------------------------------------------

class TestBubbleGate:
    def test_three_measures_of_one_year(self):
        d = _three()
        assert forms.gate_bubble(d, XYZ) is None
        assert forms.gate_bubble(d, ["y", "x", "z"]) is None          # either may be the x measure
        assert forms.BUBBLE_POINTS == (4, 12) and forms._GATES["bubble"] is forms.gate_bubble

    @pytest.mark.parametrize("keys", [["x"], ["x", "y"], ["x", "y", "z", "x"], []])
    def test_series_count(self, keys):
        assert forms.gate_bubble(_three(), keys) == ("series_count" if keys else "unresolved")

    @pytest.mark.parametrize("at", [0, 1, 2])
    def test_not_comparison(self, at):
        d = _three(t=_ts(FIRMS, [1, 2, 3, 4]))
        keys = list(XYZ)
        keys[at] = "t"
        assert forms.gate_bubble(d, keys) == "not_comparison"

    def test_undated_and_year_mismatch(self):
        assert forms.gate_bubble(_size([12000, 7000, 2500, 900], year=None), XYZ) == "undated"
        assert forms.gate_bubble(_size([12000, 7000, 2500, 900], year=2023), XYZ) == "year_mismatch"
        # one year is not always one period
        d = _data(x=dict(SALES, period="2024Q1"), y=dict(MARGIN, period="2024Q1"), z=dict(HEADS, period="2024Q2"))
        assert forms.gate_bubble(d, XYZ) == "year_mismatch"
        d["z"]["period"] = "2024Q1"
        assert forms.gate_bubble(d, XYZ) is None

    def test_everything_the_scatter_gate_asks_of_x_and_y(self):
        same = _data(x=SALES, y=_cmp(FIRMS, [5, 4, 3, 1]), z=HEADS)
        assert forms.gate_bubble(same, XYZ) == forms.gate_scatter(same, ["x", "y"]) == "same_metric"
        dollars = _data(x=SALES, y=_cmp(FIRMS, [12.0, 8.0, 4.5, 3.0], unit="億ドル", metric="Revenue"), z=HEADS)
        assert forms.gate_bubble(dollars, XYZ) == forms.gate_scatter(dollars, ["x", "y"]) == "same_metric"
        flat = _data(x=SALES, y=_cmp(FIRMS, [5, 5, 5, 5], unit="%", metric="営業利益率"), z=HEADS)
        assert forms.gate_bubble(flat, XYZ) == forms.gate_scatter(flat, ["x", "y"]) == "no_spread"
        twice = _data(x=_cmp(FIRMS + ["A社"], [1200, 800, 450, 300, 1]), y=MARGIN, z=HEADS)
        assert forms.gate_bubble(twice, XYZ) == "duplicate_entity"
        unknown = _data(x=dict(SALES, metric_key=""), y=MARGIN, z=HEADS)
        assert forms.gate_bubble(unknown, XYZ) == "same_metric"

    def test_the_size_is_a_third_measure(self):
        # the x measure again, under its own key or under another name and unit
        assert forms.gate_bubble(_size([1200, 800, 450, 300], unit="億円", metric="売上高"), XYZ) == "same_metric"
        assert forms.gate_bubble(_size([12.0, 8.0, 4.5, 3.0], unit="億ドル", metric="Revenue"), XYZ) == "same_metric"
        assert forms.gate_bubble(_size([125, 80, 150, 55], unit="件", metric="受注件数"), XYZ) == "same_metric"  # ∝ y
        assert forms.gate_bubble(_size([12000, 7000, 2500, 900], metric=""), XYZ) == "same_metric"
        # near, but not, a multiple: a measure of its own
        assert forms.gate_bubble(_size([125, 80, 150, 70], unit="件", metric="受注件数"), XYZ) is None

    @pytest.mark.parametrize("unit, metric", [
        ("%", "海外売上比率"), ("％", "シェア"), ("倍", "PER"), ("pt", "満足度"), ("円/個", "出荷額"),
        ("円", "平均単価"), ("円", "販売価格"), ("万円", "1人当たり売上高"), ("", "生産指数"), ("位", "ランキング"),
        ("億円", "ROE"), ("USD", "Average selling price")])
    def test_a_rate_a_price_or_an_index_is_no_area(self, unit, metric):
        d = _size([12, 7, 25, 9], unit=unit, metric=metric)
        assert forms.gate_bubble(d, XYZ) == "not_additive"
        # as an axis it is as good as any measure
        assert forms.gate_scatter(d, ["x", "z"]) is None

    def test_a_percent_base_unit_is_no_area(self):
        assert forms.gate_bubble(_size([12, 7, 25, 9], unit="人", base="%"), XYZ) == "not_additive"

    @pytest.mark.parametrize("values", [[12000, 7000, 0, 900], [12000, 7000, -5, 900], [0, 0, 0, 1]])
    def test_non_positive_size(self, values):
        assert forms.gate_bubble(_size(values), XYZ) == "non_positive_size"

    def test_a_non_positive_size_outside_the_common_entities_does_not_count(self):
        d = _size([12000, 7000, 2500, 900, -1], labels=FIRMS + ["E社"])
        assert forms.gate_bubble(d, XYZ) is None

    def test_no_spread(self):
        assert forms.gate_bubble(_size([500, 500, 500, 500]), XYZ) == "no_spread"

    def test_mixed_forecast(self):
        def with_forecast(flags):
            return dict(HEADS, sources=[_src(forecast=f) for f in flags])
        d = _data(x=SALES, y=MARGIN, z=with_forecast([False, True, False, False]))
        assert forms.gate_bubble(d, XYZ) == "mixed_forecast" and forms.gate_scatter(d, ["x", "y"]) is None
        every = [_src(forecast=True) for _ in FIRMS]
        d = _data(x=dict(SALES, sources=every), y=dict(MARGIN, sources=every), z=with_forecast([True] * 4))
        assert forms.gate_bubble(d, XYZ) is None                      # three forecasts of one year

    def test_point_count(self):
        def many(n, **kw):
            labs = [f"E{i}" for i in range(n)]
            return _data(x=_cmp(labs, [100 + 7 * i * i for i in range(n)]),
                         y=_cmp(labs, [5 + (i * 3) % 7 for i in range(n)], unit="%", metric="営業利益率"),
                         z=_cmp(labs, [50 + (i * 5) % 11 for i in range(n)], unit="人", metric="従業員数"), **kw)
        assert forms.gate_bubble(many(4), XYZ) is None and forms.gate_bubble(many(12), XYZ) is None
        assert forms.gate_bubble(many(13), XYZ) == "too_many"
        assert forms.gate_scatter(many(13), ["x", "y"]) is None       # the scatter takes 15
        # counted over the entities with all three values
        three = _size([12000, 7000, 2500, None])
        assert forms.gate_bubble(three, XYZ) == "too_few_common" and forms.gate_scatter(three, ["x", "y"]) is None
        other = _size([12000, 7000, 2500, 900], labels=["A社", "B社", "C社", "Z社"])
        assert forms.gate_bubble(other, XYZ) == "too_few_common"
        thirteen = many(13)
        thirteen["z"]["values"][5] = None
        assert forms.gate_bubble(thirteen, XYZ) is None

    def test_totals_and_averages_are_not_entities(self):
        labs = ["A社", "B社", "C社", "合計", "業界平均", "その他"]
        d = _data(x=_cmp(labs, [1200, 800, 450, 2450, 816, 90]),
                  y=_cmp(labs, [12.5, 8.0, 15.0, 11.0, 11.8, 4.0], unit="%", metric="営業利益率"),
                  z=_cmp(labs, [12000, 7000, 2500, 21500, 7166, 800], unit="人", metric="従業員数"))
        assert forms.gate_bubble(d, XYZ) == "too_few_common"
        d = _data(x=_cmp(labs + ["D社"], [1200, 800, 450, 2450, 816, 90, 300]),
                  y=_cmp(labs + ["D社"], [12.5, 8.0, 15.0, 11.0, 11.8, 4.0, 5.5], unit="%", metric="営業利益率"),
                  z=_cmp(labs + ["D社"], [12000, 7000, 2500, 21500, 7166, -1, 900], unit="人", metric="従業員数"))
        assert forms.gate_bubble(d, XYZ) is None                      # (その他 with its −1 is no entity)

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), True, "900", None])
    def test_nan_and_infinity_are_not_numbers(self, bad):
        assert forms.gate_bubble(_size([12000, 7000, 2500, bad]), XYZ) == "too_few_common"
        five = FIRMS + ["E社"]
        d = _data(x=_cmp(five, [1200, 800, 450, 300, bad]),
                  y=_cmp(five, [12.5, 8.0, 15.0, 5.5, 7.0], unit="%", metric="営業利益率"),
                  z=_cmp(five, [12000, 7000, 2500, 900, 100], unit="人", metric="従業員数"))
        assert forms.gate_bubble(d, XYZ) is None                      # E社 is simply not drawn

    def test_totality(self):
        d = _three()
        for data, keys in ((None, XYZ), ({}, XYZ), (d, None), (d, "xyz"), (d, ["x", "y", "nope"]), (d, [1, 2, 3]),
                           ({"x": 1, "y": 2, "z": 3}, XYZ)):
            assert forms.gate_bubble(data, keys) == "unresolved"
        broken = _three()
        broken["z"]["sources"] = "?"
        broken["z"]["basis"] = 3
        assert forms.gate_bubble(broken, XYZ) is None
        broken["z"]["unit"] = ["人"]
        assert isinstance(forms.gate_bubble(broken, XYZ), (str, type(None)))


# ----------------------------------------------------------------------
# rank gate
# ----------------------------------------------------------------------

class TestRankGate:
    def test_the_order_changes(self):
        assert forms.gate_rank(_makers(), ABCD) is None
        assert forms.gate_rank(_makers(), ["a", "b", "c"]) is None
        assert forms.RANK_SERIES == (3, 8) and forms.RANK_PERIODS == (3, 24)
        assert forms._GATES["rank"] is forms.gate_rank

    def test_series_count(self):
        table = {f"E{i}": [10 * i + 1, 10 * i + 2, 10 * (9 - i)] for i in range(1, 10)}
        d = _makers(table, labels=YEARS[:3])
        keys = list("abcdefghi")
        assert forms.gate_rank(d, keys[:8]) is None and forms.gate_rank(d, keys[:3]) is None
        assert forms.gate_rank(d, keys) == forms.gate_rank(d, keys[:2]) == forms.gate_rank(d, ["a"]) == "series_count"

    def test_the_ridge_conditions(self):
        d = _makers()
        assert forms.gate_rank(_data(x=SALES, **_maker_series()), ["a", "b", "x"]) == "not_time"
        quarters = ["2023Q1", "2023Q2", "2023Q3", "2023Q4"]
        assert forms.gate_rank(_makers(labels=quarters), ABCD) is None
        both = _data(**_maker_series(), **_maker_series(labels=quarters, prefix="q"))
        assert forms.gate_rank(both, ["b", "c", "qa"]) == "mixed_gran"
        assert forms.gate_rank(_makers(metric=""), ABCD) == "metric_unknown"
        mixed = _makers()
        mixed["d"]["metric_key"] = "生産台数"
        assert forms.gate_rank(mixed, ABCD) == "metric_mixed"
        mixed = _makers()
        mixed["d"]["unit"] = "千台"
        assert forms.gate_rank(mixed, ABCD) == "unit_mixed"
        twice = _makers()
        twice["d"]["entity"] = "A社"
        assert forms.gate_rank(twice, ABCD) == "duplicate_entity"
        assert forms.gate_rank(_makers({k: v[:2] for k, v in SHIPPED.items()}, labels=YEARS[:2]), ABCD) == \
            "too_few_periods"
        fiscal = _makers()
        fiscal["a"]["fiscal"] = [True] * 4
        assert forms.gate_rank(fiscal, ABCD) == "fiscal_mixed"
        for s in fiscal.values():
            if isinstance(s, dict) and "fiscal" in s:
                s["fiscal"] = [True] * 4
        assert forms.gate_rank(fiscal, ABCD) is None

    @pytest.mark.parametrize("hole", [0, 1, 3])
    def test_every_series_needs_every_period(self, hole):
        d = _makers()
        d["c"]["values"][hole] = None
        assert forms.gate_rank(d, ABCD) == "has_gap"
        assert forms.gate_ridge(d, ABCD) is None or hole == 1          # (bands may start late; a rank may not)

    def test_a_period_nobody_has_is_a_gap_too(self):
        d = _makers(labels=["2010", "2015", "2025", "2030"])           # a five-yearly statistic without 2020
        assert forms.gate_rank(d, ABCD) == "has_gap"
        assert forms.gate_rank(_makers(labels=["2010", "2015", "2020", "2025"]), ABCD) is None

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), "96", True])
    def test_nan_and_infinity_are_not_numbers(self, bad):
        d = _makers()
        d["c"]["values"][3] = bad
        assert forms.gate_rank(d, ABCD) == "has_gap"

    @pytest.mark.parametrize("entity", ["合計", "業界平均", "その他", "上位3社", "主要5社", "市場全体"])
    def test_aggregate_row(self, entity):
        d = _makers()
        d["a"]["entity"] = entity
        assert forms.gate_rank(d, ABCD) == "aggregate_row"

    def test_values_that_are_ranks_already(self):
        assert forms.gate_rank(_makers(unit="位", base="位"), ABCD) == "already_rank"
        assert forms.gate_rank(_makers(metric="販売ランキング"), ABCD) == "already_rank"
        assert forms.gate_rank(_makers(metric="顧客満足度順位", unit=""), ABCD) == "already_rank"

    def test_axis_length(self):
        def months(n):
            labs = [f"{2022 + i // 12}-{i % 12 + 1:02d}" for i in range(n)]
            return _makers({"A社": [100 + i for i in range(n)], "B社": [130 - i for i in range(n)],
                            "C社": [50] * n}, labels=labs)
        assert forms.gate_rank(months(24), ["a", "b", "c"]) is None
        assert forms.gate_rank(months(25), ["a", "b", "c"]) == "axis_too_long"
        assert forms.gate_rank(months(3), ["a", "b", "c"]) == "no_rank_change"

    def test_no_rank_change(self):
        still = {"A社": [120, 130, 125, 140], "B社": [80, 95, 110, 130], "C社": [40, 45, 60, 70]}
        assert forms.gate_rank(_makers(still), ["a", "b", "c"]) == "no_rank_change"
        # values meeting once is a change of rank (1, 2, 3 → 1, 1, 3)
        still["B社"][3] = 140
        assert forms.gate_rank(_makers(still), ["a", "b", "c"]) is None
        # …a tie that never moves is not
        tied = {"A社": [120, 130, 125, 140], "B社": [120, 130, 125, 140], "C社": [40, 45, 60, 70]}
        assert forms.gate_rank(_makers(tied), ["a", "b", "c"]) == "no_rank_change"

    def test_negative_values_and_percent_are_fine(self):
        d = _makers({"A社": [-5.0, 2.0, 3.5], "B社": [1.0, -2.0, 4.0], "C社": [0.5, 0.5, -1.0]},
                    labels=YEARS[:3], unit="%", base="%", metric="営業利益率")
        assert forms.gate_rank(d, ["a", "b", "c"]) is None

    def test_totality(self):
        d = _makers()
        for data, keys in ((None, ABCD), ({}, ABCD), (d, None), (d, "abc"), (d, ["a", "b", "nope"]),
                           ({"a": 1, "b": 2, "c": 3}, ["a", "b", "c"])):
            assert forms.gate_rank(data, keys) == "unresolved"
        broken = _makers()
        broken["a"]["fiscal"] = None
        broken["b"]["sources"] = 7
        broken["c"]["entity"] = None
        assert isinstance(forms.gate_rank(broken, ABCD), (str, type(None)))
        broken["L_a"] = [2021, None, {}, "2024"]
        assert forms.gate_rank(broken, ABCD) == "not_time"


class TestRanks:
    @pytest.mark.parametrize("values, ranks", [
        ([120, 80, 90, 40], [1, 3, 2, 4]),
        ([5, 5, 3], [1, 1, 3]),                                       # equal values share the better rank
        ([3, 5, 5], [3, 1, 1]),
        ([7, 7, 7], [1, 1, 1]),
        ([1, 2, 2, 3, 3, 3], [6, 4, 4, 1, 1, 1]),
        ([-1.5, -0.5, 0.0], [3, 2, 1]),                               # by size, not by magnitude
        ([0.1 + 0.2, 0.3], [1, 1]),                                   # float noise is no difference
        ([1.2345, 1.2344, 1.2346], [2, 3, 1]),                        # compared at 4 decimals…
        ([1.234561, 1.234562, 1.0], [1, 1, 3]),                       # …beyond them: one rank
        ([2.0], [1]), ([], []),
    ])
    def test_rank_by_size(self, values, ranks):
        assert forms.rank_by_size(values) == ranks


# ----------------------------------------------------------------------
# hints and counts
# ----------------------------------------------------------------------

class TestHints:
    def _d(self):
        return _three(old=_cmp(FIRMS, [9, 7, 3, 2], unit="人", metric="従業員数", year=2023),
                      profit=_cmp(FIRMS, [150, 64, 60, 20], metric="営業利益"), **_maker_series())

    def test_bubble_sizes(self):
        d = self._d()
        sizes = forms.bubble_sizes(d)
        # per scatter pair, the series that may be its area (営業利益率 is a %: never)
        assert sizes == {("x", "y"): ["z", "profit"], ("x", "z"): ["profit"], ("x", "profit"): ["z"],
                         ("y", "z"): ["x", "profit"], ("y", "profit"): ["x", "z"], ("z", "profit"): ["x"]}
        assert set(sizes) <= set(forms.scatter_pairs(d))
        for (a, b), fit in sizes.items():
            for k in fit:
                assert forms.gate_bubble(d, [a, b, k]) is None and forms.gate_bubble(d, [b, a, k]) is None
        hints = forms.drawable_forms(d)
        assert hints["x"] == {"forms": ["bar", "hbar", "scatter", "bubble"] + STACKED,
                              "scatter_with": ["y", "z", "profit"], "bubble_size": ["z", "profit"]}
        assert hints["y"]["bubble_size"] == ["z", "profit", "x"]
        # no partner of the same year: no scatter, no bubble
        assert hints["old"] == {"forms": ["bar", "hbar"] + STACKED}

    def test_a_series_without_a_size_lists_no_bubble(self):
        d = _data(x=SALES, y=MARGIN)
        assert all("bubble" not in h["forms"] and "bubble_size" not in h for h in forms.drawable_forms(d).values())
        assert forms.bubble_sizes(d) == {} and forms.candidate_counts(d)["bubble"] == 0
        # a % is an axis, never an area
        rates = _data(x=SALES, y=MARGIN, z=_cmp(FIRMS, [30, 55, 20, 41], unit="%", metric="海外売上比率"))
        assert forms.candidate_counts(rates) == dict(ZERO, scatter=3, bubble=1)
        assert forms.bubble_sizes(rates) == {("y", "z"): ["x"]}

    def test_sizes_are_limited_to_the_listed_series_and_to_five(self):
        d = self._d()
        hints = forms.drawable_forms(d, ["x", "y", "profit"])
        assert hints["x"]["bubble_size"] == ["profit"] and hints["y"]["bubble_size"] == ["profit", "x"]
        assert "bubble" not in forms.drawable_forms(d, ["x", "y"])["x"]["forms"]
        many = _data(x=SALES, y=MARGIN, **{f"m{i}": _cmp(FIRMS, [i + 3, 2 * i + 1, 9 - i, 4 + i * i], unit="件",
                                                         metric=f"指標{i}") for i in range(7)})
        hints = forms.drawable_forms(many)
        assert len(hints["x"]["bubble_size"]) == forms.BUBBLE_SIZES_MAX == 5
        assert hints["x"]["bubble_size"] == [f"m{i}" for i in range(5)]

    def test_rank_shares_the_ridge_group(self):
        d = self._d()
        assert forms.rank_groups(d) == forms.ridge_groups(d) == [ABCD]
        hints = forms.drawable_forms(d)
        assert hints["a"] == {"forms": ["line_xy", "bar", "ridge", "heatmap", "rank"] + STACKED,
                              "ridge_group": "r1"}
        # only the listed members count: three whose order never changes
        assert forms.gate_rank(d, ["a", "c", "d"]) == "no_rank_change"
        assert "rank" not in forms.drawable_forms(d, ["a", "c", "d"])["a"]["forms"]
        # the order never changes: bands or a grid, no rank chart
        still = _makers({"A社": [120, 130, 125, 140], "B社": [80, 95, 110, 130], "C社": [40, 45, 60, 70]})
        assert forms.rank_groups(still) == [] and forms.ridge_groups(still) == [["a", "b", "c"]]
        assert all("rank" not in h["forms"] and "ridge" in h["forms"] for h in forms.drawable_forms(still).values())

    def test_larger_groups_get_no_hint(self):
        table = {f"E{i}": [10 * i + 1, 10 * i + 2, 10 * (9 - i)] for i in range(1, 10)}
        nine = _makers(table, labels=YEARS[:3])
        assert forms.ridge_groups(nine) == [list("abcdefghi")] and forms.rank_groups(nine) == []
        assert all("rank" not in h["forms"] for h in forms.drawable_forms(nine).values())
        eight = _makers(dict(list(table.items())[:8]), labels=YEARS[:3])
        assert forms.rank_groups(eight) == [list("abcdefgh")]

    def test_a_total_among_the_members_is_left_out(self):
        table = dict(SHIPPED, 合計=[330, 350, 379, 408])
        d = _makers(table)
        assert forms.ridge_groups(d) == [list("abcde")] and forms.rank_groups(d) == [ABCD]
        hints = forms.drawable_forms(d)
        assert "rank" in hints["a"]["forms"] and "rank" not in hints["e"]["forms"]
        assert forms.gate_rank(d, list("abcde")) == "aggregate_row"

    def test_candidate_counts(self):
        d = self._d()
        assert forms.candidate_counts(d) == dict(ZERO, ridge=1, heatmap=1, scatter=6, bubble=6, rank=1)
        assert chart_census.census_stage1(d) == forms.candidate_counts(d)
        assert forms.candidate_counts({}) == ZERO and list(forms.candidate_counts({})) == list(ZERO)
        assert set(ZERO) == set(NEW_FORMS)
        # the older, loose census is as it was
        assert chart_census.SHAPES == ("donut", "donut_part", "ridge", "slope", "quarterly", "scatter", "heatmap")
        assert set(chart_census.census_chapter(d)) == set(chart_census.SHAPES)


# ----------------------------------------------------------------------
# the final form
# ----------------------------------------------------------------------

class TestChooseForm:
    def _d(self):
        still = {"E社": [120, 130, 125, 140], "F社": [80, 95, 110, 130], "G社": [40, 45, 60, 70]}
        quarters = {"H社": [5, 6, 4], "I社": [5, 5, 5], "J社": [1, 2, 3]}
        nine = {f"N{i}": [10 * i + 1, 10 * i + 2, 10 * (9 - i)] for i in range(1, 10)}
        return _three(rate=_cmp(FIRMS, [30, 55, 20, 41], unit="%", metric="海外売上比率"),
                      x2=_cmp(FIRMS, [5, 4, 3, 1]),
                      flat=_cmp(FIRMS, [5, 5, 5, 5], unit="%", metric="営業利益率"),
                      zero=_cmp(FIRMS, [5, 0, 3, 1], unit="人", metric="採用数"),
                      short=_units(YEARS[:2], [1, 2], "K社"), total=_units(YEARS, [330, 350, 379, 408], "合計"),
                      other=_units(YEARS, [9, 8, 7, 6], "L社", metric="利益", unit="億円", base="円"),
                      **_maker_series(),
                      **_maker_series(still, prefix="s", metric="生産量"),
                      **_maker_series(quarters, ["2023Q1", "2023Q2", "2023Q3"], prefix="q", metric="受注"),
                      **_maker_series(nine, YEARS[:3], prefix="n", metric="在庫"))

    NINE = [f"n{c}" for c in "abcdefghi"]

    @pytest.mark.parametrize("requested, keys, expected", [
        # a requested form whose gate passes is never replaced
        ("bubble", XYZ, ("bubble", None, None)),
        ("bubble", ["y", "x", "z"], ("bubble", None, None)),
        ("rank", ABCD, ("rank", None, None)),
        ("rank", ["a", "b", "c"], ("rank", None, None)),
        ("rank", ["qa", "qb", "qc"], ("rank", None, None)),
        ("rank", NINE[:8], ("rank", None, None)),
        # bubble: without a size that fits, the scatter of its pair
        ("bubble", ["x", "y", "rate"], ("scatter", "bubble_unfit:not_additive", None)),
        ("bubble", ["x", "y", "zero"], ("scatter", "bubble_unfit:non_positive_size", None)),
        ("bubble", ["x", "y", "x2"], ("scatter", "bubble_unfit:same_metric", None)),
        ("bubble", ["x", "y", "a"], ("scatter", "bubble_unfit:not_comparison", None)),
        ("bubble", ["x", "y"], ("scatter", "bubble_unfit:series_count", None)),
        # …and when the pair is no scatter either, nothing
        ("bubble", ["x", "x2", "z"], ("bubble", None, "same_metric")),
        ("bubble", ["x", "flat", "z"], ("bubble", None, "no_spread")),
        ("bubble", ["x", "a", "z"], ("bubble", None, "not_comparison")),
        ("bubble", ["x"], ("bubble", None, "series_count")),
        ("bubble", ["x", "y", "z", "rate"], ("bubble", None, "series_count")),   # which one is the size?
        # rank: the line these series can be drawn as
        ("rank", ["sa", "sb", "sc"], ("line_xy", "rank_unfit:no_rank_change", None)),
        ("rank", ["a", "b"], ("line_xy", "rank_unfit:series_count", None)),
        ("rank", ["a"], ("line_xy", "rank_unfit:series_count", None)),
        ("rank", ["a", "b", "total"], ("line_xy", "rank_unfit:aggregate_row", None)),
        ("rank", ["a", "b", "other"], ("line_xy", "rank_unfit:metric_mixed", None)),
        ("rank", ["qa", "qb"], ("line_period", "rank_unfit:series_count", None)),
        ("rank", ["qb", "qc", "qc"], ("line_period", "rank_unfit:duplicate_entity", None)),
        # …no line: nothing
        ("rank", NINE, ("rank", None, "series_count")),               # nine lines cannot be drawn either
        ("rank", ["a", "b", "qa"], ("rank", None, "mixed_gran")),
        ("rank", ["short", "a", "b"], ("line_xy", "rank_unfit:has_gap", None)),
        ("rank", ["x", "y", "z"], ("rank", None, "not_time")),
        ("rank", ["short"], ("rank", None, "series_count")),          # two periods are no line
        # nothing is replaced BY the stage-4 forms
        ("scatter", ["x", "y"], ("scatter", None, None)),
        ("bar", ["x", "y"], ("scatter", "two_measures", None)),      # the stage-2 rule, unchanged
        ("bar", XYZ, ("bar", None, None)),
        ("stacked_bar", XYZ, ("stacked_bar", None, None)),
        ("line_xy", ABCD, ("line_xy", None, None)),
        ("ridge", ABCD, ("ridge", None, None)),
        ("heatmap", ABCD, ("heatmap", None, None)),
        ("line_xy", NINE, ("heatmap", "many_series", None)),          # the stage-2 rule, unchanged
        # unresolved keys and unknown forms come back unchanged
        ("bubble", ["x", "y", "nope"], ("bubble", None, None)),
        ("rank", ["nope"], ("rank", None, None)),
        ("bump", ABCD, ("bump", None, None)),
    ])
    def test_table(self, requested, keys, expected):
        assert forms.choose_form(requested, keys, self._d()) == expected

    @pytest.mark.parametrize("text", ["B社がA社を逆転", "順位の入れ替わり", "B社が首位"])
    def test_a_crossing_story_does_not_make_a_rank_chart(self, text):
        d = self._d()
        assert forms.choose_form("line_xy", ABCD, d, text=text, emphasis="b") == ("line_xy", None, None)
        assert forms.choose_form("ridge", ABCD, d, text=text, emphasis="b") == ("ridge", None, None)

    def test_malformed_data_never_raises(self):
        for data in (None, {}, {"x": 1}, {"x": {"values": "?"}}):
            assert forms.choose_form("bubble", XYZ, data) == ("bubble", None, None)
            assert forms.choose_form("rank", ABCD, data) == ("rank", None, None)


# ----------------------------------------------------------------------
# resolve + validate: the bubble contract
# ----------------------------------------------------------------------

class TestResolveBubble:
    def test_the_contract(self):
        p = _one(_panel("bubble", *XYZ, title="売上高と営業利益率（2024年）", highlight=["A社"]), _three())
        assert set(p) == BUBBLE_KEYS | PIPELINE_KEYS
        assert p["form"] == "bubble" and p["labels"] == FIRMS
        # the design's example, to the digit
        assert (p["x_title"], p["y_title"], p["x_unit"], p["y_unit"]) == ("売上高 2024", "営業利益率 2024", "億円", "%")
        assert (p["size_title"], p["size_unit"], p["size_range"]) == ("従業員数 2024", "人", [900.0, 12000.0])
        assert p["size_floor"] == pytest.approx(12000 * 9 / 676) and type(p["size_floor"]) is float
        assert p["x_range"] == [174.0, 1326.0] and p["y_range"] == [4.17, 16.33]
        assert p["emphasis"] == "A社" and p["notes"] == [SIZE_NOTE] and p["unit"] == "%"
        assert p["title"] == "売上高と営業利益率（2024年）"
        assert "highlight" not in p and "y_max" not in p
        x, y, z = p["series"]
        for s in (x, y, z):
            assert SERIES_KEYS <= set(s) and s["role"] == "context"
            assert len(s["values"]) == len(s["basis"]) == len(s["sources"]) == 4
            assert all(type(v) is float for v in s["values"])
        assert (x["name"], x["values"], x["basis"]) == ("売上高 2024", [1200.0, 800.0, 450.0, 300.0],
                                                        ["公表", "公表", "公表", "推定"])
        assert (y["name"], y["values"]) == ("営業利益率 2024", [12.5, 8.0, 15.0, 5.5])
        assert (z["name"], z["values"], z["unit"]) == ("従業員数 2024", [12000.0, 7000.0, 2500.0, 900.0], "人")
        assert p["form_requested"] == "bubble" and "form_reason" not in p
        validate([p], style="enhanced", new_forms=True)

    def test_the_order_of_the_series_is_x_y_size(self):
        p = _one(_panel("bubble", "y", "x", "z"), _three())
        assert [s["values_ref"] for s in p["series"]] == ["y", "x", "z"]
        assert (p["x_title"], p["x_unit"], p["y_unit"], p["unit"]) == ("営業利益率 2024", "%", "億円", "億円")
        assert p["x_range"] == [4.17, 16.33] and p["y_range"] == [174.0, 1326.0]

    def test_entities_with_all_three_values_in_the_order_of_x(self):
        d = _data(x=_cmp(["E社", "A社", "B社", "C社", "D社", "F社"], [90, 1200, 800, 450, 300, 70]),
                  y=_cmp(["C社", "A社", "B社", "D社", "F社", "G社"], [15.0, 12.5, 8.0, 5.5, 3.0, 1.0], unit="%",
                         metric="営業利益率"),
                  z=_cmp(["D社", "C社", "B社", "A社", "E社"], [900, 2500, 7000, 12000, 100], unit="人",
                         metric="従業員数", sources=[_src(f"z{i}") for i in range(5)]))
        p = _one(_panel("bubble", *XYZ, labels_ref="L_y"), d)
        assert p["labels"] == FIRMS
        assert [s["values"] for s in p["series"]] == [[1200.0, 800.0, 450.0, 300.0], [12.5, 8.0, 15.0, 5.5],
                                                      [12000.0, 7000.0, 2500.0, 900.0]]
        # every value keeps its own source
        assert [s["evidence_id"] for s in p["series"][2]["sources"]] == ["z3", "z2", "z1", "z0"]
        # E社 (no margin), F社 (no headcount), G社 (a margin only)
        assert p["notes"] == [SIZE_NOTE, "3 つの値がそろわない 3 件は描いていません"]
        assert forms.BUBBLE_DROPPED_NOTE.format(n=3) == p["notes"][1]

    def test_aggregate_rows_are_dropped_and_counted(self):
        labs = FIRMS + ["合計", "業界平均"]
        d = _data(x=_cmp(labs, [1200, 800, 450, 300, 2750, 687]),
                  y=_cmp(labs, [12.5, 8.0, 15.0, 5.5, 10.9, 10.2], unit="%", metric="営業利益率"),
                  z=_cmp(labs, [12000, 7000, 2500, 900, 22400, 5600], unit="人", metric="従業員数"))
        p = _one(_panel("bubble", *XYZ), d)
        assert p["labels"] == FIRMS and p["size_range"] == [900.0, 12000.0]
        assert p["notes"] == [SIZE_NOTE, forms.SCATTER_AGGREGATE_NOTE.format(n=2)]

    @pytest.mark.parametrize("highlight, expected", [(["B社"], "B社"), (["Z社", "C社"], "C社"), (["Z社"], None),
                                                     (None, None), ("D社", "D社"), ([], None)])
    def test_emphasis(self, highlight, expected):
        extra = {} if highlight is None else {"highlight": highlight}
        p = _one(_panel("bubble", *XYZ, **extra), _three())
        assert p["emphasis"] == expected and "highlight" not in p

    @pytest.mark.parametrize("title, shown", [("売上高と利益率（億円）", "売上高と利益率"), ("規模と利益率（人）", "規模と利益率"),
                                              ("規模と利益率（%）", "規模と利益率"), ("3 指標の比較（2024年）", "3 指標の比較（2024年）"),
                                              ("比較（百万円）", "比較（百万円）")])
    def test_the_title_names_no_single_unit(self, title, shown):
        p = _one(_panel("bubble", *XYZ, title=title), _three())
        assert p["title"] == shown
        apply_facts(p, "enhanced")
        assert p["title"] == shown                                   # no unit is appended either

    def test_names_are_the_datas(self):
        p = _panel("bubble", *XYZ)
        p["series"][2]["name"] = "売上高"                              # the LLM's label for the size
        p["series"][0]["role"] = "emphasis"
        p = _one(p, _three())
        assert [s["name"] for s in p["series"]] == ["売上高 2024", "営業利益率 2024", "従業員数 2024"]
        assert p["size_title"] == "従業員数 2024" and all(s["role"] == "context" for s in p["series"])

    @pytest.mark.parametrize("x, x_range", [
        ([1200, 800, 450, 300], [174.0, 1326.0]),                    # 14 % of the span on both sides
        ([1200, 800, 450, 100], [0.0, 1368.0]),                      # near 0: from 0, as the scatter does
        ([-40, 10, 25, 60], [-54.0, 74.0]),                          # negative values
        ([1e-8, 2e-8, 3e-8, 9e-8], [0.0, 1.026e-07]),                # no fixed decimals
        ([1234567.25, 1234568.5, 1234569.75, 1234571.0], [1234570.0, 1234570.0]),
    ])
    def test_ranges(self, x, x_range):
        d = _data(x=_cmp(FIRMS, x), y=MARGIN, z=HEADS)
        valid, rejected = _resolved(_panel("bubble", *XYZ), d)
        if x_range[0] == x_range[1]:
            # six significant digits cannot tell these apart: refused, never a zero-width axis
            assert not valid and "x_range / y_range がありません" in rejected[0][1]
            return
        assert valid[0]["x_range"] == x_range
        lo, hi = valid[0]["x_range"]
        assert lo <= min(x) and hi >= max(x)

    def test_sizes_over_four_orders_of_magnitude(self):
        p = _one(_panel("bubble", *XYZ), _size([1250000, 125, 0.5, 31000]))
        assert p["size_range"] == [0.5, 1250000.0] and p["series"][2]["values"] == [1250000.0, 125.0, 0.5, 31000.0]
        assert p["notes"] == [SIZE_NOTE, forms.BUBBLE_FLOOR_NOTE]

    def test_a_size_without_a_unit_is_no_area(self):
        p = _one(_panel("bubble", *XYZ), _size([12000, 7000, 2500, 900], unit="", metric="店舗"))
        assert (p["form"], p["form_reason"]) == ("scatter", "bubble_unfit:not_additive")
        assert forms.bubble_size_note("従業員数 2024", "人") == SIZE_NOTE == forms.BUBBLE_SIZE_NOTE.format(
            title="従業員数 2024", unit="人")
        assert forms.bubble_size_note("店舗 2024", "") == "円の面積＝店舗 2024"

    def test_limits(self):
        def many(n):
            labs = [f"とても長い会社名のホールディングス{i}" for i in range(n)]
            return _data(x=_cmp(labs, [100 + 7 * i * i for i in range(n)]),
                         y=_cmp(labs, [5 - (i * 3) % 7 for i in range(n)], unit="%", metric="営業利益率"),
                         z=_cmp(labs, [50 + (i * 5) % 11 for i in range(n)], unit="人", metric="従業員数",
                                basis=["推定"] * n))
        assert len(_one(_panel("bubble", *XYZ), many(12))["labels"]) == 12
        assert len(_one(_panel("bubble", *XYZ), many(4))["labels"]) == 4
        # 13: no bubble; the pair is still a scatter of 13 points
        p = _one(_panel("bubble", *XYZ), many(13))
        assert (p["form"], p["form_reason"], len(p["labels"])) == ("scatter", "bubble_unfit:too_many", 13)

    def test_the_fallback_drops_the_size_and_says_so(self):
        d = _three(rate=_cmp(FIRMS, [30, 55, 20, 41], unit="%", metric="海外売上比率"))
        p = _one(_panel("bubble", "x", "y", "rate", highlight=["B社"]), d)
        assert (p["form"], p["form_requested"], p["form_reason"]) == ("scatter", "bubble", "bubble_unfit:not_additive")
        assert [s["values_ref"] for s in p["series"]] == ["x", "y"]
        # exactly the scatter panel of that pair: no size, no size note, the scatter's ranges
        want = _one(_panel("scatter", "x", "y", highlight=["B社"]), d)
        for key in ("form_requested", "form_reason"):
            p.pop(key, None), want.pop(key, None)
        assert p == want and not any(k.startswith("size_") for k in p) and p["notes"] == []
        assert p["x_range"] == [228.0, 1272.0] and p["emphasis"] == "B社"

    def test_gate_failures_are_rejected_with_the_code(self):
        d = _three(x2=_cmp(FIRMS, [5, 4, 3, 1]), flat=_cmp(FIRMS, [5, 5, 5, 5], unit="%", metric="営業利益率"))
        assert _reason(_panel("bubble", "x", "x2", "z"), d) == "p1: bubble の条件を満たしません（same_metric）"
        assert _reason(_panel("bubble", "x", "flat", "z"), d) == "p1: bubble の条件を満たしません（no_spread）"
        assert _reason(_panel("bubble", "x", "y", "z", "x2"), d) == "p1: bubble の条件を満たしません（series_count）"
        assert "values_ref 'nope'" in _reason(_panel("bubble", "x", "y", "nope"), d)

    def test_the_same_bubble_twice_is_one_panel(self):
        valid, rejected = validate_panels([_panel("bubble", *XYZ), _panel("bubble", *XYZ, pid="p2"),
                                           _panel("scatter", "x", "y", pid="p3")], _three(), style="enhanced",
                                          new_forms=True)
        assert [p["id"] for p in valid] == ["p1", "p3"] and "重複" in rejected[0][1]

    def test_validate_structure(self):
        base = _one(_panel("bubble", *XYZ, highlight=["A社"]), _three())

        def broken(change):
            p = json.loads(json.dumps(base))
            change(p)
            with pytest.raises(SpecError) as e:
                validate([p], style="enhanced", new_forms=True)
            return str(e.value)
        validate([json.loads(json.dumps(base))], style="enhanced", new_forms=True)
        assert "系列は 3 本です（2）" in broken(lambda p: p["series"].pop())
        assert "notes がありません" in broken(lambda p: p.pop("notes"))
        assert "円の面積の注記がありません" in broken(lambda p: p["notes"].clear())
        assert "円の面積の注記がありません" in broken(lambda p: p["notes"].insert(0, "x"))
        assert "正の数だけ" in broken(lambda p: p["series"][2]["values"].__setitem__(1, 0.0))
        assert "正の数だけ" in broken(lambda p: p["series"][2]["values"].__setitem__(1, -3.0))
        assert "値は数値だけです" in broken(lambda p: p["series"][2]["values"].__setitem__(1, None))
        assert "値は数値だけです" in broken(lambda p: p["series"][0]["values"].__setitem__(0, float("nan")))
        assert "値は数値だけです" in broken(lambda p: p["series"][1]["values"].__setitem__(0, float("inf")))
        assert "長さが不一致" in broken(lambda p: p["series"][2]["basis"].pop())
        assert "長さが不一致" in broken(lambda p: p["series"][1]["sources"].pop())
        assert "長さが不一致" in broken(lambda p: p["labels"].pop())
        assert "名前・単位がありません" in broken(lambda p: p.pop("size_title"))
        assert "名前・単位がありません" in broken(lambda p: p.__setitem__("size_unit", None))
        assert "x_range / y_range" in broken(lambda p: p.__setitem__("x_range", [5.0, 5.0]))
        assert "x_range / y_range" in broken(lambda p: p.pop("y_range"))
        assert "size_range" in broken(lambda p: p.pop("size_range"))
        assert "size_range" in broken(lambda p: p.__setitem__("size_range", [1.0, 12000.0]))   # an invented size
        assert "size_range" in broken(lambda p: p.__setitem__("size_range", [900.0, 20000.0]))
        assert "emphasis がラベルにありません" in broken(lambda p: p.__setitem__("emphasis", "Z社"))
        assert "role が不正です" in broken(lambda p: p["series"][2].__setitem__("role", "size"))

        def three_rows(p):
            p["labels"].pop()
            for s in p["series"]:
                for k in ("values", "basis", "sources"):
                    s[k].pop()
            p["size_range"] = [2500.0, 12000.0]
        assert "項目は 4〜12 個です（3）" in broken(three_rows)

        def twice(p):
            p["labels"][1] = "A社"
        assert "項目は 4〜12 個です（4）" in broken(twice)

    @pytest.mark.parametrize("kw", [{"style": "enhanced"}, {"style": "classic", "new_forms": True},
                                    {"style": "classic"}, {}])
    def test_off_and_classic_know_no_bubble(self, kw):
        valid, rejected = validate_panels([_panel("bubble", *XYZ)], _three(), **kw)
        assert not valid and len(rejected) == 1


# ----------------------------------------------------------------------
# resolve + validate: the rank contract
# ----------------------------------------------------------------------

def _rank_panel(*keys, **extra):
    extra.setdefault("title", "出荷台数（万台）")
    return _panel("rank", *(keys or ABCD), **extra)


class TestResolveRank:
    def test_the_contract(self):
        d = _makers()
        d["a"]["basis"] = ["公表", "公表", "公表", "推定"]
        p = _one(_rank_panel(emphasis="b"), d)
        assert set(p) == RANK_KEYS | PIPELINE_KEYS
        assert p["form"] == "rank" and p["labels"] == YEARS and p["x"] == [2021.0, 2022.0, 2023.0, 2024.0]
        assert (p["n"], p["decimals"], p["unit"], p["title"]) == (4, 0, "万台", "出荷台数（万台）")
        assert type(p["n"]) is int and type(p["decimals"]) is int
        assert p["notes"] == [RANK_NOTE.format(n=4)] == [forms.RANK_NOTE.format(n=4)]
        # the design's example: ordered by the rank in the last period
        assert [(s["values_ref"], s["role"], s["values"], s["ranks"]) for s in p["series"]] == [
            ("b", "emphasis", [80.0, 95.0, 110.0, 130.0], [3, 2, 2, 1]),
            ("a", "context", [120.0, 118.0, 115.0, 112.0], [1, 1, 1, 2]),
            ("c", "context", [90.0, 92.0, 94.0, 96.0], [2, 3, 3, 3]),
            ("d", "context", [40.0, 45.0, 60.0, 70.0], [4, 4, 4, 4])]
        for s in p["series"]:
            assert SERIES_KEYS | {"ranks"} <= set(s)
            assert len(s["values"]) == len(s["ranks"]) == len(s["basis"]) == len(s["sources"]) == 4
            assert all(type(v) is float for v in s["values"]) and all(type(r) is int for r in s["ranks"])
        assert p["series"][1]["basis"] == ["公表", "公表", "公表", "推定"]
        assert p["form_requested"] == "rank" and "form_reason" not in p and "y_range" not in p
        validate([p], style="enhanced", new_forms=True)

    def test_ranks_are_what_the_values_say_in_every_period(self):
        p = _one(_rank_panel(), _makers())
        by = {s["values_ref"]: s for s in p["series"]}
        for j, year in enumerate(YEARS):
            order = sorted(ABCD, key=lambda k: -by[k]["values"][j])
            assert [by[k]["ranks"][j] for k in order] == [1, 2, 3, 4], year
        assert all(sorted(s["ranks"][j] for s in p["series"]) == [1, 2, 3, 4] for j in range(4))

    def test_ties_share_the_better_rank_and_the_chart_says_so(self):
        table = {"A社": [100, 90, 80], "B社": [100, 95, 80], "C社": [50, 95, 80], "D社": [10, 20, 30]}
        p = _one(_rank_panel(), _makers(table, labels=YEARS[:3]))
        assert p["notes"] == [RANK_NOTE.format(n=4), TIE_NOTE] and forms.RANK_TIE_NOTE == TIE_NOTE
        by = {s["values_ref"]: s["ranks"] for s in p["series"]}
        assert by == {"a": [1, 3, 1], "b": [1, 1, 1], "c": [3, 1, 1], "d": [4, 4, 4]}      # 1, 1, 3 — never 1, 2, 3
        # a three-way tie in the last period: who was ahead at the start, then the panel's order
        assert [s["values_ref"] for s in p["series"]] == ["a", "b", "c", "d"]
        q = _one(_rank_panel("d", "c", "b", "a"), _makers(table, labels=YEARS[:3]))
        assert [s["values_ref"] for s in q["series"]] == ["b", "a", "c", "d"]

    def test_no_tie_no_tie_note(self):
        assert TIE_NOTE not in _one(_rank_panel(), _makers())["notes"]

    def test_series_are_reindexed_onto_one_axis(self):
        d = _makers()
        d["L_c"] = list(reversed(YEARS))                              # its own label array, another order
        d["c"]["values"] = list(reversed(d["c"]["values"]))
        d["c"]["sources"] = [_src(f"c{y}") for y in d["L_c"]]
        p = _one(_rank_panel(labels_ref="L_c"), d)
        c = next(s for s in p["series"] if s["values_ref"] == "c")
        assert p["labels"] == YEARS and c["values"] == [90.0, 92.0, 94.0, 96.0] and c["ranks"] == [2, 3, 3, 3]
        assert [s["evidence_id"] for s in c["sources"]] == ["c2021", "c2022", "c2023", "c2024"]

    def test_sub_year_periods_and_the_fiscal_note(self):
        labs = ["2023Q3", "2023Q4", "2024Q1", "2024Q2"]
        d = _makers(labels=labs, fiscal=[True] * 4)
        p = _one(_rank_panel(), d)
        assert p["labels"] == labs and p["x"] == [2023.5, 2023.75, 2024.0, 2024.25]
        assert p["notes"] == [RANK_NOTE.format(n=4), forms.FISCAL_NOTE]             # the rank note comes first

    def test_decimals_come_from_the_data(self):
        table = {"A社": [1.25, 2.5, 3.0], "B社": [2.0, 2.0, 2.0], "C社": [3.5, 1.0, 0.5]}
        p = _one(_rank_panel("a", "b", "c"), _makers(table, labels=YEARS[:3]))
        assert p["decimals"] == 2 and p["n"] == 3 and p["notes"][0] == RANK_NOTE.format(n=3)
        assert [s["ranks"] for s in p["series"]] == [[3, 1, 1], [2, 2, 2], [1, 3, 3]]

    def test_limits(self):
        table = {f"とても長い名前の製造会社{i}": [10 * i + 1, 10 * i + 2, 10 * (9 - i)] for i in range(1, 9)}
        p = _one(_rank_panel(*"abcdefgh"), _makers(table, labels=YEARS[:3]))
        assert p["n"] == 8 and len(p["series"]) == 8 and len(p["labels"]) == 3
        assert [s["ranks"][-1] for s in p["series"]] == list(range(1, 9))
        assert [s["ranks"][0] for s in p["series"]] == list(range(8, 0, -1))        # every line crosses
        labs = [f"{2022 + i // 12}-{i % 12 + 1:02d}" for i in range(24)]
        table = {"A社": [100 + i for i in range(24)], "B社": [130 - i for i in range(24)], "C社": [112.5] * 24}
        p = _one(_rank_panel("a", "b", "c"), _makers(table, labels=labs))
        assert len(p["labels"]) == len(p["x"]) == 24 and p["decimals"] == 1
        assert [s["ranks"][0] for s in p["series"]] == [3, 2, 1] and [s["ranks"][-1] for s in p["series"]] == [1, 2, 3]

    def test_forecast_and_basis_stay_on_the_values(self):
        d = _makers()
        d["b"]["sources"] = [_src("b", forecast=(i == 3)) for i in range(4)]
        d["b"]["basis"] = ["公表", "二次", "公表", "推定"]
        p = _one(_rank_panel(), d)
        b = p["series"][0]
        assert b["values_ref"] == "b" and b["basis"] == ["公表", "二次", "公表", "推定"]
        assert [s["forecast"] for s in b["sources"]] == [False, False, False, True]

    def test_fallbacks_are_recorded(self):
        still = _makers({"A社": [120, 130, 125, 140], "B社": [80, 95, 110, 130], "C社": [40, 45, 60, 70]})
        for key in ("b", "c"):                                        # one label array: a line_xy as it is drawn today
            still[key]["labels_ref"] = "L_a"
        p = _one(_rank_panel("a", "b", "c"), still)
        assert (p["form"], p["form_requested"], p["form_reason"]) == ("line_xy", "rank", "rank_unfit:no_rank_change")
        assert "ranks" not in p["series"][0] and "n" not in p and "notes" not in p
        assert p["series"][0]["values"][0] == {"x": 2021.0, "y": 120.0}
        q = _makers({"A社": [5, 6, 4], "B社": [1, 2, 3]}, labels=["2023Q1", "2023Q2", "2023Q3"])
        p = _one(_rank_panel("a", "b"), q)
        assert (p["form"], p["form_reason"]) == ("line_period", "rank_unfit:series_count")

    def test_rejections(self):
        d = _makers()
        nine = _makers({f"E{i}": [10 * i + 1, 10 * i + 2, 10 * (9 - i)] for i in range(1, 10)}, labels=YEARS[:3])
        assert _reason(_rank_panel(*"abcdefghi"), nine) == "p1: rank の条件を満たしません（series_count）"
        assert _reason(_rank_panel("a", "b", "x"), _data(x=SALES, **_maker_series())) \
            == "p1: rank の条件を満たしません（not_time）"
        # a gap: a line may show it, and the record says why no rank chart was drawn
        d["c"]["values"][1] = None
        p = _one(_rank_panel(), d)
        assert (p["form"], p["form_reason"]) == ("line_xy", "rank_unfit:has_gap")
        assert len(next(s for s in p["series"] if s["values_ref"] == "c")["values"]) == 3    # nothing filled in
        # …and when the line cannot be drawn either, the rejection names both steps
        d["L_c"] = ["2019", "2020", "2021", "2022"]
        valid, rejected = _resolved(_rank_panel(), d)
        assert not valid and rejected[0][1].startswith("rank→line_xy（rank_unfit:has_gap）: ")

    def test_validate_structure(self):
        base = _one(_rank_panel(emphasis="b"), _makers())

        def broken(change):
            p = json.loads(json.dumps(base))
            change(p)
            with pytest.raises(SpecError) as e:
                validate([p], style="enhanced", new_forms=True)
            return str(e.value)
        validate([json.loads(json.dumps(base))], style="enhanced", new_forms=True)
        assert "系列は 3〜8 本です（2）" in broken(lambda p: p.__setitem__("series", p["series"][:2]))
        assert "notes がありません" in broken(lambda p: p.pop("notes"))
        assert "順位の注記がありません" in broken(lambda p: p["notes"].pop(0))
        assert "順位の注記がありません" in broken(lambda p: p["notes"].__setitem__(0, RANK_NOTE.format(n=5)))
        assert "n が系列数と一致しません" in broken(lambda p: p.__setitem__("n", 5))
        assert "n が系列数と一致しません" in broken(lambda p: p.pop("n"))
        assert "decimals がありません" in broken(lambda p: p.__setitem__("decimals", 5))
        assert "decimals がありません" in broken(lambda p: p.__setitem__("decimals", -1))
        assert "時間軸が必要です" in broken(lambda p: p.pop("x"))
        assert "時間軸が必要です" in broken(lambda p: p["x"].pop())
        assert "空白は描けません" in broken(lambda p: p["series"][2]["values"].__setitem__(1, None))
        assert "空白は描けません" in broken(lambda p: p["series"][2]["values"].__setitem__(1, float("nan")))
        assert "長さが不一致" in broken(lambda p: p["series"][0]["sources"].pop())
        # the ranks are the values' ranks, nothing else
        assert "ranks が値の順位と一致しません" in broken(lambda p: p["series"][0].pop("ranks"))
        assert "ranks が値の順位と一致しません" in broken(lambda p: p["series"][0]["ranks"].__setitem__(3, 2))
        assert "ranks が値の順位と一致しません" in broken(lambda p: p["series"][3]["ranks"].__setitem__(0, 5))
        assert "ranks が値の順位と一致しません" in broken(lambda p: p["series"][3]["ranks"].__setitem__(0, 4.0))
        assert "ranks が値の順位と一致しません" in broken(lambda p: p["series"][1]["ranks"].pop())
        assert "ranks が値の順位と一致しません" in broken(lambda p: p["series"][1]["values"].__setitem__(0, 1.0))
        assert "emphasis は 1 系列までです" in broken(lambda p: p["series"][1].__setitem__("role", "emphasis"))

        def two_periods(p):
            p["labels"], p["x"] = p["labels"][:2], p["x"][:2]
            for s in p["series"]:
                for k in ("values", "ranks", "basis", "sources"):
                    s[k] = s[k][:2]
        assert "3 時点以上の時間軸が必要です（2 時点）" in broken(two_periods)

    @pytest.mark.parametrize("kw", [{"style": "enhanced"}, {"style": "classic", "new_forms": True},
                                    {"style": "classic"}, {}])
    def test_off_and_classic_know_no_rank(self, kw):
        valid, rejected = validate_panels([_rank_panel(labels_ref="L_a")], _makers(), **kw)
        assert not valid and len(rejected) == 1


# ----------------------------------------------------------------------
# facts, captions, the verified text
# ----------------------------------------------------------------------

_COMPUTED = ("データ:", "増加", "減少", "横ばい", "→", "最大は", "最小は", "相関", "傾向", "首位", "1位")


class TestFacts:
    def test_bubble_gets_no_computed_sentence(self):
        d = _three()
        d["z"]["sources"] = [_src("z", forecast=False) for _ in FIRMS]
        d["z"]["basis"] = ["公表", "二次", "公表", "公表"]
        p = _one(_panel("bubble", *XYZ, judgment="D社が最大。"), d)
        assert panel_facts(p)["kind"] == "multi"
        before = (p["title"], p["judgment"])
        record = apply_facts(p, "enhanced")
        assert (p["title"], p["judgment"]) == before and "fact_added" not in record and "conflict" not in record
        assert not any(w in p["judgment"] + p["caption"] for w in _COMPUTED)
        assert p["caption"] == "出所（公表）　出所（データ）: e1、z（公表10・推定1・二次1）。"
        classic = _one(_panel("bubble", *XYZ), d)
        assert apply_facts(classic, "classic") == {} and classic["caption"] == "出所（公表）"

    def test_rank_gets_no_computed_sentence(self):
        p = _one(_rank_panel(emphasis="b", title="出荷台数", judgment="B社の伸びを見る。"), _makers())
        assert panel_facts(p)["kind"] == "multi"
        record = apply_facts(p, "enhanced")
        assert "fact_added" not in record and "conflict" not in record and p["judgment"] == "B社の伸びを見る。"
        assert not any(w in p["judgment"] + p["caption"] for w in _COMPUTED)
        assert p["title"] == "出荷台数（万台）"                          # one unit: added as for any form

    def test_a_judgment_about_the_top_is_not_rewritten(self):
        p = _one(_rank_panel(judgment="A社が首位。"), _makers())
        assert apply_facts(p, "enhanced").get("conflict") is None and p["judgment"] == "A社が首位。"

    def test_the_verified_text_of_a_bubble_lists_three_values_with_their_units(self):
        from deep_research_tool.report.semantic_manifest import _series_lines
        sem = panel_semantics(_one(_panel("bubble", *XYZ, highlight=["A社"]), _three()))
        assert list(sem) == ["form", "title", "unit", "labels", "series", "series_detail", "highlight",
                             "caption", "judgment", "x_axis", "y_axis", "size_axis"]
        assert sem["form"] == "bubble" and sem["labels"] == FIRMS and sem["highlight"] == ["A社"]
        assert (sem["unit"], sem["x_axis"], sem["y_axis"], sem["size_axis"]) == \
            (None, "売上高 2024（億円）", "営業利益率 2024（%）", SIZE_NOTE)
        assert _series_lines(sem, "ja") == ["- 売上高 2024: A社=1200.0; B社=800.0; C社=450.0; D社=300.0",
                                           "- 営業利益率 2024: A社=12.5; B社=8.0; C社=15.0; D社=5.5",
                                           "- 従業員数 2024: A社=12000.0; B社=7000.0; C社=2500.0; D社=900.0"]
        assert [x["values_ref"] for x in sem["series_detail"]] == XYZ
        # a scatter's semantics are as they were
        scatter = panel_semantics(_one(_panel("scatter", "x", "y"), _three()))
        assert "size_axis" not in scatter and list(scatter)[-2:] == ["x_axis", "y_axis"]

    def test_the_report_text_names_the_area_and_its_unit(self):
        from deep_research_tool.report.figure_table_generator import Figure, FigureType
        from deep_research_tool.report.semantic_manifest import figure_semantics_markdown
        p = _one(_panel("bubble", *XYZ), _three())
        fig = Figure(figure_id=p["id"], figure_type=FigureType.CHART, title=p["title"], caption=p["caption"],
                     section_id="1", chart_data=panel_semantics(p))
        text = figure_semantics_markdown(SimpleNamespace(figures=[fig], tables=[]))
        assert "軸・単位: 売上高 2024（億円） / 営業利益率 2024（%） / 円の面積＝従業員数 2024（人）" in text
        assert "- 従業員数 2024: A社=12000.0; B社=7000.0; C社=2500.0; D社=900.0" in text

    def test_the_verified_text_of_a_rank_chart_lists_values_and_ranks(self):
        from deep_research_tool.report.semantic_manifest import _series_lines
        p = _rank_panel(emphasis="b")
        for s, name in zip(p["series"], FIRMS):
            s["name"] = name
        sem = panel_semantics(_one(p, _makers()))
        assert list(sem) == ["form", "title", "unit", "labels", "series", "series_detail", "highlight",
                             "caption", "judgment"]
        assert sem["form"] == "rank" and sem["unit"] == "万台" and sem["labels"] == YEARS
        assert sem["series"] == {"B社": [80.0, 95.0, 110.0, 130.0], "A社": [120.0, 118.0, 115.0, 112.0],
                                 "C社": [90.0, 92.0, 94.0, 96.0], "D社": [40.0, 45.0, 60.0, 70.0],
                                 "B社（図の 4 系列の中での順位）": [3, 2, 2, 1], "A社（図の 4 系列の中での順位）": [1, 1, 1, 2],
                                 "C社（図の 4 系列の中での順位）": [2, 3, 3, 3], "D社（図の 4 系列の中での順位）": [4, 4, 4, 4]}
        assert [x["values_ref"] for x in sem["series_detail"]] == ["b", "a", "c", "d"]
        lines = _series_lines(sem, "ja")
        assert lines[0] == "- B社: 2021=80.0; 2022=95.0; 2023=110.0; 2024=130.0"
        # a rank is never printed without saying among whom
        assert lines[4] == "- B社（図の 4 系列の中での順位）: 2021=3; 2022=2; 2023=2; 2024=1"
        assert len(lines) == 8

    def test_grounding_reads_each_series_in_its_own_unit(self):
        def quoted(text):
            return dict(_src(), raw_text=text)
        d = _data(x=dict(SALES, sources=[quoted(f"売上高は{v}億円") for v in (1200, 800, 450, 300)]),
                  y=dict(MARGIN, sources=[quoted(f"営業利益率は{v}%") for v in (12.5, 8.0, 15.0, 5.5)]),
                  z=dict(HEADS, sources=[quoted(f"従業員数は{v}人") for v in (12000, 7000, 2500, 900)]))
        g = ground_panel(_one(_panel("bubble", *XYZ), d), lambda _e, _u: None)
        assert g == {"checked": 11, "issues": []}                     # (the 推定 value is not a quote)
        m = _makers()
        for key in ABCD:
            m[key]["sources"] = [quoted(f"出荷台数は{v}万台") for v in m[key]["values"]]
        g = ground_panel(_one(_rank_panel(), m), lambda _e, _u: None)
        assert g == {"checked": 16, "issues": []}                     # the values; a rank is not a quoted number


# ----------------------------------------------------------------------
# prompt
# ----------------------------------------------------------------------

class TestPrompt:
    def test_forms_per_style(self):
        assert STAGE4_FORMS == ("bubble", "rank") == forms.STAGE4_FORMS
        assert NEW_FORMS == forms.NEW_FORMS == STAGE1_FORMS + STAGE2_FORMS + STAGE3_FORMS + STAGE4_FORMS + \
            forms.STAGE5_FORMS
        assert spec.FORMS == FIVE == spec.FORMS_BY_STYLE["classic"]
        assert spec.FORMS_BY_STYLE == {"classic": FIVE, "enhanced": FIVE + NEW_FORMS}
        assert spec.forms_for("enhanced", new_forms=True) == FIVE + NEW_FORMS
        for style, on in (("enhanced", False), ("classic", True), ("classic", False), (None, True), ("x", True)):
            assert spec.forms_for(style, on) == FIVE
        assert set(forms._GATES) == set(NEW_FORMS)

    @pytest.mark.parametrize("lang", ["ja", "en"])
    def test_classic_and_switched_off_texts_are_byte_identical(self, lang):
        old = spec.STYLE_GUIDES["classic"][lang]
        assert _sha(old) == CLASSIC_PROMPT_SHA[lang]
        assert spec.STYLE_GUIDES["enhanced"][lang] == old
        assert "bubble" not in old and "rank" not in old
        want = old.replace("{max_panels}", "3")
        for kw in ({"style": "classic"}, {"style": "classic", "new_forms": True}, {"style": "enhanced"},
                   {"style": "enhanced", "new_forms": False}, {}, {"new_forms": True}):
            got = spec.build_messages("1. 章", "目的", [], max_panels=3, language=lang, **kw)["system"]
            assert got == want and got.encode("utf-8") == want.encode("utf-8"), kw

    @pytest.mark.parametrize("lang", ["ja", "en"])
    def test_enhanced_prompt_offers_both_forms(self, lang):
        guide = spec.STYLE_GUIDES["enhanced_forms"][lang]
        on = spec.build_messages("1. 章", "目的", [], max_panels=4, language=lang, style="enhanced", new_forms=True)
        assert on["system"] == guide.replace("{max_panels}", "4")
        assert "|".join(FIVE + NEW_FORMS) in guide                  # the schema's form list
        assert " / ".join(FIVE + NEW_FORMS) in guide                # rule 2
        for word in ("bubble_size", "scatter_with", "ridge_group", "flow_group", "highlight", "{max_panels}"):
            assert word in guide, word
        assert guide.count("{") == guide.count("}") and guide.count("（") == guide.count("）")
        assert guide.count("(") == guide.count(")")
        assert guide.count("=bubble") == guide.count("=rank") == 1

    def test_what_the_rules_say(self):
        ja, en = (spec.STYLE_GUIDES["enhanced_forms"][k] for k in ("ja", "en"))
        assert "3 つ目の指標を円の面積として加える=bubble（系列はちょうど 3 本" in ja
        assert "1 本目が横軸、2 本目が縦軸、3 本目が円の面積" in ja and "率・単価・指数・% は使えない" in ja
        assert "順位の入れ替わりを見せる=rank" in ja and "プログラムが計算し" in ja
        assert "図に載せた系列の中での順位" in ja and "値が小さいほど良い指標には使わない" in ja
        assert "bubble の 3 系列も単位が違ってよい" in ja and "rank にも 3 時点以上が要る" in ja
        assert "a third measure as the area of each circle=bubble (exactly 3 series" in en
        assert "never a rate, a price, an index or a %" in en
        assert "changes over time=rank (the program computes the ranks, largest value first" in en
        assert "ranks among the series drawn" in en and "A rank needs 3 periods too" in en
        # the earlier rules are still there
        assert "同じ年の 2 つの指標で各社の位置を見る=scatter" in ja and "「各社×内訳」の帯で見せる=flow" in ja
        assert "4〜12 系列" in ja and "=donut" in ja and "it is not a diagram of money or goods moving" in en


# ----------------------------------------------------------------------
# data layer: real catalogs built from evidence
# ----------------------------------------------------------------------

COMPANIES = {"A社": (1200, 12.5, 12000, 38.0), "B社": (800, 8.0, 7000, 55.0), "C社": (450, 15.0, 2500, 20.5),
             "D社": (300, 5.5, 900, 41.0), "E社": (90, None, 300, None)}
STILL = {"P社": (300, 310, 320, 330), "Q社": (200, 205, 215, 220), "R社": (100, 120, 110, 130)}
SHIP_YEARS = (2021, 2022, 2023, 2024)


def _ir(entity):
    return f"https://{entity[0].lower()}-corp.example.com/ir"


def _points():
    """Each company's own report of 2024 (sales, margin, headcount, the
    share of sales made abroad; E社 reports no margin), four makers'
    shipments over four years (B社 overtakes) and three makers'
    production, whose order never changes."""
    pts = []
    for e, (sales, margin, heads, abroad) in COMPANIES.items():
        pts.append(_dp(e, "売上高", 2024, sales, url=_ir(e)))
        pts.append(_dp(e, "従業員数", 2024, heads, "人", url=_ir(e)))
        if margin is not None:
            pts.append(_dp(e, "営業利益率", 2024, margin, "%", url=_ir(e)))
            pts.append(_dp(e, "海外売上比率", 2024, abroad, "%", url=_ir(e)))
    for e, values in SHIPPED.items():
        pts += [_dp(e, "出荷台数", y, v, "万台", url=_ir(e)) for y, v in zip(SHIP_YEARS, values)]
    for e, values in STILL.items():
        pts += [_dp(e, "生産量", y, v, "万トン", url=_ir(e)) for y, v in zip(SHIP_YEARS, values)]
    return pts


def _named(cat):
    return {s.name: k for k, s in cat.series.items()}


class TestDataLayer:
    def test_real_names_make_a_bubble_and_a_rank_chart(self):
        cat = _build(_points(), new_forms=True)
        data, key = cat.to_data(extended=True), _named(cat)
        x, y, z, rate = (key[f"{m} 2024"] for m in ("売上高", "営業利益率", "従業員数", "海外売上比率"))
        assert forms.gate_bubble(data, [x, y, z]) is None
        assert forms.gate_bubble(data, [x, z, y]) == forms.gate_bubble(data, [x, y, rate]) == "not_additive"
        makers = [key[f"{e} 出荷台数"] for e in SHIPPED]
        still = [key[f"{e} 生産量"] for e in STILL]
        assert forms.gate_rank(data, makers) is None and forms.gate_rank(data, still) == "no_rank_change"
        assert forms.gate_rank(data, makers + still[:1]) == "metric_mixed"
        assert forms.rank_groups(data) == [makers]
        # (the makers' 出荷台数 2024 is a comparison of the same companies too)
        assert forms.candidate_counts(data) == dict(ZERO, ridge=2, heatmap=1, scatter=10, bubble=10, rank=1)
        sizes = forms.bubble_sizes(data)
        assert sizes[tuple(sorted((x, y), key=list(cat.series).index))] == [key["出荷台数 2024"], z]
        assert all(k not in (y, rate) for fit in sizes.values() for k in fit)          # a % is never an area
        p = _one({"id": "p1", "form": "bubble", "title": "規模と利益率", "labels_ref": data[x]["labels_ref"],
                  "series": [{"name": k, "values_ref": k, "role": "context"} for k in (x, y, z)],
                  "caption": "c", "judgment": "j"}, data)
        assert p["labels"] == FIRMS and p["notes"][0] == SIZE_NOTE and p["size_range"] == [900.0, 12000.0]
        assert p["notes"][1:] == ["3 つの値がそろわない 1 件は描いていません"]   # E社 reports no margin
        r = _one({"id": "p2", "form": "rank", "title": "出荷台数", "labels_ref": data[makers[0]]["labels_ref"],
                  "series": [{"name": f"{e}", "values_ref": k, "role": "context"} for e, k in zip(SHIPPED, makers)],
                  "caption": "c", "judgment": "j"}, data)
        assert [(s["name"], s["ranks"]) for s in r["series"]] == [("B社", [3, 2, 2, 1]), ("A社", [1, 1, 1, 2]),
                                                                  ("C社", [2, 3, 3, 3]), ("D社", [4, 4, 4, 4])]
        assert r["labels"] == [str(y) for y in SHIP_YEARS] and r["unit"] == "万台"

    def test_catalog_hints(self):
        cat = _build(_points(), new_forms=True)
        plain = {it["name"]: it for it in cat.catalog_for_prompt()}
        hinted = {it["name"]: it for it in cat.catalog_for_prompt(forms=True)}
        extra = ("forms", "ridge_group", "scatter_with", "flow_group", "bubble_size")
        assert all(not set(extra) & set(it) for it in plain.values())
        assert {n: {k: v for k, v in it.items() if k not in extra} for n, it in hinted.items()} == plain
        sales, margin, heads = (hinted[f"{m} 2024"] for m in ("売上高", "営業利益率", "従業員数"))
        assert "bubble" in sales["forms"] and heads["values_ref"] in sales["bubble_size"]
        assert heads["values_ref"] in margin["bubble_size"] and sales["values_ref"] in margin["bubble_size"]
        assert margin["values_ref"] not in sales.get("bubble_size", []) + heads.get("bubble_size", [])
        assert all("rank" in hinted[f"{e} 出荷台数"]["forms"] for e in SHIPPED)
        assert all("rank" not in hinted[f"{e} 生産量"]["forms"] and "ridge" in hinted[f"{e} 生産量"]["forms"]
                   for e in STILL)
        assert all("values" not in it for it in hinted.values())

    def test_without_the_switch_nothing_fits(self):
        off = _build(_points())
        assert forms.bubble_sizes(off.to_data(extended=True)) == {} and forms.rank_groups(off.to_data()) == []
        assert off.to_data() == _build(_points(), new_forms=True).to_data()


# ----------------------------------------------------------------------
# pipeline: chart_yield.json through the real chart step
# ----------------------------------------------------------------------

class _Stage4LLM:
    """Fake chart designer: both forms by name, a bubble whose size is a
    rate, a rank chart over series whose order never changes, a bubble
    over a time series, a bubble without a size, and the old forms over
    the same data."""

    def __init__(self):
        self.calls = []

    def generate(self, prompt, system_prompt=None, **kw):
        cat = json.loads(prompt.split("値は含めない）:\n", 1)[1])
        self.calls.append((system_prompt, cat))
        by = {it["name"]: it for it in cat}

        def panel(pid, form, *names, emphasis=None, **extra):
            its = [by[n] for n in names]
            return {"id": pid, "form": form, "title": f"{its[0]['name']}（{its[0]['unit']}）",
                    "labels_ref": its[0]["labels_ref"],
                    "series": [{"name": it["name"], "values_ref": it["values_ref"],
                                "role": "emphasis" if it["name"] == emphasis else "context"} for it in its],
                    "caption": "出所は各社の公表資料。", "judgment": "各社の位置を見る。", "form_reason": "LLM",
                    **extra}
        makers = [f"{e} 出荷台数" for e in SHIPPED]
        still = [f"{e} 生産量" for e in STILL]
        panels = [panel("bb", "bubble", "売上高 2024", "営業利益率 2024", "従業員数 2024", highlight=["A社"],
                        title="規模と利益率（2024年）"),
                  panel("rk", "rank", *makers, emphasis="B社 出荷台数"),
                  panel("rate", "bubble", "売上高 2024", "従業員数 2024", "海外売上比率 2024"),
                  panel("still", "rank", *still),
                  panel("bad", "bubble", "売上高 2024", makers[0], "従業員数 2024"),
                  panel("line", "line_xy", *makers),
                  panel("bars", "bar", "売上高 2024", "営業利益率 2024"),
                  panel("two", "bubble", "従業員数 2024", "売上高 2024")]
        return SimpleNamespace(content=json.dumps(panels, ensure_ascii=False))


def _run_pipeline(tmp_path, monkeypatch, **report):
    """The chart step main runs, with the two renderers replaced by
    recorders (they are tested in their own files)."""
    import deep_research_tool.chartkit as CK
    from deep_research_tool.config import create_config
    from deep_research_tool.evidence.locker import EvidenceLocker
    from deep_research_tool.evidence.numerical_extractor import NumericalDataStore
    from deep_research_tool.main import DeepResearchTool
    drawn = []

    def fake_png(panel, path, **kw):
        drawn.append(json.loads(json.dumps(panel, ensure_ascii=False, default=str)))
        path.write_bytes(b"\x89PNG\r\n\x1a\n")
        return str(path)
    monkeypatch.setattr(CK, "render_png", fake_png)
    monkeypatch.setattr(CK, "render_html", lambda panels, **kw: "<html></html>")
    cfg = create_config(provider="openai", openai_api_key="t", output_dir=str(tmp_path),
                        auto_figures=True, chart_max_per_section=8, **report)
    llm = _Stage4LLM()
    tool = DeepResearchTool.__new__(DeepResearchTool)
    tool.config, tool.llm_client, tool.stage_llm_clients = cfg, llm, {}
    session = SimpleNamespace(query="市場", research_plan=None,
                              section_contents={"1": {"title": "市場", "content": "本文", "sources": []}})
    store = NumericalDataStore(research_topic="市場")
    for dp in _points():
        store.add(dp)
    figs = tool._spec_charts(session, EvidenceLocker(research_id="r", output_dir=tmp_path / "ev"),
                             store, tmp_path / "figures")
    y = json.loads((tmp_path / "figures" / "chart_yield.json").read_text(encoding="utf-8"))
    data = json.loads((tmp_path / "figures" / "chart_data_1.json").read_text(encoding="utf-8"))
    return SimpleNamespace(y=y, ch=y["chapters"]["1"], data=data, llm=llm, figs=figs,
                           drawn={p["id"]: p for p in drawn})


class TestPipeline:
    def test_both_forms_are_recorded(self, tmp_path, monkeypatch):
        r = _run_pipeline(tmp_path, monkeypatch)
        assert r.y["style"] == "enhanced" and r.y["new_forms"] is True
        assert r.ch["candidates"] == chart_census.census_stage1(r.data) == forms.candidate_counts(r.data) == \
            dict(ZERO, ridge=2, heatmap=1, scatter=10, bubble=10, rank=1)
        assert list(r.ch["candidates"]) == list(ZERO)
        assert r.ch["proposed"] == 8 and r.ch["valid"] == 6
        got = {p["id"]: (p["form"], p["form_requested"], p["form_reason"], p["rendered"]) for p in r.ch["panels"]}
        assert got == {"s1_bb": ("bubble", "bubble", None, True),
                       "s1_rk": ("rank", "rank", None, True),
                       # a rate is no area: the pair, as a scatter
                       "s1_rate": ("scatter", "bubble", "bubble_unfit:not_additive", True),
                       # the order never changes: a line says more
                       "s1_still": ("line_xy", "rank", "rank_unfit:no_rank_change", True),
                       # nothing is replaced BY the two forms
                       "s1_line": ("line_xy", "line_xy", None, True),
                       "s1_bars": ("scatter", "bar", "two_measures", True)}
        assert r.ch["rejected"] == [
            {"id": "s1_bad", "reason": "s1_bad: bubble の条件を満たしません（not_comparison）", "form_requested": "bubble"},
            # without a size it would be the scatter s1_rate already is
            {"id": "s1_two", "reason": "bubble→scatter（bubble_unfit:series_count）: s1_two: "
                                       "同じ系列・同じ形式のパネルが重複しています", "form_requested": "bubble"}]
        assert r.y["form_counts"] == {"bubble": 1, "rank": 1, "scatter": 2, "line_xy": 2}
        # the panels the renderers get are the contracts
        bb, rk = r.drawn["s1_bb"], r.drawn["s1_rk"]
        assert BUBBLE_KEYS <= set(bb) and RANK_KEYS <= set(rk)
        assert bb["labels"] == FIRMS and bb["emphasis"] == "A社" and bb["title"] == "規模と利益率（2024年）"
        assert [(s["name"], s["values"]) for s in bb["series"]] == [
            ("売上高 2024", [1200.0, 800.0, 450.0, 300.0]), ("営業利益率 2024", [12.5, 8.0, 15.0, 5.5]),
            ("従業員数 2024", [12000.0, 7000.0, 2500.0, 900.0])]
        assert (bb["x_range"], bb["y_range"], bb["size_range"]) == ([174.0, 1326.0], [4.17, 16.33], [900.0, 12000.0])
        assert (bb["size_title"], bb["size_unit"]) == ("従業員数 2024", "人")
        assert bb["notes"] == [SIZE_NOTE, "3 つの値がそろわない 1 件は描いていません"]
        assert [(s["name"], s["role"], s["ranks"]) for s in rk["series"]] == [
            ("B社 出荷台数", "emphasis", [3, 2, 2, 1]), ("A社 出荷台数", "context", [1, 1, 1, 2]),
            ("C社 出荷台数", "context", [2, 3, 3, 3]), ("D社 出荷台数", "context", [4, 4, 4, 4])]
        assert (rk["n"], rk["decimals"], rk["labels"], rk["notes"]) == (4, 0, YEARS, [RANK_NOTE.format(n=4)])
        assert rk["title"].endswith("（万台）")
        # the fallbacks are the old forms' panels: no size, no ranks
        rate, still = r.drawn["s1_rate"], r.drawn["s1_still"]
        assert len(rate["series"]) == 2 and not any(k.startswith("size_") for k in rate) and rate["notes"] == []
        assert [s["name"] for s in rate["series"]] == ["売上高 2024", "従業員数 2024"]
        assert all("ranks" not in s for s in still["series"]) and "n" not in still
        # no computed sentence; the report's verified text has every value, the ranks named as ranks
        assert "データ:" not in bb["judgment"] and "データ:" not in rk["judgment"]
        fig = next(f for f in r.figs if f.figure_id == "s1_bb")
        assert fig.chart_data["form"] == "bubble" and fig.chart_data["size_axis"] == SIZE_NOTE
        assert fig.chart_data["series"]["従業員数 2024"] == [12000.0, 7000.0, 2500.0, 900.0]
        fig = next(f for f in r.figs if f.figure_id == "s1_rk")
        assert fig.chart_data["series"]["B社 出荷台数（図の 4 系列の中での順位）"] == [3, 2, 2, 1]
        # the prompt offered the forms, with the hints on the series
        system, cat = r.llm.calls[0]
        assert system == spec.STYLE_GUIDE_ENHANCED_JA.replace("{max_panels}", "8")
        assert "bubble" in system and "rank" in system
        by = {it["name"]: it for it in cat}
        assert by["従業員数 2024"]["values_ref"] in by["売上高 2024"]["bubble_size"]
        assert "rank" in by["B社 出荷台数"]["forms"] and "rank" not in by["P社 生産量"]["forms"]

    @pytest.mark.parametrize("report", [{"chart_new_forms": False},
                                        {"chart_style": "classic"},
                                        {"chart_style": "classic", "chart_new_forms": False}])
    def test_switched_off_is_as_before(self, tmp_path, monkeypatch, report):
        r = _run_pipeline(tmp_path, monkeypatch, **report)
        assert r.y["new_forms"] is False and "candidates" not in r.ch
        system, cat = r.llm.calls[0]
        assert system == spec.STYLE_GUIDE_JA.replace("{max_panels}", "8")
        assert "bubble" not in system and "rank" not in system
        assert all(not {"forms", "bubble_size", "scatter_with", "ridge_group"} & set(it) for it in cat)
        assert not any({"metric_key", "period"} & set(s) for s in r.data.values() if isinstance(s, dict))
        # the line is the line it was; the two forms are unknown forms
        got = {p["id"]: (p["form"], p["form_requested"], p["form_reason"]) for p in r.ch["panels"]}
        assert got == {"s1_line": ("line_xy", "line_xy", None)}
        assert "notes" not in r.drawn["s1_line"] and all("ranks" not in s for s in r.drawn["s1_line"]["series"])
        reasons = {x["id"]: x["reason"] for x in r.ch["rejected"]}
        assert set(reasons) == {"s1_bb", "s1_rk", "s1_rate", "s1_still", "s1_bad", "s1_bars", "s1_two"}
        assert all("→" not in why and "条件を満たしません" not in why for why in reasons.values())   # no gate ran
        assert "form が不正です（'bubble'）" in reasons["s1_two"]
        for pid in ("s1_rk", "s1_still"):
            assert "form が不正です（'rank'）" in reasons[pid]
        # (series under different label arrays are refused before the form is looked at, as ever)
        assert "一致しません" in reasons["s1_bb"] and "一致しません" in reasons["s1_bars"]


# ----------------------------------------------------------------------
# what the reviews of the earlier stages found, applied to both forms
# ----------------------------------------------------------------------

class TestEarlierLessons:
    def test_a_nan_in_the_data_never_reaches_a_panel(self):
        five = FIRMS + ["E社", "F社"]
        d = _data(x=_cmp(five, [1200, 800, 450, 300, 90, 70]),
                  y=_cmp(five, [12.5, 8.0, 15.0, 5.5, float("inf"), 4.0], unit="%", metric="営業利益率"),
                  z=_cmp(five, [12000, 7000, 2500, 900, 100, float("nan")], unit="人", metric="従業員数"))
        p = _one(_panel("bubble", *XYZ), d)
        assert p["labels"] == FIRMS
        assert all(math.isfinite(v) for s in p["series"] for v in s["values"])
        assert all(math.isfinite(v) for k in ("x_range", "y_range", "size_range") for v in p[k])
        # a rank chart: the gate refuses, and resolve on its own draws no rank from a NaN
        m = _makers()
        m["c"]["values"][2] = float("nan")
        assert forms.gate_rank(m, ABCD) == "has_gap"
        r = spec.resolve([_rank_panel()], m, new_forms=True)[0]
        assert all("ranks" not in s for s in r["series"])
        assert next(s for s in r["series"] if s["values_ref"] == "c")["values"][2] is None
        with pytest.raises(SpecError):
            validate([r], style="enhanced", new_forms=True)

    def test_one_measure_written_twice_is_not_three_measures(self):
        # 売上高 in 億円 and in 百万ドル, and the count that is 売上高 ÷ a constant price
        usd = _cmp(FIRMS, [800.0, 533.3, 300.0, 200.0], unit="百万ドル", metric="Revenue (USD)")
        assert forms.gate_bubble(_data(x=SALES, y=MARGIN, z=usd), XYZ) == "same_metric"
        assert forms.gate_bubble(_data(x=usd, y=MARGIN, z=dict(SALES, basis=["公表"] * 4)), XYZ) == "same_metric"
        assert forms.gate_bubble(_data(x=MARGIN, y=usd, z=dict(SALES, basis=["公表"] * 4)), XYZ) == "same_metric"
        assert forms.candidate_counts(_data(x=SALES, y=MARGIN, z=usd))["bubble"] == 0

    def test_display_names_keep_the_sources_spelling(self):
        names = ["NXP Semiconductors N.V.", "ＡＢＣ株式会社", "eBay", "ｲﾄｰﾖｰｶﾄﾞｰ"]
        d = _data(x=dict(SALES, name="Net Sales FY2024（連結）", _labels=names), y=dict(MARGIN, _labels=names),
                  z=dict(HEADS, name="Employees (FTE) 2024", _labels=names))
        p = _one(_panel("bubble", *XYZ, highlight=["eBay"]), d)
        assert p["labels"] == ["NXP Semiconductors N.V.", "ＡＢＣ株式会社", "eBay", "ｲﾄｰﾖｰｶﾄﾞｰ"]
        assert (p["x_title"], p["size_title"]) == ("Net Sales FY2024（連結）", "Employees (FTE) 2024")
        assert p["notes"][0] == "円の面積＝Employees (FTE) 2024（人）" and p["emphasis"] == "eBay"

    def test_the_fallback_of_a_rank_chart_never_ranks(self):
        # whatever fails, the panel drawn instead carries no rank and no rank note
        table = dict(SHIPPED, 合計=[330, 350, 379, 408])
        d = _makers(table)
        for key in "bcde":
            d[key]["labels_ref"] = "L_a"
        p = _one(_rank_panel(*"abcde"), d)
        assert (p["form"], p["form_reason"]) == ("line_xy", "rank_unfit:aggregate_row")
        assert "notes" not in p and all("ranks" not in s for s in p["series"])


# ----------------------------------------------------------------------
# found by the independent review of the first version
# ----------------------------------------------------------------------

class TestReviewSizeIsAnAmount:
    @pytest.mark.parametrize("unit, metric", [
        ("歳", "従業員の年齢"), ("万円", "年間給与"), ("点", "顧客満足度"), ("万円", "年収"), ("万円", "給与"),
        ("円", "時給"), ("円", "賃金"), ("円", "ARPU"), ("円", "定価"), ("円", "料金"), ("円", "運賃"), ("万円", "家賃"),
        ("万円", "地価"), ("℃", "気温"), ("年", "勤続年数"), ("ppm", "濃度"), ("", "偏差値"), ("点", "スコア"),
        ("万円", "生産性"), ("", "CPI"), ("円", "月給"), ("万円", "役員報酬"), ("時間", "労働時間"), ("日", "有給取得日数"),
        ("USD", "Average salary"), ("USD", "Monthly rent"), ("years", "Tenure"), ("pts", "NPS score"),
        ("人", "年齢"), ("件", "満足度スコア"), ("m2", "売場面積"), ("回", "来店回数")])
    def test_a_level_or_a_price_is_no_area(self, unit, metric):
        d = _size([41, 38, 45, 36], unit=unit, metric=metric)
        assert forms.gate_bubble(d, XYZ) == "not_additive"
        assert all("z" not in fit for fit in forms.bubble_sizes(d).values())
        assert all("z" not in h.get("bubble_size", []) for h in forms.drawable_forms(d).values())
        p = _one(_panel("bubble", *XYZ), d)
        assert (p["form"], p["form_reason"], len(p["series"])) == ("scatter", "bubble_unfit:not_additive", 2)
        # as an axis it is as good as any measure
        assert forms.gate_scatter(d, ["x", "z"]) is None

    @pytest.mark.parametrize("unit, metric", [
        ("人", "従業員数"), ("名", "社員数"), ("万人", "会員数"), ("社", "取引先数"), ("件", "受注件数"), ("万台", "販売台数"),
        ("店", "店舗数"), ("店舗", "店舗数"), ("個", "出荷個数"), ("本", "販売本数"), ("基", "設置基数"), ("戸", "供給戸数"),
        ("世帯", "契約世帯数"), ("棟", "着工棟数"), ("拠点", "拠点数"), ("万トン", "生産量"), ("t", "出荷量"), ("kg", "出荷量"),
        ("GWh", "発電量"), ("万kW", "設備容量"), ("MW", "発電容量"), ("億円", "研究開発費"), ("百万ドル", "設備投資額"),
        ("億ユーロ", "受注高"), ("億元", "総資産"), ("million USD", "Capital expenditure"), ("people", "Headcount"),
        ("units", "Shipments"), ("tons", "Output")])
    def test_counts_and_amounts_are(self, unit, metric):
        d = _size([41, 38, 45, 36], unit=unit, metric=metric)
        assert forms.gate_bubble(d, XYZ) is None

    def test_the_flow_gate_is_as_it_was(self):
        # the new words narrow the bubble's area only
        from deep_research_tool.tests.test_chart_stage3_forms import _part
        d = _data(a=_part("｜国内", [400, 300, 100], metric="給与総額"), b=_part("｜北米", [300, 200, 100], metric="給与総額"))
        assert forms.gate_flow(d, ["a", "b"]) is None


class TestReviewPrintedTies:
    TABLE = {"A社": [1.234, 1.3, 1.25, 1.2312], "B社": [1.231, 1.28, 1.31, 1.2349], "C社": [0.9, 1.1, 1.32, 1.1]}

    def test_values_with_different_ranks_never_print_the_same(self):
        p = _one(_rank_panel("a", "b", "c"), _makers(self.TABLE))
        assert p["decimals"] == 3                                     # 1.234 / 1.231 and 1.231 / 1.235 tell apart
        d = p["decimals"]
        for j in range(4):
            shown = {}
            for s in p["series"]:
                shown.setdefault(f"{s['values'][j]:.{d}f}", set()).add(s["ranks"][j])
            assert all(len(ranks) == 1 for ranks in shown.values()), (j, shown)
        assert TIE_NOTE not in p["notes"]
        validate([p], style="enhanced", new_forms=True)

    def test_decimals_stay_as_written_when_that_is_enough(self):
        assert _one(_rank_panel(), _makers())["decimals"] == 0
        table = {"A社": [1.25, 2.5, 3.0], "B社": [2.0, 2.0, 2.0], "C社": [3.5, 1.0, 0.5]}
        assert _one(_rank_panel("a", "b", "c"), _makers(table, labels=YEARS[:3]))["decimals"] == 2
        table = {"A社": [1.2341, 2.5, 3.0], "B社": [1.2344, 2.0, 2.0], "C社": [3.5, 1.0, 0.5]}
        assert _one(_rank_panel("a", "b", "c"), _makers(table, labels=YEARS[:3]))["decimals"] == 4

    def test_beyond_four_decimals_the_values_tie_and_the_chart_says_so(self):
        table = {"A社": [1.234561, 2.5, 3.0], "B社": [1.234562, 2.0, 2.0], "C社": [3.5, 1.0, 0.5]}
        d = _makers(table, labels=YEARS[:3])
        assert forms.gate_rank(d, ["a", "b", "c"]) is None
        p = _one(_rank_panel("a", "b", "c"), d)
        by = {s["values_ref"]: s["ranks"] for s in p["series"]}
        assert by["a"][0] == by["b"][0] == 2 and p["decimals"] <= 4 and TIE_NOTE in p["notes"]
        # a change the chart could not print is no change of rank
        only = {"A社": [1.000001, 1.000002, 1.000001], "B社": [1.000002, 1.000001, 1.000002], "C社": [0.5, 0.6, 0.7]}
        assert forms.gate_rank(_makers(only, labels=YEARS[:3]), ["a", "b", "c"]) == "no_rank_change"
        assert forms.rank_decimals([[1.0, 2.0], [1.5, 1.25]]) == 2 and forms.RANK_DECIMALS_MAX == 4


class TestReviewWholes:
    WHOLES = ["全国", "世界", "世界全体", "全産業", "全業種", "国内市場", "全メーカー", "全店", "連結", "全世界", "全国（参考）",
              "Worldwide", "Global"]
    NAMES = ["全国農業協同組合連合会", "世界銀行", "全日本空輸", "連結会計システム株式会社", "全国保証", "世界堂", "全日空",
             "東京都", "グローバル・ブレイン", "World Bank", "National Grid", "国内市場調査研究所"]

    @pytest.mark.parametrize("label", WHOLES)
    def test_the_whole_is_not_an_entity(self, label):
        assert forms.is_aggregate_label(label)
        d = _makers(dict(SHIPPED, **{label: [330, 350, 379, 408]}))
        assert forms.gate_rank(d, list("abcde")) == "aggregate_row" and forms.rank_groups(d) == [ABCD]
        five = FIRMS + [label]
        d = _data(x=_cmp(five, [1200, 800, 450, 300, 2750]),
                  y=_cmp(five, [12.5, 8.0, 15.0, 5.5, 10.9], unit="%", metric="営業利益率"),
                  z=_cmp(five, [12000, 7000, 2500, 900, 22400], unit="人", metric="従業員数"))
        p = _one(_panel("bubble", *XYZ), d)
        assert p["labels"] == FIRMS and p["notes"] == [SIZE_NOTE, forms.SCATTER_AGGREGATE_NOTE.format(n=1)]

    @pytest.mark.parametrize("label", NAMES)
    def test_real_names_stay_entities(self, label):
        assert not forms.is_aggregate_label(label)

    def test_prefectures_and_the_country_from_real_points(self):
        table = {"東京都": [100, 110, 105, 120], "大阪府": [90, 115, 100, 110], "愛知県": [95, 100, 108, 100],
                 "全国": [900, 950, 980, 1000]}
        pts = [_dp(e, "出荷額", y, v, "億円") for e, values in table.items() for y, v in zip(SHIP_YEARS, values)]
        cat = _build(pts, new_forms=True)
        data, key = cat.to_data(extended=True), _named(cat)
        keys = [key[f"{e} 出荷額"] for e in table]
        assert forms.gate_rank(data, keys) == "aggregate_row" and forms.gate_rank(data, keys[:3]) is None
        assert [sorted(g) for g in forms.rank_groups(data)] == [sorted(keys[:3])]


class TestReviewFloor:
    def test_floored_circles_are_disclosed(self):
        five = FIRMS + ["E社"]
        d = _data(x=_cmp(five, [1200, 800, 450, 300, 90]),
                  y=_cmp(five, [12.5, 8.0, 15.0, 5.5, 7.0], unit="%", metric="営業利益率"),
                  z=_cmp(five, [10000, 2500, 100, 4, 1], unit="人", metric="従業員数"))
        p = _one(_panel("bubble", *XYZ), d)
        assert p["size_floor"] == pytest.approx(10000 * (3 / 26) ** 2) == pytest.approx(133.136, abs=1e-3)
        assert p["notes"] == [SIZE_NOTE, forms.BUBBLE_FLOOR_NOTE]
        assert forms.BUBBLE_FLOOR_NOTE == "値が最大の約 1.3% に満たない円は、見える最小の大きさで描いています（面積は値に比例していません）"
        assert [v < p["size_floor"] for v in p["series"][2]["values"]] == [False, False, True, True, True]

    def test_the_note_comes_right_after_the_size_note(self):
        d = _data(x=_cmp(["E社", "A社", "B社", "C社", "D社"], [90, 1200, 800, 450, 300]), y=MARGIN,
                  z=_cmp(FIRMS, [12000, 7000, 2500, 9], unit="人", metric="従業員数"))
        p = _one(_panel("bubble", *XYZ), d)
        assert p["notes"] == [SIZE_NOTE, forms.BUBBLE_FLOOR_NOTE, forms.BUBBLE_DROPPED_NOTE.format(n=1)]

    def test_no_note_when_every_circle_shows_its_value(self):
        p = _one(_panel("bubble", *XYZ), _size([12000, 7000, 2500, 160]))     # 160 ≥ 159.76
        assert p["notes"] == [SIZE_NOTE] and p["size_floor"] < 160
        assert forms.BUBBLE_FLOOR_NOTE in _one(_panel("bubble", *XYZ), _size([12000, 7000, 2500, 159]))["notes"]

    def test_validate_checks_the_floor(self):
        base = _one(_panel("bubble", *XYZ), _size([12000, 7000, 2500, 9]))

        def broken(change):
            p = json.loads(json.dumps(base))
            change(p)
            with pytest.raises(SpecError) as e:
                validate([p], style="enhanced", new_forms=True)
            return str(e.value)
        validate([json.loads(json.dumps(base))], style="enhanced", new_forms=True)
        assert "size_floor" in broken(lambda p: p.pop("size_floor"))
        assert "size_floor" in broken(lambda p: p.__setitem__("size_floor", 1.0))
        assert "size_floor" in broken(lambda p: p.__setitem__("size_floor", None))
        assert "注記が値と一致しません" in broken(lambda p: p["notes"].pop(1))
        ok = _one(_panel("bubble", *XYZ), _three())
        ok["notes"].insert(1, forms.BUBBLE_FLOOR_NOTE)
        with pytest.raises(SpecError, match="注記が値と一致しません"):
            validate([ok], style="enhanced", new_forms=True)


class TestReviewSameMeasure:
    FIVE = FIRMS + ["E社"]

    def _d(self, size, **kw):
        return _data(x=_cmp(self.FIVE, [1200, 800, 450, 300, 90]),
                     y=_cmp(self.FIVE, [12.5, 8.0, 15.0, 5.5, 7.0], unit="%", metric="営業利益率"),
                     z=_cmp(self.FIVE, size, **kw))

    def test_one_measure_in_a_coarser_unit(self):
        d = self._d([0.12, 0.08, 0.05, 0.03, 0.01], unit="十兆円", metric="売上収益")
        assert forms.gate_bubble(d, XYZ) == "same_metric" and forms.bubble_sizes(d) == {}

    def test_one_measure_under_another_name(self):
        d = self._d([1210, 790, 455, 300, 90], unit="億円", metric="連結売上高")
        assert forms.gate_bubble(d, XYZ) == "same_metric"
        p = _one(_panel("bubble", *XYZ), d)
        assert (p["form"], p["form_reason"]) == ("scatter", "bubble_unfit:same_metric")

    def test_a_measure_of_its_own_still_passes(self):
        assert forms.gate_bubble(self._d([12000, 7000, 2500, 900, 300], unit="人", metric="従業員数"), XYZ) is None
        assert forms.gate_bubble(self._d([150, 64, 60, 20, 3], unit="億円", metric="営業利益"), XYZ) is None
        assert forms.gate_bubble(self._d([35, 12, 9, 4, 2], unit="店", metric="店舗数"), XYZ) is None
        tiny = _data(x=_cmp(FIRMS, [1e-8, 2e-8, 3e-8, 9e-8]), y=MARGIN, z=HEADS)
        assert forms.gate_bubble(tiny, XYZ) is None


class TestReviewLowerIsBetter:
    @pytest.mark.parametrize("metric, unit", [
        ("不良率", "%"), ("離職率", "%"), ("納期", "日"), ("製造コスト", "億円"), ("待ち時間", "分"), ("故障件数", "件"),
        ("事故件数", "件"), ("失業率", "%"), ("営業損失", "億円"), ("有利子負債", "億円"), ("販売費用", "億円"),
        ("売上原価", "億円"), ("リードタイム", "日"), ("遅延件数", "件"), ("CO2排出量", "万t"), ("予測誤差", "%"),
        ("エラー件数", "件"), ("欠陥数", "件"), ("Defect rate", "%"), ("Operating costs", "USD"), ("Net loss", "USD"),
        ("Lead time", "days"), ("CO2 emissions", "t")])
    def test_refused_and_drawn_as_lines(self, metric, unit):
        d = _makers(metric=metric, unit=unit, base=unit)
        assert forms.gate_rank(d, ABCD) == "lower_is_better"
        assert forms.rank_groups(d) == [] and forms.candidate_counts(d)["rank"] == 0
        assert forms.choose_form("rank", ABCD, d) == ("line_xy", "rank_unfit:lower_is_better", None)

    @pytest.mark.parametrize("metric", ["出荷台数", "売上高", "営業利益", "店舗数", "Glossy paper output", "Costco sales"])
    def test_other_metrics_are_ranked(self, metric):
        assert forms.gate_rank(_makers(metric=metric), ABCD) is None
