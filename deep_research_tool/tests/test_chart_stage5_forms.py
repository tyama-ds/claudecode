"""
Charts, stage 4b (two more forms for the enhanced style: the stacked
area — one entity's published breakdown over time — and the source
spread, a dot plot of what different sources say about the same number)
— the program side: both eligibility gates with every code, hints and
candidate counts, the final form of a panel (fallbacks, the one automatic
replacement), resolve and validate (the panel contracts the two renderers
draw), what the data layer keeps of the sources it did not choose, the
prompt, the computed facts, the verified text and chart_yield.json
through the real chart step.

Both forms sit under the stage-1 switch: classic, and enhanced with the
switch off, are exactly as before. No paid API, no network.
"""

import json
import math
from types import SimpleNamespace

import pytest

from deep_research_tool.chartkit import (NEW_FORMS, STAGE1_FORMS, STAGE2_FORMS, STAGE3_FORMS, STAGE4_FORMS,
                                         STAGE5_FORMS, forms, spec)
from deep_research_tool.chartkit.facts import apply_facts, panel_facts
from deep_research_tool.chartkit.grounding import ground_panel
from deep_research_tool.chartkit.spec import SpecError, panel_semantics, resolve, validate, validate_panels
from deep_research_tool.scripts import chart_census
from deep_research_tool.tests.test_chart_stage2_forms import (CLASSIC_PROMPT_SHA, FIVE, _build, _cmp, _data, _dp,
                                                              _sha, _src, _ts)

AREA_SUM = "積み上げた高さは、図に描いた内訳の合計です（出典に内訳のある項目のみ）"
AREA_BASIS = "斜線＝換算・二次の値"
AREA_PARTIAL = "内訳の合計は、全体の値より小さい期があります"
FISCAL = "会計年度ベースの期（暦年とずれる場合あり）"
SPREAD = "点は出典ごとの値です。平均や中央値などは計算していません（出典によって定義や範囲が異なる場合があります）"
CHOSEN = "二重丸＝本文と他の図で使っている値"
SAME = "どの出典も同じ値です"
FISCAL_MIXED = "年度の値と暦年の値が混ざっています（出典によって対象の期間が異なります）"
STACKED = ["stacked_bar", "stacked_hbar"]
ZERO = dict.fromkeys(("donut", "slope", "line_period", "ridge", "scatter", "heatmap", "flow", "bubble", "rank",
                      "area", "spread"), 0)
# the keys of a resolved panel the renderers read (the contracts)
AREA_KEYS = {"id", "form", "title", "unit", "caption", "judgment", "labels", "series", "notes",
             "x", "totals", "part_of", "decimals", "y_max"}
SPREAD_KEYS = {"id", "form", "title", "unit", "caption", "judgment", "labels", "series", "notes",
               "row_kind", "chosen", "x_range", "decimals"}
PIPELINE_KEYS = {"labels_ref", "form_requested"}            # what the pipeline adds for its own records
SERIES_KEYS = {"name", "role", "values", "basis", "sources", "values_ref", "unit", "source", "_data"}


# ----------------------------------------------------------------------
# hand-made chapter data (the shape of SectionCatalog.to_data(extended=True))
# ----------------------------------------------------------------------

YEARS = ["2021", "2022", "2023", "2024"]
JP, NA, EU = [400, 410, 400, 400], [200, 230, 270, 300], [100, 120, 150, 200]
KEYS = ["jp", "na", "eu"]
SHOWN = {"｜国内": "国内", "｜北米": "北米", "｜欧州": "欧州", "｜アジア": "アジア", "｜海外": "海外", "｜中国": "中国",
         "｜世界": "世界", "": ""}


def _by_period(labels):
    """One source per period (a company's report of that year)."""
    return [_src(f"ir{lab}") for lab in labels]


def _part(qualifier, values, labels=YEARS, entity="A社", metric="売上高", **kw):
    """One part of an entity's breakdown over time: '｜北米' (a region),
    '［自動車］' (a segment), '' (the reported total)."""
    shown = SHOWN.get(qualifier, qualifier.strip("［］"))
    kw.setdefault("sources", [None if v is None else s for v, s in zip(values, _by_period(labels))])
    d = _ts(labels, values, entity=entity, metric=metric + qualifier, **kw)
    d["name"] = f"{entity} {metric}" + (f"（{shown}）" if shown else "")
    return d


def _regions(**more):
    return _data(jp=_part("｜国内", JP), na=_part("｜北米", NA), eu=_part("｜欧州", EU), **more)


def _area(*parts, keys=None, **more):
    """The gate over hand-made parts p0, p1, … (``more``: other series
    of the chapter, e.g. the reported total)."""
    data = _data(**{f"p{i}": p for i, p in enumerate(parts)}, **more)
    return forms.gate_area(data, keys or [f"p{i}" for i in range(len(parts))])


def _two(a, b, va=(4, 3, 5), vb=(3, 2, 4), labels=("2022", "2023", "2024"), **more):
    return _area(_part(a, list(va), list(labels)), _part(b, list(vb), list(labels)), **more)


ROWS = ["A社", "B社", "C社"]


def _alt(value, eid, basis="二次", **src):
    return {"value": value, "basis": basis, "source": dict(_src(eid), **src)}


def _u(eid):
    """Who ``_src(eid)`` is in a layout: its page."""
    return f"https://{eid}.example/x"


def _said(values, others, labels=ROWS, kind="comparison", **kw):
    """One series whose rows other sources state too: ``others`` is, per
    row, [(value, evidence id)] or ready-made alternatives."""
    alts = [[_alt(*a) if isinstance(a, tuple) else a for a in row] for row in others]
    d = _cmp(labels, values, **kw) if kind == "comparison" else _ts(labels, values, entity="世界", **kw)
    d["alternatives"] = alts
    return d


def _shares(**kw):
    """Three companies' shipments; two more sources state A社's and B社's."""
    return _data(s=_said([120, 80, 45], [[(110, "e2"), (131, "e3")], [(85, "e2")], []],
                         unit="万台", metric="出荷台数", **kw))


def _spread(series):
    return forms.gate_spread(_data(s=series), ["s"])


def _panel(form, *keys, pid="p1", emphasis=None, **extra):
    p = {"id": pid, "form": form, "title": "A社の地域別売上高", "labels_ref": f"L_{keys[0]}",
         "series": [{"name": k, "values_ref": k, "role": "emphasis" if k == emphasis else "context"}
                    for k in keys],
         "caption": "出所（公表）", "judgment": "構成の変化を見る。"}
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
# area gate
# ----------------------------------------------------------------------

class TestAreaGate:
    def test_one_entitys_breakdown_over_time(self):
        d = _regions()
        assert forms.gate_area(d, KEYS) is None
        assert forms.gate_area(d, ["eu", "jp"]) is None              # any 2-6 of the parts, in any order
        assert forms.AREA_PARTS == (2, 6) and forms.AREA_PERIODS == (3, 24)
        assert forms._GATES["area"] is forms.gate_area

    def test_series_count(self):
        d = _regions()
        assert forms.gate_area(d, ["jp"]) == "series_count"
        assert forms.gate_area(d, []) == forms.gate_area(d, ["jp", "nope"]) == "unresolved"
        names = ["国内", "北米", "欧州", "中国", "インド", "中東", "南米"]
        parts = [_part(f"｜{n}", [1, 2, 3, 4]) for n in names]
        assert _area(*parts[:6]) is None                             # 6 parts
        assert _area(*parts) == "series_count"

    def test_not_time_and_mixed_granularity(self):
        d = _regions(c=dict(_cmp(YEARS, [1, 2, 3, 4], metric="売上高｜中国")))
        assert forms.gate_area(d, ["jp", "c"]) == "not_time"
        words = ["first", "second", "third"]
        assert _area(_part("｜国内", [1, 2, 3], words), _part("｜北米", [1, 2, 3], words)) == "not_time"
        quarters = ["2024Q1", "2024Q2", "2024Q3", "2024Q4"]
        assert _area(_part("｜国内", JP), _part("｜北米", NA, quarters)) == "mixed_gran"

    def test_one_entity(self):
        assert _area(_part("｜国内", JP), _part("｜北米", NA, entity="B社")) == "entity_mixed"
        # a total as the subject is what such a chart is about
        for whole in ("国内", "世界", "全社", "業界全体"):
            assert _area(_part("［太陽光］", JP, entity=whole, metric="発電量", unit="億kWh", base="kwh"),
                         _part("［風力］", NA, entity=whole, metric="発電量", unit="億kWh", base="kwh"),
                         all=_part("", [600, 640, 670, 700], entity=whole, metric="発電量", unit="億kWh",
                                   base="kwh")) is None, whole

    def test_not_a_breakdown(self):
        # the total among its parts, one part twice, another metric, a series without a metric
        assert _area(_part("", [7, 5, 9], YEARS[1:]), _part("｜国内", [4, 3, 5], YEARS[1:])) == "not_breakdown"
        assert _two("｜国内", "｜国内") == "not_breakdown"
        assert _area(_part("｜国内", JP), _part("｜北米", NA, metric="営業利益")) == "not_breakdown"
        blank = _part("｜北米", NA)
        blank["metric_key"] = ""
        assert _area(_part("｜国内", JP), blank) == "not_breakdown"

    @pytest.mark.parametrize("a, b", [("｜海外", "｜北米"), ("｜世界", "｜国内"), ("｜アジア", "｜中国"),
                                      ("｜国内", "｜日本"), ("［自動車］", "［合計］"), ("｜連結", "｜国内")])
    def test_overlapping_parts(self, a, b):
        assert _two(a, b) == "overlapping_parts"

    def test_regions_and_segments_are_not_mixed(self):
        assert _two("｜国内", "［自動車］") == "mixed_dimensions"

    def test_units(self):
        assert _area(_part("｜国内", JP), _part("｜北米", NA, unit="百万円")) == "unit_mixed"
        assert _area(_part("｜国内", JP), _part("｜北米", NA, base="ドル")) == "unit_mixed"
        pct = dict(unit="%", base="%")
        assert _area(_part("｜国内", [50, 40, 30, 30], **pct), _part("｜北米", [50, 60, 70, 70], **pct)) == "unit_percent"

    @pytest.mark.parametrize("metric, unit, base", [("販売単価", "円", "円"), ("営業利益率", "pt", "pt"),
                                                    ("PER", "倍", "倍"), ("売上高", "円/人", "円/人"),
                                                    ("平均年収", "万円", "円")])
    def test_only_amounts_add_up(self, metric, unit, base):
        kw = dict(metric=metric, unit=unit, base=base)
        assert _area(_part("｜国内", JP, **kw), _part("｜北米", NA, **kw)) == "not_additive"

    def test_an_entity_named_like_a_rate_is_still_an_entity(self):
        assert _area(_part("｜国内", JP, entity="平均商事"), _part("｜北米", NA, entity="平均商事")) is None

    def test_periods(self):
        assert _two("｜国内", "｜北米", (4, 3), (3, 2), ("2023", "2024")) == "too_few_periods"
        assert _two("｜国内", "｜北米") is None                                         # 3 periods
        months = [f"{y}-{m:02d}" for y in (2023, 2024, 2025) for m in range(1, 13)]
        value = list(range(1, 37))
        assert _area(_part("｜国内", value[:24], months[:24]), _part("｜北米", value[:24], months[:24])) is None
        assert _area(_part("｜国内", value[:25], months[:25]), _part("｜北米", value[:25], months[:25])) == "axis_too_long"
        far = ["1900", "2000", "2023", "2024"]
        assert _area(_part("｜国内", JP, far), _part("｜北米", NA, far)) == "axis_too_long"
        # a five-yearly statistic stays five-yearly: no gap
        five = ["2010", "2015", "2020"]
        assert _area(_part("｜国内", [1, 2, 3], five), _part("｜北米", [1, 2, 3], five)) is None

    def test_no_gap_is_bridged_or_read_as_zero(self):
        assert _area(_part("｜国内", JP), _part("｜北米", [200, None, 270, 300])) == "has_gap"
        assert _area(_part("｜国内", JP), _part("｜北米", [200, 230, 270, None])) == "has_gap"
        assert _area(_part("｜国内", JP), _part("｜北米", [200, 230, 270], YEARS[:3])) == "has_gap"
        assert _area(_part("｜国内", [400, 410, 400], ["2021", "2022", "2024"]),
                     _part("｜北米", [200, 230, 300], ["2021", "2022", "2024"])) == "has_gap"
        # NaN / inf is no number
        for hole in (float("nan"), float("inf")):
            assert _area(_part("｜国内", JP), _part("｜北米", [200, hole, 270, 300])) == "has_gap"

    def test_fiscal_and_calendar_quarters_are_not_mixed(self):
        q = ["2024Q1", "2024Q2", "2024Q3", "2024Q4"]
        assert _area(_part("｜国内", JP, q, fiscal=[True] * 4), _part("｜北米", NA, q)) == "fiscal_mixed"
        assert _area(_part("｜国内", JP, q, fiscal=[True] * 4), _part("｜北米", NA, q, fiscal=[True] * 4)) is None

    def test_negative_and_empty(self):
        assert _area(_part("｜国内", JP), _part("｜北米", [200, -1, 270, 300])) == "negative"
        assert _area(_part("｜国内", JP), _part("｜北米", [0, 0, 0, 0])) == "empty_part"
        assert _area(_part("｜国内", JP), _part("｜北米", [0, 0, 270, 300])) is None   # 0 in some periods is a value

    @pytest.mark.parametrize("tag, code", [("導出", "derived_values"), ("推定", "derived_values"),
                                           ("換算", None), ("二次", None)])
    def test_only_reported_cells(self, tag, code):
        assert _area(_part("｜国内", JP), _part("｜北米", NA, basis=["公表", tag, "公表", "公表"])) == code

    def test_no_forecast(self):
        srcs = _by_period(YEARS)
        srcs[3] = dict(srcs[3], forecast=True)
        assert _area(_part("｜国内", JP, sources=list(srcs)), _part("｜北米", NA, sources=list(srcs))) == "forecast"

    def test_all_parts_of_a_period_from_one_source(self):
        other = _by_period(YEARS)
        other[1] = _src("research")
        assert _area(_part("｜国内", JP), _part("｜北米", NA, sources=other)) == "multi_source_period"
        none = _by_period(YEARS)
        none[2] = {"url": "", "evidence_id": "", "title": "t"}
        assert _area(_part("｜国内", JP, sources=list(none)), _part("｜北米", NA, sources=list(none))) == "no_source"
        # one source for every period is as good
        same = [_src("book")] * 4
        assert _area(_part("｜国内", JP, sources=same), _part("｜北米", NA, sources=same)) is None

    def test_a_breakdown_by_segment_needs_the_reported_total(self):
        car, fin = _part("［自動車］", [5, 6, 7, 8]), _part("［金融］", [1, 1, 2, 2])
        assert _area(car, fin) == "no_total"
        assert _area(car, fin, all=_part("", [7, 8, 10, 11])) is None
        assert _area(car, fin, all=_part("", [7, 8, None, 11])) == "no_total"           # a period without it
        assert _area(car, fin, all=_part("", [7, 8, 10, 11], entity="B社")) == "no_total"
        assert _area(car, fin, all=_part("", [7, 8, 10, 11], base="ドル")) == "no_total"
        quarters = ["2021Q4", "2022Q4", "2023Q4", "2024Q4"]
        assert _area(car, fin, all=_part("", [7, 8, 10, 11], quarters)) == "no_total"   # another granularity
        # regions need none
        assert forms.gate_area(_regions(), KEYS) is None

    def test_the_parts_never_exceed_the_reported_total(self):
        def gate(total, **kw):
            return forms.gate_area(_regions(all=_part("", total, **kw)), KEYS)
        assert gate([700, 760, 820, 900]) is None
        assert gate([700, 760, 820, 890]) is None                    # within 2 %: rounding
        assert gate([700, 760, 820, 880]) == "exceeds_total"
        assert gate([600, 760, 820, 900]) == "exceeds_total"         # in any period
        assert gate([700, None, None, 900]) is None                  # checked where it is reported
        # a total written in another scale is rescaled first (0.09 兆円 = 900 億円)
        assert gate([0.07, 0.076, 0.082, 0.09], unit="兆円") is None
        assert gate([0.07, 0.076, 0.082, 0.08], unit="兆円") == "exceeds_total"
        assert forms.area_reported_totals(_regions(all=_part("", [0.07, 0.076, 0.082, 0.09], unit="兆円")), KEYS) == \
            pytest.approx({"2021": 700.0, "2022": 760.0, "2023": 820.0, "2024": 900.0})
        assert forms.area_reported_totals(_regions(), KEYS) == {}

    @pytest.mark.parametrize("data, keys", [(None, ["a"]), ({}, ["a"]), ({"a": 1}, ["a", "a"]), ({"a": {}}, "a"),
                                            ({"a": {"values": [1], "labels_ref": "L"}, "L": ["x"]}, ["a", "a"])])
    def test_never_raises(self, data, keys):
        assert forms.gate_area(data, keys) in ("unresolved", "not_time")
        assert forms.area_groups(data) == [] and forms.area_part_names(data, keys) == ("", [])
        assert forms.area_reported_totals(data, keys) == {}


# ----------------------------------------------------------------------
# spread gate
# ----------------------------------------------------------------------

class TestSpreadGate:
    def test_what_several_sources_say(self):
        d = _shares()
        assert forms.gate_spread(d, ["s"]) is None
        assert forms.SPREAD_ROWS == (1, 8) and forms.SPREAD_SOURCES == (2, 6)
        assert forms._GATES["spread"] is forms.gate_spread
        code, lay = forms.spread_layout(d, "s")
        assert code is None and lay["row_kind"] == "entity" and lay["labels"] == ROWS
        assert lay["sources"] == [_u("e1"), _u("e2"), _u("e3")]      # the source of most rows first
        assert [{sid: (dot["value"], dot["chosen"]) for sid, dot in row.items()} for row in lay["rows"]] == [
            {_u("e1"): (120.0, True), _u("e2"): (110.0, False), _u("e3"): (131.0, False)},
            {_u("e1"): (80.0, True), _u("e2"): (85.0, False)}, {_u("e1"): (45.0, True)}]
        assert lay["fiscal_mixed"] is False
        assert (lay["more_rows"], lay["single_rows"], lay["left_values"]) == (0, 0, 0)

    def test_rows_of_a_time_series_are_periods(self):
        late = _said([6000, 1500, 3600], [[(5200, "e3")], [(1700, "e2"), (1900, "e3")], [(4000, "e2")]],
                     labels=["2035", "2025", "2030"], kind="time", unit="万台", metric="EV販売台数")
        code, lay = forms.spread_layout(_data(s=late), "s")
        assert code is None and lay["row_kind"] == "period" and lay["labels"] == ["2025", "2030", "2035"]
        assert [row[_u("e1")]["value"] for row in lay["rows"]] == [1500.0, 3600.0, 6000.0]
        assert lay["sources"] == [_u("e1"), _u("e2"), _u("e3")]      # e2 and e3 cover two rows: first seen first
        bad = dict(late, _labels=["2035", "later", "2030"])
        assert _spread(bad) == "not_time"
        assert _spread(dict(late, _labels=["2035", "2025Q1", "2030"])) == "mixed_gran"

    def test_exactly_one_series(self):
        d = _data(s=_shares()["s"] | {"_labels": ROWS}, t=_shares()["s"] | {"_labels": ROWS})
        assert forms.gate_spread(d, ["s", "t"]) == "series_count"
        assert forms.gate_spread(d, []) == forms.gate_spread(d, ["nope"]) == "unresolved"
        assert forms.gate_spread(d, ["s"]) is None

    def test_kind_and_unit(self):
        s = _shares()["s"] | {"_labels": ROWS}
        assert _spread(dict(s, kind="other")) == "unknown_kind"
        assert _spread(dict(s, unit="")) == _spread(dict(s, unit=None)) == _spread(dict(s, unit=" ")) == "unit_unknown"
        assert _spread(dict(s, _labels=["A社", "A社", "C社"])) == "duplicate_entity"

    def test_no_row_with_two_sources(self):
        assert _spread(_said([120, 80, 45], [[], [], []])) == "no_spread_rows"
        assert _spread(_cmp(ROWS, [120, 80, 45])) == "no_spread_rows"                   # nothing kept at all
        # the same source again is not a second source
        assert _spread(_said([120, 80, 45], [[(110, "e1")], [(85, "e1")], []])) == "no_spread_rows"
        # a value the program worked out is no source's value
        derived = [[_alt(110, "e2", "導出"), _alt(131, "e3", "推定")], [], []]
        assert _spread(_said([120, 80, 45], derived)) == "no_spread_rows"
        # nor a value without a source
        nameless = [[{"value": 110, "basis": "二次", "source": {"url": "", "title": "", "evidence_id": ""}},
                     {"value": 131, "basis": "二次", "source": None}, {"value": 99, "basis": "二次"}, "x"], [], []]
        assert _spread(_said([120, 80, 45], nameless)) == "no_spread_rows"

    def test_at_least_three_dots(self):
        assert _spread(_said([120], [[(110, "e2")]], labels=["A社"])) == "too_few_points"
        assert _spread(_said([120], [[(110, "e2"), (131, "e3")]], labels=["A社"])) is None      # 1 row
        assert _spread(_said([120, 80], [[(110, "e2")], [(85, "e2")]], labels=ROWS[:2])) is None
        # a row only one of the sources states is drawn too: it is the third dot
        assert _spread(_said([120, 80], [[(110, "e2")], []], labels=ROWS[:2])) is None

    def test_two_to_six_sources(self):
        def row(n):
            return [(100 + i, f"e{i}") for i in range(2, n + 1)]
        assert _spread(_said([120], [row(6)], labels=["A社"])) is None
        assert _spread(_said([120], [row(7)], labels=["A社"])) == "too_many_sources"
        # over the rows drawn, not per row
        assert _spread(_said([120, 80, 45], [row(3), [(1, "e4"), (2, "e5")], [(3, "e6"), (4, "e7")]])) == \
            "too_many_sources"

    def test_one_dot_per_source_and_row(self):
        twice = _said([120, 80, 45], [[(110, "e2"), (111, "e2"), (131, "e3")], [(85, "e2")], []])
        _code, lay = forms.spread_layout(_data(s=twice), "s")
        assert {sid: dot["value"] for sid, dot in lay["rows"][0].items()} == {
            _u("e1"): 120.0, _u("e2"): 110.0, _u("e3"): 131.0}

    def test_a_value_that_is_no_number_is_left_out_and_counted(self):
        odd = _said([120, 80, 45], [[(float("nan"), "e2"), (131, "e3")], [("85", "e2")], [(float("inf"), "e4")]])
        code, lay = forms.spread_layout(_data(s=odd), "s")
        assert code is None and lay["left_values"] == 3 and lay["sources"] == [_u("e1"), _u("e3")]
        assert lay["labels"] == ROWS and [len(row) for row in lay["rows"]] == [2, 1, 1]

    def test_the_chosen_value_may_be_no_dot(self):
        # the catalog chose a value the program worked out: the other sources' dots stay, unmarked
        s = _said([120, 80, 45], [[(110, "e2"), (131, "e3")], [(85, "e2")], []], basis=["導出", "公表", "公表"])
        code, lay = forms.spread_layout(_data(s=s), "s")
        assert code is None and set(lay["rows"][0]) == {_u("e2"), _u("e3")}
        assert not any(dot["chosen"] for dot in lay["rows"][0].values())
        assert lay["sources"] == [_u("e2"), _u("e1"), _u("e3")]

    def test_more_than_eight_rows(self):
        labels = [f"{c}社" for c in "ABCDEFGHJKL"]
        # J社 and L社 have three sources; among the others the widest apart are kept
        others = [[(100 + 5 * i, "e2")] for i in range(11)]
        others[8].append((300, "e3"))
        others[10].append((300, "e3"))
        code, lay = forms.spread_layout(_data(s=_said([100] * 11, others, labels=labels)), "s")
        assert code is None and len(lay["labels"]) == 8
        assert lay["labels"] == ["D社", "E社", "F社", "G社", "H社", "J社", "K社", "L社"]   # in the series' order
        assert (lay["more_rows"], lay["single_rows"]) == (3, 0)
        eight = _said([100] * 8, [[(90, "e2")]] * 8, labels=labels[:8])
        code, lay = forms.spread_layout(_data(s=eight), "s")
        assert code is None and len(lay["labels"]) == 8 and lay["more_rows"] == 0

    def test_rows_with_a_single_source(self):
        # drawn while the whole series fits and the source is one of the chart's
        labels = [f"{c}社" for c in "ABCDEFGHJ"]
        others = [[(90, "e2")], [(70, "e2")]] + [[] for _ in range(6)]
        code, lay = forms.spread_layout(_data(s=_said([100] * 8, others, labels=labels[:8])), "s")
        assert code is None and lay["labels"] == labels[:8] and lay["single_rows"] == 0
        code, lay = forms.spread_layout(_data(s=_said([100] * 9, others + [[]], labels=labels)), "s")
        assert code is None and lay["labels"] == labels[:2] and lay["single_rows"] == 7
        # a single row of a source the chart does not have is not drawn
        lone = _said([120, 80, 45], [[(110, "e2")], [(85, "e2")], []])
        lone["sources"] = [_src(), _src(), _src("e9")]
        code, lay = forms.spread_layout(_data(s=lone), "s")
        assert code is None and lay["labels"] == ROWS[:2] and lay["single_rows"] == 1

    def test_nothing_is_asked_of_the_values(self):
        # negative values, a 1 : 1000 range, coinciding dots, a total among the rows
        s = _said([-120, 0.5, 45, 900], [[(110, "e2")], [(500, "e2")], [(45, "e2")], [(905, "e3")]],
                  labels=ROWS + ["合計"])
        code, lay = forms.spread_layout(_data(s=s), "s")
        assert code is None and lay["labels"] == ROWS + ["合計"]

    def test_a_fiscal_year_beside_a_calendar_year_is_flagged(self):
        def lay(others, **kw):
            code, out = forms.spread_layout(_data(s=_said([120, 80, 45], others, unit="万台", **kw)), "s")
            assert code is None
            return out
        fy = dict(_alt(110, "e2"), fiscal_differs=True)
        assert lay([[fy, (131, "e3")], [(85, "e2")], []])["fiscal_mixed"] is True
        assert lay([[(110, "e2"), (131, "e3")], [(85, "e2")], []])["fiscal_mixed"] is False
        # only what is drawn counts: the chosen value is no dot, the two others agree with each other
        both = [[fy, dict(_alt(131, "e3"), fiscal_differs=True)], [(85, "e2")], []]
        assert lay(both, basis=["導出", "公表", "公表"])["fiscal_mixed"] is False
        assert lay(both)["fiscal_mixed"] is True
        # anything but True is no flag
        assert lay([[dict(_alt(110, "e2"), fiscal_differs="yes"), (131, "e3")], [], []])["fiscal_mixed"] is False

    def test_who_a_source_is(self):
        sid = forms.spread_source_id
        # the page first: two pieces of evidence from one page are one source
        page = "https://a.example/x"
        assert sid({"evidence_id": "ev1", "url": page, "title": "T"}) == page
        assert sid({"evidence_id": "ev2", "url": page, "title": "another reading"}) == page
        for spelled in ("HTTPS://A.Example/x", page + "/", page + "#table-3", " " + page + " ",
                        page + "?utm_source=mail"):
            assert sid({"evidence_id": "ev9", "url": spelled}) == page, spelled
        # another page, another host, another query: another source
        others = {sid({"url": u, "evidence_id": "ev1", "title": "T"}) for u in (
            "https://a.example/y", "https://www.a.example/x", "https://a.example/x?year=2024",
            "http://a.example/x")}
        assert len(others) == 4 and page not in others
        assert sid({"url": "https://a.example/x?b=2&a=1"}) == sid({"url": "https://a.example/x?a=1&b=2"})
        # no URL: the evidence, then the title
        assert sid({"evidence_id": "ev1", "url": "", "title": "T"}) == sid({"evidence_id": "ev1"}) == "ev1"
        assert sid({"url": "", "title": " T "}) == "|T"
        assert sid({"url": "", "title": ""}) == sid(None) == sid("x") == sid({}) == ""
        assert sid({"url": "not a url"}) == "not a url"
        assert forms.canonical_url(None) == forms.canonical_url("") == forms.canonical_url(" ") == ""
        assert forms.canonical_url("https://A.example") == forms.canonical_url("https://a.example/") == \
            "https://a.example"
        assert forms.canonical_url(5) == "5" and forms.canonical_url("http://[bad") == "http://[bad"

    def test_one_page_is_one_source(self):
        # (review) two evidence ids of ONE page were two sources: a spread of a page against itself
        page = {"url": "https://research.example.com/report", "title": "調査レポート"}
        s = _said([120, 80, 45], [[], [], []], unit="万台")
        s["sources"] = [dict(page, evidence_id=f"ev{i}") for i in range(3)]
        s["alternatives"] = [[_alt(110, "ev8", url=page["url"] + "#p2"), _alt(131, "ev9", url=page["url"] + "/")],
                             [_alt(85, "ev8", url="HTTPS://Research.Example.com/report")], []]
        assert forms.spread_layout(_data(s=s), "s") == ("no_spread_rows", {})
        assert _spread(s) == "no_spread_rows" and forms.spread_series(_data(s=s)) == []
        assert "spread の条件を満たしません（no_spread_rows）" in _reason(_spread_panel(), _data(s=s))
        # the same evidence id on two pages (a crawl that numbers per site) is two sources
        s["alternatives"] = [[_alt(110, "ev0", url="https://other.example.com/a")],
                             [_alt(85, "ev0", url="https://other.example.com/a")], []]
        code, lay = forms.spread_layout(_data(s=s), "s")
        assert code is None and lay["sources"] == [page["url"], "https://other.example.com/a"]
        assert [len(row) for row in lay["rows"]] == [2, 2, 1]
        # without a URL the evidence id tells sources apart, as before
        s["sources"] = [{"evidence_id": "e1", "url": "", "title": "t"}] * 3
        s["alternatives"] = [[{"value": 110, "basis": "二次", "source": {"evidence_id": "e2", "title": "t"}}],
                             [{"value": 85, "basis": "二次", "source": {"evidence_id": "e1", "title": "u"}}], []]
        code, lay = forms.spread_layout(_data(s=s), "s")
        assert code is None and lay["sources"] == ["e1", "e2"] and [len(row) for row in lay["rows"]] == [2, 1, 1]

    @pytest.mark.parametrize("data, key", [(None, "a"), ({}, "a"), ({"a": 1}, "a"), ({"a": {}}, ["a"]),
                                           ({"a": {"values": [1], "labels_ref": "L", "kind": "comparison",
                                                   "unit": "x", "alternatives": 5, "sources": "s"}, "L": ["x"]}, "a")])
    def test_never_raises(self, data, key):
        code, lay = forms.spread_layout(data, key)
        assert code in ("unresolved", "no_spread_rows") and lay == {}
        assert forms.gate_spread(data, [key] if isinstance(key, str) else key) in ("unresolved", "no_spread_rows")
        assert forms.spread_series(data) == []


# ----------------------------------------------------------------------
# hints and counts
# ----------------------------------------------------------------------

class TestHints:
    @staticmethod
    def _d():
        return _regions(all=_part("", [700, 760, 820, 900]),
                        car=_part("［自動車］", [500, 560, 600, 660]), fin=_part("［金融］", [200, 200, 220, 240]),
                        b1=_part("｜国内", JP, entity="B社"), b2=_part("｜北米", NA, entity="B社"),
                        q=_part("｜中国", [1, 2, 3], ["2024Q1", "2024Q2", "2024Q3"]),
                        s=_shares()["s"] | {"_labels": ROWS})

    def test_area_groups(self):
        d = self._d()
        assert forms.area_groups(d) == [["jp", "na", "eu"], ["b1", "b2"], ["car", "fin"]]
        for members in forms.area_groups(d):
            assert forms.gate_area(d, members) is None
        hints = forms.drawable_forms(d)
        for key in KEYS:
            assert hints[key] == {"forms": ["line_xy", "bar", "area"] + STACKED, "area_group": "a1"}
        assert hints["b1"]["area_group"] == hints["b2"]["area_group"] == "a2"
        assert hints["car"]["area_group"] == hints["fin"]["area_group"] == "a3"
        for key in ("all", "q", "s"):
            assert "area" not in hints[key]["forms"] and "area_group" not in hints[key]

    def test_a_group_is_the_whole_set_or_nothing(self):
        # seven regions: the gate takes 2-6, and no subset is searched
        names = ["国内", "北米", "欧州", "中国", "インド", "中東", "南米"]
        seven = _data(**{f"p{i}": _part(f"｜{n}", [1, 2, 3, 4]) for i, n in enumerate(names)})
        assert forms.area_groups(seven) == []
        # the whole among the regions is left out first
        d = _regions(w=_part("｜世界", [700, 760, 820, 900]))
        assert forms.area_groups(d) == [KEYS]
        # an overlap is not searched around
        d = _regions(ov=_part("｜海外", [300, 350, 420, 500]))
        assert forms.area_groups(d) == []
        # limited to the series shown
        assert forms.area_groups(_regions(), ["jp", "na"]) == [["jp", "na"]]
        assert forms.area_groups(_regions(), ["jp"]) == []

    def test_spread_hint(self):
        d = self._d()
        assert forms.spread_series(d) == ["s"]
        hints = forms.drawable_forms(d)
        assert hints["s"] == {"forms": ["bar", "hbar", "spread"] + STACKED}
        assert all("spread" not in h["forms"] for key, h in hints.items() if key != "s")
        # only a series whose gate passes is offered
        few = _data(s=_said([120], [[(110, "e2")]], labels=["A社"]))
        assert forms.spread_series(few) == [] and "spread" not in forms.drawable_forms(few)["s"]["forms"]
        late = _said([1500, 3600, 6000], [[(1700, "e2")], [(4000, "e2")], []], labels=["2025", "2030", "2035"],
                     kind="time")
        assert forms.drawable_forms(_data(s=late))["s"]["forms"] == ["line_xy", "bar", "spread"] + STACKED

    def test_candidate_counts(self):
        d = self._d()
        counts = forms.candidate_counts(d)
        # (the quarterly series is a line over sub-year periods, as before)
        assert counts == dict(ZERO, line_period=1, area=3, spread=1) and list(counts) == list(ZERO)
        assert list(counts)[-2:] == ["area", "spread"]
        assert chart_census.census_stage1(d) == counts
        assert forms.candidate_counts({}) == ZERO


# ----------------------------------------------------------------------
# the final form of a panel
# ----------------------------------------------------------------------

class TestChooseForm:
    @staticmethod
    def _d():
        est = _part("｜欧州", EU, basis=["公表", "推定", "公表", "公表"])
        return _regions(all=_part("", [700, 760, 820, 900]),
                        est=est, ov=_part("｜海外", [300, 350, 420, 500]),
                        gap=_part("｜中国", [50, None, 70, 80]), neg=_part("｜中国", [50, -5, 70, 80]),
                        other=_part("｜北米", NA, entity="B社"),
                        car=_part("［自動車］", [500, 560, 600, 660]), fin=_part("［金融］", [200, 200, 220, 240]),
                        big=_part("［自動車］", [900, 900, 900, 950], entity="C社"),
                        big2=_part("［金融］", [200, 200, 220, 240], entity="C社"),
                        ctot=_part("", [1000, 1000, 1000, 1000], entity="C社"),
                        short=_part("｜北米", NA[:3], YEARS[:3]), short2=_part("｜国内", JP[:3], YEARS[:3]),
                        p4=_part("｜中国", [1, 1, 1, 1]), p5=_part("｜インド", [2, 2, 2, 2]),
                        s=_shares()["s"] | {"_labels": ROWS},
                        plain=_cmp(ROWS, [120, 80, 45], unit="万台", metric="出荷台数"))

    @pytest.mark.parametrize("requested, keys, expected", [
        # a requested area whose gate passes is never replaced
        ("area", KEYS, ("area", None, None)),
        ("area", ["jp", "na"], ("area", None, None)),
        ("area", ["car", "fin"], ("area", None, None)),
        ("area", ["short", "short2"], ("area", None, None)),
        # the gate fails: stacked bars where the series can be stacked as they are…
        ("area", ["jp", "est"], ("stacked_bar", "area_unfit:derived_values", None)),
        # …but never a stack that would mislead as bars too
        ("area", ["na", "ov"], ("area", None, "overlapping_parts")),
        ("area", ["jp", "car"], ("area", None, "mixed_dimensions")),
        ("area", ["all", "jp"], ("area", None, "not_breakdown")),
        ("area", ["jp", "gap"], ("area", None, "has_gap")),
        ("area", ["jp", "other"], ("area", None, "entity_mixed")),
        ("area", ["big", "big2"], ("area", None, "exceeds_total")),
        ("area", ["jp", "neg"], ("area", None, "negative")),            # (no stacked bar has a negative part)
        ("area", ["jp"], ("area", None, "series_count")),
        ("area", ["jp", "short"], ("area", None, "has_gap")),
        ("area", ["jp", "plain"], ("area", None, "not_time")),
        # a spread has no fallback
        ("spread", ["s"], ("spread", None, None)),
        ("spread", ["plain"], ("spread", None, "no_spread_rows")),
        ("spread", ["s", "plain"], ("spread", None, "series_count")),
        ("spread", ["jp"], ("spread", None, "no_spread_rows")),
        # stacked bars over one entity's breakdown of 4 periods or more: an area
        ("stacked_bar", KEYS, ("area", "breakdown_over_time", None)),
        ("stacked_hbar", KEYS, ("area", "breakdown_over_time", None)),
        ("stacked_bar", ["jp", "na"], ("area", "breakdown_over_time", None)),
        ("stacked_bar", ["jp", "na", "eu", "p4", "p5"], ("area", "breakdown_over_time", None)),   # rejected before (5)
        # …not below, not when the gate fails, and no other form is replaced by the two
        ("stacked_bar", ["short", "short2"], ("stacked_bar", None, None)),      # 3 periods
        ("stacked_bar", ["jp", "est"], ("stacked_bar", None, None)),
        ("stacked_hbar", ["na", "ov"], ("stacked_hbar", None, None)),
        ("bar", KEYS, ("bar", None, None)),
        ("line_xy", KEYS, ("line_xy", None, None)),
        ("bar", ["s"], ("bar", None, None)),
        ("hbar", ["s"], ("hbar", None, None)),
        # unresolved keys come back unchanged
        ("area", ["jp", "nope"], ("area", None, None)),
        ("spread", ["nope"], ("spread", None, None)),
    ])
    def test_choose(self, requested, keys, expected):
        assert forms.choose_form(requested, keys, self._d()) == expected

    def test_rates_in_percent_are_never_stacked_instead(self):
        # (review) an area over % rates fell back to stacked bars: the bars added up margins
        def pct(metric, labels=YEARS, a="｜国内", b="｜北米"):
            kw = dict(unit="%", base="%", metric=metric, labels=labels)
            return _data(a=_part(a, [12, 13, 11, 14][:len(labels)], **kw),
                         b=_part(b, [8, 9, 10, 9][:len(labels)], **kw))
        for metric in ("営業利益率", "成長率", "普及率", "売上高"):
            d = pct(metric)
            assert forms.gate_area(d, ["a", "b"]) == "unit_percent", metric
            assert forms.choose_form("area", ["a", "b"], d) == ("area", None, "not_additive"), metric
            assert "area の条件を満たしません（not_additive）" in _reason(_panel("area", "a", "b"), d)
        # shares of one whole can still be stacked (never drawn as an area: the gate's code stays)
        for metric in ("売上構成比", "市場シェア", "revenue share"):
            d = pct(metric)
            assert forms.choose_form("area", ["a", "b"], d) == ("stacked_bar", "area_unfit:unit_percent", None), metric
        p = _one(_panel("area", "a", "b"), pct("売上構成比"))
        assert (p["form"], p["form_reason"]) == ("stacked_bar", "area_unfit:unit_percent")
        # one part that names a rate is enough
        d = pct("売上構成比")
        d["b"]["metric_key"] = "営業利益率｜北米"
        assert forms.choose_form("area", ["a", "b"], d)[0] == "area"
        # what stops the stack for another reason keeps that reason
        assert forms.choose_form("area", ["a", "b"], pct("営業利益率", a="｜北米", b="｜海外")) == \
            ("area", None, "overlapping_parts")
        # an amount is not touched by the rule
        assert forms.choose_form("area", ["jp", "est"], self._d()) == ("stacked_bar", "area_unfit:derived_values", None)

    def test_a_flow_over_rates_in_percent_is_not_stacked_either(self):
        def table(metric):
            kw = dict(unit="%", base="%", metric=metric + "｜国内")
            return _data(a=_cmp(ROWS, [12, 8, 15], **kw),
                         b=_cmp(ROWS, [10, 9, 11], **dict(kw, metric=metric + "｜北米")))
        d = table("営業利益率")
        assert forms.gate_flow(d, ["a", "b"]) == "unit_percent"
        assert forms.choose_form("flow", ["a", "b"], d) == ("flow", None, "not_additive")
        assert forms.choose_form("flow", ["a", "b"], table("売上構成比")) == \
            ("stacked_hbar", "flow_unfit:unit_percent", None)

    def test_a_fallback_never_stacks_what_fails_later_checks(self):
        # the first failing code is a forecast, but the parts also exceed the total: no bars either
        d = self._d()
        d["big"]["sources"] = [dict(s, forecast=True) for s in d["big"]["sources"]]
        d["big2"]["sources"] = [dict(s, forecast=True) for s in d["big2"]["sources"]]
        assert forms.gate_area(d, ["big", "big2"]) == "forecast"
        assert forms.choose_form("area", ["big", "big2"], d) == ("area", None, "forecast")
        # segments without the reported total, drawn from a forecast: the same
        d = _data(car=_part("［自動車］", [5, 6, 7, 8]), fin=_part("［金融］", [1, 1, 2, 2]))
        for key in ("car", "fin"):
            d[key]["sources"] = [dict(s, forecast=True) for s in d[key]["sources"]]
        assert forms.choose_form("area", ["car", "fin"], d) == ("area", None, "forecast")
        # a forecast alone can still be stacked bars (they mark forecasts as ever)
        d = _regions()
        for key in KEYS:
            d[key]["sources"] = [dict(s, forecast=True) for s in d[key]["sources"]]
        assert forms.choose_form("area", KEYS, d) == ("stacked_bar", "area_unfit:forecast", None)

    def test_through_the_validator(self):
        d = self._d()
        p = _one(_panel("area", "jp", "est"), d)
        assert (p["form"], p["form_requested"], p["form_reason"]) == ("stacked_bar", "area", "area_unfit:derived_values")
        assert "totals" not in p and "part_of" not in p
        p = _one(_panel("stacked_bar", *KEYS), d)
        assert (p["form"], p["form_requested"], p["form_reason"]) == ("area", "stacked_bar", "breakdown_over_time")
        for keys, code in ((["na", "ov"], "overlapping_parts"), (["jp", "gap"], "has_gap"),
                           (["big", "big2"], "exceeds_total"), (["jp"], "series_count")):
            assert f"area の条件を満たしません（{code}）" in _reason(_panel("area", *keys), d)
        assert "spread の条件を満たしません（no_spread_rows）" in _reason(_panel("spread", "plain"), d)
        assert "spread の条件を満たしません（series_count）" in _reason(_panel("spread", "s", "plain"), d)


# ----------------------------------------------------------------------
# resolve + validate: the area contract
# ----------------------------------------------------------------------

class TestResolveArea:
    def test_the_contract(self):
        d = _regions()
        d["na"]["basis"] = ["公表", "公表", "公表", "二次"]
        p = _one(_panel("area", "eu", "na", "jp", emphasis="eu", highlight=["2024"], y_max=5), d)
        assert set(p) == AREA_KEYS | PIPELINE_KEYS
        assert all(set(s) == SERIES_KEYS for s in p["series"])
        want = {"id": "p1", "form": "area", "title": "A社の地域別売上高", "unit": "億円",
                "caption": "出所（公表）", "judgment": "構成の変化を見る。",
                "labels": YEARS, "x": [2021.0, 2022.0, 2023.0, 2024.0], "part_of": "A社 売上高", "decimals": 0,
                "totals": [700.0, 760.0, 820.0, 900.0], "y_max": 972.0, "notes": [AREA_SUM, AREA_BASIS]}
        assert {k: p[k] for k in want} == want
        # the largest part of the last period is the bottom band; no part is the subject
        assert [(s["name"], s["role"], s["values"], s["basis"], s["values_ref"]) for s in p["series"]] == [
            ("国内", "context", [400.0, 410.0, 400.0, 400.0], ["公表"] * 4, "jp"),
            ("北米", "context", [200.0, 230.0, 270.0, 300.0], ["公表", "公表", "公表", "二次"], "na"),
            ("欧州", "context", [100.0, 120.0, 150.0, 200.0], ["公表"] * 4, "eu")]
        for s in p["series"]:
            assert [src["evidence_id"] for src in s["sources"]] == [f"ir{y}" for y in YEARS]
            assert all(type(v) is float for v in s["values"]) and s["unit"] == "億円"
        assert all(type(t) is float for t in p["totals"] + [p["y_max"]] + p["x"])
        assert p["form_requested"] == "area" and "form_reason" not in p
        validate([p], style="enhanced", new_forms=True)
        json.dumps(p, ensure_ascii=False)

    def test_order_and_ties(self):
        d = _data(a=_part("｜国内", [9, 1, 5]), b=_part("｜北米", [1, 1, 5]), c=_part("｜欧州", [1, 2, 7]),
                  e=_part("｜中国", [9, 1, 5]))
        for key in "abce":
            d[f"L_{key}"] = YEARS[1:]
        p = _one(_panel("area", "b", "a", "c", "e"), d)
        # by the last period; a tie: by the total over all periods, then as written
        assert [s["name"] for s in p["series"]] == ["欧州", "国内", "中国", "北米"]
        assert p["totals"] == [20.0, 5.0, 22.0] and p["y_max"] == 23.76

    def test_each_series_under_its_own_labels(self):
        d = _data(a=_part("｜国内", [400, 400, 410, 400], ["2024", "2023", "2022", "2021"]),
                  b=_part("｜北米", NA))
        p = _one(_panel("area", "a", "b"), d)
        assert p["labels"] == YEARS and p["series"][0]["values"] == [400.0, 410.0, 400.0, 400.0]
        assert p["totals"] == [600.0, 640.0, 670.0, 700.0]
        assert [src["evidence_id"] for src in p["series"][0]["sources"]] == ["ir2024", "ir2023", "ir2022", "ir2021"][::-1]

    def test_sub_year_periods(self):
        months = [f"{y}-{m:02d}" for y in (2023, 2024) for m in range(1, 13)]
        d = _data(a=_part("｜国内", [float(i) for i in range(10, 34)], months, fiscal=[True] * 24),
                  b=_part("｜北米", [0.5] * 24, months, fiscal=[True] * 24))
        p = _one(_panel("area", "a", "b"), d)
        assert p["labels"] == months and len(p["x"]) == 24 and p["x"][0] == 2023.0 and p["x"][-1] == 2024 + 11 / 12
        assert p["decimals"] == 1 and p["totals"][0] == 10.5 and p["totals"][-1] == 33.5
        assert p["notes"] == [AREA_SUM, FISCAL]                      # the form's own note first
        three = _data(a=_part("｜国内", [1, 2, 3], YEARS[1:]), b=_part("｜北米", [3, 2, 1], YEARS[1:]))
        assert _one(_panel("area", "a", "b"), three)["labels"] == YEARS[1:]

    def test_notes(self):
        def notes(**more):
            return _one(_panel("area", *KEYS), _regions(**more))["notes"]
        assert notes() == [AREA_SUM]
        assert notes(all=_part("", [700, 760, 820, 900])) == [AREA_SUM]
        assert notes(all=_part("", [700, 760, 820, 918])) == [AREA_SUM]              # 98 % and more: rounding
        assert notes(all=_part("", [700, 760, 820, 919])) == [AREA_SUM, AREA_PARTIAL]
        assert notes(all=_part("", [1000, None, None, None])) == [AREA_SUM, AREA_PARTIAL]
        assert notes(all=_part("", [1000, 1000, 1000, 1000], entity="B社")) == [AREA_SUM]
        d = _regions(all=_part("", [1000, 1000, 1000, 1000]))
        d["eu"]["basis"] = ["換算"] * 4
        p = _one(_panel("area", *KEYS), d)
        assert p["notes"] == [AREA_SUM, AREA_BASIS, AREA_PARTIAL]
        # the reported total is never drawn and never in the panel
        assert len(p["series"]) == 3 and p["totals"] == [700.0, 760.0, 820.0, 900.0]
        assert "1000" not in json.dumps(p, ensure_ascii=False)

    def test_names_are_the_sources(self):
        d = _data(a=_part("｜北米", NA), b=_part("｜欧州", EU), c=_part("｜国内", JP))
        d["a"]["name"], d["b"]["name"], d["c"]["name"] = "A社 Revenue (North America)", "A社 Revenue (EMEA)", \
            "A社 Revenue (Japan)"
        d["b"]["metric_key"], d["c"]["metric_key"] = "売上高［emea］", "売上高｜日本"
        # (a scope the data layer translated reads as the data layer names it, as for a flow)
        assert forms.area_part_names(d, ["a", "c"]) == ("A社 Revenue", ["北米", "日本"])
        assert forms.area_part_names(d, ["b", "a"]) == ("", [])                       # a segment and a region
        assert forms.area_part_names(_regions(), KEYS) == ("A社 売上高", ["国内", "北米", "欧州"])
        assert forms.area_part_names(_regions(), ["jp", "nope"]) == ("", [])
        # the LLM's names are never the band names
        p = _panel("area", *KEYS)
        for s in p["series"]:
            s["name"] = "B社"
        assert [s["name"] for s in _one(p, _regions())["series"]] == ["国内", "北米", "欧州"]
        # a breakdown of one segment by region says so
        seg = _data(a=_part("［自動車］｜国内", JP), b=_part("［自動車］｜北米", NA))
        seg["a"]["name"], seg["b"]["name"] = "A社 売上高（自動車・国内）", "A社 売上高（自動車・北米）"
        p = _one(_panel("area", "a", "b"), seg)
        assert p["part_of"] == "A社 売上高（自動車）" and [s["name"] for s in p["series"]] == ["国内", "北米"]

    def test_limits(self):
        # one dominant part with tiny ones, a part that is 0 in some periods, large numbers, decimals
        d = _data(a=_part("｜国内", [1250000, 1300000, 1400000]), b=_part("｜北米", [0, 0, 12.25]),
                  c=_part("｜欧州", [3, 0, 1]))
        for key in "abc":
            d[f"L_{key}"] = YEARS[1:]
        p = _one(_panel("area", "a", "b", "c"), d)
        assert [s["name"] for s in p["series"]] == ["国内", "北米", "欧州"]
        assert p["totals"] == [1250003.0, 1300000.0, 1400013.25] and p["decimals"] == 2
        assert p["y_max"] == pytest.approx(1400013.25 * 1.08) and p["series"][1]["values"] == [0.0, 0.0, 12.25]
        long = "アジア・パシフィックおよびその他の新興地域向け事業"
        d = _data(a=_part(f"［{long}］", [5, 6, 7, 8]), b=_part("［金融］", [1, 1, 2, 2]), t=_part("", [6, 7, 9, 10]))
        p = _one(_panel("area", "a", "b"), d)
        assert p["series"][0]["name"] == long

    def test_what_validate_refuses(self):
        def broken(change):
            p = json.loads(json.dumps(_one(_panel("area", *KEYS), _regions())))
            change(p)
            with pytest.raises(SpecError) as e:
                validate([p], style="enhanced", new_forms=True)
            return str(e.value)

        def set_(key, value):
            return lambda p: p.__setitem__(key, value)
        assert "totals が内訳の合計と一致しません" in broken(set_("totals", [700.0, 760.0, 820.0, 901.0]))
        assert "totals が内訳の合計と一致しません" in broken(set_("totals", [700.0, 760.0, 820.0]))
        assert "y_max が合計の最大と一致しません" in broken(set_("y_max", 900.0))
        assert "y_max が合計の最大と一致しません" in broken(lambda p: p.pop("y_max"))
        assert "積み上げの注記がありません" in broken(set_("notes", [AREA_BASIS, AREA_SUM]))
        assert "notes がありません" in broken(lambda p: p.pop("notes"))
        assert "part_of がありません" in broken(lambda p: p.pop("part_of"))
        assert "decimals がありません" in broken(set_("decimals", 3))
        assert "時点の時間軸が必要です" in broken(lambda p: p.pop("x"))
        assert "内訳は 2〜6 個です" in broken(lambda p: p.__setitem__("series", p["series"][:1]))
        assert "空白は描けません" in broken(lambda p: p["series"][1]["values"].__setitem__(2, None))
        assert "空白は描けません" in broken(lambda p: p["series"][1]["values"].__setitem__(2, -1.0))
        assert "値がすべて 0 です" in broken(lambda p: p["series"][2].__setitem__("values", [0.0] * 4))
        assert "長さが不一致です" in broken(lambda p: p["series"][0]["basis"].pop())
        assert "ラベルが重複しています" in broken(set_("labels", ["2021", "2021", "2023", "2024"]))

    def test_resolve_alone_never_draws_a_gap(self):
        # (the gate refuses these before; resolve + validate refuse them again)
        d = _data(a=_part("｜国内", JP), b=_part("｜北米", [200, None, 270, 300]))
        r = resolve([_panel("area", "a", "b")], d, new_forms=True)
        assert r[0]["series"][1]["values"] == [200.0, None, 270.0, 300.0] and r[0]["totals"] == []
        with pytest.raises(SpecError):
            validate(r, style="enhanced", new_forms=True)
        d = _data(a=_part("｜国内", JP), b=_part("｜北米", [200, float("nan"), 270, 300]))
        r = resolve([_panel("area", "a", "b")], d, new_forms=True)
        assert r[0]["series"][1]["values"][1] is None
        with pytest.raises(SpecError):
            validate(r, style="enhanced", new_forms=True)

    def test_without_the_switch_it_is_an_unknown_form(self):
        d = _regions()
        valid, rejected = validate_panels([_panel("area", *KEYS)], d, style="enhanced")
        assert not valid and "form が不正です（'area'）" in rejected[0][1]
        valid, rejected = validate_panels([_panel("area", *KEYS)], d, style="classic", new_forms=True)
        assert not valid and "form が不正です（'area'）" in rejected[0][1]
        # and a stacked bar stays a stacked bar
        valid, rejected = validate_panels([_panel("stacked_bar", *KEYS)], d, style="enhanced")
        assert not rejected and valid[0]["form"] == "stacked_bar" and "totals" not in valid[0]


# ----------------------------------------------------------------------
# resolve + validate: the spread contract
# ----------------------------------------------------------------------

def _forecasts():
    """Three sources' forecasts of one market for three years (the
    design's example): the catalog chose 調査会社A's twice and the
    institute's once."""
    def src(eid, title, host):
        return {"evidence_id": eid, "url": f"https://{host}/report", "title": title, "raw_text": "x",
                "forecast": True}
    iea = src("ev_iea", "IEA", "www.iea.org")
    firm = src("ev_a", "調査会社A", "a-research.example.com")
    long = src("ev_org", "世界のEV販売台数の長期見通しに関する調査レポート（2024年版）", "www.example.org")
    d = _ts(["2025", "2030", "2035"], [1700, 4000, 6000], entity="世界", unit="万台", metric="ev販売台数",
            base="台", sources=[iea, iea, firm])
    d["name"] = "世界 EV販売台数"
    d["alternatives"] = [[{"value": 1500, "basis": "公表", "source": firm}, {"value": 1900, "basis": "二次", "source": long}],
                         [{"value": 3600, "basis": "公表", "source": firm}],
                         [{"value": 5200, "basis": "二次", "source": long}]]
    return _data(s=d)


def _spread_panel(key="s", **extra):
    extra.setdefault("title", "世界のEV販売台数の予測")
    return _panel("spread", key, **extra)


class TestResolveSpread:
    def test_the_contract(self):
        p = _one(_spread_panel(emphasis="s", highlight=["2030"], y_max=9), _forecasts())
        assert set(p) == SPREAD_KEYS | PIPELINE_KEYS
        assert all(set(s) == SERIES_KEYS for s in p["series"])
        want = {"id": "p1", "form": "spread", "title": "世界のEV販売台数の予測", "unit": "万台",
                "caption": "出所（公表）", "judgment": "構成の変化を見る。",
                "labels": ["2025", "2030", "2035"], "row_kind": "period", "chosen": [1, 1, 0],
                "x_range": [1140.0, 6360.0], "decimals": 0, "notes": [SPREAD, CHOSEN]}
        assert {k: p[k] for k in want} == want
        # one series per source, the source of most rows first; a short title, else the host
        assert [(s["name"], s["role"], s["values"], s["basis"]) for s in p["series"]] == [
            ("調査会社A", "context", [1500.0, 3600.0, 6000.0], ["公表", "公表", "公表"]),
            ("IEA", "context", [1700.0, 4000.0, None], ["公表", "公表", None]),
            ("example.org", "context", [1900.0, None, 5200.0], ["二次", None, "二次"])]
        assert [[None if src is None else src["evidence_id"] for src in s["sources"]] for s in p["series"]] == [
            ["ev_a"] * 3, ["ev_iea", "ev_iea", None], ["ev_org", None, "ev_org"]]
        assert all(src is None or src["forecast"] is True for s in p["series"] for src in s["sources"])
        assert all(s["values_ref"] == "s" and s["unit"] == "万台" for s in p["series"])
        assert all(type(v) is float for s in p["series"] for v in s["values"] if v is not None)
        assert p["form_requested"] == "spread" and "form_reason" not in p
        validate([p], style="enhanced", new_forms=True)
        json.dumps(p, ensure_ascii=False)

    def test_rows_of_a_comparison_keep_the_series_order(self):
        p = _one(_spread_panel(title="出荷台数（2024年）"), _shares())
        assert p["row_kind"] == "entity" and p["labels"] == ROWS and p["chosen"] == [0, 0, 0]
        assert [(s["name"], s["values"]) for s in p["series"]] == [
            ("e1", [120.0, 80.0, 45.0]), ("e2", [110.0, 85.0, None]), ("e3", [131.0, None, None])]
        assert p["x_range"] == [38.12, 137.88] and p["notes"] == [SPREAD, CHOSEN]
        assert p["title"] == "出荷台数（2024年）" and p["unit"] == "万台"

    def test_nothing_is_computed(self):
        p = _one(_spread_panel(), _shares())
        text = json.dumps(p, ensure_ascii=False)
        # no mean (112 / 120.33…), no median (120), no range (21) anywhere in the panel
        for word in ("mean", "median", "average", "range\"", "consensus"):
            assert word not in text.replace("x_range", ""), word
        numbers = {v for s in p["series"] for v in s["values"] if v is not None}
        assert numbers == {120.0, 80.0, 45.0, 110.0, 85.0, 131.0}

    def test_the_chosen_source_may_be_missing(self):
        d = _shares(basis=["導出", "公表", "公表"])
        p = _one(_spread_panel(), d)
        assert p["chosen"] == [None, 1, 1] and p["notes"] == [SPREAD, CHOSEN]
        assert [(s["name"], s["values"]) for s in p["series"]] == [
            ("e2", [110.0, 85.0, None]), ("e1", [None, 80.0, 45.0]), ("e3", [131.0, None, None])]
        # no chosen dot at all: no note about a ring
        d = _data(s=_said([120, 80], [[(110, "e2"), (131, "e3")], [(85, "e2"), (70, "e3")]], labels=ROWS[:2],
                          basis=["推定", "導出"], unit="万台"))
        p = _one(_spread_panel(), d)
        assert p["chosen"] == [None, None] and p["notes"] == [SPREAD]

    def test_source_names(self):
        def named(*sources):
            first, rest = sources[0], sources[1:]
            s = _cmp(["A社"], [100], sources=[first], unit="万台")
            s["alternatives"] = [[{"value": 100 + i, "basis": "二次", "source": src} for i, src in enumerate(rest, 1)]]
            return [x["name"] for x in _one(_spread_panel(), _data(s=s))["series"]]

        def src(eid, title, url):
            return {"evidence_id": eid, "title": title, "url": url}
        long = "とても長い題名のページ：市場規模と将来予測に関する年次調査"
        assert len(long) > forms.SPREAD_NAME_MAX == 24
        assert named(src("a", "A総研", "https://a.example/x"), src("b", long, "https://www.b-lab.example/y"),
                     src("c", "", "https://c.example/z")) == ["A総研", "b-lab.example", "c.example"]
        # no two alike: two documents of one host, two with one title
        assert named(src("a", long, "https://a.example/1"), src("b", long + "2", "https://a.example/2"),
                     src("c", "年報", "https://c.example/z"), src("d", "年報", "https://d.example/z")) == \
            ["a.example", "a.example (2)", "年報（c.example）", "年報（d.example）"]
        # neither a short title nor a host: the title cut, or a number
        assert named(src("a", long, ""), src("b", "", ""), src("c", " 短い\n題名 ", "")) == \
            [long[:23] + "…", "出典2", "短い 題名"]
        exact = "x" * 24
        assert named(src("a", exact, "https://a.example/1"), src("b", exact + "x", "https://b.example/1"),
                     src("c", "c", "")) == [exact, "b.example", "c"]

    def test_sources_with_one_title_are_named_by_their_host(self):
        # (review) 「年報」「年報 (2)」 did not say whose report is which
        def named(*sources):
            s = _cmp(["A社"], [100], sources=[sources[0]], unit="万台")
            s["alternatives"] = [[{"value": 100 + i, "basis": "二次", "source": src}
                                  for i, src in enumerate(sources[1:], 1)]]
            return [x["name"] for x in _one(_spread_panel(), _data(s=s))["series"]]

        def src(eid, title, url):
            return {"evidence_id": eid, "title": title, "url": url}
        assert named(src("a", "年報", "https://www.a-corp.example/ir"), src("b", "年報", "https://b-corp.example/ir"),
                     src("c", "統計", "https://c.example/z")) == ["年報（a-corp.example）", "年報（b-corp.example）", "統計"]
        # the same host too (two pages of one site), or no URL: the counter
        other = src("z", "統計", "https://z.example/z")
        assert named(src("a", "年報", "https://a.example/2023"), src("b", "年報", "https://a.example/2024"), other) == \
            ["年報", "年報 (2)", "統計"]
        assert named(src("a", "年報", ""), src("b", "年報", ""), other) == ["年報", "年報 (2)", "統計"]
        # mixed: the host where it tells the source apart, the counter for the rest
        assert named(src("a", "年報", "https://a.example/2023"), src("b", "年報", "https://a.example/2024"),
                     src("c", "年報", "https://c.example/z"), src("d", "年報", "")) == \
            ["年報", "年報 (2)", "年報（c.example）", "年報 (3)"]
        # a title that is the host is not repeated; a made-up name never clashes with a real title
        assert named(src("a", "a.example", "https://a.example/1"), src("b", "a.example", "https://b.example/1"),
                     other) == ["a.example", "a.example（b.example）", "統計"]
        assert named(src("a", "年報 (2)", "https://z.example/1"), src("b", "年報", "https://a.example/1"),
                     src("c", "年報", "https://a.example/2")) == ["年報 (2)", "年報", "年報 (3)"]
        long = "x" * 25
        assert named(src("a", long, "https://a.example/1"), src("b", long, "https://a.example/2"),
                     src("c", "a.example", "https://c.example/1")) == \
            ["a.example", "a.example (2)", "a.example（c.example）"]

    def test_every_source_says_the_same(self):
        # (review) all dots on 0: x_range was [0.0, 0.0] and the panel the catalog offered was rejected
        zero = _data(s=_said([0, 0], [[(0, "e2")], [(0, "e2")]], labels=ROWS[:2], unit="件"))
        assert forms.spread_series(zero) == ["s"]
        p = _one(_spread_panel(), zero)
        assert p["x_range"] == [-1.0, 1.0] and p["notes"] == [SPREAD, CHOSEN, SAME] and p["decimals"] == 0
        validate([p], style="enhanced", new_forms=True)
        p = _one(_spread_panel(), _data(s=_said([0.0], [[(0.0, "e2"), (0, "e3")]], labels=["A社"], unit="%")))
        assert p["x_range"] == [-1.0, 1.0] and SAME in p["notes"]
        # any other single value had room already; the note says what the picture shows
        for v, want in ((5, [4.6, 5.4]), (-5, [-5.4, -4.6]), (0.25, [0.23, 0.27]), (1234567.8, [1135800.0, 1333330.0])):
            p = _one(_spread_panel(), _data(s=_said([v, v], [[(v, "e2")], [(v, "e2")]], labels=ROWS[:2], unit="万台")))
            assert p["x_range"] == want and p["x_range"][0] < v < p["x_range"][1], v
            assert p["notes"] == [SPREAD, CHOSEN, SAME]
        # huge and tiny values: still an axis with the value inside
        for v in (1e300, -1e300, 1e-300, 5e-324):
            p = _one(_spread_panel(), _data(s=_said([v], [[(v, "e2"), (v, "e3")]], labels=["A社"], unit="台")))
            lo, hi = p["x_range"]
            assert lo < hi and lo <= v <= hi and math.isfinite(lo) and math.isfinite(hi), v
        # one row agreeing is not all of them agreeing
        assert SAME not in _one(_spread_panel(), _shares())["notes"]
        part = _data(s=_said([5, 7], [[(5, "e2")], [(7, "e2")]], labels=ROWS[:2], unit="万台"))
        assert SAME not in _one(_spread_panel(), part)["notes"]

    def test_fiscal_and_calendar_years_are_said_to_be_mixed(self):
        s = _said([120, 80, 45], [[dict(_alt(110, "e2"), fiscal_differs=True), (131, "e3")], [(85, "e2")], []],
                  unit="万台")
        p = _one(_spread_panel(), _data(s=s))
        assert p["notes"] == [SPREAD, CHOSEN, FISCAL_MIXED] and set(p) == SPREAD_KEYS | PIPELINE_KEYS
        assert FISCAL_MIXED == forms.SPREAD_FISCAL_NOTE and SAME == forms.SPREAD_SAME_NOTE
        assert FISCAL_MIXED not in _one(_spread_panel(), _shares())["notes"]
        # before the notes of what is left out
        labels = [f"{c}社" for c in "ABCDEFGHJKL"]
        others = [[dict(_alt(100 + 5 * i, "e2"), fiscal_differs=True)] for i in range(9)] + [[], []]
        p = _one(_spread_panel(), _data(s=_said([100] * 11, others, labels=labels, unit="万台")))
        assert p["notes"][:3] == [SPREAD, CHOSEN, FISCAL_MIXED] and len(p["notes"]) == 5

    def test_counts_of_what_is_left_out(self):
        labels = [f"{c}社" for c in "ABCDEFGHJKL"]
        others = [[(100 + 5 * i, "e2")] for i in range(9)] + [[], [(float("nan"), "e3")]]
        p = _one(_spread_panel(), _data(s=_said([100] * 11, others, labels=labels, unit="万台")))
        assert len(p["labels"]) == 8 and p["labels"] == labels[1:9]
        assert p["notes"] == [SPREAD, CHOSEN, "出典が複数ある行のうち、出典の多い 8 行を描いています（ほか 1 行）",
                              "出典が 1 つだけの 2 行は描いていません", "数値として読めない値 1 件は描いていません"]

    def test_limits(self):
        # 6 sources in 1 row, coinciding dots, negative values, a 1 : 1000 range, decimals
        row = [(-3.25, "e2"), (120, "e3"), (120, "e4"), (0.12, "e5"), (-120, "e6")]
        p = _one(_spread_panel(), _data(s=_said([120], [row], labels=["A社"], unit="万台")))
        assert len(p["series"]) == 6 and p["labels"] == ["A社"] and p["chosen"] == [0] and p["decimals"] == 2
        assert [s["values"] for s in p["series"]] == [[120.0], [-3.25], [120.0], [120.0], [0.12], [-120.0]]
        assert p["x_range"] == [-139.2, 139.2]
        wide = _said([1000, 1], [[(1, "e2")], [(1000, "e2")]], labels=ROWS[:2], unit="万台")
        assert _one(_spread_panel(), _data(s=wide))["x_range"] == [0.0, 1080.0]
        same = _said([5, 5], [[(5, "e2")], [(5, "e2")]], labels=ROWS[:2], unit="万台")
        assert _one(_spread_panel(), _data(s=same))["x_range"] == [4.6, 5.4]           # all dots on one value
        # large values a hair apart: the axis is rounded to 6 digits, never to inside the dots
        near = _said([1234567.8], [[(1234567.9, "e2"), (1234567.85, "e3")]], labels=["A社"], unit="台")
        p = _one(_spread_panel(), _data(s=near))
        assert p["x_range"][0] <= 1234567.8 and 1234567.9 <= p["x_range"][1] and p["x_range"][0] < p["x_range"][1]

    def test_what_validate_refuses(self):
        def broken(change):
            p = json.loads(json.dumps(_one(_spread_panel(), _forecasts())))
            change(p)
            with pytest.raises(SpecError) as e:
                validate([p], style="enhanced", new_forms=True)
            return str(e.value)

        def set_(key, value):
            return lambda p: p.__setitem__(key, value)
        assert "出典ごとの値の注記がありません" in broken(set_("notes", [CHOSEN, SPREAD]))
        assert "二重丸の注記が chosen と一致しません" in broken(set_("notes", [SPREAD]))
        assert "二重丸の注記が chosen と一致しません" in broken(set_("chosen", [None, None, None]))
        assert "chosen が系列と一致しません" in broken(set_("chosen", [1, 1]))
        assert "chosen が系列と一致しません" in broken(set_("chosen", [1, 2, 0]))      # no value there
        assert "chosen が系列と一致しません" in broken(set_("chosen", [1, 1, 3]))
        assert "chosen が系列と一致しません" in broken(set_("chosen", [True, 1, 0]))
        assert "x_range がありません" in broken(set_("x_range", [2000.0, 6360.0]))     # a dot outside
        assert "x_range がありません" in broken(set_("x_range", [6360.0, 1140.0]))
        assert "x_range がありません" in broken(lambda p: p.pop("x_range"))
        assert "row_kind がありません" in broken(set_("row_kind", "rows"))
        assert "decimals がありません" in broken(lambda p: p.pop("decimals"))
        assert "出典は 2〜6 個です" in broken(lambda p: p.__setitem__("series", p["series"][:1]))
        assert "出典の名前が重複しています" in broken(lambda p: p["series"][1].__setitem__("name", "調査会社A"))
        assert "値は数値か空白だけです" in broken(lambda p: p["series"][1]["values"].__setitem__(2, float("nan")))
        assert "値は数値か空白だけです" in broken(lambda p: p["series"][1]["basis"].__setitem__(2, "公表"))
        assert "値がすべて空です" in broken(lambda p: p["series"][2].update(
            values=[None] * 3, basis=[None] * 3, sources=[None] * 3))
        assert "行は 1〜8 個です" in broken(lambda p: (p.__setitem__("labels", []), [
            s.update(values=[], basis=[], sources=[]) for s in p["series"]]))
        assert "長さが不一致です" in broken(lambda p: p["series"][0]["sources"].pop())

    def test_resolve_alone_refuses_what_the_gate_refuses(self):
        plain = _data(s=_cmp(ROWS, [120, 80, 45]))
        with pytest.raises(SpecError, match="spread の条件を満たしません（no_spread_rows）"):
            resolve([_spread_panel()], plain, new_forms=True)
        two = _data(s=_shares()["s"] | {"_labels": ROWS}, t=_cmp(ROWS, [1, 2, 3]))
        d = dict(two, L_t=ROWS)
        with pytest.raises(SpecError, match="spread の系列は 1 本です"):
            resolve([_panel("spread", "s", "t")], d, new_forms=True)

    def test_two_panels_over_two_series_are_not_duplicates(self):
        d = _data(s=_shares()["s"] | {"_labels": ROWS}, t=_shares()["s"] | {"_labels": ROWS})
        d["t"]["labels_ref"] = "L_s"
        panels = [_spread_panel("s", pid="a"), _spread_panel("t", pid="b"), _spread_panel("s", pid="c")]
        valid, rejected = validate_panels(panels, d, style="enhanced", new_forms=True)
        assert [p["id"] for p in valid] == ["a", "b"]
        assert "同じ系列・同じ形式のパネルが重複しています" in rejected[0][1]

    def test_without_the_switch_it_is_an_unknown_form(self):
        for kw in ({"style": "enhanced"}, {"style": "classic", "new_forms": True}):
            valid, rejected = validate_panels([_spread_panel()], _shares(), **kw)
            assert not valid and "form が不正です（'spread'）" in rejected[0][1]


# ----------------------------------------------------------------------
# facts, captions, the verified text
# ----------------------------------------------------------------------

_COMPUTED = ("データ:", "増加", "減少", "横ばい", "→", "最大は", "最小は", "平均", "中央値", "差は", "幅", "レンジ")


class TestFacts:
    def test_area_gets_no_computed_sentence(self):
        p = _one(_panel("area", *KEYS, judgment="北米の伸びを見る。"), _regions())
        assert panel_facts(p)["kind"] == "multi"
        record = apply_facts(p, "enhanced")
        assert "fact_added" not in record and "conflict" not in record and p["judgment"] == "北米の伸びを見る。"
        assert not any(w in p["judgment"] + p["caption"] for w in _COMPUTED)
        assert p["caption"] == "出所（公表）　出所（データ）: ir2021、ir2022、ir2023 ほか1件（公表12）。"
        assert p["title"] == "A社の地域別売上高（億円）"
        classic = _one(_panel("area", *KEYS), _regions())
        assert apply_facts(classic, "classic") == {} and classic["caption"] == "出所（公表）"

    def test_spread_gets_no_computed_sentence(self):
        p = _one(_spread_panel(judgment="出典による違いを見る。"), _forecasts())
        assert panel_facts(p)["kind"] == "multi"
        record = apply_facts(p, "enhanced")
        assert "fact_added" not in record and "conflict" not in record and p["judgment"] == "出典による違いを見る。"
        assert not any(w in p["judgment"] + p["caption"] for w in _COMPUTED)
        # every source is named, and what is a forecast is said
        assert p["caption"] == ("出所（公表）　出所（データ）: 調査会社A、IEA、世界のEV販売台数の長期見通しに関する調査レポート（202…"
                                "（公表5・二次2）。予測値: 2025・2030・2035。")

    def test_a_judgment_about_the_largest_is_not_checked_against_one_source(self):
        p = _one(_spread_panel(judgment="A社が最大。"), _shares())
        assert apply_facts(p, "enhanced").get("conflict") is None and p["judgment"] == "A社が最大。"

    def test_the_verified_text_of_an_area_lists_every_part(self):
        from deep_research_tool.report.semantic_manifest import _series_lines
        sem = panel_semantics(_one(_panel("area", *KEYS), _regions()))
        assert list(sem) == ["form", "title", "unit", "labels", "series", "series_detail", "highlight",
                             "caption", "judgment"]
        assert sem["form"] == "area" and sem["unit"] == "億円" and sem["labels"] == YEARS and sem["highlight"] == []
        assert sem["series"] == {"国内": [400.0, 410.0, 400.0, 400.0], "北米": [200.0, 230.0, 270.0, 300.0],
                                 "欧州": [100.0, 120.0, 150.0, 200.0]}
        assert [x["values_ref"] for x in sem["series_detail"]] == KEYS
        # the stack totals are sums of these cells: not part of the verified content
        assert _series_lines(sem, "ja") == ["- 国内: 2021=400.0; 2022=410.0; 2023=400.0; 2024=400.0",
                                           "- 北米: 2021=200.0; 2022=230.0; 2023=270.0; 2024=300.0",
                                           "- 欧州: 2021=100.0; 2022=120.0; 2023=150.0; 2024=200.0"]

    def test_the_verified_text_of_a_spread_lists_rows_by_sources(self):
        from deep_research_tool.report.semantic_manifest import _series_lines
        sem = panel_semantics(_one(_spread_panel(), _forecasts()))
        assert sem["form"] == "spread" and sem["unit"] == "万台" and sem["labels"] == ["2025", "2030", "2035"]
        assert sem["series"] == {"調査会社A": [1500.0, 3600.0, 6000.0], "IEA": [1700.0, 4000.0, None],
                                 "example.org": [1900.0, None, 5200.0]}
        # a gap is left out, never printed as a value
        assert _series_lines(sem, "ja") == ["- 調査会社A: 2025=1500.0; 2030=3600.0; 2035=6000.0",
                                           "- IEA: 2025=1700.0; 2030=4000.0",
                                           "- example.org: 2025=1900.0; 2035=5200.0"]
        assert [x["basis"] for x in sem["series_detail"]] == [["公表"] * 3, ["公表", "公表", None],
                                                              ["二次", None, "二次"]]

    def test_the_report_text(self):
        from deep_research_tool.report.figure_table_generator import Figure, FigureType
        from deep_research_tool.report.semantic_manifest import figure_semantics_markdown
        p = _one(_spread_panel(), _forecasts())
        fig = Figure(figure_id=p["id"], figure_type=FigureType.CHART, title=p["title"], caption=p["caption"],
                     section_id="1", chart_data=panel_semantics(p))
        text = figure_semantics_markdown(SimpleNamespace(figures=[fig], tables=[]))
        assert "- IEA: 2025=1700.0; 2030=4000.0" in text and "軸・単位: 万台" in text

    def test_grounding_checks_every_sources_own_quote(self):
        def quoted(src, text):
            return dict(src, raw_text=text)
        d = _forecasts()
        s = d["s"]
        s["sources"] = [quoted(src, f"{v}万台") for src, v in zip(s["sources"], s["values"])]
        for alts in s["alternatives"]:
            for a in alts:
                a["source"] = quoted(a["source"], f"{a['value']}万台")
        s["alternatives"][0][1]["source"]["raw_text"] = "2,100万台"          # not what the dot shows
        g = ground_panel(_one(_spread_panel(), d), lambda _e, _u: None)
        assert g["checked"] == 7 and [(i["series"], i["label"], i["value"]) for i in g["issues"]] == [
            ("example.org", "2025", 1900.0)]
        a = _regions()
        for key in KEYS:
            a[key]["sources"] = [quoted(src, f"売上高は{v}億円") for src, v in zip(a[key]["sources"], a[key]["values"])]
        g = ground_panel(_one(_panel("area", *KEYS), a), lambda _e, _u: None)
        assert g == {"checked": 12, "issues": []}                     # the cells; a total is not a quoted number


# ----------------------------------------------------------------------
# prompt
# ----------------------------------------------------------------------

class TestPrompt:
    def test_forms_per_style(self):
        assert STAGE5_FORMS == ("area", "spread") == forms.STAGE5_FORMS
        assert NEW_FORMS == forms.NEW_FORMS == \
            STAGE1_FORMS + STAGE2_FORMS + STAGE3_FORMS + STAGE4_FORMS + STAGE5_FORMS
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
        assert "area" not in old and "spread" not in old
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
        for word in ("area_group", "bubble_size", "scatter_with", "ridge_group", "flow_group", "{max_panels}"):
            assert word in guide, word
        assert guide.count("{") == guide.count("}") and guide.count("（") == guide.count("）")
        assert guide.count("(") == guide.count(")")
        assert guide.count("=area") == guide.count("=spread") == 1

    def test_what_the_rules_say(self):
        ja, en = (spec.STYLE_GUIDES["enhanced_forms"][k] for k in ("ja", "en"))
        assert "内訳（地域別・事業別など）の推移を積み上げて見せる=area（同じ area_group の時系列を 2〜6 本" in ja
        assert "すべての内訳にすべての期の値が要る" in ja and "積み上げた高さは図に描いた内訳の合計" in ja
        assert "出典ごとに値が違うことを見せる=spread（系列はちょうど 1 本。forms に spread がある系列だけ" in ja
        assert "平均・中央値・幅などは計算されない" in ja and "area にも 3 時点以上が要る" in ja
        assert "spread の系列は 1 本だけ書く" in ja
        assert "stacked=area (2-6 time series of one area_group, one series per part" in en
        assert "the height of the stack is the sum of the parts drawn and the chart says so" in en
        assert "what different sources say about the same item=spread (exactly 1 series" in en
        assert "no mean, median or range is computed" in en and "An area needs 3 periods too" in en
        # the earlier rules are still there
        assert "3 つ目の指標を円の面積として加える=bubble（系列はちょうど 3 本" in ja and "rank にも 3 時点以上が要る" in ja
        assert "「各社×内訳」の帯で見せる=flow" in ja and "A rank needs 3 periods too" in en
        assert "it is not a diagram of money or goods moving" in en


# ----------------------------------------------------------------------
# data layer: real catalogs built from evidence
# ----------------------------------------------------------------------

AREA_YEARS = (2021, 2022, 2023, 2024)
A_IR = "https://a-corp.example.com/ir"
IEA, FIRM_A, ORG, BANK = ("https://www.iea.org/reports/ev", "https://a-research.example.com/ev",
                          "https://www.example.org/ev-outlook", "https://bank.example.net/note")


def _said_by(url, eid, title, year, value, unit="万台", **kw):
    kw.setdefault("is_forecast", True)
    dp = _dp("世界", "EV販売台数", year, value, unit, url=url, evidence_id=eid, **kw)
    dp.source_title = title
    return dp


def _points():
    """A社's own report of four years (sales by region, by segment and
    in all), B社's sales by region without a gap-free history, and what
    four sources forecast for one market in 2025 / 2030 / 2035."""
    pts = []
    for y, jp, na, eu, car, fin in zip(AREA_YEARS, JP, NA, EU, (500, 560, 600, 660), (200, 200, 220, 240)):
        ir = dict(url=A_IR, evidence_id=f"ir{y}")
        pts += [_dp("A社", "売上高（国内）", y, jp, **ir), _dp("A社", "売上高（北米）", y, na, **ir),
                _dp("A社", "売上高（欧州）", y, eu, **ir), _dp("A社", "売上高", y, jp + na + eu, **ir),
                _dp("A社", "売上高（自動車）", y, car, **ir), _dp("A社", "売上高（金融）", y, fin, **ir)]
    for y, jp, na in ((2021, 90, 30), (2022, 95, 35), (2024, 99, 50)):
        ir = dict(url="https://b-corp.example.com/ir", evidence_id=f"b{y}")
        pts += [_dp("B社", "売上高（国内）", y, jp, **ir), _dp("B社", "売上高（北米）", y, na, **ir)]
    pts += [_said_by(IEA, "ev_iea", "IEA", 2025, 1700), _said_by(IEA, "ev_iea", "IEA", 2030, 4000),
            _said_by(FIRM_A, "ev_a", "調査会社A", 2025, 1500), _said_by(FIRM_A, "ev_a", "調査会社A", 2030, 3600),
            _said_by(FIRM_A, "ev_a", "調査会社A", 2035, 6000),
            _said_by(ORG, "ev_org", "EV outlook: a long-term view of the market", 2025, 1900),
            _said_by(ORG, "ev_org", "EV outlook: a long-term view of the market", 2035, 5200),
            # the same forecast written in another scale, by a fourth source
            _said_by(BANK, "ev_bank", "Bank note", 2030, 0.41, "億台")]
    return pts


def _named(cat):
    return {s.name: k for k, s in cat.series.items()}


def _others(series):
    return [[(a["value"], a["basis"], a["source"]["evidence_id"]) for a in alts] for alts in series.alternatives]


class TestDataLayer:
    def test_what_is_kept_of_the_sources_not_chosen(self):
        cat = _build(_points(), new_forms=True)
        ev = cat.series[_named(cat)["世界 EV販売台数"]]
        assert (ev.kind, ev.unit, ev.values) == ("time", "万台", [1500.0, 3600.0, 6000.0])
        assert [s["evidence_id"] for s in ev.sources] == ["ev_a"] * 3
        # one value per other source, in the series' display unit, with the tag of ITS source;
        # a value written in another scale is rescaled and tagged 換算
        assert _others(ev) == [[(1900.0, "二次", "ev_org"), (1700.0, "二次", "ev_iea")],
                               [(4100.0, "換算", "ev_bank"), (4000.0, "二次", "ev_iea")],
                               [(5200.0, "二次", "ev_org")]]
        bank = ev.alternatives[1][0]["source"]
        assert bank == {"url": BANK, "title": "Bank note", "evidence_id": "ev_bank", "raw_text": "0.41億台",
                        "value": 0.41, "unit": "億台", "forecast": True}
        assert set(ev.sources[0]) == set(bank)                       # the shape of a chosen value's source
        data = cat.to_data(extended=True)
        assert data[ev.key]["alternatives"] == ev.alternatives
        assert data[ev.key]["alternatives"] is not ev.alternatives
        json.dumps(data, ensure_ascii=False)
        # a series nobody else speaks about keeps an empty list per value
        jp = cat.series[_named(cat)["A社 売上高（国内）"]]
        assert jp.alternatives == [[], [], [], []]

    def test_the_plain_output_does_not_change(self):
        on, off = _build(_points(), new_forms=True), _build(_points())
        assert on.to_data() == off.to_data()
        assert not any("alternatives" in s for s in on.to_data().values() if isinstance(s, dict))
        assert all(s.alternatives == [] for s in off.series.values())
        assert all(src is None or "alternatives" not in src for s in on.series.values() for src in s.sources)
        # without the new forms the extended data keeps nothing either
        assert all(s["alternatives"] == [] for s in off.to_data(extended=True).values() if isinstance(s, dict)
                   and "values" in s)
        assert forms.spread_series(off.to_data(extended=True)) == []

    def test_only_what_a_source_states_for_exactly_that_item(self):
        def kept(*more, entity="世界"):
            pts = [_said_by(IEA, "ev_iea", "IEA", y, v, extraction_confidence=0.95)
                   for y, v in ((2025, 1700), (2030, 4000))]
            for dp in more:
                dp.subject = entity if dp.subject == "世界" else dp.subject
            for dp in pts:
                dp.subject = entity
            cat = _build(pts + list(more), new_forms=True)
            return _others(next(iter(cat.series.values())))
        # the same source again (another page of it, another reading) is no second source
        assert kept(_said_by(IEA, "ev_iea", "IEA", 2030, 4100)) == [[], []]
        # two readings of one other source: one value
        assert kept(_said_by(ORG, "ev_org", "o", 2030, 3900), _said_by(ORG, "ev_org", "o", 2030, 3950,
                                                                       extraction_confidence=0.9)) == \
            [[], [(3950.0, "二次", "ev_org")]]
        # a value the program worked out is nobody's statement
        assert kept(_said_by(ORG, "ev_org", "o", 2030, 3900, is_derived=True)) == [[], []]
        assert kept(_said_by(ORG, "ev_org", "o", 2030, 3900, is_derived=True, raw_text="interpolated")) == [[], []]
        # a value over another year range is another item
        assert kept(_said_by(ORG, "ev_org", "o", 2030, 3900, date_context="2025-2030")) == [[], []]
        # a value without a source is no dot
        nobody = _said_by(ORG, "", "", 2030, 3900)
        nobody.source_url = ""
        assert kept(nobody) == [[], []]
        # another year, another entity, another metric: other cells
        assert kept(_said_by(ORG, "ev_org", "o", 2031, 3900)) == [[], [], []]
        other = _said_by(ORG, "ev_org", "o", 2030, 3900)
        other.subject = "欧州"
        assert kept(other) == [[], []]
        # a subject nobody names is not known to be the same subject
        assert kept(_said_by(ORG, "ev_org", "o", 2030, 3900), entity="") == [[], []]
        # an actual value wins over a forecast (enhanced); the forecast is kept as what its source says
        assert kept(_said_by("https://www.stat.go.jp/x", "ev_gov", "統計", 2030, 4200, is_forecast=False)) == \
            [[], [(4000.0, "二次", "ev_iea")]]

    def test_two_readings_of_one_page_are_one_source(self):
        # (review) the evidence id came before the URL: one page read twice was two sources
        def kept(*more):
            pts = [_said_by(IEA, "ev_iea", "IEA", y, v, extraction_confidence=0.95)
                   for y, v in ((2025, 1700), (2030, 4000))]
            return _others(next(iter(_build(pts + list(more), new_forms=True).series.values())))
        for url in (IEA, IEA + "#fig2", IEA + "/", "HTTPS://WWW.IEA.ORG/reports/ev", IEA + "?utm_source=x"):
            assert kept(_said_by(url, "ev_iea_2", "IEA", 2030, 4100)) == [[], []], url
        # two evidence ids of another page: one value of it
        assert kept(_said_by(ORG, "ev_org", "o", 2030, 3900),
                    _said_by(ORG + "#s3", "ev_org_2", "o", 2030, 3950, extraction_confidence=0.9)) == \
            [[], [(3950.0, "二次", "ev_org_2")]]
        # another page of the same site is another source; so is one evidence id on two pages
        assert kept(_said_by(IEA + "-2023", "ev_iea", "IEA", 2030, 4100)) == [[], [(4100.0, "二次", "ev_iea")]]
        # no URL: the evidence id
        a, b = _said_by(ORG, "ev_x", "o", 2030, 3900), _said_by(ORG, "ev_x", "o", 2030, 3950)
        c = _said_by(ORG, "ev_y", "o", 2030, 3800)
        for dp in (a, b, c):
            dp.source_url = ""
        assert sorted(x[2] for x in kept(a, b, c)[1]) == ["ev_x", "ev_y"]
        # through the gate: the page against itself is no spread
        pts = [_said_by(IEA, f"ev{i}", "IEA", y, v) for i, (y, v) in enumerate(
            ((2025, 1700), (2030, 4000), (2025, 1750), (2030, 4100), (2035, 6000)))]
        cat = _build(pts, new_forms=True)
        assert forms.spread_series(cat.to_data(extended=True)) == []

    def test_a_fiscal_quarter_is_not_the_calendar_quarter(self):
        # (review) FY2024 Q1 (April-June for many) was a dot beside the calendar Q1
        def q(url, eid, n, value, **kw):
            return _said_by(url, eid, eid, 2024, value, quarter=str(n), is_forecast=False, **kw)
        pts = [q(IEA, "ev_iea", n, v, extraction_confidence=0.95) for n, v in ((1, 100), (2, 110), (3, 120))]
        pts += [q(ORG, "ev_org", 1, 90), q(FIRM_A, "ev_a", 1, 70, date_context="FY2024 Q1"),
                q(BANK, "ev_bank", 2, 75, date_context="2024年度 第2四半期")]
        ts = next(iter(_build(pts, new_forms=True).series.values()))
        assert ts.fiscal == [False] * 3 and _others(ts) == [[(90.0, "二次", "ev_org")], [], []]
        assert not any("fiscal_differs" in a for alts in ts.alternatives for a in alts)
        # the chosen value is the fiscal one: the calendar ones are left out instead
        for dp in pts[:3]:
            dp.date_context = "FY2024"
        ts = next(iter(_build(pts, new_forms=True).series.values()))
        assert ts.fiscal == [True] * 3
        assert _others(ts) == [[(70.0, "二次", "ev_a")], [(75.0, "二次", "ev_bank")], []]

    def test_a_fiscal_year_beside_a_calendar_year_is_kept_and_marked(self):
        pts = [_said_by(IEA, "ev_iea", "IEA", y, v, is_forecast=False, extraction_confidence=0.95)
               for y, v in ((2023, 100), (2024, 110))]
        pts += [_said_by(ORG, "ev_org", "o", 2024, 105, is_forecast=False, date_context="2024年度"),
                _said_by(BANK, "ev_bank", "b", 2024, 108, is_forecast=False),
                _said_by(BANK, "ev_bank", "b", 2023, 99, is_forecast=False)]
        cat = _build(pts, new_forms=True)
        ts = next(iter(cat.series.values()))
        assert _others(ts) == [[(99.0, "二次", "ev_bank")], [(108.0, "二次", "ev_bank"), (105.0, "二次", "ev_org")]]
        assert [[a.get("fiscal_differs") for a in alts] for alts in ts.alternatives] == [[None], [None, True]]
        data = cat.to_data(extended=True)
        assert data[ts.key]["alternatives"] == ts.alternatives
        assert all("fiscal_differs" not in s for s in data.values() if isinstance(s, dict))    # per alternative only
        p = _one(_spread_panel(ts.key, labels_ref=ts.labels_ref), data)
        assert p["labels"] == ["2023", "2024"] and p["notes"] == [SPREAD, CHOSEN, FISCAL_MIXED]
        # all sources on the fiscal year: nothing is mixed
        for dp in pts:
            dp.date_context = "2024年度" if dp.year == 2024 else "2023年度"
        cat = _build(pts, new_forms=True)
        ts = next(iter(cat.series.values()))
        assert not any("fiscal_differs" in a for alts in ts.alternatives for a in alts)
        assert _one(_spread_panel(ts.key, labels_ref=ts.labels_ref), cat.to_data(extended=True))["notes"] == \
            [SPREAD, CHOSEN]

    def test_rows_of_a_comparison(self):
        pts = [_dp(e, "出荷台数", 2024, v, "万台", url=f"https://{e[0].lower()}-corp.example.com/ir",
                   evidence_id=f"ir_{e}") for e, v in (("A社", 120), ("B社", 80), ("C社", 45))]
        pts += [_dp("A社", "出荷台数", 2024, 1100, "千台", url="https://research.example.com/r", evidence_id="ev_r"),
                _dp("B社", "出荷台数", 2024, 85, "万台", url="https://research.example.com/r", evidence_id="ev_r"),
                _dp("A社", "出荷台数", 2024, 131, "万台", url="https://news.example.com/n", evidence_id="ev_n")]
        cat = _build(pts, new_forms=True)
        cmp_ = cat.series[_named(cat)["出荷台数 2024"]]
        assert cat.labels[cmp_.labels_ref] == ROWS and cmp_.values == [120.0, 80.0, 45.0]
        assert _others(cmp_) == [[(131.0, "二次", "ev_n"), (110.0, "換算", "ev_r")], [(85.0, "二次", "ev_r")], []]
        data = cat.to_data(extended=True)
        assert forms.gate_spread(data, [cmp_.key]) is None
        p = _one(_spread_panel(cmp_.key, labels_ref=cmp_.labels_ref, title="出荷台数（2024年）"), data)
        # C社 is stated by its own report only — a source the chart has no other dot of: not drawn
        assert p["labels"] == ROWS[:2] and p["chosen"] == [1, 3] and p["row_kind"] == "entity"
        assert [(s["name"], s["values"], s["basis"]) for s in p["series"]] == [
            ("research.example.com", [110.0, 85.0], ["換算", "二次"]),
            ("a-corp.example.com", [120.0, None], ["二次", None]),
            ("news.example.com", [131.0, None], ["二次", None]),
            ("b-corp.example.com", [None, 80.0], [None, "二次"])]
        assert p["notes"] == [SPREAD, CHOSEN, "出典が 1 つだけの 1 行は描いていません"]
        # an undated comparison has no period: nothing is kept for it
        undated = [_dp(e, "出荷台数", None, v, "万台", evidence_id=f"u{i}", url=f"https://u{i}.example.com/")
                   for i, (e, v) in enumerate((("A社", 120), ("B社", 80), ("A社", 110), ("B社", 70)))]
        cat = _build(undated, new_forms=True)
        assert all(a == [] for s in cat.series.values() for a in s.alternatives)

    def test_real_names_make_an_area_and_a_spread(self):
        cat = _build(_points(), new_forms=True)
        data, key = cat.to_data(extended=True), _named(cat)
        regions = [key[f"A社 売上高（{r}）"] for r in ("国内", "北米", "欧州")]
        segments = [key[f"A社 売上高（{s}）"] for s in ("自動車", "金融")]
        b = [key[f"B社 売上高（{r}）"] for r in ("国内", "北米")]
        ev = key["世界 EV販売台数"]
        assert forms.gate_area(data, regions) is None and forms.gate_area(data, segments) is None
        assert forms.gate_area(data, b) == "has_gap"                 # B社 reports no 2023
        assert forms.gate_area(data, regions + segments[:1]) == "mixed_dimensions"
        assert forms.gate_area(data, regions + [key["A社 売上高"]]) == "not_breakdown"
        assert forms.gate_area(data, [regions[0], b[1]]) == "entity_mixed"
        assert {frozenset(g) for g in forms.area_groups(data)} == {frozenset(regions), frozenset(segments)}
        assert forms.gate_spread(data, [ev]) is None and forms.spread_series(data) == [ev]
        # (A社 and B社 by region in 2021 / 2022 / 2024 are breakdown tables too)
        assert forms.candidate_counts(data) == dict(ZERO, flow=3, area=2, spread=1)
        assert forms.area_reported_totals(data, regions) == {str(y): float(t) for y, t in
                                                             zip(AREA_YEARS, (700, 760, 820, 900))}
        p = _one({"id": "p1", "form": "area", "title": "A社の地域別売上高", "labels_ref": data[regions[0]]["labels_ref"],
                  "series": [{"name": k, "values_ref": k, "role": "context"} for k in regions],
                  "caption": "c", "judgment": "j"}, data)
        assert p["part_of"] == "A社 売上高" and p["labels"] == [str(y) for y in AREA_YEARS]
        assert [(s["name"], s["values"]) for s in p["series"]] == [
            ("国内", [float(v) for v in JP]), ("北米", [float(v) for v in NA]), ("欧州", [float(v) for v in EU])]
        assert p["totals"] == [700.0, 760.0, 820.0, 900.0] and p["notes"] == [AREA_SUM, AREA_BASIS]
        s = _one(_spread_panel(ev, labels_ref=data[ev]["labels_ref"]), data)
        assert s["labels"] == ["2025", "2030", "2035"] and s["row_kind"] == "period" and s["chosen"] == [0, 0, 0]
        assert [(x["name"], x["values"], x["basis"]) for x in s["series"]] == [
            ("調査会社A", [1500.0, 3600.0, 6000.0], ["二次"] * 3),
            ("example.org", [1900.0, None, 5200.0], ["二次", None, "二次"]),
            ("IEA", [1700.0, 4000.0, None], ["二次", "二次", None]),
            ("Bank note", [None, 4100.0, None], [None, "換算", None])]
        assert s["x_range"] == [1140.0, 6360.0] and s["notes"] == [SPREAD, CHOSEN] and s["unit"] == "万台"

    def test_catalog_hints(self):
        cat = _build(_points(), new_forms=True)
        plain = {it["name"]: it for it in cat.catalog_for_prompt()}
        hinted = {it["name"]: it for it in cat.catalog_for_prompt(forms=True)}
        extra = ("forms", "ridge_group", "scatter_with", "flow_group", "bubble_size", "area_group")
        assert all(not set(extra) & set(it) for it in plain.values())
        assert {n: {k: v for k, v in it.items() if k not in extra} for n, it in hinted.items()} == plain
        regions = [hinted[f"A社 売上高（{r}）"] for r in ("国内", "北米", "欧州")]
        segments = [hinted[f"A社 売上高（{s}）"] for s in ("自動車", "金融")]
        assert all("area" in it["forms"] for it in regions + segments)
        assert len({it["area_group"] for it in regions}) == 1 == len({it["area_group"] for it in segments})
        assert regions[0]["area_group"] != segments[0]["area_group"]
        for name in ("A社 売上高", "B社 売上高（国内）", "世界 EV販売台数"):
            assert "area" not in hinted[name]["forms"] and "area_group" not in hinted[name]
        assert [n for n, it in hinted.items() if "spread" in it["forms"]] == ["世界 EV販売台数"]
        assert all("values" not in it and "alternatives" not in it for it in hinted.values())

    def test_without_the_switch_nothing_fits(self):
        off = _build(_points())
        assert forms.area_groups(off.to_data(extended=True)) == [] == forms.spread_series(off.to_data())
        assert forms.candidate_counts(off.to_data(extended=True)) == ZERO


# ----------------------------------------------------------------------
# pipeline: chart_yield.json through the real chart step
# ----------------------------------------------------------------------

class _Stage5LLM:
    """Fake chart designer: both forms by name, an area over a history
    with a gap, an area with the total among its parts, a spread over a
    series only one source speaks about, a spread over two series, and
    the old forms over the same data."""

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
                    "caption": "出所は各社の公表資料。", "judgment": "構成の変化を見る。", "form_reason": "LLM",
                    **extra}
        regions = [f"A社 売上高（{r}）" for r in ("国内", "北米", "欧州")]
        segments = [f"A社 売上高（{s}）" for s in ("自動車", "金融")]
        b = [f"B社 売上高（{r}）" for r in ("国内", "北米")]
        panels = [panel("ar", "area", *regions, emphasis=regions[1], title="A社の地域別売上高"),
                  panel("sp", "spread", "世界 EV販売台数", title="世界のEV販売台数の予測", y_max=1),
                  panel("gap", "area", *b),
                  panel("tot", "area", "A社 売上高", regions[0]),
                  panel("one", "spread", "A社 売上高"),
                  panel("two", "spread", "世界 EV販売台数", "A社 売上高"),
                  panel("seg", "stacked_bar", *segments),
                  panel("line", "line_xy", *regions),
                  panel("ev", "line_xy", "世界 EV販売台数")]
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
                        auto_figures=True, chart_max_per_section=9, **report)
    llm = _Stage5LLM()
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
            dict(ZERO, flow=3, area=2, spread=1)
        assert list(r.ch["candidates"]) == list(ZERO)
        assert r.ch["proposed"] == 9 and r.ch["valid"] == 5
        got = {p["id"]: (p["form"], p["form_requested"], p["form_reason"], p["rendered"]) for p in r.ch["panels"]}
        assert got == {"s1_ar": ("area", "area", None, True),
                       "s1_sp": ("spread", "spread", None, True),
                       # one entity's segments over four years, with the reported total: the stack as an area
                       "s1_seg": ("area", "stacked_bar", "breakdown_over_time", True),
                       # nothing else is replaced BY the two forms
                       "s1_line": ("line_xy", "line_xy", None, True),
                       "s1_ev": ("line_xy", "line_xy", None, True)}
        assert r.ch["rejected"] == [
            # a history with a hole is not stacked, as an area or as bars
            {"id": "s1_gap", "reason": "s1_gap: area の条件を満たしません（has_gap）", "form_requested": "area"},
            {"id": "s1_tot", "reason": "s1_tot: area の条件を満たしません（not_breakdown）", "form_requested": "area"},
            {"id": "s1_one", "reason": "s1_one: spread の条件を満たしません（no_spread_rows）",
             "form_requested": "spread"},
            {"id": "s1_two", "reason": "s1_two: spread の条件を満たしません（series_count）",
             "form_requested": "spread"}]
        assert r.y["form_counts"] == {"area": 2, "spread": 1, "line_xy": 2}
        # the panels the renderers get are the contracts
        ar, sp, seg = r.drawn["s1_ar"], r.drawn["s1_sp"], r.drawn["s1_seg"]
        assert AREA_KEYS <= set(ar) and AREA_KEYS <= set(seg) and SPREAD_KEYS <= set(sp)
        assert [(s["name"], s["role"], s["values"]) for s in ar["series"]] == [
            ("国内", "context", [400.0, 410.0, 400.0, 400.0]), ("北米", "context", [200.0, 230.0, 270.0, 300.0]),
            ("欧州", "context", [100.0, 120.0, 150.0, 200.0])]
        assert (ar["labels"], ar["x"]) == ([str(y) for y in AREA_YEARS], [2021.0, 2022.0, 2023.0, 2024.0])
        assert (ar["totals"], ar["y_max"], ar["part_of"], ar["decimals"]) == \
            ([700.0, 760.0, 820.0, 900.0], 972.0, "A社 売上高", 0)
        assert ar["notes"] == [AREA_SUM, AREA_BASIS] and ar["title"] == "A社の地域別売上高（億円）"
        assert [(s["name"], s["values"]) for s in seg["series"]] == [
            ("自動車", [500.0, 560.0, 600.0, 660.0]), ("金融", [200.0, 200.0, 220.0, 240.0])]
        assert seg["totals"] == [700.0, 760.0, 820.0, 900.0] and seg["part_of"] == "A社 売上高"
        assert [(s["name"], s["values"]) for s in sp["series"]] == [
            ("調査会社A", [1500.0, 3600.0, 6000.0]), ("example.org", [1900.0, None, 5200.0]),
            ("IEA", [1700.0, 4000.0, None]), ("Bank note", [None, 4100.0, None])]
        assert (sp["labels"], sp["row_kind"], sp["chosen"]) == (["2025", "2030", "2035"], "period", [0, 0, 0])
        assert (sp["x_range"], sp["decimals"], sp["notes"]) == ([1140.0, 6360.0], 0, [SPREAD, CHOSEN])
        assert sp["title"] == "世界のEV販売台数の予測（万台）" and "y_max" not in sp
        # the line over the same series is the catalog's chosen values, as ever
        assert [v["y"] for v in r.drawn["s1_ev"]["series"][0]["values"]] == [1500.0, 3600.0, 6000.0]
        # no computed sentence; every source's quote was checked against its own value
        assert "データ:" not in ar["judgment"] and "データ:" not in sp["judgment"]
        assert sp["grounding"] == {"checked": 8, "issues": []} and ar["grounding"] == {"checked": 12, "issues": []}
        assert "予測値: 2025・2030・2035" in sp["caption"] and "Bank note" not in sp["caption"]   # (three names fit)
        fig = next(f for f in r.figs if f.figure_id == "s1_sp")
        assert fig.chart_data["form"] == "spread"
        assert fig.chart_data["series"]["Bank note"] == [None, 4100.0, None]
        fig = next(f for f in r.figs if f.figure_id == "s1_ar")
        assert fig.chart_data["series"]["北米"] == [200.0, 230.0, 270.0, 300.0]
        # the prompt offered the forms, with the hints on the series
        system, cat = r.llm.calls[0]
        assert system == spec.STYLE_GUIDE_ENHANCED_JA.replace("{max_panels}", "9")
        by = {it["name"]: it for it in cat}
        assert by["A社 売上高（国内）"]["area_group"] == by["A社 売上高（欧州）"]["area_group"]
        assert "spread" in by["世界 EV販売台数"]["forms"] and "spread" not in by["A社 売上高"]["forms"]
        # what the other sources say is in the chapter's data file, next to the chosen values
        ev = next(s for s in r.data.values() if isinstance(s, dict) and s.get("name") == "世界 EV販売台数")
        assert [[a["value"] for a in alts] for alts in ev["alternatives"]] == [[1900.0, 1700.0], [4100.0, 4000.0],
                                                                              [5200.0]]

    @pytest.mark.parametrize("report", [{"chart_new_forms": False},
                                        {"chart_style": "classic"},
                                        {"chart_style": "classic", "chart_new_forms": False}])
    def test_switched_off_is_as_before(self, tmp_path, monkeypatch, report):
        r = _run_pipeline(tmp_path, monkeypatch, **report)
        assert r.y["new_forms"] is False and "candidates" not in r.ch
        system, cat = r.llm.calls[0]
        assert system == spec.STYLE_GUIDE_JA.replace("{max_panels}", "9")
        assert "area" not in system and "spread" not in system
        assert all(not {"forms", "area_group", "flow_group", "ridge_group"} & set(it) for it in cat)
        assert not any({"metric_key", "period", "alternatives"} & set(s) for s in r.data.values()
                       if isinstance(s, dict))
        # the stack and the lines are what they were; the two forms are unknown forms
        got = {p["id"]: (p["form"], p["form_requested"], p["form_reason"]) for p in r.ch["panels"]}
        assert got == {"s1_seg": ("stacked_bar", "stacked_bar", None), "s1_line": ("line_xy", "line_xy", None),
                       "s1_ev": ("line_xy", "line_xy", None)}
        seg = r.drawn["s1_seg"]
        assert "notes" not in seg and "totals" not in seg and "part_of" not in seg
        assert [s["name"] for s in seg["series"]] == ["A社 売上高（自動車）", "A社 売上高（金融）"]
        reasons = {x["id"]: x["reason"] for x in r.ch["rejected"]}
        assert set(reasons) == {"s1_ar", "s1_sp", "s1_gap", "s1_tot", "s1_one", "s1_two"}
        assert all("→" not in why and "条件を満たしません" not in why for why in reasons.values())   # no gate ran
        for pid in ("s1_ar", "s1_tot"):
            assert "form が不正です（'area'）" in reasons[pid]
        for pid in ("s1_sp", "s1_one"):
            assert "form が不正です（'spread'）" in reasons[pid]


# ----------------------------------------------------------------------
# what the reviews of the earlier stages found, applied to both forms
# ----------------------------------------------------------------------

class TestEarlierLessons:
    def test_a_nan_in_the_data_never_reaches_a_panel(self):
        d = _data(s=_said([120, float("nan"), 45], [[(110, "e2"), (float("inf"), "e3")], [(85, "e2")], []],
                          unit="万台"))
        p = _one(_spread_panel(), d)
        numbers = [v for s in p["series"] for v in s["values"] if v is not None]
        assert all(math.isfinite(v) for v in numbers + p["x_range"]) and sorted(numbers) == [45.0, 85.0, 110.0, 120.0]
        assert p["labels"] == ROWS and p["chosen"] == [0, None, 0]
        assert p["notes"][-1] == "数値として読めない値 2 件は描いていません"
        a = _regions()
        a["na"]["values"][1] = float("nan")
        assert "area の条件を満たしません（has_gap）" in _reason(_panel("area", *KEYS), a)

    def test_an_aggregate_is_never_a_part(self):
        for q in ("［合計］", "［小計］", "［全社］", "｜世界", "｜連結", "［その他の合計］"):
            assert _two("｜国内" if q.startswith("｜") else "［自動車］", q,
                        all=_part("", [9, 9, 9], YEARS[1:])) == "overlapping_parts", q
        # the source's own remainder is a part
        assert _two("［自動車］", "［その他］", all=_part("", [7, 5, 9], YEARS[1:])) is None

    def test_one_measure_written_twice_is_not_two_parts(self):
        # the same region under two spellings folds into one metric key: not a breakdown
        assert _two("｜北米", "｜北米") == "not_breakdown"

    def test_display_names_keep_the_sources_spelling(self):
        d = _data(a=_part("［emea］", [5, 6, 7, 8]), b=_part("［apac］", [1, 1, 2, 2]), t=_part("", [6, 7, 9, 10]))
        d["a"]["name"], d["b"]["name"], d["t"]["name"] = "A社 Revenue (EMEA)", "A社 Revenue (APAC)", "A社 Revenue"
        p = _one(_panel("area", "a", "b"), d)
        assert [s["name"] for s in p["series"]] == ["EMEA", "APAC"] and p["part_of"] == "A社 Revenue"

    def test_the_forms_main_note_is_first(self):
        d = _regions()
        for key in KEYS:
            d[key]["fiscal"] = [True] * 4
            d[key]["basis"] = ["二次"] * 4
        q = ["2024Q1", "2024Q2", "2024Q3", "2024Q4"]
        for key in KEYS:
            d[f"L_{key}"] = q
        assert _one(_panel("area", *KEYS), d)["notes"] == [AREA_SUM, AREA_BASIS, FISCAL]
        assert _one(_spread_panel(), _shares())["notes"][0] == SPREAD

    def test_totals_are_rounded_once(self):
        d = _data(a=_part("｜国内", [0.1, 0.2, 0.3]), b=_part("｜北米", [0.2, 0.1, 0.3]), c=_part("｜欧州", [0.3, 0.3, 0.1]))
        for key in "abc":
            d[f"L_{key}"] = YEARS[1:]
        p = _one(_panel("area", "a", "b", "c"), d)
        assert p["totals"] == [0.6, 0.6, 0.7] and p["y_max"] == 0.756 and p["decimals"] == 1
