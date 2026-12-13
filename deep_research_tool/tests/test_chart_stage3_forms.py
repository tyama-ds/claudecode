"""
Charts, stage 3 (one more form for the enhanced style: the two-column
flow chart of a published breakdown, entity x part) — the program side:
the metric-key split, the eligibility gate with every code, hints and
candidate counts, the final form of a panel (fallback / replacement),
resolve and validate (the panel contract the two renderers draw), the
prompt, the computed facts and chart_yield.json.

The form sits under the stage-1 switch: classic, and enhanced with the
switch off, are exactly as before. No paid API, no network.
"""

import json
from types import SimpleNamespace

import pytest

from deep_research_tool.chartkit import NEW_FORMS, STAGE1_FORMS, STAGE2_FORMS, STAGE3_FORMS, forms, spec
from deep_research_tool.chartkit.data_layer import metric_key
from deep_research_tool.chartkit.facts import apply_facts, panel_facts
from deep_research_tool.chartkit.grounding import ground_panel
from deep_research_tool.chartkit.spec import SpecError, panel_semantics, resolve, validate, validate_panels
from deep_research_tool.scripts import chart_census
from deep_research_tool.tests.test_chart_stage2_forms import (CLASSIC_PROMPT_SHA, FIVE, _build, _data, _dp,
                                                              _sha, _src)

FIRMS = ["A社", "B社", "C社"]
SUM, BASIS, PARTIAL = forms.FLOW_SUM_NOTE, forms.FLOW_BASIS_NOTE, forms.FLOW_PARTIAL_NOTE


# ----------------------------------------------------------------------
# hand-made chapter data (the shape of SectionCatalog.to_data(extended=True))
# ----------------------------------------------------------------------

def _part(qualifier, values, labels=FIRMS, year=2024, unit="億円", base="円", metric="売上高", **kw):
    """One part of a breakdown: a comparison of 売上高<qualifier>; every
    entity's cells come from that entity's own source."""
    d = {"_labels": list(labels), "kind": "comparison", "entity": "", "year": year,
         "name": f"{metric}{qualifier} {year}", "unit": unit, "metric_key": f"{metric}{qualifier}",
         "base_unit": base, "period": str(year), "values": list(values),
         "basis": ["公表"] * len(values), "sources": [_src(f"e_{lab}") for lab in labels],
         "fiscal": [False] * len(values)}
    d.update(kw)
    return d


def _regions(**more):
    """A社 900 = 400 + 300 + 200, B社 600 = 300 + 200 + 100, C社 300 = 3 x 100."""
    return _data(jp=_part("｜国内", [400, 300, 100]), na=_part("｜北米", [300, 200, 100]),
                 eu=_part("｜欧州", [200, 100, 100]), **more)


KEYS = ["jp", "na", "eu"]


def _panel(form, *keys, pid="p1", **extra):
    p = {"id": pid, "form": form, "title": "地域別売上高（2024年）", "labels_ref": f"L_{keys[0]}",
         "series": [{"name": k, "values_ref": k, "role": "part"} for k in keys],
         "caption": "出所（公表）", "judgment": "各社の地域構成を見る。"}
    p.update(extra)
    return p


def _one(panel, data):
    valid, rejected = validate_panels([panel], data, style="enhanced", new_forms=True)
    assert not rejected, rejected
    return valid[0]


def _reason(panel, data):
    valid, rejected = validate_panels([panel], data, style="enhanced", new_forms=True)
    assert not valid
    return rejected[0][1]


def _gate(*parts, keys=None, **more):
    """The gate over hand-made parts p0, p1, … (``more``: other series
    of the chapter, e.g. the reported total)."""
    data = _data(**{f"p{i}": p for i, p in enumerate(parts)}, **more)
    return forms.gate_flow(data, keys or [f"p{i}" for i in range(len(parts))])


def _two(a, b, va=(4, 3, 1), vb=(3, 2, 1)):
    return _gate(_part(a, va), _part(b, vb))


def _segments(a, b, whole="", total=(7, 5, 2)):
    """Two segments and the total the sources report for their whole."""
    return _gate(_part(a, [4, 3, 1]), _part(b, [3, 2, 1]), all=_part(whole, total))


# ----------------------------------------------------------------------
# the metric key
# ----------------------------------------------------------------------

class TestMetricKey:
    @pytest.mark.parametrize("key, expected", [
        ("売上高｜北米", ("売上高", "｜北米")),
        ("売上高［自動車］", ("売上高", "［自動車］")),
        ("売上高［自動車］｜北米", ("売上高", "［自動車］｜北米")),
        ("売上高｜北米・連結", ("売上高", "｜北米・連結")),
        ("売上高", ("売上高", "")),
        ("", ("", "")), (None, ("", "")), (12, ("12", "")),
    ])
    def test_split(self, key, expected):
        assert forms.split_metric_key(key) == expected

    @pytest.mark.parametrize("qualifier, name", [
        ("｜北米", "北米"), ("［自動車］", "自動車"), ("［自動車］｜北米", "自動車・北米"),
        ("｜欧州・北米", "欧州・北米"), ("", ""), (None, ""),
    ])
    def test_qualifier_name(self, qualifier, name):
        assert forms.qualifier_name(qualifier) == name

    @pytest.mark.parametrize("name, key", [
        # what the data layer really makes of the names sources use
        ("売上高（北米）", "売上高｜北米"), ("北米売上高", "売上高｜北米"), ("北米の売上高", "売上高｜北米"),
        ("Revenue (North America)", "売上高｜北米"), ("売上収益（欧州）", "売上高｜欧州"),
        ("売上高（国内）", "売上高｜国内"), ("国内売上高", "売上高｜国内"),
        ("売上高（自動車）", "売上高［自動車］"), ("売上高（金融）", "売上高［金融］"),
        ("売上高（その他）", "売上高［その他］"), ("売上高（自動車・北米）", "売上高［自動車］｜北米"),
        ("売上高", "売上高"), ("売上高（億円）", "売上高"), ("売上高（2024年）", "売上高"),
        ("売上高（連結）", "売上高｜連結"), ("売上高（合計）", "売上高［合計］"),
        # names the data layer does NOT read as a part of 売上高 (no flow from these)
        ("自動車事業売上高", "自動車事業売上高"), ("売上高 北米", "売上高 北米"),
        ("地域別売上高（北米）", "地域別売上高｜北米"),
        # a region the data layer has no scope word for stays a segment name: it is in
        # no regional breakdown (the other regions are drawn without it)
        ("売上高（アジア・オセアニア）", "売上高［オセアニア］｜アジア"),
    ])
    def test_real_metric_names(self, name, key):
        assert metric_key(name) == key
        base, qualifier = forms.split_metric_key(key)
        assert base + qualifier == key and "［" not in base and "｜" not in base


# ----------------------------------------------------------------------
# the gate
# ----------------------------------------------------------------------

class TestGate:
    def test_a_breakdown_by_region_or_by_segment(self):
        assert forms.gate_flow(_regions(), KEYS) is None
        assert _two("［自動車］｜北米", "［自動車］｜欧州") is None      # the regions of one segment
        # by segment: with the total the sources report for every entity
        assert _segments("［自動車］", "［金融］") is None
        assert _segments("［自動車］｜北米", "［金融］｜北米", whole="｜北米") is None   # within one region
        assert _segments("［自動車］｜連結", "［金融］｜連結", whole="｜連結") is None   # a basis both parts share
        assert _segments("［自動車］", "［その他］") is None             # the source's own remainder

    def test_unresolved_and_series_count(self):
        d = _regions()
        assert forms.gate_flow(d, ["jp", "nope"]) == "unresolved"
        assert forms.gate_flow(d, []) == "unresolved"
        assert forms.gate_flow(d, ["jp"]) == "series_count"
        names = ["自動車", "金融", "住宅", "化学", "電子", "食品", "物流"]
        parts = [_part(f"［{n}］", [3, 2, 1]) for n in names]
        assert _gate(*parts[:6], all=_part("", [18, 12, 6])) is None and _gate(*parts) == "series_count"
        assert forms.FLOW_PARTS == (2, 6)

    def test_not_comparison(self):
        assert _gate(_part("｜国内", [4, 3, 1]), _part("｜北米", [3, 2, 1], kind="time")) == "not_comparison"

    def test_undated_and_year_mismatch(self):
        assert _gate(_part("｜国内", [4, 3, 1]), _part("｜北米", [3, 2, 1], year=None)) == "undated"
        assert _gate(_part("｜国内", [4, 3, 1]), _part("｜北米", [3, 2, 1], year=2023)) == "year_mismatch"
        # one year is not always one period
        q1, q2 = (_part(q, [4, 3, 1], period=p) for q, p in (("｜国内", "2024Q1"), ("｜北米", "2024Q2")))
        assert _gate(q1, q2) == "year_mismatch"
        assert _gate(q1, dict(q2, period="2024Q1")) is None

    def test_not_breakdown(self):
        other = _part("｜北米", [3, 2, 1], metric="営業利益")
        assert _gate(_part("｜国内", [4, 3, 1]), other) == "not_breakdown"            # two metrics
        assert _two("｜国内", "") == "not_breakdown"                                   # the total itself
        assert _two("｜国内", "｜国内") == "not_breakdown"                             # one part twice
        assert _gate(_part("｜国内", [4, 3, 1]), _part("｜北米", [3, 2, 1], metric_key="")) == "not_breakdown"
        assert _gate(_part("｜国内", [4, 3, 1], metric_key=None),
                     _part("｜北米", [3, 2, 1], metric_key=None)) == "not_breakdown"

    def test_regions_and_segments_are_not_one_breakdown(self):
        # 国内 + 北米 + 自動車 + 金融 would count every yen twice
        assert _gate(_part("｜国内", [4, 3, 1]), _part("｜北米", [3, 2, 1]),
                     _part("［自動車］", [5, 4, 1]), _part("［金融］", [2, 1, 1])) == "mixed_dimensions"
        assert _two("｜国内", "［自動車］") == "mixed_dimensions"
        assert _two("［自動車］｜北米", "［金融］｜欧州") == "mixed_dimensions"

    @pytest.mark.parametrize("whole", ["世界", "全世界", "グローバル", "全国", "連結", "単体", "実質", "名目",
                                       "前年比", "前年同期比", "前期比", "年平均", "累計", "累積", "税込", "税抜",
                                       "2020-2024", "2019〜24"])
    def test_a_total_or_a_basis_is_not_a_part(self, whole):
        assert _two("｜北米", f"｜{whole}") == "overlapping_parts"
        assert _two("｜北米", f"｜欧州・{whole}") == "overlapping_parts"

    @pytest.mark.parametrize("a, b", [
        ("海外", "北米"), ("海外", "欧州"), ("海外", "中国"), ("海外", "アジア"), ("国外", "米国"), ("海外", "国外"),
        ("国内", "日本"), ("北米", "米国"), ("欧米", "欧州"), ("欧米", "米国"), ("欧米", "北米"),
        ("アジア", "中国"), ("アジア", "インド"), ("アジア", "韓国"),
        ("アジア", "台湾"), ("アジア", "東南アジア"), ("欧州", "英国"), ("欧州", "ドイツ"), ("中南米", "南米"),
    ])
    def test_the_overlap_table(self, a, b):
        assert _two(f"｜{a}", f"｜{b}") == "overlapping_parts"
        assert _two(f"｜{b}", f"｜{a}") == "overlapping_parts"
        # …also when a third part stands between them, and inside a joint part
        assert _gate(_part(f"｜{a}", [4, 3, 1]), _part("｜中東", [1, 1, 1]),
                     _part(f"｜{b}", [3, 2, 1])) == "overlapping_parts"
        assert _two(f"｜アフリカ・{a}", f"｜{b}") == "overlapping_parts"

    @pytest.mark.parametrize("a, b", [
        ("国内", "海外"), ("日本", "海外"), ("国内", "北米"), ("日本", "北米"), ("北米", "欧州"), ("米国", "欧州"),
        ("北米", "アジア"), ("欧州", "アジア"), ("中国", "米国"), ("中国", "インド"), ("北米", "南米"),
        ("中東", "アフリカ"), ("英国", "ドイツ"), ("国内", "欧米"),
        ("アジア", "日本"), ("アジア", "国内"),                       # アジア next to Japan is Asia without Japan
    ])
    def test_regions_that_do_not_overlap(self, a, b):
        assert _two(f"｜{a}", f"｜{b}") is None and _two(f"｜{b}", f"｜{a}") is None

    @pytest.mark.parametrize("segment", ["合計", "総計", "全体", "全社", "全事業", "平均", "業界平均", "上位3事業",
                                         "total", "gaapベース", "調整後", "計画", "予想", "通期", "第1四半期",
                                         "上期", "累計", "税込"])
    def test_a_segment_that_is_a_total_or_a_basis(self, segment):
        assert _two("［自動車］", f"［{segment}］") == "overlapping_parts"

    def test_japan_asia_america_europe(self):
        parts = [_part(f"｜{r}", v) for r, v in (("日本", [4, 3, 1]), ("アジア", [3, 2, 1]), ("北米", [2, 2, 1]),
                                                  ("欧州", [1, 1, 1]))]
        assert _gate(*parts) is None
        # the reported total still guards it: Asia that includes Japan adds up to too much
        assert _gate(*parts, all=_part("", [10, 8, 4])) is None
        assert _gate(*parts, all=_part("", [8, 8, 4])) == "exceeds_total"
        assert _gate(*parts, _part("｜中国", [1, 1, 1])) == "overlapping_parts"

    def test_the_whole_of_a_segment_among_its_regions(self):
        assert _two("［自動車］", "［自動車］｜北米") == "overlapping_parts"
        assert _two("｜北米", "［自動車］｜北米") == "overlapping_parts"

    def test_unit(self):
        assert _gate(_part("｜国内", [4, 3, 1]), _part("｜北米", [3, 2, 1], unit="兆円")) == "unit_mixed"
        assert _gate(_part("｜国内", [4, 3, 1]), _part("｜北米", [3, 2, 1], base="ドル")) == "unit_mixed"
        for unit in ("%", "％"):
            assert _gate(_part("｜国内", [40, 30, 10], unit=unit, base="%"),
                         _part("｜北米", [30, 20, 10], unit=unit, base="%")) == "unit_percent"

    def test_entities(self):
        assert _gate(_part("｜国内", [4, 3, 1], labels=["A社", "A社", "B社"]),
                     _part("｜北米", [3, 2, 1])) == "duplicate_entity"
        # an entity counts when EVERY part has its number; a missing cell is never 0
        assert _gate(_part("｜国内", [4, 3, None]), _part("｜北米", [3, None, 1])) == "too_few_common"
        assert _gate(_part("｜国内", [4, 3, None]), _part("｜北米", [3, 2, 1])) is None
        assert _gate(_part("｜国内", [4, 3], labels=["A社", "B社"]),
                     _part("｜北米", [3, 2], labels=["A社", "X社"])) == "too_few_common"
        # totals and averages are not entities
        assert _gate(_part("｜国内", [9, 4, 3], labels=["合計", "A社", "業界平均"]),
                     _part("｜北米", [7, 3, 2], labels=["合計", "A社", "業界平均"])) == "too_few_common"
        for n, code in ((2, None), (8, None), (9, "too_many")):
            labels = [f"E{i}" for i in range(n)]
            assert _gate(_part("｜国内", [5] * n, labels=labels), _part("｜北米", [3] * n, labels=labels)) == code
        assert forms.FLOW_ENTITIES == (2, 8)

    def test_negative_and_empty_nodes(self):
        assert _two("｜国内", "｜北米", vb=(3, -2, 1)) == "negative"
        assert _two("｜国内", "｜北米", vb=(0, 0, 0)) == "empty_node"            # a part with nothing
        assert _two("｜国内", "｜北米", va=(4, 0, 1), vb=(3, 0, 1)) == "empty_node"   # an entity with nothing
        assert _two("｜国内", "｜北米", vb=(3, 0, 1)) is None                    # a zero cell: no band, fine
        assert _two("｜国内", "｜北米", vb=(3, float("nan"), float("inf"))) == "too_few_common"

    def test_only_reported_cells(self):
        for tag, code in (("導出", "derived_values"), ("推定", "derived_values"), ("換算", None), ("二次", None)):
            assert _gate(_part("｜国内", [4, 3, 1]),
                         _part("｜北米", [3, 2, 1], basis=["公表", tag, "公表"])) == code
        forecast = [_src("e_A社"), _src("e_B社", forecast=True), _src("e_C社")]
        assert _gate(_part("｜国内", [4, 3, 1]), _part("｜北米", [3, 2, 1], sources=forecast)) == "forecast"
        # a cell of an entity that is not drawn does not count
        assert _gate(_part("｜国内", [4, 3, None]),
                     _part("｜北米", [3, 2, 1], basis=["公表", "公表", "推定"])) is None

    def test_each_row_comes_from_one_source(self):
        mixed = [_src("e_A社"), _src("other"), _src("e_C社")]
        assert _gate(_part("｜国内", [4, 3, 1]), _part("｜北米", [3, 2, 1], sources=mixed)) == "multi_source_row"
        assert _gate(_part("｜国内", [4, 3, 1]),
                     _part("｜北米", [3, 2, 1], sources=[_src("e_A社"), None, _src("e_C社")])) == "no_source"
        assert _gate(_part("｜国内", [4, 3, 1], sources=None), _part("｜北米", [3, 2, 1], sources=None)) == "no_source"
        # the url identifies a source that has no evidence id (as the donut gate)
        by_url = [{"url": f"https://{c}.example/ir"} for c in "abc"]
        assert _gate(_part("｜国内", [4, 3, 1], sources=by_url), _part("｜北米", [3, 2, 1], sources=by_url)) is None

    def test_the_parts_never_exceed_the_reported_total(self):
        def gate(total, **kw):
            return forms.gate_flow(_regions(all=_part("", total, **kw)), KEYS)
        assert gate([900, 600, 300]) is None
        assert gate([1000, 700, 300]) is None                       # an incomplete breakdown is fine
        assert gate([900, 590, 300]) is None                        # within 2 % (rounding)
        assert gate([900, 588, 300]) == "exceeds_total"
        assert gate([900, None, 300]) is None                       # no total for B社: nothing to check
        assert gate([500, 600], labels=["X社", "B社"]) is None
        # a total of another year, unit or metric is not this breakdown's total
        assert gate([100, 100, 100], year=2023, period="2023") is None
        assert gate([100, 100, 100], unit="兆円") is None
        assert gate([100, 100, 100], metric="営業利益") is None
        # …and the total itself is never one of the parts
        d = _regions(all=_part("", [900, 600, 300]))
        assert forms.gate_flow(d, KEYS + ["all"]) == "not_breakdown"
        assert forms.flow_reported_totals(d, KEYS) == {"A社": 900.0, "B社": 600.0, "C社": 300.0}
        assert forms.flow_reported_totals(_regions(), KEYS) == {}
        assert forms.FLOW_TOTAL_TOL == 0.02

    def test_the_total_of_a_segment_is_the_segments_own(self):
        def data(total_key):
            return _data(a=_part("［自動車］｜北米", [4, 3, 1]), b=_part("［自動車］｜欧州", [3, 2, 1]),
                         t=_part(total_key, [5, 9, 9]))
        assert forms.gate_flow(data("［自動車］"), ["a", "b"]) == "exceeds_total"      # 7 > 5
        assert forms.gate_flow(data(""), ["a", "b"]) is None                          # the company total: no check
        assert forms.flow_part_names(data(""), ["a", "b"]) == ("売上高（自動車）", ["北米", "欧州"])
        assert forms.flow_part_names(_regions(), KEYS) == ("売上高", ["国内", "北米", "欧州"])
        assert forms.flow_part_names(_regions(), ["jp", "nope"]) == ("", [])

    @pytest.mark.parametrize("data, keys", [
        (None, ["a"]), ({}, []), ({"a": 1}, ["a"]), ({"a": {"values": [1]}}, ["a"]), ([], None), ("x", "a"),
        ({"a": {"values": [1, 2], "labels_ref": "L"}, "L": ["x"]}, ["a", "a"]),
    ])
    def test_totality(self, data, keys):
        assert forms.gate_flow(data, keys) == "unresolved"
        assert forms.flow_groups(data) == [] and forms.flow_reported_totals(data, keys) == {}
        assert forms.flow_part_names(data, keys) == ("", [])

    def test_malformed_series_never_raise(self):
        d = _regions()
        d["na"].update(basis=None, sources="x", period=None)
        assert forms.gate_flow(d, KEYS) == "no_source"
        d["na"].update(sources=[1, 2, 3], metric_key=5)
        assert forms.gate_flow(d, KEYS) == "not_breakdown"


# ----------------------------------------------------------------------
# hints and counts
# ----------------------------------------------------------------------

STACKED = ["stacked_bar", "stacked_hbar"]


class TestHints:
    def _d(self):
        return _regions(all=_part("", [950, 650, 350]), ww=_part("｜世界", [950, 650, 350]),
                        car=_part("［自動車］", [500, 400, 200]), fin=_part("［金融］", [400, 200, 100]),
                        tot=_part("［合計］", [900, 600, 300]),
                        old=_part("｜国内", [1, 2, 3], year=2023, period="2023"),
                        op=_part("｜北米", [9, 8, 7], metric="営業利益"))

    def test_flow_groups(self):
        d = self._d()
        # the regions and the segments are two breakdowns; the totals are in neither
        assert forms.flow_groups(d) == [["jp", "na", "eu"], ["car", "fin"]]
        hints = forms.drawable_forms(d)
        for key in KEYS:
            assert hints[key] == {"forms": ["bar", "hbar", "flow"] + STACKED, "flow_group": "f1"}
        assert hints["car"]["flow_group"] == hints["fin"]["flow_group"] == "f2"
        for key in ("all", "ww", "tot", "old", "op"):
            assert "flow" not in hints[key]["forms"] and "flow_group" not in hints[key]
        # every named group passes the gate
        for members in forms.flow_groups(d):
            assert forms.gate_flow(d, members) is None

    def test_a_series_without_a_group_is_as_before(self):
        d = _data(x=_part("", [3, 2, 1]), y=_part("｜国内", [3, 2, 1]))
        assert forms.drawable_forms(d) == {"x": {"forms": ["bar", "hbar"] + STACKED},
                                           "y": {"forms": ["bar", "hbar"] + STACKED}}
        assert forms.flow_groups(d) == []

    def test_groups_are_limited_to_the_listed_series(self):
        d = self._d()
        assert forms.flow_groups(d, ["jp", "na", "car"]) == [["jp", "na"]]
        hints = forms.drawable_forms(d, ["jp", "car", "fin"])
        assert "flow" not in hints["jp"]["forms"] and hints["car"]["flow_group"] == "f1"

    def test_no_subset_is_searched(self):
        # an overlapping region makes the whole set unfit; only a total is set aside
        d = _regions(ov=_part("｜海外", [500, 300, 200]))
        assert forms.flow_groups(d) == [] and forms.gate_flow(d, KEYS + ["ov"]) == "overlapping_parts"
        seven = _data(**{f"s{i}": _part(f"［事業{i}］", [3, 2, 1]) for i in range(7)})
        assert forms.flow_groups(seven) == []
        # units and years are never mixed into one group
        d = _regions(big=_part("｜中国", [1, 1, 1], unit="兆円"), y23=_part("｜中東", [1, 1, 1], year=2023,
                                                                           period="2023"))
        assert forms.flow_groups(d) == [KEYS]

    def test_a_series_is_in_one_group(self):
        d = _data(a=_part("［自動車］｜北米", [4, 3, 1]), b=_part("［自動車］｜欧州", [3, 2, 1]),
                  c=_part("［金融］｜北米", [2, 1, 1]), e=_part("［金融］｜欧州", [1, 1, 1]))
        groups = forms.flow_groups(d)
        assert groups == [["a", "b"], ["c", "e"]]                    # by region first
        assert sorted(k for g in groups for k in g) == ["a", "b", "c", "e"]

    def test_candidate_counts(self):
        d = self._d()
        counts = forms.candidate_counts(d)
        assert counts["flow"] == 2 and list(counts)[-5:] == ["flow", "bubble", "rank", "area", "spread"]
        assert chart_census.census_stage1(d) == counts
        assert forms.candidate_counts({}) == dict.fromkeys(
            ("donut", "slope", "line_period", "ridge", "scatter", "heatmap", "flow", "bubble", "rank",
             "area", "spread"), 0)
        assert forms.candidate_counts(_regions())["flow"] == 1


# ----------------------------------------------------------------------
# the final form
# ----------------------------------------------------------------------

class TestChooseForm:
    def _d(self):
        return _regions(all=_part("", [950, 650, 350]), ov=_part("｜海外", [500, 300, 200]),
                        car=_part("［自動車］", [500, 400, 200]), fin=_part("［金融］", [400, 200, 100]),
                        neg=_part("｜中東", [5, -3, 1]), est=_part("｜中国", [5, 3, 1], basis=["公表", "推定", "公表"]),
                        short=_part("｜南米", [5, 3], labels=["A社", "B社"]),
                        s5=_part("｜アフリカ", [1, 1, 1]), s6=_part("｜インド", [1, 1, 1]),
                        pct=_part("｜北米", [3, 2, 1], year=2023, period="2023"))

    @pytest.mark.parametrize("requested, keys, expected", [
        # a requested flow whose gate passes is never replaced
        ("flow", KEYS, ("flow", None, None)),
        ("flow", ["jp", "na"], ("flow", None, None)),
        ("flow", ["car", "fin"], ("flow", None, None)),
        ("flow", ["jp", "short"], ("flow", None, None)),               # two common entities, own label arrays
        # the gate fails: stacked bars where the series can be stacked as they are…
        ("flow", ["jp", "est"], ("stacked_hbar", "flow_unfit:derived_values", None)),
        ("flow", ["jp", "pct"], ("stacked_hbar", "flow_unfit:year_mismatch", None)),
        # …but never series that are not the parts of one whole (a stack would count twice)
        ("flow", ["na", "ov"], ("flow", None, "overlapping_parts")),
        ("flow", ["jp", "na", "car"], ("flow", None, "mixed_dimensions")),
        ("flow", ["all", "jp"], ("flow", None, "not_breakdown")),
        ("flow", ["all", "jp", "na"], ("flow", None, "not_breakdown")),
        # …else the code (a negative value, one series, more than four, other labels)
        ("flow", ["jp", "neg"], ("flow", None, "negative")),
        ("flow", ["jp"], ("flow", None, "series_count")),
        ("flow", ["jp", "na", "eu", "ov", "s5"], ("flow", None, "overlapping_parts")),
        ("flow", ["short", "ov"], ("flow", None, "overlapping_parts")),
        # stacked bars over a breakdown table of 3 x 3 or more: a flow
        ("stacked_bar", KEYS, ("flow", "breakdown_table", None)),
        ("stacked_hbar", KEYS, ("flow", "breakdown_table", None)),
        ("stacked_hbar", ["jp", "na", "eu", "s5"], ("flow", "breakdown_table", None)),
        ("stacked_bar", ["jp", "na", "eu", "s5", "s6"], ("flow", "breakdown_table", None)),   # rejected before (5)
        # nothing else is replaced
        ("stacked_hbar", ["jp", "na"], ("stacked_hbar", None, None)),            # two parts
        ("stacked_hbar", ["car", "fin"], ("stacked_hbar", None, None)),
        ("stacked_hbar", ["jp", "na", "short"], ("stacked_hbar", None, None)),   # two common entities
        ("stacked_hbar", ["jp", "na", "ov"], ("stacked_hbar", None, None)),      # the gate fails
        ("stacked_bar", ["jp", "na", "est"], ("stacked_bar", None, None)),
        ("bar", KEYS, ("bar", None, None)),                                      # plain bars stay
        ("hbar", KEYS, ("hbar", None, None)),
        ("bar", ["jp"], ("bar", None, None)),
        # unresolved keys come back unchanged
        ("flow", ["jp", "nope"], ("flow", None, None)),
        ("stacked_bar", ["jp", "na", "nope"], ("stacked_bar", None, None)),
    ])
    def test_table(self, requested, keys, expected):
        assert forms.choose_form(requested, keys, self._d()) == expected

    def test_a_highlight_does_not_stop_the_flow(self):
        assert forms.choose_form("stacked_hbar", KEYS, self._d(), has_highlight=True) == \
            ("flow", "breakdown_table", None)
        assert forms.FLOW_AUTO_MIN == 3

    def test_three_entities_are_needed_for_the_replacement(self):
        d = _data(a=_part("｜国内", [4, 3, None]), b=_part("｜北米", [3, 2, 1]), c=_part("｜欧州", [2, 1, 1]))
        assert forms.gate_flow(d, ["a", "b", "c"]) is None
        assert forms.choose_form("stacked_hbar", ["a", "b", "c"], d) == ("stacked_hbar", None, None)
        assert forms.choose_form("flow", ["a", "b", "c"], d) == ("flow", None, None)

    def test_the_fallback_is_what_the_validator_accepts_today(self):
        d = self._d()
        p = _one(_panel("flow", "jp", "est"), d)
        assert (p["form"], p["form_requested"], p["form_reason"]) == \
            ("stacked_hbar", "flow", "flow_unfit:derived_values")
        assert [s["values"] for s in p["series"]] == [[400, 300, 100], [5, 3, 1]] and "left_totals" not in p
        for keys, code in ((["na", "ov"], "overlapping_parts"), (["all", "jp", "na"], "not_breakdown"),
                           (["jp", "na", "car"], "mixed_dimensions")):
            assert f"flow の条件を満たしません（{code}）" in _reason(_panel("flow", *keys), d)
        assert "flow の条件を満たしません（negative）" in _reason(_panel("flow", "jp", "neg"), d)
        assert "flow の条件を満たしません（series_count）" in _reason(_panel("flow", "jp"), d)


# ----------------------------------------------------------------------
# resolve + validate: the panel contract
# ----------------------------------------------------------------------

CONTRACT = {"id", "form", "title", "unit", "caption", "judgment", "labels", "series", "notes",
            "left_totals", "right_totals", "total", "decimals", "emphasis", "part_of"}
PIPELINE_KEYS = {"labels_ref", "form_requested"}            # kept on every resolved panel, as before
SERIES_KEYS = {"name", "role", "values", "basis", "sources", "values_ref", "unit", "source", "_data"}


class TestResolve:
    def test_the_contract(self):
        # written in another order than the totals: the program sorts both columns
        d = _data(eu=_part("｜欧州", [100, 200, 100], labels=["C社", "A社", "B社"],
                           basis=["二次", "公表", "公表"]),
                  jp=_part("｜国内", [300, 100, 400], labels=["B社", "C社", "A社"]),
                  na=_part("｜北米", [300, 200, 100]))
        p = _one(_panel("flow", "eu", "jp", "na", highlight=["A社"], y_max=5), d)
        assert set(p) == CONTRACT | PIPELINE_KEYS
        assert all(set(s) == SERIES_KEYS for s in p["series"])
        want = {"id": "p1", "form": "flow", "title": "地域別売上高（2024年）", "unit": "億円",
                "caption": "出所（公表）", "judgment": "各社の地域構成を見る。",
                "labels": ["A社", "B社", "C社"], "part_of": "売上高 2024", "decimals": 0, "emphasis": "A社",
                "left_totals": [900.0, 600.0, 300.0], "right_totals": [800.0, 600.0, 400.0], "total": 1800.0,
                "notes": [SUM, BASIS]}
        assert {k: p[k] for k in want} == want
        assert [(s["name"], s["role"], s["values"], s["basis"]) for s in p["series"]] == [
            ("国内", "context", [400.0, 300.0, 100.0], ["公表"] * 3),
            ("北米", "context", [300.0, 200.0, 100.0], ["公表"] * 3),
            ("欧州", "context", [200.0, 100.0, 100.0], ["公表", "公表", "二次"])]
        # every cell keeps its own source; nothing but the totals is computed
        for s in p["series"]:
            assert [src["evidence_id"] for src in s["sources"]] == ["e_A社", "e_B社", "e_C社"]
            assert all(type(v) is float for v in s["values"]) and s["unit"] == "億円"
        assert all(type(t) is float for t in p["left_totals"] + p["right_totals"] + [p["total"]])
        assert p["form_requested"] == "flow" and "form_reason" not in p
        validate([p], style="enhanced", new_forms=True)
        json.dumps(p, ensure_ascii=False)

    def test_only_the_entities_every_part_has(self):
        d = _data(a=_part("｜国内", [400, 300, None, 50, 9], labels=FIRMS + ["D社", "合計"]),
                  b=_part("｜北米", [300, 200, 100, 9], labels=FIRMS + ["合計"]))
        p = _one(_panel("flow", "a", "b"), d)
        # C社 has no 国内, D社 no 北米: neither is drawn, and no cell is taken as 0; the total row is no entity
        assert p["labels"] == ["A社", "B社"] and p["left_totals"] == [700.0, 500.0]
        assert p["right_totals"] == [700.0, 500.0] and p["total"] == 1200.0 and p["notes"] == [SUM]

    def test_order_and_ties(self):
        d = _data(a=_part("｜国内", [1, 5, 1, 5], labels=["W", "X", "Y", "Z"]),
                  b=_part("｜北米", [2, 5, 2, 5], labels=["W", "X", "Y", "Z"]),
                  c=_part("｜欧州", [1, 5, 1, 5], labels=["W", "X", "Y", "Z"]))
        p = _one(_panel("flow", "a", "b", "c"), d)
        assert p["labels"] == ["X", "Z", "W", "Y"]                  # largest first, ties in the data's order
        assert [s["name"] for s in p["series"]] == ["北米", "国内", "欧州"]
        assert p["left_totals"] == [15.0, 15.0, 4.0, 4.0] and p["right_totals"] == [14.0, 12.0, 12.0]

    @pytest.mark.parametrize("highlight, expected", [
        (["B社"], "B社"), ("C社", "C社"), (["X社", "C社"], "C社"), (["X社"], None), (None, None), ([], None),
        (["北米"], None),                                            # a part is not an entity
    ])
    def test_emphasis(self, highlight, expected):
        extra = {} if highlight is None else {"highlight": highlight}
        p = _one(_panel("flow", *KEYS, **extra), _regions())
        assert p["emphasis"] == expected and "highlight" not in p and "y_max" not in p
        assert {s["role"] for s in p["series"]} == {"context"}

    def test_notes(self):
        def notes(**more):
            return _one(_panel("flow", *KEYS), _regions(**more))["notes"]
        assert notes() == [SUM]
        assert notes(all=_part("", [900, 600, 300])) == [SUM]
        assert notes(all=_part("", [900, 600, 306])) == [SUM]            # 98 % and more: rounding
        assert notes(all=_part("", [900, 600, 307])) == [SUM, PARTIAL]
        assert notes(all=_part("", [1000, None, None])) == [SUM, PARTIAL]
        assert notes(all=_part("", [1000, 600, 300], year=2023, period="2023")) == [SUM]
        d = _regions(all=_part("", [1000, 700, 400]))
        d["na"]["basis"] = ["公表", "換算", "公表"]
        assert _one(_panel("flow", *KEYS), d)["notes"] == [SUM, BASIS, PARTIAL]
        # the reported total is never drawn and never in the panel
        p = _one(_panel("flow", *KEYS), d)
        assert p["total"] == 1800.0 and 1000 not in p["left_totals"]

    def test_names_and_part_of(self):
        d = _data(a=_part("［自動車］｜北米", [4, 3, 1]), b=_part("［自動車］｜欧州", [3, 2, 1]))
        p = _one(_panel("flow", "a", "b"), d)
        assert p["part_of"] == "売上高（自動車） 2024" and [s["name"] for s in p["series"]] == ["北米", "欧州"]
        d = _data(a=_part("［自動車］", [4, 3, 1], period="2024Q1"), b=_part("［その他］", [3, 2, 1], period="2024Q1"),
                  all=_part("", [7, 5, 2], period="2024Q1"))
        p = _one(_panel("flow", "a", "b"), d)
        assert p["part_of"] == "売上高 2024Q1" and [s["name"] for s in p["series"]] == ["自動車", "その他"]
        # the LLM's series names are never used (it saw no values)
        llm = _panel("flow", *KEYS)
        llm["series"][0]["name"] = "北米"
        assert [s["name"] for s in _one(llm, _regions())["series"]] == ["国内", "北米", "欧州"]

    def test_the_title_takes_the_datas_unit(self):
        p = _one(_panel("flow", *KEYS, title="地域別売上高（兆円）"), _regions())
        assert p["title"] == "地域別売上高（億円）" and p["unit"] == "億円"
        p = _one(_panel("flow", *KEYS, title="地域別売上高"), _regions())
        apply_facts(p, "enhanced")
        assert p["title"] == "地域別売上高（億円）"

    def test_limits(self):
        # 2 x 2
        p = _one(_panel("flow", "a", "b"), _data(a=_part("｜国内", [3, 1], labels=["A社", "B社"]),
                                                  b=_part("｜北米", [1, 2], labels=["A社", "B社"])))
        assert (p["labels"], p["left_totals"], p["right_totals"], p["total"]) == \
            (["A社", "B社"], [4.0, 3.0], [4.0, 3.0], 7.0)
        # 8 entities x 6 parts, one dominant cell among tiny ones, zeros, large numbers
        labels = [f"E{i}" for i in range(8)]
        parts = {f"s{j}": _part(f"［事業{j}］", [1250000 if (i, j) == (0, 0) else (0 if (i + j) % 5 == 0 else i + j)
                                                for i in range(8)], labels=labels) for j in range(6)}
        whole = _part("", [sum(parts[k]["values"][i] for k in parts) for i in range(8)], labels=labels)
        p = _one(_panel("flow", *parts), _data(**parts, all=whole))
        assert len(p["labels"]) == 8 and len(p["series"]) == 6 and p["labels"][0] == "E0"
        assert p["series"][0]["name"] == "事業0" and p["series"][0]["values"][0] == 1250000.0
        cells = [v for s in p["series"] for v in s["values"]]
        assert p["total"] == sum(cells) and cells.count(0.0) > 0 and min(cells) == 0.0
        assert p["left_totals"] == sorted(p["left_totals"], reverse=True)
        assert p["right_totals"] == sorted(p["right_totals"], reverse=True)
        assert sum(p["left_totals"]) == sum(p["right_totals"]) == p["total"]
        # nine entities are more than the columns hold: the stacked bar, or the code
        nine = [f"E{i}" for i in range(9)]
        d = _data(**{k: _part(f"［事業{k}］", [5] * 9, labels=nine) for k in "abcde"})
        p = _one(_panel("flow", "a", "b"), d)
        assert (p["form"], p["form_reason"]) == ("stacked_hbar", "flow_unfit:too_many")
        assert "flow の条件を満たしません（too_many）" in _reason(_panel("flow", *"abcde"), d)

    def test_decimals_and_sums(self):
        d = _data(a=_part("｜国内", [0.1, 0.25, 12.5]), b=_part("｜北米", [0.2, 0.05, 7.5]))
        p = _one(_panel("flow", "a", "b"), d)
        assert p["decimals"] == 2 and p["labels"] == ["C社", "A社", "B社"]
        assert p["left_totals"] == [20.0, 0.3, 0.3]                 # 0.1 + 0.2 printed as 0.3, never 0.30000000000000004
        assert p["right_totals"] == [12.85, 7.75] and p["total"] == 20.6
        assert _one(_panel("flow", *KEYS), _regions())["decimals"] == 0
        d = _data(a=_part("｜国内", [1.5, 2, 3]), b=_part("｜北米", [1, 2, 3]))
        assert _one(_panel("flow", "a", "b"), d)["decimals"] == 1

    def test_long_names_stay_whole(self):
        long = ["株式会社とても長い名前のホールディングス", "Another Very Long Company Name Inc.", "C社"]
        d = _data(a=_part("［モビリティ・サービス事業］", [4, 3, 1], labels=long),
                  b=_part("［金融・保険その他の事業］", [3, 2, 1], labels=long), all=_part("", [7, 5, 2], labels=long))
        p = _one(_panel("flow", "a", "b"), d)
        assert p["labels"] == long and [s["name"] for s in p["series"]] == ["モビリティ・サービス事業",
                                                                           "金融・保険その他の事業"]

    def test_validate_structure(self):
        good = _one(_panel("flow", *KEYS), _regions())

        def broken(**change):
            p = json.loads(json.dumps(good))
            for key, value in change.items():
                if key.startswith("s0_"):
                    p["series"][0][key[3:]] = value
                elif value is KeyError:
                    p.pop(key)
                else:
                    p[key] = value
            with pytest.raises(SpecError) as e:
                validate([p], style="enhanced", new_forms=True)
            return str(e.value)
        validate([json.loads(json.dumps(good))], style="enhanced", new_forms=True)
        assert "notes" in broken(notes=[]) and "notes" in broken(notes=[BASIS, SUM]) and "notes" in broken(notes=None)
        assert "内訳は 2〜6 個" in broken(series=good["series"][:1], right_totals=[800.0])
        assert "2〜8 個" in broken(labels=["A社"])
        assert "2〜8 個" in broken(labels=["A社", "A社", "C社"])
        assert "長さが不一致" in broken(s0_values=[400.0, 300.0])
        assert "長さが不一致" in broken(s0_basis=["公表"]) and "長さが不一致" in broken(s0_sources=[])
        assert "0 以上の数値" in broken(s0_values=[400.0, -300.0, 100.0])
        assert "0 以上の数値" in broken(s0_values=[400.0, None, 100.0])
        assert "0 以上の数値" in broken(s0_values=[400.0, float("nan"), 100.0])
        assert "left_totals" in broken(left_totals=[900.0, 600.0, 301.0])
        assert "left_totals" in broken(left_totals=[900.0, 600.0]) and "left_totals" in broken(left_totals=KeyError)
        assert "right_totals" in broken(right_totals=[800.0, 600.0, 401.0])
        assert "total" in broken(total=1801.0) and "total" in broken(total=None)
        assert "decimals" in broken(decimals=3) and "decimals" in broken(decimals=KeyError)
        assert "part_of" in broken(part_of=None)
        assert "emphasis" in broken(emphasis="X社")
        # a node with nothing to draw
        assert "left_totals" in broken(s0_values=[400.0, 0.0, 100.0],
                                       series=[dict(s, values=[v if j != 1 else 0.0 for j, v in enumerate(s["values"])])
                                               for s in good["series"]],
                                       left_totals=[900.0, 0.0, 300.0], right_totals=[500.0, 400.0, 300.0],
                                       total=1200.0)

    def test_resolve_without_the_gate_never_raises(self):
        # resolve alone (no gate): whatever comes out, validate decides
        d = _regions(ov=_part("｜海外", [1, 1, 1]), other=_part("｜北米", [1, 2], labels=["X社", "Y社"]))
        r = resolve([_panel("flow", "na", "ov")], d, new_forms=True)[0]
        assert r["labels"] == FIRMS and [s["name"] for s in r["series"]] == ["売上高｜北米 2024", "売上高｜海外 2024"]
        validate([r], style="enhanced", new_forms=True)             # structure only: eligibility was the gate's
        r = resolve([_panel("flow", "jp", "other")], d, new_forms=True)[0]
        assert r["labels"] == [] and r["total"] == 0
        with pytest.raises(SpecError):
            validate([r], style="enhanced", new_forms=True)
        with pytest.raises(SpecError, match="データにありません"):
            resolve([_panel("flow", "jp", "nope")], d, new_forms=True)

    def test_replacement_is_recorded(self):
        p = _one(_panel("stacked_hbar", *KEYS, highlight=["B社"]), _regions())
        assert (p["form"], p["form_requested"], p["form_reason"], p["emphasis"]) == \
            ("flow", "stacked_hbar", "breakdown_table", "B社")
        _valid, rejected = validate_panels([_panel("flow", "jp", "na"), _panel("flow", "na", "jp", pid="p2", labels_ref="L_jp")],
                                           _regions(), style="enhanced", new_forms=True)
        assert "重複" in rejected[0][1]                              # the same parts twice say nothing new

    def test_off_and_classic_know_no_flow(self):
        d = _regions()
        for kw in ({"style": "enhanced"}, {"style": "classic"}, {"style": "classic", "new_forms": True}, {}):
            valid, rejected = validate_panels([_panel("flow", *KEYS)], d, **kw)
            assert not valid and "form が不正です（'flow'）" in rejected[0][1], kw
            # a stacked bar over the same series is the stacked bar it was
            valid, rejected = validate_panels([_panel("stacked_hbar", *KEYS)], d, **kw)
            assert not rejected and valid[0]["form"] == "stacked_hbar" and "left_totals" not in valid[0]
            assert "form_reason" not in valid[0] and "notes" not in valid[0]
        p = _one(_panel("flow", *KEYS), d)
        for kw in ({"style": "enhanced"}, {"style": "classic", "new_forms": True}, {}):
            with pytest.raises(SpecError, match="form が不正です"):
                validate([p], **kw)


# ----------------------------------------------------------------------
# facts, captions, the verified text
# ----------------------------------------------------------------------

_TREND = ("増加", "減少", "横ばい", "→", "最大は", "最小は", "流れ", "移動")


class TestFacts:
    def test_flow_gets_no_computed_sentence(self):
        d = _regions()
        d["eu"]["basis"] = ["公表", "二次", "公表"]
        p = _one(_panel("flow", *KEYS, judgment="A社が最小。"), d)
        assert panel_facts(p)["kind"] == "multi"
        record = apply_facts(p, "enhanced")
        assert "fact_added" not in record and "conflict" not in record and p["judgment"] == "A社が最小。"
        assert not any(w in p["judgment"] + p["caption"] for w in _TREND)
        # the data's own account of sources and certainty
        assert p["caption"] == "出所（公表）　出所（データ）: e_A社、e_B社、e_C社（公表8・二次1）。"
        classic = _one(_panel("flow", *KEYS), d)
        assert apply_facts(classic, "classic") == {} and classic["caption"] == "出所（公表）"

    def test_the_verified_text_lists_every_cell(self):
        p = _one(_panel("flow", *KEYS, highlight=["B社"]), _regions())
        sem = panel_semantics(p)
        assert list(sem) == ["form", "title", "unit", "labels", "series", "series_detail", "highlight",
                             "caption", "judgment"]
        assert sem["form"] == "flow" and sem["unit"] == "億円" and sem["highlight"] == ["B社"]
        assert sem["labels"] == FIRMS
        assert sem["series"] == {"国内": [400.0, 300.0, 100.0], "北米": [300.0, 200.0, 100.0],
                                 "欧州": [200.0, 100.0, 100.0]}
        assert [x["values_ref"] for x in sem["series_detail"]] == ["jp", "na", "eu"]
        from deep_research_tool.report.semantic_manifest import _series_lines
        # entity x part: one line per part, every entity's cell on it
        assert _series_lines(sem, "ja") == ["- 国内: A社=400.0; B社=300.0; C社=100.0",
                                           "- 北米: A社=300.0; B社=200.0; C社=100.0",
                                           "- 欧州: A社=200.0; B社=100.0; C社=100.0"]
        assert panel_semantics(_one(_panel("flow", *KEYS), _regions()))["highlight"] == []

    def test_grounding_checks_every_cell(self):
        d = _regions()
        for key, name in (("jp", "国内"), ("na", "北米"), ("eu", "欧州")):
            d[key]["sources"] = [dict(_src(f"e_{lab}"), raw_text=f"{name}の売上高は{v}億円")
                                 for lab, v in zip(FIRMS, d[key]["values"])]
        g = ground_panel(_one(_panel("flow", *KEYS), d), lambda _e, _u: None)
        assert g == {"checked": 9, "issues": []}


# ----------------------------------------------------------------------
# prompt
# ----------------------------------------------------------------------

class TestPrompt:
    def test_forms_per_style(self):
        assert STAGE3_FORMS == ("flow",) == forms.STAGE3_FORMS
        assert NEW_FORMS == forms.NEW_FORMS == STAGE1_FORMS + STAGE2_FORMS + STAGE3_FORMS + forms.STAGE4_FORMS + forms.STAGE5_FORMS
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
        assert "flow" not in old
        want = old.replace("{max_panels}", "3")
        for kw in ({"style": "classic"}, {"style": "classic", "new_forms": True}, {"style": "enhanced"},
                   {"style": "enhanced", "new_forms": False}, {}, {"new_forms": True}):
            got = spec.build_messages("1. 章", "目的", [], max_panels=3, language=lang, **kw)["system"]
            assert got == want and got.encode("utf-8") == want.encode("utf-8"), kw

    @pytest.mark.parametrize("lang", ["ja", "en"])
    def test_enhanced_prompt_offers_the_flow(self, lang):
        guide = spec.STYLE_GUIDES["enhanced_forms"][lang]
        on = spec.build_messages("1. 章", "目的", [], max_panels=4, language=lang, style="enhanced", new_forms=True)
        assert on["system"] == guide.replace("{max_panels}", "4")
        assert "|".join(FIVE + NEW_FORMS) in guide                  # the schema's form list
        assert " / ".join(FIVE + NEW_FORMS) in guide                # rule 2
        for word in ("flow_group", "scatter_with", "ridge_group", "highlight", "{max_panels}"):
            assert word in guide, word
        assert guide.count("{") == guide.count("}") and guide.count("（") == guide.count("）")
        assert guide.count("(") == guide.count(")")

    def test_what_the_rule_says(self):
        ja, en = (spec.STYLE_GUIDES["enhanced_forms"][k] for k in ("ja", "en"))
        assert "「各社×内訳」の帯で見せる=flow" in ja and "同じ flow_group の比較を 2〜6 本" in ja
        assert "合計の系列や「その他」を足さない" in ja and "お金や物の流れを表す図ではない" in ja
        assert "flow の系列も labels_ref が違ってよい" in ja
        assert "2-6 comparisons of one flow_group" in en and 'never add a total series or an "other" part' in en
        assert "it is not a diagram of money or goods moving" in en
        # the stage-1 / stage-2 rules are still there
        assert "同じ年の 2 つの指標で各社の位置を見る=scatter" in ja and "4〜12 系列" in ja and "=donut" in ja


# ----------------------------------------------------------------------
# data layer: real catalogs
# ----------------------------------------------------------------------

REGION_NAMES = ("売上高（国内）", "北米売上高", "Revenue (Europe)")           # the spellings sources use
TABLE = {"A社": (400, 300, 200), "B社": (300, 200, 100), "C社": (100, 100, 100)}
SEGMENTS = {"A社": (500, 400), "B社": (400, 200), "C社": (200, 100)}


def _ir(entity):
    return f"https://{'abc'['ABC'.index(entity[0])]}-corp.example.com/ir"


def _points(total=50, segments=True):
    """Each company's own report: revenue by region (three spellings of
    the metric name), by segment, and the company total."""
    pts = []
    for e, cells in TABLE.items():
        pts += [_dp(e, name, 2024, v, url=_ir(e)) for name, v in zip(REGION_NAMES, cells)]
        pts.append(_dp(e, "売上高", 2024, sum(cells) + total, url=_ir(e)))
        if segments:
            pts += [_dp(e, name, 2024, v, url=_ir(e))
                    for name, v in zip(("売上高（自動車）", "売上高（金融）"), SEGMENTS[e])]
    return pts


def _by_metric(cat):
    return {s.metric_key: k for k, s in cat.series.items()}


class TestDataLayer:
    def test_real_names_make_one_breakdown(self):
        cat = _build(_points(), new_forms=True)
        data = cat.to_data(extended=True)
        key = _by_metric(cat)
        assert set(key) == {"売上高", "売上高｜国内", "売上高｜北米", "売上高｜欧州", "売上高［自動車］", "売上高［金融］"}
        regions = [key[f"売上高｜{r}"] for r in ("国内", "北米", "欧州")]
        segments = [key["売上高［自動車］"], key["売上高［金融］"]]
        assert forms.gate_flow(data, regions) is None and forms.gate_flow(data, segments) is None
        assert sorted(map(sorted, forms.flow_groups(data))) == sorted(map(sorted, [regions, segments]))
        assert forms.candidate_counts(data)["flow"] == 2
        # regions with segments, or with the total: never
        assert forms.gate_flow(data, regions + segments) == "mixed_dimensions"
        assert forms.gate_flow(data, regions + [key["売上高"]]) == "not_breakdown"
        assert forms.flow_reported_totals(data, regions) == {"A社": 950.0, "B社": 650.0, "C社": 350.0}
        p = _one({"id": "p1", "form": "flow", "title": "地域別売上高", "labels_ref": data[regions[0]]["labels_ref"],
                  "series": [{"name": k, "values_ref": k, "role": "part"} for k in regions],
                  "caption": "c", "judgment": "j"}, data)
        assert p["labels"] == ["A社", "B社", "C社"] and [s["name"] for s in p["series"]] == ["国内", "北米", "欧州"]
        assert [s["values"] for s in p["series"]] == [[400.0, 300.0, 100.0], [300.0, 200.0, 100.0],
                                                      [200.0, 100.0, 100.0]]
        assert (p["part_of"], p["unit"], p["total"]) == ("売上高 2024", "億円", 1800.0)
        assert p["notes"][0] == SUM and PARTIAL in p["notes"]        # 900 of the 950 A社 reports

    def test_the_parts_exceeding_the_total_are_refused(self):
        cat = _build(_points(total=-100, segments=False), new_forms=True)
        data, key = cat.to_data(extended=True), _by_metric(cat)
        regions = [key[f"売上高｜{r}"] for r in ("国内", "北米", "欧州")]
        assert forms.gate_flow(data, regions) == "exceeds_total" and forms.flow_groups(data) == []

    def test_a_row_from_two_sources_is_refused(self):
        pts = _points(segments=False)
        pts = [p for p in pts if not (p.subject == "B社" and p.metric_name == "北米売上高")]
        pts.append(_dp("B社", "北米売上高", 2024, 200, url="https://news.example.org/b"))
        cat = _build(pts, new_forms=True)
        data, key = cat.to_data(extended=True), _by_metric(cat)
        regions = [key[f"売上高｜{r}"] for r in ("国内", "北米", "欧州")]
        assert forms.gate_flow(data, regions) == "multi_source_row"

    def test_catalog_hints(self):
        cat = _build(_points(), new_forms=True)
        plain = {it["name"]: it for it in cat.catalog_for_prompt()}
        hinted = {it["name"]: it for it in cat.catalog_for_prompt(forms=True)}
        extra = ("forms", "ridge_group", "scatter_with", "flow_group")
        assert all(not set(extra) & set(it) for it in plain.values())
        assert {n: {k: v for k, v in it.items() if k not in extra} for n, it in hinted.items()} == plain
        by_key = {it["values_ref"]: it for it in hinted.values()}
        key = _by_metric(cat)
        groups = {m: by_key[k].get("flow_group") for m, k in key.items()}
        assert groups["売上高｜国内"] == groups["売上高｜北米"] == groups["売上高｜欧州"] == "f1"
        assert groups["売上高［自動車］"] == groups["売上高［金融］"] == "f2" and groups["売上高"] is None
        assert all(("flow" in by_key[k]["forms"]) == (m != "売上高") for m, k in key.items())
        assert all("values" not in it for it in hinted.values())

    def test_without_the_switch_the_catalog_has_no_metric_keys(self):
        off = _build(_points())
        assert forms.flow_groups(off.to_data(extended=True)) == []
        assert off.to_data() == _build(_points(), new_forms=True).to_data()


# ----------------------------------------------------------------------
# pipeline: chart_yield.json through the real chart step
# ----------------------------------------------------------------------

class _FlowLLM:
    """Fake chart designer: a stacked bar over the regional breakdown, a
    flow by name over the segments, a flow mixing both and a flow with
    the total among its parts."""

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
                    "series": [{"name": it["name"], "values_ref": it["values_ref"], "role": "part"} for it in its],
                    "caption": "出所は各社の公表資料。", "judgment": "各社の構成を見る。", "form_reason": "LLM",
                    **extra}
        regions = [f"{n} 2024" for n in REGION_NAMES]
        segments = ["売上高（自動車） 2024", "売上高（金融） 2024"]
        panels = [panel("auto", "stacked_hbar", *regions, highlight=["B社"]),
                  panel("seg", "flow", *segments),
                  panel("mix", "flow", *regions, *segments),
                  panel("tot", "flow", "売上高 2024", *regions[:2])]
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
                        auto_figures=True, chart_max_per_section=6, **report)
    llm = _FlowLLM()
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
    def test_the_flow_is_recorded(self, tmp_path, monkeypatch):
        r = _run_pipeline(tmp_path, monkeypatch)
        assert r.y["style"] == "enhanced" and r.y["new_forms"] is True
        assert r.ch["candidates"] == chart_census.census_stage1(r.data) == forms.candidate_counts(r.data) == \
            {"donut": 0, "slope": 0, "line_period": 0, "ridge": 0, "scatter": 0, "heatmap": 0, "flow": 2,
             "bubble": 0, "rank": 0, "area": 0, "spread": 0}
        assert r.ch["proposed"] == 4 and r.ch["valid"] == 2
        got = {p["id"]: (p["form"], p["form_requested"], p["form_reason"], p["rendered"]) for p in r.ch["panels"]}
        assert got == {"s1_auto": ("flow", "stacked_hbar", "breakdown_table", True),
                       "s1_seg": ("flow", "flow", None, True)}
        # the total among its parts is no breakdown, and is not stacked with them either
        assert r.ch["rejected"] == [
            {"id": "s1_mix", "reason": "s1_mix: flow の条件を満たしません（mixed_dimensions）", "form_requested": "flow"},
            {"id": "s1_tot", "reason": "s1_tot: flow の条件を満たしません（not_breakdown）", "form_requested": "flow"}]
        assert "s1_tot" not in r.drawn
        # the panel the renderers get is the contract
        auto, seg = r.drawn["s1_auto"], r.drawn["s1_seg"]
        assert CONTRACT <= set(auto) and CONTRACT <= set(seg)
        assert auto["labels"] == ["A社", "B社", "C社"] and auto["emphasis"] == "B社"
        assert [(s["name"], s["values"]) for s in auto["series"]] == [
            ("国内", [400.0, 300.0, 100.0]), ("北米", [300.0, 200.0, 100.0]), ("欧州", [200.0, 100.0, 100.0])]
        assert (auto["left_totals"], auto["right_totals"], auto["total"]) == \
            ([900.0, 600.0, 300.0], [800.0, 600.0, 400.0], 1800.0)
        assert auto["part_of"] == "売上高 2024" and auto["notes"][0] == SUM and PARTIAL in auto["notes"]
        assert [(s["name"], s["values"]) for s in seg["series"]] == [("自動車", [500.0, 400.0, 200.0]),
                                                                    ("金融", [400.0, 200.0, 100.0])]
        assert seg["emphasis"] is None and seg["title"].endswith("（億円）")
        # no computed sentence; the report's verified text lists every cell
        assert "データ:" not in auto["judgment"]
        fig = next(f for f in r.figs if f.figure_id == "s1_auto")
        assert fig.chart_data["form"] == "flow" and fig.chart_data["highlight"] == ["B社"]
        assert fig.chart_data["series"]["北米"] == [300.0, 200.0, 100.0]
        # the prompt offered the form, with the group on the series
        system, cat = r.llm.calls[0]
        assert system == spec.STYLE_GUIDE_ENHANCED_JA.replace("{max_panels}", "6") and "flow" in system
        by = {it["name"]: it for it in cat}
        assert {by[f"{n} 2024"]["flow_group"] for n in REGION_NAMES} == {"f1"}
        assert "flow_group" not in by["売上高 2024"]

    @pytest.mark.parametrize("report", [{"chart_new_forms": False},
                                        {"chart_style": "classic"},
                                        {"chart_style": "classic", "chart_new_forms": False}])
    def test_switched_off_is_as_before(self, tmp_path, monkeypatch, report):
        r = _run_pipeline(tmp_path, monkeypatch, **report)
        assert r.y["new_forms"] is False and "candidates" not in r.ch
        system, cat = r.llm.calls[0]
        assert system == spec.STYLE_GUIDE_JA.replace("{max_panels}", "6") and "flow" not in system
        assert all(not {"forms", "flow_group", "scatter_with"} & set(it) for it in cat)
        assert not any({"metric_key", "period"} & set(s) for s in r.data.values() if isinstance(s, dict))
        # the stacked bar is the stacked bar it was; a flow is an unknown form
        got = {p["id"]: (p["form"], p["form_requested"], p["form_reason"]) for p in r.ch["panels"]}
        assert got == {"s1_auto": ("stacked_hbar", "stacked_hbar", None)}
        assert "left_totals" not in r.drawn["s1_auto"] and "notes" not in r.drawn["s1_auto"]
        reasons = {x["id"]: x["reason"] for x in r.ch["rejected"]}
        assert set(reasons) == {"s1_seg", "s1_mix", "s1_tot"}
        assert all("form が不正です（'flow'）" in why and "→" not in why for why in reasons.values())


# ---- found by the review of the first version -------------------------------

def _url(entity):
    return f"https://c{sum(map(ord, entity))}.example.com/ir"


def _table(table, parts, fmt="売上高（{}）", unit="億円", year=2024, total=None, total_unit=None):
    """Each company's own report: one value per part (``fmt`` makes the
    metric name) and, with ``total``, the company total."""
    pts = []
    for e, cells in table.items():
        pts += [_dp(e, fmt.format(m), year, v, unit, url=_url(e)) for m, v in zip(parts, cells)]
        if total and e in total:
            pts.append(_dp(e, fmt.split("（")[0], year, total[e], total_unit or unit, url=_url(e)))
    return pts


def _ask(points, form="flow", pick=None):
    """(data, the part series, the gate's code, drawn panels, rejection
    reasons) of a panel over every series with a qualifier."""
    data = _build(points, new_forms=True).to_data(extended=True)
    keys = [k for k, d in data.items() if isinstance(d, dict) and "values" in d
            and (pick(d) if pick else forms.split_metric_key(d.get("metric_key"))[1])]
    panel = {"id": "p1", "form": form, "title": "内訳", "labels_ref": data[keys[0]]["labels_ref"],
             "series": [{"name": k, "values_ref": k, "role": "part"} for k in keys], "caption": "c", "judgment": "j"}
    valid, rejected = validate_panels([panel], data, style="enhanced", new_forms=True)
    return SimpleNamespace(data=data, keys=keys, code=forms.gate_flow(data, keys), valid=valid,
                           why=[w for _p, w in rejected])


REGIONS = ("国内", "北米", "欧州")
RATES = {"A社": (1.2, 3.4, 2.2), "B社": (2.0, 1.0, 3.0), "C社": (1.5, 1.5, 1.5)}
SUMS = {e: sum(v) for e, v in TABLE.items()}


class TestReviewAdditive:
    @pytest.mark.parametrize("fmt, unit, table", [
        ("PER（{}）", "倍", RATES), ("成長率（{}）", "ポイント", RATES), ("販売価格（{}）", "円", TABLE),
        ("従業員1人当たり売上高（{}）", "万円", TABLE), ("ROE（{}）", "億円", TABLE), ("平均単価（{}）", "円", TABLE),
    ])
    def test_rates_and_prices_are_never_summed(self, fmt, unit, table):
        r = _ask(_table(table, REGIONS, fmt=fmt, unit=unit))
        assert r.code == "not_additive" and not r.valid
        assert r.why == ["p1: flow の条件を満たしません（not_additive）"]        # and no stacked bar either
        assert forms.flow_groups(r.data) == [] and forms.candidate_counts(r.data)["flow"] == 0
        assert not any("flow" in h["forms"] for h in forms.drawable_forms(r.data).values())

    @pytest.mark.parametrize("change", [
        {"unit": "倍"}, {"unit": "pt"}, {"unit": "ポイント"}, {"unit": "bps"}, {"unit": "円/kg"}, {"unit": "万円／人"},
        {"unit": "1人当たり万円"}, {"unit": "USD per unit"}, {"unit": "位"},
        {"metric": "営業利益率"}, {"metric": "前年比"}, {"metric": "販売単価"}, {"metric": "価格"}, {"metric": "指数"},
        {"metric": "利回り"}, {"metric": "シェア"}, {"metric": "roe"}, {"metric": "eps"}, {"metric": "pbr"},
        {"metric": "売上高", "name_as": "Average price"}, {"metric": "売上高", "name_as": "Revenue per employee"},
    ])
    def test_rate_like_units_and_metrics(self, change):
        def part(q, values):
            kw = {k: v for k, v in change.items() if k != "name_as"}
            d = _part(q, values, **kw)
            if "name_as" in change:
                d["name"] = f"{change['name_as']}（{q[1:]}） 2024"
            return d
        assert _gate(part("｜国内", [4, 3, 1]), part("｜北米", [3, 2, 1])) == "not_additive"

    @pytest.mark.parametrize("metric, unit", [("売上高", "億円"), ("営業利益", "百万ドル"), ("生産量", "万台"),
                                              ("従業員数", "人"), ("出荷量", "万トン"), ("店舗数", "店")])
    def test_amounts_and_counts_add_up(self, metric, unit):
        assert _gate(_part("｜国内", [4, 3, 1], metric=metric, unit=unit),
                     _part("｜北米", [3, 2, 1], metric=metric, unit=unit)) is None
        assert _ask(_table(TABLE, REGIONS, fmt=metric + "（{}）", unit=unit)).code is None

    def test_shares_keep_their_own_code_and_may_still_be_stacked(self):
        shares = {"A社": (40, 30, 30), "B社": (50, 30, 20), "C社": (30, 30, 40)}
        r = _ask(_table(shares, REGIONS, fmt="売上構成比（{}）", unit="%"))
        assert r.code == "unit_percent" and r.why == ["p1: flow の条件を満たしません（unit_percent）"]
        d = _data(a=_part("｜国内", [40, 50, 30], unit="%", base="%", metric="売上構成比"),
                  b=_part("｜北米", [60, 50, 70], unit="%", base="%", metric="売上構成比"))
        assert forms.choose_form("flow", ["a", "b"], d) == ("stacked_hbar", "flow_unfit:unit_percent", None)


class TestReviewSegments:
    @pytest.mark.parametrize("names", [
        ("自動車", "金融", "小計"), ("自動車", "金融", "セグメント計"), ("全セグメント", "自動車", "金融"),
        ("全店", "既存店", "新店"), ("グループ", "単独"), ("グロス", "ネット"), ("税前", "税後"),
        ("上限", "下限", "中央"), ("期首", "期末", "期中"), ("最大", "最小", "標準"), ("Total", "自動車", "金融"),
        ("既存事業", "新規事業"), ("Gross", "Net"),
    ])
    def test_bases_and_totals_are_not_segments(self, names):
        table = {e: v[:len(names)] for e, v in TABLE.items()}
        r = _ask(_table(table, names, total={e: 5000 for e in TABLE}))       # even under a large reported total
        assert r.code == "overlapping_parts" and not r.valid and "overlapping_parts" in r.why[0]
        # a group, if any, is made of the real segments only
        assert all(set(g) < set(r.keys) for g in forms.flow_groups(r.data))
        bad = [k for k in r.keys if forms._whole_segment(forms.split_metric_key(r.data[k]["metric_key"])[1][1:-1])]
        assert bad and not any(k in g for g in forms.flow_groups(r.data) for k in bad)

    @pytest.mark.parametrize("names", [("自動車", "金融"), ("自動車", "新車", "金融"), ("東京", "関東", "首都圏"),
                                       ("EMEA", "Americas", "APAC")])
    def test_segments_need_the_reported_total(self, names):
        table = {e: v[:len(names)] for e, v in TABLE.items()}
        r = _ask(_table(table, names))
        assert r.code == "no_total" and r.why == ["p1: flow の条件を満たしません（no_total）"]
        assert forms.flow_groups(r.data) == []
        # the total of one company only is not enough
        r = _ask(_table(table, names, total={"A社": 5000}))
        assert r.code == "no_total" and not r.valid
        # with every total, and the parts within it: drawn
        r = _ask(_table(table, names, total={e: sum(v) for e, v in table.items()}))
        assert r.code is None and [p["form"] for p in r.valid] == ["flow"]
        assert forms.flow_groups(r.data) == [r.keys]
        # overlapping names add up to more than the whole
        r = _ask(_table(table, names, total={e: 0.9 * sum(v) for e, v in table.items()}))
        assert r.code == "exceeds_total" and not r.valid

    def test_regions_keep_their_rules(self):
        assert _ask(_table(TABLE, REGIONS)).code is None                # no total needed: a closed set of words
        assert _two("［自動車］｜北米", "［自動車］｜欧州") is None      # the regions of a segment, likewise
        assert _two("［自動車］", "［金融］") == "no_total"
        assert _two("［自動車］｜北米", "［金融］｜北米") == "no_total"
        # the total of the company is not the total of its 北米
        assert _segments("［自動車］｜北米", "［金融］｜北米", whole="") == "no_total"

    def test_a_region_the_data_layer_does_not_know_is_a_segment(self):
        r = _ask(_table(TABLE, ("EMEA", "北米", "欧州")))
        assert r.code == "mixed_dimensions" and not r.valid
        assert forms.flow_groups(r.data) == [[k for k in r.keys if "［" not in r.data[k]["metric_key"]]]


class TestReviewTotals:
    BIG = {"A社": (6000, 5000, 4000), "B社": (5000, 4000, 3000), "C社": (3000, 2000, 2000)}

    def _run(self, total):
        r = _ask(_table(self.BIG, REGIONS, total=total, total_unit="兆円"))
        whole = next(d for d in r.data.values() if isinstance(d, dict) and d.get("metric_key") == "売上高")
        assert whole["unit"] == "兆円" and r.data[r.keys[0]]["unit"] == "億円"
        return r

    def test_a_total_in_another_scale_is_still_the_total(self):
        r = self._run({"A社": 1.2, "B社": 1.0, "C社": 0.5})              # 15,000 億円 of parts under 1.2 兆円
        assert r.code == "exceeds_total" and r.why == ["p1: flow の条件を満たしません（exceeds_total）"]
        assert forms.flow_reported_totals(r.data, r.keys) == pytest.approx({"A社": 12000, "B社": 10000, "C社": 5000})
        r = self._run({"A社": 1.5, "B社": 1.2, "C社": 0.7})
        assert r.code is None and r.valid[0]["notes"] == [SUM, BASIS]
        r = self._run({"A社": 2.0, "B社": 1.2, "C社": 0.7})              # 15,000 of 20,000: the note is back
        assert r.code is None and PARTIAL in r.valid[0]["notes"]
        assert r.valid[0]["left_totals"] == [15000.0, 12000.0, 7000.0]  # the total itself is never drawn

    def test_a_coarser_total_is_read_with_its_rounding(self):
        def gate(parts_a, total_a):
            d = _data(jp=_part("｜国内", [parts_a - 500, 300, 100]), na=_part("｜北米", [500, 200, 100]),
                      all=_part("", [total_a, 0.1, 0.1], unit="兆円"))
            return forms.gate_flow(d, ["jp", "na"])
        assert gate(12400, 1.2) is None             # 1.2 兆円 is up to 12,500 億円 (+ 2 %)
        assert gate(12740, 1.2) is None
        assert gate(12750, 1.2) == "exceeds_total"
        assert gate(12250, 1.20) is None and gate(12400, 1.22) is None
        assert gate(12900, 1.25) == "exceeds_total"                     # two decimals: 12,550 + 2 %

    def test_another_base_unit_is_not_the_total(self):
        d = _regions(all=_part("", [1, 1, 1], unit="億ドル", base="ドル"))
        assert forms.gate_flow(d, KEYS) is None and forms.flow_reported_totals(d, KEYS) == {}

    def test_a_flow_over_the_total_is_not_stacked_instead(self):
        r = _ask(_table(TABLE, REGIONS, total={"A社": 700, "B社": 600, "C社": 300}))
        assert r.code == "exceeds_total" and not r.valid and "exceeds_total" in r.why[0]
        for code in ("exceeds_total", "not_additive", "no_total", "aggregate_row", "not_breakdown",
                     "overlapping_parts", "mixed_dimensions"):
            assert code in forms._FLOW_NO_STACK


class TestReviewAggregates:
    @pytest.mark.parametrize("label, want", [
        ("業界計", True), ("主要5社", True), ("5社合計", True), ("国内メーカー計", True), ("全社", True),
        ("市場全体", True), ("合計", True), ("総計", True), ("小計", True), ("上位10社", True), ("大手３社", True),
        ("5社", True), ("主要各社", True), ("主要五社", True), ("業界全体", True), ("業界平均", True),
        ("全体", True), ("全社合計", True), ("Total", True), ("Industry total", True), ("その他", True),
        ("A社", False), ("平和不動産", False), ("トータルエナジーズ", False), ("TotalEnergies", False),
        ("合同会社ABC", False), ("全日本空輸", False), ("計測技研", False), ("日建設計", False),
        ("セイコー時計", False), ("弥生会計", False), ("三社電機製作所", False), ("トヨタグループ", False),
        ("全国農業協同組合連合会", False), ("市場開発", False), ("大手町建物", False),
    ])
    def test_labels(self, label, want):
        assert forms.is_aggregate_label(label) is want

    @pytest.mark.parametrize("label", ["業界計", "主要5社", "5社合計", "国内メーカー計", "全社", "市場全体"])
    def test_a_total_row_is_not_an_entity(self, label):
        r = _ask(_table(dict(TABLE, **{label: (800, 600, 400)}), REGIONS))
        assert r.code is None and r.valid[0]["labels"] == ["A社", "B社", "C社"]
        assert r.valid[0]["right_totals"] == [800.0, 600.0, 400.0]      # not doubled

    def test_a_row_that_is_the_sum_of_the_others_refuses_the_panel(self):
        r = _ask(_table(dict(TABLE, トヨタグループ=(800, 600, 400)), REGIONS))
        assert r.code == "aggregate_row" and r.why == ["p1: flow の条件を満たしません（aggregate_row）"]
        assert forms.flow_groups(r.data) == []
        # within 1 %; a company that is merely large is an entity
        assert _ask(_table(dict(TABLE, 大手=(805, 597, 402)), REGIONS)).code == "aggregate_row"
        assert _ask(_table(dict(TABLE, 大手=(800, 600, 300)), REGIONS)).code is None
        # with fewer than three others nothing can be told (B = A + C happens)
        d = _data(a=_part("｜国内", [4, 3, 1]), b=_part("｜北米", [2, 1, 1]))
        assert forms.gate_flow(d, ["a", "b"]) is None

    def test_scatter_and_heatmap_share_the_test(self):
        from deep_research_tool.tests.test_chart_stage2_forms import _cmp
        names = ["A社", "B社", "C社", "D社", "業界計", "主要5社"]
        d = _data(x=_cmp(names, [1200, 800, 450, 300, 2750, 2750]),
                  y=_cmp(names, [12.5, 8.0, 15.0, 5.5, 9.0, 9.0], unit="%", metric="営業利益率"))
        p = _one(dict(_panel("scatter", "x", "y"), title="売上高と利益率"), d)
        assert p["labels"] == names[:4] and p["notes"] == [forms.SCATTER_AGGREGATE_NOTE.format(n=2)]


class TestReviewNoStack:
    def test_the_total_of_a_time_series_is_not_stacked_on_its_parts(self):
        pts = []
        for y, (t, a, b) in zip((2021, 2022, 2023, 2024), ((900, 500, 400), (950, 520, 430), (1000, 540, 460),
                                                           (1100, 600, 500))):
            pts += [_dp("A社", "売上高", y, t, url=_url("A社")), _dp("A社", "売上高（国内）", y, a, url=_url("A社")),
                    _dp("A社", "売上高（海外）", y, b, url=_url("A社"))]
        r = _ask(pts, pick=lambda d: d.get("kind") == "time")
        assert len(r.keys) == 3 and r.code == "not_comparison"
        assert not r.valid and r.why == ["p1: flow の条件を満たしません（not_breakdown）"]
        # the two parts alone are parts: the stacked bar they can be
        r = _ask(pts, pick=lambda d: d.get("kind") == "time" and "｜" in d["metric_key"])
        assert [(p["form"], p["form_reason"]) for p in r.valid] == [("stacked_hbar", "flow_unfit:not_comparison")]

    def test_a_total_of_another_year_is_still_the_total(self):
        pts = _table(TABLE, REGIONS[:1]) + [_dp(e, "売上高", 2023, v, url=_url(e)) for e, v in SUMS.items()]
        r = _ask(pts, pick=lambda d: d.get("kind") == "comparison")
        assert len(r.keys) == 2 and r.code == "year_mismatch"
        assert not r.valid and r.why == ["p1: flow の条件を満たしません（not_breakdown）"]

    def test_the_first_code_does_not_hide_the_others(self):
        d = _regions(ov23=_part("｜海外", [5, 3, 2], year=2023, period="2023"),
                     car23=_part("［自動車］", [5, 3, 2], year=2023, period="2023"),
                     rate=_part("｜北米", [5, 3, 2], metric="単価", year=2023, period="2023"),
                     rate2=_part("｜国内", [5, 3, 2], metric="単価"),
                     na23=_part("｜北米", [5, 3, 2], year=2023, period="2023"))
        assert forms.choose_form("flow", ["na", "ov23"], d) == ("flow", None, "overlapping_parts")
        assert forms.choose_form("flow", ["jp", "car23"], d) == ("flow", None, "mixed_dimensions")
        assert forms.choose_form("flow", ["rate", "rate2"], d) == ("flow", None, "not_additive")
        assert forms.gate_flow(d, ["rate", "rate2"]) == "year_mismatch"
        # parts of one whole that fail for another reason are still stacked
        assert forms.choose_form("flow", ["jp", "na23"], d) == ("stacked_hbar", "flow_unfit:year_mismatch", None)
        # a stacked bar somebody asks for by name is the validator's business, as before
        assert forms.choose_form("stacked_hbar", ["na", "ov23"], d) == ("stacked_hbar", None, None)


class TestReviewNames:
    def test_names_are_the_sources_spelling(self):
        names = ("EMEA", "Americas", "APAC")
        r = _ask(_table(TABLE, names, fmt="EBITDA（{}）", total=SUMS))
        p = r.valid[0]
        assert [s["name"] for s in p["series"]] == ["EMEA", "Americas", "APAC"] and p["part_of"] == "EBITDA 2024"
        assert {r.data[k]["metric_key"] for k in r.keys} == {"ebitda［emea］", "ebitda［americas］", "ebitda［apac］"}

    def test_a_translated_scope_keeps_the_data_layers_word(self):
        r = _ask(_table(TABLE, ("Japan", "North America", "Europe"), fmt="Revenue ({})"))
        p = r.valid[0]
        assert [s["name"] for s in p["series"]] == ["日本", "北米", "欧州"] and p["part_of"] == "Revenue 2024"
        # different spellings of the metric: the word they share
        p = _one(_panel("flow", *KEYS), _regions())
        assert p["part_of"] == "売上高 2024"
        cat = _build(_points(segments=False), new_forms=True)
        data, key = cat.to_data(extended=True), _by_metric(cat)
        regions = [key[f"売上高｜{r}"] for r in ("国内", "北米", "欧州")]
        assert forms.flow_part_names(data, regions) == ("売上高", ["国内", "北米", "欧州"])

    def test_a_segment_of_mixed_case(self):
        d = _data(a=_part("［ev］", [4, 3, 1], name="Revenue (EV) 2024"),
                  b=_part("［cloud services］", [3, 2, 1], name="Revenue (Cloud Services) 2024"),
                  all=_part("", [7, 5, 2], name="Revenue 2024"))
        assert forms.flow_part_names(d, ["a", "b"]) == ("Revenue", ["EV", "Cloud Services"])

    def test_malformed_groups_never_raise(self):
        d = _regions(x=_part("｜中国", [1, 1, 1], year="2024"), y=_part("｜中東", [1, 1, 1], year=True, period=5))
        assert forms.flow_groups(d) == [KEYS] and forms.candidate_counts(d)["flow"] == 1
