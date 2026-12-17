"""
Chart candidates (figure first): what the program enumerates from a
chapter's catalog, and how it scores it.

- every candidate is a panel the existing gates accept (the resolved
  panel validates again as it is);
- ids come from the data (chapter, drawn form, series identity), not
  from catalog keys or the enumeration order;
- the classic style and the switch off enumerate the five old forms;
- score: 0..1, a weighted sum of four documented parts, with the
  ordering properties each part promises;
- two forms of one series set: the better-placed one is first, the
  other is marked;
- the caps drop nothing silently.

No LLM, no network.
"""

import copy

import pytest

from deep_research_tool.chartkit import NEW_FORMS, build_section_catalog, spec
from deep_research_tool.chartkit import candidates as C
from deep_research_tool.chartkit.data_layer import DEFAULT_PRIMARY_DOMAINS, SourcePolicy
from deep_research_tool.evidence.numerical_extractor import NumericalDataPoint, NumericalDataStore
from deep_research_tool.report import web_images

GOV = "https://www.meti.go.jp/statistics/a"
FIRM, FIRM2 = "https://firm.example.com/report", "https://other.example.net/note"
OLD = ("bar", "hbar", "stacked_bar", "stacked_hbar", "line_xy")


def dp(subject, metric, year, value, unit="億円", url=GOV, **kw):
    kw.setdefault("raw_text", f"{value}{unit}")
    kw.setdefault("section_id", "1")
    return NumericalDataPoint(value=value, unit=unit, metric_name=metric, subject=subject, year=year,
                              source_url=url, source_title=url.split("/")[2], **kw)


def points():
    pts = [dp(e, "国内シェア", 2024, v, "%", FIRM, evidence_id="ev_firm")
           for e, v in (("A社", 45.2), ("B社", 30.1), ("C社", 14.6), ("その他", 10.1))]
    pts.append(dp("A社", "国内シェア", 2024, 47.0, "%", GOV, evidence_id="ev_gov"))
    pts += [dp("A社", "売上高", 2020, 100), dp("A社", "売上高", 2024, 130),
            dp("B社", "売上高", 2020, 80, url=FIRM), dp("B社", "売上高", 2024, 60, url=FIRM2)]
    for i, e in enumerate("PQRST"):
        pts += [dp(f"{e}社", "生産量", y, 50 + 20 * i + (y - 2020) * (i + 1), "万トン")
                for y in (2020, 2021, 2022, 2023)]
    pts += [dp("A社", "出荷台数", 2023 + (q > 4), v, "万台", quarter=f"Q{(q - 1) % 4 + 1}")
            for q, v in ((1, 12), (2, 13.5), (3, 15), (4, 14), (5, 16))]
    return pts


def catalog(style="enhanced", new_forms=True, pts=None, sid="1"):
    policy = SourcePolicy.for_style(style, DEFAULT_PRIMARY_DOMAINS)
    return build_section_catalog(pts if pts is not None else points(), sid, [], primary_domains=policy,
                                 drop_mixed_periods=(style == "enhanced"), new_forms=new_forms)


def enumerate_(style="enhanced", new_forms=True, profile=None, **kw):
    stats = {}
    cat = catalog(style, new_forms, kw.pop("pts", None))
    return C.enumerate_candidates(cat, style, new_forms, profile, stats=stats, **kw), stats, cat


class TestGates:

    @pytest.mark.parametrize("style,new_forms", [("enhanced", True), ("enhanced", False), ("classic", False)])
    def test_every_candidate_passes_its_gate(self, style, new_forms):
        cands, stats, cat = enumerate_(style, new_forms)
        assert cands and stats["valid"] == len(cands)
        nf = new_forms and style == "enhanced"
        for c in cands:
            panel = c["panel"]
            assert panel["id"] == c["id"] and panel["form"] == c["form"]
            # the resolved panel is valid as stored
            spec.validate([copy.deepcopy(panel)], style=style, new_forms=nf)
            # and the same series in the same form pass the gates again from the data
            redo = {"id": "x", "form": c["form"], "title": c["title"],
                    "labels_ref": cat.series[c["series_keys"][0]].labels_ref,
                    "series": [{"name": cat.series[k].name, "values_ref": k,
                                "role": "emphasis" if i == 0 else "context"}
                               for i, k in enumerate(c["series_keys"])],
                    "caption": "c", "judgment": "j"}
            valid, rejected = spec.validate_panels([redo], cat.to_data(extended=nf), style=style, new_forms=nf)
            assert valid and not rejected, (c["form"], rejected)
            assert valid[0]["form"] == c["form"]

    def test_new_forms_are_enumerated_when_on(self):
        cands, _s, _c = enumerate_()
        forms = {c["form"] for c in cands}
        assert {"donut", "slope", "ridge", "line_period", "heatmap", "spread"} <= forms

    @pytest.mark.parametrize("style,new_forms", [("classic", True), ("classic", False), ("enhanced", False)])
    def test_classic_or_switch_off_enumerates_only_the_five_old_forms(self, style, new_forms):
        cands, _s, _c = enumerate_(style, new_forms)
        assert cands
        assert {c["form"] for c in cands} <= set(OLD)
        assert not {c["form"] for c in cands} & set(NEW_FORMS)
        # nothing of the new forms' resolution is in the panels either
        assert all("notes" not in c["panel"] for c in cands)

    def test_empty_catalog(self):
        cands, stats, _c = enumerate_(pts=[])
        assert cands == [] and stats["requested"] == 0


class TestContent:

    def test_fields(self):
        cands, _s, _c = enumerate_()
        for c in cands:
            assert c["kind"] == "chart" and c["section"] == "1"
            assert c["id"].startswith("ch_") and len(c["id"]) == 15
            assert c["title"] and c["shows"].endswith("。") and "\n" not in c["shows"]
            assert set(c["score_parts"]) == {"source", "completeness", "change", "topic"}
            assert c["source_line"].startswith("出所")
            assert c["panel"]["caption"] and c["panel"]["judgment"]

    def test_key_values_are_values_of_the_panel(self):
        cands, _s, _c = enumerate_()
        for c in cands:
            plotted = set()
            for s in c["panel"]["series"]:
                for v in s["values"]:
                    v = v.get("y") if isinstance(v, dict) else v
                    if isinstance(v, (int, float)):
                        plotted.add(round(float(v), 6))
            for kv in c["key_values"]:
                if kv["unit"] == "%" and "変化率" in kv["label"]:
                    continue                       # computed from two plotted values
                assert round(float(kv["value"]), 6) in plotted, (c["form"], kv)

    def test_single_series_facts(self):
        cands, _s, _c = enumerate_()
        slope = next(c for c in cands if c["form"] == "slope" and c["title"].startswith("A社 売上高"))
        labels = {kv["label"]: kv for kv in slope["key_values"]}
        assert labels["A社 売上高 2020"]["value"] == 100 and labels["A社 売上高 2024"]["value"] == 130
        assert labels["2020→2024の変化率"] == {"label": "2020→2024の変化率", "value": 30.0, "unit": "%"}
        assert "100億円→130億円" in slope["panel"]["judgment"]
        assert slope["title"].endswith("（億円）")

    def test_ids_are_stable_and_come_from_the_data(self):
        a, _s, _c = enumerate_()
        # the same data in another order (the catalog keys change)
        b, _s2, _c2 = enumerate_(pts=list(reversed(points())))
        assert {c["id"] for c in a} == {c["id"] for c in b}
        by_id = {c["id"]: c for c in b}
        for c in a:
            assert by_id[c["id"]]["form"] == c["form"]
            assert sorted(by_id[c["id"]]["series_identity"]) == sorted(c["series_identity"])
        # another chapter: other ids
        other = C.enumerate_candidates(catalog(pts=[p for p in points()], sid="1"), "enhanced", True)
        assert [c["id"] for c in other] == [c["id"] for c in a]
        assert C.candidate_id("1", "bar", ["x"]) != C.candidate_id("2", "bar", ["x"])
        assert C.candidate_id("1", "bar", ["x", "y"]) == C.candidate_id("1", "bar", ["y", "x"])
        assert C.candidate_id("1", "scatter", ["x", "y"], ordered=True) != \
            C.candidate_id("1", "scatter", ["y", "x"], ordered=True)


class TestScore:

    def test_weights(self):
        assert set(C.SCORE_WEIGHTS) == {"source", "completeness", "change", "topic"}
        assert abs(sum(C.SCORE_WEIGHTS.values()) - 1.0) < 1e-9

    def test_range_order_and_sum(self):
        cands, _s, _c = enumerate_(profile={"売上高": 3.0})
        scores = [c["score"] for c in cands]
        assert scores == sorted(scores, reverse=True)
        for c in cands:
            assert 0.0 <= c["score"] <= 1.0
            assert all(0.0 <= v <= 1.0 for v in c["score_parts"].values())
            assert c["score"] == pytest.approx(
                sum(C.SCORE_WEIGHTS[k] * c["score_parts"][k] for k in C.SCORE_WEIGHTS), abs=1e-3)
        assert cands == sorted(cands, key=C.sort_key)

    @staticmethod
    def _panel(values, basis="公表", url=GOV, form="bar", labels=None):
        labels = labels or [f"{c}社" for c in "ABCDEFG"[:len(values)]]
        return {"form": form, "title": "売上高の比較", "labels": labels, "unit": "億円",
                "series": [{"name": "売上高 2024", "unit": "億円", "values": list(values),
                            "basis": [basis if v is not None else None for v in values],
                            "sources": [{"url": url, "title": "t"} if v is not None else None for v in values]}]}

    def test_primary_sources_score_higher(self):
        a = C.score_panel(self._panel([1, 2, 3]))[1]["source"]
        b = C.score_panel(self._panel([1, 2, 3], basis="二次"))[1]["source"]
        assert a > b

    def test_more_distinct_sources_score_higher(self):
        one = self._panel([1, 2, 3])
        three = self._panel([1, 2, 3])
        for i, src in enumerate(three["series"][0]["sources"]):
            src["url"] = f"https://s{i}.example.com/"
        assert C.score_panel(three)[1]["source"] > C.score_panel(one)[1]["source"]

    def test_missing_and_estimated_points_lower_completeness(self):
        full = C.score_panel(self._panel([1, 2, 3, 4]))[1]["completeness"]
        gap = C.score_panel(self._panel([1, None, 3, 4]))[1]["completeness"]
        est = self._panel([1, 2, 3, 4])
        est["series"][0]["basis"][1] = "推定"
        assert full == 1.0 and gap == 0.75 and C.score_panel(est)[1]["completeness"] == 0.75

    def test_a_larger_difference_scores_higher(self):
        flat = C.score_panel(self._panel([100, 101, 102]))[1]["change"]
        wide = C.score_panel(self._panel([100, 150, 300]))[1]["change"]
        assert wide > flat
        years = ["2020", "2021", "2022"]
        up = C.score_panel(self._panel([100, 150, 300], form="line_period", labels=years))[1]["change"]
        back = C.score_panel(self._panel([100, 300, 101], form="line_period", labels=years))[1]["change"]
        assert up > back                     # a time series: first to last

    def test_topic_follows_the_chapter_profile(self):
        panel = self._panel([1, 2, 3])
        profiles = web_images.build_section_profiles({"1": [("売上高の比較と競合", 3.0)],
                                                      "2": [("全固体電池の製造工程", 3.0)]})
        on = C.score_panel(panel, profiles["1"])
        off = C.score_panel(panel, profiles["2"])
        assert on[1]["topic"] > off[1]["topic"] == 0.0
        assert on[0] > off[0]
        assert C.score_panel(panel, None)[1]["topic"] == 0.0

    def test_scores_are_deterministic(self):
        a, _s, _c = enumerate_(profile={"売上高": 3.0})
        b, _s2, _c2 = enumerate_(profile={"売上高": 3.0})
        assert [(c["id"], c["score"], c["score_parts"]) for c in a] == \
            [(c["id"], c["score"], c["score_parts"]) for c in b]


class TestDuplicatesAndCaps:

    def test_two_forms_of_one_series_set(self):
        cands, _s, _c = enumerate_()
        order = {c["id"]: i for i, c in enumerate(cands)}
        dups = [c for c in cands if c["duplicate_of"]]
        assert dups
        for c in dups:
            first = next(x for x in cands if x["id"] == c["duplicate_of"])
            assert sorted(first["series_identity"]) == sorted(c["series_identity"])
            assert first["duplicate_of"] is None and order[first["id"]] < order[c["id"]]
            assert first["score"] >= c["score"]
        firsts = [tuple(sorted(c["series_identity"])) for c in cands if not c["duplicate_of"]]
        assert len(firsts) == len(set(firsts))

    def test_the_form_made_for_the_shape_keeps_its_title(self):
        cands, stats, _c = enumerate_()
        donut = next(c for c in cands if c["form"] == "donut")
        assert "構成" in donut["title"] and donut["form_requested"] == "donut"
        # the old form over the same series became the same candidate: recorded
        assert any(r["reason"].startswith("same as " + donut["id"]) for r in stats["rejected"])

    def test_candidate_cap_is_recorded(self):
        full, _s, _c = enumerate_()
        cands, stats, _c2 = enumerate_(max_candidates=5)
        assert len(cands) == stats["kept"] == 5
        dropped = stats["dropped"]["over_candidates"]
        assert len(dropped) == len(full) - 5
        assert {c["id"] for c in cands} | set(dropped) == {c["id"] for c in full}
        assert not any(c["duplicate_of"] for c in cands)      # first forms before alternatives
        assert "over" in C.dropped_summary(stats)

    def test_per_form_cap_is_recorded(self, monkeypatch):
        monkeypatch.setattr(C, "MAX_SPECS_PER_FORM", 2)
        cands, stats, _c = enumerate_()
        assert stats["dropped"]["per_form"]
        assert stats["tried"] + sum(stats["dropped"]["per_form"].values()) == stats["requested"]
        assert "per-form cap" in C.dropped_summary(stats)

    def test_chapter_cap_is_recorded(self, monkeypatch):
        monkeypatch.setattr(C, "MAX_SPECS", 4)
        _cands, stats, _c = enumerate_()
        assert stats["tried"] == 4 and stats["dropped"]["over_specs"] == stats["requested"] - 4

    def test_nothing_dropped_means_no_summary(self):
        _cands, stats, _c = enumerate_()
        assert C.dropped_summary(stats) == ""
