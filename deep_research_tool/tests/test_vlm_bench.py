"""VLM benchmark (stage C, WP7): synthetic sets, parsers, metrics, grades,
the profile store, usable(), the CLI-only folder inputs and the Web
handlers.

Fakes only: FakeVisionClient answers per image (identified by the bytes
it receives) from a scripted behaviour; no model, no network.
"""

import hashlib
import json
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

pytest.importorskip("PIL")

from deep_research_tool.vision import bench, cli as vcli, profile, prompts, synth, web
from deep_research_tool.vision.client import VisionReply

SEED = 20261217
DIR_WORD = {"up": "増加", "down": "減少", "flat": "横ばい"}


# --------------------------------------------------------------------------
# fakes
# --------------------------------------------------------------------------

def perfect_reply(item, prompt):
    t = item.truth
    if prompt == prompts.CANARY:
        return json.dumps({"number": t["number"]})
    if prompt == prompts.CLASSIFY:
        return json.dumps({"class": t["class"], "confidence": 0.95, "what": "試験"}, ensure_ascii=False)
    if t.get("class") == "blank":
        return json.dumps({"is_chart": False, "series": []})
    trend = t.get("trend")
    desc = f"{t['max_label']}が最大" + (f"で、全体に{DIR_WORD[trend]}" if trend else "")
    return json.dumps({"is_chart": True, "chart_type": t.get("chart_type"), "unit": t.get("unit"),
                       "series": t["series"], "max_label": t["max_label"], "min_label": t.get("min_label"),
                       "trend": trend, "description": desc}, ensure_ascii=False)


class FakeVisionClient:
    """Scripted per image: ``behaviour(item, prompt) -> reply text``
    (or a VisionReply)."""

    def __init__(self, items, behaviour=perfect_reply, seconds=1.0, model="fake-vl:7b",
                 base_url="http://127.0.0.1:11434"):
        self.by_hash = {hashlib.sha1(it.path.read_bytes()).hexdigest(): it for it in items}
        self.behaviour, self.seconds = behaviour, seconds
        self.model, self.base_url, self.warnings = model, base_url, []
        self.llm = type("L", (), {"backend": "ollama", "model": model, "base_url": base_url})()
        self.calls = []

    def ask(self, prompt, image, system=None, max_tokens=600):
        item = self.by_hash[hashlib.sha1(image).hexdigest()]
        self.calls.append((item.id, prompt))
        out = self.behaviour(item, prompt)
        if isinstance(out, VisionReply):
            return out
        return VisionReply(out, self.seconds)


@pytest.fixture(scope="module")
def full_set(tmp_path_factory):
    d = tmp_path_factory.mktemp("full")
    return synth.make_set("full", SEED, d)


@pytest.fixture(scope="module")
def quick_set(tmp_path_factory):
    d = tmp_path_factory.mktemp("quick")
    return synth.make_set("quick", SEED, d)


def _grade(items, behaviour=perfect_reply, **kw):
    run = bench.run_bench(FakeVisionClient(items, behaviour, **kw), items)
    return run, bench.grade(run["metrics"])


# --------------------------------------------------------------------------
# synthetic sets
# --------------------------------------------------------------------------

def _digest(items):
    h = hashlib.sha1()
    for it in items:
        h.update(it.id.encode())
        h.update(json.dumps(it.truth, sort_keys=True, ensure_ascii=False).encode())
        h.update(it.path.read_bytes())
    return h.hexdigest()


class TestSyntheticSets:
    def test_counts(self, full_set, quick_set):
        assert len(quick_set) == 14 and len(full_set) == 25
        kinds = {}
        for it in full_set:
            kinds[it.kind] = kinds.get(it.kind, 0) + 1
        assert kinds == synth.SET_COUNTS["full"] | {}  # same numbers, diagram included
        assert all(it.path.suffix == ".png" for it in full_set)

    def test_deterministic_per_seed(self, tmp_path, quick_set):
        again = synth.make_set("quick", SEED, tmp_path / "again")
        assert [i.id for i in again] == [i.id for i in quick_set]
        assert _digest(again) == _digest(quick_set)
        other = synth.make_set("quick", SEED + 1, tmp_path / "other")
        assert _digest(other) != _digest(quick_set)

    def test_truth_comes_from_the_data(self, full_set):
        from PIL import Image
        by_id = {i.id: i for i in full_set}
        c1, c2 = by_id["canary_01"].truth["number"], by_id["canary_02"].truth["number"]
        assert c1 != c2 and len(c1) == 4 and c1.isdigit()
        hard = [i for i in full_set if i.kind == "chart_hard"]
        assert sum(1 for i in hard if "千億円" in i.truth["axis_title"]) == 1
        for it in hard:
            vals = [p["value"] for p in it.truth["series"][0]["points"]]
            assert 4 <= len(vals) <= 8
            assert all(round(v, 1) == v for v in vals)
            assert it.truth["value_labels"] is False
            assert it.truth["max_label"] == it.truth["labels"][vals.index(max(vals))]
        easy = [i for i in full_set if i.kind == "chart_easy"]
        assert {i.truth["chart_type"] for i in easy} == {"bar", "hbar", "line", "stacked_bar"}
        assert all(i.truth["renderer"] == "chartkit" for i in easy)
        for it in full_set:
            with Image.open(it.path) as im:
                assert im.size == ((800, 200) if it.kind == "banner" else (800, 500))

    def test_unknown_set(self, tmp_path):
        with pytest.raises(ValueError):
            synth.make_set("huge", 1, tmp_path)

    def test_without_matplotlib_the_chart_sets_are_skipped(self, tmp_path, monkeypatch):
        monkeypatch.setattr(synth, "matplotlib_available", lambda: False)
        notes = []
        items = synth.make_set("quick", 3, tmp_path, notes)
        assert notes == [synth.NO_MATPLOTLIB_NOTE]
        assert not any(i.kind in ("chart_easy", "chart_hard", "table") for i in items)
        run = bench.run_bench(FakeVisionClient(items), items)
        assert bench.grade(run["metrics"])["chart_read"] == "C"


# --------------------------------------------------------------------------
# parsers
# --------------------------------------------------------------------------

class TestParsers:
    def test_classify_shapes(self):
        assert prompts.parse_classify('```json\n{"class":"logo","confidence":0.9,"what":"社名"}\n```') == \
            {"class": "logo", "confidence": 0.9, "what": "社名"}
        assert prompts.parse_classify('答え: {"class": "Bar Chart", "confidence": "85"}')["class"] == "chart"
        assert prompts.parse_classify('{"class": "chart", "confidence": "85"}')["confidence"] == 0.85
        assert prompts.parse_classify('{"class":"chart"}')["confidence"] == 0.0
        assert prompts.parse_classify('{"class":"spaceship","confidence":1}') is None
        assert prompts.parse_classify("I think it is a logo") is None
        assert prompts.parse_classify(None) is None

    def test_read_chart_shapes(self):
        r = prompts.parse_read_chart(
            '{"is_chart":"true","chart_type":"棒グラフ","unit":"億円","series":[{"name":"売上",'
            '"points":[{"label":"2020年","value":"1,234.5"},{"label":"2021","value":null},'
            '{"label":"2022","value":"n/a"}]}],"max_label":"2020年","trend":"increasing","description":"増加"}')
        assert r["is_chart"] is True and r["chart_type"] == "bar" and r["trend"] == "up"
        assert [p["value"] for p in r["series"][0]["points"]] == [1234.5, None, None]
        assert prompts.parse_read_chart('{"is_chart": false}')["series"] == []
        assert prompts.parse_read_chart('{"series": "none"}') is None
        assert prompts.parse_read_chart("no json") is None
        inf = prompts.parse_read_chart('{"series":[{"name":"a","points":[{"label":"x","value":1e999}]}]}')
        assert inf["series"][0]["points"][0]["value"] is None

    def test_canary(self):
        assert prompts.parse_canary('{"number": "4821"}') == "4821"
        assert prompts.parse_canary('{"number": 4821}') == "4821"
        assert prompts.parse_canary("４８２１") == "4821"
        assert prompts.parse_canary("1234 or 5678") is None
        assert prompts.parse_canary('{"number": null}') is None


# --------------------------------------------------------------------------
# grading with FakeVisionClient
# --------------------------------------------------------------------------

def text_only_hallucinating(item, prompt):
    """A text-only model behind an OpenAI-compatible server: never sees the
    image, answers confidently anyway."""
    if prompt == prompts.CANARY:
        return '{"number": "1234"}'
    if prompt == prompts.CLASSIFY:
        return '{"class": "chart", "confidence": 0.9, "what": "棒グラフ"}'
    return json.dumps({"is_chart": True, "chart_type": "bar", "unit": "億円",
                       "series": [{"name": "売上", "points": [{"label": "2020", "value": 10},
                                                             {"label": "2021", "value": 12}]}],
                       "max_label": "2021", "trend": "up", "description": "2021が最大で増加"})


def times_ten_on_hard(item, prompt):
    if prompt == prompts.READ_CHART and item.kind == "chart_hard":
        t = json.loads(perfect_reply(item, prompt))
        for s in t["series"]:
            for p in s["points"]:
                p["value"] = round(p["value"] * 10, 1)
        return json.dumps(t, ensure_ascii=False)
    return perfect_reply(item, prompt)


def logo_happy(item, prompt):
    if prompt == prompts.CLASSIFY:
        return '{"class": "logo", "confidence": 0.9, "what": "ロゴ"}'
    return perfect_reply(item, prompt)


def blank_hallucinating(item, prompt):
    if prompt == prompts.READ_CHART and item.kind == "blank":
        return json.dumps({"is_chart": True, "chart_type": "bar", "unit": None,
                           "series": [{"name": "", "points": [{"label": "A", "value": 3}]}],
                           "max_label": "A", "trend": "flat", "description": ""})
    return perfect_reply(item, prompt)


class TestGrading:
    def test_perfect_model_is_ok_and_A(self, full_set):
        run, g = _grade(full_set)
        m = run["metrics"]
        assert g == {"image_check": "ok", "chart_read": "A", "veto_classes": ["logo", "banner"]}
        assert m["canary_ok"] is True and m["json_valid_rate"] == 1.0
        assert m["veto_recall"] == 1.0 and m["false_veto_rate"] == 0.0
        hard = m["charts"]["chart_hard"]
        assert hard["label_recall"] == 1.0 and hard["within10"] == 1.0 and hard["invented_rate"] == 0.0
        assert m["blank_hallucination"] is False and m["full_set"] is True
        assert m["n_calls"] == 2 + 23 + 15

    def test_text_only_hallucinating_model_fails_the_canary(self, full_set):
        run, g = _grade(full_set, text_only_hallucinating)
        assert run["metrics"]["canary_ok"] is False
        assert g["image_check"] == "ng" and g["chart_read"] == "C"

    def test_scale_errors_are_not_A(self, full_set):
        run, g = _grade(full_set, times_ten_on_hard)
        assert run["metrics"]["charts"]["chart_hard"]["scale_error_rate"] == 1.0
        assert g["chart_read"] == "B"
        assert any("桁の読み違い" in r for r in bench.grade_reasons(run["metrics"])["chart_a"])

    def test_logo_happy_model_vetoes_real_figures(self, full_set):
        run, g = _grade(full_set, logo_happy)
        assert run["metrics"]["false_veto_rate"] > 0.10
        assert g["image_check"] == "ng"

    def test_blank_hallucination_blocks_A(self, full_set):
        run, g = _grade(full_set, blank_hallucinating)
        assert run["metrics"]["blank_hallucination"] is True
        assert g["chart_read"] == "B"

    def test_quick_set_never_reaches_A(self, quick_set):
        run, g = _grade(quick_set)
        assert run["metrics"]["full_set"] is False
        assert g == {"image_check": "ok", "chart_read": "B", "veto_classes": ["logo", "banner"]}

    def test_slow_model(self, full_set):
        _run, g = _grade(full_set, seconds=25.0)
        assert g["image_check"] == "ng" and g["chart_read"] == "A"
        _run, g = _grade(full_set, seconds=61.0)
        assert g["chart_read"] == "B"

    def test_a_failed_blank_request_is_not_measured(self, full_set):
        def blank_timeout(item, prompt):
            if item.kind == "blank" and prompt == prompts.READ_CHART:
                return VisionReply("", 180.0, error="Local LLM read inactivity exceeded 180s")
            return perfect_reply(item, prompt)
        run, g = _grade(full_set, blank_timeout)
        assert run["metrics"]["blank_hallucination"] is None
        assert g["chart_read"] == "B"
        assert "空白画像で値を作らない（未測定）" in bench.grade_reasons(run["metrics"])["chart_a"]

    def test_a_veto_class_the_run_does_not_use_is_no_removal(self, full_set):
        def photo_person(item, prompt):
            if prompt == prompts.CLASSIFY and item.truth.get("class") in ("logo", "banner"):
                return '{"class": "photo_person", "confidence": 0.9, "what": "人物"}'
            return perfect_reply(item, prompt)
        run, g = _grade(full_set, photo_person)
        m = run["metrics"]
        assert m["veto_recall"] == 0.0 and m["veto_count"] == 0
        assert all(v["vetoed"] == 0 for v in m["veto_by_class"].values())
        assert g["image_check"] == "ng" and g["veto_classes"] == ["logo", "banner"]

    def test_a_slow_model_still_tells_logos_apart(self, full_set):
        result = _result(full_set, seconds=25.0)
        assert result["grade"]["image_check"] == "ng"
        rows = {q: (a, why) for q, a, why in bench._answers(result)}
        answer, basis = rows["ロゴ・バナーと本物の図を見分けられるか"]
        assert answer.startswith("見分けられる（ただし次の条件を満たさないため選別には使いません: 応答時間の中央値 25.0秒")
        assert "100%" in basis
        assert "見分けられる（ただし" in bench.summary_text(result)
        assert "十分には見分けられない" not in bench.render_report(result)
        logo = _result(full_set, logo_happy)
        assert dict((q, a) for q, a, _w in bench._answers(logo))["ロゴ・バナーと本物の図を見分けられるか"] \
            == "十分には見分けられない"

    def test_transport_errors_count_as_invalid(self, quick_set):
        def errors(item, prompt):
            if item.kind == "logo":
                return VisionReply("", 0.5, error="Local LLM read inactivity exceeded 180s")
            return perfect_reply(item, prompt)
        run, g = _grade(quick_set, errors)
        assert run["metrics"]["timeouts"] == 2 and run["metrics"]["veto_recall"] == 0.5
        assert run["metrics"]["json_valid_rate"] < 1.0

    def test_unit_aware_value_comparison(self, full_set):
        """億円 digits with the unit 億円 for a 千億円 chart are right; the
        same digits with the unit kept 千億円 are a scale error."""
        hard1 = next(i for i in full_set if i.id == "chart_hard_01")
        assert hard1.truth["unit"] == "千億円"
        pred = json.loads(perfect_reply(hard1, prompts.READ_CHART))
        for p in pred["series"][0]["points"]:
            p["value"] = round(p["value"] * 1000, 1)
        good = bench.score_chart(hard1.truth, prompts.parse_read_chart(json.dumps(
            dict(pred, unit="億円"), ensure_ascii=False)))
        bad = bench.score_chart(hard1.truth, prompts.parse_read_chart(json.dumps(pred, ensure_ascii=False)))
        assert good["n_within5"] == good["n_cells"] and good["n_scale_errors"] == 0
        assert good["unit_ok"] is False
        assert bad["n_scale_errors"] == bad["n_cells"] and bad["unit_ok"] is True

    def test_label_normalisation_and_invented_labels(self):
        truth = {"chart_type": "bar", "unit": "%", "labels": ["2019", "2020"], "max_label": "2020",
                 "trend": "up", "trend_ok": ["up"],
                 "series": [{"name": "x", "points": [{"label": "2019", "value": 10.0},
                                                     {"label": "2020", "value": 20.0}]}]}
        pred = prompts.parse_read_chart(json.dumps({
            "is_chart": True, "chart_type": "bar", "unit": "%", "series": [{"name": "x", "points": [
                {"label": "2019年", "value": 10.4}, {"label": "２０２０年", "value": 21.5},
                {"label": "2021", "value": 30}]}], "max_label": "2020年", "trend": "up",
            "description": "2020年が最大で増加した"}, ensure_ascii=False))
        s = bench.score_chart(truth, pred)
        assert s["n_label_hits"] == 2 and s["n_invented"] == 1 and s["n_pred_labels"] == 3
        assert s["n_within5"] == 1 and s["n_within10"] == 2
        assert s["max_label_ok"] and s["trend_ok"] and s["description_consistent"] and s["unit_ok"]

    def test_transposed_stacked_table_is_matched(self, full_set):
        st = next(i for i in full_set if i.truth.get("chart_type") == "stacked_bar")
        series = st.truth["series"]
        transposed = [{"name": lab, "points": [{"label": s["name"], "value": s["points"][j]["value"]}
                                              for s in series]}
                      for j, lab in enumerate(st.truth["labels"])]
        pred = prompts.parse_read_chart(json.dumps({"is_chart": True, "series": transposed},
                                                   ensure_ascii=False))
        s = bench.score_chart(st.truth, pred)
        assert s["n_matched_cells"] == s["n_cells"] and s["n_within5"] == s["n_cells"]


def _metrics(**over):
    """Metrics exactly at every threshold (all conditions hold)."""
    m = {
        "canary_ok": True, "canary": {"n": 2, "ok": 2},
        "json_valid_rate": 0.9, "veto_recall": 0.7, "false_veto_rate": 0.10, "latency_median": 20.0,
        "charts": {"chart_hard": {"label_recall": 0.9, "invented_rate": 0.05, "within10": 0.8,
                                  "scale_error_rate": 0.05, "max_label_ok": 0.9, "trend_ok": 0.9},
                   "chart_easy": {"within5": 0.9}},
        "chart_easy_hard": {"max_label_ok": 0.8, "trend_ok": 0.8},
        "blank_hallucination": False, "full_set": True, "measured_veto_classes": ["logo", "banner"],
    }
    for k, v in over.items():
        if "." in k:
            a, b, c = k.split(".")
            m[a][b][c] = v
        else:
            m[k] = v
    return m


class TestThresholdBoundaries:
    def test_exact_thresholds_pass(self):
        assert bench.grade(_metrics()) == {"image_check": "ok", "chart_read": "A",
                                           "veto_classes": ["logo", "banner"]}

    @pytest.mark.parametrize("key,value", [("json_valid_rate", 0.89), ("veto_recall", 0.69),
                                           ("false_veto_rate", 0.11), ("latency_median", 20.01),
                                           ("canary_ok", False), ("veto_recall", None)])
    def test_image_check_just_beyond(self, key, value):
        assert bench.grade(_metrics(**{key: value}))["image_check"] == "ng"

    @pytest.mark.parametrize("key,value", [
        ("charts.chart_hard.label_recall", 0.89), ("charts.chart_hard.invented_rate", 0.051),
        ("charts.chart_hard.within10", 0.79), ("charts.chart_hard.scale_error_rate", 0.06),
        ("charts.chart_hard.max_label_ok", 0.89), ("charts.chart_hard.trend_ok", 0.89),
        ("charts.chart_easy.within5", 0.89), ("blank_hallucination", True),
        ("blank_hallucination", None), ("full_set", False)])
    def test_A_just_beyond_is_B(self, key, value):
        m = _metrics(**{key: value})
        m["latency_median"] = 30.0          # image check fails; chart A allows 60 s
        assert bench.grade(m)["chart_read"] == "B"

    def test_A_latency(self):
        assert bench.grade(_metrics(latency_median=60.0))["chart_read"] == "A"
        assert bench.grade(_metrics(latency_median=60.5))["chart_read"] == "B"

    @pytest.mark.parametrize("key,value", [("chart_easy_hard.max_label_ok.x", None)])
    def test_B_boundaries(self, key, value):
        m = _metrics()
        m["chart_easy_hard"] = {"max_label_ok": 0.8, "trend_ok": 0.79}
        assert bench.grade(m)["chart_read"] == "C"
        m["chart_easy_hard"] = {"max_label_ok": 0.79, "trend_ok": 0.8}
        assert bench.grade(m)["chart_read"] == "C"
        m = _metrics(canary_ok=False)
        assert bench.grade(m)["chart_read"] == "C"

    def test_photo_person_only_when_measured(self):
        m = _metrics(measured_veto_classes=["photo_person", "logo", "banner"])
        assert bench.grade(m)["veto_classes"] == ["logo", "banner", "photo_person"]


# --------------------------------------------------------------------------
# profile store and usable()
# --------------------------------------------------------------------------

@pytest.fixture
def profile_dir(tmp_path, monkeypatch):
    d = tmp_path / "profiles"
    monkeypatch.setenv("DRT_VLM_PROFILE_DIR", str(d))
    return d


def _result(items, behaviour=perfect_reply, model="qwen2.5vl:7b", base_url="http://127.0.0.1:11434",
            created=None, set_name="full", seconds=1.0):
    run = bench.run_bench(FakeVisionClient(items, behaviour, seconds=seconds), items)
    return bench.make_result(run, model=model, base_url=base_url, backend="ollama", set_name=set_name,
                             seed=SEED, created=created or datetime(2026, 12, 17, 10, 0, 0))


class TestProfileStore:
    def test_profiles_dir(self, monkeypatch, tmp_path):
        monkeypatch.delenv("DRT_VLM_PROFILE_DIR", raising=False)
        repo = Path(profile.__file__).resolve().parents[2]
        assert profile.profiles_dir() == repo / "vlm_profiles"
        monkeypatch.setenv("DRT_VLM_PROFILE_DIR", str(tmp_path / "x"))
        assert profile.profiles_dir() == tmp_path / "x"

    def test_slug(self):
        s = profile.profile_slug("qwen2.5vl:7b", "http://127.0.0.1:11434/")
        assert s == "qwen2.5vl_7b_" + profile.base_url_hash("http://127.0.0.1:11434")
        assert profile.profile_slug("../../etc/passwd", "x").startswith("etc_passwd_")

    def test_save_and_load(self, profile_dir, full_set):
        res = _result(full_set)
        assert set(res) >= {"version", "prompt_version", "model", "base_url_hash", "backend", "created",
                            "set", "seed", "n_images", "metrics", "grade", "per_image", "labelled",
                            "weak_labels"}
        assert res["version"] == 1 and res["prompt_version"] == prompts.PROMPT_VERSION
        jp, mp = profile.save_profile(res)
        slug = profile.profile_slug("qwen2.5vl:7b", "http://127.0.0.1:11434")
        assert jp == profile_dir / f"vlm_profile_{slug}.json"
        assert mp == profile_dir / f"vlm_bench_{slug}_20261217-100000.md"
        loaded = profile.load_profile("qwen2.5vl:7b", "http://127.0.0.1:11434/")
        assert loaded["grade"] == res["grade"]
        assert "127.0.0.1" not in jp.read_text(encoding="utf-8")     # the URL itself is not stored
        assert profile.load_profile("qwen2.5vl:7b", "http://other:11434") is None
        assert profile.load_profile("llava:7b", "http://127.0.0.1:11434") is None
        md = mp.read_text(encoding="utf-8")
        for heading in ("## 結論", "## 判定", "## 内訳", "## 基準", "## 測っていないこと"):
            assert heading in md
        assert "人物写真は合成できないため測っていません（ラベル付きフォルダで測れます" in md

    def test_latest_profile_is_overwritten(self, profile_dir, quick_set):
        profile.save_profile(_result(quick_set, set_name="quick"))
        profile.save_profile(_result(quick_set, logo_happy, set_name="quick",
                                     created=datetime(2026, 12, 18, 9, 0, 0)))
        assert len(list(profile_dir.glob("vlm_profile_*.json"))) == 1
        assert len(list(profile_dir.glob("vlm_bench_*.md"))) == 2
        assert profile.load_profile("qwen2.5vl:7b", "http://127.0.0.1:11434")["grade"]["image_check"] == "ng"


class TestUsable:
    NOW = datetime(2026, 12, 20)

    def _p(self, image_check="ok", chart_read="A", **over):
        p = {"model": "m", "base_url_hash": profile.base_url_hash("http://h:1"),
             "prompt_version": prompts.PROMPT_VERSION, "created": "2026-12-17T10:00:00",
             "grade": {"image_check": image_check, "chart_read": chart_read, "veto_classes": ["logo"]}}
        p.update(over)
        return p

    @pytest.mark.parametrize("feature", ["image_check", "chart_values", "chart_features"])
    def test_off_never(self, feature):
        assert profile.usable(self._p(), feature, "off", now=self.NOW)[0] is False

    def test_auto(self):
        u = lambda p, f: profile.usable(p, f, "auto", now=self.NOW)[0]  # noqa: E731
        assert u(self._p(), "image_check") and u(self._p(), "chart_values") and u(self._p(), "chart_features")
        assert not u(self._p(image_check="ng"), "image_check")
        assert not u(self._p(chart_read="B"), "chart_values") and u(self._p(chart_read="B"), "chart_features")
        assert not u(self._p(chart_read="C"), "chart_features")
        assert not u(None, "image_check")

    def test_on(self):
        ok, why = profile.usable(None, "image_check", "on", now=self.NOW)
        assert ok and why == profile.WARN_IMAGE_CHECK_ON
        assert profile.usable(self._p(chart_read="B"), "chart_values", "on", now=self.NOW)[0] is False
        assert profile.usable(None, "chart_values", "on", now=self.NOW)[0] is False
        ok, why = profile.usable(None, "chart_features", "on", now=self.NOW)
        assert ok and why == profile.WARN_CHART_FEATURES_ON
        ok, why = profile.usable(self._p(), "image_check", "on", now=self.NOW)
        assert ok and why != profile.WARN_IMAGE_CHECK_ON

    def test_prompt_version_mismatch(self):
        p = self._p(prompt_version=prompts.PROMPT_VERSION + 1)
        ok, why = profile.usable(p, "chart_values", "auto", now=self.NOW)
        assert not ok and "版" in why
        assert profile.usable(p, "image_check", "on", now=self.NOW) == (True, profile.WARN_IMAGE_CHECK_ON)

    def test_age(self):
        p = self._p()
        assert profile.usable(p, "image_check", "auto",
                              now=datetime(2026, 12, 17, 10) + timedelta(days=180))[0] is True
        ok, why = profile.usable(p, "image_check", "auto",
                                 now=datetime(2026, 12, 17, 10) + timedelta(days=181))
        assert not ok and "180" in why

    def test_model_and_server_checks(self):
        p = self._p()
        assert profile.usable(p, "image_check", "auto", model="m", base_url="http://h:1", now=self.NOW)[0]
        assert not profile.usable(p, "image_check", "auto", model="other", now=self.NOW)[0]
        assert not profile.usable(p, "image_check", "auto", base_url="http://x:1", now=self.NOW)[0]

    def test_bad_arguments(self):
        with pytest.raises(ValueError):
            profile.usable(self._p(), "values", "auto")
        with pytest.raises(ValueError):
            profile.usable(self._p(), "image_check", "maybe")


# --------------------------------------------------------------------------
# labelled folder and past runs (CLI only)
# --------------------------------------------------------------------------

def _img(path, size=(60, 40)):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (10, 120, 200)).save(path)
    return path


class TestFolderGuard:
    def test_guard(self, tmp_path):
        root = tmp_path / "labelled"
        _img(root / "ok.png")
        _img(root / "sub" / "chart.jpg")
        _img(tmp_path / "outside.png")
        (root / "anim.gif").write_bytes(b"GIF89a....")
        big = root / "big.png"
        with open(big, "wb") as f:
            f.truncate(synth.MAX_FILE_BYTES + 1)
        link = root / "link.png"
        try:
            link.symlink_to(tmp_path / "outside.png")
        except OSError:
            link = None
        entries = [
            {"file": "ok.png", "class": "photo_person"},
            {"file": "sub/chart.jpg", "class": "chart", "chart": {"labels": ["2020", "2021"],
                                                                 "values": [1, 2], "unit": "億円"}},
            {"file": "../outside.png", "class": "logo"},
            {"file": str(tmp_path / "outside.png"), "class": "logo"},
            {"file": "C:\\Windows\\x.png", "class": "logo"},
            {"file": "anim.gif", "class": "logo"},
            {"file": "big.png", "class": "logo"},
            {"file": "missing.png", "class": "logo"},
            {"file": "ok.png", "class": "dragon"},
            {"file": "link.png", "class": "logo"},
        ]
        (root / "labels.json").write_text(json.dumps(entries), encoding="utf-8")
        skipped = []
        items = synth.folder_items(root, skipped)
        assert [i.truth["file"] for i in items] == ["ok.png", "sub/chart.jpg"]
        assert items[0].kind == "labelled" and items[0].truth["class"] == "photo_person"
        assert items[1].truth["series"][0]["points"][1] == {"label": "2021", "value": 2.0}
        assert len(skipped) == len(entries) - 2

    def test_cap_and_bad_labels(self, tmp_path):
        root = tmp_path / "many"
        _img(root / "a.png")
        for i in range(3):
            _img(root / f"i{i}.png")
        entries = [{"file": f"i{i % 3}.png", "class": "logo"} for i in range(3)] + \
                  [{"file": "a.png", "class": "chart"}] * 2
        (root / "labels.json").write_text(json.dumps(entries), encoding="utf-8")
        skipped = []
        old = synth.MAX_FILES
        synth.MAX_FILES = 3
        try:
            items = synth.folder_items(root, skipped)
        finally:
            synth.MAX_FILES = old
        assert len(items) == 3 and any("上限" in s["reason"] for s in skipped)
        (root / "labels.json").write_text("{not json", encoding="utf-8")
        with pytest.raises(ValueError):
            synth.folder_items(root)
        with pytest.raises(ValueError):
            synth.folder_items(tmp_path / "nowhere")

    def test_photo_person_measured_only_from_a_labelled_folder(self, tmp_path, quick_set):
        root = tmp_path / "people"
        _img(root / "p1.png", (70, 70))
        (root / "labels.json").write_text(json.dumps([{"file": "p1.png", "class": "photo_person"}]),
                                          encoding="utf-8")
        items = quick_set + synth.folder_items(root)
        run, g = _grade(items)
        assert g["veto_classes"] == ["logo", "banner", "photo_person"]
        assert run["metrics"]["veto_by_class"]["photo_person"] == {"n": 1, "vetoed": 1}


def _past_run(tmp_path):
    root = tmp_path / "runs"
    fig = root / "job1" / "reports" / "figures"
    urls = {"chart": "https://example.org/fig1.png", "logo": "https://example.org/logo.png",
            "plain": "https://example.org/photo.jpg", "out": "https://example.org/out.png"}
    for name, url in urls.items():
        stem = "img_" + hashlib.md5(url.encode()).hexdigest()[:12]
        if name == "out":
            target = _img(tmp_path / "elsewhere.png")
            try:
                (fig / (stem + ".png")).symlink_to(target)
            except OSError:
                pass
        else:
            _img(fig / (stem + (".jpg" if name == "plain" else ".png")))
    record = {"accepted": [
        {"url": urls["chart"], "context": {"figcaption": "図1 市場規模の推移"}},
        {"url": urls["plain"], "context": {"figcaption": "社長の写真"}}],
        "rejected": [{"url": urls["logo"], "reason": "logo_like"},
                     {"url": urls["out"], "reason": "logo_like"}]}
    (fig / "web_images.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    deep = root / "a" / "b" / "c" / "d" / "e" / "reports" / "figures"
    _img(deep / ("img_" + hashlib.md5(b"https://deep.example/x.png").hexdigest()[:12] + ".png"))
    (deep / "web_images.json").write_text(json.dumps({"rejected": [
        {"url": "https://deep.example/x.png", "reason": "logo_like"}]}), encoding="utf-8")
    return root


class TestWeakLabels:
    def test_past_runs_give_weak_items(self, tmp_path):
        items = synth.past_run_items(_past_run(tmp_path))
        assert sorted(i.truth["class"] for i in items) == ["chart", "logo"]
        assert all(i.kind == "weak" and i.truth["weak"] for i in items)
        root = (tmp_path / "runs").resolve()
        assert all(i.path.resolve().is_relative_to(root) for i in items)

    def test_weak_labels_never_change_the_grade(self, tmp_path, quick_set):
        weak = synth.past_run_items(_past_run(tmp_path))

        def wrong_on_weak(item, prompt):
            if item.kind == "weak":
                return '{"class": "photo_other", "confidence": 0.9}'
            return perfect_reply(item, prompt)
        base_run, base_grade = _grade(quick_set, wrong_on_weak)
        run, g = _grade(quick_set + weak, wrong_on_weak)
        assert g == base_grade
        drop = ("latency_median", "latency_p90")
        assert {k: v for k, v in run["metrics"].items() if k not in drop} == \
            {k: v for k, v in base_run["metrics"].items() if k not in drop}
        res = bench.make_result(run, model="m", base_url="http://h", backend="ollama", set_name="quick",
                                seed=1)
        assert res["weak_labels"]["n"] == 2 and res["weak_labels"]["chart"]["same_class"] == 0
        assert "参考（弱いラベル）" in bench.render_report(res)
        # READ_CHART is never asked for weak images
        client = FakeVisionClient(weak, wrong_on_weak)
        bench.run_bench(client, weak)
        assert all(p == prompts.CLASSIFY for _id, p in client.calls)


# --------------------------------------------------------------------------
# run control
# --------------------------------------------------------------------------

class TestRunControl:
    def test_deadline_stops_and_blocks_A(self, full_set):
        client = FakeVisionClient(full_set)
        run = bench.run_bench(client, full_set, deadline=time.monotonic() - 1)
        assert run["stopped"] == "deadline" and run["n_images"] == 0
        assert run["skipped"] == [i.id for i in full_set]
        assert bench.grade(run["metrics"])["chart_read"] == "C"

    def test_unreachable_server_stops_after_the_first_image(self, quick_set):
        def down(item, prompt):
            return VisionReply("", 6.0, error="Ollama API error: local LLM request failed after 4 "
                                              "attempts: NewConnectionError Connection refused")
        client = FakeVisionClient(quick_set, down)
        run = bench.run_bench(client, quick_set)
        assert run["unreachable"] is True and run["n_images"] == 1 and len(client.calls) == 1

    def test_real_client_with_a_refused_connection_is_unreachable(self, quick_set, monkeypatch):
        """The local client's own error text (no socket is opened: the
        session's post raises what requests raises for a refused port)."""
        import requests
        import deep_research_tool.api.local_client as lc
        from deep_research_tool.vision.client import build_vision_client
        monkeypatch.setattr(lc.time, "sleep", lambda s: None)
        vc = build_vision_client("qwen2.5vl:7b", base_url="http://127.0.0.1:9", backend="ollama")

        class Refused:
            def post(self, *a, **k):
                raise requests.ConnectionError(
                    "HTTPConnectionPool(host='127.0.0.1', port=9): Max retries exceeded "
                    "(Caused by NewConnectionError('Failed to establish a new connection: "
                    "[Errno 111] Connection refused'))")
        vc.llm._thread_local.session = Refused()
        run = bench.run_bench(vc, quick_set)
        assert run["unreachable"] is True and run["n_images"] == 1

    def test_progress(self, quick_set):
        seen = []
        bench.run_bench(FakeVisionClient(quick_set), quick_set, progress=lambda d, t, i: seen.append((d, t)))
        assert seen[0] == (1, 14) and seen[-1] == (14, 14)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

class TestCli:
    @pytest.fixture
    def fake_build(self, monkeypatch):
        holder = {"behaviour": perfect_reply, "warnings": []}

        class Lazy:
            """Identifies images on first use (the set is drawn after the client)."""
            model, base_url = "qwen2.5vl:7b", "http://127.0.0.1:11434"
            llm = type("L", (), {"backend": "ollama"})()
            warnings = property(lambda self: holder["warnings"])

            def ask(self, prompt, image, system=None, max_tokens=600):
                return holder["client"].ask(prompt, image, system, max_tokens)

        def build(model, **kw):
            holder["kw"] = dict(kw, model=model)
            return Lazy()

        real_run = bench.run_bench

        def run(client, items, progress=None, deadline=None):
            holder["client"] = FakeVisionClient(items, holder["behaviour"])
            holder["items"] = items
            return real_run(client, items, progress=progress, deadline=deadline)

        import deep_research_tool.vision.client as vclient
        monkeypatch.setattr(vclient, "build_vision_client", build)
        monkeypatch.setattr(bench, "run_bench", run)
        return holder

    def _call(self, **kw):
        args = dict(vlm_model="qwen2.5vl:7b", vlm_base_url="http://127.0.0.1:11434", backend="ollama",
                    api_key=None, set_name="quick", images_dir=None, past_runs_dir=None, timeout=180,
                    seed=5, keep_images=False, as_json=False)
        args.update(kw)
        return vcli.bench_command(**args)

    def test_runs_and_saves(self, fake_build, profile_dir, capsys):
        assert self._call() == 0
        out = capsys.readouterr().out
        assert "Web 画像の選別: 使える" in out and "グラフの読み取り: B" in out
        assert len(list(profile_dir.glob("vlm_profile_*.json"))) == 1
        assert fake_build["kw"]["backend"] == "ollama" and fake_build["kw"]["timeout"] == 180.0
        assert not any(Path(i.path).exists() for i in fake_build["items"])   # temp images removed

    def test_json_and_keep_images(self, fake_build, profile_dir, capsys):
        assert self._call(as_json=True, keep_images=True, backend="openai") == 0
        data = json.loads(capsys.readouterr().out)
        assert data["grade"]["chart_read"] == "B" and Path(data["profile"]).is_file()
        assert Path(data["images"]).is_dir() and fake_build["kw"]["backend"] == "openai_compatible"
        assert Path(data["images"]).resolve().is_relative_to(profile_dir.resolve())

    def test_alias_warning_keeps_json_clean_and_reaches_the_report(self, fake_build, profile_dir, capsys):
        fake_build["warnings"] = ["画像モデル名「qwen」はクライアントで「qwen2:7b」に置き換えられました。"]
        assert self._call(as_json=True) == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert "qwen2:7b" in captured.err
        assert "**注意**: 画像モデル名「qwen」" in Path(data["report"]).read_text(encoding="utf-8")

    def test_unreachable_exits_2_without_a_profile(self, fake_build, profile_dir, capsys):
        fake_build["behaviour"] = lambda item, prompt: VisionReply(
            "", 1.0, error="local LLM request failed after 4 attempts: Connection refused")
        assert self._call() == 2
        assert "接続できません" in capsys.readouterr().err
        assert not profile_dir.exists() or not list(profile_dir.glob("*.json"))

    @pytest.mark.parametrize("kw", [{"vlm_model": ""}, {"set_name": "huge"}, {"backend": "grpc"},
                                    {"timeout": 5}, {"seed": "x"}])
    def test_bad_input_exits_1(self, fake_build, profile_dir, kw):
        assert self._call(**kw) == 1

    def test_base_url_default_from_env(self, fake_build, profile_dir, monkeypatch):
        monkeypatch.setenv("LOCAL_LLM_BASE_URL", "http://10.1.1.1:11434")
        assert self._call(vlm_base_url=None) == 0
        assert fake_build["kw"]["base_url"] == "http://10.1.1.1:11434"

    def test_labelled_folder(self, fake_build, profile_dir, tmp_path, capsys):
        root = tmp_path / "lab"
        _img(root / "p.png")
        (root / "labels.json").write_text(json.dumps([{"file": "p.png", "class": "photo_person"},
                                                      {"file": "../x.png", "class": "logo"}]),
                                          encoding="utf-8")
        assert self._call(images_dir=str(root)) == 0
        prof = json.loads(next(profile_dir.glob("vlm_profile_*.json")).read_text(encoding="utf-8"))
        assert prof["labelled"]["n"] == 1 and len(prof["labelled"]["skipped"]) == 1
        assert "photo_person" in prof["grade"]["veto_classes"]


# --------------------------------------------------------------------------
# Web handlers
# --------------------------------------------------------------------------

@pytest.fixture
def web_env(monkeypatch, profile_dir):
    web.wait_idle(10)
    with web._LOCK:
        web._JOB.update(state="idle", progress="", result=None, error=None, model=None,
                        base_url_hash=None, set=None, started=None, finished=None)
    holder = {"behaviour": perfect_reply, "gate": None, "made": []}

    class Lazy:
        model, base_url, warnings = "qwen2.5vl:7b", "http://127.0.0.1:11434", []
        llm = type("L", (), {"backend": "ollama"})()

        def ask(self, prompt, image, system=None, max_tokens=600):
            if holder["gate"] is not None:
                holder["gate"].wait(10)
            return holder["client"].ask(prompt, image, system, max_tokens)

    def build(model, base_url, backend, timeout, api_key):
        holder["build"] = dict(model=model, base_url=base_url, backend=backend, timeout=timeout,
                               api_key=api_key)
        return Lazy()

    real_make_set = synth.make_set

    def make_set(name, seed, out_dir, notes=None):
        holder["made"].append(Path(out_dir))
        items = real_make_set(name, seed, out_dir, notes)
        holder["client"] = FakeVisionClient(items, holder["behaviour"])
        return items

    def forbidden(*a, **k):
        raise AssertionError("the Web bench must never read a folder")

    monkeypatch.setattr(web, "_build_client", build)
    monkeypatch.setattr(synth, "make_set", make_set)
    monkeypatch.setattr(synth, "folder_items", forbidden)
    monkeypatch.setattr(synth, "past_run_items", forbidden)
    yield holder
    if holder["gate"] is not None:
        holder["gate"].set()
    web.wait_idle(30)


class TestWeb:
    BODY = {"vlm_model": "qwen2.5vl:7b", "vlm_base_url": "http://127.0.0.1:11434", "set": "quick"}

    def test_runs_and_reports(self, web_env, profile_dir):
        payload, status = web.start_bench(dict(self.BODY))
        assert status == 200 and payload["state"] == "running" and payload["progress"] == "0/14"
        assert web.wait_idle(60)
        st, code = web.bench_status("qwen2.5vl:7b", "http://127.0.0.1:11434")
        assert code == 200 and st["state"] == "done" and st["progress"] == "14/14"
        assert st["result"]["grade"]["image_check"] == "ok"
        assert "## 判定" in st["result"]["markdown"] and "グラフの読み取り" in st["result"]["summary"]
        assert st["profile"]["grade"]["chart_read"] == "B" and st["profile"]["created"]
        assert web.bench_status()[0]["profile"] is None
        assert list(profile_dir.glob("vlm_profile_*.json"))

    def test_409_when_busy(self, web_env):
        web_env["gate"] = threading.Event()
        assert web.start_bench(dict(self.BODY))[1] == 200
        payload, status = web.start_bench(dict(self.BODY))
        assert status == 409 and payload["state"] == "running"
        assert web.bench_status()[0]["state"] == "running"
        web_env["gate"].set()
        assert web.wait_idle(60)
        assert web.start_bench(dict(self.BODY))[1] == 200

    def test_path_like_and_unknown_keys_are_ignored(self, web_env, tmp_path):
        body = dict(self.BODY, images=str(tmp_path), past_runs=str(tmp_path), images_dir="/etc",
                    out_dir=str(tmp_path / "x"), keep_images=True, seed=1, profile_dir="/tmp",
                    executable="/bin/sh", local_api_key="k")
        payload, status = web.start_bench(body)
        assert status == 200
        assert web.wait_idle(60)
        made = web_env["made"][0]
        assert not made.exists()                       # a temporary folder, removed afterwards
        assert tmp_path not in made.parents and made != tmp_path
        assert not (tmp_path / "x").exists()
        assert web_env["build"]["api_key"] == "k"

    @pytest.mark.parametrize("body,field", [
        ({"vlm_base_url": "http://h:1"}, "vlm_model"),
        ({"vlm_model": "../../etc/passwd x", "vlm_base_url": "http://h:1"}, "vlm_model"),
        ({"vlm_model": "m"}, "vlm_base_url"),
        ({"vlm_model": "m", "vlm_base_url": "file:///etc/passwd"}, "vlm_base_url"),
        ({"vlm_model": "m", "local_base_url": "C:\\models"}, "local_base_url"),
        ({"vlm_model": "m", "vlm_base_url": "http://h:1", "set": "everything"}, "set"),
        ({"vlm_model": "m", "vlm_base_url": "http://h:1", "local_backend": "grpc"}, "local_backend"),
    ])
    def test_bad_input_is_400(self, web_env, body, field):
        payload, status = web.start_bench(body)
        assert status == 400 and payload["field"] == field
        assert web.bench_status()[0]["state"] == "idle"

    def test_local_base_url_and_backend_fallbacks(self, web_env):
        body = {"vlm_model": "llava:7b", "local_base_url": "http://10.0.0.2:8000/v1",
                "local_backend": "openai_compatible", "vlm_timeout": 9999}
        assert web.start_bench(body)[1] == 200
        assert web.wait_idle(60)
        b = web_env["build"]
        assert b["base_url"] == "http://10.0.0.2:8000/v1" and b["backend"] == "openai_compatible"
        assert b["timeout"] == 600.0

    def test_unreachable_is_an_error_state(self, web_env, profile_dir):
        web_env["behaviour"] = lambda item, prompt: VisionReply(
            "", 1.0, error="local LLM request failed after 4 attempts: Connection refused")
        assert web.start_bench(dict(self.BODY))[1] == 200
        assert web.wait_idle(60)
        st = web.bench_status()[0]
        assert st["state"] == "error" and "接続できません" in st["error"] and st["result"] is None
        assert not list(profile_dir.glob("vlm_profile_*.json"))
