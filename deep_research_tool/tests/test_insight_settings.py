"""
考察 (skill insight) and the image-reading model (VLM): the settings and
where they reach (stage C, WP6).

- config: the defaults (everything off), the bounds (checked even when
  off), the Japanese messages, the model name / URL / use rules
- レポートの規模: saving tightens the insight limits and the VLM image cap,
  each name once, and a later call puts them back; neutral / pro untouched
- CLI: the research flags reach create_config, the summary lists them only
  when on; `vlm-bench` hands its options to vision.cli.bench_command (a
  fake here) and takes no path it cannot check
- presets: insight is the user's choice (never recommended); the VLM fields
  are connection settings
- revision: inherit_insight / inherit_vlm per mode, set_insight_record
- Web UI server: the parameter map and its converters, the result
  passthrough (only when present), POST / GET /api/vlm-bench routed to
  vision.web (a fake here), no path taken from a request
- the page: the skill row, the request (insight only when checked and
  available), the history badge / 条件を複製, the result panel built as
  text, the ⓘ texts, the VLM block of ⚙設定 and its 性能を測る button

No job runs against an LLM server or the Web, and no VLM is ever called.
"""

import io
import json
import re
import sys
import types
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from deep_research_tool import report_scale as rs
from deep_research_tool.config import (INSIGHT_BOUNDS, VLM_MODES, create_config,
                                       normalize_vlm_base_url, normalize_vlm_mode,
                                       normalize_vlm_model)
from deep_research_tool.presets import (CONNECTION_KEYS, SIMPLE_INPUT_KEYS, apply_recommended,
                                        recommended_params)
from deep_research_tool.revision import inherit_insight, inherit_vlm, set_insight_record
from deep_research_tool.tests.test_imozuru_webui import _browser, no_keys, srv_warnings, ui_server  # noqa: F401
from deep_research_tool.tests.test_webui_modes import _post
from deep_research_tool.tests.test_webui_scale import WAIT_MS, _mode, _open, _start
from deep_research_tool.webui import server as srv
from deep_research_tool.webui.server import (FieldError, JobManager, ResearchJob,
                                             build_config_kwargs)

INDEX = Path(srv.STATIC_DIR) / "index.html"
XSS = '<img src=x onerror="window.__xss=1">'


def config(**kw):
    base = dict(provider="openai", openai_api_key="sk-test")
    base.update(kw)
    return create_config(**base)


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

class TestConfig:

    def test_everything_is_off_by_default(self):
        cfg = config()
        rc, rp, api = cfg.research, cfg.report, cfg.api
        assert rc.insight is False
        assert (rc.insight_max_lenses, rc.insight_max_checks, rc.insight_max_seconds) == (6, 5, 600)
        assert (api.vlm_model, api.vlm_base_url, api.vlm_backend, api.vlm_timeout) == ("", None, None, 180)
        assert (rp.vlm_image_check, rp.vlm_chart_read, rp.vlm_max_images) == ("off", "off", 12)
        assert cfg.validate() == []
        # not the old chart insight switch
        assert hasattr(rp, "chart_insights")

    def test_the_values_reach_the_config(self):
        cfg = config(insight=True, insight_max_lenses=0, insight_max_checks=8, insight_max_seconds=60,
                     vlm_model=" qwen2.5vl:7b ", vlm_base_url="http://127.0.0.1:11434",
                     vlm_backend="OLLAMA", vlm_timeout=10, vlm_image_check="AUTO",
                     vlm_chart_read="on", vlm_max_images=50)
        rc, rp, api = cfg.research, cfg.report, cfg.api
        assert rc.insight is True and (rc.insight_max_lenses, rc.insight_max_checks,
                                       rc.insight_max_seconds) == (0, 8, 60)
        assert api.vlm_model == "qwen2.5vl:7b" and api.vlm_base_url == "http://127.0.0.1:11434"
        assert api.vlm_backend == "ollama" and api.vlm_timeout == 10
        assert (rp.vlm_image_check, rp.vlm_chart_read, rp.vlm_max_images) == ("auto", "on", 50)
        assert cfg.validate() == []
        # None = not given
        assert config(insight=None).research.insight is False
        assert config(vlm_model=None, vlm_base_url="").api.vlm_model == ""

    @pytest.mark.parametrize("kw, words", [
        ({"insight": "yes"}, "insight"),
        ({"insight_max_lenses": 7}, "考察の視点の数"),
        ({"insight_max_lenses": -1}, "考察の視点の数"),
        ({"insight_max_checks": 9}, "考察で確かめる仮説の数"),
        ({"insight_max_seconds": 59}, "考察の制限時間"),
        ({"insight_max_seconds": 3601}, "考察の制限時間"),
        ({"vlm_model": "a b"}, "vlm_model"),
        ({"vlm_model": "../x"}, "vlm_model"),
        ({"vlm_model": "/etc/passwd"}, "vlm_model"),
        ({"vlm_model": "C:\\models\\x.exe"}, "vlm_model"),
        ({"vlm_model": "x" * 101}, "vlm_model"),
        ({"vlm_base_url": "file:///etc/passwd"}, "vlm_base_url"),
        ({"vlm_base_url": "localhost:11434"}, "vlm_base_url"),
        ({"vlm_backend": "cloud"}, "vlm_backend"),
        ({"vlm_timeout": 9}, "vlm_timeout"),
        ({"vlm_image_check": "sometimes"}, "vlm_image_check"),
        ({"vlm_chart_read": True}, "vlm_chart_read"),
        ({"vlm_max_images": 0}, "vlm_max_images"),
        ({"vlm_max_images": 51}, "vlm_max_images"),
    ])
    def test_a_bad_value_is_refused_in_japanese_even_when_off(self, kw, words):
        with pytest.raises(ValueError) as err:
            config(**kw)
        message = str(err.value)
        assert words in message
        assert re.search(r"[ぁ-んァ-ン一-龥]", message), message

    def test_the_bounds_are_named_once(self):
        assert {k: v[:3] for k, v in INSIGHT_BOUNDS.items()} == {
            "insight_max_lenses": (6, 0, 6), "insight_max_checks": (5, 0, 8),
            "insight_max_seconds": (600, 60, 3600)}
        assert VLM_MODES == ("off", "auto", "on")

    def test_the_normalizers(self):
        for name in ("qwen2.5vl:7b", "library/llava:13b", "hf.co/org/m-1:Q4_K_M", "llava@sha256:ab12", "m+1"):
            assert normalize_vlm_model(name) == name
        assert normalize_vlm_model(None) == "" and normalize_vlm_model("  ") == ""
        for name in ("..", "a..b", ".hidden", "/abs", "a\\b", "a;b", "a b", 7):
            with pytest.raises(ValueError):
                normalize_vlm_model(name)
        assert normalize_vlm_base_url("  ") is None and normalize_vlm_base_url(None) is None
        assert normalize_vlm_base_url("https://vlm.example:8443/v1") == "https://vlm.example:8443/v1"
        assert normalize_vlm_mode(" On ", "vlm_chart_read") == "on"

    def test_validate_catches_a_value_set_afterwards(self):
        cfg = config()
        cfg.research.insight_max_checks = 99
        cfg.report.vlm_image_check = "maybe"
        cfg.report.vlm_max_images = 0
        errors = "\n".join(cfg.validate())
        assert "考察で確かめる仮説の数" in errors and "vlm_image_check" in errors and "vlm_max_images" in errors


# ---------------------------------------------------------------------------
# レポートの規模
# ---------------------------------------------------------------------------

def _limits(cfg):
    rc = cfg.research
    return (rc.insight_max_lenses, rc.insight_max_checks, rc.insight_max_seconds, cfg.report.vlm_max_images)


class TestReportScale:

    def test_the_constants(self):
        assert rs.SAVING_INSIGHT_LIMITS == {"insight_max_lenses": 3, "insight_max_checks": 3,
                                           "insight_max_seconds": 240}
        assert rs.INSIGHT_SAVING_START_FRACTION == 0.6 and rs.INSIGHT_SAVING_END_FRACTION == 0.75
        assert rs.INSIGHT_CHAPTER_MAX_CHARS == {"saving": 3000, "neutral": 4000, "pro": 6000}
        # English needs about 1.8 times the characters for the same content
        assert [rs.insight_chapter_max_chars(s, "ja") for s in ("saving", "neutral", "pro")] == [3000, 4000, 6000]
        assert [rs.insight_chapter_max_chars(s, "en") for s in ("saving", "neutral", "pro")] == [5400, 7200, 10800]
        assert rs.insight_chapter_max_chars("unknown", "ja") == 6000
        assert rs.SAVING_VLM_MAX_IMAGES == 6
        # the insight / VLM calls are not new budget stages
        assert rs.LLM_STAGES == ("plan", "extraction", "scoring", "writing", "gap_fill",
                                 "verification", "figures", "summary")

    def test_saving_tightens_once_and_a_later_call_restores(self):
        cfg = config(report_scale="saving", insight=True, insight_max_lenses=2)
        rs.apply_report_scale(cfg)
        assert _limits(cfg) == (2, 3, 240, 6)                  # a smaller value of the user's stays
        names = [name for (_part, name) in cfg._scale_saved]
        for name in ("insight_max_lenses", "insight_max_checks", "insight_max_seconds", "vlm_max_images"):
            assert names.count(name) == 1, name
        rs.apply_report_scale(cfg)                              # twice = once
        assert _limits(cfg) == (2, 3, 240, 6)
        cfg.research.report_scale = "pro"
        rs.apply_report_scale(cfg)                              # back to the user's values
        assert _limits(cfg) == (2, 5, 600, 12)
        cfg.research.report_scale = "neutral"
        rs.apply_report_scale(cfg)
        assert _limits(cfg) == (2, 5, 600, 12)

    def test_a_value_changed_in_between_is_kept(self):
        cfg = config(report_scale="saving", vlm_max_images=4)
        rs.apply_report_scale(cfg)
        assert _limits(cfg) == (3, 3, 240, 4)
        cfg.research.insight_max_checks = 1                     # the user's, after the scale
        cfg.research.report_scale = "pro"
        rs.apply_report_scale(cfg)
        assert _limits(cfg) == (6, 1, 600, 4)

    @pytest.mark.parametrize("scale", ["neutral", "pro"])
    def test_neutral_and_pro_change_nothing(self, scale):
        cfg = config(report_scale=scale, insight=True)
        rs.apply_report_scale(cfg)
        assert _limits(cfg) == (6, 5, 600, 12)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _invoke(monkeypatch, tmp_path, *args):
    from click.testing import CliRunner
    from deep_research_tool import cli as cli_mod
    seen = {}
    real = cli_mod.create_config

    def spy(**kw):
        seen.update(kw)
        return real(**kw)
    monkeypatch.setattr(cli_mod, "create_config", spy)
    res = CliRunner().invoke(cli_mod.cli, ["research", "テーマ", "--openai-key", "sk-t",
                                           "--output-dir", str(tmp_path), *args], input="n\n")
    return res, seen


def _summary(monkeypatch, cfg):
    from rich.console import Console
    from deep_research_tool import cli as cli_mod
    out = io.StringIO()
    monkeypatch.setattr(cli_mod, "console", Console(file=out, width=200, color_system=None))
    cli_mod.print_config_summary(cfg)
    return out.getvalue()


def _fake_module(monkeypatch, name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


class TestCli:

    def test_the_defaults_send_nothing_new(self, monkeypatch, tmp_path):
        res, seen = _invoke(monkeypatch, tmp_path)
        assert res.exit_code == 0, res.output
        assert seen["insight"] is None and seen["vlm_model"] == ""
        assert (seen["vlm_image_check"], seen["vlm_chart_read"], seen["vlm_max_images"]) == ("off", "off", 12)
        assert (seen["insight_max_lenses"], seen["insight_max_checks"], seen["insight_max_seconds"]) == (6, 5, 600)

    def test_the_flags_reach_the_config(self, monkeypatch, tmp_path):
        res, seen = _invoke(monkeypatch, tmp_path, "--insight", "--insight-max-lenses", "2",
                            "--insight-max-checks", "8", "--insight-max-seconds", "120",
                            "--vlm-model", "qwen2.5vl:7b", "--vlm-base-url", "http://127.0.0.1:11434",
                            "--vlm-image-check", "auto", "--vlm-chart-read", "on", "--vlm-max-images", "3")
        assert res.exit_code == 0, res.output
        assert seen["insight"] is True and seen["insight_max_lenses"] == 2
        assert seen["insight_max_checks"] == 8 and seen["insight_max_seconds"] == 120
        assert seen["vlm_model"] == "qwen2.5vl:7b" and seen["vlm_base_url"] == "http://127.0.0.1:11434"
        assert (seen["vlm_image_check"], seen["vlm_chart_read"], seen["vlm_max_images"]) == ("auto", "on", 3)
        res, seen = _invoke(monkeypatch, tmp_path, "--no-insight")
        assert res.exit_code == 0 and seen["insight"] is False

    @pytest.mark.parametrize("args", [
        ("--insight-max-lenses", "7"), ("--insight-max-checks", "9"), ("--insight-max-seconds", "30"),
        ("--vlm-image-check", "sometimes"), ("--vlm-max-images", "0"), ("--vlm-model", "../model"),
        ("--vlm-model", "a b"), ("--vlm-base-url", "file:///etc/passwd")])
    def test_bad_values_are_usage_errors(self, monkeypatch, tmp_path, args):
        res, seen = _invoke(monkeypatch, tmp_path, *args)
        assert res.exit_code == 2 and not seen, res.output

    def test_the_summary_lists_them_only_when_on(self, monkeypatch):
        text = _summary(monkeypatch, config())
        assert "考察" not in text and "VLM" not in text
        # a model without a use is not listed either
        assert "VLM" not in _summary(monkeypatch, config(vlm_model="qwen2.5vl:7b"))
        text = _summary(monkeypatch, config(insight=True, insight_max_lenses=4,
                                            vlm_model="qwen2.5vl:7b", vlm_chart_read="auto"))
        assert "オン（視点 最大4・確認 最大5）" in text
        assert "qwen2.5vl:7b／Web画像の選別 off／グラフの読み取り auto" in text
        # saving: the limits the run will use
        text = _summary(monkeypatch, config(insight=True, report_scale="saving"))
        assert "オン（視点 最大3・確認 最大3）" in text

    def test_the_help_lists_the_options(self):
        from click.testing import CliRunner
        from deep_research_tool.cli import cli
        text = CliRunner().invoke(cli, ["research", "--help"]).output
        for flag in ("--insight / --no-insight", "--insight-max-lenses", "--insight-max-checks",
                     "--insight-max-seconds", "--vlm-model", "--vlm-base-url", "--vlm-image-check",
                     "--vlm-chart-read", "--vlm-max-images"):
            assert flag in text, flag
        text = CliRunner().invoke(cli, ["--help"]).output
        assert "vlm-bench" in text

    def test_vlm_bench_hands_its_options_to_the_bench(self, monkeypatch, tmp_path):
        from click.testing import CliRunner
        from deep_research_tool.cli import cli
        calls = []

        def bench_command(**kw):
            calls.append(kw)
            return 2                                            # = the server is unreachable
        _fake_module(monkeypatch, "deep_research_tool.vision.cli", bench_command=bench_command)
        monkeypatch.delenv("LOCAL_LLM_BASE_URL", raising=False)
        monkeypatch.delenv("LOCAL_LLM_API_KEY", raising=False)
        res = CliRunner().invoke(cli, ["vlm-bench", "--vlm-model", "qwen2.5vl:7b", "--set", "quick"])
        assert res.exit_code == 2, res.output
        assert calls[-1] == {"vlm_model": "qwen2.5vl:7b", "vlm_base_url": None, "backend": None, "api_key": None,
                             "set_name": "quick", "images_dir": None, "past_runs_dir": None, "timeout": 180,
                             "seed": None, "keep_images": False, "as_json": False}
        images = tmp_path / "labelled"
        images.mkdir()
        res = CliRunner().invoke(cli, ["vlm-bench", "--vlm-model", "llava:13b", "--vlm-base-url",
                                       "http://127.0.0.1:1234/v1", "--backend", "openai", "--local-api-key", "k",
                                       "--images", str(images), "--past-runs", str(tmp_path), "--timeout", "30",
                                       "--seed", "7", "--keep-images", "--json"])
        assert res.exit_code == 2, res.output
        kw = calls[-1]
        assert kw["backend"] == "openai_compatible" and kw["api_key"] == "k" and kw["set_name"] == "full"
        assert kw["images_dir"] == images and isinstance(kw["images_dir"], Path)
        assert kw["past_runs_dir"] == tmp_path and kw["timeout"] == 30 and kw["seed"] == 7
        assert kw["keep_images"] is True and kw["as_json"] is True
        # 0 = the bench ran
        _fake_module(monkeypatch, "deep_research_tool.vision.cli", bench_command=lambda **kw: 0)
        assert CliRunner().invoke(cli, ["vlm-bench", "--vlm-model", "m"]).exit_code == 0

    @pytest.mark.parametrize("args", [
        [], ["--vlm-model", ""], ["--vlm-model", "../x"], ["--vlm-model", "m", "--vlm-base-url", "ftp://h"],
        ["--vlm-model", "m", "--images", "/no/such/folder"], ["--vlm-model", "m", "--set", "huge"],
        ["--vlm-model", "m", "--timeout", "5"], ["--vlm-model", "m", "--backend", "cloud"]])
    def test_vlm_bench_refuses_what_it_cannot_use(self, monkeypatch, args):
        from click.testing import CliRunner
        from deep_research_tool.cli import cli
        calls = []
        _fake_module(monkeypatch, "deep_research_tool.vision.cli", bench_command=lambda **kw: calls.append(kw))
        monkeypatch.delenv("LOCAL_LLM_BASE_URL", raising=False)
        res = CliRunner().invoke(cli, ["vlm-bench", *args])
        assert res.exit_code == 2 and calls == [], res.output

    def test_vlm_bench_without_the_vision_module(self, monkeypatch):
        from click.testing import CliRunner
        from deep_research_tool.cli import cli
        monkeypatch.setitem(sys.modules, "deep_research_tool.vision.cli", None)    # import fails
        res = CliRunner().invoke(cli, ["vlm-bench", "--vlm-model", "m"])
        assert res.exit_code == 1 and "読み込めませんでした" in res.output


# ---------------------------------------------------------------------------
# presets
# ---------------------------------------------------------------------------

class TestPresets:

    def test_the_keys(self):
        assert "insight" in SIMPLE_INPUT_KEYS and "insight" not in CONNECTION_KEYS
        assert {"vlm_model", "vlm_base_url", "vlm_backend", "vlm_timeout", "vlm_image_check",
                "vlm_chart_read", "vlm_max_images"} <= CONNECTION_KEYS

    def test_never_recommended_and_kept_through_the_simple_mode(self):
        for provider in ("openai", "anthropic", "local"):
            rec = recommended_params(provider)
            assert "insight" not in rec and not any(k.startswith("vlm_") for k in rec)
        base = {"query": "x", "provider": "local", "use_recommended": True}
        out = apply_recommended(dict(base, insight=True, vlm_model=" qwen2.5vl:7b ",
                                     vlm_image_check="auto", vlm_base_url="  "))
        assert out["insight"] is True and out["vlm_model"] == "qwen2.5vl:7b" and out["vlm_image_check"] == "auto"
        assert "vlm_base_url" not in out                         # blank text = not given
        out = apply_recommended(dict(base))
        assert "insight" not in out and not any(k.startswith("vlm_") for k in out)


# ---------------------------------------------------------------------------
# revision / resume / verify-only
# ---------------------------------------------------------------------------

RECORD_ON = {"insight": True, "insight_max_lenses": 3, "insight_max_checks": 2, "insight_max_seconds": 240}
VLM_RECORD = {"model": "qwen2.5vl:7b", "image_check": "auto", "chart_read": "on", "max_images": 6}


class TestRevision:

    @pytest.mark.parametrize("mode", ["add", "revise", "resume", "verify_only"])
    def test_the_record_decides(self, mode):
        cfg = config()
        assert inherit_insight(cfg, RECORD_ON, mode) is True
        rc = cfg.research
        assert rc.insight is True and (rc.insight_max_lenses, rc.insight_max_checks,
                                       rc.insight_max_seconds) == (3, 2, 240)
        cfg = config(insight=True)
        assert inherit_insight(cfg, {"report_scale": "saving"}, mode) is True
        assert cfg.research.insight is False                    # absent = off
        assert inherit_insight(cfg, None, mode) is False        # (no change)

    def test_full_keeps_the_current_settings(self):
        cfg = config(insight=True, insight_max_checks=1)
        assert inherit_insight(cfg, {}, "full") is False
        assert cfg.research.insight is True and cfg.research.insight_max_checks == 1
        cfg = config(vlm_model="m", vlm_image_check="on")
        assert inherit_vlm(cfg, {}, "full") is False and cfg.report.vlm_image_check == "on"

    def test_a_bad_recorded_limit_keeps_the_current_value(self):
        cfg = config()
        inherit_insight(cfg, {"insight": "on", "insight_max_lenses": 99, "insight_max_checks": True,
                              "insight_max_seconds": "240"}, "add")
        assert cfg.research.insight is True and _limits(cfg)[:3] == (6, 5, 600)

    def test_the_vlm_record(self):
        cfg = config(vlm_base_url="http://127.0.0.1:11434")
        assert inherit_vlm(cfg, {"vlm": VLM_RECORD}, "add") is True
        assert cfg.api.vlm_model == "qwen2.5vl:7b" and cfg.api.vlm_base_url == "http://127.0.0.1:11434"
        assert (cfg.report.vlm_image_check, cfg.report.vlm_chart_read, cfg.report.vlm_max_images) == ("auto", "on", 6)
        # absent = both uses off (the name stays: without a use it does nothing)
        assert inherit_vlm(cfg, {}, "resume") is True
        assert (cfg.report.vlm_image_check, cfg.report.vlm_chart_read) == ("off", "off")
        assert cfg.api.vlm_model == "qwen2.5vl:7b"
        # a record without a usable model, or with an unknown use, turns nothing on
        for record in ({"model": "../x", "image_check": "on"}, {"image_check": "on"},
                       {"model": "m", "image_check": "always", "chart_read": 3}):
            cfg = config(vlm_model="mine", vlm_image_check="on")
            inherit_vlm(cfg, {"vlm": record}, "verify_only")
            assert (cfg.report.vlm_image_check, cfg.report.vlm_chart_read) == ("off", "off"), record
            assert cfg.api.vlm_model in ("mine", "m")

    def test_set_insight_record(self):
        run_config = {"report_scale": "saving"}
        set_insight_record(run_config, config(insight=True, insight_max_lenses=2))
        assert run_config == {"report_scale": "saving", "insight": True, "insight_max_lenses": 2,
                              "insight_max_checks": 5, "insight_max_seconds": 600}
        set_insight_record(run_config, config())
        assert run_config == {"report_scale": "saving"}
        set_insight_record(None, config(insight=True))         # nothing to write into
        # what it writes, inherit_insight reads back
        cfg = config()
        record = {}
        set_insight_record(record, config(insight=True, insight_max_checks=0))
        inherit_insight(cfg, record, "add")
        assert cfg.research.insight is True and cfg.research.insight_max_checks == 0


# ---------------------------------------------------------------------------
# Web UI server
# ---------------------------------------------------------------------------

class _FakeBench:
    """vision.web stand-in: records what the server hands on."""

    def __init__(self, answer=({"state": "running", "progress": "0/25"}, 202)):
        self.started, self.asked, self.answer = [], [], answer

    def start_bench(self, params):
        self.started.append(dict(params))
        return self.answer

    def bench_status(self, model=None, base_url=None):
        self.asked.append((model, base_url))
        return {"state": "idle", "progress": "", "result": None,
                "profile": {"grade": {"image_check": "ok", "chart_read": "B", "veto_classes": []},
                            "created": "2026-12-01T10:00:00"}}, 200


def _bench(monkeypatch, fake):
    _fake_module(monkeypatch, "deep_research_tool.vision.web",
                 start_bench=fake.start_bench, bench_status=fake.bench_status)
    return fake


def _get_status(httpd, path):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{httpd.server_address[1]}{path}", timeout=10) as res:
            return res.status, json.loads(res.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


class TestServer:

    @pytest.mark.parametrize("params, expected", [
        ({"insight": True}, {"insight": True}),
        ({"insight": "on"}, {"insight": True}),
        ({"insight": False}, {"insight": False}),
        ({"vlm_model": " qwen2.5vl:7b "}, {"vlm_model": "qwen2.5vl:7b"}),
        ({"vlm_base_url": "http://127.0.0.1:11434"}, {"vlm_base_url": "http://127.0.0.1:11434"}),
        ({"vlm_backend": "OLLAMA"}, {"vlm_backend": "ollama"}),
        ({"vlm_timeout": "30"}, {"vlm_timeout": 30}),
        ({"vlm_image_check": " Auto "}, {"vlm_image_check": "auto"}),
        ({"vlm_chart_read": "off"}, {"vlm_chart_read": "off"}),
        ({"vlm_max_images": 50}, {"vlm_max_images": 50}),
    ])
    def test_known_values_map_to_the_config(self, params, expected):
        assert build_config_kwargs(params) == expected
        config(**expected)
        assert build_config_kwargs({k: None for k in params}) == {}

    @pytest.mark.parametrize("key, value", [
        ("insight", "maybe"), ("vlm_model", "/etc/passwd"), ("vlm_model", "../x"),
        ("vlm_model", "C:\\x\\y.exe"), ("vlm_model", "a b"), ("vlm_model", 7),
        ("vlm_base_url", "file:///etc/passwd"), ("vlm_base_url", "/tmp/x"), ("vlm_base_url", "http://"),
        ("vlm_backend", "cloud"), ("vlm_timeout", 5), ("vlm_timeout", 601),
        ("vlm_image_check", "sometimes"), ("vlm_chart_read", ["on"]),
        ("vlm_max_images", 0), ("vlm_max_images", 51)])
    def test_anything_else_is_a_field_error(self, key, value):
        with pytest.raises(FieldError) as err:
            build_config_kwargs({key: value})
        assert err.value.field == key

    def test_a_research_request(self, ui_server):  # noqa: F811
        manager = ui_server.job_manager
        body = {"query": "全固体電池の市場動向", "openai_api_key": "sk-test"}
        status, data = _post(ui_server, "/api/research", dict(body, insight=True, vlm_model="qwen2.5vl:7b",
                                                             vlm_image_check="auto"))
        assert status == 202, data
        assert manager.launched[-1]["insight"] is True and manager.launched[-1]["vlm_model"] == "qwen2.5vl:7b"
        before = len(manager.launched)
        for key, value in (("vlm_model", "../x"), ("vlm_base_url", "file:///x"), ("insight", "sometimes")):
            status, data = _post(ui_server, "/api/research", dict(body, **{key: value}))
            assert status == 400 and data.get("field") == key, (key, data)
        assert len(manager.launched) == before
        # the simple mode keeps the user's choices
        status, data = _post(ui_server, "/api/research", dict(body, use_recommended=True, insight=True,
                                                             vlm_model="m", vlm_chart_read="on"))
        assert status == 202, data
        assert manager.launched[-1]["insight"] is True and manager.launched[-1]["vlm_chart_read"] == "on"

    def test_the_result_carries_them_only_when_present(self):
        insight = {"status": "complete", "calcs": 3, "hypotheses": {"selected": 2}, "record": "out/insight_s1.json"}
        vlm = {"model": "m", "grade": {"image_check": "ok"}, "checked": 4}
        job = ResearchJob("job-i", "q", {"insight": True})
        JobManager._finish_from_result(job, {}, {"report_path": "out/r.md", "insight": insight, "vlm": vlm},
                                       srv_warnings())
        assert job.result["insight"] == insight and job.result["vlm"] == vlm
        skipped = ResearchJob("job-s", "q", {"insight": True})
        JobManager._finish_from_result(skipped, {}, {"report_path": "r.md", "insight": {"skipped": "外部エンジン"}},
                                       srv_warnings())
        assert skipped.result["insight"] == {"skipped": "外部エンジン"} and "vlm" not in skipped.result
        plain = ResearchJob("job-n", "q", {})
        JobManager._finish_from_result(plain, {}, {"report_path": "r.md", "insight": None, "vlm": None},
                                       srv_warnings())
        assert "insight" not in plain.result and "vlm" not in plain.result

    def test_the_bench_is_started_with_the_connection_fields_only(self, ui_server, monkeypatch):  # noqa: F811
        fake = _bench(monkeypatch, _FakeBench())
        status, data = _post(ui_server, "/api/vlm-bench", {
            "vlm_model": " qwen2.5vl:7b ", "vlm_base_url": "http://127.0.0.1:11434", "local_backend": "ollama",
            "local_api_key": "k", "vlm_timeout": "60", "set": "quick",
            # never taken: paths and anything else
            "images": "/etc", "images_dir": "/etc", "past_runs": "/home", "past_runs_dir": "/home",
            "path": "/etc/passwd", "output_dir": "/tmp", "python": "/usr/bin/python", "keep_images": True,
            "seed": 3, "query": "x"})
        assert status == 202 and data == {"state": "running", "progress": "0/25"}
        assert fake.started == [{"vlm_model": "qwen2.5vl:7b", "vlm_base_url": "http://127.0.0.1:11434",
                                 "local_backend": "ollama", "local_api_key": "k", "vlm_timeout": 60,
                                 "set": "quick"}]
        assert set(srv.VLM_BENCH_KEYS) == {"vlm_model", "vlm_base_url", "local_base_url", "local_backend",
                                           "vlm_backend", "local_api_key", "vlm_timeout", "set"}

    @pytest.mark.parametrize("body, field", [
        ({}, "vlm_model"), ({"vlm_model": ""}, "vlm_model"), ({"vlm_model": "../m"}, "vlm_model"),
        ({"vlm_model": "m", "vlm_base_url": "file:///etc"}, "vlm_base_url"),
        ({"vlm_model": "m", "local_base_url": "/tmp/sock"}, "local_base_url"),
        ({"vlm_model": "m", "vlm_timeout": 1}, "vlm_timeout"),
        ({"vlm_model": "m", "local_backend": "cloud"}, "local_backend"),
        ({"vlm_model": "m", "local_api_key": "a\nb"}, "local_api_key"),
        ({"vlm_model": "m", "set": "huge"}, "set")])
    def test_a_bad_bench_request_is_refused_before_the_bench(self, ui_server, monkeypatch, body, field):  # noqa: F811
        fake = _bench(monkeypatch, _FakeBench())
        status, data = _post(ui_server, "/api/vlm-bench", body)
        assert status == 400 and data.get("field") == field, data
        assert fake.started == []

    def test_a_busy_bench_says_so(self, ui_server, monkeypatch):  # noqa: F811
        _bench(monkeypatch, _FakeBench(({"error": "別の測定が実行中です", "state": "running"}, 409)))
        status, data = _post(ui_server, "/api/vlm-bench", {"vlm_model": "m"})
        assert status == 409 and data["state"] == "running"

    def test_the_status_route(self, ui_server, monkeypatch):  # noqa: F811
        fake = _bench(monkeypatch, _FakeBench())
        status, data = _get_status(ui_server, "/api/vlm-bench?model=qwen2.5vl:7b&base_url=http://h:11434")
        assert status == 200 and data["profile"]["grade"]["chart_read"] == "B"
        assert fake.asked[-1] == ("qwen2.5vl:7b", "http://h:11434")
        status, _ = _get_status(ui_server, "/api/vlm-bench")
        assert status == 200 and fake.asked[-1] == (None, None)
        for query in ("model=../x", "model=/etc/passwd", "base_url=file:///etc"):
            status, data = _get_status(ui_server, "/api/vlm-bench?" + query)
            assert status == 400 and "error" in data, query
        assert len(fake.asked) == 2

    def test_without_the_vision_module(self, ui_server, monkeypatch):  # noqa: F811
        monkeypatch.setitem(sys.modules, "deep_research_tool.vision.web", None)      # import fails
        assert _post(ui_server, "/api/vlm-bench", {"vlm_model": "m"})[0] == 500
        assert _get_status(ui_server, "/api/vlm-bench")[0] == 500

    def test_the_auto_request_takes_the_vlm_fields(self, ui_server, monkeypatch):  # noqa: F811
        seen = []

        class Auto:
            def start(self, conn, max_runs=None):
                seen.append(dict(conn))
                return {"ok": True, "max_runs": 1}
        monkeypatch.setattr(srv.WebUIHandler, "_auto", lambda self: Auto())
        status, _ = _post(ui_server, "/api/auto/start", {"provider": "local", "vlm_model": "m",
                                                         "vlm_image_check": "auto", "insight": True})
        assert status == 200
        assert seen[-1]["vlm_model"] == "m" and seen[-1]["vlm_image_check"] == "auto"
        assert "insight" not in seen[-1]                         # a research choice, not a connection


# ---------------------------------------------------------------------------
# the page (static)
# ---------------------------------------------------------------------------

def test_the_page_names_the_new_parts():
    html = INDEX.read_text(encoding="utf-8")
    skills = html[html.index("const SKILLS = ["):html.index("];", html.index("const SKILLS = ["))]
    assert "{id: 'insight', box: 'insightBox', label: 'insight', info: 'skill_insight'" in skills
    assert "const INSIGHT_LIMITS = {lenses: 6, checks: 5, savingLenses: 3, savingChecks: 3};" in html
    assert "insight: '考察の記録（式・仮説・確認結果）', insight_log: '考察の作業ログ'" in html
    # the VLM block: no path field, no file input, both uses off by default
    block = html[html.index('<div id="vlmBlock"'):html.index("</div>", html.index('id="set_vlm_chart_read"'))]
    assert 'type="file"' not in block and not re.search(r'id="[^"]*(path|dir|folder)[^"]*"', block, re.I)
    for select in ("set_vlm_image_check", "set_vlm_chart_read"):
        part = block[block.index(f'id="{select}"'):]
        assert re.search(r'<option value="off">使わない</option>', part[:300]), select
    for words in ("画像を読むモデル（VLM、任意）", "VLM のサーバーURL（空欄ならローカルLLMと同じ）",
                  "画像認識の性能を測る", "Web 画像の選別に使う", "グラフの値の読み取り（推定）"):
        assert words in block, words
    # the result panel is built as text
    render = html[html.index("function renderInsight("):html.index("function renderEngineSummary(")]
    assert "innerHTML" not in render and "textContent" in render


# ---------------------------------------------------------------------------
# the page (browser)
# ---------------------------------------------------------------------------

def test_the_skill_row_and_the_request(ui_server):  # noqa: F811
    pw, browser = _browser()
    try:
        page, errors, sent = _open(browser, ui_server)
        page.fill("#query", "全固体電池の市場動向")
        for mode in ("simple", "pro"):
            _mode(page, mode)
            assert page.is_visible("#insightBox") and not page.is_checked("#insight")
            assert page.inner_text("#insightBox label").strip() == "insight"
            assert page.inner_text("#insightBox .d") == "数値を式で突き合わせ、別の視点の仮説を検索で確かめて「考察」の章を加える"
            assert page.get_attribute("#insight", "aria-describedby") == "insightDesc"
            assert page.locator("#insightBox button.info[data-info=skill_insight]").count() == 1
            body = _start(page, sent)
            assert "insight" not in body                        # off = not sent
            assert "skill insight" not in page.inner_text("#summaryStrip")
            page.check("#insight")
            assert "skill insight" in page.inner_text("#summaryStrip")
            body = _start(page, sent)
            assert body["insight"] is True
            # every source mode (without the Web, it checks the collected material)
            page.evaluate("v => document.querySelector(`input[name=source_mode][value=${v}]`).click()", "local")
            assert page.is_visible("#insightBox") and not page.is_visible("#imozuruBox")
            page.evaluate("v => document.querySelector(`input[name=source_mode][value=${v}]`).click()", "web")
            page.uncheck("#insight")
        # pro: 検証のみ hides it and does not send it
        page.check("#insight")
        page.evaluate("() => { setRadio('run_mode', 'verify_only'); applyModeVisibility(); }")
        assert not page.is_visible("#insightBox")
        assert page.evaluate("'insight' in collectParams()") is False
        page.evaluate("() => { setRadio('run_mode', 'research_verify'); applyModeVisibility(); }")
        assert page.is_visible("#insightBox") and page.evaluate("collectParams().insight") is True
        assert page.evaluate("insightAvailable('web', 'gpt-researcher', 'research_verify')") is False
        assert page.evaluate("insightAvailable('local', 'builtin', 'research_only')") is True
        assert page.evaluate("insightAvailable('urls', undefined, 'research_verify')") is True
        # an external engine (a stand-in for the list the server sends)
        page.evaluate("""() => {
            const card = document.querySelector('#engineModes .mode-card').cloneNode(true);
            const input = card.querySelector('input'); input.value = 'ext-test'; input.checked = false;
            document.getElementById('engineModes').appendChild(card);
            engineById['ext-test'] = {id: 'ext-test', name: 'Ext', external: true, available: true, flow: []};
            setRadio('research_engine', 'ext-test'); applyModeVisibility(); }""")
        if page.evaluate("radioValue('research_engine')") == "ext-test":
            assert not page.is_visible("#insightBox")
            assert page.evaluate("'insight' in collectParams()") is False
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


def test_the_history_badge_and_the_restore(ui_server):  # noqa: F811
    pw, browser = _browser()
    try:
        page, errors, _ = _open(browser, ui_server)
        assert "skill insight" in page.evaluate("insightBadge({insight: true}, {})")
        assert "skill insight" in page.evaluate("insightBadge({}, {insight: {status: 'complete', calcs: 1}})")
        assert page.evaluate("insightBadge({insight: true}, {insight: {skipped: 'x'}})") == ""
        assert page.evaluate("insightBadge({}, {})") == "" and page.evaluate("insightBadge(undefined, undefined)") == ""
        _mode(page, "simple")
        page.evaluate("applyParamsToSimple({insight: true}, 'q')")
        assert page.is_checked("#insight") and page.evaluate("simpleParams().insight") is True
        page.evaluate("applyParamsToSimple({}, 'q')")                 # not recorded = not used
        assert not page.is_checked("#insight")
        _mode(page, "pro")
        page.evaluate("applyParamsToForm({insight: true}, 'q')")
        assert page.is_checked("#insight") and page.evaluate("collectParams().insight") is True
        page.evaluate("applyParamsToForm({insight: false}, 'q')")
        assert not page.is_checked("#insight")
        # the simple mode's summary names it while it is on
        _mode(page, "simple")
        page.check("#insight")
        page.wait_for_function("document.getElementById('summaryStrip').innerText.includes('skill insight')",
                               timeout=WAIT_MS)
        assert page.evaluate("FORM_CHECK_IDS.includes('insight') && SHARED_FORM.check.includes('insight')")
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


def test_the_result_panel(ui_server):  # noqa: F811
    pw, browser = _browser()
    try:
        page, errors, _ = _open(browser, ui_server)
        page.evaluate("""() => showResults({report_path: '/out/r.md', status: {process: 'completed'}, output_dir: '/out',
            saved_artifacts: {insight: '/out/insight_s1.json', insight_log: '/out/insight_s1.md'},
            insight: {status: 'calc_only', key: '_insight', chapter_chars: 2400, findings_printed: 3, calcs: 12,
                      hypotheses: {proposed: 9, rejected: 2, selected: 5, supported: 2, refuted: 1, unconfirmed: 2},
                      hypotheses_printed: {total: 4, supported: 2, refuted: 1, unconfirmed: 1},
                      llm_calls: 11, searches: 5, fetches: 7,
                      skipped: [{what: 'hypotheses', reason: 'start_gate'}, {what: 'lens:history', reason: 'deadline'},
                                {what: 'check:h04', reason: 'deadline'}],
                      record: 'insight_s1.json', log: '/out/insight_s1.md'}}, 'job-i', true)""")
        text = page.inner_text("#resultOverview")
        for part in ("skill insight（考察）",
                     "考察: 章に載せた計算 3件（記録には 12件）・仮説 4件（裏づけあり 2・反証あり 1・未確認 1）",
                     "状態: 計算の層だけ", "LLM 呼び出し: 11 回", "検索: 5 回", "ページ取得: 7 回", "考察の章: 2,400 字",
                     "省いた処理: 仮説（時間の目安に近いため） / 視点（歴史）（時間の目安に達したため） / "
                     "仮説の確認（h04）（時間の目安に達したため）",
                     "考察の記録（式・仮説・確認結果）", "考察の作業ログ"):
            assert part in text, part
        assert "前回の実行の考察を使いました" not in text
        # a result without the printed counts (an older record) keeps the old line
        made = page.evaluate("""() => { const el = renderInsight({status: 'not_attached', calcs: 4,
                hypotheses: {selected: 5, supported: 2, refuted: 1, unconfirmed: 2}, reused: true}, '/out');
            document.body.appendChild(el); return el.innerText; }""")
        assert "考察: 計算 4件・仮説 5件（裏づけあり 2・反証あり 1・未確認 2）" in made
        assert "状態: 章を載せませんでした" in made and "前回の実行の考察を使いました" in made
        hrefs = page.eval_on_selector_all("#insightResult .file-row a", "els => els.map(a => a.getAttribute('href'))")
        for name in ("insight_s1.json", "insight_s1.md"):
            url = "/api/report-file?path=" + "%2Fout%2F" + name
            assert url in hrefs and url + "&download=1" in hrefs, (name, hrefs)
        # not run: the reason, as text
        made = page.evaluate("""(xss) => { const el = renderInsight({skipped: xss}, '/out');
            document.body.appendChild(el); return {text: el.innerText, imgs: el.querySelectorAll('img').length}; }""", XSS)
        assert "実行しませんでした: " + XSS in made["text"] and made["imgs"] == 0
        # whatever the run reports is text; a link only goes through the file route
        made = page.evaluate("""(xss) => { const el = renderInsight({status: xss, calcs: xss, llm_calls: xss,
                hypotheses: {supported: xss, selected: null}, skipped: [xss, {what: xss}],
                record: 'x"><script>window.__xss=2</script>' + xss, log: null}, xss);
            document.body.appendChild(el);
            return {text: el.innerText, bad: el.querySelectorAll('img, script').length,
                    links: Array.from(el.querySelectorAll('a')).map(a => a.getAttribute('href'))}; }""", XSS)
        assert made["bad"] == 0 and page.evaluate("window.__xss") is None
        assert "状態: " + XSS in made["text"] and "計算 0件" in made["text"]
        assert all(h.startswith("/api/report-file?path=") and "<" not in h and '"' not in h for h in made["links"])
        assert len(made["links"]) == 2
        # a result without the key draws no panel
        assert page.evaluate("renderInsight(null)") is None and page.evaluate("renderInsight(undefined, 'x')") is None
        page.evaluate("showResults({report_path: 'x/r.md', status: {process: 'completed'}}, 'job-n', true)")
        assert page.locator("#resultOverview #insightResult").count() == 0
        assert page.locator("#insightSlot").count() == 0
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


def test_the_info_texts(ui_server):  # noqa: F811
    pw, browser = _browser()
    try:
        page, errors, _ = _open(browser, ui_server)
        _mode(page, "simple")
        page.click("#insightBox button.info[data-info=skill_insight]")
        page.wait_for_function("!document.getElementById('infoPop').hidden", timeout=WAIT_MS)
        assert page.inner_text("#infoPop .ttl") == "skill insight（考察）"
        lines = page.locator("#infoPop li").all_inner_texts()
        assert len(lines) == 11
        assert lines[0].startswith("本文とは別に「考察」の章を加えます。")
        assert "上位の最大 5 件だけを1回ずつ検索して確かめ" in lines[1]
        assert "増えるもの: LLM 最大 11 回（saving は 6 回）、検索 最大 5 回。" in lines[5]
        assert lines[9] == "記録: insight_<セッション>.json（式・仮説・確認結果）と insight_<セッション>.md（作業ログ）。"
        assert lines[10] == "使えない場合: 外部の調査エンジン、検証のみ。このときは表示されず、送信もされません。"
        page.keyboard.press("Escape")
        assert page.evaluate("INFO.vlm.lines.length") == 6
        assert page.evaluate("INFO.vlm.lines[3]").startswith("画像から読み取った値は事実として扱いません。")
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


def _open_settings(page):
    page.click("#settingsBtn")
    page.wait_for_function("document.getElementById('settingsModal').style.display === 'flex'", timeout=WAIT_MS)


def test_the_vlm_settings(ui_server):  # noqa: F811
    pw, browser = _browser()
    try:
        page, errors, sent = _open(browser, ui_server)
        page.fill("#query", "全固体電池の市場動向")
        _open_settings(page)
        assert page.is_visible("#set_vlm_model") and page.input_value("#set_vlm_model") == ""
        for select in ("#set_vlm_image_check", "#set_vlm_chart_read"):
            assert page.is_disabled(select) and page.input_value(select) == "off"
        # the ⓘ opens inside the dialog
        page.click("#vlmBlock button.info[data-info=vlm]")
        page.wait_for_function("!document.getElementById('infoPop').hidden", timeout=WAIT_MS)
        assert page.inner_text("#infoPop .ttl") == "画像を読むモデル（VLM）"
        assert page.locator("#infoPop li").count() == 6
        page.keyboard.press("Escape")                                  # closes the popover only
        page.wait_for_function("document.getElementById('infoPop').hidden", timeout=WAIT_MS)
        assert page.is_visible("#settingsModal")
        page.fill("#set_vlm_model", "qwen2.5vl:7b")
        assert not page.is_disabled("#set_vlm_image_check") and not page.is_disabled("#set_vlm_chart_read")
        # a model without a use sends nothing
        assert not any(k.startswith("vlm_") for k in page.evaluate("settingsParams()"))
        page.select_option("#set_vlm_image_check", "auto")
        params = page.evaluate("settingsParams()")
        assert {k: v for k, v in params.items() if k.startswith("vlm_")} == {
            "vlm_model": "qwen2.5vl:7b", "vlm_image_check": "auto"}
        page.fill("#set_vlm_url", "http://127.0.0.1:11434")
        page.select_option("#set_vlm_chart_read", "on")
        params = page.evaluate("settingsParams()")
        assert {k: v for k, v in params.items() if k.startswith("vlm_")} == {
            "vlm_model": "qwen2.5vl:7b", "vlm_base_url": "http://127.0.0.1:11434",
            "vlm_image_check": "auto", "vlm_chart_read": "on"}
        page.click("#settingsSaveBtn")
        for mode in ("pro", "simple"):
            _mode(page, mode)
            body = _start(page, sent)
            assert body["vlm_model"] == "qwen2.5vl:7b" and body["vlm_chart_read"] == "on", mode
        # emptied again: the uses are disabled, nothing is sent
        _open_settings(page)
        page.fill("#set_vlm_model", "")
        assert page.is_disabled("#set_vlm_image_check")
        page.click("#settingsSaveBtn")
        body = _start(page, sent)
        assert not any(k.startswith("vlm_") for k in body)
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


def test_the_bench_button(ui_server):  # noqa: F811
    pw, browser = _browser()
    try:
        page, errors, _ = _open(browser, ui_server)
        posts, gets = [], []
        state = {"busy": False}

        def bench(route):
            request = route.request
            if request.method == "POST":
                posts.append(json.loads(request.post_data))
                if state["busy"]:
                    route.fulfill(status=409, content_type="application/json",
                                  body=json.dumps({"error": "busy", "state": "running"}))
                else:
                    route.fulfill(status=202, content_type="application/json",
                                  body=json.dumps({"state": "running", "progress": "0/25"}))
                return
            gets.append(request.url)
            if len(gets) == 1:
                answer = {"state": "running", "progress": "8/25", "result": None, "profile": None}
            else:
                answer = {"state": "done", "progress": "25/25", "profile": None,
                          "result": {"grade": {"image_check": "ok", "chart_read": "A", "veto_classes": ["logo"]},
                                     "summary": "<b>総合</b> " + XSS, "markdown": "# x"}}
            route.fulfill(status=200, content_type="application/json", body=json.dumps(answer))
        page.route("**/api/vlm-bench**", bench)
        _open_settings(page)
        page.click("#vlmBenchBtn")                                     # no model: nothing is sent
        assert "名前を入力してください" in page.inner_text("#vlmBenchStatus") and posts == []
        page.fill("#set_local_url", "http://127.0.0.1:11434")
        page.fill("#set_vlm_model", "qwen2.5vl:7b")
        page.click("#vlmBenchBtn")
        page.wait_for_function("document.getElementById('vlmBenchStatus').textContent.startsWith('測定しました')",
                               timeout=WAIT_MS)
        assert posts == [{"vlm_model": "qwen2.5vl:7b", "set": "full", "vlm_base_url": "http://127.0.0.1:11434",
                          "local_backend": page.input_value("#set_local_backend")}]
        assert all("model=qwen2.5vl%3A7b" in url and "base_url=http%3A%2F%2F127.0.0.1%3A11434" in url for url in gets)
        assert page.inner_text("#vlmBenchStatus") == "測定しました: Web 画像の選別: 使える・グラフの読み取り: 評価 A"
        assert page.inner_text("#vlmBenchResult") == "<b>総合</b> " + XSS
        assert page.locator("#vlmBenchResult b, #vlmBenchResult img").count() == 0
        assert not page.is_disabled("#vlmBenchBtn")
        # another measurement is running
        state["busy"] = True
        page.fill("#set_vlm_url", "http://10.0.0.5:11434")
        page.click("#vlmBenchBtn")
        page.wait_for_function("document.getElementById('vlmBenchStatus').textContent.includes('ほかの測定が実行中')",
                               timeout=WAIT_MS)
        assert posts[-1]["vlm_base_url"] == "http://10.0.0.5:11434"
        assert not any(re.search(r"path|dir|images|folder", k) for body in posts for k in body)
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()
