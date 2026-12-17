"""
Figure first: the two settings and where they reach.

- ``figure_first``: auto | on | off (default auto: on for the report
  scales saving / neutral, off for pro); off whatever the setting with an
  external research engine, without the figure stage or with the legacy
  chart engine
- ``figure_placement``: inline | page_top (default inline)
- config validation, the fallback for recorded values, the CLI flags, the
  Web UI whitelist (expert mode refuses an unknown value, the simple mode
  drops it like the scale), the 自動調査 passthrough
- run_config: recorded only when the run plans its figures; a resumed
  run, a verify-only run and a revision (add / revise) follow the record,
  a run from scratch (full) keeps its own setting

No job runs against an LLM server or the Web.
"""

import json
from pathlib import Path

import pytest

from deep_research_tool.config import (DEFAULT_FIGURE_FIRST, DEFAULT_FIGURE_PLACEMENT,
                                       FIGURE_FIRST_VALUES, FIGURE_PLACEMENTS, create_config,
                                       figure_first_off_reason, figure_first_or_default,
                                       figure_placement_or_default, normalize_figure_first,
                                       normalize_figure_placement, resolve_figure_first)
from deep_research_tool.main import DeepResearchTool
from deep_research_tool.presets import (FIGURE_FIRST_AUTO, FIGURE_FIRST_OPTIONS,
                                        FIGURE_PLACEMENT_OPTIONS, SIMPLE_INPUT_KEYS,
                                        apply_recommended, presets_payload)
from deep_research_tool.revision import inherit_figure_first, parent_figure_plan
from deep_research_tool.tests.test_imozuru_webui import no_keys, ui_server  # noqa: F401
from deep_research_tool.tests.test_webui_modes import _post
from deep_research_tool.utils.helpers import ResearchWarnings
from deep_research_tool.webui import server as srv
from deep_research_tool.webui.server import FieldError, build_config_kwargs, resolve_ui_mode


def config(**kw):
    base = dict(provider="openai", openai_api_key="sk-test", auto_figures=True)
    base.update(kw)
    return create_config(**base)


def snapshot(cfg):
    tool = DeepResearchTool.__new__(DeepResearchTool)
    tool.config = cfg
    return tool._run_config_snapshot()


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

class TestConfig:

    def test_defaults(self):
        cfg = create_config(provider="openai", openai_api_key="sk-test")
        assert cfg.report.figure_first == DEFAULT_FIGURE_FIRST == "auto"
        assert cfg.report.figure_placement == DEFAULT_FIGURE_PLACEMENT == "inline"
        assert FIGURE_FIRST_VALUES == ("auto", "on", "off")
        assert FIGURE_PLACEMENTS == ("inline", "page_top")
        assert cfg.validate() == []

    @pytest.mark.parametrize("value, expected", [
        ("auto", "auto"), ("ON", "on"), (" off ", "off"), (True, "on"), (False, "off"),
        (None, "auto"), ("", "auto")])
    def test_figure_first_values(self, value, expected):
        assert normalize_figure_first(value) == expected
        assert config(figure_first=value).report.figure_first == expected

    @pytest.mark.parametrize("value, expected", [
        ("inline", "inline"), ("PAGE_TOP", "page_top"), (None, "inline"), ("", "inline")])
    def test_figure_placement_values(self, value, expected):
        assert normalize_figure_placement(value) == expected
        assert config(figure_placement=value).report.figure_placement == expected

    @pytest.mark.parametrize("kw", [
        {"figure_first": "maybe"}, {"figure_first": 1}, {"figure_first": "/etc/passwd"},
        {"figure_placement": "bottom"}, {"figure_placement": True}, {"figure_placement": "../x"}])
    def test_unknown_values_are_refused(self, kw):
        with pytest.raises(ValueError):
            config(**kw)

    def test_validate_reports_a_value_set_afterwards(self):
        cfg = config()
        cfg.report.figure_first = "sometimes"
        cfg.report.figure_placement = "left"
        errors = cfg.validate()
        assert any("figure_first must be" in e for e in errors)
        assert any("figure_placement must be" in e for e in errors)

    @pytest.mark.parametrize("value", ["maybe", 3, [], {"x": 1}, "page_top"])
    def test_a_recorded_value_falls_back_to_the_default(self, value):
        assert figure_first_or_default(value) == "auto"
        assert figure_first_or_default(value, "off") == "off"
        if value != "page_top":
            assert figure_placement_or_default(value) == "inline"
        assert figure_placement_or_default("page_top") == "page_top"


# ---------------------------------------------------------------------------
# resolution: auto per scale, and what turns it off
# ---------------------------------------------------------------------------

class TestResolution:

    @pytest.mark.parametrize("scale, setting, on, reason", [
        ("saving", "auto", True, None),
        ("neutral", "auto", True, None),
        ("pro", "auto", False, "scale"),
        ("pro", "on", True, None),
        ("saving", "on", True, None),
        ("saving", "off", False, "setting"),
        ("neutral", "off", False, "setting"),
        ("pro", "off", False, "setting"),
    ])
    def test_auto_follows_the_scale(self, scale, setting, on, reason):
        cfg = config(report_scale=scale, figure_first=setting)
        assert resolve_figure_first(cfg) is on
        assert figure_first_off_reason(cfg) == reason
        # the page's description of auto says the same
        assert FIGURE_FIRST_AUTO[scale] is resolve_figure_first(config(report_scale=scale))

    @pytest.mark.parametrize("setting", ["auto", "on"])
    def test_an_external_engine_turns_it_off(self, setting):
        cfg = config(report_scale="saving", figure_first=setting, research_engine="mock-fast",
                     source_mode="web")
        assert not resolve_figure_first(cfg)
        assert figure_first_off_reason(cfg) == "engine"
        assert "figure_first" not in snapshot(cfg)

    def test_no_figure_stage_or_the_legacy_chart_engine_turn_it_off(self):
        assert figure_first_off_reason(config(figure_first="on", auto_figures=False)) == "no_figures"
        cfg = config(figure_first="on")
        cfg.report.chart_engine = "legacy"
        assert figure_first_off_reason(cfg) == "chart_engine" and not resolve_figure_first(cfg)

    def test_an_external_engine_run_plans_nothing_and_says_why(self, tmp_path):
        from deep_research_tool.tests.test_e2e_pipeline import FakeLLM, FakeSearchClient
        from deep_research_tool.tests.test_finalization_integration import build_tool
        ResearchWarnings.reset()
        tool = build_tool(tmp_path, FakeLLM(), FakeSearchClient(), research_engine="mock-fast",
                          engine_options={"speed_factor": 0.01}, enable_verification=False,
                          figure_first="on", figure_placement="page_top")
        result = tool.run(query="炭素繊維市場")
        assert result["run_status"] == "completed" and result["research_engine"] == "mock-fast"
        assert tool.figure_first is None and "figure_first" not in result
        assert not (tmp_path / "reports" / "figures" / "figure_plan.json").exists()
        assert not list(tmp_path.glob("claims_*.json"))
        session = json.loads(Path(result["saved_artifacts"]["session"]).read_text(encoding="utf-8"))
        assert "figure_first" not in session["run_config"]
        notes = [w["message"] for w in result["warnings"] if w.get("source") == "FigureFirst"]
        assert notes == ["外部の調査エンジンでは「図を先に決める」は使えないため、本文のあとで図を作ります"]


# ---------------------------------------------------------------------------
# run_config and inheritance
# ---------------------------------------------------------------------------

class TestRecord:

    @pytest.mark.parametrize("kw, recorded", [
        ({"report_scale": "saving"}, {"figure_first": "on", "figure_placement": "inline"}),
        ({"report_scale": "neutral", "figure_placement": "page_top"},
         {"figure_first": "on", "figure_placement": "page_top"}),
        ({"report_scale": "pro", "figure_first": "on"}, {"figure_first": "on", "figure_placement": "inline"}),
        ({"report_scale": "pro"}, {}),
        ({"report_scale": "saving", "figure_first": "off", "figure_placement": "page_top"}, {}),
        ({"report_scale": "saving", "auto_figures": False}, {}),
    ])
    def test_recorded_only_when_the_run_plans_its_figures(self, kw, recorded):
        snap = snapshot(config(**kw))
        assert snap and {k: snap[k] for k in ("figure_first", "figure_placement") if k in snap} == recorded

    @pytest.mark.parametrize("mode", ["add", "revise"])
    def test_add_revise_resume_and_verify_follow_the_record(self, mode):
        # (a resumed run and a verify-only run use mode "add")
        cfg = config(report_scale="pro", figure_first="off")
        assert inherit_figure_first(cfg, {"figure_first": "on", "figure_placement": "page_top"}, mode)
        assert (cfg.report.figure_first, cfg.report.figure_placement) == ("on", "page_top")
        cfg = config(report_scale="saving", figure_first="auto", figure_placement="page_top")
        inherit_figure_first(cfg, {"report_scale": "saving"}, mode)       # recorded without a plan
        assert cfg.report.figure_first == "off" and not resolve_figure_first(cfg)
        cfg = config(report_scale="saving")
        inherit_figure_first(cfg, None, mode)                             # an external report file
        assert cfg.report.figure_first == "off"
        cfg = config()
        inherit_figure_first(cfg, {"figure_first": "on", "figure_placement": "sideways"}, mode)
        assert (cfg.report.figure_first, cfg.report.figure_placement) == ("on", "inline")

    def test_a_run_from_scratch_keeps_its_own_setting(self):
        cfg = config(report_scale="saving", figure_first="auto", figure_placement="page_top")
        assert not inherit_figure_first(cfg, {"figure_first": "on", "figure_placement": "inline"}, "full")
        assert (cfg.report.figure_first, cfg.report.figure_placement) == ("auto", "page_top")

    def test_a_parent_without_a_plan_gives_the_revision_none(self, tmp_path):
        from deep_research_tool.research.researcher import ResearchSession
        parent = ResearchSession(session_id="abcd1234", query="炭素繊維の市場調査")
        session_path = tmp_path / "session_abcd1234.json"
        figures = tmp_path / "reports" / "figures"
        figures.mkdir(parents=True)
        parent.run_config = {"figure_first": "on"}
        assert parent_figure_plan(session_path, parent, ["1"]) is None         # no files
        (figures / "figure_plan.json").write_text(json.dumps({"session_id": "other"}), encoding="utf-8")
        (figures / "figure_registry.json").write_text("{}", encoding="utf-8")
        assert parent_figure_plan(session_path, parent, ["1"]) is None         # another run's plan
        (figures / "figure_plan.json").write_text(json.dumps({"session_id": "abcd1234"}), encoding="utf-8")
        taken = parent_figure_plan(session_path, parent, ["1"])
        assert taken["kept"] == ["1"] and taken["dir"] == figures and taken["registry"] == {}
        parent.run_config = {"report_scale": "saving"}                          # not planned
        assert parent_figure_plan(session_path, parent, ["1"]) is None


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


class TestCli:

    def test_defaults(self, monkeypatch, tmp_path):
        res, seen = _invoke(monkeypatch, tmp_path)
        assert res.exit_code == 0, res.output
        assert seen["figure_first"] == "auto" and seen["figure_placement"] == "inline"

    def test_the_flags_reach_the_config(self, monkeypatch, tmp_path):
        res, seen = _invoke(monkeypatch, tmp_path, "--auto-figures", "--report-scale", "pro",
                            "--figure-first", "ON", "--figure-placement", "page_top")
        assert res.exit_code == 0, res.output
        assert seen["figure_first"] == "on" and seen["figure_placement"] == "page_top"
        assert "Figure First" in res.output and "on -> on" in res.output and "page_top" in res.output

    def test_the_summary_says_why_it_is_off(self, monkeypatch, tmp_path):
        res, _seen = _invoke(monkeypatch, tmp_path, "--figure-first", "on")      # no --auto-figures
        assert res.exit_code == 0, res.output
        assert "on -> off" in res.output and "the figure stage is off" in res.output

    @pytest.mark.parametrize("args", [("--figure-first", "maybe"), ("--figure-placement", "bottom")])
    def test_bad_values_are_usage_errors(self, monkeypatch, tmp_path, args):
        res, seen = _invoke(monkeypatch, tmp_path, *args)
        assert res.exit_code == 2 and not seen

    def test_help_lists_the_options(self):
        from click.testing import CliRunner
        from deep_research_tool.cli import cli
        text = CliRunner().invoke(cli, ["research", "--help"]).output
        assert "--figure-first" in text and "--figure-placement" in text


# ---------------------------------------------------------------------------
# Web UI
# ---------------------------------------------------------------------------

class TestWebUI:

    @pytest.mark.parametrize("params, expected", [
        ({"figure_first": "on"}, {"figure_first": "on"}),
        ({"figure_first": " AUTO "}, {"figure_first": "auto"}),
        ({"figure_placement": "page_top"}, {"figure_placement": "page_top"}),
        ({"figure_first": "off", "figure_placement": "inline"},
         {"figure_first": "off", "figure_placement": "inline"}),
    ])
    def test_known_values_map_to_the_config(self, params, expected):
        assert build_config_kwargs(params) == expected
        create_config(provider="openai", openai_api_key="sk-test", **expected)
        # not given (None / absent) = the config default
        assert build_config_kwargs({k: None for k in params}) == {}

    @pytest.mark.parametrize("key, value", [
        ("figure_first", "maybe"), ("figure_first", True), ("figure_first", 1),
        ("figure_first", ["on"]), ("figure_first", "/etc/passwd"),
        ("figure_placement", "bottom"), ("figure_placement", 0), ("figure_placement", {"a": 1}),
        ("figure_placement", "C:\\x\\y.exe")])
    def test_anything_else_is_a_field_error(self, key, value):
        with pytest.raises(FieldError) as err:
            build_config_kwargs({key: value})
        assert err.value.field == key

    def test_the_payload_names_the_values(self):
        payload = presets_payload()
        assert set(payload["figure_first_options"]) == set(FIGURE_FIRST_VALUES) == set(FIGURE_FIRST_OPTIONS)
        assert set(payload["figure_placement_options"]) == set(FIGURE_PLACEMENTS) == set(FIGURE_PLACEMENT_OPTIONS)
        assert payload["default_figure_first"] == "auto" and payload["default_figure_placement"] == "inline"
        assert {"figure_first", "figure_placement"} <= SIMPLE_INPUT_KEYS

    def test_the_simple_mode_keeps_a_known_value_and_drops_the_rest(self):
        base = {"query": "x", "provider": "openai", "use_recommended": True}
        out = apply_recommended(dict(base, figure_first="ON", figure_placement="page_top"))
        assert out["figure_first"] == "on" and out["figure_placement"] == "page_top"
        out = apply_recommended(dict(base, figure_first="maybe", figure_placement=7))
        assert "figure_first" not in out and "figure_placement" not in out
        params, error = resolve_ui_mode(dict(base, openai_api_key="sk-test", figure_placement="bottom"))
        assert error is None and "figure_placement" not in params

    def test_a_research_request(self, ui_server):  # noqa: F811
        manager = ui_server.job_manager
        body = {"query": "全固体電池の市場動向", "openai_api_key": "sk-test"}
        status, data = _post(ui_server, "/api/research", dict(body, figure_first="on",
                                                             figure_placement="page_top"))
        assert status == 202, data
        assert manager.launched[-1]["figure_first"] == "on"
        assert manager.launched[-1]["figure_placement"] == "page_top"
        before = len(manager.launched)
        status, data = _post(ui_server, "/api/research", dict(body, figure_first="sometimes"))
        assert status == 400 and data.get("field") == "figure_first"
        status, data = _post(ui_server, "/api/research", dict(body, figure_placement="/tmp/x"))
        assert status == 400 and data.get("field") == "figure_placement"
        assert len(manager.launched) == before
        # the simple mode: the user's own choices survive the recommended settings
        status, data = _post(ui_server, "/api/research", dict(body, use_recommended=True,
                                                             figure_placement="page_top"))
        assert status == 202, data
        assert manager.launched[-1]["figure_placement"] == "page_top"

    def test_the_auto_request_takes_known_values_only(self, ui_server, monkeypatch):  # noqa: F811
        seen = []

        class Auto:
            def start(self, conn, max_runs=None):
                seen.append(dict(conn))
                return {"ok": True, "max_runs": 1}

        monkeypatch.setattr(srv.WebUIHandler, "_auto", lambda self: Auto())
        body = {"provider": "openai", "openai_api_key": "sk-test", "max_runs": 1}
        _post(ui_server, "/api/auto/start", dict(body, figure_placement="page_top", figure_first="off"))
        _post(ui_server, "/api/auto/start", dict(body, figure_placement="bottom", figure_first=True))
        assert [(c.get("figure_first"), c.get("figure_placement")) for c in seen] == \
            [("off", "page_top"), (None, None)]

    def test_auto_research_runs_with_the_placement_of_the_page(self, tmp_path, monkeypatch):
        from deep_research_tool.tests.test_auto_research import CONN, Manager, _auto, _wait
        for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LOCAL_LLM_BASE_URL"):
            monkeypatch.delenv(name, raising=False)
        a, m, _, _ = _auto(tmp_path, Manager(tmp_path))
        a.add_theme("人が入れたテーマ: 鉄鋼業の脱炭素投資の動向")
        assert a.start(dict(CONN, figure_placement="page_top"), max_runs=1)["ok"] is True
        assert _wait(lambda: len(m.started) == 1)
        assert m.started[0]["figure_placement"] == "page_top" and m.started[0]["use_recommended"] is True
        assert "figure_first" not in m.started[0]
        m.finish_all()
        assert _wait(lambda: not a.running)
