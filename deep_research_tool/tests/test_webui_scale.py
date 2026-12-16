"""
Web UI: レポートの規模 (report scale).
- the request parameter `report_scale` maps to create_config (one of
  saving / neutral / pro); the budgets map to integers
- the recommended settings: ローカルLLM = saving, クラウドAPI = neutral; a
  scale chosen in the simple mode survives them; the pro mode's default is
  pro
- the page: ONE group of three cards (id reportScale) shared by both modes,
  sent for the built-in engine only; the history line and the result panel
- a re-research inherits the scale of the original run; the 自動調査 runs
  take the scale of the page

No job ever runs here: the job manager's launch is a no-op, and nothing
talks to an LLM server or the Web.
"""

import json
import re
from pathlib import Path

import pytest

from deep_research_tool.presets import (PRO_REPORT_SCALE, REPORT_SCALES, SIMPLE_INPUT_KEYS,
                                        apply_recommended, presets_payload)
from deep_research_tool.tests.test_imozuru_webui import (_browser, _capture_research,
                                                         no_keys, srv_warnings, ui_server)  # noqa: F401
from deep_research_tool.tests.test_webui_modes import NoRunManager, _get, _post
from deep_research_tool.tests.test_webui_state import _url
from deep_research_tool.webui import server as srv
from deep_research_tool.webui.server import (FieldError, JobManager, ResearchJob,
                                             build_config_kwargs, resolve_ui_mode)

INDEX = Path(srv.STATIC_DIR) / "index.html"
AUTO = Path(srv.STATIC_DIR) / "auto.html"

SCALE_RESULT = {
    "scale": "saving", "body_budget_chars": 30000, "hard_max_body_chars": 36000,
    "time_budget_minutes": 40, "elapsed_minutes": 43.2, "time_exceeded": True,
    "time_exceeded_at": "section 5", "skipped_stages": ["evidence_enhancement"],
    "body_chars": 21000, "stop_reasons": {"quota": 4, "time": 2},
    "sections": [
        {"section": "1", "title": "市場<b>規模</b>", "quota": 45, "distinct_evidence": 50,
         "actual_chars": 5000, "stop_reason": "quota", "thin": False},
        {"section": "5", "title": "今後の見通し", "quota": 23, "distinct_evidence": 4,
         "actual_chars": 600, "stop_reason": "time", "thin": True}],
    "llm_calls": {"total": 31, "by_stage": {"plan": 1}},
}


# ---------------------------------------------------------------------------
# the request parameters
# ---------------------------------------------------------------------------

class TestParameter:
    @pytest.mark.parametrize("value, expected", [
        ("saving", "saving"), ("neutral", "neutral"), ("pro", "pro"), (" Neutral ", "neutral")])
    def test_the_scale_maps_to_its_name(self, value, expected):
        assert build_config_kwargs({"report_scale": value}) == {"report_scale": expected}

    def test_unset_means_the_config_default(self):
        assert "report_scale" not in build_config_kwargs({"query": "x"})
        assert "report_scale" not in build_config_kwargs({"report_scale": ""})
        assert "report_scale" not in build_config_kwargs({"report_scale": None})

    @pytest.mark.parametrize("value", ["huge", "1", True, "../pro"])
    def test_anything_else_is_refused_with_the_field(self, value):
        with pytest.raises(FieldError) as e:
            build_config_kwargs({"report_scale": value})
        assert e.value.field == "report_scale"

    def test_the_budgets_are_integers(self):
        out = build_config_kwargs({"report_scale": "saving", "scale_body_chars": "20000",
                                   "scale_time_budget_minutes": "25"})
        assert out == {"report_scale": "saving", "scale_body_chars": 20000,
                       "scale_time_budget_minutes": 25}
        with pytest.raises(FieldError):
            build_config_kwargs({"scale_body_chars": "many"})

    def test_the_config_accepts_them(self):
        from deep_research_tool.config import create_config
        config = create_config(openai_api_key="k", **build_config_kwargs(
            {"report_scale": "neutral", "scale_body_chars": 20000}))
        assert config.research.report_scale == "neutral"
        assert config.research.scale_body_chars == 20000
        with pytest.raises(ValueError):
            create_config(openai_api_key="k", **build_config_kwargs({"scale_body_chars": 5}))


# ---------------------------------------------------------------------------
# the recommended settings / the two modes
# ---------------------------------------------------------------------------

class TestRecommended:
    def test_the_payload_names_the_scales_and_the_defaults(self, ui_server):
        payload = _get(ui_server, "/api/presets")
        assert payload == json.loads(json.dumps(presets_payload()))
        assert set(payload["report_scales"]) == {"saving", "neutral", "pro"}
        assert payload["pro_report_scale"] == PRO_REPORT_SCALE == "pro"
        assert payload["recommended_params"]["local"]["report_scale"] == "saving"
        assert payload["recommended_params"]["openai"]["report_scale"] == "neutral"
        assert payload["recommended_params"]["anthropic"]["report_scale"] == "neutral"
        assert "report_scale" in payload["simple_keys"] and "report_scale" in SIMPLE_INPUT_KEYS

    def test_a_simple_run_gets_the_recommended_scale_or_the_chosen_one(self, ui_server):
        manager = ui_server.job_manager
        base = {"query": "全固体電池の市場動向", "use_recommended": True}
        assert _post(ui_server, "/api/research", dict(base, openai_api_key="sk-test"))[0] == 202
        assert manager.launched[-1]["report_scale"] == "neutral"
        assert _post(ui_server, "/api/research", dict(
            base, provider="local", local_base_url="http://127.0.0.1:11434"))[0] == 202
        assert manager.launched[-1]["report_scale"] == "saving"
        assert _post(ui_server, "/api/research", dict(
            base, openai_api_key="sk-test", report_scale="pro"))[0] == 202
        assert manager.launched[-1]["report_scale"] == "pro"
        # the rest of the recommended settings is still applied
        assert manager.launched[-1]["verification_profile"] == "balanced"

    def test_a_pro_run_keeps_what_it_sends(self, ui_server):
        manager = ui_server.job_manager
        assert _post(ui_server, "/api/research", {"query": "x" * 8, "openai_api_key": "sk-test"})[0] == 202
        assert "report_scale" not in manager.launched[-1]          # not sent = the config default (pro)
        assert _post(ui_server, "/api/research", {"query": "x" * 8, "openai_api_key": "sk-test",
                                                  "report_scale": "neutral"})[0] == 202
        assert manager.launched[-1]["report_scale"] == "neutral"

    def test_an_unknown_scale_is_refused_before_the_job_starts(self, ui_server):
        manager = ui_server.job_manager
        before = len(manager.launched)
        status, data = _post(ui_server, "/api/research", {"query": "x" * 8, "openai_api_key": "sk-test",
                                                          "report_scale": "huge"})
        assert status == 400 and data.get("field") == "report_scale"
        assert len(manager.launched) == before
        # the simple mode replaces an unknown value by the recommended one
        assert apply_recommended({"query": "x", "provider": "openai",
                                  "report_scale": "huge"})["report_scale"] == "neutral"

    def test_the_descriptions_are_the_ones_of_the_page(self):
        html = INDEX.read_text(encoding="utf-8")
        for key, info in REPORT_SCALES.items():
            assert info["label"] in html, key


# ---------------------------------------------------------------------------
# the result / the history
# ---------------------------------------------------------------------------

class TestResult:
    def test_the_ledger_reaches_the_job_result(self):
        job = ResearchJob("job-s", "q", {"report_scale": "saving"})
        JobManager._finish_from_result(job, {"output_dir": "out"}, {
            "report_path": "out/r.docx", "session_id": "s1", "scale": dict(SCALE_RESULT)}, srv_warnings())
        assert job.result["scale"]["scale"] == "saving"
        assert job.result["scale"]["stop_reasons"] == {"quota": 4, "time": 2}
        assert job.params_summary["report_scale"] == "saving"

    def test_a_pro_run_has_no_key(self):
        plain = ResearchJob("job-n", "q", {})
        JobManager._finish_from_result(plain, {}, {"report_path": "out/r.docx"}, srv_warnings())
        assert "scale" not in plain.result
        none = ResearchJob("job-m", "q", {})
        JobManager._finish_from_result(none, {}, {"report_path": "out/r.docx", "scale": None},
                                       srv_warnings())
        assert "scale" not in none.result

    def test_there_is_no_route_of_its_own(self):
        source = Path(srv.__file__).read_text(encoding="utf-8")
        assert not re.search(r'["\']/api/[^"\']*scale', source)


# ---------------------------------------------------------------------------
# inheritance: re-research and 自動調査
# ---------------------------------------------------------------------------

def _ledger(tmp_path, params_summary):
    session = tmp_path / "job-a" / "session_a.json"
    session.parent.mkdir(parents=True, exist_ok=True)
    session.write_text("{}", encoding="utf-8")
    (tmp_path / "jobs_ledger.json").write_text(json.dumps({"version": 1, "jobs": {"job-a": {
        "job_id": "job-a", "query": "元の調査", "state": "completed", "started_at": 1.0,
        "output_dir": str(session.parent), "params_summary": params_summary,
        "result": {"saved_artifacts": {"session": str(session)}}}}}), encoding="utf-8")
    return NoRunManager(output_dir=str(tmp_path))


class TestVerifyOnly:
    """検証のみ works on a report that exists: no scale may be injected."""

    def test_the_recommended_scale_never_reaches_a_verify_only_job(self, ui_server, tmp_path):
        manager = _ledger(tmp_path, {"provider": "openai"})          # a pro run
        ui_server.job_manager = manager
        for body in ({"use_recommended": True, "openai_api_key": "sk-test"},
                     {"use_recommended": True, "provider": "local",
                      "local_base_url": "http://127.0.0.1:11434"},
                     {"use_recommended": True, "openai_api_key": "sk-test", "report_scale": "saving"},
                     {"openai_api_key": "sk-test", "report_scale": "neutral", "scale_body_chars": 5000}):
            status, data = _post(ui_server, "/api/verify", dict(body, job_id="job-a"))
            assert status == 202, data
            p = manager.launched[-1]
            assert p["verify"] and "report_scale" not in p and "scale_body_chars" not in p, body
            assert "report_scale_chosen" not in p
            assert "report_scale" not in build_config_kwargs(p)       # = the config default: pro

    def test_the_scale_of_the_original_run_is_only_recorded(self, ui_server, tmp_path):
        manager = _ledger(tmp_path, {"provider": "openai", "report_scale": "neutral"})
        ui_server.job_manager = manager
        status, data = _post(ui_server, "/api/verify", {
            "job_id": "job-a", "use_recommended": True, "provider": "local",
            "local_base_url": "http://127.0.0.1:11434"})
        assert status == 202, data
        assert manager.launched[-1]["report_scale"] == "neutral"     # not the local "saving"


class TestChosenFlag:
    def test_only_a_scale_of_the_request_is_recorded_as_chosen(self):
        base = {"query": "x", "provider": "openai", "use_recommended": True}
        assert "report_scale_chosen" not in apply_recommended(dict(base))
        assert apply_recommended(dict(base, report_scale="pro"))["report_scale_chosen"] is True
        # the flag cannot be sent without a scale, nor with an unknown one
        assert "report_scale_chosen" not in apply_recommended(dict(base, report_scale_chosen=True))
        assert "report_scale_chosen" not in apply_recommended(
            dict(base, report_scale="huge", report_scale_chosen=True))
        assert "report_scale_chosen" not in build_config_kwargs(
            apply_recommended(dict(base, report_scale="neutral")))

    def test_an_inherited_scale_is_not_a_choice(self, ui_server, tmp_path):
        manager = _ledger(tmp_path, {"report_scale": "saving", "provider": "openai"})
        ui_server.job_manager = manager
        body = {"job_id": "job-a", "feedback": "市場規模を補足", "openai_api_key": "sk-test",
                "use_recommended": True}
        assert _post(ui_server, "/api/feedback", dict(body))[0] == 202
        p = manager.launched[-1]
        assert p["report_scale"] == "saving" and "report_scale_chosen" not in p
        assert _post(ui_server, "/api/feedback", dict(body, report_scale="neutral"))[0] == 202
        p = manager.launched[-1]
        assert p["report_scale"] == "neutral" and p["report_scale_chosen"] is True


class TestInheritance:
    FEEDBACK = {"job_id": "job-a", "feedback": "市場規模を補足", "openai_api_key": "sk-test"}

    def test_a_re_research_keeps_the_scale_of_the_original(self, ui_server, tmp_path):
        manager = _ledger(tmp_path, {"report_scale": "saving", "provider": "openai",
                                     "verification_profile": "strict"})
        ui_server.job_manager = manager
        # pro: with the rest of the original's settings
        assert _post(ui_server, "/api/feedback", dict(self.FEEDBACK))[0] == 202
        assert manager.launched[-1]["report_scale"] == "saving"
        assert manager.launched[-1]["verification_profile"] == "strict"
        # simple: nothing else of the original is taken, the scale is
        assert _post(ui_server, "/api/feedback", dict(self.FEEDBACK, use_recommended=True))[0] == 202
        p = manager.launched[-1]
        assert p["report_scale"] == "saving" and p["verification_profile"] == "balanced"
        # a scale chosen in this request wins
        assert _post(ui_server, "/api/feedback", dict(self.FEEDBACK, report_scale="neutral"))[0] == 202
        assert manager.launched[-1]["report_scale"] == "neutral"

    def test_a_pro_original_is_not_given_a_budget(self, ui_server, tmp_path):
        # recorded without a scale = a pro run: the simple mode must not
        # apply its recommended scale to the kept chapters
        manager = _ledger(tmp_path, {"provider": "openai"})
        ui_server.job_manager = manager
        assert _post(ui_server, "/api/feedback", dict(self.FEEDBACK, use_recommended=True))[0] == 202
        assert manager.launched[-1]["report_scale"] == "pro"
        assert _post(ui_server, "/api/feedback", dict(self.FEEDBACK))[0] == 202
        assert manager.launched[-1]["report_scale"] == "pro"

    def test_auto_research_runs_with_the_scale_of_the_page(self, tmp_path, monkeypatch):
        from deep_research_tool.tests.test_auto_research import (CONN, Manager, _auto,
                                                                 _wait)
        for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LOCAL_LLM_BASE_URL"):
            monkeypatch.delenv(name, raising=False)
        a, m, _, _ = _auto(tmp_path, Manager(tmp_path))
        a.add_theme("人が入れたテーマ: 鉄鋼業の脱炭素投資の動向")
        assert a.start(dict(CONN, report_scale="saving"), max_runs=1)["ok"] is True
        assert _wait(lambda: len(m.started) == 1)
        assert m.started[0]["report_scale"] == "saving" and m.started[0]["use_recommended"] is True
        m.finish_all()
        assert _wait(lambda: not a.running)
        # not given: the provider's recommended scale
        b, m2, _, _ = _auto(tmp_path / "b", Manager(tmp_path / "b"))
        b.add_theme("人が入れたテーマ: 風力発電の国内サプライチェーン")
        assert b.start(dict(CONN), max_runs=1)["ok"] is True
        assert _wait(lambda: len(m2.started) == 1)
        assert m2.started[0]["report_scale"] == "neutral"
        m2.finish_all()
        assert _wait(lambda: not b.running)

    def test_the_auto_request_takes_a_known_scale_only(self, ui_server, monkeypatch):
        seen = []

        class Auto:
            def start(self, conn, max_runs=None):
                seen.append(dict(conn))
                return {"ok": True, "max_runs": 1}

        monkeypatch.setattr(srv.WebUIHandler, "_auto", lambda self: Auto())
        body = {"provider": "openai", "openai_api_key": "sk-test", "max_runs": 1}
        _post(ui_server, "/api/auto/start", dict(body, report_scale="saving"))
        _post(ui_server, "/api/auto/start", dict(body, report_scale="huge"))
        _post(ui_server, "/api/auto/start", dict(body, scale_body_chars=5, output_dir="/etc"))
        assert [c.get("report_scale") for c in seen] == ["saving", None, None]
        assert all("scale_body_chars" not in c and "output_dir" not in c for c in seen)

    def test_the_auto_page_sends_the_remembered_scale(self):
        html = AUTO.read_text(encoding="utf-8")
        assert "drt_report_scale" in html and "conn.report_scale" in html
        assert "drt_report_scale" in INDEX.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# the page (static)
# ---------------------------------------------------------------------------

def test_one_group_of_three_cards_shared_by_both_modes():
    html = INDEX.read_text(encoding="utf-8")
    assert len(re.findall(r'id="reportScale"', html)) == 1
    block = html[html.index('<div id="reportScale"'):html.index('id="reportScaleEngineNote" aria-live')]
    assert "data-pro" not in block and "data-simple" not in block
    assert "レポートの規模" in block
    radios = re.findall(r'<input type="radio" name="report_scale" value="(\w+)"', block)
    assert radios == ["saving", "neutral", "pro"]
    text = re.sub(r"<[^>]+>|\s+|　", "", block)
    for words in ("saving約3万字・約40分で打ち切る", "neutral約3万字・根拠が出尽くすまで調べる",
                  "pro長文・長時間（従来どおり）"):
        assert words in text, words
    # the long explanation is behind the ⓘ of the heading (tests/test_webui_info.py);
    # only the reason the cards are greyed (an external engine) stays on the page
    assert 'id="reportScaleHint"' not in html
    assert 'data-info="scale"' in block
    assert '<p class="hint" id="reportScaleEngineNote" aria-live="polite" style="display:none"></p>' in html
    scale_info = html[html.index("  scale: {title: 'レポートの規模'"):html.index("  deliverable: {")]
    assert "内蔵の調査エンジンにだけ効きます" in scale_info


# ---------------------------------------------------------------------------
# the page (browser; skipped where Playwright / Chromium are missing)
# ---------------------------------------------------------------------------

def _open(browser, ui_server, init_script=None):
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    if init_script:
        page.add_init_script(init_script)
    page.set_default_timeout(WAIT_MS)
    page.set_default_navigation_timeout(WAIT_MS)
    sent = _capture_research(page)
    page.goto(_url(ui_server, "/"), wait_until="networkidle")
    # ready = the presets arrived and the cards show the mode's default
    page.wait_for_function(
        "typeof PRESETS !== 'undefined' && !!PRESETS && !!radioValue('report_scale')"
        " && !document.getElementById('startBtn').disabled", timeout=WAIT_MS)
    return page, errors, sent


WAIT_MS = 60000          # condition waits: generous, a loaded machine is slow


def _start(page, sent):
    """Press 開始 and return the one request it sent. Waits on what
    happens (the answer to the request, the button enabled again), never
    for a fixed time: under load a fixed wait is too short."""
    before = len(sent)
    page.wait_for_function("!document.getElementById('startBtn').disabled", timeout=WAIT_MS)
    with page.expect_response("**/api/research", timeout=WAIT_MS):
        page.click("#startBtn")
    # the page handled the answer: the error is shown, the button is back
    page.wait_for_function(
        "!document.getElementById('startBtn').disabled"
        " && document.getElementById('formError').textContent.includes('stop here')",
        timeout=WAIT_MS)
    assert len(sent) == before + 1, "the start did not send exactly one request"
    return sent[-1]


def _mode(page, mode):
    page.click(f"#uiModeToggle [data-set-mode={mode}]")
    page.wait_for_function("m => uiMode === m && document.body.dataset.uiMode === m", arg=mode,
                           timeout=WAIT_MS)


def _pick(page, value):
    page.evaluate("v => document.querySelector(`input[name=report_scale][value=${v}]`).click()", value)
    assert page.evaluate("radioValue('report_scale')") == value


def test_the_default_follows_the_mode_and_the_provider(ui_server):
    pw, browser = _browser()
    try:
        page, errors, sent = _open(browser, ui_server)
        assert page.evaluate("uiMode") == "simple"
        assert page.is_visible("#reportScale")
        want = page.evaluate("PRESETS.recommended_params[simpleProvider()].report_scale")
        assert want in ("neutral", "saving")
        assert page.evaluate("radioValue('report_scale')") == want
        assert page.evaluate("defaultReportScale.call(null)") == want
        # pro: pro, until the user chooses
        _mode(page, "pro")
        assert page.is_visible("#reportScale")
        assert page.evaluate("radioValue('report_scale')") == "pro"
        assert "規模" not in page.inner_text("#summaryStrip")      # pro looks as before
        _pick(page, "neutral")
        assert "規模: neutral" in page.inner_text("#summaryStrip")
        _mode(page, "simple")
        assert page.evaluate("radioValue('report_scale')") == want
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


def test_both_modes_send_the_scale(ui_server):
    pw, browser = _browser()
    try:
        page, errors, sent = _open(browser, ui_server)
        page.fill("#query", "全固体電池の市場動向")
        # simple, nothing chosen: not sent (the server uses the recommended scale)
        body = _start(page, sent)
        assert body["use_recommended"] is True and "report_scale" not in body
        # simple, chosen by hand: sent, and remembered for the 自動調査 page
        _pick(page, "saving")
        body = _start(page, sent)
        assert body["report_scale"] == "saving" and body["use_recommended"] is True
        assert set(body) <= set(page.evaluate("PRESETS.simple_keys")) | {"use_recommended"}
        assert page.evaluate("localStorage.getItem('drt_report_scale')") == "saving"
        assert "saving" in page.inner_text("#summaryStrip")
        # the choice survives a reload of the simple mode
        page.reload(wait_until="networkidle")
        page.wait_for_function("typeof PRESETS !== 'undefined' && !!PRESETS && scaleChosen === 'saving'"
                               " && radioValue('report_scale') === 'saving'", timeout=WAIT_MS)
        assert page.evaluate("radioValue('report_scale')") == "saving"
        page.fill("#query", "全固体電池の市場動向")
        # pro: the same cards, but a choice belongs to its mode — pro again
        _mode(page, "pro")
        assert page.evaluate("radioValue('report_scale')") == "pro"
        assert page.evaluate("scaleChosen") is None
        assert page.evaluate("localStorage.getItem('drt_report_scale')") is None
        body = _start(page, sent)
        assert body["report_scale"] == "pro" and "use_recommended" not in body
        _pick(page, "neutral")
        assert _start(page, sent)["report_scale"] == "neutral"
        assert page.evaluate("localStorage.getItem('drt_report_scale')") is None   # a pro choice is not kept
        # back in the simple mode: the recommended scale, nothing sent
        _mode(page, "simple")
        want = page.evaluate("PRESETS.recommended_params[simpleProvider()].report_scale")
        assert page.evaluate("radioValue('report_scale')") == want
        assert "report_scale" not in _start(page, sent)
        _mode(page, "pro")
        _pick(page, "neutral")
        # an external engine / 検証のみ: not sent
        assert page.evaluate("reportScaleAvailable('builtin', 'research_verify')") is True
        assert page.evaluate("reportScaleAvailable('gpt-researcher', 'research_verify')") is False
        assert page.evaluate("reportScaleAvailable('builtin', 'verify_only')") is False
        assert page.evaluate("""() => { setRadio('run_mode', 'verify_only'); applyModeVisibility();
            return collectParams().report_scale; }""") is None
        assert not page.is_visible("#reportScale")
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


def test_the_result_panel_and_the_history_show_the_scale(ui_server):
    pw, browser = _browser()
    try:
        page, errors, sent = _open(browser, ui_server)
        html = page.evaluate("sc => renderScale(sc)", SCALE_RESULT)
        assert 'id="scaleBox"' in html and "saving" in html
        assert "21,000字" in html and "30,000字" in html and "目安 40分" in html
        assert "時間の目安を超えました" in html and "今後の見通し" in html
        assert "必要な根拠数に到達" in html and "時間の目安を超えた" in html
        assert "<b>規模</b>" not in html and "&lt;b&gt;規模&lt;/b&gt;" not in html   # section 1 is not listed
        assert "省いた処理" in html
        # every string is escaped
        evil = dict(SCALE_RESULT, sections=[dict(SCALE_RESULT["sections"][1], title="<img src=x onerror=1>")],
                    skipped_stages=["<script>1</script>"])
        html = page.evaluate("sc => renderScale(sc)", evil)
        assert "<img" not in html and "<script>" not in html
        # a pro run / no ledger: nothing
        assert page.evaluate("renderScale(null)") == ""
        assert page.evaluate("renderScale({scale: 'pro'})") == ""
        assert page.evaluate("sc => scaleCutText(sc)", SCALE_RESULT) == "時間で打ち切り 2章"
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


def test_duplicating_a_simple_run_does_not_turn_its_scale_into_a_choice(ui_server):
    """A simple run records the scale it resolved to. Duplicating it must
    not pin that scale: the cards keep following the recommendation, and
    the pro mode still starts at pro."""
    pw, browser = _browser()
    try:
        page, errors, sent = _open(browser, ui_server)
        want = page.evaluate("PRESETS.recommended_params[simpleProvider()].report_scale")
        other = "saving" if want == "neutral" else "neutral"
        # resolved by the server, not chosen
        page.evaluate("p => applyParamsToSimple(p, 'テーマ')",
                      {"report_scale": other, "source_mode": "web", "ui_mode": "simple"})
        assert page.evaluate("scaleChosen") is None
        assert page.evaluate("radioValue('report_scale')") == want
        _mode(page, "pro")
        assert page.evaluate("radioValue('report_scale')") == "pro"
        assert page.evaluate("collectParams().report_scale") == "pro"
        _mode(page, "simple")
        # chosen by hand in the original run: a choice again
        page.evaluate("p => applyParamsToSimple(p, 'テーマ')",
                      {"report_scale": other, "report_scale_chosen": True, "source_mode": "web"})
        assert page.evaluate("scaleChosen") == other
        assert page.evaluate("simpleParams().report_scale") == other
        # ... and still not carried into the other mode
        _mode(page, "pro")
        assert page.evaluate("scaleChosen") is None
        assert page.evaluate("radioValue('report_scale')") == "pro"
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


def test_a_pro_run_has_no_scale_row_anywhere(ui_server):
    pw, browser = _browser()
    try:
        page, errors, sent = _open(browser, ui_server)
        for ps in ({"research_preset": "standard"}, {"research_preset": "standard", "report_scale": "pro"}):
            assert "規模" not in page.evaluate("ps => historyParams(ps, {})", ps), ps
        assert "規模" in page.evaluate("ps => historyParams(ps, {})", {"report_scale": "neutral"})
        # a kept chapter of a resumed / revised run is not a thin one
        reused = dict(SCALE_RESULT, time_exceeded=False, stop_reasons={"reused": 1, "quota": 1}, sections=[
            {"section": "1", "title": "前回の章", "quota": 45, "distinct_evidence": 0, "actual_chars": 4000,
             "stop_reason": "reused", "thin": False, "reused": True},
            SCALE_RESULT["sections"][0]])
        html = page.evaluate("sc => renderScale(sc)", reused)
        assert "前回の調査の章をそのまま使用" in html and "根拠が少ない／打ち切った章" not in html
        assert page.evaluate("sc => scaleCutText(sc)", reused) == ""
        # simple summary: a chosen pro adds no 規模 chip
        page.evaluate("chooseReportScale('pro', true)")
        page.evaluate("updateSummaryStrip()")
        assert "規模 " not in page.inner_text("#summaryStrip").split("レポートの規模")[0]
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


# ---------------------------------------------------------------------------
# the names the scales had before (timesaver / full): accepted in requests
# and in what was recorded then, never written again
# ---------------------------------------------------------------------------

class TestOldNamesAreAliases:

    @pytest.mark.parametrize("old, new", [("timesaver", "saving"), ("full", "pro"), (" FULL ", "pro")])
    def test_a_request_with_an_old_name(self, old, new):
        assert build_config_kwargs({"report_scale": old}) == {"report_scale": new}

    def test_a_job_records_the_new_name(self, ui_server):
        manager = ui_server.job_manager
        assert _post(ui_server, "/api/research", {"query": "x" * 8, "openai_api_key": "sk-test",
                                                  "report_scale": "timesaver"})[0] == 202
        assert build_config_kwargs(manager.launched[-1])["report_scale"] == "saving"
        job = ResearchJob("job-x", "q", {"report_scale": "timesaver"})
        assert job.params_summary["report_scale"] == "saving"
        assert ResearchJob("job-y", "q", {"report_scale": "full"}).params_summary["report_scale"] == "pro"
        # a simple run that chose by the old name
        assert _post(ui_server, "/api/research", {
            "query": "全固体電池の市場動向", "use_recommended": True, "openai_api_key": "sk-test",
            "report_scale": "timesaver"})[0] == 202
        p = manager.launched[-1]
        assert p["report_scale"] == "saving" and p["report_scale_chosen"] is True

    def test_a_history_record_with_an_old_name_is_inherited_as_the_new_one(self, ui_server, tmp_path):
        manager = _ledger(tmp_path, {"report_scale": "timesaver", "provider": "openai"})
        ui_server.job_manager = manager
        for body in ({}, {"use_recommended": True}):
            assert _post(ui_server, "/api/feedback", dict(TestInheritance.FEEDBACK, **body))[0] == 202
            assert manager.launched[-1]["report_scale"] == "saving"
        assert _post(ui_server, "/api/verify", {"job_id": "job-a", "openai_api_key": "sk-test"})[0] == 202
        assert manager.launched[-1]["report_scale"] == "saving"
        full = _ledger(tmp_path / "f", {"report_scale": "full", "provider": "openai"})
        ui_server.job_manager = full
        assert _post(ui_server, "/api/feedback", dict(TestInheritance.FEEDBACK))[0] == 202
        assert full.launched[-1]["report_scale"] == "pro"
        assert _post(ui_server, "/api/verify", {"job_id": "job-a", "openai_api_key": "sk-test"})[0] == 202
        assert "report_scale" not in full.launched[-1]

    def test_the_payload_lists_the_aliases_and_the_pages_carry_no_old_label(self):
        payload = presets_payload()
        assert payload["report_scale_aliases"] == {"full": "pro", "timesaver": "saving"}
        assert {k: v["label"] for k, v in payload["report_scales"].items()} == {
            "saving": "saving", "neutral": "neutral", "pro": "pro"}
        for page in (INDEX, AUTO):
            text = page.read_text(encoding="utf-8")
            for word in ("時間節約", "ニュートラル", ">フル<", "'フル'"):
                assert word not in text, (page.name, word)
        assert "REPORT_SCALE_ALIASES = {timesaver: 'saving', full: 'pro'}" in INDEX.read_text(encoding="utf-8")
        assert "{timesaver: 'saving', full: 'pro'}" in AUTO.read_text(encoding="utf-8")


def test_the_page_reads_old_names_as_the_new_ones(ui_server):
    pw, browser = _browser()
    try:
        page, errors, sent = _open(browser, ui_server)
        # a saved result / a history line recorded under the old names
        html = page.evaluate("sc => renderScale(sc)", dict(SCALE_RESULT, scale="timesaver"))
        assert "規模: <b>saving</b>" in html and "timesaver" not in html
        assert page.evaluate("renderScale({scale: 'full'})") == ""
        line = page.evaluate("ps => historyParams(ps, {})", {"report_scale": "timesaver"})
        assert "saving" in line and "timesaver" not in line
        assert "規模" not in page.evaluate("ps => historyParams(ps, {})", {"report_scale": "full"})
        # duplicating such a run selects the renamed card
        page.evaluate("chooseReportScale('timesaver')")
        assert page.evaluate("radioValue('report_scale')") == "saving"
        page.evaluate("chooseReportScale('full')")
        assert page.evaluate("radioValue('report_scale')") == "pro"
        # the cards show the lowercase names
        titles = page.evaluate(
            "[...document.querySelectorAll('#reportScaleCards .mode-card .t')].map(e => e.textContent)")
        assert titles == ["saving", "neutral", "pro"]
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


def test_the_source_modes_have_one_name_everywhere():
    """使用する資料: English card titles; the same names in the summary
    strip / history labels; the values sent to the server are unchanged."""
    html = INDEX.read_text(encoding="utf-8")
    block = html[html.index('id="sourceModes"'):html.index('</div>', html.index('id="sourceModes"'))]
    cards = re.findall(r'name="source_mode" value="(\w+)"[^>]*>\s*<span class="t">([^<]+)</span>'
                       r'<span class="d">　([^<]+)</span>', block)
    assert cards == [
        ("web", "Web only", "Web を検索して集める"),
        ("local", "Your files only", "手元の資料だけを使う（Web にはアクセスしない）"),
        ("hybrid", "Web + your files", "手元の資料と Web の両方を使う"),
        ("urls", "Listed URLs only", "入力した URL のページだけを根拠にする（Web 検索なし）"),
        ("urls_web", "Listed URLs + Web", "入力した URL を優先し、足りない分だけ Web を検索する")]
    assert '<label id="sourceLabel">使用する資料</label>' in html
    assert ("source_mode: {web: 'Web only', local: 'Your files only', hybrid: 'Web + your files', "
            "urls: 'Listed URLs only', urls_web: 'Listed URLs + Web'}") in html
    for old in ("手元の資料のみ", "指定 URL のみ", "指定URLのみ", "指定URL重視", "指定 URL を重視"):
        assert old not in html, old
