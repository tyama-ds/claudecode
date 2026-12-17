"""
Web UI: the 芋づる式 (imozuru) option.
- the request parameter `imozuru` maps to create_config (a boolean)
- the simple mode keeps the user's choice through apply_recommended; it is
  never one of the recommended settings (so auto-research does not send it)
- the page: ONE checkbox shared by both modes (no data-pro), hidden and not
  sent without Web search / with an external engine / in 検証のみ; restored
  by 条件を複製; a badge on the history line; the result panel, with every
  string escaped; the files open through the existing output-file route

No job ever runs here: the job manager's launch is a no-op, and nothing
talks to an LLM server or the Web.
"""

import json
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from deep_research_tool.presets import (RECOMMENDED, SIMPLE_INPUT_KEYS, apply_recommended,
                                        presets_payload, recommended_params)
from deep_research_tool.tests.test_webui_modes import NoRunManager, _post
from deep_research_tool.tests.test_webui_state import _browser, _load, _url
from deep_research_tool.webui import server as srv
from deep_research_tool.webui.server import (FieldError, JobManager, ResearchJob, WebUIHandler,
                                             build_config_kwargs, resolve_ui_mode)

INDEX = Path(srv.STATIC_DIR) / "index.html"
LABEL = "imozuru"                                  # the entry of the skill group
NAMED = "skill imozuru"                            # how the summary / history / result name it


@pytest.fixture
def no_keys(monkeypatch):
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LOCAL_LLM_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


def _serve(tmp_path):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), WebUIHandler)
    httpd.job_manager = NoRunManager(output_dir=str(tmp_path))
    httpd.output_dir = str(tmp_path)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


@pytest.fixture
def ui_server(tmp_path, no_keys):
    httpd = _serve(tmp_path)
    yield httpd
    httpd.shutdown()
    httpd.server_close()


# ---------------------------------------------------------------------------
# the request parameter
# ---------------------------------------------------------------------------

class TestParameter:
    @pytest.mark.parametrize("value, expected", [
        (True, True), (False, False), ("true", True), ("on", True), ("1", True),
        ("false", False), ("off", False), (1, True), (0, False)])
    def test_it_maps_to_a_boolean(self, value, expected):
        out = build_config_kwargs({"imozuru": value})
        assert out == {"imozuru": expected} and isinstance(out["imozuru"], bool)

    def test_unset_means_the_config_default(self):
        assert "imozuru" not in build_config_kwargs({"query": "x"})
        assert "imozuru" not in build_config_kwargs({"imozuru": ""})
        assert "imozuru" not in build_config_kwargs({"imozuru": None})

    def test_anything_else_is_refused_with_the_field(self):
        with pytest.raises(FieldError) as e:
            build_config_kwargs({"imozuru": "maybe"})
        assert e.value.field == "imozuru"

    def test_no_path_or_bound_comes_from_a_request(self):
        # the request carries the switch only: no folder, no numeric bound
        out = build_config_kwargs({"imozuru": True, "imozuru_folder": "/etc", "imozuru_max_sources": 999,
                                   "imozuru_max_rounds": 99, "imozuru_max_seconds": 99999})
        assert out == {"imozuru": True}

    def test_the_config_accepts_it(self):
        from deep_research_tool.config import create_config
        try:
            config = create_config(openai_api_key="k", **build_config_kwargs({"imozuru": "true"}))
        except TypeError as e:                       # the config field is wired separately
            pytest.skip(f"create_config has no imozuru yet: {e}")
        assert config.research.imozuru is True


# ---------------------------------------------------------------------------
# the simple mode / the recommended settings
# ---------------------------------------------------------------------------

class TestRecommended:
    def test_the_choice_survives_the_recommended_settings(self):
        out = apply_recommended({"query": "x", "provider": "openai", "imozuru": True,
                                 "verification_profile": "strict"})
        assert out["imozuru"] is True and out["use_recommended"] is True
        assert out["verification_profile"] == "balanced"          # the rest is still replaced
        assert "imozuru" not in apply_recommended({"query": "x"})
        assert apply_recommended({"query": "x", "imozuru": False})["imozuru"] is False

    def test_it_is_not_a_recommended_setting(self):
        assert "imozuru" in SIMPLE_INPUT_KEYS
        for provider in ("openai", "anthropic", "local"):
            for source in ("web", "local", "hybrid", "urls", "urls_web"):
                assert "imozuru" not in recommended_params(provider, source)
        assert all("imozuru" not in rec for rec in RECOMMENDED.values())
        payload = presets_payload()
        assert "imozuru" in payload["simple_keys"]
        assert all("imozuru" not in p for p in payload["recommended_params"].values())

    def test_an_auto_research_request_does_not_carry_it(self):
        # what auto_research sends: the connection + the theme + use_recommended
        params, error = resolve_ui_mode({"provider": "openai", "openai_api_key": "k", "query": "テーマ",
                                         "use_recommended": True, "source_mode": "web",
                                         "output_format": "docx"})
        assert error is None and "imozuru" not in params
        assert "imozuru" not in build_config_kwargs(params)

    def test_a_simple_request_starts_with_it(self, ui_server):
        status, _ = _post(ui_server, "/api/research", {"query": "A", "use_recommended": True,
                                                        "provider": "openai", "openai_api_key": "k",
                                                        "imozuru": True})
        assert status == 202
        launched = ui_server.job_manager.launched[-1]
        assert launched["imozuru"] is True and launched["ui_mode"] == "simple"
        assert build_config_kwargs(launched)["imozuru"] is True
        status, _ = _post(ui_server, "/api/research", {"query": "B", "use_recommended": True,
                                                        "provider": "openai", "openai_api_key": "k"})
        assert status == 202 and "imozuru" not in ui_server.job_manager.launched[-1]

    def test_a_bad_value_never_starts_a_job(self, ui_server):
        status, body = _post(ui_server, "/api/research", {"query": "A", "provider": "openai",
                                                           "openai_api_key": "k", "imozuru": "maybe"})
        assert status == 400 and body.get("field") == "imozuru"
        assert ui_server.job_manager.launched == []


# ---------------------------------------------------------------------------
# the result and the files
# ---------------------------------------------------------------------------

SUMMARY = {"stop_reason": "調査の論点の全部に原文の場所が付いた", "rounds": 2, "searches": 14, "fetches": 9,
           "llm_calls": 4, "sources": 7, "points_located": 4, "points_total": 4}


def _imozuru_folder(tmp_path, job_id="job-i", session="s1"):
    folder = tmp_path / job_id / f"imozuru_{session}"
    (folder / "sources").mkdir(parents=True)
    for name in ("map.md", "locations.md", "log.md"):
        (folder / name).write_text(f"# {name}\n芋づる式\n", encoding="utf-8")
    (folder / "sources" / "001-example-com.md").write_text("原文\n", encoding="utf-8")
    return folder


def _status(httpd, path):
    try:
        with urllib.request.urlopen(_url(httpd, path), timeout=10) as res:
            return res.status, res.headers.get("Content-Type", ""), res.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), e.read()


class TestResult:
    def test_the_summary_reaches_the_job_result(self):
        job = ResearchJob("job-r", "q", {"imozuru": True})
        JobManager._finish_from_result(job, {"output_dir": "out"}, {
            "report_path": "out/r.docx", "session_id": "s1",
            "imozuru": dict(SUMMARY, folder="out/imozuru_s1")}, srv_warnings())
        assert job.result["imozuru"]["folder"] == "out/imozuru_s1"
        assert job.result["imozuru"]["points_located"] == 4
        plain = ResearchJob("job-n", "q", {})
        JobManager._finish_from_result(plain, {}, {"report_path": "out/r.docx"}, srv_warnings())
        assert "imozuru" not in plain.result                  # off: no key at all
        after_feedback = ResearchJob("job-f", "q", {})
        JobManager._finish_from_result(after_feedback, {}, {"report_path": "out/r.docx", "imozuru": None},
                                       srv_warnings())
        assert "imozuru" not in after_feedback.result
        assert "imozuru" not in json.dumps(after_feedback.to_dict() if hasattr(after_feedback, "to_dict")
                                           else after_feedback.result)

    def test_the_files_open_through_the_output_file_route(self, ui_server, tmp_path):
        folder = _imozuru_folder(tmp_path)
        for name in ("map.md", "locations.md", "log.md"):
            status, ctype, body = _status(
                ui_server, "/api/report-file?path=" + urllib.parse.quote(str(folder / name)))
            assert status == 200 and ctype.startswith("text/markdown"), (name, status, ctype)
            assert "芋づる式" in body.decode("utf-8")
        status, _, _ = _status(ui_server, "/api/report-file?path="
                               + urllib.parse.quote(str(folder / "sources" / "001-example-com.md")))
        assert status == 200

    def test_the_route_still_refuses_what_is_outside(self, ui_server, tmp_path):
        folder = _imozuru_folder(tmp_path)
        outside = tmp_path.parent / f"{tmp_path.name}-outside.md"
        outside.write_text("secret", encoding="utf-8")
        try:
            for raw in (str(outside), str(folder / ".." / ".." / ".." / outside.name),
                        str(folder), str(folder / "missing.md"), "/etc/passwd"):
                status, _, body = _status(ui_server, "/api/report-file?path=" + urllib.parse.quote(raw))
                assert status == 400 and b"secret" not in body, raw
        finally:
            outside.unlink()

    def test_there_is_no_route_of_its_own(self):
        source = Path(srv.__file__).read_text(encoding="utf-8")
        assert not re.search(r'["\']/api/[^"\']*imozuru', source)
        # the only uses: the parameter, its converter, the result key
        assert len(re.findall(r"imozuru", source)) <= 8


def srv_warnings():
    from deep_research_tool.utils.helpers import ResearchWarnings
    return ResearchWarnings.bind()


# ---------------------------------------------------------------------------
# the page (static)
# ---------------------------------------------------------------------------

def test_one_checkbox_shared_by_both_modes():
    """The checkbox is one entry of the `skill` group: the group is in the
    page, its rows come from the SKILLS list (one entry = one skill)."""
    html = INDEX.read_text(encoding="utf-8")
    assert not re.findall(r'<input[^>]*\bid="imozuru"[^>]*>', html)            # rendered, not written twice
    group = re.search(r'<div id="skillGroup"[^>]*>.*?</div>\s*</div>', html, re.S).group(0)
    assert "data-pro" not in group and "data-simple" not in group
    assert '<label id="skillLabel">skill</label>' in group and 'id="skillList"' in group
    skills = html[html.index("const SKILLS = ["):html.index("];", html.index("const SKILLS = ["))]
    assert len(re.findall(r"\{id: '", skills)) == 2                          # imozuru, insight
    assert "{id: 'imozuru', box: 'imozuruBox', label: 'imozuru', info: 'skill_imozuru'" in skills
    assert "desc: 'リンク・引用・著者をたどって原文を保存し、根拠に加える'" in skills
    # the long text is behind the ⓘ; the limits are named once
    assert 'id="imozuruHint"' not in html and "芋づる式（imozuru）で原文をたどる" not in html
    assert "const IMOZURU_LIMITS = {rounds: 3, pages: 12, llmCalls: 5, llmCallsPerSection: 2};" in html
    # before the simple-only output choices, i.e. in the block both modes show
    assert html.index('id="skillGroup"') < html.index('<div class="grid2" data-simple>')
    assert html.index('id="localDocsBox"') < html.index('id="skillGroup"')


# ---------------------------------------------------------------------------
# the page (browser)
# ---------------------------------------------------------------------------

def _capture_research(page):
    sent = []

    def research(route):
        sent.append(json.loads(route.request.post_data))
        route.fulfill(status=400, content_type="application/json",
                      body=json.dumps({"error": "stop here"}))
    page.route("**/api/research", research)
    return sent


def _source(page, value):
    # the radio sits inside its card: click it the way the card does
    page.evaluate("v => document.querySelector(`input[name=source_mode][value=${v}]`).click()", value)
    assert page.evaluate("radioValue('source_mode')") == value


def _start(page, sent):
    before = len(sent)
    page.wait_for_function("!document.getElementById('startBtn').disabled")
    page.click("#startBtn")
    for _ in range(50):                              # the request, then the page's own handling of it
        if len(sent) > before:
            break
        page.wait_for_timeout(100)
    page.wait_for_timeout(300)
    assert len(sent) == before + 1, "the start did not send exactly one request"
    return sent[-1]


def test_the_checkbox_is_shown_where_the_web_is_searched(ui_server):
    pw, browser = _browser()
    try:
        page, errors, _ = _load(browser, _url(ui_server, "/"), None)
        assert page.evaluate("uiMode") == "simple"
        for mode in ("simple", "pro"):
            page.click(f"#uiModeToggle [data-set-mode={mode}]")
            for source, shown in (("web", True), ("local", False), ("hybrid", True),
                                  ("urls", False), ("urls_web", True)):
                _source(page, source)
                assert page.is_visible("#imozuru") is shown, (mode, source)
                assert page.is_visible("#imozuruBox") is shown, (mode, source)
                # (the group stays: skill insight runs in every source mode)
                assert page.is_visible("#skillGroup"), (mode, source)
            _source(page, "web")
            assert not page.is_checked("#imozuru")
            assert page.inner_text("#imozuruBox label").strip() == LABEL
            assert page.inner_text("#skillLabel") == "skill"
            assert page.evaluate("document.getElementById('imozuruBox').contains(document.getElementById('imozuru'))"
                                 " && document.getElementById('skillGroup').contains(document.getElementById('imozuruBox'))")
        # pro: 検証のみ runs no research loop; an external engine researches by itself
        page.evaluate("() => { setRadio('run_mode', 'verify_only'); applyModeVisibility(); }")
        assert not page.is_visible("#imozuru")
        page.evaluate("() => { setRadio('run_mode', 'research_verify'); applyModeVisibility(); }")
        assert page.is_visible("#imozuru")
        assert page.evaluate("imozuruAvailable('web', 'gpt-researcher', 'research_verify')") is False
        assert page.evaluate("imozuruAvailable('urls_web', 'builtin', 'research_only')") is True
        # the simple mode ignores the pro form's hidden run mode
        page.evaluate("() => { setRadio('run_mode', 'verify_only'); }")
        page.click("#uiModeToggle [data-set-mode=simple]")
        assert page.is_visible("#imozuru")
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


def test_both_modes_send_the_choice(ui_server):
    pw, browser = _browser()
    try:
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        sent = _capture_research(page)
        page.goto(_url(ui_server, "/"), wait_until="networkidle")
        page.wait_for_timeout(500)
        page.fill("#query", "全固体電池の市場動向")

        # simple: off, on, and not sent where the box is hidden
        body = _start(page, sent)
        assert body["use_recommended"] is True and "imozuru" not in body      # off = not sent
        page.check("#imozuru")
        assert NAMED in page.inner_text("#summaryStrip")
        body = _start(page, sent)
        assert body["imozuru"] is True and body["use_recommended"] is True
        assert set(body) <= set(page.evaluate("PRESETS.simple_keys")) | {"use_recommended"}
        _source(page, "urls")
        page.fill("#source_urls", "https://www.example.go.jp/a")
        assert "imozuru" not in page.inner_text("#summaryStrip")
        assert "imozuru" not in _start(page, sent)
        _source(page, "urls_web")
        assert _start(page, sent)["imozuru"] is True

        # pro: the same box, still checked
        page.click("#uiModeToggle [data-set-mode=pro]")
        assert page.is_checked("#imozuru")
        _source(page, "web")
        assert NAMED in page.inner_text("#summaryStrip")
        body = _start(page, sent)
        assert body["imozuru"] is True and "use_recommended" not in body
        page.uncheck("#imozuru")
        assert "imozuru" not in page.inner_text("#summaryStrip")
        assert "imozuru" not in _start(page, sent)
        page.check("#imozuru")
        _source(page, "urls")
        assert "imozuru" not in page.inner_text("#summaryStrip")
        assert "imozuru" not in _start(page, sent)
        assert page.evaluate("""() => { setRadio('source_mode', 'web'); setRadio('run_mode', 'research_only');
            applyModeVisibility(); return collectParams().imozuru; }""") is True
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


def test_the_form_presets_keep_it(ui_server):
    pw, browser = _browser()
    try:
        page, errors, _ = _load(browser, _url(ui_server, "/"), None)
        page.click("#uiModeToggle [data-set-mode=pro]")
        page.check("#imozuru")
        snap = page.evaluate("formSnapshot()")
        assert snap["check"]["imozuru"] is True
        page.uncheck("#imozuru")
        page.evaluate("s => applySnapshot(s)", snap)
        assert page.is_checked("#imozuru")
        # シンプル → プロ fills the form with the recommended settings: the shared box stays
        page.click("#uiModeToggle [data-set-mode=simple]")
        page.click("#uiModeToggle [data-set-mode=pro]")
        assert page.is_checked("#imozuru")
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


XSS = '<img src=x onerror="window.__xss=1">'


def _ledger(tmp_path):
    folder = _imozuru_folder(tmp_path)
    result = {"report_path": str(tmp_path / "job-i" / "report.md"), "output_dir": str(tmp_path / "job-i"),
              "status": {"process": "completed", "verification": "skipped", "quality": "unverified"},
              "imozuru": dict(SUMMARY, folder=str(folder))}
    (tmp_path / "job-i" / "report.md").write_text("# report\n", encoding="utf-8")
    jobs = {
        "job-i": {"job_id": "job-i", "query": "芋づるの調査", "state": "completed", "started_at": 5.0,
                  "params_summary": {"ui_mode": "simple", "source_mode": "urls_web", "imozuru": True,
                                     "source_urls": ["https://www.example.go.jp/a"]},
                  "result": result},
        "job-p": {"job_id": "job-p", "query": "プロの芋づる", "state": "completed", "started_at": 4.0,
                  "params_summary": {"ui_mode": "pro", "source_mode": "web", "imozuru": True,
                                     "research_preset": "quick"}},
        "job-n": {"job_id": "job-n", "query": "ふつうの調査", "state": "completed", "started_at": 3.0,
                  "params_summary": {"ui_mode": "pro", "source_mode": "web", "imozuru": False}},
        "job-o": {"job_id": "job-o", "query": "以前の調査", "state": "completed", "started_at": 2.0,
                  "params_summary": {"ui_mode": "simple", "source_mode": "web"}},
        "job-s": {"job_id": "job-s", "query": "実行されなかった調査", "state": "completed", "started_at": 1.0,
                  "params_summary": {"ui_mode": "pro", "source_mode": "local", "imozuru": True},
                  "result": {"report_path": str(tmp_path / "job-i" / "report.md"),
                             "imozuru": {"skipped": "Webを使わない資料モードでは芋づる式は実行しません" + XSS}}},
    }
    (tmp_path / "jobs_ledger.json").write_text(json.dumps({"version": 1, "jobs": jobs}), encoding="utf-8")
    return folder


def _row(page, query):
    for row in page.query_selector_all("#historyList .hist-row"):
        if row.query_selector(".q").inner_text() == query:
            return row
    raise AssertionError(f"no history row: {query}")


def test_the_history_marks_the_runs_and_copies_the_choice(tmp_path, no_keys):
    _ledger(tmp_path)
    httpd = _serve(tmp_path)
    pw, browser = _browser()
    try:
        page, errors, _ = _load(browser, _url(httpd, "/#history"), None)
        badge = {q: _row(page, q).query_selector(".meta .mode-badge:text-is('skill imozuru')") is not None
                 for q in ("芋づるの調査", "プロの芋づる", "ふつうの調査", "以前の調査", "実行されなかった調査")}
        assert badge == {"芋づるの調査": True, "プロの芋づる": True, "ふつうの調査": False,
                         "以前の調査": False, "実行されなかった調査": False}

        # 条件を複製 in the simple mode
        assert page.evaluate("uiMode") == "simple"
        _row(page, "芋づるの調査").query_selector("button[data-act=dup]").click()
        page.wait_for_timeout(300)
        assert page.is_checked("#imozuru") and page.evaluate("radioValue('source_mode')") == "urls_web"
        assert page.evaluate("simpleParams().imozuru") is True
        # a run from before the option, or one without it, switches it off again
        page.evaluate("setView('history')")
        _row(page, "以前の調査").query_selector("button[data-act=dup]").click()
        page.wait_for_timeout(300)
        assert not page.is_checked("#imozuru")

        # 条件を複製 in the pro mode
        page.click("#uiModeToggle [data-set-mode=pro]")
        page.evaluate("setView('history')")
        _row(page, "プロの芋づる").query_selector("button[data-act=dup]").click()
        page.wait_for_timeout(300)
        assert page.is_checked("#imozuru") and page.evaluate("collectParams().imozuru") is True
        page.evaluate("setView('history')")
        _row(page, "ふつうの調査").query_selector("button[data-act=dup]").click()
        page.wait_for_timeout(300)
        assert not page.is_checked("#imozuru") and page.evaluate("'imozuru' in collectParams()") is False
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()
        httpd.shutdown()
        httpd.server_close()


def test_the_result_panel_shows_the_summary_and_the_files(tmp_path, no_keys):
    folder = _ledger(tmp_path)
    httpd = _serve(tmp_path)
    pw, browser = _browser()
    try:
        page, errors, _ = _load(browser, _url(httpd, "/#history"), None)
        _row(page, "芋づるの調査").query_selector("button[data-act=show]").click()
        page.wait_for_timeout(400)
        text = page.inner_text("#resultOverview")
        assert NAMED in text
        for part in ("止めた理由: 調査の論点の全部に原文の場所が付いた", "周回: 2 周", "保存した原文: 7 ページ",
                     "原文の場所が付いた論点: 4 / 4", "検索: 14 回", "ページ取得: 9 回", "LLM 呼び出し: 4 回",
                     "imozuru_s1/sources/"):
            assert part in text, part
        hrefs = page.eval_on_selector_all("#resultOverview .file-row a", "els => els.map(a => a.getAttribute('href'))")
        for name in ("map.md", "locations.md", "log.md"):
            url = "/api/report-file?path=" + urllib.parse.quote(str(folder / name), safe="")
            assert url in hrefs and url + "&download=1" in hrefs, (name, hrefs)
            assert _status(httpd, url)[0] == 200
        assert not any("imozuru" in h and not h.startswith("/api/report-file?path=") for h in hrefs)

        # a run that skipped it says why, with the text escaped
        page.evaluate("setView('history')")
        _row(page, "実行されなかった調査").query_selector("button[data-act=show]").click()
        page.wait_for_timeout(400)
        text = page.inner_text("#resultOverview")
        assert "実行しませんでした: Webを使わない資料モードでは芋づる式は実行しません<img" in text
        assert "止めた理由" not in text
        # a run without the option shows no panel at all
        assert page.evaluate("renderImozuru(null)") == "" and page.evaluate("renderImozuru(undefined, 'x')") == ""
        # ... and a result without the key draws the overview as before
        assert page.evaluate("""() => { showResults({report_path: 'x/r.md', status: {process: 'completed'}}, 'job-n', true);
            return document.getElementById('resultOverview').innerText.includes('芋づる式'); }""") is False
        assert page.evaluate("imozuruBadge({}, {})") == "" and page.evaluate("imozuruBadge(undefined, undefined)") == ""
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()
        httpd.shutdown()
        httpd.server_close()


def test_the_result_panel_escapes_what_the_run_reports(ui_server):
    pw, browser = _browser()
    try:
        page, errors, _ = _load(browser, _url(ui_server, "/"), None)
        made = page.evaluate("""(xss) => {
            const box = document.createElement('div');
            box.id = 'imozuruProbe';
            box.innerHTML = renderImozuru({stop_reason: xss, rounds: xss, searches: '3' + xss, fetches: {a: 1},
                llm_calls: null, sources: 2, points_located: xss, points_total: 5,
                folder: 'out/imozuru_"><script>window.__xss=2</script>' + xss}, xss)
              + imozuruBadge({imozuru: true}, {imozuru: {stop_reason: xss}});
            document.body.appendChild(box);
            return {html: box.innerHTML, text: box.innerText, imgs: box.querySelectorAll('img, script').length,
                    links: Array.from(box.querySelectorAll('a')).map(a => a.getAttribute('href'))};
        }""", XSS)
        page.wait_for_timeout(300)
        assert made["imgs"] == 0 and page.evaluate("window.__xss") is None
        assert "止めた理由: " + XSS in made["text"]
        assert "保存した原文: 2 ページ" in made["text"] and "原文の場所が付いた論点: 0 / 5" in made["text"]
        assert "周回" not in made["text"] and "検索:" not in made["text"]      # not numbers: left out
        assert all(h.startswith("/api/report-file?path=") and "<" not in h and '"' not in h
                   for h in made["links"]) and len(made["links"]) == 6
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()
