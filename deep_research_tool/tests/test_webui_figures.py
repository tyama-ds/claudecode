"""
Web UI: 図の配置 (figure_placement) and 図を先に決める (figure_first).
- 図の配置: ONE group of two cards (本文中 / ページ上部) shared by both
  modes, under 出力形式; always sent; for a format other than PDF / Word a
  one-line note says it is not used (the choice stays and is sent)
- 図を先に決める: three cards (自動 / 使う / 使わない) in the pro mode's
  詳細設定 next to the chart settings; sent for the built-in engine; greyed
  with the reason for an external engine and for 検証のみ (not sent there)
- both: kept by the form presets, restored by 条件を複製, named in the
  summary when not the default, explained behind an ⓘ

No job ever runs here (the research request is answered by the test, or
reaches a job manager whose launch is a no-op) and nothing talks to an LLM
server or the Web. Every wait is a wait on a condition.
"""

import re
from pathlib import Path

from deep_research_tool.config import FIGURE_FIRST_VALUES, FIGURE_PLACEMENTS
from deep_research_tool.tests.test_imozuru_webui import (_browser, no_keys, ui_server)  # noqa: F401
from deep_research_tool.tests.test_webui_info import _btn, _open_details, _wait_closed, _wait_open
from deep_research_tool.tests.test_webui_modes import _post
from deep_research_tool.tests.test_webui_scale import WAIT_MS, _mode, _open, _start
from deep_research_tool.webui import server as srv

INDEX = Path(srv.STATIC_DIR) / "index.html"
AUTO = Path(srv.STATIC_DIR) / "auto.html"

PLACEMENT_NOTE_HTML = "HTML ではこの設定は使われません（PDF・Word のみ）。"


def _set(page, name, value):
    """Choose a card the way a click on it does (works inside a closed section)."""
    page.evaluate("([n, v]) => document.querySelector(`input[name=${n}][value=${v}]`).click()", [name, value])
    assert page.evaluate("n => radioValue(n)", name) == value


def _radio(page, name):
    return page.evaluate("n => radioValue(n)", name)


# ---------------------------------------------------------------------------
# the page (static)
# ---------------------------------------------------------------------------

def test_the_placement_group_is_shared_by_both_modes_under_the_format():
    html = INDEX.read_text(encoding="utf-8")
    assert len(re.findall(r'id="figurePlacement"', html)) == 1
    block = html[html.index('<div id="figurePlacement"'):html.index('id="figurePlacementNote"')]
    assert "data-pro" not in block and "data-simple" not in block
    assert re.findall(r'<input type="radio" name="figure_placement" value="(\w+)"', block) == list(FIGURE_PLACEMENTS)
    text = re.sub(r"<[^>]+>|\s+|　", "", block)
    assert "図の配置" in text and "本文中" in text and "ページ上部" in text
    assert 'data-info="figure_placement"' in block
    assert 'aria-describedby="figurePlacementNote"' in block
    assert '<p class="hint" id="figurePlacementNote" aria-live="polite" style="display:none"></p>' in html
    # right under 出力形式: after both format controls, before the time preset
    assert (html.index('name="simple_output_format"') < html.index('id="output_format"')
            < html.index('id="figurePlacement"') < html.index('id="presetLabel"'))


def test_the_figure_first_group_is_a_pro_detail_next_to_the_chart_settings():
    html = INDEX.read_text(encoding="utf-8")
    assert len(re.findall(r'id="figureFirst"', html)) == 1
    start = html.index('<div id="figureFirst"')
    block = html[start:html.index('id="figureFirstNote"')]
    # inside the pro column's 詳細設定, after 図表を自動生成
    assert html.index('id="advancedSettings"') < html.index('id="auto_figures"') < start
    assert start < html.index('id="live_report_word"') < html.index('id="fermiCard"')
    cards = re.findall(r'name="figure_first" value="(\w+)"[^>]*>\s*<span class="t">([^<]+)</span>', block)
    assert cards == [("auto", "自動"), ("on", "使う"), ("off", "使わない")]
    assert [v for v, _ in cards] == list(FIGURE_FIRST_VALUES)
    assert 'data-info="figure_first"' in block
    assert 'aria-describedby="figureFirstNote"' in block
    assert '<p class="hint" id="figureFirstNote" aria-live="polite" style="display:none"></p>' in html


def test_the_explanations_are_behind_the_buttons():
    html = INDEX.read_text(encoding="utf-8")
    info = html[html.index("const INFO = {"):html.index("const infoPop = ")]
    placement = info[info.index("  figure_placement: {title: '図の配置'"):info.index("  figure_first: {")]
    for words in ("本文中（既定）", "ページ上部（PDF）", "次のページの上端", "半分の幅で横に並べます",
                  "ページ上部（Word）", "段落の直前", "HTML・Markdown: この設定は使われません"):
        assert words in placement, words
    first = info[info.index("  figure_first: {title: '図を先に決める'"):info.index("  deliverable: {")]
    for words in ("プログラム", "LLM が章ごとに選びます", "150 字以上", "「図N」", "付録：本文で使わなかった図",
                  "3〜5 個", "図 1 つ", "自動: レポートの規模が saving・neutral なら使い、pro なら使いません",
                  "外部の調査エンジンと検証のみでは無視されます"):
        assert words in first, words
    # no long text on the page itself
    markup = re.sub(r"<[^>]+>", "", html[html.index('id="viewNew"'):html.index('id="viewRun"')])
    for words in ("150 字", "付録：本文で使わなかった図", "半分の幅"):
        assert words not in markup, words


def test_the_presets_and_the_auto_page_carry_them():
    html = INDEX.read_text(encoding="utf-8")
    radios = html[html.index("const FORM_RADIOS = ["):html.index("];", html.index("const FORM_RADIOS = ["))]
    assert "'figure_first'" in radios and "'figure_placement'" in radios
    shared = html[html.index("const SHARED_FORM = "):html.index("};", html.index("const SHARED_FORM = "))]
    assert "'figure_placement'" in shared and "'figure_first'" not in shared
    auto = AUTO.read_text(encoding="utf-8")
    assert "drt_figure_placement" in auto and "conn.figure_placement" in auto
    assert "drt_figure_placement" in html
    assert "figure_first" not in auto                       # a pro item: the auto runs use the default


# ---------------------------------------------------------------------------
# the page (browser; skipped where Playwright / Chromium are missing)
# ---------------------------------------------------------------------------

def test_the_simple_mode_sends_the_placement(ui_server):
    pw, browser = _browser()
    try:
        page, errors, sent = _open(browser, ui_server)
        page.fill("#query", "全固体電池の市場動向")
        assert page.is_visible("#figurePlacement") and not page.is_visible("#figureFirst")
        assert _radio(page, "figure_placement") == "inline"
        # the default is sent too; 図を先に決める is a pro item (the server's default)
        body = _start(page, sent)
        assert body["figure_placement"] == "inline" and "figure_first" not in body
        assert body["use_recommended"] is True
        assert "図の配置" not in page.inner_text("#summaryStrip")
        # a click on the card
        page.click("label.mode-card:has(input[name=figure_placement][value=page_top])")
        assert _radio(page, "figure_placement") == "page_top"
        assert "図の配置 ページ上部" in page.inner_text("#summaryStrip")
        body = _start(page, sent)
        assert body["figure_placement"] == "page_top" and "figure_first" not in body
        assert set(body) <= set(page.evaluate("PRESETS.simple_keys")) | {"use_recommended"}
        # Word and PDF both use it: no note
        for fmt in ("docx", "pdf"):
            _set(page, "simple_output_format", fmt)
            assert not page.is_visible("#figurePlacementNote")
        # the summary keeps to two lines with the extra item
        lines = page.evaluate("""() => [...document.querySelectorAll('#summaryStrip .simple-rec > span')]
            .map(s => Math.round(s.getBoundingClientRect().height / parseFloat(getComputedStyle(s).lineHeight)))""")
        assert sum(lines) <= 2, lines
        # the server takes what the page sent
        status, data = _post(ui_server, "/api/research", dict(body, openai_api_key="sk-test"))
        assert status == 202, data
        assert ui_server.job_manager.launched[-1]["figure_placement"] == "page_top"
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


def test_the_pro_mode_sends_both(ui_server):
    pw, browser = _browser()
    try:
        page, errors, sent = _open(browser, ui_server)
        page.fill("#query", "全固体電池の市場動向")
        _mode(page, "pro")
        _open_details(page)
        assert page.is_visible("#figurePlacement") and page.is_visible("#figureFirst")
        # the defaults: sent as they are, and no summary row (a pro run looks as before)
        body = _start(page, sent)
        assert body["figure_first"] == "auto" and body["figure_placement"] == "inline"
        strip = page.inner_text("#summaryStrip")
        assert "図を先に決める" not in strip and "図の配置" not in strip
        for value, label in (("on", "使う"), ("off", "使わない")):
            _set(page, "figure_first", value)
            assert f"図を先に決める: {label}" in page.inner_text("#summaryStrip")
            assert _start(page, sent)["figure_first"] == value
        _set(page, "figure_placement", "page_top")
        page.select_option("#output_format", "pdf")
        assert "図の配置: ページ上部" in page.inner_text("#summaryStrip")
        body = _start(page, sent)
        assert body["figure_first"] == "off" and body["figure_placement"] == "page_top"
        assert body["output_format"] == "pdf"
        # a format that does not use it: one line says so; the choice stays and is sent
        page.select_option("#output_format", "html")
        assert page.is_visible("#figurePlacementNote")
        assert page.inner_text("#figurePlacementNote") == PLACEMENT_NOTE_HTML
        assert "図の配置" not in page.inner_text("#summaryStrip")
        assert _start(page, sent)["figure_placement"] == "page_top"
        page.select_option("#output_format", "markdown")
        assert page.inner_text("#figurePlacementNote").startswith("Markdown ではこの設定は使われません")
        page.select_option("#output_format", "docx")
        assert not page.is_visible("#figurePlacementNote")
        # the server takes what the page sent
        status, data = _post(ui_server, "/api/research", dict(body, openai_api_key="sk-test"))
        assert status == 202, data
        launched = ui_server.job_manager.launched[-1]
        assert launched["figure_first"] == "off" and launched["figure_placement"] == "page_top"
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


def test_the_form_presets_keep_them_and_a_mode_switch_keeps_the_placement(ui_server):
    pw, browser = _browser()
    try:
        page, errors, sent = _open(browser, ui_server)
        page.fill("#query", "全固体電池の市場動向")
        _mode(page, "pro")
        _set(page, "figure_first", "on")
        _set(page, "figure_placement", "page_top")
        # フォームの保存: the button asks for a name
        page.once("dialog", lambda d: d.accept("図の設定"))
        page.click("#formPresetSaveBtn")
        page.wait_for_function("[...document.getElementById('formPresetSelect').options].some(o => o.value === '図の設定')",
                               timeout=WAIT_MS)
        saved = page.evaluate("JSON.parse(localStorage.getItem('drt_form_presets'))['図の設定'].radio")
        assert saved["figure_first"] == "on" and saved["figure_placement"] == "page_top"
        _set(page, "figure_first", "off")
        _set(page, "figure_placement", "inline")
        page.select_option("#formPresetSelect", "")
        page.select_option("#formPresetSelect", "図の設定")
        page.wait_for_function("radioValue('figure_first') === 'on' && radioValue('figure_placement') === 'page_top'",
                               timeout=WAIT_MS)
        body = _start(page, sent)
        assert body["figure_first"] == "on" and body["figure_placement"] == "page_top"
        # シンプル → プロ refills the form with the recommended settings: the
        # placement is shared by both modes and stays; 図を先に決める starts at 自動
        _mode(page, "simple")
        assert _radio(page, "figure_placement") == "page_top"
        _mode(page, "pro")
        assert _radio(page, "figure_placement") == "page_top"
        assert _radio(page, "figure_first") == "auto"
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


def test_duplicating_a_run_restores_them(ui_server):
    pw, browser = _browser()
    try:
        page, errors, _ = _open(browser, ui_server)
        _mode(page, "pro")
        page.evaluate("p => applyParamsToForm(p, 'テーマ')",
                      {"figure_first": "off", "figure_placement": "page_top", "source_mode": "web"})
        assert _radio(page, "figure_first") == "off" and _radio(page, "figure_placement") == "page_top"
        assert page.evaluate("collectParams().figure_first") == "off"
        # not recorded (a run from before) / not a value = the defaults
        page.evaluate("p => applyParamsToForm(p, 'テーマ')", {"source_mode": "web"})
        assert _radio(page, "figure_first") == "auto" and _radio(page, "figure_placement") == "inline"
        _set(page, "figure_first", "on")
        page.evaluate("p => applyParamsToForm(p, 'テーマ')", {"figure_first": "maybe", "figure_placement": "../x"})
        assert _radio(page, "figure_first") == "auto" and _radio(page, "figure_placement") == "inline"
        page.evaluate("p => applyParamsToForm(p, 'テーマ')", {"figure_first": "constructor", "figure_placement": "ON"})
        assert _radio(page, "figure_first") == "auto" and _radio(page, "figure_placement") == "inline"
        page.evaluate("p => applyParamsToForm(p, 'テーマ')", {"figure_first": " ON ", "figure_placement": "Page_Top"})
        assert _radio(page, "figure_first") == "on" and _radio(page, "figure_placement") == "page_top"
        # the simple mode restores what it shows (図の配置)
        _mode(page, "simple")
        page.evaluate("p => applyParamsToSimple(p, 'テーマ')", {"figure_placement": "page_top", "source_mode": "web"})
        assert _radio(page, "figure_placement") == "page_top"
        assert page.evaluate("simpleParams().figure_placement") == "page_top"
        page.evaluate("p => applyParamsToSimple(p, 'テーマ')", {"source_mode": "web"})
        assert _radio(page, "figure_placement") == "inline"
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


def test_a_placement_chosen_by_hand_is_kept_for_the_auto_page(ui_server):
    pw, browser = _browser()
    try:
        page, errors, _ = _open(browser, ui_server)
        assert page.evaluate("localStorage.getItem('drt_figure_placement')") is None
        _set(page, "figure_placement", "page_top")
        assert page.evaluate("localStorage.getItem('drt_figure_placement')") == "page_top"
        page.reload(wait_until="networkidle")
        page.wait_for_function("typeof PRESETS !== 'undefined' && !!PRESETS && radioValue('figure_placement') === 'page_top'",
                               timeout=WAIT_MS)
        _set(page, "figure_placement", "inline")                  # the default is not stored
        assert page.evaluate("localStorage.getItem('drt_figure_placement')") is None
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


def test_figure_first_is_greyed_with_the_reason_for_an_external_engine_and_verify_only(ui_server):
    pw, browser = _browser()
    try:
        page, errors, _ = _open(browser, ui_server)
        _mode(page, "pro")
        _open_details(page)
        _set(page, "figure_first", "on")
        assert not page.is_visible("#figureFirstNote")
        assert page.evaluate("[...document.querySelectorAll('input[name=figure_first]')].every(i => !i.disabled)")
        # an external engine (a stand-in for the list the server sends)
        page.evaluate("""() => {
            const card = document.querySelector('#engineModes .mode-card').cloneNode(true);
            const input = card.querySelector('input'); input.value = 'ext-test'; input.checked = false;
            document.getElementById('engineModes').appendChild(card);
            engineById['ext-test'] = {id: 'ext-test', name: 'Ext <Engine>', external: true, available: true, flow: []};
            setRadio('research_engine', 'ext-test'); applyModeVisibility(); updateSummaryStrip(); }""")
        assert page.evaluate("radioValue('research_engine')") == "ext-test"
        assert page.is_visible("#figureFirstNote")
        assert page.inner_text("#figureFirstNote") == "Ext <Engine>ではこの設定は無視されます。"
        assert page.locator("#figureFirstNote b, #figureFirstNote img").count() == 0
        assert page.evaluate("""() => [...document.querySelectorAll('#figureFirstCards .mode-card')].every(c =>
            c.classList.contains('disabled') && c.querySelector('input').disabled && c.title.includes('無視されます'))""")
        assert page.get_attribute("#figureFirstCards", "aria-describedby") == "figureFirstNote"
        params = page.evaluate("collectParams()")
        assert "figure_first" not in params and params["figure_placement"] == "inline"
        assert "図を先に決める" not in page.inner_text("#summaryStrip")
        # 検証のみ
        page.evaluate("() => { setRadio('research_engine', 'builtin'); setRadio('run_mode', 'verify_only'); applyModeVisibility(); }")
        assert page.inner_text("#figureFirstNote") == "検証のみではこの設定は使われません。"
        assert page.evaluate("[...document.querySelectorAll('input[name=figure_first]')].every(i => i.disabled)")
        assert "figure_first" not in page.evaluate("collectParams()")
        # back to a research with the built-in loop: usable again, the choice kept
        page.evaluate("() => { setRadio('run_mode', 'research_verify'); applyModeVisibility(); }")
        assert not page.is_visible("#figureFirstNote")
        assert page.evaluate("[...document.querySelectorAll('input[name=figure_first]')].every(i => !i.disabled)")
        assert page.evaluate("collectParams().figure_first") == "on"
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


def test_the_info_buttons_open(ui_server):
    pw, browser = _browser()
    try:
        page, errors, _ = _open(browser, ui_server)
        # simple: 図の配置
        page.click(_btn("figure_placement"))
        _wait_open(page, "figure_placement")
        assert page.inner_text("#infoPop .ttl") == "図の配置"
        lines = page.locator("#infoPop li").all_inner_texts()
        assert [line.split(":")[0] for line in lines[:4]] == [
            "本文中（既定）", "ページ上部（PDF）", "ページ上部（Word）", "HTML・Markdown"]
        page.keyboard.press("Escape")
        _wait_closed(page)
        # pro: 図を先に決める (inside 詳細設定)
        _mode(page, "pro")
        _open_details(page)
        page.locator(_btn("figure_first")).scroll_into_view_if_needed()
        page.hover(_btn("figure_first"))
        _wait_open(page, "figure_first")
        assert page.inner_text("#infoPop .ttl") == "図を先に決める"
        text = page.inner_text("#infoPop")
        assert "付録：本文で使わなかった図" in text and "検証のみ" in text
        page.mouse.move(2, 2)
        _wait_closed(page)
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


# ---------------------------------------------------------------------------
# a feedback re-research from the simple mode
# ---------------------------------------------------------------------------

def test_a_simple_feedback_re_research_sends_the_shown_placement(ui_server):
    from deep_research_tool.tests.test_webui_scale import WAIT_MS
    pw, browser = _browser()
    try:
        page, errors, _sent = _open(browser, ui_server)
        sent = []

        def answer(route):
            sent.append(route.request.post_data_json)
            route.fulfill(status=400, content_type="application/json", body='{"error": "stop here"}')
        page.route("**/api/feedback", answer)
        page.click("label.mode-card:has(input[name=figure_placement][value=page_top])")
        page.evaluate("() => { resultJobId = 'job-a';"
                      " document.getElementById('feedback_text').value = '市場規模を補足'; }")
        with page.expect_response("**/api/feedback", timeout=WAIT_MS):
            page.evaluate("startFeedback()")
        page.wait_for_function(
            "document.getElementById('feedbackError').textContent.includes('stop here')", timeout=WAIT_MS)
        assert len(sent) == 1 and sent[0]["figure_placement"] == "page_top"
        assert "figure_first" not in sent[0]
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


def test_the_server_takes_the_placement_of_a_simple_feedback_request(ui_server, tmp_path):
    from deep_research_tool.config import create_config
    from deep_research_tool.tests.test_webui_scale import _ledger
    from deep_research_tool.webui.server import build_config_kwargs
    manager = _ledger(tmp_path, {"report_scale": "saving", "provider": "openai", "use_recommended": True,
                                 "ui_mode": "simple", "output_format": "pdf"})
    ui_server.job_manager = manager
    body = {"job_id": "job-a", "feedback": "市場規模を補足", "mode": "full", "openai_api_key": "sk-test",
            "use_recommended": True, "output_format": "pdf", "language": "ja", "provider": "openai",
            "figure_placement": "page_top"}
    status, data = _post(ui_server, "/api/feedback", body)
    assert status == 202, data
    launched = manager.launched[-1]
    assert launched["figure_placement"] == "page_top" and launched["feedback"]["mode"] == "full"
    assert create_config(**build_config_kwargs(launched)).report.figure_placement == "page_top"
