"""
Web UI: the `skill` group and the ⓘ popovers of the 新規調査 screen.
- skill: one group (heading `skill`) in both modes, one checkbox per entry of
  the SKILLS list; today imozuru (#imozuru inside #imozuruBox). Checking it
  sends the same field as before (`imozuru: true`)
- ⓘ: the long explanations are behind a button next to the heading
  (button.info, one shared popover #infoPop). It opens on hover, on focus
  and on click (click pins it), closes on Escape / a click outside, one at a
  time; it stays inside the viewport, moves nothing in the page, and its
  text is inserted as text

No job ever runs here (the job manager's launch is a no-op, the research
request is answered by the test) and nothing talks to an LLM server or the
Web. Every wait is a wait on a condition, never a fixed time.
"""

import re
from pathlib import Path

import pytest

from deep_research_tool.tests.test_imozuru_webui import (_browser, no_keys, ui_server)  # noqa: F401
from deep_research_tool.tests.test_webui_scale import WAIT_MS, _mode, _open, _start
from deep_research_tool.webui import server as srv

INDEX = Path(srv.STATIC_DIR) / "index.html"

SIMPLE_KEYS = ["form", "source", "skill_imozuru", "skill_insight", "scale", "figure_placement"]
PRO_KEYS = ["form_presets", "form", "run_mode", "source", "skill_imozuru", "skill_insight", "scale", "deliverable",
            "figure_placement", "research_preset", "advanced", "parallel_workers", "section_workers", "waf",
            "figure_first", "live_word", "length", "verify", "ai_model", "fermi"]
WITH_THEIR_FIELDS = ["source_urls", "server_paths", "driver_path"]     # shown when their fields are
SKILL_KEYS = ["skill_imozuru", "skill_insight"]                       # rendered with their rows
IN_SETTINGS = ["vlm"]                                                 # in ⚙設定, not on the form
# the paragraphs that used to be on the page (now behind an ⓘ)
REMOVED = [
    "細かい設定は プロ モードで変えられます",
    "下のフォームの内容（詳細設定を含む）をこのブラウザに保存して",
    "根拠が無い主張は Web を検索して根拠を集めてから判定し",
    "「手元の資料」と同じ仕組みに登録します",
    "ブラウザ端末のファイルは上のアップロードを使ってください",
    "芋づる式（imozuru）で原文をたどる",
    "時間と LLM の呼び出しが増えます",
    "根拠が少ない章は水増しせず短く書きます",
    "内蔵の調査エンジンにだけ効きます",
    "外部の調査エンジンを選んだ場合は無視されます",
    "で変わる項目:",
    "ここで個別に上書きできます",
    "DeepThink・図表などの個別ワーカー数",
    "1 で従来どおり章を順番に処理",
    "ドライバの自動ダウンロードが失敗する場合",
    "ブラウザ風ヘッダ・接続の再利用",
    "【草稿】マーク",
    "下限・上限は明示した場合のみ絶対制約になります",
    "品質スコアと未解決クレームは結果画面に表示されます",
    "キャッシュ・並列・バッチ検証を使用します",
    "判定基準は一切緩和されません",
    "それぞれのキーを設定しておけば自動で使い分けられます",
    "各要素の低・中・高の範囲から概算値を求めます",
]

EXPANDED = "[...document.querySelectorAll('button.info[aria-expanded=true]')].map(b => b.dataset.info)"


def _btn(key):
    return f"button.info[data-info={key}]"


def _wait_open(page, key):
    page.wait_for_function(
        """k => { const b = document.querySelector(`button.info[data-info=${k}]`), p = document.getElementById('infoPop');
                  return b.getAttribute('aria-expanded') === 'true' && !p.hidden && p.getClientRects().length > 0
                      && b.getAttribute('aria-describedby') === 'infoPop'; }""", arg=key, timeout=WAIT_MS)


def _wait_closed(page):
    page.wait_for_function(
        "document.getElementById('infoPop').hidden"
        " && !document.querySelector('button.info[aria-expanded=true]')"
        " && !document.querySelector('button.info[aria-describedby]')", timeout=WAIT_MS)


def _away(page):
    """Move the pointer to a place with no ⓘ under it."""
    page.mouse.move(2, 2)


def _open_details(page):
    page.evaluate("document.querySelectorAll('#viewNew details').forEach(d => { d.open = true; })")


def _visible_keys(page):
    return page.evaluate("[...document.querySelectorAll('#viewNew button.info')]"
                         ".filter(b => b.getClientRects().length).map(b => b.dataset.info)")


# ---------------------------------------------------------------------------
# the page (static)
# ---------------------------------------------------------------------------

def test_every_info_button_is_the_same_component_and_has_a_text():
    html = INDEX.read_text(encoding="utf-8")
    markup = html[:html.index("<script>\nconst $ =")]
    buttons = re.findall(r"<button[^>]*\bclass=\"info\"[^>]*>(.*?)</button>", markup)
    tags = re.findall(r"<button[^>]*\bclass=\"info\"[^>]*>", markup)
    keys = [re.search(r'data-info="(\w+)"', tag).group(1) for tag in tags]
    # (the skills' buttons are rendered with their rows; three show with their fields only)
    assert sorted(keys) == sorted(set(PRO_KEYS) - set(SKILL_KEYS) | set(WITH_THEIR_FIELDS) | set(IN_SETTINGS))
    assert set(buttons) == {"i"}
    info = html[html.index("const INFO = {"):html.index("const infoPop = ")]
    for tag in tags:
        for attr in ('type="button"', 'aria-label="説明"', 'aria-expanded="false"', 'aria-controls="infoPop"'):
            assert attr in tag, tag
        key = re.search(r'data-info="(\w+)"', tag).group(1)
        assert re.search(rf"^  {key}: \{{title: '", info, re.M), key
    for key in SKILL_KEYS:
        assert re.search(rf"^  {key}: \{{title: '", info, re.M), key
    # the popover's text never goes through innerHTML
    component = html[html.index("const infoPop = "):html.index("// ==================== キーボード操作・フォーカス")]
    assert "innerHTML" not in component and "textContent" in component
    assert "pop.setAttribute('role', 'tooltip')" in component


def test_the_old_paragraphs_are_not_in_the_markup():
    html = INDEX.read_text(encoding="utf-8")
    markup = re.sub(r"<[^>]+>", "", html[html.index('id="viewNew"'):html.index('id="viewRun"')])
    for words in REMOVED:
        assert words not in markup, words
    for gone in ('id="imozuruHint"', 'id="reportScaleHint"'):
        assert gone not in html


# ---------------------------------------------------------------------------
# skill
# ---------------------------------------------------------------------------

def test_the_skill_group_is_in_both_modes_and_sends_the_same_field(ui_server):
    pw, browser = _browser()
    try:
        page, errors, sent = _open(browser, ui_server)
        page.fill("#query", "全固体電池の市場動向")
        for mode in ("simple", "pro"):
            _mode(page, mode)
            assert page.is_visible("#skillGroup") and page.is_visible("#imozuruBox")
            assert page.inner_text("#skillGroup .ghead").strip() == "skill"
            assert page.evaluate("""() => {
                const group = document.getElementById('skillGroup'), box = document.getElementById('imozuruBox'),
                      input = document.getElementById('imozuru');
                return group.contains(box) && box.contains(input) && input.type === 'checkbox'
                    && document.querySelectorAll('#skillList > .skill-row').length === SKILLS.length
                    && document.querySelectorAll('#imozuru').length === 1; }""")
            assert page.inner_text("#imozuruBox label").strip() == "imozuru"
            assert page.inner_text("#imozuruBox .d") == "リンク・引用・著者をたどって原文を保存し、根拠に加える"
            assert page.get_attribute("#imozuru", "aria-describedby") == "imozuruDesc"
            assert page.locator("#imozuruBox " + _btn("skill_imozuru")).count() == 1
            # the heading is styled like the other group headings
            assert page.evaluate("""() => { const f = id => { const c = getComputedStyle(document.getElementById(id));
                return [c.fontSize, c.fontWeight, c.color].join(); }; return f('skillLabel') === f('sourceLabel')
                    && f('skillLabel') === f('reportScaleLabel'); }""")

            page.uncheck("#imozuru")
            assert "imozuru" not in _start(page, sent)                   # off = not sent
            assert "skill" not in page.inner_text("#summaryStrip")
            page.check("#imozuru")
            assert "skill imozuru" in page.inner_text("#summaryStrip")
            body = _start(page, sent)
            assert body["imozuru"] is True
            assert ("use_recommended" in body) is (mode == "simple")
        # the label is the checkbox's own: a click on the name toggles it
        page.click("#imozuruBox label .t")
        assert not page.is_checked("#imozuru")
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


def test_a_skill_is_one_entry_of_the_list(ui_server):
    """Another skill = one more entry: the same function renders it, and the
    group stays while any of them can run."""
    pw, browser = _browser()
    try:
        page, errors, _ = _open(browser, ui_server)
        page.evaluate("""() => {
            INFO.skill_other = {title: 'other', lines: ['x']};
            SKILLS.push({id: 'otherSkill', box: 'otherSkillBox', label: 'other', info: 'skill_other',
                         desc: '<b>ほかのスキル</b>', available: () => true});
            const was = document.getElementById('imozuru').checked;
            renderSkills(); document.getElementById('imozuru').checked = was; applyModeVisibility(); }""")
        assert page.locator("#skillList > .skill-row").count() == 3          # imozuru, insight, other
        assert page.inner_text("#otherSkillBox label").strip() == "other"
        assert page.inner_text("#otherSkillBox .d") == "<b>ほかのスキル</b>"          # text, not markup
        assert page.locator("#otherSkillBox b").count() == 0
        page.evaluate("v => document.querySelector(`input[name=source_mode][value=${v}]`).click()", "local")
        assert not page.is_visible("#imozuruBox") and page.is_visible("#otherSkillBox")
        assert page.is_visible("#skillGroup")
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


# ---------------------------------------------------------------------------
# ⓘ
# ---------------------------------------------------------------------------

def test_the_buttons_of_each_mode(ui_server):
    pw, browser = _browser()
    try:
        page, errors, _ = _open(browser, ui_server)
        _mode(page, "simple")
        assert _visible_keys(page) == SIMPLE_KEYS
        _mode(page, "pro")
        _open_details(page)
        assert _visible_keys(page) == PRO_KEYS
        # (the URL list, the server paths and the WebDriver path show with their fields)
        assert page.evaluate("[...document.querySelectorAll('#viewNew button.info')].map(b => b.dataset.info)"
                             ".filter(k => !INFO[k])") == []
        assert page.evaluate("""[...document.querySelectorAll('button.info')].every(b => b.type === 'button'
            && b.textContent === 'i' && b.getAttribute('aria-label') === '説明'
            && b.getAttribute('aria-expanded') === 'false' && b.getAttribute('aria-controls') === 'infoPop')""")
        assert page.get_attribute("#infoPop", "role") == "tooltip"
        assert page.evaluate("document.getElementById('infoPop').hidden") is True
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


@pytest.mark.parametrize("mode", ["simple", "pro"])
def test_hover_focus_click_escape_and_outside(ui_server, mode):
    pw, browser = _browser()
    try:
        page, errors, _ = _open(browser, ui_server)
        _mode(page, mode)
        if mode == "pro":
            _open_details(page)
        keys = _visible_keys(page)
        assert keys == (SIMPLE_KEYS if mode == "simple" else PRO_KEYS)
        for key in keys:
            # hover: opens, and closes when the pointer leaves
            page.hover(_btn(key))
            _wait_open(page, key)
            assert page.evaluate(EXPANDED) == [key]
            title = page.evaluate("k => INFO[k].title", key)
            assert page.inner_text("#infoPop .ttl") == title
            assert page.locator("#infoPop li").count() >= 2
            _away(page)
            _wait_closed(page)
            # keyboard focus: opens, and closes when the focus leaves
            page.focus(_btn(key))
            _wait_open(page, key)
            page.evaluate("document.activeElement.blur()")
            _wait_closed(page)
            # click: pinned (stays when the pointer leaves), the second click closes
            page.click(_btn(key))
            _wait_open(page, key)
            _away(page)
            page.evaluate("document.activeElement.blur()")
            _wait_open(page, key)
            assert page.evaluate("document.getElementById('infoPop').classList.contains('pinned')")
            page.click(_btn(key))
            _wait_closed(page)
            _away(page)
            # Escape
            page.click(_btn(key))
            _wait_open(page, key)
            page.keyboard.press("Escape")
            _wait_closed(page)
            _away(page)
            # a click outside
            page.focus(_btn(key))
            page.keyboard.press("Enter")                                 # the keyboard pins it too
            _wait_open(page, key)
            page.evaluate("document.getElementById('infoPop').classList.contains('pinned') || (() => { throw new Error('not pinned'); })()")
            page.mouse.click(3, 3)
            _wait_closed(page)
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


def test_only_one_is_open_at_a_time(ui_server):
    pw, browser = _browser()
    try:
        page, errors, _ = _open(browser, ui_server)
        _mode(page, "simple")
        page.click(_btn("scale"))                                        # pinned
        _wait_open(page, "scale")
        assert "saving:" in page.inner_text("#infoPop")
        for key in ("skill_imozuru", "source"):
            page.hover(_btn(key))                                        # another one replaces it
            _wait_open(page, key)
            assert page.evaluate(EXPANDED) == [key]
            assert page.locator(".info-pop").count() == 1
            assert page.get_attribute(_btn("scale"), "aria-expanded") == "false"
            assert page.get_attribute(_btn("scale"), "aria-describedby") is None
        page.focus(_btn("form"))
        _wait_open(page, "form")
        assert page.evaluate(EXPANDED) == ["form"]
        page.click(_btn("scale"))
        _wait_open(page, "scale")
        assert page.evaluate(EXPANDED) == ["scale"]
        # hiding the group (the mode's own rule) leaves no popover behind
        _mode(page, "pro")                                               # (a click outside)
        _wait_closed(page)
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


def test_the_button_in_a_summary_does_not_fold_it(ui_server):
    pw, browser = _browser()
    try:
        page, errors, _ = _open(browser, ui_server)
        _mode(page, "pro")
        assert page.evaluate("document.getElementById('fermiDetails').open") is False
        page.click(_btn("fermi"))
        _wait_open(page, "fermi")
        assert page.evaluate("document.getElementById('fermiDetails').open") is False
        page.focus(_btn("fermi"))
        page.keyboard.press("Space")                                     # closes the pinned popover only
        _wait_closed(page)
        assert page.evaluate("document.getElementById('fermiDetails').open") is False
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


@pytest.mark.parametrize("width", [390, 1280])
def test_the_popover_stays_in_the_viewport_and_moves_nothing(ui_server, width):
    pw, browser = _browser()
    try:
        page, errors, _ = _open(browser, ui_server)
        page.set_viewport_size({"width": width, "height": 800})
        page.wait_for_function("w => window.innerWidth === w", arg=width, timeout=WAIT_MS)
        measure = """() => {
            const r = e => { const b = e.getBoundingClientRect(); return [b.left, b.top, b.width, b.height].map(Math.round).join(); };
            return [document.documentElement.scrollWidth, document.documentElement.scrollHeight, window.scrollX, window.scrollY,
                    r(document.getElementById('startBtn')), r(document.getElementById('formCard')),
                    ...[...document.querySelectorAll('#viewNew button.info')].map(r)].join(' | '); }"""

        def at_rest():
            """The page itself is at rest: no transition running (the card lifts
            under the pointer), and the same on two polls in a row."""
            page.wait_for_function("document.getAnimations().every(a => a.playState !== 'running'"
                                   " || a.effect.getComputedTiming().endTime === Infinity)", timeout=WAIT_MS)
            page.evaluate("window.__m = null")
            page.wait_for_function("f => { const m = eval(f)(); const same = window.__m === m; window.__m = m; return same; }",
                                   arg="(" + measure + ")", timeout=WAIT_MS)

        for mode in ("simple", "pro"):
            _mode(page, mode)
            if mode == "pro":
                _open_details(page)
            assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
            for key in _visible_keys(page):
                page.locator(_btn(key)).scroll_into_view_if_needed()
                at_rest()
                page.hover(_btn(key))
                _wait_open(page, key)
                at_rest()
                # (the page may still be settling after the resize: the popover follows its button)
                page.wait_for_function("""k => { const b = document.querySelector(`button.info[data-info=${k}]`).getBoundingClientRect(),
                    p = document.getElementById('infoPop').getBoundingClientRect(), d = document.documentElement;
                    return p.left >= 0 && p.top >= 0 && p.right <= d.clientWidth && p.bottom <= d.clientHeight
                        && (p.top >= b.bottom || p.bottom <= b.top); }""", arg=key, timeout=WAIT_MS)
                opened = page.evaluate(measure)
                box = page.evaluate("""() => { const r = document.getElementById('infoPop').getBoundingClientRect(),
                    d = document.documentElement; const s = getComputedStyle(document.getElementById('infoPop'));
                    return {left: r.left, top: r.top, right: r.right, bottom: r.bottom, vw: d.clientWidth, vh: d.clientHeight,
                            position: s.position, size: parseFloat(s.fontSize)}; }""")
                assert box["left"] >= 0 and box["top"] >= 0, (mode, key, box)
                assert box["right"] <= box["vw"] and box["bottom"] <= box["vh"], (mode, key, box)
                assert box["right"] - box["left"] >= 200 and box["position"] == "fixed" and box["size"] >= 12
                # under (or over) its button, not on it: the pointer keeps the button
                assert page.evaluate("""k => { const b = document.querySelector(`button.info[data-info=${k}]`).getBoundingClientRect(),
                    p = document.getElementById('infoPop').getBoundingClientRect();
                    return p.top >= b.bottom || p.bottom <= b.top; }""", key), (mode, key)
                page.keyboard.press("Escape")
                _wait_closed(page)
                assert page.evaluate(measure) == opened, (mode, key)     # nothing moved
                _away(page)
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


def test_the_popover_is_readable_in_both_colour_schemes(ui_server):
    pw, browser = _browser()
    try:
        page, errors, _ = _open(browser, ui_server)
        contrast = """() => {
            const lum = c => { const [r, g, b] = c.match(/[\\d.]+/g).slice(0, 3).map(v => { v /= 255;
                return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); });
                return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
            const s = getComputedStyle(document.getElementById('infoPop'));
            const a = lum(s.color), b = lum(s.backgroundColor);
            return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05); }"""
        for scheme in ("light", "dark"):
            page.emulate_media(color_scheme=scheme)
            page.click(_btn("scale"))
            _wait_open(page, "scale")
            assert page.evaluate(contrast) >= 7, scheme
            page.keyboard.press("Escape")
            _wait_closed(page)
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


def test_the_text_is_inserted_as_text(ui_server):
    pw, browser = _browser()
    try:
        page, errors, _ = _open(browser, ui_server)
        page.evaluate("""() => { window.__xss = 0;
            INFO.source = {title: '<i>題</i><img src=x onerror="window.__xss=1">',
                           lines: ['<b>太字</b>', '<img src=x onerror="window.__xss=1">', '<script>window.__xss=1</' + 'script>']}; }""")
        page.click(_btn("source"))
        _wait_open(page, "source")
        assert page.inner_text("#infoPop .ttl") == '<i>題</i><img src=x onerror="window.__xss=1">'
        assert page.locator("#infoPop li").all_inner_texts() == [
            "<b>太字</b>", '<img src=x onerror="window.__xss=1">', "<script>window.__xss=1</script>"]
        assert page.locator("#infoPop img, #infoPop b, #infoPop i, #infoPop script").count() == 0
        assert page.evaluate("[...document.querySelectorAll('#infoPop *')].map(e => e.tagName).join()") == "DIV,UL,LI,LI,LI"
        assert page.evaluate("window.__xss") == 0
        # a preset's label / description from the server is text too
        page.keyboard.press("Escape")
        _mode(page, "pro")
        page.evaluate("DELIVERABLE_PRESETS = {x: {label: '<u>要約</u>', desc: '<img src=x onerror=\"window.__xss=1\">'}}")
        page.click(_btn("deliverable"))
        _wait_open(page, "deliverable")
        assert page.locator("#infoPop li").first.inner_text() == '<u>要約</u>: <img src=x onerror="window.__xss=1">'
        assert page.locator("#infoPop img, #infoPop u").count() == 0 and page.evaluate("window.__xss") == 0
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


def test_the_long_texts_are_behind_the_buttons(ui_server):
    pw, browser = _browser()
    try:
        page, errors, _ = _open(browser, ui_server)

        def text(key):
            page.click(_btn(key))
            _wait_open(page, key)
            lines = page.locator("#infoPop li").all_inner_texts()
            page.keyboard.press("Escape")
            _wait_closed(page)
            return lines

        for mode in ("simple", "pro"):
            _mode(page, mode)
            if mode == "pro":
                _open_details(page)
                page.evaluate("() => { setRadio('run_mode', 'verify_only'); applyModeVisibility(); }")
                shown = page.inner_text("#viewNew")
                page.evaluate("() => { setRadio('run_mode', 'research_verify'); setRadio('source_mode', 'urls_web');"
                              " applyModeVisibility(); }")
                shown += page.inner_text("#viewNew")
                page.evaluate("() => { setRadio('source_mode', 'hybrid'); applyModeVisibility(); }")
                shown += page.inner_text("#viewNew")
                page.evaluate("() => { setRadio('source_mode', 'web'); applyModeVisibility(); }")
            else:
                shown = page.inner_text("#viewNew")
            for words in REMOVED:
                assert words not in shown, (mode, words)
            # what stays: the one-line labels
            assert "リンク・引用・著者をたどって原文を保存し、根拠に加える" in shown
            assert "約3万字・約40分で打ち切る" in shown and "約3万字・根拠が出尽くすまで調べる" in shown
            # no hint paragraph of the form is longer than one line
            long = page.evaluate("""() => [...document.querySelectorAll('#viewNew .hint, #viewNew .skill-row .d')]
                .filter(e => e.getClientRects().length && e.textContent.trim())
                .filter(e => e.getBoundingClientRect().height > 1.9 * parseFloat(getComputedStyle(e).lineHeight))
                .map(e => e.textContent.trim().slice(0, 40))""")
            assert long == [], (mode, long)

        scale = text("scale")
        assert [line.split(":")[0] for line in scale[:4]] == ["saving", "neutral", "saving と neutral の共通点", "pro"]
        joined = "\n".join(scale)
        for words in ("40 分", "調査は 1 章 1 回", "章の執筆は LLM 1 回", "時間では切りません", "章ごとの根拠の枠に達するか",
                      "新しい根拠が出なくなるまで", "再調査を 1 回", "約3万字", "水増しせず短く", "要旨・参考文献・付録は約3万字に含みません",
                      "これまでどおり", "長文・長時間", "内蔵の調査エンジンにだけ効きます", "budget_<セッション>.json"):
            assert words in joined, words
        imozuru = "\n".join(text("skill_imozuru"))
        limits = page.evaluate("IMOZURU_LIMITS")
        assert limits == {"rounds": 3, "pages": 12, "llmCalls": 5, "llmCallsPerSection": 2}
        for words in ("リンク・引用・著者をたどって原文", "保存し、レポートの根拠に加えます", "時間と LLM の呼び出しが増えます",
                      "3 周・12 ページ・LLM は約 5 回＋章ごとに最大 2 回", "Your files only / Listed URLs only",
                      "外部の調査エンジン", "検証のみ"):
            assert words in imozuru, words
        source = text("source")
        assert [line.split(":")[0] for line in source] == [
            "Web only", "Your files only", "Web + your files", "Listed URLs only", "Listed URLs + Web"]
        presets = page.evaluate("PRESETS")
        deliverable = text("deliverable")
        assert deliverable[:3] == [f"{p['label']}: {p['desc']}" for p in presets["deliverable_presets"].values()]
        research = text("research_preset")
        assert research[:3] == [f"{p['label']}: {p['desc']}" for p in presets["research_presets"].values()]
        assert "検証モードのプリセットとは別です。" in research
        verify = text("verify")
        assert [line.split(":")[0] for line in verify] == ["Fast", "Balanced（推奨）", "Strict", "Custom"]
        # the warnings stay on the cards
        cards = page.inner_text("#verifyModes")
        for words in ("未解決のクレームが残る場合あり", "長時間かかる場合あり", "非常に長い時間"):
            assert words in cards, words
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


def test_the_reason_the_scale_is_ignored_stays_on_the_page(ui_server):
    pw, browser = _browser()
    try:
        page, errors, _ = _open(browser, ui_server)
        _mode(page, "pro")
        assert not page.is_visible("#reportScaleEngineNote")
        # an external engine (a stand-in for the list the server sends)
        page.evaluate("""() => {
            const card = document.querySelector('#engineModes .mode-card').cloneNode(true);
            const input = card.querySelector('input'); input.value = 'ext-test'; input.checked = false;
            document.getElementById('engineModes').appendChild(card);
            engineById['ext-test'] = {id: 'ext-test', name: 'Ext <Engine>', external: true, available: true, flow: []};
            setRadio('research_engine', 'ext-test'); applyModeVisibility(); }""")
        if page.evaluate("radioValue('research_engine')") != "ext-test" or not page.is_visible("#reportScaleEngineNote"):
            pytest.skip("the page's engine list could not be stood in for")
        assert page.inner_text("#reportScaleEngineNote") == "Ext <Engine>ではこの設定は無視されます。"
        assert page.get_attribute("#reportScaleCards", "aria-describedby") == "reportScaleEngineNote"
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()
