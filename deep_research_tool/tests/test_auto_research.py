"""
Auto research (v1.16.0, review fixes in v1.16.1): the theme queue in Excel, drafting from trends
and wishes, the runner that researches one theme after another, the
recommendations / folders over finished research, the activity line, and
the page. Fake LLM, fake search and a job manager that never runs a job:
no LLM server, no network.
"""

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from deep_research_tool import auto_research as ar
from deep_research_tool.auto_research import AutoResearch, ThemeStore
from deep_research_tool.tests.test_webui_state import _browser, _load, _url
from deep_research_tool.webui.server import JobManager, WebUIHandler


class FakeLLM:
    def __init__(self, themes=None, fail=False):
        self.themes, self.fail, self.prompts = themes, fail, []

    def generate(self, prompt, **kw):
        self.prompts.append(prompt)
        if self.fail:
            raise RuntimeError("no llm")
        themes = self.themes or [
            {"theme": "国内の炭素繊維複合材料の市場動向と主要メーカーの戦略", "category": "材料・素材",
             "reason": "需要が伸びている", "wish": "材料に関する話題がほしい"},
            {"theme": "米国の半導体製造回帰政策が国内装置メーカーに与える影響", "category": "政策・規制", "reason": "r", "wish": ""},
            {"theme": "生成AIの製造現場への導入事例と効果の検証", "category": "AI・デジタル", "reason": "r", "wish": ""},
            {"theme": "洋上風力発電のサプライチェーンの課題と国内企業の参入機会", "category": "エネルギー・環境", "reason": "r"},
            {"theme": "全固体電池の量産化に向けた技術課題と各社の開発状況", "category": "エネルギー・環境", "reason": "r"},
            {"theme": "物流の自動化とロボット導入の最新動向", "category": "製造・ものづくり", "reason": "r"},
        ]
        return SimpleNamespace(content="```json\n" + json.dumps(themes, ensure_ascii=False) + "\n```")


class FakeSearch:
    def __init__(self):
        self.queries = []

    def search(self, query, max_results=6):
        self.queries.append(query)
        return [SimpleNamespace(title=f"水素サプライチェーンの最新動向 {len(self.queries)} | ニュース",
                                url=f"https://example.com/{len(self.queries)}", snippet="snippet")]

    def close(self):
        pass


class Job:
    def __init__(self, job_id, final="completed"):
        self.job_id, self.state, self.final = job_id, "running", final

    def is_terminal(self):
        return self.state in ("completed", "error", "cancelled", "interrupted")

    def to_dict(self):
        return {"progress": 42.0, "state": self.state, "activity": "第1章を執筆しています", "message": "m"}


class Manager:
    """Jobs finish when the test says so."""

    def __init__(self, output_dir, records=None, final="completed"):
        self.output_dir, self.records, self.final = str(output_dir), records or [], final
        self.started, self.jobs = [], {}

    def history(self):
        return list(self.records)

    def start(self, params):
        job = Job(f"job-{len(self.started) + 1}", self.final)
        self.started.append(dict(params))
        self.jobs[job.job_id] = job
        return job

    def get(self, job_id):
        return self.jobs.get(job_id)

    def finish_all(self):
        for j in self.jobs.values():
            if not j.is_terminal():
                j.state = j.final


CONN = {"provider": "openai", "openai_api_key": "sk-test"}


def _auto(tmp_path, manager=None, llm=None, search=None):
    manager = manager or Manager(tmp_path)
    llm, search = llm or FakeLLM(), search or FakeSearch()
    a = AutoResearch(manager, str(tmp_path), llm_factory=lambda c: llm, search_factory=lambda c: search,
                     poll_seconds=0.02)
    return a, manager, llm, search


def _wait(cond, seconds=5):
    end = time.time() + seconds
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


class TestText:
    def test_terms_and_keywords(self):
        assert ar.terms("国内の炭素繊維市場の動向と主要メーカーのAI活用") == ["国内", "炭素繊維市場", "メーカー", "ai"]
        kws = ar.extract_keywords({"a": "炭素繊維 炭素繊維 市場規模 航空機", "b": "洋上風力 市場規模 政策", "c": "半導体 政策"})
        assert kws["a"][0] == "炭素繊維" and "洋上風力" in kws["b"]

    @pytest.mark.parametrize("text,want", [
        ("炭素繊維複合材料の市場", "材料・素材"), ("洋上風力発電と水素", "エネルギー・環境"),
        ("生成AIとクラウド", "AI・デジタル"), ("工場の自動化とロボット", "製造・ものづくり"), ("俳句の歴史", "その他")])
    def test_categories(self, text, want):
        assert ar.categorize(text) == want

    def test_duplicates(self):
        assert ar.is_duplicate("国内の炭素繊維市場の動向", ["国内の炭素繊維市場の動向と戦略"])
        assert not ar.is_duplicate("洋上風力の政策", ["国内の炭素繊維市場の動向"])


class TestStore:
    def test_excel_round_trip_and_hand_edits(self, tmp_path):
        from openpyxl import load_workbook
        store = ThemeStore(tmp_path / "auto_research")
        rec = store.add_theme("国内の炭素繊維市場の動向", ar.SOURCE_MANUAL)
        assert store.add_theme("国内の炭素繊維市場の動向 ", ar.SOURCE_AUTO) is None        # duplicate
        store.wishes.append({"id": "w1", "text": "材料の話題", "added": "x"})
        store.save()
        wb = load_workbook(store.path)
        assert wb.sheetnames == ["調査テーマ", "希望"]
        assert [c.value for c in wb["調査テーマ"][1]] == ar.THEME_COLUMNS
        # a person adds a row in Excel (no ID, no status) and changes a status
        ws = wb["調査テーマ"]
        ws.append([None, "米国の半導体政策の影響", None, None, None, None, None, None, None, None, None])
        ws.cell(row=2, column=4).value = "除外"
        wb.save(store.path)
        again = ThemeStore(tmp_path / "auto_research")
        assert [(t["theme"], t["status"]) for t in again.themes] == [
            ("国内の炭素繊維市場の動向", "除外"), ("米国の半導体政策の影響", "予定")]
        assert again.themes[1]["id"] and again.themes[1]["category"] == "AI・デジタル"
        assert again.wishes[0]["text"] == "材料の話題" and again.themes[0]["id"] == rec["id"]

    def test_a_locked_file_keeps_the_data(self, tmp_path, monkeypatch):
        store = ThemeStore(tmp_path / "auto_research")
        store.add_theme("国内の炭素繊維市場の動向", ar.SOURCE_MANUAL)
        import openpyxl
        monkeypatch.setattr(openpyxl.Workbook, "save", lambda self, p: (_ for _ in ()).throw(PermissionError("locked")))
        store.save()
        assert "Excel で開いている" in store.warning and len(store.themes) == 1
        store.load()                                           # the unsaved data is not thrown away
        assert len(store.themes) == 1


class TestDrafting:
    def test_wishes_trends_and_past_reach_the_llm(self, tmp_path):
        records = [{"job_id": "old", "query": "生成AIの製造現場への導入事例と効果の検証", "state": "completed",
                    "params_summary": {}, "result": {}}]
        a, m, llm, search = _auto(tmp_path, Manager(tmp_path, records))
        a.add_wish("材料に関する話題がほしい")
        added = a.draft_themes(CONN, count=4)
        assert any("材料に関する話題がほしい" in q for q in search.queries)
        prompt = llm.prompts[0]
        assert "材料に関する話題がほしい" in prompt and "水素サプライチェーン" in prompt and "生成AIの製造現場" in prompt
        themes = [t["theme"] for t in added]
        assert len(themes) == 4 and not any("生成AI" in t for t in themes)        # already researched: left out
        assert added[0]["source"] == ar.SOURCE_WISH and added[0]["wish"] == "材料に関する話題がほしい"
        assert added[1]["source"] == ar.SOURCE_AUTO
        assert (tmp_path / "auto_research" / "themes.xlsx").is_file()
        assert a.draft_themes(CONN, count=4) != added                           # no duplicates on a second round
        assert len({t["theme"] for t in a.store.themes}) == len(a.store.themes)

    def test_without_an_llm_themes_come_from_search_and_wishes(self, tmp_path):
        a, _, _, _ = _auto(tmp_path, llm=FakeLLM(fail=True))
        a.add_wish("米国産業のトレンド")
        added = a.draft_themes(CONN, count=3)
        assert added and any("水素サプライチェーン" in t["theme"] for t in added)
        assert all("|" not in t["theme"] for t in added)


class TestRunner:
    def test_one_after_another_up_to_the_limit(self, tmp_path):
        a, m, _, _ = _auto(tmp_path)
        a.add_theme("人が入れたテーマ: 鉄鋼業の脱炭素投資の動向")
        assert a.start(CONN, max_runs=2) == {"ok": True, "max_runs": 2}
        assert a.start(CONN)["error"]                                          # already running
        assert _wait(lambda: len(m.started) == 1)
        first = m.started[0]
        assert first["query"].startswith("人が入れたテーマ")                     # a person's theme goes first
        assert first["use_recommended"] is True and first["verification_profile"] == "balanced"
        assert first["auto_research"] and first["openai_api_key"] == "sk-test"
        s = a.state()
        assert s["running"] and "を調査中" in s["activity"]["text"] and "鉄鋼業" in s["activity"]["text"]
        assert s["current"]["progress"] == 42.0 and s["current"]["detail"] == "第1章を執筆しています"
        time.sleep(0.2)
        assert len(m.started) == 1                                             # the next waits for this one
        m.finish_all()
        assert _wait(lambda: len(m.started) == 2)
        assert m.started[1]["query"] != first["query"]
        m.finish_all()
        assert _wait(lambda: not a.running)
        assert len(m.started) == 2 and a.done_runs == 2
        statuses = [t["status"] for t in a.store.themes]
        assert statuses.count("完了") == 2 and "調査中" not in statuses
        assert "予定の 2 件を終えました" in a.state()["activity"]["text"]
        assert "sk-test" not in (tmp_path / "auto_research" / "themes.xlsx").read_bytes().decode("latin-1")

    def test_stop_ends_after_the_current_one_and_failures_are_marked(self, tmp_path):
        a, m, _, _ = _auto(tmp_path, Manager(tmp_path, final="error"))
        a.start(CONN, max_runs=5)
        assert _wait(lambda: len(m.started) == 1)
        a.stop()
        assert a.state()["stopping"]
        m.finish_all()
        assert _wait(lambda: not a.running)
        assert len(m.started) == 1 and [t["status"] for t in a.store.themes].count("失敗") == 1

    def test_a_missing_key_does_not_start(self, tmp_path, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        a, m, _, _ = _auto(tmp_path)
        out = a.start({"provider": "openai"})
        assert out["missing"][0]["param"] == "openai_api_key" and not a.running and not m.started

    def test_the_limit_is_capped(self, tmp_path):
        a, m, _, _ = _auto(tmp_path)
        assert a.start(CONN, max_runs=999)["max_runs"] == ar.MAX_RUNS_LIMIT
        a.stop()
        m.finish_all()
        _wait(lambda: len(m.started) >= 1)
        m.finish_all()
        assert _wait(lambda: not a.running)


def _records(tmp_path):
    report = tmp_path / "job-a" / "reports" / "r.md"
    report.parent.mkdir(parents=True)
    report.write_text("# 炭素繊維\n炭素繊維 複合材料 航空機 需要 " * 20, encoding="utf-8")
    mk = lambda i, q, **kw: {"job_id": i, "query": q, "state": "completed", "finished_at": 100.0 + len(i),
                             "params_summary": kw.get("ps", {}), "result": kw.get("res", {})}
    return [mk("job-a", "国内の炭素繊維市場の動向", res={"report_path": str(report), "evidence_json": "e.json"}),
            mk("job-bb", "洋上風力発電の政策動向", ps={"auto_research": "t1"}),
            mk("job-ccc", "生成AIの製造業での活用事例"),
            {"job_id": "x", "query": "フェルミ推定: 数", "state": "completed", "params_summary": {"fermi": {}}, "result": {}},
            {"job_id": "y", "query": "途中の調査", "state": "error", "params_summary": {}, "result": {}}]


class TestLibrary:
    def test_keywords_recommendations_and_folders(self, tmp_path):
        a, _, _, _ = _auto(tmp_path, Manager(tmp_path, _records(tmp_path)))
        a.add_wish("炭素繊維など材料の話題")
        lib = a.library()
        assert lib["count"] == 3                                               # no Fermi, no unfinished run
        top = lib["recommended"][0]
        assert top["job_id"] == "job-a" and "炭素繊維" in top["shared"] and "複合材料" in top["keywords"]
        folders = {f["category"]: [i["job_id"] for i in f["items"]] for f in lib["folders"]}
        assert folders == {"材料・素材": ["job-a"], "エネルギー・環境": ["job-bb"], "AI・デジタル": ["job-ccc"]}
        assert next(i for f in lib["folders"] for i in f["items"] if i["job_id"] == "job-bb")["auto"] is True
        assert "炭素繊維" in lib["keywords"]

    def test_a_report_outside_the_output_folder_is_never_read(self, tmp_path):
        outside = tmp_path.parent / "outside_secret.md"
        outside.write_text("秘密資料 秘密資料 秘密資料", encoding="utf-8")
        recs = [{"job_id": "j", "query": "国内の炭素繊維市場", "state": "completed", "params_summary": {},
                 "result": {"report_path": str(outside)}}]
        a, _, _, _ = _auto(tmp_path / "out", Manager(tmp_path / "out", recs))
        assert "秘密資料" not in a.library()["recommended"][0]["keywords"]


# ---------------------------------------------------------------------------
# HTTP API and the page
# ---------------------------------------------------------------------------

class NoRun(JobManager):
    MAX_CONCURRENT = 100

    def _launch(self, job, params):
        pass


@pytest.fixture
def ui(tmp_path, monkeypatch):
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LOCAL_LLM_BASE_URL"):
        monkeypatch.delenv(k, raising=False)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), WebUIHandler)
    httpd.job_manager = NoRun(output_dir=str(tmp_path))
    httpd.output_dir = str(tmp_path)
    httpd.auto_research = AutoResearch(httpd.job_manager, str(tmp_path), llm_factory=lambda c: FakeLLM(),
                                       search_factory=lambda c: FakeSearch(), poll_seconds=0.05)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.auto_research.stop()
    for j in list(httpd.job_manager.jobs.values()):
        j.finish("cancelled")
    httpd.shutdown()
    httpd.server_close()


def _post(httpd, path, body):
    req = urllib.request.Request(_url(httpd, path), method="POST", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as res:
            return res.status, json.loads(res.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _state(httpd):
    with urllib.request.urlopen(_url(httpd, "/api/auto/state"), timeout=10) as res:
        return json.loads(res.read())


class TestApi:
    def test_wishes_themes_drafting_and_the_excel_download(self, ui):
        assert _post(ui, "/api/auto/wish", {"text": "材料に関する話題がほしい"})[0] == 200
        assert _post(ui, "/api/auto/wish", {"text": "材料に関する話題がほしい"})[0] == 400
        assert _post(ui, "/api/auto/theme", {"text": "鉄鋼業の脱炭素投資の動向"})[0] == 200
        assert _post(ui, "/api/auto/theme", {"text": "短"})[0] == 400
        assert _post(ui, "/api/auto/propose", {"count": 3})[0] == 202
        assert _wait(lambda: len(_state(ui)["themes"]) == 4 and not _state(ui)["busy"])
        s = _state(ui)
        assert s["wishes"][0]["text"] == "材料に関する話題がほしい" and s["trends"]
        tid = s["themes"][0]["id"]
        assert _post(ui, "/api/auto/theme", {"id": tid, "action": "skip"})[0] == 200
        assert _post(ui, "/api/auto/theme", {"id": tid, "action": "bogus"})[0] == 409
        with urllib.request.urlopen(_url(ui, "/api/auto/themes.xlsx"), timeout=10) as res:
            assert res.read()[:2] == b"PK" and "themes.xlsx" in res.headers["Content-Disposition"]
        assert _post(ui, "/api/auto/nope", {})[0] == 404

    def test_start_needs_a_key_and_records_the_run_as_auto(self, ui):
        status, data = _post(ui, "/api/auto/start", {"provider": "openai", "max_runs": 1})
        assert status == 400 and data["missing"][0]["param"] == "openai_api_key"
        status, data = _post(ui, "/api/auto/start", {"provider": "openai", "openai_api_key": "sk-test", "max_runs": 1,
                                                     "verification_profile": "strict", "output_dir": "/tmp/x"})
        assert status == 200 and data["max_runs"] == 1
        assert _wait(lambda: _state(ui)["current"] is not None)
        s = _state(ui)
        assert "を調査中" in s["activity"]["text"] and s["running"]
        hist = ui.job_manager.history()
        assert hist[0]["params_summary"]["auto_research"] and hist[0]["params_summary"]["verification_profile"] == "balanced"
        assert "sk-test" not in json.dumps(hist) and "/tmp/x" not in json.dumps(hist[0]["params_summary"].get("output_dir", ""))
        assert _post(ui, "/api/auto/stop", {})[0] == 200


def test_the_page(ui, tmp_path):
    pw, browser = _browser()
    try:
        page, errors, _ = _load(browser, _url(ui, "/auto"),
                                "sessionStorage.setItem('drt_secrets_session', JSON.stringify({openai_api_key: 'sk-test'}))")
        assert errors == [], errors
        assert "待機中" in page.inner_text("#actText")
        page.fill("#wishText", "米国産業のトレンド")
        page.click("#wishBtn")
        page.wait_for_selector("#wishes .chip")
        assert "米国産業のトレンド" in page.inner_text("#wishes")
        page.click("#proposeBtn")
        page.wait_for_selector("#themes .item", timeout=8000)
        assert "予定" in page.inner_text("#themes") and "水素サプライチェーン" in page.inner_text("#trends")
        page.on("dialog", lambda d: d.accept())
        page.fill("#maxRuns", "1")
        page.click("#startBtn")
        page.wait_for_function("document.getElementById('actText').textContent.includes('を調査中')", timeout=8000)
        assert page.evaluate("document.getElementById('activity').classList.contains('live')")
        assert "1 / 1 件目" in page.inner_text("#actMeta")
        assert ui.job_manager.history()[0]["params_summary"]["openai_api_key" if False else "provider"] == "openai"
        assert page.is_disabled("#startBtn") and page.is_enabled("#stopBtn")
        # the main page links here and marks the run in its history
        main, errors2, _ = _load(browser, _url(ui, "/#history"), None)
        assert main.is_visible("#autoBtn") and "自動" in main.inner_text("#historyList .hist-row .meta")
        assert errors == [] and errors2 == []
    finally:
        browser.close()
        pw.stop()


# ---- v1.16.1: findings of the review of the first version -----------------

class BlockingLLM(FakeLLM):
    """Drafting that takes as long as the test wants."""

    def __init__(self):
        super().__init__()
        self.entered, self.release = threading.Event(), threading.Event()

    def generate(self, prompt, **kw):
        self.entered.set()
        self.release.wait(5)
        return super().generate(prompt, **kw)


class TestTextFixes:
    def test_urls_and_file_names_are_not_keywords(self):
        got = ar.terms("5G と 6G、3D を https://www.meti.go.jp/press/a.html で確認。a.html grew. Node.js")
        assert got == ["5g", "6g", "3d", "確認", "grew", "node.js"]

    @pytest.mark.parametrize("text,want", [
        ("supply chain review in Thailand", "製造・ものづくり"),       # not AI (chain / Thailand), not EV (review)
        ("Windows update の配信", "その他"),                            # not wind
        ("職場環境の改善と生産性向上", "その他"),                        # not 環境 / 生産
        ("生成AIの活用", "AI・デジタル"),
        ("EVの普及", "製造・ものづくり"),
    ])
    def test_category_words_stand_alone(self, text, want):
        assert ar.categorize(text) == want

    def test_a_different_region_or_year_is_a_different_theme(self):
        assert not ar.is_duplicate("中国の半導体産業の動向", ["米国の半導体産業の動向"])
        assert not ar.is_duplicate("2026年の国内EV市場の動向", ["2025年の国内EV市場の動向"])
        assert not ar.is_duplicate("炭素繊維の最新動向と主要プレイヤー、今後の見通し",
                                   ["洋上風力の最新動向と主要プレイヤー、今後の見通し"])
        # the same thing in other words is still the same theme
        assert ar.is_duplicate("米国半導体産業の動向と今後の見通し", ["米国の半導体産業の動向"])
        assert ar.is_duplicate("炭素繊維複合材料の国内市場の動向", ["国内の炭素繊維複合材料の市場動向"])

    def test_an_llm_reply_with_prose_and_trailing_commas_is_read(self):
        assert ar.parse_json_list('候補 [1] は次です。\n[{"theme": "a",}, {"theme": "b"},]\n以上 [終]') == [
            {"theme": "a"}, {"theme": "b"}]
        assert ar.parse_json_list("[" * 5000) == [] and ar.parse_json_list("なし") == []


class TestStoreFixes:
    def _store(self, tmp_path):
        return ThemeStore(tmp_path / "auto_research")

    def test_control_characters_and_formulas_are_stored_as_plain_text(self, tmp_path):
        from openpyxl import load_workbook
        store = self._store(tmp_path)
        rec = store.add_theme("=HYPERLINK(\"http://x\",\"y\") の\x07動向を調べる", ar.SOURCE_MANUAL, reason="=1+1\x01")
        store.themes[0]["source"] = {"not": "text"}                  # whatever ends up in memory is written
        store.wishes.append({"id": "w", "text": "=SUM(A1)\x02", "added": ""})
        assert store.save() and store.warning == ""
        ws = load_workbook(store.path)["調査テーマ"]
        assert ws.cell(row=2, column=2).data_type == "s" and ws.cell(row=2, column=2).value == rec["theme"]
        assert "\x07" not in rec["theme"] and ws.cell(row=2, column=6).value == "=1+1"
        assert ws.cell(row=2, column=6).data_type == "s"
        assert load_workbook(store.path)["希望"].cell(row=2, column=2).data_type == "s"
        assert ThemeStore(tmp_path / "auto_research").themes[0]["theme"] == rec["theme"]

    def test_columns_and_sheets_a_person_added_are_kept(self, tmp_path):
        from openpyxl import load_workbook
        store = self._store(tmp_path)
        store.add_theme("国内の炭素繊維市場の動向", ar.SOURCE_MANUAL)
        store.add_theme("洋上風力発電の政策動向", ar.SOURCE_MANUAL)
        store.save()
        wb = load_workbook(store.path)
        ws = wb["調査テーマ"]
        ws.cell(row=1, column=13).value = "メモ"
        ws.cell(row=3, column=13).value = "部長に確認"
        ws.cell(row=3, column=4).value = "完了 "                       # a stray space
        wb.create_sheet("覚え書き")["A1"] = "消さないで"
        wb.save(store.path)
        store.load()
        assert store.themes[1]["status"] == "完了"
        store.themes[0]["status"] = ar.STATUS_SKIPPED
        assert store.save()
        wb = load_workbook(store.path)
        assert wb["覚え書き"]["A1"].value == "消さないで"
        assert wb["調査テーマ"].cell(row=1, column=13).value == "メモ"
        assert wb["調査テーマ"].cell(row=3, column=13).value == "部長に確認"
        assert [r[3] for r in wb["調査テーマ"].iter_rows(min_row=2, values_only=True)] == ["除外", "完了"]

    def test_a_copied_row_is_its_own_theme(self, tmp_path):
        from openpyxl import load_workbook
        store = self._store(tmp_path)
        rec = store.add_theme("国内の炭素繊維市場の動向", ar.SOURCE_MANUAL)
        rec.update(status=ar.STATUS_DONE, job_id="job-1")
        store.save()
        wb = load_workbook(store.path)
        row = [c.value for c in wb["調査テーマ"][2]]
        row[1] = "洋上風力発電の政策動向"
        wb["調査テーマ"].append(row)
        wb.save(store.path)
        store.load()
        first, copy = store.themes
        assert first["id"] == rec["id"] and copy["id"] != rec["id"]
        assert (copy["status"], copy["job_id"]) == ("予定", "")
        ids = [t["id"] for t in ThemeStore(tmp_path / "auto_research").themes]
        assert ids == [first["id"], copy["id"]]                       # the same id on every read

    def test_an_unreadable_file_is_kept_as_a_copy(self, tmp_path):
        store = self._store(tmp_path)
        store.add_theme("国内の炭素繊維市場の動向", ar.SOURCE_MANUAL)
        store.save()
        broken = store.path.read_bytes()[:200]
        store.path.write_bytes(broken)
        again = self._store(tmp_path)
        assert again.load_failed and "読めませんでした" in again.warning and again.themes == []
        again.load()                                                  # not parsed again and again
        assert store.path.read_bytes() == broken
        again.add_theme("洋上風力発電の政策動向", ar.SOURCE_MANUAL)
        assert again.save() and not again.load_failed
        kept = list(store.folder.glob("themes.unreadable-*.xlsx"))
        assert len(kept) == 1 and kept[0].read_bytes() == broken
        assert [t["theme"] for t in self._store(tmp_path).themes] == ["洋上風力発電の政策動向"]

    def test_edits_made_in_excel_while_a_write_failed_are_merged(self, tmp_path, monkeypatch):
        from openpyxl import load_workbook
        from pathlib import Path
        store = self._store(tmp_path)
        a = store.add_theme("国内の炭素繊維市場の動向", ar.SOURCE_MANUAL)
        b = store.add_theme("洋上風力発電の政策動向", ar.SOURCE_MANUAL)
        c = store.add_theme("全固体電池の量産化の技術課題", ar.SOURCE_MANUAL)
        assert store.save()
        # Excel holds the file: the program's changes cannot be written
        real = Path.replace
        monkeypatch.setattr(Path, "replace", lambda self, target: (_ for _ in ()).throw(PermissionError("locked")))
        a["status"] = ar.STATUS_DONE
        store.themes.remove(c)
        new = store.add_theme("物流の自動化とロボット導入", ar.SOURCE_AUTO)
        assert not store.save() and "Excel で開いている" in store.warning
        monkeypatch.setattr(Path, "replace", real)
        # the person edits and saves in Excel, then closes it
        wb = load_workbook(store.path)
        ws = wb["調査テーマ"]
        ws.cell(row=3, column=2).value = "洋上風力発電の政策動向と入札制度"
        ws.append([None, "米国の関税政策が鉄鋼業に与える影響"])
        time.sleep(0.02)
        wb.save(store.path)
        store.load()
        assert store.save() and store.warning == ""
        got = {t["theme"]: t["status"] for t in self._store(tmp_path).themes}
        assert got == {"国内の炭素繊維市場の動向": "完了", "洋上風力発電の政策動向と入札制度": "予定",
                       "米国の関税政策が鉄鋼業に与える影響": "予定", new["theme"]: "予定"}
        assert b["id"] in [t["id"] for t in store.themes]


class TestRunnerFixes:
    def test_stop_while_drafting_starts_no_research(self, tmp_path):
        llm = BlockingLLM()
        a, m, _, _ = _auto(tmp_path, llm=llm)
        assert a.start(CONN, 2)["ok"]
        assert llm.entered.wait(5)
        assert a.state()["busy"] and not a.run_in_background("propose", CONN)    # one drafting at a time
        a.stop()
        assert "次の調査は始めません" in a.state()["activity"]["text"]
        llm.release.set()
        assert _wait(lambda: not a.running)
        assert m.started == [] and not a.state()["busy"]

    def test_the_runner_waits_for_a_search_asked_for_on_the_page(self, tmp_path):
        llm = BlockingLLM()
        a, m, _, search = _auto(tmp_path, llm=llm)
        assert a.run_in_background("propose", CONN, 5)
        assert llm.entered.wait(5)
        assert a.start(CONN, 1)["ok"]
        time.sleep(0.3)
        assert m.started == [] and len(llm.prompts) == 0 and len(search.queries) == 2   # no second drafting
        llm.release.set()
        assert _wait(lambda: len(m.started) == 1)
        m.finish_all()
        assert _wait(lambda: not a.running)

    def test_a_theme_left_in_progress_by_a_restart_can_be_used_again(self, tmp_path):
        store = ThemeStore(tmp_path / "auto_research")
        for theme, job in (("国内の炭素繊維市場の動向", "gone"), ("洋上風力発電の政策動向", "job-ok"),
                           ("全固体電池の量産化の技術課題", "job-ng"), ("物流の自動化とロボット導入", "")):
            store.add_theme(theme, ar.SOURCE_AUTO).update(status=ar.STATUS_RUNNING, job_id=job, started="x")
        store.save()
        records = [{"job_id": "job-ok", "state": "completed", "query": "q", "params_summary": {}, "result": {}},
                   {"job_id": "job-ng", "state": "error", "query": "q", "params_summary": {}, "result": {}}]
        a, m, _, _ = _auto(tmp_path, manager=Manager(tmp_path, records))
        assert [t["status"] for t in a.state()["themes"]] == ["予定", "完了", "失敗", "予定"]
        assert a.theme_action(a.store.themes[0]["id"], "delete")
        # typed by hand in Excel while nothing runs: the same
        a.store.themes[0]["status"] = ar.STATUS_RUNNING
        a.store.save()
        assert ar.STATUS_RUNNING not in [t["status"] for t in a.state()["themes"]]

    def test_the_running_theme_cannot_be_deleted(self, tmp_path):
        a, m, _, _ = _auto(tmp_path)
        assert a.start(CONN, 1)["ok"]
        assert _wait(lambda: a.current is not None)
        assert not a.theme_action(a.current["id"], "delete")
        assert a.state()["themes"] and a.state()["current"]["id"] == a.current["id"]
        m.finish_all()
        assert _wait(lambda: not a.running)

    def test_top_goes_before_the_themes_from_wishes(self, tmp_path):
        a, m, _, _ = _auto(tmp_path)
        auto_made = a.store.add_theme("洋上風力発電の政策動向", ar.SOURCE_AUTO)
        a.store.add_theme("国内の炭素繊維市場の動向", ar.SOURCE_MANUAL)
        a.store.add_theme("全固体電池の量産化の技術課題", ar.SOURCE_WISH)
        a.store.save()
        assert a._next_theme()["source"] == ar.SOURCE_MANUAL
        assert a.theme_action(auto_made["id"], "top")
        assert a._next_theme()["id"] == auto_made["id"]
        assert ThemeStore(tmp_path / "auto_research").themes[0]["pinned"] == ar.PINNED     # kept in the file
        a._mark(auto_made["id"], ar.STATUS_DONE)
        assert a._next_theme()["source"] == ar.SOURCE_MANUAL and not a.store.themes[0]["pinned"]

    def test_an_llm_reply_with_wrong_types_cannot_break_the_file(self, tmp_path):
        llm = FakeLLM(themes=[
            {"theme": {"x": 1}, "reason": "r"}, {"theme": 12345},
            {"theme": "国内の炭素繊維複合材料の市場\x07動向と\n主要メーカー", "source": {"x": 1}, "reason": ["a"],
             "category": ["材料・素材"], "wish": 3},
            {"theme": "=cmd|' /C calc'!A0 を含む見出しの検証", "source": "手入力"}])
        a, _, _, _ = _auto(tmp_path, llm=llm)
        added = a.draft_themes(CONN, 5)
        assert [t["theme"] for t in added] == ["国内の炭素繊維複合材料の市場動向と 主要メーカー",
                                               "=cmd|' /C calc'!A0 を含む見出しの検証"]
        assert {t["source"] for t in added} == {ar.SOURCE_AUTO} and a.store.warning == ""
        assert len(ThemeStore(tmp_path / "auto_research").themes) == 2

    def test_new_wishes_reach_the_trend_search_and_headlines_get_no_priority(self, tmp_path):
        a, _, _, search = _auto(tmp_path, llm=FakeLLM(fail=True))
        for w in ("材料の話題", "産業のトレンド", "欧州の規制", "米国産業のトレンド"):
            a.add_wish(w)
        added = a.draft_themes(CONN, 6)
        assert [q.split(" ")[0] for q in search.queries[:2]] == ["米国産業のトレンド", "欧州の規制"]
        assert len(search.queries) == 3 and "トレンド" in search.queries[2]         # one general look around
        from_web = [t for t in added if t["source"] == ar.SOURCE_TREND]
        assert from_web and all(not t["wish"] for t in from_web)
        assert added[0]["source"] == ar.SOURCE_WISH and added[0]["wish"] == "米国産業のトレンド"


class TestLibraryFixes:
    def test_the_plan_of_a_real_research_and_a_word_report(self, tmp_path):
        from docx import Document
        report = tmp_path / "job-w" / "reports" / "r.docx"
        report.parent.mkdir(parents=True)
        doc = Document()
        for _ in range(6):
            doc.add_paragraph("ペロブスカイト太陽電池の耐久性と量産コスト。ペロブスカイトの変換効率。")
        doc.save(str(report))
        rec = {"job_id": "job-w", "query": "次世代太陽電池の開発動向", "state": "completed", "finished_at": 5.0,
               "params_summary": {"auto_research": "t1"},
               "result": {"report_path": str(report),
                          "plan": {"title": "t", "summary": "s", "table_of_contents": {"items": [
                              {"title": "タンデム構造の技術", "subsections": [{"title": "封止材の選定"}]}, "市場規模"]}}}}
        a, m, _, _ = _auto(tmp_path, manager=Manager(tmp_path, [rec]))
        item = a.library()["folders"][0]["items"][0]
        assert "ペロブスカイト" in item["keywords"] and "変換効率" in item["keywords"]      # the Word report
        text = a._record_text(rec)
        assert "タンデム構造の技術" in text and "封止材の選定" in text and "市場規模" in text
        # odd shapes never break the page
        for plan in ("text", {"table_of_contents": "x"}, {"items": {"a": 1}}, {"table_of_contents": {"items": None}}):
            m.records = [dict(rec, job_id=f"j{len(str(plan))}", result={"plan": plan})]
            assert a.library()["count"] == 1

    def test_the_category_in_the_theme_list_wins_and_latin_wishes_match_whole_words(self, tmp_path):
        recs = [{"job_id": "job-1", "query": "supply chain retail review", "state": "completed", "finished_at": 2.0,
                 "params_summary": {}, "result": {}},
                {"job_id": "job-2", "query": "生成AIの製造業での活用事例", "state": "completed", "finished_at": 1.0,
                 "params_summary": {}, "result": {}}]
        a, m, _, _ = _auto(tmp_path, manager=Manager(tmp_path, recs))
        a.add_wish("AIの話題")
        lib = a.library()
        assert [r["job_id"] for r in lib["recommended"]] == ["job-2"]             # not "chain" / "retail"
        t = a.store.add_theme("生成AIの製造業での活用", ar.SOURCE_MANUAL)
        t.update(status=ar.STATUS_DONE, job_id="job-2", category="製造・ものづくり")
        a.store.save()
        folders = {f["category"]: [i["job_id"] for i in f["items"]] for f in a.library()["folders"]}
        assert folders["製造・ものづくり"] == ["job-1", "job-2"]

    def test_the_library_is_not_recomputed_on_every_poll(self, tmp_path, monkeypatch):
        a, m, _, _ = _auto(tmp_path, manager=Manager(tmp_path, _records(tmp_path)))
        calls = []
        real = ar.extract_keywords
        monkeypatch.setattr(ar, "extract_keywords", lambda docs, top=8: calls.append(1) or real(docs, top))
        first = a.library()
        assert a.library() is first and len(calls) == 1
        a.add_wish("材料の話題")
        assert a.library() is not first and len(calls) == 2
        m.records = m.records[1:]
        assert a.library()["count"] == 2 and len(calls) == 3


class TestApiFixes:
    def test_odd_numbers_and_bodies_get_a_plain_answer(self, ui):
        raw = lambda path, data: urllib.request.Request(_url(ui, path), method="POST", data=data,
                                                        headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(raw("/api/auto/propose", b'{"count": 1e999}'), timeout=10) as res:
            assert res.status == 202
        assert _wait(lambda: not _state(ui)["busy"])
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(raw("/api/auto/wish", b"[" * 200000), timeout=10)
        assert e.value.code == 400
        with urllib.request.urlopen(raw("/api/auto/start", b'{"provider": "openai", "openai_api_key": "sk-test", '
                                                           b'"max_runs": 1e999}'), timeout=10) as res:
            assert json.loads(res.read())["max_runs"] == ar.DEFAULT_MAX_RUNS

    def test_the_download_never_replaces_a_file_it_could_not_read(self, ui, tmp_path):
        assert _post(ui, "/api/auto/theme", {"text": "鉄鋼業の脱炭素投資の動向"})[0] == 200
        path = ui.auto_research.store.path
        broken = path.read_bytes()[:150]
        time.sleep(0.02)
        path.write_bytes(broken)
        assert "読めませんでした" in _state(ui)["warning"]
        with urllib.request.urlopen(_url(ui, "/api/auto/themes.xlsx"), timeout=10) as res:
            assert res.read() == broken
        assert path.read_bytes() == broken and not list(path.parent.glob("themes.unreadable-*"))


def test_page_messages_narrow_screen_and_session_keys(ui):
    pw, browser = _browser()
    try:
        context = browser.new_context()                                # tabs of one browser
        main, errors = context.new_page(), []
        main.goto(_url(ui, "/"))
        main.wait_for_selector("#autoBtn")
        assert main.evaluate("window.name") == "drt_main"
        with context.expect_page() as opened:                          # 🤖 自動調査 opens the tab
            main.click("#autoBtn")
        page = opened.value
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.wait_for_selector("#themeBtn")
        # a refused theme: the reason stays on the screen (it used to vanish at once)
        page.fill("#themeText", "短")
        page.click("#themeBtn")
        page.wait_for_selector("#themeError.show")
        page.wait_for_timeout(3500)                                    # one more refresh of the page
        assert "短すぎる" in page.inner_text("#themeError") and page.input_value("#themeText") == "短"
        assert not page.is_visible("#storeWarning")
        # no key in this tab yet: it is asked from the research page's tab
        assert _post(ui, "/api/auto/theme", {"text": "国内の炭素繊維複合材料の市場動向と主要メーカーの戦略と今後の投資計画"})[0] == 200
        # ... the key is entered only now; another research tab without a key and a page
        # of generated HTML (a report) are open too: neither may take or wipe the key
        main.evaluate("sessionStorage.setItem('drt_secrets_session', JSON.stringify({openai_api_key: 'sk-later'}))")
        other = context.new_page()
        other.goto(_url(ui, "/"))
        other.evaluate("sessionStorage.setItem('drt_secrets_session', '{}')")
        got = main.evaluate("""() => new Promise((resolve) => {
          const w = window.open('/api/presets', 'report');             // same origin, not the auto page
          const hits = [];
          window.addEventListener('message', (e) => { if (e.data && e.data.type === 'drt-secrets') hits.push(1); });
          setTimeout(() => { w.eval("opener.postMessage({type: 'drt-ask'}, location.origin)"); }, 300);
          setTimeout(() => { w.close(); resolve(hits.length); }, 900);
        })""")
        assert got == 0
        page.on("dialog", lambda d: d.accept())
        page.fill("#maxRuns", "1")
        page.click("#startBtn")
        page.wait_for_function("document.getElementById('actText').textContent.includes('を調査中')", timeout=8000)
        assert not page.is_visible("#runError")
        assert page.evaluate("JSON.parse(sessionStorage.getItem('drt_secrets_session')).openai_api_key") == "sk-later"
        # a phone: the whole line 「…」を調査中 is readable
        page.set_viewport_size({"width": 390, "height": 800})
        page.wait_for_timeout(200)
        fits = page.evaluate("(() => { const e = document.getElementById('actText');"
                             " return e.scrollWidth <= e.clientWidth + 1 && e.scrollHeight <= e.clientHeight + 1; })()")
        assert fits and "を調査中" in page.inner_text("#actText")
        wide = page.evaluate("""(() => { const w = innerWidth, out = [];
          document.querySelectorAll('body *').forEach(e => { const r = e.getBoundingClientRect();
            if (r.right > w + 1 && r.width > 0) out.push(e.tagName + '#' + e.id + ' ' + Math.round(r.right)); });
          return out; })()""")
        assert wide == [], wide
        assert errors == [], errors
    finally:
        browser.close()
        pw.stop()


# ---- second check of the fixes ---------------------------------------------

class TestStoreSecondRound:
    def _locked(self, monkeypatch):
        from pathlib import Path
        real = Path.replace
        monkeypatch.setattr(Path, "replace", lambda self, target: (_ for _ in ()).throw(PermissionError("locked")))
        return lambda: monkeypatch.setattr(Path, "replace", real)

    def _edit(self, store, fn):
        from openpyxl import load_workbook
        wb = load_workbook(store.path)
        fn(wb)
        time.sleep(0.02)
        wb.save(store.path)

    def test_two_saves_in_excel_while_a_write_is_pending(self, tmp_path, monkeypatch):
        store = ThemeStore(tmp_path / "auto_research")
        a = store.add_theme("国内の炭素繊維市場の動向", ar.SOURCE_MANUAL)
        store.add_theme("洋上風力発電の政策動向", ar.SOURCE_MANUAL)
        c = store.add_theme("全固体電池の量産化の技術課題", ar.SOURCE_MANUAL)
        store.wishes.append({"id": "w1", "text": "材料の話題", "added": ""})
        assert store.save()
        unlock = self._locked(monkeypatch)
        c["status"] = ar.STATUS_SKIPPED
        assert not store.save()

        def first(wb):
            wb["調査テーマ"].cell(row=2, column=6).value = "edit1"
            wb["調査テーマ"].append([None, "米国の関税政策が鉄鋼業に与える影響"])
            wb["希望"].append(["w2", "欧州の規制"])
        self._edit(store, first)
        store.load()
        assert "まだ書き込めていない" in store.warning          # still said on the page

        def second(wb):
            ws = wb["調査テーマ"]
            ws.cell(row=2, column=6).value = "edit2"
            ws.delete_rows(5)
            wb["希望"].delete_rows(3)
        self._edit(store, second)
        store.load()
        unlock()
        store.flush()
        assert store.warning == ""
        again = ThemeStore(tmp_path / "auto_research")
        assert [(t["theme"], t["status"], t["reason"]) for t in again.themes] == [
            (a["theme"], "予定", "edit2"), ("洋上風力発電の政策動向", "予定", ""), (c["theme"], "除外", "")]
        assert [w["text"] for w in again.wishes] == ["材料の話題"]

    def test_pending_changes_survive_a_file_that_was_unreadable_for_a_moment(self, tmp_path, monkeypatch):
        store = ThemeStore(tmp_path / "auto_research")
        a = store.add_theme("国内の炭素繊維市場の動向", ar.SOURCE_MANUAL)
        assert store.save()
        good = store.path.read_bytes()
        unlock = self._locked(monkeypatch)
        a["status"] = ar.STATUS_DONE
        new = store.add_theme("洋上風力発電の政策動向", ar.SOURCE_AUTO)
        assert not store.save()
        time.sleep(0.02)
        store.path.write_bytes(good[:100])
        store.load()
        assert store.load_failed
        time.sleep(0.02)
        store.path.write_bytes(good)
        store.load()
        unlock()
        store.flush()
        assert [(t["theme"], t["status"]) for t in ThemeStore(tmp_path / "auto_research").themes] == [
            (a["theme"], "完了"), (new["theme"], "予定")]

    def test_a_workbook_that_cannot_be_carried_over_is_kept_as_a_copy(self, tmp_path, monkeypatch):
        import openpyxl
        store = ThemeStore(tmp_path / "auto_research")
        store.add_theme("国内の炭素繊維市場の動向", ar.SOURCE_MANUAL)
        assert store.save()
        before = store.path.read_bytes()
        real = openpyxl.load_workbook
        # reading the rows works, opening the whole workbook (to keep its other sheets) does not
        monkeypatch.setattr(openpyxl, "load_workbook", lambda path, **kw: real(path, **kw) if kw.get("read_only")
                            else (_ for _ in ()).throw(ValueError("could not read worksheets")))
        store.themes[0]["status"] = ar.STATUS_SKIPPED
        assert store.save() and "として残し" in store.warning
        kept = list(store.folder.glob("themes.unreadable-*.xlsx"))
        assert len(kept) == 1 and kept[0].read_bytes() == before
        monkeypatch.setattr(openpyxl, "load_workbook", real)
        assert ThemeStore(tmp_path / "auto_research").themes[0]["status"] == "除外"

    def test_a_persons_own_columns_keep_their_values_and_types(self, tmp_path):
        import datetime
        from openpyxl import load_workbook
        store = ThemeStore(tmp_path / "auto_research")
        store.add_theme("国内の炭素繊維市場の動向", ar.SOURCE_MANUAL)
        store.save()

        def add(wb):
            ws = wb["調査テーマ"]
            for col, (head, value) in enumerate([("メモ", "first"), ("メモ", "second"), (None, "見出しなし"),
                                                 ("計算", "=LEN(B2)"), ("期限", datetime.datetime(2026, 12, 31)),
                                                 ("済", True), ("優先度", 3)], 13):
                ws.cell(row=1, column=col).value = head
                ws.cell(row=2, column=col).value = value
            ws.cell(row=2, column=12).value = 0                     # 優先: 0 is not a ★
        TestStoreSecondRound._edit(self, store, add)
        store.load()
        assert store.themes[0]["pinned"] == ""
        store.themes[0]["status"] = ar.STATUS_SKIPPED
        assert store.save()
        ws = load_workbook(store.path)["調査テーマ"]
        row = [ws.cell(row=2, column=c) for c in range(13, 20)]
        assert [c.value for c in row] == ["first", "second", "見出しなし", "=LEN(B2)",
                                          datetime.datetime(2026, 12, 31), True, 3]
        assert row[3].data_type == "f" and ws.cell(row=2, column=4).value == "除外"
        assert [ws.cell(row=1, column=c).value for c in range(13, 20)] == ["メモ", "メモ", None, "計算", "期限", "済", "優先度"]

    @pytest.mark.parametrize("mark,want", [("★", "★"), ("1", "★"), ("TRUE", "★"), ("○", "★"),
                                           ("0", ""), ("FALSE", ""), ("×", ""), ("-", "")])
    def test_what_counts_as_a_priority_mark(self, tmp_path, mark, want):
        store = ThemeStore(tmp_path / "auto_research")
        store.add_theme("国内の炭素繊維市場の動向", ar.SOURCE_MANUAL)
        store.save()
        self._edit(store, lambda wb: setattr(wb["調査テーマ"].cell(row=2, column=12), "value", mark))
        store.load()
        assert store.themes[0]["pinned"] == want

    def test_a_row_copied_above_the_original_does_not_take_its_place(self, tmp_path):
        store = ThemeStore(tmp_path / "auto_research")
        rec = store.add_theme("半導体サプライチェーン再編の動向", ar.SOURCE_MANUAL)
        rec.update(status=ar.STATUS_DONE, job_id="job123")
        store.save()

        def copy_above(wb):
            ws = wb["調査テーマ"]
            row = [c.value for c in ws[2]]
            ws.insert_rows(2)
            for c, v in enumerate(row, 1):
                ws.cell(row=2, column=c).value = v
            ws.cell(row=2, column=2).value = "ロボット産業の最新動向"
        self._edit(store, copy_above)
        store.load()
        new, old = store.themes
        assert (old["id"], old["status"], old["job_id"]) == (rec["id"], "完了", "job123")
        assert (new["theme"], new["status"], new["job_id"]) == ("ロボット産業の最新動向", "予定", "") and new["id"] != rec["id"]

    def test_the_header_row_is_found_or_the_file_is_left_alone(self, tmp_path):
        store = ThemeStore(tmp_path / "auto_research")
        store.add_theme("国内の炭素繊維市場の動向", ar.SOURCE_MANUAL)
        store.add_theme("洋上風力発電の政策動向", ar.SOURCE_MANUAL)
        store.save()

        def title_row(wb):
            wb["調査テーマ"].insert_rows(1)
            wb["調査テーマ"]["A1"] = "2026年度 調査テーマ一覧"
        self._edit(store, title_row)
        store.load()
        assert [t["theme"] for t in store.themes] == ["国内の炭素繊維市場の動向", "洋上風力発電の政策動向"]
        # the header row deleted: nothing is guessed, the file is treated as unreadable
        self._edit(store, lambda wb: wb["調査テーマ"].delete_rows(1, 2))
        store.load()
        assert store.load_failed and "見出しの行" in store.warning and len(store.themes) == 2


class TestRunnerSecondRound:
    def test_a_theme_running_in_another_server_is_left_alone(self, tmp_path):
        store = ThemeStore(tmp_path / "auto_research")
        store.add_theme("国内の炭素繊維市場の動向", ar.SOURCE_AUTO).update(status=ar.STATUS_RUNNING, job_id="job-b")
        store.save()
        rec = {"job_id": "job-b", "state": "running", "query": "q", "params_summary": {}, "result": {}}
        a, m, _, _ = _auto(tmp_path, manager=Manager(tmp_path, [rec]))
        assert a.state()["themes"][0]["status"] == "調査中"
        m.records = [dict(rec, state="interrupted")]
        assert a.state()["themes"][0]["status"] == "予定"

    def test_many_researched_wishes_do_not_block_drafting_without_an_llm(self, tmp_path):
        wishes = ["材料の話題", "欧州の規制", "米国産業のトレンド", "物流の自動化", "量子計算の応用", "創薬の最新技術"]
        past = [{"job_id": f"j{i}", "state": "completed", "query": f"{w}の最新動向と主要プレイヤー、今後の見通し",
                 "params_summary": {}, "result": {}, "finished_at": 1.0} for i, w in enumerate(wishes)]
        a, _, _, _ = _auto(tmp_path, manager=Manager(tmp_path, past), llm=FakeLLM(fail=True))
        for w in wishes:
            a.add_wish(w)
        added = a.draft_themes(CONN, 1)
        assert len(added) == 1 and added[0]["source"] == ar.SOURCE_TREND

    @pytest.mark.parametrize("a,b", [
        ("リチウムイオン電池の市場規模と主要企業", "ナトリウムイオン電池の市場規模と主要企業"),
        ("洋上風力発電のサプライチェーンの課題と国内企業の参入機会", "陸上風力発電のサプライチェーンの課題と国内企業の参入機会"),
        ("半導体前工程装置の市場動向と主要メーカーの戦略", "半導体後工程装置の市場動向と主要メーカーの戦略"),
        ("国内自動車メーカーにおける全固体電池の開発動向", "国内自動車メーカーにおける全固体電池の量産課題"),
    ])
    def test_a_different_subject_in_the_same_wording_is_a_different_theme(self, a, b):
        assert not ar.same_theme(a, b)

    def test_words_inside_other_words(self):
        assert ar.categorize("省エネ住宅の普及") != "政策・規制" and ar.categorize("環境省の補助金と省令の改正") == "政策・規制"
        assert ar.categorize("OpenAIの事業戦略") == "AI・デジタル"
        assert ar._markers("インドア農業の事業性")[0] == frozenset()

    def test_a_theme_cannot_be_removed_between_being_picked_and_started(self, tmp_path):
        a, m, _, _ = _auto(tmp_path)
        a.store.add_theme("国内の炭素繊維市場の動向", ar.SOURCE_MANUAL)
        a.store.add_theme("洋上風力発電の政策動向", ar.SOURCE_MANUAL)
        a.store.add_theme("全固体電池の量産化の技術課題", ar.SOURCE_MANUAL)
        a.store.save()
        seen, start = [], m.start

        def slow_start(params):
            tid = params["auto_research"]
            seen.append((a.theme_action(tid, "delete"), a.theme_action(tid, "skip"), a.state()["themes"][0]["status"]))
            return start(params)
        m.start = slow_start
        assert a.start(CONN, 1)["ok"]
        assert _wait(lambda: a.current and a.current.get("job_id"))
        assert seen == [(False, False, "調査中")] and a.state()["themes"][0]["job_id"] == "job-1"
        m.finish_all()
        assert _wait(lambda: not a.running)
        assert a.state()["themes"][0]["status"] == "完了"

    def test_the_line_goes_back_to_the_research_after_a_search_on_the_page(self, tmp_path):
        a, m, _, _ = _auto(tmp_path)
        for t in ("国内の炭素繊維市場の動向", "洋上風力発電の政策動向", "全固体電池の量産化の技術課題"):
            a.store.add_theme(t, ar.SOURCE_MANUAL)
        a.store.save()
        assert a.start(CONN, 1)["ok"]
        assert _wait(lambda: a.current and a.current.get("job_id"))
        assert a.run_in_background("trends", CONN)
        assert _wait(lambda: not a.state()["busy"])
        assert _wait(lambda: a.state()["activity"]["text"] == "「国内の炭素繊維市場の動向」を調査中")
        m.finish_all()
        assert _wait(lambda: not a.running)


class TestLibrarySecondRound:
    def test_checks_are_not_listed_and_an_unfinished_record_is_read_again(self, tmp_path):
        report = tmp_path / "job-a" / "reports" / "r.md"
        report.parent.mkdir(parents=True)
        report.write_text("ペロブスカイト 変換効率 " * 20, encoding="utf-8")
        half = {"job_id": "job-a", "query": "次世代太陽電池の開発動向", "state": "completed", "params_summary": {},
                "result": None, "finished_at": None}
        check = {"job_id": "job-v", "query": "検証のみ: 次世代太陽電池の開発動向", "state": "completed",
                 "params_summary": {"verify": {"x": 1}}, "result": {"kind": "verify"}, "finished_at": 3.0}
        a, m, _, _ = _auto(tmp_path, manager=Manager(tmp_path, [half, check]))
        lib = a.library()
        assert lib["count"] == 1 and "ペロブスカイト" not in lib["keywords"]
        m.records = [dict(half, result={"report_path": str(report)}, finished_at=2.0), check]
        assert "ペロブスカイト" in a.library()["keywords"]
