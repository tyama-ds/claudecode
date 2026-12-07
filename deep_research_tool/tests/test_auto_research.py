"""
Auto research (v1.16.0): the theme queue in Excel, drafting from trends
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
