"""
The 考察 stage (skill insight) wired into ``DeepResearchTool.run`` (stage C,
WP5a), end to end with the real Researcher, figure planning, insight pass,
finalization loop and renderers; only the LLM, the Web and DNS are fakes
(rule based, counted per stage).

- off (the default): pro and saving runs are the runs before the stage
  existed — the prompts, the files, the run_config snapshot, the result
  keys, the progress plan, the stage checkpoints, the budget and the
  Markdown report (pro as on b21da61; saving as on b21da61 plus the one
  approved change D9, the key numbers without derived values);
- on: V1 / V2 / V3 × markdown / html / pdf / docx × verification on / off —
  the chapter sits after the body and before the appendices, the
  artifact check passes, its [n] resolve and the References list the
  check pages; the verification never reads the chapter or the check
  pages; at most 6 LLM calls under saving;
- the time gates of a saving run (budget exceeded: MEDIUM, start gate:
  LOW), both with the calculation layer only and no LLM call;
- resume after the marked stage (no new call, the same chapter), an
  unmarked rerun (no orphan evidence), stale marked entries removed
  before the stages that read the chapters;
- verify-only (the chapter stays exempt, no insight call), the re-output,
  a revision (the request decides), an external engine (skipped, LOW),
  the store's fallback order, the DeepThink / manual-mode notes.

No test contacts an LLM server, a DNS server or the Web.
"""

import hashlib
import json
import re
import socket
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("matplotlib")

from deep_research_tool.main import DeepResearchTool                         # noqa: E402
from deep_research_tool.tests.test_figure_first_e2e import (                  # noqa: E402,F401
    FILLER, QUERY, REQUIREMENTS, FigureLLM, Search, _need_japanese_pdf, build_tool,
    classic_digests, flat_text, no_web, normalized, squeeze)
from deep_research_tool.utils.cancellation import RunCancelled                # noqa: E402
from deep_research_tool.utils.helpers import ResearchWarnings                 # noqa: E402

CHECK = "https://check.example.org/"
INTRO = "この章は本文とは別に"
LIMITS_HEAD = "この章の範囲と限界"

# one distinct hypothesis per lens, and how the check page answers it
LENS_HYPOTHESES = {
    "economics": "原料価格の上昇が続けば、各社の採算が悪化して増産投資が遅れるのではないか",
    "history": "過去の素材ブームと同じく、需要の急増の後に供給過剰の時期が来るのではないか",
    "engineering": "量産設備の立ち上げが遅れ、需要の伸びに供給が追いつかない可能性がある",
    "regulation": "環境規制の強化が軽量素材の採用を後押しし、需要を押し上げているのではないか",
    "competition": "新規参入が増えると、上位メーカーの売上高の伸びが鈍るのではないか",
    "base_rate": "企業の成長見通しは実績より楽観的になりやすく、伸び率が下方修正されるのではないか",
}
VERDICTS = {"history": "supports", "regulation": "refutes", "competition": "insufficient"}


def page_sentence(lens):
    """The check page's sentence: the hypothesis as a reported finding."""
    core = re.sub(r"(?:のではないか|可能性がある)$", "", LENS_HYPOTHESES[lens])
    return f"{lens}の分野の調査では、{core}と報告されている。"


class InsightLLM(FigureLLM):
    """FigureLLM plus the insight pass: lens replies (視点ID:) with one
    hypothesis based on a ledger id of the prompt, judge replies (仮説ID:)
    quoting the check page. ``cancel_on``: the user cancels when the first
    call of that kind starts (every later call raises)."""

    def __init__(self, cancel_on=None, event=None, **kw):
        super().__init__(**kw)
        self.cancel_on, self.event = cancel_on, event

    def kind_of(self, prompt, system):
        if re.search(r"^(?:視点ID|Lens ID): ", prompt, re.M):
            return "lens"
        if re.search(r"^(?:仮説ID|Hypothesis ID): ", prompt, re.M):
            return "check"
        return super().kind_of(prompt, system)

    def generate(self, prompt, system_prompt=None, **kwargs):
        if self.cancel_on is not None:
            if self.kind_of(prompt, system_prompt or "") == self.cancel_on:
                self.event.set()
            if self.event.is_set():
                raise RunCancelled("cancelled by user")
        return super().generate(prompt, system_prompt=system_prompt, **kwargs)

    def _lens(self, prompt):
        lens = re.search(r"^(?:視点ID|Lens ID): (\S+)", prompt, re.M).group(1)
        ledger = prompt.split("# 台帳", 1)[-1].split("# 守ること", 1)[0]
        ids = sorted(set(re.findall(r"(?<![A-Za-z0-9])([xkfc]\d{3,4})(?![0-9])", ledger)),
                     key=lambda i: ("xkfc".index(i[0]), i))
        return json.dumps({"hypotheses": [{
            "statement": LENS_HYPOTHESES[lens], "because": ids[:1],
            "if_true": "見通しの前提が変わる", "disconfirm": "逆の動きが続いているという記述",
            "query": f"炭素繊維 需要 {lens} 検証", "effect": "breaks_premise"}]}, ensure_ascii=False)

    def _check(self, prompt):
        for block in re.finditer(r"^\[(P\d)\] .*\n<<<\n([\s\S]*?)\n>>>", prompt, re.M):
            m = re.search(r"([a-z_]+)の分野の調査では、[^。]*と報告されている", block.group(2))
            if m:
                verdict = VERDICTS.get(m.group(1), "supports")
                quote = m.group(0) if verdict != "insufficient" else ""
                return json.dumps({"verdict": verdict, "page": block.group(1), "quote": quote,
                                   "reason": "資料の記述"}, ensure_ascii=False)
        return json.dumps({"verdict": "insufficient", "page": "P1", "quote": "", "reason": "記述なし"},
                          ensure_ascii=False)


class InsightSearch(Search):
    """Search plus one check page per lens (queries with 検証)."""

    def search(self, query, max_results=10, **kw):
        if "検証" in query:
            self.searched.append(query)
            lens = query.split()[2]
            return [SimpleNamespace(url=CHECK + lens, title=f"{lens}の調査", snippet="")]
        return super().search(query, max_results, **kw)

    def get_page_content(self, url, **kw):
        if url.startswith(CHECK):
            self.fetched.append(url)
            lens = url[len(CHECK):]
            return SimpleNamespace(url=url, title=f"{lens}の調査",
                                   text_content=page_sentence(lens) + FILLER * 6,
                                   html_content="", images=[], links=[], metadata={})
        return super().get_page_content(url, **kw)

    def check_queries(self):
        return [q for q in self.searched if "検証" in q]


@pytest.fixture(scope="module", autouse=True)
def fake_dns():
    """The check pages pass the public-URL guard without a DNS lookup."""
    from deep_research_tool.utils import url_guard
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(url_guard.socket, "getaddrinfo",
                   lambda host, port, *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "",
                                                 ("93.184.216.34", 0))])
        yield


def build(out, llm=None, search=None, **kw):
    return build_tool(out, llm or InsightLLM(), search or InsightSearch(), **kw)


def run_on(out, llm=None, search=None, **kw):
    tool = build(out, llm, search, insight=True, **kw)
    result = tool.run(query=QUERY, requirements=REQUIREMENTS)
    return tool, result


def insight_calls(llm):
    return llm.count("lens") + llm.count("check")


def record_of(out, sid):
    return json.loads((Path(out) / f"insight_{sid}.json").read_text(encoding="utf-8"))


def session_of(out, sid):
    return json.loads((Path(out) / f"session_{sid}.json").read_text(encoding="utf-8"))


def chapter_sources(record):
    return {int(s["n"]): s["url"] for s in (record.get("chapter") or {}).get("sources") or []}


def warnings_of(result, source="Insight"):
    return [(w["severity"], w["message"]) for w in result["warnings"] if w.get("source") == source]


# --------------------------------------------------------------------------
# reading a report
# --------------------------------------------------------------------------

def markdown_references(text):
    """{n: url} of a Markdown report's reference list (V1 [^n]: / V2 n.)."""
    tail = re.split(r"^## (?:References|参考文献)\s*$", text, flags=re.M)[-1]
    refs = {}
    for line in tail.splitlines():
        m = re.match(r"^(?:\[\^(\d+)\]:|(\d+)\.)\s.*?(https?://\S+?)(?:\)|\s|$)", line)
        if m:
            refs[int(m.group(1) or m.group(2))] = m.group(3)
    return refs


def markdown_chapter(text):
    start = text.index(INTRO)
    head = text.rfind("\n## ", 0, start)
    nxt = text.find("\n## ", start)
    return text[head + 1: nxt if nxt >= 0 else len(text)]


def assert_chapter_in_place(flat):
    """After the body (its figure paragraphs, chapter 2's heading), before
    every appendix and the references."""
    start, end = flat.index(squeeze(INTRO)), flat.index(squeeze(LIMITS_HEAD))
    assert start < end
    body_text = flat.index("図1は")
    assert body_text < start and flat.rfind("出荷量の動向", 0, start) > body_text
    for marker in ("付録", "References", "参考文献"):
        for m in re.finditer(re.escape(marker), flat):
            assert not body_text < m.start() < end, f"{marker} at {m.start()} inside the body / chapter"
    refs = max(flat.rfind("References"), flat.rfind("参考文献"))
    assert refs > end
    return start, end, refs


# --------------------------------------------------------------------------
# off: the runs before the stage existed
# --------------------------------------------------------------------------

def _digest(obj, out):
    text = normalized(json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str), out)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def off_snapshot(tool, result, llm, out):
    """What an insight-off run must keep: digests of its prompts, files,
    run_config snapshot, result keys, progress plan, stage checkpoints,
    performance keys, budget and Markdown report (folders, dates and ids
    normalized; the call ORDER and the elapsed minutes are left out —
    parallel figure work and the wall clock make them vary from run to
    run on every commit)."""
    sid = result["session_id"]
    out = Path(out)
    digests, _files = classic_digests(llm, out)
    session = json.loads((out / f"session_{sid}.json").read_text(encoding="utf-8"))
    state = json.loads((out / f"run_state_{sid}.json").read_text(encoding="utf-8"))
    perf = json.loads((out / f"performance_{sid}.json").read_text(encoding="utf-8"))
    budget_path = out / f"budget_{sid}.json"
    budget = json.loads(budget_path.read_text(encoding="utf-8")) if budget_path.is_file() else None
    if budget:
        budget.pop("elapsed_minutes", None)
    # the wall-clock minutes a resume carries over vary from run to run
    run_config = {k: v for k, v in session["run_config"].items() if k != "scale_elapsed_minutes"}
    plan = tool.progress_plan
    parts = {
        "prompts": digests["prompts"],
        "files": digests["files"],
        "run_config": run_config,
        "result_keys": sorted(result),
        "saved_artifacts": sorted(result["saved_artifacts"]),
        "progress_plan": [(k, [round(x, 6) for x in plan.ranges[k]]) for k in plan.order],
        "run_state": [list(state["stages"]), sorted(state["artifacts"])],
        "performance": [sorted(perf), perf.get("llm_calls_by_stage")],
        "budget": budget,
        "report": Path(result["report_path"]).read_text(encoding="utf-8"),
        "length": result["length"],
    }
    return {k: (v if k in ("prompts", "files") else _digest(v, out)) for k, v in parts.items()}


# recorded with off_snapshot (two runs each, identical): pro on b21da61
# (the same on 55cd4f5); saving on 55cd4f5 = b21da61 plus D9 — b21da61
# differs only in "prompts" (20ace088…), "report" (126b0e33…) and
# "length" (facdaf34…): its summary's key numbers were derived CAGR values
GOLDEN_OFF = {
    "pro": {
        "budget": "74234e98afe7498fb5daf1f36ac2d78acc339464f950703b8c019892f982b90b",
        "files": "0bea1b34a67f7006e13c6e906cb174fa59800845254f1e7ba0d73cf303b1fce9",
        "length": "10f70f52b642f191f53d41addc6aeb62aaaa553ee944946577548e4e9c3d8f85",
        "performance": "c9878682eb6f7311d386dc1d3e00f1972199f6f4329e6a9d5a4ccaa6ecba7afb",
        "progress_plan": "3e29286ba26f614218b094271a2810c033ec124cecd4d132dc801cc6b624e97a",
        "prompts": "cb8894c8b5af51f21e38175f4043ad6d4751c35df97fe52f12983ed272e9e522",
        "report": "a9597efc90ab6402882779a447dbd568f95887b52b36e0509ad5496eef6d6431",
        "result_keys": "ac93febe1e4026840152968f53baad8478a6d81926bd1dde2c52a31b361451de",
        "run_config": "862819e17b34a90da38375e25bac8d060342446a5fbe59d56c72e6801d4657eb",
        "run_state": "a869de85f6220e8895096ba3e6dd0f57829a52c28168bfe29a4f8dc5f156ac4d",
        "saved_artifacts": "75138ec568a12b1b5d9cdc014833eaf34ffe7aac7fd5d32d858d7cda231f94d3",
    },
    "saving": {
        "budget": "0baf07071278ef35a413bcdc8d293c5001d68739398fab5785d33b75ef90bdd9",
        "files": "7aff340a56b042614ed21343c4efa847a3b1858a990a2de6c387af68ca34325d",
        "length": "b374835676ee36028fcc181138db12a45bc2f84db158743f49c244c8df566128",
        "performance": "45c3657a989a3b5191abb7bda70e51cd6a0579b8d7e7adcf00e887a56f5b4758",
        "progress_plan": "3e29286ba26f614218b094271a2810c033ec124cecd4d132dc801cc6b624e97a",
        "prompts": "01c23f128ee59f25bc2692b7f0909187b67ac535a3b1c4acebb9315911a2f8d2",
        "report": "14ddf1713936f6342a2d287753f70c909db707480eecce5ddf406664410434d2",
        "result_keys": "ee94de0efa458068a7945a61a554f3c13bb35911d5ac64e844deb1b760309688",
        "run_config": "4ebea35ad821a633b04ddcc4acf68b2401903c2a5eb9186fa4789eabe5334015",
        "run_state": "a869de85f6220e8895096ba3e6dd0f57829a52c28168bfe29a4f8dc5f156ac4d",
        "saved_artifacts": "aad5324aa42c66903b228a3cb33dda596339a6d86c6429fa0f81f87a12244129",
    },
}


@pytest.mark.parametrize("scale", ["pro", "saving"])
def test_off_is_the_run_before_the_stage(tmp_path, monkeypatch, scale):
    def never(*a, **k):
        raise AssertionError("the insight stage was entered")
    monkeypatch.setattr(DeepResearchTool, "_run_insight_stage", never)
    tool = build(tmp_path, report_scale=scale, parallel_max_workers=1)
    assert tool.config.research.insight is False                   # the default
    result = tool.run(query=QUERY, requirements=REQUIREMENTS)
    llm = tool.llm_client
    sid = result["session_id"]
    assert result["run_status"] == "completed" and insight_calls(llm) == 0
    # nothing of the stage: no file, key, slice, checkpoint or record
    assert not list(tmp_path.glob("insight_*"))
    assert "insight" not in result and "insight" not in result["performance"]
    assert not {"insight", "insight_log"} & set(result["saved_artifacts"])
    assert "insight" not in tool.progress_plan.order
    state = json.loads((tmp_path / f"run_state_{sid}.json").read_text(encoding="utf-8"))
    assert "insight" not in state["stages"] and "insight" not in state["artifacts"]
    run_config = session_of(tmp_path, sid)["run_config"]
    assert not {"insight", "insight_max_lenses", "insight_max_checks", "insight_max_seconds",
                "vlm"} & set(run_config)
    assert not any(sd.get("layer_chapter") for sd in session_of(tmp_path, sid)["section_contents"].values()
                   if isinstance(sd, dict))
    snap = off_snapshot(tool, result, llm, tmp_path)
    assert snap == GOLDEN_OFF[scale]


# --------------------------------------------------------------------------
# on: every version, format and verification setting
# --------------------------------------------------------------------------

FORMATS = ["markdown", "html", "pdf", "docx"]


@pytest.fixture(scope="module")
def on_runs(tmp_path_factory):
    cache = {}

    def get(version="v1", fmt="markdown", verify=True, **kw):
        key = (version, fmt, verify) + tuple(sorted(kw.items()))
        if key not in cache:
            out = tmp_path_factory.mktemp(f"{version}_{fmt}_{int(verify)}")
            tool, result = run_on(out, report_generator_version=version, output_format=fmt,
                                  enable_verification=verify, **kw)
            cache[key] = SimpleNamespace(out=out, tool=tool, result=result, llm=tool.llm_client,
                                         search=tool.search_client)
        return cache[key]
    return get


@pytest.mark.parametrize("verify", [True, False], ids=["verified", "unverified"])
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("version", ["v1", "v2", "v3"])
def test_the_chapter_in_every_version_and_format(on_runs, version, fmt, verify):
    if fmt == "pdf" and version != "v3":
        _need_japanese_pdf()
    r = on_runs(version, fmt, verify)
    result, llm, out = r.result, r.llm, r.out
    sid = result["session_id"]
    assert result["run_status"] == "completed"
    if verify:
        assert result["semantic_artifact_check"] == "pass"
    summary = result["insight"]
    assert summary["status"] == "complete" and summary["key"] == "3" and summary["chapter_chars"] > 0
    assert summary["hypotheses"]["selected"] == 3
    assert (summary["hypotheses"]["supported"], summary["hypotheses"]["refuted"],
            summary["hypotheses"]["unconfirmed"]) == (1, 1, 1)
    # saving: 3 lenses + 3 checks, one search each
    assert llm.count("lens") == 3 and llm.count("check") == 3 and summary["llm_calls"] == 6
    assert len(r.search.check_queries()) == 3
    assert result["performance"]["llm_calls_by_stage"]["insight"] == 6
    assert Path(summary["record"]).is_file() and Path(summary["log"]).is_file()
    assert result["saved_artifacts"]["insight"] == summary["record"]
    assert result["saved_artifacts"]["insight_log"] == summary["log"]
    assert "insight" in r.tool.progress_plan.order
    # the session keeps the chapter as a marked, render-only entry
    record = record_of(out, sid)
    entry = session_of(out, sid)["section_contents"]["3"]
    assert entry["layer_chapter"] == "insight" and entry["extracted_content"] == []
    assert entry["sources"] == [s["url"] for s in record["chapter"]["sources"]]
    check_urls = sorted(u for u in entry["sources"] if u.startswith(CHECK))
    assert check_urls == [CHECK + "history", CHECK + "regulation"]       # the quoted pages
    # in the artifact: after the body, before the appendices and the references
    flat = flat_text(result["report_path"])
    start, end, refs = assert_chapter_in_place(flat)
    for label in ("【計算】", "【事実】", "【仮説・裏づけあり】", "【仮説・反証あり】", "【仮説・未確認】"):
        assert squeeze(label) in flat[start:end], label
    for url in check_urls:
        assert url in flat[refs:], url
    if version == "v1" and Path(result["report_path"]).suffix in (".md", ".html"):
        # the numbered chapter is in the table of contents too
        text = Path(result["report_path"]).read_text(encoding="utf-8")
        toc = ("- [3. 考察 ― 計算と別の視点からの仮説](#" if result["report_path"].endswith(".md")
               else '<a href="#3">3. 考察 ― 計算と別の視点からの仮説</a>')
        assert toc in text
    if Path(result["report_path"]).suffix == ".md":
        text = Path(result["report_path"]).read_text(encoding="utf-8")
        chapter = markdown_chapter(text)
        cited = {int(n) for n in re.findall(r"\[\^?(\d+)\]", chapter)}
        listed = markdown_references(text)
        assert cited and cited <= set(listed)
        assert {listed[n] for n in cited} == set(entry["sources"])
        assert all("[SOURCE" not in line or line.lstrip("- ").startswith("【事実】")
                   for line in chapter.splitlines())
    if verify:
        # the verification never read the chapter, nor judged the body
        # with a check page (D6 / D7)
        assert not any(INTRO in p or "【仮説" in p for p in llm.prompts("extract"))
        assert not any("の分野の調査では" in p or CHECK in p for p in llm.prompts("judge"))
        assert not any(INTRO in p for p in llm.prompts("edit"))


def test_the_chapter_is_outside_the_body_length(tmp_path):
    """The unverified paths count the chapters themselves: 考察 (marked in
    the session) and 付録E are not body (the verified path takes the
    runner's count, which leaves them out too)."""
    from deep_research_tool.report.finalization import count_body_chars
    tool = build(tmp_path, insight=True)
    tool.finalization_outcome = None
    tool.report_generator = None
    body, chapter = "あ" * 100, "【計算】" + "い" * 300
    session = SimpleNamespace(section_contents={
        "1": {"content": body},
        "3": {"content": chapter, "layer_chapter": "insight"},
        "付録E": {"content": "う" * 50, "layer_chapter": "image_estimate"}})
    v2 = SimpleNamespace(chapters={sid: SimpleNamespace(content=sd["content"])
                                   for sid, sd in session.section_contents.items()})
    assert tool._length_summary(session, v2)["body_chars"] == count_body_chars(body)
    assert tool._length_summary(session)["body_chars"] == count_body_chars(body)
    # an unmarked chapter of the same text is body
    session.section_contents["3"].pop("layer_chapter")
    assert tool._length_summary(session)["body_chars"] == count_body_chars(body) + count_body_chars(chapter)


# --------------------------------------------------------------------------
# the time gates of a saving run
# --------------------------------------------------------------------------

def run_with_clock(out, minutes):
    """A saving run whose clock reads ``minutes`` when the insight stage starts."""
    clock = {"t": 0.0}
    tool = build(out, insight=True)
    tool.scale_clock = lambda: clock["t"]
    stage = tool._run_insight_stage

    def at_minutes(*a, **k):
        clock["t"] = minutes * 60.0
        return stage(*a, **k)
    tool._run_insight_stage = at_minutes
    result = tool.run(query=QUERY, requirements=REQUIREMENTS)
    return tool, result


@pytest.mark.parametrize("minutes, severity, reason", [
    (41.0, "MEDIUM", "time_budget"),          # past the 40-minute budget
    (26.0, "LOW", "start_gate"),              # past 60 % of it
])
def test_a_late_saving_run_prints_the_calculation_layer_only(tmp_path, minutes, severity, reason):
    tool, result = run_with_clock(tmp_path, minutes)
    llm = tool.llm_client
    assert insight_calls(llm) == 0 and tool.search_client.check_queries() == []
    summary = result["insight"]
    assert summary["status"] == "calc_only" and summary["llm_calls"] == 0
    assert summary["skipped"] == [{"what": "hypotheses", "reason": reason}]
    message = ("時間の目安（約40分）を超えたため、考察の仮説（別の視点）を省きました。" if reason == "time_budget"
               else "時間の目安に近いため、考察の仮説を省き、計算の層だけを載せました。")
    source = "ReportScale" if reason == "time_budget" else "Insight"
    assert (severity, message) in warnings_of(result, source)
    skipped = result["scale"]["skipped_stages"]
    assert ("insight" in skipped) if reason == "time_budget" else ("insight_hypotheses" in skipped)
    text = Path(result["report_path"]).read_text(encoding="utf-8")
    chapter = markdown_chapter(text)
    # calculation lines, no hypothesis section or line (the introduction
    # still explains every label)
    assert re.search(r"^- 【計算】", chapter, re.M)
    assert not re.search(r"^\s*- 【仮説・[^】]*】（視点", chapter, re.M) and "### 別の視点からの仮説" not in chapter
    # the limits line says what happened (past the budget / near it)
    assert ("時間の目安を超えたため、仮説を省きました。" if reason == "time_budget"
            else "時間の目安に近いため、仮説を省きました。") in chapter
    assert result["run_status"] == "completed" and result["semantic_artifact_check"] == "pass"


# --------------------------------------------------------------------------
# resume
# --------------------------------------------------------------------------

def test_resume_after_the_marked_stage_makes_no_new_call_and_keeps_the_chapter(tmp_path):
    # the user cancels right after the stage is marked done: the run stops
    # at the next stage boundary (the verification's cancel checkpoint)
    event = threading.Event()
    tool = build(tmp_path, insight=True)
    mark = tool._mark_stage

    def mark_then_cancel(stage, **kw):
        mark(stage, **kw)
        if stage == "insight":
            event.set()
    tool._mark_stage = mark_then_cancel
    with pytest.raises(RunCancelled):
        tool.run(query=QUERY, requirements=REQUIREMENTS, cancel_event=event)
    sid = tool.researcher.get_session().session_id
    first = record_of(tmp_path, sid)
    assert first["chapter"]["chars"] > 0
    state = json.loads((tmp_path / f"run_state_{sid}.json").read_text(encoding="utf-8"))
    assert "insight" in state["stages"] and "verification" not in state["stages"]

    search = InsightSearch()
    tool2 = build(tmp_path, InsightLLM(), search)          # this request: insight off
    result = tool2.run(query=QUERY, requirements=REQUIREMENTS,
                       resume_from=str(tmp_path / f"session_{sid}.json"))
    llm = tool2.llm_client
    assert tool2.config.research.insight is True            # the session's record decides
    assert insight_calls(llm) == 0 and search.check_queries() == []
    assert "insight" in result["resume_plan"]["stages_skipped"]
    second = record_of(tmp_path, sid)
    assert second["chapter"] == first["chapter"]
    assert result["insight"]["chapter_chars"] == first["chapter"]["chars"]
    # this run made no insight call: the earlier attempt's figures are kept apart
    summary = result["insight"]
    assert summary["reused"] is True and (summary["llm_calls"], summary["searches"], summary["fetches"]) == (0, 0, 0)
    assert summary["earlier_attempt"]["llm_calls"] == 6 and summary["earlier_attempt"]["seconds"]
    assert result["performance"]["insight"]["seconds"] == {}
    text = Path(result["report_path"]).read_text(encoding="utf-8")
    for line in ("【仮説・裏づけあり】", "【仮説・反証あり】", "【仮説・未確認】"):
        assert line in markdown_chapter(text)
    assert result["run_status"] == "completed" and result["semantic_artifact_check"] == "pass"


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_a_resume_after_the_verification_restores_the_chapter_once(tmp_path, version):
    """The session holds the marked entry of the verified run; the resume
    drops it, rebuilds it from the record under the same key and restores
    the frozen body: no insight, extraction or judge call."""
    _tool, parent = run_on(tmp_path, report_generator_version=version)
    sid = parent["session_id"]
    before = markdown_chapter(Path(parent["report_path"]).read_text(encoding="utf-8"))
    search = InsightSearch()
    tool = build(tmp_path, InsightLLM(), search, report_generator_version=version)
    result = tool.run(query=QUERY, requirements=REQUIREMENTS,
                      resume_from=str(tmp_path / f"session_{sid}.json"))
    llm = tool.llm_client
    skipped = result["resume_plan"]["stages_skipped"]
    assert "insight" in skipped and "verification" in skipped
    assert insight_calls(llm) == 0 and search.check_queries() == []
    assert not llm.prompts("extract") and not llm.prompts("judge")
    text = Path(result["report_path"]).read_text(encoding="utf-8")
    assert text.count(INTRO) == 1 and markdown_chapter(text) == before
    assert result["insight"]["key"] == "3"
    assert_chapter_in_place(flat_text(result["report_path"]))
    assert result["run_status"] == "completed" and result["semantic_artifact_check"] == "pass"


def test_an_unmarked_stage_runs_again_without_orphan_evidence(tmp_path):
    event = threading.Event()
    tool = build(tmp_path, InsightLLM(cancel_on="check", event=event), insight=True)
    with pytest.raises(RunCancelled):
        tool.run(query=QUERY, requirements=REQUIREMENTS, cancel_event=event)
    sid = tool.researcher.get_session().session_id
    state = json.loads((tmp_path / f"run_state_{sid}.json").read_text(encoding="utf-8"))
    assert "insight" not in state["stages"]
    evidence = tmp_path / "evidence" / f"evidence_{sid}.json"
    assert CHECK not in evidence.read_text(encoding="utf-8")       # registered only at the end

    tool2 = build(tmp_path, insight=True)
    result = tool2.run(query=QUERY, requirements=REQUIREMENTS,
                       resume_from=str(tmp_path / f"session_{sid}.json"))
    assert tool2.llm_client.count("lens") == 3 and tool2.llm_client.count("check") == 3
    checks = [ev for ev in tool2.researcher.get_evidence_locker().get_all_evidence()
              if ev.url.startswith(CHECK)]
    cited = set(session_of(tmp_path, sid)["section_contents"]["3"]["sources"])
    assert len({ev.url for ev in checks}) == len(checks)                   # each page once
    assert {ev.url for ev in checks} == {u for u in cited if u.startswith(CHECK)}   # none orphaned
    assert result["run_status"] == "completed" and result["semantic_artifact_check"] == "pass"


def test_a_stale_marked_entry_is_removed_before_the_stages(tmp_path):
    _tool, parent = run_on(tmp_path, enable_verification=False)
    sid = parent["session_id"]
    path = tmp_path / f"session_{sid}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["section_contents"]["9"] = {"title": "古い考察", "content": "STALE-CHAPTER", "sources": [],
                                     "extracted_content": [], "layer_chapter": "insight"}
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    # the figures and the rest are run again
    (tmp_path / f"run_state_{sid}.json").unlink()

    tool = build(tmp_path, insight=True, enable_verification=False)
    seen = []
    real = tool._figure_first_after_research

    def spy(session, locker):
        seen.append({k: sd.get("layer_chapter") for k, sd in session.section_contents.items()
                     if isinstance(sd, dict)})
        return real(session, locker)
    tool._figure_first_after_research = spy
    result = tool.run(query=QUERY, requirements=REQUIREMENTS, resume_from=str(path))
    assert seen and not any(seen[0].values()) and "3" not in seen[0] and "9" not in seen[0]
    text = Path(result["report_path"]).read_text(encoding="utf-8")
    assert "STALE-CHAPTER" not in text and text.count(INTRO) == 1
    assert result["insight"]["key"] == "3"


# --------------------------------------------------------------------------
# verify-only, re-output, revision
# --------------------------------------------------------------------------

@pytest.mark.parametrize("verified", [True, False])
def test_verify_only_keeps_the_chapter_exempt_with_no_insight_call(tmp_path, verified):
    _tool, parent = run_on(tmp_path, enable_verification=verified)
    sid = parent["session_id"]
    chapter = session_of(tmp_path, sid)["section_contents"]["3"]["content"]
    tool = build(tmp_path)                                  # the request: insight off
    result = tool.verify_report(session_path=parent["saved_artifacts"]["session"])
    llm = tool.llm_client
    assert insight_calls(llm) == 0 and tool.search_client.check_queries() == []
    assert tool.config.research.insight is True                    # the report's record
    assert any(sev == "LOW" and "検証のみの実行では skill insight" in msg
               for sev, msg in warnings_of(result))
    assert not any(INTRO in p or "【仮説" in p for p in llm.prompts("extract"))
    assert not any(INTRO in p for p in llm.prompts("edit"))
    after = session_of(tmp_path, sid)["section_contents"]["3"]
    assert after["layer_chapter"] == "insight"
    # unedited: the same lines (the citation numbers are display numbers now)
    strip = lambda t: re.sub(r"\[(?:SOURCE |\^)?\d+\]", "[n]", t)              # noqa: E731
    assert strip(after["content"]) == strip(chapter)
    flat = flat_text(result["report_path"])
    assert squeeze(INTRO) in flat and result["semantic_artifact_check"] == "pass"


def test_the_re_output_keeps_the_chapter(tmp_path):
    from deep_research_tool.main import regenerate_from_session
    _tool, parent = run_on(tmp_path)
    out = regenerate_from_session(parent["saved_artifacts"]["session"], output_format="markdown",
                                  mode="full", output_dir=str(tmp_path / "again"))
    text = Path(out["report_path"]).read_text(encoding="utf-8")
    assert INTRO in text and "【仮説・反証あり】" in text and "3" in out["chapters"]
    refs = markdown_references(text)
    assert CHECK + "history" in refs.values() and CHECK + "regulation" in refs.values()


@pytest.mark.parametrize("on", [True, False])
def test_a_revision_follows_the_request(tmp_path, on):
    _tool, parent = run_on(tmp_path)
    tool = build(tmp_path, insight=on)
    child = tool.revise_report(parent_session_path=parent["saved_artifacts"]["session"],
                               feedback="第2章を地域別に詳しく", mode="revise")
    llm = tool.llm_client
    sid = child["session_id"]
    run_config = session_of(tmp_path, sid)["run_config"]
    text = Path(child["report_path"]).read_text(encoding="utf-8")
    if on:
        # computed again for the revised report (never carried over)
        assert llm.count("lens") == 3 and llm.count("check") == 3
        assert child["insight"]["status"] == "complete" and run_config["insight"] is True
        assert text.count(INTRO) == 1
    else:
        assert insight_calls(llm) == 0 and "insight" not in child and "insight" not in run_config
        assert INTRO not in text and not (tmp_path / f"insight_{sid}.json").exists()
    assert child["run_status"] == "completed" and child["semantic_artifact_check"] == "pass"


# --------------------------------------------------------------------------
# where the stage does not run
# --------------------------------------------------------------------------

def test_an_external_engine_skips_the_stage_with_a_note(tmp_path):
    tool = build(tmp_path, insight=True, research_engine="mock-fast", engine_options={"delay": 0.0},
                 enable_verification=False)
    result = tool.run(query=QUERY, requirements=REQUIREMENTS)
    assert insight_calls(tool.llm_client) == 0
    assert result["insight"] == {"skipped": "外部の調査エンジンでは実行しません"}
    assert ("LOW", "外部の調査エンジンでは skill insight（考察）は実行しません") in warnings_of(result)
    assert "insight" not in tool.progress_plan.order
    assert not list(tmp_path.glob("insight_*")) and INTRO not in \
        Path(result["report_path"]).read_text(encoding="utf-8")


def test_the_manual_mode_says_it_does_not_run(monkeypatch):
    from deep_research_tool import main as main_module

    class Stop(Exception):
        pass

    def stop(*a, **k):
        raise Stop()
    ResearchWarnings.reset()
    monkeypatch.setattr(main_module, "get_client", stop)
    with pytest.raises(Stop):
        main_module.run_manual_research(evidence_file="none.csv", topic="t", api_key="sk-test",
                                        insight=True)
    messages = [(w["severity"], w["source"], w["message"])
                for w in ResearchWarnings.get_instance().to_dict_list()]
    assert ("LOW", "Insight", "手動調査モードでは skill insight（考察）は実行しません") in messages


def test_deep_think_with_insight_says_they_differ(tmp_path, monkeypatch):
    from deep_research_tool.insight import runner as insight_runner
    from deep_research_tool.utils.timing import StageTimings
    tool = build(tmp_path, insight=True, deep_think=True)
    tool.stage_timings, tool.run_state, tool._resuming, tool.scale_budget = StageTimings(), None, False, None
    tool.researcher = SimpleNamespace(get_session=lambda: None)
    monkeypatch.setattr(tool, "_insight_inputs", lambda *a, **k: None)
    monkeypatch.setattr(insight_runner, "run_insight_pass",
                        lambda inp: {"warnings": ["数値の抽出が行われていないため、考察の計算の層は記述の突き合わせだけです。"]})
    ResearchWarnings.reset()
    rec = tool._run_insight_stage(SimpleNamespace(), None, QUERY)
    assert rec is not None
    messages = [(w["severity"], w["message"]) for w in ResearchWarnings.get_instance().to_dict_list()]
    assert ("LOW", "DeepThink の推敲文は本文に入り、層の印がありません（考察の章とは別物です）") in messages
    assert ("LOW", "数値の抽出が行われていないため、考察の計算の層は記述の突き合わせだけです。") in messages


def test_a_chapter_that_is_not_attached_is_reported_so_and_leaves_no_orphan(tmp_path, monkeypatch):
    from deep_research_tool.insight import chapter as chapter_mod
    monkeypatch.setattr(chapter_mod, "validate_layers", lambda md, record, lang: ["mixed layers on line 7"])
    tool, result = run_on(tmp_path, enable_verification=False)
    summary = result["insight"]
    assert summary["status"] == "not_attached" and summary["key"] is None
    assert summary["chapter_chars"] == 0 and summary["findings_printed"] == 0
    assert summary["hypotheses_printed"]["total"] == 0
    text = Path(result["report_path"]).read_text(encoding="utf-8")
    assert INTRO not in text and CHECK not in text                     # no orphan check page in References
    assert not any(e.url.startswith(CHECK) for e in tool.researcher.get_evidence_locker().get_all_evidence())
    ev = json.loads((tmp_path / "evidence" / f"evidence_{result['session_id']}.json").read_text(encoding="utf-8"))
    assert not any(str(e.get("url", "")).startswith(CHECK) for e in ev["evidence"])
    assert record_of(tmp_path, result["session_id"])["status"] == "not_attached"


def test_a_failed_pass_leaves_the_run_without_the_chapter(tmp_path, monkeypatch):
    from deep_research_tool.insight import runner as insight_runner

    def boom(inp):
        raise ValueError("broken ledger")
    monkeypatch.setattr(insight_runner, "run_insight_pass", boom)
    tool, result = run_on(tmp_path)
    assert result["run_status"] == "completed"
    assert result["insight"] == {"skipped": "エラーのため作れませんでした（要確認事項を参照）"}
    assert ("MEDIUM", "考察（skill insight）を作れなかったため、考察の章はありません: ValueError: broken ledger") \
        in warnings_of(result)
    assert INTRO not in Path(result["report_path"]).read_text(encoding="utf-8")


# --------------------------------------------------------------------------
# the numbers the pass reads: never a new extraction (D5)
# --------------------------------------------------------------------------

def test_the_store_comes_from_the_run_never_from_a_new_extraction(tmp_path):
    from deep_research_tool.evidence.numerical_extractor import NumericalDataStore
    tool = DeepResearchTool.__new__(DeepResearchTool)
    tool.config = build(tmp_path).config

    def never(*a, **k):
        raise AssertionError("a number extraction was started")
    tool._numerical_store_for = never
    tool._extract_numerical_data = never
    locker = object()
    session = SimpleNamespace(query=QUERY)
    planned, classic, saved = (NumericalDataStore(research_topic=QUERY) for _ in range(3))
    saved_dir = tmp_path / "reports" / "figures"
    saved_dir.mkdir(parents=True)
    saved.save_to_json(saved_dir / "numerical_data.json")

    tool._figure_first_numbers = planned
    tool._numerical_store_cache = ((id(locker), 3), classic)
    tool._resuming = True
    assert tool._insight_store(session, locker) == (planned, "figure_first")
    tool._figure_first_numbers = None
    assert tool._insight_store(session, locker) == (classic, "classic")
    # the cache of another locker is not this run's
    tool._numerical_store_cache = ((id(object()), 3), classic)
    store, source = tool._insight_store(session, locker)
    assert source == "file" and isinstance(store, NumericalDataStore)
    # a file of another query, or a run that is not resumed: none
    assert tool._insight_store(SimpleNamespace(query="別のテーマ"), locker) == (None, "none")
    tool._resuming = False
    assert tool._insight_store(session, locker) == (None, "none")


def test_the_progress_plan_has_the_slice_only_when_the_stage_runs():
    from deep_research_tool.config import create_config
    from deep_research_tool.utils.progress import ProgressPlan
    base = dict(provider="openai", openai_api_key="sk-test", auto_figures=True)
    off = ProgressPlan.for_config(create_config(**base)).order
    on = ProgressPlan.for_config(create_config(insight=True, **base)).order
    engine = ProgressPlan.for_config(create_config(insight=True, research_engine="mock-fast", **base)).order
    assert "insight" not in off and "insight" not in engine
    assert on == off[:off.index("figures") + 1] + ["insight"] + off[off.index("figures") + 1:]
