"""
The image-reading model (VLM) wired into ``DeepResearchTool.run`` (stage C,
WP5b), end to end with the real Researcher, figure stage, finalization
loop and renderers. The LLM, the Web, DNS and the image model are fakes:
the image model is a scripted client (per picture), its benchmark profile
a file in a temporary folder.

- off (the default, and a model name with both uses off): pro and saving
  runs are the runs before the wiring (the insight test's recorded
  snapshots); no client is built, no file or key appears;
- on: one use per run, handed to every figure generator (on the
  instance); the veto is recorded in web_images.json and the figure is
  dropped; 付録E (the estimates) in V1 / V2 / V3 × markdown / html / pdf /
  docx × verification on / off, after the body (after 付録D), never
  verified, never cited; values only for a model graded A;
- nothing read from an image reaches a caption, a catalog, the ledger,
  the numbers, the insight pass, the body or any LLM prompt;
- a resume rebuilds 付録E from the saved figures with no VLM call, also
  after the verification; verify-only keeps it exempt;
- the request cap, the saving time budget, result["vlm"], the run_config
  record and the client wiring.

No test contacts an LLM server, an image model, a DNS server or the Web.
"""

import json
import re
import threading
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("matplotlib")

from deep_research_tool.api.base import TokenUsage, record_usage                  # noqa: E402
from deep_research_tool.main import DeepResearchTool                              # noqa: E402
from deep_research_tool.report import web_images as wi                            # noqa: E402
from deep_research_tool.report.figure_table_generator import FigureTableGenerator  # noqa: E402
from deep_research_tool.tests.test_figure_first_e2e import (                       # noqa: E402,F401
    IR, OUTLOOK, QUERY, REQUIREMENTS, _need_japanese_pdf, flat_text, no_web, squeeze)
from deep_research_tool.tests.test_insight_pipeline import (                       # noqa: E402,F401
    GOLDEN_OFF, InsightLLM, InsightSearch, build, fake_dns, off_snapshot)
from deep_research_tool.tests.test_vlm_use import (                                # noqa: E402
    FakeVisionClient, chart_png, classify, digest, reading)
from deep_research_tool.utils.cancellation import RunCancelled                     # noqa: E402
from deep_research_tool.vision import use as vuse                                  # noqa: E402
from deep_research_tool.vision.estimate_chapter import NO_VALUES                   # noqa: E402
from deep_research_tool.vision.prompts import PROMPT_VERSION                       # noqa: E402

MODEL = "qwen2.5vl:7b"
VLM_URL = "http://vlm.test:11434"

# three web figures: the best one of chapter 1 is vetoed (the model calls it
# a banner), its slot goes to the next one; chapter 2 has one figure
SALES = "https://a.example.com/img/sales.png"
SEGMENT = "https://a.example.com/img/segment.png"
SHIP = "https://iea.example.org/img/ship.png"
PICTURES = {SALES: chart_png(21), SEGMENT: chart_png(22), SHIP: chart_png(23)}
PAGES = {
    IR: ('<main><figure><img src="/img/segment.png"><figcaption>炭素繊維の売上高の推移（企業別）'
         '</figcaption></figure><figure><img src="/img/sales.png"><figcaption>図1 炭素繊維メーカーの'
         '売上高の推移</figcaption></figure></main>'),
    OUTLOOK: ('<main><figure><img src="/img/ship.png"><figcaption>地域別の炭素繊維の出荷量の動向'
              '</figcaption></figure></main>'),
}
# values only the image model "reads" (they are in no page and no number
# store): wherever they appear outside 付録E, an estimate leaked
SEGMENT_VALUES = (777.7, 788.8, 799.9, 811.1)
SHIP_VALUES = (432.1, 444.4, 456.7)
LEAK_MARKS = ("777.7", "811.1", "432.1", "456.7")
SCRIPT = {
    digest(PICTURES[SALES]): {"classify": classify("banner", 0.9)},
    digest(PICTURES[SEGMENT]): {
        "classify": classify("chart", 0.95),
        "read": reading(labels=("2021", "2022", "2023", "2024"), values=SEGMENT_VALUES,
                        max_label="2024", unit="億円")},
    digest(PICTURES[SHIP]): {
        "classify": classify("chart", 0.9),
        "read": reading(labels=("国内", "北米", "欧州"), values=SHIP_VALUES, max_label="欧州",
                        unit="千トン", trend="up")},
}
APPENDIX = "画像から読み取った推定値（事実として扱わない）"
LABEL = "【画像からの推定】"
SKIP_MESSAGE = ("時間の目安（約40分）を超えたため、画像モデル（VLM）による Web 画像の選別と"
                "グラフの読み取りを省きました。")


class VisionFake(FakeVisionClient):
    """The scripted image model; each request is also counted as an LLM
    call of the run (under its stage label), as the local client does."""

    def __init__(self, on_ask=None, fail=False):
        super().__init__(script=SCRIPT, model=MODEL, base_url=VLM_URL)
        self.on_ask, self.fail = on_ask, fail

    def ask(self, prompt, image, system=None, max_tokens=600):
        if self.fail:
            raise AssertionError("the image model was asked")
        if self.on_ask is not None:
            self.on_ask(self)
        record_usage(self.llm, TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2))
        return super().ask(prompt, image, system=system, max_tokens=max_tokens)

    def kinds(self):
        return Counter(kind for kind, *_ in self.calls)


class ImageSearch(InsightSearch):
    """The insight test's pages, with their figures (the page HTML is what
    the figure stage reads; the stored images what a search client keeps)."""

    def get_page_content(self, url, **kw):
        page = super().get_page_content(url, **kw)
        if url in PAGES:
            page.images = wi.page_images_for_storage(PAGES[url], url)
        return page


def save_profile(folder, grade="A", image_check="ok"):
    from deep_research_tool.vision.profile import base_url_hash, profile_slug
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data = {"version": 1, "prompt_version": PROMPT_VERSION, "model": MODEL,
            "base_url_hash": base_url_hash(VLM_URL), "backend": "ollama",
            "created": datetime.now().isoformat(timespec="seconds"), "set": "full",
            "seed": 1, "n_images": 25, "metrics": {},
            "grade": {"image_check": image_check, "chart_read": grade,
                      "veto_classes": ["logo", "banner"]}}
    (folder / f"vlm_profile_{profile_slug(MODEL, VLM_URL)}.json").write_text(
        json.dumps(data), encoding="utf-8")


def vlm_run(out, *, grade="A", image_check="auto", chart_read="auto", max_images=12,
            client=None, llm=None, search=None, hook=None, resume_from=None,
            vlm_settings=True, **kw):
    """One run with the fakes; ``grade`` None = no saved profile."""
    out = Path(out)
    client = client or VisionFake()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("DRT_VLM_PROFILE_DIR", str(out / "profiles"))
        if grade:
            save_profile(out / "profiles", grade)
        mp.setattr(vuse, "_make_client", lambda cfg: client)
        mp.setattr(FigureTableGenerator, "_download_image",
                   lambda self, url, referer=None: (None, PICTURES.get(url)))
        mp.setattr(FigureTableGenerator, "_fetch_page_html", lambda self, url: PAGES.get(url))
        settings = dict(vlm_model=MODEL, vlm_image_check=image_check, vlm_chart_read=chart_read,
                        vlm_max_images=max_images) if vlm_settings else {}
        tool = build(out, llm or InsightLLM(), search or ImageSearch(), **settings, **kw)
        if hook is not None:
            hook(tool)
        result = tool.run(query=QUERY, requirements=REQUIREMENTS,
                          **({"resume_from": str(resume_from)} if resume_from else {}))
    return SimpleNamespace(out=out, tool=tool, result=result, client=client, llm=tool.llm_client)


def figures_dir(out):
    return Path(out) / "reports" / "figures"


def web_record(out):
    return json.loads((figures_dir(out) / "web_images.json").read_text(encoding="utf-8"))


def collection(out):
    return json.loads((figures_dir(out) / "figures_tables.json").read_text(encoding="utf-8"))


def all_prompts(llm):
    """Every prompt and system prompt the run's LLM received."""
    return [f"{prompt}\n{system}" for _kind, _stage, prompt, system in llm.calls]


def appendix_of(text):
    """The 付録E section of a Markdown report."""
    start = text.index("## 付録E.")
    nxt = re.search(r"^## |^---\s*$", text[start + 5:], re.M)
    return text[start: start + 5 + nxt.start()] if nxt else text[start:]


def assert_appendix_in_place(flat):
    """付録E after the body (chapter 2's text, 付録D when present) and
    before the references (the chapter, not its line in a table of
    contents)."""
    start = flat.rindex(squeeze(APPENDIX))
    assert flat.rfind("出荷量の動向", 0, start) >= 0
    if "付録D" in flat[:start]:
        assert flat.index("付録D") < start
    refs = max(flat.rfind("References"), flat.rfind("参考文献"))
    assert refs > start
    return start


# --------------------------------------------------------------------------
# off: the runs before the wiring
# --------------------------------------------------------------------------

def record_preparations(monkeypatch):
    """Every attempt to prepare the image model (recorded, never raised:
    the pipeline would swallow an exception)."""
    made = []
    monkeypatch.setattr(vuse, "make_vision_use", lambda *a, **k: made.append("use"))
    monkeypatch.setattr(vuse, "_make_client", lambda *a, **k: made.append("client"))
    return made


@pytest.mark.parametrize("scale", ["pro", "saving"])
def test_a_model_name_with_both_uses_off_changes_nothing(tmp_path, monkeypatch, scale):
    """vlm_model set, both uses off (the defaults): the insight test's
    recorded snapshot of the run — prompts, files, run_config, result keys,
    progress plan, checkpoints, performance, budget and report."""
    def never(*a, **k):
        raise AssertionError("the insight stage was entered")
    made = record_preparations(monkeypatch)
    monkeypatch.setattr(DeepResearchTool, "_run_insight_stage", never)
    tool = build(tmp_path, report_scale=scale, parallel_max_workers=1, vlm_model=MODEL)
    assert tool.config.report.vlm_image_check == "off" and tool.config.report.vlm_chart_read == "off"
    result = tool.run(query=QUERY, requirements=REQUIREMENTS)
    assert result["run_status"] == "completed" and made == []
    assert "vlm" not in result and tool._vlm_use is None
    assert off_snapshot(tool, result, tool.llm_client, tmp_path) == GOLDEN_OFF[scale]


def test_off_with_web_figures_keeps_the_rule_decisions(tmp_path, monkeypatch):
    made = record_preparations(monkeypatch)
    run = vlm_run(tmp_path, vlm_settings=False, grade=None, client=VisionFake(fail=True))
    result, out = run.result, run.out
    assert made == [] and run.client.calls == [] and "vlm" not in result
    assert FigureTableGenerator.vlm_use is None and run.tool._vlm_use is None
    record = web_record(out)
    assert "vlm" not in record
    assert {a["url"] for a in record["accepted"]} == {SALES, SHIP}         # the rules' best ones
    assert not any("vlm" in a for a in record["accepted"] + record["rejected"])
    assert not any("vlm" in f or "vlm_estimate" in f for f in collection(out)["figures"])
    assert not (figures_dir(out) / "vlm_cache.json").exists()
    assert APPENDIX not in Path(result["report_path"]).read_text(encoding="utf-8")
    assert "vlm" not in json.loads((out / f"session_{result['session_id']}.json")
                                   .read_text(encoding="utf-8"))["run_config"]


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
            out = tmp_path_factory.mktemp(f"vlm_{version}_{fmt}_{int(verify)}")
            cache[key] = vlm_run(out, report_generator_version=version, output_format=fmt,
                                 enable_verification=verify, **kw)
        return cache[key]
    return get


@pytest.mark.parametrize("verify", [True, False], ids=["verified", "unverified"])
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("version", ["v1", "v2", "v3"])
def test_the_veto_and_the_appendix_in_every_version_and_format(on_runs, version, fmt, verify):
    if fmt == "pdf":
        _need_japanese_pdf()
    run = on_runs(version, fmt, verify)
    result, out, client = run.result, run.out, run.client
    assert result["run_status"] == "completed"
    # the model saw only what the rules accepted: three checks, two readings
    assert client.kinds() == Counter({"classify": 3, "read": 2})
    vlm = result["vlm"]
    assert (vlm["checked"], vlm["vetoed"], vlm["read"], vlm["used"]) == (3, 1, 2, 5)
    # the veto: recorded with the model's class, the slot went to the next figure
    record = web_record(out)
    vetoed = [r for r in record["rejected"] if r["reason"] == "vlm_class"]
    assert [(r["url"], r["vlm"]["class"]) for r in vetoed] == [(SALES, "banner")]
    assert {a["url"] for a in record["accepted"]} == {SEGMENT, SHIP}
    assert all(a["vlm"]["read"] is True and a["vlm"]["class"] == "chart" for a in record["accepted"])
    assert record["vlm"]["vetoed"] == 1 and record["vlm"]["model"] == MODEL
    figures = collection(out)["figures"]
    assert SALES not in {f["source_url"] for f in figures}
    estimates = {f["source_url"]: f["vlm_estimate"] for f in figures if f.get("vlm_estimate")}
    assert set(estimates) == {SEGMENT, SHIP}
    assert all(e["values_shown"] is True and e["grade"] == "A" for e in estimates.values())
    # 付録E in the artifact, with the values (grade A), after the body
    flat = flat_text(result["report_path"])
    # one chapter: its values once (V2 / V3 also name it in their table of
    # contents; V3's Word writer repeats a chapter's own heading, as it
    # does for every chapter whose text starts with one)
    assert flat.count("約777.7") == 1 and flat.count("約432.1") == 1
    assert flat.count(squeeze(APPENDIX)) == {"v1": 1, "v2": 2, "v3": 3}[version]
    assert squeeze(LABEL) in flat
    start = assert_appendix_in_place(flat)
    assert all(mark not in flat[:start] for mark in LEAK_MARKS)
    # never verified, never an LLM prompt (no claim, judge or edit of it)
    assert not any(mark in p for p in all_prompts(run.llm) for mark in LEAK_MARKS)
    if verify:
        runner = run.tool.finalization_runner
        assert "付録E" in runner.claim_exempt_sections
        assert "付録E" in runner.citation_exempt_sections and "付録E" in runner.render_only_sections
        assert result["semantic_artifact_check"] == "pass"


def test_the_markdown_appendix(on_runs):
    """The values line of each figure (grade A), the features, the page;
    figures named by title (the page's own 図1 removed)."""
    run = on_runs("v2", "markdown", True)
    text = Path(run.result["report_path"]).read_text(encoding="utf-8")
    appendix = appendix_of(text)
    assert appendix.startswith("## 付録E. " + APPENDIX)
    assert f"（{MODEL}、性能の評価: A）" in appendix
    assert "- 【画像からの推定】2021 約777.7／2022 約788.8／2023 約799.9／2024 約811.1（単位: 億円、画像の表記による）" \
        in appendix
    assert "- 【画像からの推定】種類: 棒グラフ。最大の項目: 欧州。傾向: 増加。" in appendix
    assert "- 画像の出典: iea.example.org" in appendix and "- 画像の出典: a.example.com" in appendix
    assert "### 「炭素繊維の売上高の推移（企業別）」" in appendix
    assert not re.search(r"図\s*\d", appendix) and "[SOURCE" not in appendix
    # the TOC lists it after 付録D
    toc = text[:text.index("## 0.")]
    assert toc.index("付録D") < toc.index("付録E")


def test_the_result_the_record_and_the_wiring(on_runs):
    run = on_runs("v2", "markdown", True)
    tool, result, out = run.tool, run.result, run.out
    use = tool._vlm_use
    assert use is not None and use.client is run.client
    # one use per run, on the generators' instances (never the class)
    assert FigureTableGenerator.vlm_use is None
    assert tool.figure_first.generator().vlm_use is use
    # wired like every other client of the run
    assert use.llm.concurrency_limiter is tool.run_limits
    assert use.llm.token_stats is tool.run_token_stats
    assert use.llm.cancel_check is tool._cancel_checkpoint
    # result["vlm"] = the use's summary; the run's LLM calls per stage
    assert result["vlm"] == use.summary()
    assert (result["vlm"]["grade"], result["vlm"]["image_check"], result["vlm"]["chart_read"]) == \
        ("A", True, "values")
    calls = result["performance"]["llm_calls_by_stage"]
    assert (calls["vlm_image_check"], calls["vlm_chart_read"]) == (3, 2)
    # the run_config record (saving caps the requests at 6) and the cache
    run_config = json.loads((out / f"session_{result['session_id']}.json")
                            .read_text(encoding="utf-8"))["run_config"]
    assert run_config["vlm"] == {"model": MODEL, "image_check": "auto", "chart_read": "auto",
                                 "max_images": 6}
    assert (figures_dir(out) / "vlm_cache.json").is_file()


# --------------------------------------------------------------------------
# what the model's grade allows
# --------------------------------------------------------------------------

def test_grade_b_prints_the_features_only(tmp_path):
    run = vlm_run(tmp_path, grade="B")
    result, out = run.result, run.out
    assert result["vlm"]["chart_read"] == "features" and result["vlm"]["vetoed"] == 1
    estimates = [f["vlm_estimate"] for f in collection(out)["figures"] if f.get("vlm_estimate")]
    assert len(estimates) == 2
    # no value read from an image is kept where it is not printed
    assert all(e["values_shown"] is False and e["series"] == [] and e["description"] == ""
               for e in estimates)
    text = Path(result["report_path"]).read_text(encoding="utf-8")
    appendix = appendix_of(text)
    assert "性能の評価: B" in appendix and NO_VALUES["ja"] in appendix
    assert "最大の項目: 2024" in appendix and "約" not in appendix.split(NO_VALUES["ja"])[1]
    assert not any(mark in text for mark in LEAK_MARKS)
    assert result["semantic_artifact_check"] == "pass"


def test_grade_c_reads_no_chart(tmp_path):
    run = vlm_run(tmp_path, grade="C")
    result = run.result
    assert run.client.kinds() == Counter({"classify": 3})          # the veto still runs
    assert result["vlm"]["chart_read"] == "off" and result["vlm"]["vetoed"] == 1
    assert APPENDIX not in Path(result["report_path"]).read_text(encoding="utf-8")
    assert not any(f.get("vlm_estimate") for f in collection(run.out)["figures"])
    assert any(w["severity"] == "LOW" and w["source"] == "VLM" and "グラフの読み取りに画像モデル" in w["message"]
               for w in result["warnings"])


def test_mode_on_without_a_profile_never_prints_values(tmp_path):
    run = vlm_run(tmp_path, grade=None, image_check="on", chart_read="on")
    result = run.result
    assert result["vlm"]["grade"] is None and result["vlm"]["chart_read"] == "features"
    appendix = appendix_of(Path(result["report_path"]).read_text(encoding="utf-8"))
    assert "性能の評価: 未測定" in appendix and NO_VALUES["ja"] in appendix
    assert not any(mark in appendix for mark in LEAK_MARKS)
    messages = [w["message"] for w in result["warnings"] if w["source"] == "VLM"]
    assert any("性能を測っていない" in m and "選別しました" in m for m in messages)
    assert any("性能を測っていない" in m and "特徴を読み取りました" in m for m in messages)


# --------------------------------------------------------------------------
# nothing read from an image reaches anything but 付録E
# --------------------------------------------------------------------------

def test_nothing_from_images_reaches_captions_catalogs_the_ledger_or_insight(tmp_path):
    run = vlm_run(tmp_path, insight=True, report_generator_version="v2")
    result, out, llm = run.result, run.out, run.llm
    sid = result["session_id"]
    assert result["insight"]["chapter_chars"] > 0 and result["vlm"]["read"] == 2
    # the figures: only vlm_estimate holds the readings
    data = collection(out)
    for item in data["figures"] + data.get("charts", []) + data.get("tables", []):
        rest = {k: v for k, v in item.items() if k != "vlm_estimate"}
        assert not any(mark in json.dumps(rest, ensure_ascii=False) for mark in LEAK_MARKS)
    # the plan, the ledger, the numbers, the insight record and log
    for path in [figures_dir(out) / "figure_plan.json", figures_dir(out) / "numerical_data.json",
                 out / f"claims_{sid}.json", out / f"insight_{sid}.json", out / f"insight_{sid}.md"]:
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            assert not any(mark in text for mark in LEAK_MARKS), path.name
    # no LLM prompt (writing, verification, lenses, judge) ever saw them
    assert llm.count("lens") > 0
    assert not any(mark in p for p in all_prompts(llm) for mark in LEAK_MARKS)
    # the report: only inside 付録E — not in the body, 考察 or 付録D
    text = Path(result["report_path"]).read_text(encoding="utf-8")
    appendix = appendix_of(text)
    assert all(mark in appendix for mark in LEAK_MARKS)
    assert not any(mark in text.replace(appendix, "") for mark in LEAK_MARKS)
    # 考察 comes before 付録E (both after the body)
    assert text.index("この章は本文とは別に") < text.index("## 付録E.")
    assert result["semantic_artifact_check"] == "pass"


# --------------------------------------------------------------------------
# resume, verify-only
# --------------------------------------------------------------------------

@pytest.mark.parametrize("scale", ["saving", "pro"])
def test_a_resume_rebuilds_the_appendix_without_a_vlm_call(tmp_path, scale):
    """Cancelled right after the figures stage; the resume (this request:
    no VLM settings) follows the record, restores the figures and builds
    付録E from their estimates: the image model is never asked."""
    event = threading.Event()

    def cancel_after_figures(tool):
        mark = tool._mark_stage

        def hook(stage, **kw):
            mark(stage, **kw)
            if stage == "figures":
                event.set()
        tool._mark_stage = hook

    first = VisionFake()
    with pytest.raises(RunCancelled):
        _cancelled_run(tmp_path, first, scale, event, cancel_after_figures)
    assert first.kinds() == Counter({"classify": 3, "read": 2})
    sid = json.loads(next(tmp_path.glob("session_*.json")).read_text(encoding="utf-8"))["session_id"]
    second = VisionFake(fail=True)
    run = vlm_run(tmp_path, client=second, report_scale=scale, vlm_settings=False,
                  resume_from=tmp_path / f"session_{sid}.json")
    result = run.result
    assert "figures" in result["resume_plan"]["stages_skipped"]
    assert run.tool.config.report.vlm_chart_read == "auto"            # the record decides
    assert second.calls == [] and result["vlm"]["used"] == 0
    flat = flat_text(result["report_path"])
    assert flat.count(squeeze(APPENDIX)) == 1 and "約777.7" in flat and "約432.1" in flat
    assert result["run_status"] == "completed" and result["semantic_artifact_check"] == "pass"


def _cancelled_run(out, client, scale, event, hook):
    """vlm_run with a cancel event (the run raises RunCancelled)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("DRT_VLM_PROFILE_DIR", str(Path(out) / "profiles"))
        save_profile(Path(out) / "profiles", "A")
        mp.setattr(vuse, "_make_client", lambda cfg: client)
        mp.setattr(FigureTableGenerator, "_download_image",
                   lambda self, url, referer=None: (None, PICTURES.get(url)))
        mp.setattr(FigureTableGenerator, "_fetch_page_html", lambda self, url: PAGES.get(url))
        tool = build(out, InsightLLM(), ImageSearch(), vlm_model=MODEL, vlm_image_check="auto",
                     vlm_chart_read="auto", report_scale=scale)
        hook(tool)
        tool.run(query=QUERY, requirements=REQUIREMENTS, cancel_event=event)


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_a_resume_after_the_verification_keeps_one_appendix(tmp_path, version):
    """The frozen body is restored (no verification call); V1's session
    entry (in memory: the verified write-back is not checkpointed, as for
    付録D) comes back marked."""
    parent = vlm_run(tmp_path, report_generator_version=version)
    sid = parent.result["session_id"]
    before = appendix_of(Path(parent.result["report_path"]).read_text(encoding="utf-8"))
    second = VisionFake(fail=True)
    run = vlm_run(tmp_path, client=second, vlm_settings=False, report_generator_version=version,
                  resume_from=tmp_path / f"session_{sid}.json")
    result = run.result
    assert "verification" in result["resume_plan"]["stages_skipped"]
    assert second.calls == [] and not run.llm.prompts("judge")
    text = Path(result["report_path"]).read_text(encoding="utf-8")
    assert text.count("## 付録E.") == 1 and appendix_of(text) == before
    if version == "v1":
        entry = run.tool.researcher.get_session().section_contents["付録E"]
        assert entry["layer_chapter"] == "image_estimate"
        assert entry["content"].strip() == before.strip()
    assert result["run_status"] == "completed" and result["semantic_artifact_check"] == "pass"


def test_verify_only_keeps_the_appendix_exempt_with_no_vlm_call(tmp_path, monkeypatch):
    parent = vlm_run(tmp_path, enable_verification=False)            # V1: a marked entry
    sid = parent.result["session_id"]
    entry = json.loads((tmp_path / f"session_{sid}.json").read_text(encoding="utf-8")
                       )["section_contents"]["付録E"]
    assert entry["layer_chapter"] == "image_estimate" and entry["sources"] == []

    made = record_preparations(monkeypatch)
    tool = build(tmp_path)
    result = tool.verify_report(session_path=parent.result["saved_artifacts"]["session"])
    assert made == []
    runner = tool.finalization_runner
    assert {"付録E"} <= runner.claim_exempt_sections & runner.citation_exempt_sections
    assert tool.config.report.vlm_chart_read == "auto"                 # the report's record
    assert not any(mark in p for p in all_prompts(tool.llm_client) for mark in LEAK_MARKS)
    flat = flat_text(result["report_path"])
    assert squeeze(APPENDIX) in flat and "約777.7" in flat
    assert result["semantic_artifact_check"] == "pass"


# --------------------------------------------------------------------------
# the request cap and the saving time budget
# --------------------------------------------------------------------------

def test_the_request_cap_is_respected(tmp_path):
    run = vlm_run(tmp_path, max_images=1)
    vlm = run.result["vlm"]
    assert len(run.client.calls) == 1 and vlm["used"] == 1 and vlm["max_images"] == 1
    assert vlm["skipped_cap"] >= 1
    record = web_record(run.out)
    # past the cap the rule decision stays (no veto, no reading)
    assert len(record["accepted"]) == 2
    assert APPENDIX not in Path(run.result["report_path"]).read_text(encoding="utf-8")


def test_the_saving_time_budget_stops_the_requests(tmp_path):
    """The clock passes the 40-minute budget during the first request: no
    further request, one MEDIUM warning, the stage listed as skipped."""
    clock = {"t": 0.0}

    def late(client):
        clock["t"] = 41 * 60.0

    # one section at a time: the second request is asked after the first
    run = vlm_run(tmp_path, client=VisionFake(on_ask=late), parallel_max_workers=1,
                  hook=lambda tool: setattr(tool, "scale_clock", lambda: clock["t"]))
    result = run.result
    assert len(run.client.calls) == 1
    assert result["vlm"]["used"] == 1 and result["vlm"]["skipped_time"] >= 1
    assert "web_image_vlm" in result["scale"]["skipped_stages"]
    hits = [w for w in result["warnings"] if w["message"] == SKIP_MESSAGE]
    assert len(hits) == 1 and hits[0]["severity"] == "MEDIUM"
    assert result["run_status"] == "completed"
