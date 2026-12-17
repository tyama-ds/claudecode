"""
Figure first (figure_first.FigureFirst): the plan made before writing.

prepare (one extraction pass, catalogs, candidates, web images chosen
from the texts known before writing, caps) -> pick (one LLM call per
chapter, ids only) -> assign_numbers -> brief -> after_write ->
reconcile -> build_collection, and the files that make a resumed or
revised run reuse the plan.

No paid API, no network: a fake LLM and a fake downloader only.
"""

import io
import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("PIL")

from deep_research_tool import figure_first as FF                              # noqa: E402
from deep_research_tool.chartkit import candidates as C                         # noqa: E402
from deep_research_tool.evidence.locker import EvidenceLocker                   # noqa: E402
from deep_research_tool.evidence.numerical_extractor import (                   # noqa: E402
    NumericalDataPoint, NumericalDataStore)
from deep_research_tool.research.query_generator import (                      # noqa: E402
    ResearchPlan, TableOfContents, TableOfContentsItem)
from deep_research_tool.report import figure_table_generator as ftg             # noqa: E402
from deep_research_tool.report import web_images as wi                          # noqa: E402
from deep_research_tool.report.figure_table_generator import (                  # noqa: E402
    Figure, FigureTableGenerator, FigureType)
from deep_research_tool.report.semantic_manifest import build_semantic_manifest  # noqa: E402
from deep_research_tool.utils.timing import current_llm_stage                   # noqa: E402

GOV = "https://www.meti.go.jp/statistics/a"
FIRM, FIRM2 = "https://firm.example.com/report", "https://other.example.net/note"
PAGE = "https://ir.example.co.jp/ir/library/"
CHART_URL = "https://ir.example.co.jp/ir/img/segment_sales.png"
SECTIONS = {"1": ("国内シェアと売上高の動向", "主要各社の国内シェアと売上高の比較"),
            "2": ("生産量の推移", "各社の生産量と出荷台数の推移")}


def dp(subject, metric, year, value, unit="億円", url=GOV, section="1", **kw):
    kw.setdefault("raw_text", f"{value}{unit}")
    return NumericalDataPoint(value=value, unit=unit, metric_name=metric, subject=subject, year=year,
                              source_url=url, source_title=url.split("/")[2], section_id=section, **kw)


def make_store():
    pts = [dp(e, "国内シェア", 2024, v, "%", FIRM, evidence_id="ev_firm")
           for e, v in (("A社", 45.2), ("B社", 30.1), ("C社", 14.6), ("その他", 10.1))]
    pts += [dp("A社", "売上高", 2020, 100), dp("A社", "売上高", 2024, 130),
            dp("B社", "売上高", 2020, 80, url=FIRM), dp("B社", "売上高", 2024, 60, url=FIRM2)]
    for i, e in enumerate("PQRST"):
        pts += [dp(f"{e}社", "生産量", y, 50 + 20 * i + (y - 2020) * (i + 1), "万トン", section="2")
                for y in (2020, 2021, 2022, 2023)]
    store = NumericalDataStore(research_topic="市場")
    for p in pts:
        store.add(p)
    return store


def chart_png(seed=1, w=640, h=400) -> bytes:
    from PIL import Image
    rnd = random.Random(seed)
    img = Image.new("RGB", (w, h))
    img.putdata([(rnd.randrange(256), rnd.randrange(256), rnd.randrange(256)) for _ in range(w * h)])
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_session(images=None, sections=SECTIONS):
    session = SimpleNamespace(query="市場の動向")
    session.research_plan = ResearchPlan(
        title="市場の動向", summary="",
        table_of_contents=TableOfContents(title="t", items=[
            TableOfContentsItem(section=sid, title=t, description=d, subsections=[])
            for sid, (t, d) in sections.items()]))
    # researched, not written: no body yet
    session.section_contents = {sid: {"title": t, "content": "", "images": (images or {}).get(sid, [])}
                                for sid, (t, _d) in sections.items()}
    return session


class FakeLLM:
    """``reply(offered rows, prompt) -> text``; records every call."""

    def __init__(self, reply=None):
        self.reply = reply or (lambda rows, prompt: json.dumps(
            {"figures": [{"id": rows[0]["id"], "reason": "水準の違いを読み取る"}]}, ensure_ascii=False))
        self.calls = []

    def generate(self, prompt, system_prompt=None, **kw):
        rows = json.loads(prompt[prompt.index("[", prompt.index("候補")):])
        self.calls.append(SimpleNamespace(prompt=prompt, system=system_prompt, rows=rows,
                                          stage=current_llm_stage()))
        return SimpleNamespace(content=self.reply(rows, prompt))


class Budget:
    def __init__(self, exceeded=False):
        self.exceeded, self.skipped_stages, self.asked = exceeded, [], []

    def time_exceeded(self, where=""):
        self.asked.append(where)
        return self.exceeded

    def skip_stage(self, stage):
        self.skipped_stages.append(stage)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """make(**options) -> a namespace with the coordinator and its fakes."""
    def _blocked(*a, **k):
        raise AssertionError("network access in a test")
    monkeypatch.setattr(ftg.requests, "get", _blocked)
    count = [0]

    def make(llm=None, images=None, pictures=None, targets=None, budget=None, chart=None, pages=None,
             store=None, sections=SECTIONS, parts=None, prepare=True, out=None, **gen_kw):
        count[0] += 1
        out = out or tmp_path / f"run{count[0]}" / "reports" / "figures"
        gen = FigureTableGenerator(output_dir=out, max_workers=1, **gen_kw)
        downloads = []

        def fake_download(url, referer=None):
            downloads.append(url)
            raw = (pictures or {}).get(url)
            return (None, raw) if raw else (None, None)
        monkeypatch.setattr(gen, "_download_image", fake_download)
        monkeypatch.setattr(gen, "_fetch_page_html", lambda url: (pages or {}).get(url))
        extractions = []
        the_store = store if store is not None else make_store()

        def extract(session=None, evidence_locker=None):
            extractions.append(1)
            return the_store
        llm = llm or FakeLLM()
        ff = FF.FigureFirst(llm, "ja", chart or FF.ChartSettings(max_per_section=3), generator=gen,
                            extract_numbers=extract, budget=budget, output_dir=out)
        session = make_session(images, sections)
        locker = EvidenceLocker(research_id="r", output_dir=out.parent / "ev")
        targets = targets if targets is not None else {sid: 3000 for sid in sections}
        ns = SimpleNamespace(ff=ff, gen=gen, llm=llm, session=session, locker=locker, out=out,
                             downloads=downloads, extractions=extractions, targets=targets,
                             parts=parts or {sid: [] for sid in sections})
        if prepare:
            ff.prepare(session, locker, ns.parts, targets)
        return ns
    return make


def para(number, n=160, digits=None):
    ref = f"図{digits if digits is not None else number}"
    return f"{ref}は各社の水準の違いを示している。" + "この点は市場の構造を理解するうえで重要である。" * (n // 20)


def stored_image(url=CHART_URL, caption="図1 国内シェアと売上高の推移（各社比較）"):
    html = f"""<html><body><main><h2>業績</h2>
      <figure><img src="{url}" alt="国内シェアと売上高の推移を示す棒グラフ" width="640" height="400">
      <figcaption>{caption}</figcaption></figure></main></body></html>"""
    return [dict(img, page_title="IR 資料", page_url=PAGE) for img in wi.page_images_for_storage(html, PAGE)]


# ----------------------------------------------------------------------
# prepare
# ----------------------------------------------------------------------

class TestPrepare:

    def test_one_extraction_catalogs_and_candidates(self, env):
        e = env()
        assert e.extractions == [1]
        assert set(e.ff.catalogs) == {"1", "2"} and not e.ff.catalogs["1"].is_empty()
        assert e.llm.calls == []                               # prepare makes no LLM call
        by_section = {sid: [c for c in e.ff.candidates.values() if c["section"] == sid] for sid in "12"}
        assert by_section["1"] and by_section["2"]
        assert {c["form"] for c in by_section["2"]} >= {"ridge", "heatmap"}
        e.ff.build_catalogs(e.session, e.locker)
        e.ff.prepare(e.session, e.locker, e.parts, e.targets)
        assert e.extractions == [1]                            # never a second pass
        assert (e.out / "chart_data_1.json").is_file()

    def test_cap_follows_the_writing_target(self, env):
        e = env(targets={"1": 1500, "2": 9000}, chart=FF.ChartSettings(max_per_section=3))
        assert (e.ff.chapters["1"]["cap"], e.ff.chapters["1"]["chart_cap"]) == (1, 1)
        assert (e.ff.chapters["2"]["cap"], e.ff.chapters["2"]["chart_cap"]) == (9, 3)
        e = env(targets={"1": 400, "2": None})
        assert e.ff.chapters["1"]["cap"] == 1                  # at least one
        assert e.ff.chapters["2"]["cap"] == 2                  # unknown target: the fallback

    def test_a_chapter_with_nothing_to_write_gets_no_figure(self, env):
        # target 0 = no researched sources (Researcher._after_research)
        e = env(targets={"1": 0, "2": 800}, images={"2": stored_image()}, pictures={CHART_URL: chart_png()})
        assert (e.ff.chapters["1"]["cap"], e.ff.chapters["1"]["chart_cap"]) == (0, 0)
        assert (e.ff.chapters["2"]["cap"], e.ff.chapters["2"]["chart_cap"]) == (1, 1)
        assert not [c for c in e.ff.candidates.values() if c["kind"] == "web_image" and c["section"] == "1"]
        assert e.ff.pick("1")["chosen"] == [] and e.llm.calls == []

    def test_classic_style_plans_old_forms_only(self, env):
        e = env(chart=FF.ChartSettings(style="classic", new_forms=False))
        forms = {c["form"] for c in e.ff.candidates.values()}
        assert forms and forms <= {"bar", "hbar", "stacked_bar", "stacked_hbar", "line_xy"}

    def test_charts_off(self, env):
        e = env(chart=FF.ChartSettings(include_charts=False))
        assert e.ff.candidates == {} and e.extractions == []
        assert e.ff.pick("1")["chosen"] == [] and e.llm.calls == []

    def test_ledger_gives_topic_and_claim_ids(self, env):
        e = env(prepare=False)
        e.ff.build_catalogs(e.session, e.locker)
        key = next(k for k, s in e.ff.catalogs["2"].series.items() if s.name == "T社 生産量")
        ledger = SimpleNamespace(
            claims=[{"id": "c0001", "kind": "numeric", "series_ref": {"section": "2", "key": key, "index": 0}}],
            profile_texts=lambda sid: [("T社 生産量 2023 145万トン", 1.0)] if sid == "2" else [])
        e.ff.set_ledger(ledger)
        e.ff.prepare(e.session, e.locker, e.parts, e.targets)
        t = next(c for c in e.ff.candidates.values() if c["title"].startswith("T社 生産量の推移")
                 and c["form"] == "line_xy")
        p = next(c for c in e.ff.candidates.values() if c["title"].startswith("P社 生産量の推移")
                 and c["form"] == "line_xy")
        assert t["claim_ids"] == ["c0001"] and p["claim_ids"] == []
        assert t["score_parts"]["topic"] > 0

    def test_ledger_after_prepare_rescored(self, env):
        e = env(sections={"1": ("概要", "全体像"), "2": ("詳細", "個別の論点")})
        before = {cid: dict(c, parts=dict(c["score_parts"])) for cid, c in e.ff.candidates.items()}
        assert all(c["parts"]["topic"] == 0 for c in before.values())
        e.ff.set_ledger(SimpleNamespace(claims=[], profile_texts=lambda sid: [("各社の生産量の推移", 3.0)]
                                        if sid == "2" else []))
        after = e.ff.candidates
        raised = [c for c in after if after[c]["score_parts"]["topic"] > 0]
        assert raised and all(after[c]["section"] == "2" for c in raised)
        assert all(after[c]["score"] > before[c]["score"] for c in raised)
        # once a chapter is picked the scores stay
        e.ff.pick("2")
        frozen = {c: after[c]["score"] for c in after}
        e.ff.set_ledger(SimpleNamespace(claims=[], profile_texts=lambda sid: []))
        assert {c: after[c]["score"] for c in after} == frozen


# ----------------------------------------------------------------------
# web images before writing
# ----------------------------------------------------------------------

class TestWebImagesBeforeWriting:

    def test_profile_texts_place_the_image(self, env):
        # nothing is written yet: title / description decide the chapter
        e = env(images={"2": stored_image()}, pictures={CHART_URL: chart_png()})
        images = [c for c in e.ff.candidates.values() if c["kind"] == "web_image"]
        assert len(images) == 1 and images[0]["section"] == "1"       # found by chapter 2, belongs to 1
        assert images[0]["id"].startswith("wi_") and Path(images[0]["image"]["image_path"]).is_file()
        assert e.downloads == [CHART_URL]

    def test_ledger_texts_stand_in_for_the_body(self, env):
        sections = {"1": ("概要", "全体像"), "2": ("詳細", "個別の論点"), "3": ("補足", "その他")}
        img = stored_image(caption="図2 固体電解質の製造工程と歩留まりの改善")
        e = env(images={"1": img}, pictures={CHART_URL: chart_png()}, sections=sections)
        assert not [c for c in e.ff.candidates.values() if c["kind"] == "web_image"]
        e = env(images={"1": img}, pictures={CHART_URL: chart_png()}, sections=sections, prepare=False)
        e.ff.set_ledger(SimpleNamespace(claims=[], profile_texts=lambda sid: (
            [("固体電解質の製造工程では歩留まりの改善が課題である", 1.0)] if sid == "3" else [])))
        e.ff.prepare(e.session, e.locker, e.parts, e.targets)
        images = [c for c in e.ff.candidates.values() if c["kind"] == "web_image"]
        assert [c["section"] for c in images] == ["3"]

    def test_cap_limits_the_images(self, env):
        urls = [f"https://ir.example.co.jp/ir/img/segment_sales_{i}.png" for i in range(4)]
        imgs = []
        for i, u in enumerate(urls):
            imgs += stored_image(u, f"図{i + 1} 国内シェアと売上高の推移 その{i + 1}")
        e = env(images={"1": imgs}, pictures={u: chart_png(seed=i + 1) for i, u in enumerate(urls)},
                targets={"1": 2000, "2": 2000})
        images = [c for c in e.ff.candidates.values() if c["kind"] == "web_image"]
        assert len(images) == 2 == e.ff.chapters["1"]["cap"]
        assert len(e.downloads) == 2                                  # no download beyond the cap
        full = [r for r in e.ff.web_image_rejected if r["reason"] == wi.REASON_SECTION_FULL]
        assert len(full) == 2

    @pytest.mark.parametrize("caption, title", [
        ("図1 国内シェアと売上高の推移", "国内シェアと売上高の推移"),
        ("図１－２：国内シェアと売上高の推移", "国内シェアと売上高の推移"),
        ("図表 3. 国内シェアと売上高の推移", "国内シェアと売上高の推移"),
        ("第2図 国内シェアと売上高の推移", "国内シェアと売上高の推移"),
        ("Figure 4: Domestic share and sales", "Domestic share and sales"),
        ("国内シェアと売上高の推移（図1参照）", "国内シェアと売上高の推移（図1参照）"),
        ("図解 国内シェアと売上高の推移", "図解 国内シェアと売上高の推移"),
    ])
    def test_the_source_label_of_a_caption(self, caption, title):
        assert FF._without_source_label(caption) == title

    def test_the_source_figure_number_never_reads_as_the_reports(self, env):
        def reply(rows, prompt):
            ids = [r["id"] for r in rows if r["kind"] == "chart"][:1] + \
                  [r["id"] for r in rows if r["kind"] == "web_image"]
            return json.dumps({"figures": [{"id": i, "reason": "r"} for i in ids]}, ensure_ascii=False)
        caption = "図7 国内シェアと売上高の推移（各社比較）"
        e = env(llm=FakeLLM(reply), images={"2": stored_image(caption=caption)}, pictures={CHART_URL: chart_png()})
        for sid in ("1", "2"):
            e.ff.pick(sid)
        e.ff.assign_numbers()
        image = next(c for c in e.ff.candidates.values() if c["kind"] == "web_image")
        assert image["title"] == "国内シェアと売上高の推移（各社比較）"
        assert "図7" not in image["shows"] and "図7" not in e.ff.brief("1")
        n = e.ff.registry[image["id"]]["number"]
        assert n < 7
        # a paragraph that quotes the title names the image only
        text = (f"図{n}「{image['title']}」は各社のシェアと売上高の推移を並べたものである。"
                + "この点は市場の構造を理解するうえで重要である。" * 8)
        assert FF.figure_numbers_in(text) == [n]
        assert e.ff.reconcile({"1": text})["unmatched"] == []
        e.ff.after_write("1", text)
        collection, _g = e.ff.build_collection()
        fig = next(f for f in collection.figures if f.plan_id == image["id"])
        assert "図7" not in fig.title and "図7" not in fig.caption and "出典" in fig.caption

    def test_generator_limit_reads_the_writing_target(self, tmp_path):
        gen = FigureTableGenerator(output_dir=tmp_path)
        assert gen._section_image_limit({"content": "", "target_chars": 3200}) == 3
        assert gen._section_image_limit({"content": ""}, target_chars=5000) == 5
        assert gen._section_image_limit({"content": "本" * 2100, "target_chars": 9000}) == 2   # a body wins
        assert gen._section_image_limit({"content": ""}) == 2                                  # unknown
        assert gen._section_image_limit({"target_chars": "x"}) == 2

    def test_time_budget_skips_the_downloads(self, env):
        budget = Budget(exceeded=True)
        e = env(images={"2": stored_image()}, pictures={CHART_URL: chart_png()}, budget=budget)
        assert e.downloads == []
        assert budget.skipped_stages == ["web_image_collection"] == e.ff.skipped_stages
        assert not [c for c in e.ff.candidates.values() if c["kind"] == "web_image"]
        assert [c for c in e.ff.candidates.values() if c["kind"] == "chart"]      # charts from the one pass
        assert e.extractions == [1]
        within = env(images={"2": stored_image()}, pictures={CHART_URL: chart_png()}, budget=Budget())
        assert within.downloads == [CHART_URL] and within.ff.skipped_stages == []


# ----------------------------------------------------------------------
# pick
# ----------------------------------------------------------------------

class TestPick:

    def test_one_call_with_the_ranked_shortlist(self, env):
        e = env()
        plan = e.ff.pick("1")
        assert len(e.llm.calls) == 1
        call = e.llm.calls[0]
        assert call.stage == "figures"
        assert "国内シェアと売上高の動向" in call.prompt and "主要各社の国内シェアと売上高の比較" in call.prompt
        assert set(call.rows[0]) == {"id", "kind", "form", "title", "shows", "score"}
        assert [r["score"] for r in call.rows] == sorted((r["score"] for r in call.rows), reverse=True)
        assert [r["id"] for r in call.rows] == plan["offered"]
        assert plan["chosen"] == [call.rows[0]["id"]] and plan["fallback"] is False
        assert plan["judgments"] == {call.rows[0]["id"]: "水準の違いを読み取る"}
        assert set(plan) >= {"section", "cap", "offered", "chosen", "judgments", "demoted"}
        assert "最大 3 件" in call.system and "{cap}" not in call.system
        # no value of the data is in the prompt's candidate list beyond shows / title
        assert e.ff.pick("1") is plan and len(e.llm.calls) == 1        # never asked twice

    def test_the_prompt_is_its_own_constant(self):
        from deep_research_tool.chartkit import spec
        assert FF.FIGURE_PICK_PROMPT_JA not in json.dumps(spec.STYLE_GUIDES, ensure_ascii=False)
        assert set(FF.FIGURE_PICK_PROMPTS) == {"ja", "en"}

    @pytest.mark.parametrize("reply", ["", "図は不要だと思います。", "{\"figures\": \"all\"}", "```json\n{broken\n```"])
    def test_unreadable_reply_falls_back_without_retry(self, env, reply):
        e = env(llm=FakeLLM(lambda rows, prompt: reply), targets={"1": 8000, "2": 8000})
        plan = e.ff.pick("1")
        assert len(e.llm.calls) == 1
        assert plan["fallback"] is True and len(plan["chosen"]) == 2
        assert plan["chosen"][0] == plan["offered"][0] and plan["judgments"] == {}
        firsts = [c for c in plan["offered"] if not e.ff.candidates[c]["duplicate_of"]]
        assert plan["chosen"] == firsts[:2]

    def test_fallback_respects_a_cap_of_one(self, env):
        e = env(llm=FakeLLM(lambda rows, prompt: "?"), targets={"1": 900, "2": 900})
        assert len(e.ff.pick("1")["chosen"]) == 1

    def test_failed_call_falls_back(self, env):
        class Boom(FakeLLM):
            def generate(self, *a, **k):
                self.calls.append(1)
                raise RuntimeError("down")
        e = env(llm=Boom())
        plan = e.ff.pick("1")
        assert plan["fallback"] and plan["chosen"] and "down" in plan["error"] and len(e.llm.calls) == 1

    def test_an_id_that_was_not_offered_is_ignored(self, env):
        def reply(rows, prompt):
            return json.dumps({"figures": [{"id": "ch_000000000000", "reason": "x"},
                                           {"id": rows[1]["id"], "reason": "y"}]})
        e = env(llm=FakeLLM(reply))
        plan = e.ff.pick("1")
        assert plan["chosen"] == [plan["offered"][1]] and plan["ignored_ids"] == ["ch_000000000000"]
        assert plan["fallback"] is False
        # an id of another chapter is not offered here either
        other = next(c["id"] for c in e.ff.candidates.values() if c["section"] == "1")
        e2 = env(llm=FakeLLM(lambda rows, prompt: json.dumps([other])))
        plan2 = e2.ff.pick("2")
        assert other not in plan2["chosen"] and plan2["fallback"] is True      # only unknown ids

    def test_explicit_none_is_respected(self, env):
        e = env(llm=FakeLLM(lambda rows, prompt: '{"figures": []}'))
        plan = e.ff.pick("1")
        assert plan["chosen"] == [] and plan["fallback"] is False

    def test_caps_are_enforced_on_the_reply(self, env):
        def everything(rows, prompt):
            return json.dumps({"figures": [{"id": r["id"], "reason": ""} for r in rows]})
        e = env(llm=FakeLLM(everything), targets={"1": 2000, "2": 9000},
                chart=FF.ChartSettings(max_per_section=3))
        assert len(e.ff.pick("1")["chosen"]) == 2                      # cap 2
        plan = e.ff.pick("2")
        assert len(plan["chosen"]) == 3                                # cap 9, charts at most 3
        sets = [tuple(sorted(e.ff.candidates[c]["series_identity"])) for c in plan["chosen"]]
        assert len(sets) == len(set(sets))                             # one form per series set

    def test_no_candidates_no_call(self, env):
        e = env(store=NumericalDataStore(research_topic="x"))
        plan = e.ff.pick("1")
        assert e.llm.calls == [] and plan["chosen"] == [] and plan["llm_called"] is False
        assert e.ff.brief("1") == ""

    def test_calls_never_exceed_one_per_chapter(self, env):
        e = env()
        for sid in ("1", "2", "1", "2"):
            e.ff.pick(sid)
        assert len(e.llm.calls) == 2


# ----------------------------------------------------------------------
# numbers, brief, paragraph check
# ----------------------------------------------------------------------

def pick_n(n):
    return lambda rows, prompt: json.dumps(
        {"figures": [{"id": r["id"], "reason": "違いを見る"} for r in
                     [r for r in rows if True][:n]]}, ensure_ascii=False)


def planned(env, n=2, **kw):
    kw.setdefault("targets", {"1": 6000, "2": 6000})
    e = env(llm=FakeLLM(pick_n(n)), **kw)
    for sid in ("2", "1"):                                             # the pick order does not matter
        e.ff.pick(sid)
    e.ff.assign_numbers()
    return e


class TestNumbersAndBrief:

    def test_global_numbers_in_report_order(self, env):
        e = planned(env)
        chosen = e.ff.chapters["1"]["chosen"] + e.ff.chapters["2"]["chosen"]
        assert len(chosen) == 4
        assert [e.ff.registry[c]["number"] for c in chosen] == [1, 2, 3, 4]
        for c in chosen:
            r = e.ff.registry[c]
            assert r == {"number": r["number"], "placement": "body",
                         "section": e.ff.candidates[c]["section"], "anchor": f"fig-{r['number']}"}
        before = json.dumps(e.ff.registry, sort_keys=True)
        e.ff.assign_numbers()
        assert json.dumps(e.ff.registry, sort_keys=True) == before

    def test_brief(self, env):
        e = planned(env)
        brief = e.ff.brief("1")
        lines = brief.splitlines()
        assert len(lines) == 2 and lines[0].startswith("- 図1「") and lines[1].startswith("- 図2「")
        for cid, line in zip(e.ff.chapters["1"]["chosen"], lines):
            cand = e.ff.candidates[cid]
            assert cand["title"] in line and cand["shows"] in line and "出所" in line
            assert "主な値: " in line
            for kv in cand["key_values"]:
                assert kv["label"] in line
        assert "図3" in e.ff.brief("2") and "図1" not in e.ff.brief("2")
        assert e.ff.brief("9") == ""

    def test_brief_values_carry_units(self, env):
        e = planned(env)
        text = e.ff.brief("1") + e.ff.brief("2")
        assert any(u in text for u in ("億円", "%", "万トン"))

    def test_summary_inputs(self, env):
        e = planned(env)
        figs = e.ff.summary_inputs()["figures"]
        assert [f["number"] for f in figs] == [1, 2, 3, 4]
        assert all({"id", "number", "title", "section", "shows", "key_values", "source_line"} <= set(f)
                   for f in figs)
        assert all("panel" not in f for f in figs)


class TestParagraphCheck:

    def test_names_figure(self):
        assert FF.names_figure(para(3), 3)
        assert FF.names_figure(para(3, digits="３"), 3)                # full-width digit
        assert FF.names_figure(para(3, digits=" 3"), 3)                # 図 3
        assert FF.names_figure(para(3, digits="　３"), 3)
        assert FF.names_figure(para(12, digits="１２"), 12)
        assert not FF.names_figure(para(12), 1)                        # 図12 is not 図1
        assert not FF.names_figure(para(3, n=60), 3)                   # too short
        assert len(para(3, n=60)) < 150 <= len(para(3))
        assert not FF.names_figure("## 図3 の説明" + "あ" * 200, 3)    # a heading is no paragraph
        assert not FF.names_figure("| 図3 | " + "あ" * 200 + " |", 3)
        # the reference and the length must be in the SAME paragraph
        assert not FF.names_figure("図3を参照。\n\n" + "あ" * 200, 3)
        assert FF.figure_numbers_in("図1と図 ２、Figure 3、図表4") == [1, 2, 3]

    def test_after_write_demotes_the_unexplained(self, env):
        e = planned(env)
        a, b = e.ff.chapters["1"]["chosen"]
        demoted = e.ff.after_write("1", "序文。\n\n" + para(1) + "\n\n図2も参照。")
        assert demoted == [b]
        plan = e.ff.chapters["1"]
        assert plan["demoted"] == [{"id": b, "reason": plan["demoted"][0]["reason"], "at": "write"}]
        assert "150" in plan["demoted"][0]["reason"] and "図2" in plan["demoted"][0]["reason"]
        assert e.ff.registry[a]["placement"] == "body"
        assert e.ff.registry[b] == {"number": 2, "placement": "appendix", "section": "1", "anchor": "fig-2"}
        assert e.ff.body_ids("1") == [a]
        assert "図2" not in e.ff.brief("1")
        assert e.ff.after_write("1", para(1)) == []                    # not demoted twice

    def test_reconcile_after_verification(self, env):
        e = planned(env)
        e.ff.after_write("1", para(1) + "\n" + para(2))
        e.ff.after_write("2", para(3) + "\n" + para(4))
        final = {"1": para(1) + "\n\n" + para(2, n=40) + "\n\n図9にも触れる。",
                 "2": para(3) + "\n" + para(4, digits="４")}
        before = json.dumps(final, ensure_ascii=False)
        result = e.ff.reconcile(final)
        assert json.dumps(final, ensure_ascii=False) == before        # the text is never edited
        b = e.ff.chapters["1"]["chosen"][1]
        assert result["demoted"] == [b]
        assert e.ff.chapters["1"]["demoted"][0]["at"] == "verify"
        assert e.ff.registry[b]["number"] == 2 and e.ff.registry[b]["placement"] == "appendix"
        assert result["unmatched"] == [{"section": "1", "number": 9}]
        assert len(result["warnings"]) == 2 and "図9" in result["warnings"][1]
        assert all(w in e.ff.warnings for w in result["warnings"])

    def test_reconcile_reads_chapter_objects(self, env):
        e = planned(env)
        chapters = [SimpleNamespace(section_id="1", content=para(1) + "\n" + para(2)),
                    {"section": "2", "body": para(3)}]
        result = e.ff.reconcile(chapters)
        assert result["demoted"] == [e.ff.chapters["2"]["chosen"][1]] and result["unmatched"] == []

    def test_a_chapter_that_is_not_passed_is_not_judged(self, env):
        e = planned(env)
        assert e.ff.reconcile({"1": para(1) + "\n" + para(2)})["demoted"] == []
        assert len(e.ff.body_ids("2")) == 2


# ----------------------------------------------------------------------
# the collection
# ----------------------------------------------------------------------

def written(env, **kw):
    e = planned(env, **kw)
    e.ff.after_write("1", para(1) + "\n" + para(2))
    e.ff.after_write("2", para(3))                                     # 図4 is not explained
    return e


class TestCollection:

    def test_body_and_appendix(self, env):
        e = written(env)
        collection, gen = e.ff.build_collection()
        assert gen is e.gen and len(e.llm.calls) == 2                  # rendering only
        charts = collection.charts
        body = [f for f in charts if f.placement == "body"]
        appendix = [f for f in charts if f.placement == "appendix"]
        assert [f.number for f in body] == [1, 2, 3]
        assert [f.section_id for f in body] == ["1", "1", "2"]
        for f in charts:
            assert f.figure_type == FigureType.CHART and Path(f.image_path).is_file()
            assert Path(f.image_path).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
            assert f.anchor == f"fig-{f.number}" and f.plan_id == f.figure_id and f.shows
            assert f.chart_data["title"] == f.title and f.chart_data["series"]
            assert e.ff.registry[f.plan_id]["number"] == f.number
        # body: caption block with the reason as 見るべき点 and the data line
        assert all("見るべき点: 違いを見る" in f.caption for f in body)
        assert all("出所（データ）" in f.caption for f in body)
        # appendix: one line (what it shows + source), no judgment
        demoted = e.ff.chapters["2"]["chosen"][1]
        assert demoted in [f.plan_id for f in appendix]
        for f in appendix:
            cand = e.ff.candidates[f.plan_id]
            assert f.caption == f"{cand['shows']} {cand['source_line']}".strip()
            assert "見るべき点" not in f.caption
        numbers = [f.number for f in charts]
        assert len(numbers) == len(set(numbers))
        assert next(f for f in appendix if f.plan_id == demoted).number == 4       # kept its number
        assert min(f.number for f in appendix if f.plan_id != demoted) == 5        # the others follow

    def test_appendix_is_at_most_twenty_by_score(self, env, monkeypatch):
        e = written(env)
        total = len(e.ff.candidates)
        assert total > 20
        collection, _gen = e.ff.build_collection()
        appendix = [f for f in collection.charts if f.placement == "appendix"]
        assert 0 < len(appendix) <= FF.APPENDIX_MAX == 20
        scores = [e.ff.candidates[f.plan_id]["score"] for f in appendix]
        assert scores == sorted(scores, reverse=True)
        monkeypatch.setattr(FF, "APPENDIX_MAX", 3)
        e2 = written(env)
        ids = e2.ff.appendix_ids()
        assert len(ids) == 3
        assert e2.ff.chapters["2"]["chosen"][1] in ids                 # a demoted figure is always listed
        # one form per series set, and none that is in the body
        body_sets = {tuple(sorted(e2.ff.candidates[c]["series_identity"])) for c in e2.ff.body_ids()}
        sets = [tuple(sorted(e2.ff.candidates[c]["series_identity"])) for c in ids]
        assert len(sets) == len(set(sets)) and not body_sets & set(sets)

    def test_a_figure_demoted_after_the_first_build_is_never_left_out(self, env, monkeypatch):
        monkeypatch.setattr(FF, "APPENDIX_MAX", 3)
        e = written(env)                                    # 図1-3 in the body, 図4 demoted at write
        first, _g = e.ff.build_collection()                 # the appendix is full: 図4 and 2 unchosen
        assert len([f for f in first.charts if f.placement == "appendix"]) == 3
        one = next(f.plan_id for f in first.charts if f.number == 1)
        # the verification removed 図1's paragraph
        assert e.ff.reconcile({"1": para(2), "2": para(3)})["demoted"] == [one]
        second, _g = e.ff.build_collection()
        drawn = {f.plan_id: (f.number, f.placement) for f in second.charts}
        for cid, r in e.ff.registry.items():                # every number is in the report
            assert drawn.get(cid) == (r["number"], r["placement"]), cid
        assert drawn[one] == (1, "appendix")
        # the unchosen candidates are not added beyond the limit
        assert {c for c, (_n, p) in drawn.items() if p == "appendix"} == \
            {f.plan_id for f in first.charts if f.placement == "appendix"} | {one}

    def test_charts_html_lists_every_candidate(self, env):
        e = written(env)
        collection, _gen = e.ff.build_collection()
        page = e.ff.charts_html_path.read_text(encoding="utf-8")
        panels, sections = e.ff.charts_page
        charts = [c for c in e.ff.candidates.values() if c["kind"] == "chart"]
        assert len(panels) == len(charts) > len(collection.charts)
        assert sorted(i for s in sections for i in s["panel_ids"]) == sorted(c["id"] for c in charts)
        assert [s["title"] for s in sections] == ["1. 国内シェアと売上高の動向", "2. 生産量の推移"]
        for c in charts:
            assert f'id="cv_{c["id"]}"' in page or c["id"] in page
        y = json.loads((e.out / "chart_yield.json").read_text(encoding="utf-8"))
        assert y["figure_first"] is True and y["charts"] == len(collection.charts)
        assert y["chapters"]["1"]["chosen"] == e.ff.chapters["1"]["chosen"]

    def test_semantics_freeze_with_the_collection(self, env):
        e = written(env)
        collection, _gen = e.ff.build_collection()
        chapters = {"1": para(1)}
        a = build_semantic_manifest(chapters, collection)
        again, _g = e.ff.build_collection()
        b = build_semantic_manifest(chapters, again)
        assert a == b                                                   # rebuilt from the plan: the same

    def test_rebuild_is_identical_and_keeps_numbers(self, env):
        e = written(env)
        first, _g = e.ff.build_collection()
        registry = json.dumps(e.ff.registry, sort_keys=True)
        second, _g = e.ff.build_collection()
        assert json.dumps(e.ff.registry, sort_keys=True) == registry
        assert [f.to_dict() for f in first.charts] == [f.to_dict() for f in second.charts]

    def test_reason_with_a_foreign_number_is_not_printed(self, env):
        def reply(rows, prompt):
            return json.dumps({"figures": [{"id": rows[0]["id"], "reason": "A社が987億円で首位"}]},
                              ensure_ascii=False)
        e = env(llm=FakeLLM(reply))
        e.ff.pick("1")
        e.ff.assign_numbers()
        collection, _g = e.ff.build_collection()
        body = next(f for f in collection.charts if f.placement == "body")
        assert "987" not in body.caption and "見るべき点" in body.caption
        assert e.ff.chapters["1"]["judgments"]                         # the reason stays in the plan

    def test_web_image_in_the_body(self, env):
        def reply(rows, prompt):
            return json.dumps({"figures": [{"id": r["id"], "reason": ""} for r in rows
                                           if r["kind"] == "web_image"]})
        e = env(llm=FakeLLM(reply), images={"2": stored_image()}, pictures={CHART_URL: chart_png()})
        kinds = [r["kind"] for r in e.ff.pick("1") and e.llm.calls[0].rows]
        assert "web_image" in kinds and "chart" in kinds                # offered together
        e.ff.assign_numbers()
        wid = e.ff.chapters["1"]["chosen"][0]
        assert "図1" in e.ff.brief("1") and "出典" in e.ff.brief("1")
        e.ff.after_write("1", para(1))
        collection, gen = e.ff.build_collection()
        fig = collection.figures[0]
        assert (fig.figure_type, fig.number, fig.placement, fig.plan_id) == (FigureType.IMAGE, 1, "body", wid)
        assert fig.figure_id == "fig_1_1" and Path(fig.image_path).is_file() and "出典" in fig.caption
        record = json.loads((e.out / "web_images.json").read_text(encoding="utf-8"))
        assert [a["url"] for a in record["accepted"]] == [CHART_URL]

    def test_tables_as_today_when_asked(self, env, monkeypatch):
        e = written(env)
        seen = {}

        def fake(session, evidence_locker, recommendations, include_images, include_tables, demoted_tables):
            seen.update(images=include_images, tables=include_tables)
            return ftg.FigureTableCollection(tables=[ftg.TableData("t1", "表", "c", ["a"], [[1]])])
        monkeypatch.setattr(e.gen, "generate_from_recommendations", fake)
        collection, _g = e.ff.build_collection(include_tables=True)
        assert seen == {"images": False, "tables": True} and len(collection.tables) == 1
        assert e.ff.build_collection()[0].tables == []


# ----------------------------------------------------------------------
# files: resume and revision
# ----------------------------------------------------------------------

class TestFiles:

    def test_plan_and_registry_files(self, env):
        e = written(env)
        plan_path, reg_path = e.ff.save()
        assert (plan_path.name, reg_path.name) == ("figure_plan.json", "figure_registry.json")
        assert plan_path.parent == e.out and plan_path.parent.name == "figures"
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        registry = json.loads(reg_path.read_text(encoding="utf-8"))
        assert plan["version"] == 1 and len(plan["candidates"]) == len(e.ff.candidates)
        cand = plan["candidates"][0]
        assert set(cand) >= {"id", "kind", "section", "form", "series_keys", "title", "shows", "key_values",
                             "source_line", "claim_ids", "score", "score_parts", "panel"}
        chapter = plan["chapters"][0]
        assert set(chapter) >= {"section", "cap", "offered", "chosen", "judgments", "demoted"}
        assert plan["chapters"][1]["demoted"][0]["at"] == "write"
        assert all(set(r) == {"number", "placement", "section", "anchor"} for r in registry.values())
        assert plan["settings"]["score_weights"] == C.SCORE_WEIGHTS
        # save(dir) takes the folder that holds figures/, too
        assert e.ff.save(e.out.parent)[0] == plan_path

    def test_a_loaded_plan_is_never_recomputed(self, env):
        e = written(env)
        e.ff.build_collection()
        registry = json.loads(json.dumps(e.ff.registry))
        chosen = {sid: list(p["chosen"]) for sid, p in e.ff.chapters.items()}

        r = env(prepare=False, out=e.out, llm=FakeLLM(lambda rows, prompt: "[]"))
        assert r.ff.load(e.out.parent) is True and r.ff.loaded
        r.ff.prepare(r.session, r.locker, r.parts, {"1": 100, "2": 100})
        assert r.extractions == [] and r.downloads == []
        for sid in ("1", "2"):
            assert r.ff.pick(sid)["chosen"] == chosen[sid]
        r.ff.assign_numbers()
        assert r.llm.calls == [] and r.ff.registry == registry
        assert r.ff.chapters["1"]["cap"] == e.ff.chapters["1"]["cap"]
        assert r.ff.brief("1") == e.ff.brief("1")
        a, _g = e.ff.build_collection()
        b, _g = r.ff.build_collection()
        assert [(f.plan_id, f.number, f.placement, f.title, f.caption) for f in a.charts] == \
               [(f.plan_id, f.number, f.placement, f.title, f.caption) for f in b.charts]
        assert r.ff.registry == registry

    def test_numbers_are_never_reassigned_after_a_demotion(self, env):
        e = planned(env)
        first = dict((c, r["number"]) for c, r in e.ff.registry.items())
        e.ff.after_write("1", "短い。")                                # both figures of chapter 1 go
        e.ff.assign_numbers()
        assert {c: r["number"] for c, r in e.ff.registry.items()} == first
        assert [e.ff.registry[c]["number"] for c in e.ff.body_ids()] == [3, 4]      # gaps stay
        r = env(prepare=False, out=e.out)
        assert r.ff.load()
        r.ff.assign_numbers()
        assert {c: x["number"] for c, x in r.ff.registry.items()} == first
        collection, _g = r.ff.build_collection()
        nums = {f.plan_id: f.number for f in collection.charts}
        assert all(nums[c] == n for c, n in first.items())
        assert min(n for c, n in nums.items() if c not in first) == 5

    def test_load_without_files(self, env, tmp_path):
        e = env(prepare=False)
        assert e.ff.load(tmp_path / "nothing") is False and not e.ff.loaded

    def test_web_image_paths_are_portable(self, env):
        e = env(images={"2": stored_image()}, pictures={CHART_URL: chart_png()})
        plan = json.loads(e.ff.save()[0].read_text(encoding="utf-8"))
        image = next(c for c in plan["candidates"] if c["kind"] == "web_image")
        assert not Path(image["image"]["image_path"]).is_absolute()
        assert (e.out / image["image"]["image_path"]).is_file()

    def test_revision_adopts_the_kept_chapters(self, env):
        parent = written(env)
        parent.ff.build_collection()
        plan_path, reg_path = parent.ff.save()
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        registry = json.loads(reg_path.read_text(encoding="utf-8"))
        top = max(r["number"] for r in registry.values())
        kept_body = [c for c in parent.ff.body_ids("1")]

        child = env(prepare=False, llm=FakeLLM(pick_n(2)), targets={"1": 6000, "2": 6000})
        adopted = child.ff.adopt_parent(registry, plan, ["1"], parent_dir=parent.out)
        assert set(kept_body) <= set(adopted)
        child.ff.prepare(child.session, child.locker, child.parts, child.targets)
        for sid in ("1", "2"):
            child.ff.pick(sid)
        child.ff.assign_numbers()
        assert len(child.llm.calls) == 1 and "生産量の推移" in child.llm.calls[0].prompt   # chapter 2 only
        assert child.ff.chapters["1"]["chosen"] == parent.ff.chapters["1"]["chosen"]
        for cid in adopted:
            assert child.ff.registry[cid] == registry[cid]             # number and placement kept
        new = child.ff.chapters["2"]["chosen"]
        assert [child.ff.registry[c]["number"] for c in new] == [top + 1, top + 2]
        assert child.ff.brief("1") == parent.ff.brief("1")
        collection, _g = child.ff.build_collection()
        nums = [f.number for f in collection.charts]
        assert len(nums) == len(set(nums))
        assert {f.number for f in collection.charts if f.placement == "body" and f.section_id == "1"} == {1, 2}

    def test_a_revised_chapter_never_takes_a_kept_chapters_web_image(self, env):
        def image_first(rows, prompt):
            return json.dumps({"figures": [{"id": r["id"], "reason": ""} for r in rows
                                           if r["kind"] == "web_image"]})
        images, pictures = {"2": stored_image()}, {CHART_URL: chart_png()}
        parent = env(llm=FakeLLM(image_first), images=images, pictures=pictures)
        wid = next(c["id"] for c in parent.ff.candidates.values() if c["kind"] == "web_image")
        assert parent.ff.candidates[wid]["section"] == "1"
        parent.ff.pick("1")
        parent.ff.assign_numbers()
        plan_path, reg_path = parent.ff.save()
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        registry = json.loads(reg_path.read_text(encoding="utf-8"))
        assert registry[wid]["placement"] == "body"

        # the revised chapter 2 (now on the same subject) finds the same
        # page, and so the same picture, again
        child = env(prepare=False, images=images, pictures=pictures,
                    sections={"1": SECTIONS["1"], "2": ("国内シェアと売上高の推移", "各社の国内シェアと売上高の推移")})
        child.ff.adopt_parent(registry, plan, ["1"], parent_dir=parent.out)
        child.ff.prepare(child.session, child.locker, child.parts, child.targets)
        cand = child.ff.candidates[wid]
        assert cand["section"] == "1" and cand.get("adopted") is True
        assert child.ff.registry[wid] == registry[wid]
        assert not [c for c in child.ff.candidates.values()
                    if c["kind"] == "web_image" and c["section"] == "2"]

    def test_parent_without_a_plan_adopts_nothing(self, env):
        child = env(prepare=False)
        assert child.ff.adopt_parent({}, {}, ["1"]) == []
        child.ff.prepare(child.session, child.locker, child.parts, child.targets)
        child.ff.pick("1")
        child.ff.assign_numbers()
        assert sorted(r["number"] for r in child.ff.registry.values()) == [1]


# ----------------------------------------------------------------------
# without a plan nothing changes
# ----------------------------------------------------------------------

class TestWithoutAPlan:

    def test_figure_dict_is_unchanged_when_unset(self):
        fig = Figure("f1", FigureType.CHART, "t", "c", section_id="1")
        assert list(fig.to_dict()) == ["figure_id", "figure_type", "title", "caption", "source_url",
                                       "source_title", "section_id", "image_path", "alt_text", "width",
                                       "height", "chart_data"]
        back = Figure.from_dict(fig.to_dict())
        assert (back.number, back.placement, back.anchor, back.plan_id, back.shows) == (None,) * 5

    def test_planned_fields_round_trip(self):
        fig = Figure("f1", FigureType.CHART, "t", "c", number=3, placement="body", anchor="fig-3",
                     plan_id="ch_x", shows="s")
        data = fig.to_dict()
        assert (data["number"], data["placement"], data["anchor"], data["plan_id"], data["shows"]) == \
            (3, "body", "fig-3", "ch_x", "s")
        back = Figure.from_dict(data)
        assert (back.number, back.placement, back.anchor, back.plan_id, back.shows) == \
            (3, "body", "fig-3", "ch_x", "s")

    def test_markdown_numbering_without_planned_numbers(self, tmp_path):
        gen = FigureTableGenerator(output_dir=tmp_path)
        png = tmp_path / "a.png"
        png.write_bytes(chart_png())
        counter = [0]
        a = gen._markdown_figure_block(Figure("a", FigureType.CHART, "甲", "c", image_path=png), counter)
        b = gen._markdown_figure_block(Figure("b", FigureType.CHART, "乙", "c", image_path=png), counter)
        assert a[0] == "**図1　甲**" and b[0] == "**図2　乙**" and counter == [2]
        c = gen._markdown_figure_block(
            Figure("c", FigureType.CHART, "丙", "c", image_path=png, number=7), counter)
        assert c[0] == "**図7　丙**" and counter == [2]                # a planned number is printed as it is

    def test_appendix_heading_is_back_matter(self):
        for text in ftg.APPENDIX_FIGURES_HEADING.values():
            assert ftg.BACK_MATTER_RE.match(text)
