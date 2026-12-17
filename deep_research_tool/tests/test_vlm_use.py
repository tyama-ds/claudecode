"""
Tests for the optional uses of the image model (VLM) in the figure stage:
the web-image veto, chart reading into Figure.vlm_estimate, the reply
cache, the per-run request cap, make_vision_use's decision table and the
付録E builder (vision/use.py, vision/estimate_chapter.py and their hooks in
report/figure_table_generator.py).

Nothing here touches the Web or a model: the image model is a scripted
FakeVisionClient, pictures are generated with PIL, and the downloader /
page fetcher are replaced.
"""

import hashlib
import io
import json
import random
import threading
from datetime import datetime
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from deep_research_tool.evidence.locker import EvidenceLocker
from deep_research_tool.report import figure_table_generator as ftg
from deep_research_tool.report import web_images as wi
from deep_research_tool.report.figure_table_generator import (
    Figure, FigureTableCollection, FigureTableGenerator, FigureType)
from deep_research_tool.report.semantic_manifest import figure_semantics
from deep_research_tool.research.query_generator import (
    ResearchPlan, TableOfContents, TableOfContentsItem)
from deep_research_tool.research.researcher import ResearchSession
from deep_research_tool.utils.helpers import ResearchWarnings
from deep_research_tool.vision import use as vuse
from deep_research_tool.vision.client import VisionReply
from deep_research_tool.vision.estimate_chapter import build_estimate_appendix
from deep_research_tool.vision.prompts import CLASSIFY, PROMPT_VERSION, READ_CHART
from deep_research_tool.vision.use import ImageVerdict, VisionUse, make_vision_use, validate_estimate


# ---------------------------------------------------------------------------
# pictures and the scripted image model
# ---------------------------------------------------------------------------

def chart_png(seed=1, w=640, h=400) -> bytes:
    """A chart-like picture the rules accept (textured, many colours)."""
    rnd = random.Random(seed)
    im = Image.new("RGB", (w, h))
    im.putdata([(225 + rnd.randrange(256) // 9,) * 3 for _ in range(w * h)])
    d = ImageDraw.Draw(im)
    for i in range(6):
        x = 60 + i * 90
        top = rnd.randrange(60, 300)
        d.rectangle([x, top, x + 50, h - 40],
                    fill=(rnd.randrange(200), rnd.randrange(200), rnd.randrange(200)))
    d.line([40, h - 40, w - 20, h - 40], fill=(0, 0, 0), width=2)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def logo_png() -> bytes:
    """A logo the rules reject (flat colours on a transparent ground)."""
    im = Image.new("RGBA", (420, 240), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse([40, 60, 160, 180], fill=(200, 0, 0, 255))
    d.rectangle([190, 100, 380, 140], fill=(20, 20, 20, 255))
    buf = io.BytesIO()
    im.save(buf, format="PNG", compress_level=0)
    return buf.getvalue()


def tiny_png(n: int) -> bytes:
    """A small distinct picture (for the model only; never through the rules)."""
    im = Image.new("RGB", (32, 32), (n % 256, (n * 7) % 256, (n * 13) % 256))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def digest(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def classify(cls, conf=0.9):
    return json.dumps({"class": cls, "confidence": conf, "what": "x"})


def reading(labels=("2020", "2021", "2022"), values=(12, 15, 19), unit="億円",
            max_label="2022", trend="up", ctype="bar", series=None, is_chart=True):
    if series is None:
        series = [{"name": "売上高", "points": [{"label": l, "value": v}
                                             for l, v in zip(labels, values)]}]
    return json.dumps({"is_chart": is_chart, "chart_type": ctype, "unit": unit, "series": series,
                       "max_label": max_label, "min_label": labels[0], "trend": trend,
                       "description": "売上高は2022年に最大の19億円"}, ensure_ascii=False)


class FakeVisionClient:
    """Scripted per image (sha1 of the bytes): {"classify": text | Exception
    | VisionReply, "read": ...}. Records every request; thread-safe."""

    def __init__(self, script=None, default_classify=None, default_read=None,
                 model="qwen2.5vl:7b", base_url="http://vlm.test:11434", delay=0.0):
        self.script = script or {}
        self.default_classify = default_classify
        self.default_read = default_read
        self.model = model
        self.base_url = base_url
        self.llm = SimpleNamespace(model=model, base_url=base_url)
        self.calls = []
        self.delay = delay
        self._lock = threading.Lock()

    def ask(self, prompt, image, system=None, max_tokens=600):
        kind = "classify" if prompt == CLASSIFY else "read" if prompt == READ_CHART else "other"
        from deep_research_tool.utils.timing import current_llm_stage
        with self._lock:
            self.calls.append((kind, digest(image), max_tokens, current_llm_stage()))
        if self.delay:
            import time
            time.sleep(self.delay)
        entry = self.script.get(digest(image), {})
        answer = entry.get(kind, self.default_classify if kind == "classify" else self.default_read)
        if isinstance(answer, BaseException):
            raise answer
        if isinstance(answer, VisionReply):
            return answer
        if answer is None:
            return VisionReply("", 0.1, error="no script")
        return VisionReply(answer, 0.5)


def make_use(client, **kw):
    kw.setdefault("image_check_on", True)
    kw.setdefault("veto_classes", ("logo", "banner"))
    return VisionUse(client, **kw)


@pytest.fixture(autouse=True)
def fresh_warnings():
    ResearchWarnings.reset()
    yield
    ResearchWarnings.reset()


def warnings_of(source="VLM"):
    return [w for w in ResearchWarnings.get_instance().get_all() if w["source"] == source]


# ---------------------------------------------------------------------------
# the figure stage harness (as tests/test_web_images.py)
# ---------------------------------------------------------------------------

PAGE = "https://x.example/p"


def make_session(sections):
    session = ResearchSession(query="サンプル工業の事業と技術")
    session.research_plan = ResearchPlan(
        title="サンプル工業の事業と技術", summary="",
        table_of_contents=TableOfContents(title="t", items=[
            TableOfContentsItem(section=sid, title=data["title"],
                                description=data.get("description", ""), subsections=[])
            for sid, data in sections.items()]))
    session.section_contents = {
        sid: {"title": data["title"], "content": data.get("content", "本文。" * 400),
              "images": data.get("images", []), **data.get("extra", {})}
        for sid, data in sections.items()}
    return session


def stored(html, url, title=""):
    return [dict(img, page_title=title or img.get("page_title", ""), page_url=url)
            for img in wi.page_images_for_storage(html, url)]


@pytest.fixture
def offline(monkeypatch):
    def _blocked(*a, **k):
        raise AssertionError("network access in a test")
    monkeypatch.setattr(ftg.requests, "get", _blocked)


def make_generator(tmp_path, monkeypatch, pictures, max_workers=1, **kwargs):
    gen = FigureTableGenerator(output_dir=tmp_path / "figures", max_workers=max_workers, **kwargs)
    downloads = []

    def fake_download(url, referer=None):
        downloads.append(url)
        raw = pictures.get(url)
        return (None, raw) if raw else (None, None)

    monkeypatch.setattr(gen, "_download_image", fake_download)
    monkeypatch.setattr(gen, "_fetch_page_html", lambda url: None)
    gen.downloads = downloads
    return gen


def run_images(gen, session):
    return gen.generate_figures_and_tables(session, EvidenceLocker(output_dir=gen.output_dir),
                                           include_images=True, include_tables=False,
                                           include_charts=False)


def figure_page(n, extra=""):
    figs = "".join(
        f'<figure><img src="/c/{i}.png"><figcaption>図{i} セグメント別売上高の内訳{i}</figcaption></figure>'
        for i in range(1, n + 1))
    return f"<main>{figs}{extra}</main>"


def one_section(n=3, body=500, extra=""):
    return {"1": {"title": "セグメント別売上高の動向", "content": "あ" * body,
                  "images": stored(figure_page(n, extra), PAGE, "サンプル工業 IR")}}


def pics(n, seed=10):
    return {f"https://x.example/c/{i}.png": chart_png(seed + i) for i in range(1, n + 1)}


def record_of(gen):
    return json.loads((gen.output_dir / "web_images.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# use 1: the web-image veto
# ---------------------------------------------------------------------------

class TestVetoRules:

    def test_veto_needs_a_measured_class_and_confidence(self):
        imgs = {name: chart_png(i) for i, name in enumerate(
            ["logo9", "logo59", "logo60", "person", "chart", "banner"])}
        script = {digest(imgs["logo9"]): {"classify": classify("logo", 0.9)},
                  digest(imgs["logo59"]): {"classify": classify("logo", 0.59)},
                  digest(imgs["logo60"]): {"classify": classify("logo", 0.6)},
                  digest(imgs["person"]): {"classify": classify("photo_person", 0.99)},
                  digest(imgs["chart"]): {"classify": classify("chart", 0.99)},
                  digest(imgs["banner"]): {"classify": classify("banner", 0.7)}}
        use = make_use(FakeVisionClient(script))
        got = {k: use.check_image(None, v, {}) for k, v in imgs.items()}
        assert {k: v.veto for k, v in got.items()} == {
            "logo9": True, "logo59": False, "logo60": True, "person": False,
            "chart": False, "banner": True}
        assert got["person"].cls == "photo_person"
        # photo_person counts only when the profile measured it (labelled folder)
        use = make_use(FakeVisionClient(script), veto_classes=("logo", "banner", "photo_person"))
        assert use.check_image(None, imgs["person"], {}).veto is True
        # an unknown class name never widens the veto
        use = make_use(FakeVisionClient(script), veto_classes=("logo", "chart"))
        assert use.veto_classes == ("logo",)
        assert use.check_image(None, imgs["chart"], {}).veto is False

    def test_rule_rejected_images_are_never_sent(self):
        client = FakeVisionClient(default_classify=classify("chart", 0.9))
        use = make_use(client)
        v = use.check_image(None, chart_png(1), {"reject_reason": wi.REASON_LOGO})
        assert v.veto is False and v.skipped == "rejected" and client.calls == []

    def test_errors_keep_the_decision(self):
        a, b, c, d = chart_png(1), chart_png(2), chart_png(3), chart_png(4)
        script = {digest(a): {"classify": VisionReply("", 1.0, error="timed out")},
                  digest(b): {"classify": "I think it is a logo"},
                  digest(c): {"classify": RuntimeError("boom")},
                  digest(d): {"classify": json.dumps({"class": "unicorn", "confidence": 1})}}
        use = make_use(FakeVisionClient(script))
        for img in (a, b, c, d):
            v = use.check_image(None, img, {})
            assert v.veto is False and v.cls == "" and v.error
        assert use.summary()["errors"] == 4 and use.summary()["vetoed"] == 0

    def test_cancel_propagates(self):
        from deep_research_tool.utils.cancellation import RunCancelled
        img = chart_png(1)
        use = make_use(FakeVisionClient({digest(img): {"classify": RunCancelled("stop"),
                                                       "read": RunCancelled("stop")}}),
                       chart_read_mode="values")
        with pytest.raises(RunCancelled):
            use.check_image(None, img, {})
        with pytest.raises(RunCancelled):
            use.read_chart(None, img)

    def test_cap_is_thread_safe(self):
        client = FakeVisionClient(default_classify=classify("chart", 0.9), delay=0.005)
        use = make_use(client, max_images=5)
        images = [tiny_png(i) for i in range(40)]
        barrier = threading.Barrier(20)
        out = []

        def worker(chunk):
            barrier.wait()
            for img in chunk:
                out.append(use.check_image(None, img, {}))

        threads = [threading.Thread(target=worker, args=(images[i::20],)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(client.calls) == 5
        s = use.summary()
        assert s["used"] == 5 and s["checked"] == 5 and s["skipped_cap"] == 35
        assert sorted(v.skipped or "" for v in out).count("cap") == 35

    def test_time_budget_stops_requests(self):
        client = FakeVisionClient(default_classify=classify("logo", 0.9),
                                  default_read=reading())
        stop = {"now": False}
        use = make_use(client, chart_read_mode="values", should_stop=lambda: stop["now"])
        assert use.check_image(None, chart_png(1), {}).veto is True
        stop["now"] = True
        v = use.check_image(None, chart_png(2), {})
        assert v.veto is False and v.skipped == "time"
        assert use.read_chart(None, chart_png(3)) is None
        assert len(client.calls) == 1 and use.summary()["skipped_time"] == 2

    def test_stage_labels_and_token_budgets(self):
        from deep_research_tool.vision.bench import MAX_TOKENS
        client = FakeVisionClient(default_classify=classify("chart"), default_read=reading())
        use = make_use(client, chart_read_mode="values")
        use.check_image(None, chart_png(1), {})
        use.read_chart(None, chart_png(1))
        assert [(k, t, s) for k, _d, t, s in client.calls] == [
            ("classify", MAX_TOKENS["classify"], "vlm_image_check"),
            ("read", MAX_TOKENS["read_chart"], "vlm_chart_read")]

    def test_verdict_dict(self):
        v = ImageVerdict(True, "logo", 0.91234, 1.234567)
        assert v.to_dict() == {"class": "logo", "confidence": 0.912, "seconds": 1.23}
        assert ImageVerdict(False, "", 0.0, 0.0, error="x", skipped="cap").to_dict() == {
            "class": None, "confidence": 0.0, "seconds": 0.0, "error": "x", "skipped": "cap"}


class TestVetoInTheFigureStage:

    def test_veto_frees_the_slot_for_the_next_accepted_image(self, tmp_path, monkeypatch, offline):
        pictures = pics(3)
        d = {i: digest(pictures[f"https://x.example/c/{i}.png"]) for i in (1, 2, 3)}
        client = FakeVisionClient({d[1]: {"classify": classify("logo", 0.95)},
                                   d[2]: {"classify": classify("chart", 0.9)}})
        gen = make_generator(tmp_path, monkeypatch, pictures)
        gen.vlm_use = make_use(client)
        coll = run_images(gen, make_session(one_section(3, body=500)))   # limit 1

        assert [f.source_url for f in coll.figures] == ["https://x.example/c/2.png"]
        assert coll.figures[0].vlm == {"class": "chart", "confidence": 0.9}
        # the vetoed image was asked about once; the third never reached the model
        assert [c[1] for c in client.calls] == [d[1], d[2]]
        rec = record_of(gen)
        (veto,) = [r for r in rec["rejected"] if r["reason"] == wi.REASON_VLM_CLASS]
        assert veto["url"] == "https://x.example/c/1.png" and veto["section"] == "1"
        assert veto["vlm"]["class"] == "logo" and veto["vlm"]["confidence"] == 0.95
        assert "_veto" not in veto["vlm"]
        (acc,) = rec["accepted"]
        assert acc["vlm"] == {"class": "chart", "confidence": 0.9, "seconds": 0.5, "read": False}
        assert [r["reason"] for r in rec["rejected"] if r["url"].endswith("3.png")] == [
            wi.REASON_SECTION_FULL]
        top = rec["vlm"]
        assert {"model", "grade", "checked", "vetoed", "read", "errors", "skipped_cap",
                "skipped_time"} <= set(top)
        assert (top["checked"], top["vetoed"], top["read"]) == (2, 1, 0)

    def test_the_model_never_rescues_a_rejected_image(self, tmp_path, monkeypatch, offline):
        # a picture the rules reject after download (too small), and a second
        # copy of an accepted picture: neither is sent, although the model
        # would call everything a chart
        small_src = "https://x.example/c/9.png"
        extra = ('<figure><img src="/c/9.png"><figcaption>図9 セグメント別売上高の構成</figcaption>'
                 '</figure><figure><img src="/d/1.png"><figcaption>セグメント別売上高の比較</figcaption>'
                 '</figure>')
        pictures = pics(2)
        pictures[small_src] = tiny_png(5)
        pictures["https://x.example/d/1.png"] = pictures["https://x.example/c/1.png"]
        client = FakeVisionClient(default_classify=classify("chart", 0.99))
        gen = make_generator(tmp_path, monkeypatch, pictures)
        gen.vlm_use = make_use(client)
        coll = run_images(gen, make_session(one_section(2, body=9000, extra=extra)))

        sent = [c[1] for c in client.calls]
        assert digest(tiny_png(5)) not in sent
        # the two accepted, registered pictures, once each
        assert sorted(sent) == sorted(digest(pictures[f"https://x.example/c/{i}.png"]) for i in (1, 2))
        reasons = {r["url"]: r["reason"] for r in gen.web_image_record["rejected"]}
        assert reasons[small_src] == wi.REASON_TOO_SMALL
        assert reasons["https://x.example/d/1.png"] == wi.REASON_DUPLICATE
        assert small_src not in {f.source_url for f in coll.figures}
        assert all("vlm" not in r for r in gen.web_image_record["rejected"])

    def test_cap_across_parallel_sections(self, tmp_path, monkeypatch, offline):
        sections = {
            "1": {"title": "セグメント別売上高の動向", "content": "あ" * 9000,
                  "images": stored(figure_page(3), PAGE)},
            "2": {"title": "全固体電池の製造工程", "content": "あ" * 9000,
                  "images": stored("<main>" + "".join(
                      f'<figure><img src="/e/{i}.png"><figcaption>全固体電池の製造工程{i}</figcaption></figure>'
                      for i in range(1, 4)) + "</main>", "https://y.example/q")}}
        pictures = pics(3)
        pictures.update({f"https://y.example/e/{i}.png": chart_png(50 + i) for i in range(1, 4)})
        client = FakeVisionClient(default_classify=classify("logo", 0.99), delay=0.01)
        gen = make_generator(tmp_path, monkeypatch, pictures, max_workers=4)
        gen.vlm_use = make_use(client, max_images=2)
        coll = run_images(gen, make_session(sections))
        assert len(client.calls) == 2
        s = gen.vlm_use.summary()
        assert s["vetoed"] == 2 and s["skipped_cap"] == 4
        # past the cap the rules decide alone
        assert len(coll.figures) == 4
        assert all(f.vlm is None for f in coll.figures)

    def test_a_failing_use_keeps_the_rule_decision(self, tmp_path, monkeypatch, offline):
        class Broken:
            image_check_on = True
            chart_read_mode = "values"

            def check_image(self, *a):
                raise RuntimeError("model crashed")

            def read_chart(self, *a):
                raise ValueError("bad reply")

            def summary(self):
                return {"model": "m"}

        base = make_generator(tmp_path / "a", monkeypatch, pics(2))
        ref = run_images(base, make_session(one_section(2, body=9000)))
        gen = make_generator(tmp_path / "b", monkeypatch, pics(2))
        gen.vlm_use = Broken()
        coll = run_images(gen, make_session(one_section(2, body=9000)))
        assert [f.source_url for f in coll.figures] == [f.source_url for f in ref.figures]
        assert all(f.vlm is None and f.vlm_estimate is None for f in coll.figures)
        assert all(a["vlm"] == {"read": False} for a in record_of(gen)["accepted"])

    def test_off_changes_nothing(self, tmp_path, monkeypatch, offline):
        # make_vision_use is None for the default config: the stage is the old one
        cfg = SimpleNamespace(api=SimpleNamespace(vlm_model="qwen2.5vl:7b"),
                              report=SimpleNamespace(vlm_image_check="off", vlm_chart_read="off",
                                                     vlm_max_images=12))
        monkeypatch.setattr(vuse, "_make_client", lambda c: pytest.fail("client built"))
        assert make_vision_use(cfg) is None
        assert FigureTableGenerator.vlm_use is None
        gen = make_generator(tmp_path, monkeypatch, pics(2))
        coll = run_images(gen, make_session(one_section(2, body=9000)))
        rec = record_of(gen)
        assert set(rec) == {"min_score", "chars_per_image", "accepted", "rejected"}
        assert all("vlm" not in a for a in rec["accepted"] + rec["rejected"])
        assert set(coll.figures[0].to_dict()) == {
            "figure_id", "figure_type", "title", "caption", "source_url", "source_title",
            "section_id", "image_path", "alt_text", "width", "height", "chart_data"}
        assert not (gen.output_dir / vuse.CACHE_NAME).exists()
        assert warnings_of() == []


# ---------------------------------------------------------------------------
# use 2: chart reading
# ---------------------------------------------------------------------------

class TestValidation:

    def parsed(self, **kw):
        from deep_research_tool.vision.prompts import parse_read_chart
        return parse_read_chart(reading(**kw))

    def test_good_reading(self):
        est = validate_estimate(self.parsed())
        assert est["chart_type"] == "bar" and est["unit"] == "億円" and est["trend"] == "up"
        assert est["max_label"] == "2022" and est["min_label"] == "2020"
        assert [p["value"] for p in est["series"][0]["points"]] == [12.0, 15.0, 19.0]

    @pytest.mark.parametrize("kw", [
        dict(values=(12, None, 19)),                                   # unreadable value
        dict(labels=("2020",), values=(12,)),                          # one label
        dict(labels=tuple(str(2000 + i) for i in range(21)), values=tuple(range(21))),
        dict(unit="十億円（名目、2020年基準の推計値）"),                   # unit over 10 chars
        dict(labels=("2020", "2020", "2021"), values=(1, 2, 3)),        # repeated label
        dict(is_chart=False),
        dict(series=[{"name": "a", "points": [{"label": "x", "value": 1}, {"label": "y", "value": 2}]},
                     {"name": "b", "points": [{"label": "x", "value": 1}]}]),   # counts differ
        dict(series=[{"name": "a", "points": [{"label": "x", "value": 1}, {"label": "y", "value": 2}]},
                     {"name": "b", "points": [{"label": "x", "value": 1}, {"label": "z", "value": 2}]}]),
        dict(series=[]),
    ])
    def test_rejected(self, kw):
        assert validate_estimate(self.parsed(**kw)) is None

    def test_inconsistent_features_are_dropped(self):
        est = validate_estimate(self.parsed(max_label="2030", trend="sideways", ctype="radar"))
        assert est["max_label"] is None and est["trend"] is None and est["chart_type"] == "other"
        assert validate_estimate(None) is None
        assert validate_estimate({"is_chart": "yes"}) is None
        nan = self.parsed()
        nan["series"][0]["points"][0]["value"] = float("nan")
        assert validate_estimate(nan) is None


class TestChartReading:

    def test_values_only_at_grade_a(self):
        img = chart_png(1)
        client = FakeVisionClient({digest(img): {"read": reading()}})
        use_a = make_use(client, image_check_on=False, chart_read_mode="values",
                         profile={"grade": {"chart_read": "A", "image_check": "ok"}})
        est = use_a.read_chart(None, img)
        assert est["values_shown"] is True and est["grade"] == "A"
        assert est["series"][0]["points"][2] == {"label": "2022", "value": 19.0}
        assert est["model"] == "qwen2.5vl:7b" and est["description"]
        use_b = make_use(FakeVisionClient({digest(img): {"read": reading()}}), image_check_on=False,
                         chart_read_mode="features", profile={"grade": {"chart_read": "B"}})
        est = use_b.read_chart(None, img)
        # no value read from an image is kept where it is not printed
        assert est["values_shown"] is False and est["series"] == [] and est["description"] == ""
        assert (est["max_label"], est["trend"], est["chart_type"]) == ("2022", "up", "bar")

    def test_invalid_or_failed_readings_give_nothing(self):
        a, b, c = chart_png(1), chart_png(2), chart_png(3)
        client = FakeVisionClient({digest(a): {"read": reading(values=(1, None, 3))},
                                   digest(b): {"read": "not json"},
                                   digest(c): {"read": VisionReply("", 2.0, error="HTTP 500")}})
        use = make_use(client, image_check_on=False, chart_read_mode="values")
        assert [use.read_chart(None, x) for x in (a, b, c)] == [None, None, None]
        assert use.summary()["read"] == 0 and use.summary()["errors"] == 1
        assert make_use(client, chart_read_mode="off").read_chart(None, a) is None

    def test_cache_avoids_repeat_calls(self, tmp_path):
        img, other = chart_png(1), chart_png(2)
        client = FakeVisionClient(default_classify=classify("chart"), default_read=reading())
        use = make_use(client, chart_read_mode="values", cache_dir=tmp_path)
        first = (use.check_image(None, img, {}), use.read_chart(None, img))
        assert len(client.calls) == 2 and (tmp_path / "vlm_cache.json").is_file()
        # a resumed run: a new use on the same folder asks nothing again
        client2 = FakeVisionClient()
        again = make_use(client2, chart_read_mode="values", cache_dir=tmp_path, max_images=1)
        v = again.check_image(None, img, {})
        est = again.read_chart(None, img)
        assert client2.calls == []
        assert (v.cls, v.confidence) == (first[0].cls, first[0].confidence)
        assert est["series"] == first[1]["series"]
        assert again.summary()["cached"] == 2 and again.summary()["used"] == 0
        # another picture, or another model, is asked
        again.read_chart(None, other)
        assert len(client2.calls) == 1
        client3 = FakeVisionClient(default_read=reading(), model="llava:13b")
        make_use(client3, chart_read_mode="values", cache_dir=tmp_path).read_chart(None, img)
        assert len(client3.calls) == 1
        # a cached invalid reading is not asked for again either
        bad = chart_png(5)
        c4 = FakeVisionClient(default_read="garbage")
        assert make_use(c4, chart_read_mode="values", cache_dir=tmp_path).read_chart(None, bad) is None
        c5 = FakeVisionClient(default_read=reading())
        assert make_use(c5, chart_read_mode="values", cache_dir=tmp_path).read_chart(None, bad) is None
        assert c5.calls == []

    def test_corrupt_cache_is_ignored(self, tmp_path):
        (tmp_path / "vlm_cache.json").write_text("{not json", encoding="utf-8")
        client = FakeVisionClient(default_read=reading())
        use = make_use(client, image_check_on=False, chart_read_mode="values", cache_dir=tmp_path)
        assert use.read_chart(None, chart_png(1))["values_shown"] is True
        data = json.loads((tmp_path / "vlm_cache.json").read_text(encoding="utf-8"))
        assert data["version"] == 1 and len(data["entries"]) == 1

    def test_reading_in_the_figure_stage(self, tmp_path, monkeypatch, offline):
        pictures = pics(2)
        d1 = digest(pictures["https://x.example/c/1.png"])
        d2 = digest(pictures["https://x.example/c/2.png"])
        client = FakeVisionClient({d1: {"classify": classify("chart", 0.9), "read": reading()},
                                   d2: {"classify": classify("photo_other", 0.9), "read": reading()}})
        base = make_generator(tmp_path / "a", monkeypatch, pictures)
        ref = run_images(base, make_session(one_section(2, body=9000)))
        gen = make_generator(tmp_path / "b", monkeypatch, pictures)
        gen.vlm_use = make_use(client, chart_read_mode="values",
                               profile={"grade": {"chart_read": "A", "image_check": "ok"}})
        coll = run_images(gen, make_session(one_section(2, body=9000)))

        f1, f2 = coll.figures
        assert f1.vlm_estimate["values_shown"] is True and f1.vlm_estimate["page_host"] == "x.example"
        assert f2.vlm == {"class": "photo_other", "confidence": 0.9} and f2.vlm_estimate is None
        # only the chart was read (a photo is not)
        assert [(k, h) for k, h, *_ in client.calls if k == "read"] == [("read", d1)]
        # the reading never touches caption, alt text, chart data or the manifest
        for new, old in zip(coll.figures, ref.figures):
            assert (new.caption, new.alt_text, new.chart_data, new.title) == (
                old.caption, old.alt_text, old.chart_data, old.title)
        assert figure_semantics(coll) == figure_semantics(ref)
        assert "19" not in f1.caption + f1.alt_text
        rec = record_of(gen)
        assert [a["vlm"]["read"] for a in rec["accepted"]] == [True, False]
        assert rec["vlm"]["read"] == 1 and rec["vlm"]["chart_read"] == "values"
        # figures_tables.json carries the keys, and reads them back
        data = coll.to_dict()["figures"][0]
        assert data["vlm"] == {"class": "chart", "confidence": 0.9}
        assert data["vlm_estimate"]["series"][0]["points"][0]["value"] == 12.0
        back = FigureTableCollection.from_dict(json.loads(json.dumps(coll.to_dict())))
        assert back.figures[0].vlm_estimate == f1.vlm_estimate and back.figures[1].vlm_estimate is None
        assert (gen.output_dir / "vlm_cache.json").is_file()

    def test_unknown_class_is_read_and_own_charts_never(self, tmp_path, monkeypatch, offline):
        pictures = pics(1)
        client = FakeVisionClient(default_read=reading())
        gen = make_generator(tmp_path, monkeypatch, pictures)
        gen.vlm_use = make_use(client, image_check_on=False, chart_read_mode="features")
        chart = Figure(figure_id="chart_x", figure_type=FigureType.CHART, title="自作のグラフ",
                       caption="c", section_id="1", image_path=None,
                       image_data=chart_png(77), chart_data={"labels": ["a"], "values": ["1"]})
        monkeypatch.setattr(gen, "_generate_chart_from_recommendation", lambda rec: chart)
        coll = gen.generate_from_recommendations(
            make_session(one_section(1, body=9000)), EvidenceLocker(output_dir=tmp_path),
            recommendations=[object()], include_images=True, include_tables=False)
        assert [c[1] for c in client.calls] == [digest(pictures["https://x.example/c/1.png"])]
        assert coll.charts[0].vlm_estimate is None and coll.charts[0].vlm is None
        assert coll.figures[0].vlm_estimate["values_shown"] is False
        assert record_of(gen)["accepted"][0]["vlm"] == {"read": True}

    def test_figure_first_selection_from_a_plan_file(self, tmp_path):
        # figure-first rebuilds the figure from its plan: the image on disk
        # and the saved props (with the model's class)
        img = tmp_path / "img_abc.png"
        img.write_bytes(chart_png(3))
        client = FakeVisionClient(default_read=reading())
        gen = FigureTableGenerator(output_dir=tmp_path / "figures", max_workers=1)
        gen.vlm_use = make_use(client, image_check_on=False, chart_read_mode="values",
                               profile={"grade": {"chart_read": "A"}})
        sel = {"cand": {"src": "https://cdn.example/a.png", "page_url": "https://ir.example.jp/x",
                        "figcaption": "セグメント別売上高", "page_title": "IR"},
               "detail": {"score": 0.5, "used": {}, "strong": [], "matched": []},
               "image_path": img, "image_data": None,
               "props": {"width": 640, "height": 400,
                         "vlm": {"class": "table", "confidence": 0.8, "seconds": 1.0}}}
        fig, entry = gen.web_image_figure("2", 1, sel)
        assert fig.vlm == {"class": "table", "confidence": 0.8}
        assert fig.vlm_estimate["page_host"] == "ir.example.jp"
        assert entry["vlm"] == {"class": "table", "confidence": 0.8, "seconds": 1.0, "read": True}
        # the reply cache went to the generator's figures folder
        assert (tmp_path / "figures" / "vlm_cache.json").is_file()


# ---------------------------------------------------------------------------
# make_vision_use: which uses a run gets
# ---------------------------------------------------------------------------

MODEL = "qwen2.5vl:7b"
URL = "http://vlm.test:11434"


def config(ic="auto", cr="off", model=MODEL, max_images=12):
    return SimpleNamespace(api=SimpleNamespace(vlm_model=model, vlm_base_url=URL),
                           report=SimpleNamespace(vlm_image_check=ic, vlm_chart_read=cr,
                                                  vlm_max_images=max_images),
                           proxy=None)


@pytest.fixture
def profiles(tmp_path, monkeypatch):
    monkeypatch.setenv("DRT_VLM_PROFILE_DIR", str(tmp_path / "profiles"))
    built = []

    def factory(cfg):
        c = FakeVisionClient(default_classify=classify("logo"), default_read=reading())
        built.append(c)
        return c

    monkeypatch.setattr(vuse, "_make_client", factory)

    def save(image_check="ok", chart_read="B", veto=("logo", "banner"), prompt_version=PROMPT_VERSION,
             created=None):
        from deep_research_tool.vision.profile import base_url_hash, profile_slug, profiles_dir
        folder = profiles_dir()
        folder.mkdir(parents=True, exist_ok=True)
        data = {"version": 1, "prompt_version": prompt_version, "model": MODEL,
                "base_url_hash": base_url_hash(URL), "backend": "ollama",
                "created": created or datetime.now().isoformat(timespec="seconds"),
                "set": "full", "n_images": 25, "metrics": {},
                "grade": {"image_check": image_check, "chart_read": chart_read,
                          "veto_classes": list(veto)}}
        (folder / f"vlm_profile_{profile_slug(MODEL, URL)}.json").write_text(
            json.dumps(data), encoding="utf-8")
        return data

    return SimpleNamespace(save=save, built=built)


class TestMakeVisionUse:

    def test_off_or_no_model(self, profiles):
        assert make_vision_use(config("off", "off")) is None
        assert profiles.built == [] and warnings_of() == []
        assert make_vision_use(config("on", "on", model="")) is None
        assert profiles.built == []
        (w,) = warnings_of()
        assert w["severity"] == "LOW" and "vlm_model" in w["message"]

    def test_auto_without_a_profile_uses_nothing(self, profiles):
        assert make_vision_use(config("auto", "auto")) is None
        msgs = [w["message"] for w in warnings_of()]
        assert len(msgs) == 2 and all("まだ測っていません" in m for m in msgs)
        # a second call in the same run adds no duplicate warning
        make_vision_use(config("auto", "auto"))
        assert len(warnings_of()) == 2

    def test_on_without_a_profile(self, profiles):
        from deep_research_tool.vision.profile import WARN_CHART_FEATURES_ON, WARN_IMAGE_CHECK_ON
        use = make_vision_use(config("on", "on"))
        assert use.image_check_on is True and use.chart_read_mode == "features"
        assert use.veto_classes == ("logo", "banner") and use.grade is None
        assert use.llm is profiles.built[0].llm
        # the LOW warnings come with the first use, not before
        assert warnings_of() == []
        assert use.check_image(None, chart_png(1), {}).veto is True
        est = use.read_chart(None, chart_png(1))
        assert est["values_shown"] is False and est["series"] == []
        assert [w["message"] for w in warnings_of()] == [WARN_IMAGE_CHECK_ON, WARN_CHART_FEATURES_ON]
        use.check_image(None, chart_png(2), {})
        assert len(warnings_of()) == 2

    def test_auto_with_a_passing_profile(self, profiles):
        profiles.save(image_check="ok", chart_read="B", veto=("logo", "banner", "photo_person"))
        use = make_vision_use(config("auto", "auto", max_images=7), should_stop=lambda: False)
        assert use.image_check_on and use.chart_read_mode == "features"
        assert use.veto_classes == ("logo", "banner", "photo_person")
        assert use.max_images == 7 and use.grade == "B"
        use.check_image(None, chart_png(1), {})
        use.read_chart(None, chart_png(1))
        assert warnings_of() == []
        s = use.summary()
        assert s["image_check_grade"] == "ok" and s["profile_created"]

    def test_values_need_grade_a_even_when_on(self, profiles):
        profiles.save(image_check="ng", chart_read="A")
        use = make_vision_use(config("auto", "on"))
        assert use.image_check_on is False and use.chart_read_mode == "values"
        assert any("Web 画像の選別" in w["message"] for w in warnings_of())
        profiles.save(image_check="ok", chart_read="B")
        assert make_vision_use(config("off", "on")).chart_read_mode == "features"
        profiles.save(image_check="ok", chart_read="C")
        assert make_vision_use(config("off", "auto")) is None

    def test_stale_profiles_do_not_count(self, profiles):
        profiles.save(chart_read="A", prompt_version=PROMPT_VERSION + 1)
        assert make_vision_use(config("auto", "auto")) is None
        profiles.save(chart_read="A", created="2020-01-01T00:00:00")
        assert make_vision_use(config("auto", "auto")) is None
        # "on": the stale profile is ignored (no values, default veto classes)
        use = make_vision_use(config("on", "on"))
        assert use.chart_read_mode == "features" and use.grade is None
        assert use.veto_classes == ("logo", "banner")

    def test_client_failure(self, profiles, monkeypatch):
        monkeypatch.setattr(vuse, "_make_client", lambda cfg: None)
        assert make_vision_use(config("on", "on")) is None
        assert "準備ができなかった" in warnings_of()[0]["message"]


# ---------------------------------------------------------------------------
# 付録E
# ---------------------------------------------------------------------------

def web_figure(title="図3 セグメント別売上高の推移", page="サンプル工業 IR資料", est=None, number=None):
    return Figure(figure_id="fig_1_1", figure_type=FigureType.IMAGE, title=title,
                  caption="c", source_url="https://cdn.example/a.png", source_title=page,
                  section_id="1", vlm_estimate=est, number=number)


def estimate(grade="A", values=True, **kw):
    est = {"model": MODEL, "grade": grade, "chart_type": "bar", "unit": "億円",
           "series": [{"name": "売上高", "points": [{"label": "2020年", "value": 12.0},
                                                  {"label": "2021年", "value": 15.25},
                                                  {"label": "2022年", "value": 1234.0}]}],
           "max_label": "2022年", "min_label": "2020年", "trend": "up",
           "description": "x", "values_shown": values, "seconds": 3.0,
           "page_host": "ir.example.co.jp"}
    est.update(kw)
    return est


class TestEstimateAppendix:

    def test_grade_a_values_and_features(self):
        md = build_estimate_appendix([web_figure(est=estimate())], "ja",
                                     {"model": MODEL, "grade": "A", "chart_read": "values"})
        assert md.startswith("## 付録E. 画像から読み取った推定値（事実として扱わない）\n\n")
        assert f"画像認識モデル（{MODEL}、性能の評価: A）" in md
        assert "### 「セグメント別売上高の推移」（サンプル工業 IR資料）" in md
        assert "- 【画像からの推定】種類: 棒グラフ。最大の項目: 2022年。傾向: 増加。" in md
        assert ("- 【画像からの推定】2020年 約12／2021年 約15.25／2022年 約1,234"
                "（単位: 億円、画像の表記による）") in md
        assert "- 画像の出典: ir.example.co.jp" in md
        assert "図3" not in md and "[SOURCE" not in md

    def test_grade_b_features_only(self):
        md = build_estimate_appendix([web_figure(est=estimate("B", values=False, series=[]))], "ja",
                                     {"model": MODEL, "grade": "B", "chart_read": "features"})
        assert "最大の項目: 2022年" in md and "約" not in md
        assert "値は載せず" in md and "性能の評価: B" in md

    def test_values_need_grade_a_in_the_estimate_and_the_run(self):
        # an estimate that says values_shown but is not graded A, or a run
        # that now reads features only: no values
        for est, summary in ((estimate("C"), {}), (estimate(None), {}),
                             (estimate("A"), {"chart_read": "features", "grade": "B"})):
            md = build_estimate_appendix([web_figure(est=est)], "ja", summary)
            assert "約" not in md and "傾向: 増加" in md

    def test_on_without_a_profile(self):
        md = build_estimate_appendix([web_figure(est=estimate(None, values=False, series=[]))], "ja",
                                     {"model": MODEL, "grade": None, "chart_read": "features"})
        assert "性能の評価: 未測定" in md and "約" not in md

    def test_nothing_to_print(self):
        assert build_estimate_appendix([], "ja", {}) is None
        assert build_estimate_appendix([web_figure(est=None)], "ja", {}) is None
        empty = estimate("B", values=False, series=[], chart_type=None, max_label=None, trend=None)
        assert build_estimate_appendix([web_figure(est=empty)], "ja", {}) is None
        # the tool's own charts never appear, even with an estimate
        chart = web_figure(est=estimate())
        chart.figure_type = FigureType.CHART
        assert build_estimate_appendix([chart], "ja", {}) is None

    def test_never_a_figure_number_and_no_markup(self):
        est = estimate(series=[{"name": "", "points": [
            {"label": "<b>A社</b>", "value": 1.0}, {"label": "[SOURCE 3] B社", "value": 2.0},
            {"label": "図2 C社", "value": 3.0}]}], max_label="*C社*")
        figs = [web_figure(title="Figure 4: 図5のとおり | 市場", page="第2図 資料 [1]", est=est,
                           number=7)]
        md = build_estimate_appendix(figs, "ja", {"model": MODEL, "grade": "A"})
        import re
        assert not re.search(r"図\s*[0-9０-９]", md) and not re.search(r"Figure\s*\d", md)
        for ch in "<>[]|*":
            assert ch not in md.replace("##", "")
        assert "A社 約1／B社 約2" in md

    def test_english(self):
        md = build_estimate_appendix([web_figure(title="Figure 2. Sales by segment", page="IR",
                                                 est=estimate())], "en",
                                     {"model": MODEL, "grade": "A", "chart_read": "values"})
        assert md.startswith("## Appendix E. Values estimated from images (not facts)")
        assert "(qwen2.5vl:7b, benchmark grade: A)" in md
        assert "### \u201cSales by segment\u201d (IR)" in md
        assert "- 【Image estimate】 Type: bar chart. Largest item: 2022年. Trend: increasing." in md
        assert "2020年: about 12 / 2021年: about 15.25" in md and "(unit: 億円, as written" in md
        assert "- Image source: ir.example.co.jp" in md

    def test_accepts_a_collection_and_dicts(self):
        coll = FigureTableCollection(figures=[web_figure(est=estimate())])
        a = build_estimate_appendix(coll, "ja", {})
        b = build_estimate_appendix([f.to_dict() for f in coll.figures], "ja", {})
        assert a == b and "性能の評価: A" in a and "約12" in a

    def test_from_a_real_use(self):
        img = chart_png(1)
        use = make_use(FakeVisionClient({digest(img): {"read": reading()}}), image_check_on=False,
                       chart_read_mode="values", profile={"grade": {"chart_read": "A"}})
        fig = web_figure(est=use.read_chart(None, img))
        md = build_estimate_appendix([fig], "ja", use.summary())
        assert "2020 約12／2021 約15／2022 約19（単位: 億円" in md
        # the free-text description is never printed
        assert "最大の19億円" not in md


# ---------------------------------------------------------------------------
# layer chapters are never image sources
# ---------------------------------------------------------------------------

class TestLayerChapters:

    def test_marker_matches_the_insight_package(self):
        from deep_research_tool.insight.models import LAYER_MARKER
        assert ftg._LAYER_MARKER == LAYER_MARKER

    def test_marked_entries_are_skipped(self, tmp_path, monkeypatch, offline):
        sections = one_section(1, body=9000)
        sections["7"] = {"title": "考察 セグメント別売上高", "content": "【計算】セグメント別売上高",
                         "images": stored(figure_page(2), "https://z.example/r"),
                         "extra": {ftg._LAYER_MARKER: "insight", "sources": []}}
        pictures = pics(1)
        pictures.update({f"https://z.example/c/{i}.png": chart_png(90 + i) for i in (1, 2)})
        gen = make_generator(tmp_path, monkeypatch, pictures)
        session = make_session(sections)
        profiles = gen._section_profile_texts(session, EvidenceLocker(output_dir=tmp_path),
                                              session.section_contents)
        assert set(profiles) == {"1"}
        pool = gen._gather_image_candidates(EvidenceLocker(output_dir=tmp_path),
                                            session.section_contents)
        assert {c["_origin"] for c in pool} == {"1"}
        seen = []
        gen._process_sections_parallel(session.section_contents, lambda s, d: seen.append(s))
        assert seen == ["1"]
        coll = run_images(gen, session)
        assert {f.section_id for f in coll.figures} == {"1"}
        assert all("z.example" not in d for d in gen.downloads)
