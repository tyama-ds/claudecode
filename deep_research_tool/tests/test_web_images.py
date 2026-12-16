"""
Tests for the selection of web images in reports (report/web_images.py and
the pooled image stage of FigureTableGenerator).

Nothing here touches the Web or an LLM: pages are HTML strings, pictures
are generated with PIL, and the downloader / page fetcher are replaced.
"""

import io
import json
import random
import sys

import pytest
from PIL import Image, ImageDraw

from deep_research_tool.report import web_images as wi
from deep_research_tool.report import figure_table_generator as ftg
from deep_research_tool.report.figure_table_generator import (
    FigureTableGenerator,
    FigureTableCollection,
    Figure,
    FigureType,
)
from deep_research_tool.report.generator import ReportGenerator, ReportFormat
from deep_research_tool.research.researcher import ResearchSession
from deep_research_tool.research.query_generator import (
    ResearchPlan,
    TableOfContents,
    TableOfContentsItem,
)
from deep_research_tool.evidence.locker import EvidenceLocker


# ---------------------------------------------------------------------------
# Locally generated pictures
# ---------------------------------------------------------------------------

def _noise(w, h, seed):
    rnd = random.Random(seed)
    im = Image.new("RGB", (w, h))
    im.putdata([(rnd.randrange(256), rnd.randrange(256), rnd.randrange(256))
                for _ in range(w * h)])
    return im


def chart_png(seed=1, w=640, h=400) -> bytes:
    """A chart-like picture: white ground, coloured bars, textured."""
    im = _noise(w, h, seed).point(lambda v: 225 + v // 9)
    d = ImageDraw.Draw(im)
    rnd = random.Random(seed)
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
    """A logo: two flat colours on a transparent ground (stored without
    compression so that the file-size rule is not what rejects it)."""
    im = Image.new("RGBA", (420, 240), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse([40, 60, 160, 180], fill=(200, 0, 0, 255))
    d.rectangle([190, 100, 380, 140], fill=(20, 20, 20, 255))
    buf = io.BytesIO()
    im.save(buf, format="PNG", compress_level=0)
    return buf.getvalue()


def flat_logo_png() -> bytes:
    """A logo on an opaque white ground: very few colours."""
    im = Image.new("RGB", (400, 240), (255, 255, 255))
    ImageDraw.Draw(im).rectangle([100, 80, 300, 160], fill=(0, 60, 160))
    buf = io.BytesIO()
    im.save(buf, format="PNG", compress_level=0)
    return buf.getvalue()


def portrait_jpeg() -> bytes:
    buf = io.BytesIO()
    _noise(400, 700, 7).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def banner_png() -> bytes:
    buf = io.BytesIO()
    _noise(1200, 300, 9).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# HTML fixtures
# ---------------------------------------------------------------------------

IR_URL = "https://ir.example.co.jp/ir/"
IR_PAGE = """
<html><head><title>IR情報 | サンプル工業</title>
<meta property="og:site_name" content="サンプル工業"></head>
<body>
<header><a href="/"><img src="/assets/img/corporate.png" alt="サンプル工業" width="180" height="40"></a></header>
<div class="top-slider swiper">
  <img src="/ir/img/visual_2024.jpg" alt="持続的な成長に向けて" width="1600" height="500">
</div>
<main>
  <section>
    <h2>トップメッセージ</h2>
    <p>株主・投資家の皆様には平素より格別のご高配を賜り厚く御礼申し上げます。</p>
    <img src="/ir/img/yamada.jpg" alt="山田 太郎" width="300" height="400">
  </section>
  <section>
    <h2>業績ハイライト</h2>
    <p>当期のセグメント別売上高は、産業機械事業が全体を牽引しました。</p>
    <figure>
      <img src="/ir/img/segment_sales.png" alt="セグメント別売上高" width="640" height="400">
      <figcaption>図1 セグメント別売上高の推移</figcaption>
    </figure>
    <p>図1のとおり、産業機械事業の売上高が伸びています。</p>
  </section>
</main>
<footer><img src="/assets/img/isms.png" alt="認証マーク"></footer>
</body></html>
"""

NEWS_URL = "https://news.example.com/articles/ev-battery"
NEWS_PAGE = """
<html><head><title>全固体電池の量産技術に進展 | サンプル新聞</title></head>
<body>
<nav><img src="/static/brand.png" alt="サンプル新聞"></nav>
<article>
  <h1>全固体電池の量産技術に進展</h1>
  <div class="author-box"><img src="/static/writers/0231.jpg" alt="経済部 佐藤 花子" width="120" height="120"></div>
  <p>全固体電池の製造工程では、固体電解質の成膜と積層が課題とされてきた。</p>
  <figure>
    <img data-src="/media/2024/process.png" src="data:image/gif;base64,R0lGODlhAQABAAAAACw=" alt="製造工程の図">
    <figcaption>全固体電池の製造工程と固体電解質の積層プロセス</figcaption>
  </figure>
  <p>各社は量産に向けた設備投資を進めている。</p>
  <img src="/media/2024/0412_a.jpg">
  <img src="/media/2024/0412_b.jpg" alt="IMG_0412.jpg">
</article>
<aside class="related"><img src="/media/2024/other.jpg" alt="関連記事: 半導体の製造工程"></aside>
</body></html>
"""


def by_src(images):
    return {img["src"].rsplit("/", 1)[-1]: img for img in images}


# ---------------------------------------------------------------------------
# Extraction and markup-level reject rules
# ---------------------------------------------------------------------------

class TestExtraction:

    def test_ir_top_page(self):
        imgs = by_src(wi.extract_page_images(IR_PAGE, IR_URL))
        assert imgs["corporate.png"]["reject_reason"] == wi.REASON_LAYOUT
        assert imgs["corporate.png"]["reject_detail"] == "header"
        assert imgs["visual_2024.jpg"]["reject_reason"] == wi.REASON_LAYOUT
        assert imgs["isms.png"]["reject_reason"] == wi.REASON_LAYOUT
        # the president under 「トップメッセージ」
        assert imgs["yamada.jpg"]["reject_reason"] == wi.REASON_PERSON
        chart = imgs["segment_sales.png"]
        assert "reject_reason" not in chart
        assert chart["src"] == "https://ir.example.co.jp/ir/img/segment_sales.png"
        assert chart["figcaption"] == "図1 セグメント別売上高の推移"
        assert chart["in_figure"] is True
        assert chart["heading"] == "業績ハイライト"
        assert chart["referred"] is True and "図1" in chart["reference"]
        assert chart["width"] == 640 and chart["height"] == 400
        assert chart["page_url"] == IR_URL
        assert chart["page_title"].startswith("IR情報")

    def test_news_article(self):
        imgs = by_src(wi.extract_page_images(NEWS_PAGE, NEWS_URL))
        assert imgs["brand.png"]["reject_reason"] == wi.REASON_LAYOUT
        assert imgs["0231.jpg"]["reject_reason"] == wi.REASON_LAYOUT   # author box
        assert imgs["other.jpg"]["reject_reason"] == wi.REASON_LAYOUT  # aside / related
        diagram = imgs["process.png"]                                  # lazy-loaded src
        assert "reject_reason" not in diagram
        assert diagram["figcaption"].startswith("全固体電池の製造工程")
        # no alt / a file name as alt: nothing says what the picture shows
        assert imgs["0412_a.jpg"]["reject_reason"] == wi.REASON_NO_CONTEXT
        assert imgs["0412_b.jpg"]["reject_reason"] == wi.REASON_NO_CONTEXT

    def test_outside_main_and_formats(self):
        html = """<body><div><img src="/a/outside.png" alt="市場規模の内訳を示す円グラフ"></div>
        <main><img src="/a/vector.svg" alt="市場規模の内訳を示す円グラフ">
        <img src="/a/anim.gif" alt="市場規模の内訳を示す円グラフ">
        <img src="data:image/png;base64,AAAA" alt="市場規模の内訳を示す円グラフ">
        <img src="/a/beacon.png" width="1" height="1" alt="">
        <img src="/a/small.png" width="80" height="80" alt="市場規模の内訳を示す円グラフ">
        <img srcset="/a/s.png 400w, /a/large.png 1200w" alt="市場規模の内訳を示す円グラフ">
        </main></body>"""
        imgs = wi.extract_page_images(html, "https://example.com/p")
        reasons = {i["src"].rsplit("/", 1)[-1]: i.get("reject_reason") for i in imgs}
        assert reasons["outside.png"] == wi.REASON_OUTSIDE_MAIN
        assert reasons["vector.svg"] == wi.REASON_SVG
        assert reasons["anim.gif"] == wi.REASON_GIF
        assert reasons["beacon.png"] == wi.REASON_TRACKING
        assert reasons["small.png"] == wi.REASON_TOO_SMALL
        assert reasons["large.png"] is None
        assert wi.REASON_DATA_URI in [i.get("reject_reason") for i in imgs]

    def test_soup_is_not_modified(self):
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(IR_PAGE, "html.parser")
        before = str(soup)
        wi.extract_page_images(soup, IR_URL)
        assert str(soup) == before

    @pytest.mark.parametrize("src,alt,reason", [
        ("https://x.example/img/company_logo.png", "市場規模の推移を示すグラフ", wi.REASON_LOGO),
        ("https://x.example/img/siteLogo2.png", "市場規模の推移を示すグラフ", wi.REASON_LOGO),
        ("https://x.example/img/top_main.jpg", "市場規模の推移を示すグラフ", wi.REASON_LOGO),
        ("https://x.example/img/hero-01.jpg", "市場規模の推移を示すグラフ", wi.REASON_LOGO),
        ("https://x.example/img/a01.png", "サンプル工業 ロゴ", wi.REASON_LOGO),
        ("https://x.example/img/a01.png", "サンプル工業株式会社", wi.REASON_LOGO),
        ("https://x.example/img/a01.png", "Sample Holdings Inc.", wi.REASON_LOGO),
        ("https://x.example/img/president_01.jpg", "市場規模の推移を示すグラフ", wi.REASON_PERSON),
        ("https://x.example/img/a01.jpg", "代表取締役社長 山田太郎", wi.REASON_PERSON),
        ("https://x.example/img/a01.jpg", "山田 太郎氏", wi.REASON_PERSON),
        ("https://x.example/img/a01.jpg", "Message from the CEO", wi.REASON_PERSON),
        ("https://x.example/img/a01.jpg", "", wi.REASON_NO_CONTEXT),
        ("https://x.example/img/a01.jpg", "画像", wi.REASON_NO_CONTEXT),
    ])
    def test_cue_rejects(self, src, alt, reason):
        assert wi.pre_reject({"src": src, "alt": alt})[0] == reason

    @pytest.mark.parametrize("src,alt", [
        # normal words that merely contain a cue as a substring
        ("https://x.example/img/technology_roadmap.png", "技術ロードマップの全体像"),
        ("https://x.example/img/biotope-area.png", "ビオトープ面積の内訳"),
        ("https://x.example/img/stopwatch-test.png", "計測試験の結果を示すグラフ"),
        ("https://x.example/img/typical-case.png", "代表的な導入事例の構成図"),
        ("https://x.example/img/market-share-2024.png", "国内市場シェアの内訳"),
        ("https://x.example/img/risk-management.png", "リスク管理体制の全体像"),
        ("https://x.example/img/a01.png", "役員報酬の推移"),
        ("https://x.example/img/a01.png", "摂氏温度と出力の関係"),
    ])
    def test_cues_are_tokens_not_substrings(self, src, alt):
        assert wi.pre_reject({"src": src, "alt": alt}) == ("", "")

    def test_heading_cue_yields_to_a_figure_caption(self):
        base = {"src": "https://x.example/img/a01.png", "alt": "", "heading": "社長メッセージ"}
        assert wi.pre_reject(dict(base, alt="本社の外観写真です"))[0] == wi.REASON_PERSON
        assert wi.pre_reject(dict(base, figcaption="図2 中期経営計画の進捗")) == ("", "")

    def test_storage_order_puts_real_figures_first(self):
        stored = wi.page_images_for_storage(IR_PAGE, IR_URL, limit=2)
        assert stored[0]["src"].endswith("segment_sales.png")
        assert len(stored) == 2 and stored[1].get("reject_reason")
        assert wi.usable_image_urls(stored) == [stored[0]["src"]]


# ---------------------------------------------------------------------------
# Picture properties
# ---------------------------------------------------------------------------

class TestImageProperties:

    def test_chart_passes(self):
        assert wi.inspect_image_bytes(chart_png())[0] == ""

    def test_logo_transparent_background(self):
        reason, props = wi.inspect_image_bytes(logo_png())
        assert reason == wi.REASON_LOGO_LIKE
        assert props["transparent"] >= 0.3

    def test_logo_few_colours(self):
        reason, props = wi.inspect_image_bytes(flat_logo_png())
        assert reason == wi.REASON_LOGO_LIKE
        assert props["colours"] <= 3

    def test_tall_portrait_and_banner(self):
        assert wi.inspect_image_bytes(portrait_jpeg())[0] == wi.REASON_ASPECT
        assert wi.inspect_image_bytes(banner_png())[0] == wi.REASON_ASPECT
        # a captioned figure may be tall or wide
        assert wi.inspect_image_bytes(portrait_jpeg(), has_caption=True)[0] == ""

    def test_small_and_broken(self):
        buf = io.BytesIO()
        _noise(120, 90, 3).save(buf, format="PNG")
        assert wi.inspect_image_bytes(buf.getvalue())[0] == wi.REASON_TOO_SMALL
        assert wi.inspect_image_bytes(b"x" * 100)[0] == wi.REASON_TOO_SMALL
        assert wi.inspect_image_bytes(b"not an image" * 1000)[0] == wi.REASON_UNDECODABLE

    def test_pil_missing_rejects(self, monkeypatch):
        raw = chart_png()
        monkeypatch.setitem(sys.modules, "PIL", None)
        assert wi.inspect_image_bytes(raw)[0] == wi.REASON_PIL_MISSING


# ---------------------------------------------------------------------------
# Relevance
# ---------------------------------------------------------------------------

class TestRelevance:

    PROFILES = None

    @pytest.fixture(autouse=True)
    def _profiles(self):
        self.profiles = wi.build_section_profiles({
            "1": [("セグメント別売上高の動向", 3.0), ("事業別の売上高と利益率", 2.0)],
            "2": [("全固体電池の製造技術", 3.0), ("固体電解質と製造工程の課題", 2.0)],
        })

    def test_tokens_japanese_and_latin(self):
        toks = wi.tokens("図1 セグメント別売上高の推移（EV Battery）")
        assert {"セグメント", "別売", "売上", "上高", "ev", "battery"} <= toks
        assert "推移" not in toks          # generic chart word
        assert not any("の" in t for t in toks)

    def test_caption_decides_the_section(self):
        cand = {"src": "u", "figcaption": "図1 セグメント別売上高の推移", "in_figure": True}
        sid, detail, reason = wi.best_section(cand, self.profiles)
        assert (sid, reason) == ("1", "")
        assert detail["score"] >= 0.7 and "figcaption" in detail["used"]
        cand = {"src": "u", "figcaption": "全固体電池の製造工程と固体電解質の積層プロセス"}
        assert wi.best_section(cand, self.profiles)[0] == "2"

    def test_unrelated_caption_is_low_relevance(self):
        cand = {"src": "u", "figcaption": "新本社ビルの外観と周辺地図", "in_figure": True}
        sid, detail, reason = wi.best_section(cand, self.profiles)
        assert sid is None and reason == wi.REASON_LOW_RELEVANCE
        assert detail["score"] < wi.DEFAULT_MIN_SCORE

    def test_page_title_alone_cannot_carry_an_image(self):
        # heading and page title match the chapter, the caption does not
        cand = {"src": "u", "figcaption": "新本社ビルの外観と周辺地図",
                "heading": "セグメント別売上高の動向", "page_title": "セグメント別売上高の動向"}
        sid, _detail, reason = wi.best_section(cand, self.profiles)
        assert sid is None and reason == wi.REASON_LOW_RELEVANCE

    def test_short_alt_is_weak_context(self):
        cand = {"src": "u", "alt": "売上高", "page_title": "セグメント別売上高の動向"}
        assert wi.best_section(cand, self.profiles)[2] == wi.REASON_WEAK_CONTEXT
        cand = {"src": "u", "alt": "セグメント別売上高の構成比"}
        assert wi.best_section(cand, self.profiles)[0] == "1"

    def test_min_score_is_applied(self):
        cand = {"src": "u", "figcaption": "売上高と営業利益の推移"}
        assert wi.best_section(cand, self.profiles)[0] == "1"
        assert wi.best_section(cand, self.profiles, min_score=0.7)[2] == wi.REASON_LOW_RELEVANCE

    def test_tie_goes_to_the_section_that_found_the_page(self):
        profiles = wi.build_section_profiles({
            "1": [("蓄電池市場の規模", 3.0)], "2": [("蓄電池市場の規模", 3.0)]})
        cand = {"src": "u", "figcaption": "蓄電池市場の規模の見通し"}
        assert wi.best_section(cand, profiles, origin="2")[0] == "2"
        assert wi.best_section(cand, profiles, origin="1")[0] == "1"

    def test_caption_base_never_a_bare_name(self):
        assert wi.caption_base({"alt": "山田 太郎氏"}) == ""
        assert wi.caption_base({"alt": "山田 太郎", "heading": "トップメッセージ"}) == ""
        assert wi.caption_base({"figcaption": "市場 規模"}) == "市場 規模"
        assert wi.caption_base({"figcaption": "図1 売上高", "alt": "x"}) == "図1 売上高"
        assert wi.caption_base({"alt": "IMG_0412.jpg", "title": "製造工程の概略図"}) == "製造工程の概略図"


# ---------------------------------------------------------------------------
# Per-section upper bound
# ---------------------------------------------------------------------------

class TestImageLimit:

    def test_proportional_to_body_length(self, tmp_path):
        gen = FigureTableGenerator(output_dir=tmp_path)
        assert gen._section_image_limit({"content": "あ" * 300}) == 1
        assert gen._section_image_limit({"content": "あ" * 999}) == 1
        assert gen._section_image_limit({"content": "あ" * 9000}) == 9

    def test_default_value_from_config_is_not_a_cap(self, tmp_path):
        from deep_research_tool.config import ReportConfig
        cfg = ReportConfig()
        assert cfg.auto_figures_image_chars_per_image == 1000
        assert cfg.auto_figures_image_min_score == wi.DEFAULT_MIN_SCORE
        gen = FigureTableGenerator(
            output_dir=tmp_path, max_images_per_section=cfg.auto_figures_max_images,
            image_chars_per_image=cfg.auto_figures_image_chars_per_image)
        assert gen._section_image_limit({"content": "あ" * 9000}) == 9

    def test_explicit_max_is_respected(self, tmp_path):
        gen = FigureTableGenerator(output_dir=tmp_path, max_images_per_section=3)
        assert gen._section_image_limit({"content": "あ" * 9000}) == 3
        assert gen._section_image_limit({"content": "あ" * 300}) == 1
        gen = FigureTableGenerator(output_dir=tmp_path, max_images_per_section=0)
        assert gen._section_image_limit({"content": "あ" * 9000}) == 0

    def test_chars_per_image_setting(self, tmp_path):
        gen = FigureTableGenerator(output_dir=tmp_path, image_chars_per_image=3000)
        assert gen._section_image_limit({"content": "あ" * 9000}) == 3

    def test_unknown_body_length_falls_back_to_two(self, tmp_path):
        gen = FigureTableGenerator(output_dir=tmp_path)
        assert gen._section_image_limit({}) == 2
        assert gen._section_image_limit({"content": ""}) == 2
        gen = FigureTableGenerator(output_dir=tmp_path, max_images_per_section=1)
        assert gen._section_image_limit({}) == 1


# ---------------------------------------------------------------------------
# The pooled image stage
# ---------------------------------------------------------------------------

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
              "images": data.get("images", [])}
        for sid, data in sections.items()}
    return session


@pytest.fixture
def offline(monkeypatch):
    """No request may leave the process."""
    def _blocked(*a, **k):
        raise AssertionError("network access in a test")
    monkeypatch.setattr(ftg.requests, "get", _blocked)


def make_generator(tmp_path, monkeypatch, pictures, pages=None, **kwargs):
    gen = FigureTableGenerator(output_dir=tmp_path / "figures", max_workers=1, **kwargs)
    downloads = []

    def fake_download(url, referer=None):
        downloads.append(url)
        raw = pictures.get(url)
        return (None, raw) if raw else (None, None)

    monkeypatch.setattr(gen, "_download_image", fake_download)
    monkeypatch.setattr(gen, "_fetch_page_html", lambda url: (pages or {}).get(url))
    gen.downloads = downloads
    return gen


def stored(html, url, title=""):
    return [dict(img, page_title=title or img.get("page_title", ""), page_url=url)
            for img in wi.page_images_for_storage(html, url)]


SECTIONS = {
    "1": {"title": "セグメント別売上高の動向", "description": "事業別の売上高と利益率"},
    "2": {"title": "全固体電池の製造技術", "description": "固体電解質と製造工程の課題"},
}
CHART_URL = "https://ir.example.co.jp/ir/img/segment_sales.png"
DIAGRAM_URL = "https://news.example.com/media/2024/process.png"


class TestPooledStage:

    def _run(self, gen, session, locker=None):
        locker = locker or EvidenceLocker(output_dir=gen.output_dir)
        return gen.generate_figures_and_tables(
            session, locker, include_images=True, include_tables=False, include_charts=False)

    def test_only_relevant_figures_are_pasted(self, tmp_path, monkeypatch, offline):
        sections = {k: dict(v) for k, v in SECTIONS.items()}
        sections["1"]["images"] = stored(IR_PAGE, IR_URL)
        sections["2"]["images"] = stored(NEWS_PAGE, NEWS_URL)
        gen = make_generator(tmp_path, monkeypatch,
                             {CHART_URL: chart_png(1), DIAGRAM_URL: chart_png(2)})
        coll = self._run(gen, make_session(sections))

        assert {(f.section_id, f.source_url) for f in coll.figures} == {
            ("1", CHART_URL), ("2", DIAGRAM_URL)}
        # logos, the hero, the portrait and the author photo were never fetched
        assert sorted(gen.downloads) == sorted([CHART_URL, DIAGRAM_URL])
        fig = coll.get_figures_for_section("1")[0]
        assert fig.title == "図1 セグメント別売上高の推移"
        assert "出典" in fig.caption and "ir.example.co.jp" in fig.caption
        assert fig.figure_type == FigureType.IMAGE

        record = json.loads((tmp_path / "figures" / "web_images.json").read_text(encoding="utf-8"))
        accepted = {a["url"]: a for a in record["accepted"]}
        assert set(accepted) == {CHART_URL, DIAGRAM_URL}
        entry = accepted[CHART_URL]
        assert entry["page_url"] == IR_URL and entry["section"] == "1"
        assert entry["score"] >= record["min_score"] == wi.DEFAULT_MIN_SCORE
        assert "figcaption" in entry["context"]["sources"]
        assert entry["context"]["figcaption"] == "図1 セグメント別売上高の推移"
        rejected = {r["url"].rsplit("/", 1)[-1]: r for r in record["rejected"]}
        assert rejected["yamada.jpg"]["reason"] == wi.REASON_PERSON
        assert rejected["yamada.jpg"]["page_url"] == IR_URL
        assert rejected["visual_2024.jpg"]["reason"] == wi.REASON_LAYOUT
        assert rejected["corporate.png"]["reason"] == wi.REASON_LAYOUT
        assert rejected["0231.jpg"]["reason"] == wi.REASON_LAYOUT
        assert rejected["0412_a.jpg"]["reason"] == wi.REASON_NO_CONTEXT

    def test_cross_section_placement_once(self, tmp_path, monkeypatch, offline):
        # the IR page was found while researching section 2, and both
        # sections list it: the chart goes to section 1 only
        sections = {k: dict(v) for k, v in SECTIONS.items()}
        sections["2"]["images"] = stored(IR_PAGE, IR_URL)
        sections["1"]["images"] = []
        gen = make_generator(tmp_path, monkeypatch, {CHART_URL: chart_png(1)})
        coll = self._run(gen, make_session(sections))
        assert [(f.section_id, f.source_url) for f in coll.figures] == [("1", CHART_URL)]
        assert gen.web_image_record["accepted"][0]["found_in_section"] == "2"

        sections["1"]["images"] = stored(IR_PAGE, IR_URL)
        gen = make_generator(tmp_path, monkeypatch, {CHART_URL: chart_png(1)})
        coll = self._run(gen, make_session(sections))
        assert [(f.section_id, f.source_url) for f in coll.figures] == [("1", CHART_URL)]
        assert gen.downloads == [CHART_URL]
        dup = [r for r in gen.web_image_record["rejected"] if r["url"] == CHART_URL]
        assert [r["reason"] for r in dup] == [wi.REASON_DUPLICATE]

    def test_same_picture_under_two_addresses_appears_once(self, tmp_path, monkeypatch, offline):
        html = """<main><figure><img src="/a/one.png"><figcaption>セグメント別売上高の構成</figcaption></figure>
        <figure><img src="/b/two.png"><figcaption>セグメント別売上高と利益率</figcaption></figure></main>"""
        url = "https://x.example/p"
        sections = {k: dict(v) for k, v in SECTIONS.items()}
        sections["1"]["images"] = stored(html, url)
        sections["1"]["content"] = "あ" * 5000
        same = chart_png(5)
        gen = make_generator(tmp_path, monkeypatch, {
            "https://x.example/a/one.png": same, "https://x.example/b/two.png": same})
        coll = self._run(gen, make_session(sections))
        assert len(coll.figures) == 1
        assert [r["reason"] for r in gen.web_image_record["rejected"]] == [wi.REASON_DUPLICATE]

    def test_logo_with_neutral_name_and_company_alt(self, tmp_path, monkeypatch, offline):
        # neutral file name, alt = the company the section is about: only
        # the picture itself gives it away
        html = '<main><p>会社概要</p><img src="/img/a8f3c2.png" alt="サンプル工業 産業機械事業"></main>'
        url = "https://x.example/about"
        sections = {"1": {"title": "サンプル工業の産業機械事業", "images": stored(html, url)}}
        gen = make_generator(tmp_path, monkeypatch, {"https://x.example/img/a8f3c2.png": logo_png()})
        coll = self._run(gen, make_session(sections))
        assert coll.figures == []
        (rej,) = gen.web_image_record["rejected"]
        assert rej["reason"] == wi.REASON_LOGO_LIKE and rej["properties"]["transparent"] >= 0.3

    def test_tall_portrait_jpeg(self, tmp_path, monkeypatch, offline):
        html = '<main><img src="/img/a8f3c3.jpg" alt="サンプル工業の産業機械事業を率いる"></main>'
        url = "https://x.example/about"
        sections = {"1": {"title": "サンプル工業の産業機械事業", "images": stored(html, url)}}
        gen = make_generator(tmp_path, monkeypatch, {"https://x.example/img/a8f3c3.jpg": portrait_jpeg()})
        coll = self._run(gen, make_session(sections))
        assert coll.figures == []
        assert gen.web_image_record["rejected"][0]["reason"] == wi.REASON_ASPECT

    def test_pil_missing_rejects_everything(self, tmp_path, monkeypatch, offline):
        sections = {k: dict(v) for k, v in SECTIONS.items()}
        sections["1"]["images"] = stored(IR_PAGE, IR_URL)
        raw = chart_png(1)
        gen = make_generator(tmp_path, monkeypatch, {CHART_URL: raw})
        monkeypatch.setitem(sys.modules, "PIL", None)
        coll = self._run(gen, make_session(sections))
        assert coll.figures == []
        reasons = {r["url"]: r["reason"] for r in gen.web_image_record["rejected"]}
        assert reasons[CHART_URL] == wi.REASON_PIL_MISSING
        assert gen._validate_downloaded_image(None, raw) is False

    def test_images_without_context_from_old_sessions(self, tmp_path, monkeypatch, offline):
        # images stored by an older version: src / alt only
        sections = {"1": {"title": "セグメント別売上高の動向", "images": [
            {"src": "https://x.example/img/logo.png", "alt": "サンプル工業", "page_title": "IR"},
            {"src": "https://x.example/img/p1.jpg", "alt": "", "page_title": "IR"},
            {"src": "https://x.example/img/p2.jpg", "alt": "社長 山田太郎", "page_title": "IR"},
            {"src": "https://x.example/img/p3.png", "alt": "セグメント別売上高の構成比",
             "page_title": "IR"},
        ]}}
        gen = make_generator(tmp_path, monkeypatch, {"https://x.example/img/p3.png": chart_png(3)})
        coll = self._run(gen, make_session(sections))
        assert [f.source_url for f in coll.figures] == ["https://x.example/img/p3.png"]
        reasons = {r["url"].rsplit("/", 1)[-1]: r["reason"]
                   for r in gen.web_image_record["rejected"]}
        assert reasons == {"logo.png": wi.REASON_LOGO, "p1.jpg": wi.REASON_NO_CONTEXT,
                           "p2.jpg": wi.REASON_PERSON}

    def test_evidence_pages_are_parsed_with_the_same_rules(self, tmp_path, monkeypatch, offline):
        sections = {k: dict(v) for k, v in SECTIONS.items()}
        locker = EvidenceLocker(output_dir=tmp_path)
        locker.add_evidence(url=IR_URL, title="IR情報", content_excerpt="x", section_reference="2")
        locker.add_evidence(url="https://x.example/report.pdf", title="pdf",
                            content_excerpt="x", section_reference="2")
        gen = make_generator(tmp_path, monkeypatch, {CHART_URL: chart_png(1)},
                             pages={IR_URL: IR_PAGE})
        coll = self._run(gen, make_session(sections), locker)
        # found through section 2's evidence, placed in section 1
        assert [(f.section_id, f.source_url) for f in coll.figures] == [("1", CHART_URL)]
        assert gen.downloads == [CHART_URL]

    def test_limit_is_an_upper_bound_per_section(self, tmp_path, monkeypatch, offline):
        figs = "".join(
            f'<figure><img src="/c/{i}.png"><figcaption>図{i} セグメント別売上高の内訳{i}</figcaption></figure>'
            for i in range(1, 6))
        url = "https://x.example/p"
        pics = {f"https://x.example/c/{i}.png": chart_png(10 + i) for i in range(1, 6)}

        def run(body_chars, **kw):
            sections = {"1": {"title": "セグメント別売上高の動向", "content": "あ" * body_chars,
                              "images": stored(f"<main>{figs}</main>", url)}}
            gen = make_generator(tmp_path, monkeypatch, pics, **kw)
            coll = self._run(gen, make_session(sections))
            full = [r for r in gen.web_image_record["rejected"]
                    if r["reason"] == wi.REASON_SECTION_FULL]
            return len(coll.figures), len(full)

        assert run(500) == (1, 4)                     # short section -> 1
        assert run(9000) == (5, 0)                    # bound 9, only 5 qualify
        assert run(9000, max_images_per_section=3) == (3, 2)   # explicit max
        assert run(3000, image_chars_per_image=1500) == (2, 3)

    def test_images_off(self, tmp_path, monkeypatch, offline):
        sections = {k: dict(v) for k, v in SECTIONS.items()}
        sections["1"]["images"] = stored(IR_PAGE, IR_URL)
        gen = make_generator(tmp_path, monkeypatch, {CHART_URL: chart_png(1)})
        coll = gen.generate_figures_and_tables(
            make_session(sections), EvidenceLocker(output_dir=tmp_path),
            include_images=False, include_tables=False, include_charts=False)
        assert coll.figures == [] and gen.downloads == []

    def test_charts_are_untouched(self, tmp_path, monkeypatch, offline):
        # chart figures do not pass through the web image rules
        sections = {k: dict(v) for k, v in SECTIONS.items()}
        sections["1"]["images"] = stored(IR_PAGE, IR_URL)
        gen = make_generator(tmp_path, monkeypatch, {CHART_URL: chart_png(1)})
        chart = Figure(figure_id="chart_x", figure_type=FigureType.CHART, title="logo banner",
                       caption="c", section_id="2", chart_data={"labels": ["a"], "values": ["1"]})
        monkeypatch.setattr(gen, "_generate_chart_from_recommendation", lambda rec: chart)
        coll = gen.generate_from_recommendations(
            make_session(sections), EvidenceLocker(output_dir=tmp_path),
            recommendations=[object()], include_images=True, include_tables=False)
        assert coll.charts == [chart]
        assert [f.source_url for f in coll.figures] == [CHART_URL]
        assert all(a["url"] != "" for a in gen.web_image_record["accepted"])
        assert len(gen.web_image_record["accepted"]) == 1

    def test_record_is_written_next_to_the_collection(self, tmp_path, monkeypatch, offline):
        sections = {k: dict(v) for k, v in SECTIONS.items()}
        sections["1"]["images"] = stored(IR_PAGE, IR_URL)
        gen = make_generator(tmp_path, monkeypatch, {CHART_URL: chart_png(1)})
        coll = self._run(gen, make_session(sections))
        other = tmp_path / "elsewhere"
        other.mkdir()
        gen.export_collection(coll, other / "figures_tables.json")
        assert (other / "figures_tables.json").is_file()
        record = json.loads((other / "web_images.json").read_text(encoding="utf-8"))
        assert [a["url"] for a in record["accepted"]] == [CHART_URL]
        assert all({"url", "page_url", "reason"} <= set(r) for r in record["rejected"])


# ---------------------------------------------------------------------------
# The report writer never emits the raw research images
# ---------------------------------------------------------------------------

class TestReportGeneratorPath:

    RAW = "https://ir.example.co.jp/assets/img/corporate.png"

    def _session(self):
        sections = {"1": {"title": "セグメント別売上高の動向", "content": "売上高は増加した。",
                          "images": [{"src": self.RAW, "alt": "サンプル工業",
                                      "suggested_caption": "サンプル工業"},
                                     {"src": CHART_URL, "alt": "セグメント別売上高"}]}}
        return make_session(sections)

    def test_markdown_has_no_raw_images(self, tmp_path):
        gen = ReportGenerator(output_dir=tmp_path, include_images=True)
        path = gen.generate_report(self._session(), EvidenceLocker(output_dir=tmp_path),
                                   format=ReportFormat.MARKDOWN)
        text = path.read_text(encoding="utf-8")
        assert "売上高は増加した" in text
        assert "Related Figures" not in text
        assert self.RAW not in text and CHART_URL not in text and "![" not in text

    def test_html_shows_only_the_accepted_collection(self, tmp_path):
        session = self._session()
        gen = ReportGenerator(output_dir=tmp_path, include_images=True)
        path = gen.generate_report(session, EvidenceLocker(output_dir=tmp_path),
                                   format=ReportFormat.HTML)
        text = path.read_text(encoding="utf-8")
        assert self.RAW not in text and CHART_URL not in text
        assert gen.figures_inserted == 0

        img_path = tmp_path / "ok.png"
        img_path.write_bytes(chart_png(1))
        coll = FigureTableCollection()
        coll.figures.append(Figure(
            figure_id="fig_1_1", figure_type=FigureType.IMAGE, title="図1 セグメント別売上高の推移",
            caption="図1 セグメント別売上高の推移　出典: IR情報", source_url=CHART_URL,
            section_id="1", image_path=img_path))
        gen = ReportGenerator(output_dir=tmp_path, include_images=True)
        gen.figure_collection = coll
        path = gen.generate_report(session, EvidenceLocker(output_dir=tmp_path),
                                   format=ReportFormat.HTML, filename="with_figures")
        text = path.read_text(encoding="utf-8")
        assert "セグメント別売上高の推移" in text
        assert gen.figures_inserted == 1
        assert self.RAW not in text


# ---------------------------------------------------------------------------
# Search clients store candidates through the shared extractor
# ---------------------------------------------------------------------------

class TestSearchClients:

    def _soup(self, html):
        from bs4 import BeautifulSoup
        return BeautifulSoup(html, "html.parser")

    def test_duckduckgo_client(self):
        from deep_research_tool.search.duckduckgo import DuckDuckGoSearch
        images = DuckDuckGoSearch._extract_images(object(), self._soup(IR_PAGE), IR_URL)
        assert images[0]["src"] == CHART_URL
        assert images[0]["figcaption"] == "図1 セグメント別売上高の推移"
        assert all(img.get("reject_reason") for img in images[1:])

    def test_selenium_client(self):
        pytest.importorskip("selenium")
        from deep_research_tool.search.selenium_browser import SeleniumBrowser
        images = SeleniumBrowser._extract_images(object(), self._soup(NEWS_PAGE), NEWS_URL)
        assert images[0]["src"] == DIAGRAM_URL
        assert all(img.get("reject_reason") for img in images[1:])

    def test_base_image_url_check(self):
        from deep_research_tool.search.base import BaseSearchClient
        check = lambda url: BaseSearchClient._is_valid_image_url(object(), url)
        assert check("https://x.example/media/2024/process.png")
        assert not check("https://x.example/imageviewer?id=3")      # 'image' in the address
        assert not check("https://x.example/img/site_logo.png")
        assert not check("https://x.example/media/anim.gif")
        assert not check("https://x.example/media/mark.svg")
        assert not check("")


# ---------------------------------------------------------------------------
# Review findings (regression tests)
# ---------------------------------------------------------------------------

GOOD_ALT = "国内の年齢別利用者数の内訳"
PLAIN_SRC = "https://x.example/img/a01.png"


class TestCueHeuristicsTable:
    """Ordinary words that contain a cue must pass; real logos, banners
    and portraits must still be rejected."""

    @pytest.mark.parametrize("alt", [
        "市場 規模", "売上 推移", "国内 シェア",
        "代表企業の市場シェア比較", "取締役会の構成", "メッセージングアプリの利用者数",
        "Risk profile by region", "Number of members per year",
        "Revenue by age group", "代表事例の構成図", "役員報酬の推移",
    ])
    def test_alt_and_caption_pass(self, alt):
        assert wi.pre_reject({"src": PLAIN_SRC, "alt": alt}) == ("", "")
        assert wi.pre_reject({"src": PLAIN_SRC, "figcaption": alt}) == ("", "")
        assert not wi.is_person_name(alt)

    @pytest.mark.parametrize("path", [
        "/common/img/a01.png", "/img/facebook_users_2024.png", "/img/top_10_vendors.png",
        "/img/team_size_trend.png", "/img/market-share-2024.png", "/img/member_growth.png",
        "/img/risk-profile-matrix.png", "/img/age_group_revenue.png",
    ])
    def test_file_names_pass(self, path):
        assert wi.pre_reject({"src": "https://x.example" + path, "alt": GOOD_ALT}) == ("", "")

    @pytest.mark.parametrize("attrs", [
        'class="market-share"', 'id="pr-body"', 'class="company-profile"',
        'class="team-size"', 'class="member-growth chart"', 'class="top-vendors"',
    ])
    def test_containers_pass(self, attrs):
        html = f'<body><div {attrs}><img src="/img/a01.png" alt="{GOOD_ALT}"></div></body>'
        (img,) = wi.extract_page_images(html, "https://x.example/p")
        assert "reject_reason" not in img

    @pytest.mark.parametrize("alt,reason", [
        ("代表取締役社長 山田太郎", wi.REASON_PERSON),
        ("山田 太郎氏", wi.REASON_PERSON),
        ("取締役 山田 太郎", wi.REASON_PERSON),
        ("代表 山田太郎", wi.REASON_PERSON),
        ("社長メッセージ", wi.REASON_PERSON),
        ("代表からのメッセージ", wi.REASON_PERSON),
        ("Message from the CEO", wi.REASON_PERSON),
        ("President's greeting", wi.REASON_PERSON),
        ("サンプル工業株式会社", wi.REASON_LOGO),
        ("Sample Holdings Inc.", wi.REASON_LOGO),
        ("サンプル工業 ロゴ", wi.REASON_LOGO),
    ])
    def test_alt_true_positives(self, alt, reason):
        assert wi.pre_reject({"src": PLAIN_SRC, "alt": alt})[0] == reason

    @pytest.mark.parametrize("path,reason", [
        ("/img/company_logo.png", wi.REASON_LOGO), ("/img/siteLogo2.png", wi.REASON_LOGO),
        ("/img/top_main.jpg", wi.REASON_LOGO), ("/img/top.jpg", wi.REASON_LOGO),
        ("/img/hero-01.jpg", wi.REASON_LOGO), ("/img/header_bg.png", wi.REASON_LOGO),
        ("/img/president_01.jpg", wi.REASON_PERSON), ("/img/top_message.jpg", wi.REASON_PERSON),
        ("/img/profile.jpg", wi.REASON_PERSON), ("/img/member_03.jpg", wi.REASON_PERSON),
        ("/img/team.jpg", wi.REASON_PERSON),
    ])
    def test_file_true_positives(self, path, reason):
        assert wi.pre_reject({"src": "https://x.example" + path, "alt": GOOD_ALT})[0] == reason

    @pytest.mark.parametrize("attrs", [
        'class="share"', 'class="pr"', 'class="author-box"', 'class="side-menu"',
        'class="related-posts"', 'class="top-slider swiper"', 'class="profile-photo"',
        'id="globalNav"', 'role="banner"',
    ])
    def test_container_true_positives(self, attrs):
        html = f'<body><div {attrs}><img src="/img/a01.png" alt="{GOOD_ALT}"></div></body>'
        (img,) = wi.extract_page_images(html, "https://x.example/p")
        assert img["reject_reason"] == wi.REASON_LAYOUT

    def test_bare_name_needs_evidence(self):
        # two short words are a name only next to a title or inside a
        # message / profile block
        assert not wi.is_person_name("山田 太郎")
        assert wi.is_person_name("山田 太郎", person_context=True)
        assert not wi.is_person_name("市場 規模", person_context=True)
        cand = {"src": PLAIN_SRC, "alt": "山田 太郎", "heading": "トップメッセージ"}
        assert wi.pre_reject(cand)[0] == wi.REASON_PERSON
        # without evidence it is merely too short to carry an image
        profiles = wi.build_section_profiles({"1": [("山田 太郎の経歴", 3.0)]})
        assert wi.best_section({"src": PLAIN_SRC, "alt": "山田 太郎"}, profiles)[2] \
            == wi.REASON_WEAK_CONTEXT

    def test_ir_and_news_fixtures_still_rejected(self):
        imgs = by_src(wi.extract_page_images(IR_PAGE, IR_URL))
        assert imgs["corporate.png"]["reject_reason"] == wi.REASON_LAYOUT
        assert imgs["visual_2024.jpg"]["reject_reason"] == wi.REASON_LAYOUT
        assert imgs["yamada.jpg"]["reject_reason"] == wi.REASON_PERSON
        assert by_src(wi.extract_page_images(NEWS_PAGE, NEWS_URL))["0231.jpg"]["reject_reason"] \
            == wi.REASON_LAYOUT


def png_header_only(width, height) -> bytes:
    """A PNG that DECLARES a canvas of width x height in ~6 KB (the
    pixel data is junk: it must never be decoded)."""
    import struct
    import zlib

    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", b"\x00" * 6000) + chunk(b"IEND", b""))


class TestLargeImages:

    @pytest.mark.parametrize("size", [(9400, 9400), (6000, 5000), (20000, 20000)])
    def test_huge_canvas_is_refused_before_decoding(self, monkeypatch, size):
        from PIL import Image
        before = Image.MAX_IMAGE_PIXELS

        def _no_decode(self, *a, **k):
            raise AssertionError("pixels were decoded")
        monkeypatch.setattr(Image.Image, "load", _no_decode)
        monkeypatch.setattr(Image.Image, "convert", _no_decode)
        raw = png_header_only(*size)
        assert len(raw) < 10000
        for has_caption in (False, True):
            reason, _props = wi.inspect_image_bytes(raw, has_caption=has_caption)
            assert reason == wi.REASON_TOO_LARGE
        assert Image.MAX_IMAGE_PIXELS == before      # the global guard is untouched

    def test_colour_analysis_never_converts_at_full_size(self, monkeypatch):
        from PIL import Image
        seen = []
        real = Image.Image.convert

        def spy(self, *a, **k):
            seen.append(self.size)
            return real(self, *a, **k)
        monkeypatch.setattr(Image.Image, "convert", spy)
        buf = io.BytesIO()
        _noise(1600, 1200, 4).save(buf, format="PNG")
        assert wi.inspect_image_bytes(buf.getvalue())[0] == ""
        assert seen and max(max(sz) for sz in seen) <= 96

    def test_large_flat_jpeg_is_still_logo_like(self):
        im = Image.new("RGB", (1600, 1200), (255, 255, 255))
        ImageDraw.Draw(im).rectangle([400, 400, 1200, 800], fill=(0, 60, 160))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=95)
        raw = buf.getvalue() + b"\x00" * 6000     # padding after the end marker
        assert wi.inspect_image_bytes(raw)[0] == wi.REASON_LOGO_LIKE


class TestSparseCharts:

    def _line_chart(self) -> bytes:
        im = Image.new("RGB", (800, 500), (255, 255, 255))
        d = ImageDraw.Draw(im)
        d.line([50, 450, 750, 450], fill=(0, 0, 0), width=2)
        d.line([(50 + i * 70, 400 - (i * 37) % 300) for i in range(11)], fill=(200, 30, 30), width=3)
        buf = io.BytesIO()
        im.save(buf, format="PNG", compress_level=0)
        return buf.getvalue()

    def test_line_chart_named_as_a_chart_is_not_a_logo(self):
        raw = self._line_chart()
        # nothing says what it is: indistinguishable from a flat logo
        assert wi.inspect_image_bytes(raw)[0] == wi.REASON_LOGO_LIKE
        assert wi.says_figure({"alt": "セグメント別売上高の推移"})
        assert wi.says_figure({"alt": "x", "referred": True})
        assert not wi.says_figure({"alt": "サンプル工業 産業機械事業"})
        assert wi.inspect_image_bytes(raw, figure_context=True)[0] == ""
        # the shape limits still apply
        assert wi.inspect_image_bytes(portrait_jpeg(), figure_context=True)[0] == wi.REASON_ASPECT

    def test_pasted_when_the_alt_names_a_chart(self, tmp_path, monkeypatch, offline):
        html = '<main><img src="/img/c9.png" alt="セグメント別売上高の推移"></main>'
        sections = {"1": {"title": "セグメント別売上高の動向",
                          "images": stored(html, "https://x.example/p")}}
        gen = make_generator(tmp_path, monkeypatch, {"https://x.example/img/c9.png": self._line_chart()})
        coll = gen.generate_figures_and_tables(
            make_session(sections), EvidenceLocker(output_dir=tmp_path),
            include_images=True, include_tables=False, include_charts=False)
        assert [f.source_url for f in coll.figures] == ["https://x.example/img/c9.png"]


class FakeResponse:
    def __init__(self, status=200, headers=None, body=b"", chunk=1000):
        self.status_code = status
        self.headers = headers or {}
        self._body, self._chunk = body, chunk
        self.read = 0
        self.closed = False

    def iter_content(self, _size):
        for i in range(0, len(self._body), self._chunk):
            self.read += len(self._body[i:i + self._chunk])
            yield self._body[i:i + self._chunk]

    def raise_for_status(self):
        if self.status_code >= 400:
            raise ftg.requests.exceptions.HTTPError(str(self.status_code))

    def close(self):
        self.closed = True


def public_only(monkeypatch, private=("127.0.0.1", "10.0.0.5", "169.254.169.254", "localhost")):
    """Address check without DNS: the real syntax rules, a fixed list of
    hosts that count as private."""
    from urllib.parse import urlsplit
    from deep_research_tool.utils.url_guard import check_http_url_syntax

    def check(url):
        ok, why = check_http_url_syntax(url)
        if not ok:
            return False, why
        if urlsplit(url).hostname in private:
            return False, "private address"
        return True, ""
    monkeypatch.setattr(ftg, "check_public_http_url", check)


class TestGuardedFetch:

    def _gen(self, tmp_path):
        return FigureTableGenerator(output_dir=tmp_path / "figures", max_workers=1)

    def _serve(self, monkeypatch, routes):
        calls = []

        def fake_get(url, **kwargs):
            calls.append(url)
            assert kwargs.get("allow_redirects") is False and kwargs.get("stream") is True
            return routes[url]
        monkeypatch.setattr(ftg.requests, "get", fake_get)
        return calls

    @pytest.mark.parametrize("url", [
        "http://127.0.0.1/a.png", "http://10.0.0.5/a.png", "http://169.254.169.254/latest/meta-data",
        "http://[::1]/a.png", "file:///etc/passwd", "ftp://x.example/a.png",
        "http://user:pw@x.example/a.png", "http://localhost/a.png",
    ])
    def test_private_and_non_http_targets_are_never_requested(self, tmp_path, monkeypatch, url):
        public_only(monkeypatch)
        calls = self._serve(monkeypatch, {})
        gen = self._gen(tmp_path)
        assert gen._download_image(url) == (None, None)
        assert gen._download_state.reason == wi.REASON_BLOCKED_URL
        assert gen._fetch_page_html(url) is None
        assert calls == []

    def test_redirect_to_a_private_address_is_refused_at_the_hop(self, tmp_path, monkeypatch):
        public_only(monkeypatch)
        calls = self._serve(monkeypatch, {
            "https://x.example/a.png": FakeResponse(302, {"Location": "https://cdn.example/b.png"}),
            "https://cdn.example/b.png": FakeResponse(301, {"Location": "http://169.254.169.254/x.png"}),
        })
        gen = self._gen(tmp_path)
        assert gen._download_image("https://x.example/a.png") == (None, None)
        assert gen._download_state.reason == wi.REASON_BLOCKED_URL
        assert calls == ["https://x.example/a.png", "https://cdn.example/b.png"]
        assert gen._fetch_page_html("https://x.example/a.png") is None

    def test_public_redirect_is_followed(self, tmp_path, monkeypatch):
        public_only(monkeypatch)
        raw = chart_png(1)
        self._serve(monkeypatch, {
            "https://x.example/a.png": FakeResponse(302, {"Location": "/img/b.png"}),
            "https://x.example/img/b.png": FakeResponse(200, {"content-type": "image/png"}, raw),
        })
        path, data = self._gen(tmp_path)._download_image("https://x.example/a.png")
        assert data == raw and path.exists()

    def test_redirect_limit(self, tmp_path, monkeypatch):
        public_only(monkeypatch)
        routes = {f"https://x.example/{i}": FakeResponse(302, {"Location": f"/{i + 1}"})
                  for i in range(20)}
        calls = self._serve(monkeypatch, routes)
        gen = self._gen(tmp_path)
        assert gen._download_image("https://x.example/0") == (None, None)
        assert len(calls) == gen.MAX_REDIRECTS + 1

    def test_unresolvable_host_is_blocked_and_recorded(self, tmp_path, monkeypatch):
        # no DNS here: the image is skipped, the reason is on record
        from deep_research_tool.utils.url_guard import UNRESOLVED
        monkeypatch.setattr(ftg, "check_public_http_url", lambda url: (False, UNRESOLVED))
        calls = self._serve(monkeypatch, {})
        sections = {k: dict(v) for k, v in SECTIONS.items()}
        sections["1"]["images"] = stored(IR_PAGE, IR_URL)
        gen = self._gen(tmp_path)
        coll = gen.generate_figures_and_tables(
            make_session(sections), EvidenceLocker(output_dir=tmp_path),
            include_images=True, include_tables=False, include_charts=False)
        assert coll.figures == [] and calls == []
        reasons = {r["url"]: r["reason"] for r in gen.web_image_record["rejected"]}
        assert reasons[CHART_URL] == wi.REASON_BLOCKED_URL

    def test_download_stops_at_the_byte_limit(self, tmp_path, monkeypatch):
        public_only(monkeypatch)
        monkeypatch.setattr(wi, "MAX_IMAGE_DOWNLOAD_BYTES", 20000)
        big = FakeResponse(200, {"content-type": "image/png"}, b"\x89PNG" + b"\x00" * 500000)
        declared = FakeResponse(200, {"content-type": "image/png", "Content-Length": "999999"},
                                b"\x89PNG" + b"\x00" * 100)
        self._serve(monkeypatch, {"https://x.example/big.png": big,
                                  "https://x.example/declared.png": declared})
        gen = self._gen(tmp_path)
        assert gen._download_image("https://x.example/big.png") == (None, None)
        assert gen._download_state.reason == wi.REASON_TOO_LARGE
        assert big.read <= 21000 and big.closed          # reading stopped early
        assert gen._download_image("https://x.example/declared.png") == (None, None)
        assert declared.read == 0
        assert list((tmp_path / "figures").glob("img_*")) == []

    def test_page_download_limit(self, tmp_path, monkeypatch):
        public_only(monkeypatch)
        monkeypatch.setattr(wi, "MAX_PAGE_DOWNLOAD_BYTES", 5000)
        self._serve(monkeypatch, {
            "https://x.example/p": FakeResponse(200, {}, b"<html>" + b"x" * 50000),
            "https://x.example/q": FakeResponse(200, {}, b"<html></html>")})
        gen = self._gen(tmp_path)
        assert gen._fetch_page_html("https://x.example/p") is None
        assert gen._fetch_page_html("https://x.example/q") == b"<html></html>"


class TestDedupKey:

    def test_query_string_is_part_of_the_address(self, tmp_path, monkeypatch, offline):
        a = "https://x.example/_next/image?url=a.png&w=640"
        b = "https://x.example/_next/image?url=b.png&w=640"
        html = f"""<main>
        <figure><img src="{a.replace('&', '&amp;')}"><figcaption>セグメント別売上高の構成</figcaption></figure>
        <figure><img src="{b.replace('&', '&amp;')}"><figcaption>セグメント別売上高と利益率</figcaption></figure>
        </main>"""
        sections = {"1": {"title": "セグメント別売上高の動向", "content": "あ" * 5000,
                          "images": stored(html, "https://x.example/p")}}
        gen = make_generator(tmp_path, monkeypatch, {a: chart_png(21), b: chart_png(22)})
        coll = gen.generate_figures_and_tables(
            make_session(sections), EvidenceLocker(output_dir=tmp_path),
            include_images=True, include_tables=False, include_charts=False)
        assert sorted(f.source_url for f in coll.figures) == sorted([a, b])

        gen = FigureTableGenerator(output_dir=tmp_path / "k")
        assert gen._register_image(a, None, b"one") is True
        assert gen._register_image(b, None, b"two") is True
        assert gen._register_image(a + "#frag", None, b"three") is False    # same address
        assert gen._register_image("https://x.example/c.png", None, b"one") is False   # same bytes


class TestRefetchDecision:

    def test_short_alts_of_an_old_session_do_not_stop_the_refetch(
            self, tmp_path, monkeypatch, offline):
        # stored by an older version: alt only, too short to carry an image
        sections = {k: dict(v) for k, v in SECTIONS.items()}
        sections["1"]["images"] = [
            {"src": "https://ir.example.co.jp/ir/img/p1.png", "alt": "売上高"},
            {"src": "https://ir.example.co.jp/ir/img/p2.png", "alt": "業績"},
            {"src": "https://ir.example.co.jp/ir/img/p3.png", "alt": "決算 概要"},
        ]
        locker = EvidenceLocker(output_dir=tmp_path)
        locker.add_evidence(url=IR_URL, title="IR情報", content_excerpt="x", section_reference="1")
        fetched = []
        gen = make_generator(tmp_path, monkeypatch, {CHART_URL: chart_png(1)})
        monkeypatch.setattr(gen, "_fetch_page_html",
                            lambda url: fetched.append(url) or IR_PAGE)
        coll = gen.generate_figures_and_tables(
            make_session(sections), locker,
            include_images=True, include_tables=False, include_charts=False)
        assert fetched == [IR_URL]
        assert [(f.section_id, f.source_url) for f in coll.figures] == [("1", CHART_URL)]
        weak = [r for r in gen.web_image_record["rejected"]
                if r["reason"] == wi.REASON_WEAK_CONTEXT]
        assert len(weak) == 3

    def test_no_refetch_when_the_stored_images_fill_the_limit(
            self, tmp_path, monkeypatch, offline):
        sections = {k: dict(v) for k, v in SECTIONS.items()}
        sections["1"]["images"] = stored(IR_PAGE, IR_URL)
        sections["1"]["content"] = "あ" * 500             # limit 1
        locker = EvidenceLocker(output_dir=tmp_path)
        locker.add_evidence(url="https://other.example/page", title="t",
                            content_excerpt="x", section_reference="1")
        fetched = []
        gen = make_generator(tmp_path, monkeypatch, {CHART_URL: chart_png(1)})
        monkeypatch.setattr(gen, "_fetch_page_html", lambda url: fetched.append(url))
        gen.generate_figures_and_tables(
            make_session(sections), locker,
            include_images=True, include_tables=False, include_charts=False)
        assert fetched == []


EVIL = 'x](https://evil.example/a) ![y](https://evil.example/b.png) <script>alert(1)</script>\n# h1 \\ `c` *b*'


class TestNoMarkupInjection:

    def _assert_plain(self, text):
        for bad in ("](", "![", "<script", "<", ">", "\n", "\\", "`", "*", "["):
            assert bad not in text, (bad, text)

    def test_plain_text(self):
        out = wi.plain_text(EVIL)
        self._assert_plain(out)
        assert "evil.example" in out and "alert" in out      # text kept, markup gone
        assert wi.plain_text("図1 セグメント別売上高の推移（2024年）") == "図1 セグメント別売上高の推移（2024年）"

    def test_caption_from_a_hostile_figcaption(self, tmp_path, monkeypatch, offline):
        html = f"""<html><head><title>T](https://evil.example/t) &lt;b&gt;</title></head><body><main>
        <figure><img src="/c/1.png" alt="a](https://evil.example/alt)">
        <figcaption>セグメント別売上高の構成 [link](https://evil.example/c) &lt;img src=x onerror=alert(1)&gt;</figcaption>
        </figure></main></body></html>"""
        sections = {"1": {"title": "セグメント別売上高の動向",
                          "images": stored(html, "https://x.example/p")}}
        gen = make_generator(tmp_path, monkeypatch, {"https://x.example/c/1.png": chart_png(1)})
        coll = gen.generate_figures_and_tables(
            make_session(sections), EvidenceLocker(output_dir=tmp_path),
            include_images=True, include_tables=False, include_charts=False)
        (fig,) = coll.figures
        for text in (fig.title, fig.caption, fig.alt_text, fig.source_title):
            self._assert_plain(text)
        assert fig.title.startswith("セグメント別売上高の構成")

    def test_markdown_block_escapes_web_image_text(self, tmp_path):
        img = tmp_path / "ok.png"
        img.write_bytes(chart_png(1))
        gen = FigureTableGenerator(output_dir=tmp_path / "figures")
        # e.g. a collection saved by an older version, reused on resume
        fig = Figure(figure_id="fig_1_1", figure_type=FigureType.IMAGE, title=EVIL,
                     caption=EVIL + "　出典: x", section_id="1", image_path=img)
        lines = gen._markdown_figure_block(fig, [0])
        text = "\n".join(lines)
        assert text.count("![") == 1 and text.count("](") == 1
        assert f"]({img})" in text
        assert "<script" not in text and "evil.example/a)" not in text.replace("）", ")") \
            or "](https://evil" not in text
        assert "](https://evil" not in text and "\\" not in text
        for line in lines:
            assert not line.startswith("#")

    def test_markdown_block_leaves_charts_as_they_were(self, tmp_path):
        img = tmp_path / "chart.png"
        img.write_bytes(chart_png(2))
        gen = FigureTableGenerator(output_dir=tmp_path / "figures")
        fig = Figure(figure_id="chart_1", figure_type=FigureType.CHART, title="売上高 [億円] の推移",
                     caption="単位: 億円 <推計>", section_id="1", image_path=img)
        lines = gen._markdown_figure_block(fig, [0])
        assert f"![売上高 [億円] の推移]({img})" in lines
        assert "*単位: 億円 <推計>*" in lines


class TestProxyOnlyNetwork:
    """A machine that cannot resolve names itself but has a proxy."""

    def _gen(self, tmp_path, proxies):
        from deep_research_tool.report.figure_table_generator import FigureTableGenerator
        return FigureTableGenerator(llm_client=None, output_dir=tmp_path, proxies=proxies)

    def test_an_unresolved_public_name_goes_to_the_proxy(self, tmp_path, monkeypatch):
        from deep_research_tool.report import figure_table_generator as ftg
        monkeypatch.setattr(ftg, "check_public_http_url", lambda url: (False, ftg.UNRESOLVED))
        seen = []

        class _R:
            status_code, headers = 200, {}

        monkeypatch.setattr(ftg.requests, "get", lambda url, **kw: seen.append((url, kw["proxies"])) or _R())
        gen = self._gen(tmp_path, {"https": "http://proxy.example:8080"})
        assert gen._guarded_get("https://www.example.co.jp/ir/chart.png", {}, 5) is not None
        assert seen == [("https://www.example.co.jp/ir/chart.png", {"https": "http://proxy.example:8080"})]

    @pytest.mark.parametrize("url", ["https://localhost/a.png", "https://intranet/a.png",
                                     "https://files.corp/a.png", "https://nas.local/a.png"])
    def test_local_names_are_not_handed_to_the_proxy(self, tmp_path, monkeypatch, url):
        from deep_research_tool.report import figure_table_generator as ftg
        monkeypatch.setattr(ftg, "check_public_http_url", lambda u: (False, ftg.UNRESOLVED))
        monkeypatch.setattr(ftg.requests, "get", lambda *a, **k: pytest.fail("requested"))
        gen = self._gen(tmp_path, {"https": "http://proxy.example:8080"})
        with pytest.raises(ftg.BlockedUrl):
            gen._guarded_get(url, {}, 5)

    def test_without_a_proxy_an_unresolved_name_is_refused(self, tmp_path, monkeypatch):
        from deep_research_tool.report import figure_table_generator as ftg
        monkeypatch.setattr(ftg, "check_public_http_url", lambda u: (False, ftg.UNRESOLVED))
        monkeypatch.setattr(ftg.requests, "get", lambda *a, **k: pytest.fail("requested"))
        with pytest.raises(ftg.BlockedUrl):
            self._gen(tmp_path, None)._guarded_get("https://www.example.co.jp/a.png", {}, 5)

    def test_a_private_address_is_refused_even_with_a_proxy(self, tmp_path, monkeypatch):
        from deep_research_tool.report import figure_table_generator as ftg
        monkeypatch.setattr(ftg.requests, "get", lambda *a, **k: pytest.fail("requested"))
        gen = self._gen(tmp_path, {"http": "http://proxy.example:8080"})
        with pytest.raises(ftg.BlockedUrl):
            gen._guarded_get("http://192.168.0.5/a.png", {}, 5)
