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
        ("https://x.example/common/img/a01.png", "市場規模の推移を示すグラフ", wi.REASON_LOGO),
        ("https://x.example/img/a01.png", "サンプル工業 ロゴ", wi.REASON_LOGO),
        ("https://x.example/img/a01.png", "サンプル工業株式会社", wi.REASON_LOGO),
        ("https://x.example/img/a01.png", "Sample Holdings Inc.", wi.REASON_LOGO),
        ("https://x.example/img/president_01.jpg", "市場規模の推移を示すグラフ", wi.REASON_PERSON),
        ("https://x.example/img/a01.jpg", "代表取締役社長 山田太郎", wi.REASON_PERSON),
        ("https://x.example/img/a01.jpg", "山田 太郎", wi.REASON_PERSON),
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
        assert wi.caption_base({"alt": "山田 太郎"}) == ""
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
