"""Figure layout (stage B, package P3): one numbering and one placement rule
in every report format.

Collections are built by hand with the figure-first fields (number,
placement, anchor, plan_id, shows). No LLM and no network are used. PDF
assertions compare positions with each other (fonts differ between
machines), never with absolute coordinates.
"""

import importlib.util
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from deep_research_tool.config import ReportFormat
from deep_research_tool.report import figure_layout as fl
from deep_research_tool.report.figure_table_generator import (
    Figure, FigureTableCollection, FigureTableGenerator, FigureType, TableData)
from deep_research_tool.report.generator import ReportGenerator
from deep_research_tool.report.semantic_manifest import (
    build_semantic_manifest, check_artifact, extract_artifact_text, figure_semantics,
    manifest_hash)
from deep_research_tool.tests.test_finalization_integration import (
    make_locker, make_plan, make_session)

BASE_COMMIT = "d297ea4"
REPO = Path(__file__).resolve().parents[2]
FILLER = "市場は拡大を続けており、主要各社の投資も増えている。"
EV = [("https://ex.com/a", "x " * 30)]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _png(path, w=800, h=500):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    d.rectangle([10, 10, w - 10, h - 10], outline=(60, 120, 200), width=6)
    d.rectangle([w // 4, h // 3, w // 2, h - 30], fill=(60, 120, 200))
    im.save(path)
    return path


def _fig(tmp_path, n, sid, placement="body", kind=FigureType.CHART, numbered=True, **size):
    f = Figure(figure_id=f"chart_{sid}_{n}", figure_type=kind, title=f"指標{n}の推移（億円）",
               caption=f"出所 2 件（公表）　見るべき点: 指標{n}は3年で1.5倍に拡大した。",
               section_id=sid, image_path=_png(tmp_path / f"f{n}.png", **size), alt_text=f"指標{n}")
    if numbered:
        f.number = n
        f.placement = placement
        f.anchor = f"fig-{n}"
        f.plan_id = f"ch_{n:04d}"
        f.shows = f"指標{n}の年次の動きを棒で示した図である。"
    return f


def _chapter(refs, repeat=10):
    """Paragraphs of filler; an int adds a paragraph that names that figure
    (a list: one paragraph naming several)."""
    paras = []
    for r in refs:
        if r is None:
            paras.append(FILLER * repeat)
        else:
            nums = r if isinstance(r, (list, tuple)) else [r]
            paras.append("この点は" + "と".join(f"図{n}" for n in nums) + "に示すとおりである。" + FILLER * repeat)
    return "\n\n".join(paras)


def _session(contents, summary=None):
    titles = {"1": "市場規模の推移", "2": "競合", "3": "展望"}
    plan = make_plan([(sid, titles[sid], "d") for sid in contents])
    session = make_session(plan, {sid: {"title": titles[sid], "content": text, "evidence": EV}
                                  for sid, text in contents.items()})
    if summary is not None:
        session.section_contents["_executive_summary"] = summary
    return session


def _render(tmp_path, session, coll, fmt, name="r", **kw):
    gen = ReportGenerator(output_dir=tmp_path / name, language="ja", **kw)
    gen.figure_collection = coll
    locker = make_locker(tmp_path / name, EV)
    path = gen.generate_report(session=session, evidence_locker=locker,
                               format=ReportFormat(fmt), verification_result=None)
    return gen, path, locker


def _ftg():
    gen = object.__new__(FigureTableGenerator)       # the insertion methods only read .language
    gen.language = "ja"
    return gen


def _standard(tmp_path):
    """3 chapters; body figures 1, 2 (chapter 1), 3 (chapter 2), 4 (chapter
    3, nobody names it); appendix figures 5, 6; one table in chapter 2."""
    coll = FigureTableCollection(
        charts=[_fig(tmp_path, 3, "2"), _fig(tmp_path, 1, "1"), _fig(tmp_path, 4, "3"),
                _fig(tmp_path, 6, "1", "appendix"), _fig(tmp_path, 5, "2", "appendix")],
        figures=[_fig(tmp_path, 2, "1", kind=FigureType.IMAGE)],
        tables=[TableData(table_id="t1", title="主要企業のシェア", caption="出所: 各社",
                          headers=["企業", "シェア"], rows=[["A", "40%"], ["B", "30%"]],
                          section_id="2")])
    contents = {"1": _chapter([None, 1, None, 2, None]) + " [1]",
                "2": _chapter([None, 3, None]) + " [1]",
                "3": _chapter([None, None]) + " [1]"}
    return coll, contents


def _docx_rows(path):
    """[(kind, text, pictures)] for every body block of a Word file."""
    import docx
    rows = []
    for el in docx.Document(str(path)).element.body:
        text = "".join(t.text or "" for t in el.iter() if str(t.tag).endswith("}t"))
        pics = sum(1 for x in el.iter() if str(x.tag).endswith("}drawing"))
        rows.append((str(el.tag).split("}")[1], text, pics))
    return rows


def _pdf_layout(path):
    """Per page: (height, [(y0, text)] printed lines top to bottom, [image
    heights])."""
    pymupdf = pytest.importorskip("pymupdf")
    pages = []
    with pymupdf.open(str(path)) as doc:
        for page in doc:
            lines = []
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    text = "".join(span["text"] for span in line["spans"]).strip()
                    if text:
                        lines.append((line["bbox"][1], text))
            images = [info["bbox"][3] - info["bbox"][1] for info in page.get_image_info()]
            pages.append((page.rect.height, sorted(lines), images))
    return pages


_BODY = re.compile(r"市場は|主要各社|投資も|続けて")


def _is_body(text):
    return bool(_BODY.search(text)) and "見るべき点" not in text


_TITLE = re.compile(r"^図\s*(\d+)[\s　]+指標")


def _figure_pages(pages):
    """{number: [(page index, y0)]} of the figure title lines."""
    found = {}
    for i, (_h, blocks, _im) in enumerate(pages):
        for y, text in blocks:
            m = _TITLE.match(text)
            if m:
                found.setdefault(int(m.group(1)), []).append((i, y))
    return found


def _ref_page(pages, number):
    for i, (_h, blocks, _im) in enumerate(pages):
        if any(re.search(rf"この点は(?:図\d+と)*図{number}(?!\d)", text) for _y, text in blocks):
            return i
    return None


def _need_japanese_pdf():
    pytest.importorskip("reportlab")
    from deep_research_tool.utils.fonts import register_japanese_font
    if not register_japanese_font():
        pytest.skip("no Japanese font for the PDF on this machine")


# --------------------------------------------------------------------------
# numbering, placement, links (figure_layout alone)
# --------------------------------------------------------------------------

class TestNumbering:

    def test_number_of_reads_the_field_and_the_registry_wins(self, tmp_path):
        f = _fig(tmp_path, 3, "1")
        assert fl.number_of(f) == 3
        assert fl.number_of(f, {"ch_0003": {"number": 7, "placement": "appendix"}}) == 7
        assert fl.placement_of(f, {"ch_0003": {"number": 7, "placement": "appendix"}}) == "appendix"
        assert fl.anchor_of(f) == "fig-3"
        plain = _fig(tmp_path, 9, "1", numbered=False)
        assert fl.number_of(plain) == 0 and fl.anchor_of(plain) == ""
        assert fl.number_of(plain, {"chart_1_9": {"number": 2}}) == 2      # by figure id
        plain.number = "x"
        assert fl.number_of(plain) == 0

    def test_a_collection_without_numbers_is_not_touched(self, tmp_path):
        coll = FigureTableCollection(charts=[_fig(tmp_path, 1, "1", numbered=False)])
        assert not fl.has_numbers(coll)
        assert fl.numbered_figures(coll) == [] and fl.appendix_figures(coll) == []
        assert fl.without_numbered(coll).charts == coll.charts

    def test_report_order_is_body_by_number_then_appendix_by_number(self, tmp_path):
        coll, _ = _standard(tmp_path)
        assert [fl.number_of(f) for f in fl.iter_figures(coll)] == [1, 2, 3, 4, 5, 6]
        assert [(sid, [fl.number_of(f) for f in figs]) for sid, figs in fl.figures_by_chapter(coll)] \
            == [("1", [1, 2]), ("2", [3]), ("3", [4]), ("", [5, 6])]
        assert fl.caption_text(coll.charts[0]) == "図3　指標3の推移（億円）"
        assert fl.caption_text(coll.charts[0], language="en") == "Figure 3. 指標3の推移（億円）"
        assert fl.APPENDIX_HEADING["ja"] == "付録：本文で使わなかった図"


class TestPlaceInline:

    def _figs(self, tmp_path, *numbers):
        return [_fig(tmp_path, n, "1") for n in numbers]

    def test_after_the_first_paragraph_that_names_the_figure(self, tmp_path):
        f1, f2 = self._figs(tmp_path, 1, 2)
        blocks = ["前置き。", "図2 を先に述べる。", "図1を見る。もう一度 図1。", "結び。"]
        out = fl.place_inline(blocks, [f1, f2])
        assert out == ["前置き。", "図2 を先に述べる。", ("figure", f2),
                       "図1を見る。もう一度 図1。", ("figure", f1), "結び。"]

    def test_without_a_reference_after_the_last_paragraph(self, tmp_path):
        (f1,) = self._figs(tmp_path, 1)
        blocks = [("h3", "図1の見出し"), ("para", "本文A"), ("table", [["a"]]), ("para", "本文B"),
                  ("h3", "次")]
        out = fl.place_inline(blocks, [f1])
        assert out.index(("figure", f1)) == out.index(("para", "本文B")) + 1   # heading does not count
        assert fl.place_inline([("h3", "見出しだけ")], [f1]) == [("h3", "見出しだけ"), ("figure", f1)]

    def test_full_width_digits_and_exact_numbers(self, tmp_path):
        f1, f12 = self._figs(tmp_path, 1, 12)
        out = fl.place_inline(["図１２を参照。", "図 1 を参照。"], [f1, f12])
        assert out == ["図１２を参照。", ("figure", f12), "図 1 を参照。", ("figure", f1)]
        assert fl.refs_in("図１２と図3、図 4、Figure 5") == [12, 3, 4, 5]

    def test_two_figures_at_one_paragraph_keep_number_order_and_before(self, tmp_path):
        f2, f1 = self._figs(tmp_path, 2, 1)
        out = fl.place_inline(["図2と図1を比べる。", "後"], [f2, f1])
        assert out == ["図2と図1を比べる。", ("figure", f1), ("figure", f2), "後"]
        out = fl.place_inline(["図2と図1を比べる。", "後"], [f2, f1], before=True,
                              make=lambda f: fl.number_of(f))
        assert out == [1, 2, "図2と図1を比べる。", "後"]

    def test_appendix_figures_are_not_placed(self, tmp_path):
        f = _fig(tmp_path, 1, "1", "appendix")
        assert fl.place_inline(["図1を参照。"], [f]) == ["図1を参照。"]

    def test_plan_prefers_the_own_chapter_then_any_chapter(self, tmp_path):
        f1, f2, f3 = _fig(tmp_path, 1, "2"), _fig(tmp_path, 2, "2"), _fig(tmp_path, 3, "9")
        plan = fl.plan_placement([("1", ["図1は後述。", "図2を見る。"]), ("2", ["前", "図1を見る。", "後"])],
                                 [f1, f2, f3])
        assert plan.at("2", 1) == [f1]            # own chapter wins over the earlier mention
        assert plan.at("1", 1) == [f2]            # named only in another chapter
        assert plan.orphans == [f3]               # its chapter is not in the report


class TestLinkRefsHtml:

    def test_links_body_text_only(self):
        page = ('<h2>2. 図1の章</h2><p>結果は図1と図 2、図１２に示す。図9 は無い。</p>'
                '<div class="figure-title">図1　題</div><figure id="fig-1"><figcaption>図1の説明</figcaption>'
                '</figure><p><a href="x">図2はここ</a> <code>図1</code></p>'
                '<p class="figure-caption"><em>図2 の注</em></p>')
        out = fl.link_refs_html(page, {1: "fig-1", 2: "fig-2", 12: "fig-12"})
        assert '<a class="fig-ref" href="#fig-1">図1</a>と' in out
        assert '<a class="fig-ref" href="#fig-2">図 2</a>' in out
        assert '<a class="fig-ref" href="#fig-12">図１２</a>' in out          # full-width digits
        assert "図9 は無い" in out and "#fig-9" not in out                   # no such figure
        assert "<h2>2. 図1の章</h2>" in out                                  # heading
        assert '<div class="figure-title">図1　題</div>' in out
        assert "<figcaption>図1の説明</figcaption>" in out
        assert '<a href="x">図2はここ</a>' in out and "<code>図1</code>" in out
        assert "<em>図2 の注</em>" in out
        assert out.count('class="fig-ref"') == 3

    def test_registry_shapes_and_no_change_without_figures(self, tmp_path):
        page = "<p>図3を見る。</p>"
        assert fl.link_refs_html(page, None) == page
        assert fl.link_refs_html(page, {}) == page
        assert 'href="#fig-3"' in fl.link_refs_html(page, {"ch_3": {"number": 3, "anchor": "fig-3"}})
        assert 'href="#fig-3"' in fl.link_refs_html(page, [3])
        coll = FigureTableCollection(charts=[_fig(tmp_path, 3, "1")])
        assert 'href="#fig-3"' in fl.link_refs_html(page, coll)


class TestKeyNumbers:

    ITEMS = [{"label": "国内市場 売上高 2024年", "value": 1234.0, "unit": "億円",
              "source": "統計局 年報", "source_url": "https://ex.com/a"},
             {"entity": "A社", "metric": "成長率", "period": "2024年", "value": 12.5, "unit": "%",
              "source": "https://ex.com/b"},
             {"label": "値なし", "value": None}, "not a dict"]

    def test_rows_are_what_is_printed(self):
        rows = fl.key_number_rows(self.ITEMS)
        assert rows == [
            {"label": "国内市場 売上高 2024年", "value": "1,234億円", "source": "統計局 年報",
             "url": "https://ex.com/a"},
            {"label": "A社 成長率 2024年", "value": "12.5%", "source": "https://ex.com/b", "url": ""}]
        assert fl.key_numbers_extras(self.ITEMS) == [
            ["国内市場 売上高 2024年", "1,234億円", "統計局 年報"],
            ["A社 成長率 2024年", "12.5%", "https://ex.com/b"]]
        assert fl.key_number_rows([{"label": "x", "value": 3, "unit": "USD million"}])[0]["value"] \
            == "3 USD million"

    def test_summary_lines_only_when_the_summary_carries_them(self, tmp_path):
        assert fl.summary_markdown_lines({"executive_summary": "x"}) == []
        coll = FigureTableCollection(charts=[_fig(tmp_path, 2, "1")])
        lines = fl.summary_markdown_lines({"key_numbers": self.ITEMS, "key_figure_id": "ch_0002"}, coll)
        text = "\n".join(lines)
        assert "### 主要な数値" in text and "| 項目 | 値 | 出典 |" in text
        assert "| 国内市場 売上高 2024年 | 1,234億円 | [統計局 年報](https://ex.com/a) |" in text
        assert "### 主要な図" in text and "**図2　指標2の推移（億円）**" in text
        assert '<a id="fig-2">' not in text           # a copy: the anchor stays in the body
        # an unknown id, or a figure without a number: no key figure
        assert "主要な図" not in "\n".join(fl.summary_markdown_lines({"key_figure_id": "zz"}, coll))


# --------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------

class TestMarkdown:

    def _md(self, tmp_path):
        coll, contents = _standard(tmp_path)
        _gen, path, locker = _render(tmp_path, _session(contents), coll, "markdown")
        base = path.read_text(encoding="utf-8")
        return coll, contents, base, _ftg().add_figures_to_markdown(base, coll), locker

    def test_inline_after_the_paragraph_and_anchor_lines(self, tmp_path):
        coll, _c, _base, md, _l = self._md(tmp_path)
        for n in (1, 2, 3):
            ref = md.index(f"この点は図{n}に示すとおりである。")
            anchor = md.index(f'<a id="fig-{n}"></a>')
            title = md.index(f"**図{n}　指標{n}の推移（億円）**")
            assert ref < anchor < title
            # nothing but the referring paragraph between the reference and the figure
            assert md[ref:anchor].count("\n\n") == 1
        # nobody names 図4: after the last paragraph of its chapter (3)
        assert md.index("## 3. 展望") < md.index("**図4　指標4") < md.index("Source Quality Summary")
        # the table keeps its chapter-end place
        assert md.index("**図3　") < md.index("**主要企業のシェア**") < md.index("## 3. 展望")
        # a web image keeps its source line
        assert "Source: [" not in md or md.count("Source: [") <= 1

    def test_appendix_before_the_references(self, tmp_path):
        _coll, _c, _base, md, _l = self._md(tmp_path)
        head = md.index("## 付録：本文で使わなかった図")
        assert md.index("**図4　") < head < md.index("## References")
        tail = md[head:md.index("## References")]
        assert tail.index("**図5　指標5") < tail.index("指標5の年次の動きを棒で示した図である。") \
            < tail.index("![指標5") < tail.index("*出所 2 件（公表）*") < tail.index("**図6　指標6")
        assert tail.count("<a id=") == 2 and md.count("<a id=") == 6
        # each number once in the whole report
        for n in range(1, 7):
            assert len(re.findall(rf"\*\*図{n}　", md)) == 1

    def test_unnumbered_collection_is_the_old_insertion(self, tmp_path):
        coll = FigureTableCollection(
            charts=[_fig(tmp_path, 1, "1", numbered=False), _fig(tmp_path, 2, "2", numbered=False)],
            tables=[TableData(table_id="t", title="表", caption="c", headers=["a"], rows=[["1"]],
                              section_id="1")])
        md = "# T\n\n## 1. 市場\n\n図1を参照。\n\n本文。\n\n## 2. 競合\n\n本文2。\n\n## References\n"
        gen = _ftg()
        old = gen.add_figures_to_markdown(md, coll)
        assert fl.add_figures_to_markdown(md, coll, legacy=gen.add_figures_to_markdown) == old
        assert fl.add_figures_to_markdown(md, coll) == old
        assert "<a id=" not in old and "付録：" not in old

    def test_markdown_passes_the_artifact_check(self, tmp_path):
        coll, contents, _base, md, locker = self._md(tmp_path)
        path = tmp_path / "with_figures.md"
        path.write_text(md, encoding="utf-8")
        res = check_artifact(build_semantic_manifest(contents, coll), path, locker)
        assert res["status"] == "pass", res

    def test_figures_move_before_their_paragraph_for_word(self, tmp_path):
        _coll, _c, _base, md, _l = self._md(tmp_path)
        moved = fl.markdown_figures_before_refs(md)
        for n in (1, 2, 3):
            assert moved.index(f"**図{n}　") < moved.index(f"この点は図{n}に示すとおりである。")
        # nobody names 図4: it stays; the appendix is not reordered
        assert moved.index("## 3. 展望") < moved.index("**図4　")
        assert moved[moved.index("## 付録："):] == md[md.index("## 付録："):]
        assert sorted(re.findall(r'<a id="fig-(\d)">', moved)) == list("123456")
        assert fl.markdown_figures_before_refs("no figures here") == "no figures here"


# --------------------------------------------------------------------------
# V1 HTML
# --------------------------------------------------------------------------

class TestV1Html:

    def test_anchors_links_inline_and_appendix(self, tmp_path):
        coll, contents = _standard(tmp_path)
        gen, path, locker = _render(tmp_path, _session(contents), coll, "html")
        page = re.sub(r"base64,[A-Za-z0-9+/=]+", "base64,X", path.read_text(encoding="utf-8"))
        # every link resolves, every figure has its anchor once
        ids = re.findall(r'<figure class="report-figure" id="(fig-\d+)"', page)
        assert sorted(ids) == [f"fig-{n}" for n in range(1, 7)]
        hrefs = set(re.findall(r'href="#(fig-\d+)"', page))
        assert hrefs == {"fig-1", "fig-2", "fig-3"} and hrefs <= set(ids)
        # inline: the figure follows the paragraph that names it
        for n in (1, 2, 3):
            ref = page.index(f'<a class="fig-ref" href="#fig-{n}">図{n}</a>に示すとおりである。')
            figure = page.index(f'id="fig-{n}"')
            assert ref < figure and page[ref:figure].count("<p>") == 0
        assert page.index("<h2>3. 展望</h2>") < page.index('id="fig-4"') < page.index('id="figure-appendix"')
        # appendix: order and content
        tail = page[page.index('<section id="figure-appendix">'):]
        assert tail.startswith('<section id="figure-appendix"><h2>付録：本文で使わなかった図</h2>')
        assert tail.index('id="fig-5"') < tail.index("図5　指標5の推移（億円）") \
            < tail.index('<p class="figure-shows">指標5の年次の動きを棒で示した図である。</p>') \
            < tail.index("<img", tail.index('id="fig-5"')) < tail.index('id="fig-6"')
        # titles and captions are not linked
        assert '<div class="figure-title">図1　指標1の推移（億円）</div>' in page
        assert gen.figures_inserted == 7                      # 6 figures + 1 table
        res = check_artifact(build_semantic_manifest(contents, coll), path, locker)
        assert res["status"] == "pass", res

    def test_the_what_it_shows_line_is_never_linked(self, tmp_path):
        chart = _fig(tmp_path, 1, "1")
        img = _fig(tmp_path, 2, "1", placement="appendix", kind=FigureType.IMAGE)
        img.title = "国内シェアと売上高の推移（各社比較）"
        img.caption = "出典: IR 資料"
        img.shows = "IR 資料に掲載の図「図1 国内シェアと売上高の推移（各社比較）」。"
        coll = FigureTableCollection(charts=[chart], figures=[img])
        _gen, path, _locker = _render(tmp_path, _session({"1": _chapter([None, 1, None])}), coll, "html")
        page = path.read_text(encoding="utf-8")
        shows = re.search(r'<p class="figure-shows">(.*?)</p>', page).group(1)
        assert "図1 国内シェア" in shows and "fig-ref" not in shows
        assert 'href="#fig-1">図1</a>に示す' in page                  # the body text still links

    def test_page_top_does_not_change_html(self, tmp_path):
        coll, contents = _standard(tmp_path)
        session = _session(contents)
        a = _render(tmp_path, session, coll, "html", "a")[1].read_text(encoding="utf-8")
        b = _render(tmp_path, session, coll, "html", "b",
                    figure_placement="page_top")[1].read_text(encoding="utf-8")
        assert a == b

    def test_a_reference_without_a_figure_stays_text(self, tmp_path):
        coll = FigureTableCollection(charts=[_fig(tmp_path, 1, "1")])
        session = _session({"1": "図1と図7を比べる。\n\n結び。"})
        page = _render(tmp_path, session, coll, "html")[1].read_text(encoding="utf-8")
        assert 'href="#fig-1">図1</a>と図7を比べる。' in page and "#fig-7" not in page


# --------------------------------------------------------------------------
# one numbering in every format
# --------------------------------------------------------------------------

class TestSameNumbersEverywhere:

    def test_md_html_pdf_docx_v2_v3_agree(self, tmp_path):
        pytest.importorskip("docx")
        _need_japanese_pdf()
        from deep_research_tool.report.v2.context import ReportContext
        from deep_research_tool.report.v2.generator import (
            ChapterContent, GenerationResult, ReportGeneratorV2)
        from deep_research_tool.report.v3.docx_generator import DocxReportGeneratorV3
        coll, contents = _standard(tmp_path)
        session = _session(contents)
        expected = {n: f"指標{n}の推移（億円）" for n in range(1, 7)}

        def numbers(text):
            flat = text.replace(" ", "").replace("\n", "")
            return {int(n): t for n, t in re.findall(r"図(\d+)[　]*(指標\d+の推移（億円）)", flat)}

        seen = {}
        md = _ftg().add_figures_to_markdown(
            _render(tmp_path, session, coll, "markdown")[1].read_text(encoding="utf-8"), coll)
        seen["md"] = numbers(md)
        for fmt in ("html", "pdf"):
            seen["v1_" + fmt] = numbers(extract_artifact_text(_render(tmp_path, session, coll, fmt)[1]))
        _g, docx_path, _l = _render(tmp_path, session, coll, "docx")
        out = _ftg().add_figures_to_docx(docx_path, coll)
        seen["v1_docx"] = numbers(extract_artifact_text(out))
        v2 = ReportGeneratorV2(llm_client=MagicMock(), language="ja")
        for fmt in ("html", "pdf", "docx"):
            seen["v2_" + fmt] = numbers(extract_artifact_text(v2.save_report(md, tmp_path / "v2", "r", fmt)))
        ctx = ReportContext(research_topic="t")
        ctx.report_title = "テスト"
        chapters = {sid: ChapterContent(section_number=sid, section_title=f"章{sid}", content=text,
                                        word_count=1) for sid, text in contents.items()}
        v3 = DocxReportGeneratorV3(llm_client=MagicMock(), language="ja")
        seen["v3_docx"] = numbers(extract_artifact_text(v3.generate_and_save(
            GenerationResult(chapters=chapters, context=ctx), tmp_path / "v3", "r",
            figure_collection=coll, include_glossary=False)))
        for name, got in seen.items():
            assert got == expected, name

    def test_numbers_with_gaps_are_printed_as_given(self, tmp_path):
        coll = FigureTableCollection(charts=[_fig(tmp_path, 2, "1"), _fig(tmp_path, 7, "1", "appendix")])
        page = _render(tmp_path, _session({"1": "図2を見る。"}), coll, "html")[1].read_text(encoding="utf-8")
        assert "図2　指標2" in page and "図7　指標7" in page and "図1　" not in page


# --------------------------------------------------------------------------
# unnumbered collections: exactly the output of the base commit
# --------------------------------------------------------------------------

def _baseline(path, name, package):
    """A module of the base commit, loaded next to the current one."""
    if name in sys.modules:
        return sys.modules[name]
    try:
        src = subprocess.run(["git", "-C", str(REPO), "show", f"{BASE_COMMIT}:deep_research_tool/{path}"],
                             capture_output=True, text=True, check=True, timeout=30).stdout
    except Exception:
        pytest.skip(f"commit {BASE_COMMIT} is not available")
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader=None))
    module.__package__ = package
    module.__file__ = path
    sys.modules[name] = module
    exec(compile(src, path, "exec"), module.__dict__)
    return module


def _counted(path):
    """Text and picture count of a PDF / Word file."""
    text = extract_artifact_text(path)
    if str(path).endswith(".pdf"):
        pymupdf = pytest.importorskip("pymupdf")
        with pymupdf.open(str(path)) as doc:
            return text, sum(len(p.get_images()) for p in doc), len(doc)
    import docx
    return text, len(docx.Document(str(path)).inline_shapes), 0


class TestUnnumberedIsUnchanged:

    def _input(self, tmp_path):
        coll = FigureTableCollection(
            charts=[_fig(tmp_path, 1, "1", numbered=False), _fig(tmp_path, 2, "2", numbered=False),
                    _fig(tmp_path, 3, "", numbered=False)],
            figures=[_fig(tmp_path, 4, "2", kind=FigureType.IMAGE, numbered=False)],
            tables=[TableData(table_id="t", title="主要企業のシェア", caption="出所: 各社",
                              headers=["企業", "シェア"], rows=[["A", "40%"]], section_id="2")])
        session = _session(
            {"1": "図1を参照する本文。\n\n次の段落 [1]", "2": "本文2 **太字** [1]"},
            {"executive_summary": "要約 図1。", "key_findings": ["発見"], "recommendations": ["提言"]})
        return coll, session

    @pytest.mark.parametrize("fmt", ["markdown", "html", "pdf", "docx"])
    def test_v1_equals_the_base_commit(self, tmp_path, fmt):
        if fmt == "pdf":
            _need_japanese_pdf()
        if fmt == "docx":
            pytest.importorskip("docx")
        old = _baseline("report/generator.py", "deep_research_tool.report._p3_base_generator",
                        "deep_research_tool.report")
        coll, session = self._input(tmp_path)
        outs = []
        for tag, cls, kw in (("old", old.ReportGenerator, {}), ("new", ReportGenerator, {}),
                             ("top", ReportGenerator, {"figure_placement": "page_top",
                                                       "figure_registry": {}})):
            gen = cls(output_dir=tmp_path / tag, language="ja", **kw)
            gen.figure_collection = coll
            path = gen.generate_report(session=session, evidence_locker=make_locker(tmp_path / tag, EV),
                                       format=ReportFormat(fmt), verification_result=None)
            outs.append((path.read_text(encoding="utf-8") if fmt in ("markdown", "html")
                         else _counted(path), gen.figures_inserted))
        assert outs[0] == outs[1] == outs[2]

    @pytest.mark.parametrize("fmt", ["html", "pdf", "docx"])
    def test_v2_equals_the_base_commit(self, tmp_path, fmt):
        if fmt == "pdf":
            _need_japanese_pdf()
        if fmt == "docx":
            pytest.importorskip("docx")
        old = _baseline("report/v2/generator.py", "deep_research_tool.report.v2._p3_base_generator",
                        "deep_research_tool.report.v2")
        from deep_research_tool.report.v2.generator import ReportGeneratorV2
        coll, _session_ = self._input(tmp_path)
        md = ("# T\n\n*Generated: 2026-01-01*\n\n## 目次\n\n- 1. 市場\n\n## 1. 市場\n\n図1を参照する本文。\n\n"
              "- 箇条\n\n1. 番号\n\n## 2. 競合\n\n本文2 *強調* **太字**\n\n---\n\n## 参考文献\n\n1. [A] x\n")
        md = _ftg().add_figures_to_markdown(md, coll)
        outs = []
        for tag, cls, kw in (("old", old.ReportGeneratorV2, {}), ("new", ReportGeneratorV2, {}),
                             ("top", ReportGeneratorV2, {"figure_placement": "page_top"})):
            gen = cls(llm_client=MagicMock(), language="ja", **kw)
            path = gen.save_report(md, tmp_path / tag, "r", format=fmt)
            outs.append(path.read_text(encoding="utf-8") if fmt == "html" else _counted(path))
        assert outs[0] == outs[1] == outs[2]
        if fmt == "html":
            assert 'id="fig-' not in outs[1] and "fig-ref" not in outs[1]

    def test_v3_word_equals_the_base_commit(self, tmp_path):
        pytest.importorskip("docx")
        old = _baseline("report/v3/docx_generator.py", "deep_research_tool.report.v3._p3_base_docx",
                        "deep_research_tool.report.v3")
        from deep_research_tool.report.v2.context import ReportContext
        from deep_research_tool.report.v2.generator import ChapterContent, GenerationResult
        from deep_research_tool.report.v3.docx_generator import DocxReportGeneratorV3
        coll, _s = self._input(tmp_path)
        outs = []
        for tag, cls, kw in (("old", old.DocxReportGeneratorV3, {}), ("new", DocxReportGeneratorV3, {}),
                             ("top", DocxReportGeneratorV3, {"figure_placement": "page_top"})):
            ctx = ReportContext(research_topic="t")
            ctx.report_title = "テスト"
            chapters = {"1": ChapterContent(section_number="1", section_title="市場",
                                            content="図1を参照する本文。\n\n- 箇条\n\n次。", word_count=1),
                        "2": ChapterContent(section_number="2", section_title="競合", content="本文2。",
                                            word_count=1)}
            gen = cls(llm_client=MagicMock(), language="ja", **kw)
            path = gen.generate_and_save(GenerationResult(chapters=chapters, context=ctx),
                                         tmp_path / tag, "r", figure_collection=coll,
                                         include_glossary=False)
            outs.append(_docx_rows(path))
            assert not getattr(gen, "layout_notes", [])
        assert outs[0] == outs[1] == outs[2]

    def test_manifest_of_an_unnumbered_collection_has_no_new_keys(self, tmp_path):
        coll, _s = self._input(tmp_path)
        for item in figure_semantics(coll):
            assert not {"number", "placement", "shows"} & set(item)
        numbered = FigureTableCollection(charts=[_fig(tmp_path, 1, "1")])
        item = figure_semantics(numbered)[0]
        assert (item["number"], item["placement"]) == ("1", "body") and item["shows"]
        before = manifest_hash(build_semantic_manifest({"1": "x"}, numbered))
        numbered.charts[0].placement = "appendix"       # a change after the freeze is seen
        assert manifest_hash(build_semantic_manifest({"1": "x"}, numbered)) != before


# --------------------------------------------------------------------------
# executive summary: key numbers and the key figure
# --------------------------------------------------------------------------

class TestSummary:

    SUMMARY = {"executive_summary": "市場は拡大している。", "key_findings": ["拡大が続く"],
               "recommendations": [], "key_numbers": TestKeyNumbers.ITEMS[:2],
               "key_figure_id": "ch_0001"}

    def _extras(self):
        return {"executive_summary": self.SUMMARY["executive_summary"],
                "key_findings": self.SUMMARY["key_findings"],
                "key_numbers": fl.key_numbers_extras(self.SUMMARY["key_numbers"])}

    @pytest.mark.parametrize("fmt", ["markdown", "html", "pdf", "docx"])
    def test_key_numbers_and_key_figure_in_every_v1_format(self, tmp_path, fmt):
        if fmt == "pdf":
            _need_japanese_pdf()
        if fmt == "docx":
            pytest.importorskip("docx")
        coll, contents = _standard(tmp_path)
        gen, path, locker = _render(tmp_path, _session(contents, dict(self.SUMMARY)), coll, fmt)
        text = extract_artifact_text(path)
        flat = re.sub(r"\s+", "", text)
        head = flat.index("主要な数値")
        assert flat.index("ExecutiveSummary") < head < flat.index("主要な図") < flat.index("1.市場規模の推移", head)
        for cell in ("国内市場売上高2024年", "1,234億円", "統計局年報", "A社成長率2024年", "12.5%"):
            # (the text read back from Word lists table cells after the paragraphs)
            assert cell in (flat if fmt == "docx" else flat[head:flat.index("主要な図")]), cell
        # the key figure: a copy under the summary, before the chapters
        block = flat[flat.index("主要な図"):flat.index("1.市場規模の推移", head)]
        assert "図1" in block and "指標1の推移（億円）" in block
        if fmt == "html":
            page = path.read_text(encoding="utf-8")
            assert '<figure class="report-figure key-figure"><div class="figure-title"><a href="#fig-1">' in page
            assert page.count('id="fig-1"') == 1
            assert '<td><a href="https://ex.com/a">統計局 年報</a></td>' in page
        if fmt in ("pdf", "html"):
            assert gen.figures_inserted == 7              # the copy is not counted
        final = path
        if fmt == "markdown":
            final = tmp_path / "final.md"
            final.write_text(_ftg().add_figures_to_markdown(text, coll), encoding="utf-8")
        elif fmt == "docx":
            final = _ftg().add_figures_to_docx(path, coll)
        manifest = build_semantic_manifest(contents, coll, extras=self._extras())
        res = check_artifact(manifest, final, locker)
        assert res["status"] == "pass", res

    @pytest.mark.parametrize("fmt", ["markdown", "html"])
    def test_nothing_when_the_summary_has_none(self, tmp_path, fmt):
        coll, contents = _standard(tmp_path)
        summary = {"executive_summary": "要約。", "key_findings": ["a"], "recommendations": []}
        text = _render(tmp_path, _session(contents, summary), coll, fmt)[1].read_text(encoding="utf-8")
        assert "主要な数値" not in text and "主要な図" not in text and "key-numbers" not in text


# --------------------------------------------------------------------------
# V1 PDF: inline and page_top
# --------------------------------------------------------------------------

def _page_top_case(tmp_path, refs_by_chapter, figures, name="pt", **kw):
    contents = {sid: _chapter(refs) for sid, refs in refs_by_chapter.items()}
    coll = FigureTableCollection(charts=figures)
    session = _session(contents)
    gen, path, locker = _render(tmp_path, session, coll, "pdf", name, figure_placement="page_top", **kw)
    assert gen.pdf_figures_dropped is None
    return gen, path, locker, contents, coll, session


def _assert_page_top(pages, numbers, max_gap=1):
    """Every figure once, its title in the block of figures at the top of
    its page, the paragraph that refers to it on the same page or at most
    ``max_gap`` pages before."""
    found = _figure_pages(pages)
    assert sorted(found) == sorted(numbers)
    for n in numbers:
        assert len(found[n]) == 1, f"図{n} printed {len(found[n])} times"
        page, y = found[n][0]
        height, blocks, _images = pages[page]
        titles = [by for by, text in blocks if _TITLE.match(text)]
        # the first thing on the page is a figure title, in the top band
        assert blocks[0][0] == min(titles) and min(titles) < 0.2 * height
        # no body text or heading above any figure title of the page
        body = [by for by, text in blocks if _is_body(text) or re.match(r"^\d\. \S", text)]
        assert not body or max(titles) < min(body), f"text above 図{n} on page {page + 1}"
        ref = _ref_page(pages, n)
        if ref is not None:
            assert 0 <= page - ref <= max_gap, f"図{n}: page {page + 1}, referred on page {ref + 1}"
    return found


class TestV1Pdf:

    def test_inline_after_the_paragraph_and_appendix(self, tmp_path):
        _need_japanese_pdf()
        coll, contents = _standard(tmp_path)
        gen, path, locker = _render(tmp_path, _session(contents), coll, "pdf")
        flat = re.sub(r"\s+", "", extract_artifact_text(path))
        for n in (1, 2, 3):
            ref = flat.index(f"この点は図{n}に示すとおりである。")
            title = flat.index(f"図{n}指標{n}の推移（億円）")
            nxt = flat.index(FILLER, ref + 20 + len(FILLER) * 10)       # the paragraph after it
            assert ref < title < nxt
        head = flat.index("付録：本文で使わなかった図")
        assert flat.index("図4指標4") < head < flat.index("図5指標5", head) \
            < flat.index("指標5の年次の動きを棒で示した図である。", head) < flat.index("図6指標6", head)
        assert gen.figures_inserted == 7
        res = check_artifact(build_semantic_manifest(contents, coll), path, locker)
        assert res["status"] == "pass", res

    def test_page_top_without_figures_is_the_plain_pdf(self, tmp_path):
        _need_japanese_pdf()
        session = _session({"1": _chapter([None, None, None])})
        coll = FigureTableCollection()
        a = _counted(_render(tmp_path, session, coll, "pdf", "a")[1])
        b = _counted(_render(tmp_path, session, coll, "pdf", "b", figure_placement="page_top")[1])
        assert a == b

    def test_page_top_one_figure_full_width(self, tmp_path):
        _need_japanese_pdf()
        gen, path, locker, contents, coll, session = _page_top_case(
            tmp_path, {"1": [None, None, 1, None, None, None]}, [_fig(tmp_path, 1, "1")])
        pages = _pdf_layout(path)
        found = _assert_page_top(pages, [1])
        page = found[1][0][0]
        assert len(pages[page][2]) == 1
        inline_pages = len(_pdf_layout(_render(tmp_path, session, coll, "pdf", "inline")[1]))
        assert len(pages) <= inline_pages + 1
        assert gen.figures_inserted == 1
        res = check_artifact(build_semantic_manifest(contents, coll), path, locker)
        assert res["status"] == "pass", res

    def test_page_top_two_figures_side_by_side(self, tmp_path):
        _need_japanese_pdf()
        pymupdf = pytest.importorskip("pymupdf")
        _gen, path, _l, _c, _coll, _s = _page_top_case(
            tmp_path, {"1": [None, None, [1, 2], None, None, None]},
            [_fig(tmp_path, 1, "1"), _fig(tmp_path, 2, "1")])
        pages = _pdf_layout(path)
        found = _assert_page_top(pages, [1, 2])
        assert found[1][0][0] == found[2][0][0]                    # one page
        assert abs(found[1][0][1] - found[2][0][1]) < 2            # one row
        with pymupdf.open(str(path)) as doc:
            page = doc[found[1][0][0]]
            boxes = sorted(info["bbox"] for info in page.get_image_info())
            width = page.rect.width
        assert len(boxes) == 2
        (ax0, _ay0, ax1, _ay1), (bx0, _by0, bx1, _by1) = boxes
        assert ax1 <= bx0                                           # side by side
        assert abs((ax1 - ax0) - (bx1 - bx0)) < 1                   # uniform width
        assert (ax1 - ax0) < 0.5 * width                            # half width each

    def test_page_top_five_figures_none_lost(self, tmp_path):
        _need_japanese_pdf()
        figures = [_fig(tmp_path, n, "1" if n <= 3 else "2") for n in range(1, 6)]
        gen, path, locker, contents, coll, session = _page_top_case(
            tmp_path, {"1": [None, 1, None, None, 2, None, 3, None], "2": [None, 4, None, None, 5, None]},
            figures)
        pages = _pdf_layout(path)
        _assert_page_top(pages, [1, 2, 3, 4, 5])
        assert sum(len(images) for _h, _b, images in pages) == 5
        inline_pages = len(_pdf_layout(_render(tmp_path, session, coll, "pdf", "inline")[1]))
        assert len(pages) <= inline_pages + 2
        assert gen.figures_inserted == 5
        res = check_artifact(build_semantic_manifest(contents, coll), path, locker)
        assert res["status"] == "pass", res

    def test_page_top_five_figures_named_in_one_paragraph(self, tmp_path):
        _need_japanese_pdf()
        figures = [_fig(tmp_path, n, "1") for n in range(1, 6)]
        _gen, path, _l, _c, _coll, _s = _page_top_case(
            tmp_path, {"1": [None, [1, 2, 3, 4, 5], None, None, None, None, None, None]}, figures)
        pages = _pdf_layout(path)
        # more figures than one page top holds: the rest go to the next page top
        found = _assert_page_top(pages, [1, 2, 3, 4, 5], max_gap=2)
        order = [found[n][0] for n in range(1, 6)]
        assert [p for p, _y in order] == sorted(p for p, _y in order)
        assert max(sum(1 for p, _y in order if p == q) for q in {p for p, _y in order}) <= 4

    def test_page_top_tall_figure_is_fitted(self, tmp_path):
        _need_japanese_pdf()
        tall = _fig(tmp_path, 1, "1", w=400, h=1600)                # far taller than half a page
        _gen, path, _l, _c, _coll, _s = _page_top_case(
            tmp_path, {"1": [None, None, 1, None, None, None]}, [tall])
        pages = _pdf_layout(path)
        found = _assert_page_top(pages, [1])
        height, blocks, images = pages[found[1][0][0]]
        assert len(images) == 1 and images[0] <= 0.5 * height
        # text still follows the figure on that page
        assert any(_is_body(text) for _y, text in blocks)

    def test_page_top_figure_of_the_last_paragraph_is_flushed(self, tmp_path):
        _need_japanese_pdf()
        _gen, path, _l, _c, _coll, _s = _page_top_case(
            tmp_path, {"1": [None, None, None, None, None, 1]}, [_fig(tmp_path, 1, "1")])
        pages = _pdf_layout(path)
        found = _assert_page_top(pages, [1])
        assert found[1][0][0] <= len(pages) - 1

    def test_page_top_same_page_when_the_paragraph_fits_below(self, tmp_path):
        _need_japanese_pdf()
        # short paragraphs: the one that names 図1 starts a later page with
        # room for the figure above it
        refs = [None] * 9 + [1] + [None] * 3
        contents = {"1": "\n\n".join(
            ("この点は図1に示すとおりである。" if r else "") + FILLER * 6 for r in refs)}
        coll = FigureTableCollection(charts=[_fig(tmp_path, 1, "1")])
        _gen, path, _l = _render(tmp_path, _session(contents), coll, "pdf",
                                 figure_placement="page_top")
        pages = _pdf_layout(path)
        found = _assert_page_top(pages, [1])
        assert found[1][0][0] in (_ref_page(pages, 1), _ref_page(pages, 1) + 1)

    def test_page_top_keeps_tables_and_the_appendix(self, tmp_path):
        _need_japanese_pdf()
        coll, contents = _standard(tmp_path)
        gen, path, locker = _render(tmp_path, _session(contents), coll, "pdf",
                                    figure_placement="page_top")
        pages = _pdf_layout(path)
        found = _figure_pages(pages)
        assert sorted(found) == [1, 2, 3, 4, 5, 6] and all(len(v) == 1 for v in found.values())
        flat = re.sub(r"\s+", "", extract_artifact_text(path))
        assert "主要企業のシェア" in flat
        head = flat.index("付録：本文で使わなかった図")
        assert head < flat.index("図5指標5", head) < flat.index("図6指標6", head)
        assert gen.figures_inserted == 7 and gen.pdf_figures_dropped is None
        res = check_artifact(build_semantic_manifest(contents, coll), path, locker)
        assert res["status"] == "pass", res


# --------------------------------------------------------------------------
# V2 (rendered from the Markdown)
# --------------------------------------------------------------------------

class TestV2:

    def _md(self, tmp_path):
        coll, contents = _standard(tmp_path)
        lines = ["# テストレポート", "", "## 目次", "", "- 1. 市場規模の推移", ""]
        for sid, title in (("1", "市場規模の推移"), ("2", "競合"), ("3", "展望")):
            lines += [f"## {sid}. {title}", "", contents[sid].replace(" [1]", ""), ""]
        lines += ["---", "", "## 参考文献", "", "1. [A] x", ""]
        return coll, contents, _ftg().add_figures_to_markdown("\n".join(lines), coll)

    def test_html_anchors_and_links(self, tmp_path):
        from deep_research_tool.report.v2.generator import ReportGeneratorV2
        _coll, _c, md = self._md(tmp_path)
        gen = ReportGeneratorV2(llm_client=MagicMock(), language="ja")
        page = gen.save_report(md, tmp_path / "v2", "r", format="html").read_text(encoding="utf-8")
        ids = re.findall(r'<p id="(fig-\d+)" class="figure-title">', page)
        assert sorted(ids) == [f"fig-{n}" for n in range(1, 7)]
        hrefs = set(re.findall(r'href="#(fig-\d+)"', page))
        assert hrefs == {"fig-1", "fig-2", "fig-3"}
        for n in (1, 2, 3):
            assert page.index(f'href="#fig-{n}">図{n}</a>に示す') < page.index(f'<p id="fig-{n}"')
        assert '<p id="fig-1" class="figure-title"><strong>図1　指標1の推移（億円）</strong></p>' in page
        assert '<a id="fig-' not in page                       # the anchor line is not text
        assert '<p class="figure-caption"><em>出所 2 件（公表）</em></p>' in page
        assert "<h2>付録：本文で使わなかった図</h2>" in page

    def test_pdf_page_top(self, tmp_path):
        _need_japanese_pdf()
        from deep_research_tool.report.v2.generator import ReportGeneratorV2
        _coll, _c, md = self._md(tmp_path)
        inline = ReportGeneratorV2(llm_client=MagicMock(), language="ja")
        inline_path = inline.save_report(md, tmp_path / "v2i", "r", format="pdf")
        assert inline_path.suffix == ".pdf" and inline.pdf_images_embedded == 6
        assert '<aid=' not in re.sub(r"\s+", "", extract_artifact_text(inline_path))
        gen = ReportGeneratorV2(llm_client=MagicMock(), language="ja", figure_placement="page_top")
        path = gen.save_report(md, tmp_path / "v2", "r", format="pdf")
        assert path.suffix == ".pdf" and gen.pdf_figures_dropped is None
        assert gen.pdf_images_embedded == 6 and gen.pdf_figures_on_top == 4
        pages = _pdf_layout(path)
        found = _figure_pages(pages)
        assert sorted(found) == [1, 2, 3, 4, 5, 6] and all(len(v) == 1 for v in found.values())
        for n in (1, 2, 3, 4):                                 # body figures: top of a page
            page, y = found[n][0]
            height, blocks, _im = pages[page]
            body = [by for by, text in blocks if _is_body(text)]
            assert y < 0.2 * height or not body or y < min(body)
            ref = _ref_page(pages, n)
            if ref is not None:
                assert 0 <= page - ref <= 1
        # appendix figures stay under the appendix heading
        flat = re.sub(r"\s+", "", extract_artifact_text(path))
        head = flat.index("付録：本文で使わなかった図")
        assert head < flat.index("図5指標5", head) < flat.index("図6指標6", head)

    def test_pdf_page_top_moves_a_web_images_source_line_with_it(self, tmp_path):
        _need_japanese_pdf()
        from deep_research_tool.report.v2.generator import ReportGeneratorV2
        img = _fig(tmp_path, 1, "1", kind=FigureType.IMAGE)
        img.source_url, img.source_title = "https://ir.example.co.jp/ir/library/", "IR資料ページ"
        coll = FigureTableCollection(figures=[img])
        lines = ["# テストレポート", "", "## 1. 市場規模の推移", "",
                 _chapter([None, None, 1, None, None, None, None]), "", "## 参考文献", "", "1. x", ""]
        md = _ftg().add_figures_to_markdown("\n".join(lines), coll)
        assert "Source: [IR資料ページ](https://ir.example.co.jp/ir/library/)" in md
        gen = ReportGeneratorV2(llm_client=MagicMock(), language="ja", figure_placement="page_top")
        pages = _pdf_layout(gen.save_report(md, tmp_path / "v2", "r", format="pdf"))
        assert gen.pdf_figures_on_top == 1
        found = _figure_pages(pages)
        (page, y), = found[1]
        _h, blocks, _im = pages[page]
        source = [(i, by) for i, (_h2, bl, _i2) in enumerate(pages) for by, t in bl if t.startswith("Source:")]
        # one source line, under the figure at the top of its page
        assert len(source) == 1 and source[0][0] == page and source[0][1] > y
        body = [by for by, text in blocks if _is_body(text)]
        assert not body or source[0][1] < min(body)

    def test_word_from_markdown(self, tmp_path):
        pytest.importorskip("docx")
        from deep_research_tool.report.v2.generator import ReportGeneratorV2
        _coll, _c, md = self._md(tmp_path)
        gen = ReportGeneratorV2(llm_client=MagicMock(), language="ja")
        texts = [t for _k, t, _p in _docx_rows(gen.save_report(md, tmp_path / "a", "r", format="docx"))]
        assert not any("<a id" in t for t in texts) and gen.layout_notes == []
        assert texts.index("図1　指標1の推移（億円）") > next(
            i for i, t in enumerate(texts) if t.startswith("この点は図1"))
        top = ReportGeneratorV2(llm_client=MagicMock(), language="ja", figure_placement="page_top")
        texts = [t for _k, t, _p in _docx_rows(top.save_report(md, tmp_path / "b", "r", format="docx"))]
        assert texts.index("図1　指標1の推移（億円）") < next(
            i for i, t in enumerate(texts) if t.startswith("この点は図1"))
        assert top.layout_notes == [fl.WORD_PAGE_TOP_NOTE["ja"]]


# --------------------------------------------------------------------------
# Word: V3 and the insertion into a saved report
# --------------------------------------------------------------------------

def _v3(tmp_path, coll, contents, name="v3", **kw):
    from deep_research_tool.report.v2.context import ReportContext
    from deep_research_tool.report.v2.generator import ChapterContent, GenerationResult
    from deep_research_tool.report.v3.docx_generator import DocxReportGeneratorV3
    ctx = ReportContext(research_topic="t")
    ctx.report_title = "テスト"
    titles = {"1": "市場規模の推移", "2": "競合", "3": "展望"}
    chapters = {sid: ChapterContent(section_number=sid, section_title=titles[sid], content=text,
                                    word_count=1) for sid, text in contents.items()}
    gen = DocxReportGeneratorV3(llm_client=MagicMock(), language="ja", **kw)
    path = gen.generate_and_save(GenerationResult(chapters=chapters, context=ctx), tmp_path / name,
                                 "r", figure_collection=coll, include_glossary=False)
    return gen, path


class TestWord:

    def test_v3_inline_after_the_paragraph_and_appendix(self, tmp_path):
        pytest.importorskip("docx")
        coll, contents = _standard(tmp_path)
        gen, path = _v3(tmp_path, coll, contents)
        rows = _docx_rows(path)
        texts = [t for _k, t, _p in rows]
        for n in (1, 2, 3):
            ref = next(i for i, t in enumerate(texts) if t.startswith(f"この点は図{n}"))
            assert texts[ref + 1] == f"図{n}　指標{n}の推移（億円）" and rows[ref + 2][2] == 1
        chapter3 = len(texts) - 1 - texts[::-1].index("3. 展望")
        appendix = texts.index("付録：本文で使わなかった図")
        assert chapter3 < texts.index("図4　指標4の推移（億円）") < appendix
        assert texts.index("図3　指標3の推移（億円）") < texts.index("主要企業のシェア") < chapter3
        assert texts[appendix + 1] == "図5　指標5の推移（億円）"
        assert texts[appendix + 2] == "指標5の年次の動きを棒で示した図である。" and rows[appendix + 3][2] == 1
        assert texts.index("図6　指標6の推移（億円）") > appendix
        assert sum(p for _k, _t, p in rows) == 6 and gen.layout_notes == []
        res = check_artifact(build_semantic_manifest(contents, coll), path)
        assert res["status"] == "pass", res

    def test_v3_page_top_falls_back_to_before_the_paragraph(self, tmp_path):
        pytest.importorskip("docx")
        coll, contents = _standard(tmp_path)
        gen, path = _v3(tmp_path, coll, contents, figure_placement="page_top")
        rows = _docx_rows(path)
        texts = [t for _k, t, _p in rows]
        for n in (1, 2, 3):
            ref = next(i for i, t in enumerate(texts) if t.startswith(f"この点は図{n}"))
            title = texts.index(f"図{n}　指標{n}の推移（億円）")
            assert title < ref and ref - title <= 3            # title, image, caption, paragraph
        assert gen.layout_notes == ["Word では図をページ上部に固定できないため、参照する段落の直前に置いています"]
        # the document itself claims nothing about page tops
        assert not any("ページ上部" in t for t in texts)
        assert sum(p for _k, _t, p in rows) == 6

    def test_v3_page_top_two_figures_in_a_two_column_table(self, tmp_path):
        docx = pytest.importorskip("docx")
        coll = FigureTableCollection(charts=[_fig(tmp_path, 1, "1"), _fig(tmp_path, 2, "1"),
                                             _fig(tmp_path, 3, "1")])
        contents = {"1": "前置き。\n\n図1と図2を比べる。\n\n図3は単独で見る。\n\n結び。"}
        gen, path = _v3(tmp_path, coll, contents, figure_placement="page_top")
        rows = _docx_rows(path)
        kinds = [(k, t[:8], p) for k, t, p in rows]
        ref = next(i for i, (_k, t, _p) in enumerate(rows) if t.startswith("図1と図2を比べる"))
        table = max(i for i in range(ref) if rows[i][0] == "tbl")
        assert rows[table][2] == 2 and ref - table <= 2, kinds
        doc = docx.Document(str(path))
        cells = doc.tables[0].rows[0].cells
        assert len(cells) == 2
        assert cells[0].paragraphs[0].text == "図1　指標1の推移（億円）"
        assert cells[1].paragraphs[0].text == "図2　指標2の推移（億円）"
        widths = [shape.width for shape in doc.inline_shapes]
        assert widths[0] == widths[1] and widths[0] < widths[2]        # half width, then full
        # the single figure: a plain block before its paragraph
        single = next(i for i, (_k, t, _p) in enumerate(rows) if t.startswith("図3は単独で見る"))
        assert rows[single - 3][1] == "図3　指標3の推移（億円）" and rows[single - 2][2] == 1
        assert gen.layout_notes

    def test_insertion_into_a_saved_v1_report(self, tmp_path):
        pytest.importorskip("docx")
        coll, contents = _standard(tmp_path)
        _gen, path, locker = _render(tmp_path, _session(contents), coll, "docx")
        notes = []
        out = fl.add_figures_to_docx(path, coll, language="ja", figure_placement="inline",
                                     legacy=_ftg().add_figures_to_docx, notes=notes)
        rows = _docx_rows(out)
        texts = [t for _k, t, _p in rows]
        for n in (1, 2, 3):
            ref = next(i for i, t in enumerate(texts) if t.startswith(f"この点は図{n}"))
            assert texts[ref + 1] == f"図{n}　指標{n}の推移（億円）"
        assert texts.index("付録：本文で使わなかった図") < texts.index("References")
        assert "主要企業のシェア" in texts and notes == []
        assert sum(p for _k, _t, p in rows) == 6
        res = check_artifact(build_semantic_manifest(contents, coll), out, locker)
        assert res["status"] == "pass", res
        # the hook of FigureTableGenerator gives the same document
        assert _docx_rows(_ftg().add_figures_to_docx(path, coll, tmp_path / "hook.docx")) == rows
        # page_top: before the paragraph, and the note for the run
        out = fl.add_figures_to_docx(path, coll, figure_placement="page_top",
                                     output_path=tmp_path / "top.docx",
                                     legacy=_ftg().add_figures_to_docx, notes=notes)
        texts = [t for _k, t, _p in _docx_rows(out)]
        assert texts.index("図1　指標1の推移（億円）") < next(
            i for i, t in enumerate(texts) if t.startswith("この点は図1"))
        assert notes == [fl.word_page_top_note("ja")]
