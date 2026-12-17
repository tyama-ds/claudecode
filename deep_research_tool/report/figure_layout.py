"""
Figure layout - one numbering and one placement rule for every report format.

A figure-first plan gives each figure (chart or web image) a global number
(図N), a placement ("body" | "appendix") and an anchor ("fig-N"). They are
carried on the Figure itself (``number`` / ``placement`` / ``anchor`` /
``plan_id``, optional ``shows``) and / or in a registry
``{id: {"number", "placement", "section", "anchor"}}``
(figures/figure_registry.json); the registry wins.

Everything here is driven by those values. A collection in which no figure
has a number is not touched by this module: the renderers keep the
numbering and the chapter-end placement they always had.

What the module owns:

- numbering: ``number_of`` (0 = no registry number);
- placement: ``plan_placement`` / ``place_inline`` put each body figure
  right after the first paragraph that names 図N (else after the last
  paragraph of its chapter);
- ``link_refs_html``: 図N in HTML body text becomes a link to #fig-N;
- the appendix 「付録：本文で使わなかった図」 and the executive summary's
  key numbers, as data the renderers print;
- Markdown and Word insertion for numbered collections
  (``add_figures_to_markdown`` / ``add_figures_to_docx``);
- the PDF "figures at the top of the page" machinery
  (``page_top_doc_class``).

figure_table_generator is imported inside functions only (it may import
this module).
"""

import html as _html
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# constants (user-facing text)
# ---------------------------------------------------------------------------

PLACEMENTS = ("inline", "page_top")

#: heading of the back-matter section that lists the figures not used in
#: the body (it starts with 付録 / Appendix: a back-matter heading for
#: figure_table_generator.BACK_MATTER_RE)
APPENDIX_HEADING = {"ja": "付録：本文で使わなかった図",
                    "en": "Appendix: Figures not used in the text"}
KEY_NUMBERS_HEADING = {"ja": "主要な数値", "en": "Key Numbers"}
KEY_NUMBERS_COLUMNS = {"ja": ("項目", "値", "出典"), "en": ("Item", "Value", "Source")}
KEY_FIGURE_HEADING = {"ja": "主要な図", "en": "Key Figure"}
SOURCE_LABEL = {"ja": "出典: ", "en": "Source: "}
#: what a Word report says / what the run's notes say when page_top was asked
WORD_PAGE_TOP_NOTE = {
    "ja": "Word では図をページ上部に固定できないため、参照する段落の直前に置いています",
    "en": "Word cannot pin a figure to the top of a page; each figure is placed "
          "right before the paragraph that refers to it",
}

# 図N / 図 N / 図１２ (and Figure N / Fig. N in an English report)
FIG_REF_RE = re.compile(r"(?:図|\bFigure|\bFig\.)[ \t　]*([0-9０-９]+)")
# the anchor line written above a numbered figure in Markdown
MD_ANCHOR_RE = re.compile(r'^\s*<a id="(fig-\d+)"></a>\s*$')
_MD_FIG_TITLE_RE = re.compile(r"^\*\*(?:図\s*\d+|Figure \d+\.?)(?:[\s　].*)?\*\*$")
_MD_IMAGE_RE = re.compile(r"^!\[(.*)\]\((.+)\)$")
_MD_RULE_RE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")
_MD_REFERENCES_RE = re.compile(
    r"^\s*#{1,6}\s+(?:参考文献|引用文献|References|Sources|Bibliography)\s*$", re.I)


def _lang(language: str) -> str:
    return "ja" if language == "ja" else "en"


def normalize_placement(value) -> str:
    """'inline' unless the value is exactly 'page_top'."""
    return "page_top" if str(value or "").strip().lower() == "page_top" else "inline"


def word_page_top_note(language: str = "ja") -> str:
    return WORD_PAGE_TOP_NOTE[_lang(language)]


def appendix_heading(language: str = "ja") -> str:
    return APPENDIX_HEADING[_lang(language)]


# ---------------------------------------------------------------------------
# registry access
# ---------------------------------------------------------------------------

def figure_key(fig) -> str:
    """The id a registry knows the figure by (plan id, else figure id)."""
    for name in ("plan_id", "id", "figure_id"):
        value = getattr(fig, name, None)
        if value:
            return str(value)
    return ""


def _entry(fig, registry) -> Dict[str, Any]:
    if not registry:
        return {}
    for name in ("plan_id", "id", "figure_id"):
        value = getattr(fig, name, None)
        if value and str(value) in registry:
            entry = registry[str(value)]
            return entry if isinstance(entry, dict) else {"number": entry}
    return {}


def _as_number(value) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return 0
    return number if number > 0 else 0


def number_of(fig, registry=None) -> int:
    """The figure's global number (図N); 0 when it has none (the renderer
    then numbers it the way it always did)."""
    number = _as_number(_entry(fig, registry).get("number"))
    return number or _as_number(getattr(fig, "number", None))


def placement_of(fig, registry=None) -> str:
    """'body' or 'appendix' ('body' when nothing says otherwise)."""
    value = _entry(fig, registry).get("placement") or getattr(fig, "placement", None)
    return "appendix" if str(value or "").strip().lower() == "appendix" else "body"


def anchor_of(fig, registry=None) -> str:
    """The HTML anchor of a numbered figure ('fig-N'), '' without a number."""
    number = number_of(fig, registry)
    if not number:
        return ""
    value = _entry(fig, registry).get("anchor") or getattr(fig, "anchor", None)
    value = str(value or "")
    return value if re.fullmatch(r"[A-Za-z][\w\-]*", value) else f"fig-{number}"


def shows_of(fig) -> str:
    """The one-line 'what it shows' of a figure ('' when it has none)."""
    return " ".join(str(getattr(fig, "shows", None) or "").split())


def all_figures(collection) -> list:
    """Web images, then charts (tables are not figures)."""
    if collection is None:
        return []
    if isinstance(collection, (list, tuple)):
        return list(collection)
    return list(getattr(collection, "figures", None) or []) + \
        list(getattr(collection, "charts", None) or [])


def has_numbers(collection, registry=None) -> bool:
    """True when at least one figure has a registry number: the layout of
    this module applies. False for every collection made without a plan."""
    return any(number_of(f, registry) for f in all_figures(collection))


def numbered_figures(collection, registry=None) -> list:
    figs = [f for f in all_figures(collection) if number_of(f, registry)]
    return sorted(figs, key=lambda f: number_of(f, registry))


def body_figures(collection, registry=None, section_id: Optional[str] = None) -> list:
    """Numbered figures placed in the body, by number."""
    return [f for f in numbered_figures(collection, registry)
            if placement_of(f, registry) == "body"
            and (section_id is None or str(getattr(f, "section_id", "") or "") == str(section_id))]


def appendix_figures(collection, registry=None) -> list:
    """Numbered figures listed in the appendix, by number."""
    return [f for f in numbered_figures(collection, registry)
            if placement_of(f, registry) == "appendix"]


def iter_figures(collection, registry=None) -> Iterator[Any]:
    """Numbered figures in report order: body by number, then appendix."""
    yield from body_figures(collection, registry)
    yield from appendix_figures(collection, registry)


def figures_by_chapter(collection, registry=None) -> List[Tuple[str, list]]:
    """[(section id, [body figures by number])], chapters in the order of
    their first figure, then ('', [appendix figures])."""
    order: List[str] = []
    groups: Dict[str, list] = {}
    for fig in body_figures(collection, registry):
        sid = str(getattr(fig, "section_id", "") or "")
        if sid not in groups:
            groups[sid] = []
            order.append(sid)
        groups[sid].append(fig)
    out = [(sid, groups[sid]) for sid in order]
    rest = appendix_figures(collection, registry)
    if rest:
        out.append(("", rest))
    return out


def without_numbered(collection, registry=None):
    """The collection without its numbered figures (tables and unnumbered
    figures: what the renderers' own chapter-end insertion still handles)."""
    from .figure_table_generator import FigureTableCollection
    return FigureTableCollection(
        figures=[f for f in (getattr(collection, "figures", None) or [])
                 if not number_of(f, registry)],
        tables=list(getattr(collection, "tables", None) or []),
        charts=[c for c in (getattr(collection, "charts", None) or [])
                if not number_of(c, registry)])


def find_figure(collection, key, registry=None):
    """The figure a registry id / figure id / number names, else None."""
    if key in (None, ""):
        return None
    figs = all_figures(collection)
    for fig in figs:
        if str(key) in (str(getattr(fig, "plan_id", None) or ""),
                        str(getattr(fig, "id", None) or ""),
                        str(getattr(fig, "figure_id", None) or "")):
            return fig
    number = _as_number(key) if not isinstance(key, str) or key.isdigit() else 0
    if number:
        for fig in figs:
            if number_of(fig, registry) == number:
                return fig
    return None


def caption_text(fig, registry=None, language: str = "ja", number: Optional[int] = None) -> str:
    """「図N　タイトル」 ('Figure N. Title') for a numbered figure."""
    from .figure_table_generator import figure_heading
    return figure_heading(number or number_of(fig, registry), getattr(fig, "title", ""), language)


def image_file(fig) -> Optional[Path]:
    """The figure's image file when it exists."""
    path = getattr(fig, "image_path", None)
    if not path:
        return None
    path = Path(path)
    try:
        return path if path.is_file() else None
    except OSError:
        return None


def source_line(fig, language: str = "ja", caption_lines: Sequence[str] = ()) -> str:
    """'出典: title（url）' of a figure that names its source outside its
    caption ('' when the caption already says it, or there is none)."""
    title = " ".join(str(getattr(fig, "source_title", None) or "").split())
    url = str(getattr(fig, "source_url", None) or "").strip()
    caption = " ".join(caption_lines)
    parts = [p for p in (title, url) if p and p not in caption]
    if not parts:
        return ""
    label = SOURCE_LABEL[_lang(language)]
    if len(parts) == 2:
        return f"{label}{parts[0]}（{parts[1]}）" if _lang(language) == "ja" \
            else f"{label}{parts[0]} ({parts[1]})"
    return label + parts[0]


def appendix_entries(collection, registry=None, language: str = "ja",
                     extra: Sequence[Any] = ()) -> List[Dict[str, Any]]:
    """What the appendix prints for each figure, in number order:
    {"fig", "number", "anchor", "heading", "shows", "path", "caption"
    (lines), "source"}. ``extra`` are body figures that found no chapter
    in the report (they are listed here instead of being dropped)."""
    from .figure_table_generator import figure_caption_lines
    figs = list(appendix_figures(collection, registry))
    seen = {id(f) for f in figs}
    figs += [f for f in extra if id(f) not in seen]
    figs.sort(key=lambda f: number_of(f, registry))
    out = []
    for fig in figs:
        lines = figure_caption_lines(fig)
        shows = shows_of(fig)
        if shows and shows in " ".join(" ".join(lines).split()):
            shows = ""                  # the caption already says it
        out.append({
            "fig": fig, "number": number_of(fig, registry),
            "anchor": anchor_of(fig, registry),
            "heading": caption_text(fig, registry, language),
            "shows": shows, "path": image_file(fig),
            "caption": lines, "source": source_line(fig, language, lines),
        })
    return out


# ---------------------------------------------------------------------------
# references in text and placement
# ---------------------------------------------------------------------------

def refs_in(text) -> List[int]:
    """The figure numbers a text names (図3, 図 3, 図１２), in order."""
    out: List[int] = []
    for m in FIG_REF_RE.finditer(str(text or "")):
        try:
            number = int(unicodedata.normalize("NFKC", m.group(1)))
        except ValueError:
            continue
        if number > 0 and number not in out:
            out.append(number)
    return out


class Placement:
    """Where each body figure goes.

    ``after[(section id, i)]``: figures placed at paragraph ``i`` of that
    chapter (after it; before it for the Word page-top fallback);
    ``tail[section id]``: figures of a chapter that has no paragraph;
    ``orphans``: figures whose chapter is not in the report."""

    def __init__(self):
        self.after: Dict[Tuple[str, int], list] = {}
        self.tail: Dict[str, list] = {}
        self.orphans: list = []
        self.referred: Dict[int, bool] = {}

    def at(self, sid, index) -> list:
        return self.after.get((str(sid), index), [])


def plan_placement(chapters: Sequence[Tuple[str, Sequence[str]]], figures,
                   registry=None) -> Placement:
    """Place the body figures of ``figures`` in ``chapters``
    ([(section id, [paragraph texts])], report order).

    A figure goes to the first paragraph that names its number: in its own
    chapter, else in a sub-chapter of it, else anywhere in the report.
    Without such a paragraph it goes after the last paragraph of its own
    chapter. Several figures at one paragraph keep their number order."""
    placement = Placement()
    chapters = [(str(sid), list(paras)) for sid, paras in chapters]
    refs = {(sid, i): refs_in(text) for sid, paras in chapters for i, text in enumerate(paras)}
    known = {sid for sid, _ in chapters}
    last = {}
    for sid, paras in chapters:
        if paras and sid not in last:
            last[sid] = len(paras) - 1

    def first(number, accept) -> Optional[Tuple[str, int]]:
        for sid, paras in chapters:
            if not accept(sid):
                continue
            for i in range(len(paras)):
                if number in refs[(sid, i)]:
                    return sid, i
        return None

    for fig in body_figures(figures, registry):
        number = number_of(fig, registry)
        own = str(getattr(fig, "section_id", "") or "")
        spot = (first(number, lambda s: s == own)
                or first(number, lambda s: s.startswith(own + ".") if own else False)
                or first(number, lambda s: True))
        placement.referred[number] = spot is not None
        if spot is None and own in last:
            spot = (own, last[own])
        if spot is not None:
            placement.after.setdefault(spot, []).append(fig)
        elif own in known:
            placement.tail.setdefault(own, []).append(fig)
        else:
            placement.orphans.append(fig)
    return placement


_PARAGRAPH_KINDS = ("para", "p", "paragraph", "text", "bullet")


def _block_text(block) -> Optional[str]:
    """Text of a block that is a paragraph, None for anything else."""
    if isinstance(block, str):
        return block
    if isinstance(block, (tuple, list)) and len(block) == 2 and block[0] in _PARAGRAPH_KINDS:
        payload = block[1]
        if isinstance(payload, str):
            return payload
        if isinstance(payload, (list, tuple)):
            return "\n".join(str(p) for p in payload)
    return None


def place_inline(blocks, figures, registry=None, *, text_of: Optional[Callable] = None,
                 make: Optional[Callable] = None, before: bool = False) -> list:
    """One chapter's blocks with its body figures placed: each figure right
    after the first paragraph that names 図N; without one, after the
    chapter's last paragraph (at the end when there is no paragraph).

    ``blocks``: strings (paragraphs) or (kind, payload) pairs — the kinds
    'para' / 'bullet' are paragraphs, headings and tables are not.
    ``text_of(block)`` overrides that (None = not a paragraph);
    ``make(fig)`` builds the inserted block (default ('figure', fig));
    ``before=True`` puts the figure before the paragraph instead."""
    text_of = text_of or _block_text
    make = make or (lambda fig: ("figure", fig))
    blocks = list(blocks)
    index = [i for i, b in enumerate(blocks) if text_of(b) is not None]
    figs = [f for f in all_figures(figures) if number_of(f, registry)
            and placement_of(f, registry) == "body"]
    plan = plan_placement([("", [text_of(blocks[i]) for i in index])],
                          [_Rehomed(f) for f in figs], registry)
    out: list = []
    for i, block in enumerate(blocks):
        here = [make(r.fig) for r in plan.at("", index.index(i))] if i in index else []
        out.extend(here + [block] if before else [block] + here)
    out.extend(make(r.fig) for r in plan.tail.get("", []))
    return out


class _Rehomed:
    """A figure seen as belonging to the one chapter place_inline lays out."""
    section_id = ""

    def __init__(self, fig):
        self.fig = fig

    def __getattr__(self, name):
        return getattr(self.fig, name)


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

_HTML_SKIP_TAGS = {"a", "h1", "h2", "h3", "h4", "h5", "h6", "figcaption", "caption",
                   "code", "pre", "script", "style", "title", "textarea"}
_HTML_SKIP_CLASS_RE = re.compile(
    r"""class\s*=\s*["'][^"']*\bfigure-(?:title|caption|shows)\b""", re.I)
_HTML_TOKEN_RE = re.compile(r"(<!--.*?-->|<[^<>]+>)", re.S)
_HTML_TAG_NAME_RE = re.compile(r"^<\s*(/?)\s*([A-Za-z][A-Za-z0-9]*)")


def known_numbers(registry) -> Dict[int, str]:
    """{number: anchor} from a registry dict, a collection, figures, or
    plain numbers."""
    out: Dict[int, str] = {}
    if registry is None:
        return out
    if isinstance(registry, dict):
        for key, entry in registry.items():
            if isinstance(entry, dict):
                number = _as_number(entry.get("number"))
                anchor = str(entry.get("anchor") or "")
            elif isinstance(key, int):               # {number: anchor}
                number, anchor = _as_number(key), str(entry or "")
            else:
                number, anchor = _as_number(entry), ""
            if number:
                out[number] = anchor if re.fullmatch(r"[A-Za-z][\w\-]*", anchor) else f"fig-{number}"
        return out
    items = all_figures(registry) if hasattr(registry, "charts") else list(registry)
    for item in items:
        number = item if isinstance(item, int) else number_of(item)
        if _as_number(number):
            out[int(number)] = f"fig-{int(number)}" if isinstance(item, int) else anchor_of(item)
    return out


def link_refs_html(html: str, registry) -> str:
    """図N / 図 N / 図１２ in body text becomes ``<a href="#fig-N">``.

    Never inside a heading, a figure title, caption or 'what it shows'
    line, code, or an existing link; a 図N that names no figure of
    ``registry`` stays plain text.
    ``registry``: the figure registry, a collection, figures, or the
    numbers that have an anchor in this page."""
    known = known_numbers(registry)
    if not html or not known:
        return html
    out: List[str] = []
    skip: List[str] = []                 # open elements whose text is not linked

    def link(m):
        try:
            number = int(unicodedata.normalize("NFKC", m.group(1)))
        except ValueError:
            return m.group(0)
        if number not in known:
            return m.group(0)
        return f'<a class="fig-ref" href="#{known[number]}">{m.group(0)}</a>'

    for token in _HTML_TOKEN_RE.split(html):
        if not token:
            continue
        if token.startswith("<"):
            out.append(token)
            m = _HTML_TAG_NAME_RE.match(token)
            if not m:
                continue
            closing, name = bool(m.group(1)), m.group(2).lower()
            if closing:
                if skip and skip[-1] == name:
                    skip.pop()
            elif token.rstrip().endswith("/>"):
                pass
            elif skip and skip[-1] == name:
                skip.append(name)         # nested element of the same name
            elif name in _HTML_SKIP_TAGS or _HTML_SKIP_CLASS_RE.search(token):
                skip.append(name)
            continue
        out.append(token if skip else FIG_REF_RE.sub(link, token))
    return "".join(out)


# ---------------------------------------------------------------------------
# executive summary: key numbers and the key figure
# ---------------------------------------------------------------------------

def _value_text(value, unit) -> str:
    unit = " ".join(str(unit or "").split())
    if isinstance(value, bool) or value is None:
        text = "" if value is None else str(value)
    elif isinstance(value, int):
        text = f"{value:,}"
    elif isinstance(value, float):
        text = f"{int(value):,}" if value.is_integer() and abs(value) < 1e15 else f"{value:,}"
    else:
        text = " ".join(str(value).split())
    if not unit or text.endswith(unit):
        return text
    spaced = bool(re.match(r"[A-Za-z]", unit)) and bool(text)
    return f"{text} {unit}" if spaced else f"{text}{unit}"


def key_number_rows(items) -> List[Dict[str, str]]:
    """The executive summary's key numbers as printed rows:
    [{"label", "value", "source", "url"}]. Items without a label or a
    value are left out; nothing is invented."""
    rows: List[Dict[str, str]] = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        label = " ".join(str(item.get("label") or "").split()) or " ".join(
            str(item.get(k) or "").strip() for k in ("entity", "metric", "period")
            if str(item.get(k) or "").strip())
        value = _value_text(item.get("value"), item.get("unit"))
        if not label or not value:
            continue
        url = str(item.get("source_url") or item.get("url") or "").strip()
        source = " ".join(str(item.get("source") or item.get("source_title") or "").split()) or url
        if not re.match(r"(?i)https?://", url):
            url = ""
        rows.append({"label": label, "value": value, "source": source, "url": url})
    return rows


def key_numbers_extras(items) -> List[List[str]]:
    """Exactly the text the renderers print for the key numbers
    ([[label, value, source]]): what belongs in the semantic freeze."""
    return [[r["label"], r["value"], r["source"]] if r["source"] else [r["label"], r["value"]]
            for r in key_number_rows(items)]


def summary_key_numbers(summary) -> List[Dict[str, str]]:
    return key_number_rows((summary or {}).get("key_numbers")) if isinstance(summary, dict) else []


def summary_key_figure(summary, collection, registry=None):
    """The executive summary's key figure: a numbered figure of the
    collection whose image is there, else None."""
    if not isinstance(summary, dict) or collection is None:
        return None
    key = summary.get("key_figure_id") or summary.get("key_figure")
    if isinstance(key, dict):
        key = key.get("id") or key.get("plan_id") or key.get("figure_id")
    fig = find_figure(collection, key, registry)
    if fig is None or not number_of(fig, registry) or image_file(fig) is None:
        return None
    return fig


def _md_cell(text) -> str:
    return str(text or "").replace("|", "／").replace("\n", " ")


def summary_markdown_lines(summary, collection=None, registry=None,
                           language: str = "ja", level: int = 3) -> List[str]:
    """Markdown lines for the key numbers table and the key figure of an
    executive summary ([] when the summary carries neither)."""
    lang = _lang(language)
    lines: List[str] = []
    rows = summary_key_numbers(summary)
    if rows:
        cols = KEY_NUMBERS_COLUMNS[lang]
        lines += ["", f"{'#' * level} {KEY_NUMBERS_HEADING[lang]}", "",
                  "| " + " | ".join(cols) + " |", "|---|---|---|"]
        for r in rows:
            source = f"[{_md_cell(r['source'])}]({r['url']})" \
                if r["url"] and r["source"] != r["url"] else _md_cell(r["source"])
            lines.append(f"| {_md_cell(r['label'])} | {_md_cell(r['value'])} | {source} |")
        lines.append("")
    fig = summary_key_figure(summary, collection, registry)
    if fig is not None:
        lines += ["", f"{'#' * level} {KEY_FIGURE_HEADING[lang]}", ""]
        lines += markdown_figure_block(fig, registry, language, anchor=False)
        lines.append("")
    return lines


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def markdown_figure_block(fig, registry=None, language: str = "ja", anchor: bool = True,
                          shows: bool = False) -> List[str]:
    """A numbered figure as Markdown: the anchor line, '**図N　タイトル**',
    the image and ONE caption block. Without its image file only the
    title and caption text are written."""
    from . import web_images
    from .figure_table_generator import FigureType, figure_caption_lines, figure_heading
    web = getattr(fig, "figure_type", None) == FigureType.IMAGE
    title = web_images.plain_text(fig.title) if web else fig.title
    number = number_of(fig, registry)
    lines: List[str] = []
    if anchor:
        lines += [f'<a id="{anchor_of(fig, registry)}"></a>', ""]
    lines += [f"**{figure_heading(number, title, language)}**", ""]
    if shows and shows_of(fig):
        lines += [shows_of(fig), ""]
    path = image_file(fig)
    if path is not None:
        lines += [f"![{title}]({fig.image_path})", ""]
    else:
        lines += [f"<!-- Image not found: {fig.image_path} -->"]
    caption = figure_caption_lines(fig)
    if web:
        caption = [web_images.plain_text(c) for c in caption]
    lines += [f"*{c}*" for c in caption]
    return lines


def _md_chapters(lines: List[str]) -> List[Dict[str, Any]]:
    """The numbered chapters of a Markdown report: {"sid", "paras":
    [(first line, last line, text)], "end": index where the chapter's body
    ends (before the blank lines / rule that close it)}."""
    from .figure_table_generator import _ends_chapter, chapter_number
    chapters: List[Dict[str, Any]] = []
    current = None                 # (sid, level)
    seen: set = set()
    open_chapter: Optional[Dict[str, Any]] = None
    para: List[int] = []
    in_code = False

    def flush_para():
        if para and open_chapter is not None:
            open_chapter["paras"].append(
                (para[0], para[-1], "\n".join(lines[i] for i in para)))
        para.clear()

    def close(at: int):
        nonlocal open_chapter
        flush_para()
        if open_chapter is not None:
            cut = at
            while cut > open_chapter["start"] + 1 and (
                    not lines[cut - 1].strip() or _MD_RULE_RE.match(lines[cut - 1])):
                cut -= 1
            open_chapter["end"] = cut
            chapters.append(open_chapter)
            open_chapter = None

    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith("```") or s.startswith("~~~"):
            flush_para()
            in_code = not in_code
            continue
        if in_code:
            continue
        m = re.match(r"^(#{2,6})\s+(.*)$", line)
        if m:
            flush_para()
            level, text = len(m.group(1)), m.group(2).strip()
            sid = chapter_number(text)
            closes, starts = _ends_chapter(text, level, sid, current, seen)
            if closes:
                close(i)
                current = None
            if starts:
                close(i)
                current = (sid, level)
                seen.add(sid)
                open_chapter = {"sid": sid, "start": i, "paras": [], "end": i + 1}
            continue
        if (not s or s.startswith("#") or s.startswith("|") or _MD_RULE_RE.match(s)
                or _MD_IMAGE_RE.match(s) or _MD_FIG_TITLE_RE.match(s) or MD_ANCHOR_RE.match(s)
                or (s.startswith("<!--") and s.endswith("-->"))):
            flush_para()
            continue
        para.append(i)
    close(len(lines))
    return chapters


def _legacy_markdown(markdown: str, collection, language: str) -> str:
    from .figure_table_generator import FigureTableGenerator
    stub = object.__new__(FigureTableGenerator)     # only .language is read
    stub.language = language
    return FigureTableGenerator.add_figures_to_markdown(stub, markdown, collection)


def appendix_markdown_lines(entries, language: str = "ja", level: int = 2) -> List[str]:
    """The appendix section as Markdown lines ([] without entries)."""
    if not entries:
        return []
    lines = ["", f"{'#' * level} {appendix_heading(language)}", ""]
    for entry in entries:
        lines += markdown_figure_block(entry["fig"], {figure_key(entry["fig"]): {
            "number": entry["number"], "anchor": entry["anchor"]}}, language,
            shows=bool(entry["shows"]))
        if entry["source"]:
            lines += ["", entry["source"]]
        lines.append("")
    return lines


def add_figures_to_markdown(markdown: str, collection, registry=None, language: str = "ja",
                            legacy: Optional[Callable] = None) -> str:
    """Insert a NUMBERED collection into a Markdown report.

    Body figures go right after the first paragraph that names 図N (else
    after their chapter's last paragraph); figures with placement
    "appendix" are listed under 「付録：本文で使わなかった図」 before the
    references (at the end when there are none). Tables and figures
    without a number are handed to ``legacy(markdown, collection)`` — the
    chapter-end insertion of FigureTableGenerator — so a collection
    without numbers gives exactly what that method gives."""
    rest = without_numbered(collection, registry)
    has_rest = bool(rest.figures or rest.tables or rest.charts)

    def run_legacy(text: str) -> str:
        if not has_rest:
            return text
        if legacy is not None:
            return legacy(text, rest)
        return _legacy_markdown(text, rest, language)

    if not has_numbers(collection, registry):
        return run_legacy(markdown)

    lines = (markdown or "").split("\n")
    chapters = _md_chapters(lines)
    plan = plan_placement([(c["sid"], [p[2] for p in c["paras"]]) for c in chapters],
                          collection, registry)
    inserts: List[Tuple[int, int, List[str]]] = []        # (line index, order, lines)
    order = 0
    by_sid = {}
    for c in chapters:
        by_sid.setdefault(c["sid"], c)

    def block(fig) -> List[str]:
        from .figure_table_generator import FigureType
        out = [""] + markdown_figure_block(fig, registry, language)
        if getattr(fig, "figure_type", None) == FigureType.IMAGE and getattr(fig, "source_url", None):
            out.append(f"Source: [{fig.source_title or fig.source_url}]({fig.source_url})")
        return out + [""]

    for (sid, i), figs in plan.after.items():
        chapter = by_sid[sid]
        at = chapter["paras"][i][1] + 1
        for fig in figs:
            inserts.append((at, order, block(fig)))
            order += 1
    for sid, figs in plan.tail.items():
        for fig in figs:
            inserts.append((by_sid[sid]["end"], order, block(fig)))
            order += 1

    appendix = appendix_markdown_lines(
        appendix_entries(collection, registry, language, extra=plan.orphans), language)
    if appendix:
        at = len(lines)
        for i in range(len(lines) - 1, -1, -1):
            if _MD_REFERENCES_RE.match(lines[i]):
                at = i
                while at > 0 and (not lines[at - 1].strip() or _MD_RULE_RE.match(lines[at - 1])):
                    at -= 1
                break
        inserts.append((at, order, appendix))

    for at, _order, new in sorted(inserts, key=lambda x: (x[0], x[1]), reverse=True):
        # several blocks at one line: the reverse sort inserts the last
        # one first, so they end up in their order
        lines[at:at] = new
    return run_legacy("\n".join(lines))


def markdown_figures_before_refs(markdown: str) -> str:
    """Numbered figure blocks (anchor line, title, image, caption lines)
    moved to right BEFORE the first paragraph that names them — the Word
    page-top fallback for a report converted from Markdown. A figure
    nobody names, and every appendix figure, stays where it is."""
    lines = (markdown or "").split("\n")
    blocks: List[Tuple[int, int, int]] = []           # (start, end exclusive, number)
    i = 0
    appendix_at = len(lines)
    for j, line in enumerate(lines):
        m = re.match(r"^#{1,6}\s+(.*)$", line.strip())
        if m and m.group(1).strip() in APPENDIX_HEADING.values():
            appendix_at = j
            break
    while i < appendix_at:
        m = MD_ANCHOR_RE.match(lines[i])
        if not m:
            i += 1
            continue
        number = int(m.group(1).split("-")[1])
        j = i + 1
        seen_image = False
        while j < appendix_at:
            s = lines[j].strip()
            if not s:
                # a blank line ends the block once the image (and its
                # caption lines) were read
                nxt = lines[j + 1].strip() if j + 1 < len(lines) else ""
                if seen_image and not (nxt.startswith("*") and nxt.endswith("*")
                                       and not nxt.startswith("**")):
                    break
                j += 1
                continue
            if _MD_FIG_TITLE_RE.match(s) and not seen_image:
                j += 1
            elif _MD_IMAGE_RE.match(s) and not seen_image:
                seen_image = True
                j += 1
            elif seen_image and ((s.startswith("*") and s.endswith("*") and not s.startswith("**"))
                                 or s.startswith("Source: ")):
                j += 1
            elif s.startswith("<!--") and not seen_image:
                seen_image = True
                j += 1
            else:
                break
        blocks.append((i, j, number))
        i = j
    if not blocks:
        return markdown
    inside = set()
    for start, end, _n in blocks:
        inside.update(range(start, end))
    # paragraphs outside figure blocks and headings: first line of each
    target: Dict[int, int] = {}
    para_start = None
    for idx in range(appendix_at):
        s = lines[idx].strip()
        plain = bool(s) and idx not in inside and not s.startswith("#") and not s.startswith("|") \
            and not _MD_IMAGE_RE.match(s) and not _MD_RULE_RE.match(s) \
            and not _MD_FIG_TITLE_RE.match(s) \
            and not (s.startswith("*") and s.endswith("*") and not s.startswith("**"))
        if not plain:
            para_start = None
            continue
        if para_start is None:
            para_start = idx
        for number in refs_in(s):
            target.setdefault(number, para_start)
    moves = [(start, end, target[number]) for start, end, number in blocks if number in target]
    if not moves:
        return markdown
    moved = set()
    for start, end, _t in moves:
        moved.update(range(start, end))
    before: Dict[int, List[str]] = {}
    for start, end, at in moves:
        chunk = lines[start:end]
        while chunk and not chunk[-1].strip():
            chunk.pop()
        before.setdefault(at, []).extend(chunk + [""])
    out: List[str] = []
    for idx, line in enumerate(lines):
        if idx in before:
            out.extend(before[idx])
        if idx in moved:
            continue
        out.append(line)
    return re.sub(r"\n{4,}", "\n\n\n", "\n".join(out))


# ---------------------------------------------------------------------------
# Word (python-docx)
# ---------------------------------------------------------------------------

_DOCX_EMBEDDABLE = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff", ".tif"}


def docx_embeddable(fig) -> bool:
    """True when python-docx can embed the figure's image."""
    if getattr(fig, "image_data", None) and image_file(fig) is None:
        return True
    path = image_file(fig)
    return path is not None and (not path.suffix or path.suffix.lower() in _DOCX_EMBEDDABLE)


def _docx_text(element) -> str:
    return "".join(t.text or "" for t in element.iter() if str(t.tag).endswith("}t"))


def _docx_is_heading(doc, element) -> bool:
    from docx.text.paragraph import Paragraph
    try:
        name = Paragraph(element, doc).style.name or ""
    except Exception:
        return False
    return name.startswith("Heading") or name == "Title"


def docx_body_paragraphs(doc, elements) -> list:
    """The body-text paragraphs (w:p with text, not a heading) among
    ``elements``."""
    out = []
    for el in elements:
        if not str(getattr(el, "tag", "")).endswith("}p"):
            continue
        if not _docx_text(el).strip() or _docx_is_heading(doc, el):
            continue
        out.append(el)
    return out


def _docx_picture(run, fig, width_in: float, max_height_in: float = 8.0) -> None:
    import io
    from docx.shared import Inches
    path = image_file(fig)
    source = str(path) if path is not None else io.BytesIO(fig.image_data)
    try:
        from PIL import Image as _PILImage
        with _PILImage.open(str(path) if path is not None else io.BytesIO(fig.image_data)) as im:
            w, h = im.size
        if w and width_in * h / w > max_height_in:
            run.add_picture(source, height=Inches(max_height_in))
            return
    except Exception:
        pass
    run.add_picture(source, width=Inches(width_in))


def _docx_fill_figure(container, fig, number: int, language: str, width_in: float,
                      sanitize: Callable, shows: str = "", source: str = "",
                      first=None, max_height_in: float = 8.0) -> list:
    """Write one figure (title, [shows], image, caption, [source]) as
    paragraphs of ``container`` (a document or a table cell); returns the
    paragraphs. ``first``: an existing empty paragraph to start with."""
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt
    from .figure_table_generator import figure_caption_lines, figure_heading, keep_with_next
    made = []
    title_p = first if first is not None else container.add_paragraph()
    made.append(title_p)
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title_p.add_run(sanitize(figure_heading(number, fig.title, language)))
    run.bold = True
    run.font.size = Pt(10)
    keep_with_next(title_p)
    if shows:
        p = container.add_paragraph()
        made.append(p)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run(sanitize(shows)).font.size = Pt(9)
        keep_with_next(p)
    lines = figure_caption_lines(fig)
    if image_file(fig) is not None or getattr(fig, "image_data", None):
        p = container.add_paragraph()
        made.append(p)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _docx_picture(p.add_run(), fig, width_in, max_height_in)
        if lines or source:
            keep_with_next(p)
    if lines:
        p = container.add_paragraph()
        made.append(p)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for i, line in enumerate(lines):
            run = p.add_run(sanitize(line))
            run.italic = True
            run.font.size = Pt(9)
            if i < len(lines) - 1:
                run.add_break()
    if source:
        p = container.add_paragraph()
        made.append(p)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run(sanitize(source)).font.size = Pt(9)
    return made


def docx_figure_elements(doc, figs, registry=None, language: str = "ja", width_in: float = 5.5,
                         sanitize: Optional[Callable] = None, two_columns: bool = False) -> list:
    """Body elements (detached from the document) for ``figs``: one block
    per figure, or — ``two_columns`` and two or more figures — a
    two-column table with a figure in each cell at half width. A figure
    whose image cannot be embedded is left out (its elements are removed
    again)."""
    sanitize = sanitize or (lambda s: s)
    figs = [f for f in figs if docx_embeddable(f)]
    elements: list = []

    def detach(els):
        for el in els:
            parent = el.getparent()
            if parent is not None:
                parent.remove(el)
        return els

    if two_columns and len(figs) >= 2:
        half = max(1.5, (width_in - 0.3) / 2)
        for i in range(0, len(figs), 2):
            pair = figs[i:i + 2]
            table = doc.add_table(rows=1, cols=2)
            try:
                for cell, fig in zip(table.rows[0].cells, pair):
                    _docx_fill_figure(cell, fig, number_of(fig, registry), language, half,
                                      sanitize, first=cell.paragraphs[0], max_height_in=4.0)
            except Exception as e:
                detach([table._tbl])  # noqa: SLF001
                print(f"[figure_layout] figure pair skipped in Word: {e}")
                continue
            spacer = doc.add_paragraph()
            elements += detach([table._tbl, spacer._element])  # noqa: SLF001
        return elements
    for fig in figs:
        made = []
        try:
            made = _docx_fill_figure(doc, fig, number_of(fig, registry), language, width_in, sanitize)
        except Exception as e:
            # no title or caption without its image
            for p in list(doc.paragraphs)[-4:]:
                if not p.text and not p.runs:
                    detach([p._element])  # noqa: SLF001
            detach([p._element for p in made])  # noqa: SLF001
            print(f"[figure_layout] figure skipped in Word: {e}")
            continue
        elements += detach([p._element for p in made])  # noqa: SLF001
    return elements


def docx_place_figures(doc, chapters, collection, registry=None, language: str = "ja",
                       figure_placement: str = "inline", width_in: float = 5.5,
                       sanitize: Optional[Callable] = None) -> Dict[str, Any]:
    """Place the numbered body figures in a Word document.

    ``chapters``: [(section id, [body elements of the chapter], end)] in
    report order; ``end`` is the element the chapter's tail goes before
    (None = the end of the body). inline: each figure after the paragraph
    that names it. page_top: Word has no reliable top-of-page float, so
    the figure block (a two-column table for two or more figures) goes
    right BEFORE that paragraph. Returns {"placed": n, "orphans": [figs],
    "note": the page-top note or ''}."""
    page_top = normalize_placement(figure_placement) == "page_top"
    body = doc.element.body
    paragraphs = [(str(sid), docx_body_paragraphs(doc, els), end) for sid, els, end in chapters]
    plan = plan_placement([(sid, [_docx_text(p) for p in paras]) for sid, paras, _e in paragraphs],
                          collection, registry)
    by_sid: Dict[str, Tuple[list, Any]] = {}
    for sid, paras, end in paragraphs:
        by_sid.setdefault(sid, (paras, end))
    placed = 0

    def build(figs):
        nonlocal placed
        els = docx_figure_elements(doc, figs, registry, language, width_in, sanitize,
                                   two_columns=page_top)
        placed += sum(1 for f in figs if docx_embeddable(f)) if els else 0
        return els

    for (sid, i), figs in plan.after.items():
        para = by_sid[sid][0][i]
        els = build(figs)
        if page_top:
            for el in els:
                para.addprevious(el)
        else:
            last = para
            for el in els:
                last.addnext(el)
                last = el
    for sid, figs in plan.tail.items():
        end = by_sid[sid][1]
        for el in build(figs):
            if end is not None and end.getparent() is not None:
                end.addprevious(el)
            else:
                _docx_append(body, el)
    return {"placed": placed, "orphans": list(plan.orphans),
            "note": word_page_top_note(language) if page_top and placed else ""}


def _docx_append(body, element) -> None:
    """Append to the body, before its section properties."""
    for child in reversed(list(body)):
        if str(getattr(child, "tag", "")).endswith("}sectPr"):
            child.addprevious(element)
            return
    body.append(element)


def docx_add_appendix(doc, entries, registry=None, language: str = "ja", width_in: float = 5.5,
                      sanitize: Optional[Callable] = None, before=None, heading_level: int = 1) -> int:
    """Write the appendix section (heading, then each figure: title,
    what it shows, image, caption, source) at the end of the document, or
    before the body element ``before``. Returns the number of entries."""
    if not entries:
        return 0
    sanitize = sanitize or (lambda s: s)
    made = [doc.add_heading(sanitize(appendix_heading(language)), level=heading_level)._element]  # noqa: SLF001
    for entry in entries:
        fig = entry["fig"]
        try:
            paras = _docx_fill_figure(
                doc, fig if docx_embeddable(fig) else _NoImage(fig), entry["number"], language,
                width_in, sanitize, shows=entry["shows"], source=entry["source"])
            made += [p._element for p in paras]  # noqa: SLF001
        except Exception as e:
            print(f"[figure_layout] appendix figure skipped in Word: {e}")
    if before is not None and before.getparent() is not None:
        for el in made:
            el.getparent().remove(el)
            before.addprevious(el)
    return len(entries)


class _NoImage:
    """A figure printed as text only (its image cannot be embedded)."""
    image_path = None
    image_data = None

    def __init__(self, fig):
        self._fig = fig

    def __getattr__(self, name):
        return getattr(self._fig, name)


def docx_chapters(doc) -> List[Tuple[str, list, Any]]:
    """The numbered chapters of a saved Word report:
    [(section id, [body elements], end element)]."""
    from docx.text.paragraph import Paragraph
    from .figure_table_generator import _ends_chapter, chapter_number
    out: List[Tuple[str, list, Any]] = []
    current = None
    seen: set = set()
    open_sid, open_els = None, []

    def level_of(el) -> Optional[int]:
        try:
            name = Paragraph(el, doc).style.name or ""
        except Exception:
            return None
        if name == "Title":
            return 0
        m = re.match(r"Heading (\d+)", name)
        return int(m.group(1)) if m else None

    for el in list(doc.element.body):
        tag = str(getattr(el, "tag", ""))
        if tag.endswith("}sectPr"):
            break
        level = level_of(el) if tag.endswith("}p") else None
        if level is not None:
            text = _docx_text(el).strip()
            sid = chapter_number(text)
            closes, starts = _ends_chapter(text, level, sid, current, seen)
            if (closes or starts) and open_sid is not None:
                out.append((open_sid, open_els, el))
                open_sid, open_els = None, []
            if closes:
                current = None
            if starts:
                current = (sid, level)
                seen.add(sid)
                open_sid, open_els = sid, []
            continue
        if open_sid is not None:
            open_els.append(el)
    if open_sid is not None:
        out.append((open_sid, open_els, None))
    return out


def add_figures_to_docx(docx_path, collection, registry=None, language: str = "ja",
                        figure_placement: str = "inline", output_path=None,
                        legacy: Optional[Callable] = None, notes: Optional[list] = None):
    """Insert a NUMBERED collection into a saved Word report (the Word
    counterpart of add_figures_to_markdown). Tables and figures without a
    number go to ``legacy(docx_path, collection, output_path)``. The
    page-top note, when it applies, is appended to ``notes``. Returns the
    output path (None on failure)."""
    docx_path = Path(docx_path)
    output_path = Path(output_path) if output_path else \
        docx_path.parent / f"{docx_path.stem}_with_figures.docx"
    rest = without_numbered(collection, registry)
    has_rest = bool(rest.figures or rest.tables or rest.charts)
    if not has_numbers(collection, registry):
        return legacy(docx_path, rest, output_path) if legacy is not None else None
    try:
        from docx import Document
        from docx.text.paragraph import Paragraph
        doc = Document(str(docx_path))
        chapters = docx_chapters(doc)
        result = docx_place_figures(doc, chapters, collection, registry, language, figure_placement)
        entries = appendix_entries(collection, registry, language, extra=result["orphans"])
        before = None
        for el in doc.element.body:
            if str(el.tag).endswith("}p") and _docx_is_heading(doc, el) and re.fullmatch(
                    r"(?i)(?:参考文献|引用文献|References|Sources|Bibliography)",
                    Paragraph(el, doc).text.strip()):
                before = el
        docx_add_appendix(doc, entries, registry, language, before=before)
        doc.save(str(output_path))
    except Exception as e:
        print(f"[figure_layout] Error adding figures to DOCX: {e}")
        return None
    if result.get("note") and notes is not None and result["note"] not in notes:
        notes.append(result["note"])
    if has_rest and legacy is not None:
        return legacy(output_path, rest, output_path) or output_path
    return output_path


# ---------------------------------------------------------------------------
# PDF (reportlab): figures at the top of the page
# ---------------------------------------------------------------------------

#: share of the frame height the figures at the top of one page may take
PAGE_TOP_SHARE = 0.7
#: tallest image, as a share of the frame height (full width / half width)
PAGE_TOP_IMAGE_SHARE = (0.5, 0.34)
_PAGE_TOP_GUTTER = 12.0


class FigureSpec:
    """One figure for the PDF page-top layout: the title markup
    ('<b>図N　…</b>'), the image file and the caption markup ('' = none)."""

    def __init__(self, number: int, heading: str, path, caption: str = ""):
        self.number = int(number or 0)
        self.heading = heading
        self.path = str(path)
        self.caption = caption or ""


_PDF_CLASSES: Dict[str, Any] = {}


def pdf_classes() -> Dict[str, Any]:
    """The reportlab classes of the page-top layout, made on first use
    (reportlab is an optional dependency): {"mark", "flush", "doc"}."""
    if _PDF_CLASSES:
        return _PDF_CLASSES
    from reportlab.platypus import Flowable, PageBreak, SimpleDocTemplate
    from reportlab.platypus.doctemplate import ActionFlowable

    class FigureMark(Flowable):
        """Zero-size marker put BEFORE the paragraph that refers to its
        figures: when it is laid out its figures are queued for the top
        of the next page."""
        _ZEROSIZE = 1

        def __init__(self, specs, keep_with_next=False):
            Flowable.__init__(self)
            self.specs = list(specs)
            self.keepWithNext = 1 if keep_with_next else 0
            self.width = self.height = 0

        def wrap(self, availWidth, availHeight):
            return 0, 0

        def draw(self):
            pass

    class FigureFlush(Flowable):
        """Zero-size marker at the end of the body: figures still queued
        are printed at the top of a new page (never lost)."""
        _ZEROSIZE = 1

        def __init__(self):
            Flowable.__init__(self)
            self.width = self.height = 0

        def wrap(self, availWidth, availHeight):
            return 0, 0

        def draw(self):
            pass

    class PageTopDocTemplate(SimpleDocTemplate):
        """A SimpleDocTemplate that prints queued figures at the top of
        pages, in ONE layout pass.

        - A figure is queued when its marker (right before the paragraph
          that refers to it) is laid out; the queue is printed at the top
          of the next page.
        - When a page starts (not the first page), the text that will
          fill it is measured: a figure whose referring paragraph fits
          WHOLE on this page, with the figure above it, goes to the top
          of this same page.
        - One figure is printed at full width; two or more side by side
          in two columns at half width.
        """

        def __init__(self, *args, block_builder=None, same_page=True, **kwargs):
            SimpleDocTemplate.__init__(self, *args, **kwargs)
            self._fig_builder = block_builder
            self._fig_same_page = bool(same_page)
            self._fig_queue: List[FigureSpec] = []
            self._fig_done: set = set()
            self._fig_story: Optional[list] = None
            self.figures_on_top = 0

        def build(self, flowables, *args, **kwargs):
            self._fig_story = flowables
            return SimpleDocTemplate.build(self, flowables, *args, **kwargs)

        # -- queue ---------------------------------------------------------

        def afterFlowable(self, flowable):
            if isinstance(flowable, FigureMark):
                for spec in flowable.specs:
                    if id(spec) not in self._fig_done and spec not in self._fig_queue:
                        self._fig_queue.append(spec)
            elif isinstance(flowable, FigureFlush):
                self._flush()

        def handle_pageBegin(self):
            SimpleDocTemplate.handle_pageBegin(self)
            try:
                self._inject()
            except Exception as e:           # a layout aid must never lose the report
                print(f"[figure_layout] page-top placement skipped on page {self.page}: {e}")

        def _frame_size(self) -> Tuple[float, float]:
            frame = self.frame
            return frame._getAvailableWidth(), frame._aH  # noqa: SLF001

        def _take(self, specs, flows) -> None:
            story = self._fig_story
            for spec in specs:
                self._fig_done.add(id(spec))
                if spec in self._fig_queue:
                    self._fig_queue.remove(spec)
            self.figures_on_top += len(specs)
            story[0:0] = flows
            # the flowable that was pushed to this page may be pushed once
            # more by the figures above it: not a layout error
            if len(story) > len(flows) and hasattr(story[len(flows)], "_postponed"):
                del story[len(flows)]._postponed  # noqa: SLF001

        def _inject(self) -> None:
            story = self._fig_story
            if story is None or self._fig_builder is None:
                return
            aW, aH = self._frame_size()
            chosen = list(self._fig_queue)
            flows, used, height = self._fig_builder(chosen, aW, aH, self.canv) if chosen \
                else ([], 0, 0.0)
            if self._fig_same_page and self.page > 1 and used == len(chosen):
                accepted: List[Any] = []              # markers taken for this page
                while True:
                    marks = self._lookahead(aW, aH - height)
                    new = [m for m in marks if m not in accepted
                           and any(id(s) not in self._fig_done and s not in chosen
                                   for s in m.specs)]
                    if not new:
                        break
                    mark = new[0]
                    extra = [s for s in mark.specs
                             if id(s) not in self._fig_done and s not in chosen]
                    trial = chosen + extra
                    t_flows, t_used, t_height = self._fig_builder(trial, aW, aH, self.canv)
                    if t_used != len(trial):
                        break
                    still = self._lookahead(aW, aH - t_height)
                    if mark not in still or any(m not in still for m in accepted):
                        break
                    accepted.append(mark)
                    chosen, flows, used, height = trial, t_flows, t_used, t_height
            if not flows:
                return
            self._take(chosen[:used], flows)

        def _lookahead(self, aW: float, room: float) -> list:
            """The markers whose paragraph fits WHOLE in ``room`` points
            of this page, given the story as it is now."""
            story = self._fig_story
            out, pending = [], []
            y = room
            i, n = 0, min(len(story), 400)
            first = room >= self.frame._aH - 0.5  # noqa: SLF001
            while i < n:
                group = [story[i]]
                j = i
                while j + 1 < n and _keeps_with_next(story[j]):
                    j += 1
                    group.append(story[j])
                if any(isinstance(f, (PageBreak, ActionFlowable, FigureFlush)) for f in group):
                    break
                h = 0.0
                marks = []
                for f in group:
                    if isinstance(f, FigureMark):
                        marks.append(f)
                        continue
                    h += _flow_height(f, aW, max(y - h, 1.0), self.canv, first and h == 0.0)
                if marks and all(isinstance(f, FigureMark) for f in group):
                    pending += marks
                    i = j + 1
                    continue
                if h > y - 4.0:
                    break
                y -= h
                first = False
                out += pending + marks
                pending = []
                i = j + 1
            return out

        def _flush(self) -> None:
            story = self._fig_story
            if story is None or self._fig_builder is None or not self._fig_queue:
                return
            aW, aH = self._frame_size()
            out: list = []
            at_top = bool(getattr(self.frame, "_atTop", False))
            queue = list(self._fig_queue)
            while queue:
                flows, used, _h = self._fig_builder(queue, aW, aH, self.canv)
                if not flows or not used:
                    break
                if not (at_top and not out):
                    out.append(PageBreak())
                out += flows
                for spec in queue[:used]:
                    self._fig_done.add(id(spec))
                queue = queue[used:]
                self.figures_on_top += used
            self._fig_queue = []
            story[0:0] = out

    _PDF_CLASSES.update({"mark": FigureMark, "flush": FigureFlush, "doc": PageTopDocTemplate})
    return _PDF_CLASSES


def _keeps_with_next(flowable) -> bool:
    try:
        return bool(flowable.getKeepWithNext())
    except Exception:
        return False


def _flow_height(flowable, aW: float, aH: float, canv, at_top: bool) -> float:
    """The height a flowable takes in a frame (its own height plus the
    space before it — not at the top of the frame — and after it)."""
    content = getattr(flowable, "_content", None)
    if isinstance(content, (list, tuple)) and not hasattr(flowable, "_cellvalues"):
        total = 0.0
        for k, f in enumerate(content):
            total += _flow_height(f, aW, aH, canv, at_top and k == 0)
        return total
    _w, h = flowable.wrapOn(canv, aW, aH)
    before = 0.0 if at_top else float(flowable.getSpaceBefore() or 0)
    return float(h) + before + float(flowable.getSpaceAfter() or 0)


def pdf_top_block_builder(title_style, caption_style, paragraph: Callable,
                          share: float = PAGE_TOP_SHARE) -> Callable:
    """The builder a PageTopDocTemplate uses:
    ``builder(specs, aW, aH, canv) -> (flowables, n used, height)``.

    One figure: full width (the text width). Two or more: rows of two at
    half width. An image taller than its share of the page is scaled down
    (it keeps its proportions, so it is then narrower). Rows are added
    while the block stays within ``share`` of the frame height; the first
    row is always taken."""
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import Image as RLImage, Spacer, Table, TableStyle

    def cell(spec: FigureSpec, width: float, max_h: float) -> list:
        reader = ImageReader(spec.path)
        iw, ih = reader.getSize()
        w = width
        h = w * ih / max(1, iw)
        if h > max_h:
            w, h = w * max_h / h, max_h
        image = RLImage(spec.path, width=w, height=h)
        image.hAlign = "CENTER"
        out = [paragraph(spec.heading, title_style), image]
        if spec.caption:
            out.append(paragraph(spec.caption, caption_style))
        return out

    def builder(specs, aW, aH, canv):
        specs = list(specs)
        if not specs:
            return [], 0, 0.0
        flows: list = []
        height = 0.0
        used = 0
        if len(specs) == 1:
            flows = cell(specs[0], aW, aH * PAGE_TOP_IMAGE_SHARE[0])
            used = 1
            for k, f in enumerate(flows):
                height += _flow_height(f, aW, aH, canv, k == 0)
        else:
            half = (aW - _PAGE_TOP_GUTTER) / 2.0
            for i in range(0, len(specs), 2):
                pair = specs[i:i + 2]
                cells = [cell(s, half - 2.0, aH * PAGE_TOP_IMAGE_SHARE[1]) for s in pair]
                if len(cells) == 1:
                    cells.append("")
                row = Table([cells], colWidths=[aW / 2.0, aW / 2.0])
                row.setStyle(TableStyle([
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), _PAGE_TOP_GUTTER / 4.0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), _PAGE_TOP_GUTTER / 4.0),
                    ("TOPPADDING", (0, 0), (-1, -1), 0),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                ]))
                h = _flow_height(row, aW, aH, canv, not flows)
                if flows and height + h > aH * share:
                    break
                flows.append(row)
                height += h
                used += len(pair)
        gap = Spacer(1, 6)
        flows.append(gap)
        height += 6.0
        return flows, used, height

    return builder
