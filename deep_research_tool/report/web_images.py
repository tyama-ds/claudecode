"""
Web image selection for reports: extraction with context, reject rules
and text-only relevance scoring.

Pages carry many images that have nothing to do with a report chapter
(site logos, hero banners, portraits next to a greeting). Nothing here
looks at the picture's meaning and no LLM is called: an image is kept
only when the page itself says what it shows (a figure caption, a
reference from the body text, or an alt text of real words) AND that
text overlaps a chapter of the report. When in doubt the image is not
used.

Used by the figure stage (figure_table_generator) and by both search
clients, so that the images stored during research and the images taken
from re-fetched pages go through the same rules.
"""

import io
import re
import threading
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import unquote, urljoin, urlparse


# ---------------------------------------------------------------------------
# Reason codes (written to figures/web_images.json)
# ---------------------------------------------------------------------------

REASON_LAYOUT = "layout_region"          # header/nav/footer/aside/form, hero, slider, sidebar ...
REASON_OUTSIDE_MAIN = "outside_main"     # the page has <main>/<article> and the image is not in it
REASON_DATA_URI = "data_uri"
REASON_SVG = "svg"
REASON_GIF = "gif"
REASON_TRACKING = "tracking_pixel"
REASON_PERSON = "person_cue"             # portrait / greeting / officer cues
REASON_LOGO = "logo_cue"                 # logo / banner / hero / icon cues, company name as alt
REASON_NO_CONTEXT = "no_context"         # no caption, no meaningful alt, not referred to
REASON_WEAK_CONTEXT = "weak_context"     # some text, but no strong context source
REASON_LOW_RELEVANCE = "low_relevance"   # does not match any chapter well enough
REASON_SECTION_FULL = "section_full"     # the chapter already has its images
REASON_DOWNLOAD = "download_failed"
REASON_PIL_MISSING = "pil_missing"       # the picture cannot be inspected: not used
REASON_UNDECODABLE = "undecodable"
REASON_TOO_SMALL = "too_small"
REASON_TOO_LARGE = "too_large"           # more pixels than we are willing to decode
REASON_BLOCKED_URL = "blocked_url"       # not a public http(s) address (or a redirect to one)
REASON_ASPECT = "extreme_aspect"
REASON_LOGO_LIKE = "logo_like"           # few colours / transparent or flat background
REASON_DUPLICATE = "duplicate"
# the optional image model (vision.use, off by default) classified an image
# the rules had accepted as a logo / banner / person photo; it only ever
# removes, never adds (set by the figure stage, not by these rules)
REASON_VLM_CLASS = "vlm_class"

DEFAULT_MIN_SCORE = 0.25

# context source -> weight (caption > alt > referring paragraph > heading > page title)
SOURCE_WEIGHTS = (
    ("figcaption", 1.0),
    ("alt", 0.8),
    ("title", 0.6),
    ("reference", 0.6),
    ("heading", 0.5),
    ("page_title", 0.3),
)
STRONG_SOURCES = ("figcaption", "alt", "reference")
MIN_ALT_TOKENS = 3          # an alt of real words, not a name or a label
MIN_STRONG_MATCHES = 2      # tokens shared between a strong source and the chapter

MIN_IMAGE_WIDTH = 200
MIN_IMAGE_HEIGHT = 150
MIN_IMAGE_BYTES = 5000
MAX_WIDE_RATIO = 3.0        # wider than 3:1 -> banner
MAX_TALL_RATIO = 1.6        # taller than 1:1.6 -> portrait / skyscraper
MAX_RATIO_WITH_CAPTION = 6.0
MAX_IMAGE_PIXELS = 25_000_000   # refused before any pixel is decoded
MAX_IMAGE_DOWNLOAD_BYTES = 15 * 1024 * 1024
MAX_PAGE_DOWNLOAD_BYTES = 10 * 1024 * 1024

_HEADINGS = ("h1", "h2", "h3", "h4", "h5", "h6")
_DROP_TAGS = {"header", "nav", "footer", "aside", "form"}
_DROP_ROLES = {"banner", "navigation", "complementary", "contentinfo", "search"}

# A cue is either CLEAR (any occurrence as a token counts) or AMBIGUOUS
# (an ordinary word in other names: 'market-share', 'pr-body',
# 'team_size_trend', 'top_10_vendors'). An ambiguous cue counts only
# when the name consists of cues alone once filler tokens are set aside
# ('share', 'author-box', 'top_main', 'profile_01'), or when the name
# holds two cues ('side-menu', 'top_message').

# class / id tokens of a container that is not article content
_LAYOUT_CLEAR = {
    "hero", "kv", "keyvisual", "mainvisual", "mv", "slider", "slideshow",
    "carousel", "swiper", "slick", "banner", "banners", "bnr", "breadcrumb",
    "breadcrumbs", "sidebar", "sns", "logo", "footer", "header", "nav",
    "gnav", "navi", "widget", "popup", "modal", "cookie", "eyecatch",
    "avatar", "advert", "advertisement", "ads", "button", "buttons", "btn",
}
_LAYOUT_AMBIGUOUS = {
    "share", "social", "pr", "side", "related", "recommend", "recommended",
    "ranking", "profile", "author", "ad", "menu", "slide", "slides",
    "topics", "pickup", "thumbnail", "thumb", "staff", "member", "members",
    "team", "message", "greeting",
}
_LAYOUT_FILLER = {
    "box", "area", "wrap", "wrapper", "block", "list", "inner", "outer",
    "section", "container", "info", "articles", "posts", "links", "entries",
    "items", "item", "photo", "image", "img", "unit", "module", "col",
}
_LAYOUT_JOINED = ("mainvisual", "keyvisual", "mainimage", "topvisual", "globalnav")

# file-name tokens
_LOGO_FILE_CLEAR = {
    "logo", "logos", "logotype", "banner", "bnr", "hero", "kv", "keyvisual",
    "mainvisual", "mv", "icon", "icons", "ico", "thumbnail", "thumb",
    "thumbs", "ogp", "favicon", "sprite", "btn", "button", "avatar", "badge",
    "spacer", "blank", "dummy", "noimage", "placeholder", "spinner",
    "pagetop", "eyecatch", "emblem",
}
_LOGO_FILE_AMBIGUOUS = {
    "top", "header", "footer", "og", "bg", "background", "loading", "nav",
    "menu", "sns", "twitter", "facebook", "instagram", "youtube", "linkedin",
    "rss", "arrow", "share", "pr",
}
_PERSON_FILE_CLEAR = {
    "president", "ceo", "cfo", "coo", "cto", "chairman", "portrait",
    "headshot", "greeting", "greetings", "founder", "shacho", "daihyo",
    "yakuin", "aisatsu", "kaicho",
}
_PERSON_FILE_AMBIGUOUS = {
    "message", "member", "members", "profile", "prof", "team", "person",
    "people", "director", "directors", "officer", "officers", "executive",
    "executives", "staff", "interview", "face", "speaker", "author",
}
_FILE_FILLER = {
    "main", "img", "image", "images", "pic", "photo", "visual", "pc", "sp",
    "ja", "jp", "en", "large", "small", "new", "s", "m", "l", "x", "v",
}
_LOGO_DIR_TOKENS = {
    "logo", "logos", "banner", "banners", "bnr", "icon", "icons", "header",
    "footer", "nav", "sns", "ads",
}
# compatibility: the tokens that mark a logo / UI part by themselves
_LOGO_FILE_TOKENS = _LOGO_FILE_CLEAR
_LOGO_ALT_TOKENS = {
    "logo", "logos", "logotype", "banner", "icon", "favicon", "avatar",
    "thumbnail",
}
_LOGO_ALT_JA = ("ロゴ", "バナー", "アイコン", "サムネイル", "キービジュアル",
                "メインビジュアル", "イメージ画像", "イメージ写真")
_TRACKING_TOKENS = {"pixel", "tracking", "tracker", "beacon", "analytics", "counter"}

# A person is named by a ROLE or a portrait context, never by an ordinary
# word that merely contains one (代表企業, 取締役会, メッセージングアプリ,
# "risk profile", "number of members").
_JA_NAME = r"[一-龥々]{1,4}[ 　]?[一-龥々ぁ-んァ-ヶー]{1,5}"
_PERSON_TEXT_RE = re.compile(
    r"代表取締役|社長|会長(?!社)|頭取|理事長|創業者|顔写真|近影|ごあいさつ|ご挨拶"
    r"|トップメッセージ|(?:代表|会長|トップ|役員|取締役|理事長|ceo)(?:から)?の?(?:挨拶|メッセージ)"
    r"|役員紹介|役員一覧|経営陣"
    r"|(?:取締役|執行役員?|監査役|役員|代表|理事)[\s　:：・]+" + _JA_NAME + r"(?:\s*(?:氏|さん))?$"
    r"|(?<=[一-龥ァ-ヶ])(?<!摂)氏(?![名族])|[一-龥ァ-ヶ]さん$"
    r"|\b(?:ceo|cfo|coo|chairman|message from|top message|greetings? from"
    r"|portrait|headshot|profile (?:photo|picture|image)|founder|interview with)\b"
    r"|\bpresident(?:'s)?(?=\s|$)",
    re.IGNORECASE,
)
# a caption/alt that names data is a figure even when it mentions officers
# (「役員報酬の推移」「社長の年齢分布」)
_DATA_WORD_RE = re.compile(
    r"推移|グラフ|図表|図\s*[0-9０-９]|チャート|シェア|比較|比率|構成|割合|市場|売上|件数|人数"
    r"|内訳|分布|率|数(?![一-龥])|額|調査|結果|体制図|組織図|フロー|スキーム"
    r"|\b(?:chart|graph|trends?|diagram|breakdown|ratio|share|growth|revenue|sales"
    r"|number of|by|rate|figure\s*\d)\b",
    re.IGNORECASE,
)
# words that say "this picture is a chart / diagram"
_FIGURE_WORD_RE = re.compile(
    r"推移|グラフ|図|チャート|比率|構成比|割合|内訳|分布|フロー|スキーム"
    r"|\b(?:chart|graph|trends?|diagram|breakdown|flowchart)\b",
    re.IGNORECASE,
)
_JA_NAME_WITH_TITLE_RE = re.compile(
    r"^" + _JA_NAME + r"\s*(?:氏|さん|様|先生)$"
    r"|^(?:代表取締役|社長|会長|取締役|ceo|理事長|頭取)[\s　:：・]*" + _JA_NAME + r"$"
    r"|^" + _JA_NAME + r"[\s　（(]*(?:代表取締役|社長|会長|取締役|ceo|理事長|頭取)[^\s]{0,8}[）)]?$",
    re.IGNORECASE,
)
_JA_NAME_BARE_RE = re.compile(r"^" + _JA_NAME + r"$")
_COMPANY_NAME_RE = re.compile(
    r"^(?:株式会社[^\sの]{1,24}|[^\sの]{1,24}株式会社|[^\sの]{1,24}ホールディングス"
    r"|(?:[A-Z][\w&.\-]*\s){1,3}(?:Inc|Corp|Corporation|Co\.,? ?Ltd|Ltd|LLC|Holdings|Group)\.?)$"
)
_GENERIC_ALT = {
    "image", "images", "img", "photo", "photos", "picture", "pic", "figure",
    "fig", "graph", "chart", "画像", "写真", "イメージ", "図", "グラフ", "無題",
    "untitled", "no title", "screenshot", "スクリーンショット",
}
_FILE_LIKE_RE = re.compile(r"\.(?:png|jpe?g|webp|gif|svg|bmp)$|^[A-Za-z0-9_\-.]+$")

_FIG_LABEL_RE = re.compile(
    r"(図表|図|グラフ|チャート|figure|fig\.?|chart)\s*([0-9０-９]+)", re.IGNORECASE)
_POSITIONAL_BEFORE_RE = re.compile(
    r"下図|下記の?図|下記の?グラフ|次の図|次のグラフ|以下の図|以下のグラフ|下のグラフ|下の図"
    r"|図に示す|グラフに示す|図のとおり|図の通り"
    r"|\b(?:as shown (?:below|in the (?:figure|chart|graph|diagram))"
    r"|the (?:following|below) (?:figure|chart|graph|diagram)"
    r"|(?:figure|chart|graph|diagram) below)\b",
    re.IGNORECASE,
)
_POSITIONAL_AFTER_RE = re.compile(
    r"上図|上記の?図|上記の?グラフ|上のグラフ|上の図|前掲の図"
    r"|\b(?:the (?:above|preceding) (?:figure|chart|graph|diagram)"
    r"|(?:figure|chart|graph|diagram) above)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------------

_LATIN_RE = re.compile(r"[a-z][a-z0-9]+")
_KANJI_RE = re.compile(r"[一-龥々〆]+")
_KATAKANA_RE = re.compile(r"[ァ-ヴー]{2,}")
_STOP_LATIN = {
    "the", "of", "and", "in", "for", "to", "an", "on", "by", "with", "from",
    "is", "are", "was", "were", "as", "at", "or", "be", "this", "that", "its",
    "fig", "figure", "image", "photo", "source", "http", "https", "www", "com",
    "jpg", "jpeg", "png", "webp",
}
# words every business chart carries: no evidence of a shared topic
_STOP_CJK = {
    "推移", "図表", "出典", "資料", "当社", "弊社", "概要", "年度", "単位", "億円",
    "万円", "百万", "千円", "作成", "参照", "以下", "以上", "一覧", "グラフ",
    "チャート", "データ", "イメージ",
}


def tokens(text: str) -> Set[str]:
    """Content tokens of a text: Latin words, katakana words and
    character bigrams of kanji runs (Japanese has no spaces; hiragana is
    grammar and is left out). Same idea as the character-bigram helpers
    used elsewhere in the code base, without the punctuation and particle
    bigrams that match by chance."""
    if not text:
        return set()
    text = unicodedata.normalize("NFKC", str(text)).lower()
    out: Set[str] = set()
    for w in _LATIN_RE.findall(text):
        if w not in _STOP_LATIN:
            out.add(w)
    for w in _KATAKANA_RE.findall(text):
        if w not in _STOP_CJK:
            out.add(w)
    for run in _KANJI_RE.findall(text):
        for i in range(len(run) - 1):
            bg = run[i:i + 2]
            if bg not in _STOP_CJK:
                out.add(bg)
    return out


def _name_tokens(text: str) -> List[str]:
    """Tokens of a file name / class / id: split on separators, camelCase
    and letter-digit boundaries ('mainVisual_02' -> main, visual, 02)."""
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text or "")
    text = re.sub(r"([A-Za-z])([0-9])", r"\1 \2", text)
    text = re.sub(r"([0-9])([A-Za-z])", r"\1 \2", text)
    return [t for t in re.split(r"[^a-z0-9]+", text.lower()) if t]


def _clean(text: Any, limit: int = 300) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text[:limit]


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def _resolve_src(img) -> str:
    """The real image address: lazy-load attributes win over a placeholder
    src; srcset gives the largest variant."""
    src = (img.get("src") or "").strip()
    for attr in ("data-src", "data-lazy-src", "data-original", "data-lazy"):
        lazy = (img.get(attr) or "").strip()
        if lazy and (not src or src.startswith("data:")):
            src = lazy
    if not src or src.startswith("data:"):
        srcset = (img.get("srcset") or img.get("data-srcset") or "").strip()
        best, best_w = "", -1.0
        for part in srcset.split(","):
            bits = part.strip().split()
            if not bits:
                continue
            try:
                w = float(bits[1].rstrip("wx")) if len(bits) > 1 else 0.0
            except ValueError:
                w = 0.0
            if w > best_w:
                best, best_w = bits[0], w
        if best:
            src = best
    return src


def _int_attr(value: Any) -> Optional[int]:
    try:
        text = str(value).strip().lower()
        if not text or text.endswith("%"):
            return None
        return int(float(text.rstrip("px")))
    except (ValueError, TypeError):
        return None


def _cue_in_name(name: str, clear: Set[str], ambiguous: Set[str],
                 filler: Set[str]) -> str:
    """The cue that marks one class name / id / file stem ('' = none).

    A clear cue counts wherever it stands. An ambiguous one counts only
    when nothing but cues is left once filler tokens and numbers are set
    aside, or when the name holds two cues."""
    toks = _name_tokens(name)
    if not toks:
        return ""
    hit = next((t for t in toks if t in clear), "")
    if hit:
        return hit
    joined = "".join(toks)
    hit = next((w for w in _LAYOUT_JOINED if w in joined), "")
    if hit:
        return hit
    cues = [t for t in toks if t in ambiguous]
    if not cues:
        return ""
    rest = [t for t in toks if t not in ambiguous and t not in filler and not t.isdigit()]
    if not rest or len(set(cues)) >= 2:
        return cues[0]
    return ""


def _class_names(el) -> List[str]:
    classes = el.get("class") or []
    if isinstance(classes, str):
        classes = classes.split()
    return [c for c in list(classes) + [el.get("id") or ""] if c]


def _container_cue(el) -> str:
    """Why this element is not article content ('' when it is)."""
    name = (getattr(el, "name", "") or "").lower()
    if name in _DROP_TAGS:
        return name
    role = (el.get("role") or "").strip().lower()
    if role in _DROP_ROLES:
        return f"role={role}"
    for cls in _class_names(el):
        cue = _cue_in_name(cls, _LAYOUT_CLEAR, _LAYOUT_AMBIGUOUS, _LAYOUT_FILLER)
        if cue:
            return cue
    return ""


def _main_root(soup):
    """<main> / a single <article> / [role=main] when the page has one."""
    root = soup.find("main")
    if root is not None:
        return root
    articles = soup.find_all("article")
    if len(articles) == 1:
        return articles[0]
    return soup.find(attrs={"role": "main"})


def _caption_of(img) -> Tuple[str, bool]:
    """(caption text, inside <figure>)."""
    figure = img.find_parent("figure")
    if figure is not None:
        cap = figure.find("figcaption")
        return (_clean(cap.get_text(" ", strip=True)) if cap else ""), True
    # caption blocks of common CMS markup (<p class="wp-caption-text">, .caption)
    parent = img.parent
    for _ in range(2):
        if parent is None or getattr(parent, "name", None) in (None, "body", "main", "article"):
            break
        for child in parent.find_all(True, recursive=False):
            classes = child.get("class") or []
            if isinstance(classes, str):
                classes = classes.split()
            if any(t in ("caption", "figcaption", "cap") for t in _name_tokens(" ".join(classes))):
                text = _clean(child.get_text(" ", strip=True))
                if text:
                    return text, False
        parent = parent.parent
    return "", False


def _text_without_figures(el) -> str:
    parts = []
    for s in el.find_all(string=True):
        if s.find_parent(["figcaption", "script", "style"]) is None:
            parts.append(str(s))
    return re.sub(r"\s+", " ", " ".join(parts))


def _figure_label(text: str) -> str:
    m = _FIG_LABEL_RE.search(unicodedata.normalize("NFKC", text or ""))
    if not m:
        return ""
    return f"{m.group(1).lower().rstrip('.')}{m.group(2)}"


def _sentence_with(text: str, label_re) -> str:
    for sent in re.split(r"(?<=[。．.!?！？])\s*", text):
        if label_re.search(unicodedata.normalize("NFKC", sent)):
            return _clean(sent)
    return ""


def extract_page_images(html, page_url: str, page_title: str = "") -> List[Dict[str, Any]]:
    """Every <img> of a page as a dict with its context, in page order.

    `html` is the page HTML (str/bytes) or an already parsed soup (not
    modified). Images that can be ruled out from the markup alone carry
    `reject_reason` (layout region, logo/person cue, no context ...); the
    others are candidates for `score_candidate`.
    """
    from bs4 import BeautifulSoup

    soup = html if hasattr(html, "find_all") else BeautifulSoup(html or "", "html.parser")
    if not page_title:
        t = soup.find("title")
        page_title = _clean(t.get_text(" ", strip=True)) if t else ""
    site_name = ""
    meta = soup.find("meta", attrs={"property": "og:site_name"})
    if meta is not None:
        site_name = _clean(meta.get("content"))

    root = _main_root(soup)
    body_text = None  # built on first use

    out: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for order, img in enumerate(soup.find_all("img")):
        raw_src = _resolve_src(img)
        if not raw_src:
            continue
        if raw_src.startswith("data:"):
            out.append({"src": raw_src[:60], "page_url": page_url, "page_title": page_title,
                        "order": order, "reject_reason": REASON_DATA_URI})
            continue
        src = urljoin(page_url or "", raw_src)
        if src in seen:
            continue
        seen.add(src)

        caption, in_figure = _caption_of(img)
        classes = img.get("class") or []
        if isinstance(classes, str):
            classes = classes.split()
        cand: Dict[str, Any] = {
            "src": src,
            "alt": _clean(img.get("alt")),
            "title": _clean(img.get("title")),
            "page_url": page_url,
            "page_title": page_title,
            "figcaption": caption,
            "in_figure": in_figure,
            "heading": "",
            "para_before": "",
            "para_after": "",
            "referred": False,
            "reference": "",
            "width": _int_attr(img.get("width")),
            "height": _int_attr(img.get("height")),
            "order": order,
            "img_class": _clean(" ".join(list(classes) + [img.get("id") or ""]), 120),
        }
        out.append(cand)

        # --- where the image sits -------------------------------------
        cue = ""
        inside_root = root is None
        for parent in img.parents:
            if parent is root:
                inside_root = True
            if getattr(parent, "name", None) in (None, "[document]", "html", "body"):
                continue
            cue = _container_cue(parent)
            if cue:
                break
        if cue:
            cand["reject_reason"] = REASON_LAYOUT
            cand["reject_detail"] = cue
            continue
        if not inside_root:
            cand["reject_reason"] = REASON_OUTSIDE_MAIN
            continue

        # --- nearest heading / paragraphs ------------------------------
        heading_dist = para_dist = None
        steps = 0
        for el in img.previous_elements:
            steps += 1
            if steps > 600:
                break
            name = getattr(el, "name", None)
            if name in _HEADINGS and heading_dist is None:
                cand["heading"] = _clean(el.get_text(" ", strip=True), 120)
                heading_dist = steps
            elif name == "p" and para_dist is None:
                text = _clean(el.get_text(" ", strip=True))
                if len(text) >= 8:
                    cand["para_before"] = text
                    para_dist = steps
            if heading_dist is not None and para_dist is not None:
                break
        nxt = img.find_next("p")
        if nxt is not None and nxt.find_parent("figcaption") is None:
            cand["para_after"] = _clean(nxt.get_text(" ", strip=True))

        # --- does the body text refer to it? ----------------------------
        label = _figure_label(caption) or _figure_label(cand["alt"])
        if label:
            if body_text is None:
                body_text = _text_without_figures(root if root is not None else soup)
            m = re.match(r"([^\d]+)(\d+)", label)
            label_re = re.compile(
                re.escape(m.group(1)) + r"\.?\s*" + m.group(2) + r"(?!\d)", re.IGNORECASE)
            sent = _sentence_with(body_text, label_re)
            if sent:
                cand["referred"], cand["reference"] = True, sent
        if not cand["referred"]:
            # a paragraph directly before the image (no heading in between)
            adjacent = para_dist is not None and (heading_dist is None or para_dist < heading_dist)
            if adjacent and _POSITIONAL_BEFORE_RE.search(cand["para_before"]):
                cand["referred"], cand["reference"] = True, cand["para_before"]
            elif _POSITIONAL_AFTER_RE.search(cand["para_after"]):
                cand["referred"], cand["reference"] = True, cand["para_after"]

        reason, detail = pre_reject(cand, site_name=site_name)
        if reason:
            cand["reject_reason"] = reason
            if detail:
                cand["reject_detail"] = detail
    return out


# ---------------------------------------------------------------------------
# Reject rules that need no download
# ---------------------------------------------------------------------------

def _path_parts(src: str) -> Tuple[str, List[str]]:
    """(file stem, directory names) of an image URL."""
    try:
        path = unquote(urlparse(src or "").path)
    except Exception:
        path = src or ""
    parts = [p for p in path.split("/") if p]
    if not parts:
        return "", []
    stem = re.sub(r"\.[A-Za-z0-9]{2,5}$", "", parts[-1])
    return stem, parts[:-1]


def _extension(src: str) -> str:
    try:
        path = urlparse(src or "").path.lower()
    except Exception:
        path = (src or "").lower()
    m = re.search(r"\.([a-z0-9]{2,5})$", path)
    return m.group(1) if m else ""


def is_meaningful_alt(text: str) -> bool:
    """An alt/title that says something (not a file name or 'image')."""
    text = (text or "").strip()
    if not text or text.lower() in _GENERIC_ALT:
        return False
    if _FILE_LIKE_RE.search(text):
        return False
    return bool(tokens(text))


def is_person_name(text: str, person_context: bool = False) -> bool:
    """A text that is only a person's name.

    Two short words side by side are a name only on positive evidence: a
    title or honorific next to them (「山田 太郎氏」「代表取締役 山田太郎」),
    or — `person_context` — a surrounding profile / message block.
    「市場 規模」 or 「国内 シェア」 are never names."""
    text = unicodedata.normalize("NFKC", (text or "")).strip()
    if not text or _DATA_WORD_RE.search(text):
        return False
    if _JA_NAME_WITH_TITLE_RE.match(text):
        return True
    return bool(person_context and len(text) <= 12 and _JA_NAME_BARE_RE.match(text))


def _person_in_text(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    if _DATA_WORD_RE.search(text):
        return ""
    m = _PERSON_TEXT_RE.search(text)
    return m.group(0) if m else ""


def pre_reject(cand: Dict[str, Any], site_name: str = "") -> Tuple[str, str]:
    """(reason code, matched cue) when the markup alone rules the image
    out, ('', '') otherwise."""
    src = cand.get("src") or ""
    alt = (cand.get("alt") or cand.get("suggested_caption") or "").strip()
    title = (cand.get("title") or "").strip()
    caption = (cand.get("figcaption") or "").strip()
    heading = (cand.get("heading") or "").strip()

    if src.startswith("data:"):
        return REASON_DATA_URI, ""
    ext = _extension(src)
    if ext == "svg":
        return REASON_SVG, ""
    if ext == "gif":
        return REASON_GIF, ""

    stem, dirs = _path_parts(src)
    file_tokens = _name_tokens(stem)
    dir_tokens = [t for d in dirs for t in _name_tokens(d)]
    w, h = cand.get("width"), cand.get("height")
    if (w is not None and w <= 3) or (h is not None and h <= 3):
        return REASON_TRACKING, "declared size"
    hit = next((t for t in file_tokens + dir_tokens if t in _TRACKING_TOKENS), "")
    if hit:
        return REASON_TRACKING, hit
    if (w is not None and w < 100) or (h is not None and h < 100):
        return REASON_TOO_SMALL, "declared size"

    # --- person cues ----------------------------------------------------
    file_cue = _cue_in_name(
        stem, _PERSON_FILE_CLEAR | _LOGO_FILE_CLEAR,
        _PERSON_FILE_AMBIGUOUS | _LOGO_FILE_AMBIGUOUS, _FILE_FILLER)
    person_file = next((t for t in file_tokens
                        if t in _PERSON_FILE_CLEAR or t in _PERSON_FILE_AMBIGUOUS), "")
    if file_cue and person_file:
        return REASON_PERSON, f"file:{person_file}"
    heading_cue = _person_in_text(heading)
    for label, text in (("alt", alt), ("title", title), ("caption", caption)):
        if is_person_name(text, person_context=bool(heading_cue)):
            return REASON_PERSON, f"{label}:name"
        hit = _person_in_text(text)
        if hit:
            return REASON_PERSON, f"{label}:{hit}"
    if heading_cue and not caption and not _DATA_WORD_RE.search(alt):
        # a picture under 「トップメッセージ」 is the speaker, unless the
        # page captions it as a figure
        return REASON_PERSON, f"heading:{heading_cue}"

    # --- logo / banner / hero cues ---------------------------------------
    if file_cue:
        return REASON_LOGO, f"file:{file_cue}"
    hit = next((t for t in dir_tokens if t in _LOGO_DIR_TOKENS), "")
    if hit:
        return REASON_LOGO, f"dir:{hit}"
    for cls in (cand.get("img_class") or "").split():
        hit = (_cue_in_name(cls, _LAYOUT_CLEAR, _LAYOUT_AMBIGUOUS, _LAYOUT_FILLER)
               or _cue_in_name(cls, _LOGO_FILE_CLEAR, _LOGO_FILE_AMBIGUOUS, _FILE_FILLER))
        if hit:
            return REASON_LOGO, f"class:{hit}"
    for label, text in (("alt", alt), ("title", title)):
        hit = next((t for t in _name_tokens(text) if t in _LOGO_ALT_TOKENS), "")
        if not hit:
            hit = next((wd for wd in _LOGO_ALT_JA if wd in text), "")
        if hit:
            return REASON_LOGO, f"{label}:{hit}"
    if not caption and alt:
        if site_name and alt == site_name.strip():
            return REASON_LOGO, "alt:site name"
        if _COMPANY_NAME_RE.match(alt) and not _DATA_WORD_RE.search(alt):
            return REASON_LOGO, "alt:company name"

    # --- nothing on the page says what the picture shows -----------------
    if not caption and not cand.get("referred") \
            and not is_meaningful_alt(alt) and not is_meaningful_alt(title):
        return REASON_NO_CONTEXT, ""
    return "", ""


def is_noise_image_url(src: str, alt: str = "") -> bool:
    """URL/alt check alone (logo, icon, tracking, svg/gif ...)."""
    reason, _ = pre_reject({"src": src, "alt": alt, "figcaption": "-"})
    return bool(reason)


# ---------------------------------------------------------------------------
# Reject rules on the downloaded picture
# ---------------------------------------------------------------------------

# One picture is decoded at a time: chapters are processed in parallel
# and a decoded 25 MP image is ~75 MB.
_DECODE_LOCK = threading.Lock()


def says_figure(cand: Dict[str, Any]) -> bool:
    """The page itself calls the picture a chart or diagram: the body
    refers to it, or its alt / title names one (「…の推移」「…の内訳」)."""
    if cand.get("referred"):
        return True
    text = f"{cand.get('alt') or ''} {cand.get('title') or ''}"
    return bool(_FIGURE_WORD_RE.search(unicodedata.normalize("NFKC", text)))


def inspect_image_bytes(raw: bytes, has_caption: bool = False,
                        figure_context: bool = False) -> Tuple[str, Dict[str, Any]]:
    """(reason code or '', measured properties) for a downloaded image.

    Without PIL the picture cannot be inspected and is rejected: an
    unchecked image is exactly how logos got into reports. The size is
    read from the header and checked BEFORE any pixel is decoded (a small
    file can declare a huge canvas); the colour analysis works on a
    reduced copy.
    """
    props: Dict[str, Any] = {}
    try:
        from PIL import Image
    except ImportError:
        return REASON_PIL_MISSING, props
    if not raw or len(raw) < MIN_IMAGE_BYTES:
        props["bytes"] = len(raw or b"")
        return REASON_TOO_SMALL, props
    import warnings
    bomb_errors = tuple(e for e in (getattr(Image, "DecompressionBombError", None),
                                    getattr(Image, "DecompressionBombWarning", None)) if e)
    try:
        with warnings.catch_warnings():
            # PIL's own pixel guard, as an error, for this call only (the
            # process-wide setting is left alone)
            if getattr(Image, "DecompressionBombWarning", None) is not None:
                warnings.simplefilter("error", Image.DecompressionBombWarning)
            im = Image.open(io.BytesIO(raw))
    except bomb_errors:
        return REASON_TOO_LARGE, props
    except Exception:
        return REASON_UNDECODABLE, props
    try:
        with im:
            w, h = im.size                      # header only, nothing decoded
            props.update(width=w, height=h, format=im.format or "")
            if w * h > MAX_IMAGE_PIXELS:
                return REASON_TOO_LARGE, props
            if (im.format or "").upper() == "GIF" or getattr(im, "n_frames", 1) > 1:
                return REASON_GIF, props
            if w < MIN_IMAGE_WIDTH or h < MIN_IMAGE_HEIGHT:
                return REASON_TOO_SMALL, props
            wide, tall = w / max(1, h), h / max(1, w)
            if max(wide, tall) > MAX_RATIO_WITH_CAPTION:
                return REASON_ASPECT, props
            if not has_caption and (wide > MAX_WIDE_RATIO or tall > MAX_TALL_RATIO):
                return REASON_ASPECT, props
            if has_caption or figure_context:
                # a captioned figure is content the page vouches for, and
                # so is one the page calls a chart; line charts and
                # diagrams are few-coloured too (`figure_context` lifts
                # only this colour test, not the shape limits above)
                return "", props
            with _DECODE_LOCK:
                # JPEG: decode at a reduced scale. Others: shrink in the
                # file's own mode first (no full-size RGBA copy).
                # Nearest-neighbour: smoothing would invent in-between
                # colours along every edge of a flat logo.
                try:
                    im.draft("RGB", (192, 192))
                except Exception:
                    pass
                im.thumbnail((96, 96), Image.NEAREST)
                data = im.convert("RGBA").tobytes()
    except Exception:
        return REASON_UNDECODABLE, props
    pixels = [tuple(data[i:i + 4]) for i in range(0, len(data), 4)]

    total = max(1, len(pixels))
    opaque = [(r >> 4, g >> 4, b >> 4) for r, g, b, a in pixels if a >= 32]
    transparent = 1.0 - len(opaque) / total
    counts: Dict[Tuple[int, int, int], int] = {}
    for px in opaque:
        counts[px] = counts.get(px, 0) + 1
    # "colours" = how many colours it takes to cover 95% of the picture
    # (a photograph needs hundreds, a flat logo two or three)
    colours, covered = 0, 0
    for c in sorted(counts.values(), reverse=True):
        colours += 1
        covered += c
        if covered >= 0.95 * len(opaque):
            break
    dominant = (max(counts.values()) / len(opaque)) if opaque else 1.0
    props.update(transparent=round(transparent, 3), colours=colours,
                 dominant=round(dominant, 3))
    if transparent >= 0.30:
        return REASON_LOGO_LIKE, props
    if colours <= 3:
        return REASON_LOGO_LIKE, props
    if dominant >= 0.90 and colours <= 6 and max(w, h) < 600:
        return REASON_LOGO_LIKE, props
    return "", props


# ---------------------------------------------------------------------------
# Relevance (text only)
# ---------------------------------------------------------------------------

def build_section_profiles(
    sections: Dict[str, Iterable[Tuple[str, float]]],
) -> Dict[str, Dict[str, float]]:
    """{section id: {token: weight}} from weighted texts per chapter
    (title 3, description/queries/summary 2, body and claims 1). Tokens
    that most chapters share (the report's subject) count less: they say
    the image belongs to the report, not to which chapter."""
    profiles: Dict[str, Dict[str, float]] = {}
    for sid, texts in sections.items():
        prof: Dict[str, float] = {}
        for text, weight in texts:
            for tok in tokens(text):
                if weight > prof.get(tok, 0.0):
                    prof[tok] = float(weight)
        profiles[sid] = prof
    n = len(profiles)
    if n >= 3:
        df: Dict[str, int] = {}
        for prof in profiles.values():
            for tok in prof:
                df[tok] = df.get(tok, 0) + 1
        for prof in profiles.values():
            for tok in prof:
                if df[tok] / n > 0.6:
                    prof[tok] *= 0.6
    return profiles


def context_sources(cand: Dict[str, Any]) -> Dict[str, str]:
    """The texts that describe a candidate, by source name."""
    alt = cand.get("alt") or cand.get("suggested_caption") or ""
    title = cand.get("title") or ""
    out = {
        "figcaption": cand.get("figcaption") or "",
        "alt": alt if is_meaningful_alt(alt) else "",
        "title": title if (is_meaningful_alt(title) and title != alt) else "",
        "reference": (cand.get("reference") or "") if cand.get("referred") else "",
        "heading": cand.get("heading") or "",
        "page_title": cand.get("page_title") or "",
    }
    return {k: v for k, v in out.items() if v}


def strong_sources(cand: Dict[str, Any]) -> List[str]:
    """Context sources that can carry an image by themselves: a figure
    caption, a reference from the body text, or an alt of real words."""
    src = context_sources(cand)
    out = []
    if len(tokens(src.get("figcaption", ""))) >= 2:
        out.append("figcaption")
    if src.get("reference"):
        out.append("reference")
    if len(tokens(src.get("alt", ""))) >= MIN_ALT_TOKENS:
        out.append("alt")
    return out


def score_candidate(cand: Dict[str, Any], profile: Dict[str, float]) -> Dict[str, Any]:
    """Relevance of one candidate to one chapter.

    Per context source: the share of its tokens found in the chapter
    profile (weighted by where the chapter uses the token), times the
    source weight; sources combine as a noisy-or. Small bonuses for
    <figure>, a caption and a reference from the body.
    """
    sources = context_sources(cand)
    strong = strong_sources(cand)
    combined = 1.0
    used: Dict[str, float] = {}
    matched: Set[str] = set()
    strong_matches = 0
    for name, weight in SOURCE_WEIGHTS:
        toks = tokens(sources.get(name, ""))
        if not toks:
            continue
        hits = toks & profile.keys()
        if not hits:
            continue
        denom = 3.0 * min(max(len(toks), 4), 12)
        cov = min(1.0, sum(profile[t] for t in hits) / denom)
        part = weight * cov
        combined *= (1.0 - part)
        used[name] = round(part, 3)
        matched |= hits
        if name in strong:
            strong_matches = max(strong_matches, len(hits))
    score = 1.0 - combined
    if score > 0:
        if cand.get("in_figure"):
            score += 0.05
        if cand.get("figcaption"):
            score += 0.05
        if cand.get("referred"):
            score += 0.05
    return {
        "score": round(min(1.0, score), 3),
        "used": used,
        "matched": sorted(matched)[:12],
        "strong": strong,
        "strong_matches": strong_matches,
    }


def best_section(
    cand: Dict[str, Any],
    profiles: Dict[str, Dict[str, float]],
    min_score: float = DEFAULT_MIN_SCORE,
    origin: str = "",
) -> Tuple[Optional[str], Dict[str, Any], str]:
    """(section id, score details, reject reason). The chapter with the
    highest score wins; on a tie, the chapter whose research found the
    page. No chapter -> (None, best details, reason)."""
    if not strong_sources(cand):
        return None, {"score": 0.0, "used": {}, "matched": [], "strong": [],
                      "strong_matches": 0}, REASON_WEAK_CONTEXT
    best_sid, best = None, None
    for sid, prof in profiles.items():
        res = score_candidate(cand, prof)
        key = (res["score"], 1 if sid == origin else 0)
        if best is None or key > (best["score"], 1 if best_sid == origin else 0):
            best_sid, best = sid, res
    if best is None:
        return None, {"score": 0.0, "used": {}, "matched": [], "strong": [],
                      "strong_matches": 0}, REASON_LOW_RELEVANCE
    if best["score"] < min_score or best["strong_matches"] < MIN_STRONG_MATCHES:
        return None, best, REASON_LOW_RELEVANCE
    return best_sid, best, ""


# ---------------------------------------------------------------------------
# Helpers for callers
# ---------------------------------------------------------------------------

def order_for_storage(images: Iterable[Dict[str, Any]], limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Candidates first (captioned / referred ones ahead, then page
    order), rejected ones last, so a storage cap never drops a real
    figure in favour of a logo that came earlier in the page."""
    def rank(item):
        idx, img = item
        if img.get("reject_reason"):
            return (2, idx)
        strong = bool(img.get("figcaption") or img.get("referred"))
        return (0 if strong else 1, idx)
    ordered = [img for _, img in sorted(
        ((i, im) for i, im in enumerate(images) if isinstance(im, dict) and im.get("src")),
        key=rank)]
    return ordered if limit is None else ordered[:limit]


def page_images_for_storage(html, page_url: str, page_title: str = "",
                            limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """What a search client stores for a page: `extract_page_images`
    ordered by `order_for_storage`."""
    try:
        return order_for_storage(extract_page_images(html, page_url, page_title), limit)
    except Exception:
        return []


def usable_image_urls(images: Iterable[Dict[str, Any]]) -> List[str]:
    """Addresses of the stored images that were not ruled out."""
    return [img.get("src", "") for img in images or []
            if isinstance(img, dict) and img.get("src") and not img.get("reject_reason")]


_PLAIN_TRANSLATION = str.maketrans({
    "[": "［", "]": "］", "<": "＜", ">": "＞", "\\": "＼", "*": "＊",
    "`": "'", "|": "｜", "\r": " ", "\n": " ", "\t": " ",
})


def plain_text(text: Any, limit: int = 0) -> str:
    """Page text made safe to print in any report format: characters
    that Markdown or HTML would read as markup are replaced by their
    full-width forms, line breaks and control characters by a space.
    Text taken from a web page (figcaption, alt, page title) must never
    be able to add links, images or tags to the report."""
    text = str(text or "").translate(_PLAIN_TRANSLATION)
    text = "".join(ch if ch.isprintable() else " " for ch in text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit] if limit else text


def caption_base(cand: Dict[str, Any]) -> str:
    """Caption text for an accepted image: the page's caption, else its
    alt/title; never a person's name by itself; never markup."""
    person_context = bool(_person_in_text(cand.get("heading") or ""))
    for text in (cand.get("figcaption"), cand.get("alt") or cand.get("suggested_caption"),
                 cand.get("title")):
        text = _clean(text, 160)
        if text and not is_person_name(text, person_context) \
                and (text == _clean(cand.get("figcaption"), 160) or is_meaningful_alt(text)):
            return plain_text(text)
    return ""


def image_limit(body_chars: Optional[int], chars_per_image: int = 1000,
                explicit_max: Optional[int] = None, fallback: int = 2) -> int:
    """Upper bound of web images for one chapter: one per
    `chars_per_image` characters of body text (at least 1), never more
    than an explicitly set maximum. Unknown body length -> `fallback`.
    An upper bound, not a target."""
    if body_chars is None or body_chars <= 0 or not chars_per_image or chars_per_image <= 0:
        limit = fallback
    else:
        limit = max(1, int(body_chars) // int(chars_per_image))
    if explicit_max is not None:
        limit = min(limit, max(0, int(explicit_max)))
    return limit
