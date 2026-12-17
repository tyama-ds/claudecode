"""
Figure and Table Generator - Add figures and tables to research reports.

This module provides functionality to:
- Extract relevant images from referenced web pages
- Identify and extract numerical data for tables (LLM + pattern + HTML parsing)
- Generate matplotlib charts with LLM-recommended chart types
- Support PIE, LINE, BAR, AREA, SCATTER, STACKED_BAR, HORIZONTAL_BAR charts
- Add figures and tables to existing reports (Markdown, DOCX, PDF)
"""

import io
import os
import re
import json
import base64
import hashlib
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from urllib.parse import urlparse, urljoin, urlsplit

import requests
from ..utils.concurrency import ContextThreadPoolExecutor
from ..utils.url_guard import check_public_http_url, UNRESOLVED
from . import web_images

# session entries carrying this key are layer chapters (考察 / 付録E) added
# after the figure stage; the same string as insight.models.LAYER_MARKER.
# They are never a source of images, image context or tables.
_LAYER_MARKER = "layer_chapter"


class BlockedUrl(Exception):
    """A URL (or a redirect target) that is not a public http(s) address."""


class FigureType(str, Enum):
    """Types of figures."""
    IMAGE = "image"          # Image from web source
    CHART = "chart"          # Generated matplotlib chart
    DIAGRAM = "diagram"      # Diagram or flowchart


class ChartType(str, Enum):
    """Types of charts that can be generated."""
    LINE = "line"
    BAR = "bar"
    PIE = "pie"
    AREA = "area"
    SCATTER = "scatter"
    STACKED_BAR = "stacked_bar"
    HORIZONTAL_BAR = "horizontal_bar"


@dataclass
class Figure:
    """A figure (image or chart) for the report."""
    figure_id: str
    figure_type: FigureType
    title: str
    caption: str
    source_url: Optional[str] = None
    source_title: Optional[str] = None
    section_id: str = ""
    image_path: Optional[Path] = None
    image_data: Optional[bytes] = None
    alt_text: str = ""
    width: Optional[int] = None
    height: Optional[int] = None
    # Structured chart semantics (labels/values/axes/unit/annotation):
    # part of the SEMANTIC MANIFEST, so a change to the plotted numbers
    # after the freeze changes the manifest hash and is detected.
    chart_data: Optional[Dict[str, Any]] = None
    # Figure-first plan (figure_first.FigureFirst): the global number
    # (図N), where the figure goes ("body" | "appendix"), its HTML anchor
    # ("fig-N") and its id in figure_plan.json / figure_registry.json.
    # All unset without a plan: nothing reads them and to_dict() is the
    # dictionary it always was.
    number: Optional[int] = None
    placement: Optional[str] = None
    anchor: Optional[str] = None
    plan_id: Optional[str] = None
    # one line: what the figure shows (printed in the appendix)
    shows: Optional[str] = None
    # optional image model (VLM), web images only: what it classified the
    # image as ({"class", "confidence", ...}) and what it read from it
    # (vision.use.VisionUse.read_chart; printed only in 付録E as an
    # estimate). Never part of caption / alt_text / chart_data and never
    # read by the semantic manifest. Unset without a VLM: to_dict() is
    # the dictionary it always was.
    vlm: Optional[Dict[str, Any]] = None
    vlm_estimate: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        data = {
            "figure_id": self.figure_id,
            "figure_type": self.figure_type.value,
            "title": self.title,
            "caption": self.caption,
            "source_url": self.source_url,
            "source_title": self.source_title,
            "section_id": self.section_id,
            "image_path": str(self.image_path) if self.image_path else None,
            "alt_text": self.alt_text,
            "width": self.width,
            "height": self.height,
            "chart_data": self.chart_data,
        }
        for key in ("number", "placement", "anchor", "plan_id", "shows", "vlm", "vlm_estimate"):
            if getattr(self, key) is not None:
                data[key] = getattr(self, key)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Figure":
        """Rebuild a figure from figures_tables.json (image bytes are not
        stored: the file at image_path is read back when inserted)."""
        try:
            ftype = FigureType(data.get("figure_type") or "image")
        except ValueError:
            ftype = FigureType.IMAGE
        path = data.get("image_path")
        return cls(
            figure_id=str(data.get("figure_id") or ""), figure_type=ftype,
            title=str(data.get("title") or ""), caption=str(data.get("caption") or ""),
            source_url=data.get("source_url"), source_title=data.get("source_title"),
            section_id=str(data.get("section_id") or ""),
            image_path=Path(path) if path else None, image_data=None,
            alt_text=str(data.get("alt_text") or ""),
            width=data.get("width"), height=data.get("height"),
            chart_data=data.get("chart_data"),
            number=data.get("number"), placement=data.get("placement"),
            anchor=data.get("anchor"), plan_id=data.get("plan_id"), shows=data.get("shows"),
            vlm=data.get("vlm") if isinstance(data.get("vlm"), dict) else None,
            vlm_estimate=(data.get("vlm_estimate")
                          if isinstance(data.get("vlm_estimate"), dict) else None),
        )


@dataclass
class TableData:
    """Data for a table."""
    table_id: str
    title: str
    caption: str
    headers: List[str]
    rows: List[List[Any]]
    source_url: Optional[str] = None
    source_title: Optional[str] = None
    section_id: str = ""
    data_type: str = "general"  # general, time_series, comparison, distribution, correlation
    unit: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "table_id": self.table_id,
            "title": self.title,
            "caption": self.caption,
            "headers": self.headers,
            "rows": self.rows,
            "source_url": self.source_url,
            "source_title": self.source_title,
            "section_id": self.section_id,
            "data_type": self.data_type,
            "unit": self.unit,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TableData":
        return cls(
            table_id=str(data.get("table_id") or ""), title=str(data.get("title") or ""),
            caption=str(data.get("caption") or ""),
            headers=[str(h) for h in (data.get("headers") or [])],
            rows=[list(r) for r in (data.get("rows") or [])],
            source_url=data.get("source_url"), source_title=data.get("source_title"),
            section_id=str(data.get("section_id") or ""),
            data_type=str(data.get("data_type") or "general"), unit=data.get("unit"),
        )


@dataclass
class FigureTableCollection:
    """Collection of figures and tables for a report."""
    figures: List[Figure] = field(default_factory=list)
    tables: List[TableData] = field(default_factory=list)
    charts: List[Figure] = field(default_factory=list)  # Generated charts

    def get_figures_for_section(self, section_id: str) -> List[Figure]:
        """Get all figures for a section."""
        return [f for f in self.figures if f.section_id == section_id]

    def get_tables_for_section(self, section_id: str) -> List[TableData]:
        """Get all tables for a section."""
        return [t for t in self.tables if t.section_id == section_id]

    def get_charts_for_section(self, section_id: str) -> List[Figure]:
        """Get all charts for a section."""
        return [c for c in self.charts if c.section_id == section_id]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FigureTableCollection":
        """The collection saved as figures_tables.json (a resumed run
        reuses the generated figures instead of regenerating them)."""
        return cls(
            figures=[Figure.from_dict(d) for d in (data.get("figures") or [])],
            tables=[TableData.from_dict(d) for d in (data.get("tables") or [])],
            charts=[Figure.from_dict(d) for d in (data.get("charts") or [])],
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "figures": [f.to_dict() for f in self.figures],
            "tables": [t.to_dict() for t in self.tables],
            "charts": [c.to_dict() for c in self.charts],
        }


# ============================================================================
# Chart Style Configuration
# ============================================================================

# Professional color palette (colorblind-friendly)
CHART_COLORS = [
    "#4C78A8",  # Steel Blue
    "#F58518",  # Orange
    "#E45756",  # Red
    "#72B7B2",  # Teal
    "#54A24B",  # Green
    "#EECA3B",  # Yellow
    "#B279A2",  # Purple
    "#FF9DA6",  # Pink
    "#9D755D",  # Brown
    "#BAB0AC",  # Gray
]

PIE_COLORS = [
    "#4C78A8",
    "#F58518",
    "#E45756",
    "#72B7B2",
    "#54A24B",
    "#EECA3B",
    "#B279A2",
    "#FF9DA6",
    "#9D755D",
    "#BAB0AC",
]


def _add_docx_picture(run, path, Inches) -> None:
    """5.5 in wide, as before — but a tall chart is fitted to the page
    height (8 in), as the PDF does, instead of running off the page."""
    try:
        from PIL import Image as _PILImage
        with _PILImage.open(str(path)) as im:
            w, h = im.size
        if w and 5.5 * h / w > 8.0:
            run.add_picture(str(path), height=Inches(8.0))
            return
    except Exception:
        pass
    run.add_picture(str(path), width=Inches(5.5))


# ============================================================================
# Figure numbering and caption blocks (every report format)
#
# A placed figure (chart or image) gets "図N　タイトル" / "Figure N. Title"
# ABOVE it and ONE caption block below it: the caption text, then the
# 「見るべき点: …」 line once. N follows the order the figures appear in the
# report. The number is a RENDERING detail added where the figure is
# placed — never stored in Figure.title / Figure.caption, which are frozen
# into the semantic manifest (and its hash).
# ============================================================================

JUDGMENT_LABELS = {"ja": "見るべき点: ", "en": "Key point: "}
# where the judgment starts inside a stored caption ("…　見るべき点: …")
_JUDGMENT_SPLIT_RE = re.compile(r"[\s　]*(?=(?:見るべき点|Key point)[ \t]*[:：])")

# Back matter the report renderers write after the chapters. Any unnumbered
# heading at a chapter's level or above ends the chapter; these end it
# even as a deeper heading (generic words only as the whole heading, so a
# chapter's own '### 品質の比較' is not mistaken for back matter).
BACK_MATTER_RE = re.compile(
    r"^\s*(?:付録|Appendix\b|処理中の警告|Processing Warnings\b|"
    r"Verification Summary\b|検証(?:サマリー?|の概要)|"
    r"(?:Source )?Quality Summary\b|(?:ソース|情報源)?品質(?:サマリー?|の概要)|"
    r"フェルミ推定|Fermi Estimation\b|一貫性チェック|Consistency Check\b|"
    r"その他の図表|Additional Figures\b|"
    # the report-wide limitations note the finalization appends to the
    # last chapter ends that chapter's own body
    r"調査上の限界|Research Limitations\b|"
    r"(?:参考文献|引用文献|References|Sources|Bibliography|用語集|Glossary|図表一覧|"
    r"Figures and Tables)\s*$)", re.I)

# The heading of the appendix that lists the figures a figure-first plan
# did not place in the body. It starts with 付録 / Appendix, so
# BACK_MATTER_RE (and with it _ends_chapter) already reads it as back matter.
APPENDIX_FIGURES_HEADING = {"ja": "付録：本文で使わなかった図", "en": "Appendix: Figures not used in the text"}


def _figure_layout():
    """report.figure_layout (numbering and placement of a figure-first
    collection), or None when it is not installed."""
    try:
        from . import figure_layout
        return figure_layout
    except ImportError:
        return None


def _planned_number(fig) -> int:
    """The figure's number in a figure-first plan (0: none — the figure
    is numbered by the running counter, as always)."""
    n = getattr(fig, "number", None)
    return int(n) if isinstance(n, int) and not isinstance(n, bool) and n > 0 else 0

# a chapter heading's number ("1. 市場" / "1.2 競合")
_CHAPTER_NUMBER_RE = re.compile(r"^(\d+(?:\.\d+)?)[.\s]")


def judgment_label(language: str = "ja") -> str:
    """The label of the judgment line under a chart (「見るべき点: 」)."""
    return JUDGMENT_LABELS["ja"] if language == "ja" else JUDGMENT_LABELS["en"]


def figure_heading(number: int, title: str, language: str = "ja") -> str:
    """'図N　タイトル' (ja) / 'Figure N. Title' — printed above the figure."""
    title = " ".join(str(title or "").split())
    if language == "ja":
        return f"図{number}　{title}" if title else f"図{number}"
    return f"Figure {number}. {title}" if title else f"Figure {number}"


def figure_caption_lines(fig) -> List[str]:
    """The caption block printed under a figure: the caption text, then the
    「見るべき点: …」 line (the pipeline stores both in Figure.caption, so
    the judgment is printed exactly once). A caption that only repeats the
    title (already printed above the figure) is not printed again."""
    caption = str(getattr(fig, "caption", "") or "").strip()
    title = str(getattr(fig, "title", "") or "").strip()
    if not caption or caption == title:
        return []
    parts = _JUDGMENT_SPLIT_RE.split(caption, maxsplit=1)
    return [p.strip() for p in parts if p and p.strip()]


def chapter_number(text: str) -> Optional[str]:
    """The section id of a numbered chapter heading's text, else None."""
    m = _CHAPTER_NUMBER_RE.match(str(text or "").strip())
    return m.group(1) if m else None


def _ends_chapter(heading_text: str, level: int, sid: Optional[str],
                  current: Optional[Tuple[str, int]], seen: set) -> Tuple[bool, bool]:
    """How a heading relates to the chapter being read: (closes it, starts
    a new chapter). A numbered heading starts a chapter unless it is a
    sub-heading of the current one ('### 1. 背景' inside chapter 3) or its
    number was already used (a numbered item inside an appendix). Any
    other heading at the chapter's level or above, or a back-matter
    heading (付録 / References / 用語集 …), closes the chapter."""
    if sid and sid not in seen and (
            current is None or level <= current[1] or sid.startswith(current[0] + ".")):
        return current is not None, True
    if current is not None and (level <= current[1] or BACK_MATTER_RE.match(heading_text or "")):
        return True, False
    return False, False


def keep_with_next(paragraph) -> None:
    """A page break cannot fall between this paragraph and the next one
    (figure title → image → caption stay on one page)."""
    try:
        paragraph.paragraph_format.keep_with_next = True
    except Exception:
        pass


class FigureTableGenerator:
    """
    Generate figures and tables for research reports.

    Extracts images from referenced sources and creates tables/charts
    from numerical data found in the content.
    """

    # Common image extensions
    IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.gif', '.webp', '.svg'}

    # the run's optional image model (vision.use.VisionUse; set by the
    # pipeline only when a VLM use is active). None = the rules alone, as
    # always.
    vlm_use = None

    # Patterns for numerical data extraction
    NUMBER_PATTERN = re.compile(r'[\d,]+\.?\d*')
    YEAR_PATTERN = re.compile(r'(19|20)\d{2}')
    PERCENTAGE_PATTERN = re.compile(r'(\d+\.?\d*)\s*[%％]')
    CURRENCY_PATTERN = re.compile(r'[\$€¥£]\s*[\d,]+\.?\d*|[\d,]+\.?\d*\s*(円|ドル|ユーロ|億|万)')

    def __init__(
        self,
        llm_client=None,
        output_dir: Path = None,
        language: str = "ja",
        max_images_per_section: Optional[int] = None,
        image_max_width: int = 800,
        download_timeout: int = 10,
        proxies: Dict[str, str] = None,
        verify_ssl: bool = True,
        chart_library: str = "matplotlib",
        max_workers: int = 8,
        concurrency_limiter=None,
        image_min_score: Optional[float] = None,
        image_chars_per_image: Optional[int] = None,
    ):
        """
        Initialize FigureTableGenerator.

        Args:
            llm_client: LLM client for content analysis
            output_dir: Directory to save generated files
            language: Output language
            max_images_per_section: Upper bound of web images per section.
                None or the default value (2) = follow the section's body
                length (one per image_chars_per_image characters); any
                other value caps that
            image_max_width: Maximum image width in pixels
            download_timeout: Timeout for downloading images
            proxies: Proxy settings dict
            verify_ssl: Whether to verify SSL certificates
            chart_library: Chart rendering library ("matplotlib" or "seaborn";
                falls back to matplotlib when seaborn is not installed)
            image_min_score: Minimum text relevance for a web image
                (None = web_images.DEFAULT_MIN_SCORE)
            image_chars_per_image: Body characters per allowed web image
                (None = 1000)
        """
        # app-wide run limiter: image downloads are leaf network I/O
        self.concurrency_limiter = concurrency_limiter
        self.llm = llm_client
        self.output_dir = output_dir or Path("./output/figures")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.language = language
        self.max_images_per_section = max_images_per_section
        self.image_min_score = (web_images.DEFAULT_MIN_SCORE if image_min_score is None
                                else float(image_min_score))
        self.image_chars_per_image = (self.DEFAULT_CHARS_PER_IMAGE
                                      if not image_chars_per_image
                                      else int(image_chars_per_image))
        # accepted / rejected web images of the last run (web_images.json)
        self.web_image_record: Dict[str, List[Dict[str, Any]]] = {
            "accepted": [], "rejected": []}
        self.image_max_width = image_max_width
        self.download_timeout = download_timeout
        self.proxies = proxies
        self.verify_ssl = verify_ssl
        self.chart_library = (chart_library or "matplotlib").lower()
        self._seaborn_warned = False
        self._fetch_session = None
        self.max_workers = max(1, int(max_workers))
        # Report-wide image dedup (reset per generate call): the same image
        # (a site logo on every page, or one key chart cited by several
        # pages) used to be inserted once per section. Guarded by a lock —
        # sections are processed in parallel.
        import threading as _threading
        self._image_dedup_lock = _threading.Lock()
        # why the last download of this thread gave nothing (blocked_url,
        # too_large); sections are processed in parallel
        self._download_state = _threading.local()
        self._used_image_urls = set()
        self._used_image_hashes = set()

    # ------------------------------------------------------------------
    # Image quality helpers
    # ------------------------------------------------------------------

    # The reject rules live in web_images (shared with the search clients).
    # Kept for callers that read the old keyword list.
    NOISE_IMAGE_KEYWORDS = tuple(sorted(web_images._LOGO_FILE_TOKENS))

    MIN_IMAGE_WIDTH = web_images.MIN_IMAGE_WIDTH
    MIN_IMAGE_HEIGHT = web_images.MIN_IMAGE_HEIGHT
    MAX_ASPECT_RATIO = web_images.MAX_WIDE_RATIO
    MIN_IMAGE_BYTES = web_images.MIN_IMAGE_BYTES

    DEFAULT_CHARS_PER_IMAGE = 1000
    # bound used when a section's body length is not known
    FALLBACK_MAX_IMAGES = 2
    # evidence pages re-fetched per section when the stored images are
    # not enough
    MAX_EVIDENCE_PAGES = 5

    def _reset_image_dedup(self) -> None:
        with self._image_dedup_lock:
            self._used_image_urls = set()
            self._used_image_hashes = set()

    def _process_sections_parallel(self, sections: Dict, worker):
        """Run per-section extraction concurrently, keep section order.

        Per-section work is network + LLM bound (image downloads, HTML
        refetch, LLM table extraction), previously strictly sequential —
        the main reason the figure stage crawled on many-section reports.
        Chart RENDERING stays sequential: matplotlib's pyplot API is not
        thread-safe.
        """
        import concurrent.futures
        items = [(sid, sdata) for sid, sdata in sections.items()
                 if not sid.startswith("_")
                 and not (isinstance(sdata, dict) and sdata.get(_LAYER_MARKER))]
        if not items:
            return []
        workers = min(self.max_workers, len(items))
        if workers <= 1:
            return [(sid, worker(sid, sdata)) for sid, sdata in items]
        with ContextThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(lambda it: worker(*it), items))
        return list(zip([sid for sid, _ in items], results))

    @classmethod
    def _is_noise_image(cls, src: str, alt: str = "") -> bool:
        """URL/alt-based filter for logos, icons, and UI chrome."""
        return web_images.is_noise_image_url(src, alt)

    def _validate_downloaded_image(self, image_path, image_data,
                                   has_caption: bool = False) -> bool:
        """Post-download validation (see _inspect_downloaded_image)."""
        return not self._inspect_downloaded_image(image_path, image_data, has_caption)[0]

    def _inspect_downloaded_image(self, image_path, image_data,
                                  has_caption: bool = False,
                                  figure_context: bool = False) -> Tuple[str, Dict[str, Any]]:
        """(reason code or '', properties) for a downloaded image.

        Logos rarely announce themselves in the URL; the reliable signal is
        the decoded image itself (small, extremely wide/tall, few colours,
        transparent background). Without PIL the image is rejected.
        """
        try:
            if image_data:
                raw = image_data
            elif image_path and Path(image_path).exists():
                raw = Path(image_path).read_bytes()
            else:
                return web_images.REASON_DOWNLOAD, {}
        except Exception:
            return web_images.REASON_DOWNLOAD, {}
        return web_images.inspect_image_bytes(
            raw, has_caption=has_caption, figure_context=figure_context)

    def _section_image_limit(self, section_data: Dict[str, Any],
                             target_chars: Optional[int] = None) -> int:
        """Upper bound of web images for a section: proportional to its
        body length, capped by an explicitly set maximum. A section that
        has no body yet (images chosen before writing) is measured by its
        writing target: ``target_chars``, or the section data's own
        ``target_chars``."""
        explicit = self.max_images_per_section
        content = section_data.get("content") if isinstance(section_data, dict) else None
        body_chars = len(content) if isinstance(content, str) and content.strip() else None
        if body_chars is None:
            if target_chars is None and isinstance(section_data, dict):
                target_chars = section_data.get("target_chars")
            try:
                body_chars = int(target_chars) if target_chars and int(target_chars) > 0 else None
            except (TypeError, ValueError):
                body_chars = None
        return web_images.image_limit(
            body_chars, self.image_chars_per_image, explicit,
            fallback=self.FALLBACK_MAX_IMAGES)

    def _register_image(self, src: str, image_path, image_data) -> bool:
        """Report-wide dedup by URL and content hash. True = first use.

        Atomic under the dedup lock: sections run in parallel, and a
        check-then-add race would let the same image through twice.
        """
        import hashlib
        # the query string is part of the address ('/_next/image?url=a.png'
        # and '?url=b.png' are two pictures); the same picture under two
        # addresses is caught by the content hash
        key = (src or "").split("#")[0]
        try:
            raw = image_data if image_data else (
                Path(image_path).read_bytes() if image_path else b"")
        except Exception:
            raw = b""
        digest = hashlib.md5(raw).hexdigest() if raw else None

        with self._image_dedup_lock:
            if key and key in self._used_image_urls:
                return False
            if digest and digest in self._used_image_hashes:
                return False
            if key:
                self._used_image_urls.add(key)
            if digest:
                self._used_image_hashes.add(digest)
            return True

    @staticmethod
    def _image_caption(base: str, source_title: str, url: str) -> str:
        """Compose a caption that always carries source attribution."""
        from urllib.parse import urlparse
        domain = ""
        try:
            domain = urlparse(url or "").netloc
        except Exception:
            pass
        origin = (source_title or "").strip() or domain
        if origin and domain and origin != domain:
            attribution = f"出典: {origin}（{domain}）"
        elif origin:
            attribution = f"出典: {origin}"
        else:
            attribution = ""
        base = (base or "").strip()
        if base and attribution:
            return f"{base}　{attribution}"
        return base or attribution

    def _leaf_permit(self):
        from ..utils.concurrency import maybe_permit
        return maybe_permit(getattr(self, "concurrency_limiter", None))

    def _get_fetch_session(self):
        """Session for re-fetching evidence pages (HTML table extraction).

        Browser-like headers matter: the old bare requests.get with a
        'ResearchBot' User-Agent got 403'd by the same WAF-protected sites
        that served content during research, so HTML table extraction
        silently never worked there. Retries fail fast (connect=1) so a
        dead host can't stall the figure stage.
        """
        if self._fetch_session is None:
            from requests.adapters import HTTPAdapter
            try:
                from urllib3.util.retry import Retry
            except ImportError:
                from requests.packages.urllib3.util.retry import Retry

            s = requests.Session()
            s.headers.update({
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                              "AppleWebKit/537.36 (KHTML, like Gecko) "
                              "Chrome/120.0.0.0 Safari/537.36",
                "Accept": "text/html,application/xhtml+xml,application/xml;"
                          "q=0.9,*/*;q=0.8",
                "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
                "Accept-Encoding": "gzip, deflate",
                "Connection": "keep-alive",
            })
            if self.proxies:
                s.proxies.update(self.proxies)
            s.verify = self.verify_ssl
            retry = Retry(total=2, connect=1, read=1, status=2,
                          backoff_factor=0.5,
                          status_forcelist=[429, 500, 502, 503, 504],
                          allowed_methods=frozenset(["GET"]),
                          raise_on_status=False)
            adapter = HTTPAdapter(max_retries=retry)
            s.mount("http://", adapter)
            s.mount("https://", adapter)
            self._fetch_session = s
        return self._fetch_session

    # ========================================================================
    # Main Entry Point
    # ========================================================================

    def generate_figures_and_tables(
        self,
        session,
        evidence_locker,
        include_images: bool = True,
        include_tables: bool = True,
        include_charts: bool = True,
    ) -> FigureTableCollection:
        """
        Generate figures and tables for all sections.

        Args:
            session: Research session with content
            evidence_locker: Evidence locker with sources
            include_images: Include images from sources
            include_tables: Include extracted tables
            include_charts: Include generated charts

        Returns:
            FigureTableCollection with all figures and tables
        """
        self._reset_image_dedup()
        collection = FigureTableCollection()

        # Get section information
        sections = self._get_sections(session)

        # Web images: one report-wide pool, each image placed in the
        # section it matches best (see _collect_web_images)
        web_figures = (self._collect_web_images(session, evidence_locker, sections)
                       if include_images else {})

        # Per-section extraction runs concurrently (network/LLM bound);
        # results merge in section order for deterministic output
        def _work(section_id, section_data):
            section_evidence = evidence_locker.get_section_evidence(section_id)
            content = section_data.get("content", "")
            images, tables = web_figures.get(section_id, []), []
            if include_tables:
                tables = self._extract_tables_for_section(
                    section_id=section_id,
                    section_data=section_data,
                    content=content,
                    evidence_list=section_evidence,
                )
            return images, tables

        for section_id, (images, tables) in self._process_sections_parallel(
                sections, _work):
            collection.figures.extend(images)
            collection.tables.extend(tables)

            # Generate charts from tables (sequential: pyplot is not
            # thread-safe; rendering is local and fast)
            if include_charts and tables:
                for table in tables:
                    chart = self._generate_chart_for_table(table)
                    if chart:
                        collection.charts.append(chart)

        return collection

    def generate_from_recommendations(
        self,
        session,
        evidence_locker,
        recommendations: List,
        include_images: bool = True,
        include_tables: bool = True,
        demoted_tables: List = None,
    ) -> FigureTableCollection:
        """
        Generate figures and tables from ChartAnalyzer recommendations.

        This method uses intelligent chart recommendations that include
        insights and meaningful messages rather than mechanical table extraction.

        Args:
            session: Research session with content
            evidence_locker: Evidence locker with sources
            recommendations: List of ChartRecommendation from ChartAnalyzer
            include_images: Include images from sources
            include_tables: Include extracted tables (in addition to recommended charts)
            demoted_tables: Chart candidates that failed the quality gate but
                whose numbers are still table-worthy (e.g. a 2-point trend);
                rendered as tables instead of charts

        Returns:
            FigureTableCollection with figures, tables, and recommended charts
        """
        self._reset_image_dedup()
        collection = FigureTableCollection()

        # Get section information
        sections = self._get_sections(session)

        # Web images: one report-wide pool, each image placed in the
        # section it matches best (see _collect_web_images)
        web_figures = (self._collect_web_images(session, evidence_locker, sections)
                       if include_images else {})

        # Process sections concurrently (network/LLM bound); merge in
        # section order so output stays deterministic
        def _work(section_id, section_data):
            section_evidence = evidence_locker.get_section_evidence(section_id)
            content = section_data.get("content", "")
            images, tables = web_figures.get(section_id, []), []
            if include_tables:
                tables = self._extract_tables_for_section(
                    section_id=section_id,
                    section_data=section_data,
                    content=content,
                    evidence_list=section_evidence,
                )
            return images, tables

        for _sid, (images, tables) in self._process_sections_parallel(
                sections, _work):
            collection.figures.extend(images)
            collection.tables.extend(tables)

        # Generate charts from recommendations (sequential: pyplot is not
        # thread-safe; rendering is local and fast)
        for rec in recommendations:
            chart = self._generate_chart_from_recommendation(rec)
            if chart:
                collection.charts.append(chart)

        # Demote gate-rejected chart candidates to tables: the numbers still
        # add value, they just don't justify a graphic
        for rec in (demoted_tables or []):
            table = self._table_from_recommendation(rec)
            if table:
                collection.tables.append(table)

        return collection

    def add_numeric_summary_tables(
        self,
        collection: FigureTableCollection,
        numerical_store,
        max_rows: int = 8,
        min_points: int = 3,
    ) -> int:
        """Guarantee-layer: synthesize per-section 主要数値一覧 tables.

        When HTML/LLM/pattern table extraction all come up empty for a
        section but the numerical store holds extracted data points, build
        a summary table from those points so the report still presents its
        numbers in structured form. Sections that already have a table are
        left alone. Returns the number of tables added.
        """
        if numerical_store is None or not getattr(
                numerical_store, "data_points", None):
            return 0

        from .chart_quality import is_year_like

        # Group usable points by section
        by_section = {}
        for p in numerical_store.data_points:
            if not p.section_id or getattr(p, "is_derived", False):
                continue
            if is_year_like(p.value, p.unit):
                continue
            if not (p.metric_name or "").strip():
                continue
            by_section.setdefault(p.section_id, []).append(p)

        sections_with_tables = {t.section_id for t in collection.tables}
        added = 0

        for section_id, points in sorted(by_section.items()):
            if section_id in sections_with_tables:
                continue

            # Dedupe by (metric, subject, year): keep highest confidence
            best = {}
            for p in points:
                key = ((p.metric_name or "").strip().lower(),
                       (p.subject or "").strip().lower(), p.year)
                cur = best.get(key)
                if cur is None or p.combined_confidence > cur.combined_confidence:
                    best[key] = p
            unique = sorted(best.values(),
                            key=lambda p: p.combined_confidence, reverse=True)
            if len(unique) < min_points:
                continue

            rows = []
            for p in unique[:max_rows]:
                value = f"{p.value:,.10g}" + (f" {p.unit}" if p.unit else "")
                rows.append([
                    p.metric_name or "-",
                    p.subject or "-",
                    str(p.year) if p.year else "-",
                    value,
                ])

            n_sources = len({p.source_url for p in unique if p.source_url})
            collection.tables.append(TableData(
                table_id=f"summary_{section_id}",
                title=f"表: 本章の主要数値（{len(rows)}項目）",
                caption=(f"調査で収集した数値データの一覧"
                         f"（出典{n_sources}件、信頼度順）"),
                headers=["指標", "対象", "年", "値"],
                rows=rows,
                section_id=section_id,
            ))
            added += 1

        if added:
            print(f"[FigureTableGenerator] numeric summary tables added "
                  f"for {added} section(s) lacking tables")
        return added

    def _table_from_recommendation(self, rec) -> Optional[TableData]:
        """Build a TableData from a demoted ChartRecommendation."""
        try:
            points = rec.data_points or []
            if len(points) < 2:
                return None
            unit = (points[0].unit or "").strip()
            is_time = any(dp.year for dp in points)
            x_header = "年" if is_time else "項目"
            y_header = f"{rec.title}" + (f"（{unit}）" if unit else "")
            rows = []
            for dp in sorted(points, key=lambda d: (d.year or 0,
                                                    (d.subject or ""))):
                x = str(dp.year) if is_time and dp.year else (dp.subject or "-")
                rows.append([x, f"{dp.value:,.10g}"])
            return TableData(
                table_id=f"demoted_{rec.chart_id}",
                title=f"表: {rec.title}",
                caption=rec.main_message or rec.subtitle or rec.title,
                headers=[x_header, y_header],
                rows=rows,
                section_id=rec.section_id,
                source_url=(rec.source_urls[0] if rec.source_urls else None),
            )
        except Exception as e:
            print(f"[FigureTableGenerator] table demotion failed "
                  f"('{getattr(rec, 'title', '')[:40]}'): {e}")
            return None

    def _generate_chart_from_recommendation(self, recommendation) -> Optional[Figure]:
        """
        Generate a chart from a ChartRecommendation.

        Args:
            recommendation: ChartRecommendation from ChartAnalyzer

        Returns:
            Figure object with chart image, or None if failed
        """
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            import matplotlib.font_manager as fm

            # Setup fonts and style (matplotlib or seaborn theme)
            sns = self._apply_chart_style(plt, fm)

            # Map recommendation chart type to our ChartType
            type_map = {
                "line": ChartType.LINE,
                "bar": ChartType.BAR,
                "horizontal_bar": ChartType.HORIZONTAL_BAR,
                "stacked_bar": ChartType.STACKED_BAR,
                "pie": ChartType.PIE,
                "area": ChartType.AREA,
                "scatter": ChartType.SCATTER,
                "combo": ChartType.LINE,  # Fallback to line for combo
            }

            rec_type = recommendation.chart_type.value if hasattr(recommendation.chart_type, 'value') else str(recommendation.chart_type)
            chart_type = type_map.get(rec_type, ChartType.BAR)

            # Create figure
            fig, ax = plt.subplots(figsize=(10, 6))

            # Prepare data from recommendation
            data_points = recommendation.data_points
            if not data_points:
                plt.close(fig)
                return None

            # Sort by year for time series, or by value for comparisons
            if recommendation.purpose.value in ("show_trend", "show_growth"):
                data_points = sorted(data_points, key=lambda x: x.year or 0)
                x_labels = [str(dp.year) for dp in data_points]
            else:
                data_points = sorted(data_points, key=lambda x: x.normalized_value, reverse=True)
                x_labels = [dp.subject for dp in data_points]

            values = [dp.normalized_value for dp in data_points]

            # Render based on chart type
            if chart_type == ChartType.PIE:
                self._render_pie_from_recommendation(ax, data_points)
            elif chart_type == ChartType.HORIZONTAL_BAR:
                self._render_horizontal_bar_from_recommendation(ax, data_points)
            elif chart_type == ChartType.LINE:
                if sns is not None:
                    sns.lineplot(x=list(range(len(values))), y=values,
                                 marker='o', linewidth=2, ax=ax)
                else:
                    ax.plot(range(len(values)), values, marker='o', linewidth=2, color=CHART_COLORS[0])
                ax.set_xticks(range(len(x_labels)))
                ax.set_xticklabels(x_labels, rotation=45, ha='right')
            elif chart_type == ChartType.AREA:
                ax.fill_between(range(len(values)), values, alpha=0.7, color=CHART_COLORS[0])
                ax.plot(range(len(values)), values, linewidth=1, color=CHART_COLORS[0])
                ax.set_xticks(range(len(x_labels)))
                ax.set_xticklabels(x_labels, rotation=45, ha='right')
            else:  # BAR
                if sns is not None:
                    sns.barplot(x=list(range(len(values))), y=values, ax=ax)
                    bars = ax.patches
                else:
                    bars = ax.bar(range(len(values)), values, color=CHART_COLORS[0])
                ax.set_xticks(range(len(x_labels)))
                ax.set_xticklabels(x_labels, rotation=45, ha='right')
                # Add value labels for small datasets
                if len(values) <= 8:
                    for bar, val in zip(bars, values):
                        ax.text(
                            bar.get_x() + bar.get_width() / 2,
                            bar.get_height(),
                            f'{val:,.1f}',
                            ha='center', va='bottom', fontsize=9
                        )

            # Set title and labels
            ax.set_title(recommendation.title, fontsize=14, fontweight='bold', pad=15)
            if recommendation.y_axis_label:
                ax.set_ylabel(recommendation.y_axis_label, fontsize=11)
            if recommendation.x_axis_label:
                ax.set_xlabel(recommendation.x_axis_label, fontsize=11)

            # Add insight as subtitle if available
            if recommendation.main_message:
                ax.text(
                    0.5, -0.15,
                    recommendation.main_message[:100] + "..." if len(recommendation.main_message) > 100 else recommendation.main_message,
                    transform=ax.transAxes,
                    fontsize=9,
                    ha='center',
                    style='italic',
                    wrap=True,
                )

            plt.tight_layout()

            # Save chart
            chart_filename = f"chart_{recommendation.chart_id}.png"
            chart_path = self.output_dir / chart_filename

            plt.savefig(
                chart_path,
                dpi=150,
                bbox_inches='tight',
                facecolor='white',
                edgecolor='none',
            )

            # Read image data
            with open(chart_path, 'rb') as f:
                image_data = f.read()

            plt.close(fig)

            # Create Figure object
            caption = recommendation.main_message or f"Chart: {recommendation.title}"

            return Figure(
                figure_id=f"chart_{recommendation.chart_id}",
                figure_type=FigureType.CHART,
                title=recommendation.title,
                caption=caption,
                source_url=recommendation.source_urls[0] if recommendation.source_urls else "",
                section_id=recommendation.section_id,
                image_path=chart_path,
                image_data=image_data,
                alt_text=f"Chart showing {recommendation.title}",
                chart_data={
                    "chart_type": chart_type.value,
                    "labels": [str(x) for x in x_labels],
                    "values": [f"{v:g}" for v in values],
                    "x_axis": recommendation.x_axis_label or "",
                    "y_axis": recommendation.y_axis_label or "",
                    "unit": str(getattr(recommendation, "unit", "") or ""),
                    "annotation": recommendation.main_message or "",
                },
            )

        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(
                f"Failed to generate chart from recommendation: {e}"
            )
            return None

    def _render_pie_from_recommendation(self, ax, data_points) -> None:
        """Render pie chart from recommendation data points."""
        labels = [dp.subject for dp in data_points]
        values = [dp.value for dp in data_points]

        # Filter out zero/negative values
        filtered = [(l, v) for l, v in zip(labels, values) if v > 0]
        if not filtered:
            return

        labels, values = zip(*filtered)

        colors = PIE_COLORS[:len(values)]
        wedges, texts, autotexts = ax.pie(
            values,
            labels=labels,
            colors=colors,
            autopct='%1.1f%%',
            startangle=90,
        )

        for w in wedges:
            w.set_edgecolor('white')
            w.set_linewidth(1.5)

        ax.axis('equal')

    def _render_horizontal_bar_from_recommendation(self, ax, data_points) -> None:
        """Render horizontal bar chart from recommendation data points."""
        import numpy as np

        labels = [dp.subject for dp in data_points]
        values = [dp.normalized_value for dp in data_points]

        y = np.arange(len(labels))
        bars = ax.barh(y, values, color=CHART_COLORS[0])

        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()

        # Add value labels
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_width() + max(values) * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f'{val:,.1f}',
                va='center', fontsize=9
            )

    def _get_sections(self, session) -> Dict[str, Dict[str, Any]]:
        """Get section information from session."""
        return session.section_contents

    # ========================================================================
    # Image Extraction
    # ========================================================================

    def _section_profile_texts(self, session, evidence_locker,
                               sections: Dict[str, Any],
                               ledger_texts: Optional[Dict[str, List[Tuple[str, float]]]] = None,
                               ) -> Dict[str, List[Tuple[str, float]]]:
        """Weighted texts that say what each section is about (title 3,
        description / queries / summary 2, body, key points and evidence
        titles 1): only what the section data already holds.
        ``ledger_texts`` ({section id: [(text, weight)]}, the claims
        ledger's profile texts) stand in for a body that is not written
        yet; they are added to the section's own texts."""
        descriptions: Dict[str, str] = {}
        try:
            plan = getattr(session, "research_plan", None)
            for item in plan.table_of_contents.get_flat_sections():
                descriptions[str(item.section)] = f"{item.title} {item.description}"
        except Exception:
            pass
        out: Dict[str, List[Tuple[str, float]]] = {}
        for sid, data in sections.items():
            if str(sid).startswith("_") or not isinstance(data, dict) or data.get(_LAYER_MARKER):
                continue
            texts: List[Tuple[str, float]] = [
                (str(data.get("title", "") or ""), 3.0),
                (descriptions.get(str(sid), ""), 2.0),
                (str(data.get("summary", "") or ""), 2.0),
                (str(data.get("content", "") or ""), 1.0),
            ]
            for part in data.get("extracted_content", []) or []:
                if isinstance(part, dict):
                    texts.append((" ".join(str(k) for k in part.get("key_points", []) or []), 1.0))
            try:
                for ev in evidence_locker.get_section_evidence(sid):
                    texts.append((str(getattr(ev, "search_query", "") or ""), 2.0))
                    texts.append((str(getattr(ev, "title", "") or ""), 1.0))
            except Exception:
                pass
            for text, weight in (ledger_texts or {}).get(sid) or (ledger_texts or {}).get(str(sid)) or []:
                try:
                    texts.append((str(text or ""), float(weight)))
                except (TypeError, ValueError):
                    continue
            out[sid] = texts
        return out

    # redirect hops followed (each one checked) for pages and images
    MAX_REDIRECTS = 5

    def _guarded_get(self, url: str, headers: Dict[str, str], timeout):
        """GET for addresses that come from web pages (evidence URLs,
        <img src>): http(s) only and never the local machine, the private
        network or a metadata service. Redirects are followed by hand so
        that EVERY hop is checked before it is requested; a refused hop
        raises BlockedUrl. A host that cannot be resolved here is refused
        too, unless a proxy is configured (see _proxy_resolves). The body is not read yet (see _read_limited)."""
        current = url
        visited = set()
        for _hop in range(self.MAX_REDIRECTS + 1):
            ok, why = check_public_http_url(current)
            if not ok and why == UNRESOLVED and self._proxy_resolves(current):
                ok = True                   # the configured proxy does the DNS
            if not ok:
                raise BlockedUrl(f"{why}: {current[:120]}")
            if current in visited:
                raise requests.exceptions.TooManyRedirects(f"redirect loop at {current[:120]}")
            visited.add(current)
            with self._leaf_permit():
                response = requests.get(
                    current,
                    timeout=timeout,
                    headers=headers,
                    proxies=self.proxies,
                    verify=self.verify_ssl,
                    allow_redirects=False,
                    stream=True,
                )
            location = (getattr(response, "headers", None) or {}).get("Location")
            if getattr(response, "status_code", 200) in (301, 302, 303, 307, 308) and location:
                try:
                    response.close()
                except Exception:
                    pass
                current = urljoin(current, str(location).strip())
                continue
            return response
        raise requests.exceptions.TooManyRedirects(
            f"more than {self.MAX_REDIRECTS} redirects from {url[:120]}")

    # host names that never leave the machine or the site network: not
    # handed to a proxy unresolved
    _LOCAL_NAME_SUFFIXES = (".local", ".localhost", ".internal", ".lan", ".home", ".corp", ".intranet")

    def _proxy_resolves(self, url: str) -> bool:
        """True when this machine cannot resolve the host but a proxy is
        configured for the URL's scheme (a proxy-only network: the proxy
        does the DNS, and the request would fail without it). The URL has
        already passed the syntax check (http(s), no credentials, an IP
        literal must be public); single-label and local-looking names are
        still refused."""
        try:
            parts = urlsplit(url)
            host = (parts.hostname or "").lower().rstrip(".")
            proxy = (self.proxies or {}).get(parts.scheme.lower())
        except ValueError:
            return False
        if not proxy or "." not in host or host == "localhost":
            return False
        return not host.endswith(self._LOCAL_NAME_SUFFIXES)

    @staticmethod
    def _read_limited(response, max_bytes: int) -> Optional[bytes]:
        """The response body, or None when it is larger than max_bytes
        (declared or actual): reading stops at the limit."""
        try:
            declared = int((getattr(response, "headers", None) or {}).get("Content-Length") or 0)
        except (TypeError, ValueError):
            declared = 0
        try:
            if declared > max_bytes:
                return None
            try:
                chunks, total = [], 0
                for chunk in response.iter_content(65536):
                    total += len(chunk)
                    if total > max_bytes:
                        return None
                    chunks.append(chunk)
                return b"".join(chunks)
            except TypeError:
                # a response object without a chunk iterator
                content = response.content
                if isinstance(content, (bytes, bytearray)) and len(content) <= max_bytes:
                    return bytes(content)
                return None
        finally:
            try:
                response.close()
            except Exception:
                pass

    def _fetch_page_html(self, url: str):
        """HTML of an evidence page (bytes), or None."""
        try:
            response = self._guarded_get(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                    "Accept-Language": "en-US,en;q=0.9,ja;q=0.8",
                },
                timeout=(5, 20),
            )
            response.raise_for_status()
            return self._read_limited(response, web_images.MAX_PAGE_DOWNLOAD_BYTES)
        except Exception as e:
            import logging
            logging.getLogger(__name__).info(
                f"Web images: page not fetched {url[:80]}: {e}")
            return None

    def _fetch_page_candidates(self, url: str, page_title: str) -> List[Dict[str, Any]]:
        """Image candidates of a re-fetched evidence page (main content
        only, with context; see web_images.extract_page_images)."""
        html = self._fetch_page_html(url)
        if not html:
            return []
        try:
            return web_images.extract_page_images(html, url, page_title)
        except Exception as e:
            import logging
            logging.getLogger(__name__).info(
                f"Web images: page not parsed {url[:80]}: {e}")
            return []

    def _gather_image_candidates(self, evidence_locker, sections: Dict[str, Any],
                                 profiles: Optional[Dict[str, Dict[str, float]]] = None,
                                 ) -> List[Dict[str, Any]]:
        """All image candidates of the report, each tagged with the
        section whose research found its page (`_origin`).

        Stored images come first. A section whose stored images hold
        fewer ACCEPTABLE candidates than its limit gets its evidence pages
        re-fetched (at most MAX_EVIDENCE_PAGES, each page once per report).
        Acceptable = passes the reject rules and matches a section; an
        image that only has a short alt (sessions saved by an older
        version) does not stop the re-fetch.
        """
        profiles = profiles or {}
        pool: List[Dict[str, Any]] = []
        covered_pages: set = set()
        to_fetch: List[Tuple[str, str, str]] = []
        queued: set = set()
        for sid, data in sections.items():
            if str(sid).startswith("_") or not isinstance(data, dict) or data.get(_LAYER_MARKER):
                continue
            usable = 0
            for img in data.get("images", []) or []:
                if not isinstance(img, dict) or not img.get("src"):
                    continue
                cand = dict(img)
                cand["_origin"] = sid
                if "order" in cand and cand.get("page_url"):
                    covered_pages.add(cand["page_url"])
                if not cand.get("reject_reason"):
                    # images stored by an older version carry no context:
                    # the same rules decide from src / alt alone
                    reason, detail = web_images.pre_reject(cand)
                    if reason:
                        cand["reject_reason"] = reason
                        if detail:
                            cand["reject_detail"] = detail
                    elif web_images.best_section(
                            cand, profiles, self.image_min_score, origin=sid)[0] is not None:
                        usable += 1
                pool.append(cand)
            if usable >= self._limit_for(sid, data):
                continue
            try:
                evidence_list = evidence_locker.get_section_evidence(sid)
            except Exception:
                evidence_list = []
            picked = 0
            for evidence in evidence_list:
                if picked >= self.MAX_EVIDENCE_PAGES:
                    break
                url = getattr(evidence, 'url', '') or ''
                if not url.startswith('http'):
                    continue
                # PDF/document URLs have no extractable images
                if any(url.lower().split('?')[0].endswith(ext)
                       for ext in ('.pdf', '.docx', '.xlsx', '.csv', '.pptx')):
                    continue
                picked += 1
                if url in covered_pages or url in queued:
                    continue
                queued.add(url)
                to_fetch.append((sid, url, getattr(evidence, 'title', '') or ''))

        if to_fetch:
            def _fetch(item):
                sid, url, title = item
                try:
                    return [dict(c, _origin=sid)
                            for c in self._fetch_page_candidates(url, title)]
                except Exception:
                    return []
            workers = min(self.max_workers, len(to_fetch))
            if workers <= 1:
                fetched = [_fetch(it) for it in to_fetch]
            else:
                with ContextThreadPoolExecutor(max_workers=workers) as ex:
                    fetched = list(ex.map(_fetch, to_fetch))
            for cands in fetched:
                pool.extend(cands)
        return pool

    def _limit_for(self, sid: Any, section_data: Any) -> int:
        """The section's image limit: the one given to select_web_images
        (a figure-first plan's cap), else the body-length rule."""
        limits = getattr(self, "_image_limits", None) or {}
        for key in (sid, str(sid)):
            if key in limits:
                return max(0, int(limits[key]))
        return self._section_image_limit(section_data or {})

    def select_web_images(self, session, evidence_locker, sections: Dict[str, Any],
                          ledger_texts: Optional[Dict[str, List[Tuple[str, float]]]] = None,
                          limits: Optional[Dict[str, int]] = None,
                          ) -> Dict[str, List[Dict[str, Any]]]:
        """Choose the web images of the whole report (no Figure is built).

        Candidates from every section's pages form one pool. Each one is
        checked against the reject rules, scored against every section
        from text alone, and placed in the single section it matches best
        (not necessarily the one whose research found the page). An image
        appears once; a section takes at most its limit; an image that
        matches no section is not used. Every rejection is recorded
        (web_image_record["rejected"]).

        This can run BEFORE the chapters are written: a section without a
        body is profiled by its title, description, queries, evidence
        titles and ``ledger_texts`` (the claims ledger's profile texts),
        and its limit comes from ``limits`` ({section id: n}) or the
        section's writing target (see _section_image_limit).

        Returns {section id: [{"cand", "detail", "image_path",
        "image_data", "props"}]} — downloaded and inspected, best first.
        """
        accepted_rec: List[Dict[str, Any]] = []
        rejected_rec: List[Dict[str, Any]] = []
        self.web_image_record = {"accepted": accepted_rec, "rejected": rejected_rec}
        self._image_limits = dict(limits) if limits else None
        _reject = self._web_image_reject

        profiles = web_images.build_section_profiles(
            self._section_profile_texts(session, evidence_locker, sections, ledger_texts))
        pool = self._gather_image_candidates(evidence_locker, sections, profiles)

        # one entry per image address: the instance with the best score
        ranked: Dict[str, Tuple[Dict[str, Any], str, Dict[str, Any]]] = {}
        for cand in pool:
            if cand.get("reject_reason"):
                rejected_rec.append(_reject(cand, cand["reject_reason"]))
                continue
            sid, detail, reason = web_images.best_section(
                cand, profiles, self.image_min_score, origin=cand.get("_origin", ""))
            if reason:
                rejected_rec.append(_reject(cand, reason, score=detail.get("score")))
                continue
            key = (cand.get("src") or "").split("#")[0]
            prev = ranked.get(key)
            if prev is None or detail["score"] > prev[2]["score"]:
                if prev is not None:
                    rejected_rec.append(_reject(prev[0], web_images.REASON_DUPLICATE))
                ranked[key] = (cand, sid, detail)
            else:
                rejected_rec.append(_reject(cand, web_images.REASON_DUPLICATE))

        by_section: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {}
        for cand, sid, detail in ranked.values():
            by_section.setdefault(sid, []).append((cand, detail))

        def _place(sid, _data):
            items = sorted(by_section.get(sid, []),
                           key=lambda it: (-it[1]["score"], it[0].get("order") or 0))
            limit = self._limit_for(sid, sections.get(sid) or {})
            chosen, rej = [], []
            for cand, detail in items:
                src = cand.get("src", "")
                if len(chosen) >= limit:
                    rej.append(_reject(cand, web_images.REASON_SECTION_FULL,
                                       section=sid, score=detail["score"]))
                    continue
                page_url = cand.get("page_url", "")
                image_path, image_data = self._download_image(src, referer=page_url or None)
                if not (image_path or image_data):
                    why = getattr(self._download_state, "reason", "") or web_images.REASON_DOWNLOAD
                    rej.append(_reject(cand, why, section=sid))
                    continue
                reason, props = self._inspect_downloaded_image(
                    image_path, image_data, has_caption=bool(cand.get("figcaption")),
                    figure_context=web_images.says_figure(cand))
                if not reason and not self._register_image(src, image_path, image_data):
                    reason = web_images.REASON_DUPLICATE
                if reason:
                    rej.append(_reject(cand, reason, section=sid, properties=props))
                    continue
                # the optional image model sees only what the rules accepted
                # and registered: it can remove an image, never bring one
                # back. A vetoed image stays registered (its duplicates stay
                # out) and its place goes to the next candidate.
                vlm_block = self._vlm_check(image_path, image_data, cand)
                if vlm_block is not None and vlm_block.pop("_veto", False):
                    rej.append(_reject(cand, web_images.REASON_VLM_CLASS, section=sid,
                                       properties=props, vlm=vlm_block))
                    continue
                if vlm_block is not None:
                    props = {**(props or {}), "vlm": vlm_block}
                chosen.append({"cand": cand, "detail": detail, "image_path": image_path,
                               "image_data": image_data, "props": props})
            return chosen, rej

        result: Dict[str, List[Dict[str, Any]]] = {}
        try:
            for sid, (chosen, rej) in self._process_sections_parallel(sections, _place):
                if chosen:
                    result[sid] = chosen
                rejected_rec.extend(rej)
        finally:
            self._image_limits = None
        return result

    def _vlm_check(self, image_path, image_data, cand) -> Optional[Dict[str, Any]]:
        """The image model's verdict on an accepted, registered web image
        as the web_images.json ``vlm`` block (plus ``_veto`` when it removes
        the image), or None: no image check, a skip or an error (the rule
        decision stays)."""
        use = self.vlm_use
        if use is None or not getattr(use, "image_check_on", False):
            return None
        self._bind_vlm_cache(use)
        try:
            verdict = use.check_image(image_path, image_data, cand)
        except Exception as e:                  # noqa: BLE001 - keep the rule decision
            from ..vision.client import _is_cancellation
            if _is_cancellation(e):
                raise
            print(f"[FigureTableGenerator] image model check failed: {e}")
            return None
        if verdict is None or not getattr(verdict, "cls", ""):
            return None
        block = verdict.to_dict()
        if getattr(verdict, "veto", False):
            block["_veto"] = True
        return block

    def _bind_vlm_cache(self, use) -> None:
        """The reply cache lives in the figures folder unless the run gave
        one (vision.use.VisionUse.use_cache_dir)."""
        bind = getattr(use, "use_cache_dir", None)
        if callable(bind):
            try:
                bind(self.output_dir)
            except Exception:
                pass

    def _vlm_read(self, image_path, image_data, props: Dict[str, Any]
                  ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """(asked, estimate): the image model's reading of an accepted web
        image, when chart reading is on and the image is a chart / table
        (or its class is unknown). Never raises (a cancel excepted)."""
        use = self.vlm_use
        if use is None or getattr(use, "chart_read_mode", "off") == "off":
            return False, None
        cls = (props.get("vlm") or {}).get("class") if isinstance(props.get("vlm"), dict) else None
        if cls and cls not in ("chart", "table"):
            return False, None
        self._bind_vlm_cache(use)
        try:
            est = use.read_chart(image_path, image_data)
        except Exception as e:                  # noqa: BLE001 - the figure stays as it is
            from ..vision.client import _is_cancellation
            if _is_cancellation(e):
                raise
            print(f"[FigureTableGenerator] image model reading failed: {e}")
            return True, None
        return True, (dict(est) if isinstance(est, dict) else None)

    @staticmethod
    def _web_image_reject(cand, reason, **extra):
        entry = {
            "url": cand.get("src", ""),
            "page_url": cand.get("page_url", ""),
            "reason": reason,
        }
        if cand.get("reject_detail"):
            entry["detail"] = cand["reject_detail"]
        entry.update({k: v for k, v in extra.items() if v not in (None, "", {})})
        return entry

    def web_image_figure(self, sid: str, index: int,
                         selection: Dict[str, Any]) -> Tuple[Figure, Dict[str, Any]]:
        """(Figure, web_images.json "accepted" entry) for one selection of
        select_web_images; ``index`` is the image's place in its section
        (1, 2, …: the figure id is fig_<section>_<index>)."""
        cand, detail = selection["cand"], selection["detail"]
        props = selection.get("props") or {}
        src = cand.get("src", "")
        page_url = cand.get("page_url", "")
        base_caption = web_images.caption_base(cand)
        # text taken from the page can never add markup to the report
        page_title = web_images.plain_text(cand.get("page_title", ""), 120)
        title = base_caption or (
            "参考図" if self.language == "ja" else "Reference figure")
        figure = Figure(
            figure_id=f"fig_{sid}_{index}",
            figure_type=FigureType.IMAGE,
            title=title,
            caption=web_images.plain_text(
                self._image_caption(base_caption, page_title, page_url or src)),
            source_url=src,
            source_title=page_title,
            section_id=sid,
            image_path=selection.get("image_path"),
            image_data=selection.get("image_data"),
            alt_text=web_images.plain_text(cand.get("alt", "")) or base_caption,
            width=props.get("width"),
            height=props.get("height"),
        )
        entry = {
            "url": src,
            "page_url": page_url,
            "section": sid,
            "found_in_section": cand.get("_origin", ""),
            "score": detail["score"],
            "context": {
                "sources": detail["used"],
                "strong": detail["strong"],
                "matched_terms": detail["matched"],
                "figcaption": cand.get("figcaption", ""),
                "alt": cand.get("alt", ""),
                "reference": cand.get("reference", ""),
                "heading": cand.get("heading", ""),
            },
            "caption": figure.caption,
        }
        # optional image model: its class (from select_web_images) and its
        # reading of a chart, kept apart from the caption, alt text and
        # chart data (付録E prints the reading as an estimate)
        vlm = props.get("vlm") if isinstance(props.get("vlm"), dict) else None
        if vlm is not None:
            figure.vlm = {k: vlm[k] for k in ("class", "confidence") if k in vlm}
        asked, est = self._vlm_read(selection.get("image_path"), selection.get("image_data"), props)
        if est is not None:
            try:
                host = urlsplit(page_url or src).hostname or ""
            except ValueError:
                host = ""
            # 付録E names the page the image came from
            est["page_host"] = host
            figure.vlm_estimate = est
        if vlm is not None or asked:
            entry["vlm"] = {**{k: v for k, v in (vlm or {}).items()
                               if k in ("class", "confidence", "seconds")},
                            "read": est is not None}
        return figure, entry

    def _collect_web_images(self, session, evidence_locker,
                            sections: Dict[str, Any]) -> Dict[str, List[Figure]]:
        """Choose the web images of the whole report (select_web_images),
        build their figures and write every decision to web_images.json."""
        selections = self.select_web_images(session, evidence_locker, sections)
        accepted_rec = self.web_image_record["accepted"]
        rejected_rec = self.web_image_record["rejected"]
        result: Dict[str, List[Figure]] = {}
        for sid in sections:
            figures = []
            for selection in selections.get(sid, []):
                figure, entry = self.web_image_figure(sid, len(figures) + 1, selection)
                figures.append(figure)
                accepted_rec.append(entry)
            if figures:
                result[sid] = figures

        self._write_web_image_record(self.output_dir)
        self._print_web_image_summary()
        return result

    def _print_web_image_summary(self) -> None:
        accepted_rec = self.web_image_record.get("accepted", [])
        rejected_rec = self.web_image_record.get("rejected", [])
        reasons: Dict[str, int] = {}
        for entry in rejected_rec:
            reasons[entry["reason"]] = reasons.get(entry["reason"], 0) + 1
        summary = ", ".join(f"{k}={v}" for k, v in sorted(reasons.items())) or "-"
        print(f"[FigureTableGenerator] Web images: {len(accepted_rec)} accepted, "
              f"{len(rejected_rec)} rejected ({summary}); details in web_images.json")

    def _write_web_image_record(self, directory: Path) -> Optional[Path]:
        """Write the accepted / rejected web images of the last run to
        <directory>/web_images.json."""
        try:
            directory = Path(directory)
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / "web_images.json"
            record = {
                "min_score": self.image_min_score,
                "chars_per_image": self.image_chars_per_image,
                "accepted": list(self.web_image_record.get("accepted", [])),
                "rejected": list(self.web_image_record.get("rejected", [])),
            }
            if self.vlm_use is not None:
                # the run's image model: what it was used for and how often
                try:
                    record["vlm"] = self.vlm_use.summary()
                except Exception:
                    pass
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(record, f, ensure_ascii=False, indent=2)
            return path
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(
                f"Failed to write web_images.json: {e}")
            return None

    def _download_image(
        self,
        url: str,
        referer: str = None,
    ) -> Tuple[Optional[Path], Optional[bytes]]:
        """Download an image from URL or decode a base64 data URI.

        The address comes from a web page: it is fetched through
        _guarded_get (public http(s) hosts only, every redirect hop
        checked) and at most MAX_IMAGE_DOWNLOAD_BYTES are read. Why a
        download gave nothing is left in self._download_state.reason."""
        self._download_state.reason = ""
        # Handle base64 data URIs (data:image/png;base64,...)
        if url.startswith('data:'):
            return self._decode_data_uri(url)

        import time
        from urllib.parse import urlparse

        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9,ja;q=0.8",
        }
        if referer:
            headers["Referer"] = referer
        else:
            parsed = urlparse(url)
            headers["Referer"] = f"{parsed.scheme}://{parsed.netloc}/"

        # 2 attempts with a short (5, 10) timeout: figure images are
        # nice-to-have, and the previous 3 x (5,20)s + exponential backoff
        # could burn ~78s per dead URL, sequentially, across many images
        max_retries = 2
        last_exception = None
        for attempt in range(max_retries):
            try:
                response = self._guarded_get(url, headers=headers, timeout=(5, 10))
                if response.status_code in (429, 503) and attempt < max_retries - 1:
                    wait = 2 ** attempt
                    print(f"[FigureTableGenerator] HTTP {response.status_code} for {url}, retrying in {wait}s...")
                    time.sleep(wait)
                    continue
                response.raise_for_status()
                break
            except BlockedUrl as e:
                import logging
                logging.getLogger(__name__).info(f"Web images: address refused ({e})")
                self._download_state.reason = web_images.REASON_BLOCKED_URL
                return None, None
            except requests.exceptions.ConnectionError as e:
                last_exception = e
                if attempt < max_retries - 1:
                    wait = 2 ** attempt
                    print(f"[FigureTableGenerator] Connection error for {url}, retrying in {wait}s...")
                    time.sleep(wait)
                    continue
                print(f"[FigureTableGenerator] Error downloading image {url}: {e}")
                return None, None
            except requests.exceptions.Timeout as e:
                last_exception = e
                if attempt < max_retries - 1:
                    wait = 2 ** attempt
                    print(f"[FigureTableGenerator] Timeout for {url}, retrying in {wait}s...")
                    time.sleep(wait)
                    continue
                print(f"[FigureTableGenerator] Error downloading image {url}: {e}")
                return None, None
            except requests.exceptions.HTTPError as e:
                print(f"[FigureTableGenerator] HTTP error downloading image {url}: {e}")
                return None, None
            except Exception as e:
                print(f"[FigureTableGenerator] Error downloading image {url}: {e}")
                return None, None
        else:
            print(f"[FigureTableGenerator] Failed to download image after {max_retries} retries: {url}: {last_exception}")
            return None, None

        try:

            content_type = response.headers.get('content-type', '').lower()

            # Check content-type: accept image types, octet-stream, and URLs with image extensions
            is_image_content = any(t in content_type for t in ['image', 'jpeg', 'png', 'gif', 'webp', 'svg'])
            is_octet_stream = 'octet-stream' in content_type
            has_image_extension = self._get_extension_from_url(url) is not None

            if not is_image_content and not (is_octet_stream and has_image_extension) and not has_image_extension:
                return None, None

            # Validate that the content is actually an image by checking magic bytes
            content = self._read_limited(response, web_images.MAX_IMAGE_DOWNLOAD_BYTES)
            if content is None:
                self._download_state.reason = web_images.REASON_TOO_LARGE
                return None, None
            if len(content) < 8:
                return None, None

            # Check common image file signatures (magic bytes)
            image_signatures = [
                b'\xff\xd8\xff',      # JPEG
                b'\x89PNG',            # PNG
                b'GIF87a', b'GIF89a',  # GIF
                b'RIFF',              # WEBP (RIFF....WEBP)
                b'<svg',              # SVG
                b'<?xml',             # SVG (XML format)
            ]
            is_valid_image = any(content[:len(sig)] == sig for sig in image_signatures)
            # WEBP specific check
            if content[:4] == b'RIFF' and len(content) > 11 and content[8:12] == b'WEBP':
                is_valid_image = True

            if not is_valid_image and not is_image_content:
                return None, None

            url_hash = hashlib.md5(url.encode()).hexdigest()[:12]
            ext = self._get_extension_from_url(url) or '.png'
            filename = f"img_{url_hash}{ext}"
            filepath = self.output_dir / filename

            with open(filepath, 'wb') as f:
                f.write(content)

            return filepath, content

        except Exception as e:
            print(f"[FigureTableGenerator] Error downloading image {url}: {e}")
            return None, None

    def _decode_data_uri(
        self,
        data_uri: str,
    ) -> Tuple[Optional[Path], Optional[bytes]]:
        """Decode a base64 data URI and save as image file.

        Handles URIs like: data:image/png;base64,iVBORw0KGgo...
        """
        try:
            # Parse: data:[<mediatype>][;base64],<data>
            if ',' not in data_uri:
                return None, None

            header, encoded = data_uri.split(',', 1)

            # Determine extension from MIME type
            ext = '.png'  # default
            mime_to_ext = {
                'image/png': '.png',
                'image/jpeg': '.jpg',
                'image/gif': '.gif',
                'image/webp': '.webp',
                'image/svg+xml': '.svg',
            }
            for mime, extension in mime_to_ext.items():
                if mime in header:
                    ext = extension
                    break

            if ';base64' not in header:
                return None, None

            content = base64.b64decode(encoded)
            if len(content) < 8:
                return None, None

            url_hash = hashlib.md5(encoded[:64].encode()).hexdigest()[:12]
            filename = f"img_{url_hash}{ext}"
            filepath = self.output_dir / filename

            with open(filepath, 'wb') as f:
                f.write(content)

            return filepath, content

        except Exception as e:
            print(f"[FigureTableGenerator] Error decoding data URI: {e}")
            return None, None

    def _get_extension_from_url(self, url: str) -> Optional[str]:
        """Get file extension from URL."""
        parsed = urlparse(url)
        path = parsed.path.lower()
        for ext in self.IMAGE_EXTENSIONS:
            if path.endswith(ext):
                return ext
        return None

    # ========================================================================
    # Table Extraction
    # ========================================================================

    def _extract_tables_for_section(
        self,
        section_id: str,
        section_data: Dict[str, Any],
        content: str,
        evidence_list: List,
    ) -> List[TableData]:
        """Extract numerical data and create tables for a section.

        Extraction priority (evidence-first to reduce hallucination):
          1. HTML table parsing from evidence URLs (most reliable)
          2. LLM-based extraction from evidence content (evidence-grounded)
          3. Pattern-based extraction from evidence/content (fallback)
        """
        tables = []
        section_title = section_data.get("title", "")

        # Build evidence text once for reuse
        evidence_text = self._build_evidence_text(evidence_list)

        # Method 1 (Priority): HTML table parsing from evidence sources
        if evidence_list:
            html_tables = self._extract_html_tables(
                section_id=section_id,
                evidence_list=evidence_list,
                section_title=section_title,
            )
            tables.extend(html_tables)
            if html_tables:
                print(f"[FigureTableGenerator] Section {section_id}: "
                      f"extracted {len(html_tables)} table(s) from HTML sources")

        # Method 2: LLM-based extraction from evidence content (not LLM prose)
        if not tables and self.llm:
            # Prefer evidence text; fall back to section content only if no evidence
            source_text = evidence_text or content
            if source_text:
                extracted_tables = self._extract_tables_with_llm(
                    section_id=section_id,
                    content=source_text,
                    section_title=section_title,
                )
                tables.extend(extracted_tables)
                if extracted_tables:
                    print(f"[FigureTableGenerator] Section {section_id}: "
                          f"extracted {len(extracted_tables)} table(s) via LLM from evidence")

        # Method 3: Pattern-based extraction (fallback)
        if not tables:
            # Use evidence text if available, otherwise fall back to section content
            pattern_source = evidence_text or content
            extracted_tables = self._extract_tables_by_pattern(
                section_id=section_id,
                content=pattern_source,
                section_title=section_title,
            )
            tables.extend(extracted_tables)
            if extracted_tables:
                print(f"[FigureTableGenerator] Section {section_id}: "
                      f"extracted {len(extracted_tables)} table(s) via pattern matching")

        if not tables:
            print(f"[FigureTableGenerator] Section {section_id}: "
                  f"no tables extracted (evidence_text={len(evidence_text)} chars, "
                  f"content={len(content)} chars)")

        # Add source attribution
        if tables and evidence_list:
            primary_source = evidence_list[0] if evidence_list else None
            for table in tables:
                if primary_source and not table.source_url:
                    table.source_url = primary_source.url
                    table.source_title = primary_source.title

        return tables

    # Total characters of evidence fed to LLM table extraction
    EVIDENCE_TEXT_BUDGET = 12000

    def _build_evidence_text(self, evidence_list: List) -> str:
        """Build combined text from evidence content for table extraction.

        Uses the FULL extracted source text, not the 500-char summary
        excerpt: tables and number-dense passages rarely survive into the
        excerpt, which used to starve LLM/pattern table extraction into
        producing nothing. (The old fallback field name 'original_content'
        did not exist on Evidence — the real field is 'extracted_text'.)
        """
        parts = []
        budget = self.EVIDENCE_TEXT_BUDGET
        for evidence in evidence_list[:8]:
            text = (
                getattr(evidence, 'extracted_text', '')
                or getattr(evidence, 'content_excerpt', '')
                or ''
            ).strip()
            if not text:
                continue
            per_item = min(len(text), max(1500, budget // 4))
            parts.append(text[:per_item])
            budget -= per_item
            if budget <= 0:
                break
        return "\n\n".join(parts)

    def _extract_tables_with_llm(
        self,
        section_id: str,
        content: str,
        section_title: str,
    ) -> List[TableData]:
        """Use LLM to extract tabular data from content."""
        tables = []

        # Use more content (up to 8000 chars) for better extraction
        truncated = content[:8000]

        if self.language == "ja":
            prompt = f"""以下のテキストから、表形式で表現すべき数値データを抽出してください。

対象データ:
- 時系列データ（年次、月次推移）
- 項目間の比較データ
- 構成比・シェアデータ（合計100%になるもの）
- 統計データ・ランキング
- 相関関係のあるデータ（2つの数値指標の関係）

セクションタイトル: {section_title}

テキスト:
{truncated}

以下のJSON形式で返答してください。データがない場合は空配列[]を返してください。
```json
[
  {{
    "title": "表のタイトル",
    "headers": ["列1", "列2", "列3"],
    "rows": [["データ1", "データ2", "データ3"]],
    "data_type": "time_series|comparison|distribution|correlation|statistics",
    "unit": "単位（億円、%、人など）"
  }}
]
```

data_typeの分類基準:
- time_series: 時間軸に沿ったデータ（年、月、四半期）
- comparison: 複数項目の並列比較
- distribution: 構成比・割合（合計100%前後）
- correlation: 2つの数値指標の関係性
- statistics: 集計値、平均値、中央値など

JSONのみを返してください。"""
        else:
            prompt = f"""Analyze the following text and extract numerical data suitable for table format.

Look for:
- Time series data (yearly, monthly trends)
- Comparisons between items
- Distribution/share data (totaling ~100%)
- Statistics, rankings, percentages
- Correlated data (relationship between two metrics)

Section Title: {section_title}

Content:
{truncated}

Return a JSON array of tables:
```json
[
  {{
    "title": "Table title",
    "headers": ["Col1", "Col2", "Col3"],
    "rows": [["data1", "data2", "data3"]],
    "data_type": "time_series|comparison|distribution|correlation|statistics",
    "unit": "unit of measurement"
  }}
]
```

data_type classification:
- time_series: Data along time axis (year, month, quarter)
- comparison: Side-by-side comparison of items
- distribution: Composition/share (totals ~100%)
- correlation: Relationship between two numeric metrics
- statistics: Aggregated values, averages, medians

Return ONLY valid JSON, no other text."""

        try:
            response = self.llm.generate(prompt)
            response_text = response.content

            extracted = self._parse_json_array(response_text)

            for idx, table_data in enumerate(extracted):
                if not table_data.get("headers") or not table_data.get("rows"):
                    continue
                # Skip tables with only 1 row of data (not useful)
                if len(table_data["rows"]) < 2:
                    continue

                table = TableData(
                    table_id=f"table_{section_id}_{idx+1}",
                    title=table_data.get("title", f"Table {idx+1}"),
                    caption=table_data.get("title", ""),
                    headers=table_data["headers"],
                    rows=table_data["rows"],
                    section_id=section_id,
                    data_type=table_data.get("data_type", "general"),
                    unit=table_data.get("unit"),
                )
                tables.append(table)

        except Exception as e:
            print(f"[FigureTableGenerator] Error extracting tables with LLM: {e}")

        return tables

    def _extract_html_tables(
        self,
        section_id: str,
        evidence_list: List,
        section_title: str,
        max_tables: int = 2,
    ) -> List[TableData]:
        """Extract tables from HTML pages referenced in evidence."""
        tables = []

        try:
            from bs4 import BeautifulSoup
        except ImportError:
            return tables

        session = self._get_fetch_session()
        for evidence in evidence_list[:3]:
            if len(tables) >= max_tables:
                break

            # Documents (PDF/XLSX...) have no HTML tables; skip the fetch
            if any(evidence.url.lower().endswith(ext) for ext in
                   ('.pdf', '.xlsx', '.xls', '.docx', '.pptx', '.csv')):
                continue

            try:
                with self._leaf_permit():
                    response = session.get(
                        evidence.url,
                        timeout=(5, 10),
                    )
                response.raise_for_status()
                soup = BeautifulSoup(response.content, 'html.parser')

                html_tables = soup.find_all('table')

                for t_idx, html_table in enumerate(html_tables):
                    if len(tables) >= max_tables:
                        break

                    headers, rows = self._parse_html_table(html_table)
                    if not headers or len(rows) < 2:
                        continue
                    # Skip navigation or layout tables (too few columns)
                    if len(headers) < 2:
                        continue

                    table = TableData(
                        table_id=f"table_{section_id}_html_{len(tables)+1}",
                        title=self._guess_table_title(html_table, section_title),
                        caption=f"Source: {evidence.title}",
                        headers=headers,
                        rows=rows[:20],  # Limit rows
                        source_url=evidence.url,
                        source_title=evidence.title,
                        section_id=section_id,
                        data_type=self._guess_data_type(headers, rows),
                    )
                    tables.append(table)

            except Exception as e:
                print(f"[FigureTableGenerator] Error parsing HTML tables from {evidence.url}: {e}")

        return tables

    def _parse_html_table(self, table_tag) -> Tuple[List[str], List[List[str]]]:
        """Parse an HTML table tag into headers and rows."""
        headers = []
        rows = []

        # Extract headers
        thead = table_tag.find('thead')
        if thead:
            th_tags = thead.find_all('th')
            headers = [th.get_text(strip=True) for th in th_tags]

        # If no thead, try first row
        if not headers:
            first_row = table_tag.find('tr')
            if first_row:
                th_tags = first_row.find_all('th')
                if th_tags:
                    headers = [th.get_text(strip=True) for th in th_tags]

        # Extract rows
        tbody = table_tag.find('tbody') or table_tag
        for tr in tbody.find_all('tr'):
            cells = tr.find_all(['td', 'th'])
            if cells:
                row = [cell.get_text(strip=True) for cell in cells]
                # Skip if this is the header row
                if row == headers:
                    continue
                if any(cell.strip() for cell in row):
                    rows.append(row)

        # If no headers found, use first data row as headers
        if not headers and rows:
            headers = rows.pop(0)

        return headers, rows

    def _guess_table_title(self, table_tag, fallback_title: str) -> str:
        """Guess table title from surrounding HTML elements."""
        # Check for caption tag
        caption = table_tag.find('caption')
        if caption:
            return caption.get_text(strip=True)

        # Check preceding sibling for heading
        prev = table_tag.find_previous_sibling(['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'strong'])
        if prev:
            text = prev.get_text(strip=True)
            if len(text) < 100:
                return text

        return f"{fallback_title} - Data"

    def _guess_data_type(self, headers: List[str], rows: List[List[str]]) -> str:
        """Guess the data type from headers and content."""
        headers_lower = [h.lower() for h in headers]

        # Time series: has year/date column
        time_keywords = ['year', 'date', '年', '月', '四半期', 'quarter', 'period', '年度']
        if any(any(kw in h for kw in time_keywords) for h in headers_lower):
            return "time_series"

        # Distribution: has percentage/share column
        dist_keywords = ['%', 'share', 'シェア', '割合', '構成比', 'ratio', 'percentage']
        if any(any(kw in h for kw in dist_keywords) for h in headers_lower):
            return "distribution"

        # Check if data contains mostly percentages
        pct_count = 0
        total_cells = 0
        for row in rows[:5]:
            for cell in row[1:]:
                total_cells += 1
                if isinstance(cell, str) and ('%' in cell or '％' in cell):
                    pct_count += 1
        if total_cells > 0 and pct_count / total_cells > 0.5:
            return "distribution"

        return "comparison"

    def _extract_tables_by_pattern(
        self,
        section_id: str,
        content: str,
        section_title: str,
    ) -> List[TableData]:
        """Extract tabular data using pattern matching."""
        tables = []

        # Look for year-based data patterns
        years = self.YEAR_PATTERN.findall(content)
        if years and len(set(years)) >= 2:
            time_series = self._extract_time_series(content, years)
            if time_series:
                table = TableData(
                    table_id=f"table_{section_id}_ts",
                    title=f"{section_title} - Time Series Data",
                    caption="Extracted time series data",
                    headers=["Year"] + list(time_series.keys()),
                    rows=self._format_time_series_rows(time_series),
                    section_id=section_id,
                    data_type="time_series",
                )
                tables.append(table)

        # Look for percentage comparisons
        percentages = self.PERCENTAGE_PATTERN.findall(content)
        if not tables and percentages and len(percentages) >= 3:
            pct_table = self._extract_percentage_data(content, section_id, section_title)
            if pct_table:
                tables.append(pct_table)

        return tables

    def _extract_time_series(
        self,
        content: str,
        years: List[str],
    ) -> Dict[str, Dict[str, Any]]:
        """Extract time series data from content."""
        time_series = {}

        for year in set(years):
            pattern = rf'{year}[年\s:：]?\s*([\d,]+\.?\d*)\s*(億|万|%|円|ドル)?'
            matches = re.findall(pattern, content)
            if matches:
                for value, unit in matches:
                    metric = unit or "Value"
                    if metric not in time_series:
                        time_series[metric] = {}
                    try:
                        time_series[metric][year] = float(value.replace(',', ''))
                    except ValueError:
                        pass

        return time_series

    def _extract_percentage_data(
        self,
        content: str,
        section_id: str,
        section_title: str,
    ) -> Optional[TableData]:
        """Extract percentage/distribution data from content."""
        # Find patterns like "ItemA: 30%" or "ItemA（30%）" or "ItemA 30%"
        patterns = [
            re.compile(r'([^\d\n]{2,20})[：:]\s*(\d+\.?\d*)\s*[%％]'),
            re.compile(r'([^\d\n]{2,20})[\(（]\s*(\d+\.?\d*)\s*[%％][\)）]'),
            re.compile(r'「([^」]+)」\s*(\d+\.?\d*)\s*[%％]'),
        ]

        items = []
        for pattern in patterns:
            matches = pattern.findall(content)
            for name, value in matches:
                name = name.strip().strip('・-– ')
                try:
                    items.append((name, float(value)))
                except ValueError:
                    pass

        if len(items) < 3:
            return None

        # Deduplicate
        seen = set()
        unique_items = []
        for name, value in items:
            if name not in seen:
                seen.add(name)
                unique_items.append((name, value))

        if len(unique_items) < 3:
            return None

        headers = ["Item", "Percentage (%)"]
        rows = [[name, f"{value:.1f}"] for name, value in unique_items[:10]]

        return TableData(
            table_id=f"table_{section_id}_pct",
            title=f"{section_title} - Distribution",
            caption="Extracted distribution data",
            headers=headers,
            rows=rows,
            section_id=section_id,
            data_type="distribution",
            unit="%",
        )

    def _format_time_series_rows(
        self,
        time_series: Dict[str, Dict[str, Any]],
    ) -> List[List[Any]]:
        """Format time series data into table rows."""
        if not time_series:
            return []

        all_years = set()
        for metric_data in time_series.values():
            all_years.update(metric_data.keys())

        years = sorted(all_years)
        rows = []

        for year in years:
            row = [year]
            for metric in time_series.keys():
                value = time_series[metric].get(year, "")
                row.append(value)
            rows.append(row)

        return rows

    def _parse_json_array(self, text: str) -> List[Dict]:
        """Robustly parse a JSON array from LLM response text."""
        # Try direct parse
        text = text.strip()
        try:
            result = json.loads(text)
            if isinstance(result, list):
                return result
        except json.JSONDecodeError:
            pass

        # Extract from code block
        code_block = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
        if code_block:
            try:
                result = json.loads(code_block.group(1).strip())
                if isinstance(result, list):
                    return result
            except json.JSONDecodeError:
                pass

        # Find outermost brackets
        start = text.find('[')
        end = text.rfind(']')
        if start != -1 and end > start:
            try:
                result = json.loads(text[start:end + 1])
                if isinstance(result, list):
                    return result
            except json.JSONDecodeError:
                pass

        return []

    # ========================================================================
    # LLM Visualization Recommendation
    # ========================================================================

    def _recommend_visualization(self, table: TableData) -> ChartType:
        """
        Use LLM to recommend the best chart type for a table.

        Falls back to rule-based selection if LLM is unavailable.
        """
        if not self.llm:
            return self._rule_based_chart_selection(table)

        # Prepare compact data summary
        data_summary = f"Title: {table.title}\n"
        data_summary += f"Headers: {table.headers}\n"
        data_summary += f"Row count: {len(table.rows)}\n"
        data_summary += f"Sample rows (first 5):\n"
        for row in table.rows[:5]:
            data_summary += f"  {row}\n"
        data_summary += f"Data type hint: {table.data_type}\n"
        data_summary += f"Unit: {table.unit or 'N/A'}"

        prompt = f"""Analyze the following data and recommend the SINGLE best chart type for visualization.

{data_summary}

Available chart types:
- line: Time series, trends over time, continuous data
- bar: Categorical comparison, discrete items side by side
- pie: Composition/share of a whole (only when ≤8 categories, data sums to ~100%)
- area: Cumulative trends, stacked time series
- scatter: Correlation between two numeric variables
- stacked_bar: Part-to-whole comparison across categories
- horizontal_bar: Comparison with long category labels or many items (>6)

Return ONLY the chart type name (one word), nothing else.
Example: line"""

        try:
            response = self.llm.generate(prompt)
            recommended = response.content.strip().lower().replace('"', '').replace("'", "")

            # Map to ChartType
            type_map = {
                "line": ChartType.LINE,
                "bar": ChartType.BAR,
                "pie": ChartType.PIE,
                "area": ChartType.AREA,
                "scatter": ChartType.SCATTER,
                "stacked_bar": ChartType.STACKED_BAR,
                "horizontal_bar": ChartType.HORIZONTAL_BAR,
            }
            if recommended in type_map:
                return type_map[recommended]

        except Exception as e:
            print(f"[FigureTableGenerator] LLM chart recommendation failed: {e}")

        return self._rule_based_chart_selection(table)

    def _rule_based_chart_selection(self, table: TableData) -> ChartType:
        """Rule-based chart type selection based on data characteristics."""
        num_rows = len(table.rows)
        num_cols = len(table.headers)

        if table.data_type == "time_series":
            if num_cols > 3:
                return ChartType.AREA
            return ChartType.LINE

        if table.data_type == "distribution":
            if num_rows <= 8:
                return ChartType.PIE
            return ChartType.HORIZONTAL_BAR

        if table.data_type == "correlation":
            return ChartType.SCATTER

        if table.data_type == "comparison":
            if num_cols > 3 and num_rows > 3:
                return ChartType.STACKED_BAR
            if num_rows > 6:
                return ChartType.HORIZONTAL_BAR
            return ChartType.BAR

        # Default: BAR for small data, HORIZONTAL_BAR for many items
        if num_rows > 6:
            return ChartType.HORIZONTAL_BAR
        return ChartType.BAR

    # ========================================================================
    # Chart Generation
    # ========================================================================

    def _generate_chart_for_table(
        self,
        table: TableData,
    ) -> Optional[Figure]:
        """Generate a chart for a table using the recommended chart type."""
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            import matplotlib.font_manager as fm

            # Set up fonts and style (matplotlib or seaborn theme)
            self._apply_chart_style(plt, fm)

            # Get LLM-recommended or rule-based chart type
            chart_type = self._recommend_visualization(table)

            # Prepare data
            if len(table.headers) < 2 or len(table.rows) < 2:
                return None

            x_labels = [str(row[0]) for row in table.rows]
            data_columns = self._extract_numeric_columns(table)

            if not data_columns:
                return None

            # Create figure
            fig, ax = plt.subplots(figsize=(10, 6))

            # Render chart
            success = self._render_chart(ax, chart_type, x_labels, data_columns, table)

            if not success:
                plt.close(fig)
                return None

            # Set title and labels
            ax.set_title(table.title, fontsize=14, fontweight='bold', pad=15)
            if table.unit:
                ax.set_ylabel(table.unit, fontsize=11)

            plt.tight_layout()

            # Save chart
            chart_filename = f"chart_{table.table_id}.png"
            chart_path = self.output_dir / chart_filename
            plt.savefig(chart_path, dpi=150, bbox_inches='tight',
                        facecolor='white', edgecolor='none')
            plt.close(fig)

            with open(chart_path, 'rb') as f:
                image_data = f.read()

            chart_type_label = chart_type.value.replace("_", " ").title()
            chart_figure = Figure(
                figure_id=f"chart_{table.table_id}",
                figure_type=FigureType.CHART,
                title=f"{table.title}",
                caption=f"{chart_type_label} chart: {table.caption}" if table.caption else table.title,
                source_url=table.source_url,
                source_title=table.source_title,
                section_id=table.section_id,
                image_path=chart_path,
                image_data=image_data,
                alt_text=f"Chart showing {table.title}",
                chart_data={
                    "chart_type": chart_type.value,
                    "labels": [str(x) for x in x_labels],
                    "series": {str(name): [f"{v:g}" for v in values]
                               for name, values in data_columns},
                    "x_axis": str(table.headers[0]) if table.headers else "",
                    "y_axis": str(table.unit or ""),
                    "unit": str(table.unit or ""),
                    "annotation": table.caption or "",
                },
            )

            return chart_figure

        except ImportError:
            print("[FigureTableGenerator] matplotlib not installed. Install with: pip install matplotlib")
            return None
        except Exception as e:
            print(f"[FigureTableGenerator] Error generating chart: {e}")
            return None

    def _get_seaborn(self):
        """Import seaborn if selected and available; warn once on failure."""
        if self.chart_library != "seaborn":
            return None
        try:
            import seaborn as sns
            return sns
        except ImportError:
            if not self._seaborn_warned:
                print("[FigureTableGenerator] seaborn not installed; "
                      "falling back to matplotlib. Install with: pip install seaborn")
                self._seaborn_warned = True
            return None

    def _apply_chart_style(self, plt, fm):
        """
        Apply the configured chart style (matplotlib or seaborn theme).

        Seaborn's set_theme resets rcParams, so Japanese fonts are
        re-applied afterwards in both branches.
        """
        sns = self._get_seaborn()
        if sns is not None:
            sns.set_theme(style="whitegrid", palette="deep")
            self._setup_matplotlib_fonts(plt, fm)
            plt.rcParams.update({
                "axes.spines.top": False,
                "axes.spines.right": False,
                "figure.facecolor": "white",
            })
        else:
            self._setup_matplotlib_fonts(plt, fm)
            self._setup_chart_style(plt)
        return sns

    def _setup_matplotlib_fonts(self, plt, fm):
        """Configure matplotlib for Japanese font support."""
        try:
            japanese_fonts = ['IPAGothic', 'IPAexGothic', 'Noto Sans CJK JP',
                              'Yu Gothic', 'Hiragino Sans', 'MS Gothic']
            available_fonts = [f.name for f in fm.fontManager.ttflist]
            for font in japanese_fonts:
                if font in available_fonts:
                    plt.rcParams['font.family'] = font
                    break
        except Exception:
            pass

    def _setup_chart_style(self, plt):
        """Set professional chart styling."""
        plt.rcParams.update({
            'axes.grid': True,
            'grid.alpha': 0.3,
            'grid.linestyle': '--',
            'axes.spines.top': False,
            'axes.spines.right': False,
            'axes.labelsize': 11,
            'xtick.labelsize': 10,
            'ytick.labelsize': 10,
            'legend.fontsize': 10,
            'figure.facecolor': 'white',
        })

    def _extract_numeric_columns(
        self, table: TableData,
    ) -> List[Tuple[str, List[float]]]:
        """Extract numeric columns from table data."""
        data_columns = []

        for col_idx in range(1, len(table.headers)):
            col_data = []
            for row in table.rows:
                try:
                    if col_idx < len(row):
                        val = row[col_idx]
                        if isinstance(val, (int, float)):
                            col_data.append(float(val))
                        elif isinstance(val, str):
                            clean_val = val.replace(',', '').replace('億', '').replace('万', '')
                            clean_val = clean_val.replace('%', '').replace('％', '').strip()
                            col_data.append(float(clean_val))
                        else:
                            col_data.append(0)
                    else:
                        col_data.append(0)
                except (ValueError, TypeError):
                    col_data.append(0)
            data_columns.append((table.headers[col_idx], col_data))

        # Filter out all-zero columns
        data_columns = [(label, data) for label, data in data_columns
                        if any(v != 0 for v in data)]

        return data_columns

    def _render_chart(
        self,
        ax,
        chart_type: ChartType,
        x_labels: List[str],
        data_columns: List[Tuple[str, List[float]]],
        table: TableData,
    ) -> bool:
        """Render a specific chart type. Returns True on success."""
        try:
            if chart_type == ChartType.LINE:
                return self._render_line_chart(ax, x_labels, data_columns)
            elif chart_type == ChartType.BAR:
                return self._render_bar_chart(ax, x_labels, data_columns)
            elif chart_type == ChartType.PIE:
                return self._render_pie_chart(ax, x_labels, data_columns)
            elif chart_type == ChartType.AREA:
                return self._render_area_chart(ax, x_labels, data_columns)
            elif chart_type == ChartType.SCATTER:
                return self._render_scatter_chart(ax, x_labels, data_columns)
            elif chart_type == ChartType.STACKED_BAR:
                return self._render_stacked_bar_chart(ax, x_labels, data_columns)
            elif chart_type == ChartType.HORIZONTAL_BAR:
                return self._render_horizontal_bar_chart(ax, x_labels, data_columns)
            else:
                return self._render_bar_chart(ax, x_labels, data_columns)
        except Exception as e:
            print(f"[FigureTableGenerator] Failed to render {chart_type.value}: {e}")
            # Fallback to bar chart
            try:
                return self._render_bar_chart(ax, x_labels, data_columns)
            except Exception:
                return False

    def _render_line_chart(self, ax, x_labels, data_columns) -> bool:
        """Render a line chart."""
        for i, (label, data) in enumerate(data_columns):
            color = CHART_COLORS[i % len(CHART_COLORS)]
            ax.plot(x_labels, data, marker='o', label=label, color=color,
                    linewidth=2, markersize=6)
        if len(data_columns) > 1:
            ax.legend(loc='best')
        ax.tick_params(axis='x', rotation=45)
        return True

    def _render_bar_chart(self, ax, x_labels, data_columns) -> bool:
        """Render a grouped bar chart."""
        import numpy as np

        x = np.arange(len(x_labels))
        width = 0.8 / max(len(data_columns), 1)

        for i, (label, data) in enumerate(data_columns):
            color = CHART_COLORS[i % len(CHART_COLORS)]
            offset = (i - len(data_columns) / 2 + 0.5) * width
            bars = ax.bar(x + offset, data, width, label=label, color=color,
                          edgecolor='white', linewidth=0.5)
            # Add value labels on bars for small datasets
            if len(x_labels) <= 6 and len(data_columns) <= 3:
                for bar, val in zip(bars, data):
                    if val != 0:
                        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                                f'{val:,.0f}', ha='center', va='bottom', fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, rotation=45, ha='right')
        if len(data_columns) > 1:
            ax.legend(loc='best')
        return True

    def _render_pie_chart(self, ax, x_labels, data_columns) -> bool:
        """Render a pie chart."""
        if not data_columns:
            return False

        # Use first data column
        label_name, values = data_columns[0]
        colors = PIE_COLORS[:len(values)]

        # Filter out zero/negative values
        filtered = [(label, val) for label, val in zip(x_labels, values) if val > 0]
        if len(filtered) < 2:
            return False

        labels, vals = zip(*filtered)

        # Calculate percentages for autopct
        total = sum(vals)
        wedges, texts, autotexts = ax.pie(
            vals,
            labels=labels,
            colors=colors[:len(vals)],
            autopct=lambda pct: f'{pct:.1f}%' if pct >= 3 else '',
            startangle=90,
            pctdistance=0.75,
            wedgeprops={'edgecolor': 'white', 'linewidth': 1.5},
        )

        # Style text
        for text in texts:
            text.set_fontsize(9)
        for autotext in autotexts:
            autotext.set_fontsize(8)
            autotext.set_fontweight('bold')

        ax.set_aspect('equal')
        ax.grid(False)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        return True

    def _render_area_chart(self, ax, x_labels, data_columns) -> bool:
        """Render a stacked area chart."""
        import numpy as np

        x = np.arange(len(x_labels))

        # Stack data
        bottom = np.zeros(len(x_labels))
        for i, (label, data) in enumerate(data_columns):
            color = CHART_COLORS[i % len(CHART_COLORS)]
            data_arr = np.array(data)
            ax.fill_between(x, bottom, bottom + data_arr, label=label,
                            color=color, alpha=0.7)
            ax.plot(x, bottom + data_arr, color=color, linewidth=0.8)
            bottom += data_arr

        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, rotation=45, ha='right')
        if len(data_columns) > 1:
            ax.legend(loc='upper left')
        ax.set_xlim(0, len(x_labels) - 1)
        return True

    def _render_scatter_chart(self, ax, x_labels, data_columns) -> bool:
        """Render a scatter chart."""
        if len(data_columns) < 2:
            # Use x_labels as numeric if possible, otherwise use index
            try:
                x_vals = [float(str(l).replace(',', '')) for l in x_labels]
            except ValueError:
                x_vals = list(range(len(x_labels)))
            y_label, y_vals = data_columns[0]

            color = CHART_COLORS[0]
            ax.scatter(x_vals, y_vals, color=color, s=60, alpha=0.7, edgecolors='white')
            ax.set_xlabel(x_labels[0] if x_labels else "X")
            ax.set_ylabel(y_label)
        else:
            # Two data columns: use first as X, second as Y
            x_label, x_vals = data_columns[0]
            y_label, y_vals = data_columns[1]

            color = CHART_COLORS[0]
            ax.scatter(x_vals, y_vals, color=color, s=60, alpha=0.7, edgecolors='white')
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_label)

            # Add labels for each point
            if len(x_labels) <= 15:
                for i, label in enumerate(x_labels):
                    if i < len(x_vals) and i < len(y_vals):
                        ax.annotate(label, (x_vals[i], y_vals[i]),
                                    textcoords="offset points", xytext=(5, 5),
                                    fontsize=7, alpha=0.8)

        return True

    def _render_stacked_bar_chart(self, ax, x_labels, data_columns) -> bool:
        """Render a stacked bar chart."""
        import numpy as np

        x = np.arange(len(x_labels))
        width = 0.6

        bottom = np.zeros(len(x_labels))
        for i, (label, data) in enumerate(data_columns):
            color = CHART_COLORS[i % len(CHART_COLORS)]
            data_arr = np.array(data)
            ax.bar(x, data_arr, width, label=label, color=color,
                   bottom=bottom, edgecolor='white', linewidth=0.5)
            bottom += data_arr

        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, rotation=45, ha='right')
        ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1))
        return True

    def _render_horizontal_bar_chart(self, ax, x_labels, data_columns) -> bool:
        """Render a horizontal bar chart."""
        import numpy as np

        if not data_columns:
            return False

        y = np.arange(len(x_labels))

        if len(data_columns) == 1:
            label, data = data_columns[0]
            color = CHART_COLORS[0]
            bars = ax.barh(y, data, color=color, edgecolor='white', linewidth=0.5)
            # Add value labels
            for bar, val in zip(bars, data):
                if val != 0:
                    ax.text(bar.get_width() + max(data) * 0.02, bar.get_y() + bar.get_height() / 2,
                            f'{val:,.0f}', ha='left', va='center', fontsize=9)
        else:
            height = 0.8 / max(len(data_columns), 1)
            for i, (label, data) in enumerate(data_columns):
                color = CHART_COLORS[i % len(CHART_COLORS)]
                offset = (i - len(data_columns) / 2 + 0.5) * height
                ax.barh(y + offset, data, height, label=label, color=color,
                        edgecolor='white', linewidth=0.5)
            ax.legend(loc='best')

        ax.set_yticks(y)
        ax.set_yticklabels(x_labels)
        ax.invert_yaxis()
        return True

    # ========================================================================
    # Markdown Integration
    # ========================================================================

    def _markdown_figure_block(self, fig, counter: list, missing_note: str = "Image") -> List[str]:
        """One figure as Markdown: '**図N　タイトル**' above the image and
        ONE caption block below it (caption text, then 見るべき点). Only a
        figure whose image is there gets a number."""
        lines: List[str] = []
        shown = False
        # a web image's title / caption is text from someone else's page:
        # written as plain text (no brackets, tags or line breaks that
        # Markdown would read as markup). Charts are written as before.
        web = getattr(fig, "figure_type", None) == FigureType.IMAGE
        title = web_images.plain_text(fig.title) if web else fig.title
        if fig.image_path:
            image_path = Path(fig.image_path) if not isinstance(fig.image_path, Path) else fig.image_path
            if image_path.exists():
                number = _planned_number(fig)
                if not number:
                    counter[0] += 1
                    number = counter[0]
                lines += [f'**{figure_heading(number, title, self.language)}**', '',
                          f'![{title}]({fig.image_path})', '']
                shown = True
            else:
                lines += [f'<!-- {missing_note} not found: {fig.image_path} -->']
        caption = figure_caption_lines(fig) if shown else \
            ([str(fig.caption).strip()] if str(fig.caption or "").strip() else [])
        if web:
            caption = [web_images.plain_text(c) for c in caption]
        lines += [f'*{c}*' for c in caption]
        return lines

    def _insert_section_figures(
        self,
        result_lines: list,
        section_id: str,
        collection: 'FigureTableCollection',
        inserted_sections: set,
        counter: Optional[list] = None,
    ) -> None:
        """Insert figures, tables, and charts for a section into result_lines.
        ``counter`` ([n]) numbers the figures in report order."""
        if section_id in inserted_sections:
            return
        inserted_sections.add(section_id)
        counter = counter if counter is not None else [0]

        # Add figures for this section
        section_figures = collection.get_figures_for_section(section_id)
        for fig in section_figures:
            result_lines.append('')
            result_lines.extend(self._markdown_figure_block(fig, counter))
            if fig.source_url:
                result_lines.append(f'Source: [{fig.source_title or fig.source_url}]({fig.source_url})')
            result_lines.append('')

        # Add tables for this section
        section_tables = collection.get_tables_for_section(section_id)
        for table in section_tables:
            result_lines.append('')
            result_lines.append(f'**{table.title}**')
            result_lines.append('')

            header_line = '| ' + ' | '.join(str(h) for h in table.headers) + ' |'
            separator = '|' + '|'.join(['---'] * len(table.headers)) + '|'
            result_lines.append(header_line)
            result_lines.append(separator)

            for row in table.rows:
                row_line = '| ' + ' | '.join(str(cell) for cell in row) + ' |'
                result_lines.append(row_line)

            result_lines.append('')
            # Caption (distinct from title)
            if table.caption and table.caption != table.title:
                result_lines.append(f'*{table.caption}*')
            if table.source_url:
                result_lines.append(f'*Source: [{table.source_title or "Link"}]({table.source_url})*')
            result_lines.append('')

        # Add charts for this section
        section_charts = collection.get_charts_for_section(section_id)
        for chart in section_charts:
            result_lines.append('')
            result_lines.extend(self._markdown_figure_block(chart, counter, missing_note="Chart"))
            result_lines.append('')

    def add_figures_to_markdown(
        self,
        markdown_content: str,
        collection: FigureTableCollection,
    ) -> str:
        """Add figures and tables to markdown content.

        A chapter's figures go at the END of its body: before the next
        chapter heading, an unnumbered heading at the chapter's level or
        above, or a back-matter heading (付録 / References / 用語集 …) —
        never under the heading before the text, and never after the
        References. Figures are numbered 図1, 図2 … in report order.

        A collection with planned numbers (figure first) is placed by
        report.figure_layout; this method then handles what has no number."""
        layout = _figure_layout()
        if layout is not None and getattr(layout, "has_numbers", lambda c: False)(collection):
            return layout.add_figures_to_markdown(
                markdown_content, collection, language=self.language,
                legacy=self.add_figures_to_markdown)
        lines = markdown_content.split('\n')
        result_lines: List[str] = []
        current = None                 # (section id, heading level)
        seen: set = set()
        inserted_sections: set = set()
        counter = [0]
        rule = re.compile(r'^\s*(?:-{3,}|\*{3,}|_{3,})\s*$')

        def flush():
            nonlocal current
            if current is None:
                return
            # after the chapter's last line: before the blank lines / the
            # horizontal rule that separate it from what follows
            cut = len(result_lines)
            while cut > 0 and (not result_lines[cut - 1].strip() or rule.match(result_lines[cut - 1])):
                cut -= 1
            block: List[str] = []
            self._insert_section_figures(block, current[0], collection, inserted_sections, counter)
            result_lines[cut:cut] = block
            current = None

        for line in lines:
            m = re.match(r'^(#{2,6})\s+(.*)$', line)
            if m:
                level, text = len(m.group(1)), m.group(2).strip()
                sid = chapter_number(text)
                closes, starts = _ends_chapter(text, level, sid, current, seen)
                if closes:
                    flush()
                if starts:
                    current = (sid, level)
                    seen.add(sid)
            result_lines.append(line)

        # the last chapter, when nothing follows it
        flush()

        # Append orphaned figures (section_id="" or unmatched) at the end
        orphan_figures = [f for f in collection.figures if f.section_id not in inserted_sections]
        orphan_charts = [c for c in collection.charts if c.section_id not in inserted_sections]
        orphan_tables = [t for t in collection.tables if t.section_id not in inserted_sections]

        if orphan_figures or orphan_charts or orphan_tables:
            result_lines.append('')
            result_lines.append('---')
            result_lines.append('')
            for item in orphan_figures + orphan_charts:
                if item.image_path:
                    image_path = Path(item.image_path) if not isinstance(item.image_path, Path) else item.image_path
                    if image_path.exists():
                        result_lines.extend(self._markdown_figure_block(item, counter))
                        result_lines.append('')
            for table in orphan_tables:
                result_lines.append(f'**{table.title}**')
                result_lines.append('')
                header_line = '| ' + ' | '.join(str(h) for h in table.headers) + ' |'
                separator = '|' + '|'.join(['---'] * len(table.headers)) + '|'
                result_lines.append(header_line)
                result_lines.append(separator)
                for row in table.rows:
                    row_line = '| ' + ' | '.join(str(cell) for cell in row) + ' |'
                    result_lines.append(row_line)
                result_lines.append('')

        return '\n'.join(result_lines)

    # ========================================================================
    # DOCX Integration
    # ========================================================================

    def add_figures_to_docx(
        self,
        docx_path: Path,
        collection: FigureTableCollection,
        output_path: Path = None,
    ) -> Optional[Path]:
        """
        Add figures and tables to an existing DOCX file.

        Args:
            docx_path: Path to original DOCX
            collection: Collection of figures and tables
            output_path: Output path (defaults to *_with_figures.docx)

        Returns:
            Path to updated DOCX or None on failure
        """
        try:
            from docx import Document
            from docx.shared import Inches, Pt
            from docx.enum.text import WD_ALIGN_PARAGRAPH
        except ImportError:
            print("[FigureTableGenerator] python-docx not installed. Install with: pip install python-docx")
            return None

        layout = _figure_layout()
        if layout is not None and getattr(layout, "has_numbers", lambda c: False)(collection):
            # planned numbers (figure first): placed by report.figure_layout
            return layout.add_figures_to_docx(
                docx_path, collection, language=self.language, output_path=output_path,
                legacy=self.add_figures_to_docx)

        # Formats python-docx can embed; SVG/WebP downloads must be skipped,
        # not attempted (add_picture raises UnrecognizedImageError)
        EMBEDDABLE_IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tiff'}

        try:
            doc = Document(docx_path)
            output_path = output_path or docx_path.parent / f"{docx_path.stem}_with_figures.docx"

            # Where each chapter's body ends. A chapter ends at the next
            # chapter heading, at an unnumbered heading at its level or
            # above, or at a back-matter heading (付録 / Verification /
            # Quality / References / 用語集 / 処理中の警告 …). The LAST
            # chapter ends before that back matter — or, when nothing
            # follows it, before the section properties (w:sectPr), never
            # after them. Insertion is anchored on ELEMENTS (each new block
            # goes right before its chapter's end), so the figures keep
            # their order and indices cannot drift.
            body = doc.element.body
            ends = self._docx_chapter_ends(doc)
            matched_sections = {sid for sid, _anchor in ends}
            counter = [0]
            language = self.language

            def _place(elem, anchor):
                if anchor is not None:
                    anchor.addprevious(elem)
                else:
                    body.append(elem)

            def _drop(*elems):
                for e in elems:
                    if e is not None and e.getparent() is not None:
                        e.getparent().remove(e)

            def _image_exists(img_path) -> bool:
                """Check if image path exists on disk."""
                if not img_path:
                    return False
                p = Path(img_path) if not isinstance(img_path, Path) else img_path
                return p.exists()

            def _embeddable(img_path) -> bool:
                if not _image_exists(img_path):
                    return False
                suffix = Path(img_path).suffix.lower()
                if suffix and suffix not in EMBEDDABLE_IMAGE_SUFFIXES:
                    print(f"[FigureTableGenerator] skipping non-embeddable "
                          f"image format {suffix}: {img_path}")
                    return False
                return True

            def _add_image(item, anchor):
                """図N　タイトル / the image / ONE caption block, kept on one
                page (keep_with_next on the title and the image)."""
                created = []
                try:
                    title_p = doc.add_paragraph()
                    created.append(title_p._element)  # noqa: SLF001
                    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    planned = _planned_number(item)
                    title_run = title_p.add_run(figure_heading(planned or counter[0] + 1, item.title, language))
                    title_run.bold = True
                    title_run.font.size = Pt(10)
                    keep_with_next(title_p)

                    p = doc.add_paragraph()
                    created.append(p._element)  # noqa: SLF001
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    _add_docx_picture(p.add_run(), item.image_path, Inches)
                    keep_with_next(p)

                    lines = figure_caption_lines(item)
                    if lines:
                        caption_p = doc.add_paragraph()
                        created.append(caption_p._element)  # noqa: SLF001
                        caption_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        for i, line in enumerate(lines):
                            run = caption_p.add_run(line)
                            run.font.size = Pt(9)
                            run.italic = True
                            if i < len(lines) - 1:
                                run.add_break()
                except Exception:
                    _drop(*created)       # no title or caption without its image
                    raise
                if not planned:
                    counter[0] += 1
                for elem in created:
                    _place(elem, anchor)

            def _add_table(elem, anchor):
                # Add table title
                title_p = doc.add_paragraph()
                title_run = title_p.add_run(elem.title)
                title_run.bold = True
                title_run.font.size = Pt(10)
                keep_with_next(title_p)
                docx_table = caption_p = None
                try:
                    # Add table
                    docx_table = doc.add_table(
                        rows=len(elem.rows) + 1,
                        cols=len(elem.headers),
                    )
                    docx_table.style = 'Light Grid'

                    # Headers
                    for j, header in enumerate(elem.headers):
                        docx_table.rows[0].cells[j].text = str(header)

                    # Data rows
                    for row_idx, row in enumerate(elem.rows):
                        for col_idx, cell in enumerate(row):
                            if col_idx < len(elem.headers):
                                docx_table.rows[row_idx + 1].cells[col_idx].text = str(cell)

                    # Add caption below the table
                    if elem.caption and elem.caption != elem.title:
                        caption_p = doc.add_paragraph()
                        caption_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        caption_run = caption_p.add_run(elem.caption)
                        caption_run.font.size = Pt(9)
                        caption_run.italic = True
                except Exception:
                    _drop(title_p._element, docx_table._tbl if docx_table is not None else None,  # noqa: SLF001
                          caption_p._element if caption_p is not None else None)  # noqa: SLF001
                    raise

                # title, table and caption at the chapter's end, in order
                _place(title_p._element, anchor)  # noqa: SLF001
                _place(docx_table._tbl, anchor)  # noqa: SLF001
                if caption_p is not None:
                    _place(caption_p._element, anchor)  # noqa: SLF001

            skipped_elements = 0

            # chapters in report order: the figure numbers follow the report
            for section_id, anchor in ends:
                elements = []
                # charts, then tables, then images (as before)
                for chart in collection.get_charts_for_section(section_id):
                    if _embeddable(chart.image_path):
                        elements.append(('image', chart))
                for table in collection.get_tables_for_section(section_id):
                    elements.append(('table', table))
                for fig in collection.get_figures_for_section(section_id):
                    if _embeddable(fig.image_path):
                        elements.append(('image', fig))

                for elem_type, elem in elements:
                    # One corrupt image or malformed table must not abort the
                    # whole insertion (previously a single failure dropped
                    # every figure in the report)
                    try:
                        if elem_type == 'image':
                            _add_image(elem, anchor)
                        else:
                            _add_table(elem, anchor)
                    except Exception as elem_err:
                        skipped_elements += 1
                        label = getattr(elem, 'title', '') or getattr(elem, 'caption', '')
                        print(f"[FigureTableGenerator] skipping one "
                              f"{elem_type} ('{str(label)[:40]}') in section "
                              f"{section_id}: {elem_err}")

            # Append orphaned figures (section_id="" or unmatched) at end of
            # the document body (before its section properties)
            orphan_figures = [f for f in collection.figures if f.section_id not in matched_sections]
            orphan_charts = [c for c in collection.charts if c.section_id not in matched_sections]
            end_anchor = self._docx_body_end(body)
            for item in orphan_figures + orphan_charts:
                if not _embeddable(item.image_path):
                    continue
                try:
                    _add_image(item, end_anchor)
                except Exception as elem_err:
                    skipped_elements += 1
                    print(f"[FigureTableGenerator] skipping one orphan image: {elem_err}")

            if skipped_elements:
                print(f"[FigureTableGenerator] {skipped_elements} element(s) "
                      f"skipped during DOCX insertion (see messages above)")

            doc.save(output_path)
            return output_path

        except Exception as e:
            print(f"[FigureTableGenerator] Error adding figures to DOCX: {e}")
            return None

    @staticmethod
    def _docx_body_end(body):
        """The element new blocks go before at the end of the body: the
        body-level section properties (w:sectPr), or None (append)."""
        for child in reversed(list(body)):
            if str(getattr(child, "tag", "")).endswith("}sectPr"):
                return child
        return None

    @staticmethod
    def _docx_heading_level(paragraph) -> Optional[int]:
        """Heading level of a paragraph (Title = 0), None for body text."""
        try:
            name = paragraph.style.name or ""
        except Exception:
            return None
        if name == "Title":
            return 0
        m = re.match(r"Heading\s*(\d*)$", name)
        if not m:
            return None
        return int(m.group(1)) if m.group(1) else 1

    def _docx_chapter_ends(self, doc) -> List[Tuple[str, Any]]:
        """[(section id, element the chapter's body ends before)] in report
        order. The anchor is the heading that follows the chapter, or —
        for a chapter nothing follows — the body's w:sectPr (None when the
        body has none: append)."""
        body = doc.element.body
        ends: List[Tuple[str, Any]] = []
        current = None                 # (section id, heading level)
        seen: set = set()
        for paragraph in doc.paragraphs:
            level = self._docx_heading_level(paragraph)
            el = paragraph._element  # noqa: SLF001
            if level is None or el.getparent() is not body:
                continue               # body text, or a paragraph nested in a table
            text = paragraph.text.strip()
            sid = chapter_number(text)
            closes, starts = _ends_chapter(text, level, sid, current, seen)
            if closes:
                ends.append((current[0], el))
                current = None
            if starts:
                current = (sid, level)
                seen.add(sid)
        if current is not None:
            ends.append((current[0], self._docx_body_end(body)))
        return ends

    @staticmethod
    def _move_paragraph_after(doc, paragraph, index):
        """Move a paragraph/table to after the given index in document body.

        Uses lxml XML manipulation to relocate the element, since
        python-docx does not natively support paragraph reordering.
        """
        try:
            body = doc.element.body
            # Collect all block-level children (paragraphs + tables)
            children = list(body)
            para_elem = paragraph._element  # noqa: SLF001

            # Clamp index
            if index < 0:
                index = 0
            if index >= len(children):
                # Already at the end, nothing to move
                return

            # Remove from current position
            body.remove(para_elem)
            # Re-read children after removal
            children = list(body)

            if index >= len(children):
                body.append(para_elem)
            else:
                children[index].addprevious(para_elem)
        except Exception as e:
            # Non-fatal: figure stays at end of document
            print(f"[FigureTableGenerator] Could not reposition element: {e}")

    @staticmethod
    def _move_table_after(doc, table, index):
        """Move a table element to after the given index in document body."""
        try:
            body = doc.element.body
            children = list(body)
            tbl_elem = table._tbl  # noqa: SLF001

            if index < 0:
                index = 0
            if index >= len(children):
                return

            body.remove(tbl_elem)
            children = list(body)

            if index >= len(children):
                body.append(tbl_elem)
            else:
                children[index].addprevious(tbl_elem)
        except Exception as e:
            print(f"[FigureTableGenerator] Could not reposition table: {e}")

    # ========================================================================
    # PDF Integration
    # ========================================================================

    def add_figures_to_pdf(
        self,
        markdown_content: str,
        collection: FigureTableCollection,
        output_path: Path,
    ) -> Optional[Path]:
        """
        Generate a PDF with figures and tables from markdown + collection.

        Uses the markdown integration and then converts to PDF.

        Args:
            markdown_content: Original markdown content
            collection: Collection of figures and tables
            output_path: Output PDF path

        Returns:
            Path to generated PDF or None on failure
        """
        # First, add figures to markdown
        updated_md = self.add_figures_to_markdown(markdown_content, collection)

        # Try to convert to PDF using available tools
        try:
            import markdown

            # Convert markdown to HTML
            html_content = markdown.markdown(
                updated_md,
                extensions=['tables', 'fenced_code'],
            )

            # Embed chart images as base64 in HTML
            html_content = self._embed_images_in_html(html_content, collection)

            # Wrap in HTML template
            html_doc = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
body {{ font-family: 'Noto Sans CJK JP', 'Yu Gothic', sans-serif; margin: 40px; line-height: 1.6; }}
table {{ border-collapse: collapse; width: 100%; margin: 15px 0; }}
th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
th {{ background-color: #4C78A8; color: white; }}
tr:nth-child(even) {{ background-color: #f9f9f9; }}
img {{ max-width: 100%; height: auto; display: block; margin: 15px auto; }}
h1 {{ color: #2c3e50; border-bottom: 2px solid #4C78A8; padding-bottom: 10px; }}
h2 {{ color: #34495e; border-bottom: 1px solid #bdc3c7; padding-bottom: 5px; }}
em {{ color: #7f8c8d; font-size: 0.9em; }}
</style>
</head>
<body>
{html_content}
</body>
</html>"""

            # Write HTML (can be converted to PDF via weasyprint or wkhtmltopdf)
            html_path = output_path.with_suffix('.html')
            with open(html_path, 'w', encoding='utf-8') as f:
                f.write(html_doc)

            # Try weasyprint for PDF conversion
            try:
                from weasyprint import HTML
                HTML(filename=str(html_path)).write_pdf(str(output_path))
                return output_path
            except ImportError:
                pass

            # Fallback: return HTML if PDF conversion unavailable
            print("[FigureTableGenerator] PDF conversion requires weasyprint. HTML generated instead.")
            return html_path

        except ImportError:
            print("[FigureTableGenerator] markdown library not installed for PDF generation.")
            return None
        except Exception as e:
            print(f"[FigureTableGenerator] Error generating PDF: {e}")
            return None

    def _embed_images_in_html(self, html_content: str, collection: FigureTableCollection) -> str:
        """Replace image file paths with base64 embedded images in HTML."""
        all_figures = collection.figures + collection.charts
        for fig in all_figures:
            path = Path(fig.image_path) if fig.image_path else None   # a str after a restore
            if path and path.exists():
                try:
                    with open(path, 'rb') as f:
                        img_data = base64.b64encode(f.read()).decode('utf-8')
                    ext = path.suffix.lstrip('.').lower()
                    if ext == 'jpg':
                        ext = 'jpeg'
                    data_uri = f"data:image/{ext};base64,{img_data}"
                    html_content = html_content.replace(str(fig.image_path), data_uri)
                except Exception:
                    pass
        return html_content

    # ========================================================================
    # Export / Utility
    # ========================================================================

    def export_collection(
        self,
        collection: FigureTableCollection,
        filepath: Path,
    ) -> None:
        """Export figure/table collection to JSON."""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(collection.to_dict(), f, ensure_ascii=False, indent=2)
        # the web image decisions sit next to it
        if Path(filepath).parent.resolve() != Path(self.output_dir).resolve():
            self._write_web_image_record(Path(filepath).parent)


def add_figures_to_report(
    report_path: Path,
    session,
    evidence_locker,
    llm_client=None,
    output_dir: Path = None,
    language: str = "ja",
    proxies: Dict[str, str] = None,
    verify_ssl: bool = True,
    chart_library: str = "matplotlib",
) -> Path:
    """
    Add figures and tables to an existing report.

    Args:
        report_path: Path to the report file
        session: Research session
        evidence_locker: Evidence locker
        llm_client: Optional LLM client for analysis
        output_dir: Output directory for images
        language: Language for captions
        proxies: Proxy settings dict
        verify_ssl: Whether to verify SSL certificates
        chart_library: Chart rendering library ("matplotlib" or "seaborn")

    Returns:
        Path to the updated report
    """
    if output_dir is None:
        output_dir = report_path.parent / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    generator = FigureTableGenerator(
        llm_client=llm_client,
        output_dir=output_dir,
        language=language,
        proxies=proxies,
        verify_ssl=verify_ssl,
        chart_library=chart_library,
    )

    collection = generator.generate_figures_and_tables(
        session=session,
        evidence_locker=evidence_locker,
    )

    # Read existing report with encoding fallback
    content = None
    encodings = ['utf-8', 'utf-8-sig', 'cp932', 'shift_jis', 'latin-1']
    for encoding in encodings:
        try:
            with open(report_path, 'r', encoding=encoding) as f:
                content = f.read()
            break
        except UnicodeDecodeError:
            continue

    if content is None:
        with open(report_path, 'r', encoding='utf-8', errors='replace') as f:
            content = f.read()

    suffix = report_path.suffix.lower()

    if suffix == '.md':
        updated_content = generator.add_figures_to_markdown(content, collection)
        updated_path = report_path.parent / f"{report_path.stem}_with_figures.md"
        with open(updated_path, 'w', encoding='utf-8') as f:
            f.write(updated_content)

    elif suffix == '.docx':
        updated_path = generator.add_figures_to_docx(
            docx_path=report_path,
            collection=collection,
        )
        if not updated_path:
            updated_path = report_path

    elif suffix == '.pdf' or suffix == '.html':
        updated_path = generator.add_figures_to_pdf(
            markdown_content=content,
            collection=collection,
            output_path=report_path.parent / f"{report_path.stem}_with_figures.pdf",
        )
        if not updated_path:
            updated_path = report_path

    else:
        # Fallback: treat as markdown
        updated_content = generator.add_figures_to_markdown(content, collection)
        updated_path = report_path.parent / f"{report_path.stem}_with_figures.md"
        with open(updated_path, 'w', encoding='utf-8') as f:
            f.write(updated_content)

    # Export collection metadata
    collection_path = output_dir / "figures_tables.json"
    generator.export_collection(collection, collection_path)

    return updated_path
