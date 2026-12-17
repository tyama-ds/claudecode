"""
付録E: what the image model read from web figures — estimates, never facts.

``build_estimate_appendix(figures, language, use_summary)`` renders the
``Figure.vlm_estimate`` of accepted web images as one render-only,
citation-exempt, claim-exempt and uncounted chapter. Every reading line
carries the label 【画像からの推定】 (English 【Image estimate】).

- The values line is printed only for a model graded A (``values_shown``
  set at reading time, the estimate's grade A, and — when the run's use
  summary says how charts were read — mode "values"). Otherwise only the
  features are printed: the chart type, the largest item and the trend.
- Figures are named by their title (and page title), never by a figure
  number (図N): the source's own figure label is removed, and so is any
  other 図N in the printed text (the report numbers its own figures).
- All text comes from web pages or a model: it is printed as plain text
  (no markup, no brackets, no citation tags).
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import urlparse

SECTION_ID = {"ja": "付録E", "en": "Appendix E"}
TITLE = {"ja": "画像から読み取った推定値（事実として扱わない）",
         "en": "Values estimated from images (not facts)"}
LABEL = {"ja": "【画像からの推定】", "en": "【Image estimate】"}
CHART_TYPE_NAMES = {
    "ja": {"bar": "棒グラフ", "hbar": "横棒グラフ", "line": "折れ線グラフ", "pie": "円グラフ",
           "stacked_bar": "積み上げ棒グラフ", "table": "表", "other": "その他の図"},
    "en": {"bar": "bar chart", "hbar": "horizontal bar chart", "line": "line chart",
           "pie": "pie chart", "stacked_bar": "stacked bar chart", "table": "table",
           "other": "other chart"},
}
TREND_NAMES = {
    "ja": {"up": "増加", "down": "減少", "flat": "横ばい", "mixed": "増減あり"},
    "en": {"up": "increasing", "down": "decreasing", "flat": "flat", "mixed": "mixed"},
}
INTRO = {
    "ja": ("この付録の値は、Web から取得した図の画像を画像認識モデル（{model}、性能の評価: {grade}）が"
           "読み取った推定です。出典の公表値ではなく、本文・計算・考察には使っていません。"
           "元の図の出典で確かめてください。"),
    "en": ("The values in this appendix are estimates that an image-recognition model ({model}, "
           "benchmark grade: {grade}) read from figure images taken from the Web. They are not "
           "values published by the sources and are not used in the body, the calculations or "
           "the insight chapter. Check them against the source of the original figure."),
}
NO_VALUES = {
    "ja": "このモデルの評価は A ではないため、値は載せず、グラフの種類・最大の項目・傾向だけを載せています。",
    "en": "The model is not graded A, so no values are shown: only the chart type, the largest "
          "item and the trend.",
}
UNGRADED = {"ja": "未測定", "en": "not measured"}

MAX_FIGURES = 50
MAX_SERIES_LINES = 6
_TITLE_CHARS = 80
_PAGE_TITLE_CHARS = 60
_LABEL_CHARS = 30

# the source page's own figure number at the start of a caption (the same
# rule as figure_first._SOURCE_LABEL) and any other figure number in text
# (figure_first._FIG_REF): either would be read as the report's 図N
_SOURCE_LABEL = re.compile(
    r"^[\s　]*(?:(?:図表?|表|(?<![A-Za-z])(?:Figure|Fig\.?))[\s　]*[0-9０-９]+"
    r"(?:[\s　]*[-‐－−–.．・][\s　]*[0-9０-９]+)*"
    r"|第[\s　]*[0-9０-９]+[\s　]*図)[\s　]*[:：.．、)）]?[\s　]*", re.I)
_FIG_NUMBER = re.compile(
    r"(?:図表?|(?<![A-Za-z])(?:Figure|Fig\.?))[\s　]*[0-9０-９]+(?:[\s　]*[-‐－−–.．][\s　]*[0-9０-９]+)*",
    re.I)
# HTML tags and citation tags ([SOURCE 3], [12]) are dropped whole; the
# remaining characters that are markup in Markdown / HTML become spaces
_TAG = re.compile(r"<[^<>]{0,200}>")
_CITATION = re.compile(r"\[\s*(?:SOURCE|出典)?[:：]?\s*[0-9０-９]+(?:\s*[,，、]\s*[0-9０-９]+)*\s*\]", re.I)
_MARKUP = re.compile(r"[\[\]<>|*_#`\\{}~]+")
_HOST = re.compile(r"^[A-Za-z0-9.-]{1,253}$")
# a model name as config.VLM_MODEL_PATTERN allows it (no markup)
_MODEL_CHARS = re.compile(r"[^A-Za-z0-9._:/@+-]+")


def _plain(text: Any, limit: int, *, strip_label: bool = False) -> str:
    """One line of plain text: no control characters, no markup, no figure
    number, at most ``limit`` characters."""
    s = unicodedata.normalize("NFC", str(text or ""))
    s = re.sub(r"[\x00-\x1f\x7f]+", " ", s)
    if strip_label:
        s = _SOURCE_LABEL.sub("", s, count=1)
    # keep the word, drop the number: 「図3のとおり」 -> 「図のとおり」
    s = _FIG_NUMBER.sub(lambda m: "図" if m.group(0).startswith("図") else "figure", s)
    s = _TAG.sub(" ", s)
    s = _CITATION.sub(" ", s)
    s = _MARKUP.sub(" ", s)
    s = re.sub(r"[ \t　]+", " ", s).strip(" 　:：、,")
    if len(s) > limit:
        s = s[:limit - 1].rstrip() + "…"
    return s


def _get(fig: Any, name: str) -> Any:
    if isinstance(fig, dict):
        return fig.get(name)
    return getattr(fig, name, None)


def _figures(figures: Any) -> List[Any]:
    """The web-image figures of a collection or a list of figures."""
    if figures is None:
        return []
    if hasattr(figures, "figures") and not isinstance(figures, (list, tuple, dict)):
        figures = list(getattr(figures, "figures", []) or [])
    out = []
    for fig in figures or []:
        ftype = _get(fig, "figure_type")
        ftype = getattr(ftype, "value", ftype)
        if ftype not in (None, "image"):
            continue                    # the tool's own charts are never read
        if isinstance(_get(fig, "vlm_estimate"), dict):
            out.append(fig)
    # figure-first runs number their figures: keep that order
    numbered = [f for f in out if isinstance(_get(f, "number"), int)]
    if len(numbered) == len(out):
        out.sort(key=lambda f: _get(f, "number"))
    return out[:MAX_FIGURES]


def _number(value: float, language: str) -> str:
    v = float(value)
    if v == 0:
        text = "0"
    elif abs(v) >= 100:
        text = f"{v:,.1f}".rstrip("0").rstrip(".")
    elif abs(v) >= 1:
        text = f"{v:,.2f}".rstrip("0").rstrip(".")
    else:
        text = f"{v:.3g}"
    return f"約{text}" if language == "ja" else f"about {text}"


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _host(est: Dict[str, Any], fig: Any) -> str:
    host = str(est.get("page_host") or "")
    if not host:
        try:
            host = urlparse(str(_get(fig, "source_url") or "")).hostname or ""
        except ValueError:
            host = ""
    host = host.strip().lower()
    return host if _HOST.match(host) else ""


def _values_allowed(est: Dict[str, Any], use_summary: Dict[str, Any]) -> bool:
    """D12: values only for a model graded A."""
    if est.get("values_shown") is not True or est.get("grade") != "A":
        return False
    mode = use_summary.get("chart_read") if isinstance(use_summary, dict) else None
    return mode in (None, "values")


def _feature_line(est: Dict[str, Any], language: str) -> str:
    ja = language == "ja"
    parts = []
    ctype = CHART_TYPE_NAMES[language].get(str(est.get("chart_type") or ""))
    if ctype:
        parts.append(f"種類: {ctype}。" if ja else f"Type: {ctype}.")
    top = _plain(est.get("max_label"), _LABEL_CHARS)
    if top:
        parts.append(f"最大の項目: {top}。" if ja else f"Largest item: {top}.")
    trend = TREND_NAMES[language].get(str(est.get("trend") or ""))
    if trend:
        parts.append(f"傾向: {trend}。" if ja else f"Trend: {trend}.")
    if not parts:
        return ""
    return f"- {LABEL[language]}" + ("".join(parts) if ja else " " + " ".join(parts))


def _value_lines(est: Dict[str, Any], language: str) -> List[str]:
    ja = language == "ja"
    series = [s for s in est.get("series") or [] if isinstance(s, dict)]
    unit = _plain(est.get("unit"), 10)
    if ja:
        tail = f"（単位: {unit}、画像の表記による）" if unit else "（単位は画像に書かれていません）"
    else:
        tail = f" (unit: {unit}, as written in the image)" if unit else " (no unit in the image)"
    lines = []
    for s in series[:MAX_SERIES_LINES]:
        cells = []
        for p in s.get("points") or []:
            if not isinstance(p, dict) or not _finite(p.get("value")):
                continue
            label = _plain(p.get("label"), _LABEL_CHARS)
            if label:
                cells.append(f"{label} {_number(p['value'], language)}" if ja
                             else f"{label}: {_number(p['value'], language)}")
        if not cells:
            continue
        name = _plain(s.get("name"), _LABEL_CHARS) if len(series) > 1 else ""
        head = (f"{name}: " if name else "")
        body = "／".join(cells) if ja else " / ".join(cells)
        lines.append(f"- {LABEL[language]}" + ("" if ja else " ") + head + body + tail)
    return lines


def build_estimate_appendix(figures, language: str, use_summary: Dict[str, Any]) -> Optional[str]:
    """付録E as Markdown, or None when no figure has a reading to print.

    ``figures``: Figure objects (or their to_dict() dicts, or a
    FigureTableCollection); only web images with ``vlm_estimate`` count.
    ``use_summary``: ``VisionUse.summary()`` (model, grade, chart_read);
    an empty dict falls back to each estimate's own model and grade."""
    language = "en" if str(language or "").lower().startswith("en") else "ja"
    ja = language == "ja"
    summary = use_summary if isinstance(use_summary, dict) else {}
    blocks: List[str] = []
    models: List[str] = []
    grades: List[str] = []
    any_values = False
    any_features_only = False
    for fig in _figures(figures):
        est = _get(fig, "vlm_estimate")
        values = _values_allowed(est, summary)
        lines = []
        feature = _feature_line(est, language)
        if feature:
            lines.append(feature)
        if values:
            value_lines = _value_lines(est, language)
            lines.extend(value_lines)
            values = bool(value_lines)
        if not lines:
            continue
        any_values = any_values or values
        any_features_only = any_features_only or not values
        title = _plain(_get(fig, "title"), _TITLE_CHARS, strip_label=True) or (
            "Web の図" if ja else "Web figure")
        page = _plain(_get(fig, "source_title"), _PAGE_TITLE_CHARS, strip_label=True)
        if ja:
            head = f"### 「{title}」" + (f"（{page}）" if page and page != title else "")
        else:
            head = f"### \u201c{title}\u201d" + (f" ({page})" if page and page != title else "")
        host = _host(est, fig)
        if host:
            lines.append(f"- 画像の出典: {host}" if ja else f"- Image source: {host}")
        blocks.append("\n".join([head] + lines))
        model = str(est.get("model") or "")
        if model and model not in models:
            models.append(model)
        grade = est.get("grade")
        if grade and grade not in grades:
            grades.append(str(grade))
    if not blocks:
        return None
    model = ", ".join(m for m in (_MODEL_CHARS.sub("", str(x))[:100]
                                  for x in ([summary["model"]] if summary.get("model") else models))
                      if m) or "-"
    grade = summary.get("grade") if "grade" in summary else (grades[0] if len(grades) == 1 else None)
    grade_text = _plain(grade, 5) if grade else UNGRADED[language]
    parts = [f"## {SECTION_ID[language]}. {TITLE[language]}", "",
             INTRO[language].format(model=model, grade=grade_text)]
    if any_features_only and not any_values:
        parts.append("")
        parts.append(NO_VALUES[language])
    for block in blocks:
        parts.append("")
        parts.append(block)
    return "\n".join(parts).rstrip() + "\n"
