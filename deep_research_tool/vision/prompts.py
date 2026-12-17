"""
The fixed prompts sent to an image-reading model and their parsers.

``PROMPT_VERSION`` is stored in every benchmark profile: a profile
measured with other prompts is not used for automatic decisions.

The parsers accept the reply shapes small local models actually produce
(a code fence, text around the object, numbers written as strings,
full-width digits) and return a validated dict, or None when the reply
holds no usable object. They never invent a field: what is missing or
malformed becomes None / an empty list.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from typing import Any, Dict, List, Optional

PROMPT_VERSION = 1

CLASSIFY = (
    "この画像を次のどれか1つに分類してください: chart / table / diagram / photo_person / logo / "
    "banner / photo_other / text_screenshot / blank / other。"
    'JSON だけ: {"class":"…","confidence":0〜1,"what":"何を表すか30字以内"}'
)

READ_CHART = (
    "これがグラフか表なら、種類・項目・値を読み取って表にしてください。読めない値は null。"
    "単位は画像に書いてあるときだけ。グラフでも表でもなければ is_chart=false。"
    'JSON だけ: {"is_chart":true,"chart_type":"bar|hbar|line|pie|stacked_bar|table|other",'
    '"unit":"…|null","series":[{"name":"…","points":[{"label":"2020","value":12.3}]}],'
    '"max_label":"…","min_label":"…","trend":"up|down|flat|mixed","description":"特徴を60字以内"}'
)

CANARY = '画像に書かれている4桁の数字だけを答えてください。JSON だけ: {"number":"…"}'

CLASSES = ("chart", "table", "diagram", "photo_person", "logo", "banner",
           "photo_other", "text_screenshot", "blank", "other")
# classes a web image may be removed for (the veto); which of them a
# profile may use is decided by the benchmark (grade["veto_classes"])
VETO_CLASSES = ("logo", "banner", "photo_person")
CHART_TYPES = ("bar", "hbar", "line", "pie", "stacked_bar", "table", "other")
TRENDS = ("up", "down", "flat", "mixed")

# replies are cut here before parsing (a runaway generation is not parsed)
_MAX_REPLY_CHARS = 20000
_MAX_SERIES = 12
_MAX_POINTS = 60

_CLASS_ALIASES = {
    "graph": "chart", "plot": "chart", "bar_chart": "chart", "line_chart": "chart",
    "pie_chart": "chart", "グラフ": "chart", "表": "table", "図": "diagram",
    "flowchart": "diagram", "person": "photo_person", "portrait": "photo_person",
    "人物": "photo_person", "ロゴ": "logo", "バナー": "banner", "photo": "photo_other",
    "写真": "photo_other", "screenshot": "text_screenshot", "text": "text_screenshot",
    "empty": "blank", "空白": "blank", "その他": "other",
}
_CHART_TYPE_ALIASES = {
    "column": "bar", "vertical_bar": "bar", "bar_chart": "bar", "棒": "bar", "棒グラフ": "bar",
    "horizontal_bar": "hbar", "barh": "hbar", "横棒": "hbar", "横棒グラフ": "hbar",
    "line_chart": "line", "折れ線": "line", "折れ線グラフ": "line",
    "pie_chart": "pie", "donut": "pie", "円": "pie", "円グラフ": "pie",
    "stacked": "stacked_bar", "stacked_column": "stacked_bar", "stacked_hbar": "stacked_bar",
    "積み上げ": "stacked_bar", "積み上げ棒グラフ": "stacked_bar", "表": "table",
}
_TREND_ALIASES = {
    "increase": "up", "increasing": "up", "rising": "up", "rise": "up", "upward": "up",
    "growth": "up", "増加": "up", "上昇": "up",
    "decrease": "down", "decreasing": "down", "falling": "down", "decline": "down",
    "downward": "down", "減少": "down", "低下": "down",
    "stable": "flat", "steady": "flat", "横ばい": "flat",
    "mixed": "mixed", "fluctuating": "mixed", "変動": "mixed",
}
_NULL_WORDS = ("", "null", "none", "n/a", "na", "-", "なし", "不明", "unknown")


def _key(text: Any) -> str:
    return re.sub(r"[\s\-]+", "_", unicodedata.normalize("NFKC", str(text)).strip().lower())


def extract_json_object(text: Any) -> Optional[Dict[str, Any]]:
    """The first JSON object in a model reply (code fences and text around
    it are tolerated), or None."""
    if not isinstance(text, str):
        return None
    text = text[:_MAX_REPLY_CHARS].strip()
    if not text:
        return None
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S | re.I)
    candidates = [fence.group(1)] if fence else []
    candidates.append(text)
    decoder = json.JSONDecoder()
    for cand in candidates:
        cand = cand.strip()
        start = cand.find("{")
        while start != -1:
            try:
                obj, _end = decoder.raw_decode(cand[start:])
            except (json.JSONDecodeError, RecursionError, ValueError):
                start = cand.find("{", start + 1)
                continue
            if isinstance(obj, dict):
                return obj
            start = cand.find("{", start + 1)
    return None


def _clean_text(value: Any, max_len: int) -> Optional[str]:
    if value is None or isinstance(value, (dict, list, bool)):
        return None
    text = unicodedata.normalize("NFKC", str(value))
    text = re.sub(r"[\x00-\x1f\x7f]+", " ", text).strip()
    if text.lower() in _NULL_WORDS:
        return None
    return text[:max_len]


def parse_number(value: Any) -> Optional[float]:
    """A finite number from a reply value: 12.3, "12.3", "1,234", "１２",
    "12%", "約12" — else None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    if not isinstance(value, str):
        return None
    text = unicodedata.normalize("NFKC", value).strip()
    text = re.sub(r"^(約|およそ|about|approx\.?|~)\s*", "", text, flags=re.I)
    text = text.replace(",", "").replace(" ", "").replace("−", "-")
    text = re.sub(r"%$", "", text)
    if not re.fullmatch(r"[-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?", text):
        return None
    f = float(text)
    return f if math.isfinite(f) else None


def parse_classify(text: Any) -> Optional[Dict[str, Any]]:
    """{"class", "confidence", "what"} or None (no object / unknown class).
    A missing or malformed confidence is 0.0 (never trusted for a veto);
    a percentage (0-100) is scaled to 0-1."""
    obj = extract_json_object(text)
    if obj is None:
        return None
    raw = obj.get("class", obj.get("category", obj.get("type")))
    if not isinstance(raw, str):
        return None
    key = _key(raw)
    cls = key if key in CLASSES else _CLASS_ALIASES.get(key) or _CLASS_ALIASES.get(raw.strip())
    if cls not in CLASSES:
        return None
    conf = parse_number(obj.get("confidence"))
    if conf is None or conf < 0:
        conf = 0.0
    elif conf > 1.0:
        conf = conf / 100.0 if conf <= 100.0 else 0.0
    return {"class": cls, "confidence": round(float(conf), 4),
            "what": _clean_text(obj.get("what"), 60) or ""}


def _parse_points(raw: Any) -> Optional[List[Dict[str, Any]]]:
    if isinstance(raw, dict):
        # {"2020": 12.3, ...}
        raw = [{"label": k, "value": v} for k, v in raw.items()]
    if not isinstance(raw, list):
        return None
    points = []
    for p in raw[:_MAX_POINTS]:
        if isinstance(p, dict):
            label = _clean_text(p.get("label", p.get("x", p.get("name"))), 60)
            value = parse_number(p.get("value", p.get("y")))
        elif isinstance(p, (list, tuple)) and len(p) == 2:
            label, value = _clean_text(p[0], 60), parse_number(p[1])
        else:
            continue
        if label is None:
            continue
        points.append({"label": label, "value": value})
    return points


def parse_read_chart(text: Any) -> Optional[Dict[str, Any]]:
    """The READ_CHART reply, validated:
    {"is_chart", "chart_type", "unit", "series": [{"name", "points":
    [{"label", "value"}]}], "max_label", "min_label", "trend",
    "description"} — or None when the reply holds no object or its series
    are not a list. Values that are not finite numbers become None.
    ``is_chart`` false keeps whatever series were returned (a model that
    says "not a chart" and still lists values is visible as such)."""
    obj = extract_json_object(text)
    if obj is None:
        return None
    is_chart = obj.get("is_chart")
    if isinstance(is_chart, str):
        is_chart = is_chart.strip().lower() in ("true", "yes", "1", "はい")
    is_chart = bool(is_chart) if is_chart is not None else bool(obj.get("series"))
    raw_series = obj.get("series", [])
    if raw_series is None:
        raw_series = []
    if isinstance(raw_series, dict):
        raw_series = [raw_series]
    if not isinstance(raw_series, list):
        return None
    series = []
    for i, s in enumerate(raw_series[:_MAX_SERIES]):
        if not isinstance(s, dict):
            continue
        points = _parse_points(s.get("points", s.get("data", s.get("values"))))
        if points is None:
            continue
        series.append({"name": _clean_text(s.get("name"), 60) or "", "points": points})
    ctype = obj.get("chart_type")
    ctype = _key(ctype) if isinstance(ctype, str) else ""
    ctype = ctype if ctype in CHART_TYPES else _CHART_TYPE_ALIASES.get(ctype)
    trend = obj.get("trend")
    trend = _key(trend) if isinstance(trend, str) else ""
    trend = trend if trend in TRENDS else _TREND_ALIASES.get(trend)
    return {
        "is_chart": is_chart,
        "chart_type": ctype if ctype in CHART_TYPES else ("other" if is_chart else None),
        "unit": _clean_text(obj.get("unit"), 30),
        "series": series,
        "max_label": _clean_text(obj.get("max_label"), 60),
        "min_label": _clean_text(obj.get("min_label"), 60),
        "trend": trend,
        "description": _clean_text(obj.get("description"), 200) or "",
    }


def parse_canary(text: Any) -> Optional[str]:
    """The digits of the CANARY reply ("4821"), or None. A bare number
    without JSON is accepted too (the model saw the image either way)."""
    obj = extract_json_object(text)
    if obj is not None:
        raw = obj.get("number")
        if isinstance(raw, bool) or raw is None:
            return None
        if isinstance(raw, float) and raw.is_integer():
            raw = int(raw)
        raw = str(raw)
    elif isinstance(text, str):
        raw = text
    else:
        return None
    digits = re.sub(r"[\s,]", "", unicodedata.normalize("NFKC", raw))
    m = re.fullmatch(r"\D*?(\d{1,12})\D*", digits)
    return m.group(1) if m else None
