"""
The optional uses of the image-reading model (VLM) in a report run.

Two uses, both off by default (``ReportConfig.vlm_image_check`` /
``vlm_chart_read``) and both decided per run by the saved benchmark
profile (``vision.profile.usable``):

1. **Web-image veto** (``check_image``). The figure stage asks the model
   about a web image only AFTER the rules accepted it and it was
   registered (report-wide dedup). The model can remove an image (a veto
   needs a class the benchmark measured, confidence >= 0.6); it can never
   bring back an image the rules rejected. Any error keeps the rule
   decision.
2. **Chart reading** (``read_chart``) of accepted WEB images only (the
   tool's own charts are never read: their data is known). The result is
   validated and stored on the figure as ``Figure.vlm_estimate``; it is
   printed only in 付録E as 【画像からの推定】 (``estimate_chapter``),
   never as a fact. Values are printed only for a model graded A.

Both uses share one request cap (``vlm_max_images``, a thread-safe
counter: the figure stage places sections in parallel) and stop when
``should_stop()`` says so (a saving run past its time budget). Replies
are cached in ``<figures>/vlm_cache.json`` keyed by the image bytes, the
model, the server and the prompt version, so a resumed run asks again
for nothing.

``make_vision_use(config)`` returns None when both uses are off, no
model is set, the client cannot be built, or nothing is usable — and
then the figure stage runs exactly as before.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import threading
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .prompts import (CHART_TYPES, CLASSIFY, PROMPT_VERSION, READ_CHART, TRENDS, VETO_CLASSES,
                      parse_classify, parse_read_chart)

# the same thresholds and token budgets as the benchmark, so that a run
# behaves as the profile measured
from .bench import MAX_TOKENS, VETO_CONFIDENCE

MODES = ("off", "auto", "on")
CHART_READ_MODES = ("off", "features", "values")
# mode "on" without a passing profile: only the classes every benchmark
# measures (a person photo is measured only with a labelled folder)
DEFAULT_VETO_CLASSES = ("logo", "banner")
# the classes a chart reading is asked for (no class known = asked too)
READ_CLASSES = ("chart", "table")

# validation of a chart reading (design §11.8)
MIN_LABELS = 2
MAX_LABELS = 20
MAX_UNIT_CHARS = 10
MAX_SERIES = 6
MAX_LABEL_CHARS = 40
MAX_NAME_CHARS = 40
MAX_DESCRIPTION_CHARS = 120

CACHE_NAME = "vlm_cache.json"
CACHE_VERSION = 1
MAX_CACHE_ENTRIES = 1000
MAX_CACHE_BYTES = 20 * 1024 * 1024

WARN_SOURCE = "VLM"


def _llm_stage(label: str):
    try:
        from ..utils.timing import llm_stage
        return llm_stage(label)
    except Exception:                                   # pragma: no cover
        from contextlib import nullcontext
        return nullcontext()


def _is_cancellation(exc: BaseException) -> bool:
    try:
        from .client import _is_cancellation as check
        return check(exc)
    except Exception:                                   # pragma: no cover
        return False


def _warn_once(severity: str, message: str) -> None:
    """Add a report warning unless the same message is already recorded
    (make_vision_use may run more than once in a run)."""
    try:
        from ..utils.helpers import ResearchWarnings
        collector = ResearchWarnings.get_instance()
        if any(w.get("message") == message and w.get("source") == WARN_SOURCE
               for w in collector.get_all()):
            return
        level = getattr(ResearchWarnings, severity, ResearchWarnings.LOW)
        collector.add(level, WARN_SOURCE, message)
    except Exception:
        print(f"[VLM] {message}")


# ---------------------------------------------------------------------------
# verdicts and readings
# ---------------------------------------------------------------------------

@dataclass
class ImageVerdict:
    """The model's answer about one web image. ``veto`` is True only for a
    measured veto class with confidence >= 0.6; an error or a skip never
    vetoes (the rule decision stays)."""
    veto: bool
    cls: str
    confidence: float
    seconds: float
    error: Optional[str] = None
    skipped: Optional[str] = None       # "off" | "rejected" | "cap" | "time" | "no_image"

    def to_dict(self) -> Dict[str, Any]:
        """The ``vlm`` block of web_images.json (class, confidence, seconds;
        error / skipped only when set)."""
        data: Dict[str, Any] = {
            "class": self.cls or None,
            "confidence": round(float(self.confidence or 0.0), 3),
            "seconds": round(float(self.seconds or 0.0), 2),
        }
        if self.error:
            data["error"] = str(self.error)[:200]
        if self.skipped:
            data["skipped"] = self.skipped
        return data


def _finite(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _label_key(text: Any) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(text or ""))).lower()


def _short(text: Any, limit: int) -> str:
    s = unicodedata.normalize("NFKC", str(text or ""))
    s = re.sub(r"[\x00-\x1f\x7f]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()[:limit]


def validate_estimate(chart: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """A READ_CHART reply (``prompts.parse_read_chart`` output) checked for
    printing, or None:

    - it says it is a chart (``is_chart``) and has 1-6 series;
    - every series has the same 2-20 labels (no empty or repeated label)
      and a finite number for every label;
    - the unit, when given, is at most 10 characters.

    The largest / smallest item is kept only when it is one of the labels;
    the chart type and the trend only when they are known words."""
    if not isinstance(chart, dict) or chart.get("is_chart") is not True:
        return None
    raw_series = chart.get("series")
    if not isinstance(raw_series, list) or not 1 <= len(raw_series) <= MAX_SERIES:
        return None
    labels: Optional[List[str]] = None
    keys: Optional[List[str]] = None
    series: List[Dict[str, Any]] = []
    for i, s in enumerate(raw_series):
        if not isinstance(s, dict) or not isinstance(s.get("points"), list):
            return None
        points = []
        for p in s["points"]:
            if not isinstance(p, dict):
                return None
            label = _short(p.get("label"), MAX_LABEL_CHARS)
            value = _finite(p.get("value"))
            if not label or value is None:
                return None
            points.append({"label": label, "value": value})
        these = [_label_key(p["label"]) for p in points]
        if not MIN_LABELS <= len(points) <= MAX_LABELS or len(set(these)) != len(these):
            return None
        if keys is None:
            labels, keys = [p["label"] for p in points], these
        elif len(these) != len(keys) or set(these) != set(keys):
            # every series of one chart has the same items
            return None
        name = _short(s.get("name"), MAX_NAME_CHARS)
        series.append({"name": name, "points": points})
    unit = chart.get("unit")
    if unit is not None:
        unit = _short(unit, 100)
        if not unit:
            unit = None
        elif len(unit) > MAX_UNIT_CHARS:
            return None
    by_key = {k: lab for k, lab in zip(keys or [], labels or [])}

    def _item(value: Any) -> Optional[str]:
        return by_key.get(_label_key(value)) if value not in (None, "") else None

    ctype = chart.get("chart_type")
    trend = chart.get("trend")
    return {
        "chart_type": ctype if ctype in CHART_TYPES else "other",
        "unit": unit,
        "series": series,
        "max_label": _item(chart.get("max_label")),
        "min_label": _item(chart.get("min_label")),
        "trend": trend if trend in TRENDS else None,
        "description": _short(chart.get("description"), MAX_DESCRIPTION_CHARS),
    }


# ---------------------------------------------------------------------------
# reply cache
# ---------------------------------------------------------------------------

class _ReplyCache:
    """``<dir>/vlm_cache.json``: {"version": 1, "entries": {key: value}}.
    Loaded on first use, written after each new entry (atomic replace).
    Thread-safe. Transport errors are never cached."""

    def __init__(self, directory: Optional[Path]):
        self.directory = Path(directory) if directory else None
        self._lock = threading.Lock()
        self._entries: Optional[Dict[str, Any]] = None

    @property
    def path(self) -> Optional[Path]:
        return self.directory / CACHE_NAME if self.directory is not None else None

    def _load(self) -> Dict[str, Any]:
        if self._entries is not None:
            return self._entries
        entries: Dict[str, Any] = {}
        path = self.path
        try:
            if path is not None and path.is_file() and path.stat().st_size <= MAX_CACHE_BYTES:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("version") == CACHE_VERSION \
                        and isinstance(data.get("entries"), dict):
                    entries = {str(k): v for k, v in data["entries"].items() if isinstance(v, dict)}
        except (OSError, ValueError):
            entries = {}
        self._entries = entries
        return entries

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        if self.directory is None:
            return None
        with self._lock:
            value = self._load().get(key)
            return dict(value) if isinstance(value, dict) else None

    def put(self, key: str, value: Dict[str, Any]) -> None:
        if self.directory is None:
            return
        with self._lock:
            entries = self._load()
            entries.pop(key, None)
            entries[key] = value
            while len(entries) > MAX_CACHE_ENTRIES:
                entries.pop(next(iter(entries)))
            self._write(entries)

    def _write(self, entries: Dict[str, Any]) -> None:
        path = self.path
        tmp = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".vlm_cache_", suffix=".json")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"version": CACHE_VERSION, "entries": entries}, f, ensure_ascii=False)
            os.replace(tmp, path)
            tmp = None
        except Exception as e:                      # noqa: BLE001 - the cache is optional
            print(f"[VLM] vlm_cache.json not written: {e}")
        finally:
            if tmp is not None:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass


# ---------------------------------------------------------------------------
# the run's VLM use
# ---------------------------------------------------------------------------

def _read_bytes(image_path, image_data) -> Optional[bytes]:
    if isinstance(image_data, (bytes, bytearray)) and image_data:
        return bytes(image_data)
    if image_path:
        try:
            return Path(image_path).read_bytes()
        except OSError:
            return None
    return None


class VisionUse:
    """One run's use of the image model.

    ``client`` is a ``VisionClient`` (or a test double with ``ask``,
    ``model``, ``base_url`` and ``llm``). ``llm`` is the underlying local
    client: the pipeline attaches its concurrency limiter, cancel check
    and token statistics there. ``image_check_on`` and
    ``chart_read_mode`` ("off" | "features" | "values") are fixed when
    the use is made (``make_vision_use``)."""

    def __init__(self, client, *, model: str = "", profile: Optional[Dict[str, Any]] = None,
                 image_check_on: bool = False, chart_read_mode: str = "off",
                 veto_classes=DEFAULT_VETO_CLASSES, max_images: int = 12,
                 should_stop: Optional[Callable[[], bool]] = None,
                 cache_dir: Optional[Path] = None,
                 image_check_warning: Optional[str] = None,
                 chart_warning: Optional[str] = None):
        if chart_read_mode not in CHART_READ_MODES:
            raise ValueError(f"chart_read_mode は {', '.join(CHART_READ_MODES)} のどれかです")
        self.client = client
        self.llm = getattr(client, "llm", None)
        self.model = str(model or getattr(client, "model", "") or "")
        self.base_url = str(getattr(client, "base_url", "") or "")
        self.profile = profile if isinstance(profile, dict) else None
        grade = (self.profile or {}).get("grade") or {}
        self.image_check_grade: Optional[str] = grade.get("image_check") if self.profile else None
        # the chart-reading grade printed in 付録E (None = not measured)
        self.grade: Optional[str] = grade.get("chart_read") if self.profile else None
        self.image_check_on = bool(image_check_on)
        self.chart_read_mode = chart_read_mode
        self.veto_classes = tuple(c for c in (veto_classes or ()) if c in VETO_CLASSES)
        self.max_images = max(0, int(max_images))
        self.should_stop = should_stop
        self._cache = _ReplyCache(cache_dir)
        self._image_check_warning = image_check_warning
        self._chart_warning = chart_warning
        self._lock = threading.Lock()
        self._used = 0
        self.stats: Dict[str, int] = {"checked": 0, "vetoed": 0, "read": 0, "errors": 0,
                                      "skipped_cap": 0, "skipped_time": 0, "cached": 0}
        self.warnings: List[str] = []

    # -- wiring -------------------------------------------------------------

    @property
    def cache_dir(self) -> Optional[Path]:
        return self._cache.directory

    def use_cache_dir(self, directory) -> None:
        """Keep the reply cache in ``directory`` unless one was given."""
        if self._cache.directory is None and directory:
            self._cache = _ReplyCache(Path(directory))

    @property
    def used(self) -> int:
        with self._lock:
            return self._used

    # -- shared gates -------------------------------------------------------

    def _count(self, name: str, n: int = 1) -> None:
        with self._lock:
            self.stats[name] = self.stats.get(name, 0) + n

    def _stopped(self) -> bool:
        if self.should_stop is None:
            return False
        try:
            return bool(self.should_stop())
        except Exception as e:                       # noqa: BLE001
            if _is_cancellation(e):
                raise
            return False

    def _reserve(self) -> bool:
        """Take one request from the run's cap (thread-safe)."""
        with self._lock:
            if self._used >= self.max_images:
                self.stats["skipped_cap"] += 1
                return False
            self._used += 1
            return True

    def _note_use(self, warning: Optional[str]) -> None:
        if not warning:
            return
        with self._lock:
            if warning in self.warnings:
                return
            self.warnings.append(warning)
        _warn_once("LOW", warning)

    def _key(self, data: bytes, kind: str) -> str:
        try:
            from .profile import base_url_hash
            server = base_url_hash(self.base_url)
        except Exception:                            # pragma: no cover
            server = ""
        return "|".join((hashlib.sha1(data).hexdigest(), self.model, server,
                         str(PROMPT_VERSION), kind))

    def _ask(self, prompt: str, data: bytes, kind: str, stage: str):
        with _llm_stage(stage):
            return self.client.ask(prompt, data, max_tokens=MAX_TOKENS[kind])

    # -- use 1: web-image veto ----------------------------------------------

    def check_image(self, image_path, image_data, cand) -> ImageVerdict:
        """Ask the model what an ACCEPTED web image is. Never raises (a run
        cancel excepted); an error or a skip keeps the rule decision."""
        if not self.image_check_on:
            return ImageVerdict(False, "", 0.0, 0.0, skipped="off")
        if isinstance(cand, dict) and cand.get("reject_reason"):
            # the rules rejected it: never sent, never rescued
            return ImageVerdict(False, "", 0.0, 0.0, skipped="rejected")
        try:
            return self._check_image(image_path, image_data)
        except Exception as e:                       # noqa: BLE001
            if _is_cancellation(e):
                raise
            self._count("errors")
            return ImageVerdict(False, "", 0.0, 0.0, error=f"{type(e).__name__}: {e}"[:200])

    def _check_image(self, image_path, image_data) -> ImageVerdict:
        data = _read_bytes(image_path, image_data)
        if not data:
            return ImageVerdict(False, "", 0.0, 0.0, skipped="no_image")
        key = self._key(data, "classify")
        hit = self._cache.get(key)
        if hit is not None and isinstance(hit.get("class"), str):
            self._count("cached")
            return self._verdict(hit, float(hit.get("seconds") or 0.0))
        if self._stopped():
            self._count("skipped_time")
            return ImageVerdict(False, "", 0.0, 0.0, skipped="time")
        if not self._reserve():
            return ImageVerdict(False, "", 0.0, 0.0, skipped="cap")
        reply = self._ask(CLASSIFY, data, "classify", "vlm_image_check")
        seconds = float(getattr(reply, "seconds", 0.0) or 0.0)
        error = getattr(reply, "error", None)
        if error:
            self._count("errors")
            return ImageVerdict(False, "", 0.0, seconds, error=str(error)[:200])
        parsed = parse_classify(getattr(reply, "text", ""))
        if parsed is None:
            self._count("errors")
            return ImageVerdict(False, "", 0.0, seconds, error="応答から分類を読めません")
        self._cache.put(key, {"class": parsed["class"], "confidence": parsed["confidence"],
                              "what": parsed.get("what", ""), "seconds": round(seconds, 3)})
        return self._verdict(parsed, seconds)

    def _verdict(self, parsed: Dict[str, Any], seconds: float) -> ImageVerdict:
        cls = str(parsed.get("class") or "")
        try:
            conf = float(parsed.get("confidence") or 0.0)
        except (TypeError, ValueError):
            conf = 0.0
        veto = cls in self.veto_classes and conf >= VETO_CONFIDENCE
        self._count("checked")
        if veto:
            self._count("vetoed")
        self._note_use(self._image_check_warning)
        return ImageVerdict(veto, cls, conf, seconds)

    # -- use 2: chart reading -----------------------------------------------

    def read_chart(self, image_path, image_data) -> Optional[Dict[str, Any]]:
        """The model's reading of an accepted web image, validated, or None
        (off, not a chart, invalid, cap or time reached, error).

        ``{"model", "grade", "chart_type", "unit", "series", "max_label",
        "min_label", "trend", "description", "values_shown", "seconds"}``.
        ``values_shown`` is True only in mode "values" (a model graded A);
        otherwise the series and the description are left out, so that
        no value read from an image is kept where it is not printed."""
        if self.chart_read_mode == "off":
            return None
        try:
            return self._read_chart(image_path, image_data)
        except Exception as e:                       # noqa: BLE001
            if _is_cancellation(e):
                raise
            self._count("errors")
            return None

    def _read_chart(self, image_path, image_data) -> Optional[Dict[str, Any]]:
        data = _read_bytes(image_path, image_data)
        if not data:
            return None
        key = self._key(data, "read_chart")
        hit = self._cache.get(key)
        if hit is not None and "chart" in hit:
            self._count("cached")
            chart = validate_estimate(hit.get("chart")) if hit.get("chart") else None
            return self._estimate(chart, float(hit.get("seconds") or 0.0))
        if self._stopped():
            self._count("skipped_time")
            return None
        if not self._reserve():
            return None
        reply = self._ask(READ_CHART, data, "read_chart", "vlm_chart_read")
        seconds = float(getattr(reply, "seconds", 0.0) or 0.0)
        if getattr(reply, "error", None):
            self._count("errors")
            return None
        parsed = parse_read_chart(getattr(reply, "text", ""))
        chart = validate_estimate(parsed)
        # an unusable reading is cached too: a resumed run does not ask again
        self._cache.put(key, {"chart": {**chart, "is_chart": True} if chart else None,
                              "seconds": round(seconds, 3)})
        return self._estimate(chart, seconds)

    def _estimate(self, chart: Optional[Dict[str, Any]], seconds: float) -> Optional[Dict[str, Any]]:
        if chart is None:
            return None
        values = self.chart_read_mode == "values"
        est = {
            "model": self.model,
            "grade": self.grade,
            "chart_type": chart["chart_type"],
            "unit": chart["unit"],
            "series": chart["series"] if values else [],
            "max_label": chart["max_label"],
            "min_label": chart["min_label"],
            "trend": chart["trend"],
            "description": chart["description"] if values else "",
            "values_shown": values,
            "seconds": round(float(seconds or 0.0), 2),
        }
        self._count("read")
        if not values:
            self._note_use(self._chart_warning)
        return est

    # -- record -------------------------------------------------------------

    def summary(self) -> Dict[str, Any]:
        """``result["vlm"]`` and the top-level ``vlm`` block of
        web_images.json."""
        with self._lock:
            stats = dict(self.stats)
            used = self._used
            warnings = list(self.warnings)
        return {
            "model": self.model,
            "grade": self.grade,
            "image_check_grade": self.image_check_grade,
            "profile_created": (self.profile or {}).get("created"),
            "image_check": self.image_check_on,
            "chart_read": self.chart_read_mode,
            "veto_classes": list(self.veto_classes),
            "max_images": self.max_images,
            "used": used,
            **stats,
            "warnings": warnings,
        }


# ---------------------------------------------------------------------------
# factory
# ---------------------------------------------------------------------------

def _mode(rp, name: str) -> str:
    value = getattr(rp, name, "off") if rp is not None else "off"
    value = str(value or "off").strip().lower()
    return value if value in MODES else "off"


def _make_client(config):
    """The run's VisionClient or None (replaced in tests)."""
    from .client import make_vision_client
    return make_vision_client(getattr(config, "api", None),
                              proxy=getattr(config, "proxy", None))


_LABEL = {"image_check": "Web 画像の選別", "chart": "グラフの読み取り"}


def make_vision_use(config, *, should_stop: Optional[Callable[[], bool]] = None,
                    cache_dir: Optional[Path] = None) -> Optional[VisionUse]:
    """The run's VisionUse, or None when both uses are off, no model is set,
    the client cannot be built, or the saved profile allows neither use.

    Call it once per run and hand the same object to every
    FigureTableGenerator (the request cap and the counters are per run).
    ``should_stop`` is asked before each request (saving: the time
    budget); ``cache_dir`` holds vlm_cache.json (default: the figures
    folder of the generator that uses it first).

    | mode | image check            | chart values | chart features       |
    | auto | profile image_check ok | grade A      | grade A or B         |
    | on   | always (LOW warning)   | grade A only | always (LOW warning) |

    A requested use that cannot run gets a LOW warning with the reason."""
    api = getattr(config, "api", None)
    rp = getattr(config, "report", None)
    ic_mode = _mode(rp, "vlm_image_check")
    cr_mode = _mode(rp, "vlm_chart_read")
    if ic_mode == "off" and cr_mode == "off":
        return None
    wanted = [_LABEL["image_check"]] * (ic_mode != "off") + [_LABEL["chart"]] * (cr_mode != "off")
    model = str(getattr(api, "vlm_model", "") or "").strip() if api is not None else ""
    if not model:
        _warn_once("LOW", f"画像を読むモデル（vlm_model）が指定されていないため、"
                          f"{'・'.join(wanted)}に画像モデルを使いませんでした。")
        return None
    client = _make_client(config)
    if client is None:
        _warn_once("LOW", f"画像モデル（{model}）に接続する準備ができなかったため、"
                          f"{'・'.join(wanted)}に画像モデルを使いませんでした。")
        return None

    from .profile import WARN_CHART_FEATURES_ON, WARN_IMAGE_CHECK_ON, load_profile, profile_problem, usable
    base_url = str(getattr(client, "base_url", "") or "")
    profile = load_profile(model, base_url)
    valid = profile if profile_problem(profile, model=model, base_url=base_url) is None else None

    ic_on, ic_reason = usable(profile, "image_check", ic_mode, model=model, base_url=base_url)
    veto_classes: Tuple[str, ...] = DEFAULT_VETO_CLASSES
    if valid is not None:
        measured = tuple(c for c in ((valid.get("grade") or {}).get("veto_classes") or ())
                         if c in VETO_CLASSES)
        if measured:
            veto_classes = measured
        elif ic_on and ic_reason != WARN_IMAGE_CHECK_ON:
            ic_on, ic_reason = False, "測定でロゴ・バナーを確かめた記録がありません"
    values_ok, values_reason = usable(profile, "chart_values", cr_mode, model=model, base_url=base_url)
    feat_ok, feat_reason = usable(profile, "chart_features", cr_mode, model=model, base_url=base_url)
    chart_mode = "values" if values_ok else ("features" if feat_ok else "off")

    if ic_mode != "off" and not ic_on:
        _warn_once("LOW", f"Web 画像の選別に画像モデル（{model}）を使いませんでした: {ic_reason}。"
                          "vlm-bench で性能を測ると使えるようになります。")
    if cr_mode != "off" and chart_mode == "off":
        _warn_once("LOW", f"グラフの読み取りに画像モデル（{model}）を使いませんでした: {feat_reason}。")
    if not ic_on and chart_mode == "off":
        return None
    try:
        max_images = int(getattr(rp, "vlm_max_images", 12))
    except (TypeError, ValueError):
        max_images = 12
    use = VisionUse(
        client, model=model, profile=valid, image_check_on=ic_on, chart_read_mode=chart_mode,
        veto_classes=veto_classes, max_images=max_images, should_stop=should_stop,
        cache_dir=cache_dir,
        image_check_warning=ic_reason if ic_on and ic_reason == WARN_IMAGE_CHECK_ON else None,
        chart_warning=feat_reason if chart_mode == "features" and feat_reason == WARN_CHART_FEATURES_ON
        else None,
    )
    print(f"[VLM] {model}: Web 画像の選別 {'使う' if ic_on else '使わない'}"
          f"／グラフの読み取り {dict(off='使わない', features='特徴だけ', values='値も')[chart_mode]}"
          f"（上限 {use.max_images} 枚）")
    return use
