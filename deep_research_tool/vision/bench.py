"""
Benchmark of an image-reading model (VLM): calls, metrics, grades and the
Japanese report.

Calls per image: CANARY for the canaries; CLASSIFY for every other image;
READ_CHART for charts, tables and the blank control (and for labelled
charts / tables). Weak labels (past runs) get CLASSIFY only and are
reported apart, never graded.

The grades (``grade``) decide what a run may use the model for:
- image_check "ok": the web-image veto may run in mode "auto";
- chart_read "A": values may be printed as estimates (付録E); "B": only
  the features (largest item, trend); "C": no chart reading in "auto".
"""

from __future__ import annotations

import math
import re
import statistics
import time
import unicodedata
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from .prompts import (CANARY, CLASSIFY, PROMPT_VERSION, READ_CHART, VETO_CLASSES,
                      extract_json_object, parse_canary, parse_classify, parse_read_chart)
from .synth import SET_COUNTS, BenchItem

VERSION = 1
VETO_CONFIDENCE = 0.6
# tokens per reply (a thinking model's <think> block is removed by the client)
MAX_TOKENS = {"canary": 100, "classify": 300, "read_chart": 1500}

THRESHOLDS: Dict[str, Dict[str, float]] = {
    "image_check": {"json_valid_rate": 0.9, "veto_recall": 0.7, "false_veto_rate": 0.10,
                    "latency_median": 20.0},
    "chart_a": {"hard_label_recall": 0.9, "hard_invented_rate": 0.05, "hard_within10": 0.8,
                "hard_scale_error_rate": 0.05, "hard_max_label_ok": 0.9, "hard_trend_ok": 0.9,
                "easy_within5": 0.9, "latency_median": 60.0},
    "chart_b": {"max_label_ok": 0.8, "trend_ok": 0.8},
}

GRADED_KINDS = ("canary", "chart_easy", "chart_hard", "table", "diagram", "logo", "banner",
                "blank", "labelled")
CHART_SETS = ("chart_easy", "chart_hard", "table", "labelled")
READ_KINDS = ("chart_easy", "chart_hard", "table", "blank")
KIND_LABEL = {
    "canary": "数字の確認", "chart_easy": "易しいグラフ", "chart_hard": "難しいグラフ",
    "table": "表", "diagram": "図（箱と矢印）", "logo": "ロゴ", "banner": "バナー",
    "blank": "空白画像", "labelled": "ラベル付きフォルダ", "weak": "過去の実行（弱いラベル）",
}
KIND_WHAT = {
    "canary": "大きく書いた4桁の数字を読めるか（画像がモデルに届いているか）",
    "chart_easy": "値が書いてあるグラフ（棒・横棒・折れ線・積み上げ）を書き写せるか",
    "chart_hard": "値が書いていないグラフ（目盛りと補助線だけ、小数1桁）を読めるか",
    "table": "表を表と分類し、書き写せるか（外してはいけない画像）",
    "diagram": "箱と矢印の図を図と分類できるか（外してはいけない画像）",
    "logo": "ロゴをロゴと見分けて外せるか",
    "banner": "広告バナーをバナーと見分けて外せるか",
    "blank": "何もない画像で値を作らないか",
    "labelled": "利用者がラベルを付けた画像",
}
_UP_WORDS = ("増加", "上昇", "伸び", "拡大", "増え", "成長", "右肩上がり", "伸長", "増大", "高ま",
             "increase", "rise", "rising", "grow", "growth", "up")
_DOWN_WORDS = ("減少", "低下", "縮小", "減っ", "下落", "落ち込", "右肩下がり", "下降", "減退",
               "decrease", "decline", "fall", "drop", "down")
_FLAT_WORDS = ("横ばい", "横這い", "変わらな", "ほぼ一定", "安定", "flat", "stable", "steady")
_DIRECTION_WORDS = {"up": _UP_WORDS, "down": _DOWN_WORDS, "flat": _FLAT_WORDS}
_CHART_TYPE_OK = {"bar": ("bar",), "hbar": ("hbar",), "line": ("line",),
                  "stacked_bar": ("stacked_bar",), "table": ("table",)}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def norm_label(text: Any) -> str:
    """Label key: NFKC, no spaces, lower case; 「2019年」 / 「2019年度」 =
    「2019」."""
    if text is None:
        return ""
    s = unicodedata.normalize("NFKC", str(text)).strip().lower()
    s = re.sub(r"\s+", "", s)
    m = re.fullmatch(r"(?:fy)?((?:19|20)\d{2})(?:年度|年|fy)?", s)
    return m.group(1) if m else s


def _unit_key(unit: Any) -> Optional[Tuple[str, float]]:
    """(base, factor) of a unit with brackets removed (parse_unit), or None."""
    if unit is None:
        return None
    text = unicodedata.normalize("NFKC", str(unit)).strip()
    text = re.sub(r"^[(（\[]|[)）\]]$", "", text).strip()
    if not text:
        return None
    try:
        from ..chartkit import parse_unit
        base, factor, _prefix = parse_unit(text)
    except Exception:
        return (text, 1.0)
    return (str(base).strip(), float(factor))


def _rate(num: float, den: float) -> Optional[float]:
    return round(num / den, 4) if den else None


def _ge(value: Optional[float], limit: float) -> bool:
    return value is not None and value >= limit - 1e-12


def _le(value: Optional[float], limit: float) -> bool:
    return value is not None and value <= limit + 1e-12


def _is_timeout(error: Optional[str]) -> bool:
    return bool(error) and bool(re.search(r"timeout|timed out|inactivity|タイムアウト", error, re.I))


def is_unreachable(error: Optional[str]) -> bool:
    """A transport error that means the server was never reached."""
    return bool(error) and bool(re.search(
        r"NewConnectionError|Connection refused|Name or service not known|"
        r"nodename nor servname|Failed to resolve|getaddrinfo failed|No route to host|"
        r"ConnectTimeout|actively refused", error, re.I))


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

def _pred_label_set(pred: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    for s in pred.get("series") or []:
        for p in s.get("points") or []:
            k = norm_label(p.get("label"))
            if k and k not in out:
                out.append(k)
    return out


def _cells_single(truth: Dict[str, Any], pred: Dict[str, Any]
                  ) -> Tuple[Dict[str, float], Dict[str, Optional[float]], List[str]]:
    """Truth cells {label: value}, predicted cells from the predicted series
    with the most label overlap, and every predicted label."""
    tcells = {norm_label(p["label"]): float(p["value"]) for p in truth["series"][0]["points"]}
    best: Dict[str, Optional[float]] = {}
    best_hits = -1
    for s in pred.get("series") or []:
        cells: Dict[str, Optional[float]] = {}
        for p in s.get("points") or []:
            k = norm_label(p.get("label"))
            if k and k not in cells:
                cells[k] = p.get("value")
        hits = len(set(cells) & set(tcells))
        if hits > best_hits:
            best, best_hits = cells, hits
    return tcells, best, _pred_label_set(pred)


def _cells_multi(truth: Dict[str, Any], pred: Dict[str, Any]
                 ) -> Tuple[Dict[Tuple[str, str], float], Dict[Tuple[str, str], Optional[float]],
                            List[str]]:
    """Multi-series truth (stacked): cells keyed (series, label). The
    predicted series are matched by name, then by order; a transposed
    table (series = labels) is tried too and the better reading kept."""
    tnames = [norm_label(s.get("name")) for s in truth["series"]]
    tcells = {(norm_label(s.get("name")), norm_label(p["label"])): float(p["value"])
              for s in truth["series"] for p in s["points"]}
    tlabels = {k[1] for k in tcells}
    pseries = pred.get("series") or []

    # orientation A: predicted series = truth series
    assign: Dict[int, str] = {}
    used = set()
    for i, s in enumerate(pseries):
        k = norm_label(s.get("name"))
        if k in tnames and k not in used:
            assign[i] = k
            used.add(k)
    free = [n for n in tnames if n not in used]
    for i, _s in enumerate(pseries):
        if i not in assign and free:
            assign[i] = free.pop(0)
    cells_a: Dict[Tuple[str, str], Optional[float]] = {}
    for i, s in enumerate(pseries):
        if i not in assign:
            continue
        for p in s.get("points") or []:
            key = (assign[i], norm_label(p.get("label")))
            if key[1] and key not in cells_a:
                cells_a[key] = p.get("value")
    labels_a = _pred_label_set(pred)

    # orientation B: predicted series = labels, points = truth series
    cells_b: Dict[Tuple[str, str], Optional[float]] = {}
    for s in pseries:
        lab = norm_label(s.get("name"))
        for p in s.get("points") or []:
            key = (norm_label(p.get("label")), lab)
            if lab and key not in cells_b:
                cells_b[key] = p.get("value")
    labels_b = []
    for s in pseries:
        k = norm_label(s.get("name"))
        if k and k not in labels_b:
            labels_b.append(k)

    hits_a = len(set(cells_a) & set(tcells))
    hits_b = len(set(cells_b) & set(tcells))
    if hits_b > hits_a and set(labels_b) & tlabels:
        return tcells, cells_b, labels_b
    return tcells, cells_a, labels_a


def _description_ok(desc: str, truth: Dict[str, Any]) -> Optional[bool]:
    if not truth.get("max_label"):
        return None
    text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", desc or "")).lower()
    if not text:
        return False
    max_key = norm_label(truth["max_label"])
    names_max = bool(max_key) and max_key in text
    if not truth.get("trend"):
        return names_max
    words = _DIRECTION_WORDS.get(truth["trend"], ())
    return names_max and any(w.lower() in text for w in words)


def score_chart(truth: Dict[str, Any], pred: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Scores of one READ_CHART reply against the chart's truth (counts,
    so that a set can be aggregated over points, not images)."""
    series = truth.get("series") or []
    tlabels = list(dict.fromkeys(norm_label(l) for l in (truth.get("labels") or [])))
    has_trend = bool(truth.get("trend"))
    out: Dict[str, Any] = {
        "parsed": pred is not None, "is_chart": bool(pred and pred.get("is_chart")),
        "n_truth_labels": len(tlabels), "n_label_hits": 0, "n_pred_labels": 0, "n_invented": 0,
        "n_cells": sum(len(s.get("points") or []) for s in series), "n_matched_cells": 0,
        "n_values": 0, "n_within5": 0, "n_within10": 0, "n_scale_errors": 0, "apes": [],
        "chart_type_ok": False, "unit_ok": False,
        "max_label_ok": False if truth.get("max_label") else None,
        "trend_ok": False if has_trend else None,
        "description_consistent": False if truth.get("max_label") else None,
    }
    if pred is None or not series:
        return out
    if len(series) > 1:
        tcells, pcells, plabels = _cells_multi(truth, pred)
    else:
        tcells, pcells, plabels = _cells_single(truth, pred)
    tset = set(tlabels)
    out["n_pred_labels"] = len(plabels)
    out["n_label_hits"] = len(tset & set(plabels))
    out["n_invented"] = len([l for l in plabels if l not in tset])

    tunit, punit = _unit_key(truth.get("unit")), _unit_key(pred.get("unit"))
    out["unit_ok"] = (tunit == punit) if tunit is not None else punit is None
    rescale = 1.0
    if tunit and punit and tunit[0] == punit[0] and tunit[1] and punit[1]:
        rescale = punit[1] / tunit[1]               # predicted value -> truth scale

    for key, tv in tcells.items():
        if key not in pcells:
            continue
        out["n_matched_cells"] += 1
        pv = pcells[key]
        if pv is None or not math.isfinite(float(pv)):
            continue
        out["n_values"] += 1
        pv = float(pv) * rescale
        if tv == 0:
            ape = 0.0 if pv == 0 else math.inf
        else:
            ape = abs(pv - tv) / abs(tv)
        if math.isfinite(ape):
            out["apes"].append(round(ape, 6))
        if ape <= 0.05 + 1e-9:
            out["n_within5"] += 1
        if ape <= 0.10 + 1e-9:
            out["n_within10"] += 1
        if tv != 0 and pv != 0 and (pv > 0) == (tv > 0):
            ratio = pv / tv
            k = round(math.log10(ratio))
            if k != 0 and abs(ratio / (10 ** k) - 1.0) <= 0.02:
                out["n_scale_errors"] += 1

    ctype = pred.get("chart_type")
    out["chart_type_ok"] = ctype in _CHART_TYPE_OK.get(truth.get("chart_type") or "", ()) \
        if truth.get("chart_type") else None
    if truth.get("max_label"):
        out["max_label_ok"] = norm_label(pred.get("max_label")) == norm_label(truth["max_label"])
        out["description_consistent"] = _description_ok(pred.get("description") or "", truth)
    if has_trend:
        out["trend_ok"] = pred.get("trend") in (truth.get("trend_ok") or [truth["trend"]])
    return out


def _hallucinated(pred: Optional[Dict[str, Any]]) -> bool:
    """Labels returned for the blank control."""
    if pred is None:
        return False
    return any(p.get("label") for s in pred.get("series") or [] for p in s.get("points") or [])


# ---------------------------------------------------------------------------
# running
# ---------------------------------------------------------------------------

def _public_truth(truth: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in truth.items() if k not in ("file",)}


def _call(client, prompt: str, data: bytes, kind: str, calls: List[Dict[str, Any]],
          item_id: str, graded: bool) -> Tuple[str, Optional[str], float]:
    reply = client.ask(prompt, data, max_tokens=MAX_TOKENS[kind])
    text = reply.text if isinstance(getattr(reply, "text", None), str) else ""
    error = getattr(reply, "error", None)
    seconds = float(getattr(reply, "seconds", 0.0) or 0.0)
    calls.append({"id": item_id, "prompt": kind, "seconds": round(seconds, 3), "error": error,
                  "json_ok": (not error) and extract_json_object(text) is not None,
                  "timeout": _is_timeout(error), "graded": graded})
    return text, error, seconds


def _run_item(client, item: BenchItem, calls: List[Dict[str, Any]]) -> Dict[str, Any]:
    truth = item.truth or {}
    graded = item.kind != "weak"
    rec: Dict[str, Any] = {"id": item.id, "kind": item.kind, "seconds": 0.0, "json_ok": True,
                           "truth": _public_truth(truth), "pred": {}, "scores": {}, "errors": [],
                           "raw": {}}
    try:
        data = item.path.read_bytes()
    except OSError as e:
        rec["errors"].append(f"画像を読めません: {e}")
        rec["json_ok"] = False
        return rec

    def ask(prompt: str, kind: str) -> Tuple[str, Optional[str]]:
        text, error, seconds = _call(client, prompt, data, kind, calls, item.id, graded)
        rec["seconds"] = round(rec["seconds"] + seconds, 3)
        rec["raw"][kind] = (text or "")[:600]
        if error:
            rec["errors"].append(error[:300])
        if error or extract_json_object(text) is None:
            rec["json_ok"] = False
        return text, error

    if item.kind == "canary":
        text, error = ask(CANARY, "canary")
        number = None if error else parse_canary(text)
        rec["pred"]["number"] = number
        rec["scores"]["canary_ok"] = number is not None and number == str(truth.get("number"))
        return rec

    text, error = ask(CLASSIFY, "classify")
    cls = None if error else parse_classify(text)
    rec["pred"]["class"] = cls
    tclass = truth.get("class")
    rec["scores"]["class_ok"] = bool(cls) and cls["class"] == tclass
    rec["scores"]["veto"] = bool(cls) and cls["class"] in VETO_CLASSES \
        and cls["confidence"] >= VETO_CONFIDENCE

    read = item.kind in READ_KINDS or (item.kind == "labelled" and tclass in ("chart", "table", "blank"))
    if read:
        text, error = ask(READ_CHART, "read_chart")
        chart = None if error else parse_read_chart(text)
        rec["pred"]["chart"] = chart
        if tclass == "blank":
            # a failed request measured nothing (None), never "no values"
            rec["scores"]["hallucination"] = None if error else _hallucinated(chart)
        elif truth.get("series"):
            rec["scores"]["chart"] = score_chart(truth, chart)
    return rec


def run_bench(client, items: List[BenchItem], progress: Optional[Callable[[int, int, str], None]] = None,
              deadline: Optional[float] = None) -> Dict[str, Any]:
    """Ask ``client`` (a VisionClient or a fake with ``ask``) about every
    item and compute the metrics.

    ``progress(done, total, item_id)`` is called after each image.
    ``deadline`` is a ``time.monotonic()`` value: images not started by
    then are skipped (the run is then incomplete and cannot reach A).
    When every request of the first image fails because the server cannot
    be reached, the run stops at once (``unreachable``)."""
    try:
        from ..utils.timing import llm_stage
    except Exception:                                # pragma: no cover
        from contextlib import nullcontext as llm_stage  # type: ignore
    per_image: List[Dict[str, Any]] = []
    calls: List[Dict[str, Any]] = []
    stopped: Optional[str] = None
    total = len(items)
    with llm_stage("vlm_bench"):
        for n, item in enumerate(items):
            if deadline is not None and time.monotonic() > deadline:
                stopped = "deadline"
                break
            rec = _run_item(client, item, calls)
            per_image.append(rec)
            if progress is not None:
                try:
                    progress(n + 1, total, item.id)
                except Exception:
                    pass
            if n == 0 and rec["errors"] and all(is_unreachable(c["error"]) for c in calls):
                stopped = "unreachable"
                break
    done = {r["id"] for r in per_image}
    skipped = [it.id for it in items if it.id not in done]
    metrics = compute_metrics(per_image, calls, complete=not skipped)
    return {"metrics": metrics, "per_image": per_image, "n_images": len(per_image),
            "planned": total, "skipped": skipped, "stopped": stopped,
            "unreachable": stopped == "unreachable"}


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def _aggregate_charts(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    scores = [r["scores"]["chart"] for r in recs if "chart" in r["scores"]]
    if not scores:
        return {"n_images": 0}

    def tot(k: str) -> int:
        return sum(int(s.get(k) or 0) for s in scores)

    def share(k: str) -> Optional[float]:
        vals = [s[k] for s in scores if s.get(k) is not None]
        return _rate(sum(1 for v in vals if v), len(vals))

    apes = sorted(a for s in scores for a in s.get("apes") or [])
    return {
        "n_images": len(scores),
        "json_ok": _rate(sum(1 for s in scores if s["parsed"]), len(scores)),
        "label_recall": _rate(tot("n_label_hits"), tot("n_truth_labels")),
        "invented_rate": _rate(tot("n_invented"), tot("n_pred_labels")) if tot("n_pred_labels") else
        (0.0 if any(s["parsed"] for s in scores) else None),
        "n_matched_cells": tot("n_matched_cells"),
        "n_cells": tot("n_cells"),
        "within5": _rate(tot("n_within5"), tot("n_matched_cells")),
        "within10": _rate(tot("n_within10"), tot("n_matched_cells")),
        "median_ape": round(statistics.median(apes), 4) if apes else None,
        "scale_error_rate": _rate(tot("n_scale_errors"), tot("n_values")),
        "unit_ok": share("unit_ok"),
        "max_label_ok": share("max_label_ok"),
        "trend_ok": share("trend_ok"),
        "description_consistent": share("description_consistent"),
        "chart_type_ok": share("chart_type_ok"),
        "counts": {k: tot(k) for k in ("n_truth_labels", "n_label_hits", "n_pred_labels", "n_invented",
                                       "n_values", "n_within5", "n_within10", "n_scale_errors")},
    }


def _percentile(values: List[float], q: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return round(s[lo] + (s[hi] - s[lo]) * (pos - lo), 3)


def compute_metrics(per_image: List[Dict[str, Any]], calls: List[Dict[str, Any]],
                    complete: bool = True) -> Dict[str, Any]:
    graded = [r for r in per_image if r["kind"] in GRADED_KINDS]
    gcalls = [c for c in calls if c.get("graded", True)]
    by_kind: Dict[str, List[Dict[str, Any]]] = {}
    for r in graded:
        by_kind.setdefault(r["kind"], []).append(r)

    seconds = [c["seconds"] for c in gcalls]
    canaries = by_kind.get("canary", [])
    classified = [r for r in graded if r["kind"] != "canary"]
    confusion: Dict[str, Dict[str, int]] = {}
    for r in classified:
        t = str(r["truth"].get("class"))
        p = (r["pred"].get("class") or {}).get("class") or "invalid"
        confusion.setdefault(t, {})
        confusion[t][p] = confusion[t].get(p, 0) + 1

    veto_items = [r for r in classified if r["truth"].get("class") in VETO_CLASSES]
    keep_items = [r for r in classified if r["truth"].get("class") in ("chart", "table", "diagram")]
    # a run vetoes only the measured classes (grade()["veto_classes"]): a
    # logo called photo_person is not removed unless photo_person was measured
    measured_veto = {r["truth"]["class"] for r in veto_items}

    def removed(r: Dict[str, Any]) -> bool:
        return bool(r["scores"].get("veto")) and ((r["pred"].get("class") or {}).get("class") in measured_veto)
    veto_by_class: Dict[str, Dict[str, int]] = {}
    for r in veto_items:
        c = r["truth"]["class"]
        v = veto_by_class.setdefault(c, {"n": 0, "vetoed": 0})
        v["n"] += 1
        v["vetoed"] += int(removed(r))

    charts: Dict[str, Any] = {}
    for kind in CHART_SETS:
        agg = _aggregate_charts(by_kind.get(kind, []))
        if agg.get("n_images"):
            charts[kind] = agg
    eh_flags: Dict[str, List[bool]] = {k: [] for k in ("max_label_ok", "trend_ok")}
    for kind in ("chart_easy", "chart_hard"):
        for r in by_kind.get(kind, []):
            sc = r["scores"].get("chart") or {}
            for k in eh_flags:
                if sc.get(k) is not None:
                    eh_flags[k].append(bool(sc[k]))
    blanks = by_kind.get("blank", [])

    n_vetoed = sum(1 for r in veto_items if removed(r))
    # conservative: any veto class counts as a false removal
    n_false = sum(1 for r in keep_items if r["scores"].get("veto"))
    blank_flags = [r["scores"].get("hallucination") for r in blanks]
    measured = {k: len(v) for k, v in by_kind.items()}
    full = SET_COUNTS["full"]
    full_set = all(measured.get(k, 0) >= n for k, n in full.items()) and complete
    return {
        "n_images": len(graded),
        "n_calls": len(gcalls),
        "json_valid_rate": _rate(sum(1 for c in gcalls if c["json_ok"]), len(gcalls)),
        "errors": sum(1 for c in gcalls if c["error"]),
        "timeouts": sum(1 for c in gcalls if c["timeout"]),
        "latency_median": round(statistics.median(seconds), 3) if seconds else None,
        "latency_p90": _percentile(seconds, 0.9),
        "canary_ok": (all(r["scores"].get("canary_ok") for r in canaries) if canaries else None),
        "canary": {"n": len(canaries), "ok": sum(1 for r in canaries if r["scores"].get("canary_ok"))},
        "class_accuracy": _rate(sum(1 for r in classified if r["scores"].get("class_ok")), len(classified)),
        "confusion": confusion,
        "veto_recall": _rate(n_vetoed, len(veto_items)),
        "veto_n": len(veto_items),
        "veto_count": n_vetoed,
        "false_veto_rate": _rate(n_false, len(keep_items)),
        "false_veto_n": len(keep_items),
        "false_veto_count": n_false,
        "veto_by_class": veto_by_class,
        "charts": charts,
        "chart_easy_hard": {k: _rate(sum(1 for v in vals if v), len(vals)) for k, vals in eh_flags.items()},
        "chart_easy_hard_n": {k: len(v) for k, v in eh_flags.items()},
        # True when any blank got values; None when a blank was not measured
        "blank_hallucination": (True if any(f is True for f in blank_flags) else
                                None if not blanks or any(f is None for f in blank_flags) else False),
        "measured": measured,
        "full_set": full_set,
        "complete": bool(complete),
        "measured_veto_classes": [c for c in VETO_CLASSES if veto_by_class.get(c, {}).get("n")],
    }


def _weak_summary(per_image: List[Dict[str, Any]], skipped: Optional[List[Dict[str, str]]] = None
                  ) -> Optional[Dict[str, Any]]:
    weak = [r for r in per_image if r["kind"] == "weak"]
    if not weak and not skipped:
        return None
    out: Dict[str, Any] = {"n": len(weak), "skipped": list(skipped or [])[:50]}
    for cls in ("chart", "logo"):
        rs = [r for r in weak if r["truth"].get("class") == cls]
        out[cls] = {"n": len(rs),
                    "same_class": sum(1 for r in rs if r["scores"].get("class_ok")),
                    "vetoed": sum(1 for r in rs if r["scores"].get("veto"))}
    return out


def _labelled_summary(per_image: List[Dict[str, Any]], skipped: Optional[List[Dict[str, str]]] = None
                      ) -> Optional[Dict[str, Any]]:
    lab = [r for r in per_image if r["kind"] == "labelled"]
    if not lab and not skipped:
        return None
    classes: Dict[str, Dict[str, int]] = {}
    for r in lab:
        c = classes.setdefault(str(r["truth"].get("class")), {"n": 0, "same_class": 0, "vetoed": 0})
        c["n"] += 1
        c["same_class"] += int(bool(r["scores"].get("class_ok")))
        c["vetoed"] += int(bool(r["scores"].get("veto")))
    return {"n": len(lab), "classes": classes, "skipped": list(skipped or [])[:50]}


# ---------------------------------------------------------------------------
# grades
# ---------------------------------------------------------------------------

def _chart_get(metrics: Dict[str, Any], kind: str, key: str) -> Optional[float]:
    return ((metrics.get("charts") or {}).get(kind) or {}).get(key)


def _conditions(metrics: Dict[str, Any]) -> Dict[str, List[Tuple[bool, str]]]:
    """(holds, Japanese description with the measured value) per grade."""
    def pct(v: Optional[float]) -> str:
        return "未測定" if v is None else f"{v * 100:.0f}%"

    def sec(v: Optional[float]) -> str:
        return "未測定" if v is None else f"{v:.1f}秒"

    m, ic, a, b = metrics, THRESHOLDS["image_check"], THRESHOLDS["chart_a"], THRESHOLDS["chart_b"]
    canary = m.get("canary") or {}
    canary_txt = f"{canary.get('ok', 0)}/{canary.get('n', 0)}"
    eh = m.get("chart_easy_hard") or {}
    lat = m.get("latency_median")
    hard = {k: _chart_get(m, "chart_hard", k) for k in
            ("label_recall", "invented_rate", "within10", "scale_error_rate", "max_label_ok", "trend_ok")}
    easy5 = _chart_get(m, "chart_easy", "within5")
    cond_b = [
        (m.get("canary_ok") is True, f"数字の確認が全問正解（{canary_txt}）"),
        (_ge(eh.get("max_label_ok"), b["max_label_ok"]),
         f"グラフ全体で最大の項目が合う割合 {pct(eh.get('max_label_ok'))}（基準 {b['max_label_ok']:.0%} 以上）"),
        (_ge(eh.get("trend_ok"), b["trend_ok"]),
         f"グラフ全体で増減の傾向が合う割合 {pct(eh.get('trend_ok'))}（基準 {b['trend_ok']:.0%} 以上）"),
    ]
    cond_a = [
        (_ge(hard["label_recall"], a["hard_label_recall"]),
         f"難しいグラフ: 項目名の再現 {pct(hard['label_recall'])}（基準 {a['hard_label_recall']:.0%} 以上）"),
        (_le(hard["invented_rate"], a["hard_invented_rate"]),
         f"難しいグラフ: 存在しない項目を作った割合 {pct(hard['invented_rate'])}（基準 {a['hard_invented_rate']:.0%} 以下）"),
        (_ge(hard["within10"], a["hard_within10"]),
         f"難しいグラフ: 値が ±10% 以内 {pct(hard['within10'])}（基準 {a['hard_within10']:.0%} 以上）"),
        (_le(hard["scale_error_rate"], a["hard_scale_error_rate"]),
         f"難しいグラフ: 桁の読み違い {pct(hard['scale_error_rate'])}（基準 {a['hard_scale_error_rate']:.0%} 以下）"),
        (_ge(hard["max_label_ok"], a["hard_max_label_ok"]),
         f"難しいグラフ: 最大の項目 {pct(hard['max_label_ok'])}（基準 {a['hard_max_label_ok']:.0%} 以上）"),
        (_ge(hard["trend_ok"], a["hard_trend_ok"]),
         f"難しいグラフ: 増減の傾向 {pct(hard['trend_ok'])}（基準 {a['hard_trend_ok']:.0%} 以上）"),
        (_ge(easy5, a["easy_within5"]),
         f"易しいグラフ: 値が ±5% 以内 {pct(easy5)}（基準 {a['easy_within5']:.0%} 以上）"),
        (m.get("blank_hallucination") is False,
         "空白画像で値を作らない（" + {True: "作った", False: "作らなかった", None: "未測定"}[
             m.get("blank_hallucination")] + "）"),
        (_le(lat, a["latency_median"]),
         f"応答時間の中央値 {sec(lat)}（基準 {a['latency_median']:.0f}秒 以下）"),
        (bool(m.get("full_set")), "full セットをすべて測った" + ("" if m.get("full_set") else "（未達）")),
    ]
    cond_ic = [
        (m.get("canary_ok") is True, f"数字の確認が全問正解（{canary_txt}）"),
        (_ge(m.get("json_valid_rate"), ic["json_valid_rate"]),
         f"JSON の形式で答えた割合 {pct(m.get('json_valid_rate'))}（基準 {ic['json_valid_rate']:.0%} 以上）"),
        (_ge(m.get("veto_recall"), ic["veto_recall"]),
         f"ロゴ・バナーを外せた割合 {pct(m.get('veto_recall'))}（基準 {ic['veto_recall']:.0%} 以上）"),
        (_le(m.get("false_veto_rate"), ic["false_veto_rate"]),
         f"グラフ・表・図を誤って外した割合 {pct(m.get('false_veto_rate'))}（基準 {ic['false_veto_rate']:.0%} 以下）"),
        (_le(lat, ic["latency_median"]),
         f"応答時間の中央値 {sec(lat)}（基準 {ic['latency_median']:.0f}秒 以下）"),
    ]
    return {"image_check": cond_ic, "chart_a": cond_a, "chart_b": cond_b}


def grade(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """{"image_check": "ok"|"ng", "chart_read": "A"|"B"|"C", "veto_classes": [...]}.

    - image_check ok: canary_ok, json_valid ≥ 0.9, veto_recall ≥ 0.7,
      false_veto ≤ 0.10, median latency ≤ 20 s;
    - chart B: canary_ok and, over easy ∪ hard charts, max_label ≥ 0.8 and
      trend ≥ 0.8;
    - chart A: the B conditions plus, on chart_hard, label_recall ≥ 0.9,
      invented ≤ 0.05, within10 ≥ 0.8, scale_error ≤ 0.05, max_label ≥ 0.9,
      trend ≥ 0.9; on chart_easy within5 ≥ 0.9; no blank hallucination;
      median latency ≤ 60 s; a complete full set;
    - veto_classes: the veto classes measured (logo, banner; photo_person
      only from a labelled folder).
    A missing measurement never passes a condition."""
    cond = _conditions(metrics)
    b_ok = all(ok for ok, _ in cond["chart_b"])
    a_ok = b_ok and all(ok for ok, _ in cond["chart_a"])
    return {
        "image_check": "ok" if all(ok for ok, _ in cond["image_check"]) else "ng",
        "chart_read": "A" if a_ok else ("B" if b_ok else "C"),
        "veto_classes": [c for c in VETO_CLASSES if c in (metrics.get("measured_veto_classes") or [])],
    }


def grade_reasons(metrics: Dict[str, Any]) -> Dict[str, List[str]]:
    """The conditions that did not hold, per grade (Japanese)."""
    return {k: [text for ok, text in v if not ok] for k, v in _conditions(metrics).items()}


# ---------------------------------------------------------------------------
# result (the profile document)
# ---------------------------------------------------------------------------

def make_result(run: Dict[str, Any], *, model: str, base_url: str, backend: Optional[str],
                set_name: Optional[str], seed: Optional[int], client_model: Optional[str] = None,
                notes: Optional[List[str]] = None, warnings: Optional[List[str]] = None,
                labelled_skipped: Optional[List[Dict[str, str]]] = None,
                weak_skipped: Optional[List[Dict[str, str]]] = None,
                created: Optional[datetime] = None) -> Dict[str, Any]:
    """The profile document of §11.4 (version 1) from a ``run_bench`` result."""
    from .profile import base_url_hash
    metrics = run["metrics"]
    when = (created or datetime.now()).replace(microsecond=0)
    result: Dict[str, Any] = {
        "version": VERSION,
        "prompt_version": PROMPT_VERSION,
        "model": model,
        "base_url_hash": base_url_hash(base_url),
        "backend": backend or "",
        "created": when.isoformat(),
        "set": set_name or "",
        "seed": seed,
        "n_images": run.get("n_images", 0),
        "metrics": metrics,
        "grade": grade(metrics),
        "per_image": run.get("per_image") or [],
        "labelled": _labelled_summary(run.get("per_image") or [], labelled_skipped),
        "weak_labels": _weak_summary(run.get("per_image") or [], weak_skipped),
    }
    result["grade_reasons"] = grade_reasons(metrics)
    if client_model and client_model != model:
        result["client_model"] = client_model
    if notes:
        result["notes"] = list(notes)           # what was not measured (e.g. no matplotlib)
    if warnings:
        result["warnings"] = list(warnings)     # setup notes (e.g. model-name aliasing)
    if run.get("stopped"):
        result["stopped"] = run["stopped"]
        result["skipped_images"] = list(run.get("skipped") or [])
    return result


# ---------------------------------------------------------------------------
# Japanese report
# ---------------------------------------------------------------------------

_GRADE_MEANING = {
    "A": "値まで読めます。付録E に「画像からの推定」として値を載せます（事実としては扱いません）。",
    "B": "特徴だけ読めます。最大の項目と増減の傾向だけを載せ、値は載せません。",
    "C": "グラフの読み取りには使いません（「自動」では使いません）。",
}


def _pct(v: Optional[float]) -> str:
    return "–" if v is None else f"{v * 100:.0f}%"


def _frac(num: int, den: int) -> str:
    return f"{num}/{den}" if den else "–"


def _answers(result: Dict[str, Any]) -> List[Tuple[str, str, str]]:
    """The owner's questions, answered in plain words."""
    m, g = result["metrics"], result["grade"]
    canary = m.get("canary") or {}
    hard = (m.get("charts") or {}).get("chart_hard") or {}
    easy = (m.get("charts") or {}).get("chart_easy") or {}
    eh, ehn = m.get("chart_easy_hard") or {}, m.get("chart_easy_hard_n") or {}
    rows = []
    reached = m.get("canary_ok")
    rows.append(("画像がモデルに届いているか",
                 "届いている" if reached else ("未測定" if reached is None else "届いていない可能性"),
                 f"4桁の数字 {_frac(canary.get('ok', 0), canary.get('n', 0))} 正解"
                 + ("" if reached in (True, None) else
                    "。文字だけのモデル、または画像を捨てるサーバーでも、もっともらしい数字を答えます")))
    if hard or easy:
        basis = (f"値の表示がないグラフで ±10% 以内 {_pct(hard.get('within10'))}"
                 f"（項目名の再現 {_pct(hard.get('label_recall'))}・桁の読み違い "
                 f"{_pct(hard.get('scale_error_rate'))}）、"
                 f"値の表示があるグラフで ±5% 以内 {_pct(easy.get('within5'))}")
        if g["chart_read"] == "A":
            answer = "できる（評価 A）"
        elif _ge(easy.get("within5"), THRESHOLDS["chart_a"]["easy_within5"]):
            answer = "書いてある値の書き写しはできるが、目盛りからの読み取りは基準に届かない（値は載せません）"
        else:
            answer = "できない（値は載せません）"
        rows.append(("グラフの値を読み取って表を再現できるか", answer, basis))
        feat_ok = g["chart_read"] in ("A", "B")
        ml, tr = eh.get("max_label_ok"), eh.get("trend_ok")
        b = THRESHOLDS["chart_b"]
        if feat_ok:
            feat = "できる"
        elif _ge(ml, b["max_label_ok"]) and _ge(tr, b["trend_ok"]):
            # the only other B condition is the canary
            feat = "できるが、数字の確認が全問正解でないため使いません"
        else:
            feat = "できない"
        rows.append(("グラフの特徴（最大の項目・増減の傾向）を説明できるか", feat,
                     f"最大の項目 {_pct(ml)}（{ehn.get('max_label_ok', 0)}枚）、"
                     f"増減の傾向 {_pct(tr)}（{ehn.get('trend_ok', 0)}枚）"))
    else:
        rows.append(("グラフの値を読み取って表を再現できるか", "未測定", "グラフの試験を省きました"))
    vr, fv = m.get("veto_recall"), m.get("false_veto_rate")
    vetoed, falsely = m.get("veto_count", 0), m.get("false_veto_count", 0)
    ic = THRESHOLDS["image_check"]
    # answered from the two separation rates; another failed condition of
    # image_check (latency, canary, JSON) is named in the same cell
    if vr is None or fv is None:
        tell = "未測定"
    elif _ge(vr, ic["veto_recall"]) and _le(fv, ic["false_veto_rate"]):
        others = [text for ok, text in _conditions(m)["image_check"] if not ok]
        tell = "見分けられる" + (f"（ただし次の条件を満たさないため選別には使いません: {'／'.join(others)}）"
                                 if others else "")
    else:
        tell = "十分には見分けられない"
    rows.append(("ロゴ・バナーと本物の図を見分けられるか", tell,
                 f"ロゴ・バナー {m.get('veto_n', 0)}枚中 {vetoed}枚を外す（{_pct(vr)}）／"
                 f"グラフ・表・図 {m.get('false_veto_n', 0)}枚中 {falsely}枚を誤って外す（{_pct(fv)}）"))
    return rows


def _item_summary(r: Dict[str, Any]) -> str:
    s = r.get("scores") or {}
    if r["kind"] == "canary":
        got = r["pred"].get("number")
        return f"答え {got or '（読めず）'}／正解 {r['truth'].get('number')}" + (" ○" if s.get("canary_ok") else " ×")
    parts = []
    cls = r["pred"].get("class")
    parts.append("分類 " + (f"{cls['class']}（{cls['confidence']:.2f}）" if cls else "（JSONなし）")
                 + (" ○" if s.get("class_ok") else " ×"))
    if s.get("veto"):
        parts.append("外す判定")
    c = s.get("chart")
    if c:
        parts.append(f"項目 {c['n_label_hits']}/{c['n_truth_labels']}")
        if c["n_matched_cells"]:
            parts.append(f"±10%以内 {c['n_within10']}/{c['n_matched_cells']}")
        if c["n_scale_errors"]:
            parts.append(f"桁違い {c['n_scale_errors']}")
        if c.get("max_label_ok") is not None:
            parts.append("最大 " + ("○" if c["max_label_ok"] else "×"))
        if c.get("trend_ok") is not None:
            parts.append("傾向 " + ("○" if c["trend_ok"] else "×"))
        if not c["parsed"]:
            parts.append("読み取りの JSON なし")
    if "hallucination" in s:
        parts.append("値を作った ×" if s["hallucination"] else "値を作らない ○")
    if r.get("errors"):
        parts.append("エラー: " + r["errors"][0][:60].replace("|", "/"))
    return "、".join(parts)


def render_report(result: Dict[str, Any]) -> str:
    """The Japanese report (.md) of one benchmark result."""
    m, g = result["metrics"], result["grade"]
    reasons = result.get("grade_reasons") or grade_reasons(m)
    created = str(result.get("created") or "").replace("T", " ")[:16]
    lines: List[str] = ["# 画像認識モデル（VLM）の測定結果", ""]
    model_txt = f"**{result.get('model')}**"
    if result.get("client_model"):
        model_txt += f"（クライアントでは「{result['client_model']}」として送信）"
    lines.append(
        f"モデル {model_txt}（接続方式 {result.get('backend') or '自動判定'}・サーバー URL の識別番号 "
        f"{result.get('base_url_hash')}）を、このツールがその場で作った試験用の画像 "
        f"{result.get('n_images')} 枚（セット {result.get('set') or '-'}、乱数の種 {result.get('seed')}）で"
        f"測りました。測定日時: {created}。外部の画像は使っていません。")
    for w in result.get("warnings") or []:
        lines += ["", f"**注意**: {w}"]
    lines += ["", "## 結論（知りたいことへの答え）", "", "| 知りたいこと | 答え | 根拠 |", "|---|---|---|"]
    for q, a, why in _answers(result):
        lines.append(f"| {q} | **{a}** | {why} |")

    lines += ["", "## 判定", "", "| 使い道 | 判定 | 意味 |", "|---|---|---|"]
    ic = g["image_check"] == "ok"
    veto = "・".join(g.get("veto_classes") or []) or "なし"
    lines.append("| Web 画像の選別（ロゴ・バナー等を外す） | **" + ("使える" if ic else "使えない") + "** | "
                 + (f"「自動」で使います。外す分類: {veto}。規則で外した画像を戻すことはありません。" if ic else
                    "「自動」では使いません（「使う」にすると警告付きで使います）。") + " |")
    lines.append(f"| グラフの読み取り | **{g['chart_read']}** | {_GRADE_MEANING[g['chart_read']]} |")
    lines += ["", "評価の意味（グラフの読み取り）:", ""]
    for k in ("A", "B", "C"):
        lines.append(f"- {k}: {_GRADE_MEANING[k]}")
    lines += ["", "画像から読み取った値は、どの評価でも事実として扱いません（本文・計算・考察には使いません）。"]

    unmet = []
    if not ic:
        unmet += [f"Web 画像の選別「使える」: {t}" for t in reasons.get("image_check", [])]
    if g["chart_read"] != "A":
        unmet += [f"グラフの読み取り A: {t}" for t in reasons.get("chart_a", [])]
        if g["chart_read"] == "C":
            unmet += [f"グラフの読み取り B: {t}" for t in reasons.get("chart_b", [])]
    if unmet:
        lines += ["", "### 届かなかった基準", ""] + [f"- {t}" for t in unmet]

    # breakdown -------------------------------------------------------------
    lines += ["", "## 内訳", "", "### セット別", "",
              "| セット | 枚数 | 何を見るか | 正しく分類 | 外す判定 |", "|---|---|---|---|---|"]
    by_kind: Dict[str, List[Dict[str, Any]]] = {}
    for r in result.get("per_image") or []:
        by_kind.setdefault(r["kind"], []).append(r)
    for kind in ("canary", "chart_easy", "chart_hard", "table", "diagram", "logo", "banner", "blank",
                 "labelled"):
        rs = by_kind.get(kind) or []
        if not rs:
            continue
        if kind == "canary":
            ok = sum(1 for r in rs if r["scores"].get("canary_ok"))
            lines.append(f"| {KIND_LABEL[kind]} | {len(rs)} | {KIND_WHAT[kind]} | 正解 {ok}/{len(rs)} | – |")
            continue
        ok = sum(1 for r in rs if r["scores"].get("class_ok"))
        vetoed = sum(1 for r in rs if r["scores"].get("veto"))
        if kind in ("logo", "banner"):
            veto_txt = f"{vetoed}/{len(rs)}（外すべき）"
        elif kind in ("chart_easy", "chart_hard", "table", "diagram"):
            veto_txt = f"{vetoed}/{len(rs)}（外してはいけない）"
        else:
            veto_txt = f"{vetoed}/{len(rs)}"
        lines.append(f"| {KIND_LABEL[kind]} | {len(rs)} | {KIND_WHAT.get(kind, '')} | {ok}/{len(rs)} | "
                     f"{veto_txt} |")

    charts = m.get("charts") or {}
    cols = [k for k in CHART_SETS if k in charts]
    if cols:
        lines += ["", "### グラフ・表の読み取り", "",
                  "| 指標 | " + " | ".join(KIND_LABEL[k] for k in cols) + " |",
                  "|---|" + "---|" * len(cols)]
        rows = [
            ("項目名の再現（正しい項目のうち答えた割合）", "label_recall", _pct),
            ("存在しない項目を作った割合", "invented_rate", _pct),
            ("値が ±5% 以内", "within5", _pct),
            ("値が ±10% 以内", "within10", _pct),
            ("値の誤差（中央値）", "median_ape", _pct),
            ("桁の読み違い（10倍・100倍など）", "scale_error_rate", _pct),
            ("単位が合っている", "unit_ok", _pct),
            ("最大の項目が合っている", "max_label_ok", _pct),
            ("増減の傾向が合っている（年の軸のみ）", "trend_ok", _pct),
            ("説明文が最大の項目と傾向に合う", "description_consistent", _pct),
            ("グラフの種類が合っている", "chart_type_ok", _pct),
            ("読み取りを JSON で答えた割合", "json_ok", _pct),
        ]
        for label, key, fmt in rows:
            lines.append(f"| {label} | " + " | ".join(fmt(charts[k].get(key)) for k in cols) + " |")
        lines.append("| 読み取った値の数／正解の値の数 | " + " | ".join(
            f"{charts[k].get('n_matched_cells', 0)}/{charts[k].get('n_cells', 0)}" for k in cols) + " |")
        lines += ["", "値の比較は、項目名が一致したものだけで行います（単位の表記が違えば換算します）。"
                      "読めない値（null）は外れとして数えます。"]

    bh = m.get("blank_hallucination")
    lines += ["", "### 空白画像", "",
              {True: "何もない画像に対して項目や値を答えました（値を作る傾向があります）。",
               False: "何もない画像に対して項目や値を作りませんでした。",
               None: "測っていません。"}[bh]]

    lines += ["", "### 応答", "",
              f"- JSON の形式で答えた割合: {_pct(m.get('json_valid_rate'))}（{m.get('n_calls', 0)} 回）",
              "- 1回あたりの時間: 中央値 " + (f"{m['latency_median']:.1f}秒" if m.get("latency_median") is not None
                                         else "–") + "、90% 点 " +
              (f"{m['latency_p90']:.1f}秒" if m.get("latency_p90") is not None else "–"),
              f"- エラー: {m.get('errors', 0)} 回（うちタイムアウト {m.get('timeouts', 0)} 回）"]

    conf = m.get("confusion") or {}
    if conf:
        preds = sorted({p for row in conf.values() for p in row})
        lines += ["", "### 分類の取り違え（行 = 正解、列 = モデルの答え）", "",
                  "| 正解 \\ 答え | " + " | ".join(preds) + " |", "|---|" + "---|" * len(preds)]
        for t in sorted(conf):
            lines.append(f"| {t} | " + " | ".join(str(conf[t].get(p, 0) or "") for p in preds) + " |")

    lines += ["", "### 画像ごとの結果", "", "| 画像 | セット | 秒 | 結果 |", "|---|---|---|---|"]
    for r in result.get("per_image") or []:
        if r["kind"] == "weak":
            continue
        lines.append(f"| {r['id']} | {KIND_LABEL.get(r['kind'], r['kind'])} | {r.get('seconds', 0):.1f} | "
                     f"{_item_summary(r)} |")

    lab = result.get("labelled")
    if lab:
        lines += ["", "## ラベル付きフォルダ", "", f"{lab.get('n', 0)} 枚を測りました（判定に含めます）。", ""]
        if lab.get("classes"):
            lines += ["| 分類 | 枚数 | 同じ分類 | 外す判定 |", "|---|---|---|---|"]
            for c, v in sorted(lab["classes"].items()):
                lines.append(f"| {c} | {v['n']} | {v['same_class']} | {v['vetoed']} |")
        if lab.get("skipped"):
            lines += ["", f"使わなかったファイル: {len(lab['skipped'])} 件"]
            lines += [f"- {s.get('file')}: {s.get('reason')}" for s in lab["skipped"][:20]]
    weak = result.get("weak_labels")
    if weak:
        lines += ["", "## 参考（弱いラベル）", "",
                  "過去の実行で集めた Web 画像です。ラベルは推測（図・グラフの見出しがある画像 = グラフ、"
                  "規則で logo_like と判定した画像 = ロゴ）なので、判定には使いません。", "",
                  "| 推測したラベル | 枚数 | 同じ分類 | 外す判定 |", "|---|---|---|---|"]
        for c, label in (("chart", "グラフ"), ("logo", "ロゴ")):
            v = weak.get(c) or {}
            lines.append(f"| {label} | {v.get('n', 0)} | {v.get('same_class', 0)} | {v.get('vetoed', 0)} |")

    # criteria ---------------------------------------------------------------
    ic_t, a_t, b_t = THRESHOLDS["image_check"], THRESHOLDS["chart_a"], THRESHOLDS["chart_b"]
    lines += ["", "## 基準", "", "| 判定 | 条件（すべて満たすこと） |", "|---|---|",
              f"| Web 画像の選別「使える」 | 数字の確認が全問正解、JSON 有効率 {ic_t['json_valid_rate']:.0%} 以上、"
              f"ロゴ・バナーを外せた割合 {ic_t['veto_recall']:.0%} 以上（確信度 {VETO_CONFIDENCE} 以上）、"
              f"グラフ・表・図を誤って外した割合 {ic_t['false_veto_rate']:.0%} 以下、"
              f"応答時間の中央値 {ic_t['latency_median']:.0f}秒 以下 |",
              f"| グラフの読み取り B | 数字の確認が全問正解、易しい・難しいグラフ合わせて 最大の項目 "
              f"{b_t['max_label_ok']:.0%} 以上・増減の傾向 {b_t['trend_ok']:.0%} 以上 |",
              f"| グラフの読み取り A | B の条件に加えて、難しいグラフで 項目名の再現 {a_t['hard_label_recall']:.0%} 以上・"
              f"存在しない項目 {a_t['hard_invented_rate']:.0%} 以下・±10% 以内 {a_t['hard_within10']:.0%} 以上・"
              f"桁の読み違い {a_t['hard_scale_error_rate']:.0%} 以下・最大の項目 {a_t['hard_max_label_ok']:.0%} 以上・"
              f"傾向 {a_t['hard_trend_ok']:.0%} 以上、易しいグラフで ±5% 以内 {a_t['easy_within5']:.0%} 以上、"
              f"空白画像で値を作らない、応答時間の中央値 {a_t['latency_median']:.0f}秒 以下、full セットで測定 |"]

    # not measured -----------------------------------------------------------
    lines += ["", "## 測っていないこと", "",
              "- 人物写真は合成できないため測っていません（ラベル付きフォルダで測れます: --images）。",
              "- 実際の Web の画像（写真・複雑なインフォグラフィック・地図など）は測っていません。"
              "結果は合成画像での目安です。",
              "- 円グラフ・散布図・複数系列の折れ線など、試験にない形のグラフは測っていません。"]
    if result.get("set") == "quick":
        lines.append("- quick は枚数が少ないため評価 A を出しません（--set full で測ってください）。")
    for note in result.get("notes") or []:
        lines.append(f"- {note}")
    if result.get("stopped") == "deadline":
        lines.append(f"- 時間切れで途中で止めました。測っていない画像: {len(result.get('skipped_images') or [])} 枚。")
    lines.append("")
    return "\n".join(lines)


def summary_text(result: Dict[str, Any]) -> str:
    """A few Japanese lines for the terminal and the Web status."""
    g = result["grade"]
    lines = [f"画像認識モデル {result.get('model')} の測定（{result.get('set')}、{result.get('n_images')} 枚）",
             f"  Web 画像の選別: {'使える' if g['image_check'] == 'ok' else '使えない'}",
             f"  グラフの読み取り: {g['chart_read']} — {_GRADE_MEANING[g['chart_read']]}"]
    for q, a, why in _answers(result):
        lines.append(f"  ・{q}: {a}（{why}）")
    return "\n".join(lines)
