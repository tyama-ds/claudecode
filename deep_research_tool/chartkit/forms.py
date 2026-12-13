"""
The new chart forms (enhanced style only): which data may be drawn as a
donut, a slope chart, ridge bands or a line over sub-year periods
(stage 1), as a scatter of two measures or a heatmap (stage 2), as a
two-column flow chart of a published breakdown (stage 3), as a bubble
chart (a scatter with a third measure as the circle's area) or a chart of
ranks over time (stage 4), as a stacked area of one entity's breakdown
over time or a dot plot of what different sources say about the same
number (stage 5).

The program decides, never the LLM: every gate is a pure function over
one chapter's data (``SectionCatalog.to_data(extended=True)``) and
returns None (eligible) or a short code saying why not. Nothing here
raises on malformed data, and nothing is imported from chartkit (the
data layer and the spec layer both import this module).
"""

from __future__ import annotations

import re
import unicodedata
from functools import reduce, wraps
from math import gcd, isfinite
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

STAGE1_FORMS = ("donut", "slope", "ridge", "line_period")
STAGE2_FORMS = ("scatter", "heatmap")
STAGE3_FORMS = ("flow",)
STAGE4_FORMS = ("bubble", "rank")
STAGE5_FORMS = ("area", "spread")
NEW_FORMS = STAGE1_FORMS + STAGE2_FORMS + STAGE3_FORMS + STAGE4_FORMS + STAGE5_FORMS
DONUT_ITEMS = (3, 6)
DONUT_TOL_MAX = 1.5
RIDGE_SERIES = (3, 8)
RIDGE_AUTO_MIN = 5            # a line_xy with this many series may become ridge bands
SLOPE_SERIES_MAX = 8
MAX_AXIS = 72                 # periods on one time axis (six years of months)
SCATTER_POINTS = (4, 15)      # entities with both values
SCATTER_PARTNERS_MAX = 5      # partners named in a series' hint
HEATMAP_ROWS = (4, 12)
HEATMAP_COLS = (3, 24)
HEATMAP_MIN_FILL = 0.6        # cells with a number / all cells
FLOW_PARTS = (2, 6)           # the parts of the breakdown (right nodes)
FLOW_ENTITIES = (2, 8)        # entities with a value for every part (left nodes)
FLOW_TOTAL_TOL = 0.02         # the parts may exceed the reported total by this much (rounding)
FLOW_AUTO_MIN = 3             # entities and parts of a stacked bar that becomes a flow
BUBBLE_POINTS = (4, 12)       # entities with all three values
BUBBLE_SIZES_MAX = 5          # size series named in a series' hint
RANK_SERIES = (3, 8)
RANK_PERIODS = (3, 24)        # periods of a rank chart (every series has every one)
RANK_DECIMALS_MAX = 4         # values that differ only beyond this share a rank
# a circle is never drawn smaller than 3/26 of the largest radius: a
# value below this share of the largest is not shown by its area
BUBBLE_FLOOR_RATIO = (3 / 26) ** 2
AREA_PARTS = (2, 6)           # the parts of the breakdown (bands)
AREA_PERIODS = (3, 24)        # periods of a stacked area (every part has every one)
AREA_AUTO_MIN = 4             # periods of a stacked bar that becomes a stacked area
AREA_Y_PAD = 1.08             # the value axis ends this far above the highest stack
SPREAD_ROWS = (1, 8)          # rows (entities or periods) of a source-spread chart
SPREAD_SOURCES = (2, 6)       # the sources (one colour each)
SPREAD_MIN_DOTS = 3
SPREAD_NAME_MAX = 24          # a source title longer than this is named by its host

SLOPE_NOTE = "青＝上昇、赤＝下落、灰＝横ばい"
SLOPE_XSRC_NOTE = "薄灰＝出典の異なる2時点（増減は判定しない）"
FISCAL_NOTE = "会計年度ベースの期（暦年とずれる場合あり）"
SCATTER_DROPPED_NOTE = "片方の値しかない {n} 件は描いていません"
SCATTER_AGGREGATE_NOTE = "合計・平均・その他の行 {n} 件は描いていません"
HEATMAP_BASIS_NOTE = "（ ）＝換算・導出・推定・二次"
HEATMAP_FORECAST_NOTE = "破線の枠＝予測値"
FLOW_SUM_NOTE = "ノードの数値は、図に描いた値の合計です（出典に内訳のある項目のみ）"
FLOW_BASIS_NOTE = "斜線＝換算・二次の値"
FLOW_PARTIAL_NOTE = "内訳の合計は、各社の全体の値より小さい場合があります"
BUBBLE_SIZE_NOTE = "円の面積＝{title}（{unit}）"
BUBBLE_DROPPED_NOTE = "3 つの値がそろわない {n} 件は描いていません"
BUBBLE_FLOOR_NOTE = "値が最大の約 1.3% に満たない円は、見える最小の大きさで描いています（面積は値に比例していません）"
RANK_NOTE = "順位は、図に載せた {n} 系列の中での値の大きい順です（プログラムが計算）"
RANK_TIE_NOTE = "同じ値は同じ順位です"
AREA_SUM_NOTE = "積み上げた高さは、図に描いた内訳の合計です（出典に内訳のある項目のみ）"
AREA_BASIS_NOTE = FLOW_BASIS_NOTE
AREA_PARTIAL_NOTE = "内訳の合計は、全体の値より小さい期があります"
SPREAD_NOTE = "点は出典ごとの値です。平均や中央値などは計算していません（出典によって定義や範囲が異なる場合があります）"
SPREAD_CHOSEN_NOTE = "二重丸＝本文と他の図で使っている値"
SPREAD_MORE_ROWS_NOTE = "出典が複数ある行のうち、出典の多い {kept} 行を描いています（ほか {n} 行）"
SPREAD_SINGLE_NOTE = "出典が 1 つだけの {n} 行は描いていません"
SPREAD_VALUES_NOTE = "数値として読めない値 {n} 件は描いていません"
SPREAD_SAME_NOTE = "どの出典も同じ値です"
SPREAD_FISCAL_NOTE = "年度の値と暦年の値が混ざっています（出典によって対象の期間が異なります）"

_PERIOD = re.compile(r"^((?:19|20)\d{2})(?:Q([1-4])|H([12])|-(0[1-9]|1[0-2]))?$")
_PER_YEAR = {"annual": 1, "half": 2, "quarter": 4, "month": 12}
# 'シェア' the market share — not the sharing services (カーシェア, シェアハウス)
_COMPOSITION = re.compile(r"(?<!カー)(?<!ライド)(?<!ルーム)(?<!ワーク)(?<!タイム)(?<!サイクル)(?<!バイク)"
                          r"シェア(?!リング|ハウス|オフィス|サイクル|ード|バイク|カー)"
                          r"|構成比|構成割合|内訳|占有率|share(?!holder|d)|composition|breakdown|mix")
# rates of separate groups (a usage rate by age, answers to a survey):
# each has its own whole, whatever they add up to
_NOT_COMPOSITION = re.compile(r"成長|前年比|前期比|増減|伸び|変化|利益率|普及率|稼働率"
                              r"|利用率|使用率|保有率|所有率|認知率|加入率|導入率|浸透率|採用率|実施率|達成率"
                              r"|回答|(?<!構成)(?<!シェア)比率"
                              r"|cagr|growth|yoy|change|margin|usage|adoption|penetration|respon[ds]")
# a row that contains other rows (top 3 = A + B + C): not a slice
_AGGREGATE_ROW = re.compile(r"^(?:合計|総計|総数|全体|計|total|all)$|上位\s*[0-9]+|大手\s*[0-9]+|(?<![a-z])top\s*-?\s*[0-9]+")
# the source's own remainder row: it reported the whole
_OTHER_ROW = re.compile(r"その他|そのほか|^他$|^others?\b|\bothers?$")
_NOT_REPORTED = ("導出", "換算", "推定")           # a value the program worked out
# the panel needs the lines on one plot (who overtook whom)
_CROSSING = re.compile(r"逆転|上回|下回|抜|追い越|追越|入れ替|入れ代|順位|並ぶ|並ん|肩を並|交差|首位"
                       r"|overtak|surpass|cross|outpac|catch(?:es|ing)? up|caught up", re.I)


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and isfinite(v)


# ----------------------------------------------------------------------
# periods
# ----------------------------------------------------------------------

def parse_period_label(label: Any) -> Optional[Tuple[str, int]]:
    """(granularity, index) of a data-layer time label: '2024', '2024H1',
    '2024Q3', '2024-03'. The index counts periods from year 0 (the sort
    key). Anything else is not a period: None."""
    m = _PERIOD.match(label) if isinstance(label, str) else None
    if not m:
        return None
    y = int(m.group(1))
    if m.group(2):
        return "quarter", 4 * y + int(m.group(2)) - 1
    if m.group(3):
        return "half", 2 * y + int(m.group(3)) - 1
    if m.group(4):
        return "month", 12 * y + int(m.group(4)) - 1
    return "annual", y


def _label_of(gran: str, index: int) -> str:
    y, sub = divmod(index, _PER_YEAR[gran])
    return {"annual": f"{y}", "half": f"{y}H{sub + 1}", "quarter": f"{y}Q{sub + 1}",
            "month": f"{y}-{sub + 1:02d}"}[gran]


def period_x(label: str) -> float:
    """Where a period sits on a linear time axis: year + the part of the
    year before it (2023Q2 → 2023.25)."""
    parsed = parse_period_label(label)
    if parsed is None:
        raise ValueError("not_period")
    return parsed[1] / _PER_YEAR[parsed[0]]


def period_axis(label_lists: List[List[str]], fill: bool) -> List[str]:
    """The common, ascending axis of several label arrays of ONE
    granularity. ``fill`` adds the periods no series has, so a missing
    period shows as a gap: every half-year / quarter / month between the
    first and the last (quarters with every second one missing are not a
    half-yearly axis), and for years the lattice of the smallest step
    (gcd of the gaps: a five-yearly statistic stays five-yearly).
    ValueError: 'not_period', 'mixed_gran', 'axis_too_long'."""
    grans, indices = set(), set()
    for labels in label_lists:
        for label in labels:
            parsed = parse_period_label(label)
            if parsed is None:
                raise ValueError("not_period")
            grans.add(parsed[0])
            indices.add(parsed[1])
    if len(grans) > 1:
        raise ValueError("mixed_gran")
    if not indices:
        return []
    axis = sorted(indices)
    if fill and len(axis) > 1:
        step = 1
        if grans == {"annual"}:
            step = reduce(gcd, (b - a for a, b in zip(axis, axis[1:])))
        if (axis[-1] - axis[0]) // step + 1 > MAX_AXIS:
            raise ValueError("axis_too_long")
        axis = list(range(axis[0], axis[-1] + 1, step))
    if len(axis) > MAX_AXIS:
        raise ValueError("axis_too_long")
    gran = grans.pop()
    return [_label_of(gran, i) for i in axis]


# ----------------------------------------------------------------------
# donut numbers
# ----------------------------------------------------------------------

def is_composition_metric(metric_key: Any) -> bool:
    """A metric whose values are parts of one whole (a share, a
    breakdown) — not a rate that merely happens to be in % (growth,
    margin, penetration)."""
    s = unicodedata.normalize("NFKC", str(metric_key or "")).lower()
    return bool(_COMPOSITION.search(s)) and not _NOT_COMPOSITION.search(s)


def donut_decimals(values: List[Any]) -> int:
    """The most decimals any value is written with (at most 2)."""
    d = 0
    for v in values:
        if _num(v):
            text = f"{float(v):.4f}".rstrip("0")
            d = max(d, len(text) - text.index(".") - 1)
    return min(d, 2)


def donut_tolerance(values: List[float]) -> float:
    """How far from 100 the sum may be: half a unit of the last printed
    digit per item (rounding), never more than 1.5."""
    return min(DONUT_TOL_MAX, 0.5 * len(values) * 10 ** -donut_decimals(values) + 0.05)


def donut_sum_exact(values: List[float]) -> bool:
    """The values add up to 100 at the precision they are written in
    (45.2 + 30.1 + 24.7; not 62 + 27 + 10)."""
    return round(sum(values), donut_decimals(values)) == 100


def _norm(text: Any) -> str:
    return unicodedata.normalize("NFKC", str(text or "")).strip().lower()


def donut_numbers_ok(values: List[Optional[float]]) -> Optional[str]:
    """None when the values can be the slices of one whole, else a code."""
    if not DONUT_ITEMS[0] <= len(values) <= DONUT_ITEMS[1]:
        return "item_count"
    if not all(_num(v) for v in values):
        return "missing_value"
    if any(v < 0 for v in values):
        return "negative"
    if abs(sum(values) - 100.0) > donut_tolerance(values) + 1e-9:
        return "sum_off"
    return None


# ----------------------------------------------------------------------
# reading the data
# ----------------------------------------------------------------------

def _rows(data: Any, keys: Any) -> Optional[List[Tuple[str, Dict[str, Any], List[Any]]]]:
    """[(key, series, its label array)] — None when a key does not
    resolve to a labelled series of the data."""
    if not isinstance(data, dict) or not isinstance(keys, (list, tuple)) or not keys:
        return None
    rows = []
    for key in keys:
        d = data.get(key) if isinstance(key, str) else None
        if not isinstance(d, dict) or not isinstance(d.get("values"), list):
            return None
        ref = d.get("labels_ref")
        labels = data.get(ref) if isinstance(ref, str) else None
        if not isinstance(labels, list) or len(labels) != len(d["values"]):
            return None
        rows.append((key, d, labels))
    return rows


def _series_keys(data: Any, keys: Any = None) -> List[str]:
    if not isinstance(data, dict):
        return []
    pool = data.keys() if keys is None else keys
    return [k for k in pool if isinstance(k, str) and _rows(data, [k]) is not None]


def _source_id(src: Any) -> str:
    if not isinstance(src, dict):
        return ""
    return str(src.get("evidence_id") or src.get("url") or "")


class _Time:
    """The numeric points of a time panel: per series {period index:
    fiscal flag}, the granularities and the units seen."""

    def __init__(self, rows) -> None:
        self.ok = all(d.get("kind") == "time" for _k, d, _l in rows)
        self.points: List[Dict[int, bool]] = []
        self.grans: set = set()
        self.units = {str(d.get("unit") or "") for _k, d, _l in rows}
        for _key, d, labels in rows:
            fiscal = d.get("fiscal") if isinstance(d.get("fiscal"), list) else []
            pts: Dict[int, bool] = {}
            for i, (label, v) in enumerate(zip(labels, d["values"])):
                if not _num(v):
                    continue
                parsed = parse_period_label(label)
                if parsed is None:
                    self.ok = False
                    continue
                self.grans.add(parsed[0])
                pts[parsed[1]] = bool(fiscal[i]) if i < len(fiscal) else False
            self.points.append(pts)
        self.ok = self.ok and all(self.points)

    @property
    def gran(self) -> str:
        return next(iter(self.grans))

    def periods(self) -> List[int]:
        return sorted({i for pts in self.points for i in pts})

    def fiscal_mixed(self) -> bool:
        return len({f for pts in self.points for f in pts.values()}) > 1

    def axis(self) -> List[int]:
        """The filled axis as indices (ValueError when too long)."""
        labels = [[_label_of(self.gran, i) for i in pts] for pts in self.points]
        return [parse_period_label(lab)[1] for lab in period_axis(labels, fill=True)]

    def sparse(self, axis: List[int]) -> bool:
        """A series with no two adjacent periods, or with most of its
        points standing alone (they would be dots, not a line)."""
        pos = {idx: j for j, idx in enumerate(axis)}
        for pts in self.points:
            at = {pos[i] for i in pts}
            in_runs = sum(1 for j in at if j - 1 in at or j + 1 in at)
            if in_runs == 0 or in_runs * 2 < len(at):
                return True
        return False

    def gaps(self, axis: List[int]) -> bool:
        """A series with a missing period between its first and last."""
        pos = {idx: j for j, idx in enumerate(axis)}
        return any(max(at) - min(at) + 1 != len(at)
                   for at in ([pos[i] for i in pts] for pts in self.points))


def _time_tail(t: _Time, strict: bool = False) -> Optional[str]:
    """The checks every line over a filled axis shares."""
    if len(t.periods()) < 3:
        return "too_few_periods"
    try:
        axis = t.axis()
    except ValueError:
        return "axis_too_long"
    if t.sparse(axis):
        return "too_sparse"
    if t.fiscal_mixed():
        return "fiscal_mixed"
    if strict and t.gaps(axis):
        return "has_gap"
    return None


# ----------------------------------------------------------------------
# gates
# ----------------------------------------------------------------------

def _total(gate):
    """A gate never raises: data it cannot read is 'unresolved'."""
    @wraps(gate)
    def safe(data: Any, keys: Any, *args: Any, **kwargs: Any) -> Optional[str]:
        try:
            return gate(data, keys, *args, **kwargs)
        except Exception:
            return "unresolved"
    return safe


@_total
def gate_donut(data: Any, keys: Any, strict: bool = False) -> Optional[str]:
    """One comparison in %, of one dated whole, from one source that
    reports every value itself, adding up to 100: None, else the first
    failing condition. ``strict`` (a donut nobody asked for, put in
    place of bars): the source must show that the rows are one whole —
    they add up to exactly 100 as written, or it has its own 'その他'
    row; about 100 is not enough ('weak_evidence')."""
    rows = _rows(data, keys)
    if rows is None:
        return "unresolved"
    if len(rows) != 1:
        return "multi_series"
    _key, d, labels = rows[0]
    if d.get("kind") != "comparison":
        return "not_comparison"
    if d.get("year") is None:
        return "undated"
    if str(d.get("unit") or "").strip() not in ("%", "％"):
        return "unit_not_percent"
    if not is_composition_metric(d.get("metric_key")):
        return "not_composition"
    code = donut_numbers_ok(d["values"])
    if code:
        return code
    sources = d.get("sources") if isinstance(d.get("sources"), list) else []
    sources = (sources + [None] * len(d["values"]))[:len(d["values"])]
    ids = [_source_id(s) for s in sources]
    if not all(ids):
        return "no_source"
    if len(set(ids)) != 1:
        return "multi_source"
    if len({bool(s.get("forecast")) for s in sources}) != 1:
        return "mixed_forecast"
    basis = d.get("basis") if isinstance(d.get("basis"), list) else []
    if any(b in _NOT_REPORTED for b in basis):
        return "derived_values"                     # no source states these shares
    names = [_norm(label) for label in labels]
    if any(_AGGREGATE_ROW.search(name) for name in names):
        return "overlapping_rows"
    if strict and not (donut_sum_exact(d["values"]) or any(_OTHER_ROW.search(name) for name in names)):
        return "weak_evidence"
    return None


@_total
def gate_slope(data: Any, keys: Any) -> Optional[str]:
    """1-8 time series over exactly two comparable periods."""
    rows = _rows(data, keys)
    if rows is None:
        return "unresolved"
    t = _Time(rows)
    if not t.ok or len(rows) > SLOPE_SERIES_MAX:
        return "not_time"
    if len(t.grans) != 1:
        return "mixed_gran"
    periods = t.periods()
    if len(periods) != 2:
        return "period_count"
    if any(len(pts) != 2 for pts in t.points):
        return "missing_endpoint"
    if len(t.units) != 1:
        return "unit_mixed"
    if (periods[1] - periods[0]) % _PER_YEAR[t.gran]:
        # 2023Q4 → 2024Q1 is a season, not a trend
        return "season_mismatch"
    if t.fiscal_mixed():
        return "fiscal_mixed"
    return None


@_total
def gate_line_period(data: Any, keys: Any) -> Optional[str]:
    """Time series over half-year / quarter / month labels."""
    rows = _rows(data, keys)
    if rows is None:
        return "unresolved"
    t = _Time(rows)
    if not t.ok:
        return "not_time"
    if t.grans == {"annual"}:
        return "annual_labels"
    if len(t.grans) != 1:
        return "mixed_gran"
    if len(t.units) != 1:
        return "unit_mixed"
    return _time_tail(t)


@_total
def gate_ridge(data: Any, keys: Any, strict: bool = False) -> Optional[str]:
    """3-8 time series of one metric and unit, one entity each, drawn
    as bands on one scale. ``strict``: no series may have a gap."""
    rows = _rows(data, keys)
    if rows is None:
        return "unresolved"
    if not RIDGE_SERIES[0] <= len(rows) <= RIDGE_SERIES[1]:
        return "series_count"
    return _ridge_rows(rows, strict)


def _one_metric(rows) -> Tuple[_Time, Optional[str]]:
    """(the points, None) when the rows are time series of one
    granularity, metric and unit, one entity each; else the code."""
    t = _Time(rows)
    if not t.ok:
        return t, "not_time"
    if len(t.grans) != 1:
        return t, "mixed_gran"
    if not all(d.get("metric_key") for _k, d, _l in rows):
        return t, "metric_unknown"
    if len({(d.get("metric_key"), d.get("base_unit")) for _k, d, _l in rows}) != 1:
        return t, "metric_mixed"
    if len(t.units) != 1:
        return t, "unit_mixed"
    entities = [str(d.get("entity") or "") for _k, d, _l in rows]
    if len(set(entities)) != len(entities):
        return t, "duplicate_entity"
    return t, None


def _ridge_rows(rows, strict: bool = False) -> Optional[str]:
    """gate_ridge without the series count."""
    t, code = _one_metric(rows)
    return code or _time_tail(t, strict)


_AVERAGE_ROW = re.compile(r"平均|中央値|業界全体|average|mean|median")
# totals under other spellings: 業界計, 国内メーカー計, 5社合計, 主要5社, 全社, 市場全体
# (not 日建設計 / セイコー時計, 全日本空輸, 合同会社…, 三社電機)
_TOTAL_ROW = re.compile(r"合計|総計|小計|(?<![時設会統家])計$|[0-9]+\s*社|^(?:主要|上位|大手)(?:各社|[0-9一二三四五六七八九十]*社)"
                        r"|^全社|全体$|^業界|^市場(?:計|全体)|\btotal$|^total\b")
# the whole under a name of its own: 全国 next to the prefectures, 世界
# next to the countries, 全産業 next to the industries, 連結 next to the
# segments. The whole label only (a parenthesis may follow): 世界銀行,
# 全国農業協同組合連合会, 全日本空輸 and 連結会計システム株式会社 are names
_WHOLE_ROW = re.compile(r"^(?:全国|日本全国|全世界|世界|世界市場|国内市場|海外市場|全産業|全業種|全業界|全メーカー|全店|全店舗"
                        r"|全地域|全都道府県|全事業|全部門|全セグメント|連結|グローバル"
                        r"|worldwide|world|global|nationwide|national|all industries|all companies|consolidated)"
                        r"\s*(?:\(.*\))?$")


def is_aggregate_label(label: Any) -> bool:
    """A row that is not one entity among the others: a total, a top-N
    sum, an average or the source's remainder (合計, 上位3社, 業界平均,
    その他). Among companies it would be a point no company is, and its
    size would squeeze the companies into a corner."""
    name = unicodedata.normalize("NFKC", str(label or "")).strip().lower()
    return bool(_AGGREGATE_ROW.search(name) or _OTHER_ROW.search(name) or _AVERAGE_ROW.search(name)
                or _TOTAL_ROW.search(name) or _WHOLE_ROW.search(name))


def _scatter_common(rows) -> List[Any]:
    """The labels with a number in both series, in the order of the
    first; totals, averages and remainders are not entities."""
    (_kx, dx, lx), (_ky, dy, ly) = rows
    have = {lab for lab, v in zip(ly, dy["values"]) if _num(v)}
    return [lab for lab, v in zip(lx, dx["values"]) if _num(v) and lab in have and not is_aggregate_label(lab)]


def _proportional(xs: List[float], ys: List[float]) -> bool:
    """Every y is the same multiple of its x: one measure written twice
    (売上高 in 億円 and in 億ドル, a value and its share of the total)."""
    pairs = [(x, y) for x, y in zip(xs, ys) if x]
    if len(pairs) < len(xs) or len(pairs) < 2:
        return False
    k = pairs[0][1] / pairs[0][0]
    return all(abs(y - k * x) <= 5e-3 * max(abs(y), abs(k * x), 1e-12) for x, y in pairs)


def _forecast_by_label(d: Dict[str, Any], labels: List[Any]) -> Dict[Any, bool]:
    sources = d.get("sources") if isinstance(d.get("sources"), list) else []
    return {lab: bool(isinstance(src, dict) and src.get("forecast"))
            for lab, src in zip(labels, sources + [None] * len(labels))}


@_total
def gate_scatter(data: Any, keys: Any) -> Optional[str]:
    """Two comparisons of the same year, of two different measures,
    with 4-15 entities that have both values: None, else the first
    failing condition. The first key is the x measure."""
    rows = _rows(data, keys)
    if rows is None:
        return "unresolved"
    if len(rows) != 2:
        return "series_count"
    (_kx, dx, lx), (_ky, dy, ly) = rows
    if dx.get("kind") != "comparison" or dy.get("kind") != "comparison":
        return "not_comparison"
    if dx.get("year") is None or dy.get("year") is None:
        return "undated"
    # the year, and the period where the data says it (2024Q1 and 2024Q2
    # are one year but not one point in time)
    px, py = dx.get("period"), dy.get("period")
    if dx["year"] != dy["year"] or (px and py and px != py):
        return "year_mismatch"
    # one metric in two units (億円 and 億ドル) is still one measure;
    # an unknown metric is not known to differ
    if not dx.get("metric_key") or not dy.get("metric_key") or dx["metric_key"] == dy["metric_key"]:
        return "same_metric"
    fx, fy = _forecast_by_label(dx, lx), _forecast_by_label(dy, ly)
    common = _scatter_common(rows)
    if any(fx[lab] != fy[lab] for lab in common):
        return "mixed_forecast"                     # an actual value against a forecast
    if len(set(lx)) != len(lx) or len(set(ly)) != len(ly):
        return "duplicate_entity"
    if len(common) < SCATTER_POINTS[0]:
        return "too_few_common"
    if len(common) > SCATTER_POINTS[1]:
        return "too_many"
    xy = []
    for d, labels in ((dx, lx), (dy, ly)):
        at = dict(zip(labels, d["values"]))
        if len({at[lab] for lab in common}) < 2:
            return "no_spread"                      # every entity on one line: no second measure
        xy.append([float(at[lab]) for lab in common])
    if _proportional(*xy):
        return "same_metric"                        # the points would lie on one straight line by construction
    return None


@_total
def gate_heatmap(data: Any, keys: Any, strict: bool = False) -> Optional[str]:
    """4-12 time series of one metric and unit, one entity each, shown
    as a grid of 3-24 periods with a number in most cells. ``strict``:
    no series may have a gap."""
    rows = _rows(data, keys)
    if rows is None:
        return "unresolved"
    if not HEATMAP_ROWS[0] <= len(rows) <= HEATMAP_ROWS[1]:
        return "series_count"
    t, code = _one_metric(rows)
    if code:
        return code
    if any(is_aggregate_label(d.get("entity")) for _k, d, _l in rows):
        return "aggregate_row"                      # a total among the rows sets the colour scale
    try:
        axis = t.axis()
    except ValueError:
        return "axis_too_long"
    # periods that HAVE data (the filled axis may add empty columns)
    if len(axis) < HEATMAP_COLS[0] or len(t.periods()) < HEATMAP_COLS[0]:
        return "too_few_periods"
    if len(axis) > HEATMAP_COLS[1]:
        return "axis_too_long"
    filled = sum(len(pts) for pts in t.points)
    if filled < HEATMAP_MIN_FILL * len(axis) * len(rows) or any(len(pts) < 2 for pts in t.points):
        return "too_sparse"
    if t.fiscal_mixed():
        return "fiscal_mixed"
    if strict and t.gaps(axis):
        return "has_gap"
    return None


# ----------------------------------------------------------------------
# flow: a published breakdown (entity x part)
# ----------------------------------------------------------------------

# scope tags of the data layer that are the whole or a basis, never a part
_FLOW_WHOLE = frozenset(("世界", "全世界", "グローバル", "全国", "連結", "単体", "実質", "名目", "前年比",
                         "前年同期比", "前期比", "年平均", "累計", "累積", "税込", "税抜"))
_FLOW_HOME = ("国内", "日本")
_FLOW_ABROAD = ("海外", "国外")                      # contains every foreign region
_FLOW_CONTAINS = {"国内": ("日本",), "北米": ("米国",), "欧米": ("欧州", "米国", "北米", "英国", "ドイツ"),
                  # (アジア next to 日本 / 国内 is Asia without Japan: the usual 日本 / アジア /
                  # 北米 / 欧州 breakdown; a reported total still bounds the sum)
                  "アジア": ("中国", "インド", "韓国", "台湾", "東南アジア"),
                  "欧州": ("英国", "ドイツ"), "中南米": ("南米",)}
# a segment name that is a total, an average or another basis of the
# same number (GAAP ベース / 調整後 / 計画 / グロス・ネット / 期首・期末) — not a part
_FLOW_NOT_PART = re.compile(r"合計|総計|総額|小計|計$|^全|全体|ベース$|基準$|調整|実績|計画|目標|予想|見通し|修正"
                            r"|前年|前期|当期|通期|上期|下期|半期|四半期|累計|累積|税込|税抜|税引|税前|税後"
                            r"|グループ|連結|単体|単独|^グロス$|^ネット$|上限|下限|^中央|^最大|^最小|^標準$"
                            r"|期首|期末|期中|既存|新規|新店|^うち"
                            r"|total|gaap|ifrs|adjusted|consolidated|worldwide|global|^gross$|^net$")
_FLOW_NOT_REPORTED = ("導出", "推定")                # 換算 and 二次 are drawn (hatched)
# a unit or a metric that is a rate, a price, a per-unit value or an
# index: the parts do not add up to anything (PER by region, 単価, 1人当たり)
_FLOW_RATE_UNIT = re.compile(r"倍|pt|ポイント|bps|[/／]|当たり|あたり|(?<![a-z])per(?![a-z])|位$")
_FLOW_RATE_METRIC = re.compile(r"率|比(?!較)|単価|価格|株価|当たり|あたり|平均|指数|利回り|シェア|金利|密度|順位"
                               r"|(?<![a-z])(?:per|pbr|psr|roe|roa|roic|eps|bps|dps|cagr|ratio|rate|price"
                               r"|average|avg|mean|index|yield|margin|share)(?![a-z])")
# never redrawn as a stacked bar: the stack would count an amount twice,
# exceed what the sources report or add up what cannot be added
_FLOW_NO_STACK = ("not_breakdown", "overlapping_parts", "mixed_dimensions", "not_additive", "no_total",
                  "aggregate_row", "exceeds_total")


def split_metric_key(key: Any) -> Tuple[str, str]:
    """(base, qualifier) of a data-layer metric key: '売上高｜北米' →
    ('売上高', '｜北米'), '売上高［自動車］｜北米' → ('売上高', '［自動車］｜北米'),
    '売上高' → ('売上高', '')."""
    s = str(key or "")
    cut = min((i for i in (s.find("［"), s.find("｜")) if i > 0), default=len(s))
    return s[:cut], s[cut:]


def _qualifier(qualifier: str) -> Tuple[str, Tuple[str, ...]]:
    """(the segment in ［］, the scope tags after ｜) of a qualifier."""
    kept, _sep, scopes = str(qualifier or "").partition("｜")
    return kept.strip("［］"), tuple(t for t in scopes.split("・") if t)


def qualifier_name(qualifier: Any) -> str:
    """How a qualifier reads: '｜北米' → '北米', '［自動車］' → '自動車',
    '［自動車］｜北米' → '自動車・北米'."""
    kept, scopes = _qualifier(str(qualifier or ""))
    return "・".join(([kept] if kept else []) + list(scopes))


def _regions_overlap(a: str, b: str) -> bool:
    if a == b:
        return True
    for x, y in ((a, b), (b, a)):
        if x in _FLOW_ABROAD and y not in _FLOW_HOME:
            return True
        if y in _FLOW_CONTAINS.get(x, ()):
            return True
    return False


def _whole_scope(scopes: Tuple[str, ...]) -> bool:
    """A total, a basis or a period range among the scope tags."""
    return any(t in _FLOW_WHOLE or t[:1].isdigit() for t in scopes)


def _whole_segment(name: str) -> bool:
    """A segment name that is no part (the source's own その他 is one)."""
    n = _norm(name)
    return bool(not n or _AGGREGATE_ROW.search(n) or _AVERAGE_ROW.search(n) or _FLOW_NOT_PART.search(n))


def _flow_split(rows) -> Tuple[Optional[str], str, List[str], bool]:
    """(code, the metric key of the whole, the part names, by segment)
    of series meant as the parts of one breakdown. The qualifiers must
    differ in ONE dimension: the regions of one metric (or of one
    segment of it), or the segments of one metric (within one region) —
    regions and segments together would count the same amount twice."""
    split = [split_metric_key(d.get("metric_key")) for _k, d, _l in rows]
    base = split[0][0]
    quals = [q for _b, q in split]
    if not base or any(b != base for b, _q in split) or not all(quals) or len(set(quals)) != len(quals):
        return "not_breakdown", "", [], False
    parts = [_qualifier(q) for q in quals]
    kepts, scopes = {k for k, _s in parts}, {s for _k, s in parts}
    if len(kepts) == 1:                             # by region
        tags = [s for _k, s in parts]
        if not all(tags) or any(_whole_scope(s) for s in tags):
            return "overlapping_parts", "", [], False    # the whole among its parts
        if any(_regions_overlap(a, b) for i, s in enumerate(tags) for o in tags[i + 1:] for a in s for b in o):
            return "overlapping_parts", "", [], False
        kept = parts[0][0]
        return None, base + (f"［{kept}］" if kept else ""), ["・".join(s) for s in tags], False
    if len(scopes) == 1:                            # by segment
        names = [k for k, _s in parts]
        if any(_whole_segment(name) for name in names):
            return "overlapping_parts", "", [], True
        scope = parts[0][1]
        return None, base + (f"｜{'・'.join(scope)}" if scope else ""), names, True
    return "mixed_dimensions", "", [], False


def _bare_name(d: Dict[str, Any]) -> str:
    """A series' name without its parentheses (the qualifier, the unit)."""
    return re.sub(r"[(（\[【][^()（）\[\]【】]*[)）\]】]", " ", _norm(d.get("name")))


def _not_additive(rows) -> bool:
    """The values are rates, prices, per-unit values or an index. (A %
    unit has its own code: shares can still be stacked.)"""
    units = [_norm(d.get("unit")) for _k, d, _l in rows]
    if all(u in ("%", "％") for u in units):
        return False
    return (any(_FLOW_RATE_UNIT.search(u) for u in units)
            or any(_FLOW_RATE_METRIC.search(_norm(split_metric_key(d.get("metric_key"))[0]))
                   or _FLOW_RATE_METRIC.search(_bare_name(d)) for _k, d, _l in rows))


def _percent_rates(rows) -> bool:
    """Values in % that are not the shares of one whole (growth, margin,
    penetration by region): a stack would add up rates. Only a metric
    that names a composition may be stacked in %."""
    return (any(_norm(d.get("unit")) in ("%", "％") or d.get("base_unit") == "%" for _k, d, _l in rows)
            and not all(is_composition_metric(d.get("metric_key")) for _k, d, _l in rows))


def _flow_no_stack(rows) -> Optional[str]:
    """Why these series must not be stacked either, whatever else is
    wrong with them: the total among its parts, overlapping parts,
    regions mixed with segments, or values that do not add up (rates
    in % that are no composition among them)."""
    try:
        return _flow_split(rows)[0] or ("not_additive" if _not_additive(rows) or _percent_rates(rows) else None)
    except Exception:
        return "unresolved"


def _same_point(rows) -> bool:
    """One year and, where the data says it, one period."""
    return (len({d.get("year") for _k, d, _l in rows}) == 1
            and len({d.get("period") for _k, d, _l in rows if d.get("period")}) <= 1)


def _flow_entities(rows) -> List[Any]:
    """The labels with a number in EVERY part, in the order of the first
    series; totals, averages and remainders are not entities."""
    have = [{lab for lab, v in zip(labels, d["values"]) if _num(v)} for _k, d, labels in rows]
    return [lab for lab in rows[0][2] if all(lab in h for h in have) and not is_aggregate_label(lab)]


def _spelled(text: str, names: List[str]) -> str:
    """``text`` (a lower-cased part of a metric key) as the first of the
    names spells it ('emea' → 'EMEA'); the text itself when none does
    (a scope the data layer translated: 'North America' → 北米)."""
    pattern = r"\s*".join(re.escape(c) for c in text if not c.isspace())
    if not pattern:
        return text
    for lead in (r"[(（\[【・,、/]\s*", ""):           # the qualifier's own place first
        for name in names:
            m = re.search(lead + "(" + pattern + ")", unicodedata.normalize("NFKC", str(name or "")), re.I)
            if m:
                return m.group(1).strip()
    return text


def flow_part_names(data: Any, keys: Any) -> Tuple[str, List[str]]:
    """(the metric the parts are parts of, each series' part name) in
    the sources' spelling — ('売上高', ['国内', 'EMEA']); ('', []) when
    the series are not one breakdown."""
    try:
        return _part_names(_rows(data, keys))
    except Exception:
        return "", []


def _part_names(rows) -> Tuple[str, List[str]]:
    """flow_part_names over rows already read."""
    code, whole, parts, _seg = _flow_split(rows)
    if code:
        return "", []
    names = [str(d.get("name") or "") for _k, d, _l in rows]
    shown = ["・".join(_spelled(t, [name]) for t in part.split("・")) for part, name in zip(parts, names)]
    base, qualifier = split_metric_key(whole)
    fixed = "・".join(_spelled(t, names) for t in qualifier_name(qualifier).split("・") if t)
    # the metric as the sources write it: what the names have in
    # common once the qualifier and the period are taken off
    bare = set()
    for (_k, d, _l), name in zip(rows, names):
        text = re.sub(r"[(（\[【［][^()（）\[\]【】［］]*[)）\]】］]", " ", name)
        text = " ".join(text.split())
        for when in (str(d.get("period") or ""), str(d.get("year") or "")):
            if when and text.endswith(when):
                text = text[:-len(when)].strip()
                break
        bare.add(text)
    shown_base = bare.pop() if len(bare) == 1 else _spelled(base, sorted(bare))
    return (shown_base or base) + (f"（{fixed}）" if fixed else ""), shown


def _unit_factor(unit: Any) -> float:
    """What one of a display unit is in its base unit (億円 → 1e8)."""
    from .data_layer import parse_unit               # (the data layer imports this module)
    return float(parse_unit(str(unit or ""))[1] or 1.0)


def _reported(data: Any, rows) -> Dict[Any, Tuple[float, float]]:
    """{entity label: (the total the sources report, in the parts' unit;
    half a unit of its last written digit when it was written in a
    coarser unit — 1.2 兆円 is anything from 11,500 to 12,500 億円)}."""
    code, whole, _names, _seg = _flow_split(rows)
    if code:
        return {}
    first = rows[0][1]
    keys = {k for k, _d, _l in rows}
    for key in _series_keys(data):
        d = data[key]
        if (key in keys or d.get("kind") != "comparison" or d.get("metric_key") != whole
                or str(d.get("base_unit") or "") != str(first.get("base_unit") or "")
                or not _same_point(rows + [(key, d, [])])):
            continue
        ratio = 1.0
        if d.get("unit") != first.get("unit"):
            ratio = _unit_factor(d.get("unit")) / _unit_factor(first.get("unit"))
        return {lab: (float(v) * ratio, 0.0 if ratio == 1.0 else 0.5 * 10 ** -donut_decimals([v]) * ratio)
                for lab, v in zip(_rows(data, [key])[0][2], d["values"]) if _num(v)}
    return {}


def flow_reported_totals(data: Any, keys: Any) -> Dict[Any, float]:
    """{entity label: the total the sources report, in the parts' unit}
    — the series of the same metric, year and base unit without the
    parts' qualifier, if the data has one ({} otherwise). Never drawn: a
    check only."""
    try:
        return {lab: total for lab, (total, _slack) in _reported(data, _rows(data, keys)).items()}
    except Exception:
        return {}


@_total
def gate_flow(data: Any, keys: Any) -> Optional[str]:
    """2-6 comparisons that are the parts of ONE published breakdown
    (same metric, year and unit; an amount that adds up; regions or
    segments that do not overlap), with 2-8 entities that have every
    part from one source each: None, else the first failing condition.
    A breakdown by segment (any name that is not one of the data layer's
    region words) also needs the reported total of every entity."""
    rows = _rows(data, keys)
    if rows is None:
        return "unresolved"
    if not FLOW_PARTS[0] <= len(rows) <= FLOW_PARTS[1]:
        return "series_count"
    if any(d.get("kind") != "comparison" for _k, d, _l in rows):
        return "not_comparison"
    if any(d.get("year") is None for _k, d, _l in rows):
        return "undated"
    if not _same_point(rows):
        return "year_mismatch"
    code, _whole, _names, by_segment = _flow_split(rows)
    if code:
        return code
    if len({(str(d.get("unit") or ""), str(d.get("base_unit") or "")) for _k, d, _l in rows}) != 1:
        return "unit_mixed"
    first = rows[0][1]
    if str(first.get("unit") or "").strip() in ("%", "％") or first.get("base_unit") == "%":
        return "unit_percent"                       # shares of different wholes do not add up
    if _not_additive(rows):
        return "not_additive"
    if any(len(set(labels)) != len(labels) for _k, _d, labels in rows):
        return "duplicate_entity"
    entities = _flow_entities(rows)
    if len(entities) < FLOW_ENTITIES[0]:
        return "too_few_common"
    if len(entities) > FLOW_ENTITIES[1]:
        return "too_many"
    table, sources = [], []                         # [part][entity]
    for _key, d, labels in rows:
        at = {lab: i for i, lab in enumerate(labels)}
        n = len(labels)
        basis = (d.get("basis") if isinstance(d.get("basis"), list) else []) + [None] * n
        srcs = (d.get("sources") if isinstance(d.get("sources"), list) else []) + [None] * n
        idx = [at[lab] for lab in entities]
        table.append([float(d["values"][i]) for i in idx])
        sources.append([srcs[i] for i in idx])
        if any(basis[i] in _FLOW_NOT_REPORTED for i in idx):
            return "derived_values"                 # no source states these cells
    if any(v < 0 for column in table for v in column):
        return "negative"
    rows_sum = [sum(column[j] for column in table) for j in range(len(entities))]
    if any(sum(column) <= 0 for column in table) or any(t <= 0 for t in rows_sum):
        return "empty_node"
    if any(isinstance(s, dict) and s.get("forecast") for column in sources for s in column):
        return "forecast"
    for j in range(len(entities)):
        ids = {_source_id(column[j]) for column in sources}
        if "" in ids:
            return "no_source"
        if len(ids) != 1:
            return "multi_source_row"               # a row pieced together from several breakdowns
    if len(entities) >= 4:
        # a row that is the sum of the others in every part is their
        # total under a name the label test does not know
        for j in range(len(entities)):
            if all(abs(2 * column[j] - sum(column)) <= 0.01 * (sum(column) - column[j]) for column in table):
                return "aggregate_row"
    reported = _reported(data, rows)
    if by_segment and any(lab not in reported for lab in entities):
        return "no_total"                           # nothing shows these names are parts of one whole
    for lab, parts_sum in zip(entities, rows_sum):
        total, slack = reported.get(lab, (None, 0.0))
        if total is not None and parts_sum > total * (1 + FLOW_TOTAL_TOL) + slack + 1e-9:
            return "exceeds_total"
    return None


# ----------------------------------------------------------------------
# bubble: a scatter with a third measure as the circle's area
# ----------------------------------------------------------------------

def bubble_size_note(title: Any, unit: Any) -> str:
    """What the area of a circle means ('円の面積＝従業員数 2024（人）'; a
    measure without a unit gets no empty parentheses)."""
    note = BUBBLE_SIZE_NOTE.format(title=str(title or ""), unit=str(unit or ""))
    return note if str(unit or "") else note[:-len("（）")]


# what the area of a circle may show: a count or an amount. The unit is
# on this list (anything else — 歳, 点, ℃, 年, ppm, no unit — is not), …
_SIZE_UNIT = re.compile(r"^[十百千]?(?:人|名|社|件|台|店|店舗|個|本|基|戸|世帯|棟|拠点|トン|t|kg|g|[kmgt]?wh|[kmgt]?w"
                        r"|円|ドル|ユーロ|元|ポンド|ウォン|usd|jpy|eur|cny|gbp|yen|dollars?|euros?"
                        r"|people|persons?|employees|companies|stores?|units?|vehicles|households|tons?|tonnes?)$")
# … and the metric is not a level, a price or a per-head value that
# happens to be written in such a unit (年収 in 万円, 定価 in 円)
_SIZE_LEVEL_METRIC = re.compile(r"年齢|年収|給与|給料|賃金|時給|月給|報酬|料金|運賃|家賃|地価|定価|単価|価格|スコア|満足度"
                                r"|偏差値|生産性|指数|気温|濃度|年数|期間|日数|時間"
                                r"|(?<![a-z])(?:arpu|arppu|cpi|age|salary|salaries|wages?|pay|fees?|fares?|rent|score"
                                r"|satisfaction|productivity|temperature|concentration|tenure|duration|hours?|days"
                                r"|years)(?![a-z])")


def _size_unfit(row) -> bool:
    """The measure cannot be an area: its unit is not a count or an
    amount, or it is a rate, a price, a per-unit value, a level or an
    index (twice the area would not be twice anything)."""
    from .data_layer import parse_unit               # (the data layer imports this module)
    d = row[1]
    if not _SIZE_UNIT.match(parse_unit(str(d.get("unit") or ""))[0]) or _norm(d.get("base_unit")) == "%":
        return True
    return bool(_not_additive([row])
                or _SIZE_LEVEL_METRIC.search(_norm(split_metric_key(d.get("metric_key"))[0]))
                or _SIZE_LEVEL_METRIC.search(_bare_name(d)))


def _written_decimals(values: List[float]) -> int:
    """The most decimals any value is written with (at most 12)."""
    d = 0
    for v in values:
        text = f"{float(v):.12f}".rstrip("0")
        d = max(d, len(text) - text.index(".") - 1)
    return d


def _same_measure(xs: List[float], ys: List[float]) -> bool:
    """ys is xs again under another name: every ratio y / x is nearly
    the same (連結売上高 next to 売上高), or y is a multiple of x within
    the rounding of how both are written (1,200 億円 and 0.12 十兆円)."""
    if _proportional(xs, ys):
        return True
    if len(xs) < 2 or any(x == 0 for x in xs):
        return False
    ratios = [y / x for x, y in zip(xs, ys)]
    if min(ratios) > 0 and max(ratios) < 1.1 * min(ratios):
        return True
    # the factor from the largest pair, with the error its rounding
    # leaves; every other pair must fit within half a last digit
    half_x, half_y = 0.5 * 10 ** -_written_decimals(xs), 0.5 * 10 ** -_written_decimals(ys)
    x0, y0 = max(zip(xs, ys), key=lambda pair: abs(pair[1]))
    if not y0:
        return False
    k = y0 / x0
    slack = (half_y + abs(k) * half_x) / abs(y0)    # relative error of k
    return all(abs(y - k * x) <= half_y + abs(k) * half_x + slack * abs(k * x) + 1e-12 for x, y in zip(xs, ys))


@_total
def gate_bubble(data: Any, keys: Any) -> Optional[str]:
    """Three comparisons of the same year — x, y and the size — of three
    different measures, with 4-12 entities that have all three values,
    the size a positive amount that adds up: None, else the first
    failing condition. Everything gate_scatter asks of x and y is asked
    here over the entities with all three values."""
    rows = _rows(data, keys)
    if rows is None:
        return "unresolved"
    if len(rows) != 3:
        return "series_count"
    series = [d for _k, d, _l in rows]
    if any(d.get("kind") != "comparison" for d in series):
        return "not_comparison"
    if any(d.get("year") is None for d in series):
        return "undated"
    if not _same_point(rows):
        return "year_mismatch"
    metrics = [d.get("metric_key") for d in series]
    if not all(metrics[:2]) or metrics[0] == metrics[1]:
        return "same_metric"
    common = _flow_entities(rows)
    forecast = [_forecast_by_label(d, labels) for _k, d, labels in rows]
    if any(len({f[lab] for f in forecast}) != 1 for lab in common):
        return "mixed_forecast"                     # an actual value against a forecast
    if any(len(set(labels)) != len(labels) for _k, _d, labels in rows):
        return "duplicate_entity"
    if len(common) < BUBBLE_POINTS[0]:
        return "too_few_common"
    if len(common) > BUBBLE_POINTS[1]:
        return "too_many"
    columns = []
    for _key, d, labels in rows:
        at = dict(zip(labels, d["values"]))
        columns.append([float(at[lab]) for lab in common])
    x, y, size = columns
    if len(set(x)) < 2 or len(set(y)) < 2:
        return "no_spread"
    if _proportional(x, y):
        return "same_metric"
    # the size: a third measure, a positive amount
    if not metrics[2] or metrics[2] in metrics[:2]:
        return "same_metric"
    if _size_unfit(rows[2]):
        return "not_additive"
    if any(v <= 0 for v in size):
        return "non_positive_size"                  # a circle has no negative area
    if len(set(size)) < 2:
        return "no_spread"
    if _same_measure(x, size) or _same_measure(y, size):
        return "same_metric"                        # the area would repeat an axis
    return None


# ----------------------------------------------------------------------
# rank: the order of the entities over time
# ----------------------------------------------------------------------

_RANK_METRIC = re.compile(r"順位|ランキング|ランク|(?<![a-z])rank")


# 1位 would be the worst: defects, costs, delays
_LOWER_IS_BETTER = re.compile(r"不良|欠陥|故障|事故|離職|失業|赤字|損失|負債|コスト|費用|原価|納期|リードタイム|待ち時間"
                              r"|所要時間|遅延|排出|誤差|エラー"
                              r"|(?<![a-z])(?:defects?|failures?|accidents?|attrition|churn|unemployment|deficits?"
                              r"|loss(?:es)?|debts?|liabilit(?:y|ies)|costs?|expenses?|lead times?|wait(?:ing)? times?"
                              r"|delays?|emissions?|errors?|downtime|latency)(?![a-z])")


def rank_by_size(values: List[float]) -> List[int]:
    """The rank of each value among the others, the largest first; equal
    values share the better rank (1, 1, 3). Values are compared at 4
    decimals — the most a chart prints — so two values that print the
    same never get two ranks."""
    shown = [round(float(v), RANK_DECIMALS_MAX) for v in values]
    return [1 + sum(1 for other in shown if other > v) for v in shown]


def rank_decimals(columns: List[List[float]]) -> int:
    """The decimals a rank chart prints its values with: as the data is
    written (at most 2), and more (at most 4) where two values of one
    period with different ranks would otherwise print the same."""
    d = donut_decimals([v for column in columns for v in column])
    while d < RANK_DECIMALS_MAX and any(
            len({f"{v:.{d}f}" for v in column}) < len({round(float(v), RANK_DECIMALS_MAX) for v in column})
            for column in columns):
        d += 1
    return d


def _period_values(rows) -> List[Dict[int, float]]:
    """Per series {period index: value} of its numeric points."""
    out = []
    for _key, d, labels in rows:
        pts: Dict[int, float] = {}
        for label, v in zip(labels, d["values"]):
            parsed = parse_period_label(label)
            if parsed is not None and _num(v):
                pts[parsed[1]] = float(v)
        out.append(pts)
    return out


@_total
def gate_rank(data: Any, keys: Any) -> Optional[str]:
    """3-8 time series of one metric and unit, one entity each, with a
    value in every one of 3-24 periods, whose order by size changes at
    least once: None, else the first failing condition."""
    rows = _rows(data, keys)
    if rows is None:
        return "unresolved"
    if not RANK_SERIES[0] <= len(rows) <= RANK_SERIES[1]:
        return "series_count"
    code = _ridge_rows(rows, strict=True)
    if code:
        return code
    if any(is_aggregate_label(d.get("entity")) for _k, d, _l in rows):
        return "aggregate_row"                      # a total is always first
    # values that are ranks already: the smallest is the best, not the last
    if any(_norm(d.get("unit")).endswith("位") or _RANK_METRIC.search(_norm(d.get("metric_key")))
           for _k, d, _l in rows):
        return "already_rank"
    if any(_LOWER_IS_BETTER.search(_norm(split_metric_key(d.get("metric_key"))[0]))
           or _LOWER_IS_BETTER.search(_bare_name(d)) for _k, d, _l in rows):
        return "lower_is_better"                    # the largest would be 1位
    t = _Time(rows)
    axis = t.axis()
    if len(axis) > RANK_PERIODS[1]:
        return "axis_too_long"
    values = _period_values(rows)
    if any(i not in pts for pts in values for i in axis):
        return "has_gap"                            # a rank needs everybody's value
    if len({tuple(rank_by_size([pts[i] for pts in values])) for i in axis}) == 1:
        return "no_rank_change"                     # a line chart says more
    return None


# ----------------------------------------------------------------------
# area: one entity's breakdown over time (stacked)
# ----------------------------------------------------------------------

# never redrawn as a stacked bar: what must not be stacked for a flow, a
# stack with a part missing in some period (it would read as a fall) and
# the parts of different entities
_AREA_NO_STACK = _FLOW_NO_STACK + ("has_gap", "entity_mixed")


def _area_rows(data: Any, keys: Any):
    """The rows of an area panel, each series named without its entity
    (the part names are read off the names, as for a flow)."""
    rows = _rows(data, keys)
    if rows is None:
        return None
    out = []
    for key, d, labels in rows:
        name, entity = str(d.get("name") or ""), str(d.get("entity") or "")
        if entity and name.startswith(entity):
            d = dict(d, name=name[len(entity):].strip())
        out.append((key, d, labels))
    return out


def _area_reported(data: Any, rows) -> Dict[int, Tuple[float, float]]:
    """{period index: (the total the sources report for the entity, in
    the parts' unit; the slack of a total written in a coarser unit)} —
    the time series of the same entity, metric, base unit and
    granularity without the parts' qualifier ({} when there is none)."""
    code, whole, _names, _seg = _flow_split(rows)
    if code:
        return {}
    first = rows[0][1]
    keys = {k for k, _d, _l in rows}
    grans = {parse_period_label(lab)[0] for _k, d, labels in rows
             for lab, v in zip(labels, d["values"]) if _num(v) and parse_period_label(lab)}
    for key in _series_keys(data):
        d = data[key]
        if (key in keys or d.get("kind") != "time" or d.get("metric_key") != whole
                or str(d.get("entity") or "") != str(first.get("entity") or "")
                or str(d.get("base_unit") or "") != str(first.get("base_unit") or "")):
            continue
        ratio = 1.0
        if d.get("unit") != first.get("unit"):
            ratio = _unit_factor(d.get("unit")) / _unit_factor(first.get("unit"))
        out = {}
        for lab, v in zip(_rows(data, [key])[0][2], d["values"]):
            parsed = parse_period_label(lab)
            if parsed is not None and {parsed[0]} == grans and _num(v):
                out[parsed[1]] = (float(v) * ratio,
                                  0.0 if ratio == 1.0 else 0.5 * 10 ** -donut_decimals([v]) * ratio)
        if out:
            return out
    return {}


def _area_total_code(data: Any, rows) -> Optional[str]:
    """'no_total' / 'exceeds_total' over the periods every part has."""
    try:
        code, _whole, _names, by_segment = _flow_split(rows)
        if code:
            return code
        values = _period_values(rows)
        common = sorted(set(values[0]).intersection(*values[1:]))
        reported = _area_reported(data, rows)
        if by_segment and any(i not in reported for i in common):
            return "no_total"                       # nothing shows these names are parts of one whole
        for i in common:
            total, slack = reported.get(i, (None, 0.0))
            if total is not None and sum(pts[i] for pts in values) > total * (1 + FLOW_TOTAL_TOL) + slack + 1e-9:
                return "exceeds_total"
        return None
    except Exception:
        return "unresolved"


def area_part_names(data: Any, keys: Any) -> Tuple[str, List[str]]:
    """(the entity and the metric the parts are parts of, each series'
    part name) in the sources' spelling — ('A社 売上高', ['国内', '北米']);
    ('', []) when the series are not one breakdown."""
    try:
        rows = _area_rows(data, keys)
        metric, names = _part_names(rows)
        if not names:
            return "", []
        return f"{rows[0][1].get('entity') or ''} {metric}".strip(), names
    except Exception:
        return "", []


def area_reported_totals(data: Any, keys: Any) -> Dict[str, float]:
    """{period label: the total the sources report for the entity, in
    the parts' unit} ({} when the data has none). Never drawn: a check
    only."""
    try:
        rows = _rows(data, keys)
        gran = _Time(rows).gran
        return {_label_of(gran, i): total for i, (total, _slack) in _area_reported(data, rows).items()}
    except Exception:
        return {}


@_total
def gate_area(data: Any, keys: Any) -> Optional[str]:
    """2-6 time series of ONE entity that are the parts of one published
    breakdown (same metric and unit; an amount that adds up; regions or
    segments that do not overlap), every part with a value in every one
    of 3-24 periods, all parts of a period from one source: None, else
    the first failing condition. A breakdown by segment also needs the
    reported total of every period."""
    rows = _rows(data, keys)
    if rows is None:
        return "unresolved"
    if not AREA_PARTS[0] <= len(rows) <= AREA_PARTS[1]:
        return "series_count"
    t = _Time(rows)
    if not t.ok:
        return "not_time"
    if len(t.grans) != 1:
        return "mixed_gran"
    # (a total as the subject — 国内, 世界 — is what such a chart is about)
    if len({str(d.get("entity") or "") for _k, d, _l in rows}) != 1:
        return "entity_mixed"
    code = _flow_split(rows)[0]
    if code:
        return code
    if len({(str(d.get("unit") or ""), str(d.get("base_unit") or "")) for _k, d, _l in rows}) != 1:
        return "unit_mixed"
    first = rows[0][1]
    if str(first.get("unit") or "").strip() in ("%", "％") or first.get("base_unit") == "%":
        return "unit_percent"
    if _not_additive(_area_rows(data, keys)):
        return "not_additive"
    if len(t.periods()) < AREA_PERIODS[0]:
        return "too_few_periods"
    try:
        axis = t.axis()
    except ValueError:
        return "axis_too_long"
    if len(axis) > AREA_PERIODS[1]:
        return "axis_too_long"
    values = _period_values(rows)
    if any(i not in pts for pts in values for i in axis):
        return "has_gap"                            # no gap is bridged or read as 0
    if t.fiscal_mixed():
        return "fiscal_mixed"
    if any(pts[i] < 0 for pts in values for i in axis):
        return "negative"
    if any(all(pts[i] == 0 for i in axis) for pts in values):
        return "empty_part"
    sources: List[Dict[int, Any]] = []
    for _key, d, labels in rows:
        n = len(labels)
        basis = (d.get("basis") if isinstance(d.get("basis"), list) else []) + [None] * n
        srcs = (d.get("sources") if isinstance(d.get("sources"), list) else []) + [None] * n
        at = {parse_period_label(lab)[1]: j for j, (lab, v) in enumerate(zip(labels, d["values"])) if _num(v)}
        if any(basis[at[i]] in _FLOW_NOT_REPORTED for i in axis):
            return "derived_values"                 # no source states these cells
        sources.append({i: srcs[at[i]] for i in axis})
    if any(isinstance(col[i], dict) and col[i].get("forecast") for col in sources for i in axis):
        return "forecast"
    for i in axis:
        ids = {_source_id(col[i]) for col in sources}
        if "" in ids:
            return "no_source"
        if len(ids) != 1:
            return "multi_source_period"            # a period pieced together from several breakdowns
    return _area_total_code(data, rows)


# ----------------------------------------------------------------------
# spread: what different sources say about the same number
# ----------------------------------------------------------------------

def _host(url: Any) -> str:
    m = re.match(r"^[a-z]+://([^/]+)", str(url or ""), re.I)
    return m.group(1).lower().removeprefix("www.") if m else ""


def canonical_url(url: Any) -> str:
    """One spelling per page, to tell sources apart: scheme and host in
    lower case, no fragment, no trailing slash, no tracking parameters,
    the query sorted (as the researcher's duplicate detection does).
    '' for no URL; a text that is no URL comes back stripped."""
    text = str(url or "").strip()
    if not text:
        return ""
    try:
        parts = urlsplit(text)
        if not parts.netloc:
            return text.split("#", 1)[0].rstrip("/")
        query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
                 if not k.lower().startswith(("utm_", "fbclid", "gclid"))]
        return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"),
                           urlencode(sorted(query)), ""))
    except Exception:
        return text


def spread_source_id(src: Any) -> str:
    """Who says it: the page (its canonical URL — two pieces of evidence
    from one page are one source), else the evidence, else the title
    ('' when the value has no source)."""
    if not isinstance(src, dict):
        return ""
    url = canonical_url(src.get("url"))
    if url:
        return url
    if src.get("evidence_id"):
        return str(src["evidence_id"])
    title = str(src.get("title") or "").strip()
    return f"|{title}" if title else ""


def _relative_range(values: List[float]) -> float:
    top = max(abs(v) for v in values)
    return (max(values) - min(values)) / top if top else 0.0


def spread_layout(data: Any, key: Any) -> Tuple[Optional[str], Dict[str, Any]]:
    """(code, layout) of the dot plot of ONE series: per row (an entity
    of a comparison, a period of a time series) the value each source
    states for exactly that item — the value the catalog chose and the
    alternatives the data layer kept, already in the series' unit. A
    source is in a row once; a value the program worked out (導出 / 推定)
    or without a source is no dot.

    layout: {row_kind, labels, sources (ids, the source of most rows
    first), rows ([{source id: dot}] per label; dot = {value, basis,
    src, chosen, fiscal_differs}), more_rows / single_rows (rows with a
    value that are not drawn), left_values (values that are no number),
    fiscal_mixed (a row drawn sets a fiscal-year value beside a
    calendar-year one: the data layer marks such an alternative
    ``fiscal_differs``)}."""
    rows = _rows(data, [key]) if isinstance(key, str) else None
    if rows is None:
        return "unresolved", {}
    _key, d, labels = rows[0]
    kind = d.get("kind")
    n = len(labels)
    order = list(range(n))
    if kind == "time":
        parsed = [parse_period_label(lab) for lab in labels]
        if any(p is None for p in parsed):
            return "not_time", {}
        if len({p[0] for p in parsed}) > 1:
            return "mixed_gran", {}
        order.sort(key=lambda i: parsed[i][1])
    elif kind != "comparison":
        return "unknown_kind", {}
    elif len(set(labels)) != n:
        return "duplicate_entity", {}
    if not str(d.get("unit") or "").strip():
        return "unit_unknown", {}

    def column(name: str) -> List[Any]:
        return (d.get(name) if isinstance(d.get(name), list) else []) + [None] * n
    basis, sources, others = column("basis"), column("sources"), column("alternatives")
    table: List[Tuple[Any, Dict[str, Dict[str, Any]]]] = []
    left_values = 0
    for i in order:
        stated = [(d["values"][i], basis[i], sources[i], True, False)]
        stated += [(a.get("value"), a.get("basis"), a.get("source"), False, a.get("fiscal_differs") is True)
                   for a in (others[i] if isinstance(others[i], list) else []) if isinstance(a, dict)]
        dots: Dict[str, Dict[str, Any]] = {}
        for v, tag, src, chosen, differs in stated:
            sid = spread_source_id(src)
            if not sid or sid in dots or tag in _FLOW_NOT_REPORTED:
                continue
            if not _num(v):
                left_values += v is not None
                continue
            dots[sid] = {"value": float(v), "basis": tag, "src": src, "chosen": chosen,
                         "fiscal_differs": differs}
        if dots:
            table.append((labels[i], dots))
    multi = [r for r, (_lab, dots) in enumerate(table) if len(dots) >= 2]
    if not multi:
        return "no_spread_rows", {}
    # too many rows: those with the most sources, then the widest apart
    keep = sorted(multi, key=lambda r: (-len(table[r][1]),
                                        -_relative_range([x["value"] for x in table[r][1].values()]), r))
    keep = set(keep[:SPREAD_ROWS[1]])
    ids: List[str] = []
    for r in sorted(keep):
        ids += [sid for sid in table[r][1] if sid not in ids]
    if len(ids) > SPREAD_SOURCES[1]:
        return "too_many_sources", {}
    # a row only one of these sources has a value for is drawn too, when
    # the whole series fits
    single = [r for r in range(len(table)) if r not in multi]
    if len(table) <= SPREAD_ROWS[1]:
        keep |= {r for r in single if set(table[r][1]) <= set(ids)}
    drawn = sorted(keep)
    if sum(len(table[r][1]) for r in drawn) < SPREAD_MIN_DOTS:
        return "too_few_points", {}
    covered = {sid: sum(1 for r in drawn if sid in table[r][1]) for sid in ids}
    ids.sort(key=lambda sid: -covered[sid])         # (stable: ties keep the first appearance)
    return None, {"row_kind": "period" if kind == "time" else "entity",
                  "labels": [table[r][0] for r in drawn], "sources": ids,
                  "rows": [table[r][1] for r in drawn],
                  "more_rows": len(multi) - len(keep.intersection(multi)),
                  "single_rows": len(single) - len(keep.intersection(single)),
                  "left_values": left_values,
                  "fiscal_mixed": any(len({dot["fiscal_differs"] for dot in table[r][1].values()}) > 1
                                      for r in drawn)}


def spread_source_names(layout: Dict[str, Any]) -> List[str]:
    """A short name per source of a layout, in its order: the title of
    the page when it is short, else its host; no two alike. Sources
    that share a title are told apart by their host — 「年報（a.example）」;
    a counter — 「年報 (2)」 — only where the host is the same or unknown."""
    named: List[Tuple[str, str]] = []
    for k, sid in enumerate(layout["sources"], 1):
        src = next(dots[sid]["src"] for dots in layout["rows"] if sid in dots)
        title, host = " ".join(str(src.get("title") or "").split()), _host(src.get("url"))
        if not 0 < len(title) <= SPREAD_NAME_MAX:
            title = host or (title[:SPREAD_NAME_MAX - 1] + "…" if title else f"出典{k}")
        named.append((title, host))
    names: List[str] = []
    for title, host in named:
        base = title
        # (a title that is the host already says so)
        if host and host != title and [t for t, _h in named].count(title) > 1 and named.count((title, host)) == 1:
            base = f"{title}（{host}）"
        name, n = base, 2
        while name in names:
            name = f"{base} ({n})"
            n += 1
        names.append(name)
    return names


@_total
def gate_spread(data: Any, keys: Any) -> Optional[str]:
    """ONE series (a comparison: rows = entities; a time series: rows =
    periods) with a unit, where 2-6 sources (pages: see spread_source_id)
    state a value for the same item in at least one row, 3 values or
    more in all: None, else the first failing condition. Nothing is asked of the values' sign or
    size, and a total is a row like any other (a market total is what
    forecasts are about)."""
    rows = _rows(data, keys)
    if rows is None:
        return "unresolved"
    if len(rows) != 1:
        return "series_count"
    return spread_layout(data, rows[0][0])[0]


_GATES = {"donut": gate_donut, "slope": gate_slope, "line_period": gate_line_period,
          "ridge": gate_ridge, "scatter": gate_scatter, "heatmap": gate_heatmap, "flow": gate_flow,
          "bubble": gate_bubble, "rank": gate_rank, "area": gate_area, "spread": gate_spread}


# ----------------------------------------------------------------------
# hints and counts
# ----------------------------------------------------------------------

def ridge_groups(data: Any, keys: Any = None) -> List[List[str]]:
    """The sets of series a ridge panel may be made of (r1, r2, … in
    this order): time series of one metric, base unit, granularity and
    display unit that can each be a band (3 periods, not isolated dots)
    and pass the gate together. A series that cannot (two points among
    six-year series) is left out; it does not cost the others the form.
    A set may have more than 8 members: every 3-8 of them pass the gate,
    and a panel takes 3-8 (the gate refuses more)."""
    groups: Dict[Tuple[str, str, str, str], List[str]] = {}
    for key in _series_keys(data, keys):
        d = data[key]
        if d.get("kind") != "time" or not d.get("metric_key"):
            continue
        row = _rows(data, [key])
        t = _Time(row)
        if not t.ok or len(t.grans) != 1 or _ridge_rows(row) is not None:
            continue
        group = (str(d["metric_key"]), str(d.get("base_unit") or ""), t.gran, str(d.get("unit") or ""))
        groups.setdefault(group, []).append(key)
    out = []
    for _g, members in sorted(groups.items()):
        members = list(members)
        while len(members) >= RIDGE_SERIES[0]:
            code = _ridge_rows(_rows(data, members))
            if code != "too_sparse":
                break
            # on the common axis somebody is dots: the series with the
            # fewest periods goes (the later key on a tie)
            sizes = [sum(1 for v in data[k]["values"] if _num(v)) for k in members]
            members.pop(max(i for i, n in enumerate(sizes) if n == min(sizes)))
        if len(members) >= RIDGE_SERIES[0] and code is None:
            out.append(members)
    return out


def scatter_pairs(data: Any, keys: Any = None) -> List[Tuple[str, str]]:
    """The pairs of comparison series a scatter may be drawn from (each
    pair once, in key order; either series may be the x measure)."""
    listed = [k for k in _series_keys(data, keys) if data[k].get("kind") == "comparison"]
    return [(a, b) for i, a in enumerate(listed) for b in listed[i + 1:]
            if gate_scatter(data, [a, b]) is None]


def heatmap_groups(data: Any, keys: Any = None) -> List[List[str]]:
    """The ridge groups (see ridge_groups) whose members, 4-12 of them,
    pass the heatmap gate together."""
    out = []
    for members in ridge_groups(data, keys):
        members = [k for k in members if not is_aggregate_label(data[k].get("entity"))]
        if gate_heatmap(data, members) is None:
            out.append(members)
    return out


def flow_groups(data: Any, keys: Any = None) -> List[List[str]]:
    """The sets of comparison series a flow panel may be made of (f1,
    f2, … in this order): the parts of one breakdown — one metric, year
    and unit, by region or by segment — that pass the gate together. A
    series that is the whole or a basis (世界, 連結, 合計) is left out
    first; no other subset is tried. A series is in one set at most."""
    by_region: Dict[Tuple, List[str]] = {}
    by_segment: Dict[Tuple, List[str]] = {}
    for key in _series_keys(data, keys):
        d = data[key]
        if d.get("kind") != "comparison" or d.get("year") is None:
            continue
        base, qualifier = split_metric_key(d.get("metric_key"))
        if not base or not qualifier:
            continue                                # the reported total
        kept, scopes = _qualifier(qualifier)
        point = (base, d["year"], str(d.get("period") or ""), str(d.get("unit") or ""),
                 str(d.get("base_unit") or ""))
        if scopes and not _whole_scope(scopes):
            by_region.setdefault(point + (kept,), []).append(key)
        if kept and not _whole_segment(kept):
            by_segment.setdefault(point + (scopes,), []).append(key)
    out: List[List[str]] = []
    used: set = set()
    for groups in (by_region, by_segment):
        for _g, members in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0]))):
            members = [k for k in members if k not in used]
            if gate_flow(data, members) is None:
                out.append(members)
                used.update(members)
    return out


def bubble_sizes(data: Any, keys: Any = None,
                 pairs: Optional[List[Tuple[str, str]]] = None) -> Dict[Tuple[str, str], List[str]]:
    """{(x, y): the series that may be the bubble size of that scatter
    pair} — only the pairs (see scatter_pairs) that have one."""
    listed = [k for k in _series_keys(data, keys) if data[k].get("kind") == "comparison"]
    sizes = [k for k in listed if not _size_unfit(_rows(data, [k])[0])]
    out: Dict[Tuple[str, str], List[str]] = {}
    for a, b in (scatter_pairs(data, listed) if pairs is None else pairs):
        fit = [k for k in sizes if k not in (a, b) and gate_bubble(data, [a, b, k]) is None]
        if fit:
            out[(a, b)] = fit
    return out


def rank_groups(data: Any, keys: Any = None) -> List[List[str]]:
    """The ridge groups (see ridge_groups) whose members, 3-8 of them,
    pass the rank gate together."""
    out = []
    for members in ridge_groups(data, keys):
        members = [k for k in members if not is_aggregate_label(data[k].get("entity"))]
        if gate_rank(data, members) is None:
            out.append(members)
    return out


def area_groups(data: Any, keys: Any = None) -> List[List[str]]:
    """The sets of time series an area panel may be made of (a1, a2, …
    in this order): the parts of one entity's breakdown — one metric,
    granularity and unit, by region or by segment — that pass the gate
    together. Built as flow_groups: a series that is the whole or a
    basis is left out first, no other subset is tried, and a series is
    in one set at most."""
    by_region: Dict[Tuple, List[str]] = {}
    by_segment: Dict[Tuple, List[str]] = {}
    for key in _series_keys(data, keys):
        d = data[key]
        if d.get("kind") != "time":
            continue
        base, qualifier = split_metric_key(d.get("metric_key"))
        t = _Time(_rows(data, [key]))
        if not base or not qualifier or not t.ok or len(t.grans) != 1:
            continue
        kept, scopes = _qualifier(qualifier)
        point = (str(d.get("entity") or ""), base, t.gran, str(d.get("unit") or ""),
                 str(d.get("base_unit") or ""))
        if scopes and not _whole_scope(scopes):
            by_region.setdefault(point + (kept,), []).append(key)
        if kept and not _whole_segment(kept):
            by_segment.setdefault(point + (scopes,), []).append(key)
    out: List[List[str]] = []
    used: set = set()
    for groups in (by_region, by_segment):
        for _g, members in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0]))):
            members = [k for k in members if k not in used]
            if gate_area(data, members) is None:
                out.append(members)
                used.update(members)
    return out


def spread_series(data: Any, keys: Any = None) -> List[str]:
    """The series a spread panel may be drawn from: several sources
    state a value for the same item of it (see gate_spread)."""
    return [key for key in _series_keys(data, keys) if gate_spread(data, [key]) is None]


def drawable_forms(data: Any, keys: Any = None) -> Dict[str, Dict[str, Any]]:
    """{series key: {"forms": [...], "ridge_group": "r1", "scatter_with":
    [keys], "bubble_size": [keys], "flow_group": "f1", "area_group":
    "a1"}} — a hint for the
    prompt (which forms a series fits); validation never reads it.
    ``keys`` limits the hints (the ridge groups, the scatter partners,
    the bubble sizes, the flow groups, the area groups) to those series. A ``ridge_group``
    whose series list 'heatmap' (or 'rank') is also the set a heatmap (a
    rank chart) is made of; the series of one ``flow_group`` are the
    parts of one breakdown, those of one ``area_group`` the parts of one
    entity's breakdown over time; ``bubble_size`` names the series that may be
    the circle's area for at least one of the series' scatter pairs."""
    listed = _series_keys(data, keys)
    area_of = {key: f"a{n}" for n, members in enumerate(area_groups(data, listed), 1) for key in members}
    in_spread = set(spread_series(data, listed))
    groups = ridge_groups(data, listed)
    group_of = {key: f"r{n}" for n, members in enumerate(groups, 1) for key in members}
    in_heatmap = {key for members in heatmap_groups(data, listed) for key in members}
    in_rank = {key for members in rank_groups(data, listed) for key in members}
    flow_of = {key: f"f{n}" for n, members in enumerate(flow_groups(data, listed), 1) for key in members}
    partners: Dict[str, List[str]] = {}
    pairs = scatter_pairs(data, listed)
    for a, b in pairs:
        partners.setdefault(a, []).append(b)
        partners.setdefault(b, []).append(a)
    sizes: Dict[str, List[str]] = {}
    for pair, fit in bubble_sizes(data, listed, pairs).items():
        for key in pair:
            sizes.setdefault(key, [])
            sizes[key] += [k for k in fit if k not in sizes[key]]
    out: Dict[str, Dict[str, Any]] = {}
    for key in listed:
        d = data[key]
        points = sum(1 for v in d["values"] if _num(v))
        forms: List[str] = []
        # bars from 2 points on: two series over two labels are a valid
        # grouped bar (a single series under 3 items is refused later)
        if d.get("kind") == "time":
            t = _Time(_rows(data, [key]))
            if t.ok and t.grans == {"annual"} and points >= 3:
                forms.append("line_xy")
            elif gate_line_period(data, [key]) is None:
                forms.append("line_period")
            if gate_slope(data, [key]) is None:
                forms.append("slope")
            if points >= 2:
                forms.append("bar")
            if key in group_of:
                forms.append("ridge")
            if key in in_heatmap:
                forms.append("heatmap")
            if key in in_rank:
                forms.append("rank")
            if key in area_of:
                forms.append("area")
        elif d.get("kind") == "comparison" and points >= 2:
            forms += ["bar", "hbar"]
            if gate_donut(data, [key]) is None:
                forms.append("donut")
            if key in partners:
                forms.append("scatter")
            if key in sizes:
                forms.append("bubble")
            if key in flow_of:
                forms.append("flow")
        if key in in_spread:
            forms.append("spread")
        if points >= 2:
            forms += ["stacked_bar", "stacked_hbar"]
        out[key] = {"forms": forms}
        if key in group_of:
            out[key]["ridge_group"] = group_of[key]
        if key in partners:
            out[key]["scatter_with"] = partners[key][:SCATTER_PARTNERS_MAX]
        if key in sizes:
            out[key]["bubble_size"] = sizes[key][:BUBBLE_SIZES_MAX]
        if key in flow_of:
            out[key]["flow_group"] = flow_of[key]
        if key in area_of:
            out[key]["area_group"] = area_of[key]
    return out


def candidate_counts(data: Any) -> Dict[str, int]:
    """How many series (ridge, heatmap, rank: sets of series, see
    ridge_groups; scatter: pairs of series; bubble: scatter pairs that
    have a size series; flow: breakdowns, see flow_groups; area: one
    entity's breakdowns over time, see area_groups; spread: series with
    a row several sources state) of a chapter fit each new form."""
    counts = dict.fromkeys(("donut", "slope", "line_period", "ridge", "scatter", "heatmap", "flow",
                            "bubble", "rank", "area", "spread"), 0)
    for key in _series_keys(data):
        kind = data[key].get("kind")
        if kind == "comparison":
            counts["donut"] += gate_donut(data, [key]) is None
        elif kind == "time":
            counts["slope"] += gate_slope(data, [key]) is None
            counts["line_period"] += gate_line_period(data, [key]) is None
    counts["ridge"] = len(ridge_groups(data))
    pairs = scatter_pairs(data)
    counts["scatter"] = len(pairs)
    counts["bubble"] = len(bubble_sizes(data, pairs=pairs))
    counts["rank"] = len(rank_groups(data))
    counts["heatmap"] = len(heatmap_groups(data))
    counts["flow"] = len(flow_groups(data))
    counts["area"] = len(area_groups(data))
    counts["spread"] = len(spread_series(data))
    return counts


# ----------------------------------------------------------------------
# the final form of a panel
# ----------------------------------------------------------------------

def _line_fallback(data: Any, keys: Any, min_periods: int = 0) -> Optional[str]:
    """The line form these series can be drawn in instead (None: none)."""
    t = _Time(_rows(data, keys))
    if not t.ok or len(t.grans) != 1 or len(t.periods()) < min_periods:
        return None
    if t.gran == "annual":
        return "line_xy"
    return "line_period" if gate_line_period(data, keys) is None else None


def _emphasis_changes_rank(data: Any, keys: Any, emphasis: Any) -> bool:
    """The emphasised series is above another series in one period and
    below it in another: the overtaking is what the panel shows."""
    rows = _rows(data, keys)
    if rows is None or emphasis not in keys:
        return False
    at = [{label: v for label, v in zip(labels, d["values"]) if _num(v)} for _k, d, labels in rows]
    mine = at[list(keys).index(emphasis)]
    for i, other in enumerate(at):
        if keys[i] == emphasis:
            continue
        signs = {(mine[p] > other[p]) - (mine[p] < other[p]) for p in mine if p in other}
        if {1, -1} <= signs:
            return True
    return False


def _stackable(data: Any, keys: Any) -> bool:
    """The series can be a stacked bar as they are: 2-4 of them over one
    label array, in one unit, without a negative value."""
    rows = _rows(data, keys)
    return (rows is not None and 2 <= len(rows) <= 4
            and all(labels == rows[0][2] for _k, _d, labels in rows)
            and len({str(d.get("unit") or "") for _k, d, _l in rows}) == 1
            and all(any(_num(v) for v in d["values"]) for _k, d, _l in rows)
            and not any(_num(v) and v < 0 for _k, d, _l in rows for v in d["values"]))


def _choose(requested: Any, keys: Any, data: Any, has_highlight: bool,
            text: str, emphasis: Any = None) -> Tuple[Any, Optional[str], Optional[str]]:
    keep = (requested, None, None)
    if _rows(data, keys) is None:
        return keep
    if requested in _GATES:
        code = _GATES[requested](data, keys)
        if code is None:
            return keep
        if requested == "donut":
            return "hbar", f"donut_unfit:{code}", None
        if requested == "flow":
            if _stackable(data, keys):
                # whatever failed first: a total stacked on its own parts is no fallback
                stop = code if code in _FLOW_NO_STACK else _flow_no_stack(_rows(data, keys))
                if stop:
                    return requested, None, stop
                return "stacked_hbar", f"flow_unfit:{code}", None
            return requested, None, code
        if requested == "area":
            rows = _rows(data, keys)
            # a stack of parts that are not the parts of one whole, or
            # with a hole in it, would mislead as bars just the same
            if (_stackable(data, keys) and code not in _AREA_NO_STACK
                    and _area_total_code(data, rows) is None):
                stop = _flow_no_stack(rows)
                if stop is None:
                    return "stacked_bar", f"area_unfit:{code}", None
                if stop == "not_additive" and code == "unit_percent":
                    return requested, None, stop    # rates in %: bars would add them up just the same
            return requested, None, code
        if requested == "spread":
            return requested, None, code            # no other form shows the sources apart
        if requested == "bubble":
            # without its size the pair is still an honest scatter
            if len(keys) in (2, 3) and gate_scatter(data, list(keys[:2])) is None:
                return "scatter", f"bubble_unfit:{code}", None
            return requested, None, code
        line = None
        if requested == "slope":
            line = _line_fallback(data, keys, min_periods=3)
        elif requested == "line_period" and code == "annual_labels":
            line = "line_xy"
        elif requested == "ridge" and code == "series_count" and len(keys) < RIDGE_SERIES[0]:
            line = _line_fallback(data, keys)
        elif requested == "ridge" and code == "series_count" and gate_heatmap(data, keys) is None:
            return "heatmap", "many_series", None   # 9-12 bands: a grid instead
        elif requested == "heatmap" and code == "series_count" and len(keys) < HEATMAP_ROWS[0]:
            if len(keys) < RIDGE_SERIES[0]:
                line = _line_fallback(data, keys)
            elif gate_ridge(data, keys) is None:
                return "ridge", "heatmap_unfit:series_count", None
        elif requested == "rank" and len(keys) <= RANK_SERIES[1]:
            line = _line_fallback(data, keys, min_periods=3)
        if line:
            return line, f"{requested}_unfit:{code}", None
        return requested, None, code
    if requested == "line_xy":
        # more than 8 lines cannot be drawn, whatever the panel is about
        if len(keys) > RIDGE_SERIES[1] and gate_heatmap(data, keys) is None:
            return "heatmap", "many_series", None
        if gate_slope(data, keys) is None:
            return "slope", "two_periods", None
        if (len(keys) >= RIDGE_AUTO_MIN and gate_ridge(data, keys, strict=True) is None
                and not _CROSSING.search(unicodedata.normalize("NFKC", str(text or "")))
                and not _emphasis_changes_rank(data, keys, emphasis)):
            return "ridge", "many_series", None
        if gate_line_period(data, keys) is None:
            return "line_period", "subyear_labels", None
    elif requested in ("bar", "hbar", "stacked_bar", "stacked_hbar"):
        # a breakdown table stacked into bars: entity x part as bands
        if (requested.startswith("stacked") and len(keys) >= FLOW_AUTO_MIN and gate_flow(data, keys) is None
                and len(_flow_entities(_rows(data, keys))) >= FLOW_AUTO_MIN):
            return "flow", "breakdown_table", None
        # one entity's breakdown over enough periods: the stack as an area
        if (requested.startswith("stacked") and gate_area(data, keys) is None
                and len(_Time(_rows(data, keys)).periods()) >= AREA_AUTO_MIN):
            return "area", "breakdown_over_time", None
        # two measures in two units have no common bar axis (rejected
        # before): where each entity stands on both
        if (len(keys) == 2 and len({str(data[k].get("unit") or "") for k in keys}) == 2
                and gate_scatter(data, keys) is None):
            return "scatter", "two_measures", None
        # a ring nobody asked for needs the source's own sign of one whole
        if (requested != "stacked_bar" and len(keys) == 1 and not has_highlight
                and gate_donut(data, keys, strict=True) is None):
            return "donut", "composition_100", None
    return keep


def choose_form(requested: Any, keys: Any, data: Any, has_highlight: bool = False,
                text: str = "", emphasis: Any = None) -> Tuple[Any, Optional[str], Optional[str]]:
    """(final form, why it replaces the requested one, failing gate code).

    A new form whose gate fails falls back to the form that still shows
    the data (donut → hbar, slope / ridge / heatmap → a line, a heatmap
    of 3 series → ridge, a flow → stacked_hbar where the series can be
    stacked as they are and are the parts of one whole, a bubble → the
    scatter of its first two series, a rank chart → a line, an area →
    stacked_bar under the conditions of a flow and without a gap) or,
    when there is none (always so for a scatter and a spread), fails
    with the gate's code. An old form is replaced only
    where the data has the new form's exact shape; bars of two measures
    in two units become a scatter, 9-12 lines or bands a heatmap, and a
    stacked bar over a breakdown of at least 3 entities x 3 parts a
    flow, a stacked bar over one entity's breakdown of at least 4
    periods an area. Unresolved keys and unknown
    forms come back unchanged (resolve / validate report those).

    ``text`` (title, caption and judgment) and ``emphasis`` (the key of
    the emphasised series) keep a many-series line as it is when the
    panel is about lines crossing: a crossing word, or the emphasised
    series changing rank with another in the data."""
    try:
        return _choose(requested, keys, data, bool(has_highlight), text, emphasis)
    except Exception:                               # malformed data: never the gate's problem
        return requested, None, None
