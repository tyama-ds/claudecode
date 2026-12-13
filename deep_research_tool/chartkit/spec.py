"""
Spec layer: the LLM's chart specification (panels.json) — prompt,
parsing, resolution against the data and validation.

A panel: {id, form, title, labels_ref, series[{name, values_ref, role}],
highlight?, unit?, y_max?, height?, caption, judgment}. The LLM never
writes values; ``resolve`` fills ``labels`` / ``values`` / ``basis`` from
the data by key, and ``validate`` refuses anything that does not line up.
"""

from __future__ import annotations

import json
import math
import re
from statistics import mean, pstdev
from typing import Any, Dict, List, Optional, Tuple

from . import forms as stage1
from .data_layer import _CURRENCY_WORDS, canon, entity_base_key, parse_unit
from .forms import NEW_FORMS, STAGE1_FORMS, STAGE2_FORMS, STAGE3_FORMS, STAGE4_FORMS, STAGE5_FORMS

FORMS = ("bar", "hbar", "stacked_bar", "stacked_hbar", "line_xy")
# the forms each chart style may draw. classic (the v1.5 look) is frozen at
# the five above; new forms are added to enhanced only, so the two lists
# (and the prompts / validation that read them) can part from here on
FORMS_BY_STYLE = {"classic": FORMS, "enhanced": FORMS + NEW_FORMS}


def forms_for(style: Optional[str], new_forms: bool = False) -> Tuple[str, ...]:
    """The forms a style may draw (an unknown or missing style: classic).
    A style's new forms count only when ``new_forms`` is on; without it
    every style draws the five."""
    return FORMS_BY_STYLE.get(str(style or "classic"), FORMS) if new_forms else FORMS
ROLES = ("emphasis", "context", "context2", "part")
MAX_SERIES = 8
MIN_CV = 0.01
MIN_LINE_POINTS = 3          # a line_xy panel needs this many distinct x positions
MIN_BAR_CATEGORIES = 3       # a single-series bar / hbar needs this many values


class SpecError(ValueError):
    """A panel that does not line up with the data."""


# ----------------------------------------------------------------------
# prompt
# ----------------------------------------------------------------------

STYLE_GUIDE_JA = """あなたは比較判断用チャートの設計者です。与えられたデータカタログから、人が比較・判断しやすい
チャート構成を JSON 配列で出力します。
1. 数値は書かない。系列は values_ref でカタログのキー（例: ts3, cmp7）をそのまま参照する。計算・換算・推定は禁止。
   labels_ref もカタログに書かれたものをそのまま使う。1 パネル内の系列は同じ labels_ref を持つものだけを組み合わせる。
2. form は bar / hbar / stacked_bar / stacked_hbar / line_xy から選ぶ。選択基準:
   量の比較=bar、項目が多い比較（6 以上）=hbar、構成比=stacked_hbar、時系列の推計比較=line_xy、能力と実績=stacked_bar。
3. 1 パネル=1 つの問い。パネルは最大 {max_panels}、系列は最大 8、二軸は禁止。単位の違う系列を 1 パネルに混ぜない。
   情報量のないパネル（値が 1 つだけ、全部同じ値、3 時点未満の折れ線、3 項目未満の単一系列の棒、章の論点と無関係）は
   作らない。何も作れなければ [] を返す。
4. 強調する系列は 1 つだけ role="emphasis"、残りは "context" または "context2"。構成比は "part"。
   単一系列で特定の項目だけ目立たせたい場合は highlight にそのラベルを列挙する。
5. caption には出所と確度（公表/換算/導出/推定/二次）を必ず書く（カタログの basis と sources を使う）。
   judgment には「このグラフで何を見るべきか」を 1 文で書く。title には単位を括弧で含める。
6. 出力はスキーマに従う JSON 配列のみ。説明文やコードフェンスを付けない。

スキーマ:
[{"id": "[a-z0-9_]+", "form": "bar|hbar|stacked_bar|stacked_hbar|line_xy", "title": "…（単位）",
  "labels_ref": "カタログの labels_ref", "series": [{"name": "表示名", "values_ref": "カタログの values_ref", "role": "emphasis|context|context2|part"}],
  "highlight": ["ラベル"], "unit": "単位", "y_max": 数値, "caption": "出所と確度", "judgment": "見るべき点を 1 文"}]
"""

STYLE_GUIDE_EN = """You design charts for comparison and judgment. From the data catalog, output a JSON array of panels.
1. Never write numbers: series reference catalog keys through values_ref (e.g. ts3, cmp7); labels_ref must be the catalog's. Only combine series that share one labels_ref in a panel.
2. form is one of bar / hbar / stacked_bar / stacked_hbar / line_xy (quantity comparison=bar, many items=hbar, composition=stacked_hbar, time series of estimates=line_xy, capacity vs actual=stacked_bar).
3. One panel = one question. At most {max_panels} panels, at most 8 series, no dual axes, never mix units in one panel. Skip uninformative panels (single value, flat values, a line with fewer than 3 points, a single-series bar with fewer than 3 categories, unrelated to the chapter). Return [] if nothing is worth plotting.
4. Exactly one role="emphasis" series at most; others "context" / "context2"; composition parts are "part". Use highlight for single-series bars.
5. caption states sources and certainty (公表/換算/導出/推定/二次 from the catalog's basis and sources); judgment says in one sentence what to look at; the title includes the unit in parentheses.
6. Output the JSON array only, no prose, no code fences.
Schema: [{"id","form","title","labels_ref","series":[{"name","values_ref","role"}],"highlight":[],"unit","y_max","caption","judgment"}]
"""


# the enhanced style with its new forms (donut / slope / ridge /
# line_period / scatter / heatmap / flow / bubble / rank / area /
# spread): the catalog then carries, per series, the forms it fits
STYLE_GUIDE_ENHANCED_JA = """あなたは比較判断用チャートの設計者です。与えられたデータカタログから、人が比較・判断しやすい
チャート構成を JSON 配列で出力します。
1. 数値は書かない。系列は values_ref でカタログのキー（例: ts3, cmp7）をそのまま参照する。計算・換算・推定は禁止。
   labels_ref もカタログに書かれたものをそのまま使う。1 パネル内の系列は labels_ref が同じもの同士で組み合わせる。
   例外は ridge / slope / line_period / heatmap で、同じ ridge_group の系列、または期の粒度（年・半期・四半期・月）が同じ時系列は
   labels_ref が違っても組み合わせてよい（labels_ref はどれか 1 系列のものを書く。共通の時間軸はプログラムが作る）。
   scatter の 2 系列と flow の系列も labels_ref が違ってよい（すべての系列に値のある項目だけをプログラムが描く）。
   bubble の 3 系列は scatter と同じ扱い、rank の系列は ridge と同じ扱いにする。
   area の系列（同じ area_group の時系列）も labels_ref が違ってよい。spread の系列は 1 本だけ書く。
2. form は bar / hbar / stacked_bar / stacked_hbar / line_xy / donut / slope / ridge / line_period / scatter / heatmap / flow / bubble / rank / area / spread から、
   カタログの各系列の forms に載っているものを選ぶ。選択基準:
   量の比較=bar、項目が多い比較（6 以上）=hbar、構成比=stacked_hbar、年次の時系列=line_xy、能力と実績=stacked_bar、
   1 つの出典による合計 100% の構成（forms に donut がある比較）=donut（「その他」を足さない）、
   2 時点だけの変化=slope、半期・四半期・月次の時系列=line_period、
   同じ ridge_group の 3〜8 系列の推移を並べて見せる=ridge、
   同じ年の 2 つの指標で各社の位置を見る=scatter（系列はちょうど 2 本。forms に scatter がある比較と、その
   scatter_with に載っている相手を組み合わせる。1 本目が横軸、2 本目が縦軸。単位は違ってよい。
   目立たせたい項目は highlight に 1 つ書く。傾向線や相関は描かれない）、
   同じ ridge_group の 4〜12 系列（forms に heatmap がある時系列）の値を「系列×期」の表として色で見せる=heatmap、
   出典が公表している内訳（地域別・事業別など）を「各社×内訳」の帯で見せる=flow（同じ flow_group の比較を 2〜6 本、
   内訳 1 つにつき 1 系列。合計の系列や「その他」を足さない。目立たせたい会社は highlight に 1 つ書く。
   描かれるのは公表値だけで、お金や物の流れを表す図ではない）、
   scatter に 3 つ目の指標を円の面積として加える=bubble（系列はちょうど 3 本。forms に bubble がある比較、その scatter_with に
   載っている相手、その bubble_size に載っている系列の順に書く。1 本目が横軸、2 本目が縦軸、3 本目が円の面積。
   面積にできるのは人数・金額・台数のような正の量だけで、率・単価・指数・% は使えない。
   目立たせたい項目は highlight に 1 つ書く）、
   同じ ridge_group の 3〜8 系列（forms に rank がある時系列）の順位の入れ替わりを見せる=rank（順位は値の大きい順に
   プログラムが計算し、図に載せた系列の中での順位であることが図に書かれる。すべての系列にすべての期の値が要る。
   順位が一度も入れ替わらない系列や、値が小さいほど良い指標には使わない）、
   1 つの会社・国などの内訳（地域別・事業別など）の推移を積み上げて見せる=area（同じ area_group の時系列を 2〜6 本、
   内訳 1 つにつき 1 系列。合計の系列や「その他」を足さない。すべての内訳にすべての期の値が要る。
   積み上げた高さは図に描いた内訳の合計で、図にそう書かれる。率や % には使わない）、
   同じ項目について出典ごとに値が違うことを見せる=spread（系列はちょうど 1 本。forms に spread がある系列だけ。
   出典ごとの値を点で並べるだけで、平均・中央値・幅などは計算されない。本文で使っている値には印が付く）。
3. 1 パネル=1 つの問い。パネルは最大 {max_panels}、系列は最大 8（heatmap だけ最大 12）、二軸は禁止。
   単位の違う系列を 1 パネルに混ぜない（scatter の 2 系列を除く。bubble の 3 系列も単位が違ってよい）。
   折れ線（line_xy / line_period / ridge）と heatmap には 3 時点以上が要る。ちょうど 2 時点の時系列は slope にする。
   rank にも 3 時点以上が要る。area にも 3 時点以上が要る（すべての内訳にすべての期の値）。
   情報量のないパネル（値が 1 つだけ、全部同じ値、3 項目未満の単一系列の棒、章の論点と無関係）は作らない。
   何も作れなければ [] を返す。
4. 強調する系列は 1 つだけ role="emphasis"、残りは "context" または "context2"。構成比は "part"。
   単一系列の棒で特定の項目だけ目立たせたい場合は highlight にそのラベルを列挙する。
5. caption には出所と確度（公表/換算/導出/推定/二次）を必ず書く（カタログの basis と sources を使う）。
   judgment には「このグラフで何を見るべきか」を 1 文で書く。title には単位を括弧で含める。
6. 出力はスキーマに従う JSON 配列のみ。説明文やコードフェンスを付けない。

スキーマ:
[{"id": "[a-z0-9_]+", "form": "bar|hbar|stacked_bar|stacked_hbar|line_xy|donut|slope|ridge|line_period|scatter|heatmap|flow|bubble|rank|area|spread", "title": "…（単位）",
  "labels_ref": "カタログの labels_ref", "series": [{"name": "表示名", "values_ref": "カタログの values_ref", "role": "emphasis|context|context2|part"}],
  "highlight": ["ラベル"], "unit": "単位", "y_max": 数値, "caption": "出所と確度", "judgment": "見るべき点を 1 文"}]
"""

STYLE_GUIDE_ENHANCED_EN = """You design charts for comparison and judgment. From the data catalog, output a JSON array of panels.
1. Never write numbers: series reference catalog keys through values_ref (e.g. ts3, cmp7); labels_ref must be the catalog's. Combine series that share one labels_ref in a panel. Exception for ridge / slope / line_period / heatmap: series of one ridge_group, or time series of one period granularity (year, half, quarter, month), may be combined even when their labels_ref differ (write any member's labels_ref; the program builds the common time axis). The two series of a scatter and the series of a flow may also have different labels_ref (the program draws only the items that have a value in every series). The three series of a bubble are treated as those of a scatter, the series of a rank as those of a ridge. The series of an area (time series of one area_group) may have different labels_ref too. A spread has exactly one series.
2. form is one of bar / hbar / stacked_bar / stacked_hbar / line_xy / donut / slope / ridge / line_period / scatter / heatmap / flow / bubble / rank / area / spread, chosen from the "forms" listed for each series in the catalog (quantity comparison=bar, many items=hbar, composition=stacked_hbar, annual time series=line_xy, capacity vs actual=stacked_bar, a 100 % composition from one source (a comparison whose forms include donut)=donut and never add an "other" slice, change between exactly two periods=slope, half-year / quarterly / monthly time series=line_period, 3-8 series of one ridge_group shown as bands=ridge, where each entity stands on two measures of the same year=scatter (exactly 2 series: a comparison whose forms include scatter and a partner listed in its scatter_with; the first is the x axis, the second the y axis; their units may differ; put one item to emphasise in highlight; no trend line or correlation is drawn), the values of 4-12 series of one ridge_group (time series whose forms include heatmap) as a coloured series-by-period grid=heatmap, a breakdown the sources publish (by region, by segment) as bands between each entity and each part=flow (2-6 comparisons of one flow_group, one series per part; never add a total series or an "other" part; put one entity to emphasise in highlight; only published values are drawn, it is not a diagram of money or goods moving), a scatter with a third measure as the area of each circle=bubble (exactly 3 series, in this order: a comparison whose forms include bubble, a partner listed in its scatter_with, a series listed in its bubble_size; the first is the x axis, the second the y axis, the third the area; only a positive amount such as headcount, money or units can be the area, never a rate, a price, an index or a %; put one item to emphasise in highlight), how the order of 3-8 series of one ridge_group (time series whose forms include rank) changes over time=rank (the program computes the ranks, largest value first, and the chart says they are ranks among the series drawn; every series needs a value in every period; not for series whose order never changes, nor for a measure where smaller is better), how the breakdown of ONE entity (by region, by segment) develops over time, stacked=area (2-6 time series of one area_group, one series per part; never add a total series or an "other" part; every part needs a value in every period; the height of the stack is the sum of the parts drawn and the chart says so; not for rates or %), what different sources say about the same item=spread (exactly 1 series, one whose forms include spread; each source's value is a dot, and no mean, median or range is computed; the value the report uses is marked)).
3. One panel = one question. At most {max_panels} panels, at most 8 series (12 for heatmap only), no dual axes, never mix units in one panel (except the two series of a scatter; the three series of a bubble may differ in unit too). A line (line_xy / line_period / ridge) and a heatmap need 3 periods; with exactly 2 periods use slope. A rank needs 3 periods too. An area needs 3 periods too, with a value for every part in every period. Skip uninformative panels (single value, flat values, a single-series bar with fewer than 3 categories, unrelated to the chapter). Return [] if nothing is worth plotting.
4. Exactly one role="emphasis" series at most; others "context" / "context2"; composition parts are "part". Use highlight for single-series bars.
5. caption states sources and certainty (公表/換算/導出/推定/二次 from the catalog's basis and sources); judgment says in one sentence what to look at; the title includes the unit in parentheses.
6. Output the JSON array only, no prose, no code fences.
Schema: [{"id","form":"bar|hbar|stacked_bar|stacked_hbar|line_xy|donut|slope|ridge|line_period|scatter|heatmap|flow|bubble|rank|area|spread","title","labels_ref","series":[{"name","values_ref","role"}],"highlight":[],"unit","y_max","caption","judgment"}]
"""


# the prompt of each style (classic never changes; enhanced reads its own
# text only when the new forms are on)
STYLE_GUIDES = {"classic": {"ja": STYLE_GUIDE_JA, "en": STYLE_GUIDE_EN},
                "enhanced": {"ja": STYLE_GUIDE_JA, "en": STYLE_GUIDE_EN},
                "enhanced_forms": {"ja": STYLE_GUIDE_ENHANCED_JA, "en": STYLE_GUIDE_ENHANCED_EN}}


def build_messages(section_title: str, section_goal: str, catalog: List[Dict[str, Any]],
                   max_panels: int = 6, language: str = "ja",
                   research_topic: str = "", style: str = "classic",
                   new_forms: bool = False) -> Dict[str, str]:
    """{"system", "user"} for one chapter; the catalog carries no values.
    ``new_forms`` (enhanced only): the prompt that offers the new forms."""
    if str(style or "") == "enhanced" and new_forms:
        style = "enhanced_forms"
    guides = STYLE_GUIDES.get(str(style or "classic"), STYLE_GUIDES["classic"])
    guide = guides["ja"] if language == "ja" else guides["en"]
    system = guide.replace("{max_panels}", str(int(max_panels)))
    cat_json = json.dumps(catalog, ensure_ascii=False, indent=1)
    if language == "ja":
        user = (f"調査テーマ: {research_topic}\n章: {section_title}\n章の目的: {section_goal}\n"
                f"パネル数の上限: {max_panels}\n"
                f"データカタログ（キー・意味・単位・ラベル・確度の種類・出典数。値は含めない）:\n{cat_json}")
    else:
        user = (f"Topic: {research_topic}\nChapter: {section_title}\nGoal: {section_goal}\n"
                f"Max panels: {max_panels}\nData catalog (keys, meaning, unit, labels, certainty kinds, source count; no values):\n{cat_json}")
    return {"system": system, "user": user}


# ----------------------------------------------------------------------
# parsing
# ----------------------------------------------------------------------

def parse_panels(text: str, status: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """The JSON array in an LLM reply (code fences and prose tolerated).
    ``status["ok"]`` tells an explicit [] (nothing worth plotting) from a
    reply that held no JSON array at all."""
    if status is not None:
        status["ok"] = False
    if not text:
        return []
    s = str(text).strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", s, re.S)
    if m:
        s = m.group(1).strip()
    start, end = s.find("["), s.rfind("]")
    if start < 0 or end < start:
        return []
    try:
        data = json.loads(s[start:end + 1])
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list):
        return []
    if status is not None:
        status["ok"] = True
    return [p for p in data if isinstance(p, dict)]


# ----------------------------------------------------------------------
# resolve + validate
# ----------------------------------------------------------------------

def resolve(panels: List[Dict[str, Any]], data: Dict[str, Any],
            new_forms: bool = False) -> List[Dict[str, Any]]:
    """Fill labels / values / basis / unit from the data by key (values only
    ever come from the data layer). Missing keys raise SpecError; so does
    a series whose own label array is not the panel's (its values would
    be drawn under the wrong labels). ``new_forms``: the new forms are
    resolved too (slope / line_period / ridge / heatmap / rank / area
    onto a common time axis built here, a scatter or a bubble onto the
    entities every measure has, a flow onto the entities every part has,
    a spread onto one series per source; everything a renderer would
    otherwise decide from the values — the ranks of a rank chart and the
    totals of a stacked area too — is written into the panel)."""
    out = []
    for p in panels:
        q = dict(p)
        q["series"] = [dict(s) for s in (p.get("series") or []) if isinstance(s, dict)]
        ref = q.get("labels_ref")
        if new_forms and q.get("form") in _TIME_FORMS:
            _resolve_time(q, data)
            out.append(q)
            continue
        if new_forms and q.get("form") in ("scatter", "bubble"):
            _resolve_scatter(q, data)
            out.append(q)
            continue
        if new_forms and q.get("form") == "flow":
            _resolve_flow(q, data)
            out.append(q)
            continue
        if new_forms and q.get("form") == "spread":
            _resolve_spread(q, data)
            out.append(q)
            continue
        xy_form = q.get("form") == "line_xy"
        if ref is not None or not xy_form:
            if ref not in data or not isinstance(data.get(ref), list):
                raise SpecError(f"{q.get('id')}: labels_ref '{ref}' がデータにありません")
            q["labels"] = list(data[ref])
        else:
            q["labels"] = []            # line_xy over {x, y} points needs no label axis
        for s in q["series"]:
            vref = s.get("values_ref")
            d = data.get(vref)
            if not isinstance(d, dict) or "values" not in d:
                raise SpecError(f"{q.get('id')}/{s.get('name')}: values_ref '{vref}' がデータにありません")
            s_ref = d.get("labels_ref")
            if s_ref and ref and s_ref != ref and list(data.get(s_ref) or []) != q["labels"]:
                raise SpecError(f"{q.get('id')}/{s.get('name')}: 系列のラベル配列 '{s_ref}' が"
                                f"パネルの labels_ref '{ref}' と一致しません")
            s["values"] = list(d["values"])
            s["basis"] = list(d.get("basis") or [None] * len(s["values"]))
            s["unit"] = d.get("unit")            # the DATA's unit, never the LLM's
            # what the series IS (for the legend name check)
            s["_data"] = {"name": d.get("name") or "", "kind": d.get("kind") or "",
                          "entity": d.get("entity") or "", "year": d.get("year")}
            s["source"] = d.get("source", "")
            s["sources"] = list(d.get("sources") or [])
            if xy_form and not all(isinstance(v, dict) for v in s["values"] if v is not None):
                # a labelled series: its numeric labels (years) are the x axis
                if not q["labels"]:
                    raise SpecError(f"{q.get('id')}/{s.get('name')}: line_xy にはラベル配列（年）が必要です")
                _to_xy(q, s)
        _check_series_names(q)
        _normalize_panel(q)
        if new_forms and q.get("form") == "donut":
            _finish_donut(q)
        out.append(q)
    return out


_TIME_FORMS = ("slope", "line_period", "ridge", "heatmap", "rank", "area")


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_finite(v: Any) -> bool:
    return _is_number(v) and math.isfinite(v)


def _source_id(src: Any) -> str:
    return str((src or {}).get("evidence_id") or (src or {}).get("url") or "")


def _read_series(q: Dict[str, Any], data: Dict[str, Any]) -> List[Tuple[Dict[str, Any], Dict[str, Any], List[Any], List[Any]]]:
    """[(panel series, its data, its OWN label array, its values)] of a
    panel whose series need not share one labels_ref."""
    pid = q.get("id")
    ref = q.get("labels_ref")
    if ref not in data or not isinstance(data.get(ref), list):
        raise SpecError(f"{pid}: labels_ref '{ref}' がデータにありません")
    read = []
    for s in q["series"]:
        vref = s.get("values_ref")
        d = data.get(vref)
        if not isinstance(d, dict) or "values" not in d:
            raise SpecError(f"{pid}/{s.get('name')}: values_ref '{vref}' がデータにありません")
        own = data.get(d.get("labels_ref")) if isinstance(d.get("labels_ref"), str) else None
        if not isinstance(own, list):
            raise SpecError(f"{pid}/{s.get('name')}: 系列のラベル配列 '{d.get('labels_ref')}' がデータにありません")
        values = list(d["values"])
        if len(values) != len(own):
            raise SpecError(f"{pid}/{s.get('name')}: ラベル数と値数が不一致です（{len(own)} vs {len(values)}）")
        read.append((s, d, own, values))
    return read


def _resolve_time(q: Dict[str, Any], data: Dict[str, Any]) -> None:
    """slope / line_period / ridge / heatmap / rank / area: each series
    is read under its OWN label array and re-indexed onto one ascending
    period axis (a missing period is None in values, basis and sources
    alike)."""
    pid, form = q.get("id"), q.get("form")
    read = _read_series(q, data)
    # (ranks and stack totals are computed from the values: NaN / inf is
    # no value there)
    is_value = _is_finite if form in ("rank", "area") else _is_number
    try:
        axis = stage1.period_axis([[lab for lab, v in zip(own, values) if is_value(v)]
                                   for _s, _d, own, values in read], fill=form != "slope")
    except ValueError as e:
        raise SpecError(f"{pid}: {form} の時間軸を作れません（{e}）")
    fiscal = False
    for s, d, own, values in read:
        n = len(values)
        at = {lab: i for i, lab in enumerate(own) if is_value(values[i])}
        basis = list(d.get("basis") or []) + [None] * n
        sources = list(d.get("sources") or []) + [None] * n
        flags = (d.get("fiscal") if isinstance(d.get("fiscal"), list) else []) + [False] * n
        idx = [at.get(lab) for lab in axis]
        s["values"] = [None if i is None else float(values[i]) for i in idx]
        s["basis"] = [None if i is None else basis[i] for i in idx]
        s["sources"] = [None if i is None else sources[i] for i in idx]
        fiscal = fiscal or any(flags[i] for i in idx if i is not None)
        s["unit"] = d.get("unit")            # the DATA's unit, never the LLM's
        s["_data"] = {"name": d.get("name") or "", "kind": d.get("kind") or "",
                      "entity": d.get("entity") or "", "year": d.get("year")}
        s["source"] = d.get("source", "")
    q["labels"] = axis
    q["notes"] = []
    if form == "slope":
        q["notes"].append(stage1.SLOPE_NOTE)
        if len(axis) == 2:
            for s in q["series"]:
                s["direction"] = _slope_direction(s)
            if any(s["direction"] == "mixed_source" for s in q["series"]):
                q["notes"].append(stage1.SLOPE_XSRC_NOTE)
    elif form == "heatmap":
        _finish_heatmap(q)
    else:
        q["x"] = [stage1.period_x(lab) for lab in axis]
    if fiscal:
        q["notes"].append(stage1.FISCAL_NOTE)
    if form == "ridge":
        # the emphasised band goes on top
        q["series"].sort(key=lambda s: s.get("role") != "emphasis")
        q["y_range"], q["fill"] = _ridge_range(q["series"])
    elif form == "rank":
        _finish_rank(q)
    elif form == "area":
        _finish_area(q, data)
        _normalize_panel(q)
        q["y_max"] = round(max(q["totals"], default=0.0) * stage1.AREA_Y_PAD, 6)
        return
    _check_series_names(q)
    _normalize_panel(q)


def _finish_heatmap(q: Dict[str, Any]) -> None:
    """One colour scale for the whole grid (the range of all numbers,
    centred on 0 when they have both signs), the digits the cells print,
    and the notes for what the cells encode."""
    for s in q["series"]:                           # NaN / inf is no number: a blank cell
        for i, v in enumerate(s["values"]):
            if v is not None and not _is_finite(v):
                s["values"][i] = s["basis"][i] = s["sources"][i] = None
    cells = [(v, b, src) for s in q["series"]
             for v, b, src in zip(s["values"], s["basis"], s["sources"]) if v is not None]
    nums = [v for v, _b, _src in cells]
    lo, hi = (min(nums), max(nums)) if nums else (0.0, 0.0)
    q["v_range"] = [float(lo), float(hi)]
    q["diverging"] = lo < 0 < hi
    q["decimals"] = stage1.donut_decimals(nums)
    if any(b != "公表" for _v, b, _src in cells):
        q["notes"].append(stage1.HEATMAP_BASIS_NOTE)
    if any(isinstance(src, dict) and src.get("forecast") for _v, _b, src in cells):
        q["notes"].append(stage1.HEATMAP_FORECAST_NOTE)


def _finish_rank(q: Dict[str, Any]) -> None:
    """The rank of every series in every period (the largest value is
    1; equal values share the better rank), the series ordered by their
    rank in the last period, and the note that says what the ranks are.
    Computed here, once, so both renderers print the same."""
    series = q["series"]
    n, periods = len(series), len(q["labels"])
    q["n"] = n
    q["decimals"] = stage1.donut_decimals([v for s in series for v in s["values"]])
    notes = [stage1.RANK_NOTE.format(n=n)]
    if periods and all(v is not None for s in series for v in s["values"]):
        by_period = [[s["values"][j] for s in series] for j in range(periods)]
        # two values with different ranks never print as the same number
        q["decimals"] = stage1.rank_decimals(by_period)
        columns = [stage1.rank_by_size(column) for column in by_period]
        for i, s in enumerate(series):
            s["ranks"] = [column[i] for column in columns]
        if any(len(set(column)) < n for column in columns):
            notes.append(stage1.RANK_TIE_NOTE)
        # best first; a tie in the last period: who was ahead at the start
        series.sort(key=lambda s: (s["ranks"][-1], s["ranks"][0]))
    q["notes"][:0] = notes                          # (a gap: validate refuses the panel)


def _finish_area(q: Dict[str, Any], data: Dict[str, Any]) -> None:
    """The parts named as the data names them and ordered by their
    value in the last period (the largest is the bottom band), and the
    total of every period — the only numbers the chart adds, summed
    here, once, so both renderers print the same."""
    series = q["series"]
    periods = len(q["labels"])
    part_of, names = stage1.area_part_names(data, [s.get("values_ref") for s in series])
    for n, s in enumerate(series):
        s["name"] = str((names[n] if names else "") or s["_data"]["name"] or s.get("values_ref") or "")
        s["role"] = "context"                # the parts of one whole: none is the subject
    complete = bool(periods) and all(v is not None for s in series for v in s["values"])
    cells = [v for s in series for v in s["values"] if v is not None]
    if complete:
        # (a gap: validate refuses the panel)
        series.sort(key=lambda s: (-s["values"][-1], -sum(s["values"])))
    q["totals"] = [round(sum(s["values"][j] for s in series), 6) for j in range(periods)] if complete else []
    q["part_of"] = part_of
    q["decimals"] = stage1.donut_decimals(cells)
    notes = [stage1.AREA_SUM_NOTE]
    if any(b != "公表" for s in series for b in s["basis"]):
        notes.append(stage1.AREA_BASIS_NOTE)
    reported = stage1.area_reported_totals(data, [s.get("values_ref") for s in series])
    if any(lab in reported and t < 0.98 * reported[lab] for lab, t in zip(q["labels"], q["totals"])):
        notes.append(stage1.AREA_PARTIAL_NOTE)
    q["notes"][:0] = notes                          # (the fiscal note follows)


def _resolve_spread(q: Dict[str, Any], data: Dict[str, Any]) -> None:
    """spread: ONE series of the data, drawn as one series per SOURCE —
    the value each source states for every row (None where it has none).
    Which rows and sources, in which order, is the gate's layout; the
    names are the sources' (the LLM saw neither values nor sources)."""
    pid = q.get("id")
    read = _read_series(q, data)
    if len(read) != 1:
        raise SpecError(f"{pid}: spread の系列は 1 本です（{len(read)}）")
    asked, d, _own, _values = read[0]
    key = asked.get("values_ref")
    code, lay = stage1.spread_layout(data, key)
    if code:
        raise SpecError(f"{pid}: spread の条件を満たしません（{code}）")
    q["series"] = []
    for sid, name in zip(lay["sources"], stage1.spread_source_names(lay)):
        dots = [row.get(sid) for row in lay["rows"]]
        q["series"].append({
            "name": name, "values_ref": key, "role": "context",
            "values": [None if dot is None else dot["value"] for dot in dots],
            "basis": [None if dot is None else dot["basis"] for dot in dots],
            "sources": [None if dot is None else dot["src"] for dot in dots],
            "unit": d.get("unit"),               # the DATA's unit, never the LLM's
            "_data": {"name": d.get("name") or "", "kind": d.get("kind") or "",
                      "entity": d.get("entity") or "", "year": d.get("year")},
            "source": next(str(dot["src"].get("title") or dot["src"].get("url") or "")
                           for dot in dots if dot is not None)})
    q["labels"] = list(lay["labels"])
    q["row_kind"] = lay["row_kind"]
    # the dot of the value the catalog chose (the one the text and the other charts use)
    q["chosen"] = [next((k for k, sid in enumerate(lay["sources"]) if sid in row and row[sid]["chosen"]), None)
                   for row in lay["rows"]]
    dots = [v for s in q["series"] for v in s["values"] if v is not None]
    lo, hi = _scatter_range(dots)
    lo, hi = min(lo, min(dots)), max(hi, max(dots))             # (rounded to 6 digits: never inside the dots)
    q["decimals"] = stage1.donut_decimals(dots)
    if not lo < hi:
        # every dot on one value and no room around it (all 0, or the
        # padding lost in rounding): an axis around that value
        pad = max(0.08 * abs(lo), 10.0 ** -q["decimals"]) if lo else 1.0
        lo, hi = lo - pad, hi + pad
        if not lo < hi:                             # (a value too large for the pad to count)
            lo, hi = math.nextafter(lo, -math.inf), math.nextafter(hi, math.inf)
    q["x_range"] = [lo, hi]
    q["notes"] = [stage1.SPREAD_NOTE]
    if any(k is not None for k in q["chosen"]):
        q["notes"].append(stage1.SPREAD_CHOSEN_NOTE)
    if min(dots) == max(dots):
        q["notes"].append(stage1.SPREAD_SAME_NOTE)
    if lay.get("fiscal_mixed"):
        q["notes"].append(stage1.SPREAD_FISCAL_NOTE)
    if lay["more_rows"]:
        q["notes"].append(stage1.SPREAD_MORE_ROWS_NOTE.format(kept=len(q["labels"]), n=lay["more_rows"]))
    if lay["single_rows"]:
        q["notes"].append(stage1.SPREAD_SINGLE_NOTE.format(n=lay["single_rows"]))
    if lay["left_values"]:
        q["notes"].append(stage1.SPREAD_VALUES_NOTE.format(n=lay["left_values"]))
    _normalize_panel(q)


def _scatter_range(values: List[float], pad: float = 0.08) -> List[float]:
    """An axis of a scatter: the data range with 8 % of it on both
    sides (a bubble chart: 14 %, room for the circles); from 0 when the
    values are near 0 (none negative, the lowest at most a fifth of the
    highest)."""
    lo, hi = min(values), max(values)
    if 0 <= lo <= 0.2 * hi:
        return [0.0, float(f"{hi + pad * hi:.6g}")]
    span = (hi - lo) or abs(hi) or 1
    # (significant digits, not decimals: values of 1e-8 keep their range)
    return [float(f"{lo - pad * span:.6g}"), float(f"{hi + pad * span:.6g}")]


def _resolve_scatter(q: Dict[str, Any], data: Dict[str, Any]) -> None:
    """scatter: the first series is the x measure, the second the y
    measure. Each is read under its OWN label array; the panel keeps the
    entities that have a number in both, in the order of the x series.
    Titles, units and names are the data's (the LLM saw no values).
    bubble: the same with a third series, the measure shown as the area
    of each circle; the panel keeps the entities that have all three."""
    read = _read_series(q, data)
    q["notes"] = []
    bubble = q.get("form") == "bubble"
    want = 3 if bubble else 2
    at = [{lab: i for i, lab in enumerate(own) if _is_finite(values[i])} for _s, _d, own, values in read]
    both = [lab for lab in read[0][2] if all(lab in a for a in at)] if len(read) == want else []
    labels = [lab for lab in both if not stage1.is_aggregate_label(lab)]
    for (s, d, own, values), pos in zip(read, at):
        n = len(values)
        basis = list(d.get("basis") or []) + [None] * n
        sources = list(d.get("sources") or []) + [None] * n
        idx = [pos[lab] for lab in labels]
        s["values"] = [float(values[i]) for i in idx]
        s["basis"] = [basis[i] for i in idx]
        s["sources"] = [sources[i] for i in idx]
        s["unit"] = d.get("unit")            # the DATA's unit, never the LLM's
        s["_data"] = {"name": d.get("name") or "", "kind": d.get("kind") or "",
                      "entity": d.get("entity") or "", "year": d.get("year")}
        s["source"] = d.get("source", "")
        s["name"] = str(d.get("name") or s.get("name") or s.get("values_ref") or "")
        s["role"] = "context"                # the emphasis is an entity, not a measure
    q["labels"] = labels
    hl = q.get("highlight")
    q["emphasis"] = next((h for h in (hl if isinstance(hl, list) else [hl]) if h in labels), None)
    _normalize_panel(q)
    if len(read) != want or not labels:
        return                                      # validate refuses the panel
    (sx, dx, _ox, _vx), (sy, dy, _oy, _vy) = read[:2]
    q["x_title"], q["y_title"] = sx["name"], sy["name"]
    q["x_unit"], q["y_unit"] = str(dx.get("unit") or ""), str(dy.get("unit") or "")
    q["unit"] = q["y_unit"]
    units = {q["x_unit"], q["y_unit"]}
    pad = 0.08
    if bubble:
        ss, dsize = read[2][0], read[2][1]
        q["size_title"], q["size_unit"] = ss["name"], str(dsize.get("unit") or "")
        q["size_range"] = [min(ss["values"]), max(ss["values"])]
        # below this value a circle is drawn at the smallest visible
        # radius: its area no longer shows its value, and the chart says so
        q["size_floor"] = q["size_range"][1] * stage1.BUBBLE_FLOOR_RATIO
        q["notes"].append(stage1.bubble_size_note(q["size_title"], q["size_unit"]))
        if q["size_range"][0] < q["size_floor"]:
            q["notes"].append(stage1.BUBBLE_FLOOR_NOTE)
        units.add(q["size_unit"])
        pad = 0.14                                  # the largest circles stay inside
    # a title written for one unit (「…（億円）」) would name one axis only
    m = re.search(r"\s*[（(]([^（）()]*)[）)]\s*$", str(q.get("title") or ""))
    if m and m.group(1).strip() in {u for u in units if u}:
        q["title"] = q["title"][:m.start()]
    q["x_range"], q["y_range"] = _scatter_range(sx["values"], pad), _scatter_range(sy["values"], pad)
    if bubble:
        dropped = len(set().union(*at) - set(at[0]).intersection(*at[1:]))
        if dropped:
            q["notes"].append(stage1.BUBBLE_DROPPED_NOTE.format(n=dropped))
    else:
        dropped = len(set(at[0]) ^ set(at[1]))
        if dropped:
            q["notes"].append(stage1.SCATTER_DROPPED_NOTE.format(n=dropped))
    if len(both) > len(labels):
        q["notes"].append(stage1.SCATTER_AGGREGATE_NOTE.format(n=len(both) - len(labels)))


def _resolve_flow(q: Dict[str, Any], data: Dict[str, Any]) -> None:
    """flow: one series per part of a published breakdown. Each is read
    under its OWN label array; the panel keeps the entities that have a
    number in every part, largest total first, and the parts largest
    total first. Names are the data's part names. The node totals — the
    only numbers the chart adds — are summed here, once."""
    read = _read_series(q, data)
    keys = [s.get("values_ref") for s, _d, _own, _values in read]
    part_of, names = stage1.flow_part_names(data, keys)
    at = [{lab: i for i, lab in enumerate(own) if _is_finite(values[i])} for _s, _d, own, values in read]
    labels = [lab for lab in read[0][2] if all(lab in a for a in at)
              and not stage1.is_aggregate_label(lab)] if read else []
    table = [[float(values[pos[lab]]) for lab in labels] for (_s, _d, _own, values), pos in zip(read, at)]
    rows = sorted(range(len(labels)), key=lambda j: -sum(column[j] for column in table))
    labels = [labels[j] for j in rows]
    for n, ((s, d, _own, values), pos) in enumerate(zip(read, at)):
        size = len(values)
        basis = list(d.get("basis") or []) + [None] * size
        sources = list(d.get("sources") or []) + [None] * size
        idx = [pos[lab] for lab in labels]
        s["values"] = [float(values[i]) for i in idx]
        s["basis"] = [basis[i] for i in idx]
        s["sources"] = [sources[i] for i in idx]
        s["unit"] = d.get("unit")            # the DATA's unit, never the LLM's
        s["_data"] = {"name": d.get("name") or "", "kind": d.get("kind") or "",
                      "entity": d.get("entity") or "", "year": d.get("year")}
        s["source"] = d.get("source", "")
        s["name"] = str((names[n] if names else "") or d.get("name") or s.get("values_ref") or "")
        s["role"] = "context"                # the emphasis is an entity, not a part
    q["series"].sort(key=lambda s: -sum(s["values"]))
    q["labels"] = labels
    hl = q.get("highlight")
    q["emphasis"] = next((h for h in (hl if isinstance(hl, list) else [hl]) if h in labels), None)
    _normalize_panel(q)
    cells = [v for s in q["series"] for v in s["values"]]
    q["left_totals"] = [round(sum(s["values"][j] for s in q["series"]), 6) for j in range(len(labels))]
    q["right_totals"] = [round(sum(s["values"]), 6) for s in q["series"]]
    q["total"] = round(sum(cells), 6)
    q["decimals"] = stage1.donut_decimals(cells)
    first = read[0][1] if read else {}
    q["part_of"] = f"{part_of} {first.get('period') or first.get('year') or ''}".strip()
    q["notes"] = [stage1.FLOW_SUM_NOTE]
    if any(b != "公表" for s in q["series"] for b in s["basis"]):
        q["notes"].append(stage1.FLOW_BASIS_NOTE)
    reported = stage1.flow_reported_totals(data, keys)
    if any(lab in reported and t < 0.98 * reported[lab] for lab, t in zip(labels, q["left_totals"])):
        q["notes"].append(stage1.FLOW_PARTIAL_NOTE)


def _slope_direction(s: Dict[str, Any]) -> str:
    """up / down / flat by the rule the computed judgment sentence uses
    (so the colour and the text agree); two points from different
    sources that are not both 公表 are not compared: mixed_source."""
    from .facts import _move
    (v0, v1), (a, b) = s["values"], (_source_id(x) for x in s["sources"])
    if v0 is None or v1 is None:
        return "flat"                               # validate refuses the panel
    if not ((a and a == b) or all(t == "公表" for t in s["basis"])):
        return "mixed_source"
    return _move(v0, v1, str(s.get("unit") or ""))


def _ridge_range(series: List[Dict[str, Any]]) -> Tuple[List[float], bool]:
    """(the one value range every band uses, whether the area under the
    line may be filled). Values far from zero get a cut range and no
    fill (an area that does not start at 0 would mislead)."""
    nums = [v for s in series for v in s["values"] if v is not None]
    lo, hi = (min(nums), max(nums)) if nums else (0.0, 1.0)
    span = (hi - lo) or abs(hi) or 1
    if lo < 0:
        y_range, fill = [lo - 0.08 * span, max(hi, 0) + 0.08 * span], True
    elif lo > 0.6 * hi:
        y_range, fill = [max(0, lo - 0.10 * span), hi + 0.08 * span], False
    else:
        y_range, fill = [0.0, hi + 0.08 * span], True
    return [round(float(v), 6) for v in y_range], fill


def _finish_donut(q: Dict[str, Any]) -> None:
    """The slices largest first; the ring centre states the true total
    when the values do not add up to exactly 100 (never a made-up
    remainder slice)."""
    q["notes"] = []
    q["center"] = None
    if len(q["series"]) != 1:
        return                                      # validate refuses the panel
    s = q["series"][0]
    values = s["values"]
    if len(values) != len(q["labels"]) or not all(_is_number(v) for v in values):
        return
    order = sorted(range(len(values)), key=lambda i: -values[i])
    q["labels"] = [q["labels"][i] for i in order]
    for key in ("values", "basis", "sources"):
        padded = list(s.get(key) or []) + [None] * len(values)
        s[key] = [padded[i] for i in order]
    d = stage1.donut_decimals(values)
    total = round(sum(values), d)
    if total != 100:
        q["center"] = f"合計 {total:g}%"


def _series_keys(s: Dict[str, Any]) -> List[str]:
    """What tells this series apart from the others in a panel: the
    entity of a time series, the year of a comparison."""
    d = s.get("_data") or {}
    if d.get("kind") == "time" and d.get("entity"):
        # the entity as shown and without its legal form ('トヨタ自動車株式会社'
        # is named 'トヨタ自動車' just as well)
        keys = [canon(d["entity"]), entity_base_key(d["entity"])]
        return [k for i, k in enumerate(keys) if k and k not in keys[:i]]
    if d.get("kind") == "comparison" and d.get("year"):
        return [str(d["year"])]
    return []


def _check_series_names(q: Dict[str, Any]) -> None:
    """The legend name is the LLM's (it never sees the values): a name that
    names ANOTHER series of the panel (company A's line labelled 'B社')
    would swap the subjects while every number stays right. Such a name
    is replaced by the data's own name; a name that names neither (a
    generic '当社') is kept."""
    series = q.get("series") or []
    keys = [_series_keys(s) for s in series]
    fixes = []
    for i, s in enumerate(series):
        name = canon(s.get("name") or "")
        own = keys[i]
        if not name or not own or any(k and k in name for k in own):
            continue
        others = [k for j, ks in enumerate(keys) if j != i for k in ks if k and k not in own]
        if any(k in name for k in others):
            data_name = (s.get("_data") or {}).get("name") or s.get("values_ref") or ""
            fixes.append(f"{s.get('name')} → {data_name}")
            s["name"] = data_name
    if fixes:
        q["name_fixes"] = fixes


_CURRENCY_BASES = set(_CURRENCY_WORDS.values())
_TITLE_UNIT = re.compile(r"[（(]([^（）()]{1,16})[）)]\s*$")
_ANY_PAREN = re.compile(r"[（(]([^（）()]{1,16})[）)]")


def fix_title_unit(title: str, unit: str, append: bool = False) -> str:
    """The unit in a title's closing parentheses must be the DATA's unit
    (the LLM wrote it without seeing the data: '（億円）' over 百万円
    values). A parenthesis that is not a unit ('（調査会社別）') is kept;
    ``append`` adds '（unit）' to a title without one."""
    title = str(title or "")
    unit = str(unit or "")
    if not unit:
        return title
    ub, u_f, _l2 = parse_unit(unit)

    def unit_check(inner: str):
        """(is a unit, needs replacing) for one parenthesis."""
        if inner == unit:
            return True, False
        ib, i_f, _l = parse_unit(inner)
        # only a parenthesis that IS a unit is replaced: '（2024年）',
        # '（前年比）', '（主要5社）' are kept even over a '%' series
        inner_is_unit = ib == ub or ib == "%" or ib in _CURRENCY_BASES or i_f != 1.0
        related = (ib == ub) or (ib in _CURRENCY_BASES and ub in _CURRENCY_BASES) \
            or "%" in (ib, ub)
        return inner_is_unit and related, inner_is_unit and related and (ib, i_f) != (ub, u_f)

    m = _TITLE_UNIT.search(title)
    if m:
        is_unit, wrong = unit_check(m.group(1).strip())
        if wrong:
            return title[:m.start(1)] + unit + title[m.end(1):]
        if is_unit or not append:
            return title
    if not append:
        return title
    # a unit already in a parenthesis inside the title ('売上（億円）の推移')
    for mid in _ANY_PAREN.finditer(title):
        is_unit, wrong = unit_check(mid.group(1).strip())
        if wrong:
            return title[:mid.start(1)] + unit + title[mid.end(1):]
        if is_unit:
            return title
    return f"{title}（{unit}）"


def _to_xy(q: Dict[str, Any], s: Dict[str, Any]) -> None:
    """line_xy plots a labelled series against numeric labels (years):
    values become {x, y} points; non-numeric labels cannot be an x axis."""
    xs = []
    for lab in q["labels"]:
        try:
            xs.append(float(str(lab).strip()))
        except ValueError:
            raise SpecError(f"{q.get('id')}: line_xy はラベルが数値（年）の系列だけです（{lab!r}）")
    pts, basis, sources = [], [], []
    srcs = list(s.get("sources") or []) + [None] * len(xs)
    for x, v, b, src in zip(xs, s["values"], s["basis"] + [None] * len(xs), srcs):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            pts.append({"x": x, "y": float(v)})
            basis.append(b)
            sources.append(src)            # stays aligned with the points
    s["values"], s["basis"], s["sources"] = pts, basis, sources


def _data_max(q: Dict[str, Any]) -> float:
    """The largest plotted value (stack total for stacked forms)."""
    series = q["series"]
    if q.get("form") == "line_xy":
        ys = [float(v["y"]) for s in series for v in (s.get("values") or [])
              if isinstance(v, dict) and isinstance(v.get("y"), (int, float))]
        return max(ys) if ys else 0.0
    if str(q.get("form") or "").startswith("stacked"):
        n = max((len(s.get("values") or []) for s in series), default=0)
        totals = []
        for j in range(n):
            tot = 0.0
            for s in series:
                vals = s.get("values") or []
                v = vals[j] if j < len(vals) else None
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    tot += float(v)
            totals.append(tot)
        return max(totals) if totals else 0.0
    vals = [float(v) for s in series for v in (s.get("values") or [])
            if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return max(vals) if vals else 0.0


def _normalize_panel(q: Dict[str, Any]) -> None:
    """Hints the LLM wrote WITHOUT seeing the values: the panel unit is
    the data's unit, y_max never clips a bar (raised to the data max),
    height is an int in pixels, highlight only applies to one series.
    The new forms take neither y_max nor highlight; a scatter has two
    units (a bubble three), so its title is left as written."""
    if q.get("form") in NEW_FORMS:
        q.pop("y_max", None)
        q.pop("highlight", None)
    units = [str(s.get("unit") or "") for s in q["series"]]
    if units and len(set(units)) == 1:
        q["unit"] = units[0]
    y_max = q.get("y_max")
    if isinstance(y_max, bool) or not isinstance(y_max, (int, float)):
        q.pop("y_max", None)
    else:
        top = _data_max(q)
        # an axis far above the data (the LLM guessed 5000 for values up to
        # 300) squashes every bar; % axes may stop at 100
        roomy = max(2.0 * top, 100.0 if q.get("unit") == "%" else 0.0)
        if top <= 0 or float(y_max) > roomy:
            q.pop("y_max", None)
        else:
            q["y_max"] = max(float(y_max), top)
    if q.get("title") and q.get("unit") and q.get("form") not in ("scatter", "bubble"):
        q["title"] = fix_title_unit(q["title"], q["unit"])
    height = q.get("height")
    if height is not None:
        try:
            q["height"] = max(60, min(2000, int(float(str(height).strip().lower().removesuffix("px")))))
        except (TypeError, ValueError):
            q.pop("height", None)


def _cv(values: List[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return (pstdev(values) / abs(m)) if abs(m) > 1e-12 else 1.0


def _validate_stage1(pid: str, p: Dict[str, Any], form: str, series: List[Dict[str, Any]]) -> None:
    """Structure of a resolved stage-1 panel (the renderer contract).
    Eligibility was decided before resolve, where the catalog is visible."""
    def bad(why: str) -> SpecError:
        return SpecError(f"{pid}: {form} の形式が不正です（{why}）")

    labels = p.get("labels") or []
    if not isinstance(p.get("notes"), list):
        raise bad("notes がありません")
    for s in series:
        vals = s.get("values") or []
        if not len(vals) == len(s.get("basis") or []) == len(labels):
            raise bad(f"{s.get('name')}: ラベル数・値数・basis の長さが不一致です")
        if not any(_is_number(v) for v in vals):
            raise bad(f"{s.get('name')}: 値がすべて空です")
    numbers = [float(v) for s in series for v in s["values"] if _is_number(v)]
    if form == "donut":
        if len(series) != 1:
            raise bad("系列は 1 本です")
        lo, hi = stage1.DONUT_ITEMS
        if not lo <= len(labels) <= hi:
            raise bad(f"項目は {lo}〜{hi} 個です（{len(labels)}）")
        if not all(_is_number(v) and v >= 0 for v in series[0]["values"]):
            raise bad("値は 0 以上の数値だけです")
        if p.get("center") is not None and not isinstance(p.get("center"), str):
            raise bad("center は文字列です")
        return
    if form == "slope":
        if len(labels) != 2:
            raise bad(f"2 時点だけの系列が必要です（{len(labels)} 時点）")
        for s in series:
            if not all(_is_number(v) for v in s["values"]):
                raise bad(f"{s.get('name')}: 2 時点とも値が必要です")
            if s.get("direction") not in ("up", "down", "flat", "mixed_source"):
                raise bad(f"{s.get('name')}: direction がありません")
    else:
        x = p.get("x")
        if not isinstance(x, list) or len(x) != len(labels) or len(labels) < MIN_LINE_POINTS:
            raise bad(f"{MIN_LINE_POINTS} 時点以上の時間軸が必要です（{len(labels)} 時点）")
        filled = sum(1 for j in range(len(labels)) if any(_is_number(s["values"][j]) for s in series))
        if filled < MIN_LINE_POINTS:
            raise bad(f"値のある時点が {MIN_LINE_POINTS} 未満です（{filled} 時点）")
    if form == "ridge":
        lo, hi = stage1.RIDGE_SERIES
        if not lo <= len(series) <= hi:
            raise bad(f"系列は {lo}〜{hi} 本です（{len(series)}）")
        y_range = p.get("y_range")
        if not (isinstance(y_range, list) and len(y_range) == 2 and all(_is_number(v) for v in y_range)
                and y_range[0] < y_range[1]):
            raise bad("y_range がありません")
        if not isinstance(p.get("fill"), bool):
            raise bad("fill がありません")
    elif len(series) == 1 and _cv(numbers) < MIN_CV:
        raise SpecError(f"{pid}: 値がすべて同じです")


def _validate_stage2(pid: str, p: Dict[str, Any], form: str, series: List[Dict[str, Any]]) -> None:
    """Structure of a resolved scatter / heatmap panel (the renderer
    contract). Eligibility was decided before resolve."""
    def bad(why: str) -> SpecError:
        return SpecError(f"{pid}: {form} の形式が不正です（{why}）")

    def is_range(v: Any) -> bool:
        return isinstance(v, list) and len(v) == 2 and all(_is_finite(x) for x in v) and v[0] < v[1]

    labels = p.get("labels") or []
    if not isinstance(p.get("notes"), list):
        raise bad("notes がありません")
    for s in series:
        vals = s.get("values") or []
        if not len(vals) == len(s.get("basis") or []) == len(s.get("sources") or []) == len(labels):
            raise bad(f"{s.get('name')}: ラベル数・値数・basis・sources の長さが不一致です")
        if not any(_is_number(v) for v in vals):
            raise bad(f"{s.get('name')}: 値がすべて空です")
    if form == "scatter":
        if len(series) != 2:
            raise bad(f"系列は 2 本です（{len(series)}）")
        lo, hi = stage1.SCATTER_POINTS
        if not lo <= len(labels) <= hi:
            raise bad(f"両方に値のある項目は {lo}〜{hi} 個です（{len(labels)}）")
        if not all(_is_finite(v) for s in series for v in s["values"]):
            raise bad("値は数値だけです")
        if not all(isinstance(p.get(k), str) for k in ("x_title", "y_title", "x_unit", "y_unit")):
            raise bad("軸の名前・単位がありません")
        if not (is_range(p.get("x_range")) and is_range(p.get("y_range"))):
            raise bad("x_range / y_range がありません")
        if p.get("emphasis") is not None and p.get("emphasis") not in labels:
            raise bad("emphasis がラベルにありません")
        return
    lo, hi = stage1.HEATMAP_ROWS
    if not lo <= len(series) <= hi:
        raise bad(f"系列は {lo}〜{hi} 本です（{len(series)}）")
    if len(labels) < stage1.HEATMAP_COLS[0]:
        raise bad(f"{stage1.HEATMAP_COLS[0]} 時点以上の時間軸が必要です（{len(labels)} 時点）")
    v_range = p.get("v_range")
    if isinstance(v_range, list) and len(v_range) == 2 and all(_is_number(x) for x in v_range) \
            and v_range[0] == v_range[1]:
        raise SpecError(f"{pid}: 値がすべて同じです")
    if not is_range(v_range):
        raise bad("v_range がありません")
    if not isinstance(p.get("diverging"), bool):
        raise bad("diverging がありません")
    if not _is_number(p.get("decimals")) or p["decimals"] not in (0, 1, 2):
        raise bad("decimals がありません")
    # the cells print at most 2 decimals: differences below that would
    # show as one number over different colours
    if v_range[1] - v_range[0] < 2 * 10 ** -p["decimals"]:
        raise SpecError(f"{pid}: 値の差が小さく、マスの数値で書き分けられません")


def _validate_stage3(pid: str, p: Dict[str, Any], form: str, series: List[Dict[str, Any]]) -> None:
    """Structure of a resolved flow panel (the renderer contract).
    Eligibility was decided before resolve."""
    def bad(why: str) -> SpecError:
        return SpecError(f"{pid}: {form} の形式が不正です（{why}）")

    def is_sum(total: Any, parts: List[float]) -> bool:
        return _is_finite(total) and abs(total - sum(parts)) <= 1e-6 * max(abs(total), 1.0)

    labels = p.get("labels") or []
    notes = p.get("notes")
    if not isinstance(notes, list) or notes[:1] != [stage1.FLOW_SUM_NOTE]:
        raise bad("notes がありません")
    lo, hi = stage1.FLOW_PARTS
    if not lo <= len(series) <= hi:
        raise bad(f"内訳は {lo}〜{hi} 個です（{len(series)}）")
    lo, hi = stage1.FLOW_ENTITIES
    if not lo <= len(labels) <= hi or len(set(labels)) != len(labels):
        raise bad(f"すべての内訳に値のある項目は {lo}〜{hi} 個です（{len(labels)}）")
    for s in series:
        vals = s.get("values") or []
        if not len(vals) == len(s.get("basis") or []) == len(s.get("sources") or []) == len(labels):
            raise bad(f"{s.get('name')}: ラベル数・値数・basis・sources の長さが不一致です")
        if not all(_is_finite(v) and v >= 0 for v in vals):
            raise bad(f"{s.get('name')}: 値は 0 以上の数値だけです")
    left, right = p.get("left_totals"), p.get("right_totals")
    if not (isinstance(left, list) and len(left) == len(labels)
            and all(is_sum(t, [s["values"][j] for s in series]) and t > 0 for j, t in enumerate(left))):
        raise bad("left_totals が値の合計と一致しません")
    if not (isinstance(right, list) and len(right) == len(series)
            and all(is_sum(t, s["values"]) and t > 0 for t, s in zip(right, series))):
        raise bad("right_totals が値の合計と一致しません")
    if not is_sum(p.get("total"), [v for s in series for v in s["values"]]):
        raise bad("total が値の合計と一致しません")
    if not _is_number(p.get("decimals")) or p["decimals"] not in (0, 1, 2):
        raise bad("decimals がありません")
    if not isinstance(p.get("part_of"), str):
        raise bad("part_of がありません")
    if p.get("emphasis") is not None and p.get("emphasis") not in labels:
        raise bad("emphasis がラベルにありません")


def _validate_stage4(pid: str, p: Dict[str, Any], form: str, series: List[Dict[str, Any]]) -> None:
    """Structure of a resolved bubble / rank panel (the renderer
    contract). Eligibility was decided before resolve."""
    def bad(why: str) -> SpecError:
        return SpecError(f"{pid}: {form} の形式が不正です（{why}）")

    def is_range(v: Any) -> bool:
        return isinstance(v, list) and len(v) == 2 and all(_is_finite(x) for x in v) and v[0] < v[1]

    labels = p.get("labels") or []
    notes = p.get("notes")
    if not isinstance(notes, list):
        raise bad("notes がありません")
    for s in series:
        vals = s.get("values") or []
        if not len(vals) == len(s.get("basis") or []) == len(s.get("sources") or []) == len(labels):
            raise bad(f"{s.get('name')}: ラベル数・値数・basis・sources の長さが不一致です")
        if not vals or not all(_is_finite(v) for v in vals):
            raise bad(f"{s.get('name')}: 値は数値だけです（空白は描けません）")
    if form == "bubble":
        if len(series) != 3:
            raise bad(f"系列は 3 本です（{len(series)}）")
        lo, hi = stage1.BUBBLE_POINTS
        if not lo <= len(labels) <= hi or len(set(labels)) != len(labels):
            raise bad(f"3 つの値がそろう項目は {lo}〜{hi} 個です（{len(labels)}）")
        sizes = series[2]["values"]
        if not all(v > 0 for v in sizes):
            raise bad("円の面積にする値は正の数だけです")
        if not all(isinstance(p.get(k), str) for k in ("x_title", "y_title", "x_unit", "y_unit",
                                                        "size_title", "size_unit")):
            raise bad("軸・面積の名前・単位がありません")
        if not (is_range(p.get("x_range")) and is_range(p.get("y_range"))):
            raise bad("x_range / y_range がありません")
        if p.get("size_range") != [min(sizes), max(sizes)] or not is_range(p["size_range"]):
            raise bad("size_range が値の最小・最大と一致しません")
        floor = p.get("size_floor")
        if not _is_finite(floor) or not math.isclose(floor, max(sizes) * stage1.BUBBLE_FLOOR_RATIO, rel_tol=1e-9):
            raise bad("size_floor が最大値と一致しません")
        if (min(sizes) < floor) != (notes[1:2] == [stage1.BUBBLE_FLOOR_NOTE]):
            raise bad("最小の大きさで描く円の注記が値と一致しません")
        if notes[:1] != [stage1.bubble_size_note(p["size_title"], p["size_unit"])]:
            raise bad("円の面積の注記がありません")
        if p.get("emphasis") is not None and p.get("emphasis") not in labels:
            raise bad("emphasis がラベルにありません")
        return
    lo, hi = stage1.RANK_SERIES
    n = len(series)
    if not lo <= n <= hi:
        raise bad(f"系列は {lo}〜{hi} 本です（{n}）")
    x = p.get("x")
    if not isinstance(x, list) or len(x) != len(labels) or len(labels) < stage1.RANK_PERIODS[0]:
        raise bad(f"{stage1.RANK_PERIODS[0]} 時点以上の時間軸が必要です（{len(labels)} 時点）")
    if p.get("n") != n or isinstance(p.get("n"), bool):
        raise bad("n が系列数と一致しません")
    if not _is_number(p.get("decimals")) or p["decimals"] not in range(stage1.RANK_DECIMALS_MAX + 1):
        raise bad("decimals がありません")
    if notes[:1] != [stage1.RANK_NOTE.format(n=n)]:
        raise bad("順位の注記がありません")
    for j in range(len(labels)):
        want = stage1.rank_by_size([s["values"][j] for s in series])
        for s, rank in zip(series, want):
            ranks = s.get("ranks")
            if not (isinstance(ranks, list) and len(ranks) == len(labels)
                    and isinstance(ranks[j], int) and not isinstance(ranks[j], bool)
                    and 1 <= ranks[j] <= n and ranks[j] == rank):
                raise bad(f"{s.get('name')}: ranks が値の順位と一致しません")


def _validate_stage5(pid: str, p: Dict[str, Any], form: str, series: List[Dict[str, Any]]) -> None:
    """Structure of a resolved area / spread panel (the renderer
    contract). Eligibility was decided before resolve."""
    def bad(why: str) -> SpecError:
        return SpecError(f"{pid}: {form} の形式が不正です（{why}）")

    labels = p.get("labels") or []
    notes = p.get("notes")
    if not isinstance(notes, list):
        raise bad("notes がありません")
    if len(set(labels)) != len(labels):
        raise bad("ラベルが重複しています")
    for s in series:
        vals = s.get("values") or []
        if not len(vals) == len(s.get("basis") or []) == len(s.get("sources") or []) == len(labels):
            raise bad(f"{s.get('name')}: ラベル数・値数・basis・sources の長さが不一致です")
    if not _is_number(p.get("decimals")) or p["decimals"] not in (0, 1, 2):
        raise bad("decimals がありません")
    if form == "area":
        lo, hi = stage1.AREA_PARTS
        if not lo <= len(series) <= hi:
            raise bad(f"内訳は {lo}〜{hi} 個です（{len(series)}）")
        lo, hi = stage1.AREA_PERIODS
        x = p.get("x")
        if not isinstance(x, list) or len(x) != len(labels) or not lo <= len(labels) <= hi:
            raise bad(f"{lo}〜{hi} 時点の時間軸が必要です（{len(labels)} 時点）")
        for s in series:
            if not all(_is_finite(v) and v >= 0 for v in s["values"]):
                raise bad(f"{s.get('name')}: すべての期に 0 以上の値が必要です（空白は描けません）")
            if not any(s["values"]):
                raise bad(f"{s.get('name')}: 値がすべて 0 です")
        totals = p.get("totals")
        if not (isinstance(totals, list) and len(totals) == len(labels) and all(
                _is_finite(t) and abs(t - sum(s["values"][j] for s in series)) <= 1e-6 * max(abs(t), 1.0)
                for j, t in enumerate(totals))):
            raise bad("totals が内訳の合計と一致しません")
        y_max = p.get("y_max")
        if not _is_finite(y_max) or not math.isclose(y_max, max(totals) * stage1.AREA_Y_PAD, rel_tol=1e-6):
            raise bad("y_max が合計の最大と一致しません")
        if not isinstance(p.get("part_of"), str):
            raise bad("part_of がありません")
        if notes[:1] != [stage1.AREA_SUM_NOTE]:
            raise bad("積み上げの注記がありません")
        return
    lo, hi = stage1.SPREAD_SOURCES
    if not lo <= len(series) <= hi:
        raise bad(f"出典は {lo}〜{hi} 個です（{len(series)}）")
    lo, hi = stage1.SPREAD_ROWS
    if not lo <= len(labels) <= hi:
        raise bad(f"行は {lo}〜{hi} 個です（{len(labels)}）")
    if len({s.get("name") for s in series}) != len(series):
        raise bad("出典の名前が重複しています")
    for s in series:
        cells = list(zip(s["values"], s["basis"], s["sources"]))
        if not all((v is None and b is None and src is None) or _is_finite(v) for v, b, src in cells):
            raise bad(f"{s.get('name')}: 値は数値か空白だけです")
        if all(v is None for v in s["values"]):
            raise bad(f"{s.get('name')}: 値がすべて空です")
    per_row = [[s["values"][j] for s in series if s["values"][j] is not None] for j in range(len(labels))]
    dots = [v for row in per_row for v in row]
    if not all(per_row) or not any(len(row) >= 2 for row in per_row):
        raise bad("出典が 2 つ以上ある行がありません")
    if len(dots) < stage1.SPREAD_MIN_DOTS:
        raise bad(f"点は {stage1.SPREAD_MIN_DOTS} 個以上必要です（{len(dots)}）")
    chosen = p.get("chosen")
    if not (isinstance(chosen, list) and len(chosen) == len(labels) and all(
            k is None or (isinstance(k, int) and not isinstance(k, bool) and 0 <= k < len(series)
                          and series[k]["values"][j] is not None) for j, k in enumerate(chosen))):
        raise bad("chosen が系列と一致しません")
    x_range = p.get("x_range")
    if not (isinstance(x_range, list) and len(x_range) == 2 and all(_is_finite(v) for v in x_range)
            and x_range[0] < x_range[1] and x_range[0] <= min(dots) and max(dots) <= x_range[1]):
        raise bad("x_range がありません")
    if p.get("row_kind") not in ("entity", "period"):
        raise bad("row_kind がありません")
    if notes[:1] != [stage1.SPREAD_NOTE]:
        raise bad("出典ごとの値の注記がありません")
    if (stage1.SPREAD_CHOSEN_NOTE in notes) != any(k is not None for k in chosen):
        raise bad("二重丸の注記が chosen と一致しません")


def validate(panels: List[Dict[str, Any]], style: Optional[str] = None,
             new_forms: bool = False) -> None:
    """Raise SpecError on the first invalid (resolved) panel. ``style``
    limits the forms to that style's (no style: the classic five; a
    style's new forms only with ``new_forms``)."""
    allowed = forms_for(style, new_forms)
    seen_ids = set()
    for p in panels:
        pid = str(p.get("id") or "")
        if not re.fullmatch(r"[a-z0-9_]+", pid):
            raise SpecError(f"{pid!r}: id は [a-z0-9_]+ で指定してください")
        if pid in seen_ids:
            raise SpecError(f"{pid}: id が重複しています")
        seen_ids.add(pid)
        form = p.get("form")
        if form not in allowed:
            raise SpecError(f"{pid}: form が不正です（{form!r}）")
        series = p.get("series") or []
        most = stage1.HEATMAP_ROWS[1] if form == "heatmap" else MAX_SERIES
        if not 1 <= len(series) <= most:
            raise SpecError(f"{pid}: 系列数は 1〜{most} です（{len(series)}）")
        if form.startswith("stacked") and not 2 <= len(series) <= 4:
            raise SpecError(f"{pid}: stacked_* の系列は 2〜4 本です")
        if form.startswith("stacked") and any(
                isinstance(v, (int, float)) and not isinstance(v, bool) and v < 0
                for s in series for v in (s.get("values") or [])):
            # a negative part cannot be stacked (the segment would vanish)
            raise SpecError(f"{pid}: 積み上げ形式に負の値は描けません")
        if sum(1 for s in series if s.get("role") == "emphasis") > 1:
            raise SpecError(f"{pid}: emphasis は 1 系列までです")
        for s in series:
            if s.get("role") not in ROLES:
                raise SpecError(f"{pid}/{s.get('name')}: role が不正です")
        if not str(p.get("caption") or "").strip() or not str(p.get("judgment") or "").strip():
            raise SpecError(f"{pid}: caption / judgment は必須です")
        if not str(p.get("title") or "").strip():
            raise SpecError(f"{pid}: title は必須です")
        units = {str(s.get("unit") or "") for s in series}
        if len(units) > 1 and form not in ("scatter", "bubble"):     # two (three) measures
            raise SpecError(f"{pid}: 単位の違う系列が混在しています（{sorted(units)}）")
        if form == "line_xy":
            for s in series:
                vals = s.get("values") or []
                if not vals or not all(isinstance(v, dict) and "x" in v and "y" in v for v in vals):
                    raise SpecError(f"{pid}/{s.get('name')}: line_xy の値は {{x, y}} の配列です")
                if len(s.get("basis") or []) != len(vals):
                    raise SpecError(f"{pid}/{s.get('name')}: basis の長さが不一致です")
            # informativeness, as for the other forms: a line through one
            # or two points, or a flat single line, says nothing
            ys = [float(v["y"]) for s in series for v in (s.get("values") or [])
                  if isinstance(v.get("y"), (int, float)) and not isinstance(v.get("y"), bool)]
            if len(ys) < 2:
                raise SpecError(f"{pid}: 値が 1 つしかありません")
            xs = {v.get("x") for s in series for v in (s.get("values") or [])
                  if isinstance(v.get("y"), (int, float)) and not isinstance(v.get("y"), bool)}
            if len(xs) < MIN_LINE_POINTS:
                raise SpecError(f"{pid}: 折れ線（時系列）には {MIN_LINE_POINTS} 時点以上が必要です"
                                f"（{len(xs)} 時点）。棒グラフか表にしてください")
            if len(series) == 1 and _cv(ys) < MIN_CV:
                raise SpecError(f"{pid}: 値がすべて同じです")
            continue
        if form in STAGE1_FORMS:
            _validate_stage1(pid, p, form, series)
            continue
        if form in STAGE2_FORMS:
            _validate_stage2(pid, p, form, series)
            continue
        if form in STAGE3_FORMS:
            _validate_stage3(pid, p, form, series)
            continue
        if form in STAGE4_FORMS:
            _validate_stage4(pid, p, form, series)
            continue
        if form in STAGE5_FORMS:
            _validate_stage5(pid, p, form, series)
            continue
        labels = p.get("labels") or []
        if len(labels) < 1:
            raise SpecError(f"{pid}: ラベルがありません")
        for s in series:
            vals = s.get("values") or []
            if len(vals) != len(labels):
                raise SpecError(f"{pid}/{s.get('name')}: ラベル数と値数が不一致です（{len(labels)} vs {len(vals)}）")
            if len(s.get("basis") or []) != len(vals):
                raise SpecError(f"{pid}/{s.get('name')}: basis の長さが不一致です")
            numeric = [float(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if not numeric:
                raise SpecError(f"{pid}/{s.get('name')}: 値がすべて空です")
        hl = p.get("highlight")
        if hl is not None:
            if not isinstance(hl, list) or any(h not in labels for h in hl):
                raise SpecError(f"{pid}: highlight にラベルにない項目があります")
            if len(series) != 1:
                # highlight is a single-series device (the prompt says so);
                # on a multi-series panel it would recolour every series
                # while the legend keeps the role colours
                p.pop("highlight", None)
        # informativeness: a single series that is flat or a single point
        # says nothing (the old pipeline drew those by the dozen)
        all_numeric = [float(v) for s in series for v in (s.get("values") or [])
                       if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if len(all_numeric) < 2:
            raise SpecError(f"{pid}: 値が 1 つしかありません")
        if len(series) == 1 and not form.startswith("stacked") and len(all_numeric) < MIN_BAR_CATEGORIES:
            # two bars of one series are a sentence, not a chart
            raise SpecError(f"{pid}: 単一系列の棒グラフには {MIN_BAR_CATEGORIES} 項目以上が必要です"
                            f"（{len(all_numeric)} 項目）。本文で述べるか他の系列と組み合わせてください")
        if len(series) == 1 and not form.startswith("stacked") and _cv(all_numeric) < MIN_CV:
            raise SpecError(f"{pid}: 値がすべて同じです")


def validate_panels(panels: List[Dict[str, Any]], data: Dict[str, Any],
                    max_panels: Optional[int] = None,
                    stats: Optional[Dict[str, Any]] = None,
                    style: Optional[str] = None,
                    new_forms: bool = False,
                    ) -> Tuple[List[Dict[str, Any]], List[Tuple[Dict[str, Any], str]]]:
    """Resolve + validate panel by panel: (valid resolved panels, rejected
    [(panel, reason)]). One bad panel never discards the others.
    ``stats["over_limit"]`` counts the panels left unchecked once
    ``max_panels`` valid ones were found.

    ``new_forms`` (enhanced only): the final form of each panel is
    decided here, before resolve, by the eligibility gates over the data
    (``forms.choose_form``): a new form the data does not fit falls back
    or is rejected, an old form over data in a new form's exact shape is
    replaced. ``form_requested`` keeps what the LLM asked for and
    ``form_reason`` says why the drawn form differs."""
    new_forms = bool(new_forms) and style == "enhanced"
    valid: List[Dict[str, Any]] = []
    rejected: List[Tuple[Dict[str, Any], str]] = []
    seen: set = set()
    ids: set = set()
    for p in panels:
        swapped = ""                # 'requested→final（reason）: ' once a form was replaced
        try:
            if new_forms:
                requested, pid = p.get("form"), p.get("id")
                keys = [s["values_ref"] for s in (p.get("series") or [])
                        if isinstance(s, dict) and isinstance(s.get("values_ref"), str)]
                emphasis = [s.get("values_ref") for s in (p.get("series") or [])
                            if isinstance(s, dict) and s.get("role") == "emphasis"]
                final, why, fail = stage1.choose_form(
                    requested, keys, data, bool(p.get("highlight")),
                    " ".join(str(p.get(k) or "") for k in ("title", "caption", "judgment")),
                    emphasis=emphasis[0] if len(emphasis) == 1 else None)
                if fail:
                    raise SpecError(f"{pid}: {requested} の条件を満たしません（{fail}）")
                if final != requested:
                    swapped = f"{requested}→{final}（{why}）: "
                q = dict(p, form=final)
                if requested == "bubble" and final == "scatter":
                    # the size measure is dropped: the pair that is left
                    q["series"] = [s for s in (p.get("series") or []) if isinstance(s, dict)
                                   and isinstance(s.get("values_ref"), str)][:2]
                r = resolve([q], data, new_forms=True)
                r[0].pop("form_reason", None)
                if final != requested:
                    r[0]["form_reason"] = why
            else:
                r = resolve([p], data)
            # the form the LLM asked for (chart_yield.json: requested vs
            # drawn). Both keys are the pipeline's own: an LLM-written one
            # is never kept (form_rendered is set by the renderer only)
            r[0].pop("form_rendered", None)
            r[0]["form_requested"] = p.get("form")
            validate(r, style=style, new_forms=new_forms)
            pid = str(r[0].get("id"))
            if pid in ids:          # two panels, one PNG path / canvas id
                raise SpecError(f"{pid}: id が重複しています")
            # the same series in the same form twice says nothing new
            sig = (r[0].get("form"), r[0].get("labels_ref"),
                   tuple(sorted(str(s.get("values_ref")) for s in r[0].get("series") or [])))
            if sig in seen:
                raise SpecError(f"{pid}: 同じ系列・同じ形式のパネルが重複しています")
            seen.add(sig)
            ids.add(pid)
            valid.append(r[0])
        except SpecError as e:
            rejected.append((p, swapped + str(e)))
        except Exception as e:                      # malformed JSON shapes
            rejected.append((p, f"{swapped}{type(e).__name__}: {e}"))
        if max_panels is not None and len(valid) >= max_panels:
            break
    if stats is not None:
        stats["over_limit"] = max(0, len(panels) - len(valid) - len(rejected))
    return valid, rejected


def panel_semantics(panel: Dict[str, Any]) -> Dict[str, Any]:
    """The verifiable content of a resolved panel (joins the semantic
    manifest; a changed number after the freeze changes the hash)."""
    series: Dict[str, List[Any]] = {}
    detail: List[Dict[str, Any]] = []
    for s in panel.get("series") or []:
        name = str(s.get("name") or s.get("values_ref") or "")
        base, n = name, 2
        while name in series:                    # two series with one display name
            name = f"{base} ({n})"; n += 1
        vals = s.get("values") or []
        # line_xy points are {x, y}: keep them readable in the verified text
        series[name] = [f"{v.get('x')}:{v.get('y')}" if isinstance(v, dict) else v for v in vals]
        detail.append({"name": name, "role": s.get("role"), "values_ref": s.get("values_ref"),
                       "basis": list(s.get("basis") or [])})
    out = {
        "form": panel.get("form"),
        "title": panel.get("title"),
        "unit": panel.get("unit"),
        "labels": list(panel.get("labels") or []),
        # {name: values} — the shape the semantic manifest verifies/freezes
        "series": series,
        "series_detail": detail,
        "highlight": list(panel.get("highlight") or []),
        "caption": panel.get("caption"),
        "judgment": panel.get("judgment"),
    }
    if panel.get("form") in ("scatter", "bubble"):
        # two measures, two units: each axis says its own (never one
        # unit for both)
        out.update({"unit": None, "x_axis": f"{panel.get('x_title')}（{panel.get('x_unit')}）",
                    "y_axis": f"{panel.get('y_title')}（{panel.get('y_unit')}）",
                    "highlight": [panel["emphasis"]] if panel.get("emphasis") else []})
        if panel.get("form") == "bubble":
            # the third measure and its unit: what the area of a circle is
            out["size_axis"] = stage1.bubble_size_note(panel.get("size_title"), panel.get("size_unit"))
    elif panel.get("form") == "rank":
        # the computed ranks, named as what they are, next to the values
        n = panel.get("n")
        for name, s in zip(list(series), panel.get("series") or []):
            series[f"{name}（図の {n} 系列の中での順位）"] = list(s.get("ranks") or [])
    elif panel.get("form") == "flow":
        # entity x part: every cell is in "series"; the node totals are
        # sums of those cells and are not part of the verified content
        out["highlight"] = [panel["emphasis"]] if panel.get("emphasis") else []
    return out
