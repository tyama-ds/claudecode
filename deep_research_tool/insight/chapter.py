"""
The 考察 chapter (stage C design §8): written by the program from the
record, never by the LLM.

- ``insight_section_key`` picks the chapter key (after the plan's last
  numbered chapter);
- ``render_insight_chapter`` writes the Markdown: one layer label per
  line, ``[SOURCE n]`` only on 【事実】 lines, ASCII formulas, the fixed
  introduction, hypotheses ordered 裏づけあり → 反証あり → 未確認, the 要点
  rules and the size cap (whole items dropped, never cut). It also writes
  ``record["chapter"]`` (characters, printed ids, sources, dropped ids);
- ``validate_layers`` checks a chapter against the seven rules of §8.3.
  The chapter is shipped only when it returns [].

Only ``##`` / ``###`` headings and ``- `` / ``  - `` bullets are written:
V1 flattens nested bullets, so every line names its own layer.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .calc import chapter_phrase, display_value, fact_text, recompute
from .crosscheck import GAP_KINDS, select_printed
from .labels import (BACKREF, CALC_CONDITIONS, CALC_COUNTED, CALC_FORMULA, CALC_REASONS, CONTINUATIONS,
                     FALLBACK_KEY, HEADINGS, HYP_DISCONFIRM, HYP_HOW, HYP_IF_TRUE, HYP_RESULT,
                     HYPOTHESIS_KEYS, INLINE_CLOSE, INLINE_FORMULA, INTRO, LABELS, MARKERS, QUOTES,
                     RESULT_WORDS, SECTION_ORDER, clean_inline, label_pattern, lang_of, lens_display)
from .models import VERDICT_LABEL, facts_by_id

# finding kinds per section (a margin change found by the ratio rule is a
# computed change, not a tension between chapters)
COMBINED_KINDS = frozenset(("growth", "stated_vs_implied", "pace", "share", "sum_vs_total", "share_change",
                            "ratio", "per_unit", "per_unit_spread"))
TENSION_KINDS = frozenset(("discrepancy", "numeric_tension", "direction_conflict", "statement_tension"))
QUOTE_KINDS = frozenset(("direction_conflict", "statement_tension"))
# kinds whose fact lines name the chapter the value comes from
_CHAPTER_KINDS = frozenset(("discrepancy", "numeric_tension"))
# explanation codes that only route a finding to its section (not printed)
_ROUTING_CODES = frozenset(("margin_change",))

# hypotheses keep at least this share of the cap while findings are dropped
HYPOTHESIS_SHARE = 0.4
# at most this many basis lines under a hypothesis
MAX_BASIS_LINES = 3
# at most this many key points
MAX_KEY_POINTS = 3
VERDICT_ORDER = {"supported": 0, "refuted": 1, "unconfirmed": 2}

# 図N / 表N (not the 表 of 発表 / 公表 / 代表 / 年表, nor the 図 of 意図 /
# 企図): the same rule as the hypothesis screening (insight.rank)
FIGURE_REF = re.compile(r"(?<![意企])図\s*\d|(?<![発公代年])表\s*\d")
_LABEL_LIKE = re.compile(r"【[^】]*】")
_SOURCE_TAG = re.compile(r"\[SOURCE\s*(\d+)\]")
_SRC_TOKEN = re.compile("\x00([^\x00]*)\x00")
_ID_TOKEN = re.compile(r"(?<![A-Za-z0-9])(?:[fkx]\d{3,}|h\d{2,}|c\d{4,})(?![0-9])")


# ----------------------------------------------------------------------
# the key
# ----------------------------------------------------------------------

def insight_section_key(plan_top_ids: Iterable[str], taken: Iterable[str] = (), language: str = "ja") -> str:
    """str(max numeric top-level plan id + 1), skipping taken keys; the
    fallback is "考察" ("Analysis" in English) when the plan has no
    numeric chapter id (then "考察2", … when that is taken too)."""
    taken_set = {str(t) for t in taken or ()}
    numbers = [int(s) for s in (str(i).strip() for i in plan_top_ids or ()) if re.fullmatch(r"\d+", s)]
    if numbers:
        n = max(numbers) + 1
        while str(n) in taken_set:
            n += 1
        return str(n)
    base = FALLBACK_KEY[lang_of(language)]
    key, n = base, 2
    while key in taken_set:
        key, n = f"{base}{n}", n + 1
    return key


def chapter_heading(key: Any, language: str = "ja") -> str:
    """'## 7. 考察 ― …' for a numeric key, '## 考察 ― …' otherwise."""
    lang = lang_of(language)
    title = HEADINGS[lang]["title"]
    k = str(key or "").strip()
    return f"## {k}. {title}" if re.fullmatch(r"\d+", k) else f"## {title}"


def chapter_title(language: str = "ja") -> str:
    return HEADINGS[lang_of(language)]["title"]


# ----------------------------------------------------------------------
# text helpers
# ----------------------------------------------------------------------

# control characters (the NUL of the source placeholders among them)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _text(value: Any, max_len: int = 0) -> str:
    """Program or external text for a line: '->' as an arrow, markdown
    characters and control characters removed, layer-like brackets
    neutralised."""
    s = _CONTROL.sub(" ", str(value if value is not None else "")).replace("->", "→")
    s = clean_inline(s, max_len)
    return s.replace("【", "［").replace("】", "］")


def _quote_text(value: Any, max_len: int = 0) -> str:
    """A quoted passage: never rewritten, only CUT. Markdown characters,
    HTML tags and a lone '<', control characters, layer-like brackets and
    図N / 表N are cut out and the pieces joined with '…' (the quote rule
    of the checks: verbatim pieces in order)."""
    s = _CONTROL.sub("…", str(value if value is not None else ""))
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"<[^>]{0,200}>", "…", s)
    s = s.replace("<", "…")
    s = _LABEL_LIKE.sub("…", s)
    s = FIGURE_REF.sub("…", s)
    s = re.sub(r"[*_#>|\[\]`]", "…", s)
    pieces = [p.strip() for p in s.split("…")]
    s = "…".join(p for p in pieces if p)
    if max_len and len(s) > max_len:
        s = s[:max(0, max_len - 1)] + "…"
    return s


def _formula(value: Any) -> str:
    """A program-written ASCII formula (markdown characters that could
    turn it into markup are removed)."""
    return re.sub(r"[|\[\]`#]", "", str(value or "")).strip()


def _clean_query(value: Any) -> str:
    s = _ID_TOKEN.sub(" ", _text(value, 60))
    s = re.sub(r"[「」『』\u201c\u201d\"]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _pick(d: Dict[str, Any], key: str, lang: str) -> Any:
    """``d[key + '_en']`` in English when it is there, else ``d[key]``."""
    if lang == "en" and d.get(f"{key}_en"):
        return d.get(f"{key}_en")
    return d.get(key)


def _src(url: str) -> str:
    """A placeholder for the [SOURCE n] of ``url`` (numbered in document
    order when the chapter is assembled)."""
    return f"\x00{url}\x00"


def _period(f: Dict[str, Any], lang: str) -> str:
    span = f.get("span")
    if isinstance(span, (list, tuple)) and len(span) == 2:
        return f"{span[0]}-{span[1]}" + ("年" if lang == "ja" else "")
    year = f.get("year")
    if f.get("granularity") == "annual" and year is not None:
        if lang == "en":
            return f"FY{year}" if f.get("fiscal") else str(year)
        return f"{year}年度" if f.get("fiscal") else f"{year}年"
    return _text(f.get("period"), 40)


# ----------------------------------------------------------------------
# lines
# ----------------------------------------------------------------------

class _Lines:
    """The lines of one item and the sources they cite."""

    def __init__(self) -> None:
        self.top = ""
        self.children: List[str] = []
        self.sources: Dict[str, Dict[str, str]] = {}
        self.calcs: List[str] = []

    def cite(self, url: str, evidence_id: str, title: str) -> str:
        url = _CONTROL.sub("", str(url or ""))
        self.sources.setdefault(url, {"evidence_id": evidence_id, "url": url, "title": title})
        return _src(url)


class _Ctx:
    def __init__(self, record: Dict[str, Any], lang: str):
        self.record = record
        self.lang = lang
        self.labels = LABELS[lang]
        self.cont = CONTINUATIONS[lang]
        self.facts = facts_by_id(record.get("facts"))
        self.calcs = {str(c.get("id")): c for c in record.get("calcs") or [] if isinstance(c, dict) and c.get("id")}
        self.findings = {str(x.get("id")): x for x in record.get("findings") or []
                         if isinstance(x, dict) and x.get("id")}
        self.statements = {str(s.get("id")): s for s in record.get("statements") or []
                           if isinstance(s, dict) and s.get("id")}


def _fact_body(f: Dict[str, Any], lang: str, with_chapter: bool) -> str:
    entity = _text(f.get("entity"), 60)
    metric = _text(f.get("metric") or f.get("metric_key"), 60)
    name = f"{entity} {metric}" if entity else metric
    forecast = ("（見通し）" if lang == "ja" else " (forecast)") if f.get("forecast") else ""
    body = f"{name} {_period(f, lang)}{forecast}: {_text(fact_text(f, lang), 40)}"
    if with_chapter:
        chapter = chapter_phrase(f.get("sections") or [], lang)
        if chapter:
            body += f"（{_text(chapter)}）" if lang == "ja" else f" ({_text(chapter)})"
    return body


def _fact_line(ctx: _Ctx, out: _Lines, fid: str, *, marker: str = "", with_chapter: bool = False) -> Optional[str]:
    f = ctx.facts.get(str(fid))
    if not f or not f.get("url"):
        return None
    tag = out.cite(str(f["url"]), str(f.get("evidence_id") or ""), _text(f.get("title"), 200))
    return f"{ctx.labels['fact']}{marker}{_fact_body(f, ctx.lang, with_chapter)} {tag}"


def _source_of(item: Dict[str, Any]) -> Optional[Tuple[str, str, str]]:
    """(url, evidence id, title) of a statement or a quote: the resolved
    ``source`` the runner stored, else its own evidence id and url."""
    src = item.get("source") if isinstance(item.get("source"), dict) else None
    if src and src.get("url"):
        return str(src["url"]), str(src.get("evidence_id") or ""), str(src.get("title") or "")
    url = item.get("url") or next(iter(item.get("urls") or []), "")
    eid = item.get("evidence_id") or next(iter(item.get("evidence_ids") or []), "")
    if url and eid:
        return str(url), str(eid), str(item.get("title") or "")
    return None


def _quoted(text: str, lang: str) -> str:
    left, right = QUOTES[lang]
    return f"{left}{text}{right}"


def _quote_line(ctx: _Ctx, out: _Lines, item: Dict[str, Any], *, marker: str = "",
                section: Any = None) -> Optional[str]:
    src = _source_of(item)
    text = _quote_text(item.get("text"), 200)
    if not src or not text:
        return None
    url, eid, title = src
    tag = out.cite(url, eid, _text(title, 200))
    chapter = chapter_phrase([section], ctx.lang) if section else ""
    where = ""
    if chapter:
        where = f"（{_text(chapter)}）" if ctx.lang == "ja" else f" ({_text(chapter)})"
    return f"{ctx.labels['fact']}{marker}{_quoted(text, ctx.lang)}{where} {tag}"


def _is_count(calc: Dict[str, Any]) -> bool:
    return str(calc.get("rule") or "") == "count"


def _inline_calc(ctx: _Ctx, calc: Dict[str, Any], head: str) -> Optional[str]:
    """'【計算】<head>（式: …）' or '…（数え方: …）'."""
    open_formula, open_count = INLINE_FORMULA[ctx.lang]
    close = INLINE_CLOSE[ctx.lang]
    if _is_count(calc):
        method = _text(_pick(calc, "method", ctx.lang), 200)
        if not method:
            return None
        return f"{ctx.labels['calc']}{head}{open_count}{method}{close}"
    formula = _formula(calc.get("formula"))
    if not formula:
        return None
    return f"{ctx.labels['calc']}{head}{open_formula}{formula}{close}"


def _calc_head(ctx: _Ctx, calc: Dict[str, Any]) -> str:
    label = _text(_pick(calc, "label", ctx.lang), 200)
    if _is_count(calc):
        return label
    display = _text(_pick(calc, "display", ctx.lang), 40)
    return f"{label}: {display}" if display else label


def _conditions(calc: Dict[str, Any], lang: str) -> str:
    conds = [_text(c, 120) for c in (_pick(calc, "conditions", lang) or []) if str(c or "").strip()]
    caveats = [_text(c, 120) for c in (_pick(calc, "caveats", lang) or []) if str(c or "").strip()]
    if lang == "ja":
        sentences = (["、".join(conds)] if conds else []) + caveats
        return "。".join(s.rstrip("。") for s in sentences) + "。" if sentences else ""
    sentences = (["; ".join(conds)] if conds else []) + caveats
    return ". ".join(s.rstrip(".") for s in sentences) + "." if sentences else ""


def _finding_item(ctx: _Ctx, fnd: Dict[str, Any]) -> Optional[_Lines]:
    """The lines of one finding, or None when it cannot be printed (a
    missing calc or source, a figure / table number in its text)."""
    lang = ctx.lang
    kind = str(fnd.get("kind") or "")
    calcs = [ctx.calcs.get(str(c)) for c in fnd.get("calcs") or []]
    if not calcs or any(c is None for c in calcs):
        return None
    out = _Lines()
    title = _text(_pick(fnd, "title", lang), 300)
    if not title:
        return None
    out.top = f"{ctx.labels['calc']}{title}"
    main = calcs[0]
    out.calcs.append(str(main["id"]))
    if _is_count(main):
        method = _text(_pick(main, "method", lang), 300)
        if not method:
            return None
        out.children.append(f"{ctx.cont['calc'][CALC_COUNTED]} {method}")
    else:
        formula = _formula(main.get("formula"))
        if not formula:
            return None
        out.children.append(f"{ctx.cont['calc'][CALC_FORMULA]} {formula}")
        conditions = _conditions(main, lang)
        if conditions:
            out.children.append(f"{ctx.cont['calc'][CALC_CONDITIONS]} {conditions}")
    # margin_change only routes the finding to its section; it explains nothing.
    reasons = [_text(_pick(e, "text", lang), 120) for e in fnd.get("explanations") or []
               if isinstance(e, dict) and e.get("code") not in _ROUTING_CODES]
    reasons = [r for r in reasons if r]
    if reasons:
        sep = "／" if lang == "ja" else "; "
        out.children.append(f"{ctx.cont['calc'][CALC_REASONS]} {sep.join(reasons)}")
    for calc in calcs[1:]:
        if calc is main or _is_count(calc):
            continue
        line = _inline_calc(ctx, calc, _calc_head(ctx, calc))
        if line is None:
            return None
        out.children.append(line)
        out.calcs.append(str(calc["id"]))
    with_chapter = kind in _CHAPTER_KINDS
    for fid in fnd.get("facts") or []:
        line = _fact_line(ctx, out, fid, with_chapter=with_chapter)
        if line is None:
            return None
        out.children.append(line)
    if kind in QUOTE_KINDS:
        quotes = [q for q in fnd.get("quotes") or [] if isinstance(q, dict)]
        if len(quotes) < 2:
            return None
        for q in quotes:
            line = _quote_line(ctx, out, q, section=q.get("section"))
            if line is None:
                return None
            out.children.append(line)
    if any(FIGURE_REF.search(line) for line in [out.top] + out.children):
        return None
    return out


def _finding_section(fnd: Dict[str, Any]) -> str:
    kind = str(fnd.get("kind") or "")
    if kind in GAP_KINDS:
        return "gaps"
    if kind == "numeric_tension" and any(e.get("code") == "margin_change" for e in fnd.get("explanations") or []
                                         if isinstance(e, dict)):
        return "combined"
    if kind in TENSION_KINDS:
        return "tension"
    return "combined"


# ----------------------------------------------------------------------
# hypotheses
# ----------------------------------------------------------------------

_REASON_TEXT = {
    "ja": {"supported": "次の記述が仮説と整合する",
           "refuted": "次の記述が仮説と合わない",
           "insufficient": "判断できる記述は見つかりませんでした",
           "no_material": "確かめる材料が見つかりませんでした",
           "no_web_search": "集めた資料の中に確かめる材料が見つかりませんでした",
           "quote_not_found": "判定の根拠の文が資料の中に見つかりませんでした",
           "quote_unrelated": "判定の根拠の文が仮説と関係しませんでした",
           "same_source_as_basis": "裏づけの記述が、仮説のもとにした出典と同じでした",
           "judge_failed": "判定を得られませんでした",
           "search_error": "検索に失敗しました",
           "deadline": "時間の目安に達したため確かめていません",
           "not_registered": "見つかった記述を出典として登録できませんでした",
           "instructions_in_material": "資料に判定への指示のような文があったため、その資料は使いませんでした",
           "": "判断できる記述は見つかりませんでした"},
    "en": {"supported": "the passage below is consistent with the hypothesis",
           "refuted": "the passage below contradicts the hypothesis",
           "insufficient": "no passage allowed a judgement",
           "no_material": "no material to check it was found",
           "no_web_search": "the collected material held nothing to check it",
           "quote_not_found": "the quoted sentence was not found in the material",
           "quote_unrelated": "the quoted sentence was not about the hypothesis",
           "same_source_as_basis": "the supporting passage came from a source the hypothesis was based on",
           "judge_failed": "no judgement was obtained",
           "search_error": "the search failed",
           "deadline": "not checked because the time budget was reached",
           "not_registered": "the passage found could not be registered as a source",
           "instructions_in_material": "the material held text addressed to the checking model, so it was not used",
           "": "no passage allowed a judgement"},
}


def hypothesis_verdict(h: Dict[str, Any]) -> str:
    check = h.get("check") if isinstance(h.get("check"), dict) else None
    verdict = str((check or {}).get("verdict") or "unconfirmed")
    return verdict if verdict in VERDICT_ORDER else "unconfirmed"


def hypothesis_statement(h: Dict[str, Any]) -> str:
    """The statement as the chapter prints it."""
    return _text(h.get("statement"), 200)


def _lens_name(lens_id: str, lang: str) -> str:
    from .lenses import LENSES
    lens = LENSES.get(str(lens_id)) or {}
    name = lens.get("name_en" if lang == "en" else "name_ja") or str(lens_id or "")
    return _text(lens_display(name), 60)


def hypothesis_top(h: Dict[str, Any], lang: str) -> str:
    label = LABELS[lang][hypothesis_verdict(h)]
    lens = _lens_name(h.get("lens"), lang)
    statement = hypothesis_statement(h)
    if lang == "en":
        return f"{label}(viewpoint: {lens}) {statement}"
    return f"{label}（視点: {lens}）{statement}"


def _how_checked(ctx: _Ctx, check: Dict[str, Any]) -> Optional[str]:
    pages = [p for p in check.get("pages") or [] if isinstance(p, dict)]
    reason = str(check.get("reason") or "")
    searched = bool(check.get("searched"))
    if reason == "deadline" and not pages and not searched:
        return None
    query = _clean_query(check.get("query"))
    n = len(pages)
    from_locker = sum(1 for p in pages if p.get("origin") == "locker")
    prefix = ctx.cont["hypothesis"][HYP_HOW]
    if ctx.lang == "en":
        if searched and query:
            if n:
                extra = f" ({from_locker} of them from the collected material)" if from_locker else ""
                return f'{prefix} searched for "{query}" and read {n} page(s){extra}'
            return f'{prefix} searched for "{query}"; no readable page was found'
        if n:
            return f"{prefix} looked in the collected material and read {n} page(s)"
        return f"{prefix} looked in the collected material; no related page was found"
    if searched and query:
        if n:
            extra = f"（うち集めた資料 {from_locker} ページ）" if from_locker else ""
            return f"{prefix} 「{query}」で検索し、{n} ページを読んだ{extra}"
        return f"{prefix} 「{query}」で検索したが、読めるページは見つからなかった"
    if n:
        return f"{prefix} 集めた資料の中で探し、{n} ページを読んだ"
    return f"{prefix} 集めた資料の中で探したが、関係するページは見つからなかった"


def _result_line(ctx: _Ctx, verdict: str, reason: str) -> str:
    texts = _REASON_TEXT[ctx.lang]
    if verdict in ("supported", "refuted"):
        why = texts[verdict]
    else:
        why = texts.get(reason, texts[""])
    word = RESULT_WORDS[ctx.lang][verdict]
    prefix = ctx.cont["hypothesis"][HYP_RESULT]
    if verdict in ("supported", "refuted"):
        # the direction is the judge model's call; the program checked the quote
        why = f"LLM の判定: {why}" if ctx.lang == "ja" else f"the LLM's judgement: {why}"
    return f"{prefix} {word}（{why}）" if ctx.lang == "ja" else f"{prefix} {word} ({why})"


def _basis_lines(ctx: _Ctx, out: _Lines, h: Dict[str, Any],
                 printed: Optional[Dict[str, str]] = None) -> List[str]:
    """The basis lines of a hypothesis. A finding printed above (``printed``:
    finding id -> its section) is pointed to, not repeated with its
    formula."""
    marker = MARKERS[ctx.lang]["basis"]
    lines: List[str] = []
    for ref in h.get("because") or []:
        if len(lines) >= MAX_BASIS_LINES:
            break
        ref = str(ref)
        line = None
        if ref in ctx.findings:
            fnd = ctx.findings[ref]
            calcs = [ctx.calcs.get(str(c)) for c in fnd.get("calcs") or []]
            title = _text(_pick(fnd, "title", ctx.lang), 300)
            if printed and ref in printed and title:
                left, right = BACKREF[ctx.lang]
                line = f"{ctx.labels['calc']}{marker}{title}{left}{HEADINGS[ctx.lang][printed[ref]]}{right}"
            elif calcs and calcs[0] is not None:
                line = _inline_calc(ctx, calcs[0], marker + title)
                if line is not None:
                    out.calcs.append(str(calcs[0]["id"]))
        elif ref in ctx.calcs:
            calc = ctx.calcs[ref]
            line = _inline_calc(ctx, calc, marker + _calc_head(ctx, calc))
            if line is not None:
                out.calcs.append(ref)
        elif ref in ctx.facts:
            line = _fact_line(ctx, out, ref, marker=marker)
        elif ref in ctx.statements:
            line = _quote_line(ctx, out, ctx.statements[ref], marker=marker)
        if line is not None and not FIGURE_REF.search(line):
            lines.append(line)
    return lines


def _hypothesis_item(ctx: _Ctx, h: Dict[str, Any], printed: Optional[Dict[str, str]] = None) -> Optional[_Lines]:
    check = h.get("check") if isinstance(h.get("check"), dict) else None
    statement = hypothesis_statement(h)
    if not statement or check is None:
        return None
    verdict = hypothesis_verdict(h)
    out = _Lines()
    out.top = hypothesis_top(h, ctx.lang)
    hc = ctx.cont["hypothesis"]
    if_true = _text(h.get("if_true"), 200)
    if if_true:
        out.children.append(f"{hc[HYP_IF_TRUE]} {if_true}")
    disconfirm = _text(h.get("disconfirm"), 200)
    if disconfirm:
        out.children.append(f"{hc[HYP_DISCONFIRM]} {disconfirm}")
    out.children.extend(_basis_lines(ctx, out, h, printed))
    how = _how_checked(ctx, check)
    if how:
        out.children.append(how)
    out.children.append(_result_line(ctx, verdict, str(check.get("reason") or "")))
    if verdict in ("supported", "refuted"):
        quote = check.get("quote") if isinstance(check.get("quote"), dict) else None
        if not quote or not quote.get("url") or not quote.get("evidence_id"):
            return None
        line = _quote_line(ctx, out, {"text": quote.get("text"), "url": quote.get("url"),
                                      "evidence_id": quote.get("evidence_id"), "title": quote.get("title")},
                           marker=MARKERS[ctx.lang]["found"])
        if line is None:
            return None
        out.children.append(line)
    if any(FIGURE_REF.search(line) for line in [out.top] + out.children):
        return None
    return out


# ----------------------------------------------------------------------
# the limits section
# ----------------------------------------------------------------------

def _log_name(record: Dict[str, Any], lang: str) -> str:
    sid = str(record.get("session_id") or "").strip()
    if sid and re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", sid):
        return f"insight_{sid}.md"
    return "考察の作業ログ" if lang == "ja" else "the analysis log"


def _skip_reasons(record: Dict[str, Any]) -> List[str]:
    return [str(s.get("reason") or "") for s in record.get("skipped") or []
            if isinstance(s, dict) and s.get("what") == "hypotheses"]


def _limits_lines(record: Dict[str, Any], lang: str, *, model_name: str, printed_hyps: Sequence[Dict[str, Any]],
                  printed_findings: Sequence[Dict[str, Any]], dropped: Dict[str, List[str]]) -> List[str]:
    hyps = [h for h in record.get("hypotheses") or [] if isinstance(h, dict)]
    selected = [h for h in hyps if h.get("status") == "selected"]
    others = len(hyps) - len(selected)
    model = _text(model_name or (record.get("model") or {}).get("lens") or "", 80)
    log = _log_name(record, lang)
    reasons = set(_skip_reasons(record))
    ja = lang == "ja"
    lines: List[str] = [
        "計算は単位・期間・範囲・通貨がそろう値どうしだけです。通貨の換算・物価の調整・補間はしていません。" if ja else
        "Calculations combine only values with the same unit, period, scope and currency. There is no currency "
        "conversion, no inflation adjustment and no interpolation."]
    if hyps:
        who = (f"LLM（{model}）" if model else "LLM ") if ja else (f"an LLM ({model})" if model else "an LLM")
        if ja:
            text = f"仮説は {who}が台帳を読んで立てたもので、質はモデルに左右されます。"
        else:
            text = f"The hypotheses were proposed by {who} reading the ledger; their quality depends on the model."
        if selected:
            if ja:
                text += f"確かめたのは上位 {len(selected)} 件で" + (f"、ほかの {others} 件は {log} にあります。"
                                                              if others else "す。")
            else:
                text += f" The top {len(selected)} were checked" + (f"; the other {others} are in {log}."
                                                                    if others else ".")
        else:
            text += (f"採用の条件を満たす仮説はありませんでした（{len(hyps)} 件は {log} にあります）。" if ja else
                     f" None met the conditions for use (the {len(hyps)} proposed are in {log}).")
        lines.append(text)
        if any(hypothesis_verdict(h) in ("supported", "refuted") for h in printed_hyps):
            judge = _text((record.get("model") or {}).get("judge") or model_name or "", 80)
            jwho = (f"LLM（{judge}）" if judge else "LLM ") if ja else (f"an LLM ({judge})" if judge else "an LLM")
            lines.append(f"「裏づけあり」「反証あり」の向きは {jwho}の判定です。プログラムが確かめたのは、引用した文が資料に"
                         "そのまま在ることと、仮説と語を共有することだけです（判定への指示のような文を含む資料は使っていません）。"
                         if ja else
                         f"Whether a passage supports or refutes a hypothesis is the judgement of {jwho}. The program "
                         "only checked that the quoted sentence is in the material word for word and shares words "
                         "with the hypothesis (material with text addressed to the checking model was not used).")
        late = sum(1 for h in selected if ((h.get("check") or {}).get("reason") == "deadline"))
        if late:
            lines.append(f"時間の目安に達したため、仮説 {late} 件は確かめていません。" if ja else
                         f"Hypotheses left unchecked because the time budget was reached: {late}.")
    runs = [r for r in record.get("lenses") or [] if isinstance(r, dict)]
    skipped_lenses = sum(1 for r in runs if r.get("status") == "skipped_time")
    if skipped_lenses:
        lines.append(f"時間の目安に達したため、視点 {skipped_lenses} 件は使っていません。" if ja else
                     f"Viewpoints left unused because the time budget was reached: {skipped_lenses}.")
    called = [r for r in runs if r.get("status") in ("ok", "no_json", "failed")]
    if called and not any(int(r.get("kept") or 0) for r in called):
        lines.append("仮説を LLM から得られなかったため、計算の層だけを載せました。" if ja else
                     "No usable hypothesis was obtained from the LLM, so only the calculation layer is shown.")
    if "time_budget" in reasons:
        lines.append("時間の目安を超えたため、仮説を省きました。" if ja else
                     "The hypotheses were left out because the time budget was exceeded.")
    elif "start_gate" in reasons:
        lines.append("時間の目安に近いため、仮説を省きました。" if ja else
                     "The hypotheses were left out because the time budget was nearly used up.")
    elif "deadline" in reasons:
        lines.append("時間の目安に達したため、仮説を省きました。" if ja else
                     "The hypotheses were left out because the time budget was reached.")
    if "checks_zero" in reasons:
        lines.append("設定で確かめる仮説の数を 0 にしたため、仮説は立てていません。" if ja else
                     "No hypotheses were proposed because the settings allow zero checks.")
    elif "lenses_zero" in reasons:
        lines.append("設定で視点の数を 0 にしたため、仮説は立てていません。" if ja else
                     "No hypotheses were proposed because the settings allow zero viewpoints.")
    if "small_digest" in reasons:
        lines.append("台帳の項目が少ないため、仮説は立てていません。" if ja else
                     "No hypotheses were proposed because the ledger holds too few items.")
    if "no_llm" in reasons:
        lines.append("仮説を立てる LLM を使えなかったため、仮説は立てていません。" if ja else
                     "No hypotheses were proposed because no LLM was available for them.")
    if record.get("status") == "failed":
        lines.append("仮説の段階でエラーが起きたため、計算の層だけを載せました。" if ja else
                     "An error occurred while proposing or checking hypotheses, so only the calculation layer "
                     "is shown.")
    if any(str(f.get("kind")) == "discrepancy" for f in printed_findings):
        lines.append("食い違いの「理由の候補」は出典の属性から挙げたもので、確かめていません。" if ja else
                     "The \"candidate reasons\" for disagreements come from the sources' attributes and were "
                     "not checked.")
    checked = [h for h in printed_hyps if ((h.get("check") or {}).get("reason") != "deadline")]
    if checked and record.get("web_search") is False:
        lines.append("Web を検索しない設定のため、集めた資料の中だけで確かめました。" if ja else
                     "Web search is off in this run, so the hypotheses were checked against the collected "
                     "material only.")
    if ((record.get("inputs") or {}).get("store") or "none") == "none":
        lines.append("数値の抽出が行われていないため、計算の層は記述の突き合わせだけです。" if ja else
                     "No numbers were extracted in this run, so the calculation layer holds only the "
                     "statement checks.")
    n_f, n_h = len(dropped.get("findings") or []), len(dropped.get("hypotheses") or [])
    if n_f or n_h:
        lines.append(f"章の長さの上限のため、計算 {n_f} 件・仮説 {n_h} 件を省きました（{log} にあります）。" if ja else
                     f"To keep the chapter within its length limit, {n_f} calculations and {n_h} hypotheses were "
                     f"left out (they are in {log}).")
    # program text only (the model name is cleaned above): no label, no
    # [SOURCE, no markdown character
    return [re.sub(r"\s+", " ", line).replace("【", "［").replace("】", "］").strip() for line in lines]


# ----------------------------------------------------------------------
# rendering
# ----------------------------------------------------------------------

def _assemble(ctx: _Ctx, items: Dict[str, List[Tuple[Dict[str, Any], _Lines]]], hyps: List[Tuple[Dict[str, Any], _Lines]],
              limits: List[str]) -> Tuple[str, List[Dict[str, Any]], List[str], str]:
    """(markdown, sources, key point lines, hypotheses section text)."""
    lang = ctx.lang
    heads = HEADINGS[lang]
    blocks: Dict[str, List[str]] = {}
    for section in ("combined", "tension", "gaps"):
        lines: List[str] = []
        for _fnd, out in items.get(section) or []:
            lines.append(f"- {out.top}")
            lines.extend(f"  - {c}" for c in out.children)
        blocks[section] = lines
    hyp_lines: List[str] = []
    for _h, out in hyps:
        hyp_lines.append(f"- {out.top}")
        hyp_lines.extend(f"  - {c}" for c in out.children)
    blocks["hypotheses"] = hyp_lines
    # key points: the first line of the top finding and of the top two
    # supported or refuted hypotheses, copied verbatim
    key_points: List[str] = []
    findings = [(f, o) for section in ("combined", "tension", "gaps") for f, o in items.get(section) or []]
    findings.sort(key=lambda t: (str(t[0].get("kind")) in GAP_KINDS, -float(t[0].get("interest") or 0.0),
                                 str(t[0].get("id") or "")))
    if findings:
        key_points.append(findings[0][1].top)
    decided = sorted(((h, o) for h, o in hyps if hypothesis_verdict(h) in ("supported", "refuted")),
                     key=lambda t: (int(t[0].get("rank") or 10 ** 6), str(t[0].get("id") or "")))
    key_points += [o.top for _h, o in decided[:2]]
    # a key point that is the very next line of the chapter is not repeated
    following = next((blocks[s] for s in SECTION_ORDER[SECTION_ORDER.index("key_points") + 1:]
                      if blocks.get(s)), [])
    if following:
        key_points = [line for line in key_points if f"- {line}" != following[0]]
    key_points = key_points[:MAX_KEY_POINTS]
    blocks["key_points"] = [f"- {line}" for line in key_points] if len(key_points) >= 2 else []
    blocks["limits"] = [f"- {line}" for line in limits]

    parts = [chapter_heading(ctx.record.get("key"), lang), "", INTRO[lang]]
    for section in SECTION_ORDER:
        if not blocks.get(section):
            continue
        parts += ["", f"### {heads[section]}"] + blocks[section]
    text = "\n".join(parts).rstrip() + "\n"

    # number the sources in document order
    meta: Dict[str, Dict[str, str]] = {}
    for section in ("combined", "tension", "gaps"):
        for _f, out in items.get(section) or []:
            for url, m in out.sources.items():
                meta.setdefault(url, m)
    for _h, out in hyps:
        for url, m in out.sources.items():
            meta.setdefault(url, m)
    order: Dict[str, int] = {}

    def number(m: "re.Match[str]") -> str:
        url = m.group(1)
        if url not in order:
            order[url] = len(order) + 1
        return f"[SOURCE {order[url]}]"
    text = _SRC_TOKEN.sub(number, text)
    sources = [{"n": n, "evidence_id": meta.get(url, {}).get("evidence_id", ""), "url": url,
                "title": meta.get(url, {}).get("title", "")} for url, n in sorted(order.items(), key=lambda t: t[1])]
    hyp_text = _SRC_TOKEN.sub(lambda m: "[SOURCE 0]", "\n".join(hyp_lines))
    return text, sources, key_points, hyp_text


def _printable(ctx: _Ctx, record: Dict[str, Any]) -> Tuple[List[Tuple[Dict[str, Any], _Lines]],
                                                             List[Tuple[Dict[str, Any], _Lines]]]:
    findings = [f for f in record.get("findings") or [] if isinstance(f, dict) and f.get("id")]
    built = {}
    for f in findings:
        out = _finding_item(ctx, f)
        if out is not None:
            built[str(f["id"])] = out
    printed = select_printed([f for f in findings if str(f["id"]) in built], str(record.get("scale") or "pro"))
    f_items = [(f, built[str(f["id"])]) for f in printed]
    hyps = [h for h in record.get("hypotheses") or [] if isinstance(h, dict) and h.get("status") == "selected"]
    hyps.sort(key=lambda h: (VERDICT_ORDER[hypothesis_verdict(h)], int(h.get("rank") or 10 ** 6),
                             str(h.get("id") or "")))
    h_items = []
    for h in hyps:
        out = _hypothesis_item(ctx, h)
        if out is not None:
            h_items.append((h, out))
    return f_items, h_items


def render_insight_chapter(record: Dict, *, language: str = "ja", max_chars: Optional[int] = None,
                           model_name: str = "") -> Tuple[str, List[Dict]]:
    """(markdown, [{n, evidence_id, url, title}]) of the chapter.

    Returns ("", []) when there is nothing to print (no finding and no
    hypothesis can be printed): the caller then attaches no chapter.
    ``record["chapter"]`` is set to {"chars", "printed": {"findings",
    "hypotheses", "calcs"}, "sources", "dropped": {"findings",
    "hypotheses"}} for the record, the summary and ``validate_layers``."""
    lang = lang_of(language)
    ctx = _Ctx(record, lang)
    f_items, h_items = _printable(ctx, record)
    if not f_items and not h_items:
        record["chapter"] = {"chars": 0, "printed": {"findings": [], "hypotheses": [], "calcs": []},
                             "sources": [], "dropped": {"findings": [], "hypotheses": []}}
        return "", []

    keep_f = list(f_items)
    keep_h = list(h_items)
    dropped: Dict[str, List[str]] = {"findings": [], "hypotheses": []}

    def build() -> Tuple[str, List[Dict[str, Any]], List[str], str]:
        sections: Dict[str, List[Tuple[Dict[str, Any], _Lines]]] = {"combined": [], "tension": [], "gaps": []}
        for f, out in keep_f:
            sections[_finding_section(f)].append((f, out))
        # a hypothesis points to a finding printed above instead of repeating it
        printed = {str(f.get("id")): _finding_section(f) for f, _o in keep_f}
        for i, (h, _o) in enumerate(keep_h):
            again = _hypothesis_item(ctx, h, printed)
            if again is not None:
                keep_h[i] = (h, again)
        limits = _limits_lines(record, lang, model_name=model_name, printed_hyps=[h for h, _o in keep_h],
                               printed_findings=[f for f, _o in keep_f], dropped=dropped)
        return _assemble(ctx, sections, keep_h, limits)

    md, sources, key_points, hyp_text = build()
    cap = int(max_chars) if max_chars else 0
    if cap and len(md) > cap:
        def interest(t: Tuple[Dict[str, Any], _Lines]) -> Tuple[float, str]:
            return (float(t[0].get("interest") or 0.0), str(t[0].get("id") or ""))
        top_finding = None
        non_gap = [t for t in keep_f if str(t[0].get("kind")) not in GAP_KINDS]
        if non_gap:
            top_finding = sorted(non_gap, key=lambda t: (-float(t[0].get("interest") or 0.0),
                                                         str(t[0].get("id") or "")))[0]
        tension = sorted([t for t in keep_f if _finding_section(t[0]) == "tension"], key=interest, reverse=True)
        first_tension = tension[0] if tension else None
        phase_a = (sorted([t for t in keep_f if _finding_section(t[0]) == "gaps"], key=interest)
                   + sorted([t for t in keep_f if _finding_section(t[0]) == "combined" and t is not top_finding],
                            key=interest)
                   + sorted([t for t in tension if t is not first_tension and t is not top_finding], key=interest))

        def drop_finding(t: Tuple[Dict[str, Any], _Lines]) -> None:
            keep_f.remove(t)
            dropped["findings"].append(str(t[0].get("id") or ""))

        def drop_hypothesis() -> None:
            # an unconfirmed hypothesis goes before a supported or refuted one
            worst = max(keep_h, key=lambda t: (hypothesis_verdict(t[0]) == "unconfirmed",
                                               int(t[0].get("rank") or 10 ** 6), str(t[0].get("id") or "")))
            keep_h.remove(worst)
            dropped["hypotheses"].append(str(worst[0].get("id") or ""))

        for t in phase_a:
            if len(md) <= cap:
                break
            drop_finding(t)
            md, sources, key_points, hyp_text = build()
        # hypotheses keep at least 40 % of the cap
        while len(md) > cap and len(keep_h) > 1 and len(hyp_text) > HYPOTHESIS_SHARE * cap:
            drop_hypothesis()
            md, sources, key_points, hyp_text = build()
        for t in sorted(list(keep_f), key=interest):
            if len(md) <= cap:
                break
            drop_finding(t)
            md, sources, key_points, hyp_text = build()
        while len(md) > cap and keep_h:
            drop_hypothesis()
            md, sources, key_points, hyp_text = build()
        if not keep_f and not keep_h:
            record["chapter"] = {"chars": 0, "printed": {"findings": [], "hypotheses": [], "calcs": []},
                                 "sources": [], "dropped": dropped}
            return "", []

    calcs: List[str] = []
    for _x, out in keep_f + keep_h:
        for cid in out.calcs:
            if cid not in calcs:
                calcs.append(cid)
    order = {"combined": 0, "tension": 1, "gaps": 2}
    printed_f = [str(f.get("id")) for f, _o in sorted(keep_f, key=lambda t: order[_finding_section(t[0])])]
    record["chapter"] = {"chars": len(md),
                         "printed": {"findings": printed_f, "hypotheses": [str(h.get("id")) for h, _o in keep_h],
                                     "calcs": calcs},
                         "sources": [dict(s) for s in sources], "dropped": dropped}
    return md, sources


# ----------------------------------------------------------------------
# validation (§8.3)
# ----------------------------------------------------------------------

def _close(a: float, b: float, rel: float = 1e-9) -> bool:
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-300)


def validate_layers(markdown: str, record: Dict, language: str = "ja") -> List[str]:
    """Problems of a rendered chapter; the chapter is shipped only when
    this returns []. The seven rules of the stage C design §8.3:

    1. the text before the first ### is the fixed introduction;
    2. every bullet outside 「この章の範囲と限界」 starts with one label or
       with a continuation of the layer of its top line; every 【計算】
       shows its formula or counting rule; 要点 lines copy top lines;
    3. [SOURCE N] only on 【事実】 lines, every 【事実】 line has one, and
       N is a chapter source;
    4. one label per line; no 図N / 表N, table rows or ####;
    5. a hypothesis line's label is the record's verdict, and a decided
       verdict is followed by the quoted passage with its source;
    6. no label and no [SOURCE in 「この章の範囲と限界」;
    7. every printed calc value equals ``recompute`` (relative 1e-9)."""
    lang = lang_of(language)
    record = record or {}
    md = markdown or ""
    problems: List[str] = []
    if not md.strip():
        return ["the chapter is empty"]
    lines = md.split("\n")
    first = next((i for i, line in enumerate(lines) if line.startswith("### ")), None)
    if first is None:
        return ["rule 1: the chapter has no ### section"]
    # rule 1
    intro = "\n".join(lines[:first]).strip()
    expected = f"{chapter_heading(record.get('key'), lang)}\n\n{INTRO[lang]}"
    if intro != expected:
        problems.append("rule 1: the text before the first ### is not the fixed introduction")

    labels = LABELS[lang]
    label_re = label_pattern(lang)
    fact_label, calc_label = labels["fact"], labels["calc"]
    hyp_labels = {labels[k]: k for k in HYPOTHESIS_KEYS}
    all_labels = sorted(labels.values(), key=len, reverse=True)
    known_heads = {HEADINGS[lang][k]: k for k in SECTION_ORDER}
    calc_cont = CONTINUATIONS[lang]["calc"]
    hyp_cont = CONTINUATIONS[lang]["hypothesis"]
    chapter = record.get("chapter") if isinstance(record.get("chapter"), dict) else {}
    n_sources = len(chapter.get("sources") or []) if chapter.get("sources") is not None else None
    # rule 3: every chapter source is an evidence item (a url and its id)
    for src in chapter.get("sources") or []:
        if not isinstance(src, dict) or not str(src.get("url") or "").strip() \
                or not str(src.get("evidence_id") or "").strip():
            n = src.get("n") if isinstance(src, dict) else "?"
            problems.append(f"rule 3: the chapter source {n} is not an evidence item")
    inline_markers = INLINE_FORMULA[lang]

    back_open, back_close = BACKREF[lang]
    backrefs: List[Tuple[int, str]] = []
    section: Optional[str] = None
    groups: List[Dict[str, Any]] = []
    top: Optional[Dict[str, Any]] = None
    for no, raw in enumerate(lines[first:], start=first + 1):
        line = raw.rstrip()
        if not line.strip():
            continue
        where = f"line {no}"
        stripped = line.lstrip()
        if stripped.startswith("####"):
            problems.append(f"rule 4: a #### heading ({where})")
            continue
        if stripped.startswith("|"):
            problems.append(f"rule 4: a table row ({where})")
            continue
        if FIGURE_REF.search(line):
            problems.append(f"rule 4: a figure or table number ({where})")
        m = re.match(r"^### (.+)$", line)
        if m:
            section = known_heads.get(m.group(1).strip())
            if section is None:
                problems.append(f"rule 2: an unknown heading ({where})")
            top = None
            continue
        if stripped.startswith("#"):
            problems.append(f"rule 2: a heading other than ### ({where})")
            continue
        bm = re.match(r"^( *)- (.*)$", line)
        if not bm:
            problems.append(f"rule 2: a line that is not a bullet ({where})")
            continue
        indent, text = len(bm.group(1)), bm.group(2)
        found = label_re.findall(text)
        tags = [int(n) for n in _SOURCE_TAG.findall(text)]
        if section == "limits":
            if found or "【" in text:
                problems.append(f"rule 6: a label in the limits section ({where})")
            if "[SOURCE" in text:
                problems.append(f"rule 6: [SOURCE in the limits section ({where})")
            if indent:
                problems.append(f"rule 2: a nested line in the limits section ({where})")
            continue
        if section is None:
            problems.append(f"rule 2: a bullet outside a known section ({where})")
            continue
        if indent not in (0, 2):
            problems.append(f"rule 2: an indentation other than 0 or 2 spaces ({where})")
            continue
        if len(found) > 1:
            problems.append(f"rule 4: two labels on one line ({where})")
        lead = next((lab for lab in all_labels if text.startswith(lab)), None)
        if "[SOURCE" in text and lead != fact_label:
            problems.append(f"rule 3: [SOURCE on a line that is not a fact ({where})")
        if lead == fact_label and not tags:
            problems.append(f"rule 3: a fact line without [SOURCE N] ({where})")
        for n in tags:
            if n < 1 or (n_sources is not None and n > n_sources):
                problems.append(f"rule 3: [SOURCE {n}] is not a chapter source ({where})")
        if indent == 0:
            if lead is None:
                problems.append(f"rule 2: a top line without a layer label ({where})")
                top = None
                continue
            top = {"no": no, "text": text, "lead": lead, "section": section, "children": []}
            groups.append(top)
            continue
        if top is None:
            problems.append(f"rule 2: a nested line without a top line ({where})")
            continue
        top["children"].append((no, text, lead))
        if top["section"] == "key_points":
            problems.append(f"rule 2: a nested line under a key point ({where})")
        if lead is not None:
            if lead in hyp_labels:
                problems.append(f"rule 2: a nested hypothesis label ({where})")
            elif lead == calc_label and not any(mk in text for mk in inline_markers):
                if back_open in text and text.endswith(back_close):
                    backrefs.append((no, text))     # checked against the top lines below
                else:
                    problems.append(f"rule 2: a calculation without its formula ({where})")
            continue
        if any(text.startswith(c) for c in calc_cont):
            if top["lead"] != calc_label:
                problems.append(f"rule 2: a calculation continuation outside a calculation ({where})")
        elif any(text.startswith(c) for c in hyp_cont):
            if top["lead"] not in hyp_labels:
                problems.append(f"rule 2: a hypothesis continuation outside a hypothesis ({where})")
        else:
            problems.append(f"rule 2: a nested line without a label or a continuation ({where})")

    # rule 2: formulas of top calculation lines; key points copy top lines;
    # a nested calculation without its formula points to a top line that has it
    elsewhere = {g["text"] for g in groups if g["section"] != "key_points"}
    basis_marker = MARKERS[lang]["basis"]
    for no, text in backrefs:
        cut = text.rfind(back_open)
        body, where_to = text[len(calc_label):cut], text[cut + len(back_open):-len(back_close)]
        body = body[len(basis_marker):] if body.startswith(basis_marker) else body
        target = next((g for g in groups if g["section"] != "key_points" and g["lead"] == calc_label
                       and g["text"] == calc_label + body), None)
        if target is None or HEADINGS[lang].get(target["section"]) != where_to:
            problems.append(f"rule 2: a calculation without its formula (line {no})")
    key_points = [g for g in groups if g["section"] == "key_points"]
    if len(key_points) > MAX_KEY_POINTS:
        problems.append("rule 2: more than three key points")
    for g in key_points:
        if g["text"] not in elsewhere:
            problems.append(f"rule 2: a key point that is not a copy of a top line (line {g['no']})")
    for g in groups:
        if g["section"] == "key_points" or g["lead"] != calc_label:
            continue
        if not any(text.startswith((calc_cont[CALC_FORMULA], calc_cont[CALC_COUNTED]))
                   for _n, text, lead in g["children"] if lead is None):
            problems.append(f"rule 2: a calculation without its formula or counting rule (line {g['no']})")

    # rule 5: hypothesis lines against the record
    by_top = {}
    for h in record.get("hypotheses") or []:
        if isinstance(h, dict) and h.get("status") == "selected" and hypothesis_statement(h):
            by_top[hypothesis_top(h, lang)] = h
    found_word = MARKERS[lang]["found"]
    left, right = QUOTES[lang]
    result_prefix = hyp_cont[HYP_RESULT]
    for g in groups:
        if g["lead"] not in hyp_labels:
            continue
        verdict_shown = hyp_labels[g["lead"]]
        h = by_top.get(g["text"])
        if h is None:
            body = g["text"][len(g["lead"]):]
            h = next((x for x in by_top.values() if body.endswith(hypothesis_statement(x))), None)
        if h is None:
            problems.append(f"rule 5: a hypothesis line that is not in the record (line {g['no']})")
            continue
        verdict = hypothesis_verdict(h)
        if verdict_shown != verdict or labels[verdict] != g["lead"]:
            problems.append(f"rule 5: the label is not the record's verdict "
                            f"({VERDICT_LABEL[lang][verdict]}) (line {g['no']})")
        if g["section"] == "key_points":
            continue
        children = g["children"]
        results = [i for i, (_n, text, lead) in enumerate(children) if lead is None and text.startswith(result_prefix)]
        decided_words = (RESULT_WORDS[lang]["supported"], RESULT_WORDS[lang]["refuted"])
        decided = [i for i in results
                   if children[i][1][len(result_prefix):].strip().startswith(decided_words)]
        if verdict in ("supported", "refuted") and not decided:
            problems.append(f"rule 5: a decided hypothesis without its result line (line {g['no']})")
        for i in decided:
            follow = [text for _n, text, lead in children[i + 1:] if lead == fact_label]
            ok = any(text.startswith(fact_label + found_word) and _SOURCE_TAG.search(text)
                     and re.search(re.escape(left) + r".+" + re.escape(right), text) for text in follow)
            if not ok:
                problems.append(f"rule 5: the quoted passage is missing after the result (line {children[i][0]})")

    # rule 7: printed calc values recomputed
    fb = facts_by_id(record.get("facts"))
    calcs = {str(c.get("id")): c for c in record.get("calcs") or [] if isinstance(c, dict) and c.get("id")}
    printed = (chapter.get("printed") or {}).get("calcs") if chapter else None
    ids = list(printed) if printed is not None else list(calcs)
    for cid in ids:
        calc = calcs.get(str(cid))
        if calc is None:
            problems.append(f"rule 7: the printed calculation {cid} is not in the record")
            continue
        value = recompute(calc, fb)
        try:
            stored = float(calc.get("value"))
        except (TypeError, ValueError):
            stored = float("nan")
        if value is None or not math.isfinite(stored) or not _close(value, stored):
            problems.append(f"rule 7: the calculation {cid} does not recompute to its value")
            continue
        shown = _pick(calc, "display", lang)
        if shown and shown != display_value(value, str(calc.get("unit") or ""), lang):
            problems.append(f"rule 7: the calculation {cid} is not shown as its value")
    return problems
