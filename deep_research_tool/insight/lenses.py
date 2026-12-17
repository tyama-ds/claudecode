"""
Lenses of the insight pass: viewpoints from other fields (stage C design §6).

- ``select_lenses`` picks the lenses worth a call (no LLM);
- ``ledger_digest`` writes the ledger the lenses read: the points the
  cross-checks found, the program's calculations, sourced facts and
  statements, each line headed by its id (no LLM);
- ``lens_prompt`` / ``parse_lens_reply`` / ``run_lenses``: one LLM call per
  lens (parallel, ``llm_stage("insight")``, no parse retry). The model only
  explains what the program found; screening and ranking are in
  ``insight.rank``.
"""

from __future__ import annotations

import concurrent.futures
import json
import re
import time
import unicodedata
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .models import LAYER_HYPOTHESIS, LENS_IDS, LENS_KEYWORDS, lens_hits, new_id

# ----------------------------------------------------------------------
# the fixed lens set (§6.1)
# ----------------------------------------------------------------------

LENSES: Dict[str, Dict[str, Any]] = {
    "economics": {
        "name_ja": "経済（誘因と単価）",
        "name_en": "economics (incentives and unit prices)",
        "questions_ja": ("誰が費用を払い、誰が得をするか",
                         "1件・1人・1台あたりの単価は上がっているか、下がっているか",
                         "価格×数量は合計と合っているか",
                         "補助がなくなっても採算は合うか"),
        "questions_en": ("Who pays the costs and who gains?",
                         "Is the price per item, person or unit rising or falling?",
                         "Does price times volume match the total?",
                         "Would it still pay off without subsidies?"),
        "vocabulary": LENS_KEYWORDS["economics"],
        "hooks": ("per_unit", "per_unit_spread", "ratio", "numeric_tension"),
        "always": True,
    },
    "history": {
        "name_ja": "歴史（過去の似た転換）",
        "name_en": "history (similar past transitions)",
        "questions_ja": ("過去の似た技術・制度・市場の転換で、普及の速さや失速はどうだったか",
                         "そのときの見通しは当たったか",
                         "今回が過去と違う条件は何か"),
        "questions_en": ("In similar past transitions of technology, rules or markets, how fast did adoption "
                         "go, and did it stall?",
                         "Did the forecasts made at that time come true?",
                         "Which conditions differ this time?"),
        "vocabulary": LENS_KEYWORDS["history"],
        "hooks": ("pace", "stated_vs_implied", "growth"),
        "always": False,
    },
    "engineering": {
        "name_ja": "工学（ボトルネック）",
        "name_en": "engineering (bottlenecks)",
        "questions_ja": ("量を増やすとき最初に詰まる工程・部材・人・設備・インフラはどこか",
                         "その能力の伸びは需要の伸びに追いつくか",
                         "その詰まりを避ける技術や代わりの手段はあるか"),
        "questions_en": ("When volume grows, which process, part, workforce, plant or infrastructure "
                         "runs short first?",
                         "Can that capacity grow as fast as demand?",
                         "Is there a technology or substitute that avoids the bottleneck?"),
        "vocabulary": LENS_KEYWORDS["engineering"],
        "hooks": ("numeric_tension", "statement_tension", "pace"),
        "always": True,
    },
    "regulation": {
        "name_ja": "規制・制度",
        "name_en": "regulation and institutions",
        "questions_ja": ("どの規制・補助・標準が数字を左右しているか",
                         "予定される改正で何が変わるか",
                         "地域の制度の違いは数字の差を説明するか"),
        "questions_en": ("Which regulations, subsidies or standards drive the numbers?",
                         "What will the planned amendments change?",
                         "Do differences between regional rules explain differences in the numbers?"),
        "vocabulary": LENS_KEYWORDS["regulation"],
        "hooks": ("discrepancy", "statement_tension", "gap_viewpoint"),
        "always": True,
    },
    "competition": {
        "name_ja": "競合の位置",
        "name_en": "competitive position",
        "questions_ja": ("シェアを得ている・失っているのは誰か",
                         "新規参入や代替品は何か",
                         "合計が市場を超える・届かないのは定義の違いか"),
        "questions_en": ("Who is gaining or losing share?",
                         "Which new entrants or substitutes are there?",
                         "Is a sum that exceeds or falls short of the market a matter of definitions?"),
        "vocabulary": LENS_KEYWORDS["competition"],
        "hooks": ("share", "share_change", "sum_vs_total"),
        "always": False,
    },
    "base_rate": {
        "name_ja": "基準率",
        "name_en": "base rates",
        "questions_ja": ("この種類の見通しはどのくらい当たるか",
                         "同じ規模の市場の典型的な成長率と比べて高すぎないか",
                         "成功例だけを見ていないか"),
        "questions_en": ("How often do forecasts of this kind come true?",
                         "Is the growth too high compared with typical markets of this size?",
                         "Are only the success stories being looked at?"),
        "vocabulary": LENS_KEYWORDS["base_rate"],
        "hooks": ("pace", "stated_vs_implied", "discrepancy"),
        "always": False,
    },
}

# ties in the lens score are broken in this fixed order (§6.2)
TIE_ORDER: Tuple[str, ...] = ("economics", "engineering", "regulation", "competition", "history",
                              "base_rate")

# finding kinds that show a growth rate or a forecast (history / base_rate)
_GROWTH_KINDS = frozenset(("growth", "pace", "stated_vs_implied", "gap_forecast_only", "gap_stale"))
_GROWTH_METRIC = re.compile(r"成長率|伸び率|cagr|growth")

# digest
DIGEST_CHARS = 5000
DIGEST_CHARS_SMALL = 3500           # saving, or a local model without a large context
LOCAL_CONTEXT_MIN = 8192            # local_num_ctx below this counts as a small context
MIN_DIGEST_ITEMS = 5                # fewer lines: the lenses are skipped (small_digest)
MAX_LINE_CHARS = 120
# share of the digest each block gets first; the rest is filled in
# priority order afterwards
BLOCK_SHARES: Tuple[float, ...] = (0.40, 0.20, 0.25, 0.15)

# lens calls
LENS_TEMPERATURE = 0.5
LENS_MAX_TOKENS = 900
MAX_PER_LENS = 3
EFFECTS: Tuple[str, ...] = ("reverses", "breaks_premise", "shifts_number", "minor")

# ids the digest shows: facts f001, calcs k001, findings x001, statements c0001
ID_PATTERN = re.compile(r"(?<![A-Za-z0-9])(?:[fkx]\d{3,}|c\d{4,})(?![0-9])")
# numeric tokens (ids excluded: digits glued to a letter are not numbers here)
NUMBER_PATTERN = re.compile(r"(?<![A-Za-z0-9.,])\d+(?:[.,]\d+)*")


def _nfkc(text: Any) -> str:
    return unicodedata.normalize("NFKC", str(text if text is not None else ""))


def _one_line(text: Any) -> str:
    return re.sub(r"\s+", " ", _nfkc(text)).strip()


def _cut(text: str, limit: int) -> str:
    """At most ``limit`` characters (an ellipsis marks a cut)."""
    if limit <= 0:
        return ""
    return text if len(text) <= limit else text[:max(0, limit - 1)] + "…"


def lens_name(lens_id: str, language: str = "ja") -> str:
    lens = LENSES.get(lens_id) or {}
    return str(lens.get("name_en" if language == "en" else "name_ja") or lens_id)


def lens_questions(lens_id: str, language: str = "ja") -> Tuple[str, ...]:
    lens = LENSES.get(lens_id) or {}
    return tuple(lens.get("questions_en" if language == "en" else "questions_ja") or ())


# ----------------------------------------------------------------------
# lens selection (§6.2; no LLM)
# ----------------------------------------------------------------------

def _hooked(finding: Dict[str, Any], lens_id: str) -> bool:
    """A finding the lens is meant to explain: its kind is one of the
    lens's hooks, or the cross-check named the lens (lens_hint). A
    gap_viewpoint hooks only the lens whose viewpoint is missing."""
    kind = str(finding.get("kind") or "")
    hint = finding.get("lens_hint")
    if kind == "gap_viewpoint":
        return hint == lens_id
    return kind in LENSES[lens_id]["hooks"] or hint == lens_id


def _interest(finding: Dict[str, Any]) -> float:
    try:
        return float(finding.get("interest") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _by_interest(findings: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted((f for f in findings or [] if isinstance(f, dict)),
                  key=lambda f: (-_interest(f), str(f.get("id") or ""), str(f.get("key") or "")))


def select_lenses(findings, facts, statements, body_texts, max_lenses: int) -> List[Tuple[str, str]]:
    """[(lens id, reason)] of the lenses to call, best first.

    applicable = always, or a vocabulary hit in the facts / statements, or
    a hooked finding, or (competition) two or more named entities, or
    (history / base_rate) a growth / forecast fact or finding.
    score = 1 + 1.0 * [the ledger lacks this viewpoint (gap_viewpoint)]
            + sum(interest of the top-3 hooked findings)
            + 0.5 * [the body never uses the lens's vocabulary]."""
    if max_lenses is None or int(max_lenses) <= 0:
        return []
    findings = _by_interest(findings)
    facts = [f for f in facts or [] if isinstance(f, dict)]
    statements = [s for s in statements or [] if isinstance(s, dict)]
    ledger_texts = [str(s.get("text") or "") for s in statements] + \
        [f"{f.get('metric') or ''} {f.get('metric_key') or ''}" for f in facts]
    body = "\n".join(str(v or "") for _k, v in sorted((body_texts or {}).items(), key=lambda kv: str(kv[0])))
    entities = {str(f.get("entity_key") or "") for f in facts
                if f.get("entity") and str(f.get("entity_key") or "")}
    growth_fact = any(f.get("forecast") or _GROWTH_METRIC.search(_nfkc(f.get("metric_key") or f.get("metric")).lower())
                      for f in facts)
    growth_finding = any(str(f.get("kind") or "") in _GROWTH_KINDS for f in findings)

    scored = []
    for lens_id in LENS_IDS:
        lens = LENSES[lens_id]
        reasons: List[str] = []
        vocab = sum(1 for t in ledger_texts if lens_hits(t, lens_id))
        hooked = [f for f in findings if _hooked(f, lens_id)]
        special = False
        if lens["always"]:
            reasons.append("常に候補")
        if vocab:
            reasons.append(f"台帳の関連語 {vocab}件")
        if hooked:
            shown = ", ".join(str(f.get("id") or f.get("kind")) for f in hooked[:3])
            reasons.append(f"関連する突き合わせ {shown}")
        if lens_id == "competition" and len(entities) >= 2:
            special = True
            reasons.append(f"主体が {len(entities)}者")
        if lens_id in ("history", "base_rate") and (growth_fact or growth_finding):
            special = True
            reasons.append("伸び率・見通しの値あり")
        applicable = lens["always"] or vocab > 0 or bool(hooked) or special
        if not applicable:
            continue
        gap = any(str(f.get("kind") or "") == "gap_viewpoint" and f.get("lens_hint") == lens_id
                  for f in findings)
        if gap:
            reasons.append("台帳に無い視点")
        silent = lens_hits(body, lens_id) == 0
        if silent:
            reasons.append("本文に関連語なし")
        score = 1.0 + (1.0 if gap else 0.0) + sum(_interest(f) for f in hooked[:3]) + (0.5 if silent else 0.0)
        scored.append((-round(score, 9), TIE_ORDER.index(lens_id), lens_id,
                       "・".join(reasons) + f"（点数 {score:.2f}）"))
    scored.sort()
    return [(lens_id, reason) for _s, _o, lens_id, reason in scored[:int(max_lenses)]]


# ----------------------------------------------------------------------
# the ledger digest (§6.3; no LLM)
# ----------------------------------------------------------------------

def digest_cap(saving: bool = False, local_small_context: bool = False) -> int:
    """The digest's character cap: 3,500 under saving or for a local
    model whose context is unset or smaller than 8,192 tokens (Ollama
    silently truncates long prompts); 5,000 otherwise."""
    return DIGEST_CHARS_SMALL if (saving or local_small_context) else DIGEST_CHARS


def small_context(is_local: bool, num_ctx: Any) -> bool:
    """A local model whose context window (``local_num_ctx``) is unset or
    smaller than 8,192 tokens."""
    if not is_local:
        return False
    if isinstance(num_ctx, bool) or not isinstance(num_ctx, (int, float)) or num_ctx <= 0:
        return True
    return num_ctx < LOCAL_CONTEXT_MIN


def normalize_number(token: str) -> str:
    """'12,300' -> '12300', '12.0' -> '12', '0.50' -> '0.5', '007' -> '7'."""
    t = _nfkc(token).replace(",", "")
    if "." in t:
        ip, _sep, fp = t.partition(".")
        fp = fp.rstrip("0")
        ip = ip.lstrip("0") or "0"
        return ip + ("." + fp if fp else "")
    return t.lstrip("0") or "0"


def number_tokens(text: Any) -> List[str]:
    """The normalised numeric tokens of a text (ids such as x002 skipped)."""
    return [normalize_number(m.group(0)) for m in NUMBER_PATTERN.finditer(_nfkc(text))]


def _number_variants(token: str) -> Set[str]:
    """A shown number and its rounded integer (a hypothesis may say 18%
    for a shown 18.4%: that is not a new number)."""
    out = {token}
    if "." in token:
        try:
            out.add(str(int(float(token) + 0.5)))
        except (TypeError, ValueError, OverflowError):
            pass
    return out


def _period_text(f: Dict[str, Any], lang: str) -> str:
    year = f.get("year")
    if f.get("granularity") == "annual" and year is not None:
        if lang == "en":
            return f"FY{year}" if f.get("fiscal") else str(year)
        return f"{year}年度" if f.get("fiscal") else f"{year}年"
    return _one_line(f.get("period") or "")


_BASIS_EN = {"公表": "published", "二次": "secondary", "換算": "converted"}


def _fact_line(f: Dict[str, Any], lang: str) -> str:
    from .calc import fact_text, subject
    fid = str(f.get("id") or "")
    if lang == "en":
        kind = "forecast" if f.get("forecast") else "actual"
        basis = _BASIS_EN.get(str(f.get("basis") or ""), str(f.get("basis") or ""))
        tail = f" ({basis}, {kind})"
        head = f"{fid} {_one_line(subject(f, 'en'))} {_period_text(f, 'en')}: {fact_text(f, 'en')}"
    else:
        kind = "見通し" if f.get("forecast") else "実績"
        tail = f"（{f.get('basis') or ''}、{kind}）"
        head = f"{fid} {_one_line(subject(f, 'ja'))} {_period_text(f, 'ja')} {fact_text(f, 'ja')}"
    return _cut(head, MAX_LINE_CHARS - len(tail)) + tail


def _calc_line(c: Dict[str, Any], lang: str) -> str:
    cid = str(c.get("id") or "")
    label = _one_line(c.get("label_en") if lang == "en" and c.get("label_en") else c.get("label"))
    display = _one_line(c.get("display_en") if lang == "en" and c.get("display_en") else c.get("display"))
    tail = f" = {display}" if display else ""
    return _cut(f"{cid} {label}", MAX_LINE_CHARS - len(tail)) + tail


def _finding_line(fnd: Dict[str, Any], lang: str) -> str:
    fid = str(fnd.get("id") or "")
    title = _one_line(fnd.get("title_en") if lang == "en" and fnd.get("title_en") else fnd.get("title"))
    refs = [str(c) for c in fnd.get("calcs") or [] if c]
    tail = f" [{','.join(refs)}]" if refs else ""
    line = _cut(f"{fid} {title}", MAX_LINE_CHARS - len(tail)) + tail
    # the program's explanation candidates help a lens explain the point
    texts = []
    for e in fnd.get("explanations") or []:
        text = e.get("text_en") if lang == "en" and e.get("text_en") else e.get("text")
        if text and e.get("code") != "unexplained":
            texts.append(_one_line(text))
    if texts:
        extra = (f" (candidate reasons: {'; '.join(texts)})" if lang == "en"
                 else f"（理由の候補: {'／'.join(texts)}）")
        if len(line) + len(extra) <= MAX_LINE_CHARS:
            line += extra
    return line


def _statement_line(s: Dict[str, Any], lang: str) -> str:
    from .calc import chapter_phrase
    sid = str(s.get("id") or "")
    chapter = chapter_phrase(s.get("sections") or [], lang)
    if lang == "en":
        tail = f" ({chapter})" if chapter else ""
        room = MAX_LINE_CHARS - len(sid) - len(tail) - 3
        return f'{sid} "{_cut(_one_line(s.get("text")), room)}"{tail}'
    tail = f"（{chapter}）" if chapter else ""
    room = MAX_LINE_CHARS - len(sid) - len(tail) - 3
    return f"{sid} 「{_cut(_one_line(s.get('text')), room)}」{tail}"


_HEADERS = {
    "ja": ("[説明が必要な点]（突き合わせで見つかったこと）", "[計算]（プログラムが計算した値）",
           "[台帳]（出典のある事実）", "[記述]（出典のある記述）"),
    "en": ("[Points to explain] (found by cross-checking)", "[Calculations] (computed by the program)",
           "[Ledger] (sourced facts)", "[Statements] (sourced statements)"),
}


def ledger_digest(facts, statements, calcs, findings, *, language: str, max_chars: int) -> Dict[str, Any]:
    """The ledger the lenses read.

    Returns ``{"text", "ids", "numbers", "lines", "items"}``:
    ``ids`` every ledger id the text shows, ``numbers`` the normalised
    numeric tokens it shows (the no-new-number rule), ``lines`` {head id:
    line}, ``items`` the number of lines (fewer than ``MIN_DIGEST_ITEMS``:
    the lenses are skipped).

    Blocks in priority order: the findings by interest, the calculations
    they use (then the others), the facts they use, key numbers and the
    most important facts, then statements. Every block first gets its
    share of the cap (``BLOCK_SHARES``); the room left is filled in
    priority order. Each line is at most 120 characters."""
    lang = "en" if language == "en" else "ja"
    facts = [f for f in facts or [] if isinstance(f, dict) and f.get("id")]
    statements = [s for s in statements or [] if isinstance(s, dict) and s.get("id")]
    calcs = [c for c in calcs or [] if isinstance(c, dict) and c.get("id")]
    findings = [f for f in _by_interest(findings) if f.get("id")]
    fact_by_id = {str(f["id"]): f for f in facts}
    calc_by_id = {str(c["id"]): c for c in calcs}
    stmt_by_id = {str(s["id"]): s for s in statements}

    # block 1: findings
    b_find = [(str(f["id"]), _finding_line(f, lang)) for f in findings]
    # block 2: calcs the findings use, then the others (count calcs are
    # told by their finding's title)
    calc_order: List[str] = []
    for f in findings:
        for cid in f.get("calcs") or []:
            cid = str(cid)
            if cid in calc_by_id and cid not in calc_order and calc_by_id[cid].get("rule") != "count":
                calc_order.append(cid)

    def calc_weight(c: Dict[str, Any]) -> float:
        return max((float(fact_by_id[i].get("importance") or 0.0) for i in c.get("inputs") or []
                    if i in fact_by_id), default=0.0)
    rest = sorted((c for c in calcs if str(c["id"]) not in calc_order and c.get("rule") != "count"),
                  key=lambda c: (-calc_weight(c), str(c["id"])))
    calc_order += [str(c["id"]) for c in rest]
    b_calc = [(cid, _calc_line(calc_by_id[cid], lang)) for cid in calc_order]
    # block 3: facts the findings use (directly, then through their
    # calcs), key numbers, then by importance
    fact_order: List[str] = []

    def add_fact(fid: Any) -> None:
        fid = str(fid)
        if fid in fact_by_id and fid not in fact_order:
            fact_order.append(fid)
    for f in findings:
        for fid in f.get("facts") or []:
            add_fact(fid)
    for f in findings:
        for cid in f.get("calcs") or []:
            for fid in (calc_by_id.get(str(cid)) or {}).get("inputs") or []:
                add_fact(fid)
    for f in facts:
        if f.get("key_number"):
            add_fact(f["id"])
    for f in sorted(facts, key=lambda f: (-float(f.get("importance") or 0.0), str(f["id"]))):
        add_fact(f["id"])
    b_fact = [(fid, _fact_line(fact_by_id[fid], lang)) for fid in fact_order]
    # block 4: statements the findings use, then by importance
    stmt_order: List[str] = []
    for f in findings:
        for sid in f.get("statements") or []:
            if str(sid) in stmt_by_id and str(sid) not in stmt_order:
                stmt_order.append(str(sid))
    for s in sorted(statements, key=lambda s: (-float(s.get("importance") or 0.0), str(s["id"]))):
        if str(s["id"]) not in stmt_order:
            stmt_order.append(str(s["id"]))
    b_stmt = [(sid, _statement_line(stmt_by_id[sid], lang)) for sid in stmt_order]

    blocks = [b_find, b_calc, b_fact, b_stmt]
    headers = _HEADERS[lang]
    cap = max(0, int(max_chars or 0))
    header_cost = sum(len(headers[i]) + 1 for i, b in enumerate(blocks) if b)
    room = cap - header_cost - 3      # the blank lines between blocks
    taken = [0] * len(blocks)
    used = 0
    if room > 0:
        for i, block in enumerate(blocks):
            quota = int(room * BLOCK_SHARES[i])
            spent = 0
            for _id, line in block:
                if spent + len(line) + 1 > quota:
                    break
                spent += len(line) + 1
                taken[i] += 1
            used += spent
        for i, block in enumerate(blocks):
            for _id, line in block[taken[i]:]:
                if used + len(line) + 1 > room:
                    break
                used += len(line) + 1
                taken[i] += 1

    parts: List[str] = []
    lines: Dict[str, str] = {}
    for i, block in enumerate(blocks):
        if not taken[i]:
            continue
        chosen = block[:taken[i]]
        parts.append("\n".join([headers[i]] + [line for _id, line in chosen]))
        for head_id, line in chosen:
            lines[head_id] = line
    text = "\n\n".join(parts)
    known = set(fact_by_id) | set(calc_by_id) | set(stmt_by_id) | {str(f["id"]) for f in findings}
    ids = {m.group(0) for m in ID_PATTERN.finditer(text) if m.group(0) in known}
    numbers: Set[str] = set()
    for tok in number_tokens(ID_PATTERN.sub(" ", text)):
        numbers |= _number_variants(tok)
    return {"text": text, "ids": ids, "numbers": numbers, "lines": lines, "items": len(lines)}


def digest_items(digest: Optional[Dict[str, Any]]) -> int:
    """How many ledger lines a digest shows."""
    if not digest:
        return 0
    if isinstance(digest.get("items"), int):
        return int(digest["items"])
    return len(digest.get("lines") or digest.get("ids") or ())


# ----------------------------------------------------------------------
# the prompt (§6.4)
# ----------------------------------------------------------------------

_EXAMPLE_JA = ('{"hypotheses":[{"statement":"宅配便の取扱個数の伸びが鈍ったのは、運賃の値上げで大口荷主が'
               '自社配送に移ったためではないか","because":["c0004","k002"],"if_true":"市場の縮小ではなく荷主の'
               '移動と分かり、需要の見込みは下がらない","disconfirm":"大口荷主の取扱個数も同じ割合で減っている'
               'という統計","query":"大口荷主 自社配送 移行 運賃値上げ","effect":"breaks_premise"}]}')
_EXAMPLE_EN = ('{"hypotheses":[{"statement":"Parcel volumes may have slowed because large shippers moved to '
               'their own delivery after the rate increases","because":["c0004","k002"],"if_true":"The slowdown '
               'would be a shift of shippers, not a shrinking market, so the demand outlook would not fall",'
               '"disconfirm":"Statistics showing that large shippers\' volumes fell at the same rate",'
               '"query":"large shippers in-house delivery shift rate increase","effect":"breaks_premise"}]}')


def lens_prompt(lens_id: str, query: str, digest_text: str, language: str) -> Tuple[str, str]:
    """(system, user) of one lens call. The ledger texts come from web
    pages, so the system prompt carries the untrusted-data note."""
    from ..research.imozuru import UNTRUSTED_NOTE
    name = lens_name(lens_id, language)
    questions = "\n".join(f"- {q}" for q in lens_questions(lens_id, language))
    topic = _one_line(query)
    if language == "en":
        system = (f"You are an expert in {name}. You read only the ledger you are given and propose "
                  "hypotheses that a reader of the report could overlook, in a form a web search can "
                  "check. You never invent facts. You never write numbers that are not in the ledger. "
                  "You return JSON only. " + UNTRUSTED_NOTE)
        user = (f"Lens ID: {lens_id}\n"
                "# Task\n"
                f"Topic: {topic}\n"
                "The ledger below holds a report's facts (with sources), values computed by a program, and "
                "the \"points to explain\" that cross-checking found.\n"
                f"From the viewpoint of {name}, propose 2 to 3 hypotheses. At least one of them must run "
                "against the ledger's main view.\n"
                "# Questions for this viewpoint\n"
                f"{questions}\n"
                "# Ledger\n"
                f"{digest_text}\n"
                "# Rules\n"
                "1. One sentence per hypothesis, at most 100 characters, phrased as a possibility "
                "(\"may\", \"could\").\n"
                "2. Put one or more ledger IDs (f012, k003, x002, c0003, ...) you based it on in because. "
                "Prefer the IDs of the points to explain.\n"
                "3. Do not write numbers that are not in the ledger (years are allowed).\n"
                "4. Restating the ledger is not a hypothesis. Do not write figure or table numbers, URLs "
                "or source numbers.\n"
                "5. In query, write neutral search terms (2 to 5 nouns, at most 40 characters) for one web "
                "search that would check it. Do not include the conclusion.\n"
                "6. In if_true, write in one sentence how the reader's conclusion changes if it is true.\n"
                "7. In disconfirm, write in one sentence what statement would show it is wrong.\n"
                "8. effect is one of reverses (the conclusion flips) / breaks_premise (a premise fails) / "
                "shifts_number (the expected numbers change a lot) / minor (a side note).\n"
                "# Example (another topic)\n"
                f"{_EXAMPLE_EN}\n"
                "# Output\n"
                "JSON only: {\"hypotheses\":[...]}")
        return system, user
    system = (f"あなたは{name}の専門家です。与えられた台帳だけを読み、レポートの読み手が見落としそうな仮説を、"
              "検索で確かめられる形で立てます。事実を作りません。台帳にない数字は書きません。JSON だけを返します。"
              + " " + UNTRUSTED_NOTE)
    user = (f"視点ID: {lens_id}\n"
            "# 課題\n"
            f"テーマ: {topic}\n"
            "次の台帳は、あるレポートの事実（出典あり）、プログラムが計算した値、突き合わせで見つかった"
            "「説明が必要な点」です。\n"
            f"{name}の視点で、仮説を2〜3個立ててください。少なくとも1つは、台帳の主な見立てと逆向きの仮説に"
            "してください。\n"
            "# この視点で考える問い\n"
            f"{questions}\n"
            "# 台帳\n"
            f"{digest_text}\n"
            "# 守ること\n"
            "1. 仮説は1文、80字以内。「〜ではないか」「〜の可能性がある」で終える。\n"
            "2. 根拠にした台帳の ID（f012, k003, x002, c0003 など）を because に1つ以上書く。"
            "「説明が必要な点」の ID を優先する。\n"
            "3. 台帳にない数字を書かない（西暦は書いてよい）。\n"
            "4. 台帳に書いてあることの言い換えは仮説ではない。図や表の番号、URL、出典番号は書かない。\n"
            "5. query に、1回の Web 検索で確かめるための中立な検索語（名詞2〜5個、40字以内）を書く。"
            "結論を含めない。\n"
            "6. if_true に「正しければ読み手の結論がどう変わるか」を1文で書く。\n"
            "7. disconfirm に「どんな記述が見つかれば誤りと言えるか」を1文で書く。\n"
            "8. effect は reverses（結論が逆になる）/ breaks_premise（前提が崩れる）/ shifts_number"
            "（見込みの数字が大きく変わる）/ minor（補足）のどれか。\n"
            "# 例（別のテーマ）\n"
            f"{_EXAMPLE_JA}\n"
            "# 出力\n"
            "JSON だけ: {\"hypotheses\":[...]}")
    return system, user


# ----------------------------------------------------------------------
# parsing (§6.5; screening is insight.rank.screen)
# ----------------------------------------------------------------------

_KEY_ALIASES = {
    "statement": ("statement", "仮説", "hypothesis", "text", "内容"),
    "because": ("because", "根拠", "basis", "ids", "根拠id"),
    "if_true": ("if_true", "iftrue", "正しければ", "if true"),
    "disconfirm": ("disconfirm", "反証", "反証条件", "誤りと言える条件"),
    "query": ("query", "検索語", "search", "search_query", "検索"),
    "effect": ("effect", "影響", "効果"),
}
_LIST_KEYS = ("hypotheses", "仮説", "hypothesis", "items", "仮説一覧")
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _snip(text: Any, limit: int = 200) -> str:
    return _cut(_one_line(text), limit)


def _extract_items(text: str) -> Optional[List[Any]]:
    """The hypothesis list of a reply: a JSON list, or {"hypotheses": [...]}
    (aliases), or a single hypothesis object. None when there is none."""
    from ..utils.helpers import extract_json_array_from_response, extract_json_from_response
    body = _THINK.sub(" ", str(text or ""))
    if not body.strip():
        return None
    fence = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", body, re.DOTALL)
    head = (fence.group(1) if fence else body).lstrip()
    obj_at, arr_at = head.find("{"), head.find("[")
    order = ("array", "object") if arr_at >= 0 and (obj_at < 0 or arr_at < obj_at) else ("object", "array")
    for kind in order:
        try:
            data = extract_json_array_from_response(body) if kind == "array" else extract_json_from_response(body)
        except (ValueError, TypeError, json.JSONDecodeError, RecursionError):
            continue
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            norm = {_nfkc(k).strip().lower(): v for k, v in data.items() if isinstance(k, str)}
            for key in _LIST_KEYS:
                if isinstance(norm.get(key), list):
                    return norm[key]
            if any(norm.get(a) for a in _KEY_ALIASES["statement"]):
                return [data]
    return None


def _field(item: Dict[str, Any], name: str) -> Any:
    norm = {_nfkc(k).strip().lower(): v for k, v in item.items() if isinstance(k, str)}
    for alias in _KEY_ALIASES[name]:
        if alias in norm and norm[alias] not in (None, ""):
            return norm[alias]
    return None


def _text_field(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        value = " ".join(str(v) for v in value if isinstance(v, (str, int, float)) and not isinstance(v, bool))
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return ""
    return _one_line(value)


def because_ids(value: Any) -> List[str]:
    """Ledger ids in a 'because' value (a list or a string)."""
    if isinstance(value, (list, tuple)):
        text = " ".join(str(v) for v in value if isinstance(v, (str, int, float)) and not isinstance(v, bool))
    elif isinstance(value, (str, int, float)) and not isinstance(value, bool):
        text = str(value)
    else:
        text = ""
    out: List[str] = []
    for m in ID_PATTERN.finditer(_nfkc(text).lower()):
        if m.group(0) not in out:
            out.append(m.group(0))
    return out


def new_hypothesis(lens_id: str, statement: str = "", *, because: Sequence[str] = (), if_true: str = "",
                   disconfirm: str = "", query: str = "", effect: str = "minor") -> Dict[str, Any]:
    """A Hyp record (§4) with no id, scores or status yet."""
    return {"id": "", "layer": LAYER_HYPOTHESIS, "lens": lens_id, "statement": statement,
            "because": list(because), "if_true": if_true, "disconfirm": disconfirm, "query": query,
            "effect": effect if effect in EFFECTS else "minor", "scores": {}, "status": None,
            "reject_reason": None, "rank": None, "check": None}


def parse_lens_reply(text: str, lens_id: str, digest: Dict[str, Any]) -> Tuple[List[Dict], List[Dict]]:
    """(hypotheses, dropped) of one lens reply. ``dropped`` lists
    {"reason", "text"}: ``no_json`` (no hypothesis list in the reply),
    ``not_object``, ``empty`` (no statement), ``over_limit`` (more than
    three). No retry: a bad reply simply gives nothing."""
    items = _extract_items(text)
    if items is None:
        return [], [{"reason": "no_json", "text": _snip(text)}]
    hyps: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            dropped.append({"reason": "not_object", "text": _snip(item)})
            continue
        statement = _text_field(_field(item, "statement"))
        if not statement:
            dropped.append({"reason": "empty", "text": _snip(json.dumps(item, ensure_ascii=False))})
            continue
        if len(hyps) >= MAX_PER_LENS:
            dropped.append({"reason": "over_limit", "text": _snip(statement)})
            continue
        effect = _text_field(_field(item, "effect")).lower().replace(" ", "_").replace("-", "_")
        hyps.append(new_hypothesis(
            lens_id, statement, because=because_ids(_field(item, "because")),
            if_true=_text_field(_field(item, "if_true")), disconfirm=_text_field(_field(item, "disconfirm")),
            query=_text_field(_field(item, "query")), effect=effect))
    return hyps, dropped


# ----------------------------------------------------------------------
# the lens calls (§6.4)
# ----------------------------------------------------------------------

def _lens_run(lens_id: str, reason: str, status: str) -> Dict[str, Any]:
    return {"lens": lens_id, "reason": reason, "status": status, "parsed": 0, "kept": 0, "dropped": [],
            "seconds": 0.0, "error": None}


def _content(response: Any) -> str:
    if isinstance(response, str):
        return response
    content = getattr(response, "content", None)
    if content is None and isinstance(response, dict):
        content = response.get("content")
    return content if isinstance(content, str) else ""


def run_lenses(llm, lenses: List[Tuple[str, str]], query: str, digest: Dict[str, Any], *, language: str,
               workers: int, should_stop: Callable[[], bool], max_tokens: int = LENS_MAX_TOKENS
               ) -> Tuple[List[Dict], List[Dict]]:
    """One call per lens, in parallel (``ContextThreadPoolExecutor``: the
    workers keep the ``insight`` stage label). ``should_stop()`` is asked
    before each call is submitted; a lens not submitted is
    ``skipped_time``. A digest with fewer than ``MIN_DIGEST_ITEMS`` lines
    skips every lens (``skipped_small``, no call). ``RunCancelled``
    propagates; any other error marks that lens ``failed``.

    Returns (hypotheses with ids h01.. in lens order, LensRun records in
    lens order). ``parsed`` counts the items in the reply, ``kept`` the
    hypotheses it gave (the screening may lower it later)."""
    from ..utils.cancellation import RunCancelled
    from ..utils.concurrency import ContextThreadPoolExecutor
    from ..utils.timing import llm_stage

    lenses = [(str(lid), str(reason or "")) for lid, reason in lenses or [] if lid in LENSES]
    runs: List[Dict[str, Any]] = [_lens_run(lid, reason, "skipped_time") for lid, reason in lenses]
    found: List[List[Dict[str, Any]]] = [[] for _ in lenses]
    if not lenses:
        return [], []
    if llm is None or digest_items(digest) < MIN_DIGEST_ITEMS:
        status = "skipped_small" if llm is not None else "failed"
        for run in runs:
            run["status"] = status
            if llm is None:
                run["error"] = "no LLM client"
        return [], runs
    digest_text = str((digest or {}).get("text") or "")

    def one(i: int) -> None:
        lens_id = lenses[i][0]
        run = runs[i]
        started = time.monotonic()
        try:
            system, user = lens_prompt(lens_id, query, digest_text, language)
            with llm_stage("insight"):
                response = llm.generate(user, system_prompt=system, temperature=LENS_TEMPERATURE,
                                        max_tokens=int(max_tokens))
            hyps, dropped = parse_lens_reply(_content(response), lens_id, digest)
        except RunCancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - one failed lens never stops the others
            run.update({"status": "failed", "error": f"{type(exc).__name__}: {_snip(exc, 160)}",
                        "seconds": round(time.monotonic() - started, 2)})
            return
        run.update({"status": "no_json" if any(d["reason"] == "no_json" for d in dropped) else "ok",
                    "parsed": len(hyps) + sum(1 for d in dropped if d["reason"] != "no_json"),
                    "kept": len(hyps), "dropped": dropped,
                    "seconds": round(time.monotonic() - started, 2)})
        found[i] = hyps

    n_workers = max(1, min(int(workers or 1), len(lenses)))
    with llm_stage("insight"):
        with ContextThreadPoolExecutor(max_workers=n_workers) as pool:
            pending: Dict[Any, int] = {}
            error: Optional[BaseException] = None
            for i in range(len(lenses)):
                while len(pending) >= n_workers and error is None:
                    done, _rest = concurrent.futures.wait(list(pending),
                                                          return_when=concurrent.futures.FIRST_COMPLETED)
                    for fut in done:
                        pending.pop(fut)
                        exc = fut.exception()
                        if exc is not None and error is None:
                            error = exc
                if error is not None or should_stop():
                    break
                runs[i]["status"] = "running"
                pending[pool.submit(one, i)] = i
            for fut in concurrent.futures.as_completed(list(pending)):
                exc = fut.exception()
                if exc is not None and error is None:
                    error = exc
    for run in runs:
        if run["status"] == "running":
            run["status"] = "failed"
    if error is not None:
        raise error
    hyps: List[Dict[str, Any]] = []
    for lens_hyps in found:
        hyps.extend(lens_hyps)
    for n, h in enumerate(hyps, 1):
        h["id"] = new_id("h", n)
    return hyps, runs
