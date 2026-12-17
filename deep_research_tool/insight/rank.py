"""
Screening and ranking of the lens hypotheses (stage C design §6.5–6.6).

The program, not the model, decides what is kept: a hypothesis must name
an id of the digest it read, may not bring a number the digest did not
show, may not cite figures, tables or sources, may not be too long or
assertive, may not restate the ledger and may not repeat a better one.
The ranking prefers hypotheses anchored on the top findings, with a
strong effect, new to the reader and checkable; the selection keeps the
lenses diverse and makes sure the top finding is addressed (swap-in).
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .lenses import EFFECTS, ID_PATTERN, because_ids, number_tokens
from .models import direction_of

EFFECT_WEIGHT: Dict[str, float] = {"reverses": 1.0, "breaks_premise": 0.8, "shifts_number": 0.7, "minor": 0.2}
WEIGHTS: Dict[str, float] = {"anchor": 0.30, "effect": 0.20, "novelty": 0.20, "checkable": 0.15,
                             "grounding": 0.10, "contrarian": 0.05}
REJECT_CODES: Tuple[str, ...] = ("no_basis", "new_number", "figure_or_citation", "too_long", "assertive",
                                 "restates_ledger", "duplicate")

MAX_STATEMENT_CHARS = 120
MAX_FIELD_CHARS = 100
MAX_QUERY_CHARS = 40
MIN_NOVELTY = 0.35
DUPLICATE_SIMILARITY = 0.6
SWAP_IN_FRACTION = 0.8
TOP_FINDINGS = 3
YEAR_RANGE = (1900, 2100)
SMALL_INTEGER = 10

# 図N / 表N (not the 表 of 発表 / 公表 / 代表 / 年表, nor the 図 of 意図 / 企図),
# [SOURCE, Figure N / Table N, a URL
_FIGURE_OR_CITATION = re.compile(r"(?<![意企])図\s*\d|(?<![発公代年])表\s*\d|\[\s*SOURCE|"
                                 r"\bfig(?:ure)?\.?\s*\d|\btable\s*\d|https?://|www\.", re.IGNORECASE)
_ASSERTIVE = re.compile(r"確実に|必ず|明らかに|証明|\bcertainly\b|\bdefinitely\b|\bclearly\b|"
                        r"\bundoubtedly\b|\bprov(?:e|es|ed|en)\b", re.IGNORECASE)
_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMPTY_BRACKETS = re.compile(r"[\(（\[［【]\s*[,、，;；/・\s]*[\)）\]］】]")
_SENTENCE_SPLIT = re.compile(r"[。．！？!?\n]+")
# endings that only hedge (not content): dropped before comparing a
# hypothesis with the ledger
_HEDGES = re.compile(r"(?:のでは|では)?ないか$|(?:の)?可能性がある$|かもしれない$|と考えられる$|"
                     r"\b(?:may|might|could)\b", re.IGNORECASE)
_NON_TEXT = re.compile(r"[\s\W_]+")


def _nfkc(text: Any) -> str:
    return unicodedata.normalize("NFKC", str(text if text is not None else ""))


def _fallback_clean_inline(text: str, max_len: int) -> str:
    """Plain one-line text: markdown links become their text; the
    markdown characters * _ # > | [ ] ` and HTML tags are removed."""
    s = _nfkc(text)
    s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"<[^>]{0,200}>", " ", s)
    s = re.sub(r"[*_#>|\[\]`]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    if max_len and len(s) > max_len:
        s = s[:max(0, max_len - 1)] + "…"
    return s


def clean_inline(text: Any, max_len: int = 1000) -> str:
    """``insight.labels.clean_inline`` when it exists (the chapter's own
    rule), else the same rule here."""
    try:
        from .labels import clean_inline as labels_clean
    except Exception:  # noqa: BLE001 - labels is written by another package
        labels_clean = None
    if labels_clean is not None:
        try:
            return str(labels_clean(_nfkc(text), max_len))
        except Exception:  # noqa: BLE001
            pass
    return _fallback_clean_inline(str(text if text is not None else ""), max_len)


# ----------------------------------------------------------------------
# text helpers
# ----------------------------------------------------------------------

def _compact(text: Any) -> str:
    """NFKC, lower case, without ids, spaces and punctuation."""
    s = ID_PATTERN.sub(" ", _nfkc(text).lower())
    return _NON_TEXT.sub("", s)


def _content(text: Any) -> str:
    """A statement without its hedging ending, compacted."""
    s = _nfkc(text).strip().rstrip("。.!?！？ ")
    s = _HEDGES.sub("", s)
    return _compact(s)


def bigrams(text: Any) -> Set[str]:
    s = _content(text)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def jaccard(a: Set[str], b: Set[str]) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _sentences(texts: Iterable[Any]) -> List[str]:
    out: List[str] = []
    for text in texts or []:
        for s in _SENTENCE_SPLIT.split(_nfkc(text)):
            s = s.strip()
            if len(_compact(s)) >= 6:
                out.append(s)
    return out


def known_texts_for(statements: Sequence[Dict[str, Any]] = (), findings: Sequence[Dict[str, Any]] = (),
                    body_texts: Optional[Dict[str, str]] = None, language: str = "ja") -> List[str]:
    """The texts a hypothesis must not restate: the ledger's statements,
    the finding titles and the body (``screen`` splits them into
    sentences)."""
    out = [str(s.get("text") or "") for s in statements or [] if isinstance(s, dict)]
    key = "title_en" if language == "en" else "title"
    out += [str(f.get(key) or f.get("title") or "") for f in findings or [] if isinstance(f, dict)]
    out += [str(v or "") for _k, v in sorted((body_texts or {}).items(), key=lambda kv: str(kv[0]))]
    return [t for t in out if t.strip()]


def sanitize_query(query: Any, fallback_text: str = "") -> str:
    """A neutral search query of at most 40 characters: no URLs, quotes or
    search operators (site:, inurl:, ...). An empty query becomes the
    keywords of ``fallback_text`` (statement + disconfirm)."""
    from ..research.imozuru import query_text
    s = _URL.sub(" ", _nfkc(query))
    s = query_text(s, 400)
    s = re.sub(r"[「」『』【】（）()\[\]<>]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s and fallback_text:
        from ..utils.japanese_text import extract_keywords
        try:
            words = extract_keywords(_URL.sub(" ", _nfkc(fallback_text)), 6)
        except Exception:  # noqa: BLE001
            words = []
        s = query_text(" ".join(w for w in words if isinstance(w, str)), 400)
        s = re.sub(r"[「」『』【】（）()\[\]<>]", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
    if len(s) > MAX_QUERY_CHARS:
        cut = s[:MAX_QUERY_CHARS + 1]
        space = cut.rfind(" ")
        s = cut[:space] if space >= 10 else s[:MAX_QUERY_CHARS]
    return s.strip()


def _strip_ids(text: str) -> str:
    s = ID_PATTERN.sub("", text)
    s = _EMPTY_BRACKETS.sub("", s)
    s = re.sub(r"\s+([、。,.)）])", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


def _new_numbers(text: str, shown: Set[str]) -> List[str]:
    out = []
    for tok in number_tokens(ID_PATTERN.sub(" ", _nfkc(text))):
        if tok in shown:
            continue
        if "." not in tok:
            try:
                value = int(tok)
            except ValueError:
                value = -1
            if 0 <= value <= SMALL_INTEGER or YEAR_RANGE[0] <= value <= YEAR_RANGE[1]:
                continue
        out.append(tok)
    return out


def _line_direction(line: str) -> Optional[str]:
    return direction_of(ID_PATTERN.sub(" ", line or ""))


# ----------------------------------------------------------------------
# screening (§6.5)
# ----------------------------------------------------------------------

def _prescore(h: Dict[str, Any]) -> float:
    sc = h.get("scores") or {}
    return (WEIGHTS["effect"] * EFFECT_WEIGHT.get(str(h.get("effect")), 0.2)
            + WEIGHTS["novelty"] * float(sc.get("novelty", 0.0))
            + WEIGHTS["checkable"] * float(sc.get("checkable", 0.0))
            + WEIGHTS["grounding"] * float(sc.get("grounding", 0.0))
            + WEIGHTS["contrarian"] * float(sc.get("contrarian", 0.0)))


def screen(hyps: List[Dict], *, digest: Dict[str, Any], known_texts: List[str]) -> Tuple[List[Dict], List[Dict]]:
    """(kept, rejected), each in input order. Every hypothesis is cleaned
    in place (ids in the statement move to ``because``; ``because`` keeps
    only the digest's ids; long ``if_true`` / ``disconfirm`` are emptied;
    the query is sanitised; an invalid effect becomes "minor") and gets
    ``scores`` {novelty, checkable, grounding, contrarian}. A rejected one
    gets ``status="rejected"`` and the first failing code of
    ``REJECT_CODES`` in ``reject_reason``."""
    digest = digest or {}
    ids = {str(i) for i in digest.get("ids") or ()}
    shown = {str(n) for n in digest.get("numbers") or ()}
    lines = digest.get("lines") or {}
    known = [b for b in (bigrams(s) for s in _sentences(known_texts)) if b]

    order: List[Tuple[Dict[str, Any], Optional[str]]] = []
    for h in hyps or []:
        raw_statement = _nfkc(h.get("statement"))
        raw_if_true = _nfkc(h.get("if_true"))
        raw_disconfirm = _nfkc(h.get("disconfirm"))
        figure = bool(_FIGURE_OR_CITATION.search(" ".join((raw_statement, raw_if_true, raw_disconfirm))))
        # ids written in the text belong in because
        moved = because_ids(" ".join((raw_statement, raw_if_true, raw_disconfirm)))
        all_ids = list(dict.fromkeys(list(because_ids(h.get("because"))) + moved))
        valid = [i for i in all_ids if i in ids]
        statement = clean_inline(_strip_ids(raw_statement), 1000)
        if_true = clean_inline(_strip_ids(raw_if_true), 1000)
        disconfirm = clean_inline(_strip_ids(raw_disconfirm), 1000)
        if len(if_true) > MAX_FIELD_CHARS:
            if_true = ""
        if len(disconfirm) > MAX_FIELD_CHARS:
            disconfirm = ""
        effect = str(h.get("effect") or "")
        if effect not in EFFECTS:
            effect = "minor"
        query = sanitize_query(clean_inline(h.get("query"), 400), f"{statement} {disconfirm}")
        h.update({"statement": statement, "if_true": if_true, "disconfirm": disconfirm, "query": query,
                  "effect": effect, "because": valid if valid else all_ids})

        best = max((jaccard(bigrams(statement), k) for k in known), default=0.0)
        novelty = round(1.0 - best, 4)
        d_h = direction_of(statement)
        contrarian = 0.0
        if d_h:
            for i in valid:
                d_l = _line_direction(str(lines.get(i) or ""))
                if d_l and d_l != d_h:
                    contrarian = 1.0
                    break
        scores = dict(h.get("scores") or {})
        scores.update({"novelty": novelty,
                       "checkable": 0.5 * bool(query) + 0.5 * bool(disconfirm),
                       "grounding": round(min(1.0, 0.4 + 0.2 * len(valid)), 4),
                       "contrarian": contrarian})
        h["scores"] = scores

        reason = None
        if not valid:
            reason = "no_basis"
        elif _new_numbers(f"{statement} {if_true}", shown):
            reason = "new_number"
        elif figure:
            reason = "figure_or_citation"
        elif len(statement) > MAX_STATEMENT_CHARS:
            reason = "too_long"
        elif _ASSERTIVE.search(f"{statement} {if_true}"):
            reason = "assertive"
        elif novelty < MIN_NOVELTY:
            reason = "restates_ledger"
        order.append((h, reason))

    # duplicates: the better hypothesis (screen score, then input order) stays
    alive = [(i, h) for i, (h, reason) in enumerate(order) if reason is None]
    alive.sort(key=lambda t: (-_prescore(t[1]), t[0]))
    accepted: List[Set[str]] = []
    dup: Set[int] = set()
    for i, h in alive:
        grams = bigrams(h["statement"])
        if any(jaccard(grams, g) >= DUPLICATE_SIMILARITY for g in accepted):
            dup.add(i)
            continue
        accepted.append(grams)

    kept: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for i, (h, reason) in enumerate(order):
        if reason is None and i in dup:
            reason = "duplicate"
        if reason is None:
            h["status"] = None
            h["reject_reason"] = None
            kept.append(h)
        else:
            h["status"] = "rejected"
            h["reject_reason"] = reason
            h["rank"] = None
            rejected.append(h)
    return kept, rejected


# ----------------------------------------------------------------------
# ranking and selection (§6.6)
# ----------------------------------------------------------------------

def _member(h: Dict[str, Any], among: Sequence[Dict[str, Any]]) -> bool:
    """Identity membership (two hypotheses may have equal fields)."""
    return any(h is x for x in among)


def _finding_direction(finding: Dict[str, Any]) -> Optional[str]:
    return direction_of(finding.get("title") or "")


def score_hypothesis(h: Dict[str, Any], *, top_ids: Set[str], key_ids: Set[str],
                     key_facts: Set[str], findings_by_id: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
    """The scores of one hypothesis (§6.6); ``total`` is the weighted sum."""
    sc = dict(h.get("scores") or {})
    because = [str(i) for i in h.get("because") or []]
    if any(i in top_ids or i in key_facts or i in key_ids for i in because):
        anchor = 1.0
    elif any(i[:1] in ("x", "k") for i in because):
        anchor = 0.5
    else:
        anchor = 0.0
    effect = EFFECT_WEIGHT.get(str(h.get("effect")), EFFECT_WEIGHT["minor"])
    novelty = float(sc.get("novelty", 0.5))
    checkable = 0.5 * bool(h.get("query")) + 0.5 * bool(h.get("disconfirm"))
    grounding = min(1.0, 0.4 + 0.2 * len(because))
    if "contrarian" in sc:
        contrarian = float(sc["contrarian"])
    else:
        contrarian = 0.0
        d_h = direction_of(h.get("statement") or "")
        if d_h:
            for i in because:
                d_f = _finding_direction(findings_by_id.get(i) or {})
                if d_f and d_f != d_h:
                    contrarian = 1.0
                    break
    total = (WEIGHTS["anchor"] * anchor + WEIGHTS["effect"] * effect + WEIGHTS["novelty"] * novelty
             + WEIGHTS["checkable"] * checkable + WEIGHTS["grounding"] * grounding
             + WEIGHTS["contrarian"] * contrarian)
    sc.update({"anchor": anchor, "effect": effect, "novelty": round(novelty, 4), "checkable": checkable,
               "grounding": round(grounding, 4), "contrarian": contrarian, "total": round(total, 4)})
    return sc


def rank_hypotheses(hyps, findings, facts, *, k: int, per_lens: int = 2,
                    key_number_ids: Iterable[str] = ()) -> List[Dict]:
    """Score every hypothesis that was not rejected and select at most
    ``k``: first the best of each lens (the lens with the best hypothesis
    first, so that when ``k`` is smaller than the number of lenses the
    weakest lens is the one left out), then the rest by total with at most ``per_lens`` per lens. Swap-in:
    when no selected hypothesis refers to the top finding and an
    unselected one does with a total of at least 0.8 × the k-th total,
    it replaces the k-th (the lowest of its own lens instead when the
    per-lens cap would break). Selected ones get ``status="selected"`` and
    ``rank`` 1.. by total; the others ``not_selected``. Returns ``hyps``
    (same order, updated in place)."""
    hyps = [h for h in hyps or [] if isinstance(h, dict)]
    findings = [f for f in findings or [] if isinstance(f, dict)]
    ordered_findings = sorted(findings, key=lambda f: (-float(f.get("interest") or 0.0),
                                                       str(f.get("id") or ""), str(f.get("key") or "")))
    top_ids = {str(f.get("id")) for f in ordered_findings[:TOP_FINDINGS] if f.get("id")}
    top_finding = str(ordered_findings[0].get("id") or "") if ordered_findings else ""
    key_ids = {str(i) for i in key_number_ids or []}
    key_facts = {str(f.get("id")) for f in facts or [] if isinstance(f, dict) and f.get("id")
                 and (f.get("key_number") or (f.get("ledger_id") and str(f.get("ledger_id")) in key_ids))}
    by_id = {str(f.get("id")): f for f in findings if f.get("id")}

    live = [h for h in hyps if h.get("status") != "rejected"]
    for h in live:
        h["scores"] = score_hypothesis(h, top_ids=top_ids, key_ids=key_ids, key_facts=key_facts,
                                       findings_by_id=by_id)
    position = {id(h): n for n, h in enumerate(live)}

    def sort_key(h: Dict[str, Any]) -> Tuple[float, int]:
        return (-h["scores"]["total"], position[id(h)])

    k = max(0, int(k or 0))
    per_lens = max(1, int(per_lens or 1))
    selected: List[Dict[str, Any]] = []
    best_of: Dict[Any, Dict[str, Any]] = {}
    for h in sorted(live, key=sort_key):
        best_of.setdefault(h.get("lens"), h)
    # diversity: the best of each lens, the strongest lens first
    for h in sorted(best_of.values(), key=sort_key):
        if len(selected) >= k:
            break
        selected.append(h)

    def lens_count(lens: Any, among: List[Dict[str, Any]]) -> int:
        return sum(1 for h in among if h.get("lens") == lens)
    # fill by total, at most per_lens per lens
    for h in sorted(live, key=sort_key):
        if len(selected) >= k:
            break
        if _member(h, selected) or lens_count(h.get("lens"), selected) >= per_lens:
            continue
        selected.append(h)

    # swap-in: the top finding must be addressed when a good enough
    # hypothesis refers to it
    if selected and top_finding and not any(top_finding in (h.get("because") or []) for h in selected):
        kth = sorted(selected, key=sort_key)[-1]
        candidates = sorted((h for h in live if not _member(h, selected)
                             and top_finding in (h.get("because") or [])), key=sort_key)
        if candidates and candidates[0]["scores"]["total"] >= SWAP_IN_FRACTION * kth["scores"]["total"]:
            cand = candidates[0]
            out = kth
            if cand.get("lens") != kth.get("lens") and lens_count(cand.get("lens"), selected) >= per_lens:
                out = sorted((h for h in selected if h.get("lens") == cand.get("lens")), key=sort_key)[-1]
            selected = [cand if h is out else h for h in selected]
            cand["scores"]["swap_in"] = 1.0

    chosen = {id(h) for h in selected}
    for rank, h in enumerate(sorted(selected, key=sort_key), 1):
        h["status"] = "selected"
        h["rank"] = rank
    for h in live:
        if id(h) not in chosen:
            h["status"] = "not_selected"
            h["rank"] = None
    return hyps
