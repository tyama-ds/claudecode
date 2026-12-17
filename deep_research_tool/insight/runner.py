"""
The insight pass (skill ``insight``): one stage, two steps, one record.

1. Facts → statements → calculations → cross-checks → ranked findings
   (``insight.facts`` / ``calc`` / ``crosscheck``; 0 LLM calls).
2. Only when the LLM is allowed and the limits and the ledger digest
   allow it: lens selection, the digest, one call per lens (started only
   in the first half of the stage time), screening, ranking, then checks
   in rank order until the deadline (one search and one judge call each;
   a selected hypothesis not checked in time becomes 未確認 with reason
   ``deadline``). The quoted pages are registered in the locker at the
   very end (D8), so a cancelled or crashed stage leaves no orphans.

``run_insight_pass`` returns the record of the stage C design §4 with
its ``chapter`` block filled by ``insight.chapter.render_insight_chapter``.
``RunCancelled`` always propagates; any other error of step 2 leaves the
calculation layer (status ``failed``, a warning in the record). An error
of step 1 propagates: the caller warns and attaches no chapter.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from .calc import compute
from .chapter import render_insight_chapter
from .checker import (apply_registration, basis_urls_of, build_locker_index, check_hypothesis, new_check,
                      register_pages)
from .crosscheck import cross_check, rank_findings
from .facts import EXCLUDED_KEYS, build_facts, build_statements
from .labels import lang_of
from .lenses import MIN_DIGEST_ITEMS, digest_cap, digest_items, ledger_digest, run_lenses, select_lenses
from .models import INSIGHT_VERSION
from .rank import known_texts_for, rank_hypotheses, screen

# the clock the deadline refers to (epoch seconds, like insight.checker)
_now = time.time

# lens calls start only in this first share of the stage time
LENS_PHASE_SHARE = 0.5
# hypotheses selected per lens at most
PER_LENS = 2

WARNINGS: Dict[str, Dict[str, str]] = {
    "ja": {
        "no_store": "数値の抽出が行われていないため、考察の計算の層は記述の突き合わせだけです。",
        "no_hypotheses": "考察の仮説を LLM から得られませんでした。計算の層だけを載せます。",
        "no_web": "Web を検索しない設定のため、仮説は集めた資料の中だけで確かめました。",
        "empty": "考察の材料が無いため、考察の章は作りませんでした。",
        "error": "考察の仮説の段階でエラーが起きたため、計算の層だけを載せます: {error}",
    },
    "en": {
        "no_store": "No numbers were extracted, so the calculation layer of the analysis chapter holds only the "
                    "statement checks.",
        "no_hypotheses": "No hypotheses were obtained from the LLM for the analysis chapter; only the calculation "
                         "layer is shown.",
        "no_web": "Web search is off, so the hypotheses were checked against the collected material only.",
        "empty": "There was no material for the analysis chapter, so none was written.",
        "error": "An error occurred in the hypothesis step of the analysis chapter; only the calculation layer is "
                 "shown: {error}",
    },
}

_PROGRESS = {
    "ja": {"calc": "台帳の数値を計算で突き合わせています",
           "hyp": "台帳の数値を計算で突き合わせ、別の視点の仮説を確かめています（視点 {l}/{L}・確認 {c}/{C}）"},
    "en": {"calc": "Cross-checking the ledger's numbers with calculations",
           "hyp": "Cross-checking the ledger's numbers and checking hypotheses from other viewpoints "
                  "(lenses {l}/{L}, checks {c}/{C})"},
}


@dataclass
class InsightInputs:
    """Everything the pass needs, collected by the pipeline with no LLM
    call (stage C design §3.2). ``deadline`` is an epoch time
    (``time.time()``). ``limits``: {"lenses", "checks", "seconds",
    "chapter_chars"}. ``llm_skip_reason`` (optional) names why
    ``allow_llm`` is False ("time_budget" | "start_gate"); the default
    reading of allow_llm=False is "time_budget"."""
    query: str
    language: str
    key: str
    scale: str
    session_id: str
    store_points: Optional[list]
    store_source: str                       # "figure_first" | "classic" | "file" | "none"
    ledger: Any
    ledger_source: str                      # "figure_first" | "built"
    units: List[Dict]
    locker: Any
    policy: Any
    body_texts: Dict[str, str]
    key_number_ids: List[str]
    limits: Dict[str, int]
    allow_llm: bool
    allow_search: bool
    deadline: float
    current_year: int
    lens_llm: Any
    judge_llm: Any
    search_client: Any
    content_filter: Any
    local_small_context: bool
    workers: int
    progress: Callable[[str], None]
    cancel_check: Callable[[], None]
    checkpoint: Optional[Callable[[], Any]]
    classify: Optional[Callable] = None
    llm_skip_reason: str = ""


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _model_name(llm: Any) -> str:
    for attr in ("model", "model_name"):
        value = getattr(llm, attr, None)
        if isinstance(value, str) and value.strip():
            return value.strip()[:100]
    return ""


def new_record(inp: InsightInputs) -> Dict[str, Any]:
    """The record before the pass runs (§4)."""
    limits = inp.limits or {}
    rec_limits = {"lenses": _int(limits.get("lenses")), "checks": _int(limits.get("checks")),
                  "seconds": _int(limits.get("seconds"))}
    if limits.get("chapter_chars"):
        rec_limits["chapter_chars"] = _int(limits.get("chapter_chars"))
    return {
        "version": INSIGHT_VERSION, "status": "empty",
        "session_id": str(inp.session_id or ""), "key": str(inp.key or ""),
        "language": lang_of(inp.language), "scale": str(inp.scale or "pro"),
        "limits": rec_limits, "allow_llm": bool(inp.allow_llm), "web_search": bool(inp.allow_search),
        "inputs": {"store": str(inp.store_source or "none"), "ledger": str(inp.ledger_source or ""),
                   "points": 0, "facts": 0, "statements": 0, "units": 0,
                   "excluded": {k: 0 for k in EXCLUDED_KEYS}},
        "facts": [], "statements": [], "calcs": [], "findings": [], "calc_refusals": {},
        "lenses": [], "hypotheses": [], "digest": {},
        "chapter": {"chars": 0, "printed": {"findings": [], "hypotheses": [], "calcs": []}, "sources": [],
                    "dropped": {"findings": [], "hypotheses": []}},
        "pending_pages": [],
        "counts": {"llm_lens": 0, "llm_judge": 0, "searches": 0, "fetches": 0},
        "seconds": {"facts": 0.0, "calc": 0.0, "lenses": 0.0, "checks": 0.0, "render": 0.0, "total": 0.0},
        "skipped": [], "warnings": [],
        "model": {"lens": _model_name(inp.lens_llm), "judge": _model_name(inp.judge_llm)},
    }


# ----------------------------------------------------------------------
# sources of statements and quotes (exact Evidence.url values)
# ----------------------------------------------------------------------

def _resolve(locker: Any, urls: List[str], evidence_ids: List[str]) -> Optional[Dict[str, str]]:
    if locker is None:
        return None
    ev = None
    for eid in evidence_ids:
        if eid:
            try:
                ev = locker.get_evidence(str(eid))
            except Exception:  # noqa: BLE001
                ev = None
            if ev is not None:
                break
    if ev is None and hasattr(locker, "get_by_url"):
        for url in urls:
            if url:
                try:
                    ev = locker.get_by_url(str(url))
                except Exception:  # noqa: BLE001
                    ev = None
                if ev is not None:
                    break
    if ev is None or not getattr(ev, "url", ""):
        return None
    return {"evidence_id": str(ev.id), "url": str(ev.url), "title": str(getattr(ev, "title", "") or "")}


def _resolve_sources(statements: List[Dict[str, Any]], findings: List[Dict[str, Any]], locker: Any) -> None:
    """Give every statement and finding quote a ``source`` {evidence_id,
    url, title} from the locker: the chapter cites Evidence.url exactly
    (the renumbering maps by it)."""
    for s in statements:
        src = _resolve(locker, list(s.get("urls") or []), list(s.get("evidence_ids") or []))
        if src:
            s["source"] = src
    for x in findings:
        for q in x.get("quotes") or []:
            if isinstance(q, dict):
                src = _resolve(locker, [q.get("url") or ""], [q.get("evidence_id") or ""])
                if src:
                    q["source"] = src


# ----------------------------------------------------------------------
# the pass
# ----------------------------------------------------------------------

class _Stage:
    def __init__(self, inp: InsightInputs):
        self.inp = inp
        self.lang = lang_of(inp.language)
        self.t0 = _now()

    def cancel(self) -> None:
        if self.inp.cancel_check is not None:
            self.inp.cancel_check()

    def say(self, text: str) -> None:
        if self.inp.progress is None:
            return
        try:
            self.inp.progress(text)
        except Exception:  # noqa: BLE001 - progress is a display nicety
            pass

    def hyp_progress(self, lenses_done: int, lenses: int, checks_done: int, checks: int) -> None:
        self.say(_PROGRESS[self.lang]["hyp"].format(l=lenses_done, L=lenses, c=checks_done, C=checks))

    def warn(self, rec: Dict[str, Any], key: str, **kw: Any) -> None:
        text = WARNINGS[self.lang][key].format(**kw)
        if text not in rec["warnings"]:
            rec["warnings"].append(text)


def run_insight_pass(inp: InsightInputs) -> Dict:
    """The record of the stage C design §4 (pending pages registered)."""
    st = _Stage(inp)
    rec = new_record(inp)
    lang = st.lang
    st.cancel()
    st.say(_PROGRESS[lang]["calc"])

    # step 1: facts, statements, calculations, cross-checks (no LLM)
    t = _now()
    points = list(inp.store_points or [])
    if points:
        facts, excluded = build_facts(points, inp.locker, inp.policy, ledger=inp.ledger,
                                      key_number_ids=list(inp.key_number_ids or []))
    else:
        facts, excluded = [], {k: 0 for k in EXCLUDED_KEYS}
    statements = build_statements(inp.ledger)
    units = [u for u in inp.units or [] if isinstance(u, dict)]
    rec["inputs"].update({"points": len(points), "facts": len(facts), "statements": len(statements),
                          "units": len(units), "excluded": dict(excluded)})
    if not points or str(inp.store_source or "none") == "none":
        rec["inputs"]["store"] = "none" if not points else rec["inputs"]["store"]
        st.warn(rec, "no_store")
    rec["seconds"]["facts"] = round(_now() - t, 3)
    st.cancel()

    t = _now()
    body = dict(inp.body_texts or {})
    calcs, findings, refusals = compute(facts, current_year=int(inp.current_year))
    extra, more = cross_check(facts, statements, units, calcs, body_texts=body, current_year=int(inp.current_year))
    calcs = list(calcs) + list(extra)
    findings = rank_findings(list(findings) + list(more), facts, body_texts=body,
                             key_number_ids=list(inp.key_number_ids or []))
    _resolve_sources(statements, findings, inp.locker)
    rec.update({"facts": facts, "statements": statements, "calcs": calcs, "findings": findings,
                "calc_refusals": dict(refusals)})
    rec["seconds"]["calc"] = round(_now() - t, 3)
    st.cancel()

    # step 2: hypotheses
    from ..utils.cancellation import RunCancelled
    error: Optional[str] = None
    try:
        _hypotheses(st, rec)
    except RunCancelled:
        raise
    except Exception as exc:  # noqa: BLE001 - the calculation layer still stands
        error = f"{type(exc).__name__}: {str(exc)[:160]}"
        st.warn(rec, "error", error=error)
    # no cancel check here: the registered pages are on disk, so the pass is
    # returned, saved and marked (a cancel takes effect at the next stage)

    # the chapter block of the record (the pipeline renders again at insertion)
    t = _now()
    if error:
        rec["status"] = "failed"
    render_insight_chapter(rec, language=lang, max_chars=_int((inp.limits or {}).get("chapter_chars")) or None,
                           model_name=rec["model"]["lens"])
    rec["seconds"]["render"] = round(_now() - t, 3)
    rec["status"] = _status(rec, error)
    if rec["status"] == "empty":
        st.warn(rec, "empty")
    rec["seconds"]["total"] = round(_now() - st.t0, 3)
    return rec


def _skip(rec: Dict[str, Any], what: str, reason: str) -> None:
    rec["skipped"].append({"what": what, "reason": reason})


def _hypotheses(st: _Stage, rec: Dict[str, Any]) -> None:
    inp, lang = st.inp, st.lang
    limits = inp.limits or {}
    max_lenses = max(0, min(6, _int(limits.get("lenses"))))
    max_checks = max(0, _int(limits.get("checks")))
    facts, statements = rec["facts"], rec["statements"]
    calcs, findings = rec["calcs"], rec["findings"]
    body = dict(inp.body_texts or {})

    reason = None
    if not inp.allow_llm:
        reason = inp.llm_skip_reason or "time_budget"
    elif max_checks <= 0:
        reason = "checks_zero"
    elif max_lenses <= 0:
        reason = "lenses_zero"
    elif inp.lens_llm is None:
        reason = "no_llm"
    lenses: List[Tuple[str, str]] = []
    digest: Dict[str, Any] = {}
    if reason is None:
        lenses = select_lenses(findings, facts, statements, body, max_lenses)
        cap = digest_cap(saving=str(inp.scale) == "saving", local_small_context=bool(inp.local_small_context))
        digest = ledger_digest(facts, statements, calcs, findings, language=lang, max_chars=cap)
        rec["digest"] = {"chars": len(digest.get("text") or ""), "items": digest_items(digest), "cap": cap,
                         "ids": len(digest.get("ids") or ())}
        if digest_items(digest) < MIN_DIGEST_ITEMS:
            reason = "small_digest"
        elif not lenses:
            reason = "lenses_zero"
    if reason is not None:
        _skip(rec, "hypotheses", reason)
        return

    # lenses: started only in the first half of the stage time
    t = _now()
    stage_time = max(0.0, float(inp.deadline) - st.t0)
    lens_deadline = st.t0 + LENS_PHASE_SHARE * stage_time
    started = [0]

    def should_stop() -> bool:
        st.cancel()
        if _now() >= lens_deadline:
            return True
        started[0] += 1
        st.hyp_progress(started[0], len(lenses), 0, max_checks)
        return False
    st.hyp_progress(0, len(lenses), 0, max_checks)
    hyps, runs = run_lenses(inp.lens_llm, lenses, inp.query, digest, language=lang,
                            workers=max(1, _int(inp.workers, 1)), should_stop=should_stop)
    rec["lenses"], rec["hypotheses"] = runs, hyps
    rec["counts"]["llm_lens"] = sum(1 for r in runs if r.get("status") in ("ok", "no_json")
                                    or (r.get("status") == "failed" and r.get("error") != "no LLM client"))
    for r in runs:
        if r.get("status") == "skipped_time":
            _skip(rec, f"lens:{r.get('lens')}", "deadline")
    kept, _rejected = screen(hyps, digest=digest, known_texts=known_texts_for(statements, findings, body, lang))
    for r in runs:
        r["kept"] = sum(1 for h in kept if h.get("lens") == r.get("lens"))
    rank_hypotheses(hyps, findings, facts, k=max_checks, per_lens=PER_LENS,
                    key_number_ids=list(inp.key_number_ids or []))
    rec["seconds"]["lenses"] = round(_now() - t, 3)
    if not kept and rec["counts"]["llm_lens"]:
        st.warn(rec, "no_hypotheses")
    selected = sorted((h for h in hyps if h.get("status") == "selected"),
                      key=lambda h: (_int(h.get("rank"), 10 ** 6), str(h.get("id"))))
    st.cancel()
    if not selected:
        return

    # checks in rank order until the deadline
    t = _now()
    index = build_locker_index(inp.locker, lang) if inp.locker is not None else None
    pending: List[Dict[str, Any]] = []
    for i, h in enumerate(selected, 1):
        st.cancel()
        st.hyp_progress(started[0], len(lenses), i, len(selected))
        if _now() >= float(inp.deadline):
            check = new_check(lang, str(h.get("query") or ""))
            check["reason"] = "deadline"
            h["check"] = check
            _skip(rec, f"check:{h.get('id')}", "deadline")
            continue
        basis = basis_urls_of(h, facts, statements, calcs, findings)
        check, found = check_hypothesis(h, judge_llm=inp.judge_llm, search_client=inp.search_client,
                                        locker=inp.locker, locker_index=index, allow_search=bool(inp.allow_search),
                                        basis_urls=basis, language=lang, content_filter=inp.content_filter,
                                        cancel_check=inp.cancel_check, deadline=float(inp.deadline))
        h["check"] = check
        pending.extend(found)
    checks = [h["check"] for h in selected if isinstance(h.get("check"), dict)]
    rec["counts"]["llm_judge"] = sum(1 for c in checks if c.get("judged"))
    rec["counts"]["searches"] = sum(1 for c in checks if c.get("searched"))
    rec["counts"]["fetches"] = sum(_int(c.get("fetches")) for c in checks)
    if not inp.allow_search and any(c.get("reason") != "deadline" for c in checks):
        st.warn(rec, "no_web")
    rec["seconds"]["checks"] = round(_now() - t, 3)

    # registration at the very end of the stage (D8)
    st.cancel()
    rec["pending_pages"] = []
    registered = register_pages(pending, inp.locker, key=str(inp.key or ""), classify=inp.classify)
    apply_registration(hyps, registered, lang)
    if registered and inp.checkpoint is not None:
        inp.checkpoint()


def _status(rec: Dict[str, Any], error: Optional[str]) -> str:
    printed = (rec.get("chapter") or {}).get("printed") or {}
    if not printed.get("findings") and not printed.get("hypotheses"):
        return "empty"
    if error:
        return "failed"
    if not printed.get("hypotheses"):
        return "calc_only"
    runs = rec.get("lenses") or []
    late = any(r.get("status") in ("skipped_time", "failed") for r in runs)
    late = late or any(((h.get("check") or {}).get("reason") == "deadline")
                       for h in rec.get("hypotheses") or [] if h.get("status") == "selected")
    return "partial" if late else "complete"
