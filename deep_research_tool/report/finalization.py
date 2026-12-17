"""
Finalization pipeline - state-based decisions for the final report loop.

Implements the pipeline tail:

    draft -> verify -> decide -> (research | rewrite | compress |
    finalize-with-limitations) -> re-verify -> accept -> render

Design principles (from the pipeline specification):
- The text that ships is the text that was verified: any LLM edit to the
  body triggers re-verification, and nothing edits the body after the
  final verification (only deterministic rendering).
- "Not enough" never automatically means "search more": evidence
  shortage (RESEARCH) is separated from explanation shortage
  (REWRITE_FROM_EVIDENCE) and from redundancy (COMPRESS_FROM_EVIDENCE).
- Length is an adaptive range derived from information units, not a
  fixed quota. Short-but-complete is acceptable; useful overshoot within
  the hard maximum is never trimmed. hard_min / hard_max are absolute
  ONLY when the user explicitly set them.
- Loops are bounded; when search cannot resolve an issue the run ends
  with limitations stated in the body (FINALIZE_WITH_LIMITATIONS).
  FINALIZE_WITH_LIMITATIONS order: hedge edits -> deterministic
  limitations section -> citation machine check -> full re-verification
  of the final body -> freeze. The safety-net exit follows the same
  order, so no body ever ships without a verification pass over its
  final form.
- An unverifiable body (verifier failure, zero claims on factual text)
  is NEVER accepted: it ends in FINALIZE_WITH_LIMITATIONS or an error.
- The LLM produces structured assessments; the state choice and every
  threshold comparison happen in Python.
"""

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional


class ResearchDecision(Enum):
    ACCEPT = "accept"
    RESEARCH = "research"
    REWRITE_FROM_EVIDENCE = "rewrite_from_evidence"
    COMPRESS_FROM_EVIDENCE = "compress_from_evidence"
    FINALIZE_WITH_LIMITATIONS = "finalize_with_limitations"


# Issue types produced by verification / assessment
ISSUE_UNSUPPORTED = "unsupported_claim"
ISSUE_CONTRADICTED = "contradicted_claim"
ISSUE_UNCERTAIN = "uncertain_claim"
ISSUE_UNCITED_CLAIM = "claim_without_citation"
ISSUE_UNANSWERED_QUESTION = "unanswered_critical_question"
ISSUE_INSUFFICIENT_EXPLANATION = "insufficient_explanation"
ISSUE_UNUSED_EVIDENCE = "unused_high_importance_evidence"
ISSUE_REDUNDANCY = "redundant_content"
ISSUE_INVALID_CITATION = "invalid_citation"
# the deterministic body parser and the LLM disagree about which
# citations a claim carries -> the claim fails closed (audit item A)
ISSUE_CITATION_ASSOCIATION_FAILURE = "citation_association_failure"
ISSUE_ORPHAN_CITATION = "orphan_citation"
ISSUE_ALL_CITATIONS_DELETED = "all_citations_deleted"
ISSUE_OVER_HARD_MAX = "over_hard_max"
ISSUE_UNDER_HARD_MIN = "under_hard_min"
ISSUE_VERIFICATION_FAILURE = "verification_failure"
ISSUE_STALE_OR_NON_PRIMARY = "stale_or_non_primary_sources"

# Issues that say a statement of the body is wrong or badly cited. Under
# the report scale an edit may not lengthen a section — EXCEPT the
# correction of such a statement, which is always worth a few characters
# (「100億円」→「約120.5億円」).
CORRECTION_ISSUE_TYPES = frozenset({
    ISSUE_UNSUPPORTED, ISSUE_CONTRADICTED, ISSUE_UNCERTAIN, ISSUE_UNCITED_CLAIM,
    ISSUE_INVALID_CITATION, ISSUE_CITATION_ASSOCIATION_FAILURE,
    ISSUE_ORPHAN_CITATION, ISSUE_ALL_CITATIONS_DELETED,
    ISSUE_STALE_OR_NON_PRIMARY,
})

# primary/freshness gate states (3-state, never a silent boolean)
FRESHNESS_PASS = "pass"
FRESHNESS_FAIL = "fail"
FRESHNESS_NOT_REQUIRED = "not_required"


@dataclass
class VerificationIssue:
    """One structured problem found in the candidate body."""
    section_id: str = ""
    claim_id: str = ""
    type: str = ""
    severity: str = "important"       # critical / important / minor
    claim: str = ""
    reason: str = ""
    supporting_source_ids: List[str] = field(default_factory=list)
    needed_evidence: Optional[str] = None
    search_queries: List[str] = field(default_factory=list)
    fallback_action: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "section_id": self.section_id,
            "claim_id": self.claim_id,
            "type": self.type,
            "severity": self.severity,
            "claim": self.claim,
            "reason": self.reason,
            "supporting_source_ids": self.supporting_source_ids,
            "needed_evidence": self.needed_evidence,
            "search_queries": self.search_queries,
            "fallback_action": self.fallback_action,
        }


@dataclass
class SectionAssessment:
    """Per-section length/content evaluation (spec section 5)."""
    section_id: str
    importance: str = "normal"         # high / normal / low
    actual_chars: int = 0
    recommended_min_chars: int = 0
    recommended_chars: int = 0
    recommended_max_chars: int = 0
    missing_content_units: List[str] = field(default_factory=list)
    unused_evidence_ids: List[str] = field(default_factory=list)
    redundant_passages: List[str] = field(default_factory=list)
    recommended_action: str = ResearchDecision.ACCEPT.value
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "section_id": self.section_id,
            "importance": self.importance,
            "actual_chars": self.actual_chars,
            "recommended_min_chars": self.recommended_min_chars,
            "recommended_chars": self.recommended_chars,
            "recommended_max_chars": self.recommended_max_chars,
            "missing_content_units": self.missing_content_units,
            "unused_evidence_ids": self.unused_evidence_ids,
            "redundant_passages": self.redundant_passages,
            "recommended_action": self.recommended_action,
            "reason": self.reason,
        }


@dataclass
class VerificationMetrics:
    """Aggregated metrics for one verification pass."""
    critical_question_coverage: float = 1.0
    claim_support_score: float = 1.0
    unsupported_critical_claims: int = 0
    uncertain_critical_claims: int = 0
    unsupported_count: int = 0
    contradicted_count: int = 0
    uncertain_count: int = 0
    unresolved_contradictions: int = 0
    citations_valid: bool = True
    # primary/freshness gate: pass / fail / not_required (3-state)
    primary_freshness: str = FRESHNESS_NOT_REQUIRED
    actual_body_chars: int = 0
    preferred_body_chars: Optional[int] = None
    recommended_min_chars: int = 0
    recommended_chars: int = 0
    recommended_max_chars: int = 0
    missing_content_units: List[str] = field(default_factory=list)
    unused_high_importance_evidence_ids: List[str] = field(default_factory=list)
    redundant_passages: List[str] = field(default_factory=list)
    # fail-closed accounting: the verifier records HOW MUCH it verified
    claims_total: int = 0
    skipped_minor_claims: int = 0     # fast profile: sampled-out minors
    chunks_total: int = 0
    chunks_failed: int = 0
    extraction_errors: List[str] = field(default_factory=list)
    # True when verification could not actually verify the body
    # (0 claims on factual text, all chunks failed, verifier crash):
    # such a body must never be ACCEPTed.
    verification_failed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "critical_question_coverage": self.critical_question_coverage,
            "claim_support_score": self.claim_support_score,
            "unsupported_critical_claims": self.unsupported_critical_claims,
            "uncertain_critical_claims": self.uncertain_critical_claims,
            "unsupported_count": self.unsupported_count,
            "contradicted_count": self.contradicted_count,
            "uncertain_count": self.uncertain_count,
            "unresolved_contradictions": self.unresolved_contradictions,
            "citations_valid": self.citations_valid,
            "primary_freshness": self.primary_freshness,
            "actual_body_chars": self.actual_body_chars,
            "preferred_body_chars": self.preferred_body_chars,
            "recommended_min_chars": self.recommended_min_chars,
            "recommended_chars": self.recommended_chars,
            "recommended_max_chars": self.recommended_max_chars,
            "missing_content_units": self.missing_content_units,
            "unused_high_importance_evidence_ids":
                self.unused_high_importance_evidence_ids,
            "redundant_passages": self.redundant_passages,
            "claims_total": self.claims_total,
            "skipped_minor_claims": self.skipped_minor_claims,
            "chunks_total": self.chunks_total,
            "chunks_failed": self.chunks_failed,
            "extraction_errors": self.extraction_errors,
            "verification_failed": self.verification_failed,
        }


@dataclass
class StructuredVerdict:
    """The structured verification output (spec section 3)."""
    decision: str = ResearchDecision.ACCEPT.value   # advisory; Python re-decides
    issues: List[VerificationIssue] = field(default_factory=list)
    metrics: VerificationMetrics = field(default_factory=VerificationMetrics)
    section_assessments: Dict[str, SectionAssessment] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "decision": self.decision,
            "issues": [i.to_dict() for i in self.issues],
            "metrics": self.metrics.to_dict(),
            "section_assessments": {
                k: v.to_dict() for k, v in self.section_assessments.items()},
        }

    def issues_of(self, *types: str) -> List[VerificationIssue]:
        return [i for i in self.issues if i.type in types]

    def critical_issues(self) -> List[VerificationIssue]:
        return [i for i in self.issues if i.severity == "critical"]


# ---------------------------------------------------------------------------
# Body character counting (markdown syntax / TOC / references excluded)
# ---------------------------------------------------------------------------

_REFERENCE_HEADINGS = (
    "参考文献", "引用文献", "references", "sources", "bibliography",
    "出典一覧", "用語集", "glossary", "処理中の警告",
)


def count_body_chars(text: str, exclude_references: bool = True) -> int:
    """Count body characters, excluding markdown syntax, TOC and references.

    Used for every length judgement so that markup and reference lists
    never inflate the perceived body size.
    """
    if not text:
        return 0
    lines = []
    in_code = False
    in_reference = False
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip().lower()
            if exclude_references and any(
                    h in title for h in _REFERENCE_HEADINGS):
                in_reference = True
                continue
            in_reference = False
            continue    # headings are structure, not body
        if in_reference:
            continue
        if stripped.startswith("|"):        # tables: keep cell text only
            stripped = re.sub(r"[|:\-\s]+", "", stripped)
        lines.append(stripped)
    body = "\n".join(lines)
    body = re.sub(r"\[SOURCE:?\s*\d+\]", "", body)        # citation tags
    body = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", body)      # images
    body = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", body)  # links -> text
    body = re.sub(r"[*_`>#]+", "", body)                  # md tokens
    body = re.sub(r"\s+", "", body)                       # whitespace
    return len(body)


# ---------------------------------------------------------------------------
# Decision logic (pure Python; spec sections 2, 5, 7)
# ---------------------------------------------------------------------------

@dataclass
class LoopBudget:
    """Round limits and stagnation state for the finalization loop."""
    max_final_research_rounds: int = 2
    max_final_revision_rounds: int = 2
    max_no_improvement_rounds: int = 1
    min_score_improvement: float = 0.03
    min_new_independent_sources: int = 1
    min_claim_support_score: float = 0.85
    required_critical_coverage: float = 1.0

    research_rounds: int = 0
    revision_rounds: int = 0
    no_improvement_rounds: int = 0
    prev_score: Optional[float] = None
    seen_queries: set = field(default_factory=set)
    seen_urls: set = field(default_factory=set)
    # report scale "saving": returns True once the run's time budget is
    # exceeded — no further research / revision round starts after that
    # (asked between rounds; None = no time budget)
    stop_fn: Optional[Callable[[], bool]] = None

    def _stopped(self) -> bool:
        return bool(self.stop_fn and self.stop_fn())

    def research_allowed(self) -> bool:
        if self._stopped():
            return False
        # Strict comparisons: max_no_improvement_rounds=1 means ONE
        # stagnant round stops further research (was off-by-one).
        return (self.research_rounds < self.max_final_research_rounds
                and self.no_improvement_rounds < max(
                    1, self.max_no_improvement_rounds))

    def revision_allowed(self) -> bool:
        if self._stopped():
            return False
        return self.revision_rounds < self.max_final_revision_rounds

    def novel_queries(self, queries: List[str]) -> List[str]:
        """Drop queries already tried (identical or near-identical)."""
        fresh = []
        for q in queries:
            key = re.sub(r"\s+", "", (q or "").lower())
            if not key or key in self.seen_queries:
                continue
            # near-duplicate: an already-seen query containing / contained by
            if any(key in s or s in key for s in self.seen_queries):
                continue
            self.seen_queries.add(key)
            fresh.append(q)
        return fresh

    def is_novel_url(self, url: str) -> bool:
        """True exactly once per URL; registers the URL as seen."""
        if not url or url in self.seen_urls:
            return False
        self.seen_urls.add(url)
        return True

    def register_score(self, score: float, resolved_issues: int,
                       new_independent_sources: int) -> None:
        """Track improvement; stagnation feeds the stop conditions."""
        improved = False
        if self.prev_score is not None:
            if (score - self.prev_score) >= self.min_score_improvement:
                improved = True
        if resolved_issues > 0:
            improved = True
        if new_independent_sources >= self.min_new_independent_sources:
            improved = True
        if self.prev_score is None:
            improved = True     # first round is not stagnation
        self.prev_score = score
        if improved:
            self.no_improvement_rounds = 0
        else:
            self.no_improvement_rounds += 1


def passes_hard_gates(verdict: StructuredVerdict, budget: LoopBudget) -> bool:
    """Hard gates that averages and length can never override (spec 7)."""
    m = verdict.metrics
    if m.verification_failed:
        return False
    if m.chunks_failed > 0:
        # unverified body ranges remain -> never a clean ACCEPT
        return False
    if m.critical_question_coverage < budget.required_critical_coverage:
        return False
    if m.unsupported_critical_claims > 0:
        return False
    if m.uncertain_critical_claims > 0 or any(
            i.severity == "critical" for i in verdict.issues_of(
                ISSUE_UNCERTAIN, ISSUE_CITATION_ASSOCIATION_FAILURE)):
        return False
    if not m.citations_valid:
        return False
    if m.primary_freshness == FRESHNESS_FAIL:
        return False
    return True


def decide(
    verdict: StructuredVerdict,
    budget: LoopBudget,
    hard_max_body_chars: Optional[int] = None,
    hard_min_body_chars: Optional[int] = None,
    fixed_target_chars: Optional[int] = None,
    length_tolerance: float = 0.20,
) -> ResearchDecision:
    """Choose the next state. Thresholds live here, not in the LLM.

    Priority: unverifiable body > hard length ceiling > evidence
    problems > citation defects > hard floor > redundancy > shallow
    explanation > accept.

    hard_min / hard_max apply ONLY when the caller passes them (i.e. the
    user explicitly set them); a legacy target_characters value in
    adaptive mode never reaches this function as a hard bound and can
    therefore never trigger research on its own.
    """
    m = verdict.metrics

    # --- unverifiable body is never accepted ---
    if m.verification_failed or m.chunks_failed > 0:
        return ResearchDecision.FINALIZE_WITH_LIMITATIONS

    # --- absolute ceiling: compress (keep claims & citations) ---
    if hard_max_body_chars and m.actual_body_chars > hard_max_body_chars:
        if budget.revision_allowed():
            return ResearchDecision.COMPRESS_FROM_EVIDENCE
        return ResearchDecision.FINALIZE_WITH_LIMITATIONS

    # --- evidence-level problems -> research (bounded). SEVERITY-GATED:
    #     only critical/important gaps justify hitting the web; a body
    #     whose only defects are MINOR/optional claims never researches —
    #     minor gaps end as limitations / optional improvements. ---
    _research_severities = ("critical", "important")
    significant_gaps = [
        i for i in verdict.issues_of(ISSUE_UNSUPPORTED, ISSUE_CONTRADICTED,
                                     ISSUE_UNANSWERED_QUESTION)
        if i.severity in _research_severities]
    needs_research = (
        m.critical_question_coverage < budget.required_critical_coverage
        or m.unsupported_critical_claims > 0
        or m.primary_freshness == FRESHNESS_FAIL
        or any(i.needed_evidence for i in verdict.issues
               if i.severity in _research_severities)
        or bool(significant_gaps)
    )
    if needs_research:
        if budget.research_allowed():
            return ResearchDecision.RESEARCH
        return ResearchDecision.FINALIZE_WITH_LIMITATIONS

    # --- misattributed citations with KNOWN replacement candidates are a
    #     body defect: rewrite swaps the citation; research would be waste ---
    if not m.citations_valid:
        fixable = any(i.type == ISSUE_INVALID_CITATION
                      and i.supporting_source_ids
                      for i in verdict.issues)
        if fixable and budget.revision_allowed():
            return ResearchDecision.REWRITE_FROM_EVIDENCE

    # --- support score below threshold: research ONLY when a critical/
    #     important gap exists to search for. A score dragged down by
    #     MINOR claims alone never triggers a search — it ends with
    #     limitations (severity gate, spec item 15). ---
    if m.claim_support_score < budget.min_claim_support_score:
        if significant_gaps and budget.research_allowed():
            return ResearchDecision.RESEARCH
        # uncited claims while the section HAS registered evidence (an
        # external report in verify-only mode, a draft whose citations
        # were stripped): rewrite from that evidence before giving up —
        # a search cannot help a body that does not cite what it has
        if verdict.issues_of(ISSUE_UNCITED_CLAIM) and budget.revision_allowed():
            return ResearchDecision.REWRITE_FROM_EVIDENCE
        return ResearchDecision.FINALIZE_WITH_LIMITATIONS

    # --- invalid citations are a body defect: fix from evidence, not search ---
    if not m.citations_valid:
        if budget.revision_allowed():
            return ResearchDecision.REWRITE_FROM_EVIDENCE
        return ResearchDecision.FINALIZE_WITH_LIMITATIONS

    # A critical judgement failure cannot be hidden by a high average.
    # Evidence gaps and repairable citation failures were handled above.
    if m.uncertain_critical_claims > 0 or any(
            i.severity == "critical" for i in verdict.issues_of(
                ISSUE_UNCERTAIN, ISSUE_CITATION_ASSOCIATION_FAILURE)):
        return ResearchDecision.FINALIZE_WITH_LIMITATIONS

    # --- absolute floor (user-set only): expand from EVIDENCE, never
    #     padding — and NEVER research. A character count is a rendering
    #     concern, not an evidence gap: research is triggered ONLY by
    #     unsupported/conflicted/unanswered requirements (above), so a
    #     short body without untapped evidence ends with limitations. ---
    if hard_min_body_chars and m.actual_body_chars < hard_min_body_chars:
        has_untapped_evidence = bool(
            m.unused_high_importance_evidence_ids or m.missing_content_units
            or verdict.issues_of(ISSUE_UNUSED_EVIDENCE,
                                 ISSUE_INSUFFICIENT_EXPLANATION))
        if has_untapped_evidence and budget.revision_allowed():
            return ResearchDecision.REWRITE_FROM_EVIDENCE
        return ResearchDecision.FINALIZE_WITH_LIMITATIONS

    # --- fixed mode: the user-set target ± tolerance is evaluated in
    #     production. Overshoot compresses; shortfall is fixed from
    #     EVIDENCE (rewrite) only — length alone never triggers research,
    #     padding is forbidden, and an over-target body is compressed,
    #     never mechanically truncated ---
    if fixed_target_chars:
        upper = int(fixed_target_chars * (1 + length_tolerance))
        lower = int(fixed_target_chars * (1 - length_tolerance))
        if m.actual_body_chars > upper and budget.revision_allowed():
            return ResearchDecision.COMPRESS_FROM_EVIDENCE
        if m.actual_body_chars < lower:
            has_untapped = bool(
                m.unused_high_importance_evidence_ids
                or m.missing_content_units)
            if has_untapped and budget.revision_allowed():
                return ResearchDecision.REWRITE_FROM_EVIDENCE
            return ResearchDecision.FINALIZE_WITH_LIMITATIONS

    # --- redundancy / imbalance -> compress (must carry reasons) ---
    if m.redundant_passages and budget.revision_allowed():
        return ResearchDecision.COMPRESS_FROM_EVIDENCE

    # --- shallow explanation with sufficient evidence -> rewrite, no search ---
    shallow = (
        bool(m.missing_content_units)
        or bool(m.unused_high_importance_evidence_ids)
        or bool(verdict.issues_of(ISSUE_INSUFFICIENT_EXPLANATION,
                                  ISSUE_UNUSED_EVIDENCE,
                                  ISSUE_UNCITED_CLAIM))
    )
    if shallow and budget.revision_allowed():
        return ResearchDecision.REWRITE_FROM_EVIDENCE

    # Short but complete is acceptable; useful overshoot under the hard
    # ceiling is acceptable — no length-only rejections here by design.
    if passes_hard_gates(verdict, budget):
        return ResearchDecision.ACCEPT

    # Gates failed but nothing actionable remains
    if budget.research_allowed():
        return ResearchDecision.RESEARCH
    return ResearchDecision.FINALIZE_WITH_LIMITATIONS


def decide_section_action(assessment: SectionAssessment,
                          evidence_sufficient: bool) -> str:
    """Per-section recommendation (spec section 5, 初稿後判定)."""
    a = assessment
    if a.redundant_passages:
        return ResearchDecision.COMPRESS_FROM_EVIDENCE.value
    if a.missing_content_units:
        if evidence_sufficient:
            return ResearchDecision.REWRITE_FROM_EVIDENCE.value
        return ResearchDecision.RESEARCH.value
    if a.actual_chars < a.recommended_min_chars:
        # short: fine when nothing required is missing
        if evidence_sufficient or not a.missing_content_units:
            return ResearchDecision.ACCEPT.value
        return ResearchDecision.RESEARCH.value
    return ResearchDecision.ACCEPT.value


# ---------------------------------------------------------------------------
# Finalization controller
# ---------------------------------------------------------------------------

class FinalizationController:
    """Runs the bounded verify → decide → act → re-verify loop.

    All actions are injected callables so the controller stays pure and
    testable without a network or a real LLM:

      verify_fn(chapters)                 -> StructuredVerdict
      research_fn(issues, queries)        -> {"new_sources": int}
      rewrite_fn(section_id, issues)      -> new_text or None
      compress_fn(section_id, issues)     -> new_text or None
      hedge_fn(section_id, issues)        -> new_text or None  (limitations)
      validate_citations_fn(section_id, text[, previous_text]) -> bool

    Invariants enforced here:
    - after ANY body change (LLM edit OR deterministic limitations
      append), verify_fn runs again before the loop returns
    - once the loop returns, no further body-changing callable is invoked
      (rendering afterwards must be deterministic)
    - a RESEARCH round with no novel queries is never executed and never
      consumes a research round
    """

    def __init__(
        self,
        verify_fn: Callable,
        research_fn: Callable = None,
        rewrite_fn: Callable = None,
        compress_fn: Callable = None,
        hedge_fn: Callable = None,
        validate_citations_fn: Callable = None,
        budget: LoopBudget = None,
        hard_max_body_chars: Optional[int] = None,
        hard_min_body_chars: Optional[int] = None,
        fixed_target_chars: Optional[int] = None,
        length_tolerance: float = 0.20,
        language: str = "ja",
        progress=None,
        edit_workers: int = 1,
        on_body_change: Callable = None,
        length_fn: Callable = None,
        max_length_passes: int = 2,
        limitations_skip_sections=None,
        no_expand: bool = False,
        fit_ceiling_chars: Optional[int] = None,
        uncounted_sections: Optional[set] = None,
    ):
        self.verify_fn = verify_fn
        # chapters outside the body length (the claim-exempt insight
        # chapter, the image-estimate appendix): the room left under the
        # hard maximum is measured without them, like the verifier's
        # actual_body_chars
        self.uncounted_sections = set(uncounted_sections or ())
        # report scale (neutral / saving): an LLM edit may keep or
        # shorten a section, never lengthen it — a longer result is
        # rejected like an edit with broken citations
        self.no_expand = bool(no_expand)
        # report scale: a body over this many chars gets the length passes
        # of fixed mode (compress toward each section's share) even when
        # the revision budget is spent; None = fixed mode only
        self.fit_ceiling_chars = (int(fit_ceiling_chars)
                                  if fit_ceiling_chars else None)
        # fixed mode: length_fn(section_id, issues) compresses ONE section
        # toward its share of the target (None = section already fits /
        # cannot be edited). These passes run when the loop would end
        # over target — outside the revision budget, because evidence
        # problems or a spent budget must not leave a 4,000-char request
        # at 30,000 chars — and every one is re-verified.
        self.length_fn = length_fn
        self.max_length_passes = max(0, int(max_length_passes or 0))
        # the limitations note goes to the last section NOT in this set
        # (render-only chapters such as the V1 要旨 never reach the body)
        self.limitations_skip_sections = set(limitations_skip_sections or ())
        # called with the chapters after EVERY accepted body change (edits,
        # the limitations append): the runner persists a draft so a run
        # that dies mid-loop resumes from the edited body
        self.on_body_change = on_body_change
        # sections are edited concurrently (rewrite / compress / hedge)
        # when > 1; results are always APPLIED in section order
        self.edit_workers = max(1, int(edit_workers or 1))
        self.research_fn = research_fn
        self.rewrite_fn = rewrite_fn
        self.compress_fn = compress_fn
        self.hedge_fn = hedge_fn
        self.validate_citations_fn = validate_citations_fn or (lambda s, t: True)
        self.budget = budget or LoopBudget()
        self.hard_max_body_chars = hard_max_body_chars
        self.hard_min_body_chars = hard_min_body_chars
        self.fixed_target_chars = fixed_target_chars
        self.length_tolerance = length_tolerance
        self.language = language
        # optional verification.runtime.VerificationProgress: phase and
        # round reporting plus SAFE cancellation/timeout boundaries
        self.progress = progress
        self.history: List[Dict[str, Any]] = []
        self.limitations: List[str] = []
        self._last_new_sources = 0
        # length passes run so far. max_length_passes bounds the run across
        # the ACCEPT and limitations exits, plus one pass when an ACCEPT
        # pass broke the gates and the limitations note must still fit
        self._length_passes_used = 0
        # body chars a length pass must leave free for text appended after
        # it (the 調査上の限界 note); read by the runner's per-section
        # targets while a pass runs, 0 otherwise
        self.length_reserve_chars = 0

    def _checkpoint(self) -> None:
        if self.progress is not None:
            self.progress.checkpoint()

    def _body_changed(self, chapters: Dict[str, str]) -> None:
        if self.on_body_change is None:
            return
        try:
            self.on_body_change(chapters)
        except Exception as e:            # persistence never breaks the loop
            print(f"[Finalize] body draft callback failed: {e}")

    def _map_edits(self, fn: Callable, sections: List[str],
                   issues_for: Callable) -> List[tuple]:
        """Run ``fn(sid, issues_for(sid))`` for every section — in a
        thread pool when ``edit_workers`` > 1 (each section's edit reads
        only its own text and evidence) — and return ``[(sid, new_text)]``
        in INPUT order so the caller applies edits deterministically.
        A failing section yields None (logged); cancellation / timeout
        propagate so the loop stops at the next safe boundary."""
        from ..utils.cancellation import RunCancelled
        from ..verification.runtime import (VerificationCancelled,
                                            VerificationTimeout)
        sections = list(sections)

        def one(sid):
            try:
                self._checkpoint()        # cancel / timeout boundary per section
                return fn(sid, issues_for(sid))
            except (RunCancelled, VerificationCancelled, VerificationTimeout):
                raise
            except Exception as e:
                print(f"[Finalize] revision failed for {sid}: {e}")
                return None

        if self.edit_workers <= 1 or len(sections) <= 1:
            return [(sid, one(sid)) for sid in sections]
        from ..utils.concurrency import ContextThreadPoolExecutor
        workers = min(self.edit_workers, len(sections))
        with ContextThreadPoolExecutor(max_workers=workers) as ex:
            return list(zip(sections, ex.map(one, sections)))

    def _phase(self, phase: str, label: str = "") -> None:
        if self.progress is not None:
            self.progress.set_phase(phase, label)

    # -- helpers ----------------------------------------------------------

    def _sections_with_issues(self, verdict: StructuredVerdict,
                              *types: str) -> List[str]:
        secs = []
        for issue in verdict.issues:
            if types and issue.type not in types:
                continue
            if issue.section_id and issue.section_id not in secs:
                secs.append(issue.section_id)
        return secs

    def _validate_citations(self, section_id: str, text: str,
                            previous_text: Optional[str] = None) -> bool:
        """Call the injected validator; 2-arg validators stay supported."""
        try:
            return self.validate_citations_fn(section_id, text, previous_text)
        except TypeError:
            return self.validate_citations_fn(section_id, text)

    # report scale: softening an unresolved assertion ("〜の可能性がある")
    # needs a few characters; a hedge may grow a section by this much
    HEDGE_GROWTH_RATE = 0.05
    HEDGE_GROWTH_CHARS = 60

    # report scale: the correction of statements judged wrong may grow a
    # section by this much per edit (the larger of the three), and never
    # past the report's hard maximum
    CORRECTION_GROWTH_RATE = 0.05
    CORRECTION_GROWTH_CHARS = 120
    CORRECTION_GROWTH_PER_ISSUE = 60

    @classmethod
    def correction_issues(cls, issues, section_id: Optional[str] = None) -> list:
        """The issues that call for a correction (of ``section_id``)."""
        return [i for i in (issues or [])
                if getattr(i, "type", None) in CORRECTION_ISSUE_TYPES
                and (section_id is None
                     or getattr(i, "section_id", "") in ("", section_id))]

    @classmethod
    def correction_allowance(cls, before_chars: int, n_issues: int) -> int:
        """Characters an edit that corrects ``n_issues`` wrong statements
        may add to a section of ``before_chars`` (0 = nothing to correct)."""
        if n_issues <= 0:
            return 0
        return max(int(before_chars * cls.CORRECTION_GROWTH_RATE),
                   cls.CORRECTION_GROWTH_CHARS,
                   cls.CORRECTION_GROWTH_PER_ISSUE * int(n_issues))

    def _hard_max_room(self, chapters: Dict[str, str]) -> Optional[int]:
        """Characters the body may still grow before the report's hard
        maximum (None = no hard maximum)."""
        ceiling = self.fit_ceiling_chars or self.hard_max_body_chars
        if not ceiling:
            return None
        total = sum(count_body_chars(text or "") for sid, text in chapters.items()
                    if not str(sid).startswith("_")
                    and sid not in self.uncounted_sections)
        return max(0, int(ceiling) - total)

    def _apply_edit(self, chapters: Dict[str, str], section_id: str,
                    new_text: Optional[str], hedge: bool = False,
                    issues=None) -> bool:
        """Apply an edited section iff its citations survive validation.

        The previous text is passed so an edit that deletes every
        citation from a previously-cited section is rejected too.
        ``issues``: what the edit answers — under the report scale an
        edit that corrects statements judged wrong may grow the section
        by a small allowance (within the hard maximum); any other edit
        may only keep or shorten it.
        """
        if not new_text or not new_text.strip():
            return False
        if not self._validate_citations(section_id, new_text,
                                        chapters.get(section_id)):
            print(f"[Finalize] rejected edit for section {section_id}: "
                  f"invalid citations in LLM output")
            return False
        if self.no_expand:
            before = count_body_chars(chapters.get(section_id) or "")
            after = count_body_chars(new_text)
            limit = before
            if hedge:
                limit = max(int(before * (1 + self.HEDGE_GROWTH_RATE)),
                            before + self.HEDGE_GROWTH_CHARS)
            else:
                growth = self.correction_allowance(
                    before, len(self.correction_issues(issues, section_id)))
                room = self._hard_max_room(chapters)
                if room is not None:
                    growth = min(growth, room)
                limit = before + growth
            if after > limit:
                print(f"[Finalize] rejected edit for section {section_id}: "
                      f"{before:,} -> {after:,} chars (the report scale "
                      f"allows {limit:,})")
                return False
        chapters[section_id] = new_text
        self._body_changed(chapters)
        return True

    def _limitations_lines(self, verdict: StructuredVerdict) -> List[str]:
        """The 調査上の限界 note for this verdict ([] when nothing to note).

        Under a fixed length target the note is kept to about 15% of the
        target: the issues that do not fit are summarised in one line
        rather than listed, so the note cannot crowd out the body."""
        unresolved = [i for i in verdict.issues]
        if not unresolved and not self.limitations:
            return []
        ja = self.language == "ja"
        lines = ["", "### 調査上の限界" if ja else "### Research Limitations", ""]
        for note in self.limitations:
            lines.append(f"- {note}")
        room = None
        if self._fixed_band() is not None:
            room = max(300, int(self.fixed_target_chars * 0.15))
            used = count_body_chars("\n".join(lines))
            # what does not fit is summarised: list the most severe points
            # first (the verifier appends unanswered questions, failed
            # verification, citation and freshness failures after every
            # claim issue). Stable, so verifier order holds within a level.
            rank = {"critical": 0, "important": 1}
            unresolved.sort(key=lambda i: rank.get(i.severity, 2))
        for n, i in enumerate(unresolved):
            what = i.claim or i.reason or i.type
            line = (f"- 未解決: {what}（{i.reason or i.type}）" if ja
                    else f"- Unresolved: {what} ({i.reason or i.type})")
            if room is not None:
                size = count_body_chars(line)
                if used + size > room and n > 0:
                    rest = len(unresolved) - n
                    lines.append(
                        f"- ほか{rest}件の未解決の論点があります（一覧は検証結果を参照）。"
                        if ja else
                        f"- {rest} more unresolved point(s) (see the verification results).")
                    break
                used += size
            lines.append(line)
        return lines

    def _limitations_reserve(self, verdict: StructuredVerdict) -> int:
        """Body chars the 調査上の限界 note will add for this verdict."""
        lines = self._limitations_lines(verdict)
        return count_body_chars("\n".join(lines)) if lines else 0

    def _append_limitations(self, chapters: Dict[str, str],
                            verdict: StructuredVerdict) -> bool:
        """Deterministically record unresolved issues in the body.

        Returns True when the body changed (the caller must re-verify)."""
        lines = self._limitations_lines(verdict)
        if not lines:
            return False
        keys = list(chapters.keys())
        # an uncounted (claim-exempt) chapter never receives the note, not
        # even as the fallback when every other section is skipped
        counted = [k for k in keys if k not in self.uncounted_sections]
        eligible = [k for k in counted if k not in self.limitations_skip_sections]
        last_key = (eligible or counted or [None])[-1]
        if last_key is None:
            return False
        chapters[last_key] = chapters[last_key].rstrip() + "\n" + "\n".join(lines)
        return True

    # -- main loop --------------------------------------------------------

    def run(self, chapters: Dict[str, str]) -> Dict[str, Any]:
        """Run the loop; returns final chapters + verdict + decision trail.

        The returned chapters are FROZEN: they have been verified after
        the last body change (including the deterministic limitations
        section), and callers must only apply deterministic rendering
        afterwards.
        """
        verdict = self.verify_fn(chapters)
        max_total_rounds = (self.budget.max_final_research_rounds
                            + self.budget.max_final_revision_rounds + 2)

        for _round in range(max_total_rounds + 1):
            self._checkpoint()      # safe cancel/timeout boundary
            if self.progress is not None:
                self.progress.set_round(_round + 1)
            decision = decide(verdict, self.budget, self.hard_max_body_chars,
                              self.hard_min_body_chars,
                              fixed_target_chars=self.fixed_target_chars,
                              length_tolerance=self.length_tolerance)
            self.history.append({
                "round": _round,
                "decision": decision.value,
                "score": verdict.metrics.claim_support_score,
                "issues": len(verdict.issues),
            })

            if decision == ResearchDecision.ACCEPT:
                fitted = self._fit_fixed_length(chapters, verdict)
                if fitted is not verdict and not self._still_acceptable(fitted):
                    # the length pass changed the body and the re-verified
                    # body would no longer be accepted: never ship it as a
                    # clean ACCEPT — hedge, note and re-verify instead.
                    # That pass kept no room for the note that now
                    # follows, so leave the fallback one pass to fit body
                    # + note (it runs only if they overshoot the band).
                    self._length_passes_used = min(
                        self._length_passes_used,
                        max(0, self.max_length_passes - 1))
                    return self._exit_with_limitations(chapters, fitted)
                return self._finish(chapters, fitted, decision)

            if decision == ResearchDecision.FINALIZE_WITH_LIMITATIONS:
                return self._exit_with_limitations(chapters, verdict)

            changed_any = False
            prev_issue_count = len(verdict.issues)

            if decision == ResearchDecision.RESEARCH:
                self._phase("researching")
                changed_any = self._do_research(chapters, verdict)
            elif decision == ResearchDecision.REWRITE_FROM_EVIDENCE:
                self._phase("revising")
                changed_any = self._do_revision(
                    chapters, verdict, self.rewrite_fn,
                    (ISSUE_INSUFFICIENT_EXPLANATION, ISSUE_UNUSED_EVIDENCE,
                     ISSUE_UNCITED_CLAIM))
            elif decision == ResearchDecision.COMPRESS_FROM_EVIDENCE:
                self._phase("revising")
                changed_any = self._do_revision(
                    chapters, verdict, self.compress_fn,
                    (ISSUE_REDUNDANCY, ISSUE_OVER_HARD_MAX))

            # Any body change (or even a no-op action) demands re-verification
            verdict = self.verify_fn(chapters)
            resolved = max(0, prev_issue_count - len(verdict.issues))
            self.budget.register_score(
                verdict.metrics.claim_support_score,
                resolved_issues=resolved,
                new_independent_sources=self._last_new_sources,
            )
            if not changed_any:
                # action produced nothing -> counts as stagnation
                self.budget.no_improvement_rounds = max(
                    self.budget.no_improvement_rounds, 1)

        # Safety net: bounded loop exhausted. Same exit contract as
        # FINALIZE_WITH_LIMITATIONS: the post-limitations body is
        # re-verified before it ships.
        return self._exit_with_limitations(chapters, verdict,
                                           note_hedge=False)

    def _exit_with_limitations(self, chapters: Dict[str, str],
                               verdict: StructuredVerdict,
                               note_hedge: bool = True) -> Dict[str, Any]:
        """FINALIZE_WITH_LIMITATIONS in the mandated order:
        (fixed mode: fit the body, leaving room for the note) -> hedge ->
        limitations append -> citation machine check -> full
        re-verification -> freeze."""
        # the sentence saying why the run ends here is part of the note,
        # so it is known before the body is fitted around the note
        if note_hedge:
            self._note_limits_reached()
        elif self.language == "ja":
            self.limitations.append(
                "検証ループの上限に達したため、未解決の論点が残っています。")
        else:
            self.limitations.append(
                "The verification loop budget was exhausted; some "
                "points remain unresolved.")
        verdict = self._fit_fixed_length(
            chapters, verdict, reserve_fn=self._limitations_reserve)
        changed = self._hedge(chapters, verdict) if note_hedge else False
        appended = self._append_limitations(chapters, verdict)
        if appended:
            self._body_changed(chapters)

        # Citation machine check over the final body (defense in depth;
        # the re-verification below also validates via the registry)
        for sid, text in chapters.items():
            if not self._validate_citations(sid, text):
                print(f"[Finalize] citation check failed on final body "
                      f"for section {sid}")

        if changed or appended:
            verdict = self.verify_fn(chapters)   # verify the FINAL body
        return self._finish(chapters, verdict,
                            ResearchDecision.FINALIZE_WITH_LIMITATIONS)

    def _do_research(self, chapters: Dict[str, str],
                     verdict: StructuredVerdict) -> bool:
        """Targeted additional research; never repeats queries/URLs.

        A round with no novel queries is NOT executed and does NOT
        consume the research budget — it registers as stagnation via the
        caller instead of burning rounds on empty searches.
        """
        self._last_new_sources = 0
        issues = verdict.issues_of(
            ISSUE_UNSUPPORTED, ISSUE_CONTRADICTED, ISSUE_UNANSWERED_QUESTION,
            ISSUE_UNCERTAIN,
        ) or verdict.issues
        queries = []
        for issue in issues:
            queries.extend(issue.search_queries or [])
        queries = self.budget.novel_queries(queries)
        if not queries or self.research_fn is None:
            return False    # no round consumed
        self._checkpoint()          # safe boundary before research I/O
        self.budget.research_rounds += 1
        try:
            outcome = self.research_fn(issues, queries) or {}
        except Exception as e:
            print(f"[Finalize] research round failed: {e}")
            return False
        self._last_new_sources = int(outcome.get("new_sources", 0))
        changed = bool(outcome.get("changed_sections"))
        # After research, affected sections are rewritten from evidence
        # (concurrently across sections, applied in order)
        if self.rewrite_fn:
            targets = [sid for sid in (outcome.get("changed_sections", []) or
                                       self._sections_with_issues(verdict))
                       if sid in chapters]
            for sid, new_text in self._map_edits(
                    self.rewrite_fn, targets, lambda _sid: issues):
                if self._apply_edit(chapters, sid, new_text, issues=issues):
                    changed = True
        return changed or self._last_new_sources > 0

    def _do_revision(self, chapters: Dict[str, str],
                     verdict: StructuredVerdict, fn: Callable,
                     issue_types) -> bool:
        """Rewrite/compress affected sections from EXISTING evidence."""
        if fn is None:
            return False
        self.budget.revision_rounds += 1
        sections = self._sections_with_issues(verdict, *issue_types)
        if not sections:
            # metrics-level signal without per-section issue: touch the
            # sections named in metrics, else all
            sections = list(chapters.keys())
        changed = False
        issues = verdict.issues_of(*issue_types) or verdict.issues
        sections = [sid for sid in sections if sid in chapters]
        self._checkpoint()      # safe boundary before the edit round
        # only a rewrite corrects statements; a compress pass never grows
        correcting = issues if fn is self.rewrite_fn else None
        for sid, new_text in self._map_edits(
                fn, sections,
                lambda sid: [i for i in issues if i.section_id in ("", sid)]):
            if self._apply_edit(chapters, sid, new_text, issues=correcting):
                changed = True
        return changed

    def _finalize_with_limitations(self, chapters: Dict[str, str],
                                   verdict: StructuredVerdict) -> bool:
        """Soften unresolved assertions (LLM); caller re-verifies."""
        self._note_limits_reached()
        return self._hedge(chapters, verdict)

    def _note_limits_reached(self) -> None:
        if self.language == "ja":
            self.limitations.append(
                "追加調査の上限に達したか、新しい独立ソースが得られなかったため、"
                "一部の論点は未確認のままです。")
        else:
            self.limitations.append(
                "Research limits were reached; some points remain unverified.")

    def _still_acceptable(self, verdict: StructuredVerdict) -> bool:
        """Whether a body changed after an ACCEPT decision still earns it:
        decide() must still ACCEPT it once no research / revision budget is
        left — the hard gates, the support threshold, critical / important
        unsupported, contradicted or unanswered points, the user-set floor
        and the fixed lower band all apply. (An over-band body with no
        revision budget still decides ACCEPT, so this cannot loop; the
        ceiling is handled by _finish.)"""
        from dataclasses import replace
        spent = replace(
            self.budget,
            research_rounds=self.budget.max_final_research_rounds,
            revision_rounds=self.budget.max_final_revision_rounds)
        return decide(verdict, spent, self.hard_max_body_chars,
                      self.hard_min_body_chars,
                      fixed_target_chars=self.fixed_target_chars,
                      length_tolerance=self.length_tolerance
                      ) == ResearchDecision.ACCEPT

    def _hedge(self, chapters: Dict[str, str],
               verdict: StructuredVerdict) -> bool:
        """Soften unresolved assertions (LLM); caller re-verifies."""
        if self.hedge_fn is None:
            return False
        changed = False
        sections = [sid for sid in self._sections_with_issues(verdict)
                    if sid in chapters]
        for sid, new_text in self._map_edits(
                self.hedge_fn, sections,
                lambda sid: [i for i in verdict.issues if i.section_id == sid]):
            if self._apply_edit(chapters, sid, new_text, hedge=True):
                changed = True
        return changed

    def _fixed_band(self):
        if not self.fixed_target_chars:
            return None
        upper = int(self.fixed_target_chars * (1 + self.length_tolerance))
        lower = int(self.fixed_target_chars * (1 - self.length_tolerance))
        return lower, upper

    def _fit_fixed_length(self, chapters: Dict[str, str],
                          verdict: StructuredVerdict,
                          reserve_fn: Callable = None) -> StructuredVerdict:
        """Bring an over-target fixed-mode body toward the target.

        Up to max_length_passes compress passes over the whole run (one
        more when an ACCEPT pass falls back to limitations), each
        stating the section's target in characters, each followed by full
        re-verification. reserve_fn(verdict) gives the chars that will be
        appended afterwards (the limitations note): the body is fitted so
        body + note lands in the band. Never truncates mechanically; what
        still does not fit is reported (length_report), not hidden.

        Returns the SAME verdict object when the body was not changed."""
        band = self._fixed_band()
        if band is None and self.fit_ceiling_chars:
            band = (0, self.fit_ceiling_chars)     # a ceiling only
        if band is None or self.length_fn is None:
            return verdict
        _lower, upper = band
        try:
            while self._length_passes_used < self.max_length_passes:
                reserve = int(reserve_fn(verdict)) if reserve_fn else 0
                if verdict.metrics.actual_body_chars + reserve <= upper:
                    break
                self._checkpoint()
                self._phase("revising")
                self._length_passes_used += 1
                n = self._length_passes_used
                self.length_reserve_chars = reserve
                before = verdict.metrics.actual_body_chars
                changed = False
                for sid, new_text in self._map_edits(
                        self.length_fn, list(chapters.keys()),
                        lambda sid: [i for i in verdict.issues
                                     if i.section_id in ("", sid)]):
                    if self._apply_edit(chapters, sid, new_text):
                        changed = True
                if not changed:
                    break
                verdict = self.verify_fn(chapters)
                entry = {
                    "round": f"length-{n}",
                    "decision": "compress_to_target",
                    "score": verdict.metrics.claim_support_score,
                    "issues": len(verdict.issues),
                    "body_chars": [before, verdict.metrics.actual_body_chars],
                }
                if reserve:
                    entry["reserved_for_note"] = reserve
                self.history.append(entry)
                print(f"[Finalize] length pass {n}: {before:,} -> "
                      f"{verdict.metrics.actual_body_chars:,} chars "
                      f"(target {(self.fixed_target_chars or upper):,}"
                      + (f", {reserve:,} kept for the limitations note"
                         if reserve else "") + ")")
        finally:
            self.length_reserve_chars = 0
        return verdict

    def _length_report(self, verdict: StructuredVerdict) -> Optional[Dict[str, Any]]:
        band = self._fixed_band()
        actual = int(verdict.metrics.actual_body_chars or 0)
        if band is None:
            return {"mode": "adaptive", "body_chars": actual}
        lower, upper = band
        return {"mode": "fixed", "target": int(self.fixed_target_chars),
                "lower": lower, "upper": upper, "body_chars": actual,
                "within": lower <= actual <= upper,
                "over": actual > upper, "under": actual < lower}

    def _finish(self, chapters, verdict, decision):
        over_hard_max = bool(
            self.hard_max_body_chars
            and verdict.metrics.actual_body_chars > self.hard_max_body_chars)
        if over_hard_max and decision == ResearchDecision.ACCEPT:
            # never report a hard-max violation as a clean completion
            decision = ResearchDecision.FINALIZE_WITH_LIMITATIONS
        return {
            "chapters": chapters,
            "verdict": verdict,
            "decision": decision.value,
            "history": self.history,
            "limitations": self.limitations,
            "over_hard_max": over_hard_max,
            "length_report": self._length_report(verdict),
        }
