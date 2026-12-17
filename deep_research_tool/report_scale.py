"""
Report scale: how big a report the built-in research engine aims at.

- ``pro``       the classic run (no body budget, every stage as before).
- ``neutral``   the body is budgeted (``scale_body_chars``): a flat 5-6
                section plan, an evidence quota per section, a writing
                target that never exceeds what the evidence supports, at
                most one gap-fill round, no V1 evidence enhancement, and
                verification edits that never lengthen the text.
- ``saving``    neutral plus a time budget (``scale_time_budget_minutes``)
                measured from the run start and checked BETWEEN steps (an
                LLM call in flight is never interrupted).

``ScaleSettings`` is the resolved, immutable description of one run's
scale; ``ScaleBudget`` is the run's ledger (clock, per-section quota /
evidence / target / stop reason) written to ``budget_<session>.json``.

The scale applies to the built-in research engine only: with an external
engine ``ScaleSettings.from_config`` resolves to ``pro``.

The scales were first called ``full`` (now ``pro``) and ``timesaver`` (now
``saving``): ``normalize_scale`` still accepts the old names wherever a
value comes in (config, CLI, Web UI requests, recorded run_config), and
everything written out carries the new ones.
"""

import math
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

REPORT_SCALES = ("pro", "neutral", "saving")
DEFAULT_REPORT_SCALE = "pro"
# the names the scales had before the rename: accepted on input only
SCALE_ALIASES = {"full": "pro", "timesaver": "saving"}
DEFAULT_SCALE_BODY_CHARS = 30000
DEFAULT_SCALE_TIME_BUDGET_MINUTES = 40

# --- the evidence model: characters one piece of evidence supports -------
# supported chars = evidence x chars per evidence x relevance x compression
DEFAULT_CHARS_PER_EVIDENCE = 200       # prose one piece of evidence carries
DEFAULT_RELEVANCE_RATE = 0.7           # share of the evidence that is used
DEFAULT_COMPRESSION_RATE = 0.8         # what is left after merging overlaps

# --- plan shape under a body budget ---------------------------------------
SCALE_MIN_SECTIONS = 5
SCALE_MAX_SECTIONS = 6
SCALE_QUERIES_PER_SECTION = 2

# --- limits -----------------------------------------------------------------
HARD_MAX_FACTOR = 1.2                  # hard maximum = factor x body budget
NEUTRAL_GAP_FILL_ROUNDS = 1
GAP_FILL_QUOTA_SHARE = 0.5             # gap-fill only under this share of the quota
THIN_QUOTA_SHARE = 0.5                 # under this share the section is noted as thin
NEUTRAL_MAX_CRAWL_STEPS = 3            # crawl steps per section (batch crawlers)
MIN_SECTION_TARGET_CHARS = 300         # a section is at least a short paragraph

# --- saving -----------------------------------------------------------------
SAVING_EXTRACTION_MAX_CHUNKS = 3    # as the local recommended settings
SAVING_EXTRACTION_MAX_TOKENS = 3000
SAVING_IMOZURU_LIMITS = {"imozuru_max_rounds": 2, "imozuru_max_sources": 6,
                            "imozuru_max_seconds": 180}
# 考察 (skill insight): the stage's limits in a timed run, and its time
# gates measured against the run's time budget
SAVING_INSIGHT_LIMITS = {"insight_max_lenses": 3, "insight_max_checks": 3,
                         "insight_max_seconds": 240}
INSIGHT_SAVING_START_FRACTION = 0.6    # hypotheses only if elapsed <= 60% of the time budget
INSIGHT_SAVING_END_FRACTION = 0.75     # the stage ends by 75% of the time budget
# the most characters of the 考察 chapter, per scale (Japanese)
INSIGHT_CHAPTER_MAX_CHARS = {"saving": 3000, "neutral": 4000, "pro": 6000}
# English takes about this many times the characters for the same content
INSIGHT_CHAPTER_EN_FACTOR = 1.8


def insight_chapter_max_chars(scale: str, language: str = "ja") -> int:
    """The 考察 chapter's character cap for a scale and report language."""
    base = INSIGHT_CHAPTER_MAX_CHARS.get(str(scale or ""), INSIGHT_CHAPTER_MAX_CHARS["pro"])
    return int(round(base * INSIGHT_CHAPTER_EN_FACTOR)) if language == "en" else int(base)


# image-reading model (VLM): requests per run in a timed run
SAVING_VLM_MAX_IMAGES = 6
# after the time budget is exceeded
TIME_EXCEEDED_QUOTA_FACTOR = 0.5       # reduced quota of a minimal pass
TIME_EXCEEDED_QUERIES = 1              # queries of a minimal pass
TIME_EXCEEDED_NUMERIC_EVIDENCE = 12    # chart number extraction cap
SAVING_NUMERIC_EVIDENCE = 24        # the same cap in a timed run, before the budget is exceeded

STOP_QUOTA = "quota"
STOP_SATURATED = "saturated"
STOP_TIME = "time"
STOP_EXHAUSTED = "exhausted"
STOP_REUSED = "reused"                 # kept from an earlier run, not researched
STOP_REASONS = (STOP_QUOTA, STOP_SATURATED, STOP_TIME, STOP_EXHAUSTED, STOP_REUSED)

# stage labels of the LLM call counts in the budget file
LLM_STAGES = ("plan", "extraction", "scoring", "writing", "gap_fill",
              "verification", "figures", "summary")

# shown as they are: the lowercase names are the labels (the page adds a
# short Japanese description under each)
SCALE_LABELS_JA = {"pro": "pro", "neutral": "neutral", "saving": "saving"}
STOP_LABELS_JA = {STOP_QUOTA: "必要な根拠数に到達", STOP_SATURATED: "新しい根拠が出なくなった",
                  STOP_TIME: "時間の目安を超えた", STOP_EXHAUSTED: "調査回数を使い切った",
                  STOP_REUSED: "前回の調査の章をそのまま使用"}


def no_evidence_text(language: str = "ja") -> str:
    """The whole text of a section whose research found no evidence."""
    if str(language or "ja").lower().startswith("ja"):
        return "この章については、根拠となる情報が見つかりませんでした。"
    return "No supporting evidence was found for this section."


def normalize_scale(value) -> str:
    """A scale name in lower case (None / "" = the default); the old
    names are mapped to the new ones ("full" -> "pro", "timesaver" ->
    "saving"). Raises ValueError for anything else."""
    name = str(value if value is not None else "").strip().lower() or DEFAULT_REPORT_SCALE
    name = SCALE_ALIASES.get(name, name)
    if name not in REPORT_SCALES:
        raise ValueError(
            f"report_scale must be one of {', '.join(REPORT_SCALES)} (got {value!r})")
    return name


def scale_or_default(value, default: str = DEFAULT_REPORT_SCALE) -> str:
    """``normalize_scale`` for values read back from records: anything
    that is not a scale (old names included as scales) is ``default``."""
    try:
        return normalize_scale(value)
    except ValueError:
        return default


@dataclass(frozen=True)
class ScaleSettings:
    """The resolved scale of one run."""
    scale: str = DEFAULT_REPORT_SCALE
    body_chars: int = DEFAULT_SCALE_BODY_CHARS
    time_budget_minutes: float = DEFAULT_SCALE_TIME_BUDGET_MINUTES
    chars_per_evidence: float = DEFAULT_CHARS_PER_EVIDENCE
    relevance_rate: float = DEFAULT_RELEVANCE_RATE
    compression_rate: float = DEFAULT_COMPRESSION_RATE

    def __post_init__(self):
        object.__setattr__(self, "scale", normalize_scale(self.scale))

    @property
    def active(self) -> bool:
        return self.scale != "pro"

    @property
    def timed(self) -> bool:
        return self.scale == "saving"

    @property
    def hard_max_chars(self) -> int:
        return int(self.body_chars * HARD_MAX_FACTOR)

    @property
    def chars_per_evidence_net(self) -> float:
        """Body characters one distinct piece of evidence supports."""
        return self.chars_per_evidence * self.relevance_rate * self.compression_rate

    @property
    def gap_fill_rounds(self) -> int:
        return 0 if self.timed else NEUTRAL_GAP_FILL_ROUNDS

    @property
    def max_crawl_steps(self) -> int:
        return 1 if self.timed else NEUTRAL_MAX_CRAWL_STEPS

    def evidence_quota(self, share_chars: int) -> int:
        """Distinct evidence a section of ``share_chars`` needs."""
        return max(1, math.ceil(max(0, int(share_chars)) / self.chars_per_evidence_net))

    def supported_chars(self, distinct_evidence: int) -> int:
        """Body characters ``distinct_evidence`` pieces support."""
        return int(max(0, int(distinct_evidence)) * self.chars_per_evidence_net)

    def writing_target(self, share_chars: int, distinct_evidence: int) -> int:
        """min(the section's share, what its evidence supports) — never
        padded. With any evidence at all: at least a short paragraph
        (MIN_SECTION_TARGET_CHARS). With NO evidence: 0 — nothing is
        written by the LLM; the section is the one-line statement of
        ``no_evidence_text``."""
        if int(distinct_evidence) <= 0:
            return 0
        target = min(int(share_chars), self.supported_chars(distinct_evidence))
        return max(min(MIN_SECTION_TARGET_CHARS, int(share_chars)), target)

    @classmethod
    def from_config(cls, config) -> "ScaleSettings":
        """The scale a run with this config uses ("pro" for an external
        research engine: the scale belongs to the built-in loop)."""
        rc = getattr(config, "research", None)
        scale = normalize_scale(getattr(rc, "report_scale", DEFAULT_REPORT_SCALE))
        if str(getattr(rc, "research_engine", "builtin") or "builtin") != "builtin":
            scale = "pro"
        return cls(
            scale=scale,
            body_chars=int(getattr(rc, "scale_body_chars", None)
                           or DEFAULT_SCALE_BODY_CHARS),
            time_budget_minutes=float(getattr(rc, "scale_time_budget_minutes", None)
                                      or DEFAULT_SCALE_TIME_BUDGET_MINUTES),
            chars_per_evidence=float(getattr(rc, "scale_chars_per_evidence", None)
                                     or DEFAULT_CHARS_PER_EVIDENCE),
            relevance_rate=float(getattr(rc, "scale_relevance_rate", None)
                                 or DEFAULT_RELEVANCE_RATE),
            compression_rate=float(getattr(rc, "scale_compression_rate", None)
                                   or DEFAULT_COMPRESSION_RATE),
        )


def apply_report_scale(config) -> ScaleSettings:
    """Bring the settings a scaled run depends on in line with the scale.

    ``pro`` (and any external engine) changes nothing. Otherwise the
    existing knobs are only ever TIGHTENED (a smaller value the user set
    is kept). The values it replaces are remembered on the config and put
    back by the next call (unless the setting was changed in between), so
    calling it twice — or after the scale changed — gives the same result
    as calling it once.
    """
    # what an earlier call tightened is put back first, so the scale of a
    # config may change (a re-research inherits its original's scale)
    # — only where the value is still the one the scale set: a setting the
    # user changed afterwards is theirs and stays
    for (part, name), (old, set_to) in (getattr(config, "_scale_saved", None) or {}).items():
        target = getattr(config, part)
        if getattr(target, name) == set_to:
            setattr(target, name, old)
    config._scale_saved = {}
    # a config that still carries an old scale name gets the new one
    if getattr(config, "research", None) is not None:
        config.research.report_scale = normalize_scale(
            getattr(config.research, "report_scale", None))
    settings = ScaleSettings.from_config(config)
    if not settings.active:
        return settings
    rc, rp = config.research, config.report

    def tighten(part: str, name: str, value) -> None:
        target = getattr(config, part)
        config._scale_saved[(part, name)] = (getattr(target, name), value)
        setattr(target, name, value)

    # the body may not pass 1.2 x the budget, whatever a later stage does
    hard_max = settings.hard_max_chars
    if rp.hard_max_body_chars:
        hard_max = min(int(rp.hard_max_body_chars), hard_max)
    tighten("report", "hard_max_body_chars", hard_max)
    if rp.hard_min_body_chars and rp.hard_min_body_chars > hard_max:
        tighten("report", "hard_min_body_chars", None)
    tighten("research", "max_queries_per_iteration",
            min(int(rc.max_queries_per_iteration), SCALE_QUERIES_PER_SECTION))
    tighten("research", "max_gap_fill_rounds",
            min(int(rc.max_gap_fill_rounds), settings.gap_fill_rounds))
    if settings.timed:
        from .config import CrawlMode
        if rc.source_mode.uses_web_search:
            tighten("research", "crawl_mode", CrawlMode.FAST_BATCH)
        tighten("research", "min_iterations", 1)
        tighten("research", "max_iterations", 1)
        tighten("research", "verification_profile", "fast")
        tighten("research", "extraction_max_chunks",
                min(int(rc.extraction_max_chunks or 8), SAVING_EXTRACTION_MAX_CHUNKS))
        tighten("research", "extraction_max_tokens", min(
            int(rc.extraction_max_tokens or SAVING_EXTRACTION_MAX_TOKENS),
            SAVING_EXTRACTION_MAX_TOKENS))
        for name, limit in SAVING_IMOZURU_LIMITS.items():
            tighten("research", name, min(int(getattr(rc, name)), limit))
        # 考察 / VLM: each name tightened exactly once (a second tighten of
        # the same name would overwrite the value it restores)
        for name, limit in SAVING_INSIGHT_LIMITS.items():
            tighten("research", name, min(int(getattr(rc, name)), limit))
        tighten("report", "vlm_max_images", min(int(rp.vlm_max_images), SAVING_VLM_MAX_IMAGES))
    return settings


def evidence_units(parts) -> List[str]:
    """The evidence a section collected, one text per piece: the key
    points of every source (a source without key points counts once)."""
    units: List[str] = []
    for part in parts or []:
        points = [str(p).strip() for p in (getattr(part, "key_points", None) or [])
                  if str(p).strip()]
        if points:
            units.extend(points)
            continue
        text = (getattr(part, "processed_content", "") or "").strip()
        if text:
            units.append(text[:200])
    return units


def count_evidence(parts) -> tuple:
    """(found, distinct): near-identical statements count once."""
    from .report.length_planner import dedupe_units
    units = evidence_units(parts)
    return len(units), len(dedupe_units(units))


class SectionBudget:
    """One section's line of the budget ledger."""

    def __init__(self, section_id: str, title: str, share_chars: int, quota: int):
        self.section_id = section_id
        self.title = title
        self.share_chars = int(share_chars)
        self.quota = int(quota)
        self.evidence_found = 0
        self.distinct_evidence = 0
        self.relevant_evidence = 0
        self.target_chars: Optional[int] = None
        self.actual_chars: Optional[int] = None
        self.stop_reason: Optional[str] = None
        self.gap_fill = False
        self.minimal_pass = False        # started after the time budget
        self.crawl_steps = 0
        # kept from an earlier run (resume / revision): not researched in
        # this run, so it has no evidence counts and is never "thin"
        self.reused = False
        # set by ScaleBudget.reweight_shares: the even share this section
        # started from and the ledger weight that moved it (None = the
        # shares were never reweighted)
        self.even_share_chars: Optional[int] = None
        self.share_weight: Optional[float] = None

    @property
    def thin(self) -> bool:
        if self.reused:
            return False
        return self.distinct_evidence < self.quota * THIN_QUOTA_SHARE

    def to_dict(self) -> Dict[str, Any]:
        data = {
            "section": self.section_id,
            "title": self.title,
            "share_chars": self.share_chars,
            "quota": self.quota,
            "evidence_found": self.evidence_found,
            "distinct_evidence": self.distinct_evidence,
            "target_chars": self.target_chars,
            "actual_chars": self.actual_chars,
            "stop_reason": self.stop_reason,
            "gap_fill": self.gap_fill,
            "minimal_pass": self.minimal_pass,
            "thin": self.thin,
            "reused": self.reused,
            "crawl_steps": self.crawl_steps,
        }
        if self.even_share_chars is not None:
            # reweighted run: the share before, and the weight behind
            # the share now in force
            data["share_chars_before"] = self.even_share_chars
            data["share_weight"] = self.share_weight
        return data


class ScaleBudget:
    """The ledger of one scaled run (thread-safe)."""

    def __init__(self, settings: ScaleSettings,
                 clock: Callable[[], float] = time.monotonic,
                 elapsed_minutes: float = 0.0):
        """``elapsed_minutes``: the time an interrupted run already used
        (a resumed run continues its clock instead of starting again)."""
        self.settings = settings
        self._clock = clock
        self._started = clock()
        self._carried_seconds = max(0.0, float(elapsed_minutes or 0.0)) * 60.0
        self._paused_seconds = 0.0
        self._pause_depth = 0
        self._pause_began = 0.0
        self._lock = threading.Lock()
        self._pause_lock = threading.Lock()
        self._sections: Dict[str, SectionBudget] = {}
        self._order: List[str] = []
        self.skipped_stages: List[str] = []
        self.time_exceeded_at: Optional[str] = None
        # True once reweight_shares moved the shares (claims ledger)
        self.reweighted = False

    # -- time ---------------------------------------------------------------

    def elapsed_minutes(self) -> float:
        """Minutes of work so far: the time carried over from the run
        this one resumes, plus this run's, minus the time it was paused
        (waiting for a person)."""
        now = self._clock()
        with self._pause_lock:
            paused = self._paused_seconds
            if self._pause_depth:
                paused += now - self._pause_began
        return max(0.0, (now - self._started - paused + self._carried_seconds) / 60.0)

    @contextmanager
    def paused(self):
        """Stop the clock while waiting for a person (plan review): that
        time is not the run's work and does not count against the budget."""
        with self._pause_lock:
            if self._pause_depth == 0:
                self._pause_began = self._clock()
            self._pause_depth += 1
        try:
            yield
        finally:
            with self._pause_lock:
                self._pause_depth -= 1
                if self._pause_depth == 0:
                    self._paused_seconds += self._clock() - self._pause_began

    def time_exceeded(self, where: str = "") -> bool:
        """True once a saving run passed its time budget (checked
        between steps; never true for the other scales)."""
        if not self.settings.timed:
            return False
        exceeded = self.elapsed_minutes() >= self.settings.time_budget_minutes
        if exceeded and where:
            with self._lock:
                if self.time_exceeded_at is None:
                    self.time_exceeded_at = where
        return exceeded

    def skip_stage(self, stage: str) -> None:
        with self._lock:
            if stage not in self.skipped_stages:
                self.skipped_stages.append(stage)

    # -- sections -----------------------------------------------------------

    def plan_sections(self, sections, keep: float = 1.0) -> None:
        """Split the body budget over the sections evenly (a figure-first
        run moves the shares afterwards: ``reweight_shares``).
        ``sections``: [(id, title)];
        ``keep``: the share of a section the research-stage writer may
        use (the rest is kept for text appended later)."""
        sections = list(sections)
        if not sections:
            return
        share = max(1, int(self.settings.body_chars // len(sections) * keep))
        with self._lock:
            for sid, title in sections:
                if sid in self._sections:
                    continue
                self._sections[sid] = SectionBudget(
                    sid, title, share, self.settings.evidence_quota(share))
                self._order.append(sid)

    def reweight_shares(self, weights, floor: float = 0.5, ceil: float = 2.0) -> None:
        """Move the sections' shares of the body budget towards
        ``weights`` ({section id: weight}, e.g. ClaimsLedger.weights()).

        The shares still sum to what they summed to before; every share
        stays within ``floor``..``ceil`` times its even share; a section
        that ``weights`` does not name keeps its even share. Quotas are
        NOT changed (research needs them before any claim exists), so
        this runs after the research and before ``set_target``. Without
        a usable weight (none given, all zero) nothing changes."""
        floor = max(0.0, min(1.0, float(floor)))
        ceil = max(1.0, float(ceil))
        clean: Dict[str, float] = {}
        for sid, w in (weights or {}).items():
            try:
                w = float(w)
            except (TypeError, ValueError):
                continue
            if w != w or w in (float("inf"), float("-inf")):
                continue
            clean[str(sid)] = max(0.0, w)
        with self._lock:
            recs = [self._sections[sid] for sid in self._order]
            named = [r for r in recs if r.section_id in clean]
            if not named or sum(clean[r.section_id] for r in named) <= 0:
                return
            for r in recs:
                if r.even_share_chars is None:
                    r.even_share_chars = r.share_chars
            even = {r.section_id: float(r.even_share_chars) for r in recs}
            # what the named sections share out among themselves
            pool = float(sum(even[r.section_id] for r in named))
            lo = {r.section_id: even[r.section_id] * floor for r in named}
            hi = {r.section_id: even[r.section_id] * ceil for r in named}
            share: Dict[str, float] = {}
            free = [r.section_id for r in named]
            left = pool
            while free:
                total_w = sum(clean[sid] for sid in free)
                if total_w > 0:
                    trial = {sid: left * clean[sid] / total_w for sid in free}
                else:
                    # only zero weights are left: what remains is split
                    # in proportion to their even shares
                    total_e = sum(even[sid] for sid in free) or 1.0
                    trial = {sid: left * even[sid] / total_e for sid in free}
                # fix the worst violation of a bound, then share out again
                worst, fixed = None, 0.0
                for sid in free:
                    over = max(lo[sid] - trial[sid], trial[sid] - hi[sid])
                    if over > 1e-9 and (worst is None or over > fixed):
                        worst, fixed = sid, over
                if worst is None:
                    share.update(trial)
                    break
                share[worst] = lo[worst] if trial[worst] < lo[worst] else hi[worst]
                left -= share[worst]
                free.remove(worst)
            # sections fixed at a bound early can leave a rest that the
            # others cannot take: it goes to whoever still has room
            for _ in range(len(share) + 1):
                rest = pool - sum(share.values())
                if abs(rest) <= 1e-6:
                    break
                room = {sid: (hi[sid] - share[sid]) if rest > 0 else (share[sid] - lo[sid])
                        for sid in share}
                total_room = sum(v for v in room.values() if v > 0)
                if total_room <= 0:
                    break
                step = min(abs(rest), total_room)
                for sid, v in room.items():
                    if v > 0:
                        share[sid] += (1 if rest > 0 else -1) * step * v / total_room
            # whole characters: round down, then hand the remainder to the
            # largest fractions that stay under their bound (the sum stays
            # exactly the pool)
            whole = {sid: int(share[sid]) for sid in share}
            remainder = int(round(pool)) - sum(whole.values())
            by_fraction = sorted(share, key=lambda sid: (whole[sid] + 1 > hi[sid],
                                                         -(share[sid] - whole[sid]), sid))
            for i in range(max(0, remainder)):
                whole[by_fraction[i % len(by_fraction)]] += 1
            # no section is left without a character (floor 0): the one
            # it needs comes from the largest share
            for sid in sorted(whole):
                if whole[sid] < 1:
                    largest = max(whole, key=lambda k: (whole[k], k))
                    if whole[largest] > 1:
                        whole[largest] -= 1 - whole[sid]
                    whole[sid] = 1
            for r in recs:
                if r.section_id in whole:
                    r.share_chars = max(1, whole[r.section_id])
                    r.share_weight = round(clean[r.section_id], 4)
                else:
                    r.share_chars = int(r.even_share_chars)
                    r.share_weight = None
            self.reweighted = True

    def section(self, section_id: str) -> Optional[SectionBudget]:
        with self._lock:
            return self._sections.get(section_id)

    def begin_section(self, section_id: str) -> Optional[SectionBudget]:
        """Mark the start of a section's research. A section that starts
        after the time budget gets one minimal pass with a reduced quota."""
        rec = self.section(section_id)
        if rec is None:
            return None
        if self.time_exceeded(f"section {section_id}"):
            rec.minimal_pass = True
            rec.quota = max(1, math.ceil(rec.quota * TIME_EXCEEDED_QUOTA_FACTOR))
        return rec

    def note_step(self, section_id: str, parts) -> Optional[str]:
        """Record the evidence after one crawl step and say whether the
        section's research stops here: the reason, or None to go on."""
        rec = self.section(section_id)
        if rec is None:
            return STOP_EXHAUSTED
        found, distinct = count_evidence(parts)
        previous = rec.distinct_evidence
        rec.crawl_steps += 1
        rec.evidence_found, rec.distinct_evidence = found, distinct
        if rec.minimal_pass:
            reason = STOP_TIME
        elif distinct >= rec.quota:
            reason = STOP_QUOTA
        elif distinct <= previous:
            reason = STOP_SATURATED          # the step added nothing new
        elif self.time_exceeded(f"section {section_id}"):
            reason = STOP_TIME
        elif rec.crawl_steps >= self.settings.max_crawl_steps:
            reason = STOP_EXHAUSTED
        else:
            return None
        rec.stop_reason = reason
        return reason

    def needs_gap_fill(self, section_id: str) -> bool:
        """Gap-fill is for sections under half their quota only (never in
        a minimal pass, never once the time budget is exceeded)."""
        rec = self.section(section_id)
        if rec is None or rec.minimal_pass or rec.gap_fill:
            return False
        if self.settings.gap_fill_rounds < 1 or self.time_exceeded():
            return False
        return rec.distinct_evidence < rec.quota * GAP_FILL_QUOTA_SHARE

    def set_target(self, section_id: str, parts, importance_threshold: float = 0.6) -> int:
        """Fix the section's writing target from the evidence it has."""
        rec = self.section(section_id)
        if rec is None:
            return MIN_SECTION_TARGET_CHARS
        rec.evidence_found, rec.distinct_evidence = count_evidence(parts)
        _found, rec.relevant_evidence = count_evidence([
            p for p in parts or []
            if (getattr(p, "importance_score", 0) or getattr(p, "relevance_score", 0) or 0)
            >= importance_threshold])
        if rec.stop_reason is None:
            rec.stop_reason = (STOP_QUOTA if rec.distinct_evidence >= rec.quota
                               else STOP_EXHAUSTED)
        rec.target_chars = self.settings.writing_target(
            rec.share_chars, rec.distinct_evidence)
        return rec.target_chars

    def set_actual(self, section_id: str, chars: int) -> None:
        rec = self.section(section_id)
        if rec is not None:
            rec.actual_chars = int(chars)

    def mark_reused(self, section_id: str, chars: Optional[int] = None) -> None:
        """A section kept from an earlier run (resume / revision): it is
        listed with its size, without evidence counts, and gets no note."""
        rec = self.section(section_id)
        if rec is None:
            return
        rec.reused = True
        rec.stop_reason = STOP_REUSED
        if chars is not None:
            rec.actual_chars = int(chars)

    def section_note(self, section_id: str) -> Optional[str]:
        """The Japanese note of a section cut by time or thin on evidence
        (None when there is nothing to say)."""
        rec = self.section(section_id)
        if rec is None or rec.reused:
            return None
        label = f"{rec.section_id}. {rec.title}"
        if rec.distinct_evidence <= 0 and rec.stop_reason != STOP_TIME:
            return (f"「{label}」は根拠となる情報が見つからなかったため、"
                    f"その旨だけを記しています（目安 {rec.quota} 件）。")
        if rec.stop_reason == STOP_TIME:
            return (f"「{label}」は時間の目安（約{self.settings.time_budget_minutes:g}分）を"
                    f"超えたため、調査を最小限で打ち切りました（根拠 {rec.distinct_evidence} 件）。")
        if rec.thin:
            return (f"「{label}」は根拠が少なかったため（{rec.distinct_evidence} 件／目安 "
                    f"{rec.quota} 件）、水増しせず短くまとめています。")
        return None

    # -- report -------------------------------------------------------------

    def sections(self) -> List[SectionBudget]:
        with self._lock:
            return [self._sections[sid] for sid in self._order]

    def measured_rates(self) -> Dict[str, Optional[float]]:
        """Relevance rate = evidence of the sources rated important /
        distinct evidence; compression rate = characters written /
        (that evidence x chars per evidence). None when not measurable."""
        recs = [r for r in self.sections() if r.distinct_evidence]
        distinct = sum(r.distinct_evidence for r in recs)
        relevant = sum(r.relevant_evidence for r in recs)
        written = sum(r.actual_chars or 0 for r in recs)
        relevance = round(relevant / distinct, 3) if distinct else None
        compression = (round(written / (relevant * self.settings.chars_per_evidence), 3)
                       if relevant else None)
        return {"relevance_rate": relevance, "compression_rate": compression}

    def stop_reasons(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for rec in self.sections():
            if rec.stop_reason:
                out[rec.stop_reason] = out.get(rec.stop_reason, 0) + 1
        return out

    def to_dict(self, llm_calls: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
        s = self.settings
        calls = dict(llm_calls or {})
        by_stage = {stage: int(calls.pop(stage, 0)) for stage in LLM_STAGES}
        by_stage.update({k: int(v) for k, v in sorted(calls.items())})
        recs = self.sections()
        return {
            "scale": s.scale,
            "body_budget_chars": s.body_chars,
            "hard_max_body_chars": s.hard_max_chars,
            "time_budget_minutes": s.time_budget_minutes if s.timed else None,
            "elapsed_minutes": round(self.elapsed_minutes(), 2),
            "time_exceeded": bool(self.time_exceeded_at),
            "time_exceeded_at": self.time_exceeded_at,
            "skipped_stages": list(self.skipped_stages),
            "evidence_model": {
                "chars_per_evidence": s.chars_per_evidence,
                "relevance_rate": s.relevance_rate,
                "compression_rate": s.compression_rate,
            },
            "measured": self.measured_rates(),
            "body_chars": sum(r.actual_chars or 0 for r in recs),
            "sections": [r.to_dict() for r in recs],
            "stop_reasons": self.stop_reasons(),
            "llm_calls": {"total": sum(by_stage.values()), "by_stage": by_stage},
            **({"shares_reweighted": True} if self.reweighted else {}),
        }
