"""
Stage timing for a research run — MEASURED numbers only.

``StageTimer`` records wall-clock seconds per named stage plus arbitrary
counters (API calls, cache reuse). The report shows these as measured
facts; it never derives a "% faster" claim or a remaining-time estimate
from them (the review explicitly rejects unmeasured speed-up figures).
"""

import contextvars
import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional


class StageTimer:

    def __init__(self):
        self._lock = threading.Lock()
        self._stages: List[Dict[str, Any]] = []
        self._open: Dict[str, float] = {}
        self.counters: Dict[str, int] = {}
        self.started_at = time.time()
        self.finished_at: Optional[float] = None

    def start(self, stage: str) -> None:
        with self._lock:
            self._open[stage] = time.time()

    def stop(self, stage: str, **meta) -> Optional[float]:
        with self._lock:
            t0 = self._open.pop(stage, None)
            if t0 is None:
                return None
            dur = round(time.time() - t0, 2)
            self._stages.append({"stage": stage, "seconds": dur, **meta})
            return dur

    @contextmanager
    def stage(self, name: str, **meta):
        self.start(name)
        try:
            yield
        finally:
            self.stop(name, **meta)

    def count(self, name: str, n: int = 1) -> None:
        with self._lock:
            self.counters[name] = self.counters.get(name, 0) + int(n)

    def set_count(self, name: str, value: int) -> None:
        with self._lock:
            self.counters[name] = int(value)

    def finish(self) -> None:
        with self._lock:
            # stages still open (e.g. after a cancel) are closed as-is
            for stage, t0 in list(self._open.items()):
                self._stages.append({"stage": stage,
                                     "seconds": round(time.time() - t0, 2),
                                     "interrupted": True})
            self._open.clear()
            self.finished_at = time.time()

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            end = self.finished_at or time.time()
            return {
                "total_seconds": round(end - self.started_at, 2),
                "stages": list(self._stages),
                "counters": dict(self.counters),
            }


# --------------------------------------------------------------------------
# LLM stage label (per-stage LLM call counts of the budget file)
# --------------------------------------------------------------------------
# A label carried in a ContextVar: every recorded LLM call is counted under
# the label that is active where it was made (the package's thread pools
# copy the context, so parallel workers keep it). Counting only: the label
# never changes what a call does.
_LLM_STAGE: contextvars.ContextVar = contextvars.ContextVar("llm_stage", default=None)

# pipeline stages (StageTimings.call names) that are also LLM stage labels;
# the research loop labels its own steps (plan / extraction / scoring / ...)
PIPELINE_LLM_STAGES = {
    "verification": "verification",
    "figures": "figures",
    "writing": "writing",
    "evidence_enhancement": "writing",
    "deep_think": "deep_think",
    "fermi": "fermi",
    "insight": "insight",
}


def current_llm_stage():
    """The active LLM stage label, or None."""
    value = _LLM_STAGE.get()
    return value[0] if value else None


def push_llm_stage(label, sticky: bool = False):
    """Activate a label; returns the token for ``pop_llm_stage`` (None when
    nothing changed). A sticky label is kept by the labels set inside it
    (a gap-fill round re-scores and re-writes: all of it is gap-fill)."""
    current = _LLM_STAGE.get()
    if not label or (current and current[1]):
        return None
    return _LLM_STAGE.set((str(label), bool(sticky)))


def pop_llm_stage(token) -> None:
    if token is not None:
        _LLM_STAGE.reset(token)


@contextmanager
def llm_stage(label, sticky: bool = False):
    """Count the LLM calls made inside under ``label``."""
    token = push_llm_stage(label, sticky)
    try:
        yield
    finally:
        pop_llm_stage(token)


class StageTimings:
    def __init__(self):
        self.started = time.perf_counter()
        self._stages = {}
        self._lock = threading.Lock()

    def call(self, stage, operation, *args, **kwargs):
        start = time.perf_counter()
        failed = False
        token = push_llm_stage(PIPELINE_LLM_STAGES.get(stage))
        try:
            return operation(*args, **kwargs)
        except BaseException:
            failed = True
            raise
        finally:
            pop_llm_stage(token)
            elapsed = time.perf_counter() - start
            with self._lock:
                entry = self._stages.setdefault(stage, {"seconds": 0.0, "calls": 0, "failures": 0})
                entry["seconds"] += elapsed
                entry["calls"] += 1
                entry["failures"] += int(failed)

    def snapshot(self):
        with self._lock:
            stages = {key: {**value, "seconds": round(value["seconds"], 4)}
                      for key, value in self._stages.items()}
        return {"total_seconds": round(time.perf_counter() - self.started, 4), "stages": stages}
