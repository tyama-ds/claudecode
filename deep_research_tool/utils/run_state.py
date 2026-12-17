"""Stage checkpoints of one run — ``run_state_<session>.json``.

The research loop already checkpoints every completed section; the
stages AFTER it (DeepThink, evidence review, Fermi, figures, writing,
verification) used to leave nothing behind, so a run that died in
verification had to redo everything. The state file records which
stages completed and the artifacts they produced; a resumed run skips
the completed ones and continues from the first stage that did not
finish.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# the order the stages run in DeepResearchTool.run() ("insight" — the
# 考察 chapter of skill insight — is marked only in a run that has it on)
STAGE_ORDER = ("research", "deep_think", "evidence_review", "fermi", "figures",
               "insight", "writing", "verification", "rendering")


# the checkpoints the research loop writes into the session
# (ResearchSession.stage / .checkpoints), in the order they can occur.
# "section_researched" and "figures_planned" exist only in a figure-first
# run: its chapters are all researched first, the figures are planned,
# and only then the chapters are written.
RESEARCH_CHECKPOINTS = ("planning", "section_researched", "figures_planned",
                        "section_completed", "synthesizing", "completed",
                        "cancelled", "error")
# checkpoints after which chapters may be researched but not written
UNWRITTEN_CHECKPOINTS = ("section_researched", "figures_planned")


def research_progress(session) -> Dict[str, Any]:
    """Where a (possibly interrupted) research session stands, chapter by
    chapter: {"total", "written": [ids], "researched": [ids researched
    but NOT written], "pending": [ids not researched], "figures_planned":
    bool, "stage", "unwritten": bool, "message": Japanese sentence or ""}.

    A figure-first run that stopped during its research phase has
    chapters with sources and an EMPTY body: they are reported as
    researched, never as (empty) chapters of a report. ``session`` is a
    ResearchSession or its saved dictionary."""
    def get(name, default=None):
        if isinstance(session, dict):
            return session.get(name, default)
        return getattr(session, name, default)

    contents = get("section_contents") or {}
    completed = [str(s) for s in (get("completed_sections") or [])]
    researched_marks = [str(s) for s in (get("researched_sections") or [])]
    ids: List[str] = []
    plan = get("research_plan")
    try:
        if isinstance(plan, dict):
            def walk(items):
                for it in items or []:
                    ids.append(str(it.get("section")))
                    walk(it.get("subsections"))
            toc = plan.get("table_of_contents") or {}
            walk(toc.get("items") if isinstance(toc, dict) else toc)
        elif plan is not None:
            ids.extend(str(it.section) for it in plan.table_of_contents.get_flat_sections())
    except Exception:
        ids = []
    for sid in list(contents):
        data = contents.get(sid)
        if isinstance(data, dict) and data.get("layer_chapter"):
            continue        # 考察 / 付録E: a program-written layer chapter, not a chapter
        if not str(sid).startswith("_") and str(sid) not in ids:
            ids.append(str(sid))

    def has_text(sid: str) -> bool:
        data = contents.get(sid)
        return isinstance(data, dict) and bool(str(data.get("content") or "").strip())

    written = [s for s in ids if has_text(s) and (s in completed or not completed
                                                  or s not in researched_marks)]
    researched = [s for s in ids if s in researched_marks and s not in written
                  and isinstance(contents.get(s), dict)]
    pending = [s for s in ids if s not in written and s not in researched]
    stages = [str(c.get("stage")) for c in (get("checkpoints") or []) if isinstance(c, dict)]
    out = {"total": len(ids), "written": written, "researched": researched,
           "pending": pending, "figures_planned": "figures_planned" in stages,
           "stage": str(get("stage") or ""), "unwritten": bool(researched), "message": ""}
    if researched:
        # chapters never researched are researched first on resume
        resume = ("「中断箇所から再開」すると、調べ直さずに本文の執筆から続けます。"
                  if not pending else
                  f"「中断箇所から再開」すると、調査済みの章は調べ直さず、残りの{len(pending)}章を"
                  "調べてから本文の執筆に進みます。")
        if written:
            out["message"] = (
                f"全{len(ids)}章のうち{len(written)}章は本文まで書き終えています。"
                f"{len(researched)}章は調査（根拠の収集）まで終わっていますが、本文はまだ書かれていません。"
                + resume)
        else:
            out["message"] = (
                f"{len(researched)}章の調査（根拠の収集）は終わっていますが、"
                "本文はまだ1章も書かれていません（レポートはまだありません）。"
                + resume)
    return out


class RunState:
    """Which stages of a run completed, and where their artifacts are."""

    def __init__(self, path: Optional[Path] = None, data: Optional[Dict[str, Any]] = None):
        self.path = Path(path) if path is not None else None
        self.data: Dict[str, Any] = data or {}
        self.data.setdefault("stages", {})
        self.data.setdefault("artifacts", {})
        self.resumed_from: List[str] = []    # stages skipped by a resume

    # ------------------------------------------------------------------
    @classmethod
    def load(cls, path) -> "RunState":
        """The saved state, or an empty one when the file is missing or
        unreadable (a broken state file never blocks a resume)."""
        p = Path(path)
        data: Dict[str, Any] = {}
        if p.is_file():
            try:
                loaded = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = loaded
            except Exception:
                data = {}
        return cls(p, data)

    # ------------------------------------------------------------------
    def done(self, stage: str) -> bool:
        return stage in self.data["stages"]

    def completed_stages(self) -> List[str]:
        return [s for s in STAGE_ORDER if s in self.data["stages"]]

    def artifact(self, key: str) -> Optional[str]:
        value = self.data["artifacts"].get(key)
        return str(value) if value else None

    def mark(self, stage: str, **artifacts: Any) -> None:
        """Record a completed stage (and its artifact paths) and save.
        Marking a stage drops the marks of every LATER stage: they are
        about to be (re)run on this body."""
        later = set(STAGE_ORDER[STAGE_ORDER.index(stage) + 1:]) \
            if stage in STAGE_ORDER else set()
        for s in list(self.data["stages"]):
            if s in later:
                self.data["stages"].pop(s, None)
        self.data["stages"][stage] = {"at": datetime.now().isoformat()}
        for key, value in artifacts.items():
            if value is not None:
                self.data["artifacts"][key] = str(value)
        self.data["updated_at"] = datetime.now().isoformat()
        self.save()

    def save(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=1),
                           encoding="utf-8")
            os.replace(tmp, self.path)
        except Exception as e:                 # never breaks the run
            print(f"[RunState] save failed: {e}")

    def to_dict(self) -> Dict[str, Any]:
        return {"completed": self.completed_stages(),
                "artifacts": dict(self.data["artifacts"]),
                "resumed_from": list(self.resumed_from)}
