"""
Insight pass (skill ``insight``): the 考察 chapter.

Two steps, three layers that never mix:

- 【事実】 sourced values and statements of the report's ledger;
- 【計算】 what this program computes from them with fixed formulas
  (``facts`` / ``calc`` / ``crosscheck``; no LLM);
- 【仮説】 hypotheses from other fields' viewpoints, each checked by an
  extra search (``lenses`` / ``rank`` / ``checker``).

This package root stays light on purpose: import the submodules you need
(``from deep_research_tool.insight import models``).
"""

from .models import INSIGHT_VERSION, LAYER_MARKER

__all__ = ["INSIGHT_VERSION", "LAYER_MARKER"]
