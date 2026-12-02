"""Public Marker Readout Attribution facade for Decider Flash v1.3."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .decider import DeciderRuntime
from .protocol import DEFAULT_MAX_LENGTH
from .result import AttributionResult


class DecisionExplainer:
    """Explain one or more text-only Decider questions."""

    def __init__(self, runtime: DeciderRuntime) -> None:
        self.runtime = runtime

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str | Path,
        *,
        device: str = "cuda",
        max_length: int = DEFAULT_MAX_LENGTH,
    ) -> DecisionExplainer:
        return cls(
            DeciderRuntime.from_pretrained(
                checkpoint,
                device=device,
                max_length=max_length,
            )
        )

    def explain(
        self,
        *,
        state: str,
        questions: dict[str, dict[str, Any]],
    ) -> AttributionResult | dict[str, AttributionResult]:
        if not questions:
            raise ValueError("at least one question is required")
        results = {
            question_id: self.runtime.explain(
                state=state,
                question=question,
                question_id=question_id,
            )
            for question_id, question in questions.items()
        }
        if len(results) == 1:
            return next(iter(results.values()))
        return results
