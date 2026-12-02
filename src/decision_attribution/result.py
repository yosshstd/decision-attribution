"""Serializable result for Centered Active Readout Energy."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class AttributionResult:
    """Token importance from the centered active Readout energy gradient."""

    state: str
    method: str
    question_id: str
    questions: list[dict[str, Any]]
    question: dict[str, Any]
    tokens: list[dict[str, Any]]
    token_ids: list[int]
    token_offsets: list[dict[str, int | str]]
    segments: list[str]
    choices: list[str]
    logits: list[float]
    probabilities: list[float]
    importance_metric: str
    importances: list[float]
    diagnostics: dict[str, Any]
    latency_ms: float
    stage_latency_ms: dict[str, float]
    peak_vram_mb: float
    peak_vram_source: str
    forward_counts: dict[str, int]
    choice_descriptions: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
