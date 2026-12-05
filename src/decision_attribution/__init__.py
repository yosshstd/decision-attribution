"""Centered Active Readout Energy for Decider Flash v1.3."""

from __future__ import annotations

from typing import Any

__version__ = "11.2.0"

__all__ = [
    "DEFAULT_METRIC",
    "METRIC_LABELS",
    "AttributionResult",
    "DeciderRuntime",
    "DecisionExplainer",
    "GGUFDeciderRuntime",
]


def __getattr__(name: str) -> Any:
    # Keep the PyTorch/NF4 path lazy so importing the GGUF runtime does not
    # import torch or transformers.
    if name in {"DEFAULT_METRIC", "METRIC_LABELS"}:
        from . import mra

        return getattr(mra, name)
    if name == "AttributionResult":
        from .result import AttributionResult

        return AttributionResult
    if name == "DeciderRuntime":
        from .decider import DeciderRuntime

        return DeciderRuntime
    if name == "DecisionExplainer":
        from .explainer import DecisionExplainer

        return DecisionExplainer
    if name == "GGUFDeciderRuntime":
        from .gguf_runtime import GGUFDeciderRuntime

        return GGUFDeciderRuntime
    raise AttributeError(name)
