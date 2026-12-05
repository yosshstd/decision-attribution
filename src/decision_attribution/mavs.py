"""Token-baseline correction for Forward-only MAVS scores."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DEFAULT_BASELINE_PATH = (
    Path(__file__).resolve().parent / "data" / ("mavs_token_baseline.json")
)


@dataclass(frozen=True)
class TokenBaseline:
    count: int
    relative_mean: float


@dataclass(frozen=True)
class MavsBaselineTable:
    tokens: dict[int, TokenBaseline]
    correction_alpha: float
    prior_count: float


@dataclass(frozen=True)
class MavsCorrection:
    importances: tuple[float, ...]
    matched_tokens: int
    mean_multiplier: float


@lru_cache(maxsize=4)
def load_mavs_baseline(path: Path = DEFAULT_BASELINE_PATH) -> MavsBaselineTable:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError(f"unsupported MAVS baseline schema: {path}")
    tokens = {
        int(token_id): TokenBaseline(
            count=int(stats["count"]),
            relative_mean=float(stats["relative_mean"]),
        )
        for token_id, stats in payload["tokens"].items()
    }
    return MavsBaselineTable(
        tokens=tokens,
        correction_alpha=float(payload["correction_alpha"]),
        prior_count=float(payload["prior_count"]),
    )


def apply_mavs_baseline(
    token_ids: Sequence[int],
    importances: Sequence[float],
    table: MavsBaselineTable,
    *,
    alpha: float | None = None,
    prior: float | None = None,
) -> MavsCorrection:
    """Suppress tokens whose relative MAVS is persistently above baseline.

    The correction is one-sided: a below-average token is never boosted.
    Rarely observed tokens shrink toward a neutral baseline of one.
    """

    if len(token_ids) != len(importances):
        raise ValueError("token_ids and importances must have the same length")
    correction_alpha = table.correction_alpha if alpha is None else alpha
    prior_count = table.prior_count if prior is None else prior
    if correction_alpha < 0:
        raise ValueError("alpha must be non-negative")
    if prior_count <= 0:
        raise ValueError("prior must be positive")

    corrected: list[float] = []
    multipliers: list[float] = []
    matched = 0
    for token_id, importance in zip(token_ids, importances, strict=True):
        stats = table.tokens.get(int(token_id))
        if stats is None:
            baseline = 1.0
        else:
            matched += 1
            baseline = (stats.count * stats.relative_mean + prior_count) / (
                stats.count + prior_count
            )
            baseline = max(1.0, baseline)
        multiplier = baseline**correction_alpha
        corrected.append(float(importance) / multiplier)
        multipliers.append(multiplier)

    return MavsCorrection(
        importances=tuple(corrected),
        matched_tokens=matched,
        mean_multiplier=(sum(multipliers) / len(multipliers) if multipliers else 1.0),
    )
