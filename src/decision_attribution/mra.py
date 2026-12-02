"""Centered Active Readout Energy attribution."""

from __future__ import annotations

import gc
import time
from typing import Any

import torch

from .decider import DeciderRuntime, ReadoutGradientCapture
from .result import AttributionResult

METRIC_LABELS = {
    "centered_active_readout_energy": "Centered Active Readout Energy × Input",
}
DEFAULT_METRIC = "centered_active_readout_energy"


def centered_readout_energy_objective(active_logits: torch.Tensor) -> torch.Tensor:
    """Return 1/2 times the squared norm of mean-centered active logits."""
    centered = active_logits.float() - active_logits.float().mean()
    return 0.5 * centered.square().sum()


def gradient_times_input_importance(
    embeddings: torch.Tensor,
    objective: torch.Tensor,
) -> torch.Tensor:
    gradient = torch.autograd.grad(
        objective,
        embeddings,
        retain_graph=False,
    )[0].float()
    return (gradient[0] * embeddings.detach()[0].float()).norm(dim=-1)


def explain_centered_energy_with_runtime(
    *,
    runtime: DeciderRuntime,
    state: str,
    question: dict[str, Any],
    question_id: str,
) -> AttributionResult:
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(runtime.device)
    encode_started = time.perf_counter()
    example, _ = runtime.encode(
        state=state,
        question=question,
        question_id=question_id,
    )
    encode_ms = (time.perf_counter() - encode_started) * 1000

    forward_started = time.perf_counter()
    capture: ReadoutGradientCapture = runtime._capture_readout_gradient_forward(example)
    torch.cuda.synchronize(runtime.device)
    forward_ms = (time.perf_counter() - forward_started) * 1000

    attribution_started = time.perf_counter()
    choice_count = len(example.choices)
    marker = example.marker_index
    marker_hidden = capture.final_hidden[0, marker]
    all_logits = runtime.readout(marker_hidden).float()
    active_logits = all_logits[:choice_count]
    objective = centered_readout_energy_objective(active_logits)
    importance = gradient_times_input_importance(
        capture.input_embeddings,
        objective,
    )
    torch.cuda.synchronize(runtime.device)
    attribution_ms = (time.perf_counter() - attribution_started) * 1000

    probabilities = torch.softmax(
        active_logits / runtime.temperature,
        dim=-1,
    )
    official_logits = active_logits.detach().float().cpu()
    probability_scores = probabilities.detach().float().cpu()
    diagnostics = {
        "readout_rows_active": choice_count,
        "marker_index": marker,
        "tokens": example.input_ids.shape[0],
        "centered_logit_norm": float(
            active_logits.detach()
            .cpu()
            .sub(active_logits.mean().detach().cpu())
            .norm()
            .cpu()
        ),
        "vjp_count": 1,
        "temperature": runtime.temperature,
        "marker_logit_projection_max_abs": float(
            (active_logits.detach().cpu() - capture.logits[:choice_count]).abs().max()
        ),
    }
    latency_ms = (time.perf_counter() - started) * 1000
    importances = importance.detach().cpu().tolist()

    capture.input_embeddings = torch.empty(0)
    capture.final_hidden = torch.empty(0)
    del active_logits, all_logits, importance, marker_hidden, objective, probabilities
    gc.collect()
    torch.cuda.empty_cache()

    return AttributionResult(
        state=state,
        method="centered-active-readout-energy",
        question_id=question_id,
        questions=[{"id": question_id, "question": question}],
        question=question,
        tokens=[token.to_dict() for token in example.tokens],
        token_ids=example.input_ids.tolist(),
        token_offsets=[
            {
                "start": token.offset_start,
                "end": token.offset_end,
                "source": token.source,
                "segment": token.segment,
            }
            for token in example.tokens
        ],
        segments=[token.segment for token in example.tokens],
        choices=list(example.choices),
        logits=official_logits.tolist(),
        probabilities=probability_scores.tolist(),
        importance_metric=DEFAULT_METRIC,
        importances=importances,
        diagnostics=diagnostics,
        latency_ms=latency_ms,
        stage_latency_ms={
            "protocol_and_tokens": encode_ms,
            "forward": forward_ms,
            "centered_energy_attribution": attribution_ms,
        },
        peak_vram_mb=torch.cuda.max_memory_allocated(runtime.device) / 1024**2,
        peak_vram_source="torch.cuda.max_memory_allocated",
        forward_counts={
            "backbone_forwards": 1,
            "vjp_count": 1,
            "backward_passes": 1,
        },
    )
