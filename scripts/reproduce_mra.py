#!/usr/bin/env python3
"""Reproduce one Centered Active Readout Energy result."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from decision_attribution.decider import DeciderRuntime
from decision_attribution.protocol import DEFAULT_MAX_LENGTH
from decision_attribution.visualization import render_heatmap


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--state",
        default="The user accessed a production database using stolen credentials.",
    )
    parser.add_argument(
        "--instructions",
        default="Is this a security incident?",
    )
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    runtime = DeciderRuntime.from_pretrained(
        args.checkpoint,
        max_length=args.max_length,
    )
    result = runtime.explain(
        state=args.state,
        question={
            "type": "noul",
            "instructions": args.instructions,
        },
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    args.output.with_suffix(".html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        "<title>Centered Active Readout Energy</title><body>"
        + render_heatmap(
            result,
            scope="state",
        )
        + "</body></html>\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "method": result.method,
                "importance_metric": result.importance_metric,
                "diagnostics": result.diagnostics,
                "choices": result.choices,
                "logits": result.logits,
                "probabilities": result.probabilities,
                "latency_ms": result.latency_ms,
                "stage_latency_ms": result.stage_latency_ms,
                "peak_vram_mb": result.peak_vram_mb,
                "forward_counts": result.forward_counts,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
