#!/usr/bin/env python3
"""Benchmark repeated Marker Readout Attribution explanations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from decision_attribution.decider import DeciderRuntime
from decision_attribution.protocol import DEFAULT_MAX_LENGTH


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    args = parser.parse_args()

    runtime = DeciderRuntime.from_pretrained(
        args.checkpoint,
        max_length=args.max_length,
    )
    samples = json.loads(args.samples.read_text(encoding="utf-8"))
    rows = []
    for sample in samples:
        result = runtime.explain(
            state=sample["state"],
            question=sample["question"],
            question_id=sample.get("id", "question"),
        )
        rows.append(
            {
                "id": sample.get("id", "question"),
                "tokens": len(result.tokens),
                "latency_ms": result.latency_ms,
                "peak_vram_mb": result.peak_vram_mb,
                "forward_counts": result.forward_counts,
                "method": result.method,
                "prediction": result.choices[
                    max(
                        range(len(result.probabilities)),
                        key=result.probabilities.__getitem__,
                    )
                ],
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
