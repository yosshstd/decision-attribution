#!/usr/bin/env python3
"""Compare captured and plain official-forward logits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from decision_attribution.decider import DeciderRuntime
from decision_attribution.protocol import DEFAULT_MAX_LENGTH


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--state", required=True)
    parser.add_argument("--instructions", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    runtime = DeciderRuntime.from_pretrained(
        args.checkpoint,
        max_length=DEFAULT_MAX_LENGTH,
    )
    question = {"type": "noul", "instructions": args.instructions}
    example, _ = runtime.encode(state=args.state, question=question)
    capture = runtime._capture_readout_gradient_forward(example)
    plain = runtime.predict_encoded(example)
    captured = capture.logits[: len(example.choices)]
    payload = {
        "captured_logits": captured.tolist(),
        "plain_logits": plain.tolist(),
        "max_abs_difference": float((captured - plain).abs().max()),
        "captured_prediction": example.choices[int(captured.argmax())],
        "plain_prediction": example.choices[int(plain.argmax())],
        "tokens": example.input_ids.numel(),
        "backbone_forwards": 2,
    }
    rendered = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
