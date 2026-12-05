#!/usr/bin/env python3
"""Measure text and image attribution latency by native stage."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

from decision_attribution.gguf_runtime import GGUFDeciderRuntime
from decision_attribution.paths import PROJECT_ROOT, get_paths


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def summarize(samples: list[dict[str, Any]]) -> dict[str, Any]:
    top_keys = (
        "protocol_and_tokens",
        "native_forward_vjp",
        "result_materialize",
    )
    native_keys = (
        "image_load_ms",
        "tokenize_ms",
        "vision_encode_ms",
        "flat_setup_ms",
        "context_create_ms",
        "attribution_eval_ms",
    )
    inner_keys = (
        "readout_rows_ms",
        "embedding_materialize_ms",
        "memory_init_ms",
        "forward_graph_ms",
        "backward_graph_ms",
        "scheduler_alloc_ms",
        "input_stage_ms",
        "compute_ms",
        "readback_ms",
    )
    top = {
        key: mean(
            [float(sample["stage_latency_ms"].get(key, 0.0)) for sample in samples]
        )
        for key in top_keys
    }
    native = {
        key: mean(
            [float(sample["native_stage_timings"].get(key, 0.0)) for sample in samples]
        )
        for key in native_keys
    }
    inner = {
        key: mean(
            [float(sample["native_stage_timings"].get(key, 0.0)) for sample in samples]
        )
        for key in inner_keys
    }
    total = mean([float(sample["latency_ms"]) for sample in samples])
    native_total = mean([float(sample["native_elapsed_ms"]) for sample in samples])
    return {
        "samples": len(samples),
        "total_ms": total,
        "native_total_ms": native_total,
        "python_and_native_overhead_ms": max(0.0, total - native_total),
        "top_level_ms": top,
        "top_level_percent": {
            key: value / total * 100.0 if total else 0.0 for key, value in top.items()
        },
        "native_ms": native,
        "native_percent": {
            key: value / native_total * 100.0 if native_total else 0.0
            for key, value in native.items()
        },
        "attribution_inner_ms": inner,
        "attribution_inner_percent": {
            key: value / native["attribution_eval_ms"] * 100.0
            if native["attribution_eval_ms"]
            else 0.0
            for key, value in inner.items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("text", "image", "both"),
        default="both",
        help="Measure only one runtime, or both sequentially.",
    )
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--image-max-tokens", type=int, default=256)
    parser.add_argument("--n-gpu-layers", type=int, default=99)
    parser.add_argument("--grad-layer", type=int, default=24)
    parser.add_argument("--forward-proxy", action="store_true")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "profile-breakdown.json",
    )
    args = parser.parse_args()

    paths = get_paths()

    def create_runtime(*, image_mode: bool) -> GGUFDeciderRuntime:
        return GGUFDeciderRuntime(
            model=paths.model,
            tokenizer=paths.tokenizer,
            decision_config=paths.decision_config,
            executable=paths.native_binary,
            max_length=args.max_length,
            n_gpu_layers=args.n_gpu_layers,
            image_max_tokens=args.image_max_tokens,
            mmproj=paths.mmproj if image_mode else None,
            grad_layer=args.grad_layer if args.grad_layer >= 0 else None,
            forward_proxy=args.forward_proxy,
        )

    text_question = {
        "type": "noul",
        "instructions": "これは重大な事故ですか？",
        "criteria": {"false": "いいえ", "true": "はい"},
    }
    image_question = {
        "type": "choice",
        "instructions": "中心的な建造物は何ですか？",
        "criteria": ["塔のある橋", "高層ビル", "船"],
    }
    image = PROJECT_ROOT / "examples" / "web-tower-bridge-red-bus.jpg"

    def sample(runtime: GGUFDeciderRuntime, image_mode: bool) -> dict[str, Any]:
        result = runtime.explain(
            state=(
                "添付写真の内容を判断してください。"
                if image_mode
                else "山田さんは本番DBを削除した。"
            ),
            question=image_question if image_mode else text_question,
            images=[image] if image_mode else None,
        )
        return {
            "latency_ms": result.latency_ms,
            "stage_latency_ms": result.stage_latency_ms,
            "native_elapsed_ms": result.diagnostics["native_elapsed_ms"],
            "native_stage_timings": result.diagnostics["native_stage_timings"],
        }

    report: dict[str, dict[str, Any]] = {}
    if args.mode in ("text", "both"):
        text_runtime = create_runtime(image_mode=False)
        try:
            sample(text_runtime, image_mode=False)
            report["text"] = summarize(
                [sample(text_runtime, image_mode=False) for _ in range(args.repeat)]
            )
        finally:
            text_runtime.close()

    if args.mode in ("image", "both"):
        image_runtime = create_runtime(image_mode=True)
        try:
            sample(image_runtime, image_mode=True)
            report["image"] = summarize(
                [sample(image_runtime, image_mode=True) for _ in range(args.repeat)]
            )
        finally:
            image_runtime.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
