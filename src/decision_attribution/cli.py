"""Command-line interface for GGUF and legacy NF4 attribution."""

from __future__ import annotations

import argparse
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

from .gguf_runtime import FORWARD_MAVS_METHODS, GGUFDeciderRuntime
from .mavs import DEFAULT_BASELINE_PATH, load_mavs_baseline
from .paths import get_paths
from .result import AttributionResult

PATHS = get_paths()
DEFAULT_MODEL = PATHS.model
DEFAULT_MMPROJ = PATHS.mmproj
DEFAULT_TOKENIZER = PATHS.tokenizer
DEFAULT_DECISION_CONFIG = PATHS.decision_config
DEFAULT_NATIVE_BINARY = PATHS.native_binary
DEFAULT_IMAGE_MAX_TOKENS = 256
DEFAULT_GRAD_LAYER = 24
DEFAULT_SPECIAL_TOKENS = (
    Path(__file__).resolve().parent / "data" / "special_tokens.json"
)
DEFAULT_CHECKPOINT = PATHS.checkpoint


def _env_path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, default)).expanduser()


def _question(args: argparse.Namespace) -> dict[str, Any]:
    if args.question_json:
        return json.loads(args.question_json)
    if args.instructions is None:
        raise SystemExit("provide --instructions or --question-json")
    if args.option:
        if args.choice:
            raise SystemExit("use either --option or legacy --choice, not both")
        return {
            "type": "choice",
            "instructions": args.instructions,
            "criteria": args.option,
        }
    if args.choice:
        criteria: dict[str, str] = {}
        for item in args.choice:
            if "=" not in item:
                raise SystemExit("each --choice must use LABEL=DESCRIPTION")
            label, description = item.split("=", 1)
            criteria[label] = description
        return {
            "type": "choice",
            "instructions": args.instructions,
            "criteria": criteria,
        }
    return {
        "type": "noul",
        "instructions": args.instructions,
        "criteria": {
            "false": args.false_label,
            "true": args.true_label,
        },
    }


def _status(args: argparse.Namespace) -> int:
    model = _env_path("DECIDER_GGUF", DEFAULT_MODEL)
    mmproj = _env_path("DECIDER_MMPROJ", DEFAULT_MMPROJ)
    binary = _env_path("LLAMA_ATTRIBUTION_BIN", DEFAULT_NATIVE_BINARY)
    tokenizer = _env_path("DECIDER_TOKENIZER", DEFAULT_TOKENIZER)
    decision_config = _env_path(
        "DECIDER_DECISION_CONFIG",
        DEFAULT_DECISION_CONFIG,
    )
    mavs_baseline = load_mavs_baseline(DEFAULT_BASELINE_PATH)
    print(
        json.dumps(
            {
                "project": "decision-attribution",
                "version": version("decision-attribution"),
                "python": sys.version.split()[0],
                "default_backend": "gguf",
                "gguf_model": str(model),
                "gguf_model_exists": model.is_file(),
                "vision_projector": str(mmproj),
                "vision_projector_exists": mmproj.is_file(),
                "image_input_available": model.is_file() and mmproj.is_file(),
                "tokenizer": str(tokenizer),
                "tokenizer_exists": tokenizer.is_file(),
                "decision_config": str(decision_config),
                "decision_config_exists": decision_config.is_file(),
                "native_binary": str(binary),
                "native_binary_exists": binary.is_file(),
                "max_length": args.max_length,
                "n_gpu_layers": args.n_gpu_layers,
                "image_max_tokens": args.image_max_tokens,
                "grad_layer": args.grad_layer,
                "forward_proxy": args.forward_proxy,
                "forward_mavs_methods": list(FORWARD_MAVS_METHODS),
                "forward_mavs_baseline": {
                    "file": str(DEFAULT_BASELINE_PATH),
                    "file_exists": DEFAULT_BASELINE_PATH.is_file(),
                    "enabled_by_default": True,
                    "alpha": mavs_baseline.correction_alpha,
                    "prior": mavs_baseline.prior_count,
                    "token_types": len(mavs_baseline.tokens),
                },
                "inference_path": (
                    (
                        "llama-tq Q4_K_M, text+image mtmd, balanced MAVS "
                        "with token baseline, one Forward + zero VJP; "
                        "PyTorch not imported"
                    )
                    if args.forward_proxy
                    else (
                        "llama-tq Q4_K_M, text+image mtmd, "
                        "one Forward + one VJP; PyTorch not imported"
                    )
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _build_runtime(args: argparse.Namespace) -> Any:
    if args.backend == "nf4":
        from .decider import DeciderRuntime

        return DeciderRuntime.from_pretrained(
            args.checkpoint,
            max_length=args.max_length,
        )
    mmproj = _env_path("DECIDER_MMPROJ", args.mmproj)
    if args.image and not mmproj.is_file():
        raise SystemExit(
            "image input requires a Vision Projector: "
            f"{mmproj}\nrun scripts/fetch_decider_assets.sh --with-mmproj"
        )
    return GGUFDeciderRuntime(
        model=_env_path("DECIDER_GGUF", args.model),
        tokenizer=_env_path("DECIDER_TOKENIZER", args.tokenizer),
        decision_config=_env_path(
            "DECIDER_DECISION_CONFIG",
            args.decision_config,
        ),
        executable=_env_path("LLAMA_ATTRIBUTION_BIN", args.native_binary),
        special_tokens=_env_path("DECIDER_SPECIAL_TOKENS", args.special_tokens),
        mmproj=mmproj if args.image and mmproj.is_file() else None,
        max_length=args.max_length,
        n_gpu_layers=0 if args.cpu else args.n_gpu_layers,
        threads=args.threads,
        image_max_tokens=args.image_max_tokens,
        grad_layer=(
            args.grad_layer
            if args.backend == "gguf"
            and args.grad_layer >= 0
            and not args.forward_proxy
            else None
        ),
        forward_proxy=args.forward_proxy and args.backend == "gguf",
        forward_method=args.forward_method,
        mavs_baseline_correction=not args.raw_mavs,
    )


def _summary(result: AttributionResult, top_k: int) -> dict[str, Any]:
    indices = sorted(
        range(len(result.tokens)),
        key=lambda index: result.importances[index],
        reverse=True,
    )[:top_k]
    return {
        "method": result.method,
        "importance_metric": result.importance_metric,
        "choices": result.choices,
        "logits": result.logits,
        "probabilities": result.probabilities,
        "top_tokens": [
            {
                "token": result.tokens[index]["text"],
                "segment": result.segments[index],
                "score": result.importances[index],
            }
            for index in indices
        ],
        "diagnostics": result.diagnostics,
        "latency_ms": result.latency_ms,
        "stage_latency_ms": result.stage_latency_ms,
        "peak_vram_mb": result.peak_vram_mb,
        "peak_vram_source": result.peak_vram_source,
        "forward_counts": result.forward_counts,
    }


def _explain(args: argparse.Namespace) -> int:
    runtime = _build_runtime(args)
    try:
        explain_args: dict[str, Any] = {
            "state": args.state,
            "question": _question(args),
            "question_id": args.question_id,
        }
        if args.image:
            if args.backend != "gguf":
                raise SystemExit("--image is supported by the GGUF backend")
            explain_args["images"] = args.image
        result = runtime.explain(**explain_args)
    finally:
        close = getattr(runtime, "close", None)
        if close is not None:
            close()
    payload = result.to_dict()
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(
        json.dumps(
            payload if args.full else _summary(result, args.top_k),
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _add_gguf_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        type=Path,
        default=_env_path("DECIDER_GGUF", DEFAULT_MODEL),
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=_env_path("DECIDER_TOKENIZER", DEFAULT_TOKENIZER),
    )
    parser.add_argument(
        "--decision-config",
        type=Path,
        default=_env_path("DECIDER_DECISION_CONFIG", DEFAULT_DECISION_CONFIG),
    )
    parser.add_argument(
        "--mmproj",
        type=Path,
        default=_env_path("DECIDER_MMPROJ", DEFAULT_MMPROJ),
    )
    parser.add_argument(
        "--native-binary",
        type=Path,
        default=_env_path("LLAMA_ATTRIBUTION_BIN", DEFAULT_NATIVE_BINARY),
    )
    parser.add_argument(
        "--special-tokens",
        type=Path,
        default=_env_path("DECIDER_SPECIAL_TOKENS", DEFAULT_SPECIAL_TOKENS),
    )
    parser.add_argument("--n-gpu-layers", type=int, default=99)
    parser.add_argument(
        "--grad-layer",
        type=int,
        default=DEFAULT_GRAD_LAYER,
        help=(
            "Stop the backward pass at this layer index. "
            "Use -1 for the full input-embedding VJP."
        ),
    )
    parser.add_argument(
        "--forward-proxy",
        action="store_true",
        help=(
            "Use balanced forward-only Attention-Value Saliency "
            "without a backward pass."
        ),
    )
    parser.add_argument(
        "--forward-method",
        choices=FORWARD_MAVS_METHODS,
        default="centered_rank_blend",
        help=(
            "Forward-only MAVS score: balanced, attention-value, or "
            "centered-value variants."
        ),
    )
    parser.add_argument(
        "--raw-mavs",
        action="store_true",
        help="Disable the token baseline correction for Forward MAVS.",
    )
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--image-max-tokens",
        type=int,
        default=DEFAULT_IMAGE_MAX_TOKENS,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="decision-attribution")
    subparsers = parser.add_subparsers(dest="command", required=True)

    status = subparsers.add_parser("status")
    status.add_argument("--max-length", type=int, default=2048)
    status.add_argument("--n-gpu-layers", type=int, default=99)
    status.add_argument("--grad-layer", type=int, default=DEFAULT_GRAD_LAYER)
    status.add_argument("--forward-proxy", action="store_true")
    status.add_argument(
        "--image-max-tokens",
        type=int,
        default=DEFAULT_IMAGE_MAX_TOKENS,
    )
    status.set_defaults(handler=_status)

    explain = subparsers.add_parser("explain")
    explain.add_argument("--backend", choices=["gguf", "nf4"], default="gguf")
    explain.add_argument("--state", required=True)
    explain.add_argument("--instructions")
    explain.add_argument("--question-json")
    explain.add_argument("--question-id", default="question")
    explain.add_argument("--choice", action="append", default=[])
    explain.add_argument("--option", action="append", default=[])
    explain.add_argument("--false-label", default="No / false")
    explain.add_argument("--true-label", default="Yes / true")
    explain.add_argument("--max-length", type=int, default=2048)
    explain.add_argument("--top-k", type=int, default=10)
    explain.add_argument("--output", type=Path)
    explain.add_argument("--image", type=Path, action="append", default=[])
    explain.add_argument("--full", action="store_true")
    explain.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    _add_gguf_paths(explain)
    explain.set_defaults(handler=_explain)

    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
