"""Gradio UI for Centered Active Readout Energy attribution."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import gradio as gr

from decision_attribution.gguf_runtime import GGUFDeciderRuntime
from decision_attribution.paths import get_paths
from decision_attribution.result import AttributionResult
from decision_attribution.visualization import (
    probability_html,
    render_heatmap,
    render_image_heatmaps,
)

DEFAULT_MAX_LENGTH = 2048
DEFAULT_IMAGE_MAX_TOKENS = 256
PATHS = get_paths()
DEFAULT_MODEL = PATHS.model
DEFAULT_MMPROJ = PATHS.mmproj
DEFAULT_TOKENIZER = PATHS.tokenizer
DEFAULT_DECISION_CONFIG = PATHS.decision_config
DEFAULT_NATIVE_BINARY = PATHS.native_binary
DEFAULT_SPECIAL_TOKENS = (
    Path(__file__).resolve().parent / "data" / "special_tokens.json"
)
DEFAULT_CHECKPOINT = PATHS.checkpoint


class AppState:
    def __init__(
        self,
        checkpoint: Path = DEFAULT_CHECKPOINT,
        max_length: int = DEFAULT_MAX_LENGTH,
        *,
        backend: str = "gguf",
        model: Path = DEFAULT_MODEL,
        tokenizer: Path = DEFAULT_TOKENIZER,
        decision_config: Path = DEFAULT_DECISION_CONFIG,
        native_binary: Path = DEFAULT_NATIVE_BINARY,
        mmproj: Path = DEFAULT_MMPROJ,
        special_tokens: Path = DEFAULT_SPECIAL_TOKENS,
        n_gpu_layers: int = 99,
        threads: int = 8,
        image_max_tokens: int = DEFAULT_IMAGE_MAX_TOKENS,
    ) -> None:
        self.backend = backend
        self.checkpoint = checkpoint
        self.model = model
        self.tokenizer = tokenizer
        self.decision_config = decision_config
        self.native_binary = native_binary
        self.mmproj = mmproj
        self.special_tokens = special_tokens
        self.max_length = max_length
        self.n_gpu_layers = n_gpu_layers
        self.threads = threads
        self.image_max_tokens = image_max_tokens
        self.runtime: Any = None

    def get_runtime(self) -> Any:
        if self.runtime is None:
            if self.backend == "nf4":
                from decision_attribution.decider import DeciderRuntime

                self.runtime = DeciderRuntime.from_pretrained(
                    self.checkpoint,
                    max_length=self.max_length,
                )
            else:
                self.runtime = GGUFDeciderRuntime(
                    model=self.model,
                    tokenizer=self.tokenizer,
                    decision_config=self.decision_config,
                    executable=self.native_binary,
                    special_tokens=self.special_tokens,
                    max_length=self.max_length,
                    n_gpu_layers=self.n_gpu_layers,
                    threads=self.threads,
                    mmproj=self.mmproj if self.mmproj.is_file() else None,
                    image_max_tokens=self.image_max_tokens,
                )
        return self.runtime


def _parse_question(kind: str, instruction: str, choices_text: str) -> dict[str, Any]:
    if kind == "noul":
        return {"type": "noul", "instructions": instruction}
    criteria: dict[str, str] = {}
    for line in choices_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if "=" not in line:
            raise ValueError("choice lines must use LABEL=DESCRIPTION")
        label, description = line.split("=", 1)
        criteria[label.strip()] = description.strip()
    if kind == "score":
        return {
            "type": "score",
            "instructions": instruction,
            "criteria": list(criteria.values()),
        }
    if len(criteria) < 2:
        raise ValueError("choice questions need at least two choices")
    return {"type": "choice", "instructions": instruction, "criteria": criteria}


def build_demo(state: AppState) -> gr.Blocks:
    def analyze(
        state_text: str,
        question_type: str,
        instruction: str,
        choices_text: str,
        image_files: list[str] | None,
    ) -> tuple[Any, ...]:
        question = _parse_question(question_type, instruction, choices_text)
        try:
            image_paths = [
                Path(value) for value in (image_files or []) if value is not None
            ]
            if image_paths and state.backend != "gguf":
                raise gr.Error("画像入力はGGUFバックエンドで使用してください。")
            if image_paths and not state.mmproj.is_file():
                raise gr.Error(
                    "画像入力にはVision Projectorが必要です。"
                    " scripts/fetch_decider_assets.sh --with-mmproj を実行してください。"
                )
            result = state.get_runtime().explain(
                state=state_text,
                question=question,
                images=image_paths or None,
            )
        except Exception as exc:
            if exc.__class__.__name__ == "LengthError" or "max_length=" in str(exc):
                raise gr.Error(
                    f"入力が長すぎます。現在の上限は{state.max_length} tokensです。"
                ) from exc
            raise

        metadata = json.dumps(
            {
                "method": result.method,
                "diagnostics": result.diagnostics,
                "latency_ms": result.latency_ms,
                "stage_latency_ms": result.stage_latency_ms,
                "peak_vram_mb": result.peak_vram_mb,
                "forward_counts": result.forward_counts,
            },
            ensure_ascii=False,
            indent=2,
        )
        return (
            probability_html(result),
            render_image_heatmaps(result),
            render_heatmap(result, show_special=False, scope="state"),
            json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
            metadata,
            result.to_dict(),
        )

    def restore(
        result_dict: Any,
        show_special: bool,
        display_scope: str,
    ) -> tuple[str, str, str]:
        if not result_dict:
            return "Run an analysis first.", "", ""
        result = AttributionResult(**result_dict)
        return (
            probability_html(result),
            render_image_heatmaps(result),
            render_heatmap(
                result,
                show_special=show_special,
                scope="state" if display_scope == "State only" else "all",
            ),
        )

    def save_json(result_dict: Any) -> str:
        if not result_dict:
            raise ValueError("Run an analysis first")
        output_dir = PATHS.output_dir / "ui"
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"decision-attribution-{time.time_ns()}.json"
        path.write_text(
            json.dumps(result_dict, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return str(path)

    with gr.Blocks(title="Centered Active Readout Energy") as demo:
        gr.Markdown(
            "# Centered Active Readout Energy\n"
            "One Forward and one VJP. Token importance is Gradient x Input "
            "for the mean-centered active Readout vector."
        )
        result_state = gr.State(None)
        with gr.Row():
            with gr.Column(scale=1):
                state_text = gr.Textbox(
                    label="State",
                    lines=8,
                    value=(
                        "The user accessed a production database using "
                        "stolen credentials."
                    ),
                )
                instruction = gr.Textbox(
                    label="Question",
                    lines=3,
                    value="Is this a security incident?",
                )
                question_type = gr.Dropdown(
                    ["noul", "choice", "score"],
                    value="noul",
                    label="Question type",
                )
                choices_text = gr.Textbox(
                    label="Choices (one LABEL=DESCRIPTION per line)",
                    lines=4,
                    value="false=No / false\ntrue=Yes / true",
                )
                image_files = gr.Gallery(
                    label="Images (optional, multiple allowed)",
                    sources=["upload"],
                    type="filepath",
                    columns=4,
                    height=220,
                )
                run = gr.Button("Analyze", variant="primary")
            with gr.Column(scale=2):
                probability = gr.HTML(label="Decision probabilities")
                image_attribution = gr.HTML(label="Image attribution")
                heatmap = gr.HTML(label="Token attribution")
        with gr.Row():
            display_scope = gr.Dropdown(
                ["State only", "All tokens"],
                value="State only",
                label="Display scope",
            )
            show_special = gr.Checkbox(label="Show special tokens", value=False)
        metadata = gr.Code(label="Run metadata", language="json")
        raw_json = gr.Code(label="Raw result JSON", language="json")
        save = gr.Button("Save JSON")
        download = gr.File(label="Download JSON")

        run.click(
            analyze,
            inputs=[
                state_text,
                question_type,
                instruction,
                choices_text,
                image_files,
            ],
            outputs=[
                probability,
                image_attribution,
                heatmap,
                raw_json,
                metadata,
                result_state,
            ],
        )
        for component in (display_scope, show_special):
            component.change(
                restore,
                inputs=[result_state, show_special, display_scope],
                outputs=[probability, image_attribution, heatmap],
            )
        save.click(save_json, inputs=result_state, outputs=download)
    return demo


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["gguf", "nf4"], default="gguf")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument(
        "--decision-config",
        type=Path,
        default=DEFAULT_DECISION_CONFIG,
    )
    parser.add_argument(
        "--native-binary",
        type=Path,
        default=DEFAULT_NATIVE_BINARY,
    )
    parser.add_argument("--mmproj", type=Path, default=DEFAULT_MMPROJ)
    parser.add_argument(
        "--special-tokens",
        type=Path,
        default=DEFAULT_SPECIAL_TOKENS,
    )
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--n-gpu-layers", type=int, default=99)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--image-max-tokens",
        type=int,
        default=DEFAULT_IMAGE_MAX_TOKENS,
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    state = AppState(
        backend=args.backend,
        checkpoint=args.checkpoint,
        model=args.model,
        tokenizer=args.tokenizer,
        decision_config=args.decision_config,
        native_binary=args.native_binary,
        mmproj=args.mmproj,
        special_tokens=args.special_tokens,
        max_length=args.max_length,
        n_gpu_layers=0 if args.cpu else args.n_gpu_layers,
        threads=args.threads,
        image_max_tokens=args.image_max_tokens,
    )
    build_demo(state).launch(
        server_name=args.host,
        server_port=args.port,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
