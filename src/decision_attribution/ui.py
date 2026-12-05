"""Gradio UI for Centered Active Readout Energy attribution."""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path
from typing import Any

import gradio as gr

from decision_attribution.gguf_runtime import GGUFDeciderRuntime
from decision_attribution.paths import PROJECT_ROOT, get_paths
from decision_attribution.result import AttributionResult
from decision_attribution.visualization import (
    probability_html,
    render_heatmap,
    render_image_heatmaps,
)

DEFAULT_MAX_LENGTH = 2048
DEFAULT_IMAGE_MAX_TOKENS = 256
DEFAULT_GRAD_LAYER = 24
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
QUESTION_TYPES = ["noul", "choice", "score"]
GRADIENT_MODE_CHOICES = [
    ("Ultra fast — Forward MAVS (~1.1x)", -2),
    ("Fast — Layer 28", 28),
    ("Recommended — Layer 24", 24),
    ("Balanced — Layer 16", 16),
    ("Exact — Full VJP", -1),
]
FORWARD_METHOD_CHOICES = [
    ("Centered–Rank Contrast (recommended)", "centered_rank_blend"),
    ("Balanced + Token baseline", "balanced"),
    ("Attention × Value norm", "attn_value"),
    ("Centered Value: A × ||V−O||", "centered"),
    ("Centered + Embedding norm", "centered_embedding"),
]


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
        grad_layer: int | None = DEFAULT_GRAD_LAYER,
        forward_proxy: bool = False,
        forward_method: str = "centered_rank_blend",
        mavs_baseline_correction: bool = True,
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
        self.grad_layer = grad_layer
        self.forward_proxy = forward_proxy
        self.forward_method = forward_method
        self.mavs_baseline_correction = mavs_baseline_correction
        self.runtime: Any = None
        self._runtime_lock = threading.RLock()

    def get_runtime(self) -> Any:
        with self._runtime_lock:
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
                        grad_layer=self.grad_layer,
                        forward_proxy=self.forward_proxy,
                        forward_method=self.forward_method,
                        mavs_baseline_correction=self.mavs_baseline_correction,
                    )
            return self.runtime

    def set_grad_layer(self, grad_layer: int | None) -> None:
        """Select the VJP depth and restart the worker when it changes."""
        with self._runtime_lock:
            if self.grad_layer == grad_layer:
                return
            runtime = self.runtime
            self.runtime = None
            if runtime is not None:
                close = getattr(runtime, "close", None)
                if callable(close):
                    close()
            self.grad_layer = grad_layer

    def set_attribution_mode(
        self,
        grad_layer: int | None,
        *,
        forward_proxy: bool,
    ) -> None:
        with self._runtime_lock:
            if self.grad_layer == grad_layer and self.forward_proxy == forward_proxy:
                return
            runtime = self.runtime
            self.runtime = None
            if runtime is not None:
                close = getattr(runtime, "close", None)
                if callable(close):
                    close()
            self.grad_layer = grad_layer
            self.forward_proxy = forward_proxy

    def set_mavs_baseline_correction(self, enabled: bool) -> None:
        with self._runtime_lock:
            if self.mavs_baseline_correction == enabled:
                return
            runtime = self.runtime
            self.runtime = None
            if runtime is not None:
                close = getattr(runtime, "close", None)
                if callable(close):
                    close()
            self.mavs_baseline_correction = enabled

    def set_forward_method(self, method: str) -> None:
        with self._runtime_lock:
            if self.forward_method == method:
                return
            runtime = self.runtime
            self.runtime = None
            if runtime is not None:
                close = getattr(runtime, "close", None)
                if callable(close):
                    close()
            self.forward_method = method


def _option_descriptions(rows: Any) -> list[str]:
    if rows is None:
        return []
    if hasattr(rows, "values"):
        rows = rows.values.tolist()
    if isinstance(rows, str):
        rows = rows.splitlines()

    descriptions: list[str] = []
    seen: dict[str, str] = {}
    for row in rows:
        if isinstance(row, str):
            description = row.strip()
        elif isinstance(row, (list, tuple)):
            description = next(
                (
                    str(value).strip()
                    for value in row
                    if value is not None and str(value).strip()
                ),
                "",
            )
        else:
            description = str(row).strip() if row is not None else ""
        if not description:
            continue
        normalized = " ".join(description.casefold().split())
        if normalized in seen:
            raise ValueError(f"選択肢が重複しています: {description}")
        seen[normalized] = description
        descriptions.append(description)
    return descriptions


def _parse_question(
    kind: str,
    instruction: str,
    option_rows: Any,
) -> dict[str, Any]:
    kind = kind.lower()
    if kind not in QUESTION_TYPES:
        raise ValueError("質問タイプが不正です")
    instruction = instruction.strip()
    if not instruction:
        raise ValueError("質問文を入力してください")
    if kind == "noul":
        return {
            "type": "noul",
            "instructions": instruction,
            "criteria": {"false": "いいえ", "true": "はい"},
        }

    descriptions = _option_descriptions(option_rows)
    if len(descriptions) < 2:
        raise ValueError("選択肢を2件以上入力してください")
    if len(descriptions) > 255:
        raise ValueError("選択肢は255件以下にしてください")
    return {
        "type": kind,
        "instructions": instruction,
        "criteria": descriptions,
    }


def _question_for_backend(
    question: dict[str, Any],
    backend: str,
) -> dict[str, Any]:
    if backend != "nf4" or question["type"] != "choice":
        return question
    descriptions = question["criteria"]
    if not isinstance(descriptions, list):
        return question
    return {
        **question,
        "criteria": {description: None for description in descriptions},
    }


def _image_paths(values: Any) -> list[Path]:
    paths: list[Path] = []
    for value in values or []:
        if isinstance(value, str):
            path = value
        elif isinstance(value, dict):
            path = value.get("path") or value.get("name")
        elif isinstance(value, (list, tuple)) and value:
            path = value[0]
        else:
            path = getattr(value, "name", None)
        if path:
            paths.append(Path(path))
    return paths


def _default_options(kind: str) -> str:
    if kind == "choice":
        return "バス\n乗用車\n自転車"
    if kind == "score":
        return "低い\n標準\n高い"
    return ""


def build_demo(state: AppState) -> gr.Blocks:
    def analyze(
        state_text: str,
        question_type: str,
        instruction: str,
        option_rows: Any,
        image_files: Any,
        gradient_mode: int,
        forward_method: str,
        mavs_baseline_correction: bool,
    ) -> tuple[Any, ...]:
        try:
            if state.backend != "gguf" and gradient_mode != -1:
                raise ValueError("軽量VJPとForward AVSはGGUFバックエンド専用です")
            use_forward_proxy = gradient_mode == -2
            state.set_forward_method(forward_method)
            state.set_mavs_baseline_correction(mavs_baseline_correction)
            state.set_attribution_mode(
                gradient_mode if gradient_mode >= 0 else None,
                forward_proxy=use_forward_proxy,
            )
            question = _parse_question(question_type, instruction, option_rows)
            image_paths = _image_paths(image_files)
            if image_paths and state.backend != "gguf":
                raise ValueError("画像入力はGGUFバックエンドで使用してください")
            if image_paths and not state.mmproj.is_file():
                raise ValueError(
                    "画像入力にはVision Projectorが必要です。"
                    " scripts/fetch_assets.py --component mmproj を実行してください"
                )
            result = state.get_runtime().explain(
                state=state_text,
                question=_question_for_backend(question, state.backend),
                images=image_paths or None,
            )
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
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
            return "まだ推論していません。", "", ""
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

    def configure_question(kind: str) -> tuple[Any, Any]:
        visible = kind in {"choice", "score"}
        if kind == "score":
            hint = (
                "評価段階を**低い順**に1行ずつ入力してください。"
                "A/B/Cなどのコードは不要です。"
            )
        else:
            hint = (
                "選択肢を1行ずつ入力してください。"
                "A/B/Cは自動で割り当てられます。空欄は無視されます。"
            )
        return (
            gr.update(value=_default_options(kind), visible=visible),
            gr.update(value=hint, visible=visible),
        )

    def load_text_example() -> tuple[Any, ...]:
        return (
            "山田さんは本番DBを削除した。",
            "noul",
            "これは重大な事故ですか？",
            gr.update(value=[], visible=False),
            gr.update(value="", visible=False),
            None,
        )

    def load_image_example() -> tuple[Any, ...]:
        image = PROJECT_ROOT / "examples" / "web-tower-bridge-red-bus.jpg"
        return (
            "添付写真の内容を判断してください。",
            "choice",
            "中心的な建造物は何ですか？",
            gr.update(
                value="塔のある橋\n高層ビル\n船",
                visible=True,
            ),
            gr.update(
                value=(
                    "選択肢を1行ずつ入力してください。"
                    "A/B/Cは自動で割り当てられます。空欄は無視されます。"
                ),
                visible=True,
            ),
            [str(image)] if image.is_file() else None,
        )

    def save_json(result_dict: Any) -> str:
        if not result_dict:
            raise ValueError("先に推論を実行してください")
        output_dir = PATHS.output_dir / "ui"
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"decision-attribution-{time.time_ns()}.json"
        path.write_text(
            json.dumps(result_dict, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return str(path)

    with gr.Blocks(title="Decision Attribution Explorer") as demo:
        gr.Markdown(
            "# Decision Attribution Explorer\n"
            "判断結果、画像の寄与領域、State内の重要トークンを一度に確認できます。"
        )
        result_state = gr.State(None)
        with gr.Row():
            with gr.Column(scale=5):
                with gr.Group():
                    gr.Markdown("### 1. 判断対象")
                    state_text = gr.Textbox(
                        label="State",
                        lines=9,
                        placeholder=(
                            "判断対象の文章、JSON、ログなどです。"
                            "画像だけを判断する場合は短い説明で構いません。"
                        ),
                        value=(
                            "The user accessed a production database using "
                            "stolen credentials."
                        ),
                    )
                    instruction = gr.Textbox(
                        label="Question",
                        lines=3,
                        value="Is this a security incident?",
                        placeholder="モデルに判断してほしい質問を入力してください",
                    )
                    question_type = gr.Radio(
                        QUESTION_TYPES,
                        value="noul",
                        label="Question type",
                        info="noul = はい/いいえ、choice = 複数選択、score = 順序付き評価",
                    )
                    gradient_mode = gr.Radio(
                        GRADIENT_MODE_CHOICES,
                        value=(
                            -2
                            if state.forward_proxy
                            else state.grad_layer
                            if state.grad_layer is not None
                            else -1
                        ),
                        label="Attribution speed / fidelity",
                        info=(
                            "Ultra fast Forward MAVS: Backwardなし。"
                            "Layer 24: 通常利用。"
                            " Full VJP: 従来の全層計算"
                        ),
                    )
                    forward_method = gr.Radio(
                        FORWARD_METHOD_CHOICES,
                        value=state.forward_method,
                        label="Forward MAVS score",
                        info=(
                            "超軽量モード専用。CenteredはMarker Queryの"
                            "Attention出力Oに対してValue差を計算します。"
                        ),
                    )
                    baseline_correction = gr.Checkbox(
                        label="Token baseline correction (Balanced only)",
                        value=state.mavs_baseline_correction,
                        info=(
                            "Backwardなしで、恒常的に高いTokenの相対MAVSだけを減衰。"
                            "文字種や句読点リストは使用しません。"
                        ),
                    )
                    options_hint = gr.Markdown(
                        "選択肢を1行ずつ入力してください。"
                        "A/B/Cは自動で割り当てられます。空欄は無視されます。",
                        visible=False,
                    )
                    option_rows = gr.Textbox(
                        label="選択肢・評価段階",
                        lines=6,
                        value="",
                        placeholder="バス\n乗用車\n自転車",
                        info="1行に1項目。空欄は無視され、A/B/Cは自動で割り当てられます。",
                        visible=False,
                    )
                with gr.Accordion("2. 画像を追加（任意・複数可）", open=True):
                    image_files = gr.Gallery(
                        label="Images",
                        sources=["upload"],
                        type="filepath",
                        columns=3,
                        height=240,
                        allow_preview=True,
                    )
                    gr.Markdown(
                        "画像はStateより前に渡されます。"
                        "画像パッチの寄与は推論後に赤色で重ねて表示します。"
                    )
                with gr.Row():
                    run = gr.Button("Analyze", variant="primary", scale=2)
                    clear = gr.ClearButton(
                        [
                            state_text,
                            instruction,
                            option_rows,
                            image_files,
                        ]
                    )
                with gr.Row():
                    text_example = gr.Button("日本語テキスト例")
                    image_example = gr.Button("ネット画像例")

            with gr.Column(scale=7), gr.Tabs():
                with gr.Tab("判断"):
                    probability = gr.HTML("まだ推論していません。")
                with gr.Tab("画像の根拠"):
                    image_attribution = gr.HTML(
                        "画像を入力して推論すると、寄与の強い領域を表示します。"
                    )
                with gr.Tab("テキストの根拠"):
                    with gr.Row():
                        display_scope = gr.Dropdown(
                            ["State only", "All tokens"],
                            value="State only",
                            label="Display scope",
                        )
                        show_special = gr.Checkbox(
                            label="Show special tokens",
                            value=False,
                        )
                    heatmap = gr.HTML("まだ推論していません。")
                with gr.Tab("詳細・保存"):
                    metadata = gr.Code(label="Run metadata", language="json")
                    raw_json = gr.Code(label="Raw result JSON", language="json")
                    with gr.Row():
                        save = gr.Button("Save JSON")
                        download = gr.File(label="Download JSON")

        run.click(
            analyze,
            inputs=[
                state_text,
                question_type,
                instruction,
                option_rows,
                image_files,
                gradient_mode,
                forward_method,
                baseline_correction,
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
        question_type.change(
            configure_question,
            inputs=[question_type],
            outputs=[option_rows, options_hint],
        )
        for component in (display_scope, show_special):
            component.change(
                restore,
                inputs=[result_state, show_special, display_scope],
                outputs=[probability, image_attribution, heatmap],
            )
        text_example.click(
            load_text_example,
            outputs=[
                state_text,
                question_type,
                instruction,
                option_rows,
                options_hint,
                image_files,
            ],
        )
        image_example.click(
            load_image_example,
            outputs=[
                state_text,
                question_type,
                instruction,
                option_rows,
                options_hint,
                image_files,
            ],
        )
        save.click(save_json, inputs=result_state, outputs=download)
        clear.add(
            [
                probability,
                image_attribution,
                heatmap,
                raw_json,
                metadata,
                download,
                result_state,
            ]
        )
    return demo.queue(default_concurrency_limit=1)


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
    parser.add_argument("--grad-layer", type=int, default=DEFAULT_GRAD_LAYER)
    parser.add_argument("--forward-proxy", action="store_true")
    parser.add_argument(
        "--forward-method",
        choices=[value for _, value in FORWARD_METHOD_CHOICES],
        default="centered_rank_blend",
    )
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
        grad_layer=(
            args.grad_layer
            if args.backend == "gguf"
            and args.grad_layer >= 0
            and not args.forward_proxy
            else None
        ),
        forward_proxy=args.forward_proxy and args.backend == "gguf",
        forward_method=args.forward_method,
    )
    build_demo(state).launch(
        server_name=args.host,
        server_port=args.port,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
