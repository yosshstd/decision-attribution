"""Native llama-tq runtime for PyTorch-free GGUF attribution."""

from __future__ import annotations

import base64
import json
import math
import os
import select
import subprocess
import threading
import time
from collections import deque
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

from .gguf_protocol import Protocol
from .mavs import (
    DEFAULT_BASELINE_PATH,
    apply_mavs_baseline,
    load_mavs_baseline,
)
from .result import AttributionResult

FORWARD_MAVS_METHODS = (
    "balanced",
    "attn_value",
    "centered",
    "centered_embedding",
    "centered_rank_blend",
)


class NativeRuntimeError(RuntimeError):
    pass


class NativeAttributionProcess:
    """Persistent `llama-attribution --stdio` worker."""

    def __init__(
        self,
        *,
        executable: Path,
        model: Path,
        max_length: int,
        n_gpu_layers: int,
        threads: int,
        mmproj: Path | None,
        image_max_tokens: int,
        grad_layer: int | None,
        forward_proxy: bool,
        forward_method: str = "balanced",
    ) -> None:
        if not executable.is_file():
            raise FileNotFoundError(
                f"native attribution executable not found: {executable}"
            )
        if not model.is_file():
            raise FileNotFoundError(f"GGUF model not found: {model}")
        if mmproj is not None and not mmproj.is_file():
            raise FileNotFoundError(f"Vision Projector not found: {mmproj}")
        if forward_method not in FORWARD_MAVS_METHODS:
            raise ValueError(f"unknown Forward MAVS method: {forward_method}")
        self.executable = executable
        self.model = model
        self.max_length = max_length
        self.n_gpu_layers = n_gpu_layers
        self.threads = threads
        self.mmproj = mmproj
        self.image_max_tokens = image_max_tokens
        self.grad_layer = grad_layer
        self.forward_proxy = forward_proxy
        self.forward_method = forward_method
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._stderr_lines: deque[str] = deque(maxlen=200)
        self._failure: str | None = None
        self._process: subprocess.Popen[str] | None = None
        self._stderr_thread: threading.Thread | None = None
        self._start()

    def _start(self) -> None:
        self._ready.clear()
        self._failure = None
        self._stderr_lines.clear()
        command = [
            str(self.executable),
            "-m",
            str(self.model),
            "--max-length",
            str(self.max_length),
            "-ngl",
            str(self.n_gpu_layers),
            "-t",
            str(self.threads),
        ]
        if self.mmproj is not None:
            command.extend(
                [
                    "--mmproj",
                    str(self.mmproj),
                    "--image-max-tokens",
                    str(self.image_max_tokens),
                ]
            )
        if self.n_gpu_layers > 0:
            command.append("--output-on-cpu")
        command.append("--stdio")
        environment = os.environ.copy()
        native_library_dir = str(self.executable.resolve().parent)
        existing_library_path = environment.get("LD_LIBRARY_PATH")
        environment["LD_LIBRARY_PATH"] = (
            f"{native_library_dir}:{existing_library_path}"
            if existing_library_path
            else native_library_dir
        )
        if self.grad_layer is not None:
            environment["LLAMA_ATTRIBUTION_GRAD_LAYER"] = str(self.grad_layer)
        if self.forward_proxy:
            environment["LLAMA_ATTRIBUTION_FORWARD_PROXY"] = "1"
            environment["LLAMA_ATTRIBUTION_PROXY_COMPONENT"] = self.forward_method
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=environment,
        )
        self._stderr_thread = threading.Thread(
            target=self._read_stderr,
            name="llama-attribution-stderr",
            daemon=True,
        )
        self._stderr_thread.start()
        if not self._ready.wait(timeout=300):
            self.close()
            raise NativeRuntimeError(
                "native attribution worker did not become ready within 300 seconds: "
                + " | ".join(self._stderr_lines)
            )
        if self._failure is not None:
            raise NativeRuntimeError(self._failure)

    def _read_stderr(self) -> None:
        process = self._process
        if process is None or process.stderr is None:
            return
        for raw_line in process.stderr:
            line = raw_line.rstrip()
            if line:
                self._stderr_lines.append(line)
            if "model_ready" in line:
                self._ready.set()
        if not self._ready.is_set():
            code = process.poll()
            self._failure = (
                f"native attribution worker exited before ready (code={code}): "
                + " | ".join(self._stderr_lines)
            )
            self._ready.set()

    def request(
        self,
        *,
        tokens: list[int],
        marker_index: int,
        readout_rows: list[int],
        timeout: float = 180.0,
    ) -> dict[str, Any]:
        line = (
            f"{marker_index}|"
            + ",".join(map(str, tokens))
            + "|"
            + ",".join(map(str, readout_rows))
            + "\n"
        )
        return self._request_line(line, timeout)

    def request_image(
        self,
        *,
        prompt: str,
        images: Sequence[Path],
        readout_rows: list[int],
        timeout: float = 180.0,
    ) -> dict[str, Any]:
        if self.mmproj is None:
            raise NativeRuntimeError(
                "image input requires a Vision Projector; pass --mmproj"
            )
        encoded_paths = ",".join(
            base64.b64encode(str(path).encode("utf-8")).decode("ascii")
            for path in images
        )
        encoded_prompt = base64.b64encode(prompt.encode("utf-8")).decode("ascii")
        line = (
            "IMAGE|"
            + ",".join(map(str, readout_rows))
            + "|"
            + encoded_paths
            + "|"
            + encoded_prompt
            + "\n"
        )
        return self._request_line(line, timeout)

    def _request_line(self, line: str, timeout: float) -> dict[str, Any]:
        with self._lock:
            process = self._process
            if process is None or process.poll() is not None:
                raise NativeRuntimeError(
                    "native attribution worker is not running: "
                    + " | ".join(self._stderr_lines)
                )
            if process.stdin is None or process.stdout is None:
                raise NativeRuntimeError("native attribution stdio is unavailable")
            try:
                process.stdin.write(line)
                process.stdin.flush()
            except BrokenPipeError as exc:
                raise NativeRuntimeError(
                    "native attribution worker closed stdin: "
                    + " | ".join(self._stderr_lines)
                ) from exc

            readable, _, _ = select.select(
                [process.stdout.fileno()],
                [],
                [],
                timeout,
            )
            if not readable:
                raise NativeRuntimeError(
                    f"native attribution request exceeded {timeout:.0f} seconds"
                )
            response = process.stdout.readline()
            if not response:
                raise NativeRuntimeError(
                    "native attribution worker produced no response: "
                    + " | ".join(self._stderr_lines)
                )
            payload = json.loads(response)
            if "error" in payload:
                detail = " | ".join(list(self._stderr_lines)[-12:])
                raise NativeRuntimeError(
                    f"{payload['error']}: {detail}" if detail else payload["error"]
                )
            return payload

    @property
    def pid(self) -> int | None:
        return None if self._process is None else self._process.pid

    def close(self) -> None:
        process = self._process
        self._process = None
        if process is None:
            return
        if process.stdin is not None:
            try:
                process.stdin.close()
            except OSError:
                pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()

    def __del__(self) -> None:
        with suppress(OSError, subprocess.SubprocessError):
            self.close()


def _process_vram_mb(pid: int | None) -> float:
    if pid is None:
        return 0.0
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return 0.0
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 2 and fields[0].isdigit() and int(fields[0]) == pid:
            try:
                return float(fields[1])
            except ValueError:
                return 0.0
    return 0.0


def _device_vram_used_mb() -> float:
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return float(output.splitlines()[0].strip())
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return 0.0


class GGUFDeciderRuntime:
    def __init__(
        self,
        *,
        model: Path,
        tokenizer: Path,
        decision_config: Path,
        executable: Path,
        max_length: int = 2048,
        n_gpu_layers: int = 99,
        threads: int = 8,
        special_tokens: Path | None = None,
        mmproj: Path | None = None,
        image_max_tokens: int = 256,
        grad_layer: int | None = None,
        forward_proxy: bool = False,
        forward_method: str = "balanced",
        mavs_baseline: Path | None = DEFAULT_BASELINE_PATH,
        mavs_baseline_correction: bool = True,
    ) -> None:
        self.protocol = Protocol(
            tokenizer_path=tokenizer,
            decision_config_path=decision_config,
            special_tokens_path=special_tokens,
        )
        self.max_length = max_length
        if forward_method not in FORWARD_MAVS_METHODS:
            raise ValueError(f"unknown Forward MAVS method: {forward_method}")
        self.forward_method = forward_method
        self._baseline_device_vram_mb = _device_vram_used_mb()
        self.native = NativeAttributionProcess(
            executable=executable,
            model=model,
            max_length=max_length,
            n_gpu_layers=n_gpu_layers,
            threads=threads,
            mmproj=mmproj,
            image_max_tokens=image_max_tokens,
            grad_layer=grad_layer,
            forward_proxy=forward_proxy,
            forward_method=forward_method,
        )
        self.mmproj = mmproj
        self.grad_layer = grad_layer
        self.forward_proxy = forward_proxy
        self.mavs_baseline = (
            load_mavs_baseline(mavs_baseline)
            if forward_proxy
            and forward_method == "balanced"
            and mavs_baseline_correction
            and mavs_baseline
            else None
        )

    def explain(
        self,
        *,
        state: str,
        question: dict[str, Any],
        question_id: str = "question",
        images: Sequence[str | Path] | None = None,
    ) -> AttributionResult:
        started = time.perf_counter()
        encode_started = time.perf_counter()
        image_paths = tuple(Path(image).expanduser() for image in images or ())
        encoded = None
        image_request = None
        if image_paths:
            missing = [str(path) for path in image_paths if not path.is_file()]
            if missing:
                raise FileNotFoundError("image input not found: " + ", ".join(missing))
            image_request = self.protocol.prepare_image_request(
                state=state,
                question=question,
                images=image_paths,
            )
        else:
            encoded = self.protocol.encode(
                state=state,
                question=question,
                max_length=self.max_length,
            )
        encode_ms = (time.perf_counter() - encode_started) * 1000

        native_request_ms = 0.0
        materialize_ms = 0.0
        if image_request is not None:
            native_started = time.perf_counter()
            response = self.native.request_image(
                prompt=image_request.prompt,
                images=image_paths,
                readout_rows=list(image_request.readout_rows),
            )
            native_request_ms = (time.perf_counter() - native_started) * 1000
            materialize_started = time.perf_counter()
            encoded = self.protocol.finish_image_request(
                request=image_request,
                image_token_counts=response["image_token_counts"],
                image_grid_dims=list(
                    zip(
                        response.get("image_nx", []),
                        response.get("image_ny", []),
                        strict=True,
                    )
                )
                or None,
                native_token_ids=response.get("token_ids"),
                max_length=self.max_length,
            )
            materialize_ms = (time.perf_counter() - materialize_started) * 1000
        else:
            assert encoded is not None
            native_started = time.perf_counter()
            response = self.native.request(
                tokens=encoded.input_ids,
                marker_index=encoded.marker_index,
                readout_rows=list(encoded.readout_rows),
            )
            native_request_ms = (time.perf_counter() - native_started) * 1000
        assert encoded is not None
        logits = [float(value) for value in response["logits"]]
        raw_importances = [float(value) for value in response["importances"]]
        importances = raw_importances
        baseline_diagnostics: dict[str, Any] | None = None
        if self.forward_proxy and self.mavs_baseline is not None:
            corrected = apply_mavs_baseline(
                encoded.input_ids,
                raw_importances,
                self.mavs_baseline,
            )
            importances = list(corrected.importances)
            baseline_diagnostics = {
                "enabled": True,
                "method": "one_sided_state_relative_token_baseline",
                "alpha": self.mavs_baseline.correction_alpha,
                "prior": self.mavs_baseline.prior_count,
                "matched_tokens": corrected.matched_tokens,
                "mean_multiplier": corrected.mean_multiplier,
            }
        temperature = encoded.temperature
        maximum = max(logits)
        exponents = [math.exp((logit - maximum) / temperature) for logit in logits]
        total = sum(exponents)
        probabilities = [value / total for value in exponents]
        latency_ms = (time.perf_counter() - started) * 1000
        process_vram = _process_vram_mb(self.native.pid)
        if process_vram > 0:
            peak_vram_mb = process_vram
            peak_vram_source = "nvidia-smi process allocation"
        else:
            peak_vram_mb = max(
                0.0,
                _device_vram_used_mb() - self._baseline_device_vram_mb,
            )
            peak_vram_source = (
                "nvidia-smi current device allocation minus idle baseline"
            )
        approximate = self.grad_layer is not None or self.forward_proxy
        forward_method_label = {
            "balanced": "balanced",
            "attn_value": "attention-value",
            "centered": "centered-value",
            "centered_embedding": "centered-value-embedding",
            "centered_rank_blend": "centered-rank-blend",
        }[self.forward_method]
        baseline_suffix = "baseline-" if self.mavs_baseline is not None else ""
        return AttributionResult(
            state=state,
            method=(
                f"gguf-forward-{baseline_suffix}{forward_method_label}-saliency"
                if self.forward_proxy
                else (
                    f"gguf-centered-active-readout-energy-shallow-{self.grad_layer}"
                    if self.grad_layer is not None
                    else "gguf-centered-active-readout-energy"
                )
            ),
            question_id=question_id,
            questions=[{"id": question_id, "question": question}],
            question=question,
            tokens=[token.to_dict() for token in encoded.tokens],
            token_ids=encoded.input_ids,
            token_offsets=[
                {
                    "start": token.offset_start,
                    "end": token.offset_end,
                    "source": token.source,
                    "segment": token.segment,
                }
                for token in encoded.tokens
            ],
            segments=[token.segment for token in encoded.tokens],
            choices=list(encoded.choices),
            choice_descriptions=list(encoded.choice_descriptions),
            logits=logits,
            probabilities=probabilities,
            importance_metric=(
                f"forward_{baseline_suffix.replace('-', '_')}"
                f"{self.forward_method}_saliency"
                if self.forward_proxy
                else (
                    f"shallow_layer_{self.grad_layer}_gradient_times_input"
                    if self.grad_layer is not None
                    else "centered_active_readout_energy"
                )
            ),
            importances=importances,
            diagnostics={
                "backend": "llama-tq Q4_K_M",
                "pytorch_in_inference_path": False,
                "input_mode": "text+image" if image_paths else "text",
                "images": [
                    {
                        "path": str(image_paths[image_index]),
                        "tokens": image_end - image_start,
                        "start": image_start,
                        "end": image_end,
                    }
                    for image_index, image_start, image_end in encoded.image_spans
                ],
                "image_grids": [
                    {"width": width, "height": height}
                    for width, height in encoded.image_grids
                ],
                "native_elapsed_ms": float(response["elapsed_ms"]),
                "native_stage_timings": response.get("timings", {}),
                "centered_energy_loss": float(response["loss"]),
                "tokens": len(encoded.input_ids),
                "marker_index": encoded.marker_index,
                "readout_rows_active": len(encoded.readout_rows),
                "temperature": temperature,
                "vjp_count": 0 if self.forward_proxy else 1,
                "gradient_sink_layer": self.grad_layer,
                "approximate": approximate,
                "forward_proxy": self.forward_proxy,
                "forward_method": self.forward_proxy and self.forward_method,
                "mavs_baseline_correction": baseline_diagnostics,
            },
            latency_ms=latency_ms,
            stage_latency_ms={
                "protocol_and_tokens": encode_ms,
                "native_forward_vjp": native_request_ms,
                "result_materialize": materialize_ms,
            },
            peak_vram_mb=peak_vram_mb,
            peak_vram_source=peak_vram_source,
            forward_counts={
                "backbone_forwards": 1,
                "vjp_count": 0 if self.forward_proxy else 1,
                "backward_passes": 0 if self.forward_proxy else 1,
                "full_backward": self.grad_layer is None and not self.forward_proxy,
                "forward_proxy": self.forward_proxy,
            },
        )

    def close(self) -> None:
        self.native.close()
