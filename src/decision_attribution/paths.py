"""Portable filesystem locations for local, CI, and Colab runtimes."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_ROOT = Path.home() / ".cache" / "decision-attribution"


@dataclass(frozen=True)
class RuntimePaths:
    project_root: Path
    home: Path
    model: Path
    mmproj: Path
    tokenizer: Path
    decision_config: Path
    native_binary: Path
    checkpoint: Path
    output_dir: Path
    llama_tq_dir: Path


def _path(
    environ: Mapping[str, str],
    name: str,
    default: Path,
) -> Path:
    return Path(environ.get(name, default)).expanduser()


def get_paths(environ: Mapping[str, str] | None = None) -> RuntimePaths:
    env = os.environ if environ is None else environ
    home = _path(env, "DECISION_ATTRIBUTION_HOME", DEFAULT_CACHE_ROOT)
    model_dir = home / "models" / "pplx-decider-flash-v1.3"
    llama_tq_dir = _path(env, "LLAMA_TQ_DIR", home / "llama-tq")
    default_binary = (
        llama_tq_dir / "build-cuda-attribution" / "bin" / "llama-attribution"
    )
    return RuntimePaths(
        project_root=PROJECT_ROOT,
        home=home,
        model=_path(
            env,
            "DECIDER_GGUF",
            model_dir / "pplx-decider-flash-v1.3-Q4_K_M.gguf",
        ),
        mmproj=_path(
            env,
            "DECIDER_MMPROJ",
            model_dir / "mmproj-pplx-decider-flash-v1.3-F16.gguf",
        ),
        tokenizer=_path(env, "DECIDER_TOKENIZER", model_dir / "tokenizer.json"),
        decision_config=_path(
            env,
            "DECIDER_DECISION_CONFIG",
            model_dir / "decision_config.json",
        ),
        native_binary=_path(env, "LLAMA_ATTRIBUTION_BIN", default_binary),
        checkpoint=_path(env, "DECIDER_CHECKPOINT", home / "checkpoint"),
        output_dir=_path(env, "DECISION_ATTRIBUTION_OUTPUTS", home / "outputs"),
        llama_tq_dir=llama_tq_dir,
    )
