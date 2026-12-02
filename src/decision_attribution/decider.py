"""Pinned Decider loading and Readout Jacobian Forward capture."""

from __future__ import annotations

import gc
import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from transformers import BitsAndBytesConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

from .protocol import (
    DEFAULT_MAX_LENGTH,
    EncodedExample,
    encode_single_question,
    load_json,
    load_processor_and_encoder,
)

PINNED_REVISION = "3df8d577c17facbdc995536bfb65785f1582a1e6"
PINNED_BASE_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


@dataclass
class ReadoutGradientCapture:
    input_embeddings: torch.Tensor
    final_hidden: torch.Tensor
    logits: torch.Tensor


class DeciderRuntime:
    """Text-only NF4 Decider with no-grad parameter and non-causal masks."""

    def __init__(
        self,
        *,
        checkpoint: Path,
        processor: Any,
        encoder: Any,
        upstream_protocol: Any,
        decision_config: dict[str, Any],
        language_model: torch.nn.Module,
        readout: torch.nn.Linear,
        device: torch.device,
    ) -> None:
        self.checkpoint = checkpoint
        self.processor = processor
        self.encoder = encoder
        self.upstream_protocol = upstream_protocol
        self.decision_config = decision_config
        self.language_model = language_model
        self.readout = readout
        self.device = device
        self.temperature = float(decision_config["temperature"])

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str | Path,
        *,
        device: str | torch.device = "cuda",
        max_length: int = DEFAULT_MAX_LENGTH,
    ) -> DeciderRuntime:
        checkpoint_path = Path(checkpoint).expanduser().resolve()
        resolved_device = torch.device(device)
        if resolved_device.type != "cuda":
            raise ValueError("NF4 Decider runtime currently requires CUDA")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA BF16 support is required")

        processor, encoder, upstream_protocol, decision_config = (
            load_processor_and_encoder(checkpoint_path)
        )
        release_path = checkpoint_path / "release-manifest.json"
        if release_path.exists():
            release = load_json(release_path)
            if release.get("repo_id") != "perplexity-ai/pplx-decider-flash-v1.3":
                raise ValueError(
                    "checkpoint repository does not match Decider Flash v1.3"
                )
            if release.get("base_revision") != PINNED_BASE_REVISION:
                raise ValueError("checkpoint Qwen3.5 base revision is unexpected")
        joint_config = load_json(checkpoint_path / "joint_config.json")
        if joint_config.get("version") != 4:
            raise ValueError("expected Decider protocol v4")
        if decision_config.get("attention_mode") != "noncausal_full_attention":
            raise ValueError("checkpoint requires non-causal full attention")
        if decision_config.get("pooling") != "last":
            raise ValueError("checkpoint requires last-position readout")

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["visual"],
        )
        torch.set_num_threads(8)
        torch.backends.cuda.enable_cudnn_sdp(False)
        backbone = Qwen3_5Model.from_pretrained(
            str(checkpoint_path),
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            quantization_config=quantization_config,
            device_map={"": resolved_device.index or 0},
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        language_model = backbone.language_model
        del backbone
        gc.collect()
        torch.cuda.empty_cache()

        source = str(checkpoint_path / "source" / "src")
        if source not in sys.path:
            sys.path.insert(0, source)
        upstream_model = importlib.import_module("pplx_decider.model")
        upstream_model.enable_noncausal_full_attention(language_model)
        language_model.requires_grad_(False).eval()

        hidden_size = int(language_model.config.hidden_size)
        readout = torch.nn.Linear(
            hidden_size,
            255,
            bias=False,
            dtype=torch.bfloat16,
        )
        readout.load_state_dict(load_file(str(checkpoint_path / "readout.safetensors")))
        readout.requires_grad_(False).eval().to(resolved_device)
        runtime = cls(
            checkpoint=checkpoint_path,
            processor=processor,
            encoder=encoder,
            upstream_protocol=upstream_protocol,
            decision_config=decision_config,
            language_model=language_model,
            readout=readout,
            device=resolved_device,
        )
        runtime.max_length = max_length
        return runtime

    def encode(
        self,
        *,
        state: str,
        question: dict[str, Any],
        question_id: str = "question",
    ) -> tuple[EncodedExample, dict[str, Any]]:
        return encode_single_question(
            processor=self.processor,
            encoder=self.encoder,
            state=state,
            question=question,
            question_id=question_id,
            max_length=self.max_length,
        )

    def _capture_readout_gradient_forward(
        self,
        example: EncodedExample,
    ) -> ReadoutGradientCapture:
        input_ids = example.input_ids.to(self.device).unsqueeze(0)
        attention_mask = torch.ones(
            (1, input_ids.shape[1]),
            dtype=torch.long,
            device=self.device,
        )
        with torch.enable_grad():
            input_embeddings = self.language_model.embed_tokens(input_ids)
            input_embeddings.requires_grad_(True)
            final_hidden = self.language_model(
                inputs_embeds=input_embeddings,
                attention_mask=attention_mask,
                use_cache=False,
            ).last_hidden_state
        with torch.no_grad():
            logits = (
                self.readout(final_hidden.detach()[0, example.marker_index])
                .float()
                .cpu()
            )
        return ReadoutGradientCapture(
            input_embeddings=input_embeddings,
            final_hidden=final_hidden,
            logits=logits,
        )

    def explain(
        self,
        *,
        state: str,
        question: dict[str, Any],
        question_id: str = "question",
    ) -> Any:
        from .mra import explain_centered_energy_with_runtime

        return explain_centered_energy_with_runtime(
            runtime=self,
            state=state,
            question=question,
            question_id=question_id,
        )

    def predict_encoded(
        self,
        example: EncodedExample,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run only the official Forward and return valid-choice logits."""
        ids = example.input_ids if input_ids is None else input_ids
        if ids.ndim != 1 or ids.shape[0] != example.input_ids.shape[0]:
            raise ValueError("input_ids must be a one-dimensional full-length tensor")
        device_ids = ids.to(self.device).unsqueeze(0)
        attention_mask = torch.ones(
            (1, device_ids.shape[1]),
            dtype=torch.long,
            device=self.device,
        )
        with torch.no_grad():
            hidden = self.language_model(
                input_ids=device_ids,
                attention_mask=attention_mask,
                use_cache=False,
            ).last_hidden_state
            logits = self.readout(hidden[0, example.marker_index]).float()
        return logits[: len(example.choices)].cpu()
