"""Official Decider protocol integration and token segmentation."""

from __future__ import annotations

import importlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from transformers import AutoProcessor

DEFAULT_MAX_LENGTH = 2048


@dataclass(frozen=True)
class TokenRecord:
    token_id: int
    token: str
    text: str
    segment: str
    source: str
    offset_start: int
    offset_end: int
    special: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "token_id": self.token_id,
            "token": self.token,
            "text": self.text,
            "segment": self.segment,
            "source": self.source,
            "offset_start": self.offset_start,
            "offset_end": self.offset_end,
            "special": self.special,
        }


@dataclass(frozen=True)
class EncodedExample:
    input_ids: torch.Tensor
    marker_index: int
    context_length: int
    question_length: int
    tokens: tuple[TokenRecord, ...]
    choices: tuple[str, ...]
    question: dict[str, Any]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_upstream_protocol(checkpoint: Path) -> ModuleType:
    source = str(checkpoint / "source" / "src")
    if source not in sys.path:
        sys.path.insert(0, source)
    return importlib.import_module("pplx_decider.protocol")


def load_processor_and_encoder(
    checkpoint: Path,
) -> tuple[Any, Any, ModuleType, dict[str, Any]]:
    upstream = load_upstream_protocol(checkpoint)
    decision_config = load_json(checkpoint / "decision_config.json")
    joint_config = load_json(checkpoint / "joint_config.json")
    if joint_config != upstream.PROTOCOL:
        raise ValueError("checkpoint is not the pinned Decider protocol v4")
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    encoder = upstream.Encoder(
        processor, [str(code) for code in decision_config["codes"]]
    )
    return processor, encoder, upstream, decision_config


def _label_offset(
    offset: tuple[int, int],
    boundaries: list[tuple[int, int, str]],
) -> str:
    start, end = offset
    midpoint = (start + end) / 2
    for lower, upper, label in boundaries:
        if lower <= midpoint < upper:
            return label
    return "template"


def _is_special_token(
    token_id: int,
    token_string: str,
    special_ids: set[int],
) -> bool:
    return token_id in special_ids or (
        token_string.startswith("<|") and token_string.endswith("|>")
    )


def encode_single_question(
    *,
    processor: Any,
    encoder: Any,
    state: str,
    question: dict[str, Any],
    question_id: str = "question",
    max_length: int = DEFAULT_MAX_LENGTH,
) -> tuple[EncodedExample, dict[str, Any]]:
    """Encode one text-only question and retain source character offsets."""
    from pplx_decider.protocol import options

    request = {"state": state, "questions": {question_id: question}}
    plans = encoder.plan(request, max_length, "separate")
    if len(plans) != 1:
        raise ValueError("exactly one question is required for this interface")
    encoded = plans[0]

    context_text = encoder.context_text(request)
    question_text = encoder.question_text(question)
    context_encoding = processor.tokenizer(
        context_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    question_encoding = processor.tokenizer(
        question_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    context_ids = list(context_encoding["input_ids"])
    question_ids = list(question_encoding["input_ids"])
    expected_context = encoded.input_ids[: encoded.segments[0] - 1].tolist()
    expected_question = encoded.input_ids[
        encoded.segments[0] : encoded.markers[0]
    ].tolist()
    if context_ids != expected_context or question_ids != expected_question:
        raise ValueError("offset tokenization does not match the official Encoder")

    state_text = encoder.state_text(request)
    state_start = context_text.rfind(state_text)
    if state_start < 0:
        raise ValueError("state text is not present in encoded context")
    state_label_length = len("State:\n")
    state_content_start = state_start + state_label_length
    context_boundaries = [
        (0, state_start, "template"),
        (state_start, state_content_start, "state_template"),
        (state_content_start, state_start + len(state_text), "state"),
    ]

    question_prefix = "Question:\n"
    options_prefix = "\nOptions:\n"
    instruction_end = question_text.index(options_prefix)
    options_start = instruction_end + len(options_prefix)
    question_boundaries = [
        (0, len(question_prefix), "question_template"),
        (len(question_prefix), instruction_end, "question"),
        (instruction_end, options_start, "choices_template"),
    ]
    cursor = options_start
    _, descriptions = options(question)
    for code, description in zip(encoder.codes, descriptions, strict=False):
        option_text = f"{code}: {description}"
        line_end = cursor + len(option_text)
        question_boundaries.append((cursor, line_end, "choice"))
        cursor = line_end + 1

    special_ids = set(processor.tokenizer.all_special_ids)
    token_strings = processor.tokenizer.convert_ids_to_tokens(
        encoded.input_ids.tolist()
    )
    records: list[TokenRecord] = []

    def append(
        token_id: int,
        token_string: str,
        text: str,
        segment: str,
        source: str,
        offset: tuple[int, int],
        *,
        force_special: bool = False,
    ) -> None:
        records.append(
            TokenRecord(
                token_id=int(token_id),
                token=token_string,
                text=text,
                segment=segment,
                source=source,
                offset_start=int(offset[0]),
                offset_end=int(offset[1]),
                special=force_special
                or _is_special_token(int(token_id), token_string, special_ids),
            )
        )

    for token_id, token_string, offset in zip(
        context_ids,
        token_strings[: len(context_ids)],
        context_encoding["offset_mapping"],
        strict=True,
    ):
        segment = _label_offset(offset, context_boundaries)
        if _is_special_token(int(token_id), token_string, special_ids):
            segment = "special"
        if segment == "state":
            source = "state"
            source_offset = (
                offset[0] - state_content_start,
                offset[1] - state_content_start,
            )
        elif segment == "state_template":
            source = "state_template"
            source_offset = (offset[0] - state_start, offset[1] - state_start)
        else:
            source = "context"
            source_offset = offset
        append(
            token_id,
            token_string,
            processor.tokenizer.decode([token_id]),
            segment,
            source,
            source_offset,
        )
    append(
        int(encoded.input_ids[encoded.segments[0] - 1]),
        token_strings[encoded.segments[0] - 1],
        processor.tokenizer.decode([encoded.input_ids[encoded.segments[0] - 1]]),
        "special",
        "special",
        (0, 0),
        force_special=True,
    )
    question_token_strings = token_strings[encoded.segments[0] : encoded.markers[0]]
    for token_id, token_string, offset in zip(
        question_ids,
        question_token_strings,
        question_encoding["offset_mapping"],
        strict=True,
    ):
        segment = _label_offset(offset, question_boundaries)
        if _is_special_token(int(token_id), token_string, special_ids):
            segment = "special"
        source = "special" if segment == "special" else "question"
        append(
            token_id,
            token_string,
            processor.tokenizer.decode([token_id]),
            segment,
            source,
            offset,
        )
    marker_id = int(encoded.input_ids[encoded.markers[0]])
    append(
        marker_id,
        token_strings[encoded.markers[0]],
        processor.tokenizer.decode([marker_id]),
        "special",
        "special",
        (0, 0),
        force_special=True,
    )
    if len(records) != encoded.length:
        raise ValueError("token records do not cover the full Decider sequence")

    choices, _ = options(question)
    example = EncodedExample(
        input_ids=encoded.input_ids.clone(),
        marker_index=int(encoded.markers[0]),
        context_length=int(encoded.segments[0]),
        question_length=int(encoded.segments[1]),
        tokens=tuple(records),
        choices=tuple(choices),
        question=question,
    )
    metadata = {
        "state": state,
        "question": question,
        "context_text": context_text,
        "question_text": question_text,
    }
    return example, metadata
