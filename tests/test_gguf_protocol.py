from __future__ import annotations

import base64
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from decision_attribution.gguf_protocol import Protocol
from decision_attribution.paths import get_paths

MODEL_DIR = get_paths().tokenizer.parent
TOKENIZER = MODEL_DIR / "tokenizer.json"
DECISION_CONFIG = MODEL_DIR / "decision_config.json"


@pytest.mark.skipif(
    not TOKENIZER.is_file() or not DECISION_CONFIG.is_file(),
    reason="pinned Decider tokenizer is not available",
)
def test_protocol_matches_official_sample() -> None:
    protocol = Protocol(
        tokenizer_path=TOKENIZER,
        decision_config_path=DECISION_CONFIG,
    )
    encoded = protocol.encode(
        state="山田さんは本番DBを削除した。",
        question={
            "type": "noul",
            "instructions": "これは重大な事故ですか？",
        },
    )
    assert encoded.input_ids == [
        248045,
        8678,
        198,
        1890,
        1386,
        279,
        5904,
        1528,
        364,
        1754,
        3296,
        13,
        18307,
        1528,
        2144,
        430,
        795,
        11,
        524,
        10895,
        13,
        8618,
        1301,
        403,
        47493,
        279,
        4087,
        1970,
        364,
        279,
        3296,
        6849,
        36497,
        424,
        13,
        248046,
        198,
        248045,
        846,
        198,
        1349,
        25,
        198,
        96144,
        97211,
        173723,
        95879,
        98227,
        3392,
        28452,
        247460,
        148344,
        1710,
        248061,
        14162,
        25,
        198,
        173698,
        98171,
        24950,
        98170,
        173399,
        10992,
        198,
        3670,
        25,
        198,
        32,
        25,
        2233,
        593,
        867,
        198,
        33,
        25,
        7179,
        593,
        804,
        248062,
    ]
    assert encoded.marker_index == len(encoded.input_ids) - 1
    assert encoded.choices == ("false", "true")
    assert encoded.readout_rows == (32, 33)
    assert encoded.tokens[-1].special is True


def test_gguf_inference_imports_do_not_load_torch() -> None:
    code = (
        "import sys; "
        "import decision_attribution.gguf_protocol; "
        "import decision_attribution.gguf_runtime; "
        "assert 'torch' not in sys.modules; "
        "assert 'transformers' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.skipif(
    not TOKENIZER.is_file() or not DECISION_CONFIG.is_file(),
    reason="pinned Decider tokenizer is not available",
)
def test_choice_description_list_gets_automatic_codes() -> None:
    protocol = Protocol(
        tokenizer_path=TOKENIZER,
        decision_config_path=DECISION_CONFIG,
    )
    encoded = protocol.encode(
        state="A red bus crosses a bridge.",
        question={
            "type": "choice",
            "instructions": "What is the main vehicle?",
            "criteria": ["bus", "car", "bicycle"],
        },
    )

    assert encoded.choices == ("A", "B", "C")
    assert encoded.choice_descriptions == ("bus", "car", "bicycle")


@pytest.mark.skipif(
    not TOKENIZER.is_file() or not DECISION_CONFIG.is_file(),
    reason="pinned Decider tokenizer is not available",
)
def test_image_protocol_matches_official_reference() -> None:
    protocol = Protocol(
        tokenizer_path=TOKENIZER,
        decision_config_path=DECISION_CONFIG,
    )
    # The public Decider image validation fixture: green top, blue bottom.
    image_data = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAQAAAAEACAIAAADTED8xAAACwklEQVR4nO3V"
        "sREAIAwDscD+O8MYKV6awM2fz7yBrLs9ADYJgDQBkCYA0gRAmgBIEwBpAiBN"
        "AKQJgDQBkCYA0gRAmgBIEwBpAiBNAKQJgDQBkCYA0gRAmgBIEwBpAiBNAKQJ"
        "gDQBkCYA0gRAmgBIEwBpAiBNAKQJgDQBkCYA0gRAmgBIEwBpAiBNAKQJgDQB"
        "kCYA0gRAmgBIEwBpAiBNAKQJgDQBkCYA0gRAmgBIEwBpAiBNAKQJgDQBkCYA"
        "0gRAmgBIEwBpAiBNAKQJgDQBkCYA0gRAmgBIEwBpAiBNAKQJgDQBkCYA0gRA"
        "mgBIEwBpAiBNAKQJgDQBkCYA0gRAmgBIEwBpAiBNAKQJgDQBkCYA0gRAmgBI"
        "EwBpAiBNAKQJgDQBkCYA0gRAmgBIEwBpAiBNAKQJgDQBkCYA0gRAmgBIEwBp"
        "AiBNAKQJgDQBkCYA0gRAmgBIEwBpAiBNAKQJgDQBkCYA0gRAmgBIEwBpAiBN"
        "AKQJgDQBkCYA0gRAmgBIEwBpAiBNAKQJgDQBkCYA0gRAmgBIEwBpAiBNAKQJ"
        "gDQBkCYA0gRAmgBIEwBpAiBNAKQJgDQBkCYA0gRAmgBIEwBpAiBNAKQJgDQB"
        "kCYA0gRAmgBIEwBpAiBNAKQJgDQBkCYA0gRAmgBIEwBpAiBNAKQJgDQBkCYA"
        "0gRAmgBIEwBpAiBNAKQJgDQBkCYA0gRAmgBIEwBpAiBNAKQJgDQBkCYA0gRA"
        "mgBIEwBpAiBNAKQJgDQBkCYA0gRAmgBIEwBpAiBNAKQJgDQBkCYA0gRAmgBI"
        "EwBpAiBNAKQJgDQBkCYA0gRAmgBIEwBpAiBNAKQJg2j4qdgP9Wr2AqwAAAABJ"
        "RU5ErkJggg=="
    )
    with tempfile.TemporaryDirectory() as directory:
        image = Path(directory) / "reference.png"
        image.write_bytes(image_data)
        request = protocol.prepare_image_request(
            state="Inspect the attached image.",
            question={
                "type": "choice",
                "instructions": "What color is the TOP half of the image?",
                "criteria": {"red": None, "green": None, "blue": None},
            },
            images=[image],
        )
        encoded = protocol.finish_image_request(
            request=request,
            image_token_counts=[64],
            image_grid_dims=[(8, 8)],
        )

    assert len(encoded.input_ids) == 144
    assert encoded.input_ids[40] == 248053
    assert encoded.input_ids[41:105] == [248056] * 64
    assert encoded.input_ids[105] == 248054
    assert encoded.marker_index == len(encoded.input_ids) - 1
    assert encoded.image_spans == ((0, 41, 105),)
    assert encoded.image_grids == ((8, 8),)
    assert encoded.tokens[41].segment == "image"
