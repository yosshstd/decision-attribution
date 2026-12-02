import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from decision_attribution.paths import get_paths
from decision_attribution.protocol import (
    DEFAULT_MAX_LENGTH,
    encode_single_question,
    load_processor_and_encoder,
)

CHECKPOINT = get_paths().checkpoint


@pytest.mark.skipif(
    not CHECKPOINT.exists(),
    reason="pinned local Decider checkpoint is unavailable",
)
def test_japanese_token_offsets_and_segments() -> None:
    processor, encoder, _, _ = load_processor_and_encoder(CHECKPOINT)
    state = "山田さんは本番DBを削除した。"
    question = {
        "type": "noul",
        "instructions": "これは重大な事故ですか？",
    }
    example, _ = encode_single_question(
        processor=processor,
        encoder=encoder,
        state=state,
        question=question,
    )
    assert len(example.tokens) == example.input_ids.numel()
    assert example.marker_index == example.input_ids.numel() - 1
    assert example.tokens[example.marker_index].special
    segments = {token.segment for token in example.tokens}
    assert {
        "template",
        "state",
        "question_template",
        "question",
        "choices_template",
        "choice",
        "special",
    } <= segments
    state_tokens = [token for token in example.tokens if token.segment == "state"]
    assert any(
        "\u3042" <= character <= "\u309f"
        for token in state_tokens
        for character in token.text
    )
    assert any(token.offset_end > token.offset_start for token in state_tokens)

    long_state = (
        "The user accessed a production database using stolen credentials "
        "from an external network. "
    ) * 5
    long_example, _ = encode_single_question(
        processor=processor,
        encoder=encoder,
        state=long_state,
        question=question,
        max_length=DEFAULT_MAX_LENGTH,
    )
    assert long_example.input_ids.numel() > 128
