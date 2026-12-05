from pathlib import Path

import pytest

from decision_attribution.ui import AppState, _parse_question, build_demo


def test_gradio_interface_builds_without_loading_model() -> None:
    demo = build_demo(AppState(Path("/nonexistent"), max_length=2048))
    assert demo is not None
    config = demo.get_config_file()
    assert config["title"] == "Decision Attribution Explorer"
    labels = [
        component.get("props", {}).get("label") for component in config["components"]
    ]
    assert "Display scope" in labels
    assert "Question type" in labels
    assert "Attribution speed / fidelity" in labels
    assert "Forward MAVS score" in labels
    assert "Token baseline correction (Balanced only)" in labels
    assert "選択肢・評価段階" in labels
    assert "Images" in labels
    assert "画像の根拠" in labels
    assert "Attribution metric" not in labels
    assert "Choice to inspect" not in labels


def test_choice_uses_description_rows_without_codes() -> None:
    question = _parse_question(
        "choice",
        "主な乗り物は？",
        [["バス"], ["乗用車"], ["自転車"]],
    )

    assert question == {
        "type": "choice",
        "instructions": "主な乗り物は？",
        "criteria": ["バス", "乗用車", "自転車"],
    }


def test_choice_rejects_duplicate_descriptions() -> None:
    with pytest.raises(ValueError, match="選択肢が重複"):
        _parse_question("choice", "選ぶ", [["バス"], [" バス "]])


def test_noul_does_not_require_option_rows() -> None:
    question = _parse_question("noul", "事故ですか？", None)

    assert question["criteria"] == {"false": "いいえ", "true": "はい"}


def test_forward_proxy_mode_can_be_selected_without_loading_model() -> None:
    state = AppState(Path("/nonexistent"), max_length=2048)

    state.set_attribution_mode(None, forward_proxy=True)

    assert state.forward_proxy is True
    assert state.grad_layer is None
    assert state.runtime is None


def test_mavs_baseline_correction_can_be_disabled() -> None:
    state = AppState(Path("/nonexistent"), max_length=2048)

    state.set_mavs_baseline_correction(False)

    assert state.mavs_baseline_correction is False
    assert state.runtime is None


def test_forward_mavs_method_can_be_selected() -> None:
    state = AppState(Path("/nonexistent"), max_length=2048)

    assert state.forward_method == "centered_rank_blend"
    state.set_forward_method("centered")

    assert state.forward_method == "centered"
    assert state.runtime is None
