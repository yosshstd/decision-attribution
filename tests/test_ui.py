from pathlib import Path

from decision_attribution.ui import AppState, build_demo


def test_gradio_interface_builds_without_loading_model() -> None:
    demo = build_demo(AppState(Path("/nonexistent"), max_length=2048))
    assert demo is not None
    config = demo.get_config_file()
    assert config["title"] == "Centered Active Readout Energy"
    labels = [
        component.get("props", {}).get("label") for component in config["components"]
    ]
    assert "Display scope" in labels
    assert "Images (optional, multiple allowed)" in labels
    assert "Image attribution" in labels
    assert "Attribution metric" not in labels
    assert "Choice to inspect" not in labels
