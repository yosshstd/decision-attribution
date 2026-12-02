from pathlib import Path

from decision_attribution.paths import get_paths


def test_runtime_paths_use_portable_home(tmp_path: Path) -> None:
    paths = get_paths({"DECISION_ATTRIBUTION_HOME": str(tmp_path)})

    assert paths.home == tmp_path
    assert paths.model.parent == tmp_path / "models" / "pplx-decider-flash-v1.3"
    assert paths.native_binary.is_relative_to(tmp_path)
    assert paths.output_dir == tmp_path / "outputs"


def test_runtime_paths_allow_file_overrides(tmp_path: Path) -> None:
    expected = tmp_path / "custom.bin"
    paths = get_paths(
        {
            "DECISION_ATTRIBUTION_HOME": str(tmp_path / "home"),
            "LLAMA_ATTRIBUTION_BIN": str(expected),
            "DECIDER_GGUF": str(tmp_path / "custom.gguf"),
        }
    )

    assert paths.native_binary == expected
    assert paths.model == tmp_path / "custom.gguf"
