import tempfile
from pathlib import Path

from PIL import Image

from decision_attribution.result import AttributionResult
from decision_attribution.visualization import (
    image_attribution_overlay,
    probability_html,
    render_heatmap,
    render_image_heatmaps,
)


def _result() -> AttributionResult:
    return AttributionResult(
        state="good bad",
        method="centered-active-readout-energy",
        question_id="q",
        questions=[{"id": "q", "question": {"type": "noul"}}],
        question={"type": "noul"},
        tokens=[
            {
                "token_id": 1,
                "token": "good",
                "text": "good",
                "segment": "state",
                "offset_start": 0,
                "offset_end": 4,
                "special": False,
            },
            {
                "token_id": 2,
                "token": "bad",
                "text": "bad",
                "segment": "state",
                "offset_start": 5,
                "offset_end": 8,
                "special": False,
            },
            {
                "token_id": 3,
                "token": "<|fim_suffix|>",
                "text": "<|fim_suffix|>",
                "segment": "special",
                "offset_start": 0,
                "offset_end": 0,
                "special": True,
            },
        ],
        token_ids=[1, 2, 3],
        token_offsets=[],
        segments=["state", "state", "special"],
        choices=["false", "true"],
        logits=[0.0, 1.0],
        probabilities=[0.26894143, 0.7310586],
        importance_metric="centered_active_readout_energy",
        importances=[2.0, 1.0, 3.0],
        diagnostics={"vjp_count": 1},
        latency_ms=1.0,
        stage_latency_ms={},
        peak_vram_mb=1.0,
        peak_vram_source="test",
        forward_counts={"backbone_forwards": 1, "backward_passes": 1},
    )


def test_heatmap_is_single_hue_and_linear() -> None:
    hidden = render_heatmap(_result(), show_special=True)
    assert "rgb(190, 25, 31)" in hidden
    assert '<span style="color:#3d0b0b">weak</span>' in hidden
    assert '<span style="float:right;color:#fff">strong</span>' in hidden
    assert "Centered Active Readout Energy" in hidden


def test_state_scope_excludes_marker() -> None:
    state_only = render_heatmap(_result(), scope="state")
    assert "good" in state_only
    assert "&lt;|fim_suffix|&gt;" not in state_only
    assert "rgb(222, 140, 143)" in state_only


def test_image_patches_are_aggregated_for_display() -> None:
    result = _result()
    for score in (2.0, 4.0):
        result.tokens.append(
            {
                "token_id": 248056,
                "token": "<|image_pad|>",
                "text": "[image 1]",
                "segment": "image",
                "source": "image:0",
                "offset_start": 0,
                "offset_end": 0,
                "special": False,
            }
        )
        result.segments.append("image")
        result.importances.append(score)

    rendered = render_heatmap(result, scope="all")
    assert "image:0 | 2 tokens" in rendered
    assert "mean=3.000000" in rendered
    assert "max=4.000000" in rendered


def test_image_patch_scores_are_overlaid_on_source_image() -> None:
    result = _result()
    with tempfile.TemporaryDirectory() as directory:
        image_path = Path(directory) / "image.png"
        Image.new("RGB", (64, 64), "white").save(image_path)
        for score in (0.0, 0.0, 0.0, 0.0, 0.0, 10.0):
            result.tokens.append(
                {
                    "token_id": 248056,
                    "token": "<|image_pad|>",
                    "text": "[image 1]",
                    "segment": "image",
                    "source": "image:0",
                    "offset_start": 0,
                    "offset_end": 0,
                    "special": False,
                }
            )
            result.segments.append("image")
            result.importances.append(score)
        result.diagnostics["images"] = [
            {"path": str(image_path), "tokens": 6, "start": 3, "end": 9}
        ]
        result.diagnostics["image_grids"] = [{"width": 3, "height": 2}]

        overlay = image_attribution_overlay(result, 0)
        assert overlay is not None
        assert overlay.size == (96, 64)
        weak = overlay.getpixel((16, 16))
        strong = overlay.getpixel((80, 48))
        assert strong[0] - strong[1] > weak[0] - weak[1]
        rendered = render_image_heatmaps(result)
        assert "data:image/png;base64," in rendered
        assert "3 × 2 patches" in rendered


def test_probability_html_shows_description_and_winner() -> None:
    result = _result()
    result.choice_descriptions = ["いいえ", "はい"]

    rendered = probability_html(result)
    assert "いいえ" in rendered
    assert "はい" in rendered
    assert "最も有力" in rendered
