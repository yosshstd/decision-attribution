"""Single-hue rendering for Centered Active Readout Energy."""

from __future__ import annotations

import base64
import html
import io
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from .result import AttributionResult


def render_heatmap(
    result: AttributionResult,
    *,
    show_special: bool = False,
    scope: str = "all",
    aggregate_segments: bool = True,
) -> str:
    visible = [
        index
        for index, token in enumerate(result.tokens)
        if (scope != "state" or token["segment"] == "state")
        and (show_special or not token["special"])
        and (
            token["segment"] != "image"
            or index
            == next(
                (
                    candidate
                    for candidate, value in enumerate(result.tokens)
                    if value.get("segment") == "image"
                    and value.get("source") == token.get("source")
                ),
                -1,
            )
        )
    ]
    maximum = max(
        (abs(result.importances[index]) for index in visible),
        default=1.0,
    )
    maximum = max(maximum, 1e-9)
    spans = []
    for index in visible:
        token = result.tokens[index]
        image_indices = [
            candidate
            for candidate, value in enumerate(result.tokens)
            if token["segment"] == "image"
            and value.get("segment") == "image"
            and value.get("source") == token.get("source")
        ]
        if image_indices:
            values = [abs(result.importances[candidate]) for candidate in image_indices]
            value = sum(values) / len(values)
            label = f"[{token['source']} | {len(values)} tokens]"
            tooltip = html.escape(
                f"image | tokens={len(values)} | mean={value:.6f} | "
                f"max={max(values):.6f} | sum={sum(values):.6f}"
            )
        else:
            value = result.importances[index]
            label = html.escape(token["text"].replace("\n", "↵"))
            tooltip = html.escape(
                f"{token['segment']} | id={token['token_id']} | score={value:.6f}"
            )
        intensity = min(1.0, abs(value) / maximum)
        red = round(255 - 65 * intensity)
        green = round(255 - 230 * intensity)
        blue = round(255 - 224 * intensity)
        color = "#fff" if intensity > 0.58 else "#3d0b0b"
        spans.append(
            f'<span title="{tooltip}" style="display:inline-block;margin:2px;'
            f"padding:3px 5px;border-radius:4px;"
            f"background:rgb({red}, {green}, {blue});"
            "border:1px solid rgba(202,32,32,0.20);"
            f'color:{color};font-family:monospace">{label}</span>'
        )
    body = "".join(spans)

    segment_html = ""
    if aggregate_segments:
        totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
        for index in visible:
            segment = result.segments[index]
            totals[segment][0] += abs(result.importances[index])
            totals[segment][1] += 1.0
        rows = "".join(
            f"<tr><td>{html.escape(segment)}</td>"
            f"<td>{values[0]:.6f}</td>"
            f"<td>{values[0] / max(values[1], 1.0):.6f}</td></tr>"
            for segment, values in sorted(totals.items())
        )
        segment_html = (
            "<h4>Segment totals</h4><table>"
            "<thead><tr><th>Segment</th><th>Absolute sum</th>"
            f"<th>Absolute mean</th></tr></thead><tbody>{rows}</tbody></table>"
        )

    return (
        "<style>table{border-collapse:collapse}td,th{padding:4px 8px;"
        "border:1px solid #bbb}</style>"
        "<p><b>Centered Active Readout Energy × Input</b></p>"
        '<div style="margin:8px 0;padding:6px 10px;border-radius:4px;'
        'background:linear-gradient(90deg,#fff,#f4b7b7,#ca2020)">'
        '<span style="color:#3d0b0b">weak</span>'
        '<span style="float:right;color:#fff">strong</span></div>'
        f"<div>{body}</div>{segment_html}"
    )


def probability_html(result: AttributionResult) -> str:
    rows = "".join(
        f"<tr><td>{html.escape(choice)}</td>"
        f"<td>{logit:.6f}</td><td>{probability:.6f}</td></tr>"
        for choice, logit, probability in zip(
            result.choices,
            result.logits,
            result.probabilities,
            strict=True,
        )
    )
    return (
        "<table><thead><tr><th>Choice</th><th>Raw logit</th>"
        f"<th>Temperature probability</th></tr></thead><tbody>{rows}</tbody></table>"
    )


def image_attribution_overlay(
    result: AttributionResult,
    image_index: int,
) -> Image.Image | None:
    """Map row-major image-patch importances back onto the resized input image."""
    images = result.diagnostics.get("images", [])
    grids = result.diagnostics.get("image_grids", [])
    if image_index >= len(images):
        return None
    image_info = images[image_index]
    path = Path(str(image_info["path"]))
    if not path.is_file():
        return None
    grid = grids[image_index] if image_index < len(grids) else None
    width = int(grid["width"]) if grid else int(image_info["tokens"])
    height = int(grid["height"]) if grid else 1
    start = int(image_info["start"])
    end = int(image_info["end"])
    scores = np.asarray(result.importances[start:end], dtype=np.float32)
    if scores.size != width * height:
        raise ValueError(
            f"image {image_index + 1} has {scores.size} scores for a "
            f"{width}x{height} grid"
        )

    normalized = scores.reshape(height, width)
    maximum = max(float(normalized.max()), 1e-9)
    normalized = np.clip(normalized / maximum, 0.0, 1.0)
    alpha = np.round(normalized * 190.0).astype(np.uint8)
    overlay = np.zeros((height, width, 4), dtype=np.uint8)
    overlay[..., 0] = 202
    overlay[..., 1] = 32
    overlay[..., 2] = 32
    overlay[..., 3] = alpha

    target_size = (width * 32, height * 32)
    with Image.open(path) as opened:
        base = opened.convert("RGB").resize(target_size, Image.Resampling.LANCZOS)
    heat = Image.fromarray(overlay, mode="RGBA").resize(
        target_size,
        Image.Resampling.BILINEAR,
    )
    return Image.alpha_composite(base.convert("RGBA"), heat).convert("RGB")


def render_image_heatmaps(result: AttributionResult) -> str:
    images = result.diagnostics.get("images", [])
    if not images:
        return "<p>No image input.</p>"
    panels = []
    for image_index, image_info in enumerate(images):
        try:
            overlay = image_attribution_overlay(result, image_index)
        except (OSError, ValueError) as exc:
            panels.append(f"<p>{html.escape(str(exc))}</p>")
            continue
        if overlay is None:
            panels.append("<p>Image file is unavailable.</p>")
            continue
        buffer = io.BytesIO()
        overlay.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        grids = result.diagnostics.get("image_grids", [])
        grid = grids[image_index] if image_index < len(grids) else None
        grid_text = (
            f"{grid['width']} × {grid['height']} patches"
            if grid
            else f"{image_info['tokens']} patches"
        )
        panels.append(
            '<figure style="display:inline-block;width:min(100%,720px);'
            'margin:0 16px 20px 0;vertical-align:top">'
            f'<img src="data:image/png;base64,{encoded}" '
            'style="width:100%;border-radius:8px;border:1px solid #bbb" />'
            f"<figcaption><b>Image {image_index + 1}</b> — "
            f"{html.escape(grid_text)}<br>"
            "Linear patch importance: transparent = weak, red = strong"
            "</figcaption></figure>"
        )
    return (
        "<h4>Image attribution</h4>"
        "<p>Each tile is one visual patch. Scores are normalized linearly "
        "to the strongest patch in that image.</p>" + "".join(panels)
    )
