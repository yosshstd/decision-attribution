from types import SimpleNamespace

from decision_attribution import gguf_runtime
from decision_attribution.gguf_protocol import EncodedRequest, TokenRecord
from decision_attribution.gguf_runtime import GGUFDeciderRuntime
from decision_attribution.mavs import load_mavs_baseline


def test_forward_runtime_applies_token_baseline(monkeypatch) -> None:
    tokens = (
        TokenRecord(1710, "token", "。", "state", "state", 0, 1, False),
        TokenRecord(999999, "token", "内容", "state", "state", 1, 3, False),
    )
    encoded = EncodedRequest(
        input_ids=[1710, 999999],
        marker_index=1,
        tokens=tokens,
        choices=("false", "true"),
        readout_rows=(1, 2),
        temperature=1.0,
        choice_descriptions=("No", "Yes"),
    )
    native = SimpleNamespace(
        pid=1,
        request=lambda **_kwargs: {
            "logits": [0.0, 1.0],
            "importances": [1.0, 1.0],
            "elapsed_ms": 1.0,
            "timings": {},
            "loss": 0.0,
        },
    )
    runtime = GGUFDeciderRuntime.__new__(GGUFDeciderRuntime)
    runtime.protocol = SimpleNamespace(encode=lambda **_kwargs: encoded)
    runtime.native = native
    runtime.max_length = 2048
    runtime.mmproj = None
    runtime.grad_layer = None
    runtime.forward_proxy = True
    runtime.forward_method = "balanced"
    runtime.mavs_baseline = load_mavs_baseline()
    runtime._baseline_device_vram_mb = 0.0
    monkeypatch.setattr(gguf_runtime, "_process_vram_mb", lambda _pid: 0.0)
    monkeypatch.setattr(gguf_runtime, "_device_vram_used_mb", lambda: 0.0)

    result = runtime.explain(
        state="。内容",
        question={
            "type": "noul",
            "instructions": "判断しますか？",
            "criteria": {"false": "いいえ", "true": "はい"},
        },
    )

    assert result.importances[0] < result.importances[1]
    assert result.method == "gguf-forward-baseline-balanced-saliency"
    assert result.diagnostics["mavs_baseline_correction"]["matched_tokens"] == 1


def test_centered_forward_runtime_skips_token_baseline(monkeypatch) -> None:
    tokens = (TokenRecord(1710, "token", "。", "state", "state", 0, 1, False),)
    encoded = EncodedRequest(
        input_ids=[1710],
        marker_index=0,
        tokens=tokens,
        choices=("false", "true"),
        readout_rows=(1, 2),
        temperature=1.0,
        choice_descriptions=("No", "Yes"),
    )
    native = SimpleNamespace(
        pid=1,
        request=lambda **_kwargs: {
            "logits": [0.0, 1.0],
            "importances": [1.0],
            "elapsed_ms": 1.0,
            "timings": {},
            "loss": 0.0,
        },
    )
    runtime = GGUFDeciderRuntime.__new__(GGUFDeciderRuntime)
    runtime.protocol = SimpleNamespace(encode=lambda **_kwargs: encoded)
    runtime.native = native
    runtime.max_length = 2048
    runtime.mmproj = None
    runtime.grad_layer = None
    runtime.forward_proxy = True
    runtime.forward_method = "centered"
    runtime.mavs_baseline = None
    runtime._baseline_device_vram_mb = 0.0
    monkeypatch.setattr(gguf_runtime, "_process_vram_mb", lambda _pid: 0.0)
    monkeypatch.setattr(gguf_runtime, "_device_vram_used_mb", lambda: 0.0)

    result = runtime.explain(
        state="。",
        question={
            "type": "noul",
            "instructions": "判断しますか？",
            "criteria": {"false": "いいえ", "true": "はい"},
        },
    )

    assert result.importances == [1.0]
    assert result.method == "gguf-forward-centered-value-saliency"
    assert result.diagnostics["mavs_baseline_correction"] is None
    assert result.diagnostics["forward_method"] == "centered"
