# Centered Value MAVS

## Definition

For each selected Full Attention layer and head, the marker Query produces an
attention distribution `A` over the input tokens. The corresponding Value
output is:

```text
O_h = sum_j A_hj V_hj
```

Centered Value MAVS scores token `i` by the local sensitivity of `O_h` to its
attention logit:

```text
S_i = sqrt(mean_h(A_hi^2 * ||V_hi - O_h||^2))
```

This follows from:

```text
dO / dz_i = A_i (V_i - O)
```

A finite-difference check on random data matched this expression with a
maximum absolute error below `1e-10`.

The implementation uses only the marker Query associated with the Decider
Readout. Q, K, and V are already read back for Forward MAVS, so no Backward,
VJP, training data, token dictionary, or precomputed per-token table is used.

## Comparison

The same self-authored 10-case audit and the last four Full Attention layers
were used. Inference was run on CPU because the development GPU could not
reload the model due to a host-side `cudaMalloc` OOM. Latency is therefore not
reported as a GPU result.

| Method | Semantic AUC | Top-5 semantic precision | Punctuation/space mass | Punctuation/space Top-1 |
|---|---:|---:|---:|---:|
| Balanced MAVS | 0.736 | 0.64 | 21.4% | 40% |
| `A * ||V||` | 0.761 | 0.78 | 30.3% | 70% |
| `A * ||V-O||` | **0.778** | 0.76 | 21.5% | 40% |
| `A * ||V-O|| * ||E||` | 0.765 | 0.72 | 21.7% | 40% |

Centered Value MAVS improves semantic ranking, but it does not solve the
punctuation bias. A punctuation token can still have a Value direction far
from the weighted output because it carries position, syntax, or attention
sink information.

Additional parameter-free experiments were weaker overall:

| Method | Semantic AUC | Top-5 semantic precision | Punctuation/space mass | Punctuation/space Top-1 |
|---|---:|---:|---:|---:|
| Contribution-centering | 0.711 | 0.72 | 14.5% | 40% |
| Relative centered distance | 0.759 | 0.70 | 23.6% | 60% |
| Centered cosine distance | 0.767 | 0.72 | 18.5% | 50% |
| Centered cosine + embedding | 0.756 | 0.72 | 18.8% | 20% |

The centered method is therefore available as an experimental Web UI and CLI
mode, but it is not the default replacement for Balanced MAVS.

## Selection

```bash
uv run decision-attribution explain --backend gguf --forward-proxy \
  --forward-method centered --raw-mavs ...
```

Available Forward methods:

- `balanced`
- `attn_value`
- `centered`
- `centered_embedding`

The Token baseline correction applies only to `balanced`. All methods still
use one Forward, zero VJPs, and zero Backward passes.
