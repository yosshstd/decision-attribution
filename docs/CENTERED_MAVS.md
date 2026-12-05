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

## Centered–Rank Contrast

Centered sensitivity suppresses exact value-norm bias but still emphasizes
punctuation whose Value differs from the weighted output. To separate broad
common-mode activation from selective activation, the implementation converts
each Layer×Head centered score into a rank within the sequence.

For token `i`:

```text
rank_units_i = { percentile_rank(u_i,l,h) for all l,h }

rank_contrast_i =
    max(rank_units_i) - median(rank_units_i)

final_i = sqrt(centered_i * rank_contrast_i)
```

This is a parameter-free geometric mean. It combines absolute centered
sensitivity with evidence that the token is exceptional only in selected
heads or layers, rather than broadly high across all of them. It uses no
Backward, VJP, calibration table, token text, language rule, or punctuation
dictionary.

| Method | Semantic AUC | Top-5 semantic precision | Punctuation/space mass | Punctuation/space Top-1 |
|---|---:|---:|---:|---:|
| **Centered–Rank Contrast** | **0.763** | **0.74** | **13.8%** | **10%** |
| Centered Value | 0.778 | 0.76 | 21.5% | 40% |
| Rank contrast alone | 0.375 | 0.36 | 9.5% | 10% |

The hybrid meets the semantic and punctuation-mass targets on this small
10-case audit. The average number of punctuation/space tokens among the top
five remains `0.8/5` (16%), so the separate Top-5 punctuation target is not
fully met. GPU latency could not be rerun because the model reload hit a
host-side CUDA OOM; the Forward count and VJP count are unchanged.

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
- `centered_rank_blend`

The Token baseline correction applies only to `balanced`. All methods still
use one Forward, zero VJPs, and zero Backward passes.
