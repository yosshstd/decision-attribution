# Centered Active Readout Energy results

Environment: RTX 3060 Ti 8GB, Python 3.13.16, Torch 2.14.0+cu126,
Transformers 5.17.0, bitsandbytes 0.50.2.

No token deletion or perturbation evaluation was run.

## Noul

| Item | Result |
|---|---:|
| Tokens | 79 |
| Active Readout rows | 2 |
| Forward | 1 |
| VJP | 1 |
| Latency | 2.673 sec cold |
| Peak VRAM | 3479 MiB |
| P(true) | 0.985633 |

State top five:

```text
番, 本, 削除, さんは, DB
```

## 5-choice

| Item | Result |
|---|---:|
| Tokens | 127 |
| Active Readout rows | 5 |
| Forward | 1 |
| VJP | 1 |
| Latency | 1.261 sec |
| Peak VRAM | 3765 MiB |

State top five:

```text
承認, ずに, を得, 番, 管理者
```

Prediction: `unauthorized`, probability `0.965987`.

## Score 4-level

| Item | Result |
|---|---:|
| Tokens | 90 |
| Active Readout rows | 4 |
| Forward | 1 |
| VJP | 1 |
| Latency | 1.218 sec |
| Peak VRAM | 3549 MiB |
| Prediction | `3` |
| Probability | 0.877011 |

## Image validation

Official public fixture: green top, blue bottom.

| Question | Tokens | Image patches | Choice | Probability | Official |
|---|---:|---:|---|---:|---:|
| TOP half color | 144 | 64 | green | 0.998613 | 0.998780 |
| BOTTOM half color | 144 | 64 | blue | 0.999024 | 0.999017 |

GPU latency includes mtmd image preprocessing, Vision encoding, the full model
Forward, and one embedding VJP. Model and Projector loading are excluded.

## Balanced Forward MAVS

Forward MAVS originally multiplied marker attention by Value norm before
normalizing each layer. A one-character punctuation token could therefore
combine a large attention weight with a large Value norm. In the 10-case
audit, punctuation occupied 30.6% of State importance and was the top token
in 9 cases.

Balanced MAVS aggregates attention and Value norm independently, applies the
input embedding norm to each component, normalizes each component, and then
combines them. It does not inspect or filter punctuation, symbols, or stop
tokens.

| Mode | Semantic AUC | Top-5 precision | Punctuation/space mass | Punctuation/space Top-1 |
|---|---:|---:|---:|---:|
| Original MAVS | 0.757 | 0.74 | 30.6% | 9/10 |
| Balanced MAVS | 0.736 | 0.64 | 21.5% | 4/10 |
| **Balanced MAVS + token baseline** | **0.734** | **0.62** | **12.6%** | **0/10** |
| Attention only | 0.728 | 0.72 | 32.8% | 10/10 |
| Value only | 0.575 | — | 13.3% | 2/10 |
| Layer 24 Shallow VJP | 0.718 | 0.68 | 21.0% | 6/10 |
| Full VJP | 0.759 | 0.66 | 9.2% | 0/10 |

On one warmed 79-token input, Balanced MAVS took 62.7 ms versus 56.7 ms for
ordinary inference (1.105x). The token table correction runs on the Python
side and does not add a Forward or Backward pass. Across the 10 cases it
averaged 76.9 ms versus 68.6 ms (1.122x). Prediction and probability matched
ordinary inference and Full VJP exactly. These are small manually authored
cases and are intended as a diagnostic audit, not a general benchmark.

## Generated outputs

- `outputs/centered-active-energy-noul.json`
- `outputs/centered-active-energy-5choice.json`
- `outputs/centered-active-energy-score.json`
- `examples/centered-active-energy-noul.html`
- `examples/centered-active-energy-5choice.html`
- `examples/centered-active-energy-score.html`
