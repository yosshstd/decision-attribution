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

## Generated outputs

- `outputs/centered-active-energy-noul.json`
- `outputs/centered-active-energy-5choice.json`
- `outputs/centered-active-energy-score.json`
- `examples/centered-active-energy-noul.html`
- `examples/centered-active-energy-5choice.html`
- `examples/centered-active-energy-score.html`
