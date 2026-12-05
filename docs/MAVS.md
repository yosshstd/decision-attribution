# Balanced MAVS

## Problem

The original Forward MAVS score was formed inside each Full Attention layer
as:

```text
attention(marker, token, head) * ||value(token, head)||2
```

The layer scores were normalized, combined with recency weights, and scaled
by the token Embedding norm. In the diagnostic suite, sentence punctuation
frequently ranked first even though the score did not explicitly treat
punctuation as content.

## Diagnostic evidence

The diagnostic used 10 manually authored text cases. It did not remove or
replace any token. "Punctuation" means tokens whose text is entirely Unicode
punctuation, whitespace, or symbols; this classification was used only after
inference to measure the result.

| Mode | Semantic AUC | Top-5 precision | State mass on punctuation | Top-1 punctuation cases |
|---|---:|---:|---:|---:|
| Original MAVS | 0.757 | 0.74 | 30.6% | 9/10 |
| Balanced MAVS | 0.736 | 0.64 | 21.5% | 4/10 |
| Attention only | 0.728 | 0.72 | 32.8% | 10/10 |
| Value only | 0.575 | 0.36 | 13.3% | 2/10 |
| Layer 24 Shallow VJP | 0.718 | 0.68 | 21.0% | 6/10 |
| Full VJP | 0.759 | 0.66 | 9.2% | 0/10 |

Attention alone reproduced the punctuation bias even more strongly. Value
alone reduced it but lost much of the semantic ranking. The original
multiplicative fusion was therefore the cause: a punctuation token could
combine relatively high Marker routing with a large Value norm, and the
product amplified both signals.

## Revised score

Balanced MAVS aggregates routing and Value content separately over the last
four Full Attention layers:

```text
routing_i = sum_l 2^(l-L) mean_h attention_l(marker, i, h)
content_i = sum_l 2^(l-L) mean_h ||value_l(i, h)||2
```

Each component is scaled by the input Embedding norm and independently mapped
to `[0, 1]` with min-max normalization:

```text
a_i = minmax(routing_i * ||embedding_i||2)
c_i = minmax(content_i * ||embedding_i||2)
score_i = a_i^0.53 * c_i^0.47
```

The component normalization prevents the unbounded attention distribution or
Value scale from taking over the product. The exponents keep a modest routing
preference while giving Value content a near-equal role.

No token text is inspected by this calculation. Punctuation, symbols,
whitespace, and stop tokens are scored by the same path as every other token.
No lexicon, Unicode category check, token-ID allowlist, or deletion is used.

## Performance

The calculation adds one readback of `Q`, `K`, and `V` for the last four Full
Attention layers. It does not build a Backward graph.

| Mode | Warm total | GPU compute | Backward/VJP | Ratio to ordinary inference |
|---|---:|---:|---:|---:|
| Ordinary inference | 56.7 ms | 29.8 ms | 0 | 1.00x |
| Balanced Forward MAVS | 62.7 ms | 29.9 ms | 0 | 1.105x |
| Layer 24 Shallow VJP | 168.4 ms | 109.0 ms | 1 | 2.97x |
| Full VJP | 287.5 ms | 219.9 ms | 1 | 5.07x |

The fixed input benchmark uses a warmed runtime. Across the 10 cases,
Balanced MAVS averaged 76.9 ms versus 68.6 ms for ordinary inference
(1.122x). Prediction and probability matched ordinary inference and Full VJP
exactly.

## Interpretation and limits

Balanced MAVS is a Forward-only information-routing proxy. It captures the
Attention values delivered to the Decision Marker, but it is not a causal
Gradient attribution. The AUC and punctuation figures come from a small,
manually authored diagnostic suite and should not be treated as a general
benchmark.

`LLAMA_ATTRIBUTION_PROXY_COMPONENT=attention` and `value` are available for
diagnostics. The default is `balanced`.
