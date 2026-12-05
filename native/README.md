# Native llama-tq attribution runtime

The GGUF path extends the pinned llama-tq fork
`f572e7348edafba2df338a50e3fd8403b8855d4b` with:

- an F32 input-embedding activation leaf;
- active Decider Readout row selection;
- mtmd Vision Projector integration and M-RoPE media positions;
- centered squared readout energy as a ggml loss;
- a single `ggml_build_backward_expand()` graph;
- optional Shallow VJP that stops Backward at an intermediate transformer layer;
- optional Balanced Forward-only Attention-Value Saliency without a Backward graph;
- an Embedding Gradient readback API;
- the `llama-attribution` CLI and persistent stdio mode.

The Q4_K_M backbone remains frozen. Gated DeltaNet, full attention, MLP,
RMSNorm, convolution, and recurrent operations use their existing
llama-tq backward implementations.

Text tokens use the GGUF embedding table. Image patches come from the F16
Vision Projector and replace their `<|image_pad|>` rows in the same F32 input
matrix. The VJP terminates at these projected image embeddings; pixels and the
Vision Encoder are not differentiated.

The application default is `LLAMA_ATTRIBUTION_GRAD_LAYER=24`. In this mode
the full Forward runs normally while Backward stops at `l_out-24`. The
per-position gradient is combined with the original token embedding.
`LLAMA_ATTRIBUTION_GRAD_LAYER=-1` or an unset value selects the original
input-embedding VJP.

## Reproducible build

```bash
scripts/build_native.sh cpu
scripts/build_native.sh cuda
```

The script clones llama-tq into `$DECISION_ATTRIBUTION_HOME/llama-tq` when it is absent,
checks out the pinned commit, and applies
`native/llama-tq-attribution.patch`.

Environment overrides:

```text
LLAMA_TQ_DIR       llama-tq checkout
LLAMA_TQ_BUILD_DIR build directory
CUDA_HOME          CUDA toolkit root
CUDA_HOST_CXX      GCC/G++ host compiler for CUDA
```

The CPU build disables llama-tq's extra repacked weight buffer because that
buffer does not report support for quantized `OUT_PROD`, which is needed for
the Embedding VJP.

The GPU build keeps the expanded vocabulary Output Matrix in host memory and
copies only the active Decider rows to the device for each graph. The model
uses its normal Token-ID embedding path plus a zero-valued F32 gradient leaf,
which preserves the original Forward activations exactly.

Shallow VJP materially reduces Backward activation memory and compute time.
It is approximate because lower transformer layers are no longer traversed
by the Gradient. The selected layer is reported as
`gradient_sink_layer` by the Python runtime.

With `LLAMA_ATTRIBUTION_FORWARD_PROXY=1`, the runtime retains `Q`, `K`, and `V`
from the last four Full Attention layers. It aggregates marker attention and
Value norms independently with recency weighting, scales both by the input
embedding norm, and combines their min-max-normalized values. The default
fusion is `attention^0.53 * value^0.47`. No Backward graph is built or
executed.

`LLAMA_ATTRIBUTION_PROXY_COMPONENT=attention`, `value`, or `balanced` selects
the diagnostic component; `attn_value`, `centered`, and
`centered_embedding` provide the Forward-only comparison modes. `balanced` is
the default. The centered mode computes the exact derivative norm of each
marker-query attention output with respect to its logits:

```text
O_h = sum_j A_hj V_hj
S_i = sqrt(mean_h(A_hi^2 * ||V_hi - O_h||^2))
```

`centered_rank_blend` combines that score with a parameter-free rank-contrast
term. For every layer/head, token scores are converted to ranks within the
sequence. A token's peak rank minus its median rank measures selective
activation rather than common-mode activation across all heads and layers.
The final score is the geometric mean of centered sensitivity and this rank
contrast. It uses the same Forward and QKV readback.

No punctuation, symbol, stop-token, or other lexical filtering is performed.
This mode is an ultra-fast information-routing proxy, not a causal Gradient
attribution.

## Direct test

```bash
llama-attribution \
  -m model.gguf \
  --mmproj mmproj.gguf \
  --max-length 2048 \
  -ngl 0 \
  --prompt prompt.txt \
  --image image.png \
  --rows readout-vocab-rows.txt \
  --output-on-cpu
```

`prompt.txt` must contain one `<__media__>` marker per image. The marker is
replaced by `<|vision_start|>`, the image patch embeddings, and
`<|vision_end|>`.

The output is JSON:

```json
{
  "token_ids": [248045, 8678, "..."],
  "image_starts": [41],
  "image_token_counts": [64],
  "image_nx": [8],
  "image_ny": [8],
  "logits": [9.6, 14.9],
  "importances": [0.1, 0.2],
  "loss": 7.0,
  "elapsed_ms": 24000.0
}
```

## Limitations

- The graph must fit in one non-causal physical batch.
- The embedding leaf is F32; frozen backbone weights retain their GGUF
  quantization.
- The implementation is Qwen3.5/Decider-specific.
- CPU backward works with raw Q4_K weights but is substantially slower than
  CUDA.
