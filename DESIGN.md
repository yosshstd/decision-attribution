# Centered Active Readout Energy design

## Objective

Assign one non-negative importance score to every input token using one Decider
Forward and one VJP.

## Formula

```text
z = active Readout logits
z_tilde = z - mean(z)
L = 0.5 * sum(z_tilde^2)
gradient[i] = dL / d embedding[i]
importance[i] = ||gradient[i] * embedding[i]||2
```

The mean operation removes the common shift that does not change a Softmax
decision.

## Default GGUF runtime

The default runtime uses the Q4_K_M GGUF and a patched llama-tq C++ build.
All backbone weights stay frozen. Token Embedding rows are dequantized to an
F32 activation input, which is the only trainable leaf. The Readout rows are
selected through the GGUF vocabulary mapping in `decision_config.json`.

With images, the F16 Vision Projector is loaded through mtmd. Its image patch
embeddings overwrite the corresponding image-token rows in the same F32 input.
M-RoPE positions produced by mtmd are passed to the Qwen3.5 graph. Gradient x
Input is therefore available for text tokens, image patches, and special
tokens from the same Forward and VJP.

The graph contains:

```text
embedding activation
  -> Qwen3.5 layers
  -> marker hidden state
  -> active Readout logits
  -> centered squared energy
  -> one embedding VJP
```

No Python process imports PyTorch or Transformers in this path.

## Legacy NF4 runtime

The existing PyTorch NF4 path remains available with `--backend nf4`. It uses
the same formula and is retained for comparison.

## Result

The output has exactly one score vector of length `N`. No Choice matrix,
signed attribution, random projection, or extra metric is retained.

## Visualization

State-only is the default view. Color intensity is the token score divided by
the maximum visible score. It is linear and uses one white-to-red hue.

## Limits

- The method measures local sensitivity of centered Readout magnitude.
- Direction-only effects at constant norm may be missed.
- If all active logits are equal, centered energy and importance are zero.
- This is not a finite-width causal guarantee.
- Vision gradients stop at the projected image-token embeddings. The image
  pixels and Vision Encoder are not differentiated.
