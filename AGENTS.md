# Project rules

## Fixed inference model

- Use `fxoz/pplx-decider-flash-v1.3` **Q4_K_M** for all attribution,
  benchmarking, Web UI, CLI, image, and regression work:
  `pplx-decider-flash-v1.3-Q4_K_M.gguf`.
- Do not replace it with MACaQ, IQ4_XS, NF4, or another quantization unless
  the user explicitly changes this rule.
- Keep `paths.py`, scripts, documentation, and Web UI defaults aligned with
  Q4_K_M.
- Run inference on CUDA for user-facing measurements and the Web UI. CPU is a
  diagnostic fallback only and must be identified as CPU when reported.
- A transient CUDA allocation failure is not evidence that Q4_K_M is
  incompatible. Recheck available VRAM and restore the normal CUDA path.

## Attribution runtime

- The native runtime is llama.cpp-compatible llama-tq.
- Forward MAVS must remain one Forward with zero VJPs and zero Backward
  passes.
- Do not claim GPU latency from CPU timings.
