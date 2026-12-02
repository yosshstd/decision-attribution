# Implementation status

## Final implementation

- [x] Active Readout row extraction
- [x] Mean-centered logits
- [x] Squared L2 energy objective
- [x] Gradient x Input L2 token importance
- [x] One Forward
- [x] One VJP
- [x] No random projection
- [x] No extra metrics
- [x] No choice-specific matrices
- [x] Noul, Choice, and Score support
- [x] Single-color State heatmap
- [x] Default maximum length 2048
- [x] No perturbation-based faithfulness evaluation
- [x] F16 Vision Projector through native mtmd
- [x] Official image-first Protocol placement
- [x] Image patch embeddings in the F32 VJP input
- [x] M-RoPE positions for multimodal sequences
- [x] CLI and UI image upload support
- [x] Portable environment-variable paths
- [x] Pinned, checksum-verified asset manifest
- [x] PyTorch-free base dependency set
- [x] Google Colab notebook and one-click badge
- [x] Optional Google Drive cache for model assets and native builds

## Contract

```json
{
  "method": "centered-active-readout-energy",
  "importance_metric": "centered_active_readout_energy",
  "forward_counts": {
    "backbone_forwards": 1,
    "vjp_count": 1,
    "backward_passes": 1
  }
}
```

## Verification

- Noul: 79 tokens, 2 active Readout rows
- 5-choice: 127 tokens, 5 active Readout rows
- Both use exactly one VJP
- Peak VRAM below 3.8 GiB
- Official image validation sequence: 144 tokens, including 64 image patches
