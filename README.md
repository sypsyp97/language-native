# Language-Native (`language-native`)

Reference implementation for **Language-Native Encoders**: orthogonal split representation
geometry (`HQ = [H_s | H_p]`) enabling bidirectional `N + M` zero-pair transfer across
unseen autoregressive LLMs (Transformers, Gated DeltaNet, Mamba-2, dual-stream looped MoE,
4-stream Hyper-Connections MoE with PMI calibration, explicit audio-delimiter
splicing into three native VLMs from two families, and interleaved 2D multi-image splicing) and zero-decoding
reverse synthesis (`Z-Image-Turbo` 1024px and from-scratch `DiT-DH-XL` latent diffusion),
plus mid-layer Bures-Wasserstein warm-started VLM SFT.

## Highlights

- **Zero-pair forward transfer:** Pure-SSL `DINOv3-L` reaches `95.0%` COCO groundedness on unseen cross-family `OLMo3-7B`; `OpenVision-2-L` reaches `99.3%` on `Qwen3.5-27B` (vision tower removed) and `94.7%` on 284B `DeepSeek-V4-Flash` (`#1` cross-family text-only at `K=64`); dual-stream `Inkling-2-Mini` reaches `95.0%` image and `91.7%` audio despite natively rejecting audio.
- **Audio-omni & multi-image transfer:** Zero-pair audio plugs into three native VLMs from two families (`Qwen3-VL-8B`, `Qwen3.5-27B`, `Molmo3-4B`: `+4.25 pp` VALOR-32K AVQA `p = 1.83e-4`; explicit `"\nAudio: "` delimiter unlocks `+8.28 pp` VALOR `=2` composition `p = 2.74e-6`). Interleaved 2D multi-image splicing lifts `DINOv3-L` BLINK Multi-Image by `+7.40 pp` PMI (`p = 5.52e-5`).
- **7T Human fMRI & Reverse Synthesis:** All `8/8` 7T fMRI subject × paradigm cells significant (`p = 0.385` JEPA vs MAE). Reverse transport steers frozen `Z-Image-Turbo` (`48/48` controls, `p ≤ 2.42e-7`) and from-scratch `DiT-DH-XL` (`gFID = 45.51`, `99.0–99.7%` SigLIP-2 win rate across 6 unseen frozen LLMs).
- **Native perception preserved:** `99.71–100.20%` ImageNet-1k LP across 6 aligned arms / 4 backbones, `+1.47–2.90 pp` half-dim `H_p` 20-NN gain, and matched `ViT-XL` pixel decoder `rFID 17.47` vs `17.49` stock (`ΔrFID = -0.02`).

## Installation

```bash
pip install -e ".[dev]"
# Optional extras:
pip install -e ".[reverse,vlm]"
```

## 10-Line Quickstart

```python
import torch
from language_native.core.geometry import fit_bures_wasserstein_map
from language_native.core.orthogonal_split import OrthogonalFrame

frame = OrthogonalFrame(dim=64)
feats = torch.randn(8, 16, 64)
rot = feats @ frame()
h_s, h_p = rot[..., :32], rot[..., 32:]  # orthogonal shared & private subspaces

# Fit closed-form pure-text Bures-Wasserstein bridge between two LLM layers
bw = fit_bures_wasserstein_map(torch.randn(64, 32), torch.randn(64, 32))
```

## CLI Entrypoints

| Script | Purpose |
|---|---|
| `scripts/train_encoder.py` | Orthogonal-split head (`EtaForcingHead`, ortho mode) trainer on precomputed `.safetensors` features with the published step objective (`x_enc`, `y_text`, optional `h_teacher`, `y_mask`, `paired_mask`) |
| `scripts/fit_text_bridge.py` | Closed-form pure-text `W_BW` bridge fitter (`.safetensors` IO + RFC-8259 summary) |
| `scripts/eval_zero_pair_forward.py` | Zero-pair bridge retrieval evaluator on held-out `.safetensors` pairs |
| `scripts/eval_reverse_synthesis.py` | Route 1 inverse transport into frozen diffusion conditioning tensors (`.safetensors` IO) |
| `scripts/fit_vlm_bw_warmstart.py` | Pure-text BW/Ridge warm-start initializer (`.safetensors` IO for `train_vlm_sft.py`) |
| `scripts/train_vlm_sft.py` | Multi-GPU LoRA + mid-layer connector VLM SFT (active GC, DDP sync, `.safetensors`/`.pt` warm-start) |
| `scripts/eval_blind_judge.py` | Multi-family blind semantic judge evaluator (strict `split=='sel'` guard) |
| `scripts/eval_human_calibration.py` | Double-blind human evaluation packet exporter & scorer (`--strata-json`) |

## Scope

- `scripts/eval_reverse_synthesis.py` writes diffusion conditioning tensors.
- Decoding these tensors into images needs your own diffusion pipeline.
- `scripts/fit_text_bridge.py` reads paired feature tensors.
- The caller aligns word ends across tokenizers before it builds these pairs.
- `scripts/train_encoder.py` trains the orthogonal-split head on precomputed features with the published step objective.
- `train_encoder.py` reads one caption per sample; the published vision run averaged two caption views per image.
- `train_encoder.py` updates only the head with full-batch AdamW.
- The published vision run also trained the top 4 encoder blocks. It used the Muon optimizer, a warmup-stable-decay schedule, gradient accumulation, and a paired fraction of 0.5.
- Self-supervised Stage-1 pretraining is not part of this package.
- fMRI adapters are not part of this package.
- The native-VLM audio splicing helpers build audio delimiters and insert positions.
- The caller integrates these helpers into the VLM forward pass.

## License

Code is released under Apache-2.0 (see `LICENSE`). Upstream pretrained backbones retain
their original licenses.
