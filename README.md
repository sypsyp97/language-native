# Language as a First-Class Citizen in Multimodal Representation Learning

Reference implementation for [**arXiv:2612.02712**](https://arxiv.org/abs/2612.02712), *Language as a First-Class Citizen in Multimodal Representation Learning* (Yipeng Sun and Andreas Maier).

The Platonic Representation Hypothesis proposes that models trained on different modalities converge toward a shared representation of reality. Post-hoc maps between frozen sensory encoders and language models succeed on clean images. However, they underperform on audio and video and fail on brain recordings because language-shared semantics occupy a small fraction of encoder variance. Language-Native representation learning optimizes this convergence directly while preserving native perception.

A learned orthogonal rotation `Q = exp(0.5 * (A - A^T))` decomposes every encoder token into `H Q = [H_s | H_p]`. The shared subspace `H_s` is aligned to a frozen reference language model, and the private subspace `H_p` is anchored to the frozen encoder. Linear maps fitted on text only then connect `H_s` to other language models and to image generators, without paired multimodal data.

## Main results

- Linear maps fitted on text connect the shared subspace to 13 language models from 3B to 284B parameters, including diffusion and vision-language models, and to image generators.
- Across five modalities (vision, audio, video, 7T fMRI, time series), improvements over frozen encoders are largest where those encoders are weakest. On 7T fMRI, the share of grounded descriptions rises from 9.5% to 27.6%.
- Aligned `DINOv3-L` retains 99.6% of its dense correspondence accuracy.
- An aligned video encoder makes vision-language model tuning four times more token-efficient at equal visual improvement.

## Installation

```bash
pip install -e ".[dev]"
# Optional diffusers and accelerate dependencies for reverse image generation:
pip install -e ".[reverse]"
```

## Quickstart

Run [`examples/quickstart_zero_pair.py`](examples/quickstart_zero_pair.py) on CPU or use the Python API directly:

```python
import torch
from language_native.bridge.text_bridge import fit_pure_text_bridge
from language_native.core.orthogonal_split import OrthogonalFrame
from language_native.core.schur_kl import compute_unit_weighted_objective

frame = OrthogonalFrame(dim=64)
q = frame()
h_teacher = torch.randn(4, 8, 64)
h_student = (h_teacher + 0.05 * torch.randn_like(h_teacher)).requires_grad_(True)
h_s, h_p = (h_student @ q).split(32, dim=-1)

z_ref = torch.nn.Linear(32, 48)(h_s)
loss, metrics = compute_unit_weighted_objective(h_student, h_teacher, q, z_ref, torch.randn(4, 6, 48))
loss.backward()

text_map = fit_pure_text_bridge(torch.randn(128, 48), torch.randn(128, 32))
```

## Repository layout

- `language_native.core.schur_kl`: dual-subspace objective (alignment, covariance KL, and private-subspace anchor) with configurable loss weights.
- `language_native.core.orthogonal_split`: orthogonal rotation `Q`, forward decomposition, and inverse reconstruction `H = [H_s | H_p] Q^T`.
- `language_native.core.residual_mlp`: equal-parameter residual token MLP control (`h + W2 GELU(W1 LN(h))` with zero-initialized `W2`).
- `language_native.core.optimizers`: NorMuon with 5-step Polar Express orthogonalization, `build_ln_alignment_optimizer`, and WSD learning-rate schedule.
- `language_native.core.geometry`: closed-form text-only linear maps (`fit_bures_wasserstein_map`, `fit_ridge_loocv`, `fit_procrustes_map`), multi-stream attention-mass logit bias, retrieval metrics, `linear_cka`, `spherical_cka_star`, `spectral_effective_rank`, `covariance_condition_number`, `compute_2afc_and_delta_nll`, `calibrate_pope_log_odds`, and `clustered_sign_flip_pvalue`.
- `language_native.core.intrinsic_geometry`: Metric Similarity Analysis (`compute_msa_distance`, `compute_tangent_basis`).
- `language_native.reverse`: zero-decoding reverse transport into `Z-Image-Turbo` and `FLUX.3 Image Klein` via direct conditioning or mid-layer splicing.
- `language_native.splicing`: mid-layer injection for dense Transformers, Mamba-2 and Gated DeltaNet hybrids, `Qwen4-35B-A3B`, `DeepSeek-V4-Flash-0731`, `Inkling-2-Mini`, sharded frontier models, `FLUNG-8B`, `LLaDA-8B`, and prompt templates.
- `language_native.encoders`: encoder, language model, generator, and benchmark registry, split backbone loaders (`unfreeze_top_k=4`), and the `Chronos-3-Base` time-series adapter (`text=None`).
- `language_native.vlm_sft`: L=0 vision-language model tuning (`llava_mlp`, `lit_mlp`, `ln_l0` on `K2-Horizon-3.7B`) and matched/blind `Delta_vis` evaluation metrics.

## Command-line tools

| Script | Purpose |
|---|---|
| `scripts/train_encoder.py` | Trains the rotation and shared projection on precomputed features (`--loss-weights`, `--shared-frac`, `--optimizer`, `--schedule`; only the alignment loss updates these parameters) |
| `scripts/fit_text_bridge.py` | Fits a closed-form Bures-Wasserstein map on word-end-aligned text features (`--ridge-rel`, `--val-frac`, `--summary-json`) |
| `scripts/eval_zero_pair_forward.py` | Evaluates zero-pair retrieval on held-out feature pairs |
| `scripts/eval_reverse_synthesis.py` | Produces Route 1 conditioning tensors for `Z-Image-Turbo` and `FLUX.3 Image Klein` |
| `scripts/train_vlm_sft.py` | Runs L=0 LoRA and MLP vision-language model tuning on `K2-Horizon-3.7B` |
| `scripts/eval_blind_judge.py` | Grades anonymized predictions in a shared pool (`--backend http` or `--backend devin`) |
| `scripts/eval_human_calibration.py` | Exports blinded human rating packets and computes Krippendorff's alpha, Fleiss' kappa, QWK, and FN/FP calibration |

## Paper settings

| Experiment | Setting |
|---|---|
| 2x2 loss ablation | `compute_unit_weighted_objective(..., loss_weights=...)` with `(1, 1, 1)`, `(1, 0, 1)`, or `(1, 1, 0)` at `shared_dim = feature_dim // 2`, and `(1, 0, 0)` at `shared_dim = feature_dim` |
| Equal-parameter MLP control (7T fMRI) | `ResidualTokenMLP(768, param_matched_hidden(768, 28_353_024))` (`hidden = 18,458`) |
| DeepSeek-V4.1-Flash judge | `BLABLADOR_API_KEY=... python scripts/eval_blind_judge.py --backend http --api-url https://api.blablador.fz-juelich.de/v1/chat/completions --model deepseek-v4.1-flash-at-hzdr --reasoning-effort low --batch-size 25 --inputs ... --out-dir results/deepseek` |
| GLM-5.3-Flash judge | `python scripts/eval_blind_judge.py --backend devin --model glm-5-3-flash-low --batch-size 50 --devin-max-turns 6 --inputs ... --out-dir results/glm` |

Both judges grade the same randomized, anonymized pool of predictions for each target model. Sign in to the Devin CLI before running `--backend devin`. The backend makes up to six calls per batch on malformed replies and logs the total in `n_devin_calls`.

To run full encoder fine-tuning and loss ablations, train the top four encoder blocks and their output normalization layer jointly with `Q` using `compute_unit_weighted_objective` and the split adapters in `language_native.encoders`. Route 2 reverse splicing (`transport_zimage_route2_splice`, `transport_flux3_route2_splice`) takes the frozen generator text encoder (`Qwen3-4B` or `Qwen3-VL-4B`), and 1024px image decoding uses the full `Z-Image-Turbo` or `FLUX.3 Image Klein` pipeline.

## Citation

```bibtex
@article{sun2026languagenative,
  title         = {Language as a First-Class Citizen in Multimodal Representation Learning},
  author        = {Sun, Yipeng and Maier, Andreas},
  journal       = {arXiv preprint arXiv:2612.02712},
  year          = {2026},
  eprint        = {2612.02712},
  archivePrefix = {arXiv}
}
```

## License

Code is released under Apache-2.0 (see `LICENSE`). Upstream pretrained backbones keep their original licenses.
