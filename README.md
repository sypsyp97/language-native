# Language-Native (`language-native` v4.1.0)

Reference implementation for [**arXiv:2612.02712v4**](https://arxiv.org/abs/2612.02712v4), *Language as a First-Class Citizen in Multimodal Representation Learning* (Yipeng Sun and Andreas Maier).

The Platonic Representation Hypothesis posits that models trained on different modalities converge toward a shared model of reality. Post-hoc maps between frozen sensory encoders and language models succeed on clean images, but they underperform on audio and video and fail on brain recordings, because language-shared semantics are a small fraction of encoder variance. Language-Native representation learning optimizes this convergence as a training objective and maintains native perception.

A learned orthogonal rotation `Q = exp(0.5 * (A - A^T))` decomposes every encoder token into `H Q = [H_s | H_p]`. The shared subspace `H_s` is aligned to a frozen reference language model, and the private subspace `H_p` is anchored to the frozen encoder. Linear maps fitted on text only then connect `H_s` to other language models and to image generators, without paired multimodal data.

## Results in the paper (v4)

- Linear maps fitted on text connect the shared subspace to 13 language models (3B to 284B), including diffusion language models and a vision-language model, and to image generators.
- Across five modalities (vision, audio, video, 7T fMRI, time series), improvements over frozen encoders are largest where those encoders are weakest. On 7T fMRI, the share of grounded descriptions rises from 9.5% to 27.6%.
- Aligned `DINOv3-L` retains 99.6% of its dense correspondence accuracy.
- An aligned video encoder makes vision-language model tuning four times more token-efficient at equal visual improvement.

## What is new in v4.1.0

- **Full arXiv:2612.02712v4 alignment and cleanup.** Removed pre-v4 legacy modules (`lora_adapters`, `token_compression`, `perf`, `objectives`), non-v4 adapters (`ESM-C`, `I-JEPA`, `EAT`, `MedSigLIP`), unused `b2_kv` KV-injection paths, and non-v4 VLM SFT arms; renamed `SplitCRadioV4Encoder` to `SplitCRadioV3Encoder`; standardized split-encoder defaults to `unfreeze_top_k=4`; and updated `SOTA_LLMS`, `SOTA_ENCODERS`, and `SOTA_BENCHMARKS` (`Inkling-2-Mini`, `DeepSeek-V4-Flash-0731`, `K2-Horizon-3.7B`, `Nemotron-3-Nano-4B`, `Chronos-3-Base`, `Brain-JEPA`/`Brain-MAE`, and all v4 evaluation benchmarks).
- **Looped MoE, Z-Image Route 2, and multi-stream fusion.** Added `language_native.splicing.looped_moe` (`TwoStreamBWProjector`, `splice_dual_stream_loop_state`, `expand_loop_attention_mask` for `Inkling-2-Mini`), `language_native.splicing.prompts` (verbatim Appendix C prompts, prefills, and refusal detection), `transport_zimage_route2_splice` in `language_native.reverse.zimage_turbo`, `SplitChronos3Adapter.forward_student_and_teacher`, `OrthogonalFrame.inverse_rotate` / `EtaForcingHead.reconstruct_tokens`, and multi-stream non-contiguous `insert_positions` support in `build_mass_invariant_sdpa_mask`.
- **v4 metrics, optimizers, and calibration.** Added `linear_cka`, `spherical_cka_star` (unbiased HSIC + multi-caption reliability-corrected `CKA*`), `spectral_effective_rank`, `covariance_condition_number`, `compute_2afc_and_delta_nll`, `calibrate_pope_log_odds`, `clustered_sign_flip_pvalue`, and extended `eval_retrieval_metrics` in `language_native.core.geometry`; added `build_ln_alignment_optimizer` (NorMuon + 5-step Polar Express + WSD schedule) with `--optimizer {adamw,normuon}` and `--schedule {constant,wsd}` in `scripts/train_encoder.py`; added `--ridge-rel` and `bridge_fit` diagnostics in `scripts/fit_text_bridge.py`; added `baseline_blind_scores` in `compute_delta_vis_metrics`; and added `krippendorff_alpha`, per-rater/median judge calibration, and FN/FP rates in `scripts/eval_human_calibration.py`.

## Key v4.0.0 additions retained in v4.1.0

- **Loss weights and shared fraction.** `compute_unit_weighted_objective(..., loss_weights=(w_align, w_geom, w_ssl))` is the objective of the paper's 2x2 loss ablation (`1:1:1`, `1:0:1`, `1:1:0`, and `1:0:0` with all dimensions shared, where `H_p` is empty). In the paper, these weights apply while the top four encoder blocks are fine-tuned. `scripts/train_encoder.py --loss-weights A:G:S --shared-frac F` trains the rotation and the shared projection on precomputed features. There, only the alignment term has a gradient, so `A` must be greater than 0. The script records the weights in its summary. The defaults (`1:1:1`, `0.5`, `--optimizer adamw`) give the same numbers as v3.0.0.
- **Equal-parameter residual MLP control.** `language_native.core.residual_mlp.ResidualTokenMLP` computes `h + W2 GELU(W1 LN(h))` with a zero-initialized `W2`. `param_matched_hidden(dim, target_params)` returns the hidden width that matches a parameter budget (for example, 18,458 for `dim = 768` and 28,353,024 parameters, the trainable count of the top four blocks plus the final LayerNorm of the 7T fMRI encoder).
- **GLM judge through the Devin CLI.** `scripts/eval_blind_judge.py --backend devin` runs GLM-5.3-Flash with the paper's rubric and batch size. The public backend makes up to six independent calls per batch, the extra calls only after a malformed reply. The paper's runs used one Devin session of up to six turns. The summary counts the calls in `n_devin_calls`. DeepSeek-V4.1-Flash keeps the HTTP backend.

## Installation

```bash
pip install -e ".[dev]"
# Optional reverse-synthesis extra (diffusers + accelerate):
pip install -e ".[reverse]"
```

## Quickstart

Run the offline CPU quickstart script [`examples/quickstart_zero_pair.py`](examples/quickstart_zero_pair.py) or try the minimal snippet below:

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

## Paper settings

| Setting | Command |
|---|---|
| Loss weights of the 2x2 ablation | `compute_unit_weighted_objective(..., loss_weights=(1, 1, 1))`, `(1, 0, 1)`, `(1, 1, 0)`, and `(1, 0, 0)` with `shared_dim` equal to the feature dimension |
| Equal-parameter MLP control (7T fMRI) | `ResidualTokenMLP(768, param_matched_hidden(768, 28_353_024))` |
| DeepSeek-V4.1-Flash judge | `BLABLADOR_API_KEY=... python scripts/eval_blind_judge.py --backend http --api-url https://api.blablador.fz-juelich.de/v1/chat/completions --model deepseek-v4.1-flash-at-hzdr --reasoning-effort low --batch-size 25 --inputs ... --out-dir ...` |
| GLM-5.3-Flash judge | `python scripts/eval_blind_judge.py --backend devin --model glm-5-3-flash-low --batch-size 50 --devin-max-turns 6 --inputs ... --out-dir ...` |

Both judges rate the same items. Each run of `eval_blind_judge.py` puts all configurations that are compared for one target model into one randomized, anonymized pool.

## Package layout

- `language_native.core.schur_kl`: the dual-subspace objective (alignment, covariance KL, and private-subspace anchor) with configurable loss weights.
- `language_native.core.orthogonal_split`: Cayley/matrix-exp orthogonal frame `Q`, forward decomposition, and inverse reconstruction `H = [H_s | H_p] Q^T`.
- `language_native.core.residual_mlp`: the equal-parameter residual token MLP control.
- `language_native.core.optimizers`: NorMuon with 5-step Polar Express orthogonalization, `build_ln_alignment_optimizer`, and WSD learning-rate schedule.
- `language_native.core.geometry`: closed-form linear maps fitted on text (`fit_bures_wasserstein_map`, `fit_ridge_loocv`, `fit_procrustes_map`), multi-stream Proposition 1 attention-mass logit bias, retrieval metrics, `linear_cka`, `spherical_cka_star`, `spectral_effective_rank`, `covariance_condition_number`, `compute_2afc_and_delta_nll`, `calibrate_pope_log_odds`, and `clustered_sign_flip_pvalue`.
- `language_native.core.intrinsic_geometry`: Metric Similarity Analysis (`compute_msa_distance`, `compute_tangent_basis`).
- `language_native.reverse`: reverse transport into `Z-Image-Turbo` (Route 1 L35 direct & Route 2 L12 splice) and `FLUX.3 Image Klein` (Route 1 8-layer direct & Route 2 L4/L12 splice).
- `language_native.splicing`: mid-layer injection into dense Transformers, Mamba-2 hybrids, Gated DeltaNet hybrids, `Qwen4-35B-A3B`, Hyper-Connections models (`DeepSeek-V4-Flash-0731`), dual-stream looped MoE (`Inkling-2-Mini`), sharded frontier models, non-autoregressive `FLUNG-8B` and `LLaDA-8B`, and verbatim Appendix C prompt/prefill helpers (`splicing.prompts`).
- `language_native.encoders`: the verified encoder/LLM/generator/benchmark registry, split backbone loaders (`unfreeze_top_k=4`), and the `Chronos-3-Base` adapter (`text=None`, student/teacher forward).
- `language_native.vlm_sft`: L=0 vision-language model tuning (`llava_mlp`, `lit_mlp`, `ln_l0` on `K2-Horizon-3.7B`) and anti-shortcut `Delta_vis` / `true_visual_share` metrics.

## Command-line tools

| Script | Purpose |
|---|---|
| `scripts/train_encoder.py` | Trains the rotation and the shared projection on precomputed features (`--loss-weights`, `--shared-frac`, `--optimizer`, `--schedule`) |
| `scripts/fit_text_bridge.py` | Fits the closed-form linear map on text-only features (`--ridge-rel`, `--val-frac`, `--summary-json`) |
| `scripts/eval_zero_pair_forward.py` | Evaluates zero-pair retrieval on held-out pairs |
| `scripts/eval_reverse_synthesis.py` | Writes Route 1 diffusion conditioning tensors for `Z-Image-Turbo` and `FLUX.3 Image Klein` |
| `scripts/train_vlm_sft.py` | L=0 LoRA + MLP vision-language model tuning on `K2-Horizon-3.7B` |
| `scripts/eval_blind_judge.py` | Blind judge with the rubric of Appendix C (`--backend http` or `--backend devin`) |
| `scripts/eval_human_calibration.py` | Exports blinded human rating packets and scores multi-rater + dual-judge calibration (Krippendorff's alpha, Fleiss' kappa, QWK, FN/FP) |

## Scope

- `scripts/eval_reverse_synthesis.py` writes Route 1 diffusion conditioning tensors. To run Route 2 mid-layer splicing (`transport_zimage_route2_splice`, `transport_flux3_route2_splice`) or decode into 1024px images, load the target `Z-Image-Turbo` or `FLUX.3 Image Klein` pipeline from Python.
- `scripts/fit_text_bridge.py` reads aligned text features. Callers align word ends across tokenizers before fitting.
- `scripts/train_encoder.py` trains on precomputed features with full-batch AdamW or NorMuon. Full alignment in the paper also fine-tunes the top four encoder blocks; that training loop is not part of this package.
- Self-supervised encoder pretraining and raw 7T fMRI preprocessing are not part of this package.
- `--backend devin` needs the Devin CLI installed and signed in.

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
