# Language-Native (`language-native` v4.0.0)

Reference implementation for [**arXiv:2612.02712v4**](https://arxiv.org/abs/2612.02712v4), *Language as a First-Class Citizen in Multimodal Representation Learning* (Yipeng Sun and Andreas Maier).

The Platonic Representation Hypothesis posits that models trained on different modalities converge toward a shared model of reality. Post-hoc maps between frozen sensory encoders and language models succeed on clean images, but they underperform on audio and video and fail on brain recordings, because language-shared semantics are a small fraction of encoder variance. Language-Native representation learning optimizes this convergence as a training objective and maintains native perception.

A learned orthogonal rotation `Q = exp(0.5 * (A - A^T))` decomposes every encoder token into `H Q = [H_s | H_p]`. The shared subspace `H_s` is aligned to a frozen reference language model, and the private subspace `H_p` is anchored to the frozen encoder. Linear maps fitted on text only then connect `H_s` to other language models and to image generators, without paired multimodal data.

## Results in the paper (v4)

- Linear maps fitted on text connect the shared subspace to 13 language models (3B to 284B), including diffusion language models and a vision-language model, and to image generators.
- Across five modalities (vision, audio, video, 7T fMRI, time series), improvements over frozen encoders are largest where those encoders are weakest. On 7T fMRI, the share of grounded descriptions rises from 9.5% to 27.6%.
- Aligned `DINOv3-L` retains 99.6% of its dense correspondence accuracy.
- An aligned video encoder makes vision-language model tuning four times more token-efficient at equal visual improvement.

## What is new in v4.0.0

- **Loss weights and shared fraction.** `compute_unit_weighted_objective(..., loss_weights=(w_align, w_geom, w_ssl))` is the objective of the paper's 2x2 loss ablation (`1:1:1`, `1:0:1`, `1:1:0`, and `1:0:0` with all dimensions shared, where `H_p` is empty). In the paper, these weights apply while the top four encoder blocks are fine-tuned. `scripts/train_encoder.py --loss-weights A:G:S --shared-frac F` trains the rotation and the shared projection on precomputed features. There, only the alignment term has a gradient, so `A` must be greater than 0. The script records the weights in its summary. The defaults (`1:1:1`, `0.5`) give the same numbers as v3.0.0.
- **Equal-parameter residual MLP control.** `language_native.core.residual_mlp.ResidualTokenMLP` computes `h + W2 GELU(W1 LN(h))` with a zero-initialized `W2`. `param_matched_hidden(dim, target_params)` returns the hidden width that matches a parameter budget (for example, 18,458 for `dim = 768` and 28,353,024 parameters, the trainable count of the top four blocks plus the final LayerNorm of the 7T fMRI encoder).
- **GLM judge through the Devin CLI.** `scripts/eval_blind_judge.py --backend devin` runs GLM-5.3-Flash with the paper's rubric and batch size. The public backend makes up to six independent calls per batch, the extra calls only after a malformed reply. The paper's runs used one Devin session of up to six turns. The summary counts the calls in `n_devin_calls`. DeepSeek-V4.1-Flash keeps the HTTP backend.

## Installation

```bash
pip install -e ".[dev]"
# Optional extras:
pip install -e ".[reverse,vlm]"
```

## Quickstart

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
- `language_native.core.residual_mlp`: the equal-parameter residual token MLP control.
- `language_native.core.geometry`: the closed-form linear map fitted on text (`fit_bures_wasserstein_map`) and the attention-mass logit bias.
- `language_native.core.intrinsic_geometry`: Manifold Similarity Analysis.
- `language_native.reverse`: reverse transport into `Z-Image-Turbo` and `FLUX.3 Image Klein`.
- `language_native.splicing`: mid-layer injection into dense Transformers, Mamba-2 hybrids, Gated DeltaNet hybrids, `Qwen4-35B-A3B`, Hyper-Connections models, sharded frontier models, and the non-autoregressive `FLUNG-8B` and `LLaDA-8B`.
- `language_native.encoders`: the encoder registry, backbone loaders, and the `Chronos-3-Base` adapter (`text=None`).
- `language_native.vlm_sft`: vision-language model tuning with the aligned encoder and its evaluation metrics.

## Command-line tools

| Script | Purpose |
|---|---|
| `scripts/train_encoder.py` | Trains the rotation and the shared projection on precomputed features (`--loss-weights`, `--shared-frac`) |
| `scripts/fit_text_bridge.py` | Fits the closed-form linear map on text-only features |
| `scripts/eval_zero_pair_forward.py` | Evaluates zero-pair retrieval on held-out pairs |
| `scripts/eval_reverse_synthesis.py` | Writes conditioning tensors for `Z-Image-Turbo` and `FLUX.3 Image Klein` |
| `scripts/train_vlm_sft.py` | Vision-language model tuning with LoRA and the aligned encoder |
| `scripts/eval_blind_judge.py` | Blind judge with the rubric of Appendix C (`--backend http` or `--backend devin`) |
| `scripts/eval_human_calibration.py` | Exports blinded human rating packets and scores judge calibration |

## Scope

- `scripts/eval_reverse_synthesis.py` writes diffusion conditioning tensors. To decode them into 1024px images, load the target `Z-Image-Turbo` or `FLUX.3 Image Klein` pipeline.
- `scripts/fit_text_bridge.py` reads aligned text features. Callers align word ends across tokenizers before fitting.
- `scripts/train_encoder.py` trains on precomputed features with full-batch AdamW. Full alignment in the paper also fine-tunes the top four encoder blocks; that training loop is not part of this package.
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
