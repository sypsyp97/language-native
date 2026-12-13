# Language-Native (`language-native` v3.0.0)

Reference implementation for **arXiv:2612.02712v3** (*Language as a First-Class Citizen in Multimodal Representation Learning*).

Language-Native converts the `N x M` multimodal connector problem into a bidirectional `N + M` interface. A learned special orthogonal rotation `Q = exp(0.5 * (A - A^T)) in SO(d)` partitions every encoder token into `H Q = [H_s | H_p]`, aligning the shared half `H_s` once to a frozen reference language hub while anchoring the private half `H_p` to the frozen teacher. A closed-form regularized CCA-whitened Bures-Wasserstein bridge (`W_BW`) fitted in under one minute on cached pure-text activations then connects any aligned encoder zero-pair to unseen frozen language models (`3B` to `284B`, including dense Transformers, Mamba-2+MoE, Gated DeltaNet hybrids, 4-stream Hyper-Connections MoE, and non-autoregressive flow or masked-diffusion models) and frozen `1024px` image generators without text decoding.

## Highlights (arXiv:2612.02712v3)

- **Unit-weighted (`1:1:1`) dual-subspace objective:** Trains across every modality with zero per-modality loss-weight tuning (`L = L_align + L_geom + L_ssl`), using pure in-batch negatives (`K_neg = 0`), shared smoothness floor `delta = 0.05`, canonical log-polar global + unbalanced Sinkhorn alignment (`tau_a = 0.5, tau_b = 2.0`), exact `fp64` Gaussian covariance KL (`dL_geom/dQ = 0`), and frame-detached private profile NLL (`dL_ssl/dQ = 0`). Verified over `219,440` blinded dual-judge evaluations (`GLM-5.3-Flash` + `DeepSeek-V4.1-Flash`, `0.0196%` extreme `0<->2` flips, plus single-item `b = 1` independence audit confirming `QWK = 0.930` vs batched `b = 25` for DeepSeek and `QWK = 0.891` vs batched `b = 50` for GLM, `0/200` extreme flips). At full `109.6k` zero-overlap COCO scale on `DINOv3-L/16`, removing `L_geom` alone (`1:0:1`) increases held-out covariance KL by `13.9x` (`0.0029 -> 0.0396`), raises intrinsic Riemannian manifold distortion by `1.37x-1.49x` across all four MSA v2 evaluations, and inflates shuffled false-positive grounding (`+1.33/+0.94 pp`, `p <= 0.0022`) at tied net specificity (`BW - SH`, `p >= 0.66`).
- **Two-step attribution across four core modalities:** On vision across six unseen LLMs (`GLM-5.3-Flash` exact match `=2`), replacing `6k`-sample passive ridge regression with our `109.6k`-sample log-polar + unbalanced Sinkhorn `L_align` objective on a frozen encoder (`k = 0`) captures most of the jump (`15.6% -> 34.7%` `OpenVision-2-L`, `10.4% -> 21.1%` pure-SSL `DINOv3-L`), while active top-`k = 4` adaptation adds steady visual refinements across all `6/6` LLMs (`2.41x / 2.19x` combined over raw passive, with zero-Qwen `Llama-3.2-3B L9` hub parity across the `5` strictly unseen non-homologous LLMs). Active `k = 4` adaptation becomes decisive on non-visual and noisy domains: Audio (`Dasheng-0.6B`, Clotho: `+5.7 pp` groundedness over `k = 0` on the primary hub, `6/6` LLMs positive), Video (`V-JEPA 2.1`, MSR-VTT: `+2.2 pp` over `k = 0`), and 7T human fMRI (`NSD`, 4 subjects x 2 cortical encoders: `24/24` cells significant at `p <= 9.6e-8` and `7.0x` exact match over a frozen `k = 0` learned head).
- **Same-scale `ViT-L` 2D Pareto dominance and intrinsic geometry:** Full `[H_s, H_p]` `DINOv3-L` (`k = 4`) wins `15/16` ProbeBench dense geometry comparisons (`SPair-71k` `56.77%`, `ADE20K` `53.54%`, `NYUv2 Depth` `0.3642 m` / `93.00%` `delta_1`, `NYUv2 Normals` `19.99 deg` in rotated coordinates and `19.41 deg` in `H_p`, where `C-RADIOv3-L` reaches `19.27 deg`) and `24/24` per-LLM zero-pair grounding cells against `C-RADIOv3-L`, `PE-Spatial-L/14`, `TIPSv2-L/14`, and `SigLIP-2-L/16`. Applying the exact inverse rotation `H = [H_s | H_p] Q^T` restores exact unmodified accuracy at frozen `k = 0` (`19.01 deg` normals, `0.3616 m` depth) and nearly halves the active `k = 4` normals gap to `19.54 deg` (`+0.53 deg` true drift) while matching unmodified depth (`0.3628 m / 93.06% delta_1`, `p = 0.444`). Intrinsic Manifold Similarity Analysis (MSA v2, `112,000` evaluations) measures `0.9891` patch similarity (`d_MSA = 0.0109`), `8/8` `H_p < H_s` dissociation wins, and `<= 4.91e-5` `k = 0` orthogonal invariance. COCO-2017 pixel reconstruction (256px, 5k val) matches or improves stock (`DINOv3-L` `rFID 9.02` vs `9.04`; `OpenVision-2-L` `11.55` vs `11.78`).
- **Frontier (`30B-284B`), hybrid `Qwen4-35B`, non-AR LMs, and generic pure-text bridges:** Transfers zero-pair to `Qwen3-32B` (`95.2% / 47.0%` GLM), `Nemotron-3-30B-A3B` (`87.8% / 29.3%`), `Llama-3.3-70B-FP8` (`87.7% / 39.2%` at `K = 64`), and `DeepSeek-V4-Flash` (`284B`, checkpoint `deepseek-ai/DeepSeek-V4-Flash-0731`, layer 14 of 43, 4-stream HC MoE: `94.0% / 44.7%` GLM, `93.7% / 41.7%` DS, `+7.07 pp` MMStar PMI). On `Qwen4-35B-A3B` (3:1 Gated DeltaNet / QSA + 4-stream GatedResidual), shallow injection (`L6` GDN / `L7` QSA) with native vision boundary delimiters reaches `87.0% / 35.5%` (`OV2-L`), and zero-pair `L15` audio-plugin splicing alongside native vision lifts `VALOR-32K` AVQA (`+5.27 pp` prior-debiased Audio-Visual vs shuffled / `+3.30 pp` vs video-only, `+8.01 pp` `L13` and `+9.95 pp` zero-Qwen `LL9` on the Audio subset) and joint captioning (`+10.0 pp` `=2` vs shuffled). Non-AR backbones (`FLUNG-8B` continuous flow at `L14` and `LLaDA-8B` masked diffusion at `L6`) reach `94.5%` groundedness, and generic non-visual `FineWeb` or `Wikipedia` pure-text bridges retain `95%-100%` groundedness.
- **Bidirectional zero-decoding `1024px` synthesis:** Reverse `W_BW` transport steers frozen `Z-Image-Turbo` (`9` distilled steps / `8` DiT NFE; `98.0%-99.4%` of caption-reference text lift and `98.4%-100.7%` of image lift across 6 LLMs, `48/48` sensory controls, `32/32` 4-subject 7T fMRI controls) and Black Forest Labs `FLUX.3 Image Klein` (`prompt_upsampler` disabled), revealing a clean depth dissociation: Route 2 shallow text-encoder splicing (`R2-L4`) leads `6/6` unseen text LLMs (`98.0%` text / `96.1%` image of caption reference), whereas Route 1 direct 8-slot DiT conditioning (`R1-8L`, bypassing the text encoder) wins `9/9` sensory settings unanimously (`53.0%` 9-setting text / `89.2%` 5-setting image).
- **Downstream VLM SFT (`K2-Horizon-3.7B`, `0M-200M` tokens):** At the `50M` token mark, drop-in `LN L0` (`[H_s, H_p]`) and `LLaVA-MLP` perform comparably (`49.92%` vs `50.15%` `VisMean`; `+14.07` vs `+13.54 pp` `Delta_vis`), whereas at the `200M` token budget `LN L0` achieves a substantially higher asymptotic net visual grounding ceiling (`52.23%` `VisMean`, `+17.60 pp` `Delta_vis`, `94.1%` visual share vs `+14.02 pp` `LLaVA-MLP` and `+9.91 pp` `LiT-MLP`) with lower language-prior drift.
- **5th-modality continuous time series (`Chronos-3-Base`, strict `text=None`):** Zero-Qwen `Chronos-3-Base` attains `71.9%` zero-pair 2-AFC across 6 LLMs (`18/18` cells `BW > SH`) while retaining `99.75%` M4 WQL (`0.0843` vs `0.0841`) and improving zero-shot FEV-Bench MASE by `-2.01%` (`0.9435`), with `H_p` beating `H_s` by `2.77x` WQL and `3.84x` MASE on M4.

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

bridge = fit_pure_text_bridge(torch.randn(128, 48), torch.randn(128, 32))
```

## Package Layout

- `language_native.core.schur_kl`: Unit-weighted (`1:1:1`) dual-subspace objective, canonical log-polar distance, variance-calibrated soft-min and unbalanced Sinkhorn InfoNCE, `fp64` Gaussian covariance KL, Schur coding-rate diagnostics, and private profile NLL.
- `language_native.core.geometry`: Closed-form regularized CCA-whitened Bures-Wasserstein bridge (`fit_bures_wasserstein_map`) and Proposition 1 attention-mass logit bias (`modality_attention_log_bias`, `build_mass_invariant_sdpa_mask`).
- `language_native.core.intrinsic_geometry`: `fp32/fp64` Manifold Similarity Analysis (`compute_tangent_basis`, `compute_msa_distance`, `compute_msa_over_manifold`).
- `language_native.reverse`: `Z-Image-Turbo` (`zimage_turbo.py`) and `FLUX.3 Image Klein` (`flux3_klein.py`, Route 1 direct 8-layer DiT projection and Route 2 L4/L12 text-encoder splicing).
- `language_native.splicing`: Mid-layer splicing across dense Transformers (`transformers_hf.py`), Mamba-2 hybrids (`mamba2_hybrid.py`), Gated DeltaNet hybrids (`gated_deltanet.py`), `Qwen4-35B-A3B` (`qwen4_hybrid.py`, native vision boundary delimiters + Track B audio plugin), 4-stream Hyper-Connections (`hyper_connections.py`), sharded frontier models (`sharded_frontier.py`), non-AR `FLUNG-8B` / `LLaDA-8B` (`non_ar.py`), and native-VLM audio omni (`vlm_audio_omni.py`).
- `language_native.encoders`: Verified arXiv v3 registry (`registry.py`), split backbone loaders incl. direct `safetensors` `C-RADIOv3-L` (`loaders.py`), and numerical-only `SplitChronos3Adapter` (`chronos3_ts.py`, fail-closed `text=None`).
- `language_native.vlm_sft`: `LN L0` VLM SFT runtime, pooling, stitching, and matched/blind `Delta_vis` evaluation metrics (`metrics.py`).

## CLI Entrypoints

| Script | Purpose |
|---|---|
| `scripts/train_encoder.py` | Orthogonal-split head (`EtaForcingHead`, ortho mode) trainer on `.safetensors` features with the v3 unit-weighted (`1:1:1`) objective |
| `scripts/fit_text_bridge.py` | Closed-form pure-text `W_BW` bridge fitter (`.safetensors` IO + RFC-8259 summary) |
| `scripts/eval_zero_pair_forward.py` | Zero-pair bridge retrieval evaluator on held-out `.safetensors` pairs |
| `scripts/eval_reverse_synthesis.py` | Zero-decoding inverse transport CLI for `Z-Image-Turbo` and `FLUX.3 Image Klein` (`--generator`, `--route`) |
| `scripts/train_vlm_sft.py` | Multi-GPU LoRA + `LN L0` visual connector VLM SFT trainer |
| `scripts/eval_blind_judge.py` | Calibrated blind dual-judge (`GLM-5.3-Flash` + `DeepSeek-V4.1-Flash`, Appendix C rubric, strict `split=='sel'` guard) |
| `scripts/eval_human_calibration.py` | Double-blind human evaluation packet exporter and dual-judge calibration scorer |

## Scope

- `scripts/eval_reverse_synthesis.py` writes diffusion conditioning tensors; decoding those tensors into `1024px` images requires loading the target `Z-Image-Turbo` or `FLUX.3 Image Klein` pipeline (`prompt_upsampler` disabled). For FLUX.3 Route 2 (`r2_splice`), pass the loaded `Qwen3-VL` text encoder to `transport_flux3_route2_splice`.
- `scripts/fit_text_bridge.py` reads aligned pure-text feature tensors; callers align word ends across distinct tokenizers before fitting.
- `scripts/train_encoder.py` updates the orthogonal-split head on precomputed features with full-batch AdamW under the v3 unit-weighted (`1:1:1`) objective; full Stage-2 alignment also unfreezes the top `k = 4` encoder blocks with Muon, a warmup-stable-decay schedule, and gradient accumulation.
- Stage-1 self-supervised encoder pretraining and raw 7T fMRI voxel preprocessing are outside this package.
- Native-VLM audio-plugin and Qwen4 boundary-delimiter helpers construct token sequences, masks, and splice positions that the caller passes into the model forward pass.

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

Code is released under Apache-2.0 (see `LICENSE`). Upstream pretrained backbones retain their original licenses.
