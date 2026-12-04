"""vlm-sft: Unified 9-Arm VLM Stitching Connectors, Mid-Layer Out-of-Place Splice, Native LoRA & Chat Formatters.

Implements all frozen architectural contracts from `vlm_stitching_spec.md` (§1, §3):
  - All 10 stitching connectors (Arms 1-8 + 9a/9b):
      1. `llava_mlp`          : 2-layer GELU MLP @ L=0
      2. `vjepa_lm_spectral`  : FP32 parameter-free LN -> FP32 SpectralStats PCA whitening
                                (strictly FP32 even under .to(bfloat16)!) -> LN-GELU MLP +
                                learned (t, y, x) pos embed @ L=0
      3. `deepstack_l12`      : 3-strata {L8, L16, L24} mergers; primary @ L=12 + residual @ L=12,13
      4. `lit_mlp`            : 2-layer GELU MLP @ L=0 on LiT/SigLIP pre-aligned V-JEPA 2.1
      5. `ln_dual_l12_bw`     : OURS — `v_L12 = (h_s @ W_s^T + b_s) + alpha_p * MLP_p(LN(h_p))`
                                with closed-form pure-text BW warm-start `(W_s, b_s)` and
                                `MLP_p.fc2 = (0, 0), alpha_p = 1.0` (avoids dead 2nd-order saddle!)
      6. `perceiver_qformer`  : 2-layer CrossAttn + FFN resampler (144 img / 512 vid queries) @ L=0
      7. `flamingo_xattn`     : 6 zero-init tanh-gated cross-attention blocks after L[5,11,17,23,29,35]
      8. `ridge_warm_l12`     : Stock V-JEPA 2.1 closed-form ridge warm-start + zero-init residual @ L=12
      9. `ln_l0`              : Arm 9a — Language-Native V-JEPA 2.1 + 2-layer MLP @ L=0
     10. `ln_hs_only_l12`     : Arm 9b — Language-Native V-JEPA 2.1 + H_s BW-init branch ONLY @ L=12
  - Out-of-place `MidLayerVisualSpliceHook` (`forward_pre_hook` on `layers[L]`):
      * Zero in-place mutation (`torch.where` / out-of-place scatter) so `use_reentrant=False`
        gradient checkpointing + frozen `layers[0:L]` cleanly propagates gradients into visual
        connectors AND `layers[L..end]`.
      * KV-cache decode guard: splices ONLY during prefill (`seq_len > 1` and active mask);
        strict no-op during single-token autoregressive decode steps!
  - Native PyTorch FP32-master-weight `LoRALinear` (`r=32, alpha=64`, zero `peft` dependency).
  - Exact chat-template & thinking-tag formatters for `K2-Horizon-3.7B`, `Qwen3-4B`/`VL`, `Llama-3.2-3B`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

VLM_STITCH_ARMS: tuple[str, ...] = (
    "llava_mlp",
    "vjepa_lm_spectral",
    "deepstack_l12",
    "lit_mlp",
    "ln_dual_l12_bw",
    "perceiver_qformer",
    "flamingo_xattn",
    "ridge_warm_l12",
    "ln_l0",
    "ln_hs_only_l12",
)

MID_LAYER_ARMS: frozenset[str] = frozenset(
    {"deepstack_l12", "ln_dual_l12_bw", "ridge_warm_l12", "ln_hs_only_l12"}
)

DEFAULT_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

K2_PAD_TOKEN_ID = 1
K2_EOS_TOKEN_IDS: tuple[int, ...] = (1, 250019)


# ---------------------------------------------------------------------------
# 1. Closed-Form Pure-Text BW Warm-Start & Ridge Warm-Start + K2 RMS Balance
# ---------------------------------------------------------------------------


def fit_pure_text_bw_warmstart(
    src_512: Tensor,
    tgt_llm: Tensor,
    *,
    ridge_rel: float = 0.05,
) -> dict[str, Any]:
    """Closed-form linear Bures-Wasserstein map `(W_bw (D_llm, D_src), b_bw (D_llm,))` on pure text.

    Maps `src_512` (projected Qwen3-14B L13 text states in 512d H_s subspace) to `tgt_llm`
    (K2-Horizon / Qwen3 / Llama L12/L9 pre-norm hidden states) using ZERO multimodal pairs.
    """
    if src_512.ndim != 2 or tgt_llm.ndim != 2 or int(src_512.shape[0]) != int(tgt_llm.shape[0]):
        raise ValueError(f"Expected matching 2D matrices, got {tuple(src_512.shape)} vs {tuple(tgt_llm.shape)}")
    n = int(src_512.shape[0])
    if n < 8:
        raise ValueError(f"Need >= 8 pure-text samples for BW warm-start, got {n}")
    if not (math.isfinite(ridge_rel) and ridge_rel > 0.0):
        raise ValueError(f"ridge_rel must be finite > 0, got {ridge_rel!r}")

    x = src_512.detach().to(dtype=torch.float64)
    y = tgt_llm.detach().to(dtype=torch.float64)
    if not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(y).all()):
        raise FloatingPointError("Non-finite inputs in fit_pure_text_bw_warmstart")

    mx = x.mean(dim=0)
    my = y.mean(dim=0)
    xc = x - mx
    yc = y - my
    denom = float(max(1, n - 1))
    d_x, d_y = int(x.shape[1]), int(y.shape[1])

    cx = 0.5 * ((xc.T @ xc) / denom + ((xc.T @ xc) / denom).T)
    cy = 0.5 * ((yc.T @ yc) / denom + ((yc.T @ yc) / denom).T)
    cxy = (xc.T @ yc) / denom

    lx, qx = torch.linalg.eigh(cx)
    ly, qy = torch.linalg.eigh(cy)
    lx = lx.clamp_min(0.0)
    ly = ly.clamp_min(0.0)
    tau_x = float(ridge_rel) * max(float(lx.mean().item()), 1e-12)
    tau_y = float(ridge_rel) * max(float(ly.mean().item()), 1e-12)

    sx_inv_sqrt = (qx * (lx + tau_x).rsqrt().unsqueeze(0)) @ qx.T
    sy_inv_sqrt = (qy * (ly + tau_y).rsqrt().unsqueeze(0)) @ qy.T
    sy_sqrt = (qy * (ly + 1e-12 * max(float(ly.mean().item()), 1.0)).sqrt().unsqueeze(0)) @ qy.T

    u, _, vh = torch.linalg.svd(sx_inv_sqrt @ cxy @ sy_inv_sqrt, full_matrices=False)
    r_star = u @ vh  # (d_x, d_y)
    # Forward map y_hat = x @ W_fwd + b_fwd -> nn.Linear weight is W_fwd.T of shape (d_y, d_x)
    w_fwd = sx_inv_sqrt @ r_star @ sy_sqrt  # (d_x, d_y)
    b_fwd = my - mx @ w_fwd  # (d_y,)
    pred = x @ w_fwd + b_fwd
    cos_fit = float(F.cosine_similarity(pred, y, dim=-1).mean().item())
    return {
        "weight": w_fwd.T.float().cpu().contiguous(),
        "bias": b_fwd.float().cpu().contiguous(),
        "diagnostics": {
            "n_text": n,
            "d_src": d_x,
            "d_tgt": d_y,
            "ridge_rel": float(ridge_rel),
            "train_cos": cos_fit,
            "n_multimodal_pairs": 0,
        },
    }


def fit_closed_form_ridge_warmstart(
    src_vis: Tensor,
    tgt_llm: Tensor,
    *,
    ridge_rel: float = 0.05,
) -> dict[str, Any]:
    """Closed-form Tikhonov ridge map `(W_ridge (D_llm, D_src), b_ridge (D_llm,))` for Arm 8."""
    if src_vis.ndim != 2 or tgt_llm.ndim != 2 or int(src_vis.shape[0]) != int(tgt_llm.shape[0]):
        raise ValueError(f"Expected matching 2D matrices, got {tuple(src_vis.shape)} vs {tuple(tgt_llm.shape)}")
    n = int(src_vis.shape[0])
    if n < 8:
        raise ValueError(f"Need >= 8 paired samples for ridge warm-start, got {n}")
    x = src_vis.detach().to(dtype=torch.float64)
    y = tgt_llm.detach().to(dtype=torch.float64)
    mx, my = x.mean(dim=0), y.mean(dim=0)
    xc, yc = x - mx, y - my
    denom = float(max(1, n - 1))
    d_x = int(x.shape[1])
    cov_x = 0.5 * ((xc.T @ xc) / denom + ((xc.T @ xc) / denom).T)
    cov_xy = (xc.T @ yc) / denom
    tau = float(ridge_rel) * max(float(torch.trace(cov_x).item()) / float(d_x), 1e-12)
    w_fwd = torch.linalg.solve(cov_x + tau * torch.eye(d_x, dtype=torch.float64, device=x.device), cov_xy)
    b_fwd = my - mx @ w_fwd
    pred = x @ w_fwd + b_fwd
    return {
        "weight": w_fwd.T.float().cpu().contiguous(),
        "bias": b_fwd.float().cpu().contiguous(),
        "diagnostics": {
            "n_pairs": n,
            "d_src": d_x,
            "d_tgt": int(y.shape[1]),
            "ridge_rel": float(ridge_rel),
            "train_cos": float(F.cosine_similarity(pred, y, dim=-1).mean().item()),
        },
    }


def check_k2_group_rms_balance(v_l12: Tensor, *, n_groups: int = 2) -> dict[str, float]:
    """Check `K2HorizonRMSNorm(layernorm_num_groups=2)` per-group RMS ratio on projected visual states."""
    if v_l12.ndim < 2 or int(v_l12.shape[-1]) % int(n_groups) != 0:
        raise ValueError(f"Last dim of v_l12 ({tuple(v_l12.shape)}) must be divisible by n_groups={n_groups}")
    flat = v_l12.detach().float().reshape(-1, int(n_groups), int(v_l12.shape[-1]) // int(n_groups))
    rms = flat.pow(2).mean(dim=-1).sqrt().mean(dim=0)  # (n_groups,)
    g0 = float(rms[0].item())
    g1 = float(rms[1].item()) if n_groups > 1 else g0
    ratio = g0 / max(g1, 1e-12)
    return {"rms_g0": g0, "rms_g1": g1, "ratio_g0_g1": ratio}


# ---------------------------------------------------------------------------
# 2. All 10 Stitching Connectors (Arms 1-8 + 9a/9b)
# ---------------------------------------------------------------------------


class LlavaMlpConnector(nn.Module):
    """2-layer GELU MLP connector (Arms 1, 4, 9a)."""

    def __init__(self, in_dim: int, llm_dim: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        h_dim = int(hidden_dim) if hidden_dim is not None else int(llm_dim)
        self.net = nn.Sequential(
            nn.Linear(int(in_dim), h_dim),
            nn.GELU(),
            nn.Linear(h_dim, int(llm_dim)),
        )

    def forward(self, x: Tensor, **kwargs: Any) -> Tensor:
        del kwargs
        return self.net(x.to(dtype=self.net[0].weight.dtype))


class SpectralStats(nn.Module):
    """Fixed FP32 PCA whitening transform (`u = ((x - mu) @ V_pca) * lambda^(-1/2)`), strictly FP32-locked."""

    def __init__(self, dim: int, *, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.register_buffer("mu", torch.zeros(self.dim, dtype=torch.float32))
        self.register_buffer("v_pca", torch.eye(self.dim, dtype=torch.float32))
        self.register_buffer("inv_sqrt_eig", torch.ones(self.dim, dtype=torch.float32))

    def _apply(self, fn: Any) -> "SpectralStats":
        # Guard against .to(torch.bfloat16) / .half(): preserve exact FP32 values while allowing device moves!
        orig_mu = self.mu.detach().clone().float()
        orig_v = self.v_pca.detach().clone().float()
        orig_inv = self.inv_sqrt_eig.detach().clone().float()
        super()._apply(fn)
        with torch.no_grad():
            self.mu = orig_mu.to(device=self.mu.device, dtype=torch.float32)
            self.v_pca = orig_v.to(device=self.v_pca.device, dtype=torch.float32)
            self.inv_sqrt_eig = orig_inv.to(device=self.inv_sqrt_eig.device, dtype=torch.float32)
        return self

    @torch.no_grad()
    def fit(self, feats: Tensor) -> dict[str, float]:
        x = feats.detach().to(dtype=torch.float64)
        if x.ndim == 3:
            x = x.reshape(-1, int(x.shape[-1]))
        if x.ndim != 2 or int(x.shape[1]) != self.dim or int(x.shape[0]) < 2:
            raise ValueError(f"Expected (N>=2, {self.dim}) calibration features, got {tuple(x.shape)}")
        mu = x.mean(dim=0)
        xc = x - mu
        cov = (xc.T @ xc) / float(x.shape[0] - 1)
        cov = 0.5 * (cov + cov.T)
        evals, evecs = torch.linalg.eigh(cov)
        evals = evals.clamp_min(self.eps)
        self.mu.copy_(mu.float().to(self.mu.device))
        self.v_pca.copy_(evecs.float().to(self.v_pca.device))
        self.inv_sqrt_eig.copy_(evals.rsqrt().float().to(self.inv_sqrt_eig.device))
        return {"min_eig": float(evals.min().item()), "max_eig": float(evals.max().item())}

    def forward(self, x: Tensor) -> Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            u = ((xf - self.mu) @ self.v_pca) * self.inv_sqrt_eig
            return u


class VjepaLmSpectralConnector(nn.Module):
    """Arm 2: Verbatim V-JEPA-LM (`arXiv:2611.17831`) FP32 LN -> FP32 SpectralStats -> LN-GELU MLP + (t,y,x) pos."""

    def __init__(
        self,
        in_dim: int = 1024,
        llm_dim: int = 2560,
        hidden_dim: int = 2048,
        max_t: int = 8,
        max_h: int = 16,
        max_w: int = 16,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.spectral = SpectralStats(self.in_dim)
        self.ln = nn.LayerNorm(self.in_dim)
        self.fc1 = nn.Linear(self.in_dim, int(hidden_dim))
        self.act = nn.GELU()
        self.fc2 = nn.Linear(int(hidden_dim), int(llm_dim))
        self.pos_t = nn.Parameter(torch.zeros(int(max_t), int(llm_dim)))
        self.pos_y = nn.Parameter(torch.zeros(int(max_h), int(llm_dim)))
        self.pos_x = nn.Parameter(torch.zeros(int(max_w), int(llm_dim)))
        nn.init.trunc_normal_(self.pos_t, std=0.02)
        nn.init.trunc_normal_(self.pos_y, std=0.02)
        nn.init.trunc_normal_(self.pos_x, std=0.02)

    @staticmethod
    def _resize_pos_1d(pos: Tensor, target_len: int) -> Tensor:
        cur_len = int(pos.shape[0])
        if target_len <= cur_len:
            return pos[:target_len]
        # Smooth 1D linear interpolation when eval video has more temporal/spatial patches than max_t/h/w.
        interp = F.interpolate(
            pos.float().T.unsqueeze(0),
            size=int(target_len),
            mode="linear",
            align_corners=False,
        )
        return interp.squeeze(0).T.to(dtype=pos.dtype)

    @torch.no_grad()
    def fit_spectral(self, feats: Tensor) -> dict[str, float]:
        """Fit FP32 SpectralStats on post-LayerNorm features matching `forward()`'s exact input space."""
        with torch.autocast(device_type=feats.device.type, enabled=False):
            x_ln = F.layer_norm(feats.detach().float(), (self.in_dim,))
            return self.spectral.fit(x_ln)

    def forward(self, x: Tensor, *, grid_thw: tuple[int, int, int] | None = None, **kwargs: Any) -> Tensor:
        del kwargs
        with torch.autocast(device_type=x.device.type, enabled=False):
            x_ln = F.layer_norm(x.float(), (self.in_dim,))
            u = self.spectral(x_ln)
        dt = self.fc1.weight.dtype
        out = self.fc2(self.act(self.fc1(self.ln(u.to(dtype=dt)))))
        if grid_thw is not None:
            t, h, w = int(grid_thw[0]), int(grid_thw[1]), int(grid_thw[2])
            if t * h * w == int(out.shape[1]):
                pt = self._resize_pos_1d(self.pos_t, t)
                py = self._resize_pos_1d(self.pos_y, h)
                px = self._resize_pos_1d(self.pos_x, w)
                pe = (
                    pt.view(t, 1, 1, -1)
                    + py.view(1, h, 1, -1)
                    + px.view(1, 1, w, -1)
                ).reshape(1, t * h * w, -1)
                out = out + pe.to(dtype=out.dtype)
        return out


class DeepStackMidLayerConnector(nn.Module):
    """Arm 3: 3-strata `{L8, L16, L24}` mergers — primary @ L=12, residual additions @ L=12 and L=13."""

    def __init__(self, in_dim: int = 1024, llm_dim: int = 2560, num_strata: int = 3) -> None:
        super().__init__()
        self.mergers = nn.ModuleList([LlavaMlpConnector(in_dim, llm_dim) for _ in range(int(num_strata))])

    def forward(self, strata: Sequence[Tensor] | Tensor, **kwargs: Any) -> tuple[Tensor, list[Tensor]]:
        del kwargs
        if isinstance(strata, Tensor):
            s_list = [strata for _ in range(len(self.mergers))]
        else:
            s_list = list(strata)
        if len(s_list) != len(self.mergers):
            raise ValueError(f"Expected {len(self.mergers)} strata tensors, got {len(s_list)}")
        primary = self.mergers[-1](s_list[-1])
        residuals = [self.mergers[i](s_list[i]) for i in range(len(self.mergers) - 1)]
        return primary, residuals


class LanguageNativeDualBranchConnector(nn.Module):
    """Arm 5 (OURS) & Arm 9b (`hs_only=True`): `v_L12 = (h_s @ W_s^T + b_s) + alpha_p * MLP_p(LN(h_p))`.

    CRITICAL: `MLP_p` final linear layer `(fc2.weight, fc2.bias)` is zero-initialized while
    `alpha_p` is initialized to `1.0` (NEVER zero-init both `alpha_p` and `fc2` -> avoids dead
    2nd-order saddle!). Guarantees bit-exact Step-0 pure-text BW parity AND non-zero Step-1
    first-order gradient into `H_p`!
    """

    def __init__(
        self,
        shared_dim: int = 512,
        private_dim: int = 512,
        llm_dim: int = 2560,
        *,
        hs_only: bool = False,
        alpha_p_init: float = 1.0,
    ) -> None:
        super().__init__()
        self.shared_dim = int(shared_dim)
        self.private_dim = int(private_dim)
        self.llm_dim = int(llm_dim)
        self.hs_only = bool(hs_only)
        self.hs_proj = nn.Linear(self.shared_dim, self.llm_dim)
        if not self.hs_only:
            self.hp_ln = nn.LayerNorm(self.private_dim)
            self.hp_fc1 = nn.Linear(self.private_dim, self.llm_dim)
            self.hp_act = nn.GELU()
            self.hp_fc2 = nn.Linear(self.llm_dim, self.llm_dim)
            nn.init.zeros_(self.hp_fc2.weight)
            nn.init.zeros_(self.hp_fc2.bias)
            self.alpha_p = nn.Parameter(torch.tensor(float(alpha_p_init), dtype=torch.float32))
        else:
            self.hp_ln = None
            self.hp_fc1 = None
            self.hp_act = None
            self.hp_fc2 = None
            self.alpha_p = None

    @torch.no_grad()
    def load_bw_warmstart(self, weight: Tensor, bias: Tensor) -> None:
        if tuple(weight.shape) != (self.llm_dim, self.shared_dim):
            raise ValueError(f"Expected BW weight {(self.llm_dim, self.shared_dim)}, got {tuple(weight.shape)}")
        if tuple(bias.shape) != (self.llm_dim,):
            raise ValueError(f"Expected BW bias {(self.llm_dim,)}, got {tuple(bias.shape)}")
        self.hs_proj.weight.copy_(weight.to(device=self.hs_proj.weight.device, dtype=self.hs_proj.weight.dtype))
        self.hs_proj.bias.copy_(bias.to(device=self.hs_proj.bias.device, dtype=self.hs_proj.bias.dtype))

    def bw_warm_parameters(self) -> list[nn.Parameter]:
        return list(self.hs_proj.parameters())

    def fresh_parameters(self) -> list[nn.Parameter]:
        if self.hs_only:
            return []
        params: list[nn.Parameter] = []
        assert self.hp_ln is not None and self.hp_fc1 is not None and self.hp_fc2 is not None and self.alpha_p is not None
        params.extend(self.hp_ln.parameters())
        params.extend(self.hp_fc1.parameters())
        params.extend(self.hp_fc2.parameters())
        params.append(self.alpha_p)
        return params

    def forward(self, h_s: Tensor, h_p: Tensor | None = None, **kwargs: Any) -> Tensor:
        del kwargs
        dt = self.hs_proj.weight.dtype
        out = self.hs_proj(h_s.to(dtype=dt))
        if self.hs_only:
            return out
        if h_p is None:
            raise ValueError("h_p is required when hs_only=False")
        assert self.hp_ln is not None and self.hp_fc1 is not None and self.hp_act is not None
        assert self.hp_fc2 is not None and self.alpha_p is not None
        res = self.hp_fc2(self.hp_act(self.hp_fc1(self.hp_ln(h_p.to(dtype=dt)))))
        return out + self.alpha_p.to(dtype=dt) * res


class RidgeWarmMidLayerConnector(nn.Module):
    """Arm 8: Stock V-JEPA 2.1 (1024d) closed-form ridge warm-start + zero-init residual MLP @ L=12."""

    def __init__(self, in_dim: int = 1024, llm_dim: int = 2560, *, alpha_init: float = 1.0) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.llm_dim = int(llm_dim)
        self.ridge_proj = nn.Linear(self.in_dim, self.llm_dim)
        self.res_ln = nn.LayerNorm(self.in_dim)
        self.res_fc1 = nn.Linear(self.in_dim, self.llm_dim)
        self.res_act = nn.GELU()
        self.res_fc2 = nn.Linear(self.llm_dim, self.llm_dim)
        nn.init.zeros_(self.res_fc2.weight)
        nn.init.zeros_(self.res_fc2.bias)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init), dtype=torch.float32))

    @torch.no_grad()
    def load_ridge_warmstart(self, weight: Tensor, bias: Tensor) -> None:
        self.ridge_proj.weight.copy_(weight.to(device=self.ridge_proj.weight.device, dtype=self.ridge_proj.weight.dtype))
        self.ridge_proj.bias.copy_(bias.to(device=self.ridge_proj.bias.device, dtype=self.ridge_proj.bias.dtype))

    def forward(self, x: Tensor, **kwargs: Any) -> Tensor:
        del kwargs
        dt = self.ridge_proj.weight.dtype
        xd = x.to(dtype=dt)
        return self.ridge_proj(xd) + self.alpha.to(dtype=dt) * self.res_fc2(self.res_act(self.res_fc1(self.res_ln(xd))))


class _CrossAttnBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_ff = nn.LayerNorm(dim)
        h = int(round(dim * mlp_ratio))
        self.ff = nn.Sequential(nn.Linear(dim, h), nn.GELU(), nn.Linear(h, dim))

    def forward(self, q: Tensor, kv: Tensor) -> Tensor:
        attn_out, _ = self.attn(self.norm_q(q), self.norm_kv(kv), self.norm_kv(kv), need_weights=False)
        q = q + attn_out
        return q + self.ff(self.norm_ff(q))


class PerceiverQFormerConnector(nn.Module):
    """Arm 6: 2-layer CrossAttn + FFN resampler (144 img queries / 64 queries per tubelet x 8 = 512 vid)."""

    def __init__(
        self,
        in_dim: int = 1024,
        llm_dim: int = 2560,
        *,
        img_queries: int = 144,
        vid_queries_per_tubelet: int = 64,
        depth: int = 2,
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        self.img_q = nn.Parameter(torch.randn(1, int(img_queries), int(in_dim)) * 0.02)
        self.vid_q = nn.Parameter(torch.randn(1, int(vid_queries_per_tubelet), int(in_dim)) * 0.02)
        self.blocks = nn.ModuleList([_CrossAttnBlock(int(in_dim), num_heads=int(num_heads)) for _ in range(int(depth))])
        self.out_proj = nn.Linear(int(in_dim), int(llm_dim))

    def forward(self, x: Tensor, *, is_video: bool = False, video_tubelets: int = 8, **kwargs: Any) -> Tensor:
        del kwargs
        dt = self.out_proj.weight.dtype
        xd = x.to(dtype=dt)
        bsz = int(xd.shape[0])
        if not is_video:
            q = self.img_q.to(dtype=dt).expand(bsz, -1, -1)
            for blk in self.blocks:
                q = blk(q, xd)
            return self.out_proj(q)
        t = max(1, int(video_tubelets))
        n_per = int(xd.shape[1]) // t
        xv = xd[:, : t * n_per].reshape(bsz * t, n_per, -1)
        q = self.vid_q.to(dtype=dt).expand(bsz * t, -1, -1)
        for blk in self.blocks:
            q = blk(q, xv)
        return self.out_proj(q).reshape(bsz, t * int(self.vid_q.shape[1]), -1)


class FlamingoGatedXAttnBlock(nn.Module):
    """Arm 7 building block: zero-init `tanh(alpha_a)` cross-attn + `tanh(alpha_f)` FFW (0% Step-0 drift)."""

    def __init__(self, llm_dim: int = 2560, num_heads: int = 8, ffw_mult: int = 2) -> None:
        super().__init__()
        self.norm_x = nn.LayerNorm(llm_dim)
        self.norm_v = nn.LayerNorm(llm_dim)
        self.xattn = nn.MultiheadAttention(llm_dim, num_heads, batch_first=True)
        self.alpha_a = nn.Parameter(torch.zeros(()))
        self.norm_f = nn.LayerNorm(llm_dim)
        self.ffw = nn.Sequential(
            nn.Linear(llm_dim, llm_dim * ffw_mult),
            nn.GELU(),
            nn.Linear(llm_dim * ffw_mult, llm_dim),
        )
        self.alpha_f = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        x: Tensor,
        vis_kv: Tensor,
        *,
        vis_key_padding_mask: Tensor | None = None,
    ) -> Tensor:
        out_dt = x.dtype
        p_dt = self.norm_x.weight.dtype
        xh = x.to(dtype=p_dt)
        vh = self.norm_v(vis_kv.to(device=x.device, dtype=p_dt))
        kpm = vis_key_padding_mask.to(device=x.device, dtype=torch.bool) if vis_key_padding_mask is not None else None
        attn_out, _ = self.xattn(self.norm_x(xh), vh, vh, key_padding_mask=kpm, need_weights=False)
        xh = xh + torch.tanh(self.alpha_a).to(dtype=p_dt) * attn_out
        xh = xh + torch.tanh(self.alpha_f).to(dtype=p_dt) * self.ffw(self.norm_f(xh))
        return xh.to(dtype=out_dt)


class FlamingoConnector(nn.Module):
    """Arm 7: visual K/V projector + 6 zero-init tanh-gated cross-attention blocks after L[5,11,17,23,29,35]."""

    def __init__(
        self,
        in_dim: int = 1024,
        llm_dim: int = 2560,
        *,
        insert_after_layers: Sequence[int] = (5, 11, 17, 23, 29, 35),
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        self.insert_after_layers = tuple(int(i) for i in insert_after_layers)
        self.vis_proj = nn.Linear(int(in_dim), int(llm_dim))
        self.blocks = nn.ModuleList(
            [FlamingoGatedXAttnBlock(int(llm_dim), num_heads=int(num_heads)) for _ in self.insert_after_layers]
        )

    def project_visual(self, x: Tensor) -> Tensor:
        return self.vis_proj(x.to(dtype=self.vis_proj.weight.dtype))


def build_stitching_connector(
    arm: str,
    *,
    vis_dim: int = 1024,
    llm_dim: int = 2560,
    shared_dim: int = 512,
    num_llm_layers: int = 36,
) -> nn.Module:
    if arm in ("llava_mlp", "lit_mlp", "ln_l0"):
        return LlavaMlpConnector(vis_dim, llm_dim)
    if arm == "vjepa_lm_spectral":
        return VjepaLmSpectralConnector(vis_dim, llm_dim)
    if arm == "deepstack_l12":
        return DeepStackMidLayerConnector(vis_dim, llm_dim, num_strata=3)
    if arm == "ln_dual_l12_bw":
        return LanguageNativeDualBranchConnector(shared_dim, vis_dim - shared_dim, llm_dim, hs_only=False)
    if arm == "ln_hs_only_l12":
        return LanguageNativeDualBranchConnector(shared_dim, vis_dim - shared_dim, llm_dim, hs_only=True)
    if arm == "perceiver_qformer":
        return PerceiverQFormerConnector(vis_dim, llm_dim)
    if arm == "flamingo_xattn":
        step = max(1, num_llm_layers // 6)
        layers = tuple(min(num_llm_layers - 1, (i + 1) * step - 1) for i in range(6))
        return FlamingoConnector(vis_dim, llm_dim, insert_after_layers=layers)
    if arm == "ridge_warm_l12":
        return RidgeWarmMidLayerConnector(vis_dim, llm_dim)
    raise ValueError(f"Unsupported v2 arm: {arm!r}; expected one of {VLM_STITCH_ARMS}")


# ---------------------------------------------------------------------------
# 3. Out-of-Place Mid-Layer Splice Hook (Grad-Ckpt & KV-Cache Decode Safe!)
# ---------------------------------------------------------------------------


class MidLayerVisualSpliceHook:
    """Out-of-place `forward_pre_hook` injecting visual tokens at `layers[L]` (and optional DeepStack residuals).

    - Constructs spliced hidden states strictly out-of-place (safe with `use_reentrant=False`
      gradient checkpointing and frozen `layers[0:L]`).
    - KV-cache decode safe: no-op whenever `hidden_states.shape[1] == 1` (single-token decode).
    """

    def __init__(self, llm_layers: nn.ModuleList, *, splice_layer: int = 12) -> None:
        self.llm_layers = llm_layers
        self.splice_layer = int(splice_layer)
        self._vis_embeds: Tensor | None = None
        self._vis_mask: Tensor | None = None
        self._residual_map: dict[int, Tensor] = {}
        self._handles: list[Any] = []

    def set_context(
        self,
        vis_embeds: Tensor | None,
        vis_mask: Tensor | None,
        *,
        residuals: Sequence[Tensor] | None = None,
    ) -> None:
        self._vis_embeds = vis_embeds
        self._vis_mask = vis_mask
        self._residual_map = {}
        if residuals:
            for offset, r_ten in enumerate(residuals):
                self._residual_map[self.splice_layer + offset] = r_ten

    def clear_context(self) -> None:
        self._vis_embeds = None
        self._vis_mask = None
        self._residual_map = {}

    @staticmethod
    def _splice_out_of_place(h: Tensor, vis_embeds: Tensor, vis_mask: Tensor, *, add_residual: bool = False) -> Tensor:
        """Out-of-place scatter of `vis_embeds (B, N_v, D)` into `h (B, S, D)` where `vis_mask (B, S)` is True."""
        bsz, seq, dim = h.shape
        if seq <= 1:
            # Autoregressive single-token KV-cache decode step -> strict no-op!
            return h
        mask_b = vis_mask.to(device=h.device, dtype=torch.bool)
        if tuple(mask_b.shape) != (bsz, seq):
            # Decode step or mismatched cache length -> no-op.
            return h
        ve = vis_embeds.to(device=h.device, dtype=h.dtype)
        # Build flat visual tensor aligned to mask positions out-of-place.
        placeholder = torch.zeros_like(h)
        flat_mask = mask_b.reshape(-1)
        flat_vis = ve.reshape(-1, dim)
        n_slots = int(flat_mask.sum().item())
        if n_slots == 0:
            return h
        if n_slots != int(flat_vis.shape[0]):
            raise ValueError(f"vis_mask slot count {n_slots} != vis_embeds token count {int(flat_vis.shape[0])}")
        idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
        scattered = placeholder.reshape(-1, dim).index_copy(0, idx, flat_vis).reshape(bsz, seq, dim)
        if add_residual:
            return h + scattered
        return torch.where(mask_b.unsqueeze(-1), scattered, h)

    def attach(self, *, num_residual_layers: int = 0) -> None:
        self.detach()
        target_layers = sorted({self.splice_layer, *(self.splice_layer + i for i in range(num_residual_layers))})

        for layer_idx in target_layers:
            def _make_hook(li: int):
                def _pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]):
                    if self._vis_mask is None:
                        return None
                    if args:
                        h = args[0]
                        if not isinstance(h, Tensor):
                            return None
                        h_new = h
                        if li == self.splice_layer and self._vis_embeds is not None:
                            h_new = self._splice_out_of_place(h_new, self._vis_embeds, self._vis_mask, add_residual=False)
                        if li in self._residual_map:
                            h_new = self._splice_out_of_place(h_new, self._residual_map[li], self._vis_mask, add_residual=True)
                        return (h_new, *args[1:]), kwargs
                    if "hidden_states" in kwargs and isinstance(kwargs["hidden_states"], Tensor):
                        h_new = kwargs["hidden_states"]
                        if li == self.splice_layer and self._vis_embeds is not None:
                            h_new = self._splice_out_of_place(h_new, self._vis_embeds, self._vis_mask, add_residual=False)
                        if li in self._residual_map:
                            h_new = self._splice_out_of_place(h_new, self._residual_map[li], self._vis_mask, add_residual=True)
                        new_kw = dict(kwargs)
                        new_kw["hidden_states"] = h_new
                        return args, new_kw
                    return None
                return _pre_hook

            self._handles.append(self.llm_layers[layer_idx].register_forward_pre_hook(_make_hook(layer_idx), with_kwargs=True))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


class FlamingoXAttnHook:
    """Out-of-place `forward_hook` running `FlamingoConnector.blocks[k]` after `layers[insert_after_layers[k]]`."""

    def __init__(self, llm_layers: nn.ModuleList, connector: FlamingoConnector) -> None:
        self.llm_layers = llm_layers
        self.connector = connector
        self._vis_kv: Tensor | None = None
        self._vis_key_padding_mask: Tensor | None = None
        self._handles: list[Any] = []

    def set_visual_kv(
        self,
        vis_kv: Tensor | None,
        *,
        key_padding_mask: Tensor | None = None,
    ) -> None:
        self._vis_kv = vis_kv
        self._vis_key_padding_mask = key_padding_mask

    def clear_context(self) -> None:
        self._vis_kv = None
        self._vis_key_padding_mask = None

    def attach(self) -> None:
        self.detach()
        for blk_idx, layer_idx in enumerate(self.connector.insert_after_layers):
            def _make_hook(bi: int):
                def _post_hook(_mod: nn.Module, _inp: tuple[Any, ...], out: Any):
                    if self._vis_kv is None:
                        return out
                    if isinstance(out, tuple) and out and isinstance(out[0], Tensor):
                        h_new = self.connector.blocks[bi](
                            out[0], self._vis_kv, vis_key_padding_mask=self._vis_key_padding_mask
                        )
                        return (h_new, *out[1:])
                    if isinstance(out, Tensor):
                        return self.connector.blocks[bi](
                            out, self._vis_kv, vis_key_padding_mask=self._vis_key_padding_mask
                        )
                    return out
                return _post_hook

            self._handles.append(self.llm_layers[int(layer_idx)].register_forward_hook(_make_hook(blk_idx)))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


# ---------------------------------------------------------------------------
# 4. Native PyTorch FP32-Master-Weight LoRA (Zero `peft` Dependency!)
# ---------------------------------------------------------------------------


class LoRALinear(nn.Module):
    """Native PyTorch FP32-master-weight LoRA wrapper (`r=32, alpha=64`) around frozen `nn.Linear`."""

    def __init__(self, base: nn.Linear, *, r: int = 32, alpha: float = 64.0, dropout: float = 0.0) -> None:
        super().__init__()
        if r < 1:
            raise ValueError(f"LoRA rank r must be >= 1, got {r!r}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(r)
        self.drop = nn.Dropout(float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        dev = base.weight.device
        # Strictly FP32 master weights for stable BF16 AdamW updates!
        self.lora_a = nn.Parameter(torch.empty((self.r, base.in_features), device=dev, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, self.r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5.0))

    def forward(self, x: Tensor) -> Tensor:
        base_out = self.base(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            delta = F.linear(F.linear(self.drop(x.float()), self.lora_a), self.lora_b) * self.scaling
        return base_out + delta.to(dtype=base_out.dtype)


def inject_native_lora(
    llm_layers: nn.ModuleList,
    *,
    start_layer: int = 0,
    r: int = 32,
    alpha: float = 64.0,
    target_names: Sequence[str] = DEFAULT_LORA_TARGETS,
) -> list[nn.Parameter]:
    """Freeze all LLM layers, then inject FP32-master-weight `LoRALinear` on `layers[start_layer:]`."""
    for p in llm_layers.parameters():
        p.requires_grad_(False)
    targets = set(str(t) for t in target_names)
    lora_params: list[nn.Parameter] = []
    for li in range(int(start_layer), len(llm_layers)):
        layer = llm_layers[li]
        for parent_name, parent in list(layer.named_modules()):
            for child_name, child in list(parent.named_children()):
                if child_name in targets and isinstance(child, nn.Linear):
                    wrapped = LoRALinear(child, r=r, alpha=alpha)
                    setattr(parent, child_name, wrapped)
                    lora_params.extend([wrapped.lora_a, wrapped.lora_b])
    return lora_params


# ---------------------------------------------------------------------------
# 5. Exact Chat-Template & Thinking-Tag Formatters (K2-Horizon / Qwen3 / Llama-3.2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PromptFormatSpec:
    family: str
    closed_think_prefix: str
    low_think_prefix: str
    eos_text: str


def get_prompt_format_spec(family: str) -> PromptFormatSpec:
    fam = str(family).strip().lower()
    if fam in ("k2_horizon", "k2-horizon", "k2"):
        return PromptFormatSpec(
            family="k2_horizon",
            closed_think_prefix="<|ifm|im_start|>assistant<ifm|think>\n</ifm|think>",
            low_think_prefix="<|ifm|im_start|>assistant\n<ifm|think_faster>\n",
            eos_text="<|ifm|im_end|>",
        )
    if fam in ("qwen3", "qwen3_4b", "qwen3_vl", "qwen3_5", "llava_ov15"):
        return PromptFormatSpec(
            family="qwen3",
            closed_think_prefix="<|im_start|>assistant\n<think>\n\n</think>\n",
            low_think_prefix="<|im_start|>assistant\n<think>\n",
            eos_text="<|im_end|>",
        )
    if fam in ("llama32", "llama3", "plm"):
        return PromptFormatSpec(
            family="llama32",
            closed_think_prefix="<|start_header_id|>assistant<|end_header_id|>\n\n",
            low_think_prefix="<|start_header_id|>assistant<|end_header_id|>\n\n",
            eos_text="<|eot_id|>",
        )
    raise ValueError(f"Unsupported LLM prompt family: {family!r}")


def format_sft_turn_parts(
    family: str,
    *,
    user_prompt: str,
    assistant_answer: str,
    is_text_replay: bool = False,
    reasoning_think: str = "",
) -> tuple[str, str, str, str, str]:
    """Return `(prefix_open, user_body, prefix_close, target_body, eos_text)` for frame-preserving truncation."""
    spec = get_prompt_format_spec(family)
    if spec.family == "k2_horizon":
        if is_text_replay and reasoning_think:
            return (
                "<|ifm|im_start|>user\n",
                user_prompt,
                "<|ifm|im_end|>\n<|ifm|im_start|>assistant",
                f"<ifm|think>\n{reasoning_think}</ifm|think>{assistant_answer}",
                spec.eos_text,
            )
        return (
            "<|ifm|im_start|>user\n",
            user_prompt,
            f"<|ifm|im_end|>\n{spec.closed_think_prefix}",
            assistant_answer,
            spec.eos_text,
        )
    if spec.family == "qwen3":
        if is_text_replay and reasoning_think:
            return (
                "<|im_start|>user\n",
                user_prompt,
                "<|im_end|>\n<|im_start|>assistant\n",
                f"<think>\n{reasoning_think}</think>\n{assistant_answer}",
                spec.eos_text,
            )
        return (
            "<|im_start|>user\n",
            user_prompt,
            f"<|im_end|>\n{spec.closed_think_prefix}",
            assistant_answer,
            spec.eos_text,
        )
    if is_text_replay and reasoning_think:
        return (
            "<|start_header_id|>user<|end_header_id|>\n\n",
            user_prompt,
            f"<|eot_id|>{spec.closed_think_prefix}",
            f"{reasoning_think}\n{assistant_answer}",
            spec.eos_text,
        )
    return (
        "<|start_header_id|>user<|end_header_id|>\n\n",
        user_prompt,
        f"<|eot_id|>{spec.closed_think_prefix}",
        assistant_answer,
        spec.eos_text,
    )


def format_sft_turn(
    family: str,
    *,
    user_prompt: str,
    assistant_answer: str,
    is_text_replay: bool = False,
    reasoning_think: str = "",
) -> tuple[str, str]:
    """Return `(prefix_masked_text, target_loss_text)` per §1.4 frozen prompting contract.

    - Multimodal SFT (`is_text_replay=False`): always passes empty think and masks everything
      up to and including `</ifm|think>` (loss ONLY on `{answer}{eos}`).
    - `IFM/SFT-Reasoning` text replay (`is_text_replay=True`): preserves native thinking +
      answer inside loss target so K2-Horizon's reasoning weights stay intact.
    """
    p_open, u_body, p_close, t_body, eos_txt = format_sft_turn_parts(
        family,
        user_prompt=user_prompt,
        assistant_answer=assistant_answer,
        is_text_replay=is_text_replay,
        reasoning_think=reasoning_think,
    )
    return f"{p_open}{u_body}{p_close}", f"{t_body}{eos_txt}"


def extract_ortho_q_from_aligned_head(head_sd: Mapping[str, Any]) -> Tensor | None:
    """Extract orthogonal basis `Q` from a saved aligned `EtaForcingHead` state_dict (`ortho_frame.A` or `ortho_q`)."""
    if not isinstance(head_sd, Mapping):
        return None
    if "ortho_frame.A" in head_sd:
        a_mat = head_sd["ortho_frame.A"].detach().float()
        skew = 0.5 * (a_mat - a_mat.T)
        return torch.linalg.matrix_exp(skew).contiguous()
    if "ortho_q" in head_sd:
        return head_sd["ortho_q"].detach().float().contiguous()
    return None


def format_mc_eval_prompt(family: str, *, question: str, options: Sequence[str]) -> str:
    """Format closed-think first-token MC prompt identical across all stitched & external VLMs."""
    spec = get_prompt_format_spec(family)
    letters = "ABCDEFGHIJ"
    opt_lines = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(options))
    user_txt = f"{question}\n{opt_lines}\nAnswer with the option letter only."
    if spec.family == "k2_horizon":
        return f"<|ifm|im_start|>user\n{user_txt}<|ifm|im_end|>\n{spec.closed_think_prefix}"
    if spec.family == "qwen3":
        return f"<|im_start|>user\n{user_txt}<|im_end|>\n{spec.closed_think_prefix}"
    return f"<|start_header_id|>user<|end_header_id|>\n\n{user_txt}<|eot_id|>{spec.closed_think_prefix}"


def format_yesno_eval_prompt(family: str, *, question: str) -> str:
    """Format closed-think first-token Yes/No prompt (POPE) matching `Yes`/`No` log-prob scoring."""
    spec = get_prompt_format_spec(family)
    user_txt = f"{question}\nAnswer with Yes or No only."
    if spec.family == "k2_horizon":
        return f"<|ifm|im_start|>user\n{user_txt}<|ifm|im_end|>\n{spec.closed_think_prefix}"
    if spec.family == "qwen3":
        return f"<|im_start|>user\n{user_txt}<|im_end|>\n{spec.closed_think_prefix}"
    return f"<|start_header_id|>user<|end_header_id|>\n\n{user_txt}<|eot_id|>{spec.closed_think_prefix}"
