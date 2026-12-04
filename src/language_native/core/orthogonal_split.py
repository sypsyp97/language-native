"""Token-level eta-forcing continual pretraining losses and head (v2, Mainline A)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from language_native.core.lora_adapters import OutputStreamSharedResidual

SUBSPACE_MODES: tuple[str, ...] = ("slice", "ortho")

__all__ = [
    "SUBSPACE_MODES",
    "EtaForcingConfig",
    "EtaForcingHead",
    "OrthogonalFrame",
    "resolve_shared_dim",
    "ssl_preservation_loss",
    "eta_variance_loss",
    "decorr_rank_loss",
    "token_soft_align_loss",
    "compute_eta_forcing_losses",
]


def resolve_shared_dim(
    feature_dim: int,
    *,
    shared_dim: int = 0,
    shared_frac: float | None = None,
    full_shared: bool = False,
) -> int:
    """Resolve ``shared_dim`` from explicit dim, fraction, or ``full_shared`` flag."""
    d = _check_int("feature_dim", feature_dim, 4)
    sd = _check_int("shared_dim", shared_dim, 0)
    if sd > 0 and shared_frac is not None:
        raise ValueError("cannot specify both shared_dim > 0 and shared_frac")
    if full_shared:
        if sd > 0 and sd != d:
            raise ValueError(f"full_shared=True conflicts with shared_dim={sd} (feature_dim={d})")
        if shared_frac is not None and abs(float(shared_frac) - 1.0) > 1e-9:
            raise ValueError(f"full_shared=True conflicts with shared_frac={shared_frac!r}")
        return d
    if sd > 0:
        if sd < 2 or sd > d:
            raise ValueError(f"shared_dim must be in [2, {d}], got {sd}")
        return sd
    if shared_frac is not None:
        frac = _check_float("shared_frac", shared_frac, min_val=0.0, strict_min=True, max_val=1.0, strict_max=False)
        resolved = int(round(float(d) * frac))
        if resolved < 2 or resolved > d:
            raise ValueError(f"shared_frac={frac} resolved to invalid shared_dim={resolved} for feature_dim={d}")
        return resolved
    return max(2, d // 2)


def _check_int(name: str, value: object, min_val: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < min_val:
        raise ValueError(f"{name} must be int >= {min_val}, got {value!r}")
    return value


def _check_float(
    name: str,
    value: object,
    *,
    min_val: float | None = None,
    strict_min: bool = False,
    max_val: float | None = None,
    strict_max: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_val is not None:
        if (strict_min and val <= min_val) or (not strict_min and val < min_val):
            op = ">" if strict_min else ">="
            raise ValueError(f"{name} must be {op} {min_val}, got {value!r}")
    if max_val is not None:
        if (strict_max and val >= max_val) or (not strict_max and val > max_val):
            op = "<" if strict_max else "<="
            raise ValueError(f"{name} must be {op} {max_val}, got {value!r}")
    return val


@dataclass(frozen=True)
class EtaForcingConfig:
    feature_dim: int
    shared_dim: int
    text_dim: int
    eta_target: float | None = 0.62
    tau_tok: float = 0.07
    tau_global: float = 0.07
    std_floor: float = 1.0
    w_ssl: float = 1.0
    w_tok_align: float = 1.0
    w_eta: float = 2.0
    w_decorr: float = 0.5
    w_rank: float = 0.5
    subspace_mode: Literal["slice", "ortho"] = "slice"
    res_shared_rank: int = 0

    def __post_init__(self) -> None:
        _check_int("feature_dim", self.feature_dim, 4)
        _check_int("shared_dim", self.shared_dim, 1)
        if self.shared_dim > self.feature_dim:
            raise ValueError(
                f"shared_dim ({self.shared_dim}) must be <= feature_dim ({self.feature_dim})"
            )
        _check_int("text_dim", self.text_dim, 1)
        full_shared = self.shared_dim == self.feature_dim
        if self.eta_target is not None:
            _check_float(
                "eta_target",
                self.eta_target,
                min_val=0.0,
                strict_min=True,
                max_val=1.0,
                strict_max=(not full_shared),
            )
        _check_float("tau_tok", self.tau_tok, min_val=0.0, strict_min=True)
        _check_float("tau_global", self.tau_global, min_val=0.0, strict_min=True)
        _check_float("std_floor", self.std_floor, min_val=0.0, strict_min=True)
        _check_float("w_ssl", self.w_ssl, min_val=0.0)
        _check_float("w_tok_align", self.w_tok_align, min_val=0.0)
        _check_float("w_eta", self.w_eta, min_val=0.0)
        _check_float("w_decorr", self.w_decorr, min_val=0.0)
        _check_float("w_rank", self.w_rank, min_val=0.0)
        if self.subspace_mode not in SUBSPACE_MODES:
            raise ValueError(f"unsupported subspace_mode {self.subspace_mode!r}; expected one of {SUBSPACE_MODES}")
        _check_int("res_shared_rank", self.res_shared_rank, 0)
        if full_shared and self.res_shared_rank > 0:
            raise ValueError("res_shared_rank > 0 requires shared_dim < feature_dim")


class OrthogonalFrame(nn.Module):
    """Coordinate-free SO(D) frame parameterized by a single FP32 matrix-exponential generator."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = _check_int("dim", dim, 2)
        self.A = nn.Parameter(torch.zeros((self.dim, self.dim), dtype=torch.float32))

    def forward(self) -> Tensor:
        with torch.autocast(device_type=self.A.device.type, enabled=False):
            a32 = self.A.float()
            skew = 0.5 * (a32 - a32.T)
            return torch.linalg.matrix_exp(skew)


class EtaForcingHead(nn.Module):
    """Orthogonal shared/private splitter, linear shared->text map, and optional SSL readout."""

    def __init__(self, config: EtaForcingConfig) -> None:
        super().__init__()
        self.config = config
        self.shared_proj = nn.Linear(config.shared_dim, config.text_dim)
        if config.subspace_mode == "slice":
            self.ssl_readout: nn.Linear | None = nn.Linear(config.feature_dim, config.feature_dim)
            self.ortho_frame: OrthogonalFrame | None = None
            with torch.no_grad():
                nn.init.eye_(self.ssl_readout.weight)
                nn.init.zeros_(self.ssl_readout.bias)
        else:
            self.ssl_readout = None
            self.ortho_frame = OrthogonalFrame(config.feature_dim)
        if config.res_shared_rank > 0:
            self.res_shared: OutputStreamSharedResidual | None = OutputStreamSharedResidual(
                config.feature_dim, config.shared_dim, config.res_shared_rank
            )
        else:
            self.res_shared = None

    def apply_output_residual(self, h: Tensor, *, frame: Tensor | None = None) -> Tensor:
        if self.res_shared is None:
            return h
        q = self.orthogonal_matrix() if (frame is None and self.ortho_frame is not None) else frame
        return self.res_shared(h, frame=q)

    def orthogonal_matrix(self) -> Tensor | None:
        if self.ortho_frame is None:
            return None
        return self.ortho_frame()

    def ortho_parameters(self) -> list[nn.Parameter]:
        if self.ortho_frame is None:
            return []
        return [self.ortho_frame.A]

    def non_ortho_parameters(self) -> list[nn.Parameter]:
        ortho_ids = {id(p) for p in self.ortho_parameters()}
        return [p for p in self.parameters() if id(p) not in ortho_ids]

    def split_tokens(self, h: Tensor, *, frame: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if h.ndim != 3 or h.shape[-1] != self.config.feature_dim:
            raise ValueError(f"expected (B, M, {self.config.feature_dim}), got {tuple(h.shape)}")
        k_s = self.config.shared_dim
        if self.config.subspace_mode == "slice":
            return h[..., :k_s], h[..., k_s:]
        assert self.ortho_frame is not None
        with torch.autocast(device_type=h.device.type, enabled=False):
            h32 = h.float()
            q = self.ortho_frame() if frame is None else frame.float()
            return h32 @ q[:, :k_s], h32 @ q[:, k_s:]

    def project_shared(self, h_shared: Tensor) -> Tensor:
        if h_shared.ndim != 3 or h_shared.shape[-1] != self.config.shared_dim:
            raise ValueError(f"expected (B, M, {self.config.shared_dim}), got {tuple(h_shared.shape)}")
        if self.config.subspace_mode == "ortho":
            with torch.autocast(device_type=h_shared.device.type, enabled=False):
                return F.linear(h_shared.float(), self.shared_proj.weight.float(), self.shared_proj.bias.float())
        return self.shared_proj(h_shared)

    def reconstruct_ssl(self, h: Tensor, *, frame: Tensor | None = None) -> Tensor:
        if h.ndim != 3 or h.shape[-1] != self.config.feature_dim:
            raise ValueError(f"expected (B, M, {self.config.feature_dim}), got {tuple(h.shape)}")
        if self.config.subspace_mode == "slice":
            assert self.ssl_readout is not None
            return self.ssl_readout(h)
        assert self.ortho_frame is not None
        k_s = self.config.shared_dim
        with torch.autocast(device_type=h.device.type, enabled=False):
            h32 = h.float()
            if k_s >= self.config.feature_dim:
                return h32
            q_det = (self.ortho_frame() if frame is None else frame).detach().float()
            v = q_det[:, k_s:]
            return h32.detach() + ((h32 - h32.detach()) @ v) @ v.T

    def folded_shared_projection(self, *, frame: Tensor | None = None) -> tuple[Tensor, Tensor]:
        k_s = self.config.shared_dim
        k_p = self.config.feature_dim - k_s
        w = self.shared_proj.weight.float()
        b = self.shared_proj.bias.float()
        if self.config.subspace_mode == "slice":
            zeros_p = w.new_zeros((self.config.text_dim, k_p))
            return torch.cat((w, zeros_p), dim=1), b
        assert self.ortho_frame is not None
        with torch.autocast(device_type=w.device.type, enabled=False):
            q = self.ortho_frame() if frame is None else frame.float()
            w_eff = w @ q[:, :k_s].T
            return w_eff, b


def zero_safe_ssl_preservation_loss(h_pred: Tensor, h_teacher: Tensor, *, eps: float = 1e-8) -> Tensor:
    """Zero-vector-safe cosine + norm smooth-L1 distillation in FP32."""
    if h_pred.ndim != 3 or h_teacher.ndim != 3 or h_pred.shape != h_teacher.shape:
        raise ValueError(f"expected matching 3D (B, M, P) tensors, got {tuple(h_pred.shape)} vs {tuple(h_teacher.shape)}")
    p32 = h_pred.float()
    t32 = h_teacher.float()
    eps_f = float(eps)
    p_norm_sq = p32.square().sum(dim=-1, keepdim=True)
    t_norm_sq = t32.square().sum(dim=-1, keepdim=True)
    p_aug_inv = torch.rsqrt(p_norm_sq + eps_f * eps_f)
    t_aug_inv = torch.rsqrt(t_norm_sq + eps_f * eps_f)
    p_vec = p32 * p_aug_inv
    t_vec = t32 * t_aug_inv
    p_tail = eps_f * p_aug_inv.squeeze(-1)
    t_tail = eps_f * t_aug_inv.squeeze(-1)
    cos_loss = (0.5 * ((p_vec - t_vec).square().sum(dim=-1) + (p_tail - t_tail).square())).mean()
    p_norm = torch.sqrt(p_norm_sq.squeeze(-1) + 1e-12)
    t_norm = torch.sqrt(t_norm_sq.squeeze(-1) + 1e-12)
    norm_loss = F.smooth_l1_loss(p_norm, t_norm)
    return cos_loss + 0.5 * norm_loss


def ssl_preservation_loss(h_pred: Tensor, h_teacher: Tensor) -> Tensor:
    """Patch-level cosine + norm smooth-L1 distillation in FP32."""
    if h_pred.ndim != 3 or h_teacher.ndim != 3 or h_pred.shape != h_teacher.shape:
        raise ValueError(f"expected matching 3D (B, M, P) tensors, got {tuple(h_pred.shape)} vs {tuple(h_teacher.shape)}")
    p32 = h_pred.float()
    t32 = h_teacher.float()
    cos = F.cosine_similarity(p32, t32, dim=-1, eps=1e-8)
    cos_loss = (1.0 - cos).mean()
    # Add tiny epsilon inside sqrt for finite gradient at exact zero norm.
    p_norm = torch.sqrt(p32.square().sum(dim=-1) + 1e-12)
    t_norm = torch.sqrt(t32.square().sum(dim=-1) + 1e-12)
    norm_loss = F.smooth_l1_loss(p_norm, t_norm)
    return cos_loss + 0.5 * norm_loss


def eta_variance_loss(
    h_shared: Tensor,
    h_private: Tensor,
    eta_target: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Token-level shared variance-share forcing with exact between/within decomposition in FP32."""
    if h_shared.ndim != 3 or h_private.ndim != 3 or h_shared.shape[:2] != h_private.shape[:2]:
        raise ValueError(
            f"expected 3D tensors with matching (B, M), got {tuple(h_shared.shape)} and {tuple(h_private.shape)}"
        )
    bsz, m_len, _ = h_shared.shape
    if bsz * m_len < 2 or h_shared.shape[-1] < 1 or h_private.shape[-1] < 1:
        raise ValueError(f"need B*M >= 2 and positive dims, got {tuple(h_shared.shape)}, {tuple(h_private.shape)}")
    target = _check_float("eta_target", eta_target, min_val=0.0, strict_min=True, max_val=1.0, strict_max=True)

    s32 = h_shared.float()
    p32 = h_private.float()
    s_flat = s32.reshape(bsz * m_len, -1)
    p_flat = p32.reshape(bsz * m_len, -1)

    mu_s = s_flat.mean(dim=0, keepdim=True)
    mu_p = p_flat.mean(dim=0, keepdim=True)
    e_s = (s_flat - mu_s).square().sum(dim=-1).mean()
    e_p = (p_flat - mu_p).square().sum(dim=-1).mean()
    denom = e_s + e_p + 1e-8
    eta_hat = e_s / denom
    loss = (eta_hat - target).square()

    with torch.no_grad():
        item_means = s32.mean(dim=1)  # (B, k_s)
        global_mean = mu_s.squeeze(0)
        e_between = (item_means - global_mean).square().sum(dim=-1).mean()
        e_within = (s32 - item_means.unsqueeze(1)).square().sum(dim=-1).mean()
        eta_between = e_between / denom
        eta_within = e_within / denom

    return loss, {
        "eta_hat": eta_hat.detach(),
        "eta_between": eta_between.detach(),
        "eta_within": eta_within.detach(),
    }


def _psd_eigvalsh_fp64_cpu(mat: Tensor, *, rel_jitter: float = 1e-5) -> Tensor | None:
    """Eigenvalues (ascending, clamped at 0) of a symmetric PSD matrix, computed in FP64 on CPU LAPACK.

    For no-grad geometry diagnostics. CUDA `eigvalsh` has no bf16 kernel and cuSOLVER can fail on
    ill-conditioned FP32 covariances with repeated eigenvalues, so this always runs on a detached FP64 CPU
    copy. If LAPACK still fails, it retries once with a diagonal jitter of `rel_jitter * mean|diag|`, which is
    subtracted back out. Returns None for a non-square or non-finite input, or when the retry also fails.
    """
    m64 = mat.detach().to(device="cpu", dtype=torch.float64)
    if m64.ndim != 2 or m64.shape[0] != m64.shape[1] or m64.shape[0] < 1:
        return None
    if not bool(torch.isfinite(m64).all()):
        return None
    try:
        return torch.linalg.eigvalsh(m64).clamp(min=0.0)
    except torch.linalg.LinAlgError:
        jitter = float(rel_jitter) * max(float(m64.diagonal().abs().mean().item()), 1e-12)
        eye = torch.eye(m64.shape[0], dtype=torch.float64)
        try:
            return (torch.linalg.eigvalsh(m64 + jitter * eye) - jitter).clamp(min=0.0)
        except torch.linalg.LinAlgError:
            return None


def decorr_rank_loss(
    h_shared: Tensor,
    h_private: Tensor,
    std_floor: float = 1.0,
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    """Cross-block decorrelation + VICReg variance/covariance anti-collapse + geometry diagnostics in FP32.

    Returns `(loss_cross, loss_rank, diagnostics)`. Autocast is disabled inside, so the covariance, both
    losses, and the `eigvalsh` diagnostics stay FP32 even when called from a bf16 autocast region (CUDA
    `eigvalsh` has no bf16 kernel). Callers outside autocast get identical results.
    """
    with torch.autocast(device_type=h_shared.device.type, enabled=False):
        return _decorr_rank_loss_fp32(h_shared, h_private, std_floor)


def _decorr_rank_loss_fp32(
    h_shared: Tensor,
    h_private: Tensor,
    std_floor: float,
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    if h_shared.ndim != 3 or h_private.ndim != 3 or h_shared.shape[:2] != h_private.shape[:2]:
        raise ValueError(
            f"expected 3D tensors with matching (B, M), got {tuple(h_shared.shape)} and {tuple(h_private.shape)}"
        )
    bsz, m_len, k_s = h_shared.shape
    k_p = h_private.shape[-1]
    n_tok = bsz * m_len
    if n_tok < 2 or k_s < 2 or k_p < 1:
        raise ValueError(f"need B*M >= 2, k_s >= 2, k_p >= 1; got {tuple(h_shared.shape)}, {tuple(h_private.shape)}")
    floor = _check_float("std_floor", std_floor, min_val=0.0, strict_min=True)

    s32 = h_shared.float()
    p32 = h_private.float()
    s_flat = s32.reshape(n_tok, k_s)
    p_flat = p32.reshape(n_tok, k_p)

    s_centered = s_flat - s_flat.mean(dim=0, keepdim=True)
    p_centered = p_flat - p_flat.mean(dim=0, keepdim=True)

    # Safe differentiable std (epsilon inside sqrt prevents NaN gradients on zero-variance dims).
    s_std = torch.sqrt(s_centered.square().mean(dim=0) + 1e-10)
    p_std = torch.sqrt(p_centered.square().mean(dim=0) + 1e-10)
    z_s = s_centered / (s_std + 1e-5)
    z_p = p_centered / (p_std + 1e-5)
    c_sp = (z_s.T @ z_p) / float(n_tok)
    loss_cross = c_sp.square().mean()

    # VICReg variance hinge + unbiased off-diagonal covariance penalty on H_shared.
    var_unbiased = s_centered.square().sum(dim=0) / float(n_tok - 1)
    std_unbiased = torch.sqrt(var_unbiased + 1e-10)
    loss_var = F.relu(floor - std_unbiased).mean()

    cov = (s_centered.T @ s_centered) / float(n_tok - 1)
    off_mask = ~torch.eye(k_s, dtype=torch.bool, device=cov.device)
    loss_cov = cov[off_mask].square().sum() / float(k_s)
    loss_rank = loss_var + loss_cov

    with torch.no_grad():
        if m_len >= 2:
            sn = F.normalize(s32, dim=-1, eps=1e-8)
            gram = torch.bmm(sn, sn.transpose(1, 2))  # (B, M, M)
            off_m = ~torch.eye(m_len, dtype=torch.bool, device=gram.device)
            mean_cos = gram[:, off_m].mean()
            within_diversity = 1.0 - mean_cos
        else:
            within_diversity = s32.new_zeros(())

        evals = _psd_eigvalsh_fp64_cpu(cov)
        if evals is None:
            eff_rank = s32.new_full((), float("nan"))
        else:
            eval_sum = evals.sum()
            if float(eval_sum.item()) > 1e-12:
                probs = evals / eval_sum
                pos_probs = probs[probs > 1e-12]
                eff_rank = torch.exp(-(pos_probs * torch.log(pos_probs)).sum()).to(device=s32.device, dtype=torch.float32)
            else:
                eff_rank = s32.new_zeros(())

    return loss_cross, loss_rank, {
        "within_diversity": within_diversity.detach(),
        "eff_rank": eff_rank.detach(),
    }


def token_soft_align_loss(
    z_mod: Tensor,
    y_tok: Tensor,
    y_mask: Tensor | None,
    tau_tok: float = 0.07,
    tau_global: float = 0.07,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Word-to-patch soft attention alignment + symmetric in-batch global InfoNCE + global anchor in FP32."""
    if z_mod.ndim != 3 or y_tok.ndim != 3:
        raise ValueError(f"expected 3D z_mod and y_tok, got {tuple(z_mod.shape)} and {tuple(y_tok.shape)}")
    if z_mod.shape[0] != y_tok.shape[0] or z_mod.shape[-1] != y_tok.shape[-1]:
        raise ValueError(f"batch/dim mismatch: z_mod={tuple(z_mod.shape)} vs y_tok={tuple(y_tok.shape)}")
    bsz, m_len, dim = z_mod.shape
    t_len = y_tok.shape[1]
    if bsz < 1 or m_len < 1 or t_len < 1 or dim < 1:
        raise ValueError(f"empty dimensions not allowed: z_mod={tuple(z_mod.shape)}, y_tok={tuple(y_tok.shape)}")
    tt = _check_float("tau_tok", tau_tok, min_val=0.0, strict_min=True)
    tg = _check_float("tau_global", tau_global, min_val=0.0, strict_min=True)

    if y_mask is not None:
        if y_mask.ndim != 2 or y_mask.shape != (bsz, t_len):
            raise ValueError(f"y_mask must have shape {(bsz, t_len)}, got {tuple(y_mask.shape)}")
        valid_mask = y_mask.bool()
        if not bool(valid_mask.any(dim=1).all()):
            raise ValueError("y_mask has a row with zero valid tokens")
    else:
        valid_mask = torch.ones((bsz, t_len), dtype=torch.bool, device=z_mod.device)

    z32 = z_mod.float()
    y32 = y_tok.float()

    # Word-to-patch soft attention per item (alpha stays differentiable so gradients shape specialization).
    z_unit = F.normalize(z32, dim=-1, eps=1e-8)
    y_unit = F.normalize(y32, dim=-1, eps=1e-8)
    sim = torch.bmm(y_unit, z_unit.transpose(1, 2)) / tt  # (B, T, M)
    alpha = F.softmax(sim, dim=-1)
    z_hat = torch.bmm(alpha, z32)  # (B, T, D)

    z_hat_valid = z_hat[valid_mask]
    y_valid = y32[valid_mask]
    z_hat_u = F.normalize(z_hat_valid, dim=-1, eps=1e-8)
    y_val_u = F.normalize(y_valid, dim=-1, eps=1e-8)
    tok_cos = (1.0 - (z_hat_u * y_val_u).sum(dim=-1)).mean()
    z_hat_norm = torch.linalg.vector_norm(z_hat_valid, dim=-1)
    y_val_norm = torch.linalg.vector_norm(y_valid, dim=-1)
    tok_norm = F.smooth_l1_loss(z_hat_norm / y_val_norm.clamp_min(1e-6), torch.ones_like(z_hat_norm))
    loss_local = tok_cos + 0.5 * tok_norm

    # Global sequence anchor + symmetric in-batch InfoNCE.
    z_bar = z32.mean(dim=1)  # (B, D)
    mask_f = valid_mask.unsqueeze(-1).float()
    y_bar = (y32 * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)  # (B, D)
    z_bar_u = F.normalize(z_bar, dim=-1, eps=1e-8)
    y_bar_u = F.normalize(y_bar, dim=-1, eps=1e-8)
    loss_global_anchor = (1.0 - (z_bar_u * y_bar_u).sum(dim=-1)).mean()

    if bsz > 1:
        logits = (z_bar_u @ y_bar_u.T) / tg
        targets = torch.arange(bsz, device=z32.device)
        loss_nce = 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))
    else:
        loss_nce = z32.new_zeros(())

    total = loss_local + loss_global_anchor + loss_nce
    return total, {
        "loss_local": loss_local.detach(),
        "tok_cos": tok_cos.detach(),
        "tok_norm": tok_norm.detach(),
        "loss_global_anchor": loss_global_anchor.detach(),
        "loss_nce": loss_nce.detach(),
    }


def compute_eta_forcing_losses(
    head: EtaForcingHead,
    h_student: Tensor,
    h_teacher: Tensor,
    y_tok: Tensor | None = None,
    y_mask: Tensor | None = None,
    paired_mask: Tensor | None = None,
) -> dict[str, Tensor]:
    """Combined v2 loss supporting fully paired, mixed paired/unpaired, and SSL-only batches."""
    cfg = head.config
    h_shared, h_private = head.split_tokens(h_student)
    h_rec = head.reconstruct_ssl(h_student)

    loss_ssl = ssl_preservation_loss(h_rec, h_teacher)
    loss_eta, eta_diag = eta_variance_loss(h_shared, h_private, cfg.eta_target)
    loss_decorr, loss_rank, geom_diag = decorr_rank_loss(h_shared, h_private, cfg.std_floor)

    bsz = h_student.shape[0]
    if y_tok is None:
        loss_tok_align = h_student.new_zeros((), dtype=torch.float32)
    else:
        if paired_mask is not None:
            if paired_mask.ndim != 1 or paired_mask.shape[0] != bsz:
                raise ValueError(f"paired_mask must have shape ({bsz},), got {tuple(paired_mask.shape)}")
            pm = paired_mask.bool()
            if bool(pm.any()):
                z_pair = head.project_shared(h_shared[pm])
                y_pair = y_tok[pm]
                m_pair = None if y_mask is None else y_mask[pm]
                loss_tok_align, _ = token_soft_align_loss(
                    z_pair, y_pair, m_pair, tau_tok=cfg.tau_tok, tau_global=cfg.tau_global
                )
            else:
                loss_tok_align = h_student.new_zeros((), dtype=torch.float32)
        else:
            z_all = head.project_shared(h_shared)
            loss_tok_align, _ = token_soft_align_loss(
                z_all, y_tok, y_mask, tau_tok=cfg.tau_tok, tau_global=cfg.tau_global
            )

    loss_total = (
        cfg.w_ssl * loss_ssl
        + cfg.w_tok_align * loss_tok_align
        + cfg.w_eta * loss_eta
        + cfg.w_decorr * loss_decorr
        + cfg.w_rank * loss_rank
    )
    return {
        "loss_total": loss_total,
        "loss_ssl": loss_ssl,
        "loss_tok_align": loss_tok_align,
        "loss_eta": loss_eta,
        "loss_decorr": loss_decorr,
        "loss_rank": loss_rank,
        "eta_hat": eta_diag["eta_hat"],
        "eta_between": eta_diag["eta_between"],
        "eta_within": eta_diag["eta_within"],
        "within_diversity": geom_diag["within_diversity"],
        "eff_rank": geom_diag["eff_rank"],
    }
