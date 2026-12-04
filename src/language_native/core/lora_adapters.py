"""Low-rank dual-block LoRA adapters and post-LayerNorm output-stream shared residuals.

Supports zero-confounder single vs dual gradient-routed LoRA comparison (identical
two-block physical layout and Step-0 initialization) and output-stream shared-subspace
residual adaptation with exact private-subspace invariance.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Literal

import torch
from torch import Tensor, nn
import torch.nn.functional as F

ADAPTER_MODES: tuple[str, ...] = ("none", "single_lora", "dual_lora", "res_shared")
LORA_ROUTING_MODES: tuple[str, ...] = ("single", "dual")

__all__ = [
    "ADAPTER_MODES",
    "LORA_ROUTING_MODES",
    "DualBlockLoRALinear",
    "OutputStreamSharedResidual",
    "resolve_lora_ranks",
    "inject_dual_block_lora",
    "iter_lora_modules",
    "lora_align_parameters",
    "lora_priv_parameters",
    "lora_all_parameters",
    "collect_lora_diagnostics",
    "backward_with_dual_lora_routing",
]


def _validate_int(name: str, val: object, min_val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        raise ValueError(f"{name} must be int >= {min_val}, got {val!r}")
    return val


def resolve_lora_ranks(adapter_mode: str, lora_rank: int, lora_rank_priv: int = -1) -> tuple[int, int]:
    """Resolve ``(rank_a, rank_p)`` with matched two-block layout for single vs dual LoRA parity."""
    if adapter_mode not in ("single_lora", "dual_lora"):
        raise ValueError(f"resolve_lora_ranks expects 'single_lora' or 'dual_lora', got {adapter_mode!r}")
    total = _validate_int("lora_rank", lora_rank, 1)
    if isinstance(lora_rank_priv, bool) or not isinstance(lora_rank_priv, int):
        raise ValueError(f"lora_rank_priv must be int, got {lora_rank_priv!r}")

    if adapter_mode == "dual_lora":
        rank_p = (total // 2) if lora_rank_priv < 0 else lora_rank_priv
        rank_a = total - rank_p
        if rank_a < 1 or rank_p < 1:
            raise ValueError(
                f"dual_lora requires rank_a >= 1 and rank_p >= 1, got total={total}, rank_priv={rank_p}"
            )
        return rank_a, rank_p

    if lora_rank_priv >= 0:
        rank_p = lora_rank_priv
        rank_a = total - rank_p
        if rank_a < 1 or rank_p < 0:
            raise ValueError(
                f"single_lora requires rank_a >= 1 and rank_p >= 0, got total={total}, rank_priv={rank_p}"
            )
        return rank_a, rank_p

    if total >= 2 and (total % 2 == 0):
        return total // 2, total // 2
    return total, 0


class DualBlockLoRALinear(nn.Module):
    """Frozen linear layer augmented with two low-rank blocks ``(A_a, B_a)`` and ``(A_p, B_p)``.

    Both ``routing_mode='single'`` and ``routing_mode='dual'`` share the exact same
    two-block parameterization and Step-0 initialization (``B_a = 0, B_p = 0``), ensuring
    zero-confounder parity between matched-rank single LoRA and gradient-routed dual LoRA.
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        rank_a: int,
        rank_p: int = 0,
        *,
        alpha: float | None = None,
        routing_mode: Literal["single", "dual"] = "single",
    ) -> None:
        super().__init__()
        if not isinstance(base_linear, nn.Linear):
            raise TypeError(f"base_linear must be nn.Linear, got {type(base_linear).__name__}")
        if routing_mode not in LORA_ROUTING_MODES:
            raise ValueError(f"unsupported routing_mode {routing_mode!r}; expected one of {LORA_ROUTING_MODES}")
        ra = _validate_int("rank_a", rank_a, 1)
        rp = _validate_int("rank_p", rank_p, 0)
        if routing_mode == "dual" and rp < 1:
            raise ValueError(f"routing_mode='dual' requires rank_p >= 1, got {rp}")

        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad_(False)

        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.rank_a = ra
        self.rank_p = rp
        self.rank_total = ra + rp
        self.routing_mode: Literal["single", "dual"] = routing_mode
        if alpha is None or float(alpha) <= 0.0:
            self.alpha = float(self.rank_total)
        else:
            self.alpha = float(alpha)
        self.scaling = float(self.alpha) / float(self.rank_total)

        dev = base_linear.weight.device
        a_init = torch.empty((self.rank_total, self.in_features), device=dev, dtype=torch.float32)
        nn.init.kaiming_uniform_(a_init, a=math.sqrt(5.0))

        self.A_a = nn.Parameter(a_init[:ra].clone())
        self.B_a = nn.Parameter(torch.zeros((self.out_features, ra), device=dev, dtype=torch.float32))
        if rp > 0:
            self.A_p: nn.Parameter | None = nn.Parameter(a_init[ra:].clone())
            self.B_p: nn.Parameter | None = nn.Parameter(
                torch.zeros((self.out_features, rp), device=dev, dtype=torch.float32)
            )
        else:
            self.register_parameter("A_p", None)
            self.register_parameter("B_p", None)

    def forward(self, x: Tensor) -> Tensor:
        base_out = self.base_linear(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            x32 = x.float()
            delta = F.linear(F.linear(x32, self.A_a.float()), self.B_a.float())
            if self.A_p is not None and self.B_p is not None:
                delta = delta + F.linear(F.linear(x32, self.A_p.float()), self.B_p.float())
            scaled = delta * self.scaling
        return base_out + scaled.to(dtype=base_out.dtype)

    def align_parameters(self) -> list[nn.Parameter]:
        params = [self.A_a, self.B_a]
        if self.routing_mode == "single" and self.A_p is not None and self.B_p is not None:
            params.extend([self.A_p, self.B_p])
        return params

    def priv_parameters(self) -> list[nn.Parameter]:
        if self.routing_mode == "dual" and self.A_p is not None and self.B_p is not None:
            return [self.A_p, self.B_p]
        return []

    @torch.no_grad()
    def effective_deltas(self) -> tuple[Tensor, Tensor | None]:
        """Return scaled FP32 effective update matrices ``(M_a, M_p)`` of shape ``(out, in)``."""
        ma = (self.B_a.detach().float() @ self.A_a.detach().float()) * self.scaling
        if self.A_p is not None and self.B_p is not None:
            mp = (self.B_p.detach().float() @ self.A_p.detach().float()) * self.scaling
        else:
            mp = None
        return ma, mp


class OutputStreamSharedResidual(nn.Module):
    """Post-LayerNorm output-stream shared residual ``h' = h_0 + ((h_0 @ A) @ B_s) @ U_s^T``.

    Zero-initialized ``B_s`` gives exact identity at Step 0, and projecting through ``U_s^T``
    guarantees ``U_p^T h' == U_p^T h_0`` per input for arbitrary finite steps.
    """

    def __init__(self, feature_dim: int, shared_dim: int, rank: int) -> None:
        super().__init__()
        self.feature_dim = _validate_int("feature_dim", feature_dim, 2)
        self.shared_dim = _validate_int("shared_dim", shared_dim, 1)
        if self.shared_dim >= self.feature_dim:
            raise ValueError(f"shared_dim ({self.shared_dim}) must be < feature_dim ({self.feature_dim})")
        self.rank = _validate_int("rank", rank, 1)

        self.A = nn.Parameter(torch.empty((self.feature_dim, self.rank), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5.0))
        self.B_s = nn.Parameter(torch.zeros((self.rank, self.shared_dim), dtype=torch.float32))

    def forward(self, h_0: Tensor, frame: Tensor | None = None) -> Tensor:
        if h_0.shape[-1] != self.feature_dim:
            raise ValueError(f"expected last dim {self.feature_dim}, got {tuple(h_0.shape)}")
        with torch.autocast(device_type=h_0.device.type, enabled=False):
            h32 = h_0.float()
            delta_s = (h32 @ self.A.float()) @ self.B_s.float()
            if frame is not None:
                u_s = frame.float()[:, : self.shared_dim]
                return h32 + delta_s @ u_s.T
            zeros_p = delta_s.new_zeros((*delta_s.shape[:-1], self.feature_dim - self.shared_dim))
            return h32 + torch.cat((delta_s, zeros_p), dim=-1)


def _replace_linears_in_module(
    root: nn.Module,
    *,
    prefix: str,
    rank_a: int,
    rank_p: int,
    alpha: float | None,
    routing_mode: Literal["single", "dual"],
    replaced: list[str],
) -> None:
    for name, child in list(root.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name
        if isinstance(child, DualBlockLoRALinear):
            continue
        if isinstance(child, nn.Linear):
            wrapped = DualBlockLoRALinear(
                child,
                rank_a=rank_a,
                rank_p=rank_p,
                alpha=alpha,
                routing_mode=routing_mode,
            )
            setattr(root, name, wrapped)
            replaced.append(full_name)
        else:
            _replace_linears_in_module(
                child,
                prefix=full_name,
                rank_a=rank_a,
                rank_p=rank_p,
                alpha=alpha,
                routing_mode=routing_mode,
                replaced=replaced,
            )


def inject_dual_block_lora(
    encoder: nn.Module,
    *,
    rank_a: int,
    rank_p: int = 0,
    alpha: float | None = None,
    routing_mode: Literal["single", "dual"] = "single",
) -> list[str]:
    """Freeze all encoder weights and inject ``DualBlockLoRALinear`` into ``encoder.student_layers``."""
    student_layers = getattr(encoder, "student_layers", None)
    if not isinstance(student_layers, nn.ModuleList) or len(student_layers) == 0:
        raise ValueError("inject_dual_block_lora requires encoder with non-empty student_layers (unfreeze_top_k >= 1)")

    for p in encoder.parameters():
        p.requires_grad_(False)

    replaced: list[str] = []
    for idx, blk in enumerate(student_layers):
        _replace_linears_in_module(
            blk,
            prefix=f"student_layers.{idx}",
            rank_a=rank_a,
            rank_p=rank_p,
            alpha=alpha,
            routing_mode=routing_mode,
            replaced=replaced,
        )
    if not replaced:
        raise ValueError("inject_dual_block_lora found no nn.Linear layers inside encoder.student_layers")
    return replaced


def iter_lora_modules(module: nn.Module) -> list[DualBlockLoRALinear]:
    return [m for m in module.modules() if isinstance(m, DualBlockLoRALinear)]


def lora_align_parameters(module: nn.Module) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for m in iter_lora_modules(module):
        params.extend(m.align_parameters())
    return params


def lora_priv_parameters(module: nn.Module) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for m in iter_lora_modules(module):
        params.extend(m.priv_parameters())
    return params


def lora_all_parameters(module: nn.Module) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for m in iter_lora_modules(module):
        params.extend(m.align_parameters())
        params.extend(m.priv_parameters())
    return params


@torch.no_grad()
def collect_lora_diagnostics(module: nn.Module) -> dict[str, float]:
    """Aggregate Frobenius/spectral/tug-of-war diagnostics across all injected LoRA layers."""
    mods = iter_lora_modules(module)
    if not mods:
        return {}
    rel_norms: list[float] = []
    stable_ranks: list[float] = []
    ma_norms: list[float] = []
    mp_norms: list[float] = []
    cos_vals: list[float] = []
    sum_norms: list[float] = []
    n_params = 0

    for m in mods:
        n_params += sum(p.numel() for p in m.align_parameters()) + sum(p.numel() for p in m.priv_parameters())
        w0_norm = float(m.base_linear.weight.detach().float().norm().item())
        ma, mp = m.effective_deltas()
        ma_n = float(ma.norm().item())
        ma_norms.append(ma_n)
        if mp is not None:
            mp_n = float(mp.norm().item())
            m_tot = ma + mp
            cos = float((ma * mp).sum().item() / max(ma_n * mp_n, 1e-12)) if (ma_n > 0.0 and mp_n > 0.0) else 0.0
        else:
            mp_n = 0.0
            m_tot = ma
            cos = 0.0
        mp_norms.append(mp_n)
        cos_vals.append(cos)

        tot_n = float(m_tot.norm().item())
        sum_norms.append(tot_n)
        rel_norms.append(tot_n / max(w0_norm, 1e-12))
        if tot_n > 1e-12:
            s_max = float(torch.linalg.svdvals(m_tot)[0].item())
            stable_ranks.append((tot_n * tot_n) / max(s_max * s_max, 1e-24))
        else:
            stable_ranks.append(0.0)

    n_mod = float(len(mods))
    return {
        "lora_rel_delta_norm": round(sum(rel_norms) / n_mod, 6),
        "lora_stable_rank": round(sum(stable_ranks) / n_mod, 6),
        "lora_ma_norm": round(sum(ma_norms) / n_mod, 6),
        "lora_mp_norm": round(sum(mp_norms) / n_mod, 6),
        "lora_ma_mp_cos": round(sum(cos_vals) / n_mod, 6),
        "lora_sum_norm": round(sum(sum_norms) / n_mod, 6),
        "lora_n_modules": n_mod,
        "lora_n_params": float(n_params),
    }


def backward_with_dual_lora_routing(
    loss_align_geom: Tensor,
    loss_ssl: Tensor,
    align_and_head_params: Sequence[nn.Parameter],
    priv_params: Sequence[nn.Parameter],
) -> None:
    """Exact single-forward routed backward: ``loss_align_geom -> align+head``, ``loss_ssl -> priv``."""
    align_list = [p for p in align_and_head_params if p.requires_grad]
    priv_list = [p for p in priv_params if p.requires_grad]

    if align_list and loss_align_geom.requires_grad:
        grads_a = torch.autograd.grad(
            loss_align_geom,
            align_list,
            retain_graph=bool(priv_list and loss_ssl.requires_grad),
            allow_unused=True,
        )
        for p, g in zip(align_list, grads_a):
            if g is not None:
                p.grad = g.detach() if p.grad is None else (p.grad + g.detach())

    if priv_list and loss_ssl.requires_grad:
        grads_p = torch.autograd.grad(
            loss_ssl,
            priv_list,
            retain_graph=False,
            allow_unused=True,
        )
        for p, g in zip(priv_list, grads_p):
            if g is not None:
                p.grad = g.detach() if p.grad is None else (p.grad + g.detach())
