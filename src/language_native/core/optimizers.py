"""Hybrid NorMuon / Muon and AdamW optimizer builders and WSD schedule for Language-Native alignment."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import math
from typing import Any

import torch
from torch import Tensor, nn

OPTIMIZER_CHOICES: tuple[str, ...] = ("adamw", "muon")
ADJUST_LR_MODES: tuple[str, ...] = ("original", "match_rms_adamw")
POLAR_METHODS: tuple[str, ...] = ("ns5", "polar_express")
MUON_VARIANTS: tuple[str, ...] = ("muon", "normuon")
MUON_SCOPES: tuple[str, ...] = ("trunk", "head", "lora", "all_2d")

_EMBEDDING_PARAM_HINTS: tuple[str, ...] = (
    "embed",
    "tok_embeddings",
    "pos_embed",
    "patch_embed",
    "lm_head",
    "wte",
    "wpe",
)

# Raw 5-step Polar Express polynomial coefficients before applying safety factor k=1.01.
_POLAR_EXPRESS_COEFFS_RAW: tuple[tuple[float, float, float], ...] = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)
_POLAR_EXPRESS_SAFETY: float = 1.01
_POLAR_EXPRESS_COEFFS: tuple[tuple[float, float, float], ...] = tuple(
    (
        a / _POLAR_EXPRESS_SAFETY,
        b / (_POLAR_EXPRESS_SAFETY**3),
        c / (_POLAR_EXPRESS_SAFETY**5),
    )
    for a, b, c in _POLAR_EXPRESS_COEFFS_RAW
)

__all__ = [
    "ADJUST_LR_MODES",
    "HybridMuon",
    "MUON_SCOPES",
    "MUON_VARIANTS",
    "OPTIMIZER_CHOICES",
    "POLAR_METHODS",
    "build_ln_alignment_optimizer",
    "build_optimizer",
    "excluded_muon_param_ids",
    "muon_rms_scale",
    "split_scoped_param_group",
    "wsd_lr_multiplier",
    "zeropower_via_newtonschulz5",
    "zeropower_via_polar_express5",
]


def muon_rms_scale(rows: int, cols: int, *, adjust_lr_fn: str = "original") -> float:
    """Compute update RMS scaling factor for a 2D (rows x cols) matrix under Muon."""
    if adjust_lr_fn not in ADJUST_LR_MODES:
        raise ValueError(f"unsupported adjust_lr_fn {adjust_lr_fn!r}; expected one of {ADJUST_LR_MODES}")
    if adjust_lr_fn == "match_rms_adamw":
        return 0.2 * math.sqrt(float(max(int(rows), int(cols))))
    return math.sqrt(max(1.0, float(rows) / float(cols)))


def _is_embedding_or_head_name(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in _EMBEDDING_PARAM_HINTS)


def excluded_muon_param_ids(module: nn.Module) -> set[int]:
    """Return parameter ids belonging to embeddings or normalization modules."""
    excluded: set[int] = set()
    for mod in module.modules():
        if isinstance(mod, nn.Embedding) or "norm" in type(mod).__name__.lower():
            for p in mod.parameters(recurse=False):
                excluded.add(id(p))
    for name, param in module.named_parameters():
        if _is_embedding_or_head_name(name):
            excluded.add(id(param))
    return excluded


def split_scoped_param_group(
    params: Sequence[Tensor],
    *,
    lr: float,
    weight_decay: float,
    allow_muon: bool,
    excluded_ids: set[int],
) -> list[dict[str, Any]]:
    """Split a parameter sequence into Muon-eligible 2D weights and AdamW remainder groups."""
    if not params:
        return []
    if not allow_muon:
        return [{"params": list(params), "lr": float(lr), "weight_decay": float(weight_decay), "use_muon": False}]
    muon_eligible = [p for p in params if p.ndim == 2 and id(p) not in excluded_ids]
    adam_rest = [p for p in params if not (p.ndim == 2 and id(p) not in excluded_ids)]
    groups: list[dict[str, Any]] = []
    if muon_eligible:
        groups.append({"params": muon_eligible, "lr": float(lr), "weight_decay": float(weight_decay), "use_muon": True})
    if adam_rest:
        groups.append({"params": adam_rest, "lr": float(lr), "weight_decay": float(weight_decay), "use_muon": False})
    return groups


def _validate_muon_options(
    *,
    ns_steps: int,
    polar_method: str,
    muon_variant: str,
    normuon_beta2: float,
) -> None:
    if isinstance(ns_steps, bool) or not isinstance(ns_steps, int) or ns_steps < 1:
        raise ValueError(f"ns_steps must be int >= 1, got {ns_steps!r}")
    if polar_method not in POLAR_METHODS:
        raise ValueError(f"unsupported polar_method {polar_method!r}; expected one of {POLAR_METHODS}")
    if polar_method == "polar_express" and ns_steps != 5:
        raise ValueError(f"polar_express requires ns_steps == 5, got {ns_steps!r}")
    if muon_variant not in MUON_VARIANTS:
        raise ValueError(f"unsupported muon_variant {muon_variant!r}; expected one of {MUON_VARIANTS}")
    if (
        isinstance(normuon_beta2, bool)
        or not isinstance(normuon_beta2, (int, float))
        or not math.isfinite(float(normuon_beta2))
        or not (0.0 <= float(normuon_beta2) < 1.0)
    ):
        raise ValueError(f"normuon_beta2 must be in [0, 1), got {normuon_beta2!r}")


def zeropower_via_newtonschulz5(
    grad: Tensor,
    *,
    steps: int = 5,
    eps: float = 1e-7,
) -> Tensor:
    """Approximate the polar orthogonal factor U V^T of a 2D gradient via 5-step quintic Newton-Schulz."""
    if grad.ndim < 2:
        raise ValueError(f"zeropower_via_newtonschulz5 requires ndim >= 2, got shape {tuple(grad.shape)}")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError(f"steps must be int >= 1, got {steps!r}")
    if eps <= 0.0 or not math.isfinite(float(eps)):
        raise ValueError(f"eps must be positive and finite, got {eps!r}")

    a, b, c = 3.4445, -4.7750, 2.0315
    x = grad.detach().float()
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.transpose(-2, -1)

    norm = x.norm(dim=(-2, -1), keepdim=True)
    x = x / norm.clamp_min(float(eps))

    for _ in range(steps):
        gram = x @ x.transpose(-2, -1)
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x

    if transposed:
        x = x.transpose(-2, -1)
    return x


def zeropower_via_polar_express5(
    grad: Tensor,
    *,
    steps: int = 5,
    eps: float = 1e-7,
) -> Tensor:
    """Approximate the polar orthogonal factor U V^T via fixed 5-step Polar Express polynomials."""
    if grad.ndim < 2:
        raise ValueError(f"zeropower_via_polar_express5 requires ndim >= 2, got shape {tuple(grad.shape)}")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps != 5:
        raise ValueError(f"zeropower_via_polar_express5 requires steps == 5, got {steps!r}")
    if eps <= 0.0 or not math.isfinite(float(eps)):
        raise ValueError(f"eps must be positive and finite, got {eps!r}")

    x = grad.detach().float()
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.transpose(-2, -1)

    norm = x.norm(dim=(-2, -1), keepdim=True)
    x = x / (_POLAR_EXPRESS_SAFETY * norm + float(eps))

    for a, b, c in _POLAR_EXPRESS_COEFFS:
        gram = x @ x.transpose(-2, -1)
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x

    if transposed:
        x = x.transpose(-2, -1)
    return x


class HybridMuon(torch.optim.Optimizer):
    """Unified optimizer running Newton-Schulz/Polar-Express Muon/NorMuon on 2D matrices and AdamW elsewhere."""

    def __init__(
        self,
        params: Iterable[Any],
        *,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        muon_momentum: float = 0.95,
        ns_steps: int = 5,
        nesterov: bool = True,
        adjust_lr_fn: str = "original",
        polar_method: str = "ns5",
        muon_variant: str = "muon",
        normuon_beta2: float = 0.95,
        cautious_wd: bool = False,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        if lr <= 0.0 or not math.isfinite(float(lr)):
            raise ValueError(f"lr must be positive and finite, got {lr!r}")
        if weight_decay < 0.0 or not math.isfinite(float(weight_decay)):
            raise ValueError(f"weight_decay must be >= 0 and finite, got {weight_decay!r}")
        if not (0.0 <= muon_momentum < 1.0):
            raise ValueError(f"muon_momentum must be in [0, 1), got {muon_momentum!r}")
        _validate_muon_options(
            ns_steps=ns_steps,
            polar_method=polar_method,
            muon_variant=muon_variant,
            normuon_beta2=normuon_beta2,
        )
        if adjust_lr_fn not in ADJUST_LR_MODES:
            raise ValueError(f"unsupported adjust_lr_fn {adjust_lr_fn!r}; expected one of {ADJUST_LR_MODES}")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"betas must lie in [0, 1), got {betas!r}")
        if eps <= 0.0 or not math.isfinite(float(eps)):
            raise ValueError(f"eps must be positive and finite, got {eps!r}")

        defaults = {
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "muon_momentum": float(muon_momentum),
            "ns_steps": int(ns_steps),
            "nesterov": bool(nesterov),
            "adjust_lr_fn": str(adjust_lr_fn),
            "polar_method": str(polar_method),
            "muon_variant": str(muon_variant),
            "normuon_beta2": float(normuon_beta2),
            "cautious_wd": bool(cautious_wd),
            "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps),
            "use_muon": False,
        }
        super().__init__(params, defaults)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load optimizer state while keeping NorMuon's per-row normuon_v buffer in FP32."""
        normuon_v_saved: dict[Tensor, Tensor] = {}
        saved_state = state_dict.get("state", {})
        if isinstance(saved_state, Mapping):
            for group, saved_group in zip(self.param_groups, state_dict.get("param_groups", ())):
                for param, saved_id in zip(group["params"], saved_group.get("params", ())):
                    entry = saved_state.get(saved_id)
                    if isinstance(entry, Mapping) and "normuon_v" in entry:
                        raw_v = entry["normuon_v"]
                        if isinstance(raw_v, Tensor):
                            normuon_v_saved[param] = raw_v
        super().load_state_dict(state_dict)
        for param, raw_v in normuon_v_saved.items():
            self.state[param]["normuon_v"] = raw_v.detach().to(device=param.device, dtype=torch.float32).clone()

    @torch.no_grad()
    def step(self, closure: Any = None) -> Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            use_muon = bool(group.get("use_muon", False))
            beta1, beta2 = group["betas"]
            adam_eps = float(group["eps"])
            momentum = float(group["muon_momentum"])
            ns_steps = int(group["ns_steps"])
            nesterov = bool(group["nesterov"])
            polar_method = str(group.get("polar_method", "ns5"))
            muon_variant = str(group.get("muon_variant", "muon"))
            normuon_beta2 = float(group.get("normuon_beta2", 0.95))
            cautious_wd = bool(group.get("cautious_wd", False))

            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("HybridMuon does not support sparse gradients")

                state = self.state[p]
                if use_muon and p.ndim == 2:
                    if wd != 0.0 and not cautious_wd:
                        p.mul_(1.0 - lr * wd)
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = torch.zeros_like(grad)
                        state["momentum_buffer"] = buf
                    buf.lerp_(grad, 1.0 - momentum)
                    update = grad.lerp(buf, momentum) if nesterov else buf
                    orth = (
                        zeropower_via_polar_express5(update, steps=ns_steps)
                        if polar_method == "polar_express"
                        else zeropower_via_newtonschulz5(update, steps=ns_steps)
                    )
                    if muon_variant == "normuon":
                        expected_shape = (int(p.size(-2)), 1)
                        v = state.get("normuon_v")
                        if v is None or tuple(v.shape) != expected_shape or v.dtype != torch.float32:
                            v = torch.zeros(expected_shape, device=p.device, dtype=torch.float32)
                            state["normuon_v"] = v
                        o32 = orth.float()
                        v.mul_(normuon_beta2).add_(
                            o32.square().mean(dim=-1, keepdim=True),
                            alpha=1.0 - normuon_beta2,
                        )
                        t_norm = o32 / (v.sqrt() + adam_eps)
                        o_eff = t_norm * (o32.norm() / t_norm.norm().clamp_min(adam_eps))
                    else:
                        o_eff = orth
                    adj_mode = str(group.get("adjust_lr_fn", "original"))
                    rms_scale = muon_rms_scale(int(p.size(-2)), int(p.size(-1)), adjust_lr_fn=adj_mode)
                    step_u = o_eff.to(dtype=p.dtype) * rms_scale
                    if cautious_wd and wd != 0.0:
                        mask = (step_u * p >= 0).to(dtype=p.dtype)
                        p.add_(step_u + wd * mask * p, alpha=-lr)
                    else:
                        p.add_(step_u, alpha=-lr)
                else:
                    if wd != 0.0 and not cautious_wd:
                        p.mul_(1.0 - lr * wd)
                    if not state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    exp_avg: Tensor = state["exp_avg"]
                    exp_avg_sq: Tensor = state["exp_avg_sq"]
                    g32 = grad.float() if p.dtype != grad.dtype else grad
                    exp_avg.mul_(beta1).add_(g32.to(dtype=exp_avg.dtype), alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(
                        g32.to(dtype=exp_avg_sq.dtype),
                        g32.to(dtype=exp_avg_sq.dtype),
                        value=1.0 - beta2,
                    )
                    step_n = int(state["step"])
                    bias_correction1 = 1.0 - (beta1**step_n)
                    bias_correction2 = 1.0 - (beta2**step_n)
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(adam_eps)
                    if cautious_wd:
                        step_u = ((exp_avg / bias_correction1) / denom).to(dtype=p.dtype)
                        if wd != 0.0:
                            mask = (step_u * p >= 0).to(dtype=p.dtype)
                            p.add_(step_u + wd * mask * p, alpha=-lr)
                        else:
                            p.add_(step_u, alpha=-lr)
                    else:
                        step_size = lr / bias_correction1
                        p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


def _normalize_param_groups(
    model_or_params: nn.Module | Iterable[Any],
    *,
    lr: float,
    weight_decay: float,
    keep_explicit_groups: bool,
) -> list[dict[str, Any]]:
    seen_ids: set[int] = set()
    groups: list[dict[str, Any]] = []

    if isinstance(model_or_params, nn.Module):
        emb_param_ids = {
            id(mod.weight)
            for mod in model_or_params.modules()
            if isinstance(mod, nn.Embedding) and getattr(mod, "weight", None) is not None
        }
        decay_2d: list[Tensor] = []
        adam_rest: list[Tensor] = []
        for name, param in model_or_params.named_parameters():
            if not param.requires_grad or id(param) in seen_ids:
                continue
            seen_ids.add(id(param))
            if param.ndim == 2 and id(param) not in emb_param_ids and not _is_embedding_or_head_name(name):
                decay_2d.append(param)
            else:
                adam_rest.append(param)
        if decay_2d:
            groups.append({"params": decay_2d, "lr": float(lr), "weight_decay": float(weight_decay), "_muon_ok": True})
        if adam_rest:
            groups.append({"params": adam_rest, "lr": float(lr), "weight_decay": 0.0, "_muon_ok": False})
        return groups

    items = list(model_or_params)
    if not items:
        raise ValueError("build_optimizer received an empty parameter list")

    if isinstance(items[0], Mapping):
        for raw_g in items:
            if not isinstance(raw_g, Mapping) or "params" not in raw_g:
                raise ValueError("param group mappings must each contain a 'params' key")
            g_lr = float(raw_g.get("lr", lr))
            g_wd = float(raw_g.get("weight_decay", weight_decay))
            explicit_muon = raw_g.get("use_muon")
            raw_params = raw_g["params"]
            plist = [raw_params] if isinstance(raw_params, Tensor) else list(raw_params)
            if keep_explicit_groups:
                filtered = [p for p in plist if p.requires_grad and id(p) not in seen_ids]
                seen_ids.update(id(p) for p in filtered)
                if filtered:
                    groups.append({"params": filtered, "lr": g_lr, "weight_decay": g_wd})
                continue
            muon_p: list[Tensor] = []
            adam_p: list[Tensor] = []
            for p in plist:
                if not p.requires_grad or id(p) in seen_ids:
                    continue
                seen_ids.add(id(p))
                if explicit_muon is False:
                    adam_p.append(p)
                elif p.ndim == 2:
                    muon_p.append(p)
                else:
                    adam_p.append(p)
            if muon_p:
                groups.append({"params": muon_p, "lr": g_lr, "weight_decay": g_wd, "_muon_ok": True})
            if adam_p:
                groups.append({"params": adam_p, "lr": g_lr, "weight_decay": g_wd, "_muon_ok": False})
        return groups

    decay_2d = []
    adam_rest = []
    for p in items:
        if not isinstance(p, Tensor):
            raise TypeError(f"expected Tensor or param group dict, got {type(p).__name__}")
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        if p.ndim == 2:
            decay_2d.append(p)
        else:
            adam_rest.append(p)
    if decay_2d:
        groups.append({"params": decay_2d, "lr": float(lr), "weight_decay": float(weight_decay), "_muon_ok": True})
    if adam_rest:
        groups.append({"params": adam_rest, "lr": float(lr), "weight_decay": 0.0, "_muon_ok": False})
    return groups


def build_optimizer(
    model_or_params: nn.Module | Iterable[Any],
    optimizer: str = "adamw",
    *,
    lr: float = 1e-4,
    weight_decay: float = 0.01,
    muon_lr: float | None = None,
    muon_momentum: float = 0.95,
    ns_steps: int = 5,
    adjust_lr_fn: str = "original",
    polar_method: str = "ns5",
    muon_variant: str = "muon",
    normuon_beta2: float = 0.95,
    cautious_wd: bool = False,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    fused: bool | None = None,
) -> torch.optim.Optimizer:
    """Build either standard/CWD AdamW or HybridMuon (2D NS/Polar-Express Muon/NorMuon + 1D/embedding AdamW)."""
    opt_name = str(optimizer).strip().lower()
    if opt_name not in OPTIMIZER_CHOICES:
        raise ValueError(f"unsupported optimizer {optimizer!r}; expected one of {OPTIMIZER_CHOICES}")
    if adjust_lr_fn not in ADJUST_LR_MODES:
        raise ValueError(f"unsupported adjust_lr_fn {adjust_lr_fn!r}; expected one of {ADJUST_LR_MODES}")
    _validate_muon_options(
        ns_steps=ns_steps,
        polar_method=polar_method,
        muon_variant=muon_variant,
        normuon_beta2=normuon_beta2,
    )
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or lr <= 0.0 or not math.isfinite(float(lr)):
        raise ValueError(f"lr must be positive and finite, got {lr!r}")
    if muon_lr is not None and (
        isinstance(muon_lr, bool)
        or not isinstance(muon_lr, (int, float))
        or muon_lr <= 0.0
        or not math.isfinite(float(muon_lr))
    ):
        raise ValueError(f"muon_lr must be positive and finite when set, got {muon_lr!r}")

    if opt_name == "adamw":
        groups = _normalize_param_groups(
            model_or_params,
            lr=float(lr),
            weight_decay=float(weight_decay),
            keep_explicit_groups=True,
        )
        clean_groups = [
            {"params": g["params"], "lr": float(g["lr"]), "weight_decay": float(g["weight_decay"])}
            for g in groups
            if g["params"]
        ]
        if not clean_groups:
            raise ValueError("no trainable parameters provided to build_optimizer")
        if cautious_wd:
            cwd_groups = [dict(g, use_muon=False) for g in clean_groups]
            return HybridMuon(
                cwd_groups,
                lr=float(lr),
                weight_decay=float(weight_decay),
                muon_momentum=float(muon_momentum),
                ns_steps=ns_steps,
                adjust_lr_fn=str(adjust_lr_fn),
                polar_method=str(polar_method),
                muon_variant=str(muon_variant),
                normuon_beta2=float(normuon_beta2),
                cautious_wd=True,
                betas=betas,
                eps=float(eps),
            )
        kwargs: dict[str, Any] = {"lr": float(lr), "betas": betas, "eps": float(eps)}
        if fused is not None:
            all_cuda = all(p.is_cuda for g in clean_groups for p in g["params"])
            kwargs["fused"] = bool(fused and all_cuda)
        return torch.optim.AdamW(clean_groups, **kwargs)

    groups = _normalize_param_groups(
        model_or_params,
        lr=float(lr),
        weight_decay=float(weight_decay),
        keep_explicit_groups=False,
    )
    muon_groups: list[dict[str, Any]] = []
    for g in groups:
        if not g["params"]:
            continue
        is_muon = bool(g.get("_muon_ok", False))
        g_lr = float(muon_lr) if (is_muon and muon_lr is not None) else float(g["lr"])
        muon_groups.append(
            {
                "params": g["params"],
                "lr": g_lr,
                "weight_decay": float(g["weight_decay"]),
                "use_muon": is_muon,
            }
        )
    if not muon_groups:
        raise ValueError("no trainable parameters provided to build_optimizer")
    return HybridMuon(
        muon_groups,
        lr=float(muon_lr) if muon_lr is not None else float(lr),
        weight_decay=float(weight_decay),
        muon_momentum=float(muon_momentum),
        ns_steps=ns_steps,
        adjust_lr_fn=str(adjust_lr_fn),
        polar_method=str(polar_method),
        muon_variant=str(muon_variant),
        normuon_beta2=float(normuon_beta2),
        cautious_wd=bool(cautious_wd),
        betas=betas,
        eps=float(eps),
    )


def build_ln_alignment_optimizer(
    head: nn.Module,
    backbone_params: Iterable[Tensor] | None = None,
    *,
    proj_lr: float = 1e-3,
    ortho_lr: float = 1e-3,
    backbone_lr: float = 1e-4,
    weight_decay: float = 0.01,
    muon_momentum: float = 0.95,
    normuon_beta2: float = 0.95,
) -> HybridMuon:
    """Build the published Language-Native alignment optimizer (Appendix B).

    Applies NorMuon with 5-step Polar Express and cautious weight decay (``weight_decay``)
    to 2D shared-projection weights, AdamW with zero weight decay to the orthogonal rotation
    generator ``A`` and projector bias, and AdamW (``backbone_lr``) to optional unfrozen
    encoder blocks.
    """
    for name, val in (("proj_lr", proj_lr), ("ortho_lr", ortho_lr), ("backbone_lr", backbone_lr)):
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or val <= 0.0:
            raise ValueError(f"{name} must be finite > 0, got {val!r}")
    if isinstance(weight_decay, bool) or not isinstance(weight_decay, (int, float)) or not math.isfinite(float(weight_decay)) or weight_decay < 0.0:
        raise ValueError(f"weight_decay must be finite >= 0, got {weight_decay!r}")

    ortho_params: list[Tensor] = []
    proj_2d: list[Tensor] = []
    head_rest: list[Tensor] = []
    seen: set[int] = set()
    for pname, param in head.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if "ortho_frame" in pname:
            ortho_params.append(param)
        elif param.ndim == 2:
            proj_2d.append(param)
        else:
            head_rest.append(param)

    groups: list[dict[str, Any]] = []
    if proj_2d:
        groups.append(
            {
                "params": proj_2d,
                "lr": float(proj_lr),
                "weight_decay": float(weight_decay),
                "use_muon": True,
                "cautious_wd": True,
            }
        )
    if ortho_params:
        groups.append(
            {
                "params": ortho_params,
                "lr": float(ortho_lr),
                "weight_decay": 0.0,
                "use_muon": False,
                "cautious_wd": False,
            }
        )
    if head_rest:
        groups.append(
            {
                "params": head_rest,
                "lr": float(proj_lr),
                "weight_decay": 0.0,
                "use_muon": False,
                "cautious_wd": False,
            }
        )
    if backbone_params is not None:
        bb = [p for p in backbone_params if isinstance(p, Tensor) and p.requires_grad and id(p) not in seen]
        if bb:
            groups.append(
                {
                    "params": bb,
                    "lr": float(backbone_lr),
                    "weight_decay": float(weight_decay),
                    "use_muon": False,
                    "cautious_wd": False,
                }
            )
    if not groups:
        raise ValueError("build_ln_alignment_optimizer received no trainable parameters")

    return HybridMuon(
        groups,
        lr=float(proj_lr),
        weight_decay=float(weight_decay),
        muon_momentum=float(muon_momentum),
        ns_steps=5,
        polar_method="polar_express",
        muon_variant="normuon",
        normuon_beta2=float(normuon_beta2),
        cautious_wd=False,
    )


def wsd_lr_multiplier(
    step: int,
    total_steps: int,
    *,
    warmup_frac: float = 0.03,
    decay_frac: float = 0.2,
    min_lr_ratio: float = 0.05,
) -> float:
    """Warmup-Stable-Decay learning-rate multiplier (Appendix B, minimum ratio 0.05)."""
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError(f"step must be int >= 0, got {step!r}")
    if isinstance(total_steps, bool) or not isinstance(total_steps, int) or total_steps < 1:
        raise ValueError(f"total_steps must be int >= 1, got {total_steps!r}")
    if not (0.0 <= warmup_frac <= 1.0 and 0.0 <= decay_frac <= 1.0 and warmup_frac + decay_frac <= 1.0 + 1e-12):
        raise ValueError(f"invalid warmup_frac={warmup_frac}, decay_frac={decay_frac}")
    if not (0.0 <= min_lr_ratio <= 1.0):
        raise ValueError(f"min_lr_ratio must be in [0, 1], got {min_lr_ratio!r}")

    clamped = min(step, total_steps)
    warmup_steps = int(round(total_steps * warmup_frac))
    decay_steps = int(round(total_steps * decay_frac))
    decay_start = max(warmup_steps, total_steps - decay_steps)

    if warmup_steps > 0 and clamped < warmup_steps:
        return float((clamped + 1) / warmup_steps)
    if decay_steps > 0 and clamped >= decay_start:
        progress = min(1.0, float(clamped - decay_start) / float(max(1, total_steps - decay_start)))
        return float(1.0 - progress * (1.0 - min_lr_ratio))
    return 1.0
