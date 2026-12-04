"""CUDA performance configuration, periodic GC control, and MFU / throughput telemetry."""

from __future__ import annotations

import gc
import math

import torch

__all__ = [
    "GPU_BF16_PEAK_TFLOPS",
    "lookup_gpu_bf16_peak_tflops",
    "configure_cuda_perf",
    "estimate_transformer_fwd_flops",
    "PeriodicGC",
    "StepTimer",
]

# Dense BF16/FP16 Tensor Core peak TFLOP/s (datasheet values without sparsity).
GPU_BF16_PEAK_TFLOPS: dict[str, float] = {
    "H100": 989.0,
    "A100": 312.0,
    "A40": 149.7,
    "RTX PRO 6000": 503.0,
    "RTX 3080": 119.0,
    "V100": 125.0,
}

_PEAK_MATCH_ORDER = tuple(sorted(GPU_BF16_PEAK_TFLOPS.items(), key=lambda kv: len(kv[0]), reverse=True))


def _require_pos_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _require_nonneg_finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a non-negative finite number, got {value!r}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be a non-negative finite number, got {value!r}")
    return val


def lookup_gpu_bf16_peak_tflops(device_name: str) -> float | None:
    upper = device_name.upper()
    for key, peak in _PEAK_MATCH_ORDER:
        if key in upper:
            return float(peak)
    return None


def configure_cuda_perf() -> dict[str, object]:
    torch.set_float32_matmul_precision("high")
    if not torch.cuda.is_available():
        return {"cuda": False, "device_name": None, "peak_bf16_tflops": None}
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    name = torch.cuda.get_device_name(0)
    return {
        "cuda": True,
        "device_name": name,
        "peak_bf16_tflops": lookup_gpu_bf16_peak_tflops(name),
    }


def estimate_transformer_fwd_flops(
    num_params_non_embed: int,
    num_layers: int,
    hidden_size: int,
    seq_len: int,
    batch_size: int,
) -> float:
    n_params = _require_pos_int("num_params_non_embed", num_params_non_embed)
    layers = _require_pos_int("num_layers", num_layers)
    hidden = _require_pos_int("hidden_size", hidden_size)
    seq = _require_pos_int("seq_len", seq_len)
    batch = _require_pos_int("batch_size", batch_size)
    return float(2 * n_params * (batch * seq) + 4 * layers * hidden * (seq ** 2) * batch)


class PeriodicGC:
    """Disable cyclic GC inside tight GPU loops and run explicit collections every N steps."""

    def __init__(self, every: int = 50) -> None:
        self.every = _require_pos_int("every", every)
        self.step_count = 0
        self._was_enabled = False

    def __enter__(self) -> PeriodicGC:
        self._was_enabled = gc.isenabled()
        gc.disable()
        self.step_count = 0
        return self

    def step(self) -> bool:
        self.step_count += 1
        if self.step_count % self.every == 0:
            gc.collect()
            return True
        return False

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if self._was_enabled:
            gc.enable()
        return False


class StepTimer:
    """Accumulate data/compute timings, throughput, and MFU across steps."""

    def __init__(self, peak_tflops: float | None = None) -> None:
        self.peak_tflops = peak_tflops
        self.data_s = 0.0
        self.compute_s = 0.0
        self.samples = 0
        self.tokens = 0
        self.flops = 0.0
        self.steps = 0

    def record(
        self,
        data_s: float,
        compute_s: float,
        samples: int,
        tokens: int,
        flops: float = 0.0,
    ) -> None:
        ds = _require_nonneg_finite("data_s", data_s)
        cs = _require_nonneg_finite("compute_s", compute_s)
        sp = _require_nonneg_finite("samples", samples)
        tk = _require_nonneg_finite("tokens", tokens)
        fl = _require_nonneg_finite("flops", flops)
        self.data_s += ds
        self.compute_s += cs
        self.samples += int(sp)
        self.tokens += int(tk)
        self.flops += fl
        self.steps += 1

    def summary(self) -> dict[str, float | int | None]:
        total_s = self.data_s + self.compute_s
        samples_per_sec = self.samples / total_s if total_s > 0.0 else 0.0
        tokens_per_sec = self.tokens / total_s if total_s > 0.0 else 0.0
        data_wait_frac = self.data_s / total_s if total_s > 0.0 else 0.0
        achieved_tflops = (self.flops / 1e12) / self.compute_s if self.compute_s > 0.0 else 0.0
        if self.peak_tflops is not None and self.peak_tflops > 0.0:
            mfu: float | None = achieved_tflops / self.peak_tflops
        else:
            mfu = None
        return {
            "steps": self.steps,
            "samples": self.samples,
            "tokens": self.tokens,
            "data_s": self.data_s,
            "compute_s": self.compute_s,
            "total_s": total_s,
            "samples_per_sec": samples_per_sec,
            "tokens_per_sec": tokens_per_sec,
            "data_wait_frac": data_wait_frac,
            "achieved_tflops": achieved_tflops,
            "mfu": mfu,
        }
