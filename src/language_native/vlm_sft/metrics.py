"""Anti-shortcut matched/blind Delta_vis evaluation metrics for downstream VLM SFT (LN L0)."""

from __future__ import annotations

from collections.abc import Mapping
import math

__all__ = ["compute_delta_vis_metrics"]


def compute_delta_vis_metrics(
    matched_scores: Mapping[str, float],
    blind_scores: Mapping[str, float],
    *,
    baseline_matched_scores: Mapping[str, float] | None = None,
) -> dict[str, float | dict[str, float]]:
    """Compute VisMean, BlindMean, net visual grounding Delta_vis = VisMean - BlindMean, and visual share.

    Each score mapping maps benchmark name -> accuracy in percentage points (0..100) or [0, 1].
    """
    if not matched_scores:
        raise ValueError("matched_scores must be non-empty")
    keys = sorted(matched_scores.keys())
    if set(blind_scores.keys()) != set(keys):
        raise ValueError(
            f"matched_scores keys {keys} != blind_scores keys {sorted(blind_scores.keys())}"
        )

    per_benchmark: dict[str, float] = {}
    vis_vals: list[float] = []
    blind_vals: list[float] = []
    for k in keys:
        mv = float(matched_scores[k])
        bv = float(blind_scores[k])
        if not (math.isfinite(mv) and math.isfinite(bv)):
            raise ValueError(f"Non-finite score for benchmark {k!r}: matched={mv}, blind={bv}")
        vis_vals.append(mv)
        blind_vals.append(bv)
        per_benchmark[k] = mv - bv

    vis_mean = sum(vis_vals) / float(len(vis_vals))
    blind_mean = sum(blind_vals) / float(len(blind_vals))
    delta_vis = vis_mean - blind_mean

    out: dict[str, float | dict[str, float]] = {
        "vis_mean": vis_mean,
        "blind_mean": blind_mean,
        "delta_vis": delta_vis,
        "per_benchmark_delta_vis": per_benchmark,
    }
    if baseline_matched_scores is not None:
        if set(baseline_matched_scores.keys()) != set(keys):
            raise ValueError("baseline_matched_scores keys must match matched_scores keys")
        base_vals = [float(baseline_matched_scores[k]) for k in keys]
        if any(not math.isfinite(v) for v in base_vals):
            raise ValueError("baseline_matched_scores contains non-finite values")
        base_mean = sum(base_vals) / float(len(base_vals))
        total_gain = vis_mean - base_mean
        out["total_gain_over_baseline"] = total_gain
        out["true_visual_share"] = float(delta_vis / total_gain) if total_gain > 1e-12 else 0.0
    return out
