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
    baseline_blind_scores: Mapping[str, float] | None = None,
) -> dict[str, float | dict[str, float]]:
    """Compute VisMean, BlindMean, net visual grounding Delta_vis = VisMean - BlindMean, and visual share.

    Matches Appendix F of arXiv:2612.02712v4:
    ``true_visual_share = (Delta_vis_t - Delta_vis_0) / (VisMean_t - VisMean_0)`` when
    ``VisMean_t - VisMean_0 > 1e-12`` (and ``0.0`` when overall visual performance does not
    improve over baseline), where ``Delta_vis_0 = baseline_vis_mean - baseline_blind_mean``
    when ``baseline_blind_scores`` is supplied (default ``0.0`` when omitted).

    Each score mapping maps benchmark name -> accuracy in percentage points (0..100) or [0, 1].
    """
    if not matched_scores:
        raise ValueError("matched_scores must be non-empty")
    if baseline_blind_scores is not None and baseline_matched_scores is None:
        raise ValueError("baseline_blind_scores requires baseline_matched_scores")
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
        baseline_delta_vis = 0.0
        if baseline_blind_scores is not None:
            if set(baseline_blind_scores.keys()) != set(keys):
                raise ValueError("baseline_blind_scores keys must match matched_scores keys")
            base_blind_vals = [float(baseline_blind_scores[k]) for k in keys]
            if any(not math.isfinite(v) for v in base_blind_vals):
                raise ValueError("baseline_blind_scores contains non-finite values")
            base_blind_mean = sum(base_blind_vals) / float(len(base_blind_vals))
            baseline_delta_vis = base_mean - base_blind_mean
        total_gain = vis_mean - base_mean
        net_visual_gain = delta_vis - baseline_delta_vis
        out["baseline_delta_vis"] = baseline_delta_vis
        out["total_gain_over_baseline"] = total_gain
        out["total_improvement_over_baseline"] = total_gain
        out["true_visual_share"] = float(net_visual_gain / total_gain) if total_gain > 1e-12 else 0.0
    return out
