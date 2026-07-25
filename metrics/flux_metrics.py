from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


FLUX_METRIC_SCHEME_VERSION = "v3_soft_aligned_20260327"

# Thresholds and scoring hyper-parameters from the updated design.
FLUX_SCORE_PARAMS: dict[str, float] = {
    # Soft scales (avoid hard clipping saturation).
    "k_scale": 0.12,
    "r2_center": 0.25,
    "r2_scale": 0.18,
    "nrmse_scale": 0.08,
    "smooth_scale": 0.10,
    # Hard screening remains available, but now consistent with noisy datasets.
    "hard_r2_min": 0.20,
    "hard_coverage_min": 0.80,
    "hard_nrmse_max": 0.15,
}


@dataclass(slots=True)
class FluxFitContext:
    ridge_bias: np.ndarray
    ridge_freq_hz: np.ndarray
    freq_span_hz: float
    bias_span: float
    ridge_coverage: float


def _clip01(x: float) -> float:
    return float(max(0.0, min(1.0, float(x))))


def _sigmoid(x: float) -> float:
    z = float(max(-60.0, min(60.0, x)))
    return float(1.0 / (1.0 + np.exp(-z)))


def _line_fit_stats(rb: np.ndarray, rf: np.ndarray, slope: float, offset: float) -> tuple[float, float]:
    x = np.asarray(rb, dtype=float)
    y = np.asarray(rf, dtype=float)
    if x.size == 0:
        return 0.0, 0.0
    pred = float(slope) * x + float(offset)
    resid = y - pred
    rmse = float(np.sqrt(np.mean(resid**2)))
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
    return float(rmse), float(r2)


def compute_flux_metrics(
    slope_hz_per_bias: float,
    offset_hz: float,
    context: FluxFitContext,
) -> dict[str, float]:
    rb = np.asarray(context.ridge_bias, dtype=float)
    rf = np.asarray(context.ridge_freq_hz, dtype=float)
    slope = float(slope_hz_per_bias)
    offset = float(offset_hz)

    freq_span = max(float(context.freq_span_hz), 1e-9)
    bias_span = max(float(context.bias_span), 1e-9)
    scale_hz_per_bias = max(freq_span / bias_span, 1e-9)

    # Physics quantity.
    crosstalk_mag = float(abs(slope / scale_hz_per_bias))

    # Quality quantities.
    rmse_hz, r2 = _line_fit_stats(rb=rb, rf=rf, slope=slope, offset=offset)
    nrmse = float(rmse_hz / freq_span)
    r2_eff = float(np.clip(r2, -1.0, 1.0))

    if rb.size >= 3:
        dif = np.diff(np.asarray(rf, dtype=float))
        ridge_smooth = float(np.std(dif, ddof=1) / freq_span) if dif.size > 1 else float(abs(dif[0]) / freq_span)
    elif rb.size == 2:
        ridge_smooth = float(abs(float(rf[1]) - float(rf[0])) / freq_span)
    else:
        ridge_smooth = 1.0
    ridge_coverage = _clip01(float(context.ridge_coverage))

    # Soft score mapping (0~1), preserving gradients for optimization/iteration.
    s_xt = float(np.exp(-crosstalk_mag / max(FLUX_SCORE_PARAMS["k_scale"], 1e-12)))
    s_r2 = _sigmoid((r2_eff - FLUX_SCORE_PARAMS["r2_center"]) / max(FLUX_SCORE_PARAMS["r2_scale"], 1e-12))
    s_rmse = float(np.exp(-nrmse / max(FLUX_SCORE_PARAMS["nrmse_scale"], 1e-12)))
    s_smooth = float(np.exp(-ridge_smooth / max(FLUX_SCORE_PARAMS["smooth_scale"], 1e-12)))
    s_xt = _clip01(s_xt)
    s_r2 = _clip01(s_r2)
    s_rmse = _clip01(s_rmse)
    s_smooth = _clip01(s_smooth)

    # No-compensation-data weighted score (soft-aligned).
    flux_score_100 = float(
        100.0
        * (
            0.30 * s_xt
            + 0.30 * s_r2
            + 0.20 * s_rmse
            + 0.20 * s_smooth
        )
    )
    flux_primary = float(s_xt)
    flux_aux = float((0.30 * s_r2 + 0.20 * s_rmse + 0.20 * s_smooth) / 0.70)

    # Hard screening rules.
    hard_pass = float(
        (r2_eff >= FLUX_SCORE_PARAMS["hard_r2_min"])
        and (ridge_coverage >= FLUX_SCORE_PARAMS["hard_coverage_min"])
        and (nrmse <= FLUX_SCORE_PARAMS["hard_nrmse_max"])
    )

    return {
        "CrosstalkMagnitude": float(crosstalk_mag),
        "LinearityR2": float(r2_eff),
        "LinearityR2Raw": float(r2),
        "NormalizedRMSE": float(nrmse),
        "RidgeCoverage": float(ridge_coverage),
        "RidgeSmoothness": float(ridge_smooth),
        "RMSE_Hz": float(rmse_hz),
        "PhysicsScore": float(flux_primary),
        "QualityScore": float(flux_aux),
        "FluxScore": float(flux_score_100),
        "flux_primary": float(flux_primary),  # compatibility field
        "flux_aux": float(flux_aux),  # compatibility field
        "flux_metric": float(flux_score_100),  # compatibility field, now 0~100
        "HardPass": float(hard_pass),
    }


def split_flux_key(label: str) -> tuple[str, str | None]:
    parts = str(label).split("/")
    if not parts:
        return "unknown", None
    if parts[0] == "no_noise":
        return "no_noise", None
    if parts[0] == "with_noise":
        return "with_noise", parts[1] if len(parts) > 1 else None
    return parts[0], parts[1] if len(parts) > 1 else None


def summarize_method_metrics(rows: list[dict[str, Any]], methods: list[str]) -> dict[str, dict[str, float | int | None]]:
    out: dict[str, dict[str, float | int | None]] = {}
    metric_keys = [
        "flux_metric",
        "FluxScore",
        "flux_primary",
        "flux_aux",
        "PhysicsScore",
        "QualityScore",
        "CrosstalkMagnitude",
        "LinearityR2",
        "NormalizedRMSE",
        "RidgeCoverage",
        "RidgeSmoothness",
        "RMSE_Hz",
        "HardPass",
        "abs_err_slope",
    ]
    for method in methods:
        subset = [r for r in rows if str(r.get("method")) == method]
        item: dict[str, float | int | None] = {"n": int(len(subset))}
        for key in metric_keys:
            vals = [float(r[key]) for r in subset if r.get(key) is not None]
            item[f"{key}_mean"] = None if not vals else float(sum(vals) / len(vals))
        out[method] = item
    return out
