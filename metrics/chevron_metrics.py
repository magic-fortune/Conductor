from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np


def _pair_get(mapping: dict, pair: tuple[Any, Any]) -> float | None:
    if not isinstance(mapping, dict) or not mapping:
        return None
    if pair in mapping:
        return float(mapping[pair])
    rev = (pair[1], pair[0])
    if rev in mapping:
        return float(mapping[rev])
    try:
        return float(next(iter(mapping.values())))
    except Exception:
        return None


def _surface_from_raw(raw) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if raw is None or not hasattr(raw, "dtype") or not raw.dtype.names:
        return None
    if "amp" not in raw.dtype.names or "length" not in raw.dtype.names:
        return None
    names = set(raw.dtype.names)
    if not (
        {"prob_low", "prob_high"} <= names
        or {"signal_low", "signal_high"} <= names
    ):
        return None

    amps = np.asarray(raw["amp"], dtype=float)
    lens = np.asarray(raw["length"], dtype=float)
    if {"prob_low", "prob_high"} <= names:
        signal = np.asarray(raw["prob_low"], dtype=float)
    else:
        signal = np.asarray(raw["signal_low"], dtype=float)

    amp_u = np.unique(amps)
    len_u = np.unique(lens)
    if amp_u.size < 2 or len_u.size < 2:
        return None

    a2i = {float(v): i for i, v in enumerate(amp_u)}
    l2i = {float(v): i for i, v in enumerate(len_u)}
    surf = np.full((amp_u.size, len_u.size), np.nan, dtype=float)
    cnt = np.zeros_like(surf, dtype=int)
    for a, l, d in zip(amps, lens, signal):
        i = a2i.get(float(a))
        j = l2i.get(float(l))
        if i is None or j is None:
            continue
        if np.isnan(surf[i, j]):
            surf[i, j] = float(d)
        else:
            surf[i, j] += float(d)
        cnt[i, j] += 1

    mask = cnt > 0
    if not np.any(mask):
        return None
    surf[mask] = surf[mask] / cnt[mask]
    if not np.all(mask):
        fill = float(np.nanmean(surf[mask]))
        surf[~mask] = fill
    return amp_u, len_u, surf


def _clip01(x: float) -> float:
    return float(max(0.0, min(1.0, float(x))))


def _nearest_index(values: np.ndarray, target: float) -> int:
    if values.size == 0:
        return 0
    return int(np.argmin(np.abs(values - float(target))))


def _window3(surf: np.ndarray, i: int, j: int) -> np.ndarray:
    i0 = max(0, i - 1)
    i1 = min(surf.shape[0], i + 2)
    j0 = max(0, j - 1)
    j1 = min(surf.shape[1], j + 2)
    return np.asarray(surf[i0:i1, j0:j1], dtype=float)


def _connected_area(mask: np.ndarray, i0: int, j0: int) -> int:
    n_i, n_j = mask.shape
    if n_i == 0 or n_j == 0:
        return 0

    si = int(max(0, min(n_i - 1, i0)))
    sj = int(max(0, min(n_j - 1, j0)))
    if not bool(mask[si, sj]):
        # Ensure at least one-cell region anchored at selected point.
        return 1

    seen = np.zeros_like(mask, dtype=bool)
    q: deque[tuple[int, int]] = deque([(si, sj)])
    seen[si, sj] = True
    area = 0
    while q:
        i, j = q.popleft()
        area += 1
        for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            ni = i + di
            nj = j + dj
            if ni < 0 or ni >= n_i or nj < 0 or nj >= n_j:
                continue
            if seen[ni, nj] or not bool(mask[ni, nj]):
                continue
            seen[ni, nj] = True
            q.append((ni, nj))
    return int(area)


def _candidate_features(
    surf: np.ndarray,
    len_u: np.ndarray,
    i: int,
    j: int,
    p10: float,
    p90: float,
) -> dict[str, float]:
    eps = 1e-12
    dynamic = max(float(p90 - p10), eps)

    peak = float(surf[i, j])
    window = _window3(surf, i, j)
    local_mean = float(np.mean(window))
    local_std = float(np.std(window, ddof=1)) if window.size > 1 else 0.0

    strength = float(max(0.0, peak - p10))
    strength_score = _clip01(strength / dynamic)

    # Flatness: 1 means window mean ~= peak; lower means spike-like solution.
    flatness = float(local_mean / max(peak, eps)) if peak > 0 else 0.0
    robustness_score = _clip01(flatness)

    sharpness = float(max(0.0, peak - local_mean))
    sharpness_norm = _clip01(sharpness / dynamic)

    n_i, n_j = surf.shape
    den_i = max(n_i - 1, 1)
    den_j = max(n_j - 1, 1)
    boundary_margin = float(
        min(
            i / den_i,
            (den_i - i) / den_i,
            j / den_j,
            (den_j - j) / den_j,
        )
    )
    margin_score = _clip01(boundary_margin / 0.25)

    t_min = float(np.min(len_u))
    t_max = float(np.max(len_u))
    duration = float(len_u[j])
    time_score = _clip01(1.0 - (duration - t_min) / max(t_max - t_min, eps))

    plateau_local = float(np.mean(window >= (0.9 * peak))) if peak > 0.0 else 0.0
    plateau_local_score = _clip01(plateau_local)

    # Candidate score for ranking (before global plateau area is known).
    total_local = float(
        0.25 * strength_score
        + 0.30 * robustness_score
        + 0.20 * time_score
        + 0.10 * margin_score
        + 0.15 * plateau_local_score
    )

    return {
        "i": float(i),
        "j": float(j),
        "peak": peak,
        "local_mean": local_mean,
        "local_std": local_std,
        "strength": strength,
        "strength_score": strength_score,
        "flatness": flatness,
        "robustness_score": robustness_score,
        "sharpness": sharpness,
        "sharpness_norm": sharpness_norm,
        "boundary_margin": boundary_margin,
        "margin_score": margin_score,
        "duration": duration,
        "time_score": time_score,
        "plateau_local_score": plateau_local_score,
        "total_local": total_local,
    }


def compute_chevron_metrics(
    data,
    fit,
    pair: tuple[Any, Any],
    anchor_to_fit: bool = False,
) -> dict[str, float | None]:
    metrics: dict[str, float | None] = {
        "PeakStrength": None,
        "LocalRobustness": None,
        "RobustnessFlatness": None,
        "Sharpness": None,
        "BoundaryMargin": None,
        "TimeCost": None,
        "StripeConsistency": None,
        "PlateauArea": None,
        "StrengthScore": None,
        "RobustnessScore": None,
        "TimeScore": None,
        "MarginScore": None,
        "PlateauScore": None,
        "TotalScore": None,
        "HardPass": None,
        "duration_opt": None,
        "amplitude_opt": None,
    }

    raw = None
    if hasattr(data, "data") and isinstance(data.data, dict):
        raw = data.data.get(pair)
        if raw is None and data.data:
            raw = next(iter(data.data.values()))

    surf_pack = _surface_from_raw(raw)
    if surf_pack is None:
        return metrics

    amp_u, len_u, surf = surf_pack
    n_i, n_j = surf.shape
    p10 = float(np.percentile(surf, 10))
    p90 = float(np.percentile(surf, 90))
    dynamic = max(p90 - p10, 1e-12)

    # Stripe consistency: lower is better (continuous/smooth ridge).
    ridge_idx = [int(np.nanargmax(surf[:, j])) for j in range(n_j)]
    if len(ridge_idx) >= 2:
        ridge_arr = np.asarray(ridge_idx, dtype=float)
        ridge_std = float(np.std(ridge_arr, ddof=1)) / max(float(n_i - 1), 1.0)
        ridge_jump = float(np.mean(np.abs(np.diff(ridge_arr)))) / max(float(n_i - 1), 1.0)
        stripe_consistency = float(0.5 * ridge_std + 0.5 * ridge_jump)
    else:
        stripe_consistency = 1.0

    # Top-k candidate pool (top 5% or at least 8 points).
    flat = surf.ravel()
    k = min(flat.size, max(8, int(np.ceil(0.05 * flat.size))))
    ids = np.argpartition(flat, -k)[-k:]
    ids = ids[np.argsort(flat[ids])[::-1]]

    candidates: list[dict[str, float]] = []
    for idx in ids:
        i, j = np.unravel_index(int(idx), surf.shape)
        candidates.append(_candidate_features(surf=surf, len_u=len_u, i=i, j=j, p10=p10, p90=p90))

    # If fitter proposes a point, include it as candidate for fair comparison.
    amp_fit = _pair_get(getattr(fit, "amplitude", {}), pair)
    len_fit = _pair_get(getattr(fit, "duration", {}), pair)
    fit_candidate: dict[str, float] | None = None
    if amp_fit is not None and len_fit is not None:
        i_fit = _nearest_index(amp_u, float(amp_fit))
        j_fit = _nearest_index(len_u, float(len_fit))
        for c in candidates:
            if int(c["i"]) == i_fit and int(c["j"]) == j_fit:
                fit_candidate = c
                break
        if fit_candidate is None:
            fit_candidate = _candidate_features(
                surf=surf,
                len_u=len_u,
                i=i_fit,
                j=j_fit,
                p10=p10,
                p90=p90,
            )
            fit_candidate["is_fit_anchor"] = 1.0
            candidates.append(fit_candidate)

    if not candidates:
        return metrics

    # Hard filtering: strong enough + locally flat enough + not too close to boundary.
    strength_floor = max(1e-6, 0.10 * dynamic)

    def hard_pass(c: dict[str, float], flat_floor: float, margin_floor: float) -> bool:
        return (
            float(c["strength"]) >= strength_floor
            and float(c["flatness"]) >= flat_floor
            and float(c["boundary_margin"]) >= margin_floor
        )

    if anchor_to_fit and fit_candidate is not None:
        best = fit_candidate
    else:
        selected_pool = [c for c in candidates if hard_pass(c, flat_floor=0.90, margin_floor=0.10)]
        if not selected_pool:
            selected_pool = [c for c in candidates if hard_pass(c, flat_floor=0.82, margin_floor=0.08)]
        if not selected_pool:
            selected_pool = [c for c in candidates if hard_pass(c, flat_floor=0.72, margin_floor=0.06)]
        if not selected_pool:
            selected_pool = candidates
        best = max(selected_pool, key=lambda c: float(c["total_local"]))
    i_opt = int(best["i"])
    j_opt = int(best["j"])

    peak = float(best["peak"])
    amp_opt = float(amp_u[i_opt])
    len_opt = float(len_u[j_opt])

    # Global plateau area around the selected point.
    plateau_threshold = float(0.9 * peak) if peak > 0.0 else float(np.percentile(surf, 90))
    plateau_mask = surf >= plateau_threshold
    plateau_area = float(_connected_area(plateau_mask, i_opt, j_opt))
    plateau_ref = float(max(9, int(np.ceil(0.04 * surf.size))))
    plateau_score = _clip01(plateau_area / plateau_ref)

    total_score = float(
        0.25 * float(best["strength_score"])
        + 0.30 * float(best["robustness_score"])
        + 0.20 * float(best["time_score"])
        + 0.10 * float(best["margin_score"])
        + 0.15 * plateau_score
    )

    # Hard pass flag at the strict gate.
    hard_flag = 1.0 if hard_pass(best, flat_floor=0.90, margin_floor=0.10) else 0.0

    metrics.update(
        {
            "PeakStrength": float(best["strength"]),
            "LocalRobustness": float(best["local_mean"]),
            "RobustnessFlatness": float(best["flatness"]),
            "Sharpness": float(best["sharpness"]),
            "BoundaryMargin": float(best["boundary_margin"]),
            "TimeCost": float(best["duration"]),
            "StripeConsistency": float(stripe_consistency),
            "PlateauArea": float(plateau_area),
            "StrengthScore": float(best["strength_score"]),
            "RobustnessScore": float(best["robustness_score"]),
            "TimeScore": float(best["time_score"]),
            "MarginScore": float(best["margin_score"]),
            "PlateauScore": float(plateau_score),
            "TotalScore": float(total_score),
            "HardPass": float(hard_flag),
            "duration_opt": float(len_opt),
            "amplitude_opt": float(amp_opt),
        }
    )
    return metrics
