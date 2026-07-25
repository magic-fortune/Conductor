from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from llm.client import LLMClient
from llm.parser import extract_json_object
from metrics.flux_metrics import (
    FLUX_METRIC_SCHEME_VERSION,
    FLUX_SCORE_PARAMS,
    FluxFitContext,
    compute_flux_metrics,
    split_flux_key,
    summarize_method_metrics,
)
from utils.io import read_yaml, write_csv, write_json
from utils.types import LLMConfig, RetryConfig

TRADITIONAL_METHODS = [
    "heuristic",
    "local_mutation",
    "hill_climb",
    "coordinate_descent",
    "gradient_descent",
    "momentum_descent",
]

PROMPT_ROOT = Path(__file__).resolve().parent / "prompts" / "flux"
DEFAULT_PROMPT_PATH = PROMPT_ROOT / "slope_predictor_prompt.txt"


@dataclass(slots=True)
class SampleData:
    label: str
    dataset_dir: Path
    freqs_hz: np.ndarray
    biases: np.ndarray
    surface: np.ndarray
    ridge_bias: np.ndarray
    ridge_freq_hz: np.ndarray
    ridge_coverage: float
    gt_slope_hz_per_bias: float | None
    gt_offset_hz: float | None


@dataclass(slots=True)
class SurfaceLineObjective:
    surface: np.ndarray
    biases: np.ndarray
    freqs_hz: np.ndarray
    p05: float
    p95: float

    @classmethod
    def build(cls, sample: SampleData) -> "SurfaceLineObjective":
        surf = np.asarray(sample.surface, dtype=float)
        p05 = float(np.percentile(surf, 5))
        p95 = float(np.percentile(surf, 95))
        return cls(
            surface=surf,
            biases=np.asarray(sample.biases, dtype=float),
            freqs_hz=np.asarray(sample.freqs_hz, dtype=float),
            p05=p05,
            p95=p95,
        )

    def evaluate(self, slope_hz_per_bias: float, offset_hz: float) -> tuple[float, dict[str, float]]:
        slope = float(slope_hz_per_bias)
        offset = float(offset_hz)
        pred = slope * self.biases + offset
        fmin = float(np.min(self.freqs_hz))
        fmax = float(np.max(self.freqs_hz))
        valid = (pred >= fmin) & (pred <= fmax)
        n_total = int(self.biases.size)
        n_valid = int(np.sum(valid))
        coverage = float(n_valid / max(n_total, 1))
        if n_valid < 2:
            return -1e9, {
                "coverage": float(coverage),
                "mean_signal": float(self.p05),
                "signal_std_norm": 1.0,
                "score_signal_norm": 0.0,
            }

        rows = np.where(valid)[0]
        sampled = np.array(
            [
                np.interp(float(pred[i]), self.freqs_hz, self.surface[i, :])
                for i in rows
            ],
            dtype=float,
        )
        span = max(float(self.p95 - self.p05), 1e-9)
        mean_signal = float(np.mean(sampled))
        std_signal = float(np.std(sampled, ddof=1)) if sampled.size > 1 else 0.0
        signal_norm = float((mean_signal - self.p05) / span)
        std_norm = float(std_signal / span)

        # Objective: maximize ridge intensity, keep enough in-range coverage, and
        # avoid extremely unstable lines.
        coverage_penalty = 1.25 * max(0.0, 0.85 - coverage)
        score = float(signal_norm - coverage_penalty - 0.15 * std_norm)
        return score, {
            "coverage": float(coverage),
            "mean_signal": float(mean_signal),
            "signal_std_norm": float(std_norm),
            "score_signal_norm": float(signal_norm),
        }


def _clip(x: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, x)))


def _stable_seed(*parts: str) -> int:
    text = "|".join(str(x) for x in parts)
    h = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little", signed=False)


def _bool_from_any(v: Any, default: bool) -> bool:
    if isinstance(v, bool):
        return bool(v)
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in {"1", "true", "yes", "y", "continue"}:
            return True
        if s in {"0", "false", "no", "n", "stop"}:
            return False
    return bool(default)


def _line_stats(rb: np.ndarray, rf: np.ndarray, slope: float, offset: float) -> tuple[float, float]:
    x = np.asarray(rb, dtype=float)
    y = np.asarray(rf, dtype=float)
    if x.size < 2:
        return 0.0, 0.0
    pred = float(slope) * x + float(offset)
    resid = y - pred
    rmse = float(np.sqrt(np.mean(resid**2)))
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
    return float(rmse), float(r2)


def _line_fit(rb: np.ndarray, rf: np.ndarray) -> tuple[float, float, float, float]:
    x = np.asarray(rb, dtype=float)
    y = np.asarray(rf, dtype=float)
    if x.size < 2 or np.unique(x).size < 2:
        slope = 0.0
        offset = float(np.mean(y)) if y.size else 0.0
        return float(slope), float(offset), 0.0, 0.0
    slope, offset = np.polyfit(x, y, 1)
    rmse, r2 = _line_stats(rb=x, rf=y, slope=float(slope), offset=float(offset))
    return float(slope), float(offset), float(rmse), float(r2)


def _load_prompt_text(prompt_path: Path) -> tuple[str, str]:
    path = prompt_path
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    if not path.exists():
        path = DEFAULT_PROMPT_PATH
    if not path.exists():
        return (
            "Role: flux slope estimator. Return strict JSON with keys slope_hz_per_bias, offset_hz, continue_loop, window_shrink, confidence, reason, diagnostics.",
            str(path),
        )
    return path.read_text(encoding="utf-8"), str(path)


def _build_llm_config(raw: dict[str, Any]) -> LLMConfig:
    cfg = LLMConfig(
        enabled=bool(raw.get("enabled", True)),
        api_url=str(raw.get("api_url", "https://api.openai.com/v1/responses")),
        api_key_env=str(raw.get("api_key_env", "OPENAI_API_KEY")),
        model=str(raw.get("model", "gpt-5.2")),
        temperature=float(raw.get("temperature", 0.05)),
        max_output_tokens=int(raw.get("max_output_tokens", 900)),
    )
    cfg.retry = RetryConfig(
        timeout_s=float(raw.get("timeout_s", 45.0)),
        max_retries=int(raw.get("max_retries", 2)),
        retry_backoff_s=float(raw.get("retry_backoff_s", 1.0)),
    )
    return cfg


def _load_structured_raw(npz_path: Path) -> np.ndarray:
    obj = np.load(npz_path, allow_pickle=True)
    if not obj.files:
        raise ValueError(f"Empty npz file: {npz_path}")
    arr = np.asarray(obj[obj.files[0]])
    if arr.dtype.names is None:
        raise ValueError(f"Unexpected npz schema (non-structured): {npz_path}")
    need = {"freq", "bias", "signal"}
    if not need.issubset(set(arr.dtype.names)):
        raise ValueError(f"Missing fields {need} in {npz_path}")
    return arr


def _surface_from_raw(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    freqs = np.unique(np.asarray(raw["freq"], dtype=float))
    biases = np.unique(np.asarray(raw["bias"], dtype=float))
    f2i = {float(v): i for i, v in enumerate(freqs)}
    b2i = {float(v): i for i, v in enumerate(biases)}
    surface = np.zeros((biases.size, freqs.size), dtype=float)
    for rec in raw:
        i = b2i[float(rec["bias"])]
        j = f2i[float(rec["freq"])]
        surface[i, j] = float(rec["signal"])
    return freqs, biases, surface


def _smooth2d(surface: np.ndarray) -> np.ndarray:
    pad = np.pad(surface, ((1, 1), (1, 1)), mode="edge")
    return (
        pad[:-2, :-2]
        + pad[:-2, 1:-1]
        + pad[:-2, 2:]
        + pad[1:-1, :-2]
        + pad[1:-1, 1:-1]
        + pad[1:-1, 2:]
        + pad[2:, :-2]
        + pad[2:, 1:-1]
        + pad[2:, 2:]
    ) / 9.0


def _extract_ridge(
    biases: np.ndarray,
    freqs_hz: np.ndarray,
    surface: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    sm = _smooth2d(np.asarray(surface, dtype=float))
    idx = np.argmax(sm, axis=1).astype(int)
    ridge_bias_all = np.asarray(biases, dtype=float)
    ridge_freq_all = np.asarray(freqs_hz, dtype=float)[idx]

    global_dynamic = max(float(np.percentile(sm, 95) - np.percentile(sm, 5)), 1e-12)
    row_contrast = np.max(sm, axis=1) - np.percentile(sm, 25, axis=1)
    valid_mask = row_contrast >= (0.07 * global_dynamic)

    if int(np.sum(valid_mask)) >= 2:
        return ridge_bias_all[valid_mask], ridge_freq_all[valid_mask], float(np.mean(valid_mask))

    order = np.argsort(row_contrast)[::-1]
    keep = np.zeros_like(valid_mask, dtype=bool)
    keep[order[: max(2, min(order.size, 4))]] = True
    return ridge_bias_all[keep], ridge_freq_all[keep], float(np.mean(valid_mask))


def _heuristic_seed_from_surface(sample: SampleData) -> tuple[float, float, dict[str, Any]]:
    sm = _smooth2d(np.asarray(sample.surface, dtype=float))
    idx = np.argmax(sm, axis=1).astype(int)
    ridge_bias = np.asarray(sample.biases, dtype=float)
    ridge_freq = np.asarray(sample.freqs_hz, dtype=float)[idx]
    row_contrast = np.maximum(0.0, np.max(sm, axis=1) - np.percentile(sm, 25, axis=1))
    weights = row_contrast + 1e-6
    if ridge_bias.size >= 2 and np.unique(ridge_bias).size >= 2:
        slope, offset = np.polyfit(ridge_bias, ridge_freq, 1, w=weights)
    else:
        slope = 0.0
        offset = float(np.mean(ridge_freq)) if ridge_freq.size else float(np.mean(sample.freqs_hz))
    return float(slope), float(offset), {
        "seed_type": "surface_row_argmax_weighted_polyfit",
        "mean_row_contrast": float(np.mean(row_contrast)) if row_contrast.size else 0.0,
    }


def _parameter_bounds(sample: SampleData, seed_slope: float, seed_offset: float) -> tuple[float, float, float, float]:
    bmin = float(np.min(sample.biases))
    bmax = float(np.max(sample.biases))
    fmin = float(np.min(sample.freqs_hz))
    fmax = float(np.max(sample.freqs_hz))
    bias_span = max(bmax - bmin, 1e-9)
    freq_span = max(fmax - fmin, 1e6)

    slope_span = 1.30 * freq_span / bias_span
    slope_lo = float(seed_slope - slope_span)
    slope_hi = float(seed_slope + slope_span)
    min_abs = 0.10 * freq_span / bias_span
    slope_lo = float(min(slope_lo, -min_abs))
    slope_hi = float(max(slope_hi, min_abs))

    offset_margin = 0.40 * freq_span + abs(seed_slope) * 0.35 * bias_span
    offset_lo = float(min(fmin - offset_margin, seed_offset - 0.75 * offset_margin))
    offset_hi = float(max(fmax + offset_margin, seed_offset + 0.75 * offset_margin))
    return float(min(slope_lo, slope_hi)), float(max(slope_lo, slope_hi)), float(offset_lo), float(offset_hi)


def _evaluate_candidate(
    sample: SampleData,
    surface_objective: SurfaceLineObjective,
    slope_hz_per_bias: float,
    offset_hz: float,
) -> tuple[float, dict[str, float]]:
    surface_score, surface_stats = surface_objective.evaluate(
        slope_hz_per_bias=slope_hz_per_bias,
        offset_hz=offset_hz,
    )
    rmse_hz, r2 = _line_stats(
        rb=np.asarray(sample.ridge_bias, dtype=float),
        rf=np.asarray(sample.ridge_freq_hz, dtype=float),
        slope=float(slope_hz_per_bias),
        offset=float(offset_hz),
    )
    freq_span = max(float(np.max(sample.freqs_hz) - np.min(sample.freqs_hz)), 1e-9)
    nrmse = float(rmse_hz / freq_span)

    # Keep objective bounded: encourage better line quality without letting
    # pathological R2 values dominate numerically.
    r2_bonus = 0.45 * _clip((float(r2) - 0.20) / 0.80, 0.0, 1.0)
    rmse_penalty = 0.65 * _clip(float(nrmse), 0.0, 1.5)
    combined = float(surface_score + r2_bonus - rmse_penalty)
    stats = {
        "combined_score": float(combined),
        "surface_score": float(surface_score),
        "coverage": float(surface_stats.get("coverage", 0.0)),
        "signal_norm": float(surface_stats.get("score_signal_norm", 0.0)),
        "signal_std_norm": float(surface_stats.get("signal_std_norm", 0.0)),
        "ridge_rmse_hz": float(rmse_hz),
        "ridge_nrmse": float(nrmse),
        "ridge_r2": float(r2),
        "r2_bonus": float(r2_bonus),
        "rmse_penalty": float(rmse_penalty),
    }
    return float(combined), stats


def _window_top_candidates(
    sample: SampleData,
    surface_objective: SurfaceLineObjective,
    slope_lo: float,
    slope_hi: float,
    offset_lo: float,
    offset_hi: float,
    slope_grid: int = 15,
    offset_grid: int = 15,
    topk: int = 8,
) -> list[dict[str, float]]:
    svals = np.linspace(float(slope_lo), float(slope_hi), int(max(3, slope_grid)))
    ovals = np.linspace(float(offset_lo), float(offset_hi), int(max(3, offset_grid)))
    out: list[dict[str, float]] = []
    for s in svals:
        for o in ovals:
            score, stats = _evaluate_candidate(
                sample=sample,
                surface_objective=surface_objective,
                slope_hz_per_bias=float(s),
                offset_hz=float(o),
            )
            out.append(
                {
                    "slope_hz_per_bias": float(s),
                    "offset_hz": float(o),
                    "objective": float(score),
                    "coverage": float(stats.get("coverage", 0.0)),
                    "signal_norm": float(stats.get("signal_norm", 0.0)),
                    "ridge_r2": float(stats.get("ridge_r2", 0.0)),
                    "ridge_nrmse": float(stats.get("ridge_nrmse", 0.0)),
                }
            )
    out.sort(key=lambda x: float(x["objective"]), reverse=True)
    return out[: int(max(1, topk))]


def _fit_with_method(method: str, sample: SampleData) -> tuple[float, float, dict[str, Any]]:
    objective = SurfaceLineObjective.build(sample)
    seed_slope, seed_offset, seed_meta = _heuristic_seed_from_surface(sample)
    slope_lo, slope_hi, offset_lo, offset_hi = _parameter_bounds(sample, seed_slope=seed_slope, seed_offset=seed_offset)

    best_s = float(_clip(seed_slope, slope_lo, slope_hi))
    best_o = float(_clip(seed_offset, offset_lo, offset_hi))
    best_score, best_stats = _evaluate_candidate(
        sample=sample,
        surface_objective=objective,
        slope_hz_per_bias=best_s,
        offset_hz=best_o,
    )

    m = str(method).strip().lower()
    rng = np.random.default_rng(_stable_seed(sample.label, m))

    if m == "heuristic":
        top = _window_top_candidates(
            sample=sample,
            surface_objective=objective,
            slope_lo=max(slope_lo, best_s - 0.20 * (slope_hi - slope_lo)),
            slope_hi=min(slope_hi, best_s + 0.20 * (slope_hi - slope_lo)),
            offset_lo=max(offset_lo, best_o - 0.20 * (offset_hi - offset_lo)),
            offset_hi=min(offset_hi, best_o + 0.20 * (offset_hi - offset_lo)),
            slope_grid=13,
            offset_grid=13,
            topk=1,
        )
        if top:
            best_s = float(top[0]["slope_hz_per_bias"])
            best_o = float(top[0]["offset_hz"])
            best_score = float(top[0]["objective"])
            best_stats = {"coverage": float(top[0]["coverage"]), "score_signal_norm": float(top[0]["signal_norm"])}

    elif m == "local_mutation":
        sigma_s = 0.28 * (slope_hi - slope_lo)
        sigma_o = 0.28 * (offset_hi - offset_lo)
        for _ in range(90):
            cand_s = _clip(best_s + float(rng.normal(0.0, sigma_s)), slope_lo, slope_hi)
            cand_o = _clip(best_o + float(rng.normal(0.0, sigma_o)), offset_lo, offset_hi)
            cand_score, cand_stats = _evaluate_candidate(
                sample=sample,
                surface_objective=objective,
                slope_hz_per_bias=cand_s,
                offset_hz=cand_o,
            )
            if cand_score >= best_score:
                best_s, best_o, best_score, best_stats = cand_s, cand_o, float(cand_score), cand_stats
            sigma_s *= 0.965
            sigma_o *= 0.965

    elif m == "hill_climb":
        step_s = 0.22 * (slope_hi - slope_lo)
        step_o = 0.22 * (offset_hi - offset_lo)
        for _ in range(52):
            candidates = [
                (best_s + ds * step_s, best_o + do * step_o)
                for ds in (-1.0, 0.0, 1.0)
                for do in (-1.0, 0.0, 1.0)
            ]
            local_best = (best_score, best_s, best_o, best_stats)
            for cand_s, cand_o in candidates:
                cand_s = _clip(cand_s, slope_lo, slope_hi)
                cand_o = _clip(cand_o, offset_lo, offset_hi)
                cand_score, cand_stats = _evaluate_candidate(
                    sample=sample,
                    surface_objective=objective,
                    slope_hz_per_bias=cand_s,
                    offset_hz=cand_o,
                )
                if cand_score > local_best[0]:
                    local_best = (float(cand_score), float(cand_s), float(cand_o), cand_stats)
            best_score, best_s, best_o, best_stats = local_best
            step_s *= 0.88
            step_o *= 0.88

    elif m == "coordinate_descent":
        range_s = 0.45 * (slope_hi - slope_lo)
        range_o = 0.45 * (offset_hi - offset_lo)
        for _ in range(24):
            s_lo = max(slope_lo, best_s - range_s)
            s_hi = min(slope_hi, best_s + range_s)
            s_grid = np.linspace(s_lo, s_hi, 25)
            for cand_s in s_grid:
                cand_score, cand_stats = _evaluate_candidate(
                    sample=sample,
                    surface_objective=objective,
                    slope_hz_per_bias=float(cand_s),
                    offset_hz=best_o,
                )
                if cand_score > best_score:
                    best_s, best_score, best_stats = float(cand_s), float(cand_score), cand_stats

            o_lo = max(offset_lo, best_o - range_o)
            o_hi = min(offset_hi, best_o + range_o)
            o_grid = np.linspace(o_lo, o_hi, 25)
            for cand_o in o_grid:
                cand_score, cand_stats = _evaluate_candidate(
                    sample=sample,
                    surface_objective=objective,
                    slope_hz_per_bias=best_s,
                    offset_hz=float(cand_o),
                )
                if cand_score > best_score:
                    best_o, best_score, best_stats = float(cand_o), float(cand_score), cand_stats

            range_s *= 0.86
            range_o *= 0.86

    elif m in {"gradient_descent", "momentum_descent"}:
        lr_s = 0.24 * (slope_hi - slope_lo)
        lr_o = 0.24 * (offset_hi - offset_lo)
        vel_s = 0.0
        vel_o = 0.0
        for _ in range(62):
            eps_s = max(1e-9, 0.02 * (slope_hi - slope_lo))
            eps_o = max(1.0, 0.02 * (offset_hi - offset_lo))
            g_s = (
                _evaluate_candidate(
                    sample=sample,
                    surface_objective=objective,
                    slope_hz_per_bias=_clip(best_s + eps_s, slope_lo, slope_hi),
                    offset_hz=best_o,
                )[0]
                - _evaluate_candidate(
                    sample=sample,
                    surface_objective=objective,
                    slope_hz_per_bias=_clip(best_s - eps_s, slope_lo, slope_hi),
                    offset_hz=best_o,
                )[0]
            ) / max(2.0 * eps_s, 1e-12)
            g_o = (
                _evaluate_candidate(
                    sample=sample,
                    surface_objective=objective,
                    slope_hz_per_bias=best_s,
                    offset_hz=_clip(best_o + eps_o, offset_lo, offset_hi),
                )[0]
                - _evaluate_candidate(
                    sample=sample,
                    surface_objective=objective,
                    slope_hz_per_bias=best_s,
                    offset_hz=_clip(best_o - eps_o, offset_lo, offset_hi),
                )[0]
            ) / max(2.0 * eps_o, 1e-12)
            if m == "momentum_descent":
                vel_s = 0.86 * vel_s + 0.14 * g_s
                vel_o = 0.86 * vel_o + 0.14 * g_o
                cand_s = _clip(best_s + lr_s * np.tanh(vel_s), slope_lo, slope_hi)
                cand_o = _clip(best_o + lr_o * np.tanh(vel_o), offset_lo, offset_hi)
            else:
                cand_s = _clip(best_s + lr_s * np.tanh(g_s), slope_lo, slope_hi)
                cand_o = _clip(best_o + lr_o * np.tanh(g_o), offset_lo, offset_hi)
            cand_score, cand_stats = _evaluate_candidate(
                sample=sample,
                surface_objective=objective,
                slope_hz_per_bias=cand_s,
                offset_hz=cand_o,
            )
            if cand_score >= best_score:
                best_s, best_o, best_score, best_stats = float(cand_s), float(cand_o), float(cand_score), cand_stats
            lr_s *= 0.965
            lr_o *= 0.965

    rmse_hz, r2 = _line_stats(
        rb=np.asarray(sample.ridge_bias, dtype=float),
        rf=np.asarray(sample.ridge_freq_hz, dtype=float),
        slope=best_s,
        offset=best_o,
    )
    out_meta = {
        "solver": m,
        "seed": seed_meta,
        "seed_slope_hz_per_bias": float(seed_slope),
        "seed_offset_hz": float(seed_offset),
        "bounds": {
            "slope_lo": float(slope_lo),
            "slope_hi": float(slope_hi),
            "offset_lo": float(offset_lo),
            "offset_hi": float(offset_hi),
        },
        "objective": float(best_score),
        "objective_stats": best_stats,
        "rmse_hz_on_ridge": float(rmse_hz),
        "r2_on_ridge": float(r2),
    }
    return float(best_s), float(best_o), out_meta


def _llm_predict_slope(
    client: LLMClient,
    prompt_text: str,
    sample: SampleData,
    max_rounds: int,
) -> tuple[float, float, float, str, list[dict[str, Any]], str]:
    objective = SurfaceLineObjective.build(sample)
    rb = np.asarray(sample.ridge_bias, dtype=float)
    rf = np.asarray(sample.ridge_freq_hz, dtype=float)
    flux_context = FluxFitContext(
        ridge_bias=np.asarray(sample.ridge_bias, dtype=float),
        ridge_freq_hz=np.asarray(sample.ridge_freq_hz, dtype=float),
        freq_span_hz=float(np.max(sample.freqs_hz) - np.min(sample.freqs_hz)),
        bias_span=float(np.max(sample.biases) - np.min(sample.biases)),
        ridge_coverage=float(sample.ridge_coverage),
    )

    seed_slope, seed_offset, seed_meta = _heuristic_seed_from_surface(sample)
    slope_lo, slope_hi, offset_lo, offset_hi = _parameter_bounds(sample, seed_slope=seed_slope, seed_offset=seed_offset)
    seed_slope = _clip(seed_slope, slope_lo, slope_hi)
    seed_offset = _clip(seed_offset, offset_lo, offset_hi)
    seed_score, seed_stats = _evaluate_candidate(
        sample=sample,
        surface_objective=objective,
        slope_hz_per_bias=seed_slope,
        offset_hz=seed_offset,
    )
    seed_metrics = compute_flux_metrics(
        slope_hz_per_bias=float(seed_slope),
        offset_hz=float(seed_offset),
        context=flux_context,
    )
    seed_flux_metric = float(seed_metrics["flux_metric"])
    seed_rmse, seed_r2 = _line_stats(rb=rb, rf=rf, slope=seed_slope, offset=seed_offset)

    best_slope = float(seed_slope)
    best_offset = float(seed_offset)
    best_obj = float(seed_score)
    best_flux_metric = float(seed_flux_metric)
    best_stats = dict(seed_stats)
    best_metrics = dict(seed_metrics)
    best_conf = 0.35
    best_reason = "deterministic heuristic seed"
    traces: list[dict[str, Any]] = []

    if not client.available():
        fallback_s, fallback_o, fallback_meta = _fit_with_method(method="momentum_descent", sample=sample)
        return (
            float(fallback_s),
            float(fallback_o),
            0.25,
            "heuristic_closed_loop_fallback",
            [{"fallback": True, "meta": fallback_meta}],
            "llm unavailable; used momentum_descent fallback",
        )

    backend = "openai_closed_loop"
    prev_round: dict[str, Any] | None = None
    full_span_s = max(slope_hi - slope_lo, 1e-9)
    full_span_o = max(offset_hi - offset_lo, 1.0)
    center_s = float(seed_slope)
    center_o = float(seed_offset)
    window_span_s = 0.50 * full_span_s
    window_span_o = 0.50 * full_span_o
    no_improve_rounds = 0

    for round_index in range(max(1, int(max_rounds))):
        win_s_lo = float(max(slope_lo, center_s - window_span_s))
        win_s_hi = float(min(slope_hi, center_s + window_span_s))
        win_o_lo = float(max(offset_lo, center_o - window_span_o))
        win_o_hi = float(min(offset_hi, center_o + window_span_o))
        top_candidates = _window_top_candidates(
            sample=sample,
            surface_objective=objective,
            slope_lo=win_s_lo,
            slope_hi=win_s_hi,
            offset_lo=win_o_lo,
            offset_hi=win_o_hi,
            slope_grid=15,
            offset_grid=15,
            topk=8,
        )
        top_candidates_scored: list[dict[str, float]] = []
        for row in top_candidates:
            row_metrics = compute_flux_metrics(
                slope_hz_per_bias=float(row["slope_hz_per_bias"]),
                offset_hz=float(row["offset_hz"]),
                context=flux_context,
            )
            top_candidates_scored.append(
                {
                    **row,
                    "flux_metric": float(row_metrics["flux_metric"]),
                    "linearity_r2": float(row_metrics["LinearityR2"]),
                    "normalized_rmse": float(row_metrics["NormalizedRMSE"]),
                }
            )
        top_candidates_scored.sort(key=lambda r: float(r["flux_metric"]), reverse=True)

        default_s = float(top_candidates_scored[0]["slope_hz_per_bias"]) if top_candidates_scored else float(center_s)
        default_o = float(top_candidates_scored[0]["offset_hz"]) if top_candidates_scored else float(center_o)
        default_continue = bool((round_index + 1 < int(max_rounds)) and (no_improve_rounds < 2))

        payload = {
            "dataset": sample.label,
            "round": int(round_index),
            "closed_loop_mode": True,
            "objective": "maximize flux_metric under current scheme; use line objective only as supporting signal",
            "parameter_bounds": {
                "slope_hz_per_bias": [float(slope_lo), float(slope_hi)],
                "offset_hz": [float(offset_lo), float(offset_hi)],
            },
            "current_window": {
                "slope_hz_per_bias": [float(win_s_lo), float(win_s_hi)],
                "offset_hz": [float(win_o_lo), float(win_o_hi)],
            },
            "analysis_top_candidates": top_candidates_scored,
            "best_so_far": {
                "slope_hz_per_bias": float(best_slope),
                "offset_hz": float(best_offset),
                "flux_metric": float(best_flux_metric),
                "objective": float(best_obj),
                "coverage": float(best_stats.get("coverage", 0.0)),
            },
            "deterministic_seed": {
                "slope_hz_per_bias": float(seed_slope),
                "offset_hz": float(seed_offset),
                "flux_metric": float(seed_flux_metric),
                "objective": float(seed_score),
                "rmse_hz_on_ridge": float(seed_rmse),
                "r2_on_ridge": float(seed_r2),
                "meta": seed_meta,
            },
            "flux_metric_scheme": {
                "scheme": FLUX_METRIC_SCHEME_VERSION,
                "params": FLUX_SCORE_PARAMS,
            },
            "previous_round": prev_round,
            "output_schema": {
                "slope_hz_per_bias": "float",
                "offset_hz": "float",
                "continue_loop": "bool",
                "window_shrink": "float in [0.35, 0.95]",
                "confidence": "float in [0,1]",
                "reason": "string",
                "diagnostics": {
                    "expected_CrosstalkMagnitude": "float",
                    "expected_LinearityR2": "float",
                    "expected_NormalizedRMSE": "float",
                    "expected_RidgeSmoothness": "float",
                },
            },
            "notes": "Accept/continue are evaluated by flux_metric improvement, not only objective.",
        }

        try:
            call = client.call(system_prompt=prompt_text, user_prompt=json.dumps(payload, ensure_ascii=False))
            obj = extract_json_object(call.text)

            cand_s = _clip(float(obj.get("slope_hz_per_bias", default_s)), slope_lo, slope_hi)
            cand_o = _clip(float(obj.get("offset_hz", default_o)), offset_lo, offset_hi)
            cand_score, cand_stats = _evaluate_candidate(
                sample=sample,
                surface_objective=objective,
                slope_hz_per_bias=cand_s,
                offset_hz=cand_o,
            )
            cand_metrics = compute_flux_metrics(
                slope_hz_per_bias=float(cand_s),
                offset_hz=float(cand_o),
                context=flux_context,
            )
            cand_flux_metric = float(cand_metrics["flux_metric"])
            cand_rmse, cand_r2 = _line_stats(rb=rb, rf=rf, slope=cand_s, offset=cand_o)

            conf = _clip(float(obj.get("confidence", 0.45)), 0.0, 1.0)
            reason = str(obj.get("reason", "")).strip() or "closed-loop candidate evaluated"
            cont = _bool_from_any(obj.get("continue_loop"), default=default_continue)
            shrink = _clip(float(obj.get("window_shrink", 0.62)), 0.35, 0.95)
            accepted = bool(cand_flux_metric >= best_flux_metric + 1e-9)

            if accepted:
                best_slope = float(cand_s)
                best_offset = float(cand_o)
                best_obj = float(cand_score)
                best_flux_metric = float(cand_flux_metric)
                best_stats = dict(cand_stats)
                best_metrics = dict(cand_metrics)
                best_conf = float(conf)
                best_reason = reason
                no_improve_rounds = 0
            else:
                no_improve_rounds += 1

            traces.append(
                {
                    "round": int(round_index),
                    "payload": payload,
                    "response": obj,
                    "candidate": {
                        "slope_hz_per_bias": float(cand_s),
                        "offset_hz": float(cand_o),
                        "flux_metric": float(cand_flux_metric),
                        "objective": float(cand_score),
                        "coverage": float(cand_stats.get("coverage", 0.0)),
                        "rmse_hz_on_ridge": float(cand_rmse),
                        "r2_on_ridge": float(cand_r2),
                    },
                    "accepted": bool(accepted),
                    "continue_loop": bool(cont),
                    "window_shrink": float(shrink),
                }
            )

            prev_round = {
                "candidate_slope_hz_per_bias": float(cand_s),
                "candidate_offset_hz": float(cand_o),
                "candidate_flux_metric": float(cand_flux_metric),
                "candidate_objective": float(cand_score),
                "accepted": bool(accepted),
                "best_flux_metric": float(best_flux_metric),
                "reason": reason,
            }

            center_s = float(cand_s)
            center_o = float(cand_o)
            if accepted:
                window_span_s = max(0.08 * full_span_s, window_span_s * shrink)
                window_span_o = max(0.08 * full_span_o, window_span_o * shrink)
            else:
                window_span_s = max(0.08 * full_span_s, window_span_s * min(0.95, shrink * 1.06))
                window_span_o = max(0.08 * full_span_o, window_span_o * min(0.95, shrink * 1.06))

            if no_improve_rounds >= 2:
                cont = False

            if not cont:
                break
        except Exception as exc:
            traces.append({"round": int(round_index), "error": str(exc), "payload": payload})
            prev_round = {"error": str(exc)}
            # Move to deterministic best candidate in current window when LLM response fails.
            if top_candidates_scored:
                center_s = float(top_candidates_scored[0]["slope_hz_per_bias"])
                center_o = float(top_candidates_scored[0]["offset_hz"])
                cand_score, cand_stats = _evaluate_candidate(
                    sample=sample,
                    surface_objective=objective,
                    slope_hz_per_bias=center_s,
                    offset_hz=center_o,
                )
                cand_metrics = compute_flux_metrics(
                    slope_hz_per_bias=float(center_s),
                    offset_hz=float(center_o),
                    context=flux_context,
                )
                cand_flux_metric = float(cand_metrics["flux_metric"])
                if cand_flux_metric >= best_flux_metric + 1e-9:
                    best_slope = float(center_s)
                    best_offset = float(center_o)
                    best_obj = float(cand_score)
                    best_flux_metric = float(cand_flux_metric)
                    best_stats = dict(cand_stats)
                    best_metrics = dict(cand_metrics)
                    no_improve_rounds = 0
                else:
                    no_improve_rounds += 1

    return (
        float(best_slope),
        float(best_offset),
        float(best_conf),
        backend,
        traces,
        best_reason,
    )


def _dataset_dirs(dataset_root: Path) -> list[Path]:
    manifest = dataset_root / "manifest.json"
    out: list[Path] = []
    if manifest.exists():
        try:
            obj = json.loads(manifest.read_text(encoding="utf-8"))
            for row in obj.get("datasets", []):
                raw = row.get("path")
                if not raw:
                    continue
                p = Path(raw)
                if not p.is_absolute():
                    p = dataset_root / p
                if (p / "data.npz").exists():
                    out.append(p)
        except Exception:
            pass
    if out:
        return sorted(out)
    fallback: list[Path] = []
    for npz in sorted(dataset_root.rglob("data.npz")):
        if "qibocal_raw" in npz.parts:
            continue
        fallback.append(npz.parent)
    return fallback


def _find_gt_raw_npz(dataset_dir: Path) -> Path | None:
    raw_root = dataset_dir / "qibocal_raw"
    if not raw_root.exists():
        return None
    candidates = sorted(raw_root.rglob("data.npz"))
    if not candidates:
        return None
    return candidates[0]


def _load_sample(dataset_root: Path, dataset_dir: Path) -> SampleData:
    label = str(dataset_dir.relative_to(dataset_root))
    raw = _load_structured_raw(dataset_dir / "data.npz")
    freqs_hz, biases, surface = _surface_from_raw(raw)
    ridge_bias, ridge_freq, ridge_coverage = _extract_ridge(biases=biases, freqs_hz=freqs_hz, surface=surface)

    gt_slope = None
    gt_offset = None
    gt_npz = _find_gt_raw_npz(dataset_dir)
    if gt_npz is not None and gt_npz.exists():
        try:
            gt_raw = _load_structured_raw(gt_npz)
            gt_freqs, gt_biases, gt_surface = _surface_from_raw(gt_raw)
            gt_rb, gt_rf, _ = _extract_ridge(biases=gt_biases, freqs_hz=gt_freqs, surface=gt_surface)
            gt_slope, gt_offset, _, _ = _line_fit(gt_rb, gt_rf)
        except Exception:
            gt_slope = None
            gt_offset = None

    return SampleData(
        label=label,
        dataset_dir=dataset_dir,
        freqs_hz=freqs_hz,
        biases=biases,
        surface=surface,
        ridge_bias=ridge_bias,
        ridge_freq_hz=ridge_freq,
        ridge_coverage=ridge_coverage,
        gt_slope_hz_per_bias=gt_slope,
        gt_offset_hz=gt_offset,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark flux slope prediction: LLM closed loop vs traditional methods.")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/flux"))
    parser.add_argument("--config", type=Path, default=Path("configs/flux_dataset.yaml"))
    parser.add_argument("--prompt-path", type=Path, default=DEFAULT_PROMPT_PATH)
    parser.add_argument("--max-llm-rounds", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("data/flux/predictions"))
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    dataset_root = args.dataset_root
    output_dir = args.output_dir
    llm_results_dir = dataset_root / "llm_results"
    output_dir.mkdir(parents=True, exist_ok=True)
    llm_results_dir.mkdir(parents=True, exist_ok=True)

    cfg = {}
    if args.config.exists():
        cfg = read_yaml(args.config)
    llm_raw = dict(cfg.get("llm", {})) if isinstance(cfg, dict) else {}
    llm_cfg = _build_llm_config(llm_raw)
    client = LLMClient(llm_cfg)
    prompt_text, prompt_path = _load_prompt_text(args.prompt_path)

    dirs = _dataset_dirs(dataset_root)
    if not dirs:
        raise FileNotFoundError(f"No flux dataset found under {dataset_root}")

    prediction_rows: list[dict[str, Any]] = []
    methods = ["llm"] + list(TRADITIONAL_METHODS)

    for dataset_dir in dirs:
        sample = _load_sample(dataset_root=dataset_root, dataset_dir=dataset_dir)
        split, noise_type = split_flux_key(sample.label)
        context = FluxFitContext(
            ridge_bias=np.asarray(sample.ridge_bias, dtype=float),
            ridge_freq_hz=np.asarray(sample.ridge_freq_hz, dtype=float),
            freq_span_hz=float(np.max(sample.freqs_hz) - np.min(sample.freqs_hz)),
            bias_span=float(np.max(sample.biases) - np.min(sample.biases)),
            ridge_coverage=float(sample.ridge_coverage),
        )

        for method in TRADITIONAL_METHODS:
            slope, offset, meta = _fit_with_method(method=method, sample=sample)
            metrics = compute_flux_metrics(slope_hz_per_bias=slope, offset_hz=offset, context=context)
            prediction_rows.append(
                {
                    "dataset": sample.label,
                    "split": split,
                    "noise_type": noise_type,
                    "method": method,
                    "backend": method,
                    "slope_hz_per_bias": float(slope),
                    "offset_hz": float(offset),
                    "gt_slope_hz_per_bias": sample.gt_slope_hz_per_bias,
                    "abs_err_slope": (
                        None
                        if sample.gt_slope_hz_per_bias is None
                        else abs(float(slope) - float(sample.gt_slope_hz_per_bias))
                    ),
                    **metrics,
                    "fit_meta": json.dumps(meta, ensure_ascii=False),
                }
            )

        llm_slope, llm_offset, llm_conf, llm_backend, llm_trace, llm_reason = _llm_predict_slope(
            client=client,
            prompt_text=prompt_text,
            sample=sample,
            max_rounds=int(args.max_llm_rounds),
        )
        trace_file = llm_results_dir / f"{sample.label.replace('/', '__')}_slope_trace.json"
        write_json(
            trace_file,
            {
                "dataset": sample.label,
                "prompt_path": prompt_path,
                "llm_backend": llm_backend,
                "llm_available": bool(client.available()),
                "max_llm_rounds": int(args.max_llm_rounds),
                "trace": llm_trace,
                "final": {
                    "slope_hz_per_bias": float(llm_slope),
                    "offset_hz": float(llm_offset),
                    "confidence": float(llm_conf),
                    "reason": llm_reason,
                },
            },
        )
        llm_metrics = compute_flux_metrics(slope_hz_per_bias=llm_slope, offset_hz=llm_offset, context=context)
        prediction_rows.append(
            {
                "dataset": sample.label,
                "split": split,
                "noise_type": noise_type,
                "method": "llm",
                "backend": llm_backend,
                "slope_hz_per_bias": float(llm_slope),
                "offset_hz": float(llm_offset),
                "confidence": float(llm_conf),
                "reason": llm_reason,
                "trace_path": str(trace_file),
                "gt_slope_hz_per_bias": sample.gt_slope_hz_per_bias,
                "abs_err_slope": (
                    None
                    if sample.gt_slope_hz_per_bias is None
                    else abs(float(llm_slope) - float(sample.gt_slope_hz_per_bias))
                ),
                **llm_metrics,
            }
        )

    pred_csv = output_dir / "flux_slope_method_predictions.csv"
    write_csv(pred_csv, prediction_rows)

    per_method = summarize_method_metrics(prediction_rows, methods=methods)
    metric_rows = [{"method": m, **per_method[m]} for m in methods]
    metric_csv = output_dir / "flux_slope_method_metric_comparison.csv"
    write_csv(metric_csv, metric_rows)

    ranking = sorted(
        methods,
        key=lambda m: (
            float("-inf")
            if per_method[m].get("flux_metric_mean") is None
            else float(per_method[m]["flux_metric_mean"])
        ),
        reverse=True,
    )

    summary = {
        "dataset_root": str(dataset_root),
        "prompt_path": prompt_path,
        "llm_available": bool(client.available()),
        "max_llm_rounds": int(args.max_llm_rounds),
        "flux_metric_scheme_version": FLUX_METRIC_SCHEME_VERSION,
        "flux_metric_scheme_params": FLUX_SCORE_PARAMS,
        "n_datasets": int(len(dirs)),
        "n_prediction_rows": int(len(prediction_rows)),
        "prediction_csv": str(pred_csv),
        "metric_comparison_csv": str(metric_csv),
        "per_method_metrics": per_method,
        "ranking_by_flux_metric_desc": ranking,
    }
    write_json(output_dir / "flux_slope_summary.json", summary)
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
