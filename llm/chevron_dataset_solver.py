from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
from qibocal.protocols.two_qubit_interaction.chevron.chevron import ChevronData

from llm.client import LLMClient
from llm.parser import extract_json_object
from metrics.chevron_metrics import compute_chevron_metrics
from utils.io import write_json
from utils.types import LLMConfig, RetryConfig

PAIR = (0, 1)
PROMPT_PATH = Path(__file__).resolve().parent / 'prompts' / 'chevron' / 'agent_prompt.txt'
TRADITIONAL_METHODS = [
    'heuristic',
    'local_mutation',
    'hill_climb',
    'coordinate_descent',
    'gradient_descent',
    'momentum_descent',
]
CHEVRON_ANALYSIS_TOOLS = [
    'ridge_detection',
    'local_surface_fit',
    'leakage_constraint_check',
    'bayesian_update',
]
DEFAULT_CLOSED_LOOP_CFG = {
    'enabled': True,
    'max_rounds': 4,
    'patience': 2,
    'min_improve': 0.0015,
    'round_candidate_topk': 18,
    'global_candidate_topk': 56,
    'shortlist_size': 14,
    'local_amp_span_ratio': 0.46,
    'local_dur_span_ratio': 0.46,
    'prompt_path': str(PROMPT_PATH),
}


@dataclass(slots=True)
class ChevronSolveResult:
    dataset_name: str
    amplitude: float
    duration: float
    confidence: float
    rationale: str
    backend: str
    metrics: dict[str, float | None]
    overlay_path: Path


@dataclass(slots=True)
class CandidateEval:
    i: int
    j: int
    amplitude: float
    duration: float
    metrics: dict[str, float | None]
    objective: float


def _smooth2d(surface: np.ndarray) -> np.ndarray:
    pad = np.pad(surface, ((1, 1), (1, 1)), mode='edge')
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


def _clamp_index(v: float, n: int) -> int:
    return int(max(0, min(n - 1, int(round(v)))))


def _metric_value(metrics: dict[str, float | None], key: str, default: float = 0.0) -> float:
    value = metrics.get(key) if isinstance(metrics, dict) else None
    return float(default if value is None else value)


def _score_metrics(metrics: dict[str, float | None]) -> float:
    total = _metric_value(metrics, 'TotalScore')
    hard = _metric_value(metrics, 'HardPass')
    margin = _metric_value(metrics, 'MarginScore')
    plateau = _metric_value(metrics, 'PlateauScore')
    time_score = _metric_value(metrics, 'TimeScore')
    boundary = _metric_value(metrics, 'BoundaryMargin')
    boundary_bonus = max(0.0, min(1.0, boundary / 0.25))
    return float(total + 0.08 * hard + 0.03 * margin + 0.03 * plateau + 0.02 * time_score + 0.02 * boundary_bonus)


def _confidence_from_gap(best_objective: float, second_objective: float) -> float:
    gap = max(0.0, float(best_objective) - float(second_objective))
    return float(min(0.99, max(0.05, 0.36 + 2.8 * gap)))


def _nearest_index(values: np.ndarray, target: float) -> int:
    if values.size == 0:
        return 0
    return int(np.argmin(np.abs(values.astype(float) - float(target))))


def _clamp_window(window: dict[str, float], amps: np.ndarray, durations: np.ndarray) -> dict[str, float]:
    a_min_ref = float(np.min(amps))
    a_max_ref = float(np.max(amps))
    d_min_ref = float(np.min(durations))
    d_max_ref = float(np.max(durations))

    a0 = float(window.get('amplitude_min', a_min_ref))
    a1 = float(window.get('amplitude_max', a_max_ref))
    d0 = float(window.get('duration_min', d_min_ref))
    d1 = float(window.get('duration_max', d_max_ref))

    a0 = max(a_min_ref, min(a_max_ref, a0))
    a1 = max(a_min_ref, min(a_max_ref, a1))
    d0 = max(d_min_ref, min(d_max_ref, d0))
    d1 = max(d_min_ref, min(d_max_ref, d1))

    if a0 >= a1:
        mid = 0.5 * (a0 + a1)
        span = max(1e-6, 0.25 * max(a_max_ref - a_min_ref, 1e-6))
        a0 = max(a_min_ref, mid - 0.5 * span)
        a1 = min(a_max_ref, mid + 0.5 * span)
    if d0 >= d1:
        mid = 0.5 * (d0 + d1)
        span = max(1e-3, 0.25 * max(d_max_ref - d_min_ref, 1e-3))
        d0 = max(d_min_ref, mid - 0.5 * span)
        d1 = min(d_max_ref, mid + 0.5 * span)

    return {
        'amplitude_min': float(a0),
        'amplitude_max': float(a1),
        'duration_min': float(d0),
        'duration_max': float(d1),
    }


def _local_window_around(
    amplitude: float,
    duration: float,
    amps: np.ndarray,
    durations: np.ndarray,
    amp_span_ratio: float,
    dur_span_ratio: float,
) -> dict[str, float]:
    a_full = max(float(np.max(amps) - np.min(amps)), 1e-6)
    d_full = max(float(np.max(durations) - np.min(durations)), 1e-6)
    a_span = max(a_full * float(amp_span_ratio), 2.0 * max(a_full / max(1, amps.size - 1), 1e-6))
    d_span = max(d_full * float(dur_span_ratio), 2.0 * max(d_full / max(1, durations.size - 1), 1e-3))
    return _clamp_window(
        {
            'amplitude_min': float(amplitude) - 0.5 * a_span,
            'amplitude_max': float(amplitude) + 0.5 * a_span,
            'duration_min': float(duration) - 0.5 * d_span,
            'duration_max': float(duration) + 0.5 * d_span,
        },
        amps=amps,
        durations=durations,
    )


def _window_indices(
    amps: np.ndarray,
    durations: np.ndarray,
    window: dict[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    a0 = float(window['amplitude_min'])
    a1 = float(window['amplitude_max'])
    d0 = float(window['duration_min'])
    d1 = float(window['duration_max'])
    ai = np.where((amps >= a0) & (amps <= a1))[0]
    dj = np.where((durations >= d0) & (durations <= d1))[0]
    if ai.size == 0:
        ai = np.array([_nearest_index(amps, 0.5 * (a0 + a1))], dtype=int)
    if dj.size == 0:
        dj = np.array([_nearest_index(durations, 0.5 * (d0 + d1))], dtype=int)
    return ai, dj


def _candidate_indices_for_window(
    surface: np.ndarray,
    smooth: np.ndarray,
    amps: np.ndarray,
    durations: np.ndarray,
    window: dict[str, float],
    top_k: int,
) -> list[tuple[int, int]]:
    ai, dj = _window_indices(amps=amps, durations=durations, window=window)
    sub = smooth[np.ix_(ai, dj)]
    if sub.size == 0:
        return [(int(_clamp_index(0, amps.size)), int(_clamp_index(0, durations.size)))]

    cand: set[tuple[int, int]] = set()
    k_main = min(int(max(6, top_k)), int(sub.size))
    flat = sub.ravel()
    ids = np.argpartition(flat, -k_main)[-k_main:]
    ids = ids[np.argsort(flat[ids])[::-1]]
    for idx in ids:
        li, lj = np.unravel_index(int(idx), sub.shape)
        cand.add((int(ai[li]), int(dj[lj])))

    ii, jj = np.meshgrid(ai, dj, indexing='ij')
    n_i, n_j = surface.shape
    margin = np.minimum.reduce([ii, n_i - 1 - ii, jj, n_j - 1 - jj]).astype(float)
    margin = margin / max(1.0, 0.5 * float(min(n_i - 1, n_j - 1)))
    time_score = 1.0 - (durations[dj][None, :] - float(np.min(durations))) / max(float(np.max(durations) - np.min(durations)), 1e-12)
    blend = 0.62 * sub + 0.20 * np.clip(margin, 0.0, 1.0) + 0.18 * np.clip(time_score, 0.0, 1.0)
    k_blend = min(int(max(4, top_k // 2)), int(blend.size))
    blend_ids = np.argpartition(blend.ravel(), -k_blend)[-k_blend:]
    blend_ids = blend_ids[np.argsort(blend.ravel()[blend_ids])[::-1]]
    for idx in blend_ids:
        li, lj = np.unravel_index(int(idx), blend.shape)
        cand.add((int(ai[li]), int(dj[lj])))

    ridge_local = np.argmax(sub, axis=0)
    ridge_step = max(1, int(dj.size // max(5, top_k // 3)))
    for col in range(0, int(dj.size), ridge_step):
        cand.add((int(ai[int(ridge_local[col])]), int(dj[col])))

    center_i = int(ai[int(ai.size // 2)])
    center_j = int(dj[int(dj.size // 2)])
    cand.add((center_i, center_j))

    max_keep = max(8, int(top_k) * 2)
    ranked = sorted(cand, key=lambda ij: float(smooth[int(ij[0]), int(ij[1])]), reverse=True)
    return [(int(i), int(j)) for i, j in ranked[:max_keep]]


def _global_seed_indices(
    surface: np.ndarray,
    smooth: np.ndarray,
    amps: np.ndarray,
    durations: np.ndarray,
    top_k: int,
) -> list[tuple[int, int]]:
    full_window = {
        'amplitude_min': float(np.min(amps)),
        'amplitude_max': float(np.max(amps)),
        'duration_min': float(np.min(durations)),
        'duration_max': float(np.max(durations)),
    }
    seeds = _candidate_indices_for_window(
        surface=surface,
        smooth=smooth,
        amps=amps,
        durations=durations,
        window=full_window,
        top_k=int(top_k),
    )
    for row in _candidate_rows(amps=amps, durations=durations, surface=surface, top_k=max(8, top_k // 3)):
        i = _nearest_index(amps, float(row['amplitude']))
        j = _nearest_index(durations, float(row['duration']))
        seeds.append((i, j))
    for row in _resonance_row_candidates(amps=amps, durations=durations, surface=surface, max_candidates=max(6, top_k // 4)):
        i = _nearest_index(amps, float(row['amplitude']))
        j = _nearest_index(durations, float(row['duration']))
        seeds.append((i, j))
    dedup = []
    seen: set[tuple[int, int]] = set()
    for i, j in seeds:
        key = (int(i), int(j))
        if key in seen:
            continue
        seen.add(key)
        dedup.append(key)
    return dedup[: max(16, top_k * 2)]


def _evaluate_candidate(
    data: ChevronData,
    pair: tuple[int, int],
    amps: np.ndarray,
    durations: np.ndarray,
    i: int,
    j: int,
    cache: dict[tuple[int, int], CandidateEval],
) -> CandidateEval:
    key = (int(i), int(j))
    cached = cache.get(key)
    if cached is not None:
        return cached
    amplitude = float(amps[int(i)])
    duration = float(durations[int(j)])
    fit = SimpleNamespace(amplitude={pair: amplitude}, duration={pair: duration})
    metrics = compute_chevron_metrics(data=data, fit=fit, pair=pair, anchor_to_fit=True)
    eval_item = CandidateEval(
        i=int(i),
        j=int(j),
        amplitude=amplitude,
        duration=duration,
        metrics=metrics,
        objective=_score_metrics(metrics),
    )
    cache[key] = eval_item
    return eval_item


def _candidate_summary_rows(candidates: list[CandidateEval], limit: int) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for item in candidates[: max(1, int(limit))]:
        rows.append(
            {
                'amplitude': float(item.amplitude),
                'duration_ns': float(item.duration),
                'objective': float(item.objective),
                'TotalScore': _metric_value(item.metrics, 'TotalScore'),
                'HardPass': _metric_value(item.metrics, 'HardPass'),
                'TimeScore': _metric_value(item.metrics, 'TimeScore'),
                'MarginScore': _metric_value(item.metrics, 'MarginScore'),
                'PlateauScore': _metric_value(item.metrics, 'PlateauScore'),
                'BoundaryMargin': _metric_value(item.metrics, 'BoundaryMargin'),
                'StripeConsistency': _metric_value(item.metrics, 'StripeConsistency'),
            }
        )
    return rows


def _bayes_update(state: dict[str, float] | None, item: CandidateEval) -> dict[str, float]:
    if state is None:
        return {
            'amplitude_mean': float(item.amplitude),
            'duration_mean': float(item.duration),
            'amplitude_var': 0.0,
            'duration_var': 0.0,
        }
    alpha = 0.35
    a_old = float(state.get('amplitude_mean', item.amplitude))
    d_old = float(state.get('duration_mean', item.duration))
    a_new = (1.0 - alpha) * a_old + alpha * float(item.amplitude)
    d_new = (1.0 - alpha) * d_old + alpha * float(item.duration)
    a_var_old = float(state.get('amplitude_var', 0.0))
    d_var_old = float(state.get('duration_var', 0.0))
    a_var_new = (1.0 - alpha) * a_var_old + alpha * (float(item.amplitude) - a_new) ** 2
    d_var_new = (1.0 - alpha) * d_var_old + alpha * (float(item.duration) - d_new) ** 2
    return {
        'amplitude_mean': float(a_new),
        'duration_mean': float(d_new),
        'amplitude_var': float(max(0.0, a_var_new)),
        'duration_var': float(max(0.0, d_var_new)),
    }


def _analysis_tool_outputs(
    smooth: np.ndarray,
    amps: np.ndarray,
    durations: np.ndarray,
    window: dict[str, float],
    ranked_candidates: list[CandidateEval],
    posterior: dict[str, float] | None,
) -> dict[str, Any]:
    ai, dj = _window_indices(amps=amps, durations=durations, window=window)
    sub = smooth[np.ix_(ai, dj)]
    ridge_local = np.argmax(sub, axis=0) if sub.size else np.zeros(1, dtype=int)
    ridge_abs = np.array([int(ai[int(v)]) for v in ridge_local], dtype=int)
    ridge_jump_norm = 0.0
    if ridge_abs.size > 1:
        ridge_jump_norm = float(np.mean(np.abs(np.diff(ridge_abs)))) / max(1.0, float(amps.size - 1))
    ridge_detection = {
        'ridge_jump_norm': float(ridge_jump_norm),
        'ridge_amp_mean': float(np.mean(amps[ridge_abs])) if ridge_abs.size else float(np.mean(amps)),
        'ridge_amp_std': float(np.std(amps[ridge_abs], ddof=1)) if ridge_abs.size > 1 else 0.0,
        'duration_window_ns': [float(np.min(durations[dj])), float(np.max(durations[dj]))],
    }

    shortlist = _candidate_summary_rows(ranked_candidates, limit=min(10, len(ranked_candidates)))
    local_surface_fit = {
        'candidate_count': int(len(ranked_candidates)),
        'shortlist': shortlist,
    }
    best = ranked_candidates[0] if ranked_candidates else None
    risk = 0.0
    if best is not None:
        hard = _metric_value(best.metrics, 'HardPass')
        boundary = _metric_value(best.metrics, 'BoundaryMargin')
        plateau = _metric_value(best.metrics, 'PlateauScore')
        if hard < 1.0:
            risk += 0.45
        if boundary < 0.08:
            risk += 0.35
        if plateau < 0.08:
            risk += 0.20
    leakage_constraint_check = {
        'risk': float(min(1.0, risk)),
        'status': 'high_risk' if risk >= 0.65 else ('medium_risk' if risk >= 0.35 else 'ok'),
    }
    return {
        'ridge_detection': ridge_detection,
        'local_surface_fit': local_surface_fit,
        'leakage_constraint_check': leakage_constraint_check,
        'bayesian_update': posterior or {},
    }


def _load_prompt_text(path_like: str | None) -> tuple[str, str]:
    fallback = PROMPT_PATH
    raw_path = (path_like or '').strip()
    path = fallback if not raw_path else Path(raw_path)
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    if not path.exists():
        path = fallback
    if path.exists():
        return path.read_text(encoding='utf-8'), str(path)
    return (
        'Role: Chevron specialist agent.\n'
        'Goal: maximize objective score with robust physical constraints.\n'
        'Output strict JSON only.',
        str(path),
    )


def _closed_loop_cfg(llm_raw_cfg: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(DEFAULT_CLOSED_LOOP_CFG)
    raw = llm_raw_cfg.get('chevron_closed_loop')
    if isinstance(raw, dict):
        cfg.update(raw)
    return {
        'enabled': bool(cfg.get('enabled', True)),
        'max_rounds': int(max(1, cfg.get('max_rounds', DEFAULT_CLOSED_LOOP_CFG['max_rounds']))),
        'patience': int(max(1, cfg.get('patience', DEFAULT_CLOSED_LOOP_CFG['patience']))),
        'min_improve': float(max(0.0, cfg.get('min_improve', DEFAULT_CLOSED_LOOP_CFG['min_improve']))),
        'round_candidate_topk': int(max(8, cfg.get('round_candidate_topk', DEFAULT_CLOSED_LOOP_CFG['round_candidate_topk']))),
        'global_candidate_topk': int(max(16, cfg.get('global_candidate_topk', DEFAULT_CLOSED_LOOP_CFG['global_candidate_topk']))),
        'shortlist_size': int(max(6, cfg.get('shortlist_size', DEFAULT_CLOSED_LOOP_CFG['shortlist_size']))),
        'local_amp_span_ratio': float(min(0.95, max(0.12, cfg.get('local_amp_span_ratio', DEFAULT_CLOSED_LOOP_CFG['local_amp_span_ratio'])))),
        'local_dur_span_ratio': float(min(0.95, max(0.12, cfg.get('local_dur_span_ratio', DEFAULT_CLOSED_LOOP_CFG['local_dur_span_ratio'])))),
        'prompt_path': str(cfg.get('prompt_path', DEFAULT_CLOSED_LOOP_CFG['prompt_path'])),
    }


def _parse_round_output(obj: dict[str, Any]) -> dict[str, Any]:
    decision = str(obj.get('decision', '')).strip().lower()
    decision_layer = obj.get('decision_layer', {})
    if not decision and isinstance(decision_layer, dict):
        decision = str(decision_layer.get('action', '')).strip().lower()
    if decision not in {'continue', 'refine', 'rollback', 'mark_anomaly'}:
        decision = 'continue'

    acquisition_layer = obj.get('acquisition_layer', {})
    if not isinstance(acquisition_layer, dict):
        acquisition_layer = {}
    mode = str(acquisition_layer.get('mode', 'local_refine')).strip().lower()
    if mode not in {'coarse_scan', 'local_refine', 'verification', 'rollback'}:
        mode = 'local_refine'

    updates = acquisition_layer.get('window_update', acquisition_layer.get('updates', {}))
    if not isinstance(updates, dict):
        updates = {}

    analysis_layer = obj.get('analysis_layer', {})
    if not isinstance(analysis_layer, dict):
        analysis_layer = {}
    tools = analysis_layer.get('tools', [])
    if not isinstance(tools, list):
        tools = []

    proposal = obj.get('proposal', {})
    if not isinstance(proposal, dict):
        proposal = {}
    amp = proposal.get('amplitude', obj.get('amplitude'))
    dur = proposal.get('duration', proposal.get('duration_ns', obj.get('duration')))
    if dur is None:
        dur = obj.get('duration_ns')

    confidence = proposal.get('confidence', obj.get('confidence'))
    risk = obj.get('risk')
    expected_gain = obj.get('expected_gain')
    rationale = str(
        obj.get('rationale')
        or (decision_layer.get('reason') if isinstance(decision_layer, dict) else '')
        or ''
    ).strip()

    return {
        'decision': decision,
        'mode': mode,
        'window_update': updates,
        'tools': [str(t) for t in tools],
        'amplitude': (None if amp is None else float(amp)),
        'duration': (None if dur is None else float(dur)),
        'confidence': (None if confidence is None else float(confidence)),
        'risk': (None if risk is None else float(risk)),
        'expected_gain': (None if expected_gain is None else float(expected_gain)),
        'rationale': rationale,
    }


def _traditional_pick(
    method: str,
    score: np.ndarray,
    edge_dist: np.ndarray,
    det_i: int,
    det_j: int,
) -> tuple[int, int]:
    n_i, n_j = score.shape
    center_i = 0.5 * (n_i - 1)
    center_j = 0.5 * (n_j - 1)
    rng = np.random.default_rng(20260325)

    def val(i: int, j: int) -> float:
        return float(score[i, j])

    if method == 'heuristic':
        ii, jj = np.indices(score.shape)
        center_penalty = ((ii - center_i) ** 2) / max(1.0, n_i**2) + ((jj - center_j) ** 2) / max(1.0, n_j**2)
        adjusted = score + 0.035 * edge_dist - 0.08 * center_penalty
        idx = int(np.nanargmax(adjusted))
        return tuple(map(int, np.unravel_index(idx, score.shape)))

    if method == 'hill_climb':
        i = _clamp_index(center_i, n_i)
        j = _clamp_index(center_j, n_j)
        improved = True
        steps = 0
        while improved and steps < 64:
            improved = False
            steps += 1
            cur = val(i, j)
            best_i, best_j, best_v = i, j, cur
            for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ni, nj = i + di, j + dj
                if 0 <= ni < n_i and 0 <= nj < n_j:
                    v = val(ni, nj)
                    if v > best_v:
                        best_i, best_j, best_v = ni, nj, v
            if best_v > cur:
                i, j = best_i, best_j
                improved = True
        return int(i), int(j)

    if method == 'coordinate_descent':
        i = _clamp_index(center_i, n_i)
        j = _clamp_index(center_j, n_j)
        for _ in range(12):
            i = int(np.nanargmax(score[:, j]))
            j = int(np.nanargmax(score[i, :]))
        return int(i), int(j)

    if method in {'gradient_descent', 'momentum_descent'}:
        x = float(det_i)
        y = float(det_j)
        gx_mat, gy_mat = np.gradient(score)
        vx = 0.0
        vy = 0.0
        lr = 0.55
        beta = 0.82
        for _ in range(40):
            i = _clamp_index(x, n_i)
            j = _clamp_index(y, n_j)
            gx = float(gx_mat[i, j])
            gy = float(gy_mat[i, j])
            if method == 'momentum_descent':
                vx = beta * vx + (1.0 - beta) * gx
                vy = beta * vy + (1.0 - beta) * gy
                x += lr * np.tanh(vx)
                y += lr * np.tanh(vy)
            else:
                x += lr * np.tanh(gx)
                y += lr * np.tanh(gy)
            x = float(max(0.0, min(n_i - 1, x)))
            y = float(max(0.0, min(n_j - 1, y)))
        return _clamp_index(x, n_i), _clamp_index(y, n_j)

    # local_mutation
    i = int(det_i)
    j = int(det_j)
    best_i, best_j = i, j
    best_v = val(i, j)
    sigma_i = max(1.0, 0.18 * n_i)
    sigma_j = max(1.0, 0.18 * n_j)
    for _ in range(48):
        cand_i = _clamp_index(i + rng.normal(0.0, sigma_i), n_i)
        cand_j = _clamp_index(j + rng.normal(0.0, sigma_j), n_j)
        v = val(cand_i, cand_j)
        if v >= best_v:
            best_i, best_j, best_v = cand_i, cand_j, v
            i, j = cand_i, cand_j
        sigma_i = max(0.6, sigma_i * 0.96)
        sigma_j = max(0.6, sigma_j * 0.96)
    return int(best_i), int(best_j)


def _load_surface(data: ChevronData, pair: tuple[int, int] = PAIR) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = data.data.get(pair)
    if raw is None:
        raw = next(iter(data.data.values()))
    amps = np.unique(raw['amp'].astype(float))
    durations = np.unique(raw['length'].astype(float))
    a2 = {float(v): i for i, v in enumerate(amps)}
    d2 = {float(v): j for j, v in enumerate(durations)}
    surface = np.full((amps.size, durations.size), np.nan, dtype=float)

    field = 'prob_low'
    if field not in raw.dtype.names:
        if 'signal_low' in raw.dtype.names:
            field = 'signal_low'
        else:
            raise KeyError(f'Neither prob_low nor signal_low found in dtype: {raw.dtype.names}')

    low_values = np.asarray(raw[field], dtype=float)
    if field == 'signal_low':
        p02 = float(np.percentile(low_values, 2))
        p98 = float(np.percentile(low_values, 98))
        scale = max(p98 - p02, 1e-12)
        low_values = np.clip((low_values - p02) / scale, 0.0, 1.0)

    for k, rec in enumerate(raw):
        surface[a2[float(rec['amp'])], d2[float(rec['length'])]] = float(low_values[k])
    return amps, durations, surface


def _candidate_rows(amps: np.ndarray, durations: np.ndarray, surface: np.ndarray, top_k: int = 12) -> list[dict[str, float]]:
    p10 = float(np.percentile(surface, 10))
    p90 = float(np.percentile(surface, 90))
    dynamic = max(p90 - p10, 1e-12)
    flat = surface.ravel()
    ids = np.argpartition(flat, -min(top_k, flat.size))[-min(top_k, flat.size):]
    ids = ids[np.argsort(flat[ids])[::-1]]
    out = []
    for idx in ids:
        i, j = np.unravel_index(int(idx), surface.shape)
        i0, i1 = max(0, i - 1), min(surface.shape[0], i + 2)
        j0, j1 = max(0, j - 1), min(surface.shape[1], j + 2)
        window = surface[i0:i1, j0:j1]
        mean_local = float(np.mean(window))
        margin = float(min(i / max(1, surface.shape[0] - 1), (surface.shape[0] - 1 - i) / max(1, surface.shape[0] - 1), j / max(1, surface.shape[1] - 1), (surface.shape[1] - 1 - j) / max(1, surface.shape[1] - 1)))
        time_score = 1.0 - (float(durations[j]) - float(durations.min())) / max(float(durations.max() - durations.min()), 1e-12)
        score = 0.25 * (mean_local / max(float(surface[i, j]), 1e-12)) + 0.25 * ((float(surface[i, j]) - p10) / dynamic) + 0.35 * time_score + 0.15 * min(margin / 0.25, 1.0)
        out.append({
            'amplitude': float(amps[i]),
            'duration': float(durations[j]),
            'peak': float(surface[i, j]),
            'local_mean': mean_local,
            'margin': margin,
            'score': float(score),
        })
    return out


def _resonance_row_candidates(amps: np.ndarray, durations: np.ndarray, surface: np.ndarray, max_candidates: int = 8) -> list[dict[str, float]]:
    early_limit = max(float(durations.min()) + 40.0, float(durations.min()) + 0.25 * float(durations.max() - durations.min()))
    early_mask = durations <= early_limit
    if not np.any(early_mask):
        early_mask = np.ones_like(durations, dtype=bool)
    row_maxima = np.max(surface[:, early_mask], axis=1)
    i = int(np.argmax(row_maxima))
    row = np.asarray(surface[i], dtype=float)
    candidates: list[dict[str, float]] = []
    peak = float(np.max(row))
    threshold = 0.90 * peak
    for j in range(1, row.size - 1):
        if row[j] >= row[j - 1] and row[j] >= row[j + 1] and row[j] >= threshold:
            j0, j1 = max(0, j - 1), min(row.size, j + 2)
            local_mean = float(np.mean(row[j0:j1]))
            candidates.append(
                {
                    'amplitude': float(amps[i]),
                    'duration': float(durations[j]),
                    'peak': float(row[j]),
                    'local_mean': local_mean,
                    'margin': float(
                        min(
                            i / max(1, surface.shape[0] - 1),
                            (surface.shape[0] - 1 - i) / max(1, surface.shape[0] - 1),
                            j / max(1, surface.shape[1] - 1),
                            (surface.shape[1] - 1 - j) / max(1, surface.shape[1] - 1),
                        )
                    ),
                    'score': float(0.65 * (1.0 - float(durations[j] - durations.min()) / max(float(durations.max() - durations.min()), 1e-12)) + 0.35 * float(row[j])),
                }
            )
    candidates.sort(key=lambda x: (x['duration'], -x['peak']))
    return candidates[:max_candidates]


def _default_choice(candidates: list[dict[str, float]]) -> dict[str, float]:
    if not candidates:
        return {'amplitude': 0.0, 'duration': 0.0, 'confidence': 0.0}
    best = max(candidates, key=lambda x: (x['score'], x['peak'] - 0.0015 * x['duration'], -x['duration']))
    return {'amplitude': float(best['amplitude']), 'duration': float(best['duration']), 'confidence': float(min(0.99, max(0.05, best['score'])))}


def _build_llm_config(raw: dict[str, Any]) -> LLMConfig:
    cfg = LLMConfig(
        enabled=bool(raw.get('enabled', True)),
        api_url=str(raw.get('api_url', 'https://api.openai.com/v1/responses')),
        api_key_env=str(raw.get('api_key_env', 'OPENAI_API_KEY')),
        model=str(raw.get('model', 'gpt-5.2')),
        temperature=float(raw.get('temperature', 0.10)),
        max_output_tokens=int(raw.get('max_output_tokens', 900)),
    )
    cfg.retry = RetryConfig(
        timeout_s=float(raw.get('timeout_s', 45.0)),
        max_retries=int(raw.get('max_retries', 2)),
        retry_backoff_s=float(raw.get('retry_backoff_s', 1.0)),
    )
    return cfg


def _llm_pick(
    data: ChevronData,
    pair: tuple[int, int],
    amps: np.ndarray,
    durations: np.ndarray,
    surface: np.ndarray,
    metadata: dict[str, Any],
    llm_raw_cfg: dict[str, Any],
) -> tuple[dict[str, float], str, str, dict[str, Any]]:
    loop_cfg = _closed_loop_cfg(llm_raw_cfg)
    smooth = _smooth2d(surface)
    llm_cfg = _build_llm_config(llm_raw_cfg)
    client = LLMClient(llm_cfg)
    prompt_text, prompt_path = _load_prompt_text(loop_cfg.get('prompt_path'))

    full_window = {
        'amplitude_min': float(np.min(amps)),
        'amplitude_max': float(np.max(amps)),
        'duration_min': float(np.min(durations)),
        'duration_max': float(np.max(durations)),
    }
    current_window = dict(full_window)
    eval_cache: dict[tuple[int, int], CandidateEval] = {}

    best_eval: CandidateEval | None = None
    no_improve = 0
    used_global_rescue = False
    posterior: dict[str, float] | None = None
    backend = 'heuristic_closed_loop'
    last_reason = ''
    rounds_trace: list[dict[str, Any]] = []

    max_rounds = int(loop_cfg['max_rounds']) if loop_cfg['enabled'] else 1
    for round_index in range(max_rounds):
        candidate_indices = _candidate_indices_for_window(
            surface=surface,
            smooth=smooth,
            amps=amps,
            durations=durations,
            window=current_window,
            top_k=int(loop_cfg['round_candidate_topk']),
        )
        if round_index == 0 or used_global_rescue:
            candidate_indices.extend(
                _global_seed_indices(
                    surface=surface,
                    smooth=smooth,
                    amps=amps,
                    durations=durations,
                    top_k=int(loop_cfg['global_candidate_topk']),
                )
            )
        deduped: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for i, j in candidate_indices:
            key = (int(i), int(j))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(key)

        ranked = sorted(
            (
                _evaluate_candidate(
                    data=data,
                    pair=pair,
                    amps=amps,
                    durations=durations,
                    i=i,
                    j=j,
                    cache=eval_cache,
                )
                for i, j in deduped
            ),
            key=lambda x: float(x.objective),
            reverse=True,
        )
        if not ranked:
            break

        round_best = ranked[0]
        round_second = ranked[1] if len(ranked) > 1 else ranked[0]
        improved_in_round = False
        if best_eval is None or float(round_best.objective) > float(best_eval.objective) + float(loop_cfg['min_improve']):
            best_eval = round_best
            no_improve = 0
            improved_in_round = True
        else:
            no_improve += 1
        posterior = _bayes_update(posterior, round_best)

        tool_outputs = _analysis_tool_outputs(
            smooth=smooth,
            amps=amps,
            durations=durations,
            window=current_window,
            ranked_candidates=ranked,
            posterior=posterior,
        )
        shortlist = _candidate_summary_rows(ranked, limit=int(loop_cfg['shortlist_size']))

        parsed: dict[str, Any] | None = None
        llm_error: str | None = None
        if client.available() and loop_cfg['enabled']:
            payload = {
                'dataset_name': str(metadata.get('dataset_name') or metadata.get('name') or ''),
                'round': int(round_index),
                'objective_target': 'maximize TotalScore and HardPass with robust boundary/plateau constraints',
                'pair': [int(pair[0]), int(pair[1])],
                'grid_shape': [int(surface.shape[0]), int(surface.shape[1])],
                'current_window': current_window,
                'current_best': _candidate_summary_rows([best_eval], limit=1)[0] if best_eval is not None else None,
                'candidate_shortlist': shortlist,
                'analysis_tools_available': CHEVRON_ANALYSIS_TOOLS,
                'analysis_tool_outputs': tool_outputs,
                'required_schema': {
                    'decision': 'continue|refine|rollback|mark_anomaly',
                    'acquisition_layer': {
                        'mode': 'coarse_scan|local_refine|verification|rollback',
                        'window_update': {
                            'amplitude_min': 'float',
                            'amplitude_max': 'float',
                            'duration_min': 'float',
                            'duration_max': 'float',
                        },
                    },
                    'analysis_layer': {
                        'tools': ['ridge_detection', 'local_surface_fit', 'leakage_constraint_check', 'bayesian_update'],
                        'notes': ['string'],
                    },
                    'decision_layer': {
                        'action': 'continue|refine|rollback|mark_anomaly',
                        'reason': 'string',
                    },
                    'proposal': {
                        'amplitude': 'float',
                        'duration_ns': 'float',
                        'confidence': 'float 0-1',
                    },
                    'expected_gain': 'float',
                    'risk': 'float 0-1',
                    'rationale': 'string',
                },
                'constraints': [
                    'Strict JSON only',
                    'Use the provided analysis tools and outputs',
                    'Prioritize evaluation metrics rather than earliest peak heuristic',
                    'Respect current window or explicitly provide a larger window_update',
                ],
            }
            system_prompt = (
                prompt_text
                + '\n\n你现在在离线 Chevron 数据集上运行“采集层-分析层-决策层”的闭环。'
                + '目标是按评估指标提升工作点（TotalScore/HardPass/Boundary/Margin/Plateau）。'
                + '仅输出严格 JSON。'
            )
            try:
                call = client.call(system_prompt=system_prompt, user_prompt=json.dumps(payload, ensure_ascii=False))
                backend = call.backend
                parsed = _parse_round_output(extract_json_object(call.text))
            except Exception as exc:
                llm_error = str(exc)

        if parsed is None:
            parsed = {
                'decision': 'refine' if no_improve == 0 else 'continue',
                'mode': ('local_refine' if no_improve == 0 else 'verification'),
                'window_update': {},
                'tools': list(CHEVRON_ANALYSIS_TOOLS),
                'amplitude': float(round_best.amplitude),
                'duration': float(round_best.duration),
                'confidence': _confidence_from_gap(round_best.objective, round_second.objective),
                'risk': float(tool_outputs['leakage_constraint_check']['risk']),
                'expected_gain': 0.0,
                'rationale': (
                    'deterministic closed-loop fallback'
                    if llm_error is None
                    else f'deterministic closed-loop fallback, llm failed: {llm_error}'
                ),
            }
            if llm_error is not None:
                backend = 'heuristic_closed_loop'

        proposal_amp = parsed.get('amplitude')
        proposal_dur = parsed.get('duration')
        if proposal_amp is None or proposal_dur is None:
            proposal_eval = round_best
        else:
            i_prop = _nearest_index(amps, float(proposal_amp))
            j_prop = _nearest_index(durations, float(proposal_dur))
            proposal_eval = _evaluate_candidate(
                data=data,
                pair=pair,
                amps=amps,
                durations=durations,
                i=int(i_prop),
                j=int(j_prop),
                cache=eval_cache,
            )

        improved_via_proposal = False
        if best_eval is None or float(proposal_eval.objective) > float(best_eval.objective) + float(loop_cfg['min_improve']):
            best_eval = proposal_eval
            no_improve = 0
            improved_via_proposal = True

        if parsed.get('decision') == 'rollback' and best_eval is not None:
            current_window = _local_window_around(
                amplitude=float(best_eval.amplitude),
                duration=float(best_eval.duration),
                amps=amps,
                durations=durations,
                amp_span_ratio=float(loop_cfg['local_amp_span_ratio']) * 1.15,
                dur_span_ratio=float(loop_cfg['local_dur_span_ratio']) * 1.15,
            )
        else:
            window_update = parsed.get('window_update') or {}
            if isinstance(window_update, dict) and window_update:
                merged_window = dict(current_window)
                for k in ['amplitude_min', 'amplitude_max', 'duration_min', 'duration_max']:
                    if window_update.get(k) is not None:
                        merged_window[k] = float(window_update[k])
                current_window = _clamp_window(merged_window, amps=amps, durations=durations)
            elif parsed.get('mode') == 'coarse_scan':
                current_window = dict(full_window)
            else:
                center_eval = proposal_eval if improved_via_proposal else round_best
                amp_ratio = float(loop_cfg['local_amp_span_ratio'])
                dur_ratio = float(loop_cfg['local_dur_span_ratio'])
                if parsed.get('mode') == 'verification':
                    amp_ratio *= 0.75
                    dur_ratio *= 0.75
                current_window = _local_window_around(
                    amplitude=float(center_eval.amplitude),
                    duration=float(center_eval.duration),
                    amps=amps,
                    durations=durations,
                    amp_span_ratio=amp_ratio,
                    dur_span_ratio=dur_ratio,
                )

        if best_eval is not None:
            posterior = _bayes_update(posterior, best_eval)

        last_reason = str(parsed.get('rationale') or '').strip()
        rounds_trace.append(
            {
                'round': int(round_index),
                'decision': str(parsed.get('decision')),
                'mode': str(parsed.get('mode')),
                'window': dict(current_window),
                'llm_tools': [str(t) for t in parsed.get('tools', [])],
                'round_best': _candidate_summary_rows([round_best], limit=1)[0],
                'proposal': _candidate_summary_rows([proposal_eval], limit=1)[0],
                'global_best': _candidate_summary_rows([best_eval], limit=1)[0] if best_eval is not None else None,
                'improved_in_round': bool(improved_in_round),
                'improved_via_proposal': bool(improved_via_proposal),
                'analysis_tools': tool_outputs,
            }
        )

        if no_improve >= int(loop_cfg['patience']):
            if not used_global_rescue:
                used_global_rescue = True
                current_window = dict(full_window)
            else:
                break
        if parsed.get('decision') == 'mark_anomaly' and round_index >= 1:
            break

    if best_eval is None:
        default = _default_choice(_candidate_rows(amps=amps, durations=durations, surface=surface, top_k=16))
        i_def = _nearest_index(amps, float(default['amplitude']))
        j_def = _nearest_index(durations, float(default['duration']))
        best_eval = _evaluate_candidate(
            data=data,
            pair=pair,
            amps=amps,
            durations=durations,
            i=i_def,
            j=j_def,
            cache=eval_cache,
        )
        backend = 'heuristic_closed_loop'
        last_reason = 'No valid closed-loop rounds, used deterministic default.'

    objectives = sorted((float(v.objective) for v in eval_cache.values()), reverse=True)
    top_obj = objectives[0] if objectives else float(best_eval.objective)
    sec_obj = objectives[1] if len(objectives) > 1 else top_obj
    confidence = _confidence_from_gap(top_obj, sec_obj)
    trace = {
        'prompt_path': prompt_path,
        'loop_cfg': loop_cfg,
        'rounds': rounds_trace,
        'best_objective': float(best_eval.objective),
        'best_metrics': best_eval.metrics,
        'candidate_evaluated': int(len(eval_cache)),
    }
    rationale = (
        last_reason
        or f'closed-loop finished after {len(rounds_trace)} rounds, objective={float(best_eval.objective):.4f}'
    )
    pick = {
        'amplitude': float(best_eval.amplitude),
        'duration': float(best_eval.duration),
        'confidence': float(confidence),
    }
    return pick, backend, rationale, trace


def _plot_overlay(out: Path, amps: np.ndarray, durations: np.ndarray, surface: np.ndarray, amplitude: float, duration: float, title: str) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.4, 6.2))
    im = ax.imshow(
        surface,
        origin='lower',
        aspect='auto',
        extent=[float(durations.min()), float(durations.max()), float(amps.min()), float(amps.max())],
        cmap='magma',
        vmin=0.0,
        vmax=1.0,
    )
    fig.colorbar(im, ax=ax, label='Excited-State Probability')
    ax.scatter([float(duration)], [float(amplitude)], color='cyan', marker='x', s=110, linewidths=2.2, label=f'LLM opt=({amplitude:.4f}, {duration:.1f})')
    ax.set_xlabel('Pulse Duration (ns)')
    ax.set_ylabel('Pulse Amplitude')
    ax.set_title(title)
    ax.legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def _sanitize_label(value: str) -> str:
    return value.replace('/', '__').replace('\\', '__').replace(' ', '_')


def solve_dataset(
    dataset_dir: Path,
    out_dir: Path,
    llm_cfg: dict[str, Any],
    pair: tuple[int, int] = PAIR,
    dataset_label: str | None = None,
) -> ChevronSolveResult:
    data = ChevronData.load(dataset_dir)
    metadata_path = dataset_dir / 'metadata.json'
    metadata = {} if not metadata_path.exists() else json.loads(metadata_path.read_text(encoding='utf-8'))
    amps, durations, surface = _load_surface(data, pair=pair)
    pick, backend, rationale, trace = _llm_pick(
        data=data,
        pair=pair,
        amps=amps,
        durations=durations,
        surface=surface,
        metadata=metadata,
        llm_raw_cfg=llm_cfg,
    )
    fit = SimpleNamespace(amplitude={pair: float(pick['amplitude'])}, duration={pair: float(pick['duration'])})
    metrics = compute_chevron_metrics(data=data, fit=fit, pair=pair, anchor_to_fit=True)
    label = _sanitize_label(dataset_label or dataset_dir.name)
    overlay_path = out_dir / f'{label}_llm_overlay.png'
    _plot_overlay(overlay_path, amps, durations, surface, float(pick['amplitude']), float(pick['duration']), f'LLM Chevron Solve | {label}')
    trace_path = out_dir / f'{label}_llm_trace.json'
    write_json(trace_path, trace)
    result = {
        'dataset_name': label,
        'amplitude': float(pick['amplitude']),
        'duration': float(pick['duration']),
        'confidence': float(pick['confidence']),
        'backend': backend,
        'rationale': rationale,
        'metrics': metrics,
        'metadata_reference': metadata,
        'overlay_path': str(overlay_path),
        'trace_path': str(trace_path),
    }
    write_json(out_dir / f'{label}_llm_result.json', result)
    return ChevronSolveResult(
        dataset_name=label,
        amplitude=float(pick['amplitude']),
        duration=float(pick['duration']),
        confidence=float(pick['confidence']),
        rationale=rationale,
        backend=backend,
        metrics=metrics,
        overlay_path=overlay_path,
    )


def solve_dataset_traditional(
    dataset_dir: Path,
    out_dir: Path,
    method: str,
    pair: tuple[int, int] = PAIR,
    dataset_label: str | None = None,
) -> ChevronSolveResult:
    if method not in TRADITIONAL_METHODS:
        raise ValueError(f'Unsupported traditional method: {method}')

    data = ChevronData.load(dataset_dir)
    metadata_path = dataset_dir / 'metadata.json'
    metadata = {} if not metadata_path.exists() else json.loads(metadata_path.read_text(encoding='utf-8'))
    amps, durations, surface = _load_surface(data, pair=pair)

    smooth = _smooth2d(surface)
    stdev = float(np.std(smooth, ddof=1)) if smooth.size > 1 else 0.0
    i_idx, j_idx = np.indices(smooth.shape)
    edge_dist = np.minimum.reduce(
        [
            i_idx,
            smooth.shape[0] - 1 - i_idx,
            j_idx,
            smooth.shape[1] - 1 - j_idx,
        ]
    ).astype(float)
    score = smooth + 0.06 * edge_dist * stdev
    det_flat = int(np.nanargmax(score))
    det_i, det_j = np.unravel_index(det_flat, score.shape)
    i, j = _traditional_pick(method=method, score=score, edge_dist=edge_dist, det_i=int(det_i), det_j=int(det_j))

    amplitude = float(amps[int(i)])
    duration = float(durations[int(j)])
    flat = score.ravel()
    best = float(score[int(i), int(j)])
    if flat.size > 1:
        second = float(np.partition(flat, -2)[-2])
    else:
        second = best
    confidence = float(max(0.0, min(1.0, (best - second) / max(abs(best), 1e-9))))

    fit = SimpleNamespace(amplitude={pair: amplitude}, duration={pair: duration})
    metrics = compute_chevron_metrics(data=data, fit=fit, pair=pair, anchor_to_fit=True)
    label = _sanitize_label(dataset_label or dataset_dir.name)
    overlay_path = out_dir / f'{label}_{method}_overlay.png'
    _plot_overlay(
        overlay_path,
        amps,
        durations,
        surface,
        amplitude,
        duration,
        f'{method} Chevron Solve | {label}',
    )
    result = {
        'dataset_name': label,
        'method': method,
        'amplitude': amplitude,
        'duration': duration,
        'confidence': confidence,
        'backend': 'traditional',
        'rationale': f'traditional method: {method}',
        'metrics': metrics,
        'metadata_reference': metadata,
        'overlay_path': str(overlay_path),
    }
    write_json(out_dir / f'{label}_{method}_result.json', result)
    return ChevronSolveResult(
        dataset_name=label,
        amplitude=amplitude,
        duration=duration,
        confidence=confidence,
        rationale=f'traditional method: {method}',
        backend='traditional',
        metrics=metrics,
        overlay_path=overlay_path,
    )
