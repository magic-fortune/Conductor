#!/usr/bin/env python3
#  python main.py --config configs/chevron_dataset_llm.yaml --mode generate
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from data.chevron import discover_dataset_dirs, generate_all_datasets
from llm.chevron_dataset_solver import TRADITIONAL_METHODS, solve_dataset, solve_dataset_traditional
from utils.io import read_yaml, write_csv, write_json

EVAL_METRIC_KEYS = [
    'TotalScore',
    'StrengthScore',
    'RobustnessScore',
    'TimeScore',
    'MarginScore',
    'PlateauScore',
    'BoundaryMargin',
    'StripeConsistency',
    'HardPass',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Chevron hardware-trace registration + LLM solver pipeline')
    parser.add_argument('--config', type=Path, default=Path('configs/chevron_dataset_llm.yaml'))
    parser.add_argument('--mode', choices=['generate', 'solve', 'all'], default='generate')
    return parser.parse_args()


def _parse_pair_and_gt(dataset_dir: Path) -> tuple[tuple[int, int], float | None, float | None]:
    metadata_path = dataset_dir / 'metadata.json'
    if not metadata_path.exists():
        return (0, 2), None, None
    try:
        obj = json.loads(metadata_path.read_text(encoding='utf-8'))
    except Exception:
        return (0, 2), None, None
    pair_raw = obj.get('pair')
    pair = (0, 2)
    if isinstance(pair_raw, list) and len(pair_raw) == 2:
        pair = (int(pair_raw[0]), int(pair_raw[1]))
    argmax = obj.get('stored_surface_argmax')
    gt_amp = None
    gt_dur = None
    if isinstance(argmax, dict):
        if argmax.get('amplitude') is not None:
            gt_amp = float(argmax.get('amplitude'))
        if argmax.get('duration_ns') is not None:
            gt_dur = float(argmax.get('duration_ns'))
    return pair, gt_amp, gt_dur


def _split_and_noise(label: str) -> tuple[str, str | None]:
    parts = label.split('/')
    if not parts:
        return 'unknown', None
    if parts[0] == 'no_noise':
        return 'no_noise', None
    if parts[0] == 'with_noise':
        return 'with_noise', parts[1] if len(parts) > 1 else None
    return parts[0], parts[1] if len(parts) > 1 else None


def _attach_eval_metrics(row: dict[str, Any], metrics: dict[str, Any] | None) -> dict[str, Any]:
    metrics = metrics or {}
    for key in EVAL_METRIC_KEYS:
        value = metrics.get(key)
        row[key] = None if value is None else float(value)
    return row


def _per_method_eval(
    prediction_rows: list[dict[str, Any]],
    methods: list[str],
) -> dict[str, dict[str, float | int | None]]:
    out: dict[str, dict[str, float | int | None]] = {}
    for method in methods:
        subset = [r for r in prediction_rows if str(r.get('method')) == method]
        item: dict[str, float | int | None] = {'n': int(len(subset))}
        for key in EVAL_METRIC_KEYS:
            vals = [float(r[key]) for r in subset if r.get(key) is not None]
            item[f'{key}_mean'] = None if not vals else float(sum(vals) / len(vals))
        out[method] = item
    return out


def main() -> int:
    args = parse_args()
    cfg = read_yaml(args.config)
    datasets_cfg = dict(cfg.get('datasets', {}))
    output_dir = Path(datasets_cfg.get('output_dir', 'data/chevron'))
    llm_cfg = dict(cfg.get('llm', {}))

    bundles = []
    if args.mode in {'generate', 'all'}:
        bundles = generate_all_datasets(output_dir=output_dir, cfg=datasets_cfg)
    else:
        manifest = output_dir / 'manifest.json'
        if not manifest.exists():
            raise FileNotFoundError(f'Missing manifest: {manifest}. Run --mode generate first.')
        bundles = []

    results_dir = output_dir / 'llm_results'
    results_dir.mkdir(parents=True, exist_ok=True)
    solved = []
    prediction_rows: list[dict[str, Any]] = []
    if args.mode in {'solve', 'all'}:
        dataset_dirs = discover_dataset_dirs(output_dir)
        if not dataset_dirs:
            raise FileNotFoundError(f'No dataset directories found under {output_dir}. Run --mode generate first.')
        for dataset_dir in dataset_dirs:
            try:
                label = str(dataset_dir.relative_to(output_dir))
            except ValueError:
                label = dataset_dir.name
            split, noise_type = _split_and_noise(label)
            pair, gt_amp, gt_dur = _parse_pair_and_gt(dataset_dir)

            llm_result = solve_dataset(dataset_dir, results_dir, llm_cfg, pair=pair, dataset_label=label)
            solved.append(llm_result)
            prediction_rows.append(
                _attach_eval_metrics(
                    {
                        'dataset': label,
                        'split': split,
                        'noise_type': noise_type,
                        'method': 'llm',
                        'backend': llm_result.backend,
                        'amplitude': float(llm_result.amplitude),
                        'duration_ns': float(llm_result.duration),
                        'confidence': float(llm_result.confidence),
                        'gt_amplitude': gt_amp,
                        'gt_duration_ns': gt_dur,
                        'abs_err_amplitude': (None if gt_amp is None else abs(float(llm_result.amplitude) - float(gt_amp))),
                        'abs_err_duration_ns': (None if gt_dur is None else abs(float(llm_result.duration) - float(gt_dur))),
                    },
                    llm_result.metrics,
                )
            )

            for method in TRADITIONAL_METHODS:
                trad_result = solve_dataset_traditional(
                    dataset_dir=dataset_dir,
                    out_dir=results_dir,
                    method=method,
                    pair=pair,
                    dataset_label=label,
                )
                prediction_rows.append(
                    _attach_eval_metrics(
                        {
                            'dataset': label,
                            'split': split,
                            'noise_type': noise_type,
                            'method': method,
                            'backend': trad_result.backend,
                            'amplitude': float(trad_result.amplitude),
                            'duration_ns': float(trad_result.duration),
                            'confidence': float(trad_result.confidence),
                            'gt_amplitude': gt_amp,
                            'gt_duration_ns': gt_dur,
                            'abs_err_amplitude': (None if gt_amp is None else abs(float(trad_result.amplitude) - float(gt_amp))),
                            'abs_err_duration_ns': (None if gt_dur is None else abs(float(trad_result.duration) - float(gt_dur))),
                        },
                        trad_result.metrics,
                    )
                )

    summary = {
        'output_dir': str(output_dir),
        'registered_datasets': [b.name for b in bundles],
        'solved_datasets': [
            {
                'dataset_name': s.dataset_name,
                'amplitude': s.amplitude,
                'duration': s.duration,
                'confidence': s.confidence,
                'backend': s.backend,
                'total_score': s.metrics.get('TotalScore'),
                'boundary_margin': s.metrics.get('BoundaryMargin'),
                'stripe_consistency': s.metrics.get('StripeConsistency'),
                'overlay_path': str(s.overlay_path),
            }
            for s in solved
        ],
    }
    if prediction_rows:
        pred_dir = output_dir / 'predictions'
        pred_dir.mkdir(parents=True, exist_ok=True)
        pred_csv = pred_dir / 'method_predictions.csv'
        write_csv(pred_csv, prediction_rows)
        per_method_mae: dict[str, dict[str, float | None]] = {}
        methods = ['llm'] + [str(m) for m in TRADITIONAL_METHODS]
        for method in methods:
            subset = [r for r in prediction_rows if str(r.get('method')) == method]
            amp_err = [float(r['abs_err_amplitude']) for r in subset if r.get('abs_err_amplitude') is not None]
            dur_err = [float(r['abs_err_duration_ns']) for r in subset if r.get('abs_err_duration_ns') is not None]
            per_method_mae[method] = {
                'amplitude_mae': (None if not amp_err else float(sum(amp_err) / len(amp_err))),
                'duration_ns_mae': (None if not dur_err else float(sum(dur_err) / len(dur_err))),
                'n': int(len(subset)),
            }
        per_method_eval = _per_method_eval(prediction_rows=prediction_rows, methods=methods)
        eval_rows = [{'method': m, **per_method_eval[m]} for m in methods]
        eval_csv = pred_dir / 'method_metric_comparison.csv'
        write_csv(eval_csv, eval_rows)

        rank_total = sorted(
            methods,
            key=lambda m: (
                float('-inf')
                if per_method_eval[m].get('TotalScore_mean') is None
                else float(per_method_eval[m]['TotalScore_mean'])
            ),
            reverse=True,
        )
        rank_stripe = sorted(
            methods,
            key=lambda m: (
                float('inf')
                if per_method_eval[m].get('StripeConsistency_mean') is None
                else float(per_method_eval[m]['StripeConsistency_mean'])
            ),
        )
        summary['prediction_csv'] = str(pred_csv)
        summary['prediction_rows'] = len(prediction_rows)
        summary['per_method_mae'] = per_method_mae
        summary['metric_comparison_csv'] = str(eval_csv)
        summary['per_method_eval'] = per_method_eval
        summary['metric_rankings'] = {
            'by_total_score_desc': rank_total,
            'by_stripe_consistency_asc': rank_stripe,
        }
    manifest_path = output_dir / 'manifest.json'
    if manifest_path.exists():
        try:
            summary['manifest'] = json.loads(manifest_path.read_text(encoding='utf-8'))
        except Exception:
            summary['manifest'] = {'path': str(manifest_path)}
    write_json(output_dir / 'summary.json', summary)
    print(summary)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
