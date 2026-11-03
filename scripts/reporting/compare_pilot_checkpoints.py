"""Compare saved best/latest evaluations under one identical local setup.

Reads existing scores and training logs only. Optionally renders figures;
never evaluates weights, trains a model, edits checkpoints or chooses defaults.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from rigid_sim.paths import MATPLOTLIB_DIR


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def compare(run_dir, local_root):
    provenance = read_json(local_root / 'provenance_check.json')
    if provenance['status'] != 'PASS':
        raise ValueError('Downloaded run provenance must pass first.')
    scores, pairs, baselines, identities = [], [], [], []
    arms = {}
    for stage in ('best', 'latest'):
        path = local_root / stage
        score = read_json(path / 'scores.json')
        diagnostics = read_json(path / 'diagnostics.json')
        rows = read_json(path / 'diagnostic_episodes.json')
        identities.append([(r['episode'], r['episode_seed'], r['scene_type']) for r in rows])
        scores.append(score)
        with np.load(path / 'e1_windows.npz') as saved:
            pairs.append(saved['windows'].copy())
            baselines.append(saved['baseline_errors_m'].copy())
        if score['weights_sha256'] != provenance['checkpoints'][stage]['sha256']:
            raise ValueError('Evaluation weights differ from the audited download.')
        if (score['status'] != 'complete' or score['split'] != 'val'
                or score['position_correction_override'] is not None
                or score['attachment_tolerance_override_mm'] is not None):
            raise ValueError('Expected successful validation with saved correction settings.')
        physical = diagnostics['rollout_overall']
        arms[stage] = {'step': provenance['checkpoints'][stage]['step'], 'e1': score['e1']['e1'],
                       'er_percent': score['rollout']['er_percent'], 'weights_sha256': score['weights_sha256'],
                       'ground_fraction_above_2cm': physical['pred_mean_fraction_ground_penetration_above_2cm'],
                       'hinge_fraction_above_2cm': physical['pred_mean_fraction_hinge_gap_m_above_2cm'],
                       'pin_fraction_above_2cm': physical['pred_mean_fraction_pin_drift_m_above_2cm'],
                       'max_hinge_gap_mm': max(r['pred_max_hinge_gap_m'] for r in rows)*1000,
                       'max_pin_drift_mm': max(r['pred_max_pin_drift_m'] for r in rows)*1000,
                       'resting_frame_mean_pred_speed_m_s': physical['pred_mean_speed_on_true_rest_m_s'],
                       'baseline_accurate': diagnostics['one_frame']['by_baseline_error']['at_most_0.1_mm'],
                       'by_motion': diagnostics['one_frame']['by_motion'],
                       'by_scene': {kind: {'e1': group['e1'],
                                           'er_percent': diagnostics['rollout_by_scene'][kind]['er_percent']}
                                    for kind, group in diagnostics['one_frame']['by_scene'].items()}}
    common = ('root', 'split', 'history', 'device', 'seed', 'torch', 'numpy', 'meta_sha256', 'shard_sha256',
              'source_sha256', 'position_correction', 'attachment_tolerance_m')
    if any(scores[0][k] != scores[1][k] for k in common) or identities[0] != identities[1]:
        raise ValueError('Local evaluation settings, data or episode identities differ.')
    if any(scores[0]['rollout'][k] != scores[1]['rollout'][k]
           for k in ('episodes', 'start_frame', 'last_frame', 'steps_per_episode')):
        raise ValueError('Rollout scopes differ.')
    if not np.array_equal(pairs[0], pairs[1]) or not np.array_equal(baselines[0], baselines[1]):
        raise ValueError('Local validation windows or baseline errors differ.')
    cluster = read_json(run_dir / 'eval/scores.json')
    cluster_rows = read_json(run_dir / 'eval/diagnostic_episodes.json')
    if identities[0] != [(r['episode'], r['episode_seed'], r['scene_type']) for r in cluster_rows]:
        raise ValueError('Cluster/local validation episodes differ.')
    with np.load(run_dir / 'eval/e1_windows.npz') as saved:
        if not np.array_equal(pairs[0], saved['windows']):
            raise ValueError('Cluster/local window identities differ.')
        # Allow small floating-point differences in particle placement/distances
        # across operating systems, while requiring identical window identities.
        np.testing.assert_allclose(baselines[0], saved['baseline_errors_m'], rtol=1e-10, atol=1e-12)
    return {'status': 'complete', 'matched_local_fields': list(common),
            'windows': len(pairs[0]), 'episodes': scores[0]['rollout']['episodes'],
            'pair_sha256': hashlib.sha256(pairs[0].tobytes()).hexdigest(), 'arms': arms,
            'latest_minus_best_e1': arms['latest']['e1'] - arms['best']['e1'],
            'latest_minus_best_er_percentage_points': arms['latest']['er_percent'] - arms['best']['er_percent'],
            'best_cpu_minus_cluster_e1': arms['best']['e1'] - cluster['e1']['e1'],
            'best_cpu_minus_cluster_er_percentage_points': arms['best']['er_percent'] - cluster['rollout']['er_percent'],
            'note': 'Retained weights from one run, common local val-prefix evaluation; no test data or new training. '
                    'CPU/GPU rollout differences may grow autoregressively. No automatic checkpoint/default promotion.'}


def plot(run_dir, output, report):
    os.environ['MPLCONFIGDIR'] = str(MATPLOTLIB_DIR)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    labels = [f'{stage}: step {report["arms"][stage]["step"]:,}' for stage in ('best', 'latest')]
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout='constrained')
    for axis, key, title, ylabel, scale in (
            (axes[0], 'e1', f'E1: {report["windows"]:,} windows', 'Error ratio', 1),
            (axes[1], 'er_percent', f'ER: {report["episodes"]} episodes', 'Arena width (%)', 1),
            (axes[2], 'ground_fraction_above_2cm', 'Ground penetration above 2 cm', 'Scene frames (%)', 100)):
        values = [report['arms'][stage][key]*scale for stage in ('best', 'latest')]
        bars = axis.bar(labels, values, color=('#697586', '#287f88'))
        axis.bar_label(bars, fmt='%.4f' if key == 'e1' else '%.2f', padding=3, fontsize=9)
        axis.set(title=title, ylabel=ylabel, ylim=(0, max(values)*1.25))
        axis.tick_params(axis='x', labelrotation=10, labelsize=8)
        axis.grid(axis='y', alpha=.2)
    axes[0].axhline(1/3, color='black', ls=':', lw=1)
    figure.suptitle('Retained pilot checkpoints: same local evaluation setup', fontsize=12)
    figure.savefig(output / 'comparison.png', dpi=160)
    plt.close(figure)

    rows = [json.loads(line) for line in (run_dir / 'train_log.jsonl').read_text(encoding='utf-8').splitlines()]
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout='constrained')
    selected = [r for r in rows if 'val_e1' in r]
    axes[0].plot([r['step'] for r in selected], [r['val_e1'] for r in selected], marker='o')
    axes[0].axvline(report['arms']['best']['step'], color='#697586', ls=':', label='Saved best E1')
    axes[0].set(title='Selection E1: 2,000 windows', ylabel='Error ratio')
    axes[0].legend(fontsize=8)
    rollouts = [r for r in rows if 'val_er_percent' in r]
    axes[1].plot([r['step'] for r in rollouts], [r['val_er_percent'] for r in rollouts], marker='o', color='#287f88')
    axes[1].set(title='Latest-checkpoint ER: 32 episodes', ylabel='Arena width (%)')
    for axis in axes:
        axis.set_xlabel('Optimizer updates')
        axis.grid(alpha=.2)
    figure.suptitle('Training diagnostics use smaller samples than final evaluation', fontsize=11)
    figure.savefig(output / 'training_progress.png', dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--local-root', required=True, type=Path)
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    output = args.local_root / 'comparison.json'
    if output.exists() or (args.plot and any((args.local_root / name).exists() for name in ('comparison.png', 'training_progress.png'))):
        parser.error('Comparison outputs already exist.')
    result = compare(args.run_dir, args.local_root)
    output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    if args.plot:
        plot(args.run_dir, args.local_root, result)
    print(json.dumps({'arms': result['arms'], 'best_cpu_minus_cluster_e1': result['best_cpu_minus_cluster_e1'],
                      'best_cpu_minus_cluster_er_percentage_points': result['best_cpu_minus_cluster_er_percentage_points']}, indent=2))


if __name__ == '__main__':
    main()
