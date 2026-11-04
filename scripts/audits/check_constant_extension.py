"""Audit a downloaded constant-LR extension and its selected validation results."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate import sha256
from scripts.evaluate_candidates import verify_prefix


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def audit(run_dir, reference_dir, cpu_dir):
    train = run_dir / 'train'
    run = read(train / 'run.json')
    prefix = verify_prefix(train, reference_dir / 'train')
    rows = [json.loads(line) for line in (train / 'train_log.jsonl').read_text().splitlines()]
    assert all(row['learning_rate'] == run['lr'] for row in rows)
    history = [json.loads(line) for line in (train / 'validation_checkpoints.jsonl').read_text().splitlines()]
    assert [row['step'] for row in history] == list(range(run['validate_every'], run['steps']+1, run['validate_every']))
    for row in history:
        checkpoint = train / row['snapshot']
        assert sha256(checkpoint) == row['weights_sha256']
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        assert saved['training']['optimizer_steps'] == row['step']
        assert saved['config'] == run['model']
        assert all(torch.isfinite(t).all() for t in saved['state_dict'].values())
    selection = read(train / 'checkpoint_selection.json')
    assert selection['best_e1'] == min(history, key=lambda row: row['e1'])
    assert selection['best_er'] == min(history, key=lambda row: row['er_percent'])
    candidate_dir = run_dir / 'candidate_eval'
    candidates = read(candidate_dir / 'candidate_scores.json')
    assert candidates['prefix_check']['prefix_tensors_equal']
    assert candidates['source_sha256']['scripts/evaluate_candidates.py'] == sha256(Path('scripts/evaluate_candidates.py'))
    assert candidates['launch_script_sha256'] == sha256(run_dir / 'launch.sbatch')
    assert sha256(run_dir / 'launch.sbatch') == sha256(Path('cluster/train_constant_30k.sbatch'))
    reference = read(reference_dir / 'eval/best_e1/scores.json')
    with np.load(reference_dir / 'eval/best_e1/e1_windows.npz') as saved:
        pairs, baseline = saved['windows'].copy(), saved['baseline_errors_m'].copy()
    stages = {}
    common = ('split', 'history', 'device', 'seed', 'meta_sha256', 'shard_sha256',
              'position_correction', 'attachment_tolerance_m', 'source_sha256')
    for stage, row in candidates['candidates'].items():
        evaluation = candidate_dir / row['evaluation_directory']
        score = read(evaluation / 'scores.json')
        assert all(score[key] == reference[key] for key in common)
        assert score['weights_sha256'] == row['weights_sha256'] == sha256(train / stage / 'model.pt')
        assert score['e1']['e1'] == row['e1'] and score['rollout']['er_percent'] == row['er_percent']
        with np.load(evaluation / 'e1_windows.npz') as saved:
            assert np.array_equal(pairs, saved['windows']) and np.array_equal(baseline, saved['baseline_errors_m'])
            np.testing.assert_allclose(saved['model_errors_m'].sum()/baseline.sum(), row['e1'], rtol=1e-12)
        stages[stage] = row
    cpu = read(cpu_dir / 'scores.json')
    best_dir = candidate_dir / candidates['evaluation_mapping']['best_e1']
    best = read(best_dir / 'scores.json')
    diag = read(best_dir / 'diagnostics.json')
    assert cpu['weights_sha256'] == best['weights_sha256']
    with np.load(cpu_dir / 'e1_windows.npz') as saved:
        assert np.array_equal(pairs, saved['windows'])
        np.testing.assert_allclose(baseline, saved['baseline_errors_m'], rtol=1e-10, atol=1e-12)
    assert abs(cpu['e1']['e1'] - best['e1']['e1']) < 1e-4
    by_motion = diag['one_frame']['by_motion']
    moving_share = by_motion['moving']['windows'] * by_motion['moving']['model_mean_error_mm'] / (best['e1']['model_total_scene_error_m']*1000)
    return {'status': 'PASS', 'prefix_check': prefix, 'snapshots_verified': len(history),
            'candidates': stages, 'reference_e1': reference['e1']['e1'],
            'reference_er_percent': reference['rollout']['er_percent'],
            'cpu_repeat_e1': cpu['e1']['e1'], 'cpu_repeat_er_percent': cpu['rollout']['er_percent'],
            'cpu_gpu_e1_absolute_difference': abs(cpu['e1']['e1']-best['e1']['e1']),
            'best_e1_mean_particle_error_mm': best['e1']['model_mean_scene_error_m']*1000,
            'threshold_mean_particle_error_mm': best['e1']['baseline_mean_scene_error_m']*1000/3,
            'best_e1_margin_below_one_third': 1/3-best['e1']['e1'],
            'one_frame_by_scene': diag['one_frame']['by_scene'], 'one_frame_by_motion': by_motion,
            'moving_window_error_share': moving_share,
            'training_loss_first_last_1000': {name:float(np.mean([row['loss_cm2'] for row in sample]))
                                            for name,sample in [('first',rows[:1000]),('last',rows[-1000:])]},
            'note': 'Reused validation prefix: 20,000 windows and 200 rollouts. CPU rollout is a separate numerical execution. No training, test evaluation or promotion.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--reference-dir', type=Path, required=True)
    parser.add_argument('--cpu-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a fresh report file.')
    torch.set_num_threads(1)
    result = audit(args.run_dir, args.reference_dir, args.cpu_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
