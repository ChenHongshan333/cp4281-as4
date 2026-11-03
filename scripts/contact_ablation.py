"""Run matched zero-input/contact-geometry trials, then compare fixed val scores.

Both arms start from scratch with identical parameter shapes, initialization
seed, training windows and update budget. No test split, projections or rollout
training are used. Defaults are bounded 200-step smoke runs, not long training.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from rigid_sim.paths import PROJECT_ROOT, TEMP_DIR


def run_child(command, log):
    with Path(log).open('w', encoding='utf-8') as handle:
        process = subprocess.Popen([sys.executable, '-u', '-B', '-m', *command],
                                   cwd=PROJECT_ROOT, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in process.stdout:
            print(line, end='', flush=True)
            handle.write(line)
            handle.flush()
        code = process.wait()
    if code:
        raise RuntimeError(f'Child failed with exit {code}; inspect {log}')


def compare(output):
    output = Path(output)
    records = {}
    pairs = []
    runs, scores = [], []
    for mode in ('zeros', 'geometry'):
        arm = output / mode
        run = json.loads((arm / 'train/run.json').read_text(encoding='utf-8'))
        score = json.loads((arm / 'eval/scores.json').read_text(encoding='utf-8'))
        diagnostics = json.loads((arm / 'eval/diagnostics.json').read_text(encoding='utf-8'))
        summary = json.loads((arm / 'train/summary.json').read_text(encoding='utf-8'))
        if run['model']['contact_mode'] != mode:
            raise ValueError('Wrong contact mode in experiment record.')
        with np.load(arm / 'eval/e1_windows.npz', allow_pickle=False) as z:
            pairs.append(z['windows'].copy())
        runs.append(run)
        scores.append(score)
        records[mode] = {
            'parameters': run['parameters'], 'best_step': summary['best_step'],
            'selection_val_e1': summary['best_val_e1'], 'e1': score['e1']['e1'],
            'er_percent': score['rollout']['er_percent'],
            'model_mean_error_mm': score['e1']['model_mean_scene_error_m'] * 1000,
            'ground_fraction_above_2cm': diagnostics['rollout_overall']['pred_mean_fraction_ground_penetration_above_2cm'],
            'hinge_fraction_above_2cm': diagnostics['rollout_overall']['pred_mean_fraction_hinge_gap_m_above_2cm'],
            'pin_fraction_above_2cm': diagnostics['rollout_overall']['pred_mean_fraction_pin_drift_m_above_2cm'],
            'train_seconds': summary['elapsed_seconds'], 'weights_sha256': score['weights_sha256']}
        records[mode]['training_window_indices_sha256'] = summary.get('training_window_indices_sha256')
    common = ('seed', 'history', 'root', 'training_split', 'validation_split', 'parameters',
              'train_episodes_used', 'val_episodes_used', 'steps', 'batch_size', 'lr',
              'validate_every', 'val_windows', 'meta_sha256', 'source_sha256')
    if any(runs[0][key] != runs[1][key] for key in common):
        raise ValueError('Training configurations differ beyond the contact mode.')
    configurations = [{key: value for key, value in run['model'].items() if key != 'contact_mode'} for run in runs]
    if configurations[0] != configurations[1]:
        raise ValueError('Other model settings differ.')
    if records['zeros']['training_window_indices_sha256'] != records['geometry']['training_window_indices_sha256']:
        raise ValueError('Training sample streams differ.')
    if any(scores[0][key] != scores[1][key] for key in ('root', 'split', 'seed', 'meta_sha256', 'shard_sha256')):
        raise ValueError('Evaluation data or seeds differ.')
    if not np.array_equal(pairs[0], pairs[1]):
        raise ValueError('Evaluation window pairs differ.')
    if scores[0]['rollout']['episodes'] != scores[1]['rollout']['episodes']:
        raise ValueError('Rollout episode counts differ.')
    result = {'status': 'complete', 'matched_fields': list(common),
              'e1_windows': len(pairs[0]), 'rollout_episodes': scores[0]['rollout']['episodes'],
              'pair_sha256': hashlib.sha256(pairs[0].tobytes()).hexdigest(), 'arms': records,
              'geometry_minus_zeros_e1': records['geometry']['e1'] - records['zeros']['e1'],
              'geometry_minus_zeros_er_percentage_points': records['geometry']['er_percent'] - records['zeros']['er_percent'],
              'note': 'Single-seed short validation ablation; lower E1/ER is better. '
                      'Contact information only; no projection or multi-step training. Not final test scores. '
                      'Timing includes data loading/validation and is not an inference benchmark.'}
    (output / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--train-episodes', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--val-episodes', type=int, default=200)
    parser.add_argument('--selection-windows', type=int, default=2000)
    parser.add_argument('--score-windows', type=int, default=20_000)
    parser.add_argument('--seed', type=int, default=4281)
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(args.root.resolve()):
        parser.error('Use a fresh output directory outside the data root.')
    if not 1 <= args.steps <= 1000 or not 1 <= args.train_episodes <= 5000:
        parser.error('This short ablation permits at most 1000 steps and 5000 train episodes.')
    if (not 1 <= args.batch_size <= 256 or args.val_episodes < 1
            or args.selection_windows < 1 or args.score_windows < 1):
        parser.error('Use batch size 1..256 and positive validation counts.')
    TEMP_DIR.mkdir(exist_ok=True)
    os.environ.setdefault('TMPDIR', str(TEMP_DIR))
    if os.name == 'nt':
        os.environ['TMP'] = os.environ['TEMP'] = str(TEMP_DIR)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'experiment.json').write_text(
        json.dumps({key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(args).items()}, indent=2) + '\n', encoding='utf-8')
    for mode in ('zeros', 'geometry'):
        arm = args.output / mode
        arm.mkdir()
        print(f'Contact ablation: {mode}', flush=True)
        run_child(['scripts.train', '--root', str(args.root.resolve()), '--output', str((arm/'train').resolve()),
                   '--purpose', 'smoke', '--contact-mode', mode, '--device', args.device,
                   '--steps', str(args.steps), '--batch-size', str(args.batch_size),
                   '--max-train-episodes', str(args.train_episodes), '--val-episodes', str(args.val_episodes),
                   '--val-windows', str(args.selection_windows), '--rollout-episodes', str(min(8, args.val_episodes)),
                   '--validate-every', str(min(100, args.steps)), '--seed', str(args.seed)], arm/'train_stdout.log')
        command = ['scripts.evaluate', '--root', str(args.root.resolve()), '--split', 'val',
                   '--weights-dir', str((arm/'train/best').resolve()), '--device', args.device,
                   '--windows', str(args.score_windows), '--seed', str(args.seed),
                   '--max-episodes', str(args.val_episodes), '--batch-size', str(args.batch_size),
                   '--diagnostics', '--output', str((arm/'eval').resolve())]
        if args.plot:
            command.append('--plot')
        run_child(command, arm/'eval_stdout.log')
    compare(args.output)


if __name__ == '__main__':
    main()
