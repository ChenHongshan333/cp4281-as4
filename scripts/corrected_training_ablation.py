"""Train matched raw-loss/corrected-loss contact models with identical inference.

Both arms use attachment correction for validation, checkpoint selection and
scoring. Only the training loss input differs. Bounded own-data train/val
experiment; no test split, resume, long training or default promotion.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from rigid_sim.paths import TEMP_DIR
from scripts.contact_ablation import run_child


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def compare(output):
    records, runs, summaries, scores, pairs, baselines, identities = {}, [], [], [], [], [], []
    for arm, expected_flag in (('raw_loss', False), ('corrected_loss', True)):
        path = output / arm
        run = read_json(path / 'train/run.json')
        summary = read_json(path / 'train/summary.json')
        score = read_json(path / 'eval/scores.json')
        diagnostics = read_json(path / 'eval/diagnostics.json')
        rows = read_json(path / 'eval/diagnostic_episodes.json')
        identities.append([(r['episode'], r['episode_seed'], r['scene_type']) for r in rows])
        if run['train_through_correction'] != expected_flag or summary['train_through_correction'] != expected_flag:
            raise ValueError('Unexpected training-output configuration.')
        settings = run['inference_settings']
        if (score['position_correction'] != settings['position_correction']
                or score['attachment_tolerance_m'] != settings['attachment_tolerance_m']
                or score['position_correction_override'] is not None
                or score['attachment_tolerance_override_mm'] is not None):
            raise ValueError('Scoring must load the saved correction settings without overrides.')
        if summary['status'] != 'complete' or score['split'] != 'val':
            raise ValueError('Expected complete training and validation scoring.')
        with np.load(path / 'eval/e1_windows.npz') as saved:
            pairs.append(saved['windows'].copy())
            baselines.append(saved['baseline_errors_m'].copy())
        runs.append(run)
        summaries.append(summary)
        scores.append(score)
        physical = diagnostics['rollout_overall']
        records[arm] = {'training_output': run['training_output'], 'best_step': summary['best_step'],
                        'selection_val_e1': summary['best_val_e1'], 'e1': score['e1']['e1'],
                        'er_percent': score['rollout']['er_percent'], 'weights_sha256': score['weights_sha256'],
                        'ground_fraction_above_2cm': physical['pred_mean_fraction_ground_penetration_above_2cm'],
                        'hinge_fraction_above_2cm': physical['pred_mean_fraction_hinge_gap_m_above_2cm'],
                        'pin_fraction_above_2cm': physical['pred_mean_fraction_pin_drift_m_above_2cm'],
                        'max_hinge_gap_mm': max(row['pred_max_hinge_gap_m'] for row in rows)*1000,
                        'max_pin_drift_mm': max(row['pred_max_pin_drift_m'] for row in rows)*1000,
                        'baseline_accurate_mean_model_error_mm':
                            diagnostics['one_frame']['by_baseline_error']['at_most_0.1_mm']['model_mean_error_mm'],
                        'by_scene': {kind: {'e1': group['e1'],
                                            'er_percent': diagnostics['rollout_by_scene'][kind]['er_percent']}
                                     for kind, group in diagnostics['one_frame']['by_scene'].items()}}
        if max(records[arm]['max_hinge_gap_mm'], records[arm]['max_pin_drift_mm']) > settings['attachment_tolerance_m']*1000 + .02:
            raise ValueError('Attachment cap exceeded beyond the rounding allowance.')
    common = ('seed', 'history', 'root', 'training_split', 'validation_split', 'parameters',
              'train_episodes_loaded', 'train_episodes_used', 'val_episodes_used', 'steps', 'batch_size', 'lr',
              'validate_every', 'val_windows', 'loss', 'optimizer', 'model', 'device', 'inference_settings',
              'initial_parameters_sha256', 'meta_sha256', 'split_shard_sha256', 'source_sha256')
    if any(runs[0][key] != runs[1][key] for key in common):
        raise ValueError('Training settings differ beyond the loss input.')
    if summaries[0]['training_window_indices_sha256'] != summaries[1]['training_window_indices_sha256']:
        raise ValueError('Training sample streams differ.')
    initial = [torch.load(output / arm / 'train/initial/model.pt', weights_only=True)['state_dict']
               for arm in ('raw_loss', 'corrected_loss')]
    if initial[0].keys() != initial[1].keys() or any(not torch.equal(initial[0][key], initial[1][key]) for key in initial[0]):
        raise ValueError('Initial parameter tensors differ.')
    scope_keys = ('episodes', 'start_frame', 'last_frame', 'steps_per_episode')
    if (any(scores[0][key] != scores[1][key] for key in ('root', 'split', 'history', 'seed', 'meta_sha256',
                                                       'shard_sha256', 'position_correction', 'attachment_tolerance_m'))
            or any(scores[0]['rollout'][key] != scores[1]['rollout'][key] for key in scope_keys)
            or identities[0] != identities[1]):
        raise ValueError('Evaluation configuration/data/scope differs.')
    if not np.array_equal(pairs[0], pairs[1]) or not np.array_equal(baselines[0], baselines[1]):
        raise ValueError('Evaluation window pairs or baseline errors differ.')
    result = {'status': 'complete', 'matched_training_fields': list(common), 'initial_tensors_equal': True,
              'parameters': runs[0]['parameters'], 'inference_settings': runs[0]['inference_settings'],
              'training_window_indices_sha256': summaries[0]['training_window_indices_sha256'],
              'pair_sha256': hashlib.sha256(pairs[0].tobytes()).hexdigest(), 'windows': len(pairs[0]),
              'rollout_episodes': scores[0]['rollout']['episodes'], 'arms': records,
              'corrected_minus_raw_e1': records['corrected_loss']['e1'] - records['raw_loss']['e1'],
              'corrected_minus_raw_er_percentage_points': records['corrected_loss']['er_percent'] - records['raw_loss']['er_percent'],
              'note': 'Both arms use the same saved correction for selection/inference; only the training loss input differs. '
                      'Single-seed short train/val-prefix experiment, no test scores or automatic promotion.'}
    (output / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--train-episodes', type=int, default=1000)
    parser.add_argument('--val-episodes', type=int, default=200)
    parser.add_argument('--selection-windows', type=int, default=2000)
    parser.add_argument('--score-windows', type=int, default=20_000)
    parser.add_argument('--tolerance-mm', type=float, default=5)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=4281)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(args.root.resolve()):
        parser.error('Choose a fresh output directory outside the dataset.')
    if (not 1 <= args.steps <= 1000 or not 1 <= args.train_episodes <= 5000
            or not 1 <= args.batch_size <= 256 or args.val_episodes < 1 or args.selection_windows < 1
            or args.score_windows < 1 or not math.isfinite(args.tolerance_mm) or not 0 <= args.tolerance_mm <= 20):
        parser.error('Use a bounded smoke budget and a finite tolerance from 0 to 20 mm.')
    TEMP_DIR.mkdir(exist_ok=True)
    os.environ.setdefault('TMPDIR', str(TEMP_DIR))
    if os.name == 'nt':
        os.environ['TMP'] = os.environ['TEMP'] = str(TEMP_DIR)
    args.output.mkdir(parents=True)
    (args.output / 'experiment.json').write_text(
        json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2) + '\n',
        encoding='utf-8')
    for arm in ('raw_loss', 'corrected_loss'):
        path = args.output / arm
        path.mkdir()
        print(f'Training loss input: {arm}; inference/selection: attachments {args.tolerance_mm:g} mm', flush=True)
        command = ['scripts.train', '--root', str(args.root.resolve()), '--output', str((path / 'train').resolve()),
                   '--purpose', 'smoke', '--contact-mode', 'geometry', '--position-correction', 'attachments',
                   '--attachment-tolerance-mm', str(args.tolerance_mm), '--device', args.device,
                   '--steps', str(args.steps), '--batch-size', str(args.batch_size), '--seed', str(args.seed),
                   '--max-train-episodes', str(args.train_episodes), '--val-episodes', str(args.val_episodes),
                   '--val-windows', str(args.selection_windows), '--rollout-episodes', str(min(8, args.val_episodes)),
                   '--validate-every', str(min(100, args.steps))]
        if arm == 'corrected_loss':
            command.append('--train-through-correction')
        run_child(command, path / 'train_stdout.log')
        run_child(['scripts.evaluate', '--root', str(args.root.resolve()), '--split', 'val',
                   '--weights-dir', str((path / 'train/best').resolve()), '--device', args.device,
                   '--windows', str(args.score_windows), '--seed', str(args.seed),
                   '--max-episodes', str(args.val_episodes), '--batch-size', str(args.batch_size),
                   '--diagnostics', '--output', str((path / 'eval').resolve())], path / 'eval_stdout.log')
    compare(args.output)


if __name__ == '__main__':
    main()
