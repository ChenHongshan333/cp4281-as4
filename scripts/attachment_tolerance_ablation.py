"""Compare predeclared millimetre attachment tolerances on fixed checkpoints.

Reuse saved none/exact evaluations, run positive tolerances on the same val
samples, and check data, weights, window identities and unattached errors.
No training, test evaluation or automatic default/checkpoint selection.
"""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

from rigid_sim.paths import TEMP_DIR
from scripts.contact_ablation import run_child
from scripts.evaluate import sha256


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def check_matched(reference, candidate, expected_tolerance_mm):
    old, new = [read_json(path / 'scores.json') for path in (reference, candidate)]
    for key in ('root', 'split', 'history', 'seed', 'meta_sha256', 'shard_sha256', 'weights_sha256'):
        if old[key] != new[key]:
            raise ValueError(f'{candidate}: differs in {key}.')
    expected_mode = 'none' if expected_tolerance_mm is None else 'attachments'
    if (new.get('position_correction', 'none') != expected_mode
            or new.get('attachment_tolerance_m', 0) != (expected_tolerance_mm or 0)/1000):
        raise ValueError('Wrong correction/tolerance setting.')
    identities = lambda rows: [(r['episode'], r['episode_seed'], r['scene_type'], r['has_hinge'], r['has_pin'])
                               for r in rows]
    old_rows, new_rows = [read_json(path / 'diagnostic_episodes.json') for path in (reference, candidate)]
    if identities(old_rows) != identities(new_rows):
        raise ValueError('Rollout episode identities differ.')
    free = np.array([not r['has_hinge'] and not r['has_pin'] for r in old_rows])
    with np.load(reference / 'e1_windows.npz') as a, np.load(candidate / 'e1_windows.npz') as b:
        if not np.array_equal(a['windows'], b['windows']) or not np.array_equal(a['baseline_errors_m'], b['baseline_errors_m']):
            raise ValueError('Validation windows or baseline errors differ.')
        selected = free[a['windows'][:, 0]]
        if not np.array_equal(a['model_errors_m'][selected], b['model_errors_m'][selected]):
            raise ValueError('Unattached one-frame errors changed.')
    with np.load(reference / 'rollout_errors.npz') as a, np.load(candidate / 'rollout_errors.npz') as b:
        if not np.array_equal(a['frame_errors_m'][free], b['frame_errors_m'][free]):
            raise ValueError('Unattached rollout errors changed.')
    if old['rollout']['episodes'] != new['rollout']['episodes']:
        raise ValueError('Rollout counts differ.')
    maximum_hinge = max(row['pred_max_hinge_gap_m'] for row in new_rows)
    maximum_pin = max(row['pred_max_pin_drift_m'] for row in new_rows)
    if expected_tolerance_mm is not None:
        # Float32 output/large world coordinates add a small rounding allowance.
        if max(maximum_hinge, maximum_pin) > expected_tolerance_mm/1000 + .00002:
            raise ValueError('Attachment gap cap violated beyond the rounding allowance.')
    diagnostics = read_json(candidate / 'diagnostics.json')
    physical = diagnostics['rollout_overall']
    return {'tolerance_mm': expected_tolerance_mm, 'e1': new['e1']['e1'],
            'er_percent': new['rollout']['er_percent'], 'weights_sha256': new['weights_sha256'],
            'matched_data_windows_episodes': True, 'unattached_scored_errors_identical': True,
            'max_hinge_gap_mm': maximum_hinge*1000, 'max_pin_drift_mm': maximum_pin*1000,
            'ground_fraction_above_2cm': physical['pred_mean_fraction_ground_penetration_above_2cm'],
            'hinge_fraction_above_2cm': physical['pred_mean_fraction_hinge_gap_m_above_2cm'],
            'pin_fraction_above_2cm': physical['pred_mean_fraction_pin_drift_m_above_2cm'],
            'by_scene': {kind: {'e1': group['e1'], 'er_percent': diagnostics['rollout_by_scene'][kind]['er_percent']}
                         for kind, group in diagnostics['one_frame']['by_scene'].items()}}


def compare(reference, exact_reference, output, tolerances):
    arms = {}
    for mode in ('zeros', 'geometry'):
        baseline = reference / mode / 'eval'
        arms[mode] = {'none': check_matched(baseline, baseline, None),
                      'exact': check_matched(baseline, exact_reference / mode / 'eval', 0)}
        for tolerance in tolerances:
            candidate = output / mode / f'tolerance_{tolerance:g}mm' / 'eval'
            arms[mode][f'mm_{tolerance:g}'] = check_matched(baseline, candidate, tolerance)
    score = read_json(reference / 'geometry/eval/scores.json')
    summary = {'status': 'complete', 'tolerances_mm': tolerances, 'arms': arms,
               'windows': score['e1']['windows'], 'rollout_episodes': score['rollout']['episodes'],
               'seed': score['seed'], 'note': 'Predeclared fixed-weight val-prefix comparison; '
               'none/exact controls reused. No training or automatic promotion. '
               'Tolerance caps original gap vectors, retaining their direction.'}
    (output / 'comparison.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({mode: {key: (r['e1'], r['er_percent']) for key, r in rows.items()}
                      for mode, rows in arms.items()}, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True, help='Completed contact-ablation root.')
    parser.add_argument('--exact-reference', type=Path, required=True, help='Completed exact attachment-ablation root.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tolerances-mm', type=float, nargs='+', default=[1., 2., 5.])
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=128)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(args.root.resolve()):
        parser.error('Use a fresh output directory outside the dataset.')
    if (not 1 <= args.batch_size <= 256 or len(set(args.tolerances_mm)) != len(args.tolerances_mm)
            or any(not math.isfinite(t) or not 0 < t <= 20 for t in args.tolerances_mm)):
        parser.error('Use batch size 1..256 and unique positive tolerances up to 20 mm.')
    references = {}
    for mode in ('zeros', 'geometry'):
        baseline = args.reference / mode / 'eval'
        score = read_json(baseline / 'scores.json')
        if score['root'] != str(args.root.resolve()) or score['split'] != 'val':
            parser.error('Expected matching validation root.')
        if sha256(args.reference / mode / 'train/best/model.pt') != score['weights_sha256']:
            parser.error('Reference weights changed.')
        check_matched(baseline, baseline, None)
        check_matched(baseline, args.exact_reference / mode / 'eval', 0)
        references[mode] = score
    TEMP_DIR.mkdir(exist_ok=True)
    os.environ.setdefault('TMPDIR', str(TEMP_DIR))
    if os.name == 'nt':
        os.environ['TMP'] = os.environ['TEMP'] = str(TEMP_DIR)
    args.output.mkdir(parents=True)
    (args.output / 'experiment.json').write_text(
        json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2) + '\n',
        encoding='utf-8')
    for mode, score in references.items():
        for tolerance in args.tolerances_mm:
            arm = args.output / mode / f'tolerance_{tolerance:g}mm'
            arm.mkdir(parents=True)
            print(f'{mode}: attachment tolerance {tolerance:g} mm', flush=True)
            run_child(['scripts.evaluate', '--root', str(args.root.resolve()), '--split', 'val',
                       '--weights-dir', str((args.reference / mode / 'train/best').resolve()),
                       '--position-correction', 'attachments', '--attachment-tolerance-mm', str(tolerance),
                       '--device', args.device, '--windows', str(score['e1']['windows']), '--seed', str(score['seed']),
                       '--max-episodes', str(score['rollout']['episodes']), '--batch-size', str(args.batch_size),
                       '--diagnostics', '--output', str((arm / 'eval').resolve())], arm / 'eval_stdout.log')
            check_matched(args.reference / mode / 'eval', arm / 'eval', tolerance)
    compare(args.reference, args.exact_reference, args.output, args.tolerances_mm)


if __name__ == '__main__':
    main()
