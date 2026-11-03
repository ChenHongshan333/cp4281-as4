"""Evaluate position-only attachment correction on two fixed trained models.

Use a completed contact-ablation directory as the no-correction reference.
Check weights, data, windows and episode counts before comparing. No training,
test data, collision response or checkpoint rewriting is performed.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from rigid_sim.paths import TEMP_DIR
from scripts.contact_ablation import run_child


def compare(reference, output):
    records = {}
    for mode in ('zeros', 'geometry'):
        original = Path(reference) / mode / 'eval'
        corrected = Path(output) / mode / 'eval'
        old, new = [json.loads((path / 'scores.json').read_text(encoding='utf-8'))
                    for path in (original, corrected)]
        for key in ('root', 'split', 'history', 'seed', 'meta_sha256', 'shard_sha256', 'weights_sha256'):
            if old[key] != new[key]:
                raise ValueError(f'{mode}: comparison differs in {key}.')
        if (old.get('position_correction', 'none') != 'none' or new['position_correction'] != 'attachments'
                or new.get('attachment_tolerance_m', 0) != 0):
            raise ValueError('Expected none versus attachments with identical weights.')
        if old['rollout']['episodes'] != new['rollout']['episodes']:
            raise ValueError('Rollout counts differ.')
        old_rows = json.loads((original / 'diagnostic_episodes.json').read_text(encoding='utf-8'))
        new_rows = json.loads((corrected / 'diagnostic_episodes.json').read_text(encoding='utf-8'))
        identities = lambda rows: [(r['episode'], r['episode_seed'], r['scene_type'], r['has_hinge'], r['has_pin'])
                                    for r in rows]
        if identities(old_rows) != identities(new_rows):
            raise ValueError('Rollout episode identities differ.')
        free = np.array([not r['has_hinge'] and not r['has_pin'] for r in old_rows])
        with np.load(original / 'e1_windows.npz') as a, np.load(corrected / 'e1_windows.npz') as b:
            if not np.array_equal(a['windows'], b['windows']):
                raise ValueError('Evaluation windows differ.')
            if not np.array_equal(a['baseline_errors_m'], b['baseline_errors_m']):
                raise ValueError('Baseline scores differ.')
            selected = free[a['windows'][:, 0]]
            if not np.array_equal(a['model_errors_m'][selected], b['model_errors_m'][selected]):
                raise ValueError('Unattached one-frame errors changed.')
        with np.load(original / 'rollout_errors.npz') as a, np.load(corrected / 'rollout_errors.npz') as b:
            if not np.array_equal(a['frame_errors_m'][free], b['frame_errors_m'][free]):
                raise ValueError('Unattached rollout errors changed.')
        records[mode] = {'weights_sha256': old['weights_sha256'],
                         'unattached_scored_errors_identical': True}
        for label, path, score in (('none', original, old), ('attachments', corrected, new)):
            diagnostics = json.loads((path / 'diagnostics.json').read_text(encoding='utf-8'))
            rows = json.loads((path / 'diagnostic_episodes.json').read_text(encoding='utf-8'))
            physical = diagnostics['rollout_overall']
            records[mode][label] = {
                'e1': score['e1']['e1'], 'er_percent': score['rollout']['er_percent'],
                'ground_fraction_above_2cm': physical['pred_mean_fraction_ground_penetration_above_2cm'],
                'hinge_fraction_above_2cm': physical['pred_mean_fraction_hinge_gap_m_above_2cm'],
                'pin_fraction_above_2cm': physical['pred_mean_fraction_pin_drift_m_above_2cm'],
                'max_hinge_gap_m': max(row['pred_max_hinge_gap_m'] for row in rows),
                'max_pin_drift_m': max(row['pred_max_pin_drift_m'] for row in rows),
                'by_scene': {kind: {'e1': group['e1'],
                                    'er_percent': diagnostics['rollout_by_scene'][kind]['er_percent']}
                             for kind, group in diagnostics['one_frame']['by_scene'].items()}}
        records[mode]['e1_delta'] = new['e1']['e1'] - old['e1']['e1']
        records[mode]['er_percentage_points_delta'] = new['rollout']['er_percent'] - old['rollout']['er_percent']
    summary = {'status': 'complete', 'windows': new['e1']['windows'],
               'rollout_episodes': new['rollout']['episodes'], 'seed': new['seed'],
               'arms': records, 'note': 'Validation prefix; unchanged trained weights. '
               'Angles unchanged, mass-weighted COM translation only. '
               'Exact attachment coincidence does not imply accurate motion or collision handling.'}
    (Path(output) / 'comparison.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--reference', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(args.root.resolve()):
        parser.error('Choose a fresh output directory outside the dataset.')
    if not 1 <= args.batch_size <= 256:
        parser.error('batch-size must be 1..256.')
    # Validate both references before creating an experiment or running evaluation.
    references = {}
    for mode in ('zeros', 'geometry'):
        arm = args.reference / mode
        score = json.loads((arm / 'eval/scores.json').read_text(encoding='utf-8'))
        if (score['root'] != str(args.root.resolve()) or score['split'] != 'val'
                or score.get('position_correction', 'none') != 'none'
                or not (arm / 'train/best/model.pt').is_file()):
            parser.error(f'{mode}: expected uncorrected trained weights and matching validation root.')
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
        arm = args.output / mode
        arm.mkdir()
        command = ['scripts.evaluate', '--root', str(args.root.resolve()), '--split', 'val',
                   '--weights-dir', str((args.reference / mode / 'train/best').resolve()),
                   '--position-correction', 'attachments', '--attachment-tolerance-mm', '0', '--device', args.device,
                   '--windows', str(score['e1']['windows']), '--seed', str(score['seed']),
                   '--max-episodes', str(score['rollout']['episodes']), '--batch-size', str(args.batch_size),
                   '--output', str((arm / 'eval').resolve()), '--diagnostics']
        if args.plot:
            command.append('--plot')
        run_child(command, arm / 'eval_stdout.log')
    compare(args.reference, args.output)


if __name__ == '__main__':
    main()
