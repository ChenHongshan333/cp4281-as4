"""Freeze the GPU-audited H4 candidate separately from the original submission."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

from rigid_sim.paths import PROJECT_ROOT

WEIGHTS = '82ed8e02f0f7292de32b99419b04c4acb7bed1ebe8ff9cd08e77b0a087709fad'
META = '66593ce14a822c17d7d81a760be4e543dca8bda304ac3b99abec72608c9bf847'
PROTOCOL = dict(split='test', expected_episodes=5000, windows=20000, seed=4281,
                batch_size=256, rollout_start=10, rollout_last=299)
EVALUATOR_FILES = ('scripts/final_test_interaction.py', 'scripts/evaluate_frozen_bundle.py',
                   'scripts/freeze_interaction_submission.py', 'scripts/evaluate.py',
                   'learned_sim/evaluation.py', 'learned_sim/metrics.py',
                   'learned_sim/diagnostics.py', 'rigid_sim/rigid_data.py',
                   'rigid_sim/particles.py', 'rigid_sim/parameters.py')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def verify_bundle(bundle, selection):
    if (selection['status'] != 'frozen_before_test' or selection['candidate'] != 'distance_47500'
            or selection['optimizer_step'] != 47500 or selection['history'] != 4
            or selection['weights_sha256'] != WEIGHTS or selection['meta_sha256'] != META
            or selection['position_correction'] != 'attachments'
            or selection['attachment_tolerance_m'] != 0.005
            or selection['test_protocol'] != PROTOCOL):
        raise ValueError('Unexpected frozen H4 candidate or test protocol.')
    hashes = selection['bundle_sha256']
    if set(hashes) != {'__init__.py', 'predict.py', 'model.py', 'contact_features.py',
                       'attachments.py', 'requirements.txt', 'model.pt'}:
        raise ValueError('Unexpected submission file set.')
    if {p.name for p in bundle.iterdir()} != set(hashes):
        raise ValueError('Submission contents differ from the frozen manifest.')
    for name, digest in hashes.items():
        if sha(bundle / name) != digest:
            raise ValueError('Frozen bundle changed: ' + name)
    if hashes['model.pt'] != WEIGHTS:
        raise ValueError('Frozen weight identity differs.')


def freeze(interface_run, validation_run, audit_path, output, selection_path):
    if output.exists() or selection_path.exists():
        raise FileExistsError('Use fresh frozen bundle and selection paths.')
    audit = read(audit_path)
    interface = read(interface_run / 'comparison.json')
    validation = read(validation_run / 'comparison.json')
    row = validation['candidates']['distance_47500']
    if (audit['status'] != 'PASS' or not audit['downloaded_bundle_cpu_replay_pass']
            or not audit['gpu_report_verified'] or interface['status'] != 'PASS'
            or not interface['gpu_limits_certified'] or interface['test_opened']
            or audit['bundle_sha256'] != interface['bundle_sha256']
            or audit['weights_sha256'] != row['weights_sha256'] or row['weights_sha256'] != WEIGHTS
            or validation['status'] != 'complete' or validation['smoke']):
        raise ValueError('Expected audited GPU interface and full validation artifacts.')
    source = interface_run / 'prepared/submission'
    selection = dict(
        status='frozen_before_test', frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        candidate='distance_47500', training_job=1078087, optimizer_step=47500,
        interface_job=1078973, history=4,
        model=dict(type='interaction_pose', width=96, message_steps=3, parameters=80451),
        position_correction='attachments', attachment_tolerance_m=0.005,
        weights_sha256=WEIGHTS, bundle_sha256=interface['bundle_sha256'], meta_sha256=META,
        validation=dict(job=1078497, episode_start=200, episode_stop_exclusive=5000,
                        windows=100000, e1=row['e1']['e1'], er_percent=row['rollout']['er_percent']),
        provenance_sha256=dict(interface=sha(interface_run / 'comparison.json'),
                               validation=sha(validation_run / 'comparison.json'), audit=sha(audit_path)),
        evaluator_sha256={name: sha(PROJECT_ROOT / name) for name in EVALUATOR_FILES},
        test_protocol=PROTOCOL,
        reason='Validation E1 has margin below 1/6; ER is nearly tied with step 42000 and lower than later checkpoints.',
        note='Selected using validation only. No tuning or model reselection from subsequent test results. Original MLP submission retained separately.')
    verify_bundle(source, selection)
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, output)
    verify_bundle(output, selection)
    selection_path.parent.mkdir(parents=True, exist_ok=True)
    selection_path.write_text(json.dumps(selection, indent=2) + '\n', encoding='utf-8')
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interface-run', required=True, type=Path)
    parser.add_argument('--validation-run', required=True, type=Path)
    parser.add_argument('--audit', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--selection', type=Path, default=PROJECT_ROOT / 'reports/part2/final_selection_interaction.json')
    args = parser.parse_args()
    selection = freeze(args.interface_run, args.validation_run, args.audit, args.output, args.selection)
    print(json.dumps(selection, indent=2))


if __name__ == '__main__':
    main()
