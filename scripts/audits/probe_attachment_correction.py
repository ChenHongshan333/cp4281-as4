"""Measure projection bias on TRUE val poses as a diagnostic, not inference.

Box2D's saved trajectories can have small nonzero hinge gaps. Projecting true
poses shows how exact anchor coincidence differs from the supervised targets.
No neural checkpoint is read and no resulting poses are fed to a model.
"""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from learned_sim.attachments import correct_attachments
from learned_sim.attachments import validate_tolerance
from learned_sim.diagnostics import physical_traces
from learned_sim.metrics import episode_particles, scene_error
from rigid_sim.rigid_data import RigidBodyDataset
from scripts.evaluate import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--reference', required=True, type=Path, help='Existing val evaluation directory.')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--tolerance-mm', type=float, default=0)
    args = parser.parse_args()
    tolerance_m = validate_tolerance(args.tolerance_mm / 1000)
    if args.output.exists() or args.output.resolve().is_relative_to(args.root.resolve()):
        parser.error('Use a fresh output file outside the dataset.')
    record = json.loads((args.reference / 'scores.json').read_text(encoding='utf-8'))
    if record['root'] != str(args.root.resolve()) or record['split'] != 'val':
        parser.error('Expected matching validation data root.')
    paths = sorted((args.root / 'val').glob('shard_*.npz'))
    if (record['meta_sha256'] != sha256(args.root / 'meta.json')
            or record['shard_sha256'] != {p.name: sha256(p) for p in paths}):
        parser.error('Data hashes differ from the reference.')
    with np.load(args.reference / 'e1_windows.npz') as saved:
        pairs, denominator = saved['windows'].copy(), saved['baseline_errors_m'].sum()
    torch.set_num_threads(1)
    data = RigidBodyDataset(args.root, 'val', history=record['history'])
    count = record['e1']['episodes_available']
    errors = np.empty(len(pairs))
    cache = {}
    for start in range(0, len(pairs), 128):
        selected = pairs[start:start+128]
        scenes = [data.episodes[int(e)] for e, _ in selected]
        prediction = torch.zeros(len(selected), 4, 3)
        mask = torch.zeros(len(selected), 4, dtype=torch.bool)
        for b, ((_, t), scene) in enumerate(zip(selected, scenes)):
            n = len(scene.dynamic)
            prediction[b, :n] = torch.from_numpy(scene.traj[:, int(t)+1])
            mask[b, :n] = True
        with torch.inference_mode():
            corrected = correct_attachments(prediction, mask, [replace(s, traj=None) for s in scenes],
                                             tolerance_m).numpy()
        for b, ((e, _), scene) in enumerate(zip(selected, scenes)):
            e = int(e)
            if e not in cache:
                cache[e] = episode_particles(scene)
            n = len(scene.dynamic)
            errors[start+b] = scene_error(corrected[b, :n], prediction[b, :n].numpy(), cache[e])
    types = np.array([data.episodes[int(e)].scene_type for e, _ in pairs])
    gaps, drifts = [], []
    for scene in data.episodes[:count]:
        traces = physical_traces(scene, scene.traj[:, 10:])
        if len(scene.hinge_body):
            gaps.append(traces['hinge_gap_m'])
        if len(scene.pin_body):
            drifts.append(traces['pin_drift_m'])
    result = {'status': 'complete', 'diagnostic': 'true_pose_projection_bias', 'weights_used': False,
              'attachment_tolerance_mm': args.tolerance_mm,
              'windows': len(pairs), 'episodes': count, 'meta_sha256': record['meta_sha256'],
              'shard_sha256': record['shard_sha256'],
              'pair_sha256': hashlib.sha256(pairs.tobytes()).hexdigest(),
              'true_pose_projection_mean_particle_error_mm': float(errors.mean()*1000),
              'true_pose_projection_error_over_baseline_total': float(errors.sum()/denominator),
              'by_scene_mean_particle_error_mm': {kind: float(errors[types == kind].mean()*1000)
                                                 for kind in sorted(set(types))},
              'true_hinge_mean_scene_max_gap_mm': float(np.mean(gaps)*1000) if gaps else None,
              'true_hinge_max_gap_mm': float(np.max(gaps)*1000) if gaps else None,
              'true_pin_mean_scene_max_drift_mm': float(np.mean(drifts)*1000) if drifts else None,
              'true_pin_max_drift_mm': float(np.max(drifts)*1000) if drifts else None,
              'note': 'True next poses used ONLY to measure target/projection mismatch; not a simulator score. '
                      'Does not decompose the change in model E1.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
