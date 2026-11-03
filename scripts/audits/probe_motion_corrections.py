"""Inspect learned corrections where the true-frame gravity baseline is accurate.

Reads an existing validation evaluation; never trains, updates weights, or reads
test. Also repeats the original small validation scope as a CPU/GPU control.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from learned_sim.evaluation import _predict, evaluate_one_frame
from learned_sim.metrics import baseline_pose
from learned_sim.predict import Simulator
from rigid_sim.rigid_data import RigidBodyDataset, collate
from scripts.evaluate import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--weights-dir', type=Path, required=True)
    parser.add_argument('--evaluation-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(args.root.resolve()):
        parser.error('Use a fresh output file outside the dataset.')
    scores = json.loads((args.evaluation_dir / 'scores.json').read_text(encoding='utf-8'))
    run = json.loads((args.weights_dir / 'run.json').read_text(encoding='utf-8'))
    if scores['split'] != 'val' or Path(scores['root']).resolve() != args.root.resolve():
        parser.error('Expected the matching validation dataset.')
    if scores['weights_sha256'] != sha256(args.weights_dir / 'model.pt'):
        parser.error('Weights differ from the supplied evaluation.')
    if scores['meta_sha256'] != sha256(args.root / 'meta.json'):
        parser.error('Dataset metadata differs from the supplied evaluation.')
    for name, expected in scores['shard_sha256'].items():
        if sha256(args.root / 'val' / name) != expected:
            parser.error('Validation shard differs from the supplied evaluation.')
    with np.load(args.evaluation_dir / 'e1_windows.npz', allow_pickle=False) as z:
        selection = z['windows'][z['baseline_errors_m'] <= .0001]
    torch.set_num_threads(1)
    predictor = Simulator(str(args.weights_dir), device='cpu')
    dataset = RigidBodyDataset(args.root, 'val', history=predictor.history)
    control, _ = evaluate_one_frame(predictor, dataset, windows=run['val_windows'], seed=run['seed'],
                                    max_episodes=run['val_episodes_used'], batch_size=run['batch_size'])
    model_corrections, true_corrections = [], []
    for start in range(0, len(selection), 128):
        pairs = selection[start:start+128]
        batch = collate([dataset[int(e) * dataset.windows_per_episode + int(t) - predictor.history + 1]
                         for e, t in pairs])
        predicted = _predict(predictor, batch['history'], batch['mask'], batch['scenes']).numpy()
        for b, (e, t) in enumerate(pairs):
            scene = dataset.episodes[int(e)]
            baseline = baseline_pose(scene.traj[:, int(t)-1:int(t)+1])
            n = len(scene.dynamic)
            model_corrections.append((predicted[b, :n, :2] - baseline[:, :2]).mean(axis=0))
            true_corrections.append((scene.traj[:, int(t)+1, :2] - baseline[:, :2]).mean(axis=0))
    result = {'reference_scope_val_e1': control,
              'subset': 'sampled windows with true-frame scene baseline error <= 0.1 mm',
              'subset_windows': len(selection),
              'weights_sha256': scores['weights_sha256'],
              'note': 'Equal weight per window; dynamic-body corrections averaged within each window. '
                      'The subset is defined by baseline accuracy, not an exact free-flight label.'}
    if len(selection):
        predicted, true = np.asarray(model_corrections), np.asarray(true_corrections)
        result.update(mean_model_correction_xy_mm=(predicted.mean(axis=0)*1000).tolist(),
                      mean_required_correction_xy_mm=(true.mean(axis=0)*1000).tolist(),
                      median_model_y_correction_mm=float(np.median(predicted[:, 1])*1000),
                      fraction_windows_upward_correction_above_1mm=float((predicted[:, 1] > .001).mean()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
