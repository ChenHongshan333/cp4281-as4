"""Evaluate a checkpoint on existing shards using assignment E1 and ER.

--baseline runs an explicitly untrained diagnostic: E1 should equal one. It
does not create a submission or train a model. All rollouts score frames 10..299.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from learned_sim.evaluation import DiagnosticBaseline, evaluate_one_frame, evaluate_rollout
from learned_sim.predict import Simulator
from rigid_sim.paths import PROJECT_ROOT, TEMP_DIR
from rigid_sim.rigid_data import RigidBodyDataset


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def plot_curve(details, output):
    # Keep Matplotlib cache off C: and defer importing the optional plot package.
    os.environ.setdefault('MPLCONFIGDIR', str(TEMP_DIR / 'matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6.4, 3.8), layout='constrained')
    axis.plot(details['time_seconds'], details['mean_error_m'], label='Mean across episodes')
    axis.plot(details['time_seconds'], details['median_error_m'], label='Median across episodes')
    axis.set(xlabel='Episode time from frame 0 (s)', ylabel='Scene particle error (m)')
    axis.grid(alpha=.25)
    axis.legend()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--weights-dir', type=Path)
    choice.add_argument('--baseline', action='store_true')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--windows', type=int, default=20_000)
    parser.add_argument('--seed', type=int, default=4281)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--max-episodes', type=int, help='Development only: evaluate a prefix of the split.')
    parser.add_argument('--output', type=Path, required=True, help='Fresh report directory outside the dataset.')
    parser.add_argument('--plot', action='store_true', help='Optional Matplotlib rollout-error PNG.')
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'Output already exists; choose a fresh directory: {args.output}')
    if args.output.resolve().is_relative_to(args.root.resolve()):
        parser.error('Evaluation output must be outside the dataset.')
    if args.windows < 1 or not 1 <= args.batch_size <= 256:
        parser.error('Use positive windows and batch size 1..256.')
    if args.max_episodes is not None and args.max_episodes < 1:
        parser.error('max-episodes must be positive.')
    if args.baseline and args.device != 'cpu':
        parser.error('The diagnostic baseline runs on CPU; omit --device.')
    if args.plot:
        from importlib.util import find_spec
        if find_spec('matplotlib') is None:
            parser.error('Plotting requires Matplotlib; omit --plot to write scores and curves only.')
    torch.set_num_threads(1)
    started = time.perf_counter()
    predictor = DiagnosticBaseline() if args.baseline else Simulator(str(args.weights_dir), device=args.device)
    window_data = RigidBodyDataset(args.root, args.split, history=predictor.history)

    def progress(label):
        previous = 0
        def update(done, total):
            nonlocal previous
            if done == total or done - previous >= 2560 or label == 'ER':
                print(f'{label}: {done}/{total}', flush=True)
                previous = done
        return update

    e1, e1_details = evaluate_one_frame(predictor, window_data, windows=args.windows, seed=args.seed,
                                       batch_size=args.batch_size, max_episodes=args.max_episodes,
                                       progress=progress('E1'))
    episode_data = RigidBodyDataset(args.root, args.split, history=predictor.history,
                                   mode='episode', start=10)
    er, er_details = evaluate_rollout(predictor, episode_data, batch_size=args.batch_size,
                                     max_episodes=args.max_episodes, progress=progress('ER'))
    paths = sorted((args.root / args.split).glob('shard_*.npz'))
    metadata_path = args.root / 'meta.json'
    source_files = ('learned_sim/metrics.py', 'learned_sim/evaluation.py',
                    'learned_sim/predict.py', 'learned_sim/model.py', 'scripts/evaluate.py',
                    'rigid_sim/rigid_data.py', 'rigid_sim/particles.py', 'rigid_sim/parameters.py')
    summary = {
        'status': 'complete', 'predictor': 'diagnostic_baseline_UNTRAINED' if args.baseline else 'checkpoint',
        'root': str(args.root.resolve()), 'split': args.split,
        'history': predictor.history, 'device': args.device, 'seed': args.seed,
        'sampling': 'uniform independent (episode,t) draws with replacement, t=9..298',
        'partial_evaluation': args.max_episodes is not None or args.windows != 20_000,
        'e1': e1, 'rollout': er,
        'curve_note': 'Curves aggregate per frame; ER is the median of per-episode time means.',
        'torch': torch.__version__, 'numpy': np.__version__,
        'elapsed_seconds': time.perf_counter() - started,
        'meta_sha256': sha256(metadata_path) if metadata_path.is_file() else None,
        'shard_sha256': {p.name: sha256(p) for p in paths},
        'source_sha256': {name: sha256(PROJECT_ROOT / name) for name in source_files},
        'weights_sha256': None if args.baseline else sha256(args.weights_dir / 'model.pt'),
        'note': 'Own-data evaluation, not the hidden grader. Baseline results do not evaluate trained weights.'}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'scores.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    np.savez_compressed(args.output / 'e1_windows.npz', **e1_details)
    np.savez_compressed(args.output / 'rollout_errors.npz', **er_details)
    with (args.output / 'rollout_curve.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('frame', 'episode_time_s', 'mean_scene_error_m', 'median_scene_error_m'))
        writer.writerows(zip(er_details['frames'], er_details['time_seconds'],
                             er_details['mean_error_m'], er_details['median_error_m']))
    if args.plot:
        plot_curve(er_details, args.output / 'rollout_error.png')
    print(json.dumps({'e1': e1['e1'], 'er_percent': er['er_percent'],
                      'predictor': summary['predictor'], 'output': str(args.output)}, indent=2))


if __name__ == '__main__':
    main()
