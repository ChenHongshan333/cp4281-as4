"""Check section 2.1 on existing shards; never generate data or train a model.

--smoke explicitly uses disposable untrained weights to exercise the interface.
Use --weights-dir instead to check a real checkpoint. Neither mode scores E1/ER.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from rigid_sim.paths import OUTPUTS_DIR, TEMP_DIR
from rigid_sim.rigid_data import RigidBodyDataset, collate
from learned_sim.model import PoseMLP, save_checkpoint
from learned_sim.predict import Simulator


def audit(root, split, weights_dir, device):
    dataset = RigidBodyDataset(root, split, history=Simulator.history)
    simulator = Simulator(str(weights_dir), device=device)
    checks = []
    elapsed = []
    for size in (1, 7, 256):
        items = []
        for i in range(size):
            e = i % len(dataset.episodes)
            t = 9 + i % 290  # mix time windows; all predict frames 10..299
            items.append(dataset[e * dataset.windows_per_episode + t - Simulator.history + 1])
        source = collate(items)
        batch = {'history': source['history'], 'mask': source['mask'],
                 'scenes': [replace(s, traj=None) for s in source['scenes']]}
        original = batch['history'].clone()
        prediction = simulator.step(batch)
        assert tuple(prediction.shape) == (size, 4, 3)
        assert torch.isfinite(prediction).all()
        assert not prediction[~batch['mask'].to(prediction.device)].count_nonzero()
        # Interleave a different batch, then repeat: no cross-call motion state.
        other = {**batch, 'history': original + batch['mask'][:, :, None, None] * .01}
        simulator.step(other)
        torch.testing.assert_close(simulator.step(batch), prediction, rtol=0, atol=0)
        torch.testing.assert_close(batch['history'], original, rtol=0, atol=0)
        # A short feedback loop checks that predicted poses can be supplied again.
        feedback = batch
        for _ in range(3):
            next_pose = simulator.step(feedback).cpu()
            feedback = {**feedback, 'history': torch.cat(
                (feedback['history'][:, :, 1:], next_pose[:, :, None]), dim=2)}
        if size == 256:
            for _ in range(5):
                if simulator.device.type == 'cuda':
                    torch.cuda.synchronize(simulator.device)
                start = time.perf_counter()
                simulator.step(batch)
                if simulator.device.type == 'cuda':
                    torch.cuda.synchronize(simulator.device)
                elapsed.append(time.perf_counter() - start)
        checks.append({'batch_size': size, 'shape': list(prediction.shape),
                       'object_counts': sorted(set(batch['mask'].sum(1).tolist())),
                       'checks': 'finite, zero padding, unchanged inputs, repeat calls, 3-step feedback'})
    return {'status': 'PASS', 'dataset_root': str(Path(root).resolve()), 'split': split,
            'episodes_loaded': len(dataset.episodes),
            'scene_types': sorted({s.scene_type for s in dataset.episodes}),
            'history': Simulator.history, 'device': str(simulator.device),
            'torch': torch.__version__, 'numpy': np.__version__,
            'parameters': sum(p.numel() for p in simulator.model.parameters()),
            'mean_step_seconds_batch_256': sum(elapsed) / len(elapsed),
            'timed_calls': len(elapsed), 'checks': checks,
            'note': 'Interface checks only; no training, E1/ER scores, or grader performance certification.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='val')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--smoke', action='store_true', help='Use disposable untrained test weights.')
    mode.add_argument('--weights-dir', type=Path, help='Directory containing a real model.pt.')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path, default=OUTPUTS_DIR / 'section_2_1' / 'interface_check.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.smoke:
        TEMP_DIR.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='interface_smoke_', dir=TEMP_DIR) as directory:
            with torch.random.fork_rng():
                torch.manual_seed(4281)
                model = PoseMLP()
            save_checkpoint(model, directory)
            summary = audit(args.root, args.split, directory, args.device)
        summary['weights'] = 'UNTRAINED disposable smoke weights; deleted after check'
        summary['seed'] = 4281
    else:
        summary = audit(args.root, args.split, args.weights_dir, args.device)
        summary['weights'] = str(args.weights_dir.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print(f'Report: {args.output}')


if __name__ == '__main__':
    main()
