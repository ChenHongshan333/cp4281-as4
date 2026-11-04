"""Score every retained validation checkpoint on one fixed larger val sample.

Pure evaluation: no parameter updates, checkpoint edits, test split or default
promotion. Save all error vectors so checkpoint selection can be inspected.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from learned_sim.evaluation import evaluate_one_frame
from learned_sim.predict import Simulator
from rigid_sim.paths import PROJECT_ROOT
from rigid_sim.rigid_data import RigidBodyDataset
from scripts.evaluate import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-dir', required=True, type=Path)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--windows', type=int, default=20000)
    parser.add_argument('--episodes', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=4281)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(args.root.resolve()):
        parser.error('Use a fresh output directory outside the dataset.')
    torch.set_num_threads(1)
    run = json.loads((args.train_dir/'run.json').read_text(encoding='utf-8'))
    history = [json.loads(line) for line in (args.train_dir/'validation_checkpoints.jsonl').read_text().splitlines()]
    if not history:
        parser.error('No retained validation snapshots.')
    if sha256(args.root/'meta.json') != run['meta_sha256']:
        parser.error('Metadata hash differs from the training run.')
    shard_hashes = {p.name:sha256(p) for p in sorted((args.root/'val').glob('shard_*.npz'))}
    for name, digest in shard_hashes.items():
        if run['split_shard_sha256']['val'].get(name) != digest:
            parser.error(f'Validation shard differs: {name}')
    for row in history:
        if sha256(args.train_dir/row['snapshot']) != row['weights_sha256']:
            parser.error('Historical snapshot hash differs.')
    dataset = RigidBodyDataset(args.root, 'val', history=run['history'])
    args.output.mkdir(parents=True)
    results, errors, common_pairs, common_baseline = [], [], None, None
    started = time.perf_counter()
    for row in history:
        predictor = Simulator(str((args.train_dir/row['snapshot']).parent), device=args.device)
        score, details = evaluate_one_frame(predictor, dataset, windows=args.windows, seed=args.seed,
                                            batch_size=args.batch_size, max_episodes=args.episodes)
        if common_pairs is None:
            common_pairs, common_baseline = details['windows'], details['baseline_errors_m']
        elif not np.array_equal(common_pairs, details['windows']) or not np.array_equal(common_baseline, details['baseline_errors_m']):
            raise ValueError('Snapshot evaluation window pairs or baseline errors differ.')
        result = {'step':row['step'], 'e1':score['e1'], 'selection_e1':row['e1'],
                  'selection_er_percent':row['er_percent'], 'weights_sha256':row['weights_sha256'],
                  'snapshot':row['snapshot'], 'mean_particle_error_mm':score['model_mean_scene_error_m']*1000}
        results.append(result)
        errors.append(details['model_errors_m'])
        with (args.output/'progress.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(result)+'\n')
        print(json.dumps(result),flush=True)
    best = min(results,key=lambda r:r['e1'])
    report = {'status':'complete','device':args.device,'windows':args.windows,'episodes':args.episodes,'seed':args.seed,
              'train_dir':str(args.train_dir.resolve()),'schedule':run['lr_schedule'],'checkpoints':results,
              'best_e1':best,'checkpoints_below_one_third':sum(r['e1']<1/3 for r in results),
              'pair_sha256':hashlib.sha256(common_pairs.tobytes()).hexdigest(),
              'meta_sha256':run['meta_sha256'],'local_val_shard_sha256':shard_hashes,
              'elapsed_seconds':time.perf_counter()-started,
              'source_sha256':{name:sha256(PROJECT_ROOT/name) for name in
                              ('scripts/audits/sweep_snapshot_e1.py','learned_sim/evaluation.py','learned_sim/predict.py',
                               'learned_sim/model.py','learned_sim/contact_features.py','learned_sim/attachments.py','learned_sim/metrics.py')},
              'note':'All retained checkpoints reselected on the same reused val prefix. Not independent validation, test scores or training.'}
    np.savez_compressed(args.output/'snapshot_errors.npz', windows=common_pairs, baseline_errors_m=common_baseline,
                        model_errors_m=np.stack(errors),steps=np.array([r['step'] for r in results]))
    (args.output/'sweep.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'complete','best':best,'below_one_third':report['checkpoints_below_one_third']},indent=2),flush=True)


if __name__=='__main__':
    main()
