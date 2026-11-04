"""Evaluate four frozen candidates on validation episodes excluded from selection.

Episode IDs are local to the sliced dataset in the core evaluator; saved
global_windows/global_episode_ids map them back to the original val split.
No training updates, test data, overrides or automatic weight promotion.
"""

import argparse
from copy import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import time

import numpy as np
import torch

from learned_sim.diagnostics import RolloutDiagnostics
from learned_sim.evaluation import evaluate_one_frame, evaluate_rollout
from learned_sim.predict import Simulator
from rigid_sim.paths import PROJECT_ROOT
from rigid_sim.rigid_data import RigidBodyDataset
from scripts.evaluate import sha256


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def episode_range(dataset, start, count, mode):
    """Shallow view: preserve the assignment reader and original episode objects."""
    if start < 200 or count < 1 or start + count > len(dataset.episodes):
        raise ValueError('Use a nonempty range after selection episodes 0..199, within the loaded split.')
    if mode not in ('window', 'episode'):
        raise ValueError('Unknown evaluation mode.')
    view = copy(dataset)
    view.episodes = dataset.episodes[start:start+count]
    view.mode, view.start = mode, 10
    return view


def global_windows(local_pairs, start):
    pairs = local_pairs.copy()
    pairs[:, 0] += start
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True, help='Completed constant30k run root.')
    parser.add_argument('--reference-dir', type=Path, required=True, help='Previous constant arm root.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--start-episode', type=int, default=200)
    parser.add_argument('--episodes', type=int, default=4800)
    parser.add_argument('--windows', type=int, default=100000)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=4281)
    parser.add_argument('--smoke', action='store_true', help='Local pipeline check: at most 8 episodes / 64 windows.')
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(args.root.resolve()):
        parser.error('Choose a fresh output directory outside the dataset.')
    if args.windows < 1 or not 1 <= args.batch_size <= 256:
        parser.error('Use positive windows and batch size 1..256.')
    if args.smoke:
        if args.episodes > 8 or args.windows > 64:
            parser.error('Smoke checks are limited to 8 episodes and 64 windows.')
    elif (args.start_episode, args.episodes, args.windows) != (200,4800,100000):
        parser.error('Formal scope is fixed: episodes 200..4999 and 100,000 windows.')
    torch.set_num_threads(1)
    started = time.perf_counter()
    train = args.run_dir / 'train'
    run = read(train / 'run.json')
    reference = read(args.reference_dir / 'train/run.json')
    candidate_scores = read(args.run_dir / 'candidate_eval/candidate_scores.json')
    old_score = read(args.reference_dir / 'eval/best_e1/scores.json')
    if run['test_loaded'] or reference['test_loaded'] or not candidate_scores['prefix_check']['prefix_tensors_equal']:
        parser.error('Expected audited train/val runs with matching reference prefix.')
    if run['val_episodes_used'] != 200 or reference['val_episodes_used'] != 200:
        parser.error('Selection prefix differs from episodes 0..199.')
    if sha256(args.root/'meta.json') != run['meta_sha256'] or run['meta_sha256'] != reference['meta_sha256']:
        parser.error('Dataset metadata differs.')
    shards = {p.name:sha256(p) for p in sorted((args.root/'val').glob('shard_*.npz'))}
    for name,digest in shards.items():
        if run['split_shard_sha256']['val'].get(name) != digest:
            parser.error('Validation shard differs from the training manifest.')
    if not args.smoke and shards != run['split_shard_sha256']['val']:
        parser.error('Formal evaluation requires all five validation shards.')
    for name,digest in run['source_sha256'].items():
        if sha256(PROJECT_ROOT/name) != digest:
            parser.error(f'Training source changed: {name}')
    # Core scoring and inference code must match the previous evaluated model.
    for name,digest in old_score['source_sha256'].items():
        if sha256(PROJECT_ROOT/name) != digest:
            parser.error(f'Evaluation source changed: {name}')
    candidates = {'constant10k':(args.reference_dir/'train/best_e1/model.pt',old_score['weights_sha256'])}
    for stage,row in candidate_scores['candidates'].items():
        candidates[f'constant30k_{stage}'] = (train/stage/'model.pt',row['weights_sha256'])
    for path,digest in candidates.values():
        if sha256(path) != digest:
            parser.error(f'Candidate weights changed: {path}')
    dataset = RigidBodyDataset(args.root,'val',history=run['history'])
    if not args.smoke and len(dataset.episodes) != 5000:
        parser.error('Formal evaluation requires exactly 5,000 validation episodes.')
    windows_data = episode_range(dataset,args.start_episode,args.episodes,'window')
    episodes_data = episode_range(dataset,args.start_episode,args.episodes,'episode')
    args.output.mkdir(parents=True)
    source_names = set(old_score['source_sha256']) | {'scripts/evaluate_holdout.py'}
    manifest = {'status':'prepared','smoke':args.smoke,'split':'val',
                'root':str(args.root.resolve()),'host':socket.gethostname(),'torch':torch.__version__,
                'slurm_job_id':os.environ.get('SLURM_JOB_ID'),
                'gpu':torch.cuda.get_device_name() if args.device.startswith('cuda') else None,
                'episode_start':args.start_episode,'episode_stop_exclusive':args.start_episode+args.episodes,
                'excluded_selection_episodes':[0,200],'windows':args.windows,'seed':args.seed,
                'batch_size':args.batch_size,'device':args.device,'history':run['history'],
                'meta_sha256':run['meta_sha256'],'val_shard_sha256':shards,
                'source_sha256':{name:sha256(PROJECT_ROOT/name) for name in sorted(source_names)},
                'candidates':{name:{'original_path':str(path.resolve()),'sha256':digest} for name,(path,digest) in candidates.items()},
                'note':'All four candidates were fixed before holdout evaluation. No test split, training or automatic promotion.'}
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    common_pairs,common_baseline = None,None
    results = {}
    for name,(path,digest) in candidates.items():
        output = args.output/name
        output.mkdir()
        frozen = output/'weights'
        frozen.mkdir()
        shutil.copyfile(path,frozen/'model.pt')
        predictor = Simulator(str(frozen),device=args.device)
        if predictor.history != run['history']:
            raise ValueError('Candidate histories differ.')
        print(f'Evaluating {name}: validation episodes {args.start_episode}..{args.start_episode+args.episodes-1}',flush=True)
        def progress(label):
            def update(done,total):
                if done == total or done % (args.batch_size*20) == 0:
                    print(f'{name} {label}: {done}/{total}',flush=True)
            return update
        e1,details = evaluate_one_frame(predictor,windows_data,windows=args.windows,seed=args.seed,
                                         batch_size=args.batch_size,progress=progress('E1'))
        diagnostic = RolloutDiagnostics()
        er,rollout = evaluate_rollout(predictor,episodes_data,batch_size=args.batch_size,
                                       progress=progress('ER'),observer=diagnostic.observe)
        if common_pairs is None:
            common_pairs,common_baseline = details['windows'],details['baseline_errors_m']
        elif not np.array_equal(common_pairs,details['windows']) or not np.array_equal(common_baseline,details['baseline_errors_m']):
            raise ValueError('Candidate samples or baseline errors differ.')
        if sha256(path) != digest or sha256(frozen/'model.pt') != digest:
            raise ValueError('Candidate weights changed during evaluation.')
        report = diagnostic.summarize(details,episodes_data.episodes)
        np.savez_compressed(output/'e1_windows.npz',**details,global_windows=global_windows(details['windows'],args.start_episode))
        np.savez_compressed(output/'rollout_errors.npz',**rollout,
                            global_episode_ids=np.arange(args.start_episode,args.start_episode+args.episodes))
        for row in diagnostic.rows:
            row['global_episode'] = row['episode']+args.start_episode
        (output/'diagnostic_episodes.json').write_text(json.dumps(diagnostic.rows,indent=2)+'\n',encoding='utf-8')
        (output/'diagnostics.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        for kind,example in diagnostic.examples.items():
            np.savez_compressed(output/f'example_{kind}.npz',**example,global_episode=int(example['episode'])+args.start_episode)
        result = {'e1':e1,'rollout':er,'weights_sha256':digest,'e1_below_one_third':e1['e1']<1/3,
                  'episode_start':args.start_episode,'episode_stop_exclusive':args.start_episode+args.episodes,
                  'position_correction':predictor.position_correction,'attachment_tolerance_m':predictor.attachment_tolerance_m,
                  'ground_fraction_above_2cm':report['rollout_overall']['pred_mean_fraction_ground_penetration_above_2cm']}
        (output/'scores.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        results[name] = result
        print(json.dumps({'candidate':name,**result}),flush=True)
        del predictor
    comparison = {'status':'complete','smoke':args.smoke,'candidates':results,
                  'episode_start':args.start_episode,'episode_stop_exclusive':args.start_episode+args.episodes,
                  'pair_sha256':hashlib.sha256(global_windows(common_pairs,args.start_episode).tobytes()).hexdigest(),
                  'elapsed_seconds':time.perf_counter()-started,
                  'note':'Validation holdout only. Reusing it for future tuning makes it development data. Not a test or hidden-grader score.'}
    (args.output/'comparison.json').write_text(json.dumps(comparison,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(comparison,indent=2),flush=True)


if __name__ == '__main__':
    main()
