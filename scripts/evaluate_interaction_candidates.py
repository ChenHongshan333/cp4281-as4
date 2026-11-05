"""Compare retained interaction checkpoints on one common validation scope.

Supports an exact local prefix of the formal validation shards. Never loads
train/test splits, changes weights, or promotes the frozen submission.
"""

import argparse
from copy import copy
import json
from pathlib import Path
import time

import numpy as np
import torch

from learned_sim.diagnostics import RolloutDiagnostics
from learned_sim.evaluation import evaluate_one_frame,evaluate_rollout,sample_windows
from learned_sim.interaction import load_predictor
from rigid_sim.paths import PROJECT_ROOT
from rigid_sim.rigid_data import RigidBodyDataset
from scripts.evaluate import sha256


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--windows',type=int,default=20000)
    parser.add_argument('--episodes',type=int,default=200)
    parser.add_argument('--batch-size',type=int,default=128)
    args=parser.parse_args()
    if (args.output.exists() or args.output.resolve().is_relative_to(args.root.resolve())
            or args.output.resolve().is_relative_to(args.run_dir.resolve())):
        parser.error('Use a fresh output outside the dataset and source run.')
    if min(args.windows,args.episodes)<1 or not 1<=args.batch_size<=256:
        parser.error('Invalid evaluation counts.')
    torch.set_num_threads(1)
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no silent CPU fallback.')
    manifests={name:read(args.run_dir/name/'run.json') for name in ('interaction_h2','interaction_h4')}
    reference=manifests['interaction_h2']
    if sha256(args.root/'meta.json')!=reference['meta_sha256']:
        raise ValueError('Data metadata differ from the training run.')
    for key in ('meta_sha256','seed','split_shard_sha256','inference_settings','source_sha256'):
        if reference[key]!=manifests['interaction_h4'][key]:
            raise ValueError('Mismatched arms: '+key)
    for name,expected in reference['source_sha256'].items():
        if sha256(PROJECT_ROOT/name)!=expected:
            raise ValueError('Training/inference source differs: '+name)
    paths=sorted((args.root/'val').glob('shard_*.npz'))
    if not paths or [p.name for p in paths]!=[f'shard_{i:05d}.npz' for i in range(len(paths))]:
        raise ValueError('Local validation data must be a contiguous prefix from shard 0.')
    for path in paths:
        if sha256(path)!=reference['split_shard_sha256']['val'].get(path.name):
            raise ValueError('Validation shard differs from training: '+path.name)
    dataset=RigidBodyDataset(args.root,'val',history=2)
    if args.episodes>len(dataset.episodes):
        raise ValueError('Not enough validation episodes in this copy.')
    seed=reference['seed']
    expected_pairs=sample_windows(args.episodes,args.windows,seed)
    started=time.perf_counter()
    args.output.mkdir(parents=True)
    protocol={'split':'val','episode_start':0,'episode_stop_exclusive':args.episodes,
              'windows':args.windows,'seed':seed,'batch_size':args.batch_size,'device':str(device),
              'meta_sha256':reference['meta_sha256'],'val_shard_sha256':{p.name:sha256(p) for p in paths},
              'source_sha256':{name:sha256(PROJECT_ROOT/name) for name in
                               ('scripts/evaluate_interaction_candidates.py','learned_sim/evaluation.py',
                                'learned_sim/metrics.py','learned_sim/interaction.py')},
              'training_updates':0,'test_loaded':False,'torch':str(torch.__version__)}
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf-8')
    results={}
    baseline=None
    for name,manifest in manifests.items():
        selection=read(args.run_dir/name/'checkpoint_selection.json')
        rows=[json.loads(line) for line in (args.run_dir/name/'validation_checkpoints.jsonl').read_text().splitlines()]
        for stage in ('best_er','best_e1','latest'):
            record=selection[stage] if stage!='latest' else rows[-1]
            weights=args.run_dir/name/stage/'model.pt'
            if sha256(weights)!=record['weights_sha256']:
                raise ValueError('Checkpoint hash mismatch: '+str(weights))
            candidate=name+'_'+stage
            print(f'Evaluating {candidate} step {record["step"]}',flush=True)
            predictor=load_predictor(weights.parent,str(device))
            windows=copy(dataset)
            windows.history=predictor.history
            windows.windows_per_episode=300-predictor.history
            episodes=copy(windows)
            episodes.mode,episodes.start='episode',10
            score,details=evaluate_one_frame(predictor,windows,windows=args.windows,seed=seed,
                                            batch_size=args.batch_size,max_episodes=args.episodes)
            if not np.array_equal(details['windows'],expected_pairs):
                raise ValueError('Validation pairs differ.')
            if baseline is None:
                baseline=details['baseline_errors_m'].copy()
            elif not np.array_equal(baseline,details['baseline_errors_m']):
                raise ValueError('Baseline errors differ.')
            diagnostic=RolloutDiagnostics()
            rollout,errors=evaluate_rollout(predictor,episodes,batch_size=args.batch_size,
                                            max_episodes=args.episodes,observer=diagnostic.observe)
            directory=args.output/candidate
            directory.mkdir()
            np.savez_compressed(directory/'e1_windows.npz',**details)
            np.savez_compressed(directory/'rollout_errors.npz',**errors)
            row={'step':record['step'],'history':predictor.history,'weights_sha256':record['weights_sha256'],
                 'e1':score,'rollout':rollout}
            (directory/'scores.json').write_text(json.dumps(row,indent=2)+'\n',encoding='utf-8')
            (directory/'diagnostics.json').write_text(json.dumps(diagnostic.summarize(details,episodes.episodes),indent=2)+'\n',encoding='utf-8')
            results[candidate]={'step':record['step'],'e1':score['e1'],'er_percent':rollout['er_percent'],
                                'weights_sha256':record['weights_sha256']}
            if sha256(weights)!=record['weights_sha256']:
                raise ValueError('Source checkpoint changed during evaluation.')
            print(json.dumps({candidate:results[candidate]}),flush=True)
            del predictor
    result={'status':'complete','protocol':protocol,'candidates':results,
            'matched_pairs_and_baseline':True,'elapsed_seconds':time.perf_counter()-started,
            'note':'Development validation checkpoint comparison; no training, test access or promotion.'}
    (args.output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
