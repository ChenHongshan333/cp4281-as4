"""Common validation scoring for saved interaction branches and source references."""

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
from scripts.extend_interaction import read


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--training-dir',type=Path,required=True)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--arms',nargs='+',default=['mse','distance'])
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--windows',type=int,default=20000)
    parser.add_argument('--episodes',type=int,default=200)
    args=parser.parse_args()
    if (args.output.exists() or args.output.resolve().is_relative_to(args.root.resolve())
            or args.output.resolve().is_relative_to(args.source.resolve())
            or args.output.resolve().is_relative_to(args.training_dir.resolve())):
        parser.error('Use a fresh output outside source/data/training directories.')
    if len(set(args.arms))!=len(args.arms) or any(not arm.isidentifier() for arm in args.arms):
        parser.error('Use unique simple arm names.')
    torch.set_num_threads(1)
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no CPU fallback.')
    source=read(args.source/'run.json')
    if source['test_loaded'] or sha256(args.root/'meta.json')!=source['meta_sha256']:
        raise ValueError('Invalid source or dataset metadata.')
    manifests={arm:read(args.training_dir/arm/'run.json') for arm in args.arms}
    for manifest in manifests.values():
        for key in ('config','seed','batch_size','meta_sha256','split_shard_sha256','inference_settings'):
            if manifest[key]!=source[key]:
                raise ValueError('Branch/source evaluation setting differs: '+key)
        if manifest['test_loaded']:
            raise ValueError('Source is not train/validation-only.')
        for name,digest in manifest['source_sha256'].items():
            if sha256(PROJECT_ROOT/name)!=digest:
                raise ValueError('Source implementation differs: '+name)
    paths=sorted((args.root/'val').glob('shard_*.npz'))
    if not paths or [p.name for p in paths]!=[f'shard_{i:05d}.npz' for i in range(len(paths))]:
        raise ValueError('Validation files must form a prefix from shard zero.')
    for path in paths:
        if sha256(path)!=source['split_shard_sha256']['val'].get(path.name):
            raise ValueError('Validation shard differs: '+path.name)
    dataset=RigidBodyDataset(args.root,'val',history=source['config']['history'])
    if not 1<=args.episodes<=len(dataset.episodes) or args.windows<1:
        raise ValueError('Invalid evaluation counts.')
    episodes=copy(dataset)
    episodes.mode,episodes.start='episode',10
    source_selection=read(args.source/'checkpoint_selection.json')
    candidates=[('reference_latest',args.source/'latest/model.pt',source['steps']),
                ('reference_best_e1',args.source/'best_e1/model.pt',source_selection['best_e1']['step'])]
    if sha256(candidates[1][1])!=source_selection['best_e1']['weights_sha256']:
        raise ValueError('Source best-E1 alias differs.')
    for arm in args.arms:
        directory=args.training_dir/arm
        selection=read(directory/'checkpoint_selection.json')
        rows=[json.loads(line) for line in (directory/'validation_checkpoints.jsonl').read_text().splitlines()]
        for stage in ('best_e1','best_er','latest'):
            record=selection[stage] if stage!='latest' else rows[-1]
            path=directory/stage/'model.pt'
            if sha256(path)!=record['weights_sha256']:
                raise ValueError('Candidate hash mismatch.')
            candidates.append((arm+'_'+stage,path,record['step']))
    args.output.mkdir(parents=True)
    protocol={'split':'val','episode_start':0,'episode_stop_exclusive':args.episodes,'windows':args.windows,
              'seed':source['seed'],'batch_size':source['batch_size'],'device':str(device),
              'history':dataset.history,'meta_sha256':source['meta_sha256'],
              'val_shard_sha256':{p.name:sha256(p) for p in paths},'training_updates':0,'test_loaded':False,
              'source_sha256':next(iter(manifests.values()))['source_sha256'],'torch':str(torch.__version__)}
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf-8')
    expected=sample_windows(args.episodes,args.windows,source['seed'])
    baseline=None
    cache,results={},{}
    started=time.perf_counter()
    for label,path,step in candidates:
        digest=sha256(path)
        if digest not in cache:
            print(f'Evaluating {label}, step {step}',flush=True)
            predictor=load_predictor(path.parent,str(device))
            score,details=evaluate_one_frame(predictor,dataset,windows=args.windows,seed=source['seed'],
                                            batch_size=source['batch_size'],max_episodes=args.episodes)
            if not np.array_equal(details['windows'],expected):
                raise ValueError('Evaluation windows differ.')
            if baseline is None:
                baseline=details['baseline_errors_m'].copy()
            elif not np.array_equal(baseline,details['baseline_errors_m']):
                raise ValueError('Baseline errors differ.')
            diagnostic=RolloutDiagnostics()
            rollout,errors=evaluate_rollout(predictor,episodes,batch_size=source['batch_size'],
                                            max_episodes=args.episodes,observer=diagnostic.observe)
            directory=args.output/label
            directory.mkdir()
            np.savez_compressed(directory/'e1_windows.npz',**details)
            np.savez_compressed(directory/'rollout_errors.npz',**errors)
            (directory/'scores.json').write_text(json.dumps({'step':step,'weights_sha256':digest,'e1':score,'rollout':rollout},indent=2)+'\n',encoding='utf-8')
            (directory/'diagnostics.json').write_text(json.dumps(diagnostic.summarize(details,episodes.episodes),indent=2)+'\n',encoding='utf-8')
            cache[digest]={'step':step,'e1':score['e1'],'er_percent':rollout['er_percent'],
                           'weights_sha256':digest,'evaluation_directory':label}
            del predictor
        if sha256(path)!=digest or cache[digest]['step']!=step:
            raise ValueError('Candidate changed or duplicate metadata disagree.')
        results[label]=dict(cache[digest])
        print(json.dumps({label:results[label]}),flush=True)
    result={'status':'complete','protocol':protocol,'candidates':results,'unique_evaluations':len(cache),
            'matched_pairs_and_baseline':True,'elapsed_seconds':time.perf_counter()-started,
            'note':'Development validation only; identical files share one evaluation.'}
    (args.output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
