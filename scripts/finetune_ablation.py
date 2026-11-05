"""Run a matched H4 LR comparison, then score retained candidates on validation."""

import argparse
import json
import math
from pathlib import Path
import time

from scripts.interaction_long_run import child


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def evaluate(args):
    # Parent orchestration stays free of PyTorch; only this child imports it.
    from copy import copy
    import numpy as np
    import torch
    from learned_sim.diagnostics import RolloutDiagnostics
    from learned_sim.evaluation import evaluate_one_frame,evaluate_rollout,sample_windows
    from learned_sim.interaction import load_predictor
    from rigid_sim.paths import PROJECT_ROOT
    from rigid_sim.rigid_data import RigidBodyDataset
    from scripts.evaluate import sha256

    torch.set_num_threads(1)
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no CPU fallback.')
    root=args.output/'evaluation'
    if root.exists():
        raise ValueError('Evaluation output already exists.')
    source=read(args.source/'run.json')
    manifests={name:read(args.output/'training'/name/'run.json') for name in ('constant','lower')}
    if sha256(args.root/'meta.json')!=source['meta_sha256']:
        raise ValueError('Evaluation metadata differ from source.')
    for manifest in manifests.values():
        if (manifest['meta_sha256']!=source['meta_sha256'] or manifest['config']!=source['config']
                or manifest['seed']!=source['seed'] or manifest['split_shard_sha256']!=source['split_shard_sha256']):
            raise ValueError('Branch data/config/seed differ.')
        for name,digest in manifest['source_sha256'].items():
            if sha256(PROJECT_ROOT/name)!=digest:
                raise ValueError('Implementation changed: '+name)
    paths=sorted((args.root/'val').glob('shard_*.npz'))
    if not paths or [p.name for p in paths]!=[f'shard_{i:05d}.npz' for i in range(len(paths))]:
        raise ValueError('Validation files must form a contiguous prefix from shard 0.')
    for path in paths:
        if sha256(path)!=source['split_shard_sha256']['val'].get(path.name):
            raise ValueError('Evaluation shard differs: '+path.name)
    dataset=RigidBodyDataset(args.root,'val',history=4)
    if not 1<=args.episodes<=len(dataset.episodes) or args.windows<1:
        raise ValueError('Invalid evaluation scope.')
    episodes=copy(dataset)
    episodes.mode,episodes.start='episode',10
    seed=source['seed']
    expected_pairs=sample_windows(args.episodes,args.windows,seed)
    expected_baseline=None
    candidates=[('reference',args.source/'latest/model.pt',source['steps'])]
    for name in ('constant','lower'):
        directory=args.output/'training'/name
        selection=read(directory/'checkpoint_selection.json')
        rows=[json.loads(line) for line in (directory/'validation_checkpoints.jsonl').read_text().splitlines()]
        for stage in ('best_e1','best_er','latest'):
            record=selection[stage] if stage!='latest' else rows[-1]
            path=directory/stage/'model.pt'
            if sha256(path)!=record['weights_sha256']:
                raise ValueError('Candidate hash mismatch.')
            candidates.append((name+'_'+stage,path,record['step']))
    root.mkdir()
    protocol={'split':'val','episode_start':0,'episode_stop_exclusive':args.episodes,'windows':args.windows,
              'seed':seed,'batch_size':source['batch_size'],'device':str(device),'history':4,
              'meta_sha256':source['meta_sha256'],'val_shard_sha256':{p.name:sha256(p) for p in paths},
              'source_sha256':manifests['constant']['source_sha256'],'test_loaded':False,
              'training_updates':0,'torch':str(torch.__version__)}
    (root/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf-8')
    started=time.perf_counter()
    cache,results={},{}
    for label,path,step in candidates:
        digest=sha256(path)
        if digest not in cache:
            print(f'Evaluating {label}, step {step}',flush=True)
            predictor=load_predictor(path.parent,str(device))
            score,details=evaluate_one_frame(predictor,dataset,windows=args.windows,seed=seed,
                                            batch_size=source['batch_size'],max_episodes=args.episodes)
            if not np.array_equal(details['windows'],expected_pairs):
                raise ValueError('Evaluation pairs differ.')
            if expected_baseline is None:
                expected_baseline=details['baseline_errors_m'].copy()
            elif not np.array_equal(details['baseline_errors_m'],expected_baseline):
                raise ValueError('Evaluation baseline errors differ.')
            diagnostic=RolloutDiagnostics()
            rollout,errors=evaluate_rollout(predictor,episodes,batch_size=source['batch_size'],
                                            max_episodes=args.episodes,observer=diagnostic.observe)
            directory=root/label
            directory.mkdir()
            np.savez_compressed(directory/'e1_windows.npz',**details)
            np.savez_compressed(directory/'rollout_errors.npz',**errors)
            record={'step':step,'weights_sha256':digest,'e1':score,'rollout':rollout}
            (directory/'scores.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
            (directory/'diagnostics.json').write_text(json.dumps(diagnostic.summarize(details,episodes.episodes),indent=2)+'\n',encoding='utf-8')
            cache[digest]={'step':step,'e1':score['e1'],'er_percent':rollout['er_percent'],
                           'weights_sha256':digest,'evaluation_directory':label}
            del predictor
        if sha256(path)!=digest or cache[digest]['step']!=step:
            raise ValueError('Candidate changed or inconsistent duplicate metadata.')
        results[label]=dict(cache[digest])
        print(json.dumps({label:results[label]}),flush=True)
    result={'status':'complete','protocol':protocol,'candidates':results,'unique_evaluations':len(cache),
            'matched_pairs_and_baseline':True,'elapsed_seconds':time.perf_counter()-started,
            'note':'Development validation only; identical checkpoint files share one evaluation.'}
    (root/'comparison.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--total-steps',type=int,default=40000)
    parser.add_argument('--lower-lr',type=float,default=.0001)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--gpu-preflight',action='store_true')
    parser.add_argument('--evaluate-only',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--windows',type=int,default=20000)
    parser.add_argument('--episodes',type=int,default=200)
    args=parser.parse_args()
    if (args.output.resolve().is_relative_to(args.root.resolve())
            or args.output.resolve().is_relative_to(args.source.resolve())):
        parser.error('Output must be outside the source and dataset.')
    if args.evaluate_only:
        evaluate(args)
        return
    if args.output.exists():
        parser.error('Use a fresh output.')
    source=read(args.source/'run.json')
    if (not math.isfinite(args.lower_lr) or not 0<args.lower_lr<source['lr']
            or args.total_steps<=source['steps'] or min(args.windows,args.episodes)<1):
        parser.error('Use a lower positive LR, more updates and positive evaluation counts.')
    if args.gpu_preflight and args.device.split(':')[0]!='cuda':
        parser.error('GPU preflight requires CUDA.')
    args.output.mkdir(parents=True)
    def training(name,lr,total):
        command=['scripts.train_finetune','--source',str(args.source),'--root',str(args.root),
                 '--output',str(args.output/name),'--total-steps',str(total),'--lr',str(lr),'--device',args.device]
        if args.smoke:
            command.append('--smoke')
        child(command,args.output/(name.replace('/','_')+'.log'))
    preflight=None
    if args.gpu_preflight:
        training('gpu_preflight',args.lower_lr,source['steps']+2)
        preflight=read(args.output/'gpu_preflight/summary.json')
        if preflight['status']!='complete' or preflight['new_updates']!=2:
            raise ValueError('GPU preflight incomplete.')
    summaries,manifests={},{}
    for name,lr in (('constant',source['lr']),('lower',args.lower_lr)):
        training('training/'+name,lr,args.total_steps)
        summaries[name]=read(args.output/'training'/name/'summary.json')
        manifests[name]=read(args.output/'training'/name/'run.json')
        if manifests[name]['lr']!=lr or summaries[name]['lr']!=lr:
            raise ValueError('Branch LR mismatch.')
    a,b=manifests.values()
    for key in ('seed','steps','config','batch_size','optimizer','loss','train_episodes_used','meta_sha256',
                'split_shard_sha256','source_sha256','inference_settings','continuation'):
        if a[key]!=b[key]:
            raise ValueError('Unmatched branch setting/state: '+key)
    if a['learning_rate_phases'][:-1]!=b['learning_rate_phases'][:-1]:
        raise ValueError('Historical LR phases differ.')
    if summaries['constant']['training_pair_stream_sha256']!=summaries['lower']['training_pair_stream_sha256']:
        raise ValueError('Training-pair streams differ.')
    child(['scripts.finetune_ablation','--evaluate-only','--source',str(args.source),'--root',str(args.root),
           '--output',str(args.output),'--device',args.device,'--windows',str(args.windows),'--episodes',str(args.episodes)],
          args.output/'evaluation.log')
    result={'status':'complete','gpu_preflight':preflight,'training':summaries,
            'evaluation':read(args.output/'evaluation/comparison.json'),'matched_starting_state':True,
            'matched_training_pairs':True,'test_loaded':False,
            'note':'Only the new-phase learning rate differs. No test access or submission promotion.'}
    (args.output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
