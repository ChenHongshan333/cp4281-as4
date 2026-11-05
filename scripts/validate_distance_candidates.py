"""Score fixed interaction candidates on validation episodes 200..4999.

No optimizer, training-data loading, test access or submission promotion.
The tracked plan fixes the candidates before this broader evaluation.
"""

import argparse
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
from learned_sim.evaluation import evaluate_one_frame,evaluate_rollout,sample_windows
from learned_sim.interaction import load_predictor
from rigid_sim.paths import PROJECT_ROOT
from rigid_sim.rigid_data import RigidBodyDataset
from scripts.evaluate import sha256
from scripts.evaluate_holdout import episode_range,global_windows
from scripts.extend_interaction import read


def validation_files(root,expected,smoke):
    paths=sorted((root/'val').glob('shard_*.npz'))
    names=[p.name for p in paths]
    if not names or names!=[f'shard_{i:05d}.npz' for i in range(len(paths))]:
        raise ValueError('Validation files must be a contiguous prefix from shard zero.')
    hashes={p.name:sha256(p) for p in paths}
    if any(expected.get(name)!=digest for name,digest in hashes.items()):
        raise ValueError('Validation file hash differs from training.')
    if not smoke and hashes!=expected:
        raise ValueError('Formal validation requires all five original validation shards.')
    return hashes


def validation_views(dataset,plan,episodes,windows,smoke):
    if (plan['split'],plan['episode_start'],plan['episodes'],plan['windows'])!=('val',200,4800,100000):
        raise ValueError('Plan scope must be episodes 200..4999 / 100,000 windows.')
    if smoke:
        if not 1<=episodes<=8 or not 1<=windows<=64:
            raise ValueError('Smoke scope is limited to 8 episodes / 64 windows.')
    elif len(dataset.episodes)!=5000 or (episodes,windows)!=(4800,100000):
        raise ValueError('Formal evaluation requires exactly 5000 loaded val episodes and the fixed scope.')
    return (episode_range(dataset,200,episodes,'window'),episode_range(dataset,200,episodes,'episode'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--loss-run',type=Path,required=True)
    parser.add_argument('--reference-run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--plan',type=Path,default=PROJECT_ROOT/'reports/part2/distance_validation_plan.json')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--episodes',type=int,default=4800)
    parser.add_argument('--windows',type=int,default=100000)
    args=parser.parse_args()
    if args.output.exists() or any(args.output.resolve().is_relative_to(p.resolve())
                                   for p in (args.root,args.loss_run,args.reference_run)):
        parser.error('Use a fresh output outside dataset/source runs.')
    plan=read(args.plan)
    if plan['schema_version']!=1 or plan['status']!='fixed_before_broader_validation' or not plan['not_submission_selection']:
        raise ValueError('Expected the fixed broader-validation plan.')
    if (sha256(args.loss_run/'comparison.json')!=plan['source_comparison_sha256']
            or sha256(args.reference_run/'comparison.json')!=plan['reference_comparison_sha256']):
        raise ValueError('Source run comparison differs from the fixed plan.')
    loss_result=read(args.loss_run/'comparison.json')
    ref_result=read(args.reference_run/'comparison.json')
    if any(r['status']!='complete' or r['test_loaded'] for r in (loss_result,ref_result)):
        raise ValueError('Source runs are incomplete or not train/val-only.')
    run=read(args.loss_run/'training/distance/run.json')
    reference=read(args.reference_run/'training/lower/run.json')
    for key in ('meta_sha256','split_shard_sha256','config','seed','inference_settings'):
        if run[key]!=reference[key]:
            raise ValueError('Source/reference settings differ: '+key)
    if run['config']['history']!=plan['history'] or run['seed']!=plan['seed'] or run['batch_size']!=plan['batch_size']:
        raise ValueError('Plan history/seed/batch differ from training.')
    meta=read(args.root/'meta.json')
    if (sha256(args.root/'meta.json')!=run['meta_sha256'] or meta['status']!='complete'
            or meta['generated_counts']!={'train':90000,'val':5000,'test':5000}):
        raise ValueError('Formal data metadata differ.')
    shards=validation_files(args.root,run['split_shard_sha256']['val'],args.smoke)
    for name,digest in run['source_sha256'].items():
        if sha256(PROJECT_ROOT/name)!=digest:
            raise ValueError('Training/inference source differs: '+name)
    index={r['step']:r for r in map(json.loads,(args.loss_run/'training/distance/validation_checkpoints.jsonl').read_text().splitlines())}
    candidates=[]
    for row in plan['candidates']:
        step=row['step']
        expected=f'training/distance/checkpoints/step_{step:06d}/model.pt'
        if (row['name']!=f'distance_{step}' or row['relative_weights']!=expected
                or index[step]['weights_sha256']!=row['weights_sha256']):
            raise ValueError('Candidate index differs from plan.')
        candidates.append((row,args.loss_run/expected))
    row=plan['reference']
    selection=read(args.reference_run/'training/lower/checkpoint_selection.json')['best_e1']
    if (row['relative_weights']!='training/lower/best_e1/model.pt' or row['step']!=selection['step']
            or row['weights_sha256']!=selection['weights_sha256']):
        raise ValueError('Reference index differs from plan.')
    candidates.append((row,args.reference_run/row['relative_weights']))
    if len(candidates)!=7 or len({r['name'] for r,_ in candidates})!=7:
        raise ValueError('Expected seven distinct fixed candidates.')
    for row,path in candidates:
        if sha256(path)!=row['weights_sha256']:
            raise ValueError('Candidate weight hash mismatch.')
    torch.set_num_threads(1)
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no CPU fallback.')
    dataset=RigidBodyDataset(args.root,'val',history=plan['history'])
    window_data,episode_data=validation_views(dataset,plan,args.episodes,args.windows,args.smoke)
    args.output.mkdir(parents=True)
    shutil.copyfile(args.plan,args.output/'candidate_plan.json')
    sources=dict(run['source_sha256'])
    for name in ('scripts/validate_distance_candidates.py','scripts/evaluate_holdout.py'):
        sources[name]=sha256(PROJECT_ROOT/name)
    protocol={'status':'prepared','smoke':args.smoke,'split':'val','history':plan['history'],
              'episode_start':200,'episode_stop_exclusive':200+args.episodes,'windows':args.windows,
              'seed':plan['seed'],'batch_size':plan['batch_size'],'device':str(device),
              'plan_sha256':sha256(args.plan),'meta_sha256':run['meta_sha256'],'val_shard_sha256':shards,
              'source_sha256':sources,'host':socket.gethostname(),'torch':str(torch.__version__),'numpy':np.__version__,
              'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'training_updates':0,'test_loaded':False,
              'candidates':plan['candidates']+[plan['reference']],
              'note':'Remaining validation is development data. No pristine-holdout or hidden-grader claim.'}
    if device.type=='cuda':protocol['gpu']=torch.cuda.get_device_name(device)
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n',encoding='utf-8')
    started=time.perf_counter()
    expected=sample_windows(args.episodes,args.windows,plan['seed'])
    baseline=None
    results={}
    for row,path in candidates:
        name=row['name'];directory=args.output/name
        weights=directory/'weights';weights.mkdir(parents=True)
        shutil.copyfile(path,weights/'model.pt')
        predictor=load_predictor(weights,str(device))
        if predictor.history!=plan['history']:
            raise ValueError('Candidate history differs.')
        print(f'Evaluating {name}: val episodes 200..{199+args.episodes}',flush=True)
        def progress(metric):
            def update(done,total):
                interval=plan['batch_size']*(40 if metric=='E1' else 4)
                if done==total or done%interval==0:
                    print(f'{name} {metric}: {done}/{total}',flush=True)
            return update
        e1,details=evaluate_one_frame(predictor,window_data,windows=args.windows,seed=plan['seed'],
                                      batch_size=plan['batch_size'],progress=progress('E1'))
        if not np.array_equal(details['windows'],expected):
            raise ValueError('Candidate windows differ.')
        if baseline is None:baseline=details['baseline_errors_m'].copy()
        elif not np.array_equal(baseline,details['baseline_errors_m']):raise ValueError('Baseline errors differ.')
        diagnostic=RolloutDiagnostics()
        rollout,errors=evaluate_rollout(predictor,episode_data,batch_size=plan['batch_size'],
                                        observer=diagnostic.observe,progress=progress('ER'))
        if sha256(path)!=row['weights_sha256'] or sha256(weights/'model.pt')!=row['weights_sha256']:
            raise ValueError('Candidate changed during evaluation.')
        report=diagnostic.summarize(details,episode_data.episodes)
        np.savez_compressed(directory/'e1_windows.npz',**details,global_windows=global_windows(details['windows'],200))
        np.savez_compressed(directory/'rollout_errors.npz',**errors,global_episode_ids=np.arange(200,200+args.episodes))
        for entry in diagnostic.rows:entry['global_episode']=entry['episode']+200
        (directory/'diagnostic_episodes.json').write_text(json.dumps(diagnostic.rows,indent=2)+'\n',encoding='utf-8')
        (directory/'diagnostics.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        for kind,example in diagnostic.examples.items():
            np.savez_compressed(directory/f'example_{kind}.npz',**example,global_episode=int(example['episode'])+200)
        score={'step':row['step'],'weights_sha256':row['weights_sha256'],'e1':e1,'rollout':rollout,
               'episode_start':200,'episode_stop_exclusive':200+args.episodes,'e1_below_one_sixth':e1['e1']<1/6,
               'position_correction':predictor.position_correction,'attachment_tolerance_m':predictor.attachment_tolerance_m}
        (directory/'scores.json').write_text(json.dumps(score,indent=2)+'\n',encoding='utf-8')
        results[name]=score
        print(json.dumps({'candidate':name,'e1':e1['e1'],'er_percent':rollout['er_percent'],
                          'e1_below_one_sixth':score['e1_below_one_sixth']}),flush=True)
        del predictor
    comparison={'status':'complete','smoke':args.smoke,'protocol':protocol,'candidates':results,
                'matched_pairs_and_baseline':True,
                'global_pair_sha256':hashlib.sha256(global_windows(expected,200).tobytes()).hexdigest(),
                'elapsed_seconds':time.perf_counter()-started,
                'note':'Validation comparison only. No training, test access, automatic selection or submission promotion.'}
    (args.output/'comparison.json').write_text(json.dumps(comparison,indent=2)+'\n',encoding='utf-8')
    # Keep the terminal tail readable; full provenance is in comparison.json.
    summary={'status':'complete','smoke':args.smoke,'output':str(args.output),
             'episode_start':200,'episodes':args.episodes,'windows':args.windows,
             'elapsed_seconds':comparison['elapsed_seconds'],
             'candidates':{name:{'step':score['step'],'e1':score['e1']['e1'],
                                  'er_percent':score['rollout']['er_percent'],
                                  'e1_below_one_sixth':score['e1_below_one_sixth'],
                                  'weights_sha256':score['weights_sha256']} for name,score in results.items()},
             'note':comparison['note']}
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    main()
