"""Verify a downloaded LR experiment and diagnose recorded reference drift.

Only saved training and validation artifacts are read; no training/inference.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np
import torch

from rigid_sim.paths import PROJECT_ROOT
from learned_sim.evaluation import sample_windows
from scripts.audits.check_interaction_long_run import audit_training
from scripts.audits.check_interaction_pilot import check,digest,read


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--source-run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    check(not args.output.exists(),'Use a fresh audit directory.')
    torch.set_num_threads(1)
    result=read(args.run_dir/'comparison.json')
    check(result['status']=='complete' and not result['test_loaded'],'Incomplete/wrong-scope run')
    text=(args.run_dir.parent/(args.run_dir.name+'.log')).read_text(encoding='utf-8')
    starts=list(re.finditer(r'(?m)^\{\n  "status": "complete",\n  "gpu_preflight":',text))
    check(bool(starts),'Terminal comparison missing')
    logged,_=json.JSONDecoder().raw_decode(text[starts[-1].start():])
    check(logged==result,'Terminal log disagrees')
    source=args.source_run/'training/interaction_h4'
    old=read(source/'run.json')
    manifests,curves={},{}
    for name in ('constant','lower'):
        manifests[name],curves[name]=audit_training(args.run_dir/'training'/name,source,result['training'][name],40000)
    preflight,_=audit_training(args.run_dir/'gpu_preflight',source,result['gpu_preflight'],30002)
    check(preflight['lr']==.0001,'Wrong preflight LR')
    a,b=manifests.values()
    check(a['lr']==.0003 and b['lr']==.0001,'Wrong branch LRs')
    for key in ('steps','seed','config','batch_size','optimizer','loss','meta_sha256','source_sha256',
                'split_shard_sha256','inference_settings','continuation'):
        check(a[key]==b[key],'Unmatched setting: '+key)
    source_model=torch.load(source/'latest/model.pt',map_location='cpu',weights_only=True)
    paramhash=hashlib.sha256()
    for key,value in source_model['state_dict'].items():
        paramhash.update(key.encode())
        paramhash.update(value.numpy().tobytes())
    for name,manifest in manifests.items():
        check(digest(args.run_dir/'training'/name/'start/model.pt')==digest(source/'latest/model.pt'),
              'Starting weights differ')
        check(manifest['continuation']['starting_parameters_sha256']==paramhash.hexdigest(),'Starting tensors differ')
        check(manifest['continuation']['previous_lrs']==[.0003],'Wrong source LR')
        check(manifest['learning_rate_phases']==[{'first_step':1,'last_step':30000,'lr':.0003},
                                                {'first_step':30001,'last_step':40000,'lr':manifest['lr']}],
              'LR history differs')
    check(result['training']['constant']['training_pair_stream_sha256']==
          result['training']['lower']['training_pair_stream_sha256'],'Training draws differ')
    evaluation=read(args.run_dir/'evaluation/comparison.json')
    check(evaluation==result['evaluation'],'Evaluation summary differs')
    protocol=evaluation['protocol']
    check(protocol['split']=='val' and not protocol['test_loaded'] and protocol['training_updates']==0
          and protocol['windows']==20000 and protocol['episode_start']==0 and protocol['episode_stop_exclusive']==200,
          'Wrong evaluation scope')
    check(protocol['meta_sha256']==old['meta_sha256'] and protocol['val_shard_sha256']==old['split_shard_sha256']['val'],
          'Data provenance differs')
    reference=None
    diagnostics={}
    unique=set()
    for label,row in evaluation['candidates'].items():
        if label=='reference':
            weights=source/'latest/model.pt'
        else:
            branch,stage=label.split('_',1)
            weights=args.run_dir/'training'/branch/stage/'model.pt'
        check(digest(weights)==row['weights_sha256'],'Candidate weight hash differs')
        directory=args.run_dir/'evaluation'/row['evaluation_directory']
        unique.add(row['evaluation_directory'])
        score=read(directory/'scores.json')
        check(score['weights_sha256']==row['weights_sha256'] and score['step']==row['step'],'Score/candidate mismatch')
        with np.load(directory/'e1_windows.npz',allow_pickle=False) as z:
            pairs,base,model=[z[k].copy() for k in ('windows','baseline_errors_m','model_errors_m')]
        check(np.array_equal(pairs,sample_windows(200,20000,protocol['seed'])),'Sampled windows differ')
        check(base.shape==model.shape==(20000,) and np.isfinite(model).all() and (model>=0).all(),'Invalid E1 array')
        if reference is None:reference=(pairs,base)
        else:check(np.array_equal(pairs,reference[0]) and np.array_equal(base,reference[1]),'Baseline/pairs differ')
        with np.load(directory/'rollout_errors.npz',allow_pickle=False) as z:
            errors=z['frame_errors_m'].copy()
        check(errors.shape==(200,290) and np.isfinite(errors).all() and (errors>=0).all(),'Invalid rollout array')
        e1=float(model.sum()/base.sum())
        er=float(np.median(errors.mean(axis=1)/8*100))
        diagnostic=read(directory/'diagnostics.json')
        check(np.isclose(e1,row['e1'],rtol=1e-12) and np.isclose(e1,score['e1']['e1'],rtol=1e-12),'E1 mismatch')
        check(np.isclose(er,row['er_percent'],rtol=1e-12) and np.isclose(er,score['rollout']['er_percent'],rtol=1e-12)
              and np.isclose(er,diagnostic['rollout_overall']['er_percent'],rtol=1e-12),'ER mismatch')
        diagnostics[label]=diagnostic
    check(len(unique)==evaluation['unique_evaluations']==6,'Incorrect deduplication')
    prior=args.source_run/'evaluation/interaction_h4_best_e1'
    current=args.run_dir/'evaluation/reference'
    previous=read(prior/'scores.json')
    check(previous['weights_sha256']==evaluation['candidates']['reference']['weights_sha256'],'Reference weights changed')
    with np.load(prior/'e1_windows.npz',allow_pickle=False) as x,np.load(current/'e1_windows.npz',allow_pickle=False) as y:
        check(np.array_equal(x['windows'],y['windows']) and np.array_equal(x['baseline_errors_m'],y['baseline_errors_m']),
              'Reference evaluation data differ')
        e1_max_delta=float(np.max(np.abs(x['model_errors_m']-y['model_errors_m'])))
    with np.load(prior/'rollout_errors.npz',allow_pickle=False) as x,np.load(current/'rollout_errors.npz',allow_pickle=False) as y:
        delta=np.abs(x['frame_errors_m']-y['frame_errors_m'])
    drift={'previous_gpu':old['gpu'],'current_gpu':a['gpu'],
           'e1_max_window_error_difference_m':e1_max_delta,
           'rollout_max_first_frame_error_difference_m':float(delta[:,0].max()),
           'rollout_median_last_frame_error_difference_m':float(np.median(delta[:,-1])),
           'rollout_max_error_difference_m':float(delta.max()),
           'previous_er_percent':previous['rollout']['er_percent'],
           'current_er_percent':evaluation['candidates']['reference']['er_percent'],
           'interpretation':'Same weights/data; different GPUs. Small early numerical differences grow in rollout. Consistent with sensitivity, but root cause is not established by a controlled hardware replay.'}
    check(digest(args.run_dir/'launch.sbatch')==digest(PROJECT_ROOT/'cluster/train_finetune_lr.sbatch'),'Launch differs')
    for name,expected in read(PROJECT_ROOT/'reports/part2/final_selection.json')['bundle_sha256'].items():
        check(digest(PROJECT_ROOT/'submission'/name)==expected,'Frozen submission changed')
    args.output.mkdir(parents=True)
    os.environ.setdefault('MPLCONFIGDIR',str(PROJECT_ROOT/'.tmp/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    trends={}
    for name,rows in curves.items():
        rows=[r for r in rows if r['step']>=30000]
        for axis,metric in zip(axes,('e1','er_percent')):
            axis.plot([r['step'] for r in rows],[r[metric] for r in rows],marker='.',label=name)
        trends[name]={f'{start+1}-{end}':float(np.median([r['e1'] for r in rows if start<r['step']<=end]))
                      for start,end in ((30000,35000),(35000,40000))}
    axes[0].axhline(1/6,color='gray',linestyle='--',label='Target 1/6')
    for axis,label in zip(axes,('E1 (2,000 validation windows)','ER (%) (32 validation episodes)')):
        axis.set(xlabel='Total updates',ylabel=label)
        axis.grid(alpha=.25)
        axis.legend(fontsize=8)
    fig.savefig(args.output/'validation_curves.png',dpi=180)
    plt.close(fig)
    audit={'status':'PASS','same_start_and_sampling_verified':True,'training_snapshots_verified':160,
           'gpu_preflight_verified':True,'metric_arrays_recomputed':True,'frozen_submission_unchanged':True,
           'reference_drift':drift,'selection_e1_block_medians':trends,
           'candidates':evaluation['candidates'],'diagnostics':diagnostics,
           'note':'Saved artifact consistency only. No dataset load, inference, test access or training.'}
    (args.output/'audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','output':str(args.output),'trends':trends,'reference_drift':drift},indent=2))


if __name__=='__main__':
    main()
