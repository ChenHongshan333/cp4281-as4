"""Audit downloaded loss branches and identify validation trade-off candidates.

Reads saved training/validation artifacts only; never loads a raw dataset,
trains, reruns inference, or changes checkpoint selection.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np
import torch

from learned_sim.distance_loss import LOSS_DESCRIPTIONS
from learned_sim.evaluation import sample_windows
from rigid_sim.paths import PROJECT_ROOT
from scripts.audits.check_interaction_long_run import audit_training
from scripts.audits.check_interaction_pilot import check,digest,read


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--source-run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    check(not args.output.exists(),'Use a fresh analysis directory.')
    torch.set_num_threads(1)
    result=read(args.run_dir/'comparison.json')
    check(result['status']=='complete' and not result['test_loaded'],'Incomplete/wrong-scope result')
    text=(args.run_dir.parent/(args.run_dir.name+'.log')).read_text(encoding='utf-8')
    starts=list(re.finditer(r'(?m)^\{\n  "status": "complete",\n  "gpu_preflight":',text))
    check(bool(starts),'Terminal comparison missing')
    logged,_=json.JSONDecoder().raw_decode(text[starts[-1].start():])
    check(logged==result,'Terminal log differs')
    source=args.source_run/'training/lower'
    old=read(source/'run.json')
    manifests,curves={},{}
    for name in ('mse','distance'):
        manifests[name],curves[name]=audit_training(args.run_dir/'training'/name,source,result['training'][name],50000)
    preflight,_=audit_training(args.run_dir/'gpu_preflight',source,result['gpu_preflight'],40002)
    check(preflight['objective']=='distance','Incorrect GPU preflight objective')
    a,b=manifests.values()
    for key in ('steps','seed','config','lr','learning_rate_phases','batch_size','optimizer','meta_sha256',
                'split_shard_sha256','source_sha256','inference_settings','continuation'):
        check(a[key]==b[key],'Unmatched branch setting/state: '+key)
    initial=torch.load(source/'latest/model.pt',map_location='cpu',weights_only=True)
    tensors=hashlib.sha256()
    for key,value in initial['state_dict'].items():
        tensors.update(key.encode());tensors.update(value.numpy().tobytes())
    for name,manifest in manifests.items():
        check(manifest['objective']==name and manifest['loss']==LOSS_DESCRIPTIONS[name],'Objective description differs')
        check(manifest['lr']==.0001 and manifest['continuation']['previous_lrs']==[.0001],'LR changed')
        check(manifest['loss_phases']==[{'first_step':1,'last_step':40000,'objective':'mse'},
                                        {'first_step':40001,'last_step':50000,'objective':name}], 'Historical loss labels differ')
        check(digest(args.run_dir/'training'/name/'start/model.pt')==digest(source/'latest/model.pt'),'Start checkpoint differs')
        check(manifest['continuation']['starting_parameters_sha256']==tensors.hexdigest(),'Starting tensors differ')
    check(result['training']['mse']['training_pair_stream_sha256']==result['training']['distance']['training_pair_stream_sha256'],
          'Complete training-pair streams differ')
    evaluation=read(args.run_dir/'evaluation/comparison.json')
    check(evaluation==result['evaluation'],'Evaluation summary differs')
    protocol=evaluation['protocol']
    check(protocol['split']=='val' and protocol['episode_start']==0 and protocol['episode_stop_exclusive']==200
          and protocol['windows']==20000 and protocol['training_updates']==0 and not protocol['test_loaded'], 'Wrong evaluation scope')
    check(protocol['meta_sha256']==old['meta_sha256'] and protocol['val_shard_sha256']==old['split_shard_sha256']['val']
          and protocol['source_sha256']==a['source_sha256'] and protocol['seed']==old['seed'], 'Evaluation provenance differs')
    reference=None
    diagnostics={}
    unique=set()
    for label,row in evaluation['candidates'].items():
        if label.startswith('reference_'):
            weights=source/label.removeprefix('reference_')/'model.pt'
        else:
            arm,stage=label.split('_',1)
            weights=args.run_dir/'training'/arm/stage/'model.pt'
        check(digest(weights)==row['weights_sha256'],'Evaluated weights differ')
        directory=args.run_dir/'evaluation'/row['evaluation_directory']
        unique.add(row['evaluation_directory'])
        score=read(directory/'scores.json')
        check(score['weights_sha256']==row['weights_sha256'] and score['step']==row['step'],'Candidate/score mismatch')
        with np.load(directory/'e1_windows.npz',allow_pickle=False) as saved:
            pairs,base,model=[saved[key].copy() for key in ('windows','baseline_errors_m','model_errors_m')]
        check(np.array_equal(pairs,sample_windows(200,20000,protocol['seed'])),'Wrong sampled windows')
        check(base.shape==model.shape==(20000,) and np.isfinite(model).all() and (model>=0).all(),'Invalid one-frame errors')
        if reference is None:reference=(pairs,base)
        else:check(np.array_equal(reference[0],pairs) and np.array_equal(reference[1],base),'Unmatched pairs/baseline')
        with np.load(directory/'rollout_errors.npz',allow_pickle=False) as saved:
            errors=saved['frame_errors_m'].copy()
        check(errors.shape==(200,290) and np.isfinite(errors).all() and (errors>=0).all(),'Invalid rollout errors')
        e1=float(model.sum()/base.sum());er=float(np.median(errors.mean(axis=1)/8*100))
        diag=read(directory/'diagnostics.json')
        check(np.isclose(e1,row['e1'],rtol=1e-12) and np.isclose(e1,score['e1']['e1'],rtol=1e-12),'E1 differs')
        check(np.isclose(er,row['er_percent'],rtol=1e-12) and np.isclose(er,score['rollout']['er_percent'],rtol=1e-12)
              and np.isclose(er,diag['rollout_overall']['er_percent'],rtol=1e-12),'ER differs')
        diagnostics[label]=diag
    check(len(unique)==evaluation['unique_evaluations']==6 and len(evaluation['candidates'])==8,'Incorrect candidate deduplication')
    check(digest(args.run_dir/'launch.sbatch')==digest(PROJECT_ROOT/'cluster/train_loss_ablation.sbatch'),'Launch differs')
    for name,expected in read(PROJECT_ROOT/'reports/part2/final_selection.json')['bundle_sha256'].items():
        check(digest(PROJECT_ROOT/'submission'/name)==expected,'Frozen submission changed')
    phase=[r for r in curves['distance'] if r['step']>40000]
    frontier=[r for r in phase if not any(s['e1']<=r['e1'] and s['er_percent']<=r['er_percent']
                                         and (s['e1']<r['e1'] or s['er_percent']<r['er_percent']) for s in phase)]
    # Retain latest too: its 20k-window result beats the small-scope selected
    # checkpoint, demonstrating that the small-sample frontier is imperfect.
    candidates={r['step']:r for r in frontier+[phase[-1]]}
    plan={'status':'proposed','validation_episode_start':200,'validation_episodes':4800,
          'one_frame_windows':100000,'seed':4281,'candidate_snapshots':list(candidates.values()),
          'reference':{'step':read(source/'checkpoint_selection.json')['best_e1']['step'],
                       'weights_sha256':digest(source/'best_e1/model.pt')},
          'note':'Small-scope Pareto frontier plus latest; broader evaluation not started. Remaining validation is development data, not a pristine test set.'}
    args.output.mkdir(parents=True)
    (args.output/'candidate_plan.json').write_text(json.dumps(plan,indent=2)+'\n',encoding='utf-8')
    os.environ.setdefault('MPLCONFIGDIR',str(PROJECT_ROOT/'.tmp/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    medians={}
    for name,rows in curves.items():
        rows=[r for r in rows if r['step']>=40000]
        for axis,metric in zip(axes,('e1','er_percent')):
            axis.plot([r['step'] for r in rows],[r[metric] for r in rows],marker='.',label=name)
        medians[name]={f'{start+1}-{end}':float(np.median([r['e1'] for r in rows if start<r['step']<=end]))
                       for start,end in ((40000,45000),(45000,50000))}
    axes[0].axhline(1/6,color='gray',linestyle='--',label='Target 1/6')
    for axis,label in zip(axes,('E1 (2,000 validation windows)','ER (%) (32 validation episodes)')):
        axis.set(xlabel='Total updates',ylabel=label);axis.grid(alpha=.25);axis.legend(fontsize=8)
    fig.savefig(args.output/'validation_curves.png',dpi=180);plt.close(fig)
    audit={'status':'PASS','same_start_and_training_draws_verified':True,'training_snapshots_verified':200,
           'gpu_preflight_verified':True,'metric_arrays_recomputed':True,'frozen_submission_unchanged':True,
           'selection_e1_block_medians':medians,'candidates':evaluation['candidates'],'diagnostics':diagnostics,
           'phase_frontier_steps':[r['step'] for r in frontier],
           'note':'Saved-artifact consistency only. No raw dataset load, inference, test access or training.'}
    (args.output/'audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','output':str(args.output),'selection_e1_block_medians':medians,
                      'proposed_distance_steps':list(candidates)},indent=2))


if __name__=='__main__':
    main()
