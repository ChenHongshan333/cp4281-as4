"""Audit a downloaded continuation, its pilot prefix and validation error arrays.

No dataset loading, training, GPU use or inference rerun is needed.
"""

import argparse
import json
import os
import re

import numpy as np
import torch

from learned_sim.continuation import rebuild_sampler
from learned_sim.evaluation import sample_windows
from rigid_sim.paths import PROJECT_ROOT
from scripts.audits.check_interaction_pilot import check,digest,read


def audit_training(root,source,expected,steps):
    manifest=read(root/'run.json')
    summary=read(root/'summary.json')
    check(summary==expected and summary['status']=='complete','Training summary mismatch: '+str(root))
    old=read(source/'run.json')
    from_step=old['steps']
    check(manifest['steps']==steps and manifest['train_episodes_used']==90000 and not manifest['test_loaded'],
          'Training scope mismatch')
    continuation=manifest['continuation']
    check(continuation['from_step']==from_step and summary['new_updates']==steps-from_step,'Continuation range')
    check(continuation['source_run_sha256']==digest(source/'run.json') and
          continuation['source_training_state_sha256']==digest(source/'training_state.pt'),'Source provenance')
    check(continuation['prefix_pair_stream_sha256']==read(source/'summary.json')['training_pair_stream_sha256'],
          'Source sampling prefix')
    for name,expected_hash in manifest['source_sha256'].items():
        check(digest(PROJECT_ROOT/name)==expected_hash,'Source implementation differs: '+name)
    check(digest(root/'initial/model.pt')==digest(source/'initial/model.pt'),'Initial checkpoint changed')
    check(digest(root/'prefix_train_log.jsonl')==digest(source/'train_log.jsonl'),'Copied training log differs')
    rows=[json.loads(line) for line in (root/'validation_checkpoints.jsonl').read_text().splitlines()]
    prefix=[json.loads(line) for line in (source/'validation_checkpoints.jsonl').read_text().splitlines()]
    expected_steps=list(range(500,steps+1,500))
    if steps%500:
        expected_steps.append(steps)
    check([row['step'] for row in rows]==expected_steps,'Missing/duplicate snapshot')
    check(rows[:len(prefix)]==prefix,'Pilot selection prefix changed')
    for row in rows:
        check(digest(root/row['snapshot'])==row['weights_sha256'],'Snapshot hash mismatch')
    for row in prefix:
        check(digest(root/row['snapshot'])==digest(source/row['snapshot']),'Pilot weights changed')
    selection=read(root/'checkpoint_selection.json')
    for stage,metric in (('best_e1','e1'),('best_er','er_percent')):
        best=min(rows,key=lambda r:r[metric])
        check(best==selection[stage]==summary[stage],'Incorrect checkpoint selection')
        check(digest(root/stage/'model.pt')==best['weights_sha256'],'Selected alias differs')
    check(digest(root/'best/model.pt')==selection['best_e1']['weights_sha256'],'Best alias differs')
    check(digest(root/'latest/model.pt')==rows[-1]['weights_sha256'],'Latest alias differs')
    logs=[json.loads(line) for line in (root/'train_log.jsonl').read_text().splitlines()]
    check([r['step'] for r in logs]==list(range(from_step+1,steps+1)),'Missing training updates')
    loss_key='loss_scaled' if 'objective' in manifest else 'loss_cm2'
    check(all(np.isfinite(r[loss_key]) and r['learning_rate']==manifest['lr'] for r in logs),'Invalid loss/LR')
    if 'objective' in manifest:
        units='cm2' if manifest['objective']=='mse' else 'cm'
        check(all(r['objective']==manifest['objective'] and r['loss_units']==units for r in logs),'Loss units/objective differ')
    state=torch.load(root/'training_state.pt',map_location='cpu',weights_only=True)
    latest=torch.load(root/'latest/model.pt',map_location='cpu',weights_only=True)
    check(state['step']==steps and state['run_manifest']==manifest,'Final state metadata')
    check(state['model_state'].keys()==latest['state_dict'].keys() and
          all(torch.equal(v,latest['state_dict'][k]) for k,v in state['model_state'].items()),'Optimizer/model state mismatch')
    check(all(int(s['step'].item())==steps and all(torch.isfinite(v).all() for v in s.values())
              for s in state['optimizer_state']['state'].values()),'Invalid optimizer state')
    _,stream=rebuild_sampler(manifest,state)
    check(stream.hexdigest()==summary['training_pair_stream_sha256'],'Final sampling stream')
    return manifest,rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    from pathlib import Path
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--pilot-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    check(not args.output.exists(),'Use a fresh analysis output.')
    torch.set_num_threads(1)
    result=read(args.run_dir/'comparison.json')
    check(result['status']=='complete' and not result['test_loaded'],'Incomplete/wrong-scope run')
    logfile=args.run_dir.parent/(args.run_dir.name+'.log')
    text=logfile.read_text(encoding='utf-8')
    starts=list(re.finditer(r'(?m)^\{\n  "status": "complete",\n  "gpu_preflight":',text))
    check(bool(starts),'Final comparison not found in terminal log')
    logged,_=json.JSONDecoder().raw_decode(text[starts[-1].start():])
    check(logged==result,'Terminal log and final comparison disagree')
    manifests,curves={},{}
    for arm in ('interaction_h2','interaction_h4'):
        manifests[arm],curves[arm]=audit_training(args.run_dir/'training'/arm,args.pilot_dir/arm,
                                                result['training'][arm],30000)
    audit_training(args.run_dir/'gpu_preflight',args.pilot_dir/'interaction_h4',result['gpu_preflight'],5002)
    h2,h4=manifests.values()
    for key in ('seed','steps','lr','optimizer','loss','batch_size','meta_sha256','split_shard_sha256',
                'source_sha256','initial_parameters_sha256','inference_settings'):
        check(h2[key]==h4[key],'Unmatched arm setting: '+key)
    check(result['training']['interaction_h2']['training_pair_stream_sha256']==
          result['training']['interaction_h4']['training_pair_stream_sha256'],'Unmatched training pairs')
    evaluation=read(args.run_dir/'evaluation/comparison.json')
    check(evaluation==result['evaluation'],'Evaluation summary differs')
    protocol=evaluation['protocol']
    check(protocol['split']=='val' and protocol['episode_start']==0 and protocol['episode_stop_exclusive']==200
          and protocol['windows']==20000 and protocol['training_updates']==0 and not protocol['test_loaded'],
          'Wrong common evaluation scope')
    check(protocol['meta_sha256']==h2['meta_sha256'] and protocol['val_shard_sha256']==h2['split_shard_sha256']['val'],
          'Evaluation data provenance')
    for name,expected_hash in protocol['source_sha256'].items():
        check(digest(PROJECT_ROOT/name)==expected_hash,'Evaluation source differs: '+name)
    reference=None
    groups={}
    for name,row in evaluation['candidates'].items():
        stage=next(stage for stage in ('best_e1','best_er','latest') if name.endswith('_'+stage))
        arm=name[:-(len(stage)+1)]
        check(digest(args.run_dir/'training'/arm/stage/'model.pt')==row['weights_sha256'],'Evaluated weights differ')
        directory=args.run_dir/'evaluation'/name
        scores=read(directory/'scores.json')
        check(scores['weights_sha256']==row['weights_sha256'] and scores['step']==row['step'],'Score/checkpoint mismatch')
        with np.load(directory/'e1_windows.npz',allow_pickle=False) as saved:
            pairs,base,model=[saved[k].copy() for k in ('windows','baseline_errors_m','model_errors_m')]
        check(np.array_equal(pairs,sample_windows(200,20000,protocol['seed'])),'Evaluation windows differ')
        check(model.shape==base.shape==(20000,) and np.isfinite(model).all() and (model>=0).all(),'Invalid E1 array')
        if reference is None:
            reference=(pairs,base)
        else:
            check(np.array_equal(pairs,reference[0]) and np.array_equal(base,reference[1]),'Unmatched baseline/windows')
        with np.load(directory/'rollout_errors.npz',allow_pickle=False) as saved:
            errors=saved['frame_errors_m'].copy()
        check(errors.shape==(200,290) and np.isfinite(errors).all() and (errors>=0).all(),'Invalid rollout array')
        e1=float(model.sum()/base.sum())
        er=float(np.median(errors.mean(axis=1)/8*100))
        diagnostic=read(directory/'diagnostics.json')
        check(np.isclose(e1,row['e1'],rtol=1e-12) and np.isclose(e1,scores['e1']['e1'],rtol=1e-12),'E1 mismatch')
        check(np.isclose(er,row['er_percent'],rtol=1e-12) and
              np.isclose(er,scores['rollout']['er_percent'],rtol=1e-12) and
              np.isclose(er,diagnostic['rollout_overall']['er_percent'],rtol=1e-12),'ER mismatch')
        groups[name]=diagnostic
    check(digest(args.run_dir/'launch.sbatch')==digest(PROJECT_ROOT/'cluster/train_interaction30k.sbatch'),'Launch script differs')
    frozen=read(PROJECT_ROOT/'reports/part2/final_selection.json')
    for name,expected_hash in frozen['bundle_sha256'].items():
        check(digest(PROJECT_ROOT/'submission'/name)==expected_hash,'Frozen submission changed')
    args.output.mkdir(parents=True)
    os.environ.setdefault('MPLCONFIGDIR',str(PROJECT_ROOT/'.tmp/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for arm,rows in curves.items():
        for axis,metric in zip(axes,('e1','er_percent')):
            axis.plot([r['step'] for r in rows],[r[metric] for r in rows],label=arm,linewidth=1.1)
    axes[0].axhline(1/6,color='gray',linestyle='--',label='Target 1/6')
    for axis,label in zip(axes,('E1 (2,000 validation windows)','ER (%) (32 validation episodes)')):
        axis.set(xlabel='Total optimizer updates',ylabel=label)
        axis.grid(alpha=.25)
        axis.legend(fontsize=8)
    fig.savefig(args.output/'validation_curves.png',dpi=180)
    plt.close(fig)
    trends={arm:{f'{start+1}-{stop}':float(np.median([r['e1'] for r in rows if start<r['step']<=stop]))
                 for start,stop in ((5000,10000),(15000,20000),(20000,25000),(25000,30000))}
            for arm,rows in curves.items()}
    audit={'status':'PASS','gpu_preflight_verified':True,'training_snapshots_verified':120,
           'pilot_prefix_and_continuation_verified':True,'metric_arrays_recomputed':True,
           'frozen_submission_unchanged':True,'candidates':evaluation['candidates'],
           'selection_e1_block_medians':trends,'diagnostics':groups,
           'note':'Artifact consistency and metric recomputation only; raw formal dataset files not rehashed here. No test access, training or inference.'}
    (args.output/'audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','output':str(args.output),'selection_e1_block_medians':trends},indent=2))


if __name__=='__main__':
    main()
