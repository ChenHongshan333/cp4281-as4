"""Audit downloaded matched-pilot artifacts and plot development curves.

Reads saved train/validation results only; does not access a dataset or train.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from rigid_sim.paths import PROJECT_ROOT


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check(condition,message):
    if not condition:
        raise ValueError(message)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    check(not args.output.exists(),'Use a fresh analysis directory.')
    comparison=read(args.run_dir/'comparison.json')
    torch.set_num_threads(1)
    results={}
    curves={}
    reference=None
    manifests=[]
    for name,summary in comparison['arms'].items():
        root=args.run_dir/name
        manifest=read(root/'run.json')
        manifests.append(manifest)
        check(summary==read(root/'summary.json'),name+': summary mismatch')
        check(not manifest['test_loaded'] and manifest['purpose']=='pilot',name+': scope mismatch')
        check(manifest['train_episodes_used']==90000 and manifest['steps']==5000,name+': training scope')
        for source,expected in manifest['source_sha256'].items():
            check(digest(PROJECT_ROOT/source)==expected,name+': source differs: '+source)
        initial=torch.load(root/'initial/model.pt',map_location='cpu',weights_only=True)
        tensors=hashlib.sha256()
        for key,value in initial['state_dict'].items():
            tensors.update(key.encode())
            tensors.update(value.numpy().tobytes())
        check(tensors.hexdigest()==manifest['initial_parameters_sha256'],name+': initial parameters')
        rows=[json.loads(line) for line in (root/'validation_checkpoints.jsonl').read_text().splitlines()]
        curves[name]=rows
        check([r['step'] for r in rows]==list(range(500,5001,500)),name+': missing checkpoint')
        for row in rows:
            check(digest(root/row['snapshot'])==row['weights_sha256'],name+': snapshot hash')
        selection=read(root/'checkpoint_selection.json')
        for kind,metric in (('best_e1','e1'),('best_er','er_percent')):
            chosen=min(rows,key=lambda row:row[metric])
            check(selection[kind]==chosen,name+': checkpoint selection')
            check(digest(root/kind/'model.pt')==chosen['weights_sha256'],name+': selected alias')
        check(digest(root/'best/model.pt')==summary['weights_sha256'],name+': best alias')
        check(digest(root/'latest/model.pt')==rows[-1]['weights_sha256'],name+': latest alias')
        check(summary['best_step']==selection['best_e1']['step'],name+': selected step')
        state=torch.load(root/'training_state.pt',map_location='cpu',weights_only=True)
        latest=torch.load(root/'latest/model.pt',map_location='cpu',weights_only=True)
        check(state['step']==5000,name+': optimizer step')
        check(all(torch.equal(value,latest['state_dict'][key])
                  for key,value in state['model_state'].items()),name+': optimizer/model state mismatch')
        generator=torch.Generator().manual_seed(manifest['seed']+1)
        stream=hashlib.sha256()
        for _ in range(manifest['steps']):
            draws=torch.randint(90000*296,(manifest['batch_size'],),generator=generator)
            pairs=torch.stack((draws//296,3+draws%296),dim=1)
            stream.update(pairs.numpy().tobytes())
        check(stream.hexdigest()==summary['training_pair_stream_sha256']==state['training_pair_stream_sha256'],
              name+': training draws')
        check(torch.equal(generator.get_state(),state['sampler_state']),name+': sampler state')
        with np.load(root/'evaluation/e1_windows.npz',allow_pickle=False) as saved:
            pairs=saved['windows'].copy()
            baseline=saved['baseline_errors_m'].copy()
            model=saved['model_errors_m'].copy()
        check(pairs.shape==(20000,2) and np.isfinite(model).all() and (model>=0).all(),name+': E1 arrays')
        check(np.all((pairs[:,0]>=0)&(pairs[:,0]<200)&(pairs[:,1]>=9)&(pairs[:,1]<=298)),name+': validation scope')
        if reference is None:
            reference=(pairs,baseline)
        else:
            check(np.array_equal(reference[0],pairs) and np.array_equal(reference[1],baseline),name+': evaluation pairs')
        e1=float(model.sum()/baseline.sum())
        with np.load(root/'evaluation/rollout_errors.npz',allow_pickle=False) as saved:
            errors=saved['frame_errors_m']
            check(errors.shape==(200,290) and np.isfinite(errors).all() and (errors>=0).all(),name+': rollout array')
            er=float(np.median(errors.mean(axis=1)/8*100))
        scores=read(root/'evaluation/scores.json')
        diagnostic=read(root/'evaluation/diagnostics.json')
        check(np.isclose(e1,summary['final_val_e1'],rtol=1e-12) and
              np.isclose(e1,scores['e1']['e1'],rtol=1e-12),name+': E1 recomputation')
        check(np.isclose(er,summary['final_val_er_percent'],rtol=1e-12) and
              np.isclose(er,scores['rollout']['er_percent'],rtol=1e-12) and
              np.isclose(er,diagnostic['rollout_overall']['er_percent'],rtol=1e-12),name+': ER recomputation')
        results[name]={'e1':e1,'er_percent':er,'selected_step':summary['best_step'],
                       'best_er_small_validation':selection['best_er'],
                       'one_frame_groups':diagnostic['one_frame'],
                       'rollout_by_scene':diagnostic['rollout_by_scene']}
    for key in ('seed','batch_size','lr','optimizer','loss','meta_sha256','split_shard_sha256','source_sha256'):
        check(all(m[key]==manifests[0][key] for m in manifests),'Unmatched setting: '+key)
    check(comparison['arms']['interaction_h2']['initial_parameters_sha256']==
          comparison['arms']['interaction_h4']['initial_parameters_sha256'],'H2/H4 initialization')
    check(digest(args.run_dir/'launch.sbatch')==digest(PROJECT_ROOT/'cluster/train_interaction_pilot.sbatch'),
          'Launch script differs')
    frozen=read(PROJECT_ROOT/'reports/part2/final_selection.json')
    for name,expected in frozen['bundle_sha256'].items():
        check(digest(PROJECT_ROOT/'submission'/name)==expected,'Frozen submission changed: '+name)
    args.output.mkdir(parents=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for name,rows in curves.items():
        for axis,metric in zip(axes,('e1','er_percent')):
            axis.plot([r['step'] for r in rows],[r[metric] for r in rows],marker='.',label=name)
    axes[0].axhline(1/6,color='gray',linestyle='--',label='E1 target 1/6')
    for axis,label in zip(axes,('E1: 2,000 validation windows','ER (%): 32 validation episodes')):
        axis.set(xlabel='Optimizer updates',ylabel=label)
        axis.grid(alpha=.25)
        axis.legend(fontsize=8)
    fig.savefig(args.output/'validation_curves.png',dpi=170)
    plt.close(fig)
    result={'status':'PASS','arms':results,'frozen_submission_unchanged':True,
            'note':'Downloaded artifact consistency and metric recomputation; no training, test access or inference rerun.'}
    (args.output/'audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','output':str(args.output),
                      'arms':{k:{f:v[f] for f in ('e1','er_percent','selected_step')} for k,v in results.items()}},indent=2))


if __name__=='__main__':
    main()
