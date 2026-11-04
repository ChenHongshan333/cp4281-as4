"""Verify a downloaded LR comparison and plot larger-sample snapshot scores.

The original comparison validator writes a JSON, so run it on a temporary D:
copy. Downloaded checkpoints and logs remain unchanged. No training or test use.
"""

import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch

from rigid_sim.paths import MATPLOTLIB_DIR, TEMP_DIR
from scripts.evaluate import sha256
from scripts.lr_ablation import compare
from learned_sim.training_control import learning_rate


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def verify_download(run_dir):
    TEMP_DIR.mkdir(exist_ok=True)
    rate_rounding={}
    with tempfile.TemporaryDirectory(prefix='lr_download_check_',dir=TEMP_DIR) as temporary:
        if not Path(temporary).resolve().is_relative_to(TEMP_DIR.resolve()):
            raise ValueError('Temporary verification copy must stay under the project temp directory.')
        copied=Path(temporary)/'run'
        shutil.copytree(run_dir,copied)
        # Python/libm cosine may differ by one last bit on Windows vs Linux.
        # Verify with a tight relative tolerance, then canonicalize ONLY the
        # temporary logs for the original validator's exact-float comparison.
        for mode in ('constant','cosine'):
            run=read(copied/mode/'train/run.json')
            path=copied/mode/'train/train_log.jsonl'
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            maximum=0.
            for row in rows:
                expected=learning_rate(row['step'],run['steps'],run['lr'],schedule=mode,
                                       minimum=run['min_lr'],decay_start=run['lr_decay_start'])
                actual=row['learning_rate']
                if not math.isclose(actual,expected,rel_tol=1e-12,abs_tol=0.):
                    raise ValueError('Learning-rate history differs beyond floating-point rounding.')
                maximum=max(maximum,abs(actual-expected))
                row['learning_rate']=expected
            rate_rounding[mode]=maximum
            path.write_text(''.join(json.dumps(row)+'\n' for row in rows),encoding='utf-8')
        with redirect_stdout(io.StringIO()):
            reproduced=compare(copied)
        if reproduced != read(run_dir/'comparison.json'):
            raise ValueError('Downloaded comparison cannot be reconstructed from its files.')
    initial_hashes={}
    for mode in ('constant','cosine'):
        run=read(run_dir/mode/'train/run.json')
        state=torch.load(run_dir/mode/'train/initial/model.pt',map_location='cpu',weights_only=True)['state_dict']
        digest=hashlib.sha256()
        for name,value in state.items():
            array=value.numpy()
            digest.update(name.encode('utf-8'))
            digest.update(str((array.dtype.str,array.shape)).encode('utf-8'))
            digest.update(array.tobytes())
        if digest.hexdigest()!=run['initial_parameters_sha256']:
            raise ValueError('Initial tensor digest differs from the manifest.')
        initial_hashes[mode]=digest.hexdigest()
    return {'status':'PASS','comparison_reconstructed':True,'all_snapshot_and_selected_hashes_verified':True,
            'cross_platform_lr_max_abs_difference':rate_rounding,'lr_relative_tolerance':1e-12,
            'initial_parameters_sha256':initial_hashes,'comparison_sha256':sha256(run_dir/'comparison.json'),
            'original_run_modified':False,'test_opened':False,
            'note':'Original comparison logic executed on a workspace-temp copy. LR logs were canonicalized only in that copy '
                   'after a tight rounding-tolerance check; original logs and all weights remained unchanged.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',required=True,type=Path)
    parser.add_argument('--analysis-dir',required=True,type=Path)
    args=parser.parse_args()
    if any((args.analysis_dir/name).exists() for name in ('diagnosis.json','learning_curves.png','error_groups.png')):
        parser.error('Analysis outputs already exist.')
    torch.set_num_threads(1)
    integrity=verify_download(args.run_dir)
    (args.analysis_dir/'integrity.json').write_text(json.dumps(integrity,indent=2)+'\n',encoding='utf-8')
    sweeps={mode:read(args.analysis_dir/f'{mode}_sweep/sweep.json') for mode in ('constant','cosine')}
    provenance={mode:read(args.analysis_dir/f'{mode}_provenance.json') for mode in ('constant','cosine')}
    if any(p['status']!='PASS' for p in provenance.values()):
        raise ValueError('Both source/data provenance checks must pass.')
    if sweeps['constant']['pair_sha256']!=sweeps['cosine']['pair_sha256']:
        raise ValueError('Snapshot sweep samples differ.')
    logs={mode:[json.loads(line) for line in (args.run_dir/mode/'train/train_log.jsonl').read_text().splitlines()]
          for mode in ('constant','cosine')}
    base=args.run_dir/'constant/eval/best_e1'
    scores,diag=read(base/'scores.json'),read(base/'diagnostics.json')
    total=scores['e1']['model_total_scene_error_m']
    motion=diag['one_frame']['by_motion']
    shares={k:g['windows']*g['model_mean_error_mm']/1000/total for k,g in motion.items()}
    with np.load(base/'e1_windows.npz') as z:
        errors,baseline=z['model_errors_m'],z['baseline_errors_m']
        top=max(1,int(np.ceil(len(errors)*.01)))
        top_share=float(np.sort(errors)[-top:].sum()/errors.sum())
        only_easy_fixed=float((errors.sum()-errors[baseline<=.0001].sum())/baseline.sum())
    result={'status':'complete','snapshots':sum(len(s['checkpoints']) for s in sweeps.values()),
            'snapshot_best':{m:s['best_e1'] for m,s in sweeps.items()},
            'snapshots_below_one_third':sum(s['checkpoints_below_one_third'] for s in sweeps.values()),
            'fixed_val_scope':{'windows':sweeps['constant']['windows'],'episodes':sweeps['constant']['episodes']},
            'constant_best_error_groups':motion,'constant_best_error_sum_shares':shares,
            'constant_best_mean_error_mm':scores['e1']['model_mean_scene_error_m']*1000,
            'mean_error_mm_at_one_third':scores['e1']['baseline_mean_scene_error_m']*1000/3,
            'top_one_percent_window_error_share':top_share,
            'e1_if_baseline_accurate_subset_were_perfect':only_easy_fixed,
            'training_loss_first_last_1000':{m:{'first':float(np.mean([r['loss_cm2'] for r in rows[:1000]])),
                                                     'last':float(np.mean([r['loss_cm2'] for r in rows[-1000:]]))}
                                               for m,rows in logs.items()},
            'note':'Reused validation-prefix diagnosis. No new training, test evaluation or automatic promotion.'}
    (args.analysis_dir/'diagnosis.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    os.environ['MPLCONFIGDIR']=str(MATPLOTLIB_DIR)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for mode,color in (('constant','#697586'),('cosine','#287f88')):
        rows=logs[mode]; checkpoints=sweeps[mode]['checkpoints']
        axes[0,0].plot([r['step'] for r in rows],[r['learning_rate'] for r in rows],color=color,label=mode)
        axes[0,1].plot([r['step'] for r in checkpoints],[r['e1'] for r in checkpoints],marker='o',ms=3,color=color,label=mode)
        loss=np.array([r['loss_cm2'] for r in rows]); n=500
        axes[1,0].plot(np.arange(n,len(loss)+1),np.convolve(loss,np.ones(n)/n,mode='valid'),color=color,label=mode)
        selected=[r for r in rows if 'val_er_percent' in r]
        axes[1,1].plot([r['step'] for r in selected],[r['val_er_percent'] for r in selected],marker='o',ms=3,color=color,label=mode)
    axes[0,0].set(title='Learning-rate policies',ylabel='Learning rate')
    axes[0,1].set(title='E1: same 20,000 val windows',ylabel='Error ratio')
    axes[0,1].axhline(1/3,color='black',ls=':',lw=1,label='1/3 threshold')
    axes[1,0].set(title='Training loss: rolling 500-update mean',ylabel='Squared-particle loss (cm²)')
    axes[1,1].set(title='Selection ER: 32 val episodes',ylabel='Arena width (%)')
    for axis in axes.flat:
        axis.set_xlabel('Optimizer updates');axis.grid(alpha=.2);axis.legend(fontsize=8)
    fig.suptitle('LR comparison 1067140: training and reused-validation diagnostics',fontsize=12)
    fig.savefig(args.analysis_dir/'learning_curves.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
    kinds=list(diag['one_frame']['by_scene'])
    axes[0].bar(kinds,[diag['one_frame']['by_scene'][k]['e1'] for k in kinds],color='#287f88')
    axes[0].axhline(1/3,color='black',ls=':',lw=1)
    axes[0].set(title='Constant step 10,000: scene E1',ylabel='Error ratio')
    axes[0].tick_params(axis='x',labelrotation=30,labelsize=8)
    axes[1].bar(list(motion),[g['model_mean_error_mm'] for g in motion.values()],color=('#697586','#287f88'))
    axes[1].set(title='True-history window motion groups',ylabel='Mean scene particle error (mm)')
    for axis in axes:axis.grid(axis='y',alpha=.2)
    fig.savefig(args.analysis_dir/'error_groups.png',dpi=160);plt.close(fig)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
