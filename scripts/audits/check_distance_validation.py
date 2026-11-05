"""Audit saved broad-validation artifacts; no dataset loading or inference."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np

from learned_sim.evaluation import sample_windows
from rigid_sim.paths import PROJECT_ROOT
from scripts.audits.check_interaction_pilot import check,digest,read


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--loss-run',type=Path,required=True)
    parser.add_argument('--reference-run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    check(not args.output.exists(),'Use a fresh audit output.')
    result=read(args.run_dir/'comparison.json')
    protocol=read(args.run_dir/'protocol.json')
    plan=read(PROJECT_ROOT/'reports/part2/distance_validation_plan.json')
    check(result['status']=='complete' and not result['smoke'] and result['protocol']==protocol,'Incomplete/mismatched comparison')
    check((protocol['split'],protocol['episode_start'],protocol['episode_stop_exclusive'],protocol['windows'],
           protocol['seed'],protocol['batch_size'],protocol['history'])==('val',200,5000,100000,4281,128,4),'Wrong validation scope')
    check(protocol['training_updates']==0 and not protocol['test_loaded'],'Unexpected training/test scope')
    check(digest(args.run_dir/'candidate_plan.json')==digest(PROJECT_ROOT/'reports/part2/distance_validation_plan.json')==protocol['plan_sha256'],
          'Fixed plan differs')
    check(digest(args.loss_run/'comparison.json')==plan['source_comparison_sha256'] and
          digest(args.reference_run/'comparison.json')==plan['reference_comparison_sha256'],'Source comparison differs')
    training=read(args.loss_run/'training/distance/run.json')
    check(protocol['meta_sha256']==training['meta_sha256'] and
          protocol['val_shard_sha256']==training['split_shard_sha256']['val'],'Data provenance differs')
    for name,expected in protocol['source_sha256'].items():
        check(digest(PROJECT_ROOT/name)==expected,'Source implementation differs: '+name)
    planned=plan['candidates']+[plan['reference']]
    check(protocol['candidates']==planned and set(result['candidates'])=={r['name'] for r in planned},'Candidate set differs')
    logtext=(args.run_dir.parent/(args.run_dir.name+'.log')).read_text(encoding='utf-8')
    starts=list(re.finditer(r'(?m)^\{\n  "status": "complete",\n  "smoke": false,',logtext))
    check(bool(starts),'Final terminal summary missing')
    logged,_=json.JSONDecoder().raw_decode(logtext[starts[-1].start():])
    check((logged['episode_start'],logged['episodes'],logged['windows'])==(200,4800,100000),'Terminal scope differs')
    check(logged['elapsed_seconds']==result['elapsed_seconds'] and Path(logged['output']).name==args.run_dir.name,'Terminal run differs')
    expected_pairs=sample_windows(4800,100000,4281)
    global_pairs=expected_pairs+np.array([200,0])
    expected_ids=np.arange(200,5000)
    check(hashlib.sha256(global_pairs.tobytes()).hexdigest()==result['global_pair_sha256'],'Global pair hash differs')
    baseline=None
    diagnostics={}
    episode_scores={}
    window_errors={}
    mean_curves={}
    for row in planned:
        name=row['name'];directory=args.run_dir/name
        original=(args.reference_run if name.startswith('mse_reference') else args.loss_run)/row['relative_weights']
        check(digest(directory/'weights/model.pt')==digest(original)==row['weights_sha256'],'Weight copy/source differs')
        score=read(directory/'scores.json')
        check(score==result['candidates'][name],'Score/comparison mismatch')
        check(score['step']==row['step'] and score['weights_sha256']==row['weights_sha256'],'Score/plan mismatch')
        check((score['episode_start'],score['episode_stop_exclusive'])==(200,5000),'Candidate scope differs')
        check(score['position_correction']==training['inference_settings']['position_correction'] and
              score['attachment_tolerance_m']==training['inference_settings']['attachment_tolerance_m'],'Inference settings differ')
        with np.load(directory/'e1_windows.npz',allow_pickle=False) as z:
            pairs,gpairs,base,model=[z[k].copy() for k in ('windows','global_windows','baseline_errors_m','model_errors_m')]
        check(np.array_equal(pairs,expected_pairs) and np.array_equal(gpairs,global_pairs),'Local/global windows differ')
        check(model.shape==base.shape==(100000,) and np.isfinite(model).all() and (model>=0).all()
              and np.isfinite(base).all() and (base>=0).all(),'Invalid one-frame errors')
        if baseline is None:baseline=base
        else:check(np.array_equal(baseline,base),'Candidate baseline arrays differ')
        e1=float(model.sum()/base.sum())
        check(np.isclose(e1,score['e1']['e1'],rtol=1e-12),'Recomputed E1 differs')
        check(score['e1']['windows']==100000 and score['e1']['episodes_available']==4800,'E1 count differs')
        check(score['e1_below_one_sixth']==(e1<1/6),'Threshold flag differs')
        window_errors[name]=model
        with np.load(directory/'rollout_errors.npz',allow_pickle=False) as z:
            errors=z['frame_errors_m'].copy()
            check(errors.shape==(4800,290) and np.isfinite(errors).all() and (errors>=0).all(),'Invalid rollout array')
            check(np.array_equal(z['global_episode_ids'],expected_ids) and np.array_equal(z['frames'],np.arange(10,300)),
                  'Rollout IDs/frames differ')
            percentages=errors.mean(axis=1)*100/8
            check(np.allclose(z['episode_scores_percent'],percentages,rtol=1e-12),'Episode ER differs')
            check(np.allclose(z['mean_error_m'],errors.mean(axis=0),rtol=1e-12)
                  and np.allclose(z['median_error_m'],np.median(errors,axis=0),rtol=1e-12),'Rollout curves differ')
        er=float(np.median(percentages))
        check(np.isclose(er,score['rollout']['er_percent'],rtol=1e-12),'Recomputed ER differs')
        check((score['rollout']['episodes'],score['rollout']['steps_per_episode'],score['rollout']['start_frame'],
               score['rollout']['last_frame'])==(4800,290,10,299),'Rollout count/range differs')
        entries=read(directory/'diagnostic_episodes.json')
        check([r['episode'] for r in entries]==list(range(4800)) and
              [r['global_episode'] for r in entries]==expected_ids.tolist(),'Diagnostic episode mapping differs')
        check(np.allclose([r['er_percent'] for r in entries],percentages,rtol=1e-12),'Diagnostic episode scores differ')
        diag=read(directory/'diagnostics.json')
        check(np.isclose(diag['rollout_overall']['er_percent'],er,rtol=1e-12),'Grouped ER differs')
        expected_summary={'step':row['step'],'e1':e1,'er_percent':er,'e1_below_one_sixth':e1<1/6,
                          'weights_sha256':row['weights_sha256']}
        check(logged['candidates'][name]==expected_summary,'Terminal candidate score differs')
        diagnostics[name]=diag;episode_scores[name]=percentages;mean_curves[name]=errors.mean(axis=0)
    check(digest(args.run_dir/'launch.sbatch')==digest(PROJECT_ROOT/'cluster/validate_distance_candidates.sbatch'),'Launch source differs')
    for name,expected in read(PROJECT_ROOT/'reports/part2/final_selection.json')['bundle_sha256'].items():
        check(digest(PROJECT_ROOT/'submission'/name)==expected,'Frozen submission changed')
    # Paired episode resampling preserves within-episode correlation of the
    # fixed 100k windows. This is descriptive uncertainty on this dev sample.
    first,second='distance_42000','distance_47500'
    sums={name:np.bincount(expected_pairs[:,0],weights=window_errors[name],minlength=4800)
          for name in (first,second)}
    base_sums=np.bincount(expected_pairs[:,0],weights=baseline,minlength=4800)
    rng=np.random.default_rng(4281)
    e1_diffs,er_diffs,e1_candidate=[],[],[]
    for _ in range(10):
        indices=rng.integers(0,4800,size=(100,4800))
        denom=base_sums[indices].sum(axis=1)
        e1_candidate.extend(sums[second][indices].sum(axis=1)/denom)
        e1_diffs.extend((sums[second][indices].sum(axis=1)-sums[first][indices].sum(axis=1))/denom)
        er_diffs.extend(np.median(episode_scores[second][indices],axis=1)-np.median(episode_scores[first][indices],axis=1))
    bootstrap={'method':'Paired episode bootstrap conditional on saved validation windows',
               'repetitions':1000,'seed':4281,'difference':'step47500 minus step42000',
               'e1_difference_interval_95':np.quantile(e1_diffs,[.025,.975]).tolist(),
               'er_percentage_point_difference_interval_95':np.quantile(er_diffs,[.025,.975]).tolist(),
               'step47500_e1_interval_95':np.quantile(e1_candidate,[.025,.975]).tolist(),
               'note':'Exploratory development-sample intervals; not equivalence proof or hidden-test uncertainty.'}
    args.output.mkdir(parents=True)
    os.environ.setdefault('MPLCONFIGDIR',str(PROJECT_ROOT/'.tmp/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for row in planned:
        name=row['name'];score=result['candidates'][name]
        axes[0].scatter(score['e1']['e1'],score['rollout']['er_percent'])
        axes[0].annotate(str(row['step']), (score['e1']['e1'],score['rollout']['er_percent']),
                         xytext=(4,5 if row['step']!=42000 else -13),textcoords='offset points',fontsize=8)
    axes[0].axvline(1/6,color='gray',linestyle='--',label='E1 target 1/6')
    axes[0].set(xlabel='E1 (100,000 windows)',ylabel='ER (%) (4,800 episodes)')
    axes[0].margins(x=.10,y=.12)
    axes[0].legend(fontsize=8)
    for name in ('distance_42000','distance_47500','distance_50000','mse_reference_38500'):
        axes[1].plot(np.arange(10,300)/60,mean_curves[name],label=name)
    axes[1].set(xlabel='Episode time (s)',ylabel='Mean scene error (m)')
    axes[1].legend(fontsize=8)
    for axis in axes:axis.grid(alpha=.25)
    fig.savefig(args.output/'candidate_comparison.png',dpi=180);plt.close(fig)
    audit={'status':'PASS','formal_scope_verified':True,'fixed_plan_and_sources_verified':True,
           'global_ids_and_sampling_verified':True,'metric_arrays_recomputed':True,
           'weight_copies_match_sources':True,'frozen_submission_unchanged':True,
           'paired_episode_bootstrap':bootstrap,'candidates':result['candidates'],'diagnostics':diagnostics,
           'recommended_interface_candidate':'distance_47500','selection_status':'advisory_pending_interface',
           'note':'Artifact consistency and saved-array recomputation; no raw dataset rehash, inference or test access.'}
    (args.output/'audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','output':str(args.output),'recommended_interface_candidate':'distance_47500',
                      'paired_episode_bootstrap':bootstrap},indent=2))


if __name__=='__main__':
    main()
