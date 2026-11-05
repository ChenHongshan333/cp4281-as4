"""Audit saved H4 interaction final own-test results and render report figures; no inference."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import zipfile

import numpy as np

from learned_sim.evaluation import sample_windows
from learned_sim.metrics import one_frame_ratio,rollout_scores
from rigid_sim.paths import PROJECT_ROOT,MATPLOTLIB_DIR
from scripts.evaluate import sha256
from scripts.freeze_interaction_submission import verify_bundle
from scripts.final_test_interaction import verify_evaluator


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def audit(run_dir,selection_path,archive_path,log):
    result,intent,score = [read(run_dir/name) for name in ('result.json','intent.json','evaluation/scores.json')]
    selection=read(selection_path)
    if result['status']!='complete' or result['purpose']!='final_own_test' or result['split']!='test':
        raise ValueError('Expected completed final own-test evaluation.')
    if sha256(selection_path)!=result['selection_sha256'] or sha256(run_dir/'final_selection.json')!=result['selection_sha256']:
        raise ValueError('Pre-test selection differs.')
    verify_bundle(PROJECT_ROOT/'outputs/part2_submission/interaction_h4_47500/submission',selection)
    verify_evaluator(selection)
    if intent['source_sha256'] != selection['evaluator_sha256']:
        raise ValueError('Evaluator intent differs from the pre-test freeze.')
    if score['predictor'] != 'frozen_standalone_bundle' or score['inference_bundle_sha256'] != selection['bundle_sha256']:
        raise ValueError('Evaluation did not use the actual frozen bundle.')
    verify_bundle(run_dir/'submission',selection)
    if not intent['frozen_before_test'] or intent['selection_sha256']!=result['selection_sha256']:
        raise ValueError('Pre-test intent differs.')
    if score['status']!='complete' or score['split']!='test' or score['partial_evaluation']:
        raise ValueError('Incomplete test evaluation.')
    if (score['metadata_split_episodes'],score['e1']['episodes_available'],
            score['rollout']['start_frame'],score['rollout']['last_frame'],
            score['rollout']['steps_per_episode']) != (5000,5000,10,299,290):
        raise ValueError('Test metadata or rollout frame scope differs.')
    if intent['purpose'] != 'final_own_test' or intent['device'] != score['device']:
        raise ValueError('Evaluation intent differs.')
    if (score['dataset_episodes_loaded'],score['e1']['windows'],score['rollout']['episodes'],score['history'])!=(5000,20000,5000,4):
        raise ValueError('Test scope differs from the frozen protocol.')
    if (score['meta_sha256']!=selection['meta_sha256'] or score['weights_sha256']!=selection['weights_sha256']
            or score['position_correction']!='attachments' or score['attachment_tolerance_m']!=0.005
            or score['position_correction_override'] is not None or score['attachment_tolerance_override_mm'] is not None):
        raise ValueError('Test model/settings differ.')
    if score['shard_sha256']!=intent['test_shard_sha256'] or len(score['shard_sha256'])!=5:
        raise ValueError('Recorded pre/post-test shard hashes differ.')
    with zipfile.ZipFile(archive_path) as archive:
        for group in (score['source_sha256'],intent['source_sha256']):
            for name,digest in group.items():
                if sha256(PROJECT_ROOT/name)!=digest or hashlib.sha256(archive.read(name)).hexdigest()!=digest:
                    raise ValueError(f'Source differs: {name}')
        if archive.read('reports/part2/final_selection_interaction.json')!=(run_dir/'final_selection.json').read_bytes():
            raise ValueError('Selection differs from the pre-test source archive.')
        if archive.read('cluster/final_test_interaction.sbatch')!=(run_dir/'launch.sbatch').read_bytes():
            raise ValueError('Launch script differs.')
    text=log.read_text(encoding='utf-8')
    if json.loads(text[text.rfind('\n{\n')+1:])!=result:
        raise ValueError('Final terminal JSON differs from result file.')
    with np.load(run_dir/'evaluation/e1_windows.npz') as saved:
        pairs,model,baseline=[saved[key].copy() for key in ('windows','model_errors_m','baseline_errors_m')]
    if score['seed']!=selection['test_protocol']['seed'] or not np.array_equal(pairs,sample_windows(5000,20000,score['seed'])):
        raise ValueError('Test sample pairs differ.')
    e1=one_frame_ratio(model,baseline)
    np.testing.assert_allclose([e1,model.sum(),baseline.sum(),model.mean(),baseline.mean()],
                              [score['e1']['e1'],score['e1']['model_total_scene_error_m'],score['e1']['baseline_total_scene_error_m'],
                               score['e1']['model_mean_scene_error_m'],score['e1']['baseline_mean_scene_error_m']],rtol=1e-12)
    with np.load(run_dir/'evaluation/rollout_errors.npz') as saved:
        errors=saved['frame_errors_m'].copy()
        if errors.shape!=(5000,290):
            raise ValueError('Incomplete rollout error array.')
        curves=rollout_scores(errors)
        for key,value in curves.items():
            np.testing.assert_allclose(saved[key],value,rtol=1e-12)
    np.testing.assert_allclose([e1,curves['er_percent']],[result['e1'],result['er_percent']],rtol=1e-12)
    np.testing.assert_allclose(curves['er_percent'],score['rollout']['er_percent'],rtol=1e-12)
    csv_values=np.loadtxt(run_dir/'evaluation/rollout_curve.csv',delimiter=',',skiprows=1)
    np.testing.assert_allclose(csv_values,np.column_stack([curves[k] for k in ('frames','time_seconds','mean_error_m','median_error_m')]),rtol=1e-12)
    rows=read(run_dir/'evaluation/diagnostic_episodes.json')
    diagnostic=read(run_dir/'evaluation/diagnostics.json')
    if [r['episode'] for r in rows]!=list(range(5000)):
        raise ValueError('Diagnostic episode IDs differ.')
    np.testing.assert_allclose([r['er_percent'] for r in rows],curves['episode_scores_percent'],rtol=1e-12)
    np.testing.assert_allclose([r['final_scene_error_m'] for r in rows],errors[:,-1],rtol=1e-12)
    kinds=np.array([r['scene_type'] for r in rows])
    for kind,group in diagnostic['one_frame']['by_scene'].items():
        subset=kinds[pairs[:,0]]==kind
        if int(subset.sum()) != group['windows']:
            raise ValueError('Grouped window count differs.')
        np.testing.assert_allclose(one_frame_ratio(model[subset],baseline[subset]),group['e1'],rtol=1e-12)
    for kind,group in diagnostic['rollout_by_scene'].items():
        np.testing.assert_allclose(rollout_scores(errors[kinds==kind])['er_percent'],group['er_percent'],rtol=1e-12)
    ground=float(np.mean([r['pred_fraction_ground_penetration_m_above_2cm'] for r in rows]))
    np.testing.assert_allclose(ground,diagnostic['rollout_overall']['pred_mean_fraction_ground_penetration_above_2cm'],rtol=1e-12)
    for kind,example in diagnostic['examples'].items():
        with np.load(run_dir/f'evaluation/example_{kind}.npz') as saved:
            np.testing.assert_allclose(saved['errors_m'],errors[example['episode']],rtol=1e-12)
    old_path=PROJECT_ROOT/'reports/part2/final_selection.json'
    if sha256(old_path) != '467d18b1fb063fbbe0689d108f110f854af427365ed2fd5de9c889244158aeac':
        raise ValueError('Original MLP selection changed.')
    for name,digest in read(old_path)['bundle_sha256'].items():
        if sha256(PROJECT_ROOT/'submission'/name) != digest:
            raise ValueError('Original MLP submission changed.')
    checked={'status':'PASS','purpose':'final_own_test','split':'test','e1':e1,'er_percent':curves['er_percent'],
             'weights_sha256':selection['weights_sha256'],'selection_sha256':result['selection_sha256'],
             'e1_windows':20000,'rollout_episodes':5000,'pair_sha256':hashlib.sha256(pairs.tobytes()).hexdigest(),
             'mean_one_frame_error_mm':float(model.mean()*1000),'baseline_mean_error_mm':float(baseline.mean()*1000),
             'e1_margin_below_one_third':1/3-e1,'e1_margin_below_one_sixth':1/6-e1,
             'e1_relative_margin_below_one_sixth':1-6*e1,'ground_fraction_above_2cm':ground,
             'mean_final_frame_error_m':float(errors[:,-1].mean()),'median_final_frame_error_m':float(np.median(errors[:,-1])),
             'one_frame_by_scene':diagnostic['one_frame']['by_scene'],'rollout_by_scene':diagnostic['rollout_by_scene'],
             'test_shard_hashes_match_intent':True,'source_archive_and_log_verified':True,'model_or_settings_changed':False,
             'original_mlp_submission_unchanged':True,
             'source_archive_sha256':sha256(archive_path),'terminal_log_sha256':sha256(log),
             'raw_test_shards_reopened':False,
             'note':'Recomputed from saved error arrays; raw cluster test shards not downloaded or independently rehashed locally. Own-test score, not hidden-grader score.'}
    return checked,curves


def figures(report,curves,output):
    os.environ['MPLCONFIGDIR']=str(MATPLOTLIB_DIR)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output.mkdir(parents=True)
    fig,axis=plt.subplots(figsize=(6.4,3.4),layout='constrained')
    axis.plot(curves['time_seconds'],curves['mean_error_m'],label='Mean across episodes',color='#276997')
    axis.plot(curves['time_seconds'],curves['median_error_m'],label='Median across episodes',color='#bf7028')
    axis.set(xlabel='Episode time (s)',ylabel='Scene particle error (m)',xlim=(0,5),ylim=(0,None),
             title='Own test: 5,000 autoregressive rollouts')
    axis.grid(alpha=.2)
    axis.legend(fontsize=9)
    for suffix in ('png','pdf'):
        fig.savefig(output/f'rollout_error.{suffix}',dpi=200)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    kinds=list(report['one_frame_by_scene'])
    axes[0].bar(kinds,[report['one_frame_by_scene'][k]['e1'] for k in kinds],color='#276997')
    axes[0].axhline(1/6,color='black',ls=':',label='1/6 threshold')
    axes[0].set(title='Own-test E1 by scene',ylabel='Error ratio')
    axes[0].legend(fontsize=8)
    axes[1].bar(kinds,[report['rollout_by_scene'][k]['er_percent'] for k in kinds],color='#bf7028')
    axes[1].set(title='Own-test rollout ER by scene',ylabel='Arena width (%)')
    for axis in axes:
        axis.tick_params(axis='x',labelrotation=35,labelsize=8)
        axis.grid(axis='y',alpha=.2)
    for suffix in ('png','pdf'):
        fig.savefig(output/f'test_by_scene.{suffix}',dpi=200)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',required=True,type=Path)
    parser.add_argument('--selection',required=True,type=Path)
    parser.add_argument('--source-archive',required=True,type=Path)
    parser.add_argument('--log',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--figures',required=True,type=Path)
    args=parser.parse_args()
    if args.output.exists() or args.figures.exists():
        parser.error('Choose fresh analysis and figure directories.')
    checked,curves=audit(args.run_dir,args.selection,args.source_archive,args.log)
    args.output.mkdir(parents=True)
    (args.output/'integrity.json').write_text(json.dumps(checked,indent=2)+'\n',encoding='utf-8')
    figures(checked,curves,args.figures)
    summary=f'''# Frozen H4 interaction model: own-test results

The saved-error audit passed. E1 is {checked['e1']:.8f} on 20,000 sampled windows; ER is {checked['er_percent']:.8f}% across 5,000 complete rollouts. The tested weight hash matches the model frozen before test access. Local and cluster submission copies, the pre-test selection, archived sources, terminal log, raw error arrays, grouped metrics and CSV curves agree.

Mean one-frame error is {checked['mean_one_frame_error_mm']:.5f} mm, versus {checked['baseline_mean_error_mm']:.5f} mm for the assignment baseline. E1 is below 1/6 by {checked['e1_margin_below_one_sixth']:.8f}. This own-test result does not establish hidden-grader points.

Long rollouts remain imperfect: mean scene particle error at the final frame is {checked['mean_final_frame_error_m']:.4f} m and median final-frame error is {checked['median_final_frame_error_m']:.4f} m. The mean per-episode fraction of frames with ground penetration above 2 cm is {100*checked['ground_fraction_above_2cm']:.2f}%. Ground diagnosis measures the y=0 floor, not all contacts. The report curve shows per-frame mean and median errors; ER uses the median of per-episode time means.

Figures are saved as PNG and vector PDF. No raw test shards were downloaded or reopened; their recorded pre/post-test hashes match but were not independently rehashed locally. No inference, training or model reselection occurred during analysis. Keep the frozen model and report its test result unchanged. The original MLP root bundle remains retained separately. Updating the English Part 2 report for the H4 model remains a separate writing task.
'''
    (args.output/'analysis.md').write_text(summary,encoding='utf-8')
    print(json.dumps({k:checked[k] for k in ('status','e1','er_percent','mean_one_frame_error_mm','ground_fraction_above_2cm')},indent=2))


if __name__=='__main__':
    main()
