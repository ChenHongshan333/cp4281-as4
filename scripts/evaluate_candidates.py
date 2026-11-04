"""Score saved E1/ER/latest candidates, optionally verifying a shorter prefix.

Runs validation only, without editing checkpoints, resuming optimization or
choosing submission defaults. Identical-file candidates share an evaluation.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rigid_sim.paths import PROJECT_ROOT
from scripts.contact_ablation import run_child
from scripts.evaluate import sha256
from scripts.lr_ablation import state_equal


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def verify_prefix(run_dir, reference_dir):
    run, reference = [read(path/'run.json') for path in (run_dir, reference_dir)]
    common = ('seed','history','root','train_episodes_loaded','train_episodes_used','val_episodes_used',
              'batch_size','lr','lr_schedule','min_lr','lr_decay_start','validate_every','val_windows',
              'rollout_every','rollout_episodes','model','optimizer','loss','device','train_through_correction',
              'inference_settings','initial_parameters_sha256','meta_sha256','split_shard_sha256','source_sha256')
    if any(run[key] != reference[key] for key in common):
        raise ValueError('Longer-run settings differ beyond the update budget.')
    if run['lr_schedule'] != 'constant' or run['steps'] <= reference['steps']:
        raise ValueError('Prefix comparison requires a longer constant-LR run.')
    if not state_equal(run_dir/'initial/model.pt',reference_dir/'initial/model.pt'):
        raise ValueError('Longer-run initialization does not match the reference.')
    step = reference['steps']
    snapshot = f'checkpoints/step_{step:06d}/model.pt'
    if not state_equal(run_dir/snapshot,reference_dir/snapshot):
        raise ValueError(f'Parameters do not reproduce the reference at step {step}.')
    return {'status':'PASS','reference_dir':str(reference_dir.resolve()),'common_fields':list(common),
            'initial_tensors_equal':True,'prefix_step':step,'prefix_tensors_equal':True,
            'new_steps':run['steps'],'reference_steps':reference['steps']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',required=True,type=Path)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--reference-train-dir',type=Path)
    parser.add_argument('--reference-eval-dir',type=Path)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--windows',type=int,default=20000)
    parser.add_argument('--episodes',type=int,default=200)
    parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--seed',type=int,default=4281)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(args.root.resolve()):
        parser.error('Choose a fresh evaluation directory outside the dataset.')
    if min(args.windows,args.episodes) < 1 or not 1 <= args.batch_size <= 256:
        parser.error('Use valid evaluation counts and batch size 1..256.')
    torch.set_num_threads(1)
    run, summary = [read(args.run_dir/name) for name in ('run.json','summary.json')]
    if summary['status'] != 'complete' or run['test_loaded']:
        parser.error('Expected a completed train/val-only run.')
    if sha256(args.root/'meta.json') != run['meta_sha256']:
        parser.error('Evaluation metadata differs from training.')
    for path in sorted((args.root/'val').glob('shard_*.npz')):
        if run['split_shard_sha256']['val'].get(path.name) != sha256(path):
            parser.error('Evaluation validation shard differs from training.')
    prefix = verify_prefix(args.run_dir,args.reference_train_dir) if args.reference_train_dir else None
    if prefix:
        print(json.dumps({'prefix_check':prefix}),flush=True)
    args.output.mkdir(parents=True)
    if prefix:
        (args.output/'reference_check.json').write_text(json.dumps(prefix,indent=2)+'\n',encoding='utf-8')
    mapping,by_digest,candidates = {},{},{}
    common_pairs,common_baseline,common_scope = None,None,None
    for stage in ('best_e1','best_er','latest'):
        path = args.run_dir/stage/'model.pt'
        digest = sha256(path)
        checkpoint = torch.load(path,map_location='cpu',weights_only=True)
        if digest not in by_digest:
            relative = f'eval/{stage}'
            run_child(['scripts.evaluate','--root',str(args.root.resolve()),'--split','val',
                       '--weights-dir',str(path.parent.resolve()),'--device',args.device,
                       '--windows',str(args.windows),'--max-episodes',str(args.episodes),
                       '--batch-size',str(args.batch_size),'--seed',str(args.seed),'--diagnostics',
                       '--output',str((args.output/relative).resolve())],args.output/f'{stage}_stdout.log')
            by_digest[digest] = relative
        relative = by_digest[digest]
        mapping[stage] = relative
        score = read(args.output/relative/'scores.json')
        diag = read(args.output/relative/'diagnostics.json')
        scope = {key:score[key] for key in ('root','split','history','device','seed','meta_sha256','shard_sha256',
                                           'position_correction','attachment_tolerance_m','source_sha256')}
        if (score['weights_sha256'] != digest or score['position_correction_override'] is not None
                or score['attachment_tolerance_override_mm'] is not None):
            raise ValueError('Evaluation did not use the saved candidate unchanged.')
        with np.load(args.output/relative/'e1_windows.npz') as saved:
            pairs, baseline = saved['windows'].copy(),saved['baseline_errors_m'].copy()
        if common_pairs is None:
            common_pairs,common_baseline,common_scope = pairs,baseline,scope
        elif scope != common_scope or not np.array_equal(pairs,common_pairs) or not np.array_equal(baseline,common_baseline):
            raise ValueError('Candidate evaluation scopes differ.')
        candidates[stage] = {'step':checkpoint['training']['optimizer_steps'],'e1':score['e1']['e1'],
                             'er_percent':score['rollout']['er_percent'],'e1_below_one_third':score['e1']['e1'] < 1/3,
                             'ground_fraction_above_2cm':diag['rollout_overall']['pred_mean_fraction_ground_penetration_above_2cm'],
                             'weights_sha256':digest,'evaluation_directory':relative}
    reference = None
    if args.reference_eval_dir:
        saved = read(args.reference_eval_dir/'scores.json')
        if (saved['split'] != 'val' or saved['meta_sha256'] != run['meta_sha256']
                or saved['e1']['windows'] != args.windows or saved['rollout']['episodes'] != args.episodes
                or saved['seed'] != args.seed or saved['history'] != run['history']
                or saved['position_correction'] != common_scope['position_correction']
                or saved['attachment_tolerance_m'] != common_scope['attachment_tolerance_m']):
            raise ValueError('Reference evaluation scope differs.')
        with np.load(args.reference_eval_dir/'e1_windows.npz') as saved_errors:
            if not np.array_equal(common_pairs,saved_errors['windows']):
                raise ValueError('Reference window identities differ.')
            np.testing.assert_allclose(common_baseline,saved_errors['baseline_errors_m'],rtol=1e-10,atol=1e-12)
        reference = {'e1':saved['e1']['e1'],'er_percent':saved['rollout']['er_percent'],
                     'weights_sha256':saved['weights_sha256'],
                     'best_e1_candidate_delta':candidates['best_e1']['e1']-saved['e1']['e1'],
                     'best_e1_candidate_er_delta_percentage_points':candidates['best_e1']['er_percent']-saved['rollout']['er_percent']}
    result = {'status':'complete','windows':args.windows,'episodes':args.episodes,'seed':args.seed,
              'prefix_check':prefix,'candidates':candidates,'evaluation_mapping':mapping,'reference_evaluation':reference,
              'source_sha256':{'scripts/evaluate_candidates.py':sha256(PROJECT_ROOT/'scripts/evaluate_candidates.py')},
              'note':'Same-scope validation of selected candidates only, not all retained snapshots. No test data or default promotion.'}
    launch = args.run_dir.parent/'launch.sbatch'
    if launch.exists():
        result['launch_script_sha256'] = sha256(launch)
    (args.output/'candidate_scores.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    main()
