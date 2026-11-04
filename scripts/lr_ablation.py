"""Matched constant/cosine learning-rate experiment on own train/val data.

Primary comparison uses the same best-E1 selection rule in both arms. Also
score best observed small-sample ER and latest weights, reusing identical-file
evaluations. Retain every validation snapshot. No test data or default changes.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from learned_sim.training_control import learning_rate
from rigid_sim.paths import TEMP_DIR
from scripts.contact_ablation import run_child
from scripts.evaluate import sha256


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def state_equal(a, b):
    a, b = [torch.load(p, map_location='cpu', weights_only=True)['state_dict'] for p in (a, b)]
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def compare(output):
    runs, summaries, pairs, baselines, evaluation_scopes = [], [], [], [], []
    arms = {}
    for mode in ('constant', 'cosine'):
        arm = output/mode
        run, summary = [read_json(arm/'train'/name) for name in ('run.json', 'summary.json')]
        selection = read_json(arm/'train/checkpoint_selection.json')
        history = [json.loads(line) for line in (arm/'train/validation_checkpoints.jsonl').read_text().splitlines()]
        log = [json.loads(line) for line in (arm/'train/train_log.jsonl').read_text().splitlines()]
        if summary['status'] != 'complete' or run['lr_schedule'] != mode:
            raise ValueError('Unexpected training status or schedule.')
        validation_steps = [r['step'] for r in log if 'val_e1' in r]
        if [r['step'] for r in history] != validation_steps or len(history) != summary['retained_validation_snapshots']:
            raise ValueError('Validation checkpoint history is incomplete.')
        for row in history:
            if sha256(arm/'train'/row['snapshot']) != row['weights_sha256']:
                raise ValueError('Historical snapshot hash differs.')
        for row in log:
            expected = learning_rate(row['step'], run['steps'], run['lr'], schedule=mode,
                                     minimum=run['min_lr'], decay_start=run['lr_decay_start'])
            if row['learning_rate'] != expected:
                raise ValueError('Logged learning rate differs from the declared schedule.')
        if selection['best_e1']['step'] != min(history, key=lambda r:r['e1'])['step']:
            raise ValueError('Best-E1 selection is inconsistent.')
        er_rows = [r for r in history if r['er_percent'] is not None]
        if not er_rows or selection['best_er']['step'] != min(er_rows, key=lambda r:r['er_percent'])['step']:
            raise ValueError('Best-ER selection is inconsistent.')
        mappings = read_json(arm/'evaluations.json')
        arms[mode] = {}
        for stage in ('best_e1', 'best_er', 'latest'):
            score = read_json(arm/mappings[stage]/'scores.json')
            diagnostic = read_json(arm/mappings[stage]/'diagnostics.json')
            checkpoint = torch.load(arm/'train'/stage/'model.pt', map_location='cpu', weights_only=True)
            if (score['weights_sha256'] != sha256(arm/'train'/stage/'model.pt')
                    or score['position_correction'] != 'attachments' or score['attachment_tolerance_m'] != .005
                    or score['position_correction_override'] is not None or score['attachment_tolerance_override_mm'] is not None):
                raise ValueError('Scoring differs from the saved candidate checkpoint.')
            with np.load(arm/mappings[stage]/'e1_windows.npz') as saved:
                pairs.append(saved['windows'].copy())
                baselines.append(saved['baseline_errors_m'].copy())
            evaluation_scopes.append({k:score[k] for k in ('root','split','history','seed','device','meta_sha256',
                                                           'shard_sha256','source_sha256','position_correction','attachment_tolerance_m')})
            evaluation_scopes[-1]['rollout_episodes'] = score['rollout']['episodes']
            arms[mode][stage] = {'step': checkpoint['training']['optimizer_steps'], 'e1': score['e1']['e1'],
                                 'er_percent': score['rollout']['er_percent'], 'weights_sha256': score['weights_sha256'],
                                 'ground_fraction_above_2cm': diagnostic['rollout_overall']['pred_mean_fraction_ground_penetration_above_2cm'],
                                 'evaluation_directory': mappings[stage]}
        runs.append(run)
        summaries.append(summary)
    common = ('seed','history','root','training_split','validation_split','parameters','train_episodes_used',
              'val_episodes_used','steps','batch_size','lr','min_lr','lr_decay_start','validate_every','val_windows',
              'rollout_every','rollout_episodes','model','optimizer','loss','device','train_through_correction',
              'inference_settings','initial_parameters_sha256','meta_sha256','split_shard_sha256','source_sha256')
    if any(runs[0][key] != runs[1][key] for key in common):
        raise ValueError('Training settings differ beyond the learning-rate schedule.')
    if summaries[0]['training_window_indices_sha256'] != summaries[1]['training_window_indices_sha256']:
        raise ValueError('Training sample streams differ.')
    if not state_equal(output/'constant/train/initial/model.pt', output/'cosine/train/initial/model.pt'):
        raise ValueError('Initial parameter tensors differ.')
    prefix = runs[0]['lr_decay_start']
    prefix_equal = None
    if prefix > 0 and prefix % runs[0]['validate_every'] == 0:
        prefix_equal = state_equal(output/'constant/train/checkpoints'/f'step_{prefix:06d}/model.pt',
                                   output/'cosine/train/checkpoints'/f'step_{prefix:06d}/model.pt')
        if not prefix_equal:
            raise ValueError('Parameter tensors already differ before LR decay starts.')
    if any(s != evaluation_scopes[0] for s in evaluation_scopes):
        raise ValueError('Evaluation scopes/settings differ.')
    if any(not np.array_equal(pairs[0], p) for p in pairs[1:]) or any(not np.array_equal(baselines[0], b) for b in baselines[1:]):
        raise ValueError('Evaluation windows or baseline errors differ.')
    result = {'status':'complete','matched_training_fields':list(common),'initial_tensors_equal':True,
              'common_prefix_parameters_equal':prefix_equal,'decay_start':prefix,
              'training_window_indices_sha256':summaries[0]['training_window_indices_sha256'],
              'pair_sha256':hashlib.sha256(pairs[0].tobytes()).hexdigest(),'arms':arms,
              'windows':len(pairs[0]),'rollout_episodes':evaluation_scopes[0]['rollout_episodes'],
              'primary_cosine_minus_constant_best_e1':arms['cosine']['best_e1']['e1']-arms['constant']['best_e1']['e1'],
              'primary_cosine_minus_constant_best_e1_er_percentage_points':arms['cosine']['best_e1']['er_percent']-arms['constant']['best_e1']['er_percent'],
              'note':'Primary comparison uses best-E1 selection in both arms; best-ER/latest are secondary. '
                     'Best-ER selection uses the smaller training-validation sample. No test data or automatic promotion.'}
    (output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--purpose',choices=('smoke','train'),default='train')
    parser.add_argument('--steps',type=int,default=10000)
    parser.add_argument('--max-train-episodes',type=int)
    parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--lr',type=float,default=.0003)
    parser.add_argument('--min-lr',type=float,default=.00003)
    parser.add_argument('--decay-start',type=int,default=1000)
    parser.add_argument('--validate-every',type=int,default=500)
    parser.add_argument('--val-episodes',type=int,default=200)
    parser.add_argument('--selection-windows',type=int,default=2000)
    parser.add_argument('--selection-rollouts',type=int,default=32)
    parser.add_argument('--score-windows',type=int,default=20000)
    parser.add_argument('--seed',type=int,default=4281)
    args=parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(args.root.resolve()):
        parser.error('Use a fresh output directory outside the dataset.')
    if (not 1<=args.steps<=20000 or not 1<=args.batch_size<=256 or args.validate_every<1
            or min(args.val_episodes,args.selection_windows,args.selection_rollouts,args.score_windows)<1
            or args.selection_rollouts>args.val_episodes):
        parser.error('Use a bounded budget and valid train/validation counts.')
    learning_rate(1,args.steps,args.lr,schedule='cosine',minimum=args.min_lr,decay_start=args.decay_start)
    TEMP_DIR.mkdir(exist_ok=True)
    os.environ.setdefault('TMPDIR',str(TEMP_DIR))
    if os.name=='nt':
        os.environ['TMP']=os.environ['TEMP']=str(TEMP_DIR)
    args.output.mkdir(parents=True)
    (args.output/'experiment.json').write_text(json.dumps({k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},indent=2)+'\n',encoding='utf-8')
    for mode in ('constant','cosine'):
        arm=args.output/mode
        arm.mkdir()
        command=['scripts.train','--root',str(args.root.resolve()),'--output',str((arm/'train').resolve()),
                 '--purpose',args.purpose,'--device',args.device,'--steps',str(args.steps),'--batch-size',str(args.batch_size),
                 '--contact-mode','geometry','--position-correction','attachments','--attachment-tolerance-mm','5',
                 '--lr',str(args.lr),'--lr-schedule',mode,'--min-lr',str(args.min_lr),'--lr-decay-start',str(args.decay_start),
                 '--validate-every',str(args.validate_every),'--rollout-every',str(args.validate_every),
                 '--val-episodes',str(args.val_episodes),'--val-windows',str(args.selection_windows),
                 '--rollout-episodes',str(args.selection_rollouts),'--log-every',str(min(100,args.steps)),'--seed',str(args.seed)]
        if args.max_train_episodes is not None:
            command.extend(['--max-train-episodes',str(args.max_train_episodes)])
        print(f'LR experiment: {mode}',flush=True)
        run_child(command,arm/'train_stdout.log')
        by_digest,mapping={},{}
        for stage in ('best_e1','best_er','latest'):
            weights=arm/'train'/stage
            digest=sha256(weights/'model.pt')
            if digest not in by_digest:
                relative=f'eval/{stage}'
                run_child(['scripts.evaluate','--root',str(args.root.resolve()),'--split','val','--weights-dir',str(weights.resolve()),
                           '--device',args.device,'--batch-size',str(args.batch_size),'--windows',str(args.score_windows),
                           '--max-episodes',str(args.val_episodes),'--seed',str(args.seed),'--diagnostics',
                           '--output',str((arm/relative).resolve())],arm/f'eval_{stage}_stdout.log')
                by_digest[digest]=relative
            mapping[stage]=by_digest[digest]
        (arm/'evaluations.json').write_text(json.dumps(mapping,indent=2)+'\n',encoding='utf-8')
    compare(args.output)


if __name__=='__main__':
    main()
