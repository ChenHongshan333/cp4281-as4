"""Continue H4 with either squared or Euclidean particle distance.

Restores AdamW moments and sampling; keeps LR unchanged. Historical and new
loss phases are recorded separately. The original source is never rewritten.
"""

import argparse
from copy import copy
import json
import math
from pathlib import Path
import platform
import shutil
import time

import torch

from learned_sim.continuation import rebuild_sampler,train_update
from learned_sim.lr_finetune import restore_for_finetune
from learned_sim.evaluation import evaluate_one_frame,evaluate_rollout
from learned_sim.interaction import InteractionConfig,InteractionModel,ExperimentCheckpoints,load_predictor
from learned_sim.training import SceneFeatureCache
from learned_sim.distance_loss import ParticlePointCache,objective_update,LOSS_DESCRIPTIONS
from learned_sim.training_inventory import inspect_training_splits
from rigid_sim.paths import PROJECT_ROOT
from rigid_sim.rigid_data import RigidBodyDataset,collate
from scripts.evaluate import sha256
from scripts.extend_interaction import read
from scripts.train_interaction import matched_windows,parameter_digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--total-steps',type=int,default=50000)
    parser.add_argument('--objective',choices=('mse','distance'),required=True)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if (args.output.exists() or args.output.resolve().is_relative_to(args.root.resolve())
            or args.output.resolve().is_relative_to(args.source.resolve())):
        parser.error('Use a fresh output outside the source and dataset.')
    torch.set_num_threads(1)
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no CPU fallback.')
    old=read(args.source/'run.json')
    args.lr=old['lr']
    if not math.isfinite(args.lr) or args.lr!=.0001:
        raise ValueError('This objective experiment requires source LR 1e-4.')
    summary=read(args.source/'summary.json')
    state=torch.load(args.source/'training_state.pt',map_location='cpu',weights_only=True)
    if (summary['status']!='complete' or old['test_loaded'] or old['architecture']!='interaction'
            or old['config']['history']!=4 or state['run_manifest']!=old or state['step']!=old['steps']
            or state['config']!=old['config'] or state['architecture']!='interaction'
            or state['training_pair_stream_sha256']!=summary['training_pair_stream_sha256']):
        raise ValueError('Expected a complete, internally consistent H4 training run.')
    if not state['step']<args.total_steps:
        raise ValueError('Total steps must exceed the source update count.')
    if args.smoke:
        if old['purpose']!='smoke' or args.total_steps>1000:
            raise ValueError('Smoke requires a smoke source and at most 1000 total steps.')
    elif old['purpose']!='train' or old['train_episodes_used']!=90000:
        raise ValueError('Formal fine-tuning requires a complete 90k training source.')
    if old['torch']!=str(torch.__version__):
        raise ValueError('Use the source PyTorch version.')
    if (old['lr_schedule'] not in ('constant','piecewise_constant')
            or old['optimizer']!='AdamW foreach=False, weight_decay=1e-6, gradient clip=1'
            or old['loss'] not in LOSS_DESCRIPTIONS.values()):
        raise ValueError('Unsupported source training settings.')
    if sha256(args.root/'meta.json')!=old['meta_sha256']:
        raise ValueError('Data metadata differ.')
    meta=read(args.root/'meta.json')
    inventory=inspect_training_splits(args.root,meta['generated_counts'],require_complete=not args.smoke)
    for split in ('train','val'):
        actual={p.name:sha256(p) for p in sorted((args.root/split).glob('shard_*.npz'))}
        if actual!=old['split_shard_sha256'][split]:
            raise ValueError('Data files differ: '+split)
    for name,digest in old['source_sha256'].items():
        if sha256(PROJECT_ROOT/name)!=digest:
            raise ValueError('Source implementation differs: '+name)
    latest=torch.load(args.source/'latest/model.pt',map_location='cpu',weights_only=True)
    if latest['config']!=old['config'] or any(not torch.equal(v,latest['state_dict'][k]) for k,v in state['model_state'].items()):
        raise ValueError('Latest model and optimizer state disagree.')
    rows=[json.loads(line) for line in (args.source/'validation_checkpoints.jsonl').read_text().splitlines()]
    if not rows or rows[-1]['step']!=state['step'] or sha256(args.source/'latest/model.pt')!=rows[-1]['weights_sha256']:
        raise ValueError('Source snapshot index differs.')
    for row in rows:
        if sha256(args.source/row['snapshot'])!=row['weights_sha256']:
            raise ValueError('Source snapshot hash mismatch.')
    generator,stream=rebuild_sampler(old,state)
    model=InteractionModel(InteractionConfig(**old['config'])).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=old['lr'],weight_decay=1e-6,foreach=False)
    previous_lrs=restore_for_finetune(model,optimizer,state,device,args.lr)
    if any(lr!=old['lr'] for lr in previous_lrs):
        raise ValueError('Source optimizer LR differs from its manifest.')
    if any(g['weight_decay']!=1e-6 or g['foreach'] is not False for g in optimizer.param_groups):
        raise ValueError('Source optimizer settings differ.')
    start_digest=parameter_digest(model)
    started=time.perf_counter()
    train=RigidBodyDataset(args.root,'train',history=4)
    val=RigidBodyDataset(args.root,'val',history=4)
    if len(train.episodes)!=old['train_episodes_loaded'] or len(val.episodes)!=inventory['splits']['val']['episodes']:
        raise ValueError('Loaded counts differ.')
    train.episodes=train.episodes[:old['train_episodes_used']]
    episodes=copy(val)
    episodes.mode,episodes.start='episode',10
    phases=old.get('learning_rate_phases',[{'first_step':1,'last_step':state['step'],'lr':old['lr']}])
    if phases[-1]['last_step']!=state['step']:
        raise ValueError('Historical LR phase does not end at the source step.')
    phases=phases+[{'first_step':state['step']+1,'last_step':args.total_steps,'lr':args.lr}]
    sources=dict(old['source_sha256'])
    for name in ('learned_sim/distance_loss.py','scripts/train_objective.py',
                 'scripts/loss_ablation.py','scripts/compare_saved_models.py'):
        sources[name]=sha256(PROJECT_ROOT/name)
    old_objective=next(key for key,value in LOSS_DESCRIPTIONS.items() if value==old['loss'])
    loss_phases=old.get('loss_phases',[{'first_step':1,'last_step':state['step'],'objective':old_objective}])
    if loss_phases[-1]['last_step']!=state['step']:
        raise ValueError('Historical loss phases do not end at the source step.')
    loss_phases=loss_phases+[{'first_step':state['step']+1,'last_step':args.total_steps,'objective':args.objective}]
    manifest={**old,'purpose':'smoke' if args.smoke else 'train','steps':args.total_steps,
              'lr':args.lr,'lr_schedule':'piecewise_constant','learning_rate_phases':phases,
              'objective':args.objective,'loss':LOSS_DESCRIPTIONS[args.objective],'loss_phases':loss_phases,
              'source_sha256':sources,'host':platform.node(),'device':str(device),'inventory':inventory,
              'continuation':{'source':str(args.source.resolve()),'from_step':state['step'],
                              'source_run_sha256':sha256(args.source/'run.json'),
                              'source_training_state_sha256':sha256(args.source/'training_state.pt'),
                              'starting_weights_sha256':sha256(args.source/'latest/model.pt'),
                              'starting_parameters_sha256':start_digest,'optimizer_moments_restored':True,
                              'previous_lrs':previous_lrs,'prefix_pair_stream_sha256':stream.hexdigest()}}
    if device.type=='cuda':
        manifest['gpu']=torch.cuda.get_device_name(device)
        torch.cuda.reset_peak_memory_stats(device)
    args.output.mkdir(parents=True)
    (args.output/'run.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    for name in ('initial','checkpoints'):
        shutil.copytree(args.source/name,args.output/name)
    (args.output/'start').mkdir()
    shutil.copyfile(args.source/'latest/model.pt',args.output/'start/model.pt')
    shutil.copyfile(args.source/'train_log.jsonl',args.output/'prefix_train_log.jsonl')
    settings=old['inference_settings']
    checkpoints=ExperimentCheckpoints(args.output,settings)
    for row in rows:
        checkpoints.select(row['step'],row['e1'],er_percent=row['er_percent'],rollout_status=row['rollout_status'])
    checkpoints._copy(args.output/rows[-1]['snapshot'],'latest')
    cache=SceneFeatureCache()
    point_cache=ParticlePointCache()
    print(f'H4 {args.objective}: {state["step"]} -> {args.total_steps}; unchanged LR {args.lr}',flush=True)
    with (args.output/'train_log.jsonl').open('w',encoding='utf-8') as handle:
        for step in range(state['step']+1,args.total_steps+1):
            indices,pairs=matched_windows(torch.randint(len(train.episodes)*296,(old['batch_size'],),generator=generator),4)
            stream.update(pairs.numpy().tobytes())
            loss=objective_update(model,optimizer,collate([train[i] for i in indices.tolist()]),
                                  cache,point_cache,device,args.objective)
            row={'step':step,'loss_scaled':loss,'objective':args.objective,
                 'loss_units':'cm2' if args.objective=='mse' else 'cm',
                 'learning_rate':args.lr,'extension_elapsed_seconds':time.perf_counter()-started}
            if step%old['validate_every']==0 or step==args.total_steps:
                path=checkpoints.snapshot(model,step,{'optimizer_steps':step,'split':'train','seed':old['seed'],
                                                      'episodes_used':len(train.episodes),'meta_sha256':old['meta_sha256'],
                                                      'phase_lr':args.lr,'objective':args.objective})
                predictor=load_predictor(path.parent,str(device))
                score,_=evaluate_one_frame(predictor,val,windows=old['val_windows'],seed=old['seed'],
                                          batch_size=old['batch_size'],max_episodes=old['val_episodes'])
                rollout,_=evaluate_rollout(predictor,episodes,batch_size=old['batch_size'],max_episodes=old['rollout_episodes'])
                checkpoints.select(step,score['e1'],er_percent=rollout['er_percent'],rollout_status='complete')
                row.update(val_e1=score['e1'],val_er_percent=rollout['er_percent'])
                saved={'step':step,'architecture':'interaction','config':old['config'],'model_state':model.state_dict(),
                       'optimizer_state':optimizer.state_dict(),'sampler_state':generator.get_state(),
                       'torch_rng_state':torch.get_rng_state(),'cuda_rng_states':torch.cuda.get_rng_state_all() if device.type=='cuda' else [],
                       'run_manifest':manifest,'training_pair_stream_sha256':stream.hexdigest()}
                temporary=args.output/'training_state.pt.partial'
                torch.save(saved,temporary)
                temporary.replace(args.output/'training_state.pt')
            handle.write(json.dumps(row)+'\n')
            if step%100==0 or 'val_e1' in row or step==state['step']+1:
                handle.flush()
                print(json.dumps(row),flush=True)
    result={'status':'complete','purpose':manifest['purpose'],'history':4,'from_step':state['step'],
            'total_steps':args.total_steps,'new_updates':args.total_steps-state['step'],'lr':args.lr,
            'objective':args.objective,
            'best_e1':checkpoints.best_e1,'best_er':checkpoints.best_er,
            'starting_parameters_sha256':start_digest,'training_pair_stream_sha256':stream.hexdigest(),
            'elapsed_seconds':time.perf_counter()-started,'test_loaded':False}
    if device.type=='cuda':
        result.update(peak_allocated_mib=torch.cuda.max_memory_allocated(device)/1024**2,
                      peak_reserved_mib=torch.cuda.max_memory_reserved(device)/1024**2)
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
