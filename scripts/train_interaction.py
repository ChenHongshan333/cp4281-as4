"""Matched MLP/interaction experiments, using own train/val only.

All arms sample identical (episode,t) pairs with t=3..298 so H2/H4 see the
same targets. Optimizer/RNG states are retained for a later resume entry point;
this first experiment starts fresh and does not accept resume checkpoints.
"""

import argparse
from copy import copy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
import torch

from learned_sim.diagnostics import RolloutDiagnostics
from learned_sim.evaluation import evaluate_one_frame,evaluate_rollout
from learned_sim.interaction import InteractionConfig,InteractionModel,ExperimentCheckpoints,load_predictor,save_model
from learned_sim.model import ModelConfig,PoseMLP
from learned_sim.training import SceneFeatureCache,particle_mse
from learned_sim.training_inventory import inspect_training_splits
from rigid_sim.paths import PROJECT_ROOT
from rigid_sim.rigid_data import RigidBodyDataset,collate
from scripts.evaluate import sha256


def matched_windows(draws,history):
    """Flatten a common H4-compatible sample into this history's reader indices."""
    episode=draws//296
    time_index=3+draws%296
    indices=episode*(300-history)+time_index-history+1
    return indices,torch.stack((episode,time_index),dim=1)


def parameter_digest(model):
    digest=hashlib.sha256()
    for name,value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def run(args):
    if args.output.exists() or args.output.resolve().is_relative_to(args.root.resolve()):
        raise ValueError('Use a fresh training output outside the dataset.')
    if (args.steps<1 or not 1<=args.batch_size<=256 or not math.isfinite(args.lr) or args.lr<=0
            or min(args.validate_every,args.val_windows,args.val_episodes,args.rollout_episodes,
                   args.final_windows,args.final_episodes)<1):
        raise ValueError('Invalid training/validation counts or learning rate.')
    if args.architecture=='mlp' and args.history!=2:
        raise ValueError('The matched legacy baseline uses history 2.')
    if args.purpose=='smoke' and (args.steps>1000 or args.max_train_episodes>5000):
        raise ValueError('Smoke caps: 1000 updates / 5000 train episodes.')
    if args.purpose=='pilot' and args.steps>5000:
        raise ValueError('Pilot is limited to 5000 updates.')
    meta=json.loads((args.root/'meta.json').read_text())
    if meta.get('status')!='complete' or meta.get('simulation',{}).get('binding')!='pyb2d3':
        raise ValueError('Expected completed own-generator data.')
    formal=args.purpose!='smoke'
    if meta.get('simulation',{}).get('frames')!=300 or meta.get('simulation',{}).get('fps')!=60:
        raise ValueError('Expected 300 frames at 60 Hz.')
    if formal and (meta.get('purpose')!='dataset' or meta.get('generated_counts')!={'train':90000,'val':5000,'test':5000}):
        raise ValueError('Formal experiment requires 90k/5k/5k metadata.')
    inventory=inspect_training_splits(args.root,meta.get('generated_counts',{}),require_complete=formal)
    torch.set_num_threads(1)
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no CPU fallback.')
    torch.manual_seed(args.seed)
    started=time.perf_counter()
    train=RigidBodyDataset(args.root,'train',history=args.history)
    val=RigidBodyDataset(args.root,'val',history=args.history)
    loaded_train=len(train.episodes)
    if loaded_train!=inventory['splits']['train']['episodes'] or len(val.episodes)!=inventory['splits']['val']['episodes']:
        raise ValueError('Loaded data differ from inventory.')
    if not formal:
        if not 1<=args.max_train_episodes<=loaded_train:
            raise ValueError('Smoke episode limit outside loaded data.')
        train.episodes=train.episodes[:args.max_train_episodes]
    if max(args.val_episodes,args.final_episodes)>len(val.episodes) or args.rollout_episodes>args.val_episodes:
        raise ValueError('Validation counts exceed available episodes.')
    episodes=copy(val)
    episodes.mode,episodes.start='episode',10
    config=(InteractionConfig(history=args.history) if args.architecture=='interaction'
            else ModelConfig(history=2,contact_mode='geometry'))
    model=(InteractionModel(config) if args.architecture=='interaction' else PoseMLP(config)).to(device)
    head=model.head[-1] if args.architecture=='interaction' else model.network[-1]
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-6,foreach=False)
    generator=torch.Generator().manual_seed(args.seed+1)
    stream=hashlib.sha256()
    cache=SceneFeatureCache()
    settings={'position_correction':'attachments','attachment_tolerance_m':.005}
    sources=('scripts/train_interaction.py','scripts/interaction_ablation.py','learned_sim/interaction.py',
             'learned_sim/model.py','learned_sim/contact_features.py','learned_sim/attachments.py',
             'learned_sim/predict.py','learned_sim/training.py','learned_sim/training_control.py',
             'learned_sim/training_inventory.py','learned_sim/evaluation.py','learned_sim/metrics.py',
             'learned_sim/diagnostics.py','rigid_sim/rigid_data.py','rigid_sim/particles.py','rigid_sim/parameters.py')
    manifest={'purpose':args.purpose,'architecture':args.architecture,'config':asdict(config),
              'parameters':sum(p.numel() for p in model.parameters()),'initial_parameters_sha256':parameter_digest(model),
              'root':str(args.root.resolve()),'meta_sha256':sha256(args.root/'meta.json'),'seed':args.seed,
              'steps':args.steps,'batch_size':args.batch_size,'lr':args.lr,'lr_schedule':'constant',
              'optimizer':'AdamW foreach=False, weight_decay=1e-6, gradient clip=1','loss':'raw equal-body/scene particle MSE / (0.01m)^2',
              'train_episodes_loaded':loaded_train,'train_episodes_used':len(train.episodes),
              'test_loaded':False,'sampling':'uniform common (episode,t), with replacement, t=3..298',
              'val_episodes':args.val_episodes,'val_windows':args.val_windows,'validate_every':args.validate_every,
              'rollout_episodes':args.rollout_episodes,'final_windows':args.final_windows,'final_episodes':args.final_episodes,
              'inference_settings':settings,'inventory':inventory,'host':platform.node(),'device':str(device),
              'torch':str(torch.__version__),'numpy':np.__version__,
              'split_shard_sha256':{s:{p.name:sha256(p) for p in sorted((args.root/s).glob('shard_*.npz'))} for s in ('train','val')},
              'source_sha256':{name:sha256(PROJECT_ROOT/name) for name in sources}}
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(device)
        manifest['gpu']=torch.cuda.get_device_name(device)
    args.output.mkdir(parents=True)
    (args.output/'run.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    save_model(model,args.output/'initial',**settings)
    checkpoints=ExperimentCheckpoints(args.output,settings)
    initial,_=evaluate_one_frame(load_predictor(args.output/'initial',str(device)),val,windows=args.val_windows,
                                seed=args.seed,batch_size=args.batch_size,max_episodes=args.val_episodes)
    print(f'{args.architecture} H{args.history}: {manifest["parameters"]} parameters; initial val E1={initial["e1"]:.6f}',flush=True)
    with (args.output/'train_log.jsonl').open('w',encoding='utf-8') as handle:
        for step in range(1,args.steps+1):
            indices,pairs=matched_windows(torch.randint(len(train.episodes)*296,(args.batch_size,),generator=generator),args.history)
            stream.update(pairs.numpy().tobytes())
            batch=collate([train[i] for i in indices.tolist()])
            features,moments=cache.batch(batch['episode'],batch['scenes'],device)
            history,mask,target=batch['history'].to(device),batch['mask'].to(device),batch['target'][:,:,0].to(device)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            prediction=model(history,mask,features)
            loss=particle_mse(prediction,target,mask,moments)/.01**2
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss.')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            row={'step':step,'loss_cm2':loss.item(),'learning_rate':args.lr,'elapsed_seconds':time.perf_counter()-started}
            if step%args.validate_every==0 or step==args.steps:
                path=checkpoints.snapshot(model,step,{'optimizer_steps':step,'split':'train','seed':args.seed,
                                                      'episodes_used':len(train.episodes),'meta_sha256':manifest['meta_sha256']})
                predictor=load_predictor(path.parent,str(device))
                score,_=evaluate_one_frame(predictor,val,windows=args.val_windows,seed=args.seed,
                                          batch_size=args.batch_size,max_episodes=args.val_episodes)
                rollout,_=evaluate_rollout(predictor,episodes,batch_size=args.batch_size,max_episodes=args.rollout_episodes)
                checkpoints.select(step,score['e1'],er_percent=rollout['er_percent'],rollout_status='complete')
                row.update(val_e1=score['e1'],val_er_percent=rollout['er_percent'])
                state={'step':step,'architecture':args.architecture,'config':asdict(config),'model_state':model.state_dict(),
                       'optimizer_state':optimizer.state_dict(),'sampler_state':generator.get_state(),
                       'torch_rng_state':torch.get_rng_state(),
                       'cuda_rng_states':torch.cuda.get_rng_state_all() if device.type=='cuda' else [],
                       'run_manifest':manifest,'training_pair_stream_sha256':stream.hexdigest()}
                temporary=args.output/'training_state.pt.partial'
                torch.save(state,temporary)
                temporary.replace(args.output/'training_state.pt')
            handle.write(json.dumps(row)+'\n')
            if step==1 or step%100==0 or 'val_e1' in row:
                handle.flush()
                print(json.dumps(row),flush=True)
    predictor=load_predictor(args.output/'best_e1',str(device))
    score,details=evaluate_one_frame(predictor,val,windows=args.final_windows,seed=args.seed,
                                    batch_size=args.batch_size,max_episodes=args.final_episodes)
    diagnostic=RolloutDiagnostics()
    rollout,errors=evaluate_rollout(predictor,episodes,batch_size=args.batch_size,
                                    max_episodes=args.final_episodes,observer=diagnostic.observe)
    evaluation=args.output/'evaluation'
    evaluation.mkdir()
    (evaluation/'scores.json').write_text(json.dumps({'e1':score,'rollout':rollout},indent=2)+'\n',encoding='utf-8')
    np.savez_compressed(evaluation/'e1_windows.npz',**details)
    np.savez_compressed(evaluation/'rollout_errors.npz',**errors)
    (evaluation/'diagnostics.json').write_text(json.dumps(diagnostic.summarize(details,episodes.episodes),indent=2)+'\n',encoding='utf-8')
    summary={'status':'complete','architecture':args.architecture,'history':args.history,'parameters':manifest['parameters'],
             'initial_val_e1':initial['e1'],'best_step':checkpoints.best_e1['step'],
             'selection_val_e1':checkpoints.best_e1['e1'],'final_val_e1':score['e1'],'final_val_er_percent':rollout['er_percent'],
             'validation_windows':args.final_windows,'validation_episodes':args.final_episodes,
             'weights_sha256':sha256(args.output/'best_e1/model.pt'),'training_pair_stream_sha256':stream.hexdigest(),
             'initial_parameters_sha256':manifest['initial_parameters_sha256'],'elapsed_seconds':time.perf_counter()-started,
             'test_loaded':False,'note':'Development validation only; old frozen submission and report unchanged.'}
    if device.type=='cuda':
        summary.update(peak_allocated_mib=torch.cuda.max_memory_allocated(device)/1024**2,
                       peak_reserved_mib=torch.cuda.max_memory_reserved(device)/1024**2)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--architecture',choices=('mlp','interaction'),default='interaction')
    parser.add_argument('--history',choices=(2,4),type=int,default=4)
    parser.add_argument('--purpose',choices=('smoke','pilot','train'),default='smoke')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--steps',type=int,default=200)
    parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--lr',type=float,default=.0003)
    parser.add_argument('--seed',type=int,default=4281)
    parser.add_argument('--max-train-episodes',type=int,default=1000)
    parser.add_argument('--validate-every',type=int,default=500)
    parser.add_argument('--val-windows',type=int,default=2000)
    parser.add_argument('--val-episodes',type=int,default=200)
    parser.add_argument('--rollout-episodes',type=int,default=32)
    parser.add_argument('--final-windows',type=int,default=20000)
    parser.add_argument('--final-episodes',type=int,default=200)
    run(parser.parse_args())


if __name__=='__main__':
    main()
