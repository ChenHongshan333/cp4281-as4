"""Prepare a standalone candidate and real validation fixtures, then exit."""

import argparse
from dataclasses import fields,replace
import json
from pathlib import Path

import numpy as np
import torch

from learned_sim.interaction import load_predictor
from rigid_sim.paths import PROJECT_ROOT
from rigid_sim.rigid_data import RigidBodyDataset,collate
from scripts.evaluate import sha256
from scripts.package_interaction_submission import package


def encode(value):
    if isinstance(value,np.ndarray):
        return {'array':value.tolist(),'dtype':str(value.dtype),'shape':list(value.shape)}
    if isinstance(value,(list,tuple)):
        return [encode(v) for v in value]
    if isinstance(value,dict):
        return {k:encode(v) for k,v in value.items()}
    if isinstance(value,np.generic):return value.item()
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--validation-run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--candidate',default='distance_47500',choices=('distance_47500','distance_42000'))
    args=parser.parse_args()
    if args.output.exists() or any(args.output.resolve().is_relative_to(p.resolve())
                                   for p in (args.root,args.validation_run)):
        parser.error('Use a fresh preparation directory outside the inputs.')
    torch.set_num_threads(1)
    result=json.loads((args.validation_run/'comparison.json').read_text())
    protocol=result['protocol'];row=result['candidates'][args.candidate]
    if (result['status']!='complete' or result['smoke'] or protocol['test_loaded']
            or (protocol['episode_start'],protocol['episode_stop_exclusive'],protocol['windows'])!=(200,5000,100000)
            or not row['e1_below_one_sixth']):
        raise ValueError('Expected a complete broadly validated candidate below 1/6.')
    for name,digest in protocol['source_sha256'].items():
        if sha256(PROJECT_ROOT/name)!=digest:
            raise ValueError('Development source changed: '+name)
    if sha256(args.root/'meta.json')!=protocol['meta_sha256']:
        raise ValueError('Data metadata differ.')
    paths=sorted((args.root/'val').glob('shard_*.npz'))
    if not paths or [p.name for p in paths]!=[f'shard_{i:05d}.npz' for i in range(len(paths))]:
        raise ValueError('Need an original validation prefix for fixtures.')
    for path in paths:
        if sha256(path)!=protocol['val_shard_sha256'].get(path.name):
            raise ValueError('Fixture validation shard differs.')
    weights=args.validation_run/args.candidate/'weights'
    if sha256(weights/'model.pt')!=row['weights_sha256']:
        raise ValueError('Candidate weights differ.')
    predictor=load_predictor(weights,'cpu')
    dataset=RigidBodyDataset(args.root,'val',history=predictor.history)
    four=[i for i,scene in enumerate(dataset.episodes) if len(scene.dynamic)==4]
    if not four:raise ValueError('Need real four-body scenes.')
    fixture,batches={},{}
    for name,size,pool in (('single',1,list(range(len(dataset.episodes)))),
                           ('small',7,list(range(len(dataset.episodes)))),
                           ('mixed256',256,list(range(len(dataset.episodes)))),('four256',256,four)):
        items=[dataset[pool[i%len(pool)]*dataset.windows_per_episode+9+i%290-predictor.history+1] for i in range(size)]
        batch=collate(items)
        scenes=[replace(scene,traj=None) for scene in batch['scenes']]
        batches[name]={'history':batch['history'],'mask':batch['mask'],'scenes':scenes}
        fixture[name]={'history':batch['history'].tolist(),'mask':batch['mask'].tolist(),
                       'scenes':[{f.name:encode(getattr(scene,f.name)) for f in fields(scene)} for scene in scenes]}
    mixed=batches['mixed256']
    if set(mixed['mask'].sum(1).tolist())!={1,2,3,4} or len({s.scene_type for s in mixed['scenes']})!=7:
        raise ValueError('Mixed fixture must contain 1..4 bodies and all seven scene types.')
    args.output.mkdir(parents=True)
    fixture_path=args.output/'fixtures.json'
    fixture_path.write_text(json.dumps(fixture),encoding='utf-8')
    reference={name:predictor.step(batch).cpu().numpy() for name,batch in batches.items()}
    np.savez_compressed(args.output/'development_predictions.npz',**reference)
    bundle=package(weights,args.output/'submission')
    if sha256(bundle/'model.pt')!=row['weights_sha256']:
        raise ValueError('Export changed weights.')
    manifest={'status':'prepared','candidate':args.candidate,'step':row['step'],'history':predictor.history,
              'parameters':sum(p.numel() for p in predictor.model.parameters()),'weights_sha256':row['weights_sha256'],
              'validation_comparison_sha256':sha256(args.validation_run/'comparison.json'),
              'fixture_sha256':sha256(fixture_path),'reference_predictions_sha256':sha256(args.output/'development_predictions.npz'),
              'bundle_sha256':{p.name:sha256(p) for p in sorted(bundle.iterdir())},
              'source_sha256':{name:sha256(PROJECT_ROOT/name) for name in
                               ('scripts/package_interaction_submission.py','scripts/audits/prepare_interaction_interface.py',
                                'learned_sim/interaction.py','learned_sim/model.py','learned_sim/contact_features.py','learned_sim/attachments.py')},
              'note':'Inference bodies exported unchanged by AST; no training/test access or root-submission change.'}
    (args.output/'export_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'prepared','candidate':args.candidate,'bundle':str(bundle),'history':predictor.history},indent=2),flush=True)


if __name__=='__main__':
    main()
