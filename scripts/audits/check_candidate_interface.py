"""Package and check real candidate weights in isolated workers, using val only."""

import argparse
from dataclasses import fields
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from learned_sim.predict import Simulator
from rigid_sim.paths import PROJECT_ROOT
from rigid_sim.rigid_data import RigidBodyDataset,collate
from scripts.evaluate import sha256
from scripts.package_submission import package


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--run-dir',required=True,type=Path,help='Downloaded holdout run root.')
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(args.root.resolve()):
        parser.error('Choose a fresh output directory outside data.')
    torch.set_num_threads(1)
    manifest=json.loads((args.run_dir/'manifest.json').read_text())
    if sha256(args.root/'meta.json')!=manifest['meta_sha256']:
        parser.error('Dataset metadata differs.')
    for name,digest in manifest['source_sha256'].items():
        if sha256(PROJECT_ROOT/name)!=digest:
            parser.error(f'Inference/evaluation source changed: {name}')
    for path in sorted((args.root/'val').glob('shard_*.npz')):
        if manifest['val_shard_sha256'].get(path.name)!=sha256(path):
            parser.error('Validation shard differs.')
    dataset=RigidBodyDataset(args.root,'val',history=Simulator.history)
    four=[e for e,s in enumerate(dataset.episodes) if len(s.dynamic)==4]
    if not four:
        parser.error('Need real four-object scenes for the larger batch check.')
    def encode(value):
        if isinstance(value,np.ndarray):
            return {'array':value.tolist(),'dtype':str(value.dtype),'shape':list(value.shape)}
        if isinstance(value,list):
            return [encode(v) for v in value]
        return value
    batches,fixture={},{}
    for name,size,pool in [('single',1,list(range(len(dataset.episodes)))),('small',7,list(range(len(dataset.episodes)))),
                           ('mixed256',256,list(range(len(dataset.episodes)))),('four256',256,four)]:
        items=[dataset[pool[i%len(pool)]*dataset.windows_per_episode+9+i%290-Simulator.history+1] for i in range(size)]
        batch=collate(items)
        scenes=[]
        for scene in batch['scenes']:
            scenes.append({f.name:encode(None if f.name=='traj' else getattr(scene,f.name)) for f in fields(scene)})
        fixture[name]={'history':batch['history'].tolist(),'mask':batch['mask'].tolist(),'scenes':scenes}
        from dataclasses import replace
        batches[name]={'history':batch['history'],'mask':batch['mask'],
                       'scenes':[replace(s,traj=None) for s in batch['scenes']]}
    mixed=batches['mixed256']
    if set(mixed['mask'].sum(1).tolist())!={1,2,3,4} or len({s.scene_type for s in mixed['scenes']})!=7:
        parser.error('Mixed fixture must cover all seven scene types and 1..4 objects.')
    args.output.mkdir(parents=True)
    fixture_path=args.output/'fixtures.json'
    fixture_path.write_text(json.dumps(fixture),encoding='utf-8')
    results={}
    for name in ('constant30k_best_e1','constant30k_latest'):
        expected_digest=manifest['candidates'][name]['sha256']
        source=args.run_dir/name/'weights'
        if sha256(source/'model.pt')!=expected_digest:
            raise ValueError('Candidate weight hash differs.')
        destination=args.output/name
        bundle=package(source,destination/'submission')
        worker=PROJECT_ROOT/'scripts/audits/bundle_worker.py'
        report=destination/'interface.json'
        subprocess.run([sys.executable,'-I','-B',str(worker),'--bundle',str(bundle.resolve()),
                        '--fixture',str(fixture_path.resolve()),'--device',args.device,'--output',str(report.resolve())],
                       cwd=destination,check=True,timeout=600)
        reference=Simulator(str(source),device='cpu')
        with np.load(report.with_suffix('.npz')) as predictions:
            for key,batch in batches.items():
                torch.testing.assert_close(torch.from_numpy(predictions[key]),reference.step(batch),rtol=2e-5,atol=2e-5)
        if sha256(bundle/'model.pt')!=expected_digest:
            raise ValueError('Packaged weights changed.')
        results[name]={'weights_sha256':expected_digest,'bundle_sha256':{p.name:sha256(p) for p in sorted(bundle.iterdir())},
                       'development_prediction_match':True,'report':json.loads(report.read_text())}
        print(json.dumps({'candidate':name,'device':args.device,'report':results[name]['report']}),flush=True)
    result={'status':'PASS','candidates':results,'fixture_sha256':sha256(fixture_path),'split':'val','test_opened':False,
            'source_sha256':{str(p.relative_to(PROJECT_ROOT)).replace('\\','/'):sha256(p) for p in
                             (PROJECT_ROOT/'scripts/audits/check_candidate_interface.py',PROJECT_ROOT/'scripts/audits/bundle_worker.py')},
            'note':'Candidate bundles only; root submission and candidate choice remain unchanged. CPU checks do not certify GPU limits.'}
    (args.output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('Candidate interface checks PASS',flush=True)


if __name__=='__main__':
    main()
