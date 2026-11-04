"""Evaluate a previously frozen submission on the complete own test split.

--validation-smoke exercises plumbing on eight val episodes, never the test
split. Formal scope is fixed in the selection manifest before test access.
"""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from rigid_sim.paths import PROJECT_ROOT
from scripts.contact_ablation import run_child
from scripts.evaluate import sha256


def verify_frozen(bundle, selection):
    if selection['status'] != 'frozen_before_test' or selection['optimizer_step'] != 26000:
        raise ValueError('Expected the previously frozen 26k selection.')
    if set(p.name for p in bundle.iterdir()) != set(selection['bundle_sha256']):
        raise ValueError('Submission file set differs from frozen selection.')
    for name,digest in selection['bundle_sha256'].items():
        if sha256(bundle/name) != digest:
            raise ValueError(f'Frozen bundle changed: {name}')
        if name != 'model.pt' and sha256(PROJECT_ROOT/'learned_sim'/name) != digest:
            raise ValueError(f'Development evaluator runtime differs from frozen bundle: {name}')
    if sha256(bundle/'model.pt') != selection['weights_sha256']:
        raise ValueError('Frozen weights differ.')


def test_inventory(root):
    paths=sorted((root/'test').glob('shard_*.npz'))
    if [p.name for p in paths] != [f'shard_{i:05d}.npz' for i in range(5)]:
        raise ValueError('Formal test requires all five contiguous shards.')
    result={}
    for path in paths:
        with np.load(path,allow_pickle=False) as saved:
            header=saved['ep_template']
            if header.shape != (1000,) or header.dtype != np.int8:
                raise ValueError('Formal test shard must contain 1,000 episodes.')
        result[path.name]=sha256(path)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--bundle',required=True,type=Path)
    parser.add_argument('--selection',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--validation-smoke',action='store_true')
    args=parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(args.root.resolve()):
        parser.error('Choose a fresh output directory outside the dataset.')
    selection=json.loads(args.selection.read_text())
    verify_frozen(args.bundle,selection)  # Verify before opening any test files.
    if sha256(args.root/'meta.json') != selection['meta_sha256']:
        parser.error('Formal dataset metadata differs.')
    protocol=selection['test_protocol']
    if protocol != {'split':'test','expected_episodes':5000,'windows':20000,'seed':4281,
                    'batch_size':256,'rollout_start':10,'rollout_last':299}:
        parser.error('Frozen test protocol differs.')
    split='val' if args.validation_smoke else 'test'
    shard_hashes={} if args.validation_smoke else test_inventory(args.root)
    args.output.mkdir(parents=True)
    shutil.copyfile(args.selection,args.output/'final_selection.json')
    shutil.copytree(args.bundle,args.output/'submission')
    intent={'purpose':'validation_smoke' if args.validation_smoke else 'final_own_test',
            'selection_sha256':sha256(args.selection),'frozen_before_test':True,
            'test_shard_sha256':shard_hashes,'device':args.device,
            'source_sha256':{'scripts/final_test.py':sha256(PROJECT_ROOT/'scripts/final_test.py')},
            'note':'Model/settings frozen before evaluation; no training or test-based reselection.'}
    (args.output/'intent.json').write_text(json.dumps(intent,indent=2)+'\n',encoding='utf-8')
    command=['scripts.evaluate','--root',str(args.root.resolve()),'--split',split,
             '--weights-dir',str((args.output/'submission').resolve()),'--device',args.device,
             '--windows','64' if args.validation_smoke else '20000','--seed','4281',
             '--batch-size','256','--diagnostics','--output',str((args.output/'evaluation').resolve())]
    if args.validation_smoke:
        command.extend(['--max-episodes','8'])
    run_child(command,args.output/'evaluation_stdout.log')
    score=json.loads((args.output/'evaluation/scores.json').read_text())
    verify_frozen(args.bundle,selection)
    verify_frozen(args.output/'submission',selection)
    if (score['split'] != split or score['weights_sha256'] != selection['weights_sha256']
            or score['history'] != selection['history'] or score['position_correction_override'] is not None
            or score['attachment_tolerance_override_mm'] is not None
            or score['position_correction'] != selection['position_correction']
            or score['attachment_tolerance_m'] != selection['attachment_tolerance_m']):
        raise ValueError('Scored model/settings differ from frozen selection.')
    if not args.validation_smoke:
        if (score['partial_evaluation'] or score['dataset_episodes_loaded'] != 5000
                or score['e1']['windows'] != 20000 or score['rollout']['episodes'] != 5000
                or score['shard_sha256'] != shard_hashes):
            raise ValueError('Incomplete or changed final test scope.')
    result={'status':'complete','purpose':intent['purpose'],'split':split,
            'weights_sha256':selection['weights_sha256'],'selection_sha256':sha256(args.selection),
            'e1':score['e1']['e1'],'er_percent':score['rollout']['er_percent'],
            'evaluation_directory':'evaluation','note':'Own test score only when purpose=final_own_test. No hidden-grader score.'}
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
