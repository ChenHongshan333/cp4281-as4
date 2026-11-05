"""Evaluate the separately frozen H4 interaction submission on the complete own test split.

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
from scripts.freeze_interaction_submission import sha as sha256, verify_bundle, PROTOCOL, EVALUATOR_FILES


def verify_evaluator(selection):
    expected = selection['evaluator_sha256']
    if set(expected) != set(EVALUATOR_FILES):
        raise ValueError('Frozen evaluator source list differs.')
    for name, digest in expected.items():
        if sha256(PROJECT_ROOT / name) != digest:
            raise ValueError('Frozen evaluator changed: ' + name)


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
    selection_hash=sha256(args.selection)
    verify_bundle(args.bundle,selection)  # Verify before opening any test files.
    verify_evaluator(selection)
    if sha256(args.root/'meta.json') != selection['meta_sha256']:
        parser.error('Formal dataset metadata differs.')
    protocol=selection['test_protocol']
    if protocol != PROTOCOL:
        parser.error('Frozen test protocol differs.')
    split='val' if args.validation_smoke else 'test'
    shard_hashes={} if args.validation_smoke else test_inventory(args.root)
    args.output.mkdir(parents=True)
    shutil.copyfile(args.selection,args.output/'final_selection.json')
    shutil.copytree(args.bundle,args.output/'submission')
    intent={'purpose':'validation_smoke' if args.validation_smoke else 'final_own_test',
            'selection_sha256':selection_hash,'frozen_before_test':True,
            'test_shard_sha256':shard_hashes,'device':args.device,
            'source_sha256':selection['evaluator_sha256'],
            'note':'Model/settings frozen before evaluation; no training or test-based reselection.'}
    (args.output/'intent.json').write_text(json.dumps(intent,indent=2)+'\n',encoding='utf-8')
    command=['scripts.evaluate_frozen_bundle','--root',str(args.root.resolve()),'--split',split,
             '--weights-dir',str((args.output/'submission').resolve()),'--device',args.device,
             '--windows','64' if args.validation_smoke else '20000','--seed','4281',
             '--batch-size','256','--diagnostics','--output',str((args.output/'evaluation').resolve())]
    if args.validation_smoke:
        command.extend(['--max-episodes','8'])
    run_child(command,args.output/'evaluation_stdout.log')
    score=json.loads((args.output/'evaluation/scores.json').read_text())
    verify_bundle(args.bundle,selection)
    verify_bundle(args.output/'submission',selection)
    verify_evaluator(selection)
    if sha256(args.selection) != selection_hash or sha256(args.root/'meta.json') != selection['meta_sha256']:
        raise ValueError('Selection or metadata changed during evaluation.')
    if (score['predictor'] != 'frozen_standalone_bundle'
            or score['inference_bundle_sha256'] != selection['bundle_sha256']
            or score['split'] != split or score['weights_sha256'] != selection['weights_sha256']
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
