"""Sequential export/reference and isolated-worker checks for the H4 candidate.

The parent keeps no PyTorch runtime beside the worker, limiting local RAM use.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from scripts.interaction_long_run import child

PROJECT_ROOT=Path(__file__).resolve().parents[2]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def submission_snapshot():
    directory=PROJECT_ROOT/'submission'
    if not directory.exists():return None
    return {p.relative_to(directory).as_posix():sha(p) for p in directory.rglob('*') if p.is_file()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--validation-run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--candidate',default='distance_47500',choices=('distance_47500','distance_42000'))
    args=parser.parse_args()
    if args.output.exists() or any(args.output.resolve().is_relative_to(p.resolve())
                                   for p in (args.root,args.validation_run)):
        parser.error('Use a fresh output outside input data/runs.')
    frozen_path=PROJECT_ROOT/'reports/part2/final_selection.json'
    old_manifest_sha=sha(frozen_path)
    frozen=read(frozen_path)
    old_submission=submission_snapshot()
    args.output.mkdir(parents=True)
    prepared=args.output/'prepared'
    child(['scripts.audits.prepare_interaction_interface','--root',str(args.root),
           '--validation-run',str(args.validation_run),'--output',str(prepared),'--candidate',args.candidate],
          args.output/'preparation.log')
    manifest=read(prepared/'export_manifest.json')
    report_path=args.output/'interface.json'
    worker=PROJECT_ROOT/'scripts/audits/bundle_worker.py'
    command=[sys.executable,'-I','-B',str(worker),'--bundle',str((prepared/'submission').resolve()),
             '--fixture',str((prepared/'fixtures.json').resolve()),'--device',args.device,
             '--output',str(report_path.resolve())]
    with (args.output/'worker.log').open('w',encoding='utf-8') as log:
        subprocess.run(command,cwd=args.output,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600)
    # Only NumPy is imported in the parent, after both Torch children exit.
    import numpy as np
    differences={}
    with (np.load(prepared/'development_predictions.npz',allow_pickle=False) as reference,
          np.load(report_path.with_suffix('.npz'),allow_pickle=False) as exported):
        if set(reference.files)!=set(exported.files):raise ValueError('Prediction fixture keys differ.')
        for name in reference.files:
            np.testing.assert_allclose(exported[name],reference[name],rtol=2e-5,atol=2e-5)
            differences[name]=float(np.max(np.abs(exported[name]-reference[name])))
    report=read(report_path)
    if report['status']!='PASS' or report['history']!=4 or not report['isolated_imports_pass']:
        raise ValueError('Standalone interface check did not pass.')
    for name,digest in manifest['bundle_sha256'].items():
        if sha(prepared/'submission'/name)!=digest:raise ValueError('Bundle changed during checks.')
    if sha(frozen_path)!=old_manifest_sha:raise ValueError('Frozen selection changed.')
    if submission_snapshot()!=old_submission:raise ValueError('Original submission changed.')
    result={'status':'PASS','candidate':args.candidate,'history':4,'device':args.device,
            'weights_sha256':manifest['weights_sha256'],'bundle_sha256':manifest['bundle_sha256'],
            'fixture_sha256':manifest['fixture_sha256'],'development_prediction_max_abs_difference':differences,
            'gpu_limits_certified':bool(report['gpu_limits_pass']) if args.device.startswith('cuda') else False,
            'report':report,'original_submission_unchanged':True,
            'original_submission_present':old_submission is not None,
            'original_submission_matches_frozen_manifest':bool(old_submission is not None and
                 all(old_submission.get(name)==digest for name,digest in frozen['bundle_sha256'].items())),
            'test_opened':False,
            'source_sha256':{str(path.relative_to(PROJECT_ROOT)).replace('\\','/'):sha(path) for path in
                             (Path(__file__).resolve(),worker,PROJECT_ROOT/'scripts/package_interaction_submission.py',
                              PROJECT_ROOT/'scripts/audits/prepare_interaction_interface.py')},
            'note':'Candidate export only; no training, test access, root replacement or promotion. CPU checks do not certify GPU limits.'}
    (args.output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
