"""Verify downloaded GPU bundle artifacts, then replay the bundle on CPU.

The parent remains free of PyTorch while the isolated worker executes.
No dataset loading, test access, training, freezing or root replacement.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from scripts.package_interaction_submission import source_files

PROJECT_ROOT=Path(__file__).resolve().parents[2]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def check(value,message):
    if not value:raise ValueError(message)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interface-run',type=Path,required=True)
    parser.add_argument('--validation-run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    check(not args.output.exists(),'Use a fresh audit output.')
    root=args.interface_run;prepared=root/'prepared';bundle=prepared/'submission'
    result=read(root/'comparison.json');report=read(root/'interface.json')
    export=read(prepared/'export_manifest.json')
    check(result['status']=='PASS' and result['candidate']=='distance_47500' and result['history']==4,'Wrong interface candidate')
    check(result['device'].startswith('cuda') and result['gpu_limits_certified'],'Missing GPU certification')
    check(result['report']==report and report['status']=='PASS' and report['history']==4,'GPU report mismatch')
    check(report['isolated_imports_pass'] and report['gpu_limits_pass'],'Isolation/GPU limits failed')
    check(not result['test_opened'] and result['original_submission_unchanged'],'Unexpected source/test changes')
    check(export['candidate']=='distance_47500' and export['step']==47500 and export['parameters']==80451,'Export identity differs')
    check(result['bundle_sha256']==export['bundle_sha256'] and len(result['bundle_sha256'])==7,'Bundle manifests differ')
    check({p.name for p in bundle.iterdir()}==set(result['bundle_sha256']),'Unexpected bundle contents')
    for name,digest in result['bundle_sha256'].items():
        check(sha(bundle/name)==digest,'Bundle file differs: '+name)
    for source in (result,export):
        for name,digest in source['source_sha256'].items():
            check(sha(PROJECT_ROOT/name)==digest,'Source differs: '+name)
    expected=source_files()
    for name,data in expected.items():
        if name in ('predict.py','model.py'):
            # Python 3.11/3.12 may pretty-print differently; compare ASTs.
            check(ast.dump(ast.parse(data),include_attributes=False)==
                  ast.dump(ast.parse((bundle/name).read_bytes()),include_attributes=False),'Exported semantics differ: '+name)
        else:check((bundle/name).read_bytes()==data,'Copied helper differs: '+name)
    validation=read(args.validation_run/'comparison.json')
    selected=validation['candidates']['distance_47500']
    check(selected['weights_sha256']==result['weights_sha256']==export['weights_sha256'],'Validation/export weights differ')
    check(sha(args.validation_run/'distance_47500/weights/model.pt')==result['weights_sha256'],'Source validation weights differ')
    check(sha(args.validation_run/'comparison.json')==export['validation_comparison_sha256'],'Validation provenance differs')
    check(sha(prepared/'fixtures.json')==result['fixture_sha256']==export['fixture_sha256'],'Fixture hash differs')
    check(sha(prepared/'development_predictions.npz')==export['reference_predictions_sha256'],'Reference prediction file differs')
    check(sha(root/'launch.sbatch')==sha(PROJECT_ROOT/'cluster/check_interaction_interface.sbatch'),'Launch script differs')
    text=(root.parent/(root.name+'.log')).read_text(encoding='utf-8')
    starts=list(re.finditer(r'(?m)^\{\n  "status": "PASS",\n  "candidate": "distance_47500",',text))
    check(bool(starts),'Final terminal comparison missing')
    logged,_=json.JSONDecoder().raw_decode(text[starts[-1].start():])
    check(logged==result,'Terminal comparison differs')
    memory=report['gpu_memory']
    samples=[m for m in memory['process_memory_samples_mib'] if m is not None]
    check(samples and max(samples)<24*1024 and memory['peak_reserved_mib']<24*1024,'GPU memory limits differ')
    for name in ('mixed256','four256'):
        timing=report['timings'][name]
        check(timing['calls']==50 and timing['warmup_calls']==5 and 0<timing['mean_seconds']<1,'GPU timing limit differs')
    check(set(report['checks']['mixed256']['object_counts'])=={1,2,3,4} and
          len(report['checks']['mixed256']['scene_types'])==7,'Mixed fixture coverage differs')
    fixture=read(prepared/'fixtures.json')
    check(set(fixture)=={'single','small','mixed256','four256'},'Fixture set differs')
    for batch in fixture.values():
        check(all(scene['traj'] is None for scene in batch['scenes']),'Fixture contains future trajectories')
    args.output.mkdir(parents=True)
    replay=args.output/'cpu_replay.json'
    with (args.output/'worker.log').open('w',encoding='utf-8') as log:
        subprocess.run([sys.executable,'-I','-B',str(PROJECT_ROOT/'scripts/audits/bundle_worker.py'),
                        '--bundle',str(bundle.resolve()),'--fixture',str((prepared/'fixtures.json').resolve()),
                        '--device','cpu','--output',str(replay.resolve())],cwd=args.output,
                       stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600)
    import numpy as np
    differences={}
    with (np.load(root/'interface.npz',allow_pickle=False) as gpu,
          np.load(prepared/'development_predictions.npz',allow_pickle=False) as development,
          np.load(replay.with_suffix('.npz'),allow_pickle=False) as cpu):
        check(set(gpu.files)==set(cpu.files)==set(development.files)==set(fixture),'Saved fixture outputs differ')
        for name in gpu.files:
            expected_shape=(len(fixture[name]['history']),4,3)
            check(gpu[name].shape==cpu[name].shape==expected_shape,'Prediction shape differs')
            np.testing.assert_allclose(gpu[name],development[name],rtol=2e-5,atol=2e-5)
            recorded=float(np.max(np.abs(gpu[name]-development[name])))
            check(recorded==result['development_prediction_max_abs_difference'][name],'Recorded GPU difference differs')
            np.testing.assert_allclose(cpu[name],gpu[name],rtol=2e-5,atol=2e-5)
            np.testing.assert_allclose(cpu[name],development[name],rtol=2e-5,atol=2e-5)
            differences[name]=float(np.max(np.abs(cpu[name]-gpu[name])))
    cpu_report=read(replay)
    check(cpu_report['status']=='PASS' and cpu_report['isolated_imports_pass'],'Downloaded bundle CPU replay failed')
    for name,digest in result['bundle_sha256'].items():check(sha(bundle/name)==digest,'Replay mutated bundle')
    frozen=PROJECT_ROOT/'reports/part2/final_selection.json'
    check(sha(frozen)=='467d18b1fb063fbbe0689d108f110f854af427365ed2fd5de9c889244158aeac','Original selection changed')
    for name,digest in read(frozen)['bundle_sha256'].items():
        check(sha(PROJECT_ROOT/'submission'/name)==digest,'Original root submission differs')
    audit={'status':'PASS','candidate':'distance_47500','history':4,'step':47500,
           'weights_sha256':result['weights_sha256'],'bundle_sha256':result['bundle_sha256'],
           'validation_e1':selected['e1']['e1'],'validation_er_percent':selected['rollout']['er_percent'],
           'gpu_report_verified':True,'downloaded_bundle_cpu_replay_pass':True,
           'cpu_replay_vs_gpu_max_abs_difference':differences,
           'original_submission_unchanged':True,'selection_status':'ready_for_separate_freeze_step',
           'note':'No training, test access, freezing or root replacement; GPU timings/memory verified from recorded reports, not rebenchmarked locally.'}
    (args.output/'audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(audit,indent=2),flush=True)


if __name__=='__main__':
    main()
