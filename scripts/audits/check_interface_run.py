"""Audit downloaded isolated candidate bundles and GPU reports; val fixture only."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
import torch

from learned_sim.predict import Simulator
from rigid_sim.paths import PROJECT_ROOT
from scripts.evaluate import sha256
from scripts.package_submission import SOURCE_FILES


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def decode(value):
    if isinstance(value,dict) and 'array' in value:
        return np.asarray(value['array'],dtype=value['dtype']).reshape(value['shape'])
    if isinstance(value,list):
        return [decode(v) for v in value]
    return value


def check(run_dir, holdout_dir, archive_path, log):
    comparison = read(run_dir/'comparison.json')
    if comparison['status'] != 'PASS' or comparison['split'] != 'val' or comparison['test_opened']:
        raise ValueError('Expected a passing val-only interface run.')
    if sha256(run_dir/'fixtures.json') != comparison['fixture_sha256']:
        raise ValueError('Fixture hash differs.')
    fixture = read(run_dir/'fixtures.json')
    transcript = log.read_text(encoding='utf-8')
    observed = {row['candidate']:row for row in
                (json.loads(line) for line in transcript.splitlines() if line.startswith('{"candidate":'))}
    if 'Candidate interface checks PASS' not in transcript or set(observed) != set(comparison['candidates']):
        raise ValueError('Terminal log does not confirm these candidates.')
    holdout = read(holdout_dir/'comparison.json')
    results = {}
    with zipfile.ZipFile(archive_path) as archive:
        for name,digest in comparison['source_sha256'].items():
            if sha256(PROJECT_ROOT/name) != digest or hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError(f'Checker source differs: {name}')
        if (run_dir/'launch.sbatch').read_bytes() != archive.read('cluster/check_interface.sbatch'):
            raise ValueError('Launch script differs.')
        for name,row in comparison['candidates'].items():
            folder = run_dir/name
            bundle = folder/'submission'
            report = read(folder/'interface.json')
            if report != row['report'] or report != observed[name]['report']:
                raise ValueError('Individual report, comparison and terminal log disagree.')
            if report['status'] != 'PASS' or not report['gpu_limits_pass'] or not report['isolated_imports_pass']:
                raise ValueError('Candidate interface or GPU checks failed.')
            expected = holdout['candidates'][name]['weights_sha256']
            if row['weights_sha256'] != expected or sha256(bundle/'model.pt') != expected:
                raise ValueError('Weights differ from validation candidate.')
            if set(p.name for p in bundle.iterdir()) != set(SOURCE_FILES)|{'model.pt'}:
                raise ValueError('Unexpected bundle contents.')
            for filename,digest in row['bundle_sha256'].items():
                if sha256(bundle/filename) != digest:
                    raise ValueError('Bundle hash differs.')
                if filename != 'model.pt' and (bundle/filename).read_bytes() != archive.read('learned_sim/'+filename):
                    raise ValueError('Packaged runtime source differs from archive.')
            if not all(t['calls']==50 and t['mean_seconds']<1 and t['mean_below_one_second'] for t in report['timings'].values()):
                raise ValueError('Batch-256 timing exceeds limit or sample count differs.')
            memory = report['gpu_memory']
            samples = [v for v in memory['process_memory_samples_mib'] if v is not None]
            if not samples or max(samples)>=24*1024 or memory['peak_reserved_mib']>=24*1024:
                raise ValueError('GPU memory limit not established.')
            simulator = Simulator(str(bundle),device='cpu')
            differences = {}
            with np.load(folder/'interface.npz') as predictions:
                if set(predictions.files) != set(fixture):
                    raise ValueError('Prediction batch set differs.')
                for batch_name,raw in fixture.items():
                    scenes = [SimpleNamespace(**{k:decode(v) for k,v in s.items()}) for s in raw['scenes']]
                    if not all(s.traj is None for s in scenes):
                        raise ValueError('Worker fixture exposes trajectories.')
                    batch = {'history':torch.tensor(raw['history'],dtype=torch.float32),
                             'mask':torch.tensor(raw['mask'],dtype=torch.bool),'scenes':scenes}
                    actual = predictions[batch_name]
                    if actual.shape != (*batch['mask'].shape,3) or not np.isfinite(actual).all():
                        raise ValueError('Saved predictions have invalid shape or values.')
                    expected_predictions = simulator.step(batch).numpy()
                    np.testing.assert_allclose(actual,expected_predictions,rtol=2e-5,atol=2e-5)
                    differences[batch_name] = float(np.max(np.abs(actual-expected_predictions)))
            results[name] = {'weights_sha256':expected,'history':simulator.history,'isolated_bundle_verified':True,
                             'gpu_limits_pass':True,'timings':report['timings'],'gpu_memory':memory,
                             'cpu_repeat_max_absolute_difference':differences}
    return {'status':'PASS','candidates':results,'checker_source_archive_verified':True,
            'fixture_sha256':comparison['fixture_sha256'],'log_matches_reports':True,
            'test_files_opened':False,'root_submission_promoted':False,
            'note':'Downloaded bundles/reports verified; repeated CPU inference on saved val fixtures only. Process memory sampled, allocator peaks tracked; not a hidden-grader guarantee.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',required=True,type=Path)
    parser.add_argument('--holdout-dir',required=True,type=Path)
    parser.add_argument('--source-archive',required=True,type=Path)
    parser.add_argument('--log',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a fresh output report.')
    torch.set_num_threads(1)
    result = check(args.run_dir,args.holdout_dir,args.source_archive,args.log)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
