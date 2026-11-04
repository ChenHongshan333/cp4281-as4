"""Verify downloaded holdout metrics, frozen candidates and original episode IDs.

Recomputes E1/ER from saved error arrays without model inference or test data.
Only locally available validation shards can be independently hash-verified.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import zipfile

import numpy as np

from learned_sim.evaluation import sample_windows
from learned_sim.metrics import one_frame_ratio, rollout_scores
from rigid_sim.paths import PROJECT_ROOT, MATPLOTLIB_DIR
from scripts.evaluate import sha256


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check(run_dir, data_root, archive_path, log):
    manifest, comparison = [read(run_dir/name) for name in ('manifest.json','comparison.json')]
    if comparison['status'] != 'complete' or comparison['smoke'] or manifest['smoke']:
        raise ValueError('Expected completed formal holdout evaluation.')
    if (manifest['split'],manifest['episode_start'],manifest['episode_stop_exclusive'],manifest['windows']) != ('val',200,5000,100000):
        raise ValueError('Unexpected holdout scope.')
    if manifest['excluded_selection_episodes'] != [0,200]:
        raise ValueError('Selection prefix differs.')
    transcript = log.read_text(encoding='utf-8')
    start = transcript.rfind('\n{\n')
    if start < 0 or json.loads(transcript[start+1:]) != comparison:
        raise ValueError('Final log JSON differs from comparison.json.')
    if sha256(data_root/'meta.json') != manifest['meta_sha256']:
        raise ValueError('Local metadata differs.')
    verified = {}
    for path in sorted((data_root/'val').glob('shard_*.npz')):
        if sha256(path) != manifest['val_shard_sha256'].get(path.name):
            raise ValueError('Local validation shard differs.')
        verified[path.name] = sha256(path)
    with zipfile.ZipFile(archive_path) as archive:
        for name,digest in manifest['source_sha256'].items():
            if sha256(PROJECT_ROOT/name) != digest or hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError(f'Source differs: {name}')
        launch = archive.read('cluster/evaluate_holdout.sbatch')
        if launch != (run_dir/'launch.sbatch').read_bytes():
            raise ValueError('Launch script differs from packaged script.')
    pairs = sample_windows(4800,100000,manifest['seed'])
    global_pairs = pairs.copy()
    global_pairs[:,0] += 200
    pair_hash = hashlib.sha256(global_pairs.tobytes()).hexdigest()
    if pair_hash != comparison['pair_sha256']:
        raise ValueError('Global pair identities differ.')
    common_baseline = None
    checked = {}
    if set(comparison['candidates']) != set(manifest['candidates']) or len(comparison['candidates']) != 4:
        raise ValueError('Candidate set differs.')
    for name,row in comparison['candidates'].items():
        output = run_dir/name
        if read(output/'scores.json') != row:
            raise ValueError('Candidate score file differs from comparison.')
        if sha256(output/'weights/model.pt') != row['weights_sha256'] or row['weights_sha256'] != manifest['candidates'][name]['sha256']:
            raise ValueError('Frozen candidate weights differ.')
        with np.load(output/'e1_windows.npz') as saved:
            if not np.array_equal(saved['windows'],pairs) or not np.array_equal(saved['global_windows'],global_pairs):
                raise ValueError('E1 local/global pairs differ or overlap selection prefix.')
            errors,baseline = saved['model_errors_m'],saved['baseline_errors_m']
            if errors.shape != (100000,):
                raise ValueError('Incomplete E1 error array.')
            if common_baseline is None:
                common_baseline = baseline.copy()
            elif not np.array_equal(baseline,common_baseline):
                raise ValueError('Candidate baseline arrays differ.')
            e1 = one_frame_ratio(errors,baseline)
            np.testing.assert_allclose(e1,row['e1']['e1'],rtol=1e-12)
            np.testing.assert_allclose([errors.sum(),baseline.sum()],
                                       [row['e1']['model_total_scene_error_m'],row['e1']['baseline_total_scene_error_m']],rtol=1e-12)
        with np.load(output/'rollout_errors.npz') as saved:
            if not np.array_equal(saved['global_episode_ids'],np.arange(200,5000)) or saved['frame_errors_m'].shape != (4800,290):
                raise ValueError('Incomplete or incorrect rollout episode range.')
            scores = rollout_scores(saved['frame_errors_m'])
            for key,value in scores.items():
                np.testing.assert_allclose(saved[key],value,rtol=1e-12)
            np.testing.assert_allclose(scores['er_percent'],row['rollout']['er_percent'],rtol=1e-12)
        rows = read(output/'diagnostic_episodes.json')
        if [r['global_episode'] for r in rows] != list(range(200,5000)):
            raise ValueError('Diagnostic rows omit or duplicate episodes.')
        np.testing.assert_allclose([r['er_percent'] for r in rows],scores['episode_scores_percent'],rtol=1e-12)
        ground = np.mean([r['pred_fraction_ground_penetration_m_above_2cm'] for r in rows])
        np.testing.assert_allclose(ground,row['ground_fraction_above_2cm'],rtol=1e-12)
        diagnostic = read(output/'diagnostics.json')
        for kind in diagnostic['examples']:
            with np.load(output/f'example_{kind}.npz') as saved:
                if int(saved['global_episode']) != int(saved['episode'])+200:
                    raise ValueError('Failure example original episode ID differs.')
        checked[name] = {'e1':e1,'er_percent':scores['er_percent'],'ground_fraction_above_2cm':float(ground),
                         'weights_sha256':row['weights_sha256'],'e1_margin_below_one_third':1/3-e1}
    return {'status':'PASS','host':manifest['host'],'gpu':manifest['gpu'],'candidates':checked,
            'e1_windows_per_candidate':100000,'rollout_episodes_per_candidate':4800,
            'episode_start':200,'episode_stop_exclusive':5000,'selection_overlap':False,
            'pair_sha256':pair_hash,'local_val_shards_verified':verified,
            'unavailable_local_val_shards':sorted(set(manifest['val_shard_sha256'])-set(verified)),
            'source_archive_verified':True,'log_matches_comparison':True,'test_files_opened':False,
            'note':'Saved errors recomputed; no new inference or training. Only available local val shards independently hashed.'}


def plot(run_dir, output):
    os.environ['MPLCONFIGDIR'] = str(MATPLOTLIB_DIR)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    comparison = read(run_dir/'comparison.json')
    fig,axes = plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for name in comparison['candidates']:
        label = {'constant10k':'10k','constant30k_best_e1':'26k (E1 selected)',
                 'constant30k_best_er':'21k (ER selected)','constant30k_latest':'30k (latest)'}[name]
        diag = read(run_dir/name/'diagnostics.json')
        groups = diag['one_frame']['by_scene']
        axes[0].plot(list(groups),[group['e1'] for group in groups.values()],marker='o',ms=3,label=label)
        with np.load(run_dir/name/'rollout_errors.npz') as saved:
            axes[1].plot(saved['time_seconds'],saved['mean_error_m'],label=label)
    axes[0].axhline(1/3,color='black',ls=':',label='1/3 threshold')
    axes[0].set(title='E1 by scene: same 100,000 windows',ylabel='Error ratio')
    axes[0].tick_params(axis='x',labelrotation=35)
    axes[1].set(title='Rollout: mean particle error across 4,800 episodes',xlabel='Episode time (s)',ylabel='Scene error (m)')
    for axis in axes:
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    fig.suptitle('Validation episodes 200..4999; fixed candidates',fontsize=12)
    fig.savefig(output/'comparison.png',dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',required=True,type=Path)
    parser.add_argument('--data-root',required=True,type=Path)
    parser.add_argument('--source-archive',required=True,type=Path)
    parser.add_argument('--log',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(args.data_root.resolve()):
        parser.error('Choose a fresh analysis directory outside the dataset.')
    result = check(args.run_dir,args.data_root,args.source_archive,args.log)
    args.output.mkdir(parents=True)
    (args.output/'integrity.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    plot(args.run_dir,args.output)
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
