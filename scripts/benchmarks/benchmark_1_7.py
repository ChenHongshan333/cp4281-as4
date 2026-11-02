"""Bounded section 1.7 benchmark. Never starts the formal 100000 episodes."""

from rigid_sim.paths import OUTPUTS_DIR, PROJECT_ROOT

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def memory():
    import psutil
    info = psutil.Process().memory_info()
    return {'rss_bytes': info.rss, 'peak_rss_bytes': getattr(info, 'peak_wset', info.rss),
            'system_available_bytes': psutil.virtual_memory().available}


def load_worker(root, output):
    import_started = time.perf_counter()
    import numpy as np
    import torch
    from rigid_sim.rigid_data import RigidBodyDataset, collate
    import_s = time.perf_counter() - import_started
    torch.set_num_threads(1)
    before = memory()
    started = time.perf_counter()
    windows = RigidBodyDataset(root, 'train', history=4)
    load_s = time.perf_counter() - started
    loaded = memory()
    loader = torch.utils.data.DataLoader(windows, batch_size=64, shuffle=True,
                                         num_workers=0, collate_fn=collate)
    iterator = iter(loader)
    started = time.perf_counter()
    batch = next(iterator)
    first_batch_s = time.perf_counter() - started
    batch_shape = {key: list(batch[key].shape) for key in ('history', 'target', 'mask')}
    del batch
    latencies = []
    for _ in range(min(100, max(0, len(loader) - 1))):
        started = time.perf_counter()
        batch = next(iterator)
        latencies.append(time.perf_counter() - started)
        del batch
    shuffled = memory()
    np_payload = sum(ep.traj.nbytes for ep in windows.episodes)
    # The shuffled sampler remains alive here, matching a running training loop.
    started = time.perf_counter()
    rollouts = RigidBodyDataset(root, 'val', history=4, mode='episode', start=10)
    rollout_loader = torch.utils.data.DataLoader(rollouts, batch_size=64, num_workers=0, collate_fn=collate)
    rollout_batch = next(iter(rollout_loader))
    rollout_s = time.perf_counter() - started
    result = {
        'torch_version': torch.__version__, 'torch_cpu_threads': 1, 'num_workers': 0,
        'import_torch_and_reader_s': import_s, 'train_episodes': len(windows.episodes), 'train_windows': len(windows),
        'history': 4, 'horizon': 1, 'batch_size': 64, 'train_load_s': load_s,
        'first_shuffled_batch_s': first_batch_s, 'subsequent_batches_measured': len(latencies),
        'subsequent_batch_median_s': float(np.median(latencies)) if latencies else None,
        'subsequent_batch_p95_s': float(np.quantile(latencies, 0.95)) if latencies else None,
        'window_batch_shapes': batch_shape,
        'episode_mode_load_and_first_batch_s': rollout_s,
        'episode_mode_history_shape': list(rollout_batch['history'].shape),
        'episode_mode_target_shape': list(rollout_batch['target'].shape),
        'memory_after_import': before, 'memory_after_train_load': loaded,
        'memory_with_shuffled_iterator': shuffled, 'memory_peak_at_end': memory(),
        'train_trajectory_payload_bytes': np_payload,
        'loading_note': 'Files were just written; OS file cache may be warm. GPU/model/training are not measured.',
    }
    Path(output).write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('PASS: assignment Dataset and DataLoader tested in both modes.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=OUTPUTS_DIR / 'section_1_7/benchmark_data')
    parser.add_argument('--report', type=Path, default=OUTPUTS_DIR / 'section_1_7/benchmark_report.json')
    parser.add_argument('--seed', type=int, default=4281)
    parser.add_argument('--load-worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--worker-output', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    workspace = PROJECT_ROOT
    temporary = workspace / '.tmp'
    temporary.mkdir(exist_ok=True)
    os.environ['TMP'] = os.environ['TEMP'] = str(temporary)
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    if args.load_worker:
        load_worker(args.root, args.worker_output)
        return
    import psutil
    from rigid_sim.dataset_generation import build_dataset
    counts = {'train': 1000, 'val': 50, 'test': 50}
    before = memory()
    disk_before = shutil.disk_usage(args.root.resolve().anchor)
    metadata = build_dataset(args.root, counts, seed=args.seed, purpose='benchmark')
    generation_memory = memory()
    gc.collect()
    files = [p for p in args.root.rglob('*') if p.is_file()]
    bytes_by_suffix = {}
    for path in files:
        bytes_by_suffix[path.suffix] = bytes_by_suffix.get(path.suffix, 0) + path.stat().st_size
    total_bytes = sum(path.stat().st_size for path in files)
    full_shard = next(shard for shard in metadata['shards'] if shard['episodes'] == 1000)
    aux_bytes = total_bytes - bytes_by_suffix.get('.npz', 0)
    elapsed = metadata['timings']['total_s']
    args.report.parent.mkdir(parents=True, exist_ok=True)
    worker_output = args.report.with_name('loader_benchmark.json')
    print('Generation complete. Starting the isolated CPU DataLoader measurement.', flush=True)
    child = subprocess.run([sys.executable, '-B', '-m', 'scripts.benchmarks.benchmark_1_7', '--load-worker',
                            '--root', str(args.root.resolve()), '--worker-output', str(worker_output.resolve())],
                           check=True, env=os.environ.copy(), cwd=PROJECT_ROOT)
    assert child.returncode == 0
    loader = json.loads(worker_output.read_text(encoding='utf-8'))
    n = sum(counts.values())
    dataset_increment = max(0, loader['memory_after_train_load']['rss_bytes'] - loader['memory_after_import']['rss_bytes'])
    sampler_increment = max(0, loader['memory_with_shuffled_iterator']['rss_bytes'] - loader['memory_after_train_load']['rss_bytes'])
    report = {
        'purpose': 'benchmark_only', 'formal_generation_started': False, 'seed': args.seed,
        'root': str(args.root.resolve()), 'counts': counts,
        'machine': {'python': sys.version, 'logical_cpus': psutil.cpu_count(),
                    'physical_cpus': psutil.cpu_count(logical=False), 'ram_bytes': psutil.virtual_memory().total,
                    'disk_total_bytes': disk_before.total, 'disk_free_before_bytes': disk_before.free,
                    'disk_free_after_bytes': shutil.disk_usage(args.root.resolve().anchor).free},
        'generation': {'episodes': n, 'total_s': elapsed, 'episodes_per_second': n / elapsed,
                       'seconds_per_episode': elapsed / n, 'phase_timings': metadata['timings'],
                       'attempts': metadata['generation'], 'memory_before': before, 'memory_after': generation_memory},
        'disk': {'dataset_root_bytes': total_bytes, 'bytes_by_suffix': bytes_by_suffix,
                 'shards': metadata['shards'], 'full_1000_episode_shard_bytes': full_shard['bytes'],
                 'full_1000_episode_array_payload_bytes': full_shard['array_payload_bytes']},
        'loader': loader,
        'linear_projections': {
            '100000_episodes_seconds_single_process': elapsed / n * 100000,
            '90000_train_seconds_single_process': elapsed / n * 90000,
            '5000_split_seconds_single_process': elapsed / n * 5000,
            '100_npz_shards_bytes': full_shard['bytes'] * 100,
            'auxiliary_logs_and_meta_bytes_100000': aux_bytes / n * 100000,
            'total_dataset_bytes_100000': full_shard['bytes'] * 100 + aux_bytes / n * 100000,
            'train_trajectory_payload_bytes_90000': loader['train_trajectory_payload_bytes'] * 90,
            'train_dataset_rss_increment_bytes_90000': dataset_increment * 90,
            'shuffled_sampler_rss_increment_bytes_90000': sampler_increment * 90,
            'note': 'Linear estimates for this machine and single process. RAM/RSS projections are rough; allocator overhead and background load vary. Disk uses the measured full 1000-episode shard plus observed logs. No model or GPU training memory is included.',
        },
    }
    args.report.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'benchmark_only': True, 'episodes': n, 'generation_s': elapsed,
                       'disk_bytes': total_bytes, 'full_dataset_hours_estimate': elapsed / n * 100000 / 3600,
                       'full_dataset_bytes_estimate': report['linear_projections']['total_dataset_bytes_100000'],
                       'report': str(args.report.resolve())}, indent=2), flush=True)


if __name__ == '__main__':
    main()
