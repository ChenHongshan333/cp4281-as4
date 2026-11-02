"""Write quality-filtered shards. Counts and output root must be explicit.

This module does not import PyTorch. A benchmark is capped at 2000 episodes;
formal generation requires the explicit --purpose dataset option.
"""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import time

from rigid_sim.episode_generator import GenerationStats, generate_episode
from rigid_sim.quality_checks import LIMITS
from rigid_sim.shard_io import QA_KEYS, SCENE_TYPES, episode_arrays, pack_shard, write_shard
from rigid_sim.simulation_settings import SETTINGS

SHARD_SIZE = 1000
SPLITS = ('train', 'val', 'test')


def write_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def build_dataset(root, counts, *, seed=4281, purpose='benchmark', progress_every=50):
    counts = {split: counts.get(split, 0) for split in SPLITS}
    if any(not isinstance(n, int) or n < 0 for n in counts.values()) or not sum(counts.values()) or seed < 0:
        raise ValueError('Expected nonnegative integer counts, a nonempty dataset, and a nonnegative seed.')
    if purpose not in ('benchmark', 'dataset'):
        raise ValueError('Unknown generation purpose.')
    if purpose == 'benchmark' and sum(counts.values()) > 2000:
        raise ValueError('Benchmarks are limited to 2000 episodes; formal generation is a separate operation.')
    if purpose == 'dataset' and any(n % SHARD_SIZE for n in counts.values()):
        raise ValueError('Formal split counts must be multiples of 1000.')
    root = Path(root).resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError(f'Output root must be empty: {root}')
    root.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        (root / split).mkdir()
    stats = GenerationStats()
    metadata = {
        'schema_version': 1, 'purpose': purpose, 'status': 'in_progress', 'seed': seed,
        'split_codes': {'train': 0, 'val': 1, 'test': 2}, 'requested_counts': counts,
        'generated_counts': {split: 0 for split in SPLITS}, 'shard_size': SHARD_SIZE,
        'compression': 'NumPy savez_compressed (ZIP DEFLATE)',
        'simulation': SETTINGS.metadata(), 'quality_limits': LIMITS.metadata(),
        'particle_convention': {'shape_dtype': 'float32', 'boundary_spacing_m': 0.05,
                                'interior_base_spacing_m': 0.05, 'interior_increment_m': 0.001,
                                'max_particles': 256, 'interior_order': 'y then x'},
        'optional_replay_arrays': ['body_construct_pose0: float64 [B,3]',
                                    'hinge_construct_local: float64 [H,2,2]',
                                    'pin_construct_local: float64 [P,2]'],
        'shards': [], 'split_statistics': {},
    }
    timings = {'generation_s': 0.0, 'conversion_pack_s': 0.0, 'write_s': 0.0,
               'generation_by_type': {kind: {'episodes': 0, 'seconds': 0.0} for kind in SCENE_TYPES}}
    started = time.perf_counter()
    write_json(root / 'meta.json', metadata)
    fields = ['split', 'index', 'attempt', 'scene_type', 'dynamic_objects', 'generation_s', *QA_KEYS]
    completed = 0
    with (root / 'attempts.jsonl').open('w', encoding='utf-8') as attempt_log, \
            (root / 'accepted.csv').open('w', newline='', encoding='utf-8') as accepted_log:
        accepted_csv = csv.DictWriter(accepted_log, fieldnames=fields)
        accepted_csv.writeheader()
        for split, count in counts.items():
            entries = []
            kinds, object_counts, shapes = Counter(), Counter(), Counter()
            with_hinges, with_pins = 0, 0
            for index in range(count):
                before = time.perf_counter()
                accepted = generate_episode(seed=seed, split=split, index=index, stats=stats)
                generation_s = time.perf_counter() - before
                timings['generation_s'] += generation_s
                kind = accepted.generated.plan.scene_type
                timings['generation_by_type'][kind]['episodes'] += 1
                timings['generation_by_type'][kind]['seconds'] += generation_s
                before = time.perf_counter()
                entry = episode_arrays(accepted)
                entries.append(entry)
                timings['conversion_pack_s'] += time.perf_counter() - before
                for attempt in accepted.attempts:
                    attempt_log.write(json.dumps(attempt.to_dict(), allow_nan=False) + '\n')
                accepted_csv.writerow(dict(split=split, index=index, attempt=accepted.generated.attempt,
                                            scene_type=kind, dynamic_objects=len(entry['traj']),
                                            generation_s=generation_s, **accepted.qa))
                kinds[kind] += 1
                object_counts[len(entry['traj'])] += 1
                shapes.update(accepted.generated.plan.objects[i].geometry.kind for i in range(len(entry['traj'])))
                with_hinges += int(bool(len(entry['hinge_body'])))
                with_pins += int(bool(len(entry['pin_body'])))
                del accepted
                completed += 1
                if progress_every and completed % progress_every == 0:
                    elapsed = time.perf_counter() - started
                    print(f'{completed}/{sum(counts.values())} accepted | {elapsed:.1f}s | '
                          f'{elapsed/completed:.3f}s/episode | QA rejects {stats.quality_rejected}', flush=True)
                if len(entries) == SHARD_SIZE or index + 1 == count:
                    before = time.perf_counter()
                    arrays = pack_shard(entries)
                    timings['conversion_pack_s'] += time.perf_counter() - before
                    shard_index = index // SHARD_SIZE
                    path = root / split / f'shard_{shard_index:05d}.npz'
                    before = time.perf_counter()
                    size = write_shard(path, arrays)
                    write_s = time.perf_counter() - before
                    timings['write_s'] += write_s
                    metadata['shards'].append({'path': str(path.relative_to(root)).replace('\\', '/'),
                                               'episodes': len(entries), 'bytes': size,
                                               'array_payload_bytes': sum(a.nbytes for a in arrays.values()),
                                               'write_s': write_s})
                    metadata['generated_counts'][split] = index + 1
                    metadata['generation'] = stats.summary()
                    write_json(root / 'meta.json', metadata)
                    entries.clear()
                    del arrays
            metadata['split_statistics'][split] = {
                'episodes': count, 'scene_counts': dict(kinds), 'object_count_counts': dict(object_counts),
                'shape_counts': dict(shapes), 'episodes_with_hinges': with_hinges, 'episodes_with_pins': with_pins,
            }
    metadata['generation'] = stats.summary()
    metadata['status'] = 'complete'
    timings['total_s'] = time.perf_counter() - started
    metadata['timings'] = timings
    write_json(root / 'meta.json', metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--train', type=int, required=True)
    parser.add_argument('--val', type=int, required=True)
    parser.add_argument('--test', type=int, required=True)
    parser.add_argument('--seed', type=int, default=4281)
    parser.add_argument('--purpose', choices=['benchmark', 'dataset'], default='benchmark')
    args = parser.parse_args()
    result = build_dataset(args.root, {'train': args.train, 'val': args.val, 'test': args.test},
                           seed=args.seed, purpose=args.purpose)
    print(json.dumps({'root': str(args.root.resolve()), 'counts': result['generated_counts'],
                      'timings': result['timings'], 'generation': result['generation']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
