"""Read train/val episode headers before loading a large training split.

No test files or trajectory arrays are opened. Full training/pilot modes must
match the metadata counts, contiguous shard names and episode count per shard.
Partial local copies remain usable only in explicitly bounded smoke mode.
"""

from pathlib import Path

import numpy as np


def inspect_training_splits(root, expected_counts, *, require_complete=False, shard_size=1000):
    if shard_size < 1:
        raise ValueError('shard_size must be positive.')
    result = {'splits': {}, 'trajectory_arrays_read': False, 'test_files_opened': False}
    for split in ('train', 'val'):
        paths = sorted((Path(root) / split).glob('shard_*.npz'))
        if not paths:
            raise FileNotFoundError(f'No training input shards: {Path(root) / split}')
        expected = expected_counts.get(split)
        if require_complete:
            if type(expected) is not int or expected < 1:
                raise ValueError(f'Missing valid metadata count for {split}.')
            names = [f'shard_{i:05d}.npz' for i in range((expected + shard_size - 1)//shard_size)]
            if [p.name for p in paths] != names:
                raise ValueError(f'{split}: expected complete contiguous shards ({len(names)} files); '
                                 f'found {len(paths)}. Metadata alone is not a complete dataset.')
        counts = {}
        for i, path in enumerate(paths):
            with np.load(path, allow_pickle=False) as saved:
                header = saved['ep_template']
            if header.ndim != 1 or header.dtype != np.int8 or len(header) < 1:
                raise ValueError(f'{path}: invalid episode header.')
            count = len(header)
            if require_complete and count != min(shard_size, expected-i*shard_size):
                raise ValueError(f'{path}: episode count does not match the formal shard size.')
            counts[path.name] = count
        actual = sum(counts.values())
        if require_complete and actual != expected:
            raise ValueError(f'{split}: found {actual} episodes, expected {expected}.')
        result['splits'][split] = {'episodes': actual, 'metadata_episodes': expected,
                                    'matches_metadata': actual == expected, 'shard_episodes': counts}
    result['complete_train_val'] = all(s['matches_metadata'] for s in result['splits'].values())
    return result
