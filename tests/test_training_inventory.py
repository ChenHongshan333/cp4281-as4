"""Reject incomplete or miscounted full data before expensive dataset loading."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from learned_sim.training_inventory import inspect_training_splits
from rigid_sim.paths import TEMP_DIR


class TrainingInventoryTests(unittest.TestCase):
    def setUp(self):
        TEMP_DIR.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=TEMP_DIR)
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def shard(self, split, index, count):
        path = self.root / split / f'shard_{index:05d}.npz'
        path.parent.mkdir(exist_ok=True)
        # Header-only archives prove that no trajectory array is required/read.
        np.savez(path, ep_template=np.zeros(count, dtype=np.int8))
        return path

    def test_complete_counts_and_header_only_read_do_not_open_test(self):
        self.shard('train', 0, 2)
        self.shard('train', 1, 1)
        self.shard('val', 0, 2)
        (self.root / 'test').mkdir()
        (self.root / 'test/shard_00000.npz').write_bytes(b'not an archive')
        result = inspect_training_splits(self.root, {'train': 3, 'val': 2}, require_complete=True, shard_size=2)
        self.assertTrue(result['complete_train_val'])
        self.assertEqual(result['splits']['train']['episodes'], 3)
        self.assertFalse(result['trajectory_arrays_read'])
        self.assertFalse(result['test_files_opened'])

    def test_formal_metadata_does_not_make_partial_files_complete(self):
        self.shard('train', 0, 2)
        self.shard('val', 0, 2)
        with self.assertRaisesRegex(ValueError, 'complete contiguous'):
            inspect_training_splits(self.root, {'train': 4, 'val': 2}, require_complete=True, shard_size=2)
        partial = inspect_training_splits(self.root, {'train': 4, 'val': 2})
        self.assertFalse(partial['complete_train_val'])

    def test_missing_indices_and_wrong_per_shard_counts_are_rejected(self):
        self.shard('train', 0, 1)
        second = self.shard('train', 2, 2)
        self.shard('val', 0, 2)
        with self.assertRaisesRegex(ValueError, 'contiguous'):
            inspect_training_splits(self.root, {'train': 4, 'val': 2}, require_complete=True, shard_size=2)
        second.rename(second.with_name('shard_00001.npz'))
        with self.assertRaisesRegex(ValueError, 'episode count'):
            inspect_training_splits(self.root, {'train': 4, 'val': 2}, require_complete=True, shard_size=2)


if __name__ == '__main__':
    unittest.main()
