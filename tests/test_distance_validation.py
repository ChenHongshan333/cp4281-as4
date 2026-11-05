"""Range mapping and actual-file guards for broader validation."""

import hashlib
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

from rigid_sim.paths import TEMP_DIR
from scripts.evaluate_holdout import global_windows
from scripts.validate_distance_candidates import validation_files,validation_views


class DistanceValidationTests(unittest.TestCase):
    def plan(self):
        return {'split':'val','episode_start':200,'episodes':4800,'windows':100000}

    def dataset(self,count):
        return SimpleNamespace(episodes=list(range(count)),history=4,mode='window',start=4,
                               horizon=1,windows_per_episode=296)

    def test_global_range_excludes_selection_and_preserves_original_reader(self):
        dataset=self.dataset(5000)
        windows,episodes=validation_views(dataset,self.plan(),4800,100000,False)
        self.assertEqual((windows.episodes[0],windows.episodes[-1]),(200,4999))
        self.assertEqual(len(episodes.episodes),4800)
        self.assertEqual((windows.history,windows.windows_per_episode),(4,296))
        self.assertEqual((episodes.mode,episodes.start),('episode',10))
        self.assertEqual((len(dataset.episodes),dataset.start),(5000,4))
        local=np.array([[0,9],[4799,298]])
        np.testing.assert_array_equal(global_windows(local,200),[[200,9],[4999,298]])
        np.testing.assert_array_equal(local,[[0,9],[4799,298]])

    def test_formal_scope_is_locked_and_smoke_still_starts_at_200(self):
        for count,episodes,windows in ((1000,4800,100000),(5000,2,100000),(5000,4800,32)):
            with self.subTest(count=count,episodes=episodes,windows=windows),self.assertRaises(ValueError):
                validation_views(self.dataset(count),self.plan(),episodes,windows,False)
        windows,_=validation_views(self.dataset(1000),self.plan(),8,64,True)
        self.assertEqual((windows.episodes[0],windows.episodes[-1]),(200,207))
        with self.assertRaises(ValueError):
            validation_views(self.dataset(1000),{**self.plan(),'episode_start':0},8,64,True)
        with self.assertRaises(ValueError):
            validation_views(self.dataset(1000),self.plan(),9,64,True)

    def test_formal_requires_actual_complete_shards_and_hashes(self):
        TEMP_DIR.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TEMP_DIR) as directory:
            root=Path(directory);(root/'val').mkdir()
            # This helper verifies file identity only; the real reader checks
            # NPZ structure and loaded episode count in the end-to-end path.
            shard=root/'val/shard_00000.npz';shard.write_bytes(b'known file')
            digest=hashlib.sha256(shard.read_bytes()).hexdigest()
            expected={f'shard_{i:05d}.npz':digest for i in range(5)}
            with self.assertRaises(ValueError):validation_files(root,expected,False)
            self.assertEqual(validation_files(root,expected,True),{'shard_00000.npz':digest})
            shard.write_bytes(b'changed file')
            with self.assertRaises(ValueError):validation_files(root,expected,True)


if __name__=='__main__':
    unittest.main()
