"""Check that holdout slicing cannot accidentally reuse selection episodes."""

import unittest
import numpy as np

from scripts.evaluate_holdout import episode_range, global_windows
from tests.test_metrics import dataset_fixture, episodes_fixture


class HoldoutTests(unittest.TestCase):
    def test_reader_views_preserve_identity_and_window_targets(self):
        episodes = episodes_fixture() * 70
        source = dataset_fixture(episodes,2)
        view = episode_range(source,200,5,'window')
        self.assertEqual(len(view),5*298)
        self.assertEqual(len(source.episodes),210)
        self.assertIs(view[0]['scene'],episodes[200])
        self.assertIs(view[298]['scene'],episodes[201])
        np.testing.assert_array_equal(view[298]['poses'],source[201*298]['poses'])
        rollout = episode_range(source,200,5,'episode')
        self.assertEqual(rollout[0]['t'],9)
        self.assertIs(rollout[4]['scene'],episodes[204])
        self.assertEqual(rollout[0]['poses'].shape[1],292)

    def test_selection_overlap_empty_and_out_of_bounds_rejected(self):
        source = dataset_fixture(episodes_fixture()*70,2)
        for start,count in [(0,5),(199,5),(200,0),(208,3)]:
            with self.assertRaises(ValueError):
                episode_range(source,start,count,'window')

    def test_global_pair_mapping_leaves_time_and_local_pairs_unchanged(self):
        local = np.array([[0,9],[4799,298]])
        mapped = global_windows(local,200)
        np.testing.assert_array_equal(mapped,[[200,9],[4999,298]])
        np.testing.assert_array_equal(local,[[0,9],[4799,298]])


if __name__ == '__main__':
    unittest.main()
