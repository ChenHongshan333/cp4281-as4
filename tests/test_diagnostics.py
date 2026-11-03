"""Analytic checks for validation-only physical and grouped-score diagnostics."""

from dataclasses import replace
import unittest

import numpy as np

from learned_sim.diagnostics import (RolloutDiagnostics, motion_is_resting,
                                     one_frame_groups, physical_traces)
from learned_sim.evaluation import evaluate_rollout
from tests.test_metrics import HoldPredictor, dataset_fixture, episodes_fixture
from tests.test_predict import scene_fixture


def attached_scene():
    scene = scene_fixture(2)
    traj = np.zeros((2, 300, 3), dtype=np.float64)
    traj[0, :, :2] = [.9, 1.8]
    traj[1, :, :2] = [1.1, 2.2]
    return replace(scene, traj=traj)


class DiagnosticsTests(unittest.TestCase):
    def test_hinge_and_pin_use_full_body_mapping_and_world_anchors(self):
        scene = attached_scene()
        target = scene.traj[:, 10:].copy()
        predicted = target.copy()
        predicted[0, :, 0] += .03
        true = physical_traces(scene, target)
        actual = physical_traces(scene, predicted)
        np.testing.assert_allclose(true['hinge_gap_m'], 0, atol=1e-7)
        np.testing.assert_allclose(true['pin_drift_m'], 0, atol=1e-7)
        np.testing.assert_allclose(actual['hinge_gap_m'], .03, atol=1e-7)
        np.testing.assert_allclose(actual['pin_drift_m'], .03, atol=1e-7)
        self.assertEqual(actual['ground_penetration_m'].max(), 0)

    def test_floor_check_uses_outline_rather_than_center_only(self):
        scene = scene_fixture(1)
        poses = np.zeros((1, 290, 3))
        poses[:, :, 1] = -.1
        traces = physical_traces(scene, poses)
        np.testing.assert_allclose(traces['ground_penetration_m'], .3, atol=1e-7)
        self.assertFalse(traces['outside_qa_center_bounds'].any())

    def test_one_frame_groups_use_ratio_of_sums_and_report_zero_denominator(self):
        episodes = episodes_fixture((0., 0.))
        episodes = [replace(episodes[0], scene_type='drop'), replace(episodes[1], scene_type='stack')]
        details = {'windows': np.array([[0, 9], [0, 10], [1, 9]]),
                   'model_errors_m': np.array([.001, .002, .009]),
                   'baseline_errors_m': np.array([0., .003, .01])}
        groups = one_frame_groups(details, episodes)
        self.assertEqual(groups['by_scene']['drop']['e1'], 1)
        self.assertAlmostEqual(groups['by_scene']['stack']['e1'], .9)
        self.assertIsNone(groups['by_baseline_error']['at_most_0.1_mm']['e1'])
        self.assertEqual(groups['by_motion']['resting']['windows'], 3)
        self.assertEqual(groups['by_motion']['moving']['windows'], 0)

    def test_rest_labels_and_worst_example_are_explicit_and_inputs_unchanged(self):
        scene = attached_scene()
        self.assertTrue(motion_is_resting(scene.traj[:, 9:]).all())
        predicted = scene.traj[:, 10:].copy()
        predicted[0, :, 0] += .03
        original = predicted.copy()
        collector = RolloutDiagnostics()
        collector.observe(0, scene, predicted, scene.traj[:, 10:], np.full(290, .01))
        collector.observe(1, scene, predicted, scene.traj[:, 10:], np.full(290, .2))
        self.assertEqual(collector.examples['chain']['episode'], 1)
        np.testing.assert_array_equal(predicted, original)
        self.assertGreater(collector.rows[0]['pred_mean_speed_on_true_rest_m_s'], 0)
        self.assertEqual(collector.rows[0]['true_rest_scene_frames'], 290)
        self.assertEqual(collector.rows[0]['pred_fraction_hinge_gap_m_above_2cm'], 1)
        predicted[:] = 99
        self.assertFalse(np.all(collector.examples['chain']['prediction'] == 99))

    def test_rollout_observer_does_not_change_scored_results(self):
        episodes = episodes_fixture()
        dataset = dataset_fixture(episodes, 2, mode='episode')
        a, da = evaluate_rollout(HoldPredictor(), dataset, batch_size=2)
        collector = RolloutDiagnostics()
        b, db = evaluate_rollout(HoldPredictor(), dataset, batch_size=2, observer=collector.observe)
        self.assertEqual(a, b)
        np.testing.assert_array_equal(da['frame_errors_m'], db['frame_errors_m'])
        self.assertEqual(len(collector.rows), 3)


if __name__ == '__main__':
    unittest.main()
