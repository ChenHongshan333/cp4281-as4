"""Analytic metrics and evaluation protocol checks; no engine or training."""

from dataclasses import replace
import unittest

import numpy as np
import torch

from learned_sim.evaluation import (DiagnosticBaseline, evaluate_one_frame,
                                    evaluate_rollout, sample_windows)
from learned_sim.metrics import (baseline_pose, body_error, episode_particles,
                                 one_frame_ratio, rollout_scores, scene_error)
from rigid_sim.rigid_data import RigidBodyDataset
from tests.test_predict import scene_fixture


def episodes_fixture(speeds=(0., .01, .1)):
    episodes = []
    for i, speed in enumerate(speeds):
        scene = scene_fixture(i % 4 + 1)
        traj = np.zeros((len(scene.dynamic), 300, 3), dtype=np.float32)
        traj[:, :, 0] = np.arange(300) * speed
        episodes.append(replace(scene, traj=traj))
    return episodes


def dataset_fixture(episodes, history, mode='window', start=10):
    # Exercise the actual assignment __getitem__, __len__ and collate using
    # analytic in-memory episodes, without running a physical data generator.
    dataset = object.__new__(RigidBodyDataset)
    dataset.episodes, dataset.mode = episodes, mode
    dataset.history, dataset.horizon, dataset.start = history, 1, start
    dataset.windows_per_episode = 300 - history
    return dataset


class HoldPredictor:
    def __init__(self, history=2):
        self.history = history
        self.inputs = []

    def step(self, batch):
        assert set(batch) == {'history', 'mask', 'scenes'}
        assert all(scene.traj is None for scene in batch['scenes'])
        assert batch['history'].untyped_storage().nbytes() == (
            batch['history'].numel() * batch['history'].element_size())
        self.inputs.append(batch['history'][0, 0, :, 0].clone())
        return batch['history'][:, :, -1].clone()


class MetricsTests(unittest.TestCase):
    def test_translation_identity_and_full_turn(self):
        for count in (1, 2, 3):
            points = episode_particles(scene_fixture(count))[-1]
            target = np.array([.7, 1., .4])
            self.assertEqual(body_error(target, target, points), 0)
            self.assertAlmostEqual(body_error(target + [.001, 0, 0], target, points), .001, places=12)
            self.assertAlmostEqual(body_error(target + [0, 0, 2 * np.pi], target, points), 0, places=12)

    def test_rotation_uses_corresponding_particles_and_euclidean_distance(self):
        points = np.array([[1., 0], [0., 2]])
        self.assertAlmostEqual(body_error([0, 0, np.pi / 2], [0, 0, 0], points),
                               1.5 * np.sqrt(2), places=12)

    def test_equal_body_weighting_and_no_padding(self):
        points = [np.zeros((1, 2)), np.zeros((100, 2))]
        target = np.zeros((2, 3))
        prediction = np.array([[1., 0, 0], [3., 0, 0]])
        self.assertEqual(scene_error(prediction, target, points), 2)
        with self.assertRaises(ValueError):
            scene_error(np.zeros((4, 3)), np.zeros((4, 3)), points)

    def test_baseline_gravity_and_unwrapped_spin(self):
        history = np.array([[1., 3., 7.], [2., 4., 8.]])
        np.testing.assert_allclose(baseline_pose(history), [3., 5. - 10 / 3600, 9.])
        np.testing.assert_allclose(baseline_pose(np.zeros((1, 2, 3))), [[0, -10 / 3600, 0]])
        with self.assertRaises(ValueError):
            baseline_pose(np.zeros((1, 1, 3)))

    def test_e1_is_ratio_of_totals_including_zero_baseline_windows(self):
        self.assertAlmostEqual(one_frame_ratio([.1, 1., .2], [0., 8., 2.8]), 1.3 / 10.8)
        self.assertEqual(one_frame_ratio([0, 0], [0, 1]), 0)
        with self.assertRaisesRegex(ValueError, 'undefined'):
            one_frame_ratio([0, 0], [0, 0])

    def test_er_uses_median_of_episode_time_means(self):
        errors = np.zeros((3, 290))
        errors[0, :145] = 8
        errors[1, 145:] = 8
        errors[2] = 80
        # Episode scores 50%, 50%, 1000%; median-per-frame would be 100%.
        self.assertEqual(rollout_scores(errors)['er_percent'], 50)
        self.assertEqual(rollout_scores(np.full((2, 290), .16))['er_percent'], 2)

    def test_window_sampling_is_repeatable_uniform_range_and_history_independent(self):
        pairs = sample_windows(3, 20_000, seed=4281)
        np.testing.assert_array_equal(pairs, sample_windows(3, 20_000, seed=4281))
        self.assertEqual(set(pairs[:, 0]), {0, 1, 2})
        self.assertEqual(pairs[:, 1].min(), 9)
        self.assertEqual(pairs[:, 1].max(), 298)
        a = HoldPredictor(history=1)
        b = HoldPredictor(history=10)
        episodes = episodes_fixture()
        _, da = evaluate_one_frame(a, dataset_fixture(episodes, 1), windows=30)
        _, db = evaluate_one_frame(b, dataset_fixture(episodes, 10), windows=30)
        np.testing.assert_array_equal(da['windows'], db['windows'])
        # A one-scene batch lets us match every received history to its sampled t.
        predictor = HoldPredictor(history=4)
        _, details = evaluate_one_frame(predictor, dataset_fixture(episodes[:1], 4),
                                        windows=8, batch_size=1)
        for received, (_, t) in zip(predictor.inputs, details['windows']):
            np.testing.assert_array_equal(received, episodes[0].traj[0, t-3:t+1, 0])

    def test_diagnostic_baseline_e1_is_exactly_one_on_true_history(self):
        result, _ = evaluate_one_frame(DiagnosticBaseline(), dataset_fixture(episodes_fixture(), 2),
                                       windows=71, batch_size=7)
        self.assertEqual(result['e1'], 1)

    def test_h1_model_still_gets_two_true_frames_in_baseline_denominator(self):
        episodes = episodes_fixture((.01,))
        result, details = evaluate_one_frame(HoldPredictor(history=1), dataset_fixture(episodes, 1),
                                             windows=10, batch_size=3)
        expected = []
        points = episode_particles(episodes[0])
        for _, t in details['windows']:
            ep = episodes[0]
            expected.append(scene_error(baseline_pose(ep.traj[:, t-1:t+1]), ep.traj[:, t+1], points))
        np.testing.assert_allclose(details['baseline_errors_m'], expected)
        self.assertGreater(result['e1'], 1)

    def test_full_rollout_uses_predictions_without_teacher_forcing(self):
        episodes = episodes_fixture((.01,))
        predictor = HoldPredictor(history=3)
        result, details = evaluate_rollout(predictor, dataset_fixture(episodes, 3, mode='episode'),
                                           batch_size=1)
        self.assertEqual(len(predictor.inputs), 290)
        np.testing.assert_allclose(predictor.inputs[0], [.07, .08, .09])
        np.testing.assert_allclose(predictor.inputs[1], [.08, .09, .09])
        np.testing.assert_allclose(predictor.inputs[2], [.09, .09, .09])
        np.testing.assert_allclose(details['frame_errors_m'][0], .01 * np.arange(1, 291), atol=2e-7)
        self.assertAlmostEqual(result['er_percent'], 100 * .01 * 145.5 / 8, places=5)
        self.assertEqual(details['frames'][0], 10)
        self.assertEqual(details['frames'][-1], 299)
        self.assertAlmostEqual(details['time_seconds'][-1], 299 / 60)

    def test_episode_median_and_batch_size_do_not_reweight_scenes(self):
        episodes = episodes_fixture()
        dataset = dataset_fixture(episodes, 2, mode='episode')
        a, da = evaluate_rollout(HoldPredictor(), dataset, batch_size=1)
        b, db = evaluate_rollout(HoldPredictor(), dataset, batch_size=2)
        self.assertAlmostEqual(a['er_percent'], 18.1875, places=4)
        self.assertEqual(a['er_percent'], b['er_percent'])
        np.testing.assert_allclose(da['frame_errors_m'], db['frame_errors_m'])

    def test_rollout_does_not_mutate_ground_truth(self):
        episodes = episodes_fixture((.01,))
        original = episodes[0].traj.copy()
        evaluate_rollout(HoldPredictor(), dataset_fixture(episodes, 2, mode='episode'))
        np.testing.assert_array_equal(episodes[0].traj, original)

    def test_wrong_shapes_nonfinite_predictions_and_wrong_start_fail(self):
        episodes = episodes_fixture((.01,))
        class Broken:
            history = 2
            def step(self, batch):
                return torch.full((1, 4, 3), float('nan'))
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            evaluate_one_frame(Broken(), dataset_fixture(episodes, 2), windows=1)
        class WrongShape(Broken):
            def step(self, batch):
                return torch.zeros(1, 3, 3)
        with self.assertRaisesRegex(ValueError, 'torch.Tensor'):
            evaluate_one_frame(WrongShape(), dataset_fixture(episodes, 2), windows=1)
        with self.assertRaisesRegex(ValueError, 'frame 10'):
            evaluate_rollout(HoldPredictor(), dataset_fixture(episodes, 2, mode='episode', start=2))
        with self.assertRaisesRegex(ValueError, '290'):
            rollout_scores(np.zeros((1, 289)))


if __name__ == '__main__':
    unittest.main()
