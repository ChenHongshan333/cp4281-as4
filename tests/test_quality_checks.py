"""Threshold, live-geometry, and rejection/retry checks for section 1.6."""

import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rigid_sim.episode_generator import (AttemptRecord, GenerationExhausted, GenerationStats,
                               generate_episode)
from rigid_sim.particles import particleize_scene
from rigid_sim.physical_system import PhysicalScene, record
from rigid_sim.quality_checks import (EpisodeRejected, QualityFrame, QualityMonitor, QualityTracker)
from rigid_sim.scene_templates import PlacementError, generate_scene, replay_scene


def frame_state():
    return QualityFrame(np.array([[0, -0.5, 0], [0, 1, 0]], dtype=float),
                        np.zeros((2, 3)), np.empty(0), np.empty(0), 0.0)


def fixture(velocity=(0, 0)):
    scene = PhysicalScene()
    scene.add_circle('ball', (0, 2), 0.2, velocity=velocity)
    return SimpleNamespace(scene=scene, particle_data=particleize_scene(scene))


class QualityTests(unittest.TestCase):
    def test_each_finite_rejection_rule(self):
        cases = [('hinge_gap', 'hinge_gaps', np.array([0.020001])),
                 ('pin_drift', 'pin_drifts', np.array([0.020001])),
                 ('penetration', 'penetration', 0.020001)]
        for reason, field, value in cases:
            state = frame_state()
            setattr(state, field, value)
            tracker = QualityTracker([False, True])
            self.assertIn(reason, tracker.update(0, state))
        state = frame_state()
        state.velocities[1, 0] = 20.001
        self.assertEqual(QualityTracker([False, True]).update(0, state), ('speed',))
        for x, y in [(-4.2001, 1), (4.2001, 1), (0, -0.2001), (0, 12.0001)]:
            state = frame_state()
            state.poses[1, :2] = [x, y]
            self.assertEqual(QualityTracker([False, True]).update(0, state), ('bounds',))

    def test_threshold_equality_is_allowed_and_static_bounds_are_ignored(self):
        for x, y in [(-4.2, -0.2), (4.2, 12)]:
            state = frame_state()
            state.poses[1, :2] = [x, y]
            state.velocities[1, 0] = 20
            state.hinge_gaps = np.array([0.02])
            state.pin_drifts = np.array([0.02])
            state.penetration = 0.02
            self.assertEqual(QualityTracker([False, True]).update(0, state), ())

    def test_nan_and_infinity_in_all_observations_are_rejected_safely(self):
        for value in [np.nan, np.inf, -np.inf]:
            for field in ['poses', 'velocities', 'hinge_gaps', 'pin_drifts', 'penetration']:
                state = frame_state()
                if field in ('poses', 'velocities'):
                    getattr(state, field)[1, 0] = value
                else:
                    setattr(state, field, value if field == 'penetration' else np.array([value]))
                tracker = QualityTracker([False, True])
                self.assertEqual(tracker.update(0, state), ('invalid',))
                self.assertFalse(tracker.result().accepted)
                json.dumps(tracker.result().qa, allow_nan=False)

    def test_penetration_cadence_and_incomplete_results(self):
        tracker = QualityTracker([False, True], frames=5)
        for i in range(4):
            state = frame_state()
            state.penetration = 0 if i == 0 else 0.1
            self.assertEqual(tracker.update(i, state), ())
        self.assertFalse(tracker.result().accepted)
        self.assertEqual(tracker.penetration_checks, 1)
        self.assertEqual(tracker.update(4, QualityFrame(frame_state().poses, np.zeros((2, 3)),
                                                      np.empty(0), np.empty(0), 0.1)), ('penetration',))
        self.assertEqual(tracker.result().rejection_frame, 4)
        self.assertEqual(tracker.penetration_checks, 2)

    def test_rest_fraction_requires_every_dynamic_body_and_strict_thresholds(self):
        tracker = QualityTracker([False, True, True], frames=4)
        poses = np.array([[0, -0.5, 0], [0, 1, 0], [1, 1, 0]], dtype=float)
        for i in range(4):
            velocities = np.zeros((3, 3))
            if i == 0:
                velocities[1:, 0] = 0.01
                velocities[1:, 2] = 0.04
            elif i == 1:
                velocities[2, 0] = 0.02
            elif i == 2:
                velocities[1, 2] = 0.05
            tracker.update(i, QualityFrame(poses, velocities, np.empty(0), np.empty(0), 0.0))
        self.assertTrue(tracker.result().accepted)
        self.assertEqual(tracker.result().qa['rest_frac'], 0.5)
        self.assertEqual(tracker.result().qa['max_speed'], 0.02)

    def test_real_speed_rejects_before_any_simulation_step(self):
        generated = fixture((21, 0))
        monitor = QualityMonitor(generated.scene, generated.particle_data)
        with self.assertRaises(EpisodeRejected) as caught:
            record(generated.scene, on_frame=monitor)
        self.assertEqual(caught.exception.result.reasons, ('speed',))
        self.assertEqual(caught.exception.result.rejection_frame, 0)
        self.assertEqual(generated.scene.step_count, 0)
        self.assertEqual(caught.exception.result.qa['max_speed'], 21)

    def test_dynamic_ground_and_dynamic_dynamic_penetration(self):
        for pair in (False, True):
            scene = PhysicalScene()
            scene.add_circle('a', (0, 2 if pair else 0.17), 0.2)
            if pair:
                scene.add_circle('b', (0.37, 2), 0.2)
            monitor = QualityMonitor(scene, particleize_scene(scene))
            with self.assertRaises(EpisodeRejected) as caught:
                record(scene, on_frame=monitor)
            self.assertIn('penetration', caught.exception.result.reasons)
            self.assertAlmostEqual(caught.exception.result.qa['max_penetration'], 0.03, places=6)

    def test_particle_hinge_and_pin_displacements(self):
        for kind, reason in [('chain', 'hinge_gap'), ('pinned', 'pin_drift')]:
            generated = generate_scene(kind)
            monitor = QualityMonitor(generated.scene, generated.particle_data)
            body = generated.scene.dynamic[-1 if kind == 'chain' else 0].handle
            position = np.array(tuple(body.position)) + [0.05, 0]
            body.set_transform(tuple(position), body.rotation)
            with self.assertRaises(EpisodeRejected) as caught:
                record(generated.scene, on_frame=monitor)
            self.assertIn(reason, caught.exception.result.reasons)

    def test_accepted_episode_has_300_frames_and_75_penetration_checks(self):
        generated = fixture()
        monitor = QualityMonitor(generated.scene, generated.particle_data)
        data = record(generated.scene, on_frame=monitor)
        result = monitor.result()
        self.assertTrue(result.accepted)
        self.assertEqual(result.frames_checked, 300)
        self.assertEqual(result.penetration_checks, 75)
        self.assertEqual(data['traj'].shape, (1, 300, 3))
        self.assertLess(result.qa['max_penetration'], 0.001)
        self.assertGreater(result.qa['rest_frac'], 0)

    def test_retry_advances_attempt_for_layout_and_quality_failures(self):
        stats = GenerationStats()
        seen = []

        def fake_replay(kind, **key):
            seen.append((kind, key['attempt']))
            if key['attempt'] == 0:
                raise PlacementError('fixture_layout')
            generated = fixture((21, 0) if key['attempt'] == 1 else (0, 0))
            generated.attempt = key['attempt']
            return generated

        with patch('rigid_sim.episode_generator.replay_scene', side_effect=fake_replay):
            episode = generate_episode('drop', index=7, stats=stats)
        self.assertEqual(seen, [('drop', 0), ('drop', 1), ('drop', 2)])
        self.assertEqual(episode.generated.attempt, 2)
        self.assertEqual([a.stage for a in episode.attempts], ['layout', 'quality', 'accepted'])
        self.assertEqual(stats.attempts, 3)
        self.assertEqual(stats.primary_qa['speed'], 1)
        self.assertEqual(stats.layout_rejected, 1)

    def test_attempt_exhaustion_is_bounded_and_preserves_logs(self):
        stats = GenerationStats()
        with patch('rigid_sim.episode_generator.replay_scene', side_effect=PlacementError('fixture_layout')):
            with self.assertRaises(GenerationExhausted) as caught:
                generate_episode('drop', max_attempts=2, stats=stats)
        self.assertEqual(len(caught.exception.attempts), 2)
        self.assertEqual(stats.layout_rejected, 2)

    def test_reason_counts_have_explicit_denominators(self):
        stats = GenerationStats()
        for stage, reasons in [('layout', ('layout_fixture',)), ('quality', ('penetration', 'speed')), ('accepted', ())]:
            stats.update(AttemptRecord(1, 'train', 0, stats.attempts, 'drop', stage, reasons))
        summary = stats.summary()
        self.assertEqual(summary['primary_qa_counts']['penetration'], 1)
        self.assertEqual(summary['primary_qa_counts']['speed'], 0)
        self.assertEqual(summary['reasons_at_rejection_counts']['speed'], 1)
        self.assertAlmostEqual(summary['primary_qa_percent_all_attempts']['penetration'], 100 / 3)
        self.assertEqual(summary['primary_qa_percent_simulated_attempts']['penetration'], 50)

    def test_accepted_seed_attempt_replays_trajectory_and_qa(self):
        episode = generate_episode('articulated', index=7)
        key = episode.generated
        replayed = replay_scene('articulated', seed=key.seed, split=key.split, index=key.index, attempt=key.attempt)
        monitor = QualityMonitor(replayed.scene, replayed.particle_data)
        data = record(replayed.scene, on_frame=monitor)
        self.assertEqual(data['traj'].tobytes(), episode.data['traj'].tobytes())
        self.assertEqual(monitor.result().qa, episode.qa)
        plain = replay_scene('articulated', seed=key.seed, split=key.split, index=key.index, attempt=key.attempt)
        self.assertEqual(record(plain.scene)['traj'].tobytes(), episode.data['traj'].tobytes())


if __name__ == '__main__':
    unittest.main()
