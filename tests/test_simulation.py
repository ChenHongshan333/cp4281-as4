"""Section 1.5 protocol, angle recording, and saved-construction replay tests."""

from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np
import pyb2d3 as b2d

from rigid_sim.physical_system import PhysicalScene, record
from rigid_sim.scene_templates import SCENE_TYPES, generate_scene
from rigid_sim.simulation_settings import SETTINGS, check_engine_version


class WorldSpy:
    """Trace calls while forwarding the actual simulation to Box2D."""
    def __init__(self, world):
        object.__setattr__(self, '_world', world)
        object.__setattr__(self, 'steps', [])
        object.__setattr__(self, 'contact_tuning', [])

    def __getattr__(self, name):
        return getattr(self._world, name)

    def __setattr__(self, name, value):
        setattr(self._world, name, value)

    def step(self, dt, sub_steps):
        self.steps.append((dt, sub_steps))
        self._world.step(dt, sub_steps)

    def set_contact_tuning(self, *args):
        self.contact_tuning.append(args)
        self._world.set_contact_tuning(*args)


class SimulationTests(unittest.TestCase):
    def test_actual_step_calls_and_contact_sleep_settings(self):
        world_type = b2d.World
        spies = []

        def factory(**kwargs):
            spy = WorldSpy(world_type(**kwargs))
            spies.append(spy)
            return spy

        with patch('rigid_sim.simulation_settings.b2d.World', side_effect=factory):
            scene = PhysicalScene()
            scene.add_circle('ball', (0, 2), 0.2)
            data = record(scene, frames=3)
            self.assertEqual(spies[0].steps, [(1 / 480, 2)] * 16)
            self.assertEqual(spies[0].contact_tuning, [(120, 10, 3)])
            self.assertEqual(tuple(scene.world.gravity), (0, -10))
            self.assertFalse(scene.world.sleeping_enabled)
            self.assertTrue(all(not body.handle.enabled_sleep for body in scene.bodies))
            self.assertEqual(scene.step_count, 16)
            self.assertEqual(data['time'].tolist(), [0, 1 / 60, 2 / 60])

    def test_free_flight_uses_the_right_time_scale(self):
        scene = PhysicalScene()
        body = scene.add_circle('ball', (0, 50), 0.2, velocity=(1, 2))
        result = record(scene, frames=61)
        np.testing.assert_array_equal(result['traj'][0, 0], [0, 50, 0])
        self.assertEqual(result['time'][-1], 1)
        self.assertEqual(scene.step_count, 480)
        # Box2D's finite time integration differs slightly from analytic flight.
        self.assertAlmostEqual(result['traj'][0, -1, 0], 1, delta=1e-4)
        self.assertAlmostEqual(result['traj'][0, -1, 1], 47, delta=0.01)
        self.assertAlmostEqual(body.handle.linear_velocity.y, -8, delta=0.001)

    def test_fast_rotations_do_not_alias_at_recording_frames(self):
        for spin in (300, -300):
            scene = PhysicalScene()
            body = scene.add_circle('spinner', (0, 50), 0.2, spin=spin)
            angles = record(scene, frames=31)['traj'][0, :, 2]
            increments = np.diff(angles)
            self.assertTrue(np.all(np.sign(spin) * increments > np.pi))
            self.assertGreater(abs(angles[-1]), 100)
            residual = (float(angles[-1]) - body.handle.angle + np.pi) % (2 * np.pi) - np.pi
            self.assertLess(abs(residual), 1e-4)

    def test_body_shape_hinge_anchor_pin_creation_order(self):
        generated = generate_scene('chain', index=4)
        scene = generated.scene
        expected = [(kind, i) for i in range(len(scene.bodies)) for kind in ('body', 'shape')]
        expected += [('hinge', i) for i in range(len(scene.hinges))]
        expected += [('anchor', 0), ('pin', 0)]
        self.assertEqual(scene.creation_order, expected)
        self.assertTrue(all(body.handle.shape_count == 1 for body in scene.bodies))
        self.assertEqual(scene._anchor.shape_count, 0)
        self.assertFalse(scene._anchor.enabled_sleep)
        defaults = b2d.revolute_joint_def()
        for attachment in scene.hinges + scene.pins:
            joint = attachment.handle
            self.assertEqual(joint.motor_enabled, defaults.enable_motor)
            self.assertEqual(joint.limit_enabled, defaults.enable_limit)
            self.assertEqual(joint.spring_enabled, defaults.enable_spring)
            self.assertEqual(joint.spring_hertz, defaults.hertz)
            self.assertEqual(joint.spring_damping_ratio, defaults.damping_ratio)

    def test_saved_recipe_replay_is_identical_for_all_templates(self):
        for kind in SCENE_TYPES:
            with self.subTest(kind=kind):
                original = generate_scene(kind, index=4).scene
                recipe = json.loads(json.dumps(original.recipe()))
                replayed = PhysicalScene.from_recipe(recipe)
                initial = np.array([body.pose() for body in original.dynamic], dtype=np.float32)
                a, b = record(original), record(replayed)
                self.assertEqual(a['traj'].shape, (len(original.dynamic), 300, 3))
                self.assertEqual(a['traj'].dtype, np.float32)
                np.testing.assert_array_equal(a['traj'][:, 0], initial)
                np.testing.assert_array_equal(a['traj'], b['traj'])
                self.assertEqual(a['traj'].tobytes(), b['traj'].tobytes())
                np.testing.assert_array_equal(a['hinge_gap'], b['hinge_gap'])
                np.testing.assert_array_equal(a['pin_drift'], b['pin_drift'])
                self.assertEqual(original.step_count, 2392)
                self.assertEqual(replayed.step_count, 2392)
                self.assertEqual(a['time'][-1], 299 / 60)
                self.assertEqual(original.creation_order, replayed.creation_order)
                self.assertEqual(original.recipe(), recipe)

    def test_recipe_preserves_original_angle_not_readback_angle(self):
        scene = PhysicalScene()
        body = scene.add_circle('ball', (0, 2), 0.2, angle=0.2)
        recipe = json.loads(json.dumps(scene.recipe()))
        self.assertEqual(recipe['bodies'][-1]['angle'], 0.2)
        self.assertNotEqual(recipe['bodies'][-1]['angle'], body.handle.angle)
        replayed = PhysicalScene.from_recipe(recipe)
        self.assertEqual(body.handle.rotation.c, replayed.dynamic[0].handle.rotation.c)
        self.assertEqual(body.handle.rotation.s, replayed.dynamic[0].handle.rotation.s)

    def test_wrong_recipe_protocol_is_rejected(self):
        recipe = PhysicalScene().recipe()
        bad = deepcopy(recipe)
        bad['simulation']['steps_per_frame'] = 1
        with self.assertRaisesRegex(ValueError, 'simulation protocol'):
            PhysicalScene.from_recipe(bad)

    def test_wrong_binding_version_is_rejected(self):
        check_engine_version.cache_clear()
        try:
            with patch('rigid_sim.simulation_settings.version', return_value='0.11.0'):
                with self.assertRaisesRegex(RuntimeError, '0.11.1'):
                    check_engine_version()
        finally:
            check_engine_version.cache_clear()
        self.assertEqual(check_engine_version(), '0.11.1')


if __name__ == '__main__':
    unittest.main()
