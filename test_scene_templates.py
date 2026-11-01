"""Independent checks against the section 1.3 scene requirements."""

import unittest

import numpy as np

from parameters import MIN_AREA, MIN_THICKNESS, signed_distance
from physical_system import record
from scene_templates import (SCENE_TYPES, extents, generate_scene,
                             perpendicular, replay_scene, rotate)


def check_initial_conditions(generated):
    """Shared by the tests and the section 1.3 audit; never advances time."""
    plan, scene = generated.plan, generated.scene
    kind, n = plan.scene_type, len(plan.objects)
    ranges = {'drop': (1, 4), 'stack': (2, 4), 'chain': (1, 4), 'articulated': (2, 4),
              'pinned': (2, 4), 'ramp': (1, 3), 'collide': (2, 4)}
    assert ranges[kind][0] <= n <= ranges[kind][1]
    assert len(scene.dynamic) == n == len(plan.placements) == len(plan.velocities) == len(plan.spins)
    assert 0.3 <= plan.surface_friction <= 1
    masses = np.array([body.handle.mass for body in scene.dynamic])
    assert masses.max() / masses.min() < 50.0001
    for spec, body in zip(plan.objects, scene.dynamic):
        assert spec.geometry.thickness >= MIN_THICKNESS
        assert spec.geometry.area >= MIN_AREA
        assert np.isclose(body.handle.mass, spec.mass, rtol=2e-6)
    hinge_pairs = {tuple(sorted((a, b))) for a, b, _, _ in plan.hinges}
    n_stack = n - int(plan.settings.get('projectile', False))
    for i, placed in enumerate(plan.placements):
        for j, static in enumerate(plan.statics):
            expected = 0.005 if kind == 'stack' and i == 0 and j == 0 else 0.02
            assert signed_distance(placed, static) >= expected - 1e-7, (kind, 'static clearance', i, j)
        for j in range(i):
            expected = 0 if (j, i) in hinge_pairs else 0.005 if kind == 'stack' and i < n_stack and j == i - 1 else 0.02
            assert signed_distance(placed, plan.placements[j]) >= expected - 1e-7, (kind, 'body clearance', j, i)
    for a, b, local_a, local_b in plan.hinges:
        assert a < b
        point_a = plan.placements[a].world_points(local_a)
        point_b = plan.placements[b].world_points(local_b)
        np.testing.assert_allclose(point_a, point_b, atol=1e-10)
        velocity_a = np.asarray(plan.velocities[a]) + plan.spins[a] * perpendicular(rotate(local_a, plan.placements[a].angle))
        velocity_b = np.asarray(plan.velocities[b]) + plan.spins[b] * perpendicular(rotate(local_b, plan.placements[b].angle))
        np.testing.assert_allclose(velocity_a, velocity_b, atol=1e-9)
    assert all(joint.gap() < 1e-4 for joint in scene.hinges + scene.pins)
    if kind in ('chain', 'articulated'):
        assert len(plan.hinges) == n - 1
        assert len(scene.pins) == int(kind == 'chain')
        assert abs(plan.settings['group_spin']) <= (3 if kind == 'chain' else 2)
        assert np.max(np.abs(plan.settings['group_translation'])) <= 2
        if kind == 'chain':
            assert 2.5 <= plan.settings['pin_height_m'] <= 4
            assert [a for a, _, _, _ in plan.hinges] == list(range(n - 1))
            i, local = plan.pin
            velocity = np.asarray(plan.velocities[i]) + plan.spins[i] * perpendicular(rotate(local, plan.placements[i].angle))
            np.testing.assert_allclose(velocity, 0, atol=1e-9)
    else:
        assert not scene.hinges
        assert len(scene.pins) == int(kind == 'pinned')
    if kind == 'drop':
        assert np.abs(plan.velocities).max() <= 2 and np.abs(plan.spins).max() <= 3
        assert all(abs(p.position[0]) <= 2.5 and p.position[1] <= 3.5 for p in plan.placements)
    if kind == 'stack':
        assert all(abs(p.angle) <= 0.1 for p in plan.placements[:n_stack])
        for i in range(1, n_stack):
            low, high = extents(plan.placements[i - 1])
            upper_low, _ = extents(plan.placements[i])
            assert np.isclose(upper_low[1] - high[1], 0.005)
            assert abs(plan.placements[i].position[0] - plan.placements[i - 1].position[0]) <= 0.35 * (high[0] - low[0]) + 1e-10
        if plan.settings['projectile']:
            assert n >= 3 and 3 <= np.linalg.norm(plan.velocities[-1]) <= 6
    if kind == 'pinned':
        if plan.settings['long_lever']:
            dimensions = np.ptp(plan.objects[0].geometry.vertices, axis=0)
            assert 0.7 <= dimensions.max() <= 1 and 3 <= dimensions.max() / dimensions.min() <= 4
        for mode, velocity in zip(plan.settings['free_object_modes'], plan.velocities[1:]):
            assert 2 <= np.linalg.norm(velocity) <= 5 if mode == 'throw' else np.linalg.norm(velocity) == 0
    if kind == 'ramp':
        assert 2 <= plan.settings['length_m'] <= 3.5 and 10 <= plan.settings['slope_degrees'] <= 40
        assert np.isclose(extents(plan.ramp)[0][1], 0)
        for spec, placed, velocity, moving in zip(plan.objects, plan.placements, plan.velocities, plan.settings['sliding']):
            assert np.linalg.norm(velocity) <= 1.5
            assert moving or np.linalg.norm(velocity) == 0
            if spec.geometry.kind == 'box':
                assert np.isclose(placed.angle, -plan.settings['direction'] * np.radians(plan.settings['slope_degrees']))
    if kind == 'collide':
        if plan.settings['mode'] == 'head_on':
            assert all(2 <= np.linalg.norm(v) <= 6 for v in plan.velocities)
            assert plan.velocities[0][0] > 0 and plan.velocities[1][0] < 0
            t = plan.settings['meeting_time_s']
            for placed, velocity in zip(plan.placements, plan.velocities):
                np.testing.assert_allclose(np.asarray(placed.position) + t * np.asarray(velocity) + [0, -5 * t**2],
                                           plan.settings['meeting_point'], atol=1e-10)
        else:
            assert 3 <= np.linalg.norm(plan.velocities[-1]) <= 7
            assert np.allclose(plan.velocities[:-1], 0)


class SceneTemplateTests(unittest.TestCase):
    def test_templates_across_seeds(self):
        for kind in SCENE_TYPES:
            for index in range(12):
                with self.subTest(kind=kind, index=index):
                    check_initial_conditions(generate_scene(kind, index=index))

    def test_reproducible_rollout(self):
        for kind in SCENE_TYPES:
            a, b = generate_scene(kind, index=7), generate_scene(kind, index=7)
            self.assertEqual(a.attempt, b.attempt)
            self.assertEqual(a.plan.settings, b.plan.settings)
            np.testing.assert_array_equal(record(a.scene)['traj'], record(b.scene)['traj'])

    def test_split_streams_are_independent(self):
        a = generate_scene('drop', split='train')
        b = generate_scene('drop', split='test')
        self.assertNotEqual(a.plan.objects[0].mass, b.plan.objects[0].mass)

    def test_replay_after_rejected_placement(self):
        original = generate_scene('ramp', index=7)
        self.assertGreater(original.attempt, 0)
        replayed = replay_scene('ramp', seed=original.seed, split=original.split,
                                index=original.index, attempt=original.attempt)
        np.testing.assert_array_equal(record(original.scene)['traj'], record(replayed.scene)['traj'])

    def test_random_selection_covers_all_types(self):
        for split in ('train', 'val', 'test'):
            kinds = {generate_scene(split=split, index=i).plan.scene_type for i in range(70)}
            self.assertEqual(kinds, set(SCENE_TYPES))

    def test_variants_are_reachable(self):
        stack, pinned, collide = set(), set(), set()
        for index in range(30):
            stack.add(generate_scene('stack', index=index).plan.settings['projectile'])
            pinned.add(generate_scene('pinned', index=index).plan.settings['long_lever'])
            collide.add(generate_scene('collide', index=index).plan.settings['mode'])
        self.assertEqual(stack, {False, True})
        self.assertEqual(pinned, {False, True})
        self.assertEqual(collide, {'head_on', 'projectile'})


if __name__ == '__main__':
    unittest.main()
