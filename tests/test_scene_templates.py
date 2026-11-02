"""Independent checks against the section 1.3 scene requirements."""

import unittest

from rigid_sim.initial_state_checks import check_initial_conditions

import numpy as np

from rigid_sim.parameters import MIN_AREA, MIN_THICKNESS, signed_distance
from rigid_sim.physical_system import record
from rigid_sim.scene_templates import (SCENE_TYPES, extents, generate_scene,
                             perpendicular, replay_scene, rotate)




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
