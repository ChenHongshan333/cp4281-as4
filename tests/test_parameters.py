"""Numerical and Box2D integration checks for section 1.2."""

from collections import Counter
import unittest

import numpy as np

from rigid_sim.parameters import (Geometry, ObjectParameters, PlacedShape, add_sampled_body,
                        box_geometry, has_clearance, limit_mass_ratio,
                        sample_objects, signed_distance, stack_position)
from rigid_sim.physical_system import PhysicalScene


class ParameterTests(unittest.TestCase):
    def test_clearance_for_diagonal_and_rotated_boxes(self):
        a = PlacedShape(box_geometry(0.5, 0.5), (0, 0))
        diagonal = PlacedShape(box_geometry(0.5, 0.5), (1.012, 1.012))
        self.assertAlmostEqual(signed_distance(a, diagonal), np.sqrt(2) * 0.012)
        self.assertFalse(has_clearance(diagonal, [a]))
        rotated = PlacedShape(box_geometry(0.5, 0.5), (2, 0), np.pi / 4)
        self.assertAlmostEqual(signed_distance(a, rotated), 1.5 - np.sqrt(0.5))
        nested = PlacedShape(box_geometry(0.1, 0.1), (0, 0))
        self.assertAlmostEqual(signed_distance(a, nested), -0.6)

    def test_circle_polygon_clearance_and_containment(self):
        box = PlacedShape(box_geometry(0.5, 0.5), (0, 0))
        circle = PlacedShape(Geometry('circle', radius=0.2), (0.72, 0))
        self.assertAlmostEqual(signed_distance(circle, box), 0.02)
        self.assertTrue(has_clearance(circle, [box]))
        inside = PlacedShape(Geometry('circle', radius=0.2), (0, 0))
        self.assertAlmostEqual(signed_distance(inside, box), -0.7)
        touching = PlacedShape(Geometry('circle', radius=0.2), (0.7, 0))
        self.assertAlmostEqual(signed_distance(touching, box), 0)

    def test_stack_spacing(self):
        lower = PlacedShape(box_geometry(0.4, 0.2), (0, 0.2))
        upper = box_geometry(0.3, 0.1)
        position = stack_position(upper, 0, lower)
        placed = PlacedShape(upper, position)
        self.assertAlmostEqual(position[1], 0.505)
        self.assertAlmostEqual(signed_distance(lower, placed), 0.005)
        self.assertTrue(has_clearance(placed, [lower], clearance=0.005))
        self.assertFalse(has_clearance(placed, [lower]))

    def test_extreme_mass_ratio_correction(self):
        light = ObjectParameters(Geometry('circle', radius=0.1), 0.5, 0.5, 0)
        heavy = ObjectParameters(box_geometry(0.5, 0.5), 4, 0.5, 0)
        self.assertGreater(heavy.mass / light.mass, 50)
        self.assertGreater(limit_mass_ratio([light, heavy]), 0)
        self.assertLessEqual(heavy.mass / light.mass, 50)
        self.assertTrue(all(0.5 <= obj.density <= 4 for obj in [light, heavy]))

    def test_seed_reproducibility(self):
        a = sample_objects(np.random.default_rng(4281), 4, Counter())
        b = sample_objects(np.random.default_rng(4281), 4, Counter())
        for x, y in zip(a, b):
            self.assertEqual(x.geometry.kind, y.geometry.kind)
            np.testing.assert_array_equal(x.geometry.vertices, y.geometry.vertices)
            self.assertEqual((x.geometry.radius, x.density, x.friction, x.restitution),
                             (y.geometry.radius, y.density, y.friction, y.restitution))

    def test_sampled_shapes_match_box2d(self):
        rng = np.random.default_rng(123)
        for kind in ('circle', 'box', 'triangle'):
            from rigid_sim.parameters import sample_object
            for _ in range(15):
                spec = sample_object(rng, kind)
                scene = PhysicalScene()
                body = add_sampled_body(scene, 'object', spec, (0, 2), angle=0.3)
                self.assertAlmostEqual(body.handle.mass / spec.mass, 1, places=5)
                self.assertLess(np.linalg.norm(tuple(body.handle.local_center_of_mass())), 1e-6)

    def test_rejected_placement_does_not_create_body(self):
        scene = PhysicalScene()
        spec = ObjectParameters(Geometry('circle', radius=0.2), 1, 0.5, 0)
        with self.assertRaisesRegex(ValueError, 'clearance'):
            add_sampled_body(scene, 'bad', spec, (0, 0.21))
        self.assertEqual(len(scene.bodies), 3)
        add_sampled_body(scene, 'good', spec, (0, 0.23))

    def test_attachment_geometry_and_free_rotation(self):
        scene = PhysicalScene()
        a = scene.add_box('a', (-0.4, 2), (0.4, 0.15))
        b = scene.add_box('b', (0.4, 2), (0.4, 0.15))
        joint = scene.add_hinge(a, b, (0.4, 0), (-0.4, 0)).handle
        self.assertFalse(joint.motor_enabled)
        self.assertFalse(joint.limit_enabled)
        self.assertFalse(joint.spring_enabled)
        with self.assertRaisesRegex(ValueError, 'inside or on'):
            scene.add_pin(a, (4, 0))
        scene.add_pin(a, (-0.4, 0))
        self.assertEqual(scene._anchor.shape_count, 0)
        with self.assertRaisesRegex(ValueError, 'at most one pin'):
            scene.add_pin(b, (0, 0))

    def test_overlapping_hinged_shapes_are_rejected(self):
        scene = PhysicalScene()
        a = scene.add_box('a', (0, 2), (0.4, 0.15))
        b = scene.add_box('b', (0, 2), (0.4, 0.15))
        with self.assertRaisesRegex(ValueError, 'overlap'):
            scene.add_hinge(a, b, (0.4, 0), (0.4, 0))
        with self.assertRaisesRegex(ValueError, 'boundary'):
            scene.add_hinge(a, b, (0, 0), (0, 0))


if __name__ == '__main__':
    unittest.main()
