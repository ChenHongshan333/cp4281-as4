"""Particle geometry, conservation, serialization, and attachment checks."""

import unittest

import numpy as np

from rigid_sim.parameters import Geometry, PlacedShape, box_geometry, point_signed_distance, sample_object
from rigid_sim.particles import (boundary_positions, canonical_geometry, particle_positions,
                       particleize, particleize_scene, uniform_inertia)
from rigid_sim.physical_system import PhysicalScene


class ParticleTests(unittest.TestCase):
    def test_assignment_circle_example(self):
        positions, boundary, spacing = particle_positions(Geometry('circle', radius=0.45))
        self.assertEqual(boundary, 57)
        self.assertEqual(len(positions), 250)
        self.assertEqual(spacing, 0.053)

    def test_boundary_spacing_and_polygon_corners(self):
        shapes = [Geometry('circle', radius=0.5), box_geometry(0.5, 0.1),
                  Geometry('triangle', vertices=np.array([[-0.3, -0.2], [0.3, -0.2], [0, 0.4]]))]
        for shape in shapes:
            shape = canonical_geometry(shape)
            points = boundary_positions(shape)
            if shape.kind == 'circle':
                arc = 2 * np.pi * shape.radius / len(points)
                self.assertLessEqual(arc, 0.05)
                np.testing.assert_allclose(points[0], [shape.radius, 0])
            else:
                self.assertLessEqual(np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1).max(), 0.05 + 1e-12)
                for vertex in shape.vertices:
                    self.assertTrue(np.any(np.all(points == vertex, axis=1)))
                np.testing.assert_array_equal(points[0], shape.vertices[0])

    def test_interior_grid_completeness_margin_and_order(self):
        shapes = [Geometry('circle', radius=0.1), Geometry('circle', radius=0.45),
                  box_geometry(0.5, 0.5), sample_object(np.random.default_rng(12), 'triangle').geometry]
        for shape in shapes:
            canonical = canonical_geometry(shape)
            positions, boundary, spacing = particle_positions(shape)
            interior = positions[boundary:]
            self.assertLessEqual(len(positions), 256)
            np.testing.assert_allclose(interior / spacing, np.rint(interior / spacing), atol=1e-12)
            order = np.lexsort((interior[:, 0], interior[:, 1]))
            np.testing.assert_array_equal(order, np.arange(len(interior)))
            self.assertTrue(np.any(np.all(interior == 0, axis=1)))
            extent = canonical.radius if canonical.kind == 'circle' else np.abs(canonical.vertices).max()
            limit = int(np.ceil(extent / spacing))
            expected = []
            placed = PlacedShape(canonical, (0, 0))
            for y in range(-limit, limit + 1):
                for x in range(-limit, limit + 1):
                    point = np.array([x, y]) * spacing
                    if point_signed_distance(point, placed) <= -spacing / 2 + 1e-12:
                        expected.append(point)
            np.testing.assert_allclose(interior, expected, atol=1e-12)
            if spacing > 0.05:
                previous_spacing = round(spacing - 0.001, 3)
                count = 0
                limit = int(np.ceil(extent / previous_spacing))
                for y in range(-limit, limit + 1):
                    for x in range(-limit, limit + 1):
                        if point_signed_distance(np.array([x, y]) * previous_spacing, placed) <= -previous_spacing / 2 + 1e-12:
                            count += 1
                self.assertGreater(count + boundary, 256)

    def test_serialized_geometry_gives_identical_particles(self):
        rng = np.random.default_rng(4281)
        for kind in ('circle', 'box', 'triangle'):
            for _ in range(20):
                shape = sample_object(rng, kind).geometry
                original = particleize(shape, 1)
                stored = Geometry(shape.kind, float(np.float32(shape.radius)), shape.vertices.astype(np.float32))
                reloaded = particleize(stored, 1)
                np.testing.assert_array_equal(original.positions, reloaded.positions)
                np.testing.assert_array_equal(original.masses, reloaded.masses)

    def test_positive_masses_match_analytic_and_box2d_moments(self):
        rng = np.random.default_rng(17)
        for kind in ('circle', 'box', 'triangle'):
            for _ in range(30):
                obj = sample_object(rng, kind)
                shape = obj.geometry
                scene = PhysicalScene()
                material = dict(density=obj.density)
                if kind == 'circle':
                    body = scene.add_circle('body', (0, 2), shape.radius, **material)
                elif kind == 'box':
                    body = scene.add_box('body', (0, 2), np.ptp(shape.vertices, axis=0) / 2, **material)
                else:
                    body = scene.add_triangle('body', (0, 2), shape.vertices, **material)
                mass, inertia = body.handle.mass, body.handle.rotational_inertia()
                particles = particleize(shape, mass, inertia)
                self.assertTrue(np.all(particles.masses > 0))
                errors = particles.errors(mass, inertia)
                self.assertLess(max(errors[k] for k in ('mass_relative', 'centroid_relative', 'inertia_relative')), 1e-6)
                self.assertAlmostEqual(uniform_inertia(shape, mass) / inertia, 1, places=5)

    def test_arbitrary_geometric_anchor_is_not_silently_snapped(self):
        scene = PhysicalScene()
        a = scene.add_circle('a', (0, 2), 0.2)
        b = scene.add_circle('b', (0.4, 2), 0.2)
        scene.add_hinge(a, b, (0.2, 0), (-0.2, 0))
        # The r=0.2 circle has 26 boundary points, so both +/-x are present.
        data = particleize_scene(scene)
        self.assertTrue(np.all(data.hinge_particle >= 0))
        particles = particleize(Geometry('circle', radius=0.2), 1)
        with self.assertRaisesRegex(ValueError, 'permitted particle'):
            particles.index_of([0.2 * np.cos(0.01), 0.2 * np.sin(0.01)], boundary_only=True)

    def test_generated_scene_attachments_use_valid_particle_indices(self):
        from rigid_sim.scene_templates import SCENE_TYPES, generate_scene
        for kind in SCENE_TYPES:
            for index in range(10):
                generated = generate_scene(kind, index=index)
                scene, data = generated.scene, generated.particle_data
                lookup = dict(zip(data.dynamic, data.sets))
                for bodies, indices, local in zip(data.hinge_body, data.hinge_particle, data.hinge_local):
                    for body, particle, point in zip(bodies, indices, local):
                        particles = lookup[body]
                        self.assertLess(particle, particles.boundary_count)
                        np.testing.assert_array_equal(particles.positions[particle], point)
                for body, particle, point in zip(data.pin_body, data.pin_particle, data.pin_local):
                    np.testing.assert_array_equal(lookup[body].positions[particle], point)
                self.assertEqual(len(data.hinge_body), len(scene.hinges))
                self.assertEqual(len(data.pin_body), len(scene.pins))
                self.assertEqual(data.hinge_local.shape, (len(scene.hinges), 2, 2))
                self.assertEqual(data.pin_local.shape, (len(scene.pins), 2))

    def test_boundary_count_uses_serialized_radius_near_rounding_threshold(self):
        from rigid_sim.scene_templates import boundary_points
        for n in (13, 25, 37, 50, 62):
            shape = Geometry('circle', radius=0.05 * n / (2 * np.pi))
            np.testing.assert_array_equal(boundary_points(shape), boundary_positions(canonical_geometry(shape)))


if __name__ == '__main__':
    unittest.main()
