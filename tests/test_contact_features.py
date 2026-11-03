"""Analytic contact geometry, padding, gradients and matched-control checks."""

from dataclasses import replace
import tempfile
import unittest

import numpy as np
import torch

from learned_sim.contact_features import contact_features, contact_geometry
from learned_sim.model import FORMAT_VERSION, ModelConfig, PoseMLP, encode_scene, save_checkpoint
from learned_sim.predict import Simulator
from rigid_sim.paths import TEMP_DIR
from tests.test_predict import batch_fixture, scene_fixture


def arena_scene(count=1, ramp=False):
    scene = scene_fixture(count, ramp=ramp)
    vertices = [v.copy() for v in scene.verts]
    pose = scene.pose0.copy()
    static = np.flatnonzero(scene.static)
    for body, (hx, hy), position in zip(static[:3], ((6, .5), (.5, 4), (.5, 4)),
                                       ((0, -.5), (-4.5, 3.5), (4.5, 3.5))):
        vertices[body] = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]], dtype=np.float32)
        pose[body] = [*position, 0]
    return replace(scene, verts=vertices, pose0=pose)


def inputs(scene, poses):
    history = torch.zeros(1, 4, 2, 3)
    history[0, :len(poses)] = torch.tensor(poses, dtype=torch.float32)
    mask = torch.arange(4)[None] < len(poses)
    features = torch.from_numpy(encode_scene(scene))[None]
    return history, mask, features


class ContactFeatureTests(unittest.TestCase):
    def test_circle_floor_gap_normal_and_closing_speed(self):
        scene = arena_scene()
        history, mask, features = inputs(scene, [[[0, .4, 0], [0, .3, 0]]])
        gap, normal, valid = contact_geometry(history, mask, features)
        self.assertTrue(valid[0, 0, 4])
        self.assertAlmostEqual(gap[0, 0, 4].item(), .1, places=6)
        torch.testing.assert_close(normal[0, 0, 4], torch.tensor([0., 1.]))
        descriptor = contact_features(history, mask, features)[0, 0, 4]
        self.assertAlmostEqual(descriptor[2].item(), np.exp(-2), places=5)
        self.assertAlmostEqual(descriptor[5].item(), -1.2, places=5)
        history[0, 0, -1, 1] = .19
        self.assertAlmostEqual(contact_geometry(history, mask, features)[0][0, 0, 4].item(), -.01, places=6)

    def test_circle_pair_symmetry_overlap_and_coincident_centers(self):
        scene = arena_scene(2)
        kind, radius, vertices = scene.kind.copy(), scene.radius.copy(), list(scene.verts)
        kind[scene.dynamic] = 0
        radius[scene.dynamic] = [.2, .3]
        for body in scene.dynamic:
            vertices[body] = np.empty((0, 2), dtype=np.float32)
        scene = replace(scene, kind=kind, radius=radius, verts=vertices)
        history, mask, features = inputs(scene, [[[0, 2, 0]]*2, [[.7, 2, 0]]*2])
        gap, normal, valid = contact_geometry(history, mask, features)
        self.assertAlmostEqual(gap[0, 0, 1].item(), .2, places=6)
        torch.testing.assert_close(gap[0, 0, 1], gap[0, 1, 0])
        torch.testing.assert_close(normal[0, 0, 1], -normal[0, 1, 0])
        self.assertFalse(valid[0, 0, 0])
        history[0, 1] = history[0, 0]
        self.assertTrue(torch.isfinite(contact_features(history, mask, features)).all())
        self.assertAlmostEqual(contact_geometry(history, mask, features)[0][0, 0, 1].item(), -.5, places=6)

    def test_rotated_box_floor_and_wall_geometry(self):
        scene = arena_scene()
        body = scene.dynamic[0]
        kind, radius, vertices = scene.kind.copy(), scene.radius.copy(), list(scene.verts)
        kind[body], radius[body] = 1, 0
        vertices[body] = np.array([[-.2, -.2], [.2, -.2], [.2, .2], [-.2, .2]], dtype=np.float32)
        scene = replace(scene, kind=kind, radius=radius, verts=vertices)
        y = .2*np.sqrt(2) + .1
        history, mask, features = inputs(scene, [[[0, y, np.pi/4]]*2])
        gap, normal, _ = contact_geometry(history, mask, features)
        self.assertAlmostEqual(gap[0, 0, 4].item(), .1, places=6)
        torch.testing.assert_close(normal[0, 0, 4], torch.tensor([0., 1.]))
        history[0, 0, :, 0] = 3.7
        history[0, 0, :, 2] = 0
        gap, normal, _ = contact_geometry(history, mask, features)
        self.assertAlmostEqual(gap[0, 0, 6].item(), .1, places=6)
        torch.testing.assert_close(normal[0, 0, 6], torch.tensor([-1., 0.]))

    def test_triangle_slope_uses_its_edge_normal(self):
        scene = arena_scene(ramp=True)
        ramp = np.flatnonzero(scene.static)[-1]
        kind, pose, vertices = scene.kind.copy(), scene.pose0.copy(), list(scene.verts)
        kind[ramp] = 2
        vertices[ramp] = np.array([[-1, -1/3], [1, -1/3], [0, 2/3]], dtype=np.float32)
        pose[ramp] = [0, 1, 0]
        scene = replace(scene, kind=kind, pose0=pose, verts=vertices)
        expected = np.array([1., 1.]) / np.sqrt(2)
        center = np.array([.5, 1+1/6]) + .3*expected
        history, mask, features = inputs(scene, [[[center[0], center[1], 0]]*2])
        gap, normal, _ = contact_geometry(history, mask, features)
        self.assertAlmostEqual(gap[0, 0, 7].item(), .1, places=6)
        torch.testing.assert_close(normal[0, 0, 7], torch.tensor(expected, dtype=torch.float32))

    def test_circle_polygon_corner_requires_the_vertex_axis(self):
        scene = arena_scene(ramp=True)
        body = np.flatnonzero(scene.static)[-1]
        pose, vertices = scene.pose0.copy(), list(scene.verts)
        pose[body] = [0, 2, 0]
        vertices[body] = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=np.float32)
        scene = replace(scene, pose0=pose, verts=vertices)
        history, mask, features = inputs(scene, [[[1.3, 3.3, 0]]*2])
        gap, normal, _ = contact_geometry(history, mask, features)
        self.assertAlmostEqual(gap[0, 0, 7].item(), .3*np.sqrt(2)-.2, places=6)
        torch.testing.assert_close(normal[0, 0, 7], torch.tensor([1., 1.])/np.sqrt(2))

    def test_padding_self_pairs_and_pose_gradients_are_finite(self):
        history, mask, features = inputs(arena_scene(), [[[0, .4, 0], [0, .3, 0]]])
        dirty = history.clone()
        dirty[~mask] = float('nan')
        torch.testing.assert_close(contact_features(dirty, mask, features),
                                   contact_features(history, mask, features))
        self.assertEqual(contact_features(dirty, mask, features)[:, 1:].count_nonzero(), 0)
        history.requires_grad_()
        contact_features(history, mask, features).sum().backward()
        self.assertTrue(torch.isfinite(history.grad).all())

    def test_matched_control_has_identical_parameters_and_initialization(self):
        with torch.random.fork_rng():
            torch.manual_seed(4281)
            control = PoseMLP(ModelConfig(contact_mode='zeros'))
            torch.manual_seed(4281)
            geometry = PoseMLP(ModelConfig(contact_mode='geometry'))
        self.assertEqual(sum(p.numel() for p in control.parameters()),
                         sum(p.numel() for p in geometry.parameters()))
        for a, b in zip(control.parameters(), geometry.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_legacy_v2_and_contact_checkpoints_both_load(self):
        batch = batch_fixture()
        features = torch.from_numpy(np.stack([encode_scene(s) for s in batch['scenes']]))
        TEMP_DIR.mkdir(exist_ok=True)
        for mode in ('none', 'geometry'):
            model = PoseMLP(ModelConfig(contact_mode=mode)).eval()
            with tempfile.TemporaryDirectory(dir=TEMP_DIR) as path:
                checkpoint = save_checkpoint(model, path)
                if mode == 'none':
                    old = torch.load(checkpoint, weights_only=True)
                    old['config'].pop('contact_mode')  # original v2 config had only history/hidden_dim
                    self.assertEqual(old['format_version'], FORMAT_VERSION)
                    torch.save(old, checkpoint)
                simulator = Simulator(path, device='cpu')
                torch.testing.assert_close(simulator.step(batch), model(batch['history'], batch['mask'], features))


if __name__ == '__main__':
    unittest.main()
