"""Analytic attachment constraints and inference/checkpoint integration."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from learned_sim.attachments import correct_attachments
from learned_sim.diagnostics import world_point
from learned_sim.model import PoseMLP, save_checkpoint
from learned_sim.predict import Simulator
from rigid_sim.paths import TEMP_DIR
from scripts.package_submission import package
from tests.test_predict import batch_fixture, scene_fixture


def without_pin(scene):
    return replace(scene, pin_body=np.empty(0, dtype=np.int64),
                   pin_local=np.empty((0, 2)), pin_world=np.empty((0, 2)))


class AttachmentTests(unittest.TestCase):
    def test_free_pair_closes_gap_and_preserves_mass_center_and_angles(self):
        scene = without_pin(scene_fixture(2))
        mass = scene.mass.copy()
        mass[scene.dynamic] = [1, 3]
        scene = replace(scene, mass=mass, hinge_local=np.zeros((1, 2, 2)))
        prediction = torch.tensor([[[0., 1., 0.], [4., 5., 8 * np.pi], [0., 0., 0.], [0., 0., 0.]]])
        original = prediction.clone()
        result = correct_attachments(prediction, torch.tensor([[True, True, False, False]]), [scene])
        torch.testing.assert_close(result[0, 0, :2], torch.tensor([3., 4.]))
        torch.testing.assert_close(result[0, 1, :2], torch.tensor([3., 4.]))
        torch.testing.assert_close(result[..., 2], prediction[..., 2], rtol=0, atol=0)
        torch.testing.assert_close(original, prediction, rtol=0, atol=0)

    def test_rotated_pinned_tree_with_shuffled_body_indices(self):
        scene = scene_fixture(4)
        ids = scene.dynamic
        scene = replace(scene, hinge_body=np.array([[ids[2], ids[3]], [ids[1], ids[2]], [ids[0], ids[1]]]),
                        hinge_local=np.array([[[.1, -.2], [.3, .1]], [[-.2, .2], [.1, -.1]],
                                              [[.2, .3], [-.1, .4]]]),
                        pin_body=ids[2:3], pin_local=np.array([[.3, -.1]]),
                        pin_world=np.array([[2., 3.]]))
        prediction = torch.tensor([[[1., 4., 30.], [-2., 1., -12.], [3., -2., 18.], [4., 1., -3.]]])
        result = correct_attachments(prediction, torch.ones(1, 4, dtype=torch.bool), [scene])
        slots = {int(body): slot for slot, body in enumerate(ids)}
        for pair, local in zip(scene.hinge_body, scene.hinge_local):
            a, b = [result[0, slots[int(body)]].numpy() for body in pair]
            np.testing.assert_allclose(world_point(a, local[0]), world_point(b, local[1]), atol=1e-6)
        np.testing.assert_allclose(world_point(result[0, 2].numpy(), scene.pin_local[0]),
                                   scene.pin_world[0], atol=1e-6)
        torch.testing.assert_close(result[..., 2], prediction[..., 2], atol=0, rtol=0)

    def test_disconnected_free_body_is_unchanged_and_padding_is_zero(self):
        scene = scene_fixture(3)
        prediction = torch.tensor([[[1., 4., .2], [-2., 1., .3], [3., -2., .4], [9., 9., 9.]]])
        result = correct_attachments(prediction, torch.tensor([[True, True, True, False]]), [scene])
        torch.testing.assert_close(result[0, 2], prediction[0, 2], atol=0, rtol=0)
        torch.testing.assert_close(result[0, 3], torch.zeros(3), atol=0, rtol=0)

    def test_mixed_batch_and_differentiability(self):
        batch = batch_fixture(counts=(1, 2, 3, 4))
        scenes = batch['scenes']
        scenes[0] = without_pin(scenes[0])
        prediction = batch['history'][:, :, -1].clone().requires_grad_()
        combined = correct_attachments(prediction, batch['mask'], scenes)
        for i, scene in enumerate(scenes):
            single = correct_attachments(prediction[i:i+1], batch['mask'][i:i+1], [scene])
            torch.testing.assert_close(combined[i:i+1], single)
        combined.square().sum().backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_satisfied_constraints_are_unchanged(self):
        scene = without_pin(scene_fixture(2))
        scene = replace(scene, hinge_local=np.zeros((1, 2, 2)))
        prediction = torch.tensor([[[2., 3., 1.], [2., 3., -1.], [0., 0., 0.], [0., 0., 0.]]])
        result = correct_attachments(prediction, torch.tensor([[True, True, False, False]]), [scene])
        torch.testing.assert_close(result, prediction, atol=0, rtol=0)

    def test_loops_and_bad_masses_are_rejected(self):
        scene = without_pin(scene_fixture(2))
        loop = replace(scene, hinge_body=np.repeat(scene.hinge_body, 2, axis=0),
                       hinge_local=np.repeat(scene.hinge_local, 2, axis=0))
        mass = scene.mass.copy()
        mass[scene.dynamic[0]] = 0
        for invalid in (loop, replace(scene, mass=mass)):
            with self.assertRaises(ValueError):
                correct_attachments(torch.zeros(1, 4, 3), torch.tensor([[True, True, False, False]]), [invalid])

    def test_checkpoint_opt_in_roundtrip_and_call_independence(self):
        TEMP_DIR.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TEMP_DIR) as directory:
            path = save_checkpoint(PoseMLP(), directory)
            original = Simulator(directory, device='cpu')
            self.assertEqual(original.position_correction, 'none')
            self.assertEqual(original.attachment_tolerance_m, 0)
            batch = batch_fixture(counts=(2,))
            raw = original.step(batch)
            checkpoint = torch.load(path, weights_only=True)
            checkpoint['position_correction'] = 'attachments'
            torch.save(checkpoint, path)
            simulator = Simulator(directory, device='cpu')
            expected = correct_attachments(raw, batch['mask'], batch['scenes'])
            first = simulator.step(batch)
            torch.testing.assert_close(first, expected)
            simulator.step(batch_fixture(counts=(4,)))
            torch.testing.assert_close(simulator.step(batch), first, atol=0, rtol=0)
            destination = package(directory, Path(directory) / 'portable')
            self.assertTrue((destination / 'attachments.py').is_file())
            loaded = Simulator(str(destination), device='cpu')
            torch.testing.assert_close(loaded.step(batch), expected)
            checkpoint['attachment_tolerance_m'] = .002
            torch.save(checkpoint, path)
            tolerant = Simulator(directory, device='cpu')
            torch.testing.assert_close(tolerant.step(batch),
                                       correct_attachments(raw, batch['mask'], batch['scenes'], .002))
            checkpoint['attachment_tolerance_m'] = float('nan')
            torch.save(checkpoint, path)
            with self.assertRaises(ValueError):
                Simulator(directory, device='cpu')
            checkpoint['attachment_tolerance_m'] = 0
            checkpoint['position_correction'] = 'unknown'
            torch.save(checkpoint, path)
            with self.assertRaises(ValueError):
                Simulator(directory, device='cpu')

    def test_tolerance_preserves_small_gaps_and_caps_large_gaps_radially(self):
        scene = without_pin(scene_fixture(2))
        mass = scene.mass.copy()
        mass[scene.dynamic] = [1, 3]
        scene = replace(scene, mass=mass, hinge_local=np.zeros((1, 2, 2)))
        mask = torch.tensor([[True, True, False, False]])
        prediction = torch.zeros(1, 4, 3, dtype=torch.float64)
        prediction[0, 1, :2] = torch.tensor([.006, .008], dtype=torch.float64)
        result = correct_attachments(prediction, mask, [scene], .002)
        torch.testing.assert_close(result[0, 1, :2] - result[0, 0, :2],
                                   torch.tensor([.0012, .0016], dtype=torch.float64))
        torch.testing.assert_close(result[0, 0, :2] + 3*result[0, 1, :2],
                                   prediction[0, 0, :2] + 3*prediction[0, 1, :2])
        prediction[0, 1, :2] /= 10
        within = correct_attachments(prediction, mask, [scene], .002)
        torch.testing.assert_close(within, prediction, atol=0, rtol=0)
        for invalid in (-.001, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                correct_attachments(prediction, mask, [scene], invalid)

    def test_tolerance_satisfies_coupled_tree_and_pin_without_changing_angles(self):
        scene = scene_fixture(4)
        ids = scene.dynamic
        scene = replace(scene, hinge_body=np.array([[ids[0], ids[1]], [ids[1], ids[2]], [ids[2], ids[3]]]),
                        hinge_local=np.zeros((3, 2, 2)), pin_local=np.zeros((1, 2)),
                        pin_world=np.zeros((1, 2)))
        prediction = torch.tensor([[[.001, 0., 30.], [.002, 0., -10.], [.02, .02, 5.], [.03, .01, 12.]]],
                                  dtype=torch.float64, requires_grad=True)
        result = correct_attachments(prediction, torch.ones(1, 4, dtype=torch.bool), [scene], .002)
        for a, b in ((0, 1), (1, 2), (2, 3)):
            gap = prediction[0, a, :2] - prediction[0, b, :2]
            expected = gap * min(1., .002 / torch.linalg.vector_norm(gap).item())
            torch.testing.assert_close(result[0, a, :2]-result[0, b, :2], expected)
        torch.testing.assert_close(result[0, 0, :2], prediction[0, 0, :2])
        torch.testing.assert_close(result[..., 2], prediction[..., 2], atol=0, rtol=0)
        result.square().sum().backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())


if __name__ == '__main__':
    unittest.main()
