"""Contract tests for the submission, using explicitly untrained test weights."""

from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from rigid_sim.paths import TEMP_DIR
from rigid_sim.rigid_data import Episode, collate
from learned_sim.model import ModelConfig, PoseMLP, encode_scene, save_checkpoint
from learned_sim.predict import Simulator
from scripts.package_submission import package as package_submission


def scene_fixture(count, ramp=False):
    # Static and dynamic bodies deliberately interleave, to exercise ID mapping.
    total = count + 3 + int(ramp)
    static = np.ones(total, dtype=bool)
    dynamic = np.array([1] + list(range(3, count + 2)), dtype=np.int64)
    static[dynamic] = False
    kind = np.ones(total, dtype=np.int8)
    kind[dynamic] = np.arange(count) % 3
    vertices = [np.array([[-.2, -.2], [.2, -.2], [.2, .2], [-.2, .2]], dtype=np.float32)
                for _ in range(total)]
    for i in dynamic:
        if kind[i] == 0:
            vertices[i] = np.empty((0, 2), dtype=np.float32)
        elif kind[i] == 2:
            vertices[i] = np.array([[-.2, -.1], [.2, -.1], [0, .2]], dtype=np.float32)
    pose0 = np.zeros((total, 3), dtype=np.float32)
    pose0[np.flatnonzero(static), 1] = [-.5, 3.5, 3.5, .5][:sum(static)]
    scalar = np.ones(total, dtype=np.float32)
    has_hinge = count > 1
    return Episode(
        scene_type='chain', seed=(0, 0), kind=kind, static=static,
        radius=np.where(kind == 0, .2, 0).astype(np.float32), verts=vertices,
        pose0=pose0, vel0=np.zeros_like(pose0), density=scalar.copy(),
        friction=scalar * .5, restitution=scalar * .2,
        mass=(~static).astype(np.float32), inertia=(~static).astype(np.float32) * .1,
        hinge_body=dynamic[:2].reshape(1, 2) if has_hinge else np.empty((0, 2), dtype=np.int32),
        hinge_particle=np.zeros((int(has_hinge), 2), dtype=np.int32),
        hinge_local=np.array([[[.1, .2], [-.1, -.2]]], dtype=np.float32)
        if has_hinge else np.empty((0, 2, 2), dtype=np.float32),
        pin_body=dynamic[:1], pin_particle=np.array([0]),
        pin_local=np.array([[.1, .2]], dtype=np.float32),
        pin_world=np.array([[1., 2.]], dtype=np.float32),
        dynamic=dynamic, traj=None, qa={},
    )


def batch_fixture(history=2, counts=(1, 2, 3, 4)):
    items = []
    for b, count in enumerate(counts):
        poses = torch.arange(count * (history + 1) * 3, dtype=torch.float32)
        poses = poses.reshape(count, history + 1, 3) / 100
        poses[:, :, 2] += 8 * torch.pi  # continuous angles beyond a full turn
        items.append({'scene': scene_fixture(count, ramp=b % 2 == 0),
                      'episode': b, 't': 9 + b, 'n_history': history, 'poses': poses})
    batch = collate(items)
    return {key: batch[key] for key in ('history', 'mask', 'scenes')}


class PredictTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        TEMP_DIR.mkdir(exist_ok=True)
        cls.temporary = tempfile.TemporaryDirectory(prefix='interface_test_', dir=TEMP_DIR)
        cls.directory = Path(cls.temporary.name)
        with torch.random.fork_rng():
            torch.manual_seed(4281)
            model = PoseMLP()
        # Known neural output makes it possible to detect a bypass of the model.
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.network[-1].bias.copy_(torch.tensor([.01, -.02, .03] * 4))
        save_checkpoint(model, cls.directory)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def simulator(self):
        return Simulator(str(self.directory), device='cpu')

    def test_next_pose_uses_loaded_neural_weights_and_preserves_angles(self):
        batch = batch_fixture()
        simulator = self.simulator()
        prediction = simulator.step(batch)
        expected = 2 * batch['history'][:, :, -1] - batch['history'][:, :, -2]
        expected = expected + torch.tensor([.0001, -10 / 3600 - .0002, .0015])
        expected = torch.where(batch['mask'][:, :, None], expected, 0)
        torch.testing.assert_close(prediction, expected)
        self.assertFalse(prediction.requires_grad)
        self.assertFalse(simulator.model.training)

    def test_batch_sizes_one_and_256(self):
        simulator = self.simulator()
        for size in (1, 256):
            prediction = simulator.step(batch_fixture(counts=tuple(i % 4 + 1 for i in range(size))))
            self.assertEqual(tuple(prediction.shape), (size, 4, 3))
            self.assertTrue(torch.isfinite(prediction).all())

    def test_no_input_mutation_or_motion_state_between_calls(self):
        simulator = self.simulator()
        batch = batch_fixture()
        original = batch['history'].clone()
        expected = simulator.step(batch).clone()
        simulator.step(batch_fixture(counts=(4,)))
        torch.testing.assert_close(simulator.step(batch), expected, rtol=0, atol=0)
        torch.testing.assert_close(batch['history'], original, rtol=0, atol=0)
        self.assertTrue(all(scene.traj is None for scene in batch['scenes']))

    def test_batch_order_is_not_motion_state(self):
        simulator = self.simulator()
        batch = batch_fixture()
        order = torch.tensor([3, 0, 2, 1])
        shuffled = {'history': batch['history'][order], 'mask': batch['mask'][order],
                    'scenes': [batch['scenes'][i] for i in order.tolist()]}
        torch.testing.assert_close(simulator.step(shuffled), simulator.step(batch)[order])

    def test_padding_cannot_influence_real_predictions(self):
        # Use nonzero internal weights so this exercises masked inputs as well.
        with torch.random.fork_rng():
            torch.manual_seed(1)
            model = PoseMLP().eval()
        batch = batch_fixture()
        features = torch.from_numpy(np.stack([encode_scene(s) for s in batch['scenes']]))
        dirty = batch['history'].clone()
        dirty[~batch['mask']] = float('nan')
        torch.testing.assert_close(model(dirty, batch['mask'], features),
                                   model(batch['history'], batch['mask'], features))
        self.assertEqual(model(dirty, batch['mask'], features)[~batch['mask']].count_nonzero(), 0)

    def test_encoder_maps_full_body_ids_and_static_pose(self):
        scene = scene_fixture(3, ramp=True)
        features = encode_scene(scene)
        bodies = features[:176].reshape(8, 22)
        hinges = features[176:256].reshape(4, 4, 5)
        pins = features[256:].reshape(4, 5)
        np.testing.assert_array_equal(bodies[:3, 1:4], np.eye(3))
        np.testing.assert_array_equal(bodies[:4, 19:22], 0)
        np.testing.assert_array_equal(bodies[4:, 19:22], scene.pose0[scene.static])
        np.testing.assert_allclose(hinges[0, 1], [1, .1, .2, -.1, -.2])
        np.testing.assert_allclose(hinges[1, 0], [1, -.1, -.2, .1, .2])
        np.testing.assert_allclose(pins[0], [1, .1, .2, 1, 2])

    def test_encoder_ignores_trajectory_qa_seed_and_initial_dynamic_motion(self):
        scene = scene_fixture(2)
        pose0 = scene.pose0.copy()
        pose0[scene.dynamic] = 123
        poisoned = replace(scene, traj=np.full((2, 300, 3), np.nan), qa={'future': np.nan},
                           seed=(999, 999), vel0=np.full_like(scene.vel0, np.nan), pose0=pose0)
        np.testing.assert_array_equal(encode_scene(scene), encode_scene(poisoned))

    def test_description_changes_reach_reference_network(self):
        batch = batch_fixture(counts=(2,))
        before = encode_scene(batch['scenes'][0])
        scene = batch['scenes'][0]
        friction = scene.friction.copy()
        friction[scene.dynamic[0]] = .9
        after = encode_scene(replace(scene, friction=friction))
        self.assertFalse(np.array_equal(before, after))

    def test_reference_network_supports_training_gradients(self):
        model = PoseMLP()
        batch = batch_fixture()
        features = torch.from_numpy(np.stack([encode_scene(s) for s in batch['scenes']]))
        prediction = model(batch['history'], batch['mask'], features)
        prediction[batch['mask']].square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_missing_checkpoint_does_not_fall_back_to_a_baseline(self):
        with self.assertRaises(FileNotFoundError):
            Simulator(str(self.directory / 'missing'), device='cpu')

    def test_checkpoint_history_must_match_class_declaration(self):
        class OtherHistory(Simulator):
            history = 3
        with self.assertRaisesRegex(ValueError, 'differs'):
            OtherHistory(str(self.directory), device='cpu')

    def test_history_endpoints_can_be_loaded_when_declared(self):
        for h in (1, 10):
            with tempfile.TemporaryDirectory(dir=self.directory) as path:
                save_checkpoint(PoseMLP(ModelConfig(history=h, hidden_dim=8)), path)
                simulator_type = type('ConfiguredSimulator', (Simulator,), {'history': h})
                prediction = simulator_type(path, device='cpu').step(batch_fixture(history=h))
                self.assertEqual(tuple(prediction.shape), (4, 4, 3))

    def test_invalid_mask_history_and_nonfinite_real_pose_are_rejected(self):
        simulator = self.simulator()
        batch = batch_fixture()
        for wrong in ({**batch, 'mask': ~batch['mask']},
                      {**batch, 'history': batch['history'][:, :, :1]},
                      {**batch, 'mask': batch['mask'].float()}):
            with self.assertRaises(ValueError):
                simulator.step(wrong)
        batch['history'][0, 0, 0, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'finite'):
            simulator.step(batch)

    def test_submission_imports_without_project_or_physics_engine(self):
        destination = self.directory / 'portable' / 'submission'
        package_submission(self.directory, destination)
        for name in ('__init__.py', 'predict.py', 'model.py', 'contact_features.py',
                     'attachments.py', 'requirements.txt', 'model.pt'):
            self.assertTrue((destination / name).is_file())
        self.assertEqual((destination / 'model.pt').read_bytes(),
                         (self.directory / 'model.pt').read_bytes())
        scene_path = destination / 'test_scene.json'
        scene_path.write_text(json.dumps(asdict(scene_fixture(2)),
                                        default=lambda value: value.tolist()), encoding='utf-8')
        code = '''
import importlib.abc
import json
import sys
from types import SimpleNamespace

blocked = {'rigid_sim', 'learned_sim', 'pyb2d3', 'Box2D', 'pymunk', 'pybullet', 'mujoco'}
class NoPhysics(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in blocked:
            raise AssertionError('Forbidden inference import: ' + fullname)
sys.meta_path.insert(0, NoPhysics())
sys.path.insert(0, sys.argv[1])
import predict
import torch
with open(sys.argv[3], encoding='utf-8') as handle:
    scene = SimpleNamespace(**json.load(handle))
s = predict.Simulator(sys.argv[2], device='cpu')
result = s.step({'history': torch.zeros(1, 4, s.history, 3),
                 'mask': torch.tensor([[True, True, False, False]]), 'scenes': [scene]})
assert result.shape == (1, 4, 3) and torch.isfinite(result).all()
s.position_correction = 'attachments'
s.attachment_tolerance_m = .002
corrected = s.step({'history': torch.zeros(1, 4, s.history, 3),
                    'mask': torch.tensor([[True, True, False, False]]), 'scenes': [scene]})
assert corrected.shape == result.shape and torch.isfinite(corrected).all()
assert not any(n.split('.')[0] in blocked for n in sys.modules)
'''
        result = subprocess.run([sys.executable, '-I', '-B', '-c', code,
                                 str(destination), str(destination), str(scene_path)],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_packaging_does_not_overwrite_existing_files(self):
        with tempfile.TemporaryDirectory(dir=self.directory) as path:
            marker = Path(path) / 'keep.txt'
            marker.write_text('keep', encoding='utf-8')
            with self.assertRaises(FileExistsError):
                package_submission(self.directory, path)
            self.assertEqual(marker.read_text(encoding='utf-8'), 'keep')

    def test_packaging_missing_weights_leaves_no_destination(self):
        destination = self.directory / 'not_created'
        with self.assertRaises(FileNotFoundError):
            package_submission(self.directory / 'missing', destination)
        self.assertFalse(destination.exists())


if __name__ == '__main__':
    unittest.main()
