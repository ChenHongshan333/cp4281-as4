"""Particle training loss and actual parameter-update checks; no engine."""

import tempfile
import unittest

import torch

from learned_sim.model import ModelConfig, PoseMLP, save_checkpoint
from learned_sim.predict import Simulator
from learned_sim.training import SceneFeatureCache, particle_mse, predict_for_loss
from learned_sim.attachments import correct_attachments
from rigid_sim.paths import TEMP_DIR
from tests.test_predict import batch_fixture


class TrainingTests(unittest.TestCase):
    def test_training_through_correction_keeps_gradients_and_matches_saved_inference(self):
        batch = batch_fixture(counts=(2, 3))
        batch['episode'] = torch.arange(2)
        features, moments = SceneFeatureCache().batch(batch['episode'], batch['scenes'], 'cpu')
        with torch.random.fork_rng():
            torch.manual_seed(4281)
            model = PoseMLP(ModelConfig(hidden_dim=16, contact_mode='geometry'))
        with torch.no_grad():
            model.network[-1].weight.zero_()
            model.network[-1].bias.zero_()
            raw = model(batch['history'], batch['mask'], features)
            shifted = raw.clone()
            shifted[:, :, 0] += .01
            shifted[:, :, 2] += .04
            target = correct_attachments(shifted, batch['mask'], batch['scenes'], .005)
        raw_training = predict_for_loss(model, batch['history'], batch['mask'], features, batch['scenes'])
        torch.testing.assert_close(raw_training, raw)
        def prediction():
            return predict_for_loss(model, batch['history'], batch['mask'], features, batch['scenes'],
                                    attachment_tolerance_m=.005)
        torch.testing.assert_close(prediction(), correct_attachments(raw, batch['mask'], batch['scenes'], .005))
        def loss():
            return particle_mse(prediction(), target, batch['mask'], moments) / .01**2
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
        before = loss().item()
        for _ in range(30):
            optimizer.zero_grad()
            value = loss()
            value.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            self.assertTrue(any(p.grad.abs().max() > 0 for p in model.parameters()))
            optimizer.step()
        self.assertLess(loss().item(), before*.95)
        TEMP_DIR.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TEMP_DIR) as path:
            save_checkpoint(model, path, position_correction='attachments', attachment_tolerance_m=.005)
            loaded = Simulator(path, device='cpu')
            self.assertEqual(loaded.position_correction, 'attachments')
            self.assertEqual(loaded.attachment_tolerance_m, .005)
            torch.testing.assert_close(loaded.step(batch), prediction())

    def test_checkpoint_writer_validates_correction_before_creating_output(self):
        TEMP_DIR.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TEMP_DIR) as directory:
            from pathlib import Path
            destination = Path(directory) / 'invalid'
            for settings in ({'position_correction': 'unknown'},
                             {'attachment_tolerance_m': .005},
                             {'position_correction': 'attachments', 'attachment_tolerance_m': float('nan')}):
                with self.assertRaises(ValueError):
                    save_checkpoint(PoseMLP(), destination, **settings)
                self.assertFalse(destination.exists())

    def test_moment_loss_matches_explicit_unweighted_particles(self):
        # Non-centred means expose cross terms that vanish for symmetric shapes.
        points = [torch.tensor([[1., 0.], [.2, .8]], dtype=torch.float64),
                  torch.tensor([[0., 0.], [.5, .1], [-.2, .3]], dtype=torch.float64)]
        prediction = torch.tensor([[[.3, .4, .7], [.1, -.3, -.4], [0, 0, 0], [0, 0, 0]]],
                                  dtype=torch.float64, requires_grad=True)
        target = torch.tensor([[[.2, -.1, .2], [.3, .4, .1], [0, 0, 0], [0, 0, 0]]], dtype=torch.float64)
        mask = torch.tensor([[True, True, False, False]])
        moments = torch.zeros(1, 4, 3, dtype=torch.float64)
        expected = []
        for b, p in enumerate(points):
            moments[0, b, :2] = p.mean(dim=0)
            moments[0, b, 2] = p.square().sum(dim=1).mean()
            def world(pose):
                c, s = pose[2].cos(), pose[2].sin()
                return torch.stack((c*p[:, 0] - s*p[:, 1], s*p[:, 0] + c*p[:, 1]), dim=-1) + pose[:2]
            expected.append((world(prediction[0, b]) - world(target[0, b])).square().sum(-1).mean())
        actual = particle_mse(prediction, target, mask, moments)
        torch.testing.assert_close(actual, torch.stack(expected).mean(), rtol=1e-12, atol=1e-12)
        actual.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_loss_masks_padding_and_averages_scenes_equally(self):
        prediction = torch.zeros(2, 4, 3, dtype=torch.float64)
        prediction[0, 0, 0] = 1
        prediction[1, :2, 0] = 3
        mask = torch.tensor([[True, False, False, False], [True, True, False, False]])
        prediction[~mask] = float('nan')
        prediction.requires_grad_()
        target = torch.zeros_like(prediction)
        loss = particle_mse(prediction, target, mask, torch.zeros_like(prediction))
        self.assertEqual(loss.item(), (1 + 9) / 2)
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertEqual(prediction.grad[~mask].count_nonzero(), 0)

    def test_optimizer_reduces_loss_and_trained_checkpoint_loads(self):
        batch = batch_fixture()
        batch['episode'] = torch.arange(4)
        cache = SceneFeatureCache()
        features, moments = cache.batch(batch['episode'], batch['scenes'], 'cpu')
        with torch.random.fork_rng():
            torch.manual_seed(4281)
            model = PoseMLP(ModelConfig(hidden_dim=16))
        torch.nn.init.zeros_(model.network[-1].weight)
        torch.nn.init.zeros_(model.network[-1].bias)
        target = batch['history'][:, :, -1].clone()
        target[:, :, 0] += .01
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        def loss():
            return particle_mse(model(batch['history'], batch['mask'], features), target,
                                batch['mask'], moments) / .01**2
        before = loss().item()
        for _ in range(50):
            optimizer.zero_grad()
            value = loss()
            value.backward()
            optimizer.step()
        self.assertLess(loss().item(), before)
        TEMP_DIR.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TEMP_DIR) as path:
            checkpoint = save_checkpoint(model, path, training={'split': 'train', 'optimizer_steps': 50})
            loaded = Simulator(path, device='cpu')
            torch.testing.assert_close(loaded.step(batch), model(batch['history'], batch['mask'], features))
            metadata = torch.load(checkpoint, weights_only=True)['training']
            self.assertEqual(metadata['optimizer_steps'], 50)
            self.assertFalse(checkpoint.with_suffix('.pt.partial').exists())
        self.assertEqual(len(cache.values), 4)


if __name__ == '__main__':
    unittest.main()
