"""LR endpoints and preservation of conflicting E1/ER checkpoint winners."""

import json
from pathlib import Path
import tempfile
import unittest

import torch

from learned_sim.model import ModelConfig, PoseMLP
from learned_sim.training_control import ValidationCheckpoints, learning_rate
from rigid_sim.paths import TEMP_DIR


class TrainingControlTests(unittest.TestCase):
    def test_cosine_flat_prefix_endpoints_and_monotonic_decay(self):
        values = [learning_rate(i, 10, .0003, schedule='cosine', minimum=.00003, decay_start=2)
                  for i in range(1, 11)]
        self.assertEqual(values[:3], [.0003]*3)
        self.assertAlmostEqual(values[-1], .00003)
        self.assertTrue(all(a >= b for a, b in zip(values, values[1:])))
        self.assertTrue(all(learning_rate(i, 10, .0003) == .0003 for i in range(1, 11)))

    def test_invalid_lr_schedules_are_rejected(self):
        for config in ({'minimum': float('nan')}, {'minimum': .001}, {'schedule': 'unknown'},
                       {'schedule': 'cosine', 'decay_start': 9}):
            with self.assertRaises(ValueError):
                learning_rate(1, 10, .0003, **config)

    def test_all_snapshots_survive_and_e1_er_winners_differ(self):
        TEMP_DIR.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TEMP_DIR) as directory:
            root = Path(directory)
            model = PoseMLP(ModelConfig(hidden_dim=8))
            tracker = ValidationCheckpoints(root, {'position_correction': 'attachments', 'attachment_tolerance_m': .005})
            for step, e1, er in ((1, .4, 25.), (2, .5, 16.), (3, .45, 18.)):
                with torch.no_grad():
                    model.network[-1].bias.fill_(step)
                tracker.snapshot(model, step, {'optimizer_steps': step})
                tracker.select(step, e1, er_percent=er, rollout_status='complete')
            for stage, step in (('best',1), ('best_e1',1), ('best_er',2), ('latest',3)):
                saved = torch.load(root/stage/'model.pt', weights_only=True)
                self.assertEqual(saved['training']['optimizer_steps'], step)
                torch.testing.assert_close(saved['state_dict']['network.4.bias'], torch.full((12,), float(step)))
            for step in (1,2,3):
                self.assertTrue((root/'checkpoints'/f'step_{step:06d}'/'model.pt').is_file())
            choice = json.loads((root/'checkpoint_selection.json').read_text())
            self.assertEqual(choice['best_e1']['step'], 1)
            self.assertEqual(choice['best_er']['step'], 2)
            self.assertEqual(choice['validated_snapshots'], 3)
            with self.assertRaises(ValueError):
                tracker.snapshot(model, 2, {})
            with self.assertRaises(ValueError):
                tracker.select(3, .1)

    def test_missing_or_nonfinite_rollout_does_not_promote_er(self):
        TEMP_DIR.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TEMP_DIR) as directory:
            model = PoseMLP(ModelConfig(hidden_dim=8))
            tracker = ValidationCheckpoints(directory, {})
            tracker.snapshot(model, 1, {})
            tracker.select(1, .5, rollout_status='FAIL')
            self.assertIsNone(tracker.best_er)
            tracker.snapshot(model, 2, {})
            with self.assertRaises(ValueError):
                tracker.select(2, .4, er_percent=float('nan'))
            self.assertFalse((Path(directory)/'best_er').exists())


if __name__ == '__main__':
    unittest.main()
