"""Integrity guards for the frozen candidate before final test data access."""

import copy
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from rigid_sim.paths import PROJECT_ROOT
from scripts.freeze_interaction_submission import read, verify_bundle
from scripts.final_test_interaction import verify_evaluator

SELECTION = PROJECT_ROOT / 'reports/part2/final_selection_interaction.json'
BUNDLE = PROJECT_ROOT / 'outputs/part2_submission/interaction_h4_47500/submission'


@unittest.skipUnless(SELECTION.is_file() and BUNDLE.is_dir(), 'Frozen local artifact not present')
class FrozenInteractionTests(unittest.TestCase):
    def test_frozen_bundle_and_evaluator_match(self):
        selection = read(SELECTION)
        verify_bundle(BUNDLE, selection)
        verify_evaluator(selection)
        changed = copy.deepcopy(selection)
        changed['evaluator_sha256']['learned_sim/metrics.py'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'Frozen evaluator changed'):
            verify_evaluator(changed)

    def test_tampered_weights_rejected_before_dataset_access(self):
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT / '.tmp') as temporary:
            root = Path(temporary)
            bundle = root / 'submission'
            shutil.copytree(BUNDLE, bundle)
            with (bundle / 'model.pt').open('ab') as handle:
                handle.write(b'corruption')
            process = subprocess.run(
                [sys.executable, '-B', '-m', 'scripts.final_test_interaction',
                 '--root', str(root / 'missing_dataset'), '--bundle', str(bundle),
                 '--selection', str(SELECTION), '--output', str(root / 'result'), '--device', 'cpu'],
                cwd=PROJECT_ROOT, capture_output=True, text=True)
            self.assertNotEqual(process.returncode, 0)
            self.assertIn('Frozen bundle changed: model.pt', process.stderr)
            self.assertNotIn('meta.json', process.stderr)
            self.assertFalse((root / 'result').exists())

    def test_protocol_change_rejected(self):
        selection = read(SELECTION)
        selection['test_protocol']['windows'] = 100
        with self.assertRaisesRegex(ValueError, 'test protocol'):
            verify_bundle(BUNDLE, selection)


if __name__ == '__main__':
    unittest.main()
