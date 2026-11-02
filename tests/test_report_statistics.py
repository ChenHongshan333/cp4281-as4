"""Report accounting, corrupted-shard rejection, and read-only audit integration."""

from rigid_sim.paths import TEMP_DIR

from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.reporting.collect_data_statistics import Histograms, collect, validate_shard
from rigid_sim.episode_generator import generate_episode
from rigid_sim.dataset_generation import build_dataset
from rigid_sim.quality_checks import LIMITS
from scripts.reporting.report_statistics import summarize
from rigid_sim.shard_io import episode_arrays, pack_shard


class ReportStatisticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parent = TEMP_DIR
        parent.mkdir(exist_ok=True)
        cls.temporary = tempfile.TemporaryDirectory(prefix='report_test_', dir=parent)
        cls.folder = Path(cls.temporary.name)
        cls.root = cls.folder / 'data'
        with redirect_stdout(io.StringIO()):
            build_dataset(cls.root, {'train': 10, 'val': 2, 'test': 2}, progress_every=0)
        cls.meta = json.loads((cls.root / 'meta.json').read_text())
        cls.episode = generate_episode('chain', index=0)
        cls.arrays = pack_shard([episode_arrays(cls.episode)])

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_histogram_endpoints_and_outside_values_are_counted(self):
        h = Histograms()
        h.add('value', [-1, 0, .5, 1, 2], 0, 1)
        h.add('value', [0], 0, 1)
        result = h.result()['value']
        self.assertEqual(result['n'], 6)
        self.assertEqual(sum(result['counts']), 4)
        self.assertEqual(result['zeros'], 2)
        self.assertEqual((result['underflow'], result['overflow']), (1, 1))
        self.assertEqual(result['minimum'], -1)
        self.assertEqual(result['maximum'], 2)

    def test_metadata_rejects_inconsistent_object_denominators(self):
        bad = deepcopy(self.meta)
        bad['split_statistics']['train']['shape_counts']['circle'] += 1
        with self.assertRaisesRegex(ValueError, 'Dynamic object counts'):
            summarize(bad)

    def test_metadata_rejects_inconsistent_attempt_accounting(self):
        bad = deepcopy(self.meta)
        bad['generation']['attempts'] += 1
        with self.assertRaisesRegex(ValueError, 'Attempt accounting'):
            summarize(bad)

    def test_shard_rejects_nonfinite_trajectory(self):
        z = {k: v.copy() for k, v in self.arrays.items()}
        z['traj'][0, 10, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'Invalid array: traj'):
            validate_shard(z, 0, 1, LIMITS.metadata())

    def test_shard_rejects_invalid_offsets_and_initial_pose(self):
        z = {k: v.copy() for k, v in self.arrays.items()}
        z['ep_body'][-1] -= 1
        with self.assertRaisesRegex(ValueError, 'body offsets'):
            validate_shard(z, 0, 1, LIMITS.metadata())
        z = {k: v.copy() for k, v in self.arrays.items()}
        z['traj'][0, 0, 0] += .1
        with self.assertRaisesRegex(ValueError, 'Frame zero'):
            validate_shard(z, 0, 1, LIMITS.metadata())

    def test_output_guards_protect_dataset_and_existing_reports(self):
        with self.assertRaisesRegex(ValueError, 'outside'):
            collect(self.root, self.root / 'audit.json')
        report = self.folder / 'existing.json'
        report.write_text('preserve me')
        with self.assertRaisesRegex(ValueError, 'already exists'):
            collect(self.root, report)
        self.assertEqual(report.read_text(), 'preserve me')

    def test_real_shards_match_metadata_without_modification(self):
        files = [p for p in self.root.rglob('*') if p.is_file()]
        before = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in files}
        output = self.folder / 'audit.json'
        with redirect_stdout(io.StringIO()):
            result = collect(self.root, output)
        stats = summarize(self.meta)
        self.assertEqual(stats['episodes'], 14)
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(len(result['checked_shards']), 3)
        self.assertEqual(result['split_statistics'], self.meta['split_statistics'])
        self.assertEqual(result['histograms']['density']['n'], stats['dynamic_objects'])
        self.assertEqual(result['histograms']['surface_friction']['n'], 14)
        self.assertEqual(json.loads(output.read_text())['status'], 'complete')
        self.assertEqual(before, {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in files})


if __name__ == '__main__':
    unittest.main()
