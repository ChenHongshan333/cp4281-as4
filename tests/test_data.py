"""Assignment-format, particle round-trip, replay, and DataLoader checks."""

from rigid_sim.paths import PROJECT_ROOT, TEMP_DIR

from pathlib import Path
import re
import shutil
import tempfile
import unittest

import numpy as np
import torch

from rigid_sim.episode_generator import generate_episode
from rigid_sim.parameters import Geometry
from rigid_sim.particles import particleize
from rigid_sim.physical_system import PhysicalScene, record
from rigid_sim.rigid_data import RigidBodyDataset, collate, read_shard
from rigid_sim.scene_templates import SCENE_TYPES
from rigid_sim.shard_io import episode_arrays, pack_shard, replay_recipe, write_shard
from rigid_sim.simulation_settings import SETTINGS


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources = [generate_episode(kind, index=4) for kind in SCENE_TYPES]
        cls.entries = [episode_arrays(source) for source in cls.sources]

    def setUp(self):
        self.tmp_root = TEMP_DIR.resolve()
        self.tmp_root.mkdir(exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix='data_test_', dir=self.tmp_root)).resolve()
        assert self.root.parent == self.tmp_root

    def tearDown(self):
        if self.root.resolve().parent != self.tmp_root:
            raise RuntimeError('Unsafe test cleanup path.')
        shutil.rmtree(self.root)

    def write(self, split='train', entries=None):
        path = self.root / split / 'shard_00000.npz'
        arrays = pack_shard(self.entries if entries is None else entries)
        write_shard(path, arrays)
        return path

    def test_assignment_code_was_copied_unchanged(self):
        text = (PROJECT_ROOT / 'assignment.md').read_text(encoding='utf-8')
        copied = (PROJECT_ROOT / 'rigid_sim' / 'rigid_data.py').read_text(encoding='utf-8')
        for block in re.findall(r'```python\n(.*?)```', text, flags=re.S):
            if 'class Episode:' in block or 'class RigidBodyDataset(' in block:
                self.assertIn(block.rstrip(), copied)

    def test_all_fields_round_trip_through_assignment_reader(self):
        path = self.write()
        decoded = read_shard(path)
        self.assertEqual(len(decoded), 7)
        for source, entry, loaded in zip(self.sources, self.entries, decoded):
            self.assertEqual(loaded.scene_type, source.generated.plan.scene_type)
            self.assertEqual(loaded.seed, (source.generated.index, source.generated.attempt))
            for field, key in [('kind','body_kind'), ('static','body_static'), ('radius','body_radius'),
                               ('pose0','body_pose0'), ('vel0','body_vel0'), ('density','body_density'),
                               ('friction','body_friction'), ('restitution','body_restitution'),
                               ('mass','body_mass'), ('inertia','body_inertia'), ('hinge_body','hinge_body'),
                               ('hinge_particle','hinge_particle'), ('hinge_local','hinge_local'),
                               ('pin_body','pin_body'), ('pin_particle','pin_particle'),
                               ('pin_local','pin_local'), ('pin_world','pin_world'), ('traj','traj')]:
                np.testing.assert_array_equal(getattr(loaded, field), entry[key])
            np.testing.assert_array_equal(loaded.dynamic, np.flatnonzero(~entry['body_static']))
            for i, vertex in enumerate(loaded.verts):
                np.testing.assert_array_equal(vertex, entry['body_verts'][i, :entry['body_nverts'][i]])
            for key, value in loaded.qa.items():
                self.assertEqual(value, float(entry[f'qa_{key}'][0]))

    def test_offsets_dtypes_and_episode_local_body_indices(self):
        path = self.write()
        with np.load(path, allow_pickle=False) as z:
            self.assertEqual(z['ep_seed'].dtype, np.int64)
            self.assertEqual(z['ep_template'].dtype, np.int8)
            self.assertEqual(z['body_kind'].dtype, np.int8)
            self.assertEqual(z['body_static'].dtype, np.bool_)
            for key in ('ep_body','ep_hinge','ep_pin','ep_dyn','hinge_body','hinge_particle','pin_body','pin_particle'):
                self.assertEqual(z[key].dtype, np.int32)
            for key in ('body_radius','body_pose0','body_vel0','body_verts','body_mass','body_inertia','traj','hinge_local','pin_local','pin_world'):
                self.assertEqual(z[key].dtype, np.float32)
            self.assertTrue(all(z[key].dtype.kind != 'O' for key in z.files))
            for offset, field in [('ep_body','body_kind'),('ep_hinge','hinge_body'),('ep_pin','pin_body'),('ep_dyn','traj')]:
                self.assertEqual(z[offset][0], 0)
                self.assertEqual(z[offset][-1], len(z[field]))
                self.assertEqual(len(z[offset]), 8)
        for loaded in read_shard(path):
            if len(loaded.hinge_body):
                self.assertLess(int(loaded.hinge_body.max()), len(loaded.kind))
            if len(loaded.pin_body):
                self.assertLess(int(loaded.pin_body.max()), len(loaded.kind))
            self.assertTrue(np.all(loaded.mass[loaded.static] == 0))
            self.assertTrue(np.all(loaded.inertia[loaded.static] == 0))
            np.testing.assert_array_equal(loaded.pose0[loaded.dynamic], loaded.traj[:, 0])

    def test_empty_attachments_are_typed_and_readable(self):
        loaded = read_shard(self.write(entries=[self.entries[0]]))[0]
        self.assertEqual(loaded.hinge_body.shape, (0, 2))
        self.assertEqual(loaded.hinge_local.shape, (0, 2, 2))
        self.assertEqual(loaded.pin_body.shape, (0,))
        self.assertEqual(loaded.pin_local.shape, (0, 2))

    def test_particles_and_attachment_indices_survive_serialization(self):
        decoded = read_shard(self.write())
        for source, loaded in zip(self.sources, decoded):
            by_body = {}
            for i, original in zip(loaded.dynamic, source.generated.particle_data.sets):
                shape = Geometry(('circle','box','triangle')[loaded.kind[i]], loaded.radius[i], loaded.verts[i])
                restored = particleize(shape, loaded.mass[i], loaded.inertia[i])
                np.testing.assert_array_equal(restored.positions, original.positions)
                np.testing.assert_array_equal(restored.masses, original.masses)
                by_body[i] = restored
            for pair, indices, local in zip(loaded.hinge_body, loaded.hinge_particle, loaded.hinge_local):
                for body, index, point in zip(pair, indices, local):
                    self.assertLess(index, by_body[body].boundary_count)
                    np.testing.assert_array_equal(by_body[body].positions[index].astype(np.float32), point)
            for body, index, point in zip(loaded.pin_body, loaded.pin_particle, loaded.pin_local):
                np.testing.assert_array_equal(by_body[body].positions[index].astype(np.float32), point)

    def test_optional_constructor_arrays_preserve_exact_replay(self):
        path = self.write()
        for i, source in enumerate(self.sources):
            recipe = replay_recipe(path, i, SETTINGS.metadata())
            scene = PhysicalScene.from_recipe(recipe)
            self.assertEqual(record(scene)['traj'].tobytes(), source.data['traj'].tobytes())

    def test_window_indexing_horizon_and_last_frame(self):
        self.write()
        data = RigidBodyDataset(self.root, 'train', history=4, horizon=3)
        self.assertEqual(len(data), 7 * 294)
        first, last = data[0], data[293]
        self.assertEqual(first['t'], 3)
        self.assertEqual(last['t'], 296)
        np.testing.assert_array_equal(first['poses'].numpy(), self.entries[0]['traj'][:, :7])
        np.testing.assert_array_equal(last['poses'].numpy(), self.entries[0]['traj'][:, 293:300])
        self.assertEqual(data[294]['episode'], 1)

    def test_episode_mode_starts_rollout_at_frame_10(self):
        self.write('val')
        data = RigidBodyDataset(self.root, 'val', history=4, mode='episode', start=10)
        batch = collate([data[i] for i in range(7)])
        self.assertEqual(batch['history'].shape, (7, 4, 4, 3))
        self.assertEqual(batch['target'].shape, (7, 4, 290, 3))
        n = len(self.entries[0]['traj'])
        np.testing.assert_array_equal(batch['history'][0, :n].numpy(), self.entries[0]['traj'][:, 6:10])
        np.testing.assert_array_equal(batch['target'][0, :n].numpy(), self.entries[0]['traj'][:, 10:300])

    def test_dataloader_masks_and_padding(self):
        self.write()
        data = RigidBodyDataset(self.root, 'train', history=4)
        items = [data[i * 296] for i in range(7)]
        batch = collate(items)
        self.assertEqual(batch['history'].dtype, torch.float32)
        self.assertEqual(batch['target'].shape, (7, 4, 1, 3))
        self.assertEqual(batch['mask'].dtype, torch.bool)
        for i, entry in enumerate(self.entries):
            n = len(entry['traj'])
            self.assertEqual(int(batch['mask'][i].sum()), n)
            self.assertEqual(int(torch.count_nonzero(batch['history'][i, n:])), 0)
            self.assertEqual(int(torch.count_nonzero(batch['target'][i, n:])), 0)
        loader = torch.utils.data.DataLoader(data, batch_size=8, shuffle=True, num_workers=0, collate_fn=collate)
        self.assertEqual(next(iter(loader))['history'].shape, (8, 4, 4, 3))

    def test_shard_size_and_existing_file_guards(self):
        with self.assertRaises(ValueError):
            pack_shard([])
        with self.assertRaises(ValueError):
            pack_shard([self.entries[0]] * 1001)
        path = self.write()
        old = path.read_bytes()
        with self.assertRaises(FileExistsError):
            write_shard(path, pack_shard(self.entries))
        self.assertEqual(path.read_bytes(), old)

    def test_small_dataset_driver_and_meta(self):
        import json
        from rigid_sim.dataset_generation import build_dataset
        root = self.root / 'small_dataset'
        meta = build_dataset(root, {'train': 2, 'val': 1, 'test': 1}, progress_every=0)
        self.assertEqual(meta['status'], 'complete')
        self.assertEqual(meta['generated_counts'], {'train': 2, 'val': 1, 'test': 1})
        self.assertEqual(meta['purpose'], 'benchmark')
        self.assertEqual(meta['generation']['accepted'], 4)
        self.assertEqual(len(meta['shards']), 3)
        self.assertEqual(len(read_shard(root / 'train' / 'shard_00000.npz')), 2)
        self.assertEqual(json.loads((root / 'meta.json').read_text())['seed'], 4281)
        with self.assertRaises(FileExistsError):
            build_dataset(root, {'train': 1})

    def test_large_benchmark_and_partial_formal_counts_are_rejected(self):
        from unittest.mock import patch
        from rigid_sim.dataset_generation import build_dataset
        root = self.root / 'must_not_generate'
        with patch('rigid_sim.dataset_generation.generate_episode', side_effect=AssertionError('Generation must not start')):
            with self.assertRaises(ValueError):
                build_dataset(root, {'train': 100000})
            with self.assertRaises(ValueError):
                build_dataset(root, {'train': 1}, purpose='dataset')
        self.assertFalse(root.exists())


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
