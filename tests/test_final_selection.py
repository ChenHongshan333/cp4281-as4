"""Frozen-bundle checks must reject changed weights or extra runtime files."""

from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from rigid_sim.paths import PROJECT_ROOT,TEMP_DIR
from scripts.evaluate import sha256
from scripts.final_test import verify_frozen,test_inventory as inspect_test_headers
from scripts.package_submission import SOURCE_FILES


class FinalSelectionTests(unittest.TestCase):
    def setUp(self):
        TEMP_DIR.mkdir(exist_ok=True)
        self.temporary=tempfile.TemporaryDirectory(dir=TEMP_DIR)
        self.root=Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def bundle(self):
        path=self.root/'submission'
        path.mkdir()
        for name in SOURCE_FILES:
            shutil.copyfile(PROJECT_ROOT/'learned_sim'/name,path/name)
        (path/'model.pt').write_bytes(b'header verification fixture, not a trained checkpoint')
        selection={'status':'frozen_before_test','optimizer_step':26000,
                   'weights_sha256':sha256(path/'model.pt'),
                   'bundle_sha256':{p.name:sha256(p) for p in path.iterdir()}}
        return path,selection

    def test_matching_frozen_bundle_accepted(self):
        path,selection=self.bundle()
        verify_frozen(path,selection)

    def test_changed_weights_rejected(self):
        path,selection=self.bundle()
        (path/'model.pt').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            verify_frozen(path,selection)

    def test_extra_file_rejected(self):
        path,selection=self.bundle()
        (path/'unexpected.py').write_text('')
        with self.assertRaises(ValueError):
            verify_frozen(path,selection)

    def test_incomplete_test_headers_rejected(self):
        folder=self.root/'test'
        folder.mkdir()
        for i in range(5):
            np.savez(folder/f'shard_{i:05d}.npz',ep_template=np.zeros(1000 if i<4 else 999,dtype=np.int8))
        with self.assertRaises(ValueError):
            inspect_test_headers(self.root)
        np.savez(folder/'shard_00004.npz',ep_template=np.zeros(1000,dtype=np.int8))
        self.assertEqual(len(inspect_test_headers(self.root)),5)


if __name__=='__main__':
    unittest.main()
