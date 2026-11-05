"""Experimental model invariants, separate from the frozen submission tests."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from learned_sim.interaction import InteractionConfig,InteractionModel,load_predictor,save_model
from learned_sim.model import encode_scene
from rigid_sim.paths import TEMP_DIR
from scripts.train_interaction import matched_windows,parameter_digest
from tests.test_predict import batch_fixture


class InteractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        TEMP_DIR.mkdir(exist_ok=True)

    def inputs(self,history=4,counts=(1,2,3,4)):
        batch=batch_fixture(history=history,counts=counts)
        features=torch.from_numpy(np.stack([encode_scene(s) for s in batch['scenes']]))
        return batch,features

    def test_equal_initialization_and_sampling(self):
        digests=[]
        pairs=[]
        draws=torch.tensor([0,295,296,591])
        for h in (2,4):
            torch.manual_seed(4281)
            model=InteractionModel(InteractionConfig(history=h))
            digests.append(parameter_digest(model))
            indices,pair=matched_windows(draws,h)
            self.assertTrue(torch.equal(indices//(300-h),pair[:,0]))
            self.assertTrue(torch.equal(indices%(300-h)+h-1,pair[:,1]))
            pairs.append(pair)
        self.assertEqual(*digests)
        self.assertTrue(torch.equal(*pairs))
        self.assertEqual(pairs[0][:,1].tolist(),[3,298,3,298])

    def test_gradients_and_padding(self):
        batch,features=self.inputs()
        model=InteractionModel()
        output=model(batch['history'],batch['mask'],features)
        corrupted=batch['history'].clone()
        corrupted[~batch['mask']]=float('nan')
        torch.testing.assert_close(output,model(corrupted,batch['mask'],features))
        self.assertTrue(torch.equal(output[~batch['mask']],torch.zeros_like(output[~batch['mask']])))
        output.square().sum().backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_body_permutation(self):
        batch,features=self.inputs(counts=(4,))
        model=InteractionModel()
        order=torch.tensor([2,0,3,1])
        bodies=features[:,:176].reshape(1,8,22)
        hinges=features[:,176:256].reshape(1,4,4,5)
        pins=features[:,256:].reshape(1,4,5)
        changed=torch.cat((torch.cat((bodies[:,order],bodies[:,4:]),dim=1).flatten(1),
                           hinges[:,order][:,:,order].flatten(1),pins[:,order].flatten(1)),dim=1)
        original=model(batch['history'],batch['mask'],features)
        permuted=model(batch['history'][:,order],batch['mask'][:,order],changed)
        torch.testing.assert_close(permuted,original[:,order],rtol=1e-5,atol=1e-6)

    def test_roundtrip_history_and_batch_contract(self):
        with tempfile.TemporaryDirectory(dir=TEMP_DIR) as folder:
            for h in (2,4):
                directory=Path(folder)/str(h)
                save_model(InteractionModel(InteractionConfig(history=h)),directory)
                predictor=load_predictor(directory,'cpu')
                self.assertEqual(predictor.history,h)
                for counts in ((1,), (1,2,3,4), (4,)*256):
                    batch,_=self.inputs(history=h,counts=counts)
                    before=batch['history'].clone()
                    first=predictor.step(batch)
                    predictor.step(batch_fixture(history=h,counts=(2,)))
                    torch.testing.assert_close(first,predictor.step(batch))
                    torch.testing.assert_close(before,batch['history'])
                    self.assertTrue(torch.isfinite(first).all())
                    self.assertEqual(tuple(first.shape),(len(counts),4,3))


if __name__=='__main__':
    unittest.main()
