"""Verify split training preserves optimizer, model and sampling state on CPU."""

from copy import deepcopy
import hashlib
import unittest

import torch

from learned_sim.continuation import rebuild_sampler,restore_state,train_update
from learned_sim.interaction import InteractionConfig,InteractionModel
from learned_sim.training import SceneFeatureCache
from tests.test_predict import batch_fixture


class ContinuationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_sampler_reconstruction_and_corruption(self):
        manifest={'seed':4281,'train_episodes_used':3,'batch_size':8}
        generator=torch.Generator().manual_seed(4282)
        stream=hashlib.sha256()
        for _ in range(3):
            draws=torch.randint(3*296,(8,),generator=generator)
            stream.update(torch.stack((draws//296,3+draws%296),dim=1).numpy().tobytes())
        state={'step':3,'sampler_state':generator.get_state(),'training_pair_stream_sha256':stream.hexdigest()}
        restored,digest=rebuild_sampler(manifest,state)
        self.assertEqual(digest.hexdigest(),stream.hexdigest())
        self.assertTrue(torch.equal(torch.randint(888,(8,),generator=generator),torch.randint(888,(8,),generator=restored)))
        with self.assertRaises(ValueError):
            rebuild_sampler(manifest,{**state,'training_pair_stream_sha256':'wrong'})
        with self.assertRaises(ValueError):
            rebuild_sampler(manifest,{**state,'sampler_state':torch.Generator().get_state()})

    def test_split_and_uninterrupted_training_match_exactly(self):
        for history in (2,4):
            with self.subTest(history=history):
                torch.manual_seed(4281)
                model=InteractionModel(InteractionConfig(history=history,hidden_dim=16))
                optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=1e-6,foreach=False)
                batch=batch_fixture(history=history,counts=(2,3))
                batch['episode']=torch.arange(2)
                batch['target']=batch['history'][:,:,-1:, :]+.001
                cache=SceneFeatureCache()
                for _ in range(2):
                    train_update(model,optimizer,batch,cache,'cpu')
                saved=deepcopy({'model_state':model.state_dict(),'optimizer_state':optimizer.state_dict(),
                                'torch_rng_state':torch.get_rng_state(),'cuda_rng_states':[]})
                expected_loss=train_update(model,optimizer,batch,cache,'cpu')
                expected_rng=torch.rand(5)
                resumed=InteractionModel(model.config)
                resumed_optimizer=torch.optim.AdamW(resumed.parameters(),lr=.0003,weight_decay=1e-6,foreach=False)
                restore_state(resumed,resumed_optimizer,saved,'cpu')
                actual_loss=train_update(resumed,resumed_optimizer,batch,SceneFeatureCache(),'cpu')
                self.assertEqual(expected_loss,actual_loss)
                self.assertTrue(torch.equal(expected_rng,torch.rand(5)))
                for key,value in model.state_dict().items():
                    self.assertTrue(torch.equal(value,resumed.state_dict()[key]),key)
                for key,value in optimizer.state_dict()['state'].items():
                    for field,tensor in value.items():
                        self.assertTrue(torch.equal(tensor,resumed_optimizer.state_dict()['state'][key][field]))


if __name__=='__main__':
    unittest.main()
