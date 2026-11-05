"""Check LR changes keep AdamW memory and control continuation intact."""

from copy import deepcopy
import unittest

import torch

from learned_sim.lr_finetune import restore_for_finetune
from learned_sim.interaction import InteractionModel,InteractionConfig
from learned_sim.continuation import train_update
from learned_sim.training import SceneFeatureCache
from tests.test_predict import batch_fixture


class LRFinetuneTests(unittest.TestCase):
    def test_only_lr_changes_and_moments_survive(self):
        torch.set_num_threads(1)
        torch.manual_seed(4281)
        model=InteractionModel(InteractionConfig(hidden_dim=16))
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=1e-6,foreach=False)
        batch=batch_fixture(history=4,counts=(2,3))
        batch['episode']=torch.arange(2)
        batch['target']=batch['history'][:,:,-1:,:]+.001
        for _ in range(2):
            train_update(model,optimizer,batch,SceneFeatureCache(),'cpu')
        saved=deepcopy({'model_state':model.state_dict(),'optimizer_state':optimizer.state_dict(),
                        'torch_rng_state':torch.get_rng_state(),'cuda_rng_states':[]})
        expected_loss=train_update(model,optimizer,batch,SceneFeatureCache(),'cpu')
        branches=[]
        for lr in (.0003,.0001):
            current=InteractionModel(model.config)
            opt=torch.optim.AdamW(current.parameters(),lr=.9)
            self.assertEqual(restore_for_finetune(current,opt,saved,'cpu',lr),[.0003])
            for key,value in saved['optimizer_state']['state'].items():
                for field,tensor in value.items():
                    self.assertTrue(torch.equal(tensor,opt.state_dict()['state'][key][field]))
            oldgroup=saved['optimizer_state']['param_groups'][0]
            group=opt.state_dict()['param_groups'][0]
            self.assertEqual({k:v for k,v in group.items() if k!='lr'},
                             {k:v for k,v in oldgroup.items() if k!='lr'})
            loss=train_update(current,opt,batch,SceneFeatureCache(),'cpu')
            self.assertEqual(loss,expected_loss)
            branches.append((current,opt))
        for key,value in model.state_dict().items():
            self.assertTrue(torch.equal(value,branches[0][0].state_dict()[key]))
            baseline=saved['model_state'][key]
            torch.testing.assert_close(branches[1][0].state_dict()[key]-baseline,
                                       (value-baseline)/3,rtol=.005,atol=1e-7)
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(branches[0][0].parameters(),branches[1][0].parameters())))
        self.assertTrue(all(int(s['step'])==2 for s in saved['optimizer_state']['state'].values()))

    def test_invalid_lr_rejected(self):
        for lr in (0.,-1.,float('nan'),float('inf')):
            with self.assertRaises(ValueError):
                restore_for_finetune(None,None,{},'cpu',lr)


if __name__=='__main__':
    unittest.main()
