"""Independent metric agreement and padding/gradient tests for distance loss."""

import unittest

import numpy as np
import torch

from learned_sim.distance_loss import ParticlePointCache,particle_distance,objective_update
from learned_sim.metrics import scene_error,episode_particles
from learned_sim.interaction import InteractionModel,InteractionConfig
from learned_sim.training import SceneFeatureCache
from tests.test_predict import batch_fixture


class DistanceLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_matches_numpy_metric_and_gradients(self):
        points=torch.tensor([[[[0.,0.],[.2,.1],[-.1,.3]],[[.4,-.2],[0.,0.],[0.,0.]],
                              [[0.,0.]]*3,[[0.,0.]]*3]],dtype=torch.float64)
        valid=torch.tensor([[[True,True,True],[True,False,False],[False]*3,[False]*3]])
        mask=torch.tensor([[True,True,False,False]])
        target=torch.zeros(1,4,3,dtype=torch.float64)
        prediction=torch.tensor([[[.01,-.02,.03],[-.03,.02,-.01],[0,0,0],[0,0,0]]],
                                dtype=torch.float64,requires_grad=True)
        expected=scene_error(prediction.detach().numpy()[0,:2],target.numpy()[0,:2],
                             [points[0,0].numpy(),points[0,1,:1].numpy()])
        self.assertAlmostEqual(particle_distance(prediction,target,mask,points,valid).item(),expected,places=13)
        self.assertTrue(torch.autograd.gradcheck(lambda p:particle_distance(p,target,mask,points,valid),
                                                (prediction,),eps=1e-6,atol=1e-6))

    def test_equal_body_scene_weighting_and_nan_padding(self):
        mask=torch.tensor([[True,True,False,False],[True,False,False,False]])
        points=torch.zeros(2,4,256,2,dtype=torch.float64)
        valid=torch.zeros(2,4,256,dtype=torch.bool)
        valid[0,0,:2]=True;valid[0,1]=True;valid[1,0,:7]=True
        points[~valid]=float('nan')
        target=torch.zeros(2,4,3,dtype=torch.float64)
        target[~mask]=float('nan')
        prediction=target.clone()
        prediction[0,0,0]=1;prediction[0,1,0]=3;prediction[1,0,0]=5
        prediction.requires_grad_()
        loss=particle_distance(prediction,target,mask,points,valid)
        self.assertAlmostEqual(loss.item(),3.5)
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertTrue(torch.equal(prediction.grad[~mask],torch.zeros_like(prediction.grad[~mask])))

    def test_zero_error_has_finite_zero_gradient_and_full_turn_is_equivalent(self):
        mask=torch.tensor([[True,False,False,False]])
        points=torch.ones(1,4,2,2,dtype=torch.float64)*.1
        valid=mask[:,:,None].expand(-1,-1,2)
        prediction=torch.zeros(1,4,3,dtype=torch.float64,requires_grad=True)
        target=torch.zeros_like(prediction)
        loss=particle_distance(prediction,target,mask,points,valid)
        self.assertEqual(loss.item(),0.)
        loss.backward()
        self.assertTrue(torch.equal(prediction.grad,torch.zeros_like(prediction.grad)))
        turn=prediction.detach().clone();turn[0,0,2]=2*torch.pi
        self.assertLess(particle_distance(turn,target,mask,points,valid).item(),1e-12)

    def test_point_cache_and_distance_update(self):
        batch=batch_fixture(history=4,counts=(1,2,3,4))
        batch['episode']=torch.arange(4)
        batch['target']=batch['history'][:,:,-1:,:]+.001
        cache=ParticlePointCache()
        points,valid=cache.batch(batch['episode'],batch['scenes'],'cpu')
        for b,scene in enumerate(batch['scenes']):
            for body,expected in enumerate(episode_particles(scene)):
                np.testing.assert_allclose(points[b,body,valid[b,body]].numpy(),expected,atol=1e-7)
        model=InteractionModel(InteractionConfig(hidden_dim=16))
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=1e-6,foreach=False)
        before={k:v.clone() for k,v in model.state_dict().items()}
        value=objective_update(model,optimizer,batch,SceneFeatureCache(),cache,'cpu','distance')
        self.assertTrue(np.isfinite(value))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertTrue(any(not torch.equal(v,before[k]) for k,v in model.state_dict().items()))


if __name__=='__main__':
    unittest.main()
