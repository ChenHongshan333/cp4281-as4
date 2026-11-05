"""Training-only unweighted particle distance, matching the metric's geometry.

Uses raw predicted poses, retaining existing inference-correction handling.
No per-window baseline division or mass weighting is used.
"""

import numpy as np
import torch

from .continuation import train_update
from .metrics import episode_particles

LOSS_DESCRIPTIONS={
    'mse':'raw equal-body/scene particle MSE / (0.01m)^2',
    'distance':'raw equal-body/scene mean particle distance / 0.01m',
}


class ParticlePointCache:
    """Local particle coordinates only; variable-length CPU entries save RAM."""

    def __init__(self):
        self.values={}

    def batch(self,episode_ids,scenes,device):
        entries=[]
        for index,scene in zip(episode_ids.tolist(),scenes):
            if index not in self.values:
                points=episode_particles(scene)
                if not 1<=len(points)<=4 or any(not 1<=len(p)<=256 or not np.isfinite(p).all() for p in points):
                    raise ValueError('Invalid local particle coordinates.')
                self.values[index]=tuple(torch.as_tensor(p,dtype=torch.float32) for p in points)
            entries.append(self.values[index])
        maximum=max(len(p) for bodies in entries for p in bodies)
        points=torch.zeros(len(entries),4,maximum,2)
        valid=torch.zeros(len(entries),4,maximum,dtype=torch.bool)
        for b,bodies in enumerate(entries):
            for body,p in enumerate(bodies):
                points[b,body,:len(p)]=p
                valid[b,body,:len(p)]=True
        return points.to(device),valid.to(device)


def particle_distance(prediction,target,mask,points,particle_mask):
    """Mean Euclidean matching-particle distance, equal-body/scene, in metres."""
    valid=particle_mask & mask[:,:,None]
    counts=valid.sum(dim=-1)
    if (mask & (counts==0)).any() or (mask.sum(dim=1)==0).any():
        raise ValueError('Every real body/scene needs particles.')
    prediction=torch.where(mask[:,:,None],prediction,0.)
    target=torch.where(mask[:,:,None],target,0.)
    local=torch.where(valid[:,:,:,None],points,0.)
    dc=prediction[:,:,2].cos()-target[:,:,2].cos()
    ds=prediction[:,:,2].sin()-target[:,:,2].sin()
    shift=prediction[:,:,:2]-target[:,:,:2]
    dx=dc[:,:,None]*local[:,:,:,0]-ds[:,:,None]*local[:,:,:,1]+shift[:,:,0,None]
    dy=ds[:,:,None]*local[:,:,:,0]+dc[:,:,None]*local[:,:,:,1]+shift[:,:,1,None]
    # vector_norm gives a finite zero subgradient at an exact match; no epsilon
    # is added to distort small physical errors.
    distance=torch.linalg.vector_norm(torch.stack((dx,dy),dim=-1),dim=-1)
    body=torch.where(valid,distance,0.).sum(dim=-1)/counts.clamp_min(1)
    return (torch.where(mask,body,0.).sum(dim=1)/mask.sum(dim=1)).mean()


def objective_update(model,optimizer,batch,cache,point_cache,device,objective):
    if objective=='mse':
        # Preserve the original operation order and normalization exactly.
        return train_update(model,optimizer,batch,cache,device)
    if objective!='distance':
        raise ValueError('Unknown particle objective.')
    features,_=cache.batch(batch['episode'],batch['scenes'],device)
    points,valid=point_cache.batch(batch['episode'],batch['scenes'],device)
    history,mask,target=batch['history'].to(device),batch['mask'].to(device),batch['target'][:,:,0].to(device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss=particle_distance(model(history,mask,features),target,mask,points,valid)/.01
    if not torch.isfinite(loss):
        raise RuntimeError('Nonfinite particle-distance loss.')
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    return loss.item()
