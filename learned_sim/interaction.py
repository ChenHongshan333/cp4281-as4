"""Experimental shared-body encoder and within-call message-passing simulator.

The frozen MLP and submission are unchanged. H2/H4 use equal-size inputs and
identical parameter layouts: unavailable older H2 differences are zero padded.
Only NumPy/PyTorch and existing geometry helpers are used; no motion cache.
"""

from dataclasses import asdict,dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .attachments import correct_attachments,validate_tolerance
from .contact_features import contact_features
from .model import ModelConfig,PoseMLP,encode_scene,save_checkpoint
from .predict import Simulator as MLPSimulator
from .training_control import ValidationCheckpoints


@dataclass(frozen=True)
class InteractionConfig:
    history: int = 4
    hidden_dim: int = 96
    message_steps: int = 3

    def __post_init__(self):
        if self.history not in (2,4) or type(self.history) is not int:
            raise ValueError('This matched experiment supports history 2 or 4.')
        if type(self.hidden_dim) is not int or self.hidden_dim<1:
            raise ValueError('hidden_dim must be a positive integer.')
        if type(self.message_steps) is not int or not 1<=self.message_steps<=6:
            raise ValueError('message_steps must be 1..6.')


def mlp(inputs,width,outputs):
    return nn.Sequential(nn.Linear(inputs,width),nn.SiLU(),nn.Linear(width,outputs))


def rotate(points,angle):
    c,s=angle.cos(),angle.sin()
    return torch.stack((c*points[...,0]-s*points[...,1],s*points[...,0]+c*points[...,1]),dim=-1)


class InteractionModel(nn.Module):
    def __init__(self,config=InteractionConfig()):
        super().__init__()
        self.config=config
        width=config.hidden_dim
        # Body geometry/material 19, latest pose 4, three differences 9,
        # pin descriptor 5 and current pin displacement 2.
        self.encoder=mlp(39,width,width)
        # Two embeddings plus relative pose 4, contact 8, hinge 5, gap 2.
        self.message=mlp(2*width+19,width,width)
        self.update=mlp(2*width,width,width)
        self.norm=nn.LayerNorm(width)
        self.head=mlp(width,width,3)

    def forward(self,history,mask,scene_features):
        history=torch.where(mask[:,:,None,None],history,0.)
        batch=len(history)
        bodies=scene_features[:,:176].reshape(batch,8,22)
        hinges=scene_features[:,176:256].reshape(batch,4,4,5)
        pins=scene_features[:,256:].reshape(batch,4,5)
        latest=history[:,:,-1]
        poses=torch.cat((latest,bodies[:,4:,19:22]),dim=1)
        present=torch.cat((mask,bodies[:,4:,0]>.5),dim=1)
        current=torch.cat((poses[:,:,:2]/4,poses[:,:,2:].sin(),poses[:,:,2:].cos()),dim=-1)
        differences=torch.diff(history,dim=2)/history.new_tensor([.02,.02,.05])
        # Both histories use nine ordered difference features per body.
        differences=torch.nn.functional.pad(differences,(0,0,3-differences.shape[2],0)).flatten(2)
        differences=torch.cat((differences,history.new_zeros(batch,4,9)),dim=1)
        pin_error=(pins[:,:,3:5]-latest[:,:,:2]-rotate(pins[:,:,1:3],latest[:,:,2]))
        pin_error=torch.where(pins[:,:,:1]>.5,(pin_error/.02).clamp(-10,10),0.)
        pin_features=torch.cat((pins,pin_error),dim=-1)
        pin_features=torch.cat((pin_features,history.new_zeros(batch,4,7)),dim=1)
        node_input=torch.cat((bodies[:,:,:19],current,differences,pin_features),dim=-1)
        nodes=self.encoder(torch.where(present[:,:,None],node_input,0.))
        nodes=torch.where(present[:,:,None],nodes,0.)
        contacts=contact_features(history,mask,scene_features)
        relation=torch.cat((hinges,history.new_zeros(batch,4,4,5)),dim=2)
        relative_xy=(poses[:,None,:,:2]-poses[:,:4,None,:2])/4
        relative_angle=poses[:,None,:,2]-poses[:,:4,None,2]
        angles=torch.stack((relative_angle.sin(),relative_angle.cos()),dim=-1)
        anchor_a=poses[:,:4,None,:2]+rotate(relation[:,:,:,1:3],poses[:,:4,None,2])
        anchor_b=poses[:,None,:,:2]+rotate(relation[:,:,:,3:5],poses[:,None,:,2])
        hinge_gap=torch.where(relation[:,:,:,:1]>.5,((anchor_b-anchor_a)/.02).clamp(-10,10),0.)
        edge=torch.cat((relative_xy,angles,contacts,relation,hinge_gap),dim=-1)
        valid=(contacts[:,:,:,0]>.5)&present[:,None,:]
        # Remote unconnected shapes contribute little; hinges always communicate.
        gate=torch.maximum(contacts[:,:,:,2],relation[:,:,:,0])*valid
        for _ in range(self.config.message_steps):
            query=nodes[:,:4,None,:].expand(-1,-1,8,-1)
            neighbour=nodes[:,None,:,:].expand(-1,4,-1,-1)
            messages=self.message(torch.cat((query,neighbour,edge),dim=-1))
            aggregate=(messages*gate[:,:,:,None]).sum(dim=2)
            updated=self.norm(nodes[:,:4]+self.update(torch.cat((nodes[:,:4],aggregate),dim=-1)))
            updated=torch.where(mask[:,:,None],updated,0.)
            nodes=torch.cat((updated,nodes[:,4:]),dim=1)
        correction=self.head(nodes[:,:4])*history.new_tensor([.01,.01,.05])
        base=2*latest-history[:,:,-2]+history.new_tensor([0.,-10/3600,0.])
        return torch.where(mask[:,:,None],base+correction,0.)


def save_model(model,directory,training=None,**settings):
    if isinstance(model,PoseMLP):
        return save_checkpoint(model,directory,training=training,**settings)
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    tolerance=validate_tolerance(settings.get('attachment_tolerance_m',.005))
    correction=settings.get('position_correction','attachments')
    if correction not in ('none','attachments') or (correction=='none' and tolerance!=0):
        raise ValueError('Invalid inference correction.')
    checkpoint={'format_version':1,'model_type':'interaction_pose','config':asdict(model.config),
                'state_dict':model.state_dict(),'position_correction':correction,
                'attachment_tolerance_m':tolerance,'training':training}
    path=directory/'model.pt'
    temporary=directory/'model.pt.partial'
    torch.save(checkpoint,temporary)
    temporary.replace(path)
    return path


class InteractionSimulator:
    history=4

    def __init__(self,weights_dir,device='cuda'):
        checkpoint=torch.load(Path(weights_dir)/'model.pt',map_location='cpu',weights_only=True)
        if checkpoint['model_type']!='interaction_pose' or checkpoint['format_version']!=1:
            raise ValueError('Expected experimental interaction checkpoint.')
        config=InteractionConfig(**checkpoint['config'])
        if config.history!=self.history:
            raise ValueError('Class-declared history differs from checkpoint.')
        self.device=torch.device(device)
        self.model=InteractionModel(config).to(self.device)
        self.model.load_state_dict(checkpoint['state_dict'],strict=True)
        self.model.eval()
        self.position_correction=checkpoint['position_correction']
        self.attachment_tolerance_m=validate_tolerance(checkpoint['attachment_tolerance_m'])
        if self.position_correction not in ('none','attachments'):
            raise ValueError('Unknown correction.')

    @torch.inference_mode()
    def step(self,batch):
        history,mask,scenes=batch['history'],batch['mask'],batch['scenes']
        if (history.ndim!=4 or tuple(history.shape[1:])!=(4,self.history,3)
                or not 1<=len(history)<=256 or len(scenes)!=len(history)
                or mask.dtype!=torch.bool or tuple(mask.shape)!=tuple(history.shape[:2])):
            raise ValueError('Invalid experimental prediction batch.')
        counts=torch.tensor([len(s.dynamic) for s in scenes],device=mask.device)
        if not torch.equal(mask,torch.arange(4,device=mask.device)[None]<counts[:,None]):
            raise ValueError('Mask must match dynamic-body order.')
        history,mask=history.to(device=self.device,dtype=torch.float32),mask.to(self.device)
        if not torch.isfinite(history[mask]).all():
            raise ValueError('Nonfinite real history.')
        features=torch.from_numpy(np.stack([encode_scene(s) for s in scenes])).to(self.device)
        prediction=self.model(history,mask,features)
        if self.position_correction=='attachments':
            prediction=correct_attachments(prediction,mask,scenes,self.attachment_tolerance_m)
        if not torch.isfinite(prediction).all():
            raise RuntimeError('Nonfinite interaction prediction.')
        return prediction


def load_predictor(directory,device='cuda'):
    checkpoint=torch.load(Path(directory)/'model.pt',map_location='cpu',weights_only=True)
    if checkpoint['model_type']=='pose_mlp':
        return MLPSimulator(str(directory),device)
    history=checkpoint['config']['history']
    configured=type(f'InteractionSimulatorH{history}',(InteractionSimulator,),{'history':history})
    return configured(directory,device)


class ExperimentCheckpoints(ValidationCheckpoints):
    def snapshot(self,model,step,training):
        directory=self.root/'checkpoints'/f'step_{step:06d}'
        if step<1 or directory.exists():
            raise ValueError('Snapshot would overwrite history.')
        path=save_model(model,directory,training=training,**self.settings)
        self._copy(path,'latest')
        return path
