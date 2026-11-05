"""Training-state restoration and unchanged interaction-training update."""

import hashlib

import torch

from .training import particle_mse


def rebuild_sampler(manifest,state):
    """Reconstruct the complete SHA-256 stream and verify the saved RNG cursor."""
    generator=torch.Generator().manual_seed(manifest['seed']+1)
    stream=hashlib.sha256()
    for _ in range(state['step']):
        draws=torch.randint(manifest['train_episodes_used']*296,
                            (manifest['batch_size'],),generator=generator)
        stream.update(torch.stack((draws//296,3+draws%296),dim=1).numpy().tobytes())
    if (stream.hexdigest()!=state['training_pair_stream_sha256']
            or not torch.equal(generator.get_state(),state['sampler_state'])):
        raise ValueError('Saved sampler cursor or complete training-pair stream is inconsistent.')
    return generator,stream


def restore_state(model,optimizer,state,device):
    model.load_state_dict(state['model_state'],strict=True)
    optimizer.load_state_dict(state['optimizer_state'])
    torch.set_rng_state(state['torch_rng_state'])
    if torch.device(device).type=='cuda':
        if len(state['cuda_rng_states'])!=torch.cuda.device_count():
            raise ValueError('CUDA RNG state count differs from visible devices.')
        torch.cuda.set_rng_state_all(state['cuda_rng_states'])


def train_update(model,optimizer,batch,cache,device):
    """Same raw particle-MSE / AdamW / clipping operations as the pilot."""
    features,moments=cache.batch(batch['episode'],batch['scenes'],device)
    history,mask,target=batch['history'].to(device),batch['mask'].to(device),batch['target'][:,:,0].to(device)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss=particle_mse(model(history,mask,features),target,mask,moments)/.01**2
    if not torch.isfinite(loss):
        raise RuntimeError('Nonfinite training loss.')
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    return loss.item()
