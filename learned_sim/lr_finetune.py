"""Restore all training state, then deliberately change only learning rate."""

import math
from copy import deepcopy

from .continuation import restore_state


def restore_for_finetune(model,optimizer,state,device,lr):
    if not math.isfinite(lr) or lr<=0:
        raise ValueError('Fine-tuning LR must be finite and positive.')
    # load_state_dict may retain CPU tensor storage. Own the optimizer moments
    # so an in-memory checkpoint can safely initialize multiple branches.
    protected={**state,'optimizer_state':deepcopy(state['optimizer_state'])}
    restore_state(model,optimizer,protected,device)
    previous=[group['lr'] for group in optimizer.param_groups]
    for group in optimizer.param_groups:
        group['lr']=float(lr)
    return previous
