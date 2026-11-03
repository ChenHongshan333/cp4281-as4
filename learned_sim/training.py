"""Training-only feature cache and differentiable rigid-particle squared loss.

The unweighted particle mean and second moment give the exact mean squared
particle distance under two rigid poses, without expanding a particle tensor
for every training window. These helpers are not part of the submission.
"""

from dataclasses import replace

import numpy as np
import torch

from .metrics import episode_particles
from .model import encode_scene
from .attachments import correct_attachments


def predict_for_loss(model, history, mask, features, scenes, *, attachment_tolerance_m=None):
    """Predict raw poses or differentiate through the inference correction.

    None retains raw-output training. A tolerance in metres applies the same
    position correction as Simulator.step, without detaching its gradients.
    Trajectories are removed before passing scene descriptions to correction.
    """
    prediction = model(history, mask, features)
    if attachment_tolerance_m is not None:
        prediction = correct_attachments(prediction, mask, [replace(s, traj=None) for s in scenes],
                                         attachment_tolerance_m)
    return prediction


class SceneFeatureCache:
    """CPU cache of scene-description features only; never trajectories."""

    def __init__(self):
        self.values = {}

    def batch(self, episode_ids, scenes, device):
        entries = []
        for index, scene in zip(episode_ids.tolist(), scenes):
            if index not in self.values:
                moments = np.zeros((4, 3), dtype=np.float32)
                for body, points in enumerate(episode_particles(scene)):
                    moments[body, :2] = points.mean(axis=0)
                    moments[body, 2] = np.square(points).sum(axis=1).mean()
                self.values[index] = (torch.from_numpy(encode_scene(scene)), torch.from_numpy(moments))
            entries.append(self.values[index])
        return (torch.stack([x[0] for x in entries]).to(device),
                torch.stack([x[1] for x in entries]).to(device))


def particle_mse(prediction, target, mask, moments):
    """Equal-body, equal-scene squared corresponding-particle error, in m^2.

    moments[..., :2] = unweighted mean local particle position;
    moments[..., 2] = unweighted mean squared radius. Cross terms matter for
    triangles whose discrete particle mean need not coincide with the COM.
    """
    prediction = torch.where(mask[:, :, None], prediction, 0.0)
    target = torch.where(mask[:, :, None], target, 0.0)
    shift = prediction[:, :, :2] - target[:, :, :2]
    angle = prediction[:, :, 2] - target[:, :, 2]
    dc = prediction[:, :, 2].cos() - target[:, :, 2].cos()
    ds = prediction[:, :, 2].sin() - target[:, :, 2].sin()
    rotation_mean = torch.stack((dc * moments[:, :, 0] - ds * moments[:, :, 1],
                                 ds * moments[:, :, 0] + dc * moments[:, :, 1]), dim=-1)
    error = (shift.square().sum(dim=-1) + 2 * (shift * rotation_mean).sum(dim=-1)
             + 4 * (angle / 2).sin().square() * moments[:, :, 2])
    error = torch.where(mask, error.clamp_min(0), 0.0)
    return (error.sum(dim=1) / mask.sum(dim=1)).mean()
