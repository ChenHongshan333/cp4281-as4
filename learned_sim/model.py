"""Small reference network for interface development, not a final model choice.

This module and predict.py depend only on NumPy/PyTorch, not the generator.
The submission packager copies these sources into the final standalone bundle.
Scene encoding reads a fixed set of description fields; trajectories, QA, seeds
and initial dynamic velocities are never model inputs.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

DEFAULT_HISTORY = 2  # Provisional; change here before training a different history.
MAX_OBJECTS = 4
MAX_STATIC = 4  # ground, two walls, optional ramp
BODY_FEATURES = 22
SCENE_FEATURES = 8 * BODY_FEATURES + 4 * 4 * 5 + 4 * 5
CHECKPOINT_NAME = 'model.pt'
FORMAT_VERSION = 1


@dataclass(frozen=True)
class ModelConfig:
    history: int = DEFAULT_HISTORY
    hidden_dim: int = 128

    def __post_init__(self):
        if type(self.history) is not int or not 1 <= self.history <= 10:
            raise ValueError('history must be an integer from 1 to 10.')
        if type(self.hidden_dim) is not int or self.hidden_dim < 1:
            raise ValueError('hidden_dim must be a positive integer.')


def encode_scene(scene):
    """Encode dynamic slots, static arena, and directed hinge/pin relations.

    Body row: presence, kind one-hot (3), static, radius, vertices (8),
    density, friction, restitution, mass, inertia, static pose (3).
    Dynamic rows retain zero initial pose: current poses come from history.
    Hinge row: presence, this body's local anchor (2), other's local anchor (2).
    Pin row: presence, local anchor (2), world anchor (2).
    """
    dynamic = [int(i) for i in scene.dynamic]
    static = np.flatnonzero(scene.static).tolist()
    if not 1 <= len(dynamic) <= MAX_OBJECTS or len(static) > MAX_STATIC:
        raise ValueError('Expected 1-4 dynamic bodies and at most 4 static bodies.')
    if dynamic != np.flatnonzero(~np.asarray(scene.static, dtype=bool)).tolist():
        raise ValueError('scene.dynamic must list dynamic bodies in body order.')
    bodies = np.zeros((8, BODY_FEATURES), dtype=np.float32)
    for slot, index in list(enumerate(dynamic)) + [(4 + s, i) for s, i in enumerate(static)]:
        row = bodies[slot]
        kind = int(scene.kind[index])
        if kind not in (0, 1, 2):
            raise ValueError('Unknown body kind.')
        row[0] = 1
        row[1 + kind] = 1
        row[4] = bool(scene.static[index])
        row[5] = scene.radius[index]
        vertices = np.asarray(scene.verts[index], dtype=np.float32).reshape(-1, 2)
        if len(vertices) > 4:
            raise ValueError('Expected at most four polygon vertices.')
        row[6:6 + vertices.size] = vertices.ravel()
        row[14:19] = [scene.density[index], scene.friction[index],
                      scene.restitution[index], scene.mass[index], scene.inertia[index]]
        if scene.static[index]:
            row[19:22] = scene.pose0[index]
    slots = {body: slot for slot, body in enumerate(dynamic)}
    hinges = np.zeros((4, 4, 5), dtype=np.float32)
    for pair, local in zip(scene.hinge_body, scene.hinge_local):
        a, b = (slots[int(i)] for i in pair)
        hinges[a, b] = np.r_[1, local[0], local[1]]
        hinges[b, a] = np.r_[1, local[1], local[0]]
    pins = np.zeros((4, 5), dtype=np.float32)
    for body, local, world in zip(scene.pin_body, scene.pin_local, scene.pin_world):
        pins[slots[int(body)]] = np.r_[1, local, world]
    features = np.concatenate((bodies.ravel(), hinges.ravel(), pins.ravel()))
    if not np.isfinite(features).all():
        raise ValueError('Scene description contains non-finite features.')
    return features


class PoseMLP(nn.Module):
    """Reference scene MLP predicting pose increments for four dynamic slots.

    History is expressed as the latest pose plus preceding frame differences.
    Angles remain unwrapped. All slots are visible to the scene network, and
    absent slots are masked both before and after prediction.
    """

    def __init__(self, config=ModelConfig()):
        super().__init__()
        self.config = config
        inputs = MAX_OBJECTS * config.history * 3 + MAX_OBJECTS + SCENE_FEATURES
        self.network = nn.Sequential(
            nn.Linear(inputs, config.hidden_dim), nn.SiLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim), nn.SiLU(),
            nn.Linear(config.hidden_dim, MAX_OBJECTS * 3),
        )

    def forward(self, history, mask, scene_features):
        history = torch.where(mask[:, :, None, None], history, 0.0)
        latest = history[:, :, -1]
        motion = torch.cat((latest[:, :, None], torch.diff(history, dim=2)), dim=2)
        features = torch.cat((motion.flatten(1), mask.to(history.dtype), scene_features), dim=1)
        delta = self.network(features).reshape(-1, MAX_OBJECTS, 3)
        return torch.where(mask[:, :, None], latest + delta, 0.0)


def save_checkpoint(model, directory):
    """Store architecture settings and weights; the caller owns training."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / CHECKPOINT_NAME
    torch.save({'format_version': FORMAT_VERSION, 'model_type': 'pose_mlp',
                'config': asdict(model.config), 'state_dict': model.state_dict()}, path)
    return path
