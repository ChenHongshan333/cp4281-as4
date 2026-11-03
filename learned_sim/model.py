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

if __package__:
    from .attachments import validate_tolerance
    from .contact_features import CONTACT_DIM, contact_features
else:
    from attachments import validate_tolerance
    from contact_features import CONTACT_DIM, contact_features

DEFAULT_HISTORY = 2  # Provisional; change here before training a different history.
MAX_OBJECTS = 4
MAX_STATIC = 4  # ground, two walls, optional ramp
BODY_FEATURES = 22
SCENE_FEATURES = 8 * BODY_FEATURES + 4 * 4 * 5 + 4 * 5
CHECKPOINT_NAME = 'model.pt'
FORMAT_VERSION = 2


@dataclass(frozen=True)
class ModelConfig:
    history: int = DEFAULT_HISTORY
    hidden_dim: int = 128
    contact_mode: str = 'none'  # none preserves the original v2 model exactly

    def __post_init__(self):
        if type(self.history) is not int or not 1 <= self.history <= 10:
            raise ValueError('history must be an integer from 1 to 10.')
        if type(self.hidden_dim) is not int or self.hidden_dim < 1:
            raise ValueError('hidden_dim must be a positive integer.')
        if self.contact_mode not in ('none', 'zeros', 'geometry'):
            raise ValueError('contact_mode must be none, zeros or geometry.')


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
    """Reference scene MLP predicting motion corrections for four dynamic slots.

    Latest positions are scaled by 4 m and orientations use sin/cos. Frame
    differences are scaled to comparable magnitudes. For H>=2, the network
    corrects constant-motion plus gravity; H=1 uses the latest pose as its base.
    Returned angles remain unwrapped. Padding is masked before/after prediction.
    """

    def __init__(self, config=ModelConfig()):
        super().__init__()
        self.config = config
        inputs = MAX_OBJECTS * (4 + (config.history - 1) * 3) + MAX_OBJECTS + SCENE_FEATURES
        if config.contact_mode != 'none':
            inputs += CONTACT_DIM
        self.network = nn.Sequential(
            nn.Linear(inputs, config.hidden_dim), nn.SiLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim), nn.SiLU(),
            nn.Linear(config.hidden_dim, MAX_OBJECTS * 3),
        )

    def forward(self, history, mask, scene_features):
        history = torch.where(mask[:, :, None, None], history, 0.0)
        latest = history[:, :, -1]
        current = torch.cat((latest[:, :, :2] / 4, latest[:, :, 2:].sin(),
                             latest[:, :, 2:].cos()), dim=-1)
        current = torch.where(mask[:, :, None], current, 0.0)
        differences = torch.diff(history, dim=2) / history.new_tensor([.02, .02, .05])
        features = torch.cat((current.flatten(1), differences.flatten(1),
                              mask.to(history.dtype), scene_features), dim=1)
        if self.config.contact_mode != 'none':
            extra = (contact_features(history, mask, scene_features).flatten(1)
                     if self.config.contact_mode == 'geometry'
                     else history.new_zeros((len(history), CONTACT_DIM)))
            features = torch.cat((features, extra), dim=1)
        correction = self.network(features).reshape(-1, MAX_OBJECTS, 3)
        correction = correction * history.new_tensor([.01, .01, .05])
        if self.config.history >= 2:
            base = 2 * latest - history[:, :, -2]
            base = base + history.new_tensor([0., -10 / 3600, 0.])
        else:
            base = latest
        return torch.where(mask[:, :, None], base + correction, 0.0)


def save_checkpoint(model, directory, training=None, *, position_correction='none', attachment_tolerance_m=0.0):
    """Store architecture settings and weights; the caller owns training."""
    attachment_tolerance_m = validate_tolerance(attachment_tolerance_m)
    if position_correction not in ('none', 'attachments'):
        raise ValueError('Unsupported position correction.')
    if position_correction == 'none' and attachment_tolerance_m != 0:
        raise ValueError('Positive tolerance requires attachment correction.')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / CHECKPOINT_NAME
    payload = {'format_version': FORMAT_VERSION, 'model_type': 'pose_mlp',
               'config': asdict(model.config), 'state_dict': model.state_dict()}
    if training is not None:
        payload['training'] = training
    if position_correction == 'attachments':
        payload.update(position_correction=position_correction, attachment_tolerance_m=attachment_tolerance_m)
    temporary = path.with_suffix('.pt.partial')
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return path
