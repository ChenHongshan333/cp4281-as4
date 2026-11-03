"""Section 2.1 inference source, copied into submission/ when packaging."""

from pathlib import Path

import numpy as np
import torch

if __package__:
    from .attachments import correct_attachments, validate_tolerance
    from .model import (CHECKPOINT_NAME, DEFAULT_HISTORY, FORMAT_VERSION,
                        ModelConfig, PoseMLP, encode_scene)
else:  # The grader may put submission/ on sys.path and import predict directly.
    from attachments import correct_attachments, validate_tolerance
    from model import (CHECKPOINT_NAME, DEFAULT_HISTORY, FORMAT_VERSION,
                       ModelConfig, PoseMLP, encode_scene)


class Simulator:
    history = DEFAULT_HISTORY

    def __init__(self, weights_dir: str, device: str = 'cuda'):
        path = Path(weights_dir) / CHECKPOINT_NAME
        if not path.is_file():
            raise FileNotFoundError(f'Trained checkpoint required: {path}')
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if (checkpoint.get('format_version') != FORMAT_VERSION
                or checkpoint.get('model_type') != 'pose_mlp'):
            raise ValueError('Unsupported checkpoint format or model type.')
        config = ModelConfig(**checkpoint['config'])
        self.position_correction = checkpoint.get('position_correction', 'none')
        if self.position_correction not in ('none', 'attachments'):
            raise ValueError('Unsupported position correction.')
        self.attachment_tolerance_m = validate_tolerance(checkpoint.get('attachment_tolerance_m', 0.0))
        if config.history != self.history:
            raise ValueError(f'Checkpoint history {config.history} differs from Simulator.history {self.history}.')
        self.device = torch.device(device)
        self.model = PoseMLP(config)
        self.model.load_state_dict(checkpoint['state_dict'], strict=True)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def step(self, batch: dict) -> torch.Tensor:
        """Return finite (B, 4, 3) next poses using only this call's batch.

        Required keys: history (B, 4, H, 3), bool mask (B, 4), scenes (B).
        No target, trajectory, episode index, or frame number is needed.
        """
        history, mask, scenes = batch['history'], batch['mask'], batch['scenes']
        if (history.ndim != 4 or tuple(history.shape[1:]) != (4, self.history, 3)
                or not 1 <= history.shape[0] <= 256):
            raise ValueError('history must have shape (B, 4, Simulator.history, 3), B=1..256.')
        if mask.dtype != torch.bool or tuple(mask.shape) != tuple(history.shape[:2]):
            raise ValueError('mask must be a bool tensor of shape (B, 4).')
        if len(scenes) != history.shape[0]:
            raise ValueError('Expected one scene description per batch row.')
        counts = torch.tensor([len(scene.dynamic) for scene in scenes], device=mask.device)
        expected = torch.arange(4, device=mask.device)[None] < counts[:, None]
        if not torch.equal(mask, expected):
            raise ValueError('mask must match scene.dynamic and the collate padding order.')
        history = history.to(device=self.device, dtype=torch.float32)
        mask = mask.to(self.device)
        if not torch.isfinite(history[mask]).all():
            raise ValueError('Real-object history must be finite.')
        features = torch.from_numpy(np.stack([encode_scene(scene) for scene in scenes])).to(self.device)
        prediction = self.model(history, mask, features)
        if self.position_correction == 'attachments':
            prediction = correct_attachments(prediction, mask, scenes, self.attachment_tolerance_m)
        if not torch.isfinite(prediction).all():
            raise RuntimeError('Neural model returned non-finite poses.')
        return prediction
