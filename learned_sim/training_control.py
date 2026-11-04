"""Training-only learning-rate policy and retained validation checkpoints."""

import hashlib
import json
import math
from pathlib import Path
import shutil

from .model import save_checkpoint


def learning_rate(step, steps, initial, *, schedule='constant', minimum=None, decay_start=0):
    """LR used for a 1-indexed optimizer update, with an optional flat prefix.

    Cosine decay starts at the initial rate on decay_start+1 and reaches the
    minimum on the last update. Constant mode preserves the original LR.
    """
    minimum = initial/10 if minimum is None else minimum
    if (not math.isfinite(initial) or initial <= 0 or not math.isfinite(minimum)
            or not 0 < minimum <= initial or not 1 <= step <= steps
            or decay_start < 0 or schedule not in ('constant', 'cosine')):
        raise ValueError('Invalid learning-rate configuration.')
    if schedule == 'constant':
        return initial
    if steps-decay_start < 2:
        raise ValueError('Cosine decay needs at least two updates after the flat prefix.')
    fraction = max(0., (step-decay_start-1)/(steps-decay_start-1))
    return minimum+(initial-minimum)*(1+math.cos(math.pi*fraction))/2


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ValidationCheckpoints:
    """Keep every validation snapshot, best E1, best observed ER and latest.

    best/ remains an alias of best_e1/ for existing evaluation commands. ER
    selection uses the configured validation rollout sample, never test data.
    No optimizer/resume state or cross-call inference state is introduced.
    """

    def __init__(self, root, inference_settings):
        self.root = Path(root)
        self.settings = dict(inference_settings)
        self.best_e1 = self.best_er = None
        self.steps = set()
        if (self.root/'checkpoint_selection.json').exists():
            raise FileExistsError('Checkpoint selection already exists; use a fresh run.')

    def _copy(self, source, stage):
        destination = self.root/stage/'model.pt'
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix('.pt.partial')
        shutil.copyfile(source, temporary)
        temporary.replace(destination)

    def snapshot(self, model, step, training):
        directory = self.root/'checkpoints'/f'step_{step:06d}'
        if step < 1 or directory.exists():
            raise ValueError('Snapshot steps must be positive and must not overwrite history.')
        path = save_checkpoint(model, directory, training=training, **self.settings)
        self._copy(path, 'latest')
        return path

    def select(self, step, e1, *, er_percent=None, rollout_status=None):
        path = self.root/'checkpoints'/f'step_{step:06d}'/'model.pt'
        if step in self.steps or not path.is_file():
            raise ValueError('Selection needs an unrecorded saved snapshot.')
        if not math.isfinite(e1) or e1 < 0 or (er_percent is not None and (not math.isfinite(er_percent) or er_percent < 0)):
            raise ValueError('Selection metrics must be finite and nonnegative.')
        record = {'step': step, 'e1': e1, 'er_percent': er_percent, 'rollout_status': rollout_status,
                  'snapshot': str(path.relative_to(self.root).as_posix()), 'weights_sha256': file_digest(path)}
        if self.best_e1 is None or e1 < self.best_e1['e1']:
            self.best_e1 = dict(record)
            self._copy(path, 'best_e1')
            self._copy(path, 'best')
        if er_percent is not None and (self.best_er is None or er_percent < self.best_er['er_percent']):
            self.best_er = dict(record)
            self._copy(path, 'best_er')
        self.steps.add(step)
        with (self.root/'validation_checkpoints.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(record)+'\n')
        temporary = self.root/'checkpoint_selection.json.partial'
        temporary.write_text(json.dumps({'best_e1': self.best_e1, 'best_er': self.best_er,
                                         'validated_snapshots': len(self.steps)}, indent=2)+'\n', encoding='utf-8')
        temporary.replace(self.root/'checkpoint_selection.json')
        return record
