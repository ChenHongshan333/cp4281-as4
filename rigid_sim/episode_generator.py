"""Section 1.6: reproducible generate/simulate/check/retry pipeline."""

from collections import Counter
from dataclasses import asdict, dataclass, field

from rigid_sim.physical_system import record
from rigid_sim.quality_checks import EpisodeRejected, QA_REASONS, QualityMonitor
from rigid_sim.scene_templates import (SCENE_TYPES, SPLITS, GeneratedScene, PlacementError,
                             choose_scene_type, replay_scene)


@dataclass
class AttemptRecord:
    seed: int
    split: str
    index: int
    attempt: int
    scene_type: str
    stage: str  # layout, quality, accepted
    reasons: tuple = ()
    rejection_frame: int | None = None
    qa: dict | None = None

    @property
    def primary_reason(self):
        return self.reasons[0] if self.reasons else None

    def to_dict(self):
        return dict(asdict(self), primary_reason=self.primary_reason)


@dataclass
class GenerationStats:
    attempts: int = 0
    accepted: int = 0
    layout_rejected: int = 0
    quality_rejected: int = 0
    primary_qa: Counter = field(default_factory=Counter)
    qa_reasons_at_rejection: Counter = field(default_factory=Counter)
    layout_reasons: Counter = field(default_factory=Counter)

    def update(self, attempt):
        self.attempts += 1
        if attempt.stage == 'accepted':
            self.accepted += 1
        elif attempt.stage == 'layout':
            self.layout_rejected += 1
            self.layout_reasons.update(attempt.reasons)
        elif attempt.stage == 'quality':
            self.quality_rejected += 1
            self.primary_qa[attempt.primary_reason] += 1
            self.qa_reasons_at_rejection.update(attempt.reasons)
        else:
            raise ValueError(f'Unknown generation stage: {attempt.stage}')

    def summary(self):
        simulated = self.accepted + self.quality_rejected
        return {
            'attempts': self.attempts, 'simulated_attempts': simulated, 'accepted': self.accepted,
            'layout_rejected': self.layout_rejected, 'quality_rejected': self.quality_rejected,
            'layout_reasons': dict(self.layout_reasons),
            'primary_qa_counts': {r: self.primary_qa[r] for r in QA_REASONS},
            'primary_qa_percent_all_attempts': {r: 100 * self.primary_qa[r] / self.attempts if self.attempts else 0 for r in QA_REASONS},
            'primary_qa_percent_simulated_attempts': {r: 100 * self.primary_qa[r] / simulated if simulated else 0 for r in QA_REASONS},
            'reasons_at_rejection_counts': {r: self.qa_reasons_at_rejection[r] for r in QA_REASONS},
            'quality_rejection_percent_simulated': 100 * self.quality_rejected / simulated if simulated else 0,
        }


@dataclass
class AcceptedEpisode:
    generated: GeneratedScene
    data: dict
    qa: dict
    attempts: list[AttemptRecord]


class GenerationExhausted(RuntimeError):
    def __init__(self, scene_type, attempts):
        self.attempts = attempts
        super().__init__(f'{scene_type}: no acceptable episode in {len(attempts)} attempts.')


def generate_episode(scene_type=None, *, seed=4281, split='train', index=0,
                     max_attempts=100, stats=None):
    if split not in SPLITS or min(seed, index) < 0 or max_attempts < 1:
        raise ValueError('Invalid generation arguments.')
    if scene_type is None:
        scene_type = choose_scene_type(seed=seed, split=split, index=index)
    if scene_type not in SCENE_TYPES:
        raise ValueError(f'Unknown scene type: {scene_type}')
    attempts = []

    def log(attempt):
        attempts.append(attempt)
        if stats is not None:
            stats.update(attempt)

    for attempt in range(max_attempts):
        key = dict(seed=seed, split=split, index=index, attempt=attempt)
        try:
            generated = replay_scene(scene_type, **key)
        except PlacementError as error:
            log(AttemptRecord(**key, scene_type=scene_type, stage='layout', reasons=(str(error),)))
            continue
        monitor = QualityMonitor(generated.scene, generated.particle_data)
        try:
            data = record(generated.scene, on_frame=monitor)
        except EpisodeRejected as error:
            result = error.result
            log(AttemptRecord(**key, scene_type=scene_type, stage='quality', reasons=result.reasons,
                              rejection_frame=result.rejection_frame, qa=result.qa))
            continue
        result = monitor.result()
        if not result.accepted:
            raise RuntimeError('Recording finished without a complete quality check.')
        log(AttemptRecord(**key, scene_type=scene_type, stage='accepted', qa=result.qa))
        return AcceptedEpisode(generated, data, result.qa, attempts)
    raise GenerationExhausted(scene_type, attempts)
