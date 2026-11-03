"""Reproducible E1 and fully autoregressive ER using the assignment Dataset.

Targets and full trajectories stay in the evaluator. step() sees only cloned
history/mask and scene descriptions with traj=None. This module is not copied
into the final inference submission.
"""

from dataclasses import replace

import numpy as np
import torch

from rigid_sim.rigid_data import collate
from .metrics import (END_FRAME, START_FRAME, baseline_pose, episode_particles,
                      one_frame_ratio, rollout_scores, scene_error)


def sample_windows(episodes, count=20_000, seed=4281):
    """Uniform independent draws with replacement; independent of model history.

    The hidden grader's seed/selection implementation is not supplied. Our own
    fixed seed and saved (episode, t) pairs make model comparisons repeatable.
    """
    if episodes < 1 or count < 1:
        raise ValueError('Episode and window counts must be positive.')
    draws = np.random.default_rng(seed).integers(episodes * 290, size=count)
    return np.column_stack((draws // 290, 9 + draws % 290))


def _validate(predictor, dataset, mode, batch_size, max_episodes):
    if type(predictor.history) is not int or not 1 <= predictor.history <= 10:
        raise ValueError('Predictor history must be an integer from 1 to 10.')
    if dataset.history != predictor.history or dataset.mode != mode:
        raise ValueError('Dataset history/mode must match the evaluation.')
    if not 1 <= batch_size <= 256:
        raise ValueError('Batch size must be from 1 to 256.')
    count = len(dataset.episodes) if max_episodes is None else max_episodes
    if not 1 <= count <= len(dataset.episodes):
        raise ValueError('Episode limit must be within the dataset.')
    return count


@torch.inference_mode()
def _predict(predictor, history, mask, scenes):
    # Cloning also detaches history storage from collate's future target frames.
    batch = {'history': history.clone(), 'mask': mask.clone(),
             'scenes': [replace(scene, traj=None) for scene in scenes]}
    prediction = predictor.step(batch)
    if not isinstance(prediction, torch.Tensor) or tuple(prediction.shape) != (*mask.shape, 3):
        raise ValueError('step() must return a (B, 4, 3) torch.Tensor.')
    prediction = prediction.detach().to(device='cpu', dtype=torch.float64).clone()
    if not torch.isfinite(prediction).all():
        raise ValueError('step() returned non-finite poses; evaluation aborted.')
    return prediction


def evaluate_one_frame(predictor, dataset, *, windows=20_000, seed=4281,
                       batch_size=256, max_episodes=None, progress=None):
    count = _validate(predictor, dataset, 'window', batch_size, max_episodes)
    if dataset.horizon != 1:
        raise ValueError('One-frame evaluation requires horizon=1.')
    pairs = sample_windows(count, windows, seed)
    model_errors, baseline_errors = np.empty(windows), np.empty(windows)
    particle_cache = {}
    for start in range(0, windows, batch_size):
        selection = pairs[start:start + batch_size]
        items = [dataset[int(e) * dataset.windows_per_episode + int(t) - dataset.history + 1]
                 for e, t in selection]
        batch = collate(items)
        predicted = _predict(predictor, batch['history'], batch['mask'], batch['scenes']).numpy()
        target = batch['target'][:, :, 0].numpy()
        for b, (e, t) in enumerate(selection):
            e, t = int(e), int(t)
            scene = dataset.episodes[e]
            if e not in particle_cache:
                particle_cache[e] = episode_particles(scene)
            points = particle_cache[e]
            n = len(points)
            # Always use TWO TRUE frames, including for models with history=1.
            baseline = baseline_pose(scene.traj[:, t - 1:t + 1])
            model_errors[start + b] = scene_error(predicted[b, :n], target[b, :n], points)
            baseline_errors[start + b] = scene_error(baseline, target[b, :n], points)
        if progress is not None:
            progress(min(start + batch_size, windows), windows)
    result = {'e1': one_frame_ratio(model_errors, baseline_errors), 'windows': windows,
              'episodes_available': count, 'seed': seed,
              'model_total_scene_error_m': float(model_errors.sum()),
              'baseline_total_scene_error_m': float(baseline_errors.sum()),
              'model_mean_scene_error_m': float(model_errors.mean()),
              'baseline_mean_scene_error_m': float(baseline_errors.mean())}
    return result, {'windows': pairs, 'model_errors_m': model_errors,
                    'baseline_errors_m': baseline_errors}


def evaluate_rollout(predictor, dataset, *, batch_size=256, max_episodes=None, progress=None,
                     observer=None):
    count = _validate(predictor, dataset, 'episode', batch_size, max_episodes)
    if dataset.start != START_FRAME:
        raise ValueError('Scored rollouts must start at frame 10.')
    steps = END_FRAME - START_FRAME
    errors = np.empty((count, steps), dtype=np.float64)
    for start in range(0, count, batch_size):
        batch = collate([dataset[e] for e in range(start, min(start + batch_size, count))])
        history, mask = batch['history'].clone(), batch['mask']
        predictions = np.empty((len(history), 4, steps, 3), dtype=np.float64)
        for k in range(steps):
            prediction = _predict(predictor, history, mask, batch['scenes'])
            predictions[:, :, k] = prediction.numpy()
            # After the initial history, only predictions enter subsequent calls.
            feedback = torch.where(mask[:, :, None], prediction.float(), 0.0)
            history = torch.cat((history[:, :, 1:], feedback[:, :, None]), dim=2)
        target = batch['target'].numpy()
        for b, scene in enumerate(batch['scenes']):
            points = episode_particles(scene)
            errors[start + b] = scene_error(predictions[b, :len(points)],
                                             target[b, :len(points)], points)
            if observer is not None:
                observer(start + b, scene, predictions[b, :len(points)],
                         target[b, :len(points)], errors[start + b])
        if progress is not None:
            progress(min(start + batch_size, count), count)
    scores = rollout_scores(errors)
    result = {'er_percent': scores['er_percent'], 'episodes': count,
              'start_frame': START_FRAME, 'last_frame': END_FRAME - 1,
              'steps_per_episode': steps}
    return result, {**scores, 'frame_errors_m': errors}


class DiagnosticBaseline:
    """Untrained metric sanity check ONLY; never an inference submission."""
    history = 2

    def step(self, batch):
        prediction = torch.from_numpy(baseline_pose(batch['history'].numpy()))
        return torch.where(batch['mask'][:, :, None], prediction, 0.0)
