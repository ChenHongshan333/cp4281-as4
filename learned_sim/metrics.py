"""Assignment 2.3: unweighted corresponding-particle distances, in metres.

Evaluation-only helpers reuse the deterministic Part 1 particle positions.
Particle masses do not weight the metric. No physics engine is imported.
"""

import numpy as np

from rigid_sim.parameters import Geometry, KINDS
from rigid_sim.particles import particle_positions

DT = 1 / 60
ARENA_WIDTH = 8.0
START_FRAME = 10
END_FRAME = 300  # exclusive


def episode_particles(scene):
    """Return local particles in scene.dynamic order, without reading traj."""
    return [particle_positions(Geometry(KINDS[int(scene.kind[i])],
                                       scene.radius[i], scene.verts[i]))[0]
            for i in scene.dynamic]


def body_error(prediction, target, particles):
    """Mean matching-particle distance for (..., 3) poses; returns (...,)."""
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    particles = np.asarray(particles, dtype=np.float64)
    if prediction.shape != target.shape or prediction.shape[-1:] != (3,):
        raise ValueError('Predicted and true poses must have matching (..., 3) shapes.')
    if particles.ndim != 2 or particles.shape[1] != 2 or not len(particles):
        raise ValueError('Expected nonempty (P, 2) local particles.')
    if not all(np.isfinite(x).all() for x in (prediction, target, particles)):
        raise ValueError('Metric inputs must be finite.')
    # Subtract rotations directly to avoid cancellation of large world positions.
    dc = np.cos(prediction[..., 2]) - np.cos(target[..., 2])
    ds = np.sin(prediction[..., 2]) - np.sin(target[..., 2])
    dx = (dc[..., None] * particles[:, 0] - ds[..., None] * particles[:, 1]
          + (prediction[..., 0] - target[..., 0])[..., None])
    dy = (ds[..., None] * particles[:, 0] + dc[..., None] * particles[:, 1]
          + (prediction[..., 1] - target[..., 1])[..., None])
    return np.hypot(dx, dy).mean(axis=-1)


def scene_error(prediction, target, particles):
    """Average equally over bodies: (D, ..., 3) poses -> (...) errors."""
    prediction = np.asarray(prediction)
    target = np.asarray(target)
    if prediction.shape != target.shape or len(prediction) != len(particles) or not len(particles):
        raise ValueError('Pose rows must match the scene dynamic-body particle sets.')
    return np.mean([body_error(p, t, points)
                    for p, t, points in zip(prediction, target, particles)], axis=0)


def baseline_pose(history):
    """Two-frame constant-motion baseline plus g*dt^2, with unwrapped angles."""
    history = np.asarray(history, dtype=np.float64)
    if history.ndim < 2 or history.shape[-1] != 3 or history.shape[-2] < 2:
        raise ValueError('Baseline needs at least two true (..., H, 3) poses.')
    prediction = 2 * history[..., -1, :] - history[..., -2, :]
    prediction[..., 1] -= 10 * DT**2
    return prediction


def one_frame_ratio(model_errors, baseline_errors):
    model_errors = np.asarray(model_errors, dtype=np.float64)
    baseline_errors = np.asarray(baseline_errors, dtype=np.float64)
    if model_errors.ndim != 1 or not len(model_errors) or model_errors.shape != baseline_errors.shape:
        raise ValueError('Expected equally sized nonempty window-error vectors.')
    if not (np.isfinite(model_errors).all() and np.isfinite(baseline_errors).all()
            and (model_errors >= 0).all() and (baseline_errors >= 0).all()):
        raise ValueError('Errors must be finite and nonnegative.')
    denominator = baseline_errors.sum(dtype=np.float64)
    if denominator <= 0:
        raise ValueError('E1 is undefined: total baseline error is zero.')
    return float(model_errors.sum(dtype=np.float64) / denominator)


def rollout_scores(frame_errors):
    """(episodes, 290) metre errors -> ER percent and error-over-time curves."""
    errors = np.asarray(frame_errors, dtype=np.float64)
    if errors.ndim != 2 or not len(errors) or errors.shape[1] != END_FRAME - START_FRAME:
        raise ValueError('Expected one error per episode and frame 10..299 (290 frames).')
    if not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError('Rollout errors must be finite and nonnegative.')
    episode_percent = errors.mean(axis=1) * 100 / ARENA_WIDTH
    return {'er_percent': float(np.median(episode_percent)),
            'episode_scores_percent': episode_percent,
            'mean_error_m': errors.mean(axis=0),
            'median_error_m': np.median(errors, axis=0),
            'frames': np.arange(START_FRAME, END_FRAME),
            'time_seconds': np.arange(START_FRAME, END_FRAME) * DT}
