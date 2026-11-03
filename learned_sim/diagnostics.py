"""Evaluation-only rollout failure measurements; no engine or model changes.

Ground penetration uses exact circle/polygon vertical support against y=0.
Hinge/pin gaps use stored local anchors. Rest labels use true finite-difference
velocities, not Box2D's instantaneous velocities or stored QA rest fractions.
"""

import numpy as np

from rigid_sim.rigid_data import SCENE_TYPES
from .metrics import ARENA_WIDTH, DT, START_FRAME


def world_point(poses, local):
    c, s = np.cos(poses[..., 2]), np.sin(poses[..., 2])
    x, y = local
    return poses[..., :2] + np.stack((c*x - s*y, s*x + c*y), axis=-1)


def motion_is_resting(poses):
    """(D, T+1, 3) true poses -> (T,) all-body finite-difference rest labels."""
    velocity = np.diff(np.asarray(poses, dtype=np.float64), axis=1) / DT
    return ((np.linalg.norm(velocity[..., :2], axis=-1) < .02)
            & (np.abs(velocity[..., 2]) < .05)).all(axis=0)


def physical_traces(scene, poses):
    poses = np.asarray(poses, dtype=np.float64)
    slots = {int(body): slot for slot, body in enumerate(scene.dynamic)}
    frames = poses.shape[1]
    ground = np.zeros(frames)
    for slot, body in enumerate(scene.dynamic):
        if scene.kind[body] == 0:
            minimum_y = poses[slot, :, 1] - scene.radius[body]
        else:
            vertices = np.asarray(scene.verts[body], dtype=np.float64)
            c, s = np.cos(poses[slot, :, 2]), np.sin(poses[slot, :, 2])
            minimum_y = (s[:, None] * vertices[:, 0] + c[:, None] * vertices[:, 1]
                         + poses[slot, :, 1, None]).min(axis=1)
        ground = np.maximum(ground, np.maximum(0, -minimum_y))
    hinges = np.zeros(frames)
    for bodies, local in zip(scene.hinge_body, scene.hinge_local):
        a = world_point(poses[slots[int(bodies[0])]], local[0])
        b = world_point(poses[slots[int(bodies[1])]], local[1])
        hinges = np.maximum(hinges, np.linalg.norm(a-b, axis=-1))
    pins = np.zeros(frames)
    for body, local, world in zip(scene.pin_body, scene.pin_local, scene.pin_world):
        anchor = world_point(poses[slots[int(body)]], local)
        pins = np.maximum(pins, np.linalg.norm(anchor-world, axis=-1))
    outside = ((np.abs(poses[..., 0]) > 4.2) | (poses[..., 1] < -.2)
               | (poses[..., 1] > 12)).any(axis=0)
    return {'ground_penetration_m': ground, 'hinge_gap_m': hinges,
            'pin_drift_m': pins, 'outside_qa_center_bounds': outside}


def error_totals(model_errors, baseline_errors):
    if not len(model_errors):
        return {'windows': 0, 'e1': None, 'model_mean_error_mm': None,
                'baseline_mean_error_mm': None}
    numerator, denominator = float(np.sum(model_errors)), float(np.sum(baseline_errors))
    return {'windows': len(model_errors), 'e1': numerator / denominator if denominator > 0 else None,
            'model_mean_error_mm': float(np.mean(model_errors) * 1000),
            'baseline_mean_error_mm': float(np.mean(baseline_errors) * 1000)}


def one_frame_groups(details, episodes):
    pairs, model, baseline = (details[k] for k in ('windows', 'model_errors_m', 'baseline_errors_m'))
    types = np.array([episodes[int(e)].scene_type for e, _ in pairs])
    resting = np.array([motion_is_resting(episodes[int(e)].traj[:, int(t)-1:int(t)+1])[0]
                        for e, t in pairs])
    def group(mask):
        return error_totals(model[mask], baseline[mask])
    return {'by_scene': {kind: group(types == kind) for kind in SCENE_TYPES if (types == kind).any()},
            'by_motion': {'resting': group(resting), 'moving': group(~resting)},
            'by_baseline_error': {'at_most_0.1_mm': group(baseline <= .0001),
                                  'above_0.1_mm': group(baseline > .0001)}}


class RolloutDiagnostics:
    """Observe completed trajectories; retain the highest-ER case per scene type."""

    def __init__(self):
        self.rows = []
        self.examples = {}

    def observe(self, index, scene, prediction, target, errors):
        predicted = physical_traces(scene, prediction)
        true = physical_traces(scene, target)
        resting = motion_is_resting(scene.traj[:, START_FRAME-1:])
        before = scene.traj[:, START_FRAME-1:START_FRAME].astype(np.float64)
        speed = np.linalg.norm(np.diff(np.concatenate((before, prediction), axis=1), axis=1)[..., :2],
                               axis=-1).mean(axis=0) / DT
        over = np.flatnonzero(errors > .02)
        row = {'episode': int(index), 'episode_seed': [int(x) for x in scene.seed],
               'scene_type': scene.scene_type, 'objects': len(scene.dynamic),
               'has_hinge': bool(len(scene.hinge_body)), 'has_pin': bool(len(scene.pin_body)),
               'er_percent': float(np.mean(errors) * 100 / ARENA_WIDTH),
               'final_scene_error_m': float(errors[-1]),
               'first_frame_error_above_2cm': int(over[0] + START_FRAME) if len(over) else None,
               'true_rest_scene_frames': int(resting.sum()),
               'pred_mean_speed_on_true_rest_m_s': float(speed[resting].mean()) if resting.any() else None}
        for label, trace in (('pred', predicted), ('true', true)):
            for metric in ('ground_penetration_m', 'hinge_gap_m', 'pin_drift_m'):
                row[f'{label}_max_{metric}'] = float(trace[metric].max())
                row[f'{label}_fraction_{metric}_above_2cm'] = float((trace[metric] > .02).mean())
            row[f'{label}_fraction_outside_qa_center_bounds'] = float(trace['outside_qa_center_bounds'].mean())
        self.rows.append(row)
        kind = scene.scene_type
        if kind not in SCENE_TYPES:
            raise ValueError(f'Unknown scene type: {kind}')
        current = self.examples.get(kind)
        if current is None or row['er_percent'] > current['er_percent']:
            verts = np.zeros((len(scene.kind), 4, 2), dtype=np.float32)
            nverts = np.array([len(v) for v in scene.verts], dtype=np.int64)
            for body, v in enumerate(scene.verts):
                verts[body, :len(v)] = v
            self.examples[kind] = {
                'episode': int(index), 'scene_type': kind, 'er_percent': row['er_percent'],
                'has_hinge': row['has_hinge'], 'has_pin': row['has_pin'],
                'prediction': prediction.copy(), 'target': target.copy(), 'errors_m': errors.copy(),
                'dynamic': scene.dynamic.copy(), 'kind': scene.kind.copy(), 'static': scene.static.copy(),
                'radius': scene.radius.copy(), 'pose0': scene.pose0.copy(), 'verts': verts, 'nverts': nverts,
                **{f'pred_{k}': v.copy() for k, v in predicted.items()},
                **{f'true_{k}': v.copy() for k, v in true.items()}}

    def summarize(self, e1_details, episodes):
        def group(rows):
            if not rows:
                return {'episodes': 0}
            result = {'episodes': len(rows), 'er_percent': float(np.median([r['er_percent'] for r in rows])),
                      'median_final_scene_error_m': float(np.median([r['final_scene_error_m'] for r in rows])),
                      'pred_mean_fraction_ground_penetration_above_2cm': float(np.mean(
                          [r['pred_fraction_ground_penetration_m_above_2cm'] for r in rows])),
                      'true_mean_fraction_ground_penetration_above_2cm': float(np.mean(
                          [r['true_fraction_ground_penetration_m_above_2cm'] for r in rows]))}
            for present, metric in (('has_hinge', 'hinge_gap_m'), ('has_pin', 'pin_drift_m')):
                selected = [r for r in rows if r[present]]
                result[f'episodes_{present}'] = len(selected)
                result[f'pred_mean_fraction_{metric}_above_2cm'] = (float(np.mean(
                    [r[f'pred_fraction_{metric}_above_2cm'] for r in selected])) if selected else None)
                result[f'true_mean_fraction_{metric}_above_2cm'] = (float(np.mean(
                    [r[f'true_fraction_{metric}_above_2cm'] for r in selected])) if selected else None)
            rest_count = sum(r['true_rest_scene_frames'] for r in rows)
            result['true_rest_scene_frames'] = rest_count
            result['pred_mean_speed_on_true_rest_m_s'] = (sum(
                r['true_rest_scene_frames'] * (r['pred_mean_speed_on_true_rest_m_s'] or 0) for r in rows
            ) / rest_count if rest_count else None)
            return result
        return {'one_frame': one_frame_groups(e1_details, episodes), 'rollout_overall': group(self.rows),
                'rollout_by_scene': {kind: group([r for r in self.rows if r['scene_type'] == kind])
                                     for kind in SCENE_TYPES if any(r['scene_type'] == kind for r in self.rows)},
                'examples': {kind: {'episode': data['episode'], 'er_percent': data['er_percent']}
                             for kind, data in self.examples.items()},
                'notes': ['Examples are the highest-ER evaluated episode per scene type, not random samples.',
                          'Ground measurement covers y=0 only; it does not measure object/ramp contacts.',
                          'Rest labels use true finite-difference speed<0.02 m/s and spin<0.05 rad/s.',
                          'This is partial validation diagnosis, not a final test score or proof of causation.']}
