"""Section 1.6: per-frame quality checks and live Box2D observations.

Thresholds operate on float64 observations before trajectory storage. Failed
episodes stop at the first failing frame; all reasons at that frame are kept.
"""

from dataclasses import asdict, dataclass

import numpy as np

from rigid_sim.parameters import Geometry, PlacedShape, signed_distance
from rigid_sim.particles import canonical_geometry
from rigid_sim.simulation_settings import SETTINGS

QA_KEYS = ('max_hinge_gap', 'max_pin_drift', 'max_penetration', 'max_speed', 'rest_frac')
QA_REASONS = ('invalid', 'hinge_gap', 'pin_drift', 'penetration', 'speed', 'bounds')


@dataclass(frozen=True)
class QualityLimits:
    max_hinge_gap: float = 0.02
    max_pin_drift: float = 0.02
    max_penetration: float = 0.02
    max_speed: float = 20.0
    x_bounds: tuple = (-4.2, 4.2)
    y_bounds: tuple = (-0.2, 12.0)
    penetration_every: int = 4
    rest_speed: float = 0.02
    rest_spin: float = 0.05

    def metadata(self):
        result = asdict(self)
        result['x_bounds'] = list(self.x_bounds)
        result['y_bounds'] = list(self.y_bounds)
        return result


LIMITS = QualityLimits()


@dataclass
class QualityFrame:
    poses: np.ndarray              # All stored bodies, (B, 3); x/y are COM.
    velocities: np.ndarray         # All stored bodies, (B, 3); vx, vy, spin.
    hinge_gaps: np.ndarray
    pin_drifts: np.ndarray
    penetration: float | None      # Required at frames 0, 4, ..., 296.


@dataclass
class QualityResult:
    accepted: bool
    qa: dict
    frames_checked: int
    penetration_checks: int
    rejection_frame: int | None
    reasons: tuple

    @property
    def primary_reason(self):
        return self.reasons[0] if self.reasons else None


class EpisodeRejected(RuntimeError):
    def __init__(self, result):
        self.result = result
        super().__init__(f'Frame {result.rejection_frame}: {", ".join(result.reasons)}')


class QualityTracker:
    """Pure numeric checker; synthetic invalid values never enter Box2D."""
    def __init__(self, dynamic, frames=SETTINGS.frames):
        self.dynamic = np.asarray(dynamic, dtype=bool)
        if self.dynamic.ndim != 1 or not self.dynamic.any() or frames < 1:
            raise ValueError('Expected dynamic bodies and a positive frame count.')
        self.expected_frames = frames
        self.frames_checked = 0
        self.penetration_checks = 0
        self.rest_frames = 0
        self.maxima = {key: 0.0 for key in QA_KEYS[:-1]}
        self.rejection_frame = None
        self.reasons = ()

    def update(self, frame, state):
        if frame != self.frames_checked or frame >= self.expected_frames or self.reasons:
            raise ValueError('QA frames must be consecutive and stop after rejection.')
        if state.poses.shape != (len(self.dynamic), 3) or state.velocities.shape != state.poses.shape:
            raise ValueError('Wrong QA observation shape.')
        check_penetration = frame % LIMITS.penetration_every == 0
        if check_penetration and state.penetration is None:
            raise ValueError('Missing penetration measurement on a scheduled frame.')
        self.frames_checked += 1
        self.penetration_checks += int(check_penetration)
        arrays = [state.poses, state.velocities, state.hinge_gaps, state.pin_drifts]
        if (not all(np.isfinite(array).all() for array in arrays)
                or state.penetration is not None and not np.isfinite(state.penetration)):
            self.rejection_frame, self.reasons = frame, ('invalid',)
            return self.reasons

        poses = state.poses[self.dynamic]
        velocities = state.velocities[self.dynamic]
        speeds = np.hypot(velocities[:, 0], velocities[:, 1])
        speed = float(speeds.max())
        hinge = float(np.max(state.hinge_gaps, initial=0))
        pin = float(np.max(state.pin_drifts, initial=0))
        penetration = max(0.0, float(state.penetration)) if check_penetration else 0.0
        if not np.isfinite([speed, hinge, pin, penetration]).all():
            self.rejection_frame, self.reasons = frame, ('invalid',)
            return self.reasons
        for key, value in zip(QA_KEYS[:-1], [hinge, pin, penetration, speed]):
            self.maxima[key] = max(self.maxima[key], value)
        self.rest_frames += int(np.all(speeds < LIMITS.rest_speed)
                                and np.all(np.abs(velocities[:, 2]) < LIMITS.rest_spin))
        violations = {
            'hinge_gap': hinge > LIMITS.max_hinge_gap,
            'pin_drift': pin > LIMITS.max_pin_drift,
            'penetration': penetration > LIMITS.max_penetration,
            'speed': speed > LIMITS.max_speed,
            'bounds': bool(np.any((poses[:, 0] < LIMITS.x_bounds[0]) | (poses[:, 0] > LIMITS.x_bounds[1])
                                  | (poses[:, 1] < LIMITS.y_bounds[0]) | (poses[:, 1] > LIMITS.y_bounds[1]))),
        }
        self.reasons = tuple(reason for reason in QA_REASONS if violations.get(reason, False))
        if self.reasons:
            self.rejection_frame = frame
        return self.reasons

    def result(self):
        qa = dict(self.maxima, rest_frac=self.rest_frames / self.frames_checked if self.frames_checked else 0.0)
        return QualityResult(not self.reasons and self.frames_checked == self.expected_frames,
                             qa, self.frames_checked, self.penetration_checks,
                             self.rejection_frame, self.reasons)


def _world_shape(body, geometry):
    if geometry.kind == 'circle':
        centre = tuple(body.handle.world_point((0, 0)))
        return PlacedShape(geometry, centre)
    # World points use the actual engine rotation, not its approximate angle
    # readback. Geometry here is already in world coordinates.
    vertices = np.array([tuple(body.handle.world_point(tuple(point))) for point in geometry.vertices])
    return PlacedShape(Geometry(geometry.kind, vertices=vertices), (0, 0))


def _bounds(shape):
    if shape.geometry.kind == 'circle':
        return np.asarray(shape.position) - shape.geometry.radius, np.asarray(shape.position) + shape.geometry.radius
    vertices = shape.vertices
    return vertices.min(axis=0), vertices.max(axis=0)


class QualityMonitor:
    """Read recorded-frame states, true velocities, particles and shape overlap."""
    def __init__(self, scene, particles):
        self.scene, self.particles = scene, particles
        self.dynamic = np.array([not body.static for body in scene.bodies])
        self.tracker = QualityTracker(self.dynamic)
        self.geometry = [canonical_geometry(Geometry(body.kind, body.radius, body.vertices)) for body in scene.bodies]
        self.static_shapes = {i: _world_shape(body, self.geometry[i])
                              for i, body in enumerate(scene.bodies) if body.static}
        self.pairs = [(i, j) for i in range(len(scene.bodies)) for j in range(i)
                      if self.dynamic[i] or self.dynamic[j]]
        self.by_body = dict(zip(particles.dynamic, particles.sets))

    def _particle_point(self, body_index, particle_index):
        local = self.by_body[body_index].positions[particle_index]
        return np.array(tuple(self.scene.bodies[body_index].handle.world_point(tuple(local))))

    def _penetration(self):
        shapes = [self.static_shapes[i] if i in self.static_shapes else _world_shape(body, self.geometry[i])
                  for i, body in enumerate(self.scene.bodies)]
        bounds = [_bounds(shape) for shape in shapes]
        if any(not np.isfinite(np.array(box)).all() for box in bounds):
            return float('nan')
        maximum = 0.0
        for i, j in self.pairs:
            # AABB broad phase: separated or just touching boxes cannot penetrate.
            if np.any(np.minimum(bounds[i][1], bounds[j][1]) - np.maximum(bounds[i][0], bounds[j][0]) <= 0):
                continue
            distance = signed_distance(shapes[i], shapes[j])
            if not np.isfinite(distance):
                return float('nan')
            maximum = max(maximum, -distance)
        return maximum

    def __call__(self, frame, scene, dynamic_poses):
        poses = np.array([body.pose() for body in scene.bodies])
        poses[self.particles.dynamic] = dynamic_poses
        velocities = np.array([[body.handle.linear_velocity.x, body.handle.linear_velocity.y,
                                body.handle.angular_velocity] for body in scene.bodies])
        finite = np.isfinite(poses).all() and np.isfinite(velocities).all()
        if finite:
            hinges = np.array([np.linalg.norm(self._particle_point(a, ia) - self._particle_point(b, ib))
                               for (a, b), (ia, ib) in zip(self.particles.hinge_body, self.particles.hinge_particle)])
            pins = np.array([np.linalg.norm(self._particle_point(body, particle) - world)
                             for body, particle, world in zip(self.particles.pin_body, self.particles.pin_particle,
                                                              self.particles.pin_world)])
            penetration = self._penetration() if frame % LIMITS.penetration_every == 0 else None
        else:
            hinges, pins = np.empty(0), np.empty(0)
            penetration = 0.0 if frame % LIMITS.penetration_every == 0 else None
        state = QualityFrame(poses, velocities, hinges, pins, penetration)
        if self.tracker.update(frame, state):
            raise EpisodeRejected(self.tracker.result())

    def result(self):
        return self.tracker.result()
