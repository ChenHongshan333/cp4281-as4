"""Reusable rigid bodies and the fixed section 1.5 recording/replay protocol.

Positions refer to centres of mass. Local polygon vertices are counter-clockwise
and centred at the origin. Template generation and particles are separate modules.
"""

from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np
import pyb2d3 as b2d

from rigid_sim.parameters import Geometry, PlacedShape, point_signed_distance, signed_distance
from rigid_sim.simulation_settings import SETTINGS, create_world

FPS = SETTINGS.fps
FRAMES = SETTINGS.frames


@dataclass
class RigidBody:
    name: str
    kind: str
    static: bool
    radius: float
    vertices: np.ndarray
    handle: b2d.Body
    construction: dict = field(repr=False)

    def pose(self) -> np.ndarray:
        centre = self.handle.world_center_of_mass()
        return np.array([centre.x, centre.y, self.handle.angle], dtype=np.float64)

    def world_vertices(self) -> np.ndarray:
        return np.array([tuple(self.handle.world_point(tuple(p))) for p in self.vertices])


@dataclass
class Attachment:
    body_a: RigidBody
    body_b: RigidBody | None
    local_a: tuple[float, float]
    local_b: tuple[float, float]  # World anchor for a pin.
    handle: b2d.RevoluteJoint

    def gap(self) -> float:
        a = np.array(tuple(self.body_a.handle.world_point(self.local_a)))
        b = (np.array(self.local_b) if self.body_b is None else
             np.array(tuple(self.body_b.handle.world_point(self.local_b))))
        return float(np.linalg.norm(a - b))


@dataclass
class PhysicalScene:
    surface_friction: float = 0.6
    populate_arena: bool = True
    bodies: list[RigidBody] = field(default_factory=list, init=False)
    hinges: list[Attachment] = field(default_factory=list, init=False)
    pins: list[Attachment] = field(default_factory=list, init=False)

    def __post_init__(self):
        self.world = create_world()
        self._anchor = None
        self.step_count = 0
        self.creation_order = []
        # Stored body order: ground, left wall, right wall, optional ramp, objects.
        if self.populate_arena:
            self.add_box('ground', (0, -0.5), (6, 0.5), static=True)
            self.add_box('left_wall', (-4.5, 3.5), (0.5, 4), static=True)
            self.add_box('right_wall', (4.5, 3.5), (0.5, 4), static=True)

    @property
    def dynamic(self) -> list[RigidBody]:
        return [body for body in self.bodies if not body.static]

    def _add(self, name, position, kind, geometry, vertices, radius=0.0,
             *, static=False, angle=0.0, velocity=(0.0, 0.0), spin=0.0,
             density=1.0, friction=0.5, restitution=0.0) -> RigidBody:
        if self.pins or self.hinges:
            raise ValueError('Create all bodies before attachments.')
        if any(body.name == name for body in self.bodies):
            raise ValueError(f'Duplicate body name: {name}')
        if not static and len(self.dynamic) >= 4:
            raise ValueError('A scene may contain at most four dynamic objects.')
        if static and self.dynamic:
            raise ValueError('Create static arena bodies before dynamic objects.')
        values = [*position, angle, *velocity, spin, density, friction, restitution]
        if not np.isfinite(values).all() or density <= 0 or friction < 0 or restitution < 0:
            raise ValueError('Body parameters must be finite with valid material values.')
        material = b2d.surface_material(
            friction=self.surface_friction if static else friction,
            restitution=0.0 if static else restitution,
        )
        body = self.world.create_body(
            type=b2d.BodyType.STATIC if static else b2d.BodyType.DYNAMIC,
            position=position, rotation=b2d.Rot(angle), enable_sleep=SETTINGS.sleeping,
            linear_velocity=velocity, angular_velocity=spin,
            linear_damping=0.0, angular_damping=0.0,
        )
        self.creation_order.append(('body', len(self.bodies)))
        body.create_shape(b2d.shape_def(density=density, material=material), geometry)
        self.creation_order.append(('shape', len(self.bodies)))
        construction = {
            'name': name, 'kind': kind, 'static': bool(static), 'radius': float(radius),
            'vertices': vertices.tolist(), 'position': [float(x) for x in position],
            'angle': float(angle), 'velocity': [float(x) for x in velocity], 'spin': float(spin),
            'density': float(density), 'friction': float(self.surface_friction if static else friction),
            'restitution': float(0.0 if static else restitution),
        }
        result = RigidBody(name, kind, static, radius, vertices, body, construction)
        self.bodies.append(result)
        return result

    def add_circle(self, name, position, radius, **kwargs) -> RigidBody:
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError('Circle radius must be positive and finite.')
        return self._add(name, position, 'circle', b2d.circle(radius=radius),
                         np.empty((0, 2)), radius, **kwargs)

    def add_box(self, name, position, half_extents, **kwargs) -> RigidBody:
        hx, hy = half_extents
        if not np.isfinite([hx, hy]).all() or min(hx, hy) <= 0:
            raise ValueError('Box half-extents must be positive and finite.')
        vertices = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
        return self._add(name, position, 'box', b2d.box(hx, hy), vertices, **kwargs)

    def add_triangle(self, name, position, vertices, **kwargs) -> RigidBody:
        points = np.asarray(vertices, dtype=np.float64)
        if points.shape != (3, 2) or not np.isfinite(points).all():
            raise ValueError('A triangle needs three finite 2D vertices.')
        points = points - points.mean(axis=0)
        u, v = points[1] - points[0], points[2] - points[0]
        signed_area2 = u[0] * v[1] - u[1] * v[0]
        if abs(signed_area2) < 1e-8:
            raise ValueError('Triangle vertices must not be collinear.')
        if signed_area2 < 0:
            points = points[::-1].copy()
        return self._add(name, position, 'triangle', b2d.polygon(points=points),
                         points, **kwargs)

    def _check_dynamic(self, *bodies):
        for body in bodies:
            if body.static or not any(item is body for item in self.bodies):
                raise ValueError('Attachments require dynamic bodies in this scene.')

    def add_hinge(self, a, b, local_a, local_b) -> Attachment:
        self._check_dynamic(a, b)
        if self.pins:
            raise ValueError('Create hinges before the pin.')
        # Reject cycles: hinges must form a forest, never a closed loop.
        reached = {a.name}
        for _ in self.hinges:
            for hinge in self.hinges:
                if hinge.body_a.name in reached or hinge.body_b.name in reached:
                    reached.update([hinge.body_a.name, hinge.body_b.name])
        if b.name in reached:
            raise ValueError('A hinge cannot create a cycle or connect a body to itself.')
        point_a = np.array(tuple(a.handle.world_point(local_a)))
        point_b = np.array(tuple(b.handle.world_point(local_b)))
        if not np.isfinite([point_a, point_b]).all() or np.linalg.norm(point_a - point_b) > 1e-4:
            raise ValueError('Hinge anchors must initially coincide within 0.1 mm.')
        for body, local in [(a, local_a), (b, local_b)]:
            shape = PlacedShape(Geometry(body.kind, body.radius, body.vertices), (0, 0))
            if abs(point_signed_distance(local, shape)) > 1e-4:
                raise ValueError('Hinge anchors must lie on the object boundary.')
        if signed_distance(PlacedShape.from_body(a), PlacedShape.from_body(b)) < -1e-4:
            raise ValueError('Hinged objects must not initially overlap by more than 0.1 mm.')
        joint = self.world.create_revolute_joint(
            a.handle, b.handle, local_anchor_a=local_a, local_anchor_b=local_b,
            collide_connected=True,
        )
        attachment = Attachment(a, b, tuple(local_a), tuple(local_b), joint)
        self.creation_order.append(('hinge', len(self.hinges)))
        self.hinges.append(attachment)
        return attachment

    def add_pin(self, body, local_point) -> Attachment:
        self._check_dynamic(body)
        if self.pins:
            raise ValueError('A scene may contain at most one pin.')
        world_point = tuple(body.handle.world_point(local_point))
        if not np.isfinite(world_point).all():
            raise ValueError('Pin anchor must be finite.')
        shape = PlacedShape(Geometry(body.kind, body.radius, body.vertices), (0, 0))
        if point_signed_distance(local_point, shape) > 1e-4:
            raise ValueError('A pin must lie inside or on the object.')
        # A shapeless anchor at the origin cannot block ground/wall collisions.
        self._anchor = self.world.create_static_body(position=(0, 0), enable_sleep=SETTINGS.sleeping)
        self.creation_order.append(('anchor', 0))
        joint = self.world.create_revolute_joint(
            self._anchor, body.handle,
            local_anchor_a=world_point, local_anchor_b=local_point,
        )
        attachment = Attachment(body, None, tuple(local_point), world_point, joint)
        self.creation_order.append(('pin', len(self.pins)))
        self.pins.append(attachment)
        return attachment

    def advance_frame(self, after_step=None):
        for _ in range(SETTINGS.steps_per_frame):
            self.world.step(SETTINGS.step_dt, SETTINGS.sub_steps)
            self.step_count += 1
            if after_step is not None:
                after_step()

    def recipe(self):
        """Save initial construction inputs, even after the live world has moved.

        This audit format keeps float64 inputs and is not the final shard format.
        Reading a body's approximate angle and reusing it as a constructor input
        is not bitwise idempotent in this binding, so preserve the original angle.
        """
        lookup = {id(body): i for i, body in enumerate(self.bodies)}
        return {
            'schema_version': 1, 'simulation': SETTINGS.metadata(),
            'surface_friction': self.surface_friction,
            'bodies': [deepcopy(body.construction) for body in self.bodies],
            'hinges': [{'body_a': lookup[id(joint.body_a)], 'body_b': lookup[id(joint.body_b)],
                        'local_a': list(joint.local_a), 'local_b': list(joint.local_b)} for joint in self.hinges],
            'pins': [{'body': lookup[id(joint.body_a)], 'local': list(joint.local_a),
                      'world': list(joint.local_b)} for joint in self.pins],
        }

    @classmethod
    def from_recipe(cls, recipe):
        if recipe.get('schema_version') != 1 or recipe.get('simulation') != SETTINGS.metadata():
            raise ValueError('Construction recipe uses an unsupported schema or simulation protocol.')
        scene = cls(surface_friction=recipe['surface_friction'], populate_arena=False)
        for item in recipe['bodies']:
            kind, vertices = item['kind'], np.asarray(item['vertices'], dtype=np.float64).reshape(-1, 2)
            if kind == 'circle':
                geometry = b2d.circle(radius=item['radius'])
            elif kind == 'box':
                geometry = b2d.box(*(np.ptp(vertices, axis=0) / 2))
            elif kind == 'triangle':
                # Already centred at construction; avoid a second recentering.
                geometry = b2d.polygon(points=vertices)
            else:
                raise ValueError(f'Unsupported recipe shape: {kind}')
            scene._add(item['name'], tuple(item['position']), kind, geometry, vertices,
                       item['radius'], static=item['static'], angle=item['angle'],
                       velocity=tuple(item['velocity']), spin=item['spin'], density=item['density'],
                       friction=item['friction'], restitution=item['restitution'])
        for item in recipe['hinges']:
            scene.add_hinge(scene.bodies[item['body_a']], scene.bodies[item['body_b']],
                            tuple(item['local_a']), tuple(item['local_b']))
        for item in recipe['pins']:
            joint = scene.add_pin(scene.bodies[item['body']], tuple(item['local']))
            if tuple(joint.local_b) != tuple(item['world']):
                raise ValueError('Replayed pin anchor differs from its construction recipe.')
        return scene


def record(scene: PhysicalScene, frames: int = FRAMES, on_frame=None) -> dict[str, np.ndarray]:
    """Record the current state as frame 0, then advance at 60 Hz.

    An optional on_frame(frame, scene, poses) observer can reject bad episodes.
    Returned arrays are recordings; shard serialization is a separate step.
    """
    if frames < 1:
        raise ValueError('At least one frame is required.')
    dynamic = scene.dynamic
    if not dynamic:
        raise ValueError('A recording needs at least one dynamic object.')
    poses = np.empty((len(dynamic), frames, 3), dtype=np.float64)
    hinge_gap = np.zeros(frames)
    pin_drift = np.zeros(frames)
    raw_angles = np.array([body.handle.angle for body in dynamic])
    continuous_angles = raw_angles.copy()

    def track_rotation():
        current = np.array([body.handle.angle for body in dynamic])
        continuous_angles[:] += (current - raw_angles + np.pi) % (2 * np.pi) - np.pi
        raw_angles[:] = current

    for frame in range(frames):
        if frame:
            scene.advance_frame(after_step=track_rotation)
        poses[:, frame] = [body.pose() for body in dynamic]
        poses[:, frame, 2] = continuous_angles
        hinge_gap[frame] = max((joint.gap() for joint in scene.hinges), default=0.0)
        pin_drift[frame] = max((joint.gap() for joint in scene.pins), default=0.0)
        if on_frame is not None:
            on_frame(frame, scene, poses[:, frame])
    return {'time': np.arange(frames) / FPS, 'traj': poses.astype(np.float32),
            'hinge_gap': hinge_gap, 'pin_drift': pin_drift}
