"""Section 1.1: reusable Box2D arena, rigid bodies, hinges, and pins.

Positions refer to centres of mass. Local polygon vertices are counter-clockwise
and centred at the origin. Random scene generation and particles come later.
"""

from dataclasses import dataclass, field

import numpy as np
import pyb2d3 as b2d

from parameters import Geometry, PlacedShape, point_signed_distance, signed_distance

FPS = 60
FRAMES = 300


@dataclass
class RigidBody:
    name: str
    kind: str
    static: bool
    radius: float
    vertices: np.ndarray
    handle: b2d.Body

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
    bodies: list[RigidBody] = field(default_factory=list, init=False)
    hinges: list[Attachment] = field(default_factory=list, init=False)
    pins: list[Attachment] = field(default_factory=list, init=False)

    def __post_init__(self):
        self.world = b2d.World(gravity=(0, -10))
        self.world.sleeping_enabled = False
        self.world.set_contact_tuning(120, 10, 3)
        self._anchor = None
        # Stored body order: ground, left wall, right wall, optional ramp, objects.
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
            position=position, rotation=b2d.Rot(angle), enable_sleep=False,
            linear_velocity=velocity, angular_velocity=spin,
            linear_damping=0.0, angular_damping=0.0,
        )
        body.create_shape(b2d.shape_def(density=density, material=material), geometry)
        result = RigidBody(name, kind, static, radius, vertices, body)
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
        self._anchor = self.world.create_static_body(position=(0, 0), enable_sleep=False)
        joint = self.world.create_revolute_joint(
            self._anchor, body.handle,
            local_anchor_a=world_point, local_anchor_b=local_point,
        )
        attachment = Attachment(body, None, tuple(local_point), world_point, joint)
        self.pins.append(attachment)
        return attachment

    def advance_frame(self):
        for _ in range(8):
            self.world.step(1 / 480, 2)


def record(scene: PhysicalScene, frames: int = FRAMES) -> dict[str, np.ndarray]:
    """Record the current state as frame 0, then advance at 60 Hz.

    These small validation trajectories are not Part 1 dataset shards.
    """
    if frames < 1:
        raise ValueError('At least one frame is required.')
    dynamic = scene.dynamic
    if not dynamic:
        raise ValueError('A recording needs at least one dynamic object.')
    poses = np.empty((len(dynamic), frames, 3), dtype=np.float64)
    hinge_gap = np.zeros(frames)
    pin_drift = np.zeros(frames)
    for frame in range(frames):
        if frame:
            scene.advance_frame()
        poses[:, frame] = [body.pose() for body in dynamic]
        hinge_gap[frame] = max((joint.gap() for joint in scene.hinges), default=0.0)
        pin_drift[frame] = max((joint.gap() for joint in scene.pins), default=0.0)
    poses[:, :, 2] = np.unwrap(poses[:, :, 2], axis=1)
    return {'time': np.arange(frames) / FPS, 'traj': poses.astype(np.float32),
            'hinge_gap': hinge_gap, 'pin_drift': pin_drift}
