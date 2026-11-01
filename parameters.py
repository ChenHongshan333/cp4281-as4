"""Section 1.2: object sampling and initial-placement geometry.

All randomness comes from the caller's NumPy Generator. Shape rejection keeps
the selected kind, so the harder-to-sample triangles are not underrepresented.
"""

from dataclasses import dataclass, field

import numpy as np

KINDS = ('circle', 'box', 'triangle')
MIN_AREA = np.pi * 0.1**2
MIN_THICKNESS = 0.2


@dataclass
class Geometry:
    kind: str
    radius: float = 0.0
    vertices: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    circumradius: float = 0.0  # Original triangle circumcircle, before recentering.

    @property
    def area(self):
        if self.kind == 'circle':
            return float(np.pi * self.radius**2)
        p, q = self.vertices, np.roll(self.vertices, -1, axis=0)
        return float(np.sum(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]) / 2)

    @property
    def thickness(self):
        if self.kind == 'circle':
            return 2 * self.radius
        if self.kind == 'box':
            return float(np.ptp(self.vertices, axis=0).min())
        lengths = np.linalg.norm(np.roll(self.vertices, -1, axis=0) - self.vertices, axis=1)
        return float(2 * self.area / lengths.max())

    @property
    def min_angle_degrees(self):
        p = self.vertices
        a, b = np.roll(p, -1, axis=0) - p, np.roll(p, 1, axis=0) - p
        cosine = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))).min())


@dataclass
class ObjectParameters:
    geometry: Geometry
    density: float
    friction: float
    restitution: float
    sampled_density: float = field(init=False)

    def __post_init__(self):
        self.sampled_density = self.density

    @property
    def mass(self):
        return self.geometry.area * self.density


def log_uniform(rng, low, high):
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def box_geometry(hx, hy):
    return Geometry('box', vertices=np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]], dtype=float))


def sample_shape(rng, kind=None, stats=None):
    """Draw one valid shape, with optional forced kind for later scene templates."""
    if kind is None:
        kind = str(rng.choice(KINDS))
    if kind not in KINDS:
        raise ValueError(f'Unknown shape kind: {kind}')
    for _ in range(10000):
        if stats is not None:
            stats[f'{kind}_proposals'] += 1
        reason = None
        if kind == 'circle':
            shape = Geometry(kind, radius=log_uniform(rng, 0.1, 0.5))
        elif kind == 'box':
            hx, hy = [log_uniform(rng, 0.1, 0.5) for _ in range(2)]
            shape = box_geometry(hx, hy)
            if max(hx, hy) / min(hx, hy) > 4:
                reason = 'box_aspect_ratio'
        else:
            radius = log_uniform(rng, 0.18, 0.6)
            angles = np.sort(rng.uniform(0, 2 * np.pi, 3))
            vertices = radius * np.column_stack([np.cos(angles), np.sin(angles)])
            shape = Geometry(kind, vertices=vertices - vertices.mean(axis=0), circumradius=radius)
            if shape.area < 1e-12 or shape.min_angle_degrees < 20:
                reason = 'triangle_angle'
        if reason is None and shape.thickness < MIN_THICKNESS:
            reason = 'minimum_thickness'
        if reason is None and shape.area < MIN_AREA:
            reason = 'minimum_area'
        if reason is None:
            return shape
        if stats is not None:
            stats[f'reject_{reason}'] += 1
    raise RuntimeError('Could not sample a valid shape after 10000 attempts.')


def sample_object(rng, kind=None, stats=None):
    shape = sample_shape(rng, kind, stats)
    return ObjectParameters(
        shape, log_uniform(rng, 0.5, 4), float(rng.uniform(0.1, 1)),
        0.0 if rng.random() < 0.3 else float(rng.uniform(0, 0.6)),
    )


def limit_mass_ratio(objects):
    """Apply the specified density adjustments in place; return adjustment count."""
    if not objects or any(not 0.5 <= obj.density <= 4 for obj in objects):
        raise ValueError('Expected objects with densities in [0.5, 4].')
    for adjustments in range(1000):
        masses = np.array([obj.mass for obj in objects])
        light, heavy = int(masses.argmin()), int(masses.argmax())
        if masses[heavy] / masses[light] <= 50:
            return adjustments
        if objects[light].density < 4:
            objects[light].density = min(4.0, objects[light].density * 1.5)
        else:
            objects[heavy].density = max(0.5, objects[heavy].density / 1.5)
    raise RuntimeError('Could not satisfy the mass-ratio constraint.')


def sample_objects(rng, count=None, stats=None):
    # Uniform count is a generic default. Section 1.3 templates override it.
    count = int(rng.integers(1, 5)) if count is None else count
    if count not in (1, 2, 3, 4):
        raise ValueError('Expected 1–4 dynamic objects.')
    objects = [sample_object(rng, stats=stats) for _ in range(count)]
    adjustments = limit_mass_ratio(objects)
    if stats is not None:
        stats['density_adjustments'] += adjustments
        stats['scenes_with_density_adjustments'] += int(adjustments > 0)
    return objects


@dataclass
class PlacedShape:
    geometry: Geometry
    position: tuple[float, float]
    angle: float = 0.0

    def world_points(self, points):
        c, s = np.cos(self.angle), np.sin(self.angle)
        return np.asarray(points) @ np.array([[c, s], [-s, c]]) + self.position

    @property
    def vertices(self):
        return self.world_points(self.geometry.vertices)

    @classmethod
    def from_body(cls, body):
        pose = body.pose()
        return cls(Geometry(body.kind, body.radius, body.vertices), tuple(pose[:2]), float(pose[2]))


def _edge_distance(points, polygon):
    starts, ends = polygon, np.roll(polygon, -1, axis=0)
    edges = ends - starts
    offsets = np.asarray(points)[:, None, :] - starts[None, :, :]
    t = np.clip(np.sum(offsets * edges, axis=2) / np.sum(edges**2, axis=1), 0, 1)
    closest = starts + t[:, :, None] * edges
    return float(np.linalg.norm(np.asarray(points)[:, None, :] - closest, axis=2).min())


def point_signed_distance(point, placed):
    """Distance to the outline: negative inside, positive outside."""
    if placed.geometry.kind == 'circle':
        return float(np.linalg.norm(np.asarray(point) - placed.position) - placed.geometry.radius)
    p = placed.vertices
    edges, offset = np.roll(p, -1, axis=0) - p, np.asarray(point) - p
    inside = np.all(edges[:, 0] * offset[:, 1] - edges[:, 1] * offset[:, 0] >= -1e-12)
    distance = _edge_distance(np.asarray(point)[None], p)
    return -distance if inside else distance


def signed_distance(a, b):
    """Exact clearance when disjoint; negative penetration depth when overlapping."""
    if a.geometry.kind == 'circle':
        return point_signed_distance(a.position, b) - a.geometry.radius
    if b.geometry.kind == 'circle':
        return point_signed_distance(b.position, a) - b.geometry.radius
    pa, pb = a.vertices, b.vertices
    edges = np.vstack([np.roll(pa, -1, axis=0) - pa, np.roll(pb, -1, axis=0) - pb])
    axes = np.column_stack([-edges[:, 1], edges[:, 0]]).astype(float)
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    qa, qb = pa @ axes.T, pb @ axes.T
    overlap = np.minimum(qa.max(axis=0) - qb.min(axis=0), qb.max(axis=0) - qa.min(axis=0)).min()
    if overlap > 0:
        return -float(overlap)
    return min(_edge_distance(pa, pb), _edge_distance(pb, pa))


def has_clearance(candidate, others, clearance=0.02, tolerance=1e-7):
    if clearance < 0 or not np.isfinite(clearance):
        raise ValueError('Clearance must be nonnegative and finite.')
    return all(signed_distance(candidate, other) >= clearance - tolerance for other in others)


def stack_position(geometry, angle, lower, x_offset=0.0):
    """Place an object's bottom 5 mm above the lower object's top extent."""
    upper = PlacedShape(geometry, (0, 0), angle)
    bottom_y = -geometry.radius if geometry.kind == 'circle' else upper.vertices[:, 1].min()
    top_y = (lower.position[1] + lower.geometry.radius if lower.geometry.kind == 'circle'
             else lower.vertices[:, 1].max())
    return (float(lower.position[0] + x_offset), float(top_y + 0.005 - bottom_y))


def add_sampled_body(scene, name, parameters, position, *, angle=0.0,
                     velocity=(0.0, 0.0), spin=0.0, clearance=0.02):
    """Validate a proposed placement against all existing bodies, then create it.

    Use 0.005 for stacking or 0 for touching hinge placements; particle anchor
    selection is deferred to section 1.4. A rejected proposal creates no body.
    """
    shape = parameters.geometry
    candidate = PlacedShape(shape, tuple(position), angle)
    if not has_clearance(candidate, [PlacedShape.from_body(b) for b in scene.bodies], clearance):
        raise ValueError('Placement does not satisfy the required clearance.')
    kwargs = dict(angle=angle, velocity=velocity, spin=spin, density=parameters.density,
                  friction=parameters.friction, restitution=parameters.restitution)
    if shape.kind == 'circle':
        return scene.add_circle(name, position, shape.radius, **kwargs)
    if shape.kind == 'box':
        return scene.add_box(name, position, np.ptp(shape.vertices, axis=0) / 2, **kwargs)
    return scene.add_triangle(name, position, shape.vertices, **kwargs)
