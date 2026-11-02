"""Deterministic section 1.4 particles; NumPy only, with no physics-engine import.

Geometry is first rounded to the dataset's float32 representation. Calculations
then use float64, so original and reloaded shapes produce identical particles.
"""

from dataclasses import dataclass

import numpy as np

from rigid_sim.parameters import Geometry

SPACING = 0.05
MAX_PARTICLES = 256


def canonical_geometry(shape):
    if shape.kind == 'circle':
        radius = float(np.float32(shape.radius))
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError('Circle radius must be positive and finite.')
        return Geometry('circle', radius=radius)
    if shape.kind not in ('box', 'triangle'):
        raise ValueError(f'Unknown shape kind: {shape.kind}')
    vertices = np.asarray(shape.vertices, dtype=np.float32).astype(np.float64)
    if vertices.shape != ((4, 2) if shape.kind == 'box' else (3, 2)) or not np.isfinite(vertices).all():
        raise ValueError('Invalid polygon vertices.')
    edges = np.roll(vertices, -1, axis=0) - vertices
    turns = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
    if np.any(turns <= 0):
        raise ValueError('Polygon must be strictly convex and counter-clockwise.')
    normals = np.column_stack([edges[:, 1], -edges[:, 0]])
    if np.any(np.sum(normals * vertices, axis=1) <= 0):
        raise ValueError('The origin must lie strictly inside the polygon.')
    return Geometry(shape.kind, vertices=vertices)


def boundary_positions(shape):
    """Start at +x for circles or vertex 0 for polygons; proceed CCW."""
    shape = canonical_geometry(shape)
    if shape.kind == 'circle':
        count = max(8, int(np.ceil(2 * np.pi * shape.radius / SPACING)))
        angles = 2 * np.pi * np.arange(count) / count
        return shape.radius * np.column_stack([np.cos(angles), np.sin(angles)])
    points = []
    for start, end in zip(shape.vertices, np.roll(shape.vertices, -1, axis=0)):
        count = int(np.ceil(np.linalg.norm(end - start) / SPACING))
        # Exclude the next corner here; it starts the next edge.
        points.append(start + np.arange(count)[:, None] / count * (end - start))
    return np.concatenate(points)


def _interior_grid(shape, budget):
    """Keep h*k at distance >= h/2 inside; use the first fitting 1 mm step.

    Each integer grid point k has a maximum admissible spacing. For circles it
    is r/(|k|+1/2). For polygon face n*x<=b it is b/(n*k+1/2), for positive
    denominators. Increasing h removes points monotonically because b>0.
    """
    extent = (np.array([shape.radius, shape.radius]) if shape.kind == 'circle'
              else np.abs(shape.vertices).max(axis=0))
    limits = np.ceil(extent / SPACING).astype(int)
    x, y = np.meshgrid(np.arange(-limits[0], limits[0] + 1),
                       np.arange(-limits[1], limits[1] + 1), indexing='xy')
    integers = np.column_stack([x.ravel(), y.ravel()])  # y first, then x.
    if shape.kind == 'circle':
        max_spacing = shape.radius / (np.linalg.norm(integers, axis=1) + 0.5)
    else:
        edges = np.roll(shape.vertices, -1, axis=0) - shape.vertices
        normals = np.column_stack([edges[:, 1], -edges[:, 0]])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        offsets = np.sum(normals * shape.vertices, axis=1)
        coefficients = integers @ normals.T + 0.5
        thresholds = np.full(coefficients.shape, np.inf)
        np.divide(offsets, coefficients, out=thresholds, where=coefficients > 0)
        max_spacing = thresholds.min(axis=1)
    keep = max_spacing >= SPACING
    integers, max_spacing = integers[keep], max_spacing[keep]
    # The specification leaves the enlargement increment unspecified. A 1 mm
    # increment reproduces its r=0.45 example: h=0.053, 250 total particles.
    millimetres = 50
    while np.count_nonzero(max_spacing >= millimetres / 1000) > budget:
        millimetres += 1
    spacing = millimetres / 1000
    return integers[max_spacing >= spacing] * spacing, spacing


def particle_positions(shape):
    """Return (positions, boundary_count, interior_spacing), independent of mass."""
    shape = canonical_geometry(shape)
    boundary = boundary_positions(shape)
    if len(boundary) >= MAX_PARTICLES:
        raise ValueError('Boundary leaves no interior budget; expected a dynamic course-sized shape.')
    interior, spacing = _interior_grid(shape, MAX_PARTICLES - len(boundary))
    if not len(interior):
        raise ValueError('No interior grid points; cannot represent this body.')
    return np.concatenate([boundary, interior]), len(boundary), spacing


def uniform_inertia(shape, mass):
    """Uniform-density inertia about the COM, useful without a live Box2D body."""
    shape = canonical_geometry(shape)
    if shape.kind == 'circle':
        return 0.5 * mass * shape.radius**2
    a, b = shape.vertices, np.roll(shape.vertices, -1, axis=0)
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    centre = np.sum((a + b) * cross[:, None], axis=0) / (6 * shape.area)
    integral = np.sum(cross * (np.sum(a*a, axis=1) + np.sum(a*b, axis=1) + np.sum(b*b, axis=1))) / 12
    return float(mass * (integral / shape.area - centre @ centre))


def fit_masses(positions, mass, inertia):
    """Fit strictly positive masses using maximum-entropy moment matching.

    w_i = softmax(lambda * [x_i/L, y_i/L, |p_i|^2/L^2]). Newton iterations
    match E[x/L]=E[y/L]=0 and E[|p/L|^2]=I/(M*L^2). Multiplication by M
    supplies total mass. The Hessian is a 3x3 feature covariance matrix.
    """
    if not np.isfinite([mass, inertia]).all() or min(mass, inertia) <= 0:
        raise ValueError('Mass and inertia must be positive and finite.')
    scale = float(np.linalg.norm(positions, axis=1).max())
    xy = positions / scale
    features = np.column_stack([xy, np.sum(xy**2, axis=1)])
    target = np.array([0, 0, inertia / (mass * scale**2)])
    coefficients = np.zeros(3)

    def evaluate(vector):
        logits = features @ vector
        shift = logits.max()
        exp = np.exp(logits - shift)
        weights = exp / exp.sum()
        mean = weights @ features
        objective = float(shift + np.log(exp.sum()) - vector @ target)
        return weights, mean, objective

    for _ in range(80):
        weights, mean, objective = evaluate(coefficients)
        gradient = mean - target
        if np.max(np.abs(gradient)) < 5e-13:
            result = mass * weights
            if np.all(result > 0):
                return result
            break
        centred = features - mean
        hessian = centred.T @ (weights[:, None] * centred)
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            break
        fraction = 1.0
        for _ in range(40):
            candidate = coefficients - fraction * step
            _, new_mean, new_objective = evaluate(candidate)
            if (new_objective <= objective - 1e-4 * fraction * (gradient @ step)
                    or np.max(np.abs(new_mean - target)) < np.max(np.abs(gradient))):
                coefficients = candidate
                break
            fraction *= 0.5
        else:
            break
    raise ValueError('Positive particle mass fit failed; check geometry and inertia.')


@dataclass
class ParticleSet:
    positions: np.ndarray
    masses: np.ndarray
    boundary_count: int
    interior_spacing: float

    def index_of(self, local_point, *, boundary_only=False, tolerance=1e-7):
        positions = self.positions[:self.boundary_count] if boundary_only else self.positions
        distances = np.linalg.norm(positions - local_point, axis=1)
        index = int(distances.argmin())
        if distances[index] > tolerance:
            raise ValueError('Attachment is not located at a permitted particle.')
        return index

    def errors(self, mass, inertia):
        scale = np.linalg.norm(self.positions, axis=1).max()
        first_moment = self.masses @ self.positions
        actual_inertia = self.masses @ np.sum(self.positions**2, axis=1)
        return {'mass_relative': float(abs(self.masses.sum() - mass) / mass),
                'centroid_relative': float(np.linalg.norm(first_moment) / (mass * scale)),
                'centroid_absolute_m': float(np.linalg.norm(first_moment) / mass),
                'inertia_relative': float(abs(actual_inertia - inertia) / inertia)}


def particleize(shape, mass, inertia=None):
    positions, boundary_count, spacing = particle_positions(shape)
    inertia = uniform_inertia(shape, mass) if inertia is None else inertia
    masses = fit_masses(positions, mass, inertia)
    result = ParticleSet(positions, masses, boundary_count, spacing)
    errors = result.errors(mass, inertia)
    if max(errors['mass_relative'], errors['centroid_relative'], errors['inertia_relative']) >= 1e-6:
        raise ValueError(f'Particle moments exceed tolerance: {errors}')
    return result


@dataclass
class SceneParticles:
    dynamic: np.ndarray  # Indices into all scene bodies, matching sets and traj rows.
    sets: list[ParticleSet]
    hinge_body: np.ndarray
    hinge_particle: np.ndarray
    hinge_local: np.ndarray
    pin_body: np.ndarray
    pin_particle: np.ndarray
    pin_local: np.ndarray
    pin_world: np.ndarray


def particleize_scene(scene):
    """Convert dynamic bodies and validate all particle-indexed attachments.

    Duck typing keeps this module independent of Box2D. Low-level geometry-only
    smoke scenes with arbitrary anchors must pass membership checks to export.
    """
    indices = {id(body): i for i, body in enumerate(scene.bodies)}
    sets = []
    by_body = {}
    for body in scene.dynamic:
        particles = particleize(Geometry(body.kind, body.radius, body.vertices),
                                body.handle.mass, body.handle.rotational_inertia())
        sets.append(particles)
        by_body[id(body)] = particles
    hinge_body, hinge_particle, hinge_local = [], [], []
    for joint in scene.hinges:
        a, b = by_body[id(joint.body_a)], by_body[id(joint.body_b)]
        ia = a.index_of(joint.local_a, boundary_only=True)
        ib = b.index_of(joint.local_b, boundary_only=True)
        hinge_body.append([indices[id(joint.body_a)], indices[id(joint.body_b)]])
        hinge_particle.append([ia, ib])
        hinge_local.append([a.positions[ia], b.positions[ib]])
    pin_body, pin_particle, pin_local, pin_world = [], [], [], []
    for joint in scene.pins:
        particles = by_body[id(joint.body_a)]
        index = particles.index_of(joint.local_a)
        pin_body.append(indices[id(joint.body_a)])
        pin_particle.append(index)
        pin_local.append(particles.positions[index])
        pin_world.append(joint.local_b)
    return SceneParticles(
        np.array([indices[id(body)] for body in scene.dynamic], dtype=np.int32), sets,
        np.array(hinge_body, dtype=np.int32).reshape(-1, 2),
        np.array(hinge_particle, dtype=np.int32).reshape(-1, 2),
        np.array(hinge_local, dtype=np.float64).reshape(-1, 2, 2),
        np.array(pin_body, dtype=np.int32), np.array(pin_particle, dtype=np.int32),
        np.array(pin_local, dtype=np.float64).reshape(-1, 2),
        np.array(pin_world, dtype=np.float64).reshape(-1, 2),
    )
