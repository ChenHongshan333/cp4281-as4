"""Section 1.3: reproducible initial conditions for the seven scene types.

Plans are built before Box2D bodies, so rejected placements leave no partial
world. Particle conversion follows instantiation; trajectory QA is separate.
"""

from dataclasses import dataclass, field

import numpy as np

from rigid_sim.parameters import (Geometry, ObjectParameters, PlacedShape, box_geometry,
                        has_clearance, limit_mass_ratio,
                        sample_object, signed_distance, stack_position)
from rigid_sim.physical_system import PhysicalScene
from rigid_sim.particles import SceneParticles, boundary_positions, canonical_geometry, particleize_scene

SCENE_TYPES = ('drop', 'stack', 'chain', 'articulated', 'pinned', 'ramp', 'collide')
SPLITS = {'train': 0, 'val': 1, 'test': 2}


class PlacementError(ValueError):
    pass


def rotate(points, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.asarray(points) @ np.array([[c, s], [-s, c]])


def perpendicular(vector):
    vector = np.asarray(vector)
    return np.stack([-vector[..., 1], vector[..., 0]], axis=-1)


def extents(placed):
    if placed.geometry.kind == 'circle':
        r = placed.geometry.radius
        return np.asarray(placed.position) - r, np.asarray(placed.position) + r
    return placed.vertices.min(axis=0), placed.vertices.max(axis=0)


def boundary_points(shape):
    # Polygon corners are always included in the required particle set.
    if shape.kind != 'circle':
        return canonical_geometry(shape).vertices
    return boundary_positions(shape)


def vertex_normal(shape, index):
    if shape.kind == 'circle':
        return boundary_points(shape)[index] / shape.radius
    p = shape.vertices
    edges = np.array([p[index] - p[index - 1], p[(index + 1) % len(p)] - p[index]])
    normals = np.column_stack([edges[:, 1], -edges[:, 0]])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    normal = normals.sum(axis=0)
    return normal / np.linalg.norm(normal)


def arena_shapes():
    return [PlacedShape(box_geometry(6, 0.5), (0, -0.5)),
            PlacedShape(box_geometry(0.5, 4), (-4.5, 3.5)),
            PlacedShape(box_geometry(0.5, 4), (4.5, 3.5))]


@dataclass
class ScenePlan:
    scene_type: str
    surface_friction: float
    objects: list[ObjectParameters]
    placements: list[PlacedShape] = field(default_factory=list)
    velocities: list = field(default_factory=list)
    spins: list = field(default_factory=list)
    hinges: list = field(default_factory=list)  # (parent, child, local_parent, local_child)
    pin: tuple | None = None  # (body index, local point)
    ramp: PlacedShape | None = None
    settings: dict = field(default_factory=dict)

    @property
    def statics(self):
        return arena_shapes() + ([] if self.ramp is None else [self.ramp])

    def fits(self, placed, exceptions=None):
        exceptions = {} if exceptions is None else exceptions
        if not has_clearance(placed, self.statics):
            return False
        return all(has_clearance(placed, [other], exceptions.get(i, 0.02))
                   for i, other in enumerate(self.placements))

    def append(self, placed, velocity=(0, 0), spin=0):
        self.placements.append(placed)
        self.velocities.append(tuple(float(x) for x in velocity))
        self.spins.append(float(spin))

@dataclass
class GeneratedScene:
    scene: PhysicalScene
    plan: ScenePlan
    seed: int
    split: str
    index: int
    attempt: int
    particle_data: SceneParticles


def _sample_objects(rng, n, stack=False):
    kinds = rng.choice(('box', 'circle', 'triangle'), n, p=(0.8, 0.1, 0.1)) if stack else [None] * n
    return [sample_object(rng, kind) for kind in kinds]


def _random_air(rng, plan, spec, low=0.5, high=3.5):
    for _ in range(300):
        candidate = PlacedShape(spec.geometry, (float(rng.uniform(-2.5, 2.5)),
                                               float(rng.uniform(low, high))),
                                float(rng.uniform(-np.pi, np.pi)))
        if plan.fits(candidate):
            return candidate
    raise PlacementError('air_placement')


def _throw_at(rng, plan, spec, target, speed_range, x_range=(2.3, 3.1)):
    """Choose a ballistic path that passes through the target if unobstructed."""
    for _ in range(300):
        side = int(rng.choice([-1, 1]))
        x = side * rng.uniform(*x_range)
        speed, elevation = rng.uniform(*speed_range), rng.uniform(-0.15, 0.25)
        vx = -side * speed * np.cos(elevation)
        vy = speed * np.sin(elevation)
        time = (target[0] - x) / vx
        if time <= 0:
            continue
        y = target[1] - vy * time + 5 * time**2
        candidate = PlacedShape(spec.geometry, (float(x), float(y)), float(rng.uniform(-np.pi, np.pi)))
        if 0.3 <= y <= 6 and plan.fits(candidate):
            return candidate, (vx, vy)
    raise PlacementError('projectile_placement')


def _drop(rng, plan):
    for spec in plan.objects:
        plan.append(_random_air(rng, plan, spec), rng.uniform(-2, 2, 2), rng.uniform(-3, 3))


def _stack(rng, plan):
    attack = len(plan.objects) >= 3 and rng.random() < 0.5
    plan.settings['projectile'] = bool(attack)
    n_stack = len(plan.objects) - int(attack)
    for i, spec in enumerate(plan.objects[:n_stack]):
        angle = float(rng.uniform(-0.1, 0.1))
        if i == 0:
            low, _ = extents(PlacedShape(spec.geometry, (0, 0), angle))
            candidate = PlacedShape(spec.geometry, (float(rng.uniform(-1, 1)), float(0.005 - low[1])), angle)
            if not has_clearance(candidate, arena_shapes()[:1], 0.005) or not has_clearance(candidate, arena_shapes()[1:]):
                raise PlacementError('stack_base')
        else:
            previous = plan.placements[-1]
            low, high = extents(previous)
            shift = float(rng.uniform(-0.35, 0.35) * (high[0] - low[0]))
            candidate = PlacedShape(spec.geometry, stack_position(spec.geometry, angle, previous, shift), angle)
            if not plan.fits(candidate, {i - 1: 0.005}):
                raise PlacementError('stack_placement')
        plan.append(candidate)
    if attack:
        target = plan.placements[int(rng.integers(n_stack))].position
        candidate, velocity = _throw_at(rng, plan, plan.objects[-1], target, (3, 6))
        plan.append(candidate, velocity, rng.uniform(-3, 3))


def _attach_child(rng, plan, spec, parent_index, downward):
    parent = plan.placements[parent_index]
    parent_points = boundary_points(parent.geometry)
    child_points = boundary_points(spec.geometry)
    for _ in range(300):
        direction_angle = rng.uniform(-0.35, 0.35) - np.pi / 2 if downward else rng.uniform(-np.pi, np.pi)
        normal = np.array([np.cos(direction_angle), np.sin(direction_angle)])
        parent_world_points = parent.world_points(parent_points)
        ia = int(np.argmax(parent_world_points @ normal))
        if parent.geometry.kind == 'circle':
            normal = rotate(parent_points[ia] / parent.geometry.radius, parent.angle)
        ib = int(rng.integers(len(child_points)))
        child_normal = vertex_normal(spec.geometry, ib)
        angle = float(np.arctan2(-normal[1], -normal[0]) - np.arctan2(child_normal[1], child_normal[0]))
        if spec.geometry.kind != 'circle':
            angle += float(rng.uniform(-0.15, 0.15))
        position = parent_world_points[ia] - rotate(child_points[ib], angle)
        candidate = PlacedShape(spec.geometry, tuple(position), angle)
        if plan.fits(candidate, {parent_index: 0.0}):
            plan.append(candidate)
            plan.hinges.append((parent_index, len(plan.placements) - 1, tuple(parent_points[ia]), tuple(child_points[ib])))
            return
    raise PlacementError('hinge_placement')


def _attached(rng, plan, chain):
    root_shape = plan.objects[0].geometry
    angle = float(rng.uniform(-np.pi, np.pi))
    if chain:
        points = boundary_points(root_shape)
        pin_local = tuple(points[int(np.argmax(rotate(points, angle)[:, 1]))])
        pin_world = np.array([rng.uniform(-1.2, 1.2), rng.uniform(2.5, 4)])
        root = PlacedShape(root_shape, tuple(pin_world - rotate(pin_local, angle)), angle)
        if not plan.fits(root):
            raise PlacementError('chain_root')
        plan.append(root)
        plan.pin = (0, pin_local)
        plan.settings['pin_height_m'] = float(pin_world[1])
    else:
        plan.append(_random_air(rng, plan, plan.objects[0], 2, 3.5))
    for i, spec in enumerate(plan.objects[1:], 1):
        parent = i - 1 if chain else int(rng.integers(i))
        _attach_child(rng, plan, spec, parent, chain)
    spin = float(rng.uniform(-3, 3) if chain else rng.uniform(-2, 2))
    positions = np.array([placed.position for placed in plan.placements])
    centre = pin_world if chain else np.average(positions, axis=0, weights=[obj.mass for obj in plan.objects])
    translation = np.zeros(2) if chain else rng.uniform(-2, 2, 2)
    velocities = translation + spin * perpendicular(positions - centre)
    plan.velocities = velocities.tolist()
    plan.spins = [spin] * len(plan.objects)
    plan.settings.update(group_translation=translation.tolist(), group_spin=spin)


def _lever(rng):
    long_box = bool(rng.random() < 0.7)
    spec = sample_object(rng, 'box' if long_box else None)
    if long_box:
        for _ in range(300):
            length, aspect = rng.uniform(0.7, 1), rng.uniform(3, 4)
            if length / aspect >= 0.2:
                spec.geometry = box_geometry(length / 2, length / aspect / 2)
                return spec, long_box
        raise PlacementError('lever_size')
    return spec, long_box


def _pinned(rng, plan):
    lever = plan.objects[0]
    placed = PlacedShape(lever.geometry, (float(rng.uniform(-0.6, 0.6)), float(rng.uniform(0.65, 1.1))),
                        float(rng.uniform(-0.15, 0.15)))
    if not plan.fits(placed):
        raise PlacementError('lever_placement')
    plan.append(placed)
    plan.pin = (0, (0.0, 0.0))
    modes = []
    low, high = extents(placed)
    for spec in plan.objects[1:]:
        thrown = bool(rng.random() < 0.5)
        target = (placed.position[0] + rng.choice([-1, 1]) * rng.uniform(0.15, 0.4) * (high[0] - low[0]),
                  placed.position[1])
        if thrown:
            candidate, velocity = _throw_at(rng, plan, spec, target, (2, 5))
        else:
            for _ in range(300):
                candidate = PlacedShape(spec.geometry, (float(target[0]), float(rng.uniform(1.7, 3.5))),
                                        float(rng.uniform(-np.pi, np.pi)))
                if plan.fits(candidate):
                    break
            else:
                raise PlacementError('lever_drop')
            velocity = (0, 0)
        plan.append(candidate, velocity)
        modes.append('throw' if thrown else 'drop')
    plan.settings['free_object_modes'] = modes


def _ramp(rng, plan):
    length, slope = float(rng.uniform(2, 3.5)), float(rng.uniform(np.radians(10), np.radians(40)))
    sign = int(rng.choice([-1, 1]))
    height = length * np.tan(slope)
    points = np.array([[-length / 2, 0], [length / 2, 0], [-length / 2, height]])
    points[:, 0] *= sign
    if sign < 0:
        points = points[::-1]
    centre = points.mean(axis=0)
    plan.ramp = PlacedShape(Geometry('triangle', vertices=points - centre), tuple(centre))
    tangent, normal = np.array([sign * np.cos(slope), -np.sin(slope)]), np.array([sign * np.sin(slope), np.cos(slope)])
    start = np.array([-sign * length / 2, height])
    face_length = length / np.cos(slope)
    sliding = []
    for spec in plan.objects:
        angle = -sign * slope if spec.geometry.kind == 'box' else float(rng.uniform(-np.pi, np.pi))
        local = PlacedShape(spec.geometry, (0, 0), angle)
        min_normal = -spec.geometry.radius if spec.geometry.kind == 'circle' else (local.vertices @ normal).min()
        for _ in range(300):
            along = float(rng.uniform(0.1, 0.9) * face_length)
            candidate = PlacedShape(spec.geometry, tuple(start + along * tangent + (0.02 - min_normal) * normal), angle)
            if spec.geometry.kind == 'circle':
                interval = (along - spec.geometry.radius, along + spec.geometry.radius)
            else:
                projection = (candidate.vertices - start) @ tangent
                interval = (projection.min(), projection.max())
            if interval[0] >= 0.02 and interval[1] <= face_length - 0.02 and plan.fits(candidate):
                break
        else:
            raise PlacementError('ramp_placement')
        moving = bool(rng.random() < 0.5)
        plan.append(candidate, tangent * rng.uniform(0, 1.5) if moving else (0, 0))
        sliding.append(moving)
    plan.settings.update(length_m=length, slope_degrees=float(np.degrees(slope)), direction=sign, sliding=sliding)


def _collide(rng, plan):
    if plan.settings['mode'] == 'head_on':
        meet = np.array([rng.uniform(-0.3, 0.3), rng.uniform(0.6, 1.3)])
        time = float(rng.uniform(0.5, 0.9))
        for i, spec in enumerate(plan.objects):
            side = -1 if i % 2 == 0 else 1
            for _ in range(300):
                x, vy = side * rng.uniform(1.4, 3), rng.uniform(-0.2, 0.8)
                velocity = ((meet[0] - x) / time, vy)
                y = meet[1] - vy * time + 5 * time**2
                candidate = PlacedShape(spec.geometry, (float(x), float(y)), float(rng.uniform(-np.pi, np.pi)))
                if 2 <= np.linalg.norm(velocity) <= 6 and plan.fits(candidate):
                    break
            else:
                raise PlacementError('head_on_placement')
            plan.append(candidate, velocity, rng.uniform(-2, 2))
        plan.settings.update(meeting_point=meet.tolist(), meeting_time_s=time)
    else:
        for spec in plan.objects[:-1]:
            angle = float(rng.uniform(-np.pi, np.pi))
            bottom, _ = extents(PlacedShape(spec.geometry, (0, 0), angle))
            for _ in range(300):
                candidate = PlacedShape(spec.geometry, (float(rng.uniform(-1.2, 1.2)), float(0.02 - bottom[1])), angle)
                if plan.fits(candidate):
                    break
            else:
                raise PlacementError('resting_placement')
            plan.append(candidate)
        target = plan.placements[int(rng.integers(len(plan.placements)))].position
        candidate, velocity = _throw_at(rng, plan, plan.objects[-1], target, (3, 7), (2.5, 3.1))
        plan.append(candidate, velocity, rng.uniform(-2, 2))


def make_plan(rng, scene_type):
    count_ranges = {'drop': (1, 5), 'stack': (2, 5), 'chain': (1, 5), 'articulated': (2, 5),
                    'pinned': (2, 5), 'ramp': (1, 4), 'collide': (2, 5)}
    n = int(rng.integers(*count_ranges[scene_type]))
    plan = ScenePlan(scene_type, float(rng.uniform(0.3, 1)), _sample_objects(rng, n, scene_type == 'stack'))
    if scene_type == 'pinned':
        plan.objects[0], plan.settings['long_lever'] = _lever(rng)
    if scene_type == 'collide':
        plan.settings['mode'] = 'head_on' if rng.random() < 0.5 else 'projectile'
    limit_mass_ratio(plan.objects)
    if scene_type in ('chain', 'articulated'):
        _attached(rng, plan, scene_type == 'chain')
    else:
        {'drop': _drop, 'stack': _stack, 'pinned': _pinned, 'ramp': _ramp, 'collide': _collide}[scene_type](rng, plan)
    return plan


def instantiate(plan):
    scene = PhysicalScene(plan.surface_friction)
    if plan.ramp is not None:
        scene.add_triangle('ramp', plan.ramp.position, plan.ramp.geometry.vertices, static=True)
    for i, (spec, placed, velocity, spin) in enumerate(zip(plan.objects, plan.placements, plan.velocities, plan.spins)):
        kwargs = dict(angle=placed.angle, velocity=tuple(velocity), spin=spin, density=spec.density,
                      friction=spec.friction, restitution=spec.restitution)
        if spec.geometry.kind == 'circle':
            scene.add_circle(f'object_{i}', placed.position, spec.geometry.radius, **kwargs)
        elif spec.geometry.kind == 'box':
            scene.add_box(f'object_{i}', placed.position, np.ptp(spec.geometry.vertices, axis=0) / 2, **kwargs)
        else:
            scene.add_triangle(f'object_{i}', placed.position, spec.geometry.vertices, **kwargs)
    bodies = scene.dynamic
    for a, b, local_a, local_b in plan.hinges:
        scene.add_hinge(bodies[a], bodies[b], local_a, local_b)
    if plan.pin is not None:
        i, local = plan.pin
        scene.add_pin(bodies[i], local)
    return scene


def replay_scene(scene_type, *, seed=4281, split='train', index=0, attempt=0):
    """Rebuild a saved initial state directly from its template and RNG key."""
    if scene_type not in SCENE_TYPES or split not in SPLITS or min(seed, index, attempt) < 0:
        raise ValueError('Invalid template or RNG key.')
    rng = np.random.default_rng(np.random.SeedSequence([seed, SPLITS[split], index, attempt]))
    plan = make_plan(rng, scene_type)
    scene = instantiate(plan)
    return GeneratedScene(scene, plan, seed, split, index, attempt, particleize_scene(scene))


def choose_scene_type(*, seed=4281, split='train', index=0):
    if split not in SPLITS or min(seed, index) < 0:
        raise ValueError('Invalid split, seed, or index.')
    key = [seed, SPLITS[split], index, 2**32 - 1]
    return str(np.random.default_rng(np.random.SeedSequence(key)).choice(SCENE_TYPES))


def generate_scene(scene_type=None, *, seed=4281, split='train', index=0, max_attempts=100):
    """Generate one initial state. Retry only placement, not trajectory QA.

    Random streams use (seed, split code, episode index, attempt). The reserved
    attempt 2**32-1 chooses the template uniformly, keeping it fixed on retries.
    """
    if split not in SPLITS or min(seed, index) < 0 or max_attempts < 1:
        raise ValueError('Invalid split, seed, index, or attempt limit.')
    if scene_type is None:
        scene_type = choose_scene_type(seed=seed, split=split, index=index)
    if scene_type not in SCENE_TYPES:
        raise ValueError(f'Unknown scene type: {scene_type}')
    reason = None
    for attempt in range(max_attempts):
        try:
            generated = replay_scene(scene_type, seed=seed, split=split, index=index, attempt=attempt)
        except PlacementError as error:
            reason = str(error)
            continue
        return generated
    raise PlacementError(f'{scene_type}: exhausted {max_attempts} attempts; last failure: {reason}')
