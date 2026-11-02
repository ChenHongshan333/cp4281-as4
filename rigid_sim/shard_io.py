"""NumPy-only writer for the assignment shard format; generation needs no torch.

Body indices in hinges/pins remain local to each episode. Optional constructor
arrays preserve exact replay without changing the assignment reader or model
inputs. They are not additional training targets.
"""

import os
from pathlib import Path
import uuid

import numpy as np

SCENE_TYPES = ('drop', 'stack', 'chain', 'articulated', 'pinned', 'ramp', 'collide')
KINDS = {'circle': 0, 'box': 1, 'triangle': 2}
QA_KEYS = ('max_hinge_gap', 'max_pin_drift', 'max_penetration', 'max_speed', 'rest_frac')
REPLAY_FIELDS = ('body_construct_pose0', 'hinge_construct_local', 'pin_construct_local')


def episode_arrays(accepted):
    """Convert one quality-checked episode to typed, pickle-free arrays."""
    generated = accepted.generated
    scene, particles = generated.scene, generated.particle_data
    bodies = scene.bodies
    n = len(bodies)
    static = np.array([body.static for body in bodies], dtype=bool)
    poses = np.array([body.pose() for body in bodies], dtype=np.float32)
    poses[particles.dynamic] = accepted.data['traj'][:, 0]
    vertices = np.zeros((n, 4, 2), dtype=np.float32)
    for i, body in enumerate(bodies):
        vertices[i, :len(body.vertices)] = body.vertices
    construction = [body.construction for body in bodies]
    z = {
        'ep_template': np.array([SCENE_TYPES.index(generated.plan.scene_type)], dtype=np.int8),
        'ep_seed': np.array([[generated.index, generated.attempt]], dtype=np.int64),
        'body_kind': np.array([KINDS[body.kind] for body in bodies], dtype=np.int8),
        'body_static': static,
        'body_radius': np.array([body.radius for body in bodies], dtype=np.float32),
        'body_nverts': np.array([len(body.vertices) for body in bodies], dtype=np.int8),
        'body_verts': vertices, 'body_pose0': poses,
        'body_vel0': np.array([[*item['velocity'], item['spin']] for item in construction], dtype=np.float32),
        'body_mass': np.array([0 if body.static else body.handle.mass for body in bodies], dtype=np.float32),
        'body_inertia': np.array([0 if body.static else body.handle.rotational_inertia() for body in bodies], dtype=np.float32),
        'hinge_body': particles.hinge_body.astype(np.int32),
        'hinge_particle': particles.hinge_particle.astype(np.int32),
        'hinge_local': particles.hinge_local.astype(np.float32),
        'pin_body': particles.pin_body.astype(np.int32),
        'pin_particle': particles.pin_particle.astype(np.int32),
        'pin_local': particles.pin_local.astype(np.float32),
        'pin_world': particles.pin_world.astype(np.float32),
        'traj': np.asarray(accepted.data['traj'], dtype=np.float32),
        'body_construct_pose0': np.array([[*item['position'], item['angle']] for item in construction], dtype=np.float64),
        'hinge_construct_local': np.array([[joint.local_a, joint.local_b] for joint in scene.hinges], dtype=np.float64).reshape(-1, 2, 2),
        'pin_construct_local': np.array([joint.local_a for joint in scene.pins], dtype=np.float64).reshape(-1, 2),
    }
    for name in ('density', 'friction', 'restitution'):
        z[f'body_{name}'] = np.array([item[name] for item in construction], dtype=np.float32)
    for key in QA_KEYS:
        z[f'qa_{key}'] = np.array([accepted.qa[key]], dtype=np.float32)
    if z['traj'].shape != (int((~static).sum()), 300, 3):
        raise ValueError('Only complete 300-frame accepted episodes may be stored.')
    if not all(np.isfinite(value).all() for value in z.values()):
        raise ValueError('Non-finite shard data.')
    return z


def pack_shard(episodes):
    if not episodes or len(episodes) > 1000:
        raise ValueError('A shard must contain 1–1000 episodes.')
    arrays = {key: np.concatenate([episode[key] for episode in episodes], axis=0) for key in episodes[0]}
    for offset, key in [('body', 'body_kind'), ('hinge', 'hinge_body'), ('pin', 'pin_body'), ('dyn', 'traj')]:
        lengths = [len(episode[key]) for episode in episodes]
        arrays[f'ep_{offset}'] = np.array([0, *np.cumsum(lengths)], dtype=np.int32)
    return arrays


def write_shard(path, arrays):
    """Compress and atomically publish a shard; never overwrite an existing one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.partial')
    try:
        with temporary.open('xb') as file:
            np.savez_compressed(file, **arrays)
            file.flush()
            os.fsync(file.fileno())
        # rename refuses existing destinations on Windows; the earlier guard is
        # also used on POSIX. One process owns each output root.
        temporary.rename(path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return path.stat().st_size


def replay_recipe(path, episode_index, simulation):
    """Rebuild one constructor recipe from optional arrays in our own shards."""
    with np.load(path, allow_pickle=False) as file:
        z = dict(file)
    if not all(key in z for key in REPLAY_FIELDS):
        raise ValueError('Shard has no constructor replay extension; use its seed instead.')
    if not 0 <= episode_index < len(z['ep_template']):
        raise IndexError(episode_index)
    b0, b1 = z['ep_body'][episode_index:episode_index + 2]
    h0, h1 = z['ep_hinge'][episode_index:episode_index + 2]
    p0, p1 = z['ep_pin'][episode_index:episode_index + 2]
    bodies = []
    for global_index in range(b0, b1):
        local_index = global_index - b0
        pose = z['body_construct_pose0'][global_index]
        velocity = z['body_vel0'][global_index]
        bodies.append({
            'name': f'body_{local_index}', 'kind': ('circle', 'box', 'triangle')[z['body_kind'][global_index]],
            'static': bool(z['body_static'][global_index]), 'radius': float(z['body_radius'][global_index]),
            'vertices': z['body_verts'][global_index, :z['body_nverts'][global_index]].tolist(),
            'position': pose[:2].tolist(), 'angle': float(pose[2]),
            'velocity': velocity[:2].tolist(), 'spin': float(velocity[2]),
            **{key: float(z[f'body_{key}'][global_index]) for key in ('density', 'friction', 'restitution')},
        })
    return {
        'schema_version': 1, 'simulation': simulation,
        'surface_friction': next(body['friction'] for body in bodies if body['static']),
        'bodies': bodies,
        'hinges': [{'body_a': int(a), 'body_b': int(b), 'local_a': local[0].tolist(), 'local_b': local[1].tolist()}
                   for (a, b), local in zip(z['hinge_body'][h0:h1], z['hinge_construct_local'][h0:h1])],
        'pins': [{'body': int(body), 'local': local.tolist(), 'world': world.tolist()}
                 for body, local, world in zip(z['pin_body'][p0:p1], z['pin_construct_local'][p0:p1], z['pin_world'][p0:p1])],
    }
