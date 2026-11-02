"""Read-only shard validation and histogram aggregation; requires only NumPy.

Reads one shard at a time. Does not simulate, regenerate data, or import torch.
The output must be outside the dataset and must not already exist.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

SCENES = ('drop', 'stack', 'chain', 'articulated', 'pinned', 'ramp', 'collide')
SHAPES = ('circle', 'box', 'triangle')
QA = ('max_hinge_gap', 'max_pin_drift', 'max_penetration', 'max_speed', 'rest_frac')


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Histograms:
    def __init__(self):
        self.items = {}

    def add(self, name, values, low, high, *, log=False):
        values = np.asarray(values, dtype=np.float64).ravel()
        if not values.size:
            return
        require(np.isfinite(values).all(), f'Nonfinite histogram values: {name}')
        edges = np.geomspace(low, high, 41) if log else np.linspace(low, high, 41)
        if name not in self.items:
            self.items[name] = dict(edges=edges.tolist(), counts=np.zeros(40, dtype=np.int64),
                                    n=0, minimum=float('inf'), maximum=float('-inf'),
                                    total=0.0, zeros=0, underflow=0, overflow=0, log_bins=log)
        item = self.items[name]
        require(np.array_equal(item['edges'], edges), f'Changed bin edges: {name}')
        item['counts'] += np.histogram(values, bins=edges)[0]
        item['n'] += int(values.size)
        item['minimum'] = min(item['minimum'], float(values.min()))
        item['maximum'] = max(item['maximum'], float(values.max()))
        item['total'] += float(values.sum())
        item['zeros'] += int(np.count_nonzero(values == 0))
        item['underflow'] += int(np.count_nonzero(values < low))
        item['overflow'] += int(np.count_nonzero(values > high))

    def result(self):
        result = {}
        for name, original in self.items.items():
            item = dict(original)
            item['counts'] = item['counts'].tolist()
            require(sum(item['counts']) + item['underflow'] + item['overflow'] == item['n'], name)
            item['mean'] = item.pop('total') / item['n']
            result[name] = item
        return result


def validate_shard(z, first_index, expected_count, limits):
    """Validate the prescribed typed schema and stored values, not engine dynamics."""
    e = len(z['ep_template'])
    require(e == expected_count, 'Incorrect episode count')
    b, h, p, d = (len(z[k]) for k in ('body_kind', 'hinge_body', 'pin_body', 'traj'))
    schema = {
        'ep_template': ('int8', (e,)), 'ep_seed': ('int64', (e, 2)),
        'body_kind': ('int8', (b,)), 'body_static': ('bool', (b,)),
        'body_nverts': ('int8', (b,)), 'body_verts': ('float32', (b, 4, 2)),
        'body_pose0': ('float32', (b, 3)), 'body_vel0': ('float32', (b, 3)),
        'hinge_body': ('int32', (h, 2)), 'hinge_particle': ('int32', (h, 2)),
        'hinge_local': ('float32', (h, 2, 2)),
        'pin_body': ('int32', (p,)), 'pin_particle': ('int32', (p,)),
        'pin_local': ('float32', (p, 2)), 'pin_world': ('float32', (p, 2)),
        'traj': ('float32', (d, 300, 3)),
    }
    for name in ('radius', 'density', 'friction', 'restitution', 'mass', 'inertia'):
        schema[f'body_{name}'] = ('float32', (b,))
    for name in ('body', 'hinge', 'pin', 'dyn'):
        schema[f'ep_{name}'] = ('int32', (e + 1,))
    for name in QA:
        schema[f'qa_{name}'] = ('float32', (e,))
    for name, (dtype, shape) in schema.items():
        require(name in z and z[name].dtype == np.dtype(dtype) and z[name].shape == shape,
                f'Incorrect schema: {name}')
    for name, value in z.items():
        require(value.dtype.kind in 'biuf' and np.isfinite(value).all(), f'Invalid array: {name}')
    for name, total in [('body', b), ('hinge', h), ('pin', p), ('dyn', d)]:
        offsets = z[f'ep_{name}']
        require(offsets[0] == 0 and offsets[-1] == total and np.all(np.diff(offsets) >= 0),
                f'Invalid {name} offsets')
    nd = np.diff(z['ep_dyn'])
    require(np.all((nd >= 1) & (nd <= 4)), 'Invalid dynamic object count')
    require(np.all((z['ep_template'] >= 0) & (z['ep_template'] < 7)), 'Invalid template')
    require(np.array_equal(z['ep_seed'][:, 0], np.arange(first_index, first_index + e)), 'Episode indices disagree')
    require(np.all(z['ep_seed'][:, 1] >= 0), 'Invalid attempt indices')
    kinds, static = z['body_kind'], z['body_static']
    require(np.all((kinds >= 0) & (kinds < 3)), 'Invalid shape kinds')
    require(np.array_equal(z['body_nverts'], np.array([0, 4, 3])[kinds]), 'Invalid vertex counts')
    body_episode = np.repeat(np.arange(e), np.diff(z['ep_body']))
    actual_nd = np.bincount(body_episode[~static], minlength=e)
    require(np.array_equal(actual_nd, nd), 'Dynamic offsets disagree with body flags')
    require(np.all(z['body_mass'][static] == 0) and np.all(z['body_inertia'][static] == 0), 'Nonzero static moments')
    require(np.all(z['body_mass'][~static] > 0) and np.all(z['body_inertia'][~static] > 0), 'Nonpositive dynamic moments')
    require(np.array_equal(z['traj'][:, 0], z['body_pose0'][~static]), 'Frame zero disagrees')
    require(np.all(z['hinge_particle'] >= 0) and np.all(z['pin_particle'] >= 0), 'Negative particle indices')
    for offset, index_key in [('hinge', 'hinge_body'), ('pin', 'pin_body')]:
        owner = np.repeat(np.arange(e), np.diff(z[f'ep_{offset}']))
        ids = z[index_key]
        count = np.diff(z['ep_body'])[owner]
        start = z['ep_body'][owner]
        if ids.ndim == 2:
            count, start = count[:, None], start[:, None]
        require(np.all(ids >= 0) and np.all(ids < count), f'Invalid episode-local {offset} bodies')
        require(np.all(~static[start + ids]), f'{offset} references a static body')
    require(np.all(np.diff(z['ep_pin']) <= 1), 'Multiple pins')
    for name in QA:
        value = z[f'qa_{name}']
        upper = 1 if name == 'rest_frac' else limits[name]
        require(np.all(value >= 0) and np.all(value <= upper + 1e-6), f'QA out of range: {name}')
    for axis, name in enumerate(('x_bounds', 'y_bounds')):
        values = z['traj'][..., axis]
        lo, hi = limits[name]
        require(np.all((values >= lo - 1e-6) & (values <= hi + 1e-6)), f'Trajectory outside {name}')
    return body_episode


def collect_histograms(z, owner, hist):
    dynamic = np.flatnonzero(~z['body_static'])
    ep = owner[dynamic]
    kind = z['body_kind'][dynamic]
    vertices = z['body_verts'][dynamic].astype(float)
    pose = z.get('body_construct_pose0', z['body_pose0'])[dynamic]
    velocity = z['body_vel0'][dynamic].astype(float)
    speed = np.linalg.norm(velocity[:, :2], axis=1)
    template = z['ep_template'][ep]
    rank = np.arange(len(dynamic)) - z['ep_dyn'][ep]
    first, last = rank == 0, rank == np.diff(z['ep_dyn'])[ep] - 1
    radius = z['body_radius'][dynamic]
    box = kind == 1
    triangle = kind == 2
    dimensions = np.ptp(vertices, axis=1)
    hist.add('circle_radius_m', radius[kind == 0], .1, .5, log=True)
    hist.add('box_hx_m', dimensions[box, 0] / 2, .1, .5, log=True)
    hist.add('box_hy_m', dimensions[box, 1] / 2, .1, .5, log=True)
    tri = vertices[triangle, :3]
    edges = np.roll(tri, -1, axis=1) - tri
    sides = np.linalg.norm(edges, axis=2)
    twice_area = np.abs(edges[:, 0, 0] * (-edges[:, 2, 1]) - edges[:, 0, 1] * (-edges[:, 2, 0]))
    circumradius = np.prod(sides, axis=1) / (2 * twice_area)
    hist.add('triangle_circumradius_m', circumradius, .18, .6, log=True)
    cosine = np.sum(edges * (-np.roll(edges, 1, axis=1)), axis=2) / (sides * np.roll(sides, 1, axis=1))
    angles = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    hist.add('triangle_min_angle_deg', angles.min(axis=1), 20, 60)
    hist.add('triangle_thickness_m', twice_area / sides.max(axis=1), .2, 1)
    for name, low, high, log in [('density', .5, 4, True), ('friction', .1, 1, False), ('restitution', 0, .6, False)]:
        hist.add(name, z[f'body_{name}'][dynamic], low, high, log=log)
    hist.add('surface_friction', z['body_friction'][z['ep_body'][:-1]], .3, 1)
    masses = z['body_mass'][dynamic]
    ratios = np.maximum.reduceat(masses, z['ep_dyn'][:-1]) / np.minimum.reduceat(masses, z['ep_dyn'][:-1])
    hist.add('mass_ratio', ratios, 1, 50)
    variables = [('x_m', pose[:, 0], -4.2, 4.2), ('y_m', pose[:, 1], -.2, 12),
                 ('angle_rad', pose[:, 2], -3 * np.pi, 3 * np.pi),
                 ('vx_m_s', velocity[:, 0], -20, 20), ('vy_m_s', velocity[:, 1], -20, 20),
                 ('spin_rad_s', velocity[:, 2], -3.1, 3.1), ('speed_m_s', speed, 0, 20)]
    for name, values, lo, hi in variables:
        hist.add('initial_' + name, values, lo, hi)
        for i, scene in enumerate(SCENES):
            hist.add(scene + '.' + name, values[template == i], lo, hi)

    # A stack projectile is its only initially translating body.
    stack = template == 1
    stacked = stack & (speed == 0)
    hist.add('stack.tilt_rad', pose[stacked, 2], -.1, .1)
    hist.add('stack.base_x_m', pose[stack & first, 0], -1, 1)
    c, s = np.cos(pose[:, 2]), np.sin(pose[:, 2])
    projected_x = vertices[:, :, 0] * c[:, None] - vertices[:, :, 1] * s[:, None]
    width = np.ptp(projected_x, axis=1)
    width[kind == 0] = 2 * radius[kind == 0]
    selected = np.flatnonzero(stacked & ~first)
    hist.add('stack.offset_lower_width', (pose[selected, 0] - pose[selected - 1, 0]) / width[selected - 1], -.35, .35)
    hist.add('stack.projectile_speed_m_s', speed[stack & (speed > 0)], 3, 6)

    for i, scene in [(2, 'chain'), (3, 'articulated')]:
        hist.add(scene + '.group_spin_rad_s', velocity[(template == i) & first, 2], -3 if i == 2 else -2, 3 if i == 2 else 2)
    weights = masses[:, None] * velocity[:, :2]
    translation = np.add.reduceat(weights, z['ep_dyn'][:-1], axis=0) / np.add.reduceat(masses, z['ep_dyn'][:-1])[:, None]
    mask = z['ep_template'] == 3
    hist.add('articulated.translation_vx_m_s', translation[mask, 0], -2, 2)
    hist.add('articulated.translation_vy_m_s', translation[mask, 1], -2, 2)
    pin_owner = np.repeat(np.arange(len(z['ep_template'])), np.diff(z['ep_pin']))
    chain_pins = z['ep_template'][pin_owner] == 2
    hist.add('chain.pin_x_m', z['pin_world'][chain_pins, 0], -1.2, 1.2)
    hist.add('chain.pin_height_m', z['pin_world'][chain_pins, 1], 2.5, 4)

    lever = (template == 4) & first
    hist.add('pinned.lever_x_m', pose[lever, 0], -.6, .6)
    hist.add('pinned.lever_y_m', pose[lever, 1], .65, 1.1)
    hist.add('pinned.lever_angle_rad', pose[lever, 2], -.15, .15)
    lever_box = lever & box
    dims = dimensions[lever_box]
    hist.add('pinned.box_lever_length_m', dims.max(axis=1), .2, 1)
    hist.add('pinned.box_lever_aspect', dims.max(axis=1) / dims.min(axis=1), 1, 4)
    thrown = (template == 4) & ~first & (speed > 0)
    hist.add('pinned.throw_speed_m_s', speed[thrown], 2, 5)
    hist.add('pinned.drop_y_m', pose[(template == 4) & ~first & (speed == 0), 1], 1.7, 3.5)

    # Ramp dimensions and surface position are recovered from its stored triangle.
    ramp_ids = np.flatnonzero(z['body_static'] & (z['body_kind'] == 2))
    if len(ramp_ids):
        ramp_ep = owner[ramp_ids]
        world = z['body_verts'][ramp_ids, :3].astype(float) + z['body_pose0'][ramp_ids, None, :2]
        length = np.ptp(world[:, :, 0], axis=1)
        height = np.ptp(world[:, :, 1], axis=1)
        slope = np.arctan2(height, length)
        hist.add('ramp.length_m', length, 2, 3.5)
        hist.add('ramp.slope_deg', np.degrees(slope), 10, 40)
        start = world[np.arange(len(world)), np.argmax(world[:, :, 1], axis=1)]
        direction = -np.sign(start[:, 0])
        tangent = np.column_stack([direction * np.cos(slope), -np.sin(slope)])
        lookup = np.full(len(z['ep_template']), -1, dtype=int)
        lookup[ramp_ep] = np.arange(len(ramp_ep))
        on_ramp = template == 5
        ids = lookup[ep[on_ramp]]
        along = np.sum((pose[on_ramp, :2] - start[ids]) * tangent[ids], axis=1)
        hist.add('ramp.along_fraction', along / (length / np.cos(slope))[ids], .1, .9)
        hist.add('ramp.initial_speed_m_s', speed[on_ramp], 0, 1.5)

    first_speed = speed[z['ep_dyn'][:-1]]
    head_on_episode = (z['ep_template'] == 6) & (first_speed > 0)
    head_on = head_on_episode[ep]
    hist.add('collide.head_on_speed_m_s', speed[head_on], 2, 6)
    hist.add('collide.head_on_vy_m_s', velocity[head_on, 1], -.2, .8)
    ids = z['ep_dyn'][:-1][head_on_episode]
    if len(ids):
        t = (pose[ids + 1, 0] - pose[ids, 0]) / (velocity[ids, 0] - velocity[ids + 1, 0])
        hist.add('collide.meeting_time_s', t, .5, .9)
        hist.add('collide.meeting_x_m', pose[ids, 0] + velocity[ids, 0] * t, -.3, .3)
        hist.add('collide.meeting_y_m', pose[ids, 1] + velocity[ids, 1] * t - 5 * t**2, .6, 1.3)
    projectile = (template == 6) & ~head_on & last
    hist.add('collide.projectile_speed_m_s', speed[projectile], 3, 7)
    projectile = projectile | (stack & (speed > 0)) | thrown
    hist.add('projectile.elevation_rad', np.arctan2(velocity[projectile, 1], np.abs(velocity[projectile, 0])), -.15, .25)
    for name, hi in zip(QA, (.02, .02, .02, 20, 1)):
        hist.add('qa.' + name, z['qa_' + name], 0, hi)


def collect(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    require(not output.is_relative_to(root), 'Output must be outside the read-only dataset')
    require(not output.exists(), 'Output already exists; choose a fresh report filename')
    started = time.perf_counter()
    raw_meta = (root / 'meta.json').read_bytes()
    meta = json.loads(raw_meta)
    require(meta['status'] == 'complete', 'Dataset generation has not completed')
    expected = {s['path']: s for s in meta['shards']}
    require(len(expected) == len(meta['shards']), 'Duplicate shard metadata')
    actual = {str(p.relative_to(root)).replace('\\', '/') for s in ('train', 'val', 'test')
              for p in (root / s).glob('shard_*.npz')}
    require(actual == set(expected), 'Shard paths differ from metadata')
    hist = Histograms()
    per_split, checked = {}, []
    for split in ('train', 'val', 'test'):
        counts = {k: Counter() for k in ('scene_counts', 'object_count_counts', 'shape_counts')}
        episodes = hinges = pins = 0
        for path in sorted((root / split).glob('shard_*.npz')):
            relative = str(path.relative_to(root)).replace('\\', '/')
            spec = expected[relative]
            require(path.stat().st_size == spec['bytes'], f'File size differs: {relative}')
            with np.load(path, allow_pickle=False) as archive:
                # Materialize every member: decompress/CRC-check all arrays, including trajectories.
                z = {key: archive[key] for key in archive.files}
            owner = validate_shard(z, episodes, spec['episodes'], meta['quality_limits'])
            collect_histograms(z, owner, hist)
            counts['scene_counts'].update(SCENES[int(i)] for i in z['ep_template'])
            counts['object_count_counts'].update(str(int(n)) for n in np.diff(z['ep_dyn']))
            counts['shape_counts'].update(SHAPES[int(i)] for i in z['body_kind'][~z['body_static']])
            hinges += int(np.count_nonzero(np.diff(z['ep_hinge'])))
            pins += int(np.count_nonzero(np.diff(z['ep_pin'])))
            episodes += len(z['ep_template'])
            checked.append(relative)
            print(f'{len(checked)}/{len(expected)} shards checked; {relative}', flush=True)
            del z
        stats = {'episodes': episodes, **{k: dict(v) for k, v in counts.items()},
                 'episodes_with_hinges': hinges, 'episodes_with_pins': pins}
        require(stats == meta['split_statistics'][split], f'Statistics disagree with metadata: {split}')
        require(episodes == meta['generated_counts'][split], f'Split count disagrees: {split}')
        per_split[split] = stats
    result = {
        'status': 'complete', 'source_metadata_sha256': hashlib.sha256(raw_meta).hexdigest(),
        'checked_shards': checked, 'split_statistics': per_split, 'histograms': hist.result(),
        'elapsed_seconds': time.perf_counter() - started,
        'notes': ['All arrays were read with allow_pickle=False; one shard is retained at a time.',
                  'Checks cover stored schema, indices, finite trajectories, initial poses, bounds, saved QA, and metadata counts.',
                  'No physics was rerun; particle-anchor membership and engine QA were not recomputed.',
                  'Shapes/materials use stored float32 values. Constructor poses use optional float64 inputs where present.',
                  'Geometric and kinematic derived quantities can differ slightly from original draws due to float32 rounding.',
                  'Box-lever histograms include both pinned-lever branches; the 70% special-branch flag is not stored.',
                  'Histogram underflow/overflow are preserved, not silently clipped. Empty categories are omitted.'],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as file:
        json.dump(result, file, indent=2, allow_nan=False)
    print(f'PASS: {len(checked)} shards; statistics saved to {output}', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    collect(args.root, args.output)


if __name__ == '__main__':
    main()
