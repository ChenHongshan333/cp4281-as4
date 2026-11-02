"""Audit particle geometry, positive masses, and attachment indices."""

from rigid_sim.paths import MATPLOTLIB_DIR, OUTPUTS_DIR

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path

os.environ['MPLCONFIGDIR'] = str(MATPLOTLIB_DIR)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
import numpy as np

from rigid_sim.parameters import Geometry, KINDS, add_sampled_body, box_geometry, sample_object
from rigid_sim.particles import (ParticleSet, canonical_geometry, particle_positions,
                       particleize, uniform_inertia)
from rigid_sim.physical_system import PhysicalScene
from rigid_sim.scene_templates import SCENE_TYPES, generate_scene, rotate


def draw_particles(ax, shape, particles, pose=(0, 0, 0)):
    shape = canonical_geometry(shape)
    centre = np.asarray(pose[:2])
    points = rotate(particles.positions, pose[2]) + centre
    if shape.kind == 'circle':
        outline = Circle(centre, shape.radius, fill=False, edgecolor='#555555')
    else:
        outline = Polygon(rotate(shape.vertices, pose[2]) + centre, fill=False, edgecolor='#555555')
    ax.add_patch(outline)
    n = particles.boundary_count
    sizes = 8 + 24 * particles.masses / particles.masses.mean()
    ax.scatter(*points[:n].T, s=sizes[:n], color='#3282c6', label='Boundary', zorder=2)
    ax.scatter(*points[n:].T, s=sizes[n:], color='#e6a23c', label='Interior', zorder=2)
    ax.plot(*centre, marker='+', color='black', markersize=9, zorder=3)
    ax.set(aspect='equal', xlabel='x (m)', ylabel='y (m)')
    return points


def save_examples(output):
    shapes = [Geometry('circle', radius=0.45), box_geometry(0.5, 0.5),
              Geometry('triangle', vertices=np.array([[-0.3, -0.2], [0.3, -0.2], [0, 0.4]]))]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5), layout='constrained')
    arrays, summaries = {}, {}
    for ax, shape in zip(axes, shapes):
        particles = particleize(shape, 1)
        draw_particles(ax, shape, particles)
        ax.set_title(f'{shape.kind}: {len(particles.positions)} particles\n'
                     f'{particles.boundary_count} boundary; h={particles.interior_spacing*100:.1f} cm')
        ax.margins(0.12)
        arrays[f'{shape.kind}_positions'] = particles.positions
        arrays[f'{shape.kind}_masses'] = particles.masses
        summaries[shape.kind] = {'particles': len(particles.positions), 'boundary': particles.boundary_count,
                                 'spacing_m': particles.interior_spacing,
                                 'errors': particles.errors(1, uniform_inertia(shape, 1))}
    fig.suptitle('Blue: boundary; orange: interior; dot size indicates mass; + marks the centre', fontsize=11)
    fig.savefig(output / 'particle_examples.png', dpi=150)
    plt.close(fig)
    np.savez_compressed(output / 'particle_examples.npz', **arrays)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5), layout='constrained')
    for ax, kind in zip(axes, ['chain', 'pinned']):
        generated = generate_scene(kind)
        scene, data = generated.scene, generated.particle_data
        visible = list(data.dynamic) if kind == 'chain' else [int(data.dynamic[0])]
        by_body = dict(zip(data.dynamic, data.sets))
        all_points = []
        for body_index in visible:
            body = scene.bodies[body_index]
            points = draw_particles(ax, Geometry(body.kind, body.radius, body.vertices),
                                    by_body[body_index], body.pose())
            all_points.append(points)
            ax.text(*points.mean(axis=0), f'b{body_index}', fontsize=9, ha='center', color='#70391b')
        for i, (bodies, indices) in enumerate(zip(data.hinge_body, data.hinge_particle)):
            body_index = int(bodies[0])
            if any(b not in visible for b in bodies):
                continue
            pose = scene.bodies[body_index].pose()
            point = rotate(by_body[body_index].positions[indices[0]], pose[2]) + pose[:2]
            ax.plot(*point, marker='o', markerfacecolor='white', markeredgecolor='red', markersize=9, zorder=4)
            ax.annotate(f'H{i}: b{bodies[0]}/p{indices[0]} ↔ b{bodies[1]}/p{indices[1]}', point,
                        xytext=(15, 10), textcoords='offset points', fontsize=8, color='darkred')
        for body_index, particle in zip(data.pin_body, data.pin_particle):
            point = scene.pins[0].local_b
            ax.plot(*point, marker='^', color='black', markersize=10, zorder=4)
            ax.annotate(f'pin: b{body_index}/p{particle}', point, xytext=(10, 15),
                        textcoords='offset points', fontsize=8)
        points = np.concatenate(all_points)
        low, high = points.min(axis=0), points.max(axis=0)
        padding = max(float((high - low).max()) * 0.25, 0.15)
        ax.set(xlim=(low[0] - padding, high[0] + padding), ylim=(low[1] - padding, high[1] + padding),
               title=f'{kind}: particle-indexed attachments')
    fig.savefig(output / 'attachment_indices.png', dpi=150)
    plt.close(fig)
    return summaries


def save_distributions(rows, output):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout='constrained')
    for kind in KINDS:
        axes[0, 0].hist([r['particles'] for r in rows if r['kind'] == kind],
                         bins=np.arange(0, 270, 10), histtype='step', label=kind)
    axes[0, 0].set(title='Particle counts', xlabel='Particles', ylabel='Objects')
    axes[0, 0].axvline(256, color='red', linestyle='--')
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].hist([r['spacing_m'] * 100 for r in rows], bins=25)
    axes[0, 1].set(title='Interior spacing', xlabel='Spacing (cm)', ylabel='Objects')
    axes[0, 2].hist(np.log10([r['minimum_mass_fraction'] for r in rows]), bins=30)
    axes[0, 2].set(title='Smallest particle mass / body mass', xlabel='log10 fraction', ylabel='Objects')
    for ax, key, title in zip(axes[1], ['mass_relative', 'centroid_relative', 'inertia_relative'],
                             ['Mass relative error', 'Centroid error / body radius', 'Inertia relative error']):
        for prefix, label in [('', 'float64'), ('float32_', 'float32')]:
            ax.hist(np.log10(np.maximum([r[prefix + key] for r in rows], 1e-18)),
                    bins=np.linspace(-18, -5, 40), histtype='step', label=label)
        ax.axvline(-6, color='red', linestyle='--', label='1e-6 limit')
        ax.set(title=title, xlabel='log10 error', ylabel='Objects')
        ax.legend(fontsize=8)
    fig.savefig(output / 'particle_statistics.png', dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=int, default=3000)
    parser.add_argument('--per-type', type=int, default=20, help='Scenes per template for attachment indexing.')
    parser.add_argument('--seed', type=int, default=4281)
    parser.add_argument('--output', type=Path, default=OUTPUTS_DIR / 'section_1_4')
    args = parser.parse_args()
    if min(args.samples, args.per_type) < 1:
        parser.error('Sample counts must be positive.')
    args.output.mkdir(parents=True, exist_ok=True)
    rng, rows = np.random.default_rng(args.seed), []
    for i in range(args.samples):
        spec = sample_object(rng, KINDS[i % 3])
        scene = PhysicalScene()
        body = add_sampled_body(scene, 'sample', spec, (0, 2))
        shape = Geometry(body.kind, body.radius, body.vertices)
        mass, inertia = body.handle.mass, body.handle.rotational_inertia()
        particles = particleize(shape, mass, inertia)
        errors = particles.errors(mass, inertia)
        low_precision = ParticleSet(particles.positions.astype(np.float32), particles.masses.astype(np.float32),
                                    particles.boundary_count, particles.interior_spacing)
        low_errors = low_precision.errors(mass, inertia)
        keys = ('mass_relative', 'centroid_relative', 'inertia_relative')
        assert max(errors[k] for k in keys) < 1e-6 and max(low_errors[k] for k in keys) < 1e-6
        assert np.all(particles.masses > 0) and len(particles.positions) <= 256
        stored_shape = Geometry(shape.kind, float(np.float32(shape.radius)), shape.vertices.astype(np.float32))
        np.testing.assert_array_equal(particles.positions, particle_positions(stored_shape)[0])
        rows.append({'kind': body.kind, 'particles': len(particles.positions), 'boundary': particles.boundary_count,
                     'spacing_m': particles.interior_spacing, 'mass_kg': mass, 'inertia_kg_m2': inertia,
                     'minimum_mass_fraction': float(particles.masses.min() / mass), **errors,
                     **{'float32_' + key: value for key, value in low_errors.items()}})
        if (i + 1) % 500 == 0:
            print(f'PASS {i+1}/{args.samples} objects: positive masses and conserved moments', flush=True)
    attachments = Counter()
    for kind in SCENE_TYPES:
        for index in range(args.per_type):
            generated = generate_scene(kind, seed=args.seed, index=index)
            data = generated.particle_data
            lookup = dict(zip(data.dynamic, data.sets))
            for bodies, indices, points in zip(data.hinge_body, data.hinge_particle, data.hinge_local):
                for body, particle, point in zip(bodies, indices, points):
                    assert particle < lookup[body].boundary_count
                    np.testing.assert_array_equal(lookup[body].positions[particle], point)
            for body, particle, point in zip(data.pin_body, data.pin_particle, data.pin_local):
                np.testing.assert_array_equal(lookup[body].positions[particle], point)
            attachments.update(scenes=1, dynamic_objects=len(data.sets), hinges=len(data.hinge_body), pins=len(data.pin_body))
        print(f'PASS {kind}: {args.per_type} particle-indexed scenes', flush=True)
    summary = {
        'seed': args.seed, 'objects': args.samples, 'kind_counts': dict(Counter(r['kind'] for r in rows)),
        'particle_count_range': [min(r['particles'] for r in rows), max(r['particles'] for r in rows)],
        'boundary_count_range': [min(r['boundary'] for r in rows), max(r['boundary'] for r in rows)],
        'spacing_range_m': [min(r['spacing_m'] for r in rows), max(r['spacing_m'] for r in rows)],
        'enlarged_grid_percent': 100 * sum(r['spacing_m'] > 0.05 for r in rows) / len(rows),
        'minimum_mass_fraction': min(r['minimum_mass_fraction'] for r in rows),
        'maximum_errors': {k: max(r[k] for r in rows) for k in keys + ('centroid_absolute_m',)},
        'maximum_float32_errors': {k: max(r['float32_' + k] for r in rows) for k in keys + ('centroid_absolute_m',)},
        'attachment_audit': dict(attachments), 'examples': save_examples(args.output),
        'enlargement_convention': 'First fitting spacing in 1 mm increments starting at 50 mm.',
    }
    with (args.output / 'objects.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    save_distributions(rows, args.output)
    print('Artifacts:', args.output.resolve(), flush=True)


if __name__ == '__main__':
    main()
