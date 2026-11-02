"""Audit seven templates and save reproducible examples; not final dataset shards."""

from rigid_sim.paths import OUTPUTS_DIR

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from rigid_sim.physical_system import record
from scripts.audits.preview_1_3 import save_preview, plt
from rigid_sim.scene_templates import SCENE_TYPES, extents, generate_scene
from rigid_sim.initial_state_checks import check_initial_conditions


def preferred_preview(generated):
    plan = generated.plan
    n = len(plan.objects)
    if plan.scene_type == 'stack':
        return plan.settings['projectile']
    if plan.scene_type == 'pinned':
        return n >= 3 and plan.settings['long_lever']
    if plan.scene_type == 'ramp':
        return n >= 2
    if plan.scene_type == 'collide':
        return n >= 3 and plan.settings['mode'] == 'head_on'
    return n >= 3


def initial_metadata(generated):
    plan = generated.plan
    particles = generated.particle_data
    return {
        'scene_type': plan.scene_type, 'seed': generated.seed, 'split': generated.split,
        'index': generated.index, 'attempt': generated.attempt,
        'surface_friction': plan.surface_friction, 'settings': plan.settings,
        'initial_poses': [body.pose().tolist() for body in generated.scene.dynamic],
        'velocities': plan.velocities, 'spins': plan.spins,
        'objects': [{'kind': obj.geometry.kind, 'radius': obj.geometry.radius,
                     'vertices': obj.geometry.vertices.tolist(), 'density': obj.density,
                     'friction': obj.friction, 'restitution': obj.restitution} for obj in plan.objects],
        'hinges': plan.hinges, 'pin': plan.pin,
        'dynamic': particles.dynamic.tolist(),
        'hinge_body': particles.hinge_body.tolist(), 'hinge_particle': particles.hinge_particle.tolist(),
        'pin_body': particles.pin_body.tolist(), 'pin_particle': particles.pin_particle.tolist(),
        'ramp': None if plan.ramp is None else {'position': plan.ramp.position,
                                               'vertices': plan.ramp.geometry.vertices.tolist()},
    }


def percentages(counter, total):
    return {str(key): round(100 * value / total, 6) for key, value in counter.items()}


def distributions(rows, split_counts, output):
    fig, axes = plt.subplots(4, 4, figsize=(16, 13), layout='constrained')
    # Preserve the original nine panels, then add template-specific parameters.
    axlist = list(axes.flat)
    axes = np.array(axlist[:9]).reshape(3, 3)
    x = np.arange(7)
    for j, (split, counts) in enumerate(split_counts.items()):
        total = sum(counts.values())
        axes[0, 0].bar(x + (j - 1) * 0.25, [100 * counts[k] / total for k in SCENE_TYPES], width=0.25, label=split)
    axes[0, 0].set(xticks=x, xticklabels=SCENE_TYPES, ylabel='Percent', title='Random template selection by split')
    axes[0, 0].tick_params(axis='x', labelrotation=45)
    axes[0, 0].legend(fontsize=8)
    for n in range(1, 5):
        counts = [len({r['index'] for r in rows if r['scene_type'] == k and r['count'] == n}) for k in SCENE_TYPES]
        axes[0, 1].bar(x + (n - 2.5) * 0.18, counts, width=0.18, label=str(n))
    axes[0, 1].set(xticks=x, xticklabels=SCENE_TYPES, title='Object counts by template', ylabel='Initial states')
    axes[0, 1].tick_params(axis='x', labelrotation=45)
    axes[0, 1].legend(title='Objects', fontsize=7)
    for ax, key, title in [(axes[0, 2], 'x', 'Initial centre x (m)'),
                            (axes[1, 0], 'y', 'Initial centre y (m)'),
                            (axes[1, 1], 'vx', 'Initial vx (m/s)'),
                            (axes[1, 2], 'vy', 'Initial vy (m/s)'),
                            (axes[2, 0], 'spin', 'Initial spin (rad/s)')]:
        for kind in SCENE_TYPES:
            ax.hist([r[key] for r in rows if r['scene_type'] == kind], bins=25, histtype='step', label=kind)
        ax.set(title=title, ylabel='Objects')
    axes[0, 2].legend(fontsize=6)
    ramps = {r['index']: r for r in rows if r['scene_type'] == 'ramp'}
    for ax, key, title in [(axes[2, 1], 'ramp_length', 'Ramp length (m)'),
                            (axes[2, 2], 'ramp_slope', 'Ramp slope (degrees)')]:
        ax.hist([r[key] for r in ramps.values()], bins=15)
        ax.set(title=title, ylabel='Ramps')
    extra = [('lever_length', 'Special lever length (m)'),
             ('lever_aspect', 'Special lever aspect ratio'),
             ('stack_tilt', 'Stack tilt (rad)'),
             ('stack_offset', 'Stack offset / lower width'),
             ('launch_speed', 'Projectile speed (m/s)'),
             ('chain_pin_height', 'Chain pin height (m)'),
             ('group_spin', 'Attached-group initial spin (rad/s)')]
    for ax, (key, title) in zip(axlist[9:], extra):
        ax.hist([r[key] for r in rows if r[key] is not None], bins=20)
        ax.set(title=title, ylabel='Samples')
    fig.savefig(output / 'scene_distributions.png', dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=4281)
    parser.add_argument('--per-type', type=int, default=50)
    parser.add_argument('--split-size', type=int, default=140)
    parser.add_argument('--rollouts-per-type', type=int, default=5)
    parser.add_argument('--gif', action='store_true')
    parser.add_argument('--output', type=Path, default=OUTPUTS_DIR / 'section_1_3')
    args = parser.parse_args()
    if min(args.per_type, args.split_size, args.rollouts_per_type) < 1:
        parser.error('Sample counts must be positive.')
    args.output.mkdir(parents=True, exist_ok=True)
    rows, previews, summary = [], {}, {'seed': args.seed, 'per_type': {}, 'random_split_percent': {}}
    split_counts = {}
    for kind in SCENE_TYPES:
        counts, shapes, variants = Counter(), Counter(), Counter()
        attempts, rollouts, max_hinge, max_pin, gap_exceedances = 0, 0, 0.0, 0.0, 0
        with_hinges, with_pins = 0, 0
        for index in range(args.per_type):
            generated = generate_scene(kind, seed=args.seed, index=index)
            check_initial_conditions(generated)
            plan = generated.plan
            n = len(plan.objects)
            counts[n] += 1
            shapes.update(obj.geometry.kind for obj in plan.objects)
            attempts += generated.attempt + 1
            with_hinges += int(bool(plan.hinges))
            with_pins += int(plan.pin is not None)
            if kind == 'stack' and n >= 3:
                variants['eligible_stacks'] += 1
                variants['projectile_stacks'] += int(plan.settings['projectile'])
            if kind == 'pinned':
                variants['long_levers'] += int(plan.settings['long_lever'])
                variants.update(plan.settings['free_object_modes'])
            if kind == 'ramp':
                variants['sliding_objects'] += sum(plan.settings['sliding'])
            if kind == 'collide':
                variants[plan.settings['mode']] += 1
            n_stack = n - int(plan.settings.get('projectile', False))
            for i, (spec, placed, velocity, spin) in enumerate(zip(plan.objects, plan.placements, plan.velocities, plan.spins)):
                special_lever = kind == 'pinned' and i == 0 and plan.settings['long_lever']
                dimensions = np.ptp(spec.geometry.vertices, axis=0) if special_lever else None
                offset = None
                if kind == 'stack' and 0 < i < n_stack:
                    low, high = extents(plan.placements[i - 1])
                    offset = (placed.position[0] - plan.placements[i - 1].position[0]) / (high[0] - low[0])
                projectile = (kind == 'stack' and plan.settings['projectile'] and i == n - 1
                              or kind == 'collide' and plan.settings['mode'] == 'projectile' and i == n - 1
                              or kind == 'pinned' and i > 0 and plan.settings['free_object_modes'][i - 1] == 'throw')
                rows.append({'scene_type': kind, 'index': index, 'attempt': generated.attempt, 'count': n,
                             'kind': spec.geometry.kind, 'x': placed.position[0], 'y': placed.position[1],
                             'angle': placed.angle, 'vx': velocity[0], 'vy': velocity[1], 'spin': spin,
                             'ramp_length': plan.settings.get('length_m'), 'ramp_slope': plan.settings.get('slope_degrees'),
                             'lever_length': dimensions.max() if special_lever else None,
                             'lever_aspect': dimensions.max() / dimensions.min() if special_lever else None,
                             'stack_tilt': placed.angle if kind == 'stack' and i < n_stack else None,
                             'stack_offset': offset,
                             'launch_speed': float(np.linalg.norm(velocity)) if projectile else None,
                             'chain_pin_height': plan.settings['pin_height_m'] if kind == 'chain' and i == 0 else None,
                             'group_spin': plan.settings['group_spin'] if kind in ('chain', 'articulated') and i == 0 else None})
            preview = kind not in previews and preferred_preview(generated)
            if index < args.rollouts_per_type or preview:
                metadata = initial_metadata(generated)
                before = np.array([body.pose() for body in generated.scene.bodies if body.static])
                data = record(generated.scene)
                after = np.array([body.pose() for body in generated.scene.bodies if body.static])
                assert np.isfinite(data['traj']).all() and np.array_equal(before, after)
                rollouts += 1
                max_hinge = max(max_hinge, float(data['hinge_gap'].max()))
                max_pin = max(max_pin, float(data['pin_drift'].max()))
                gap_exceedances += int(data['hinge_gap'].max() > 0.02 or data['pin_drift'].max() > 0.02)
                if preview:
                    previews[kind] = (generated, data)
                    (args.output / f'{kind}_initial.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
                    np.savez_compressed(args.output / f'{kind}.npz', **data)
        if kind not in previews:
            raise RuntimeError(f'No representative {kind} preview; increase --per-type.')
        summary['per_type'][kind] = {
            'initial_states': args.per_type, 'object_count_percent': percentages(counts, args.per_type),
            'kind_percent': percentages(shapes, sum(shapes.values())),
            'hinge_percent': 100 * with_hinges / args.per_type, 'pin_percent': 100 * with_pins / args.per_type,
            'layout_attempts': attempts, 'variants': dict(variants), 'rollouts': rollouts,
            'max_hinge_gap_m': max_hinge, 'max_pin_drift_m': max_pin,
            'rollouts_exceeding_2cm_gap': gap_exceedances,
            'preview_index': previews[kind][0].index, 'preview_attempt': previews[kind][0].attempt,
        }
        print(f'PASS {kind}: {args.per_type} initial states, {rollouts} finite 300-frame rollouts', flush=True)
    for split in ('train', 'val', 'test'):
        counts = Counter()
        for index in range(args.split_size):
            generated = generate_scene(seed=args.seed, split=split, index=index)
            check_initial_conditions(generated)
            counts[generated.plan.scene_type] += 1
        assert set(counts) == set(SCENE_TYPES)
        split_counts[split] = counts
        summary['random_split_percent'][split] = percentages(counts, args.split_size)
        print(f'PASS {split}: all seven types represented in {args.split_size} random initial states', flush=True)
    summary['scope'] = 'Initial-state audit and selected rollouts; full section 1.6 QA and final dataset splits are not implemented.'
    with (args.output / 'initial_parameters.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    distributions(rows, split_counts, args.output)
    save_preview(previews, args.output, args.gif)
    print('Artifacts:', args.output.resolve(), flush=True)


if __name__ == '__main__':
    main()
