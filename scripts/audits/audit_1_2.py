"""Audit section 1.2 sampling; these parameter groups are not simulated episodes."""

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
import numpy as np

from rigid_sim.parameters import KINDS, MIN_AREA, MIN_THICKNESS, sample_objects


def check_object(obj):
    shape = obj.geometry
    assert shape.area >= MIN_AREA and shape.thickness >= MIN_THICKNESS
    assert 0.5 <= obj.density <= 4
    assert 0.1 <= obj.friction <= 1 and 0 <= obj.restitution <= 0.6
    if shape.kind == 'circle':
        assert 0.1 <= shape.radius <= 0.5
    else:
        assert np.allclose(shape.vertices.mean(axis=0), 0, atol=1e-12)
        if shape.kind == 'box':
            half = np.ptp(shape.vertices, axis=0) / 2
            assert np.all((half >= 0.1) & (half <= 0.5))
            assert half.max() / half.min() <= 4
        else:
            assert 0.18 <= shape.circumradius <= 0.6
            assert shape.min_angle_degrees >= 20


def values(rows, key):
    return np.array([row[key] for row in rows if row[key] is not None], dtype=float)


def describe(array):
    return {'min': float(np.min(array)), 'p01': float(np.quantile(array, 0.01)),
            'p99': float(np.quantile(array, 0.99)), 'max': float(np.max(array))}


def plot_histograms(rows, scene_counts, surfaces, ratios, output):
    fig, axes = plt.subplots(4, 3, figsize=(12, 12), layout='constrained')
    axes = axes.flat
    counts = Counter(row['kind'] for row in rows)
    axes[0].bar(KINDS, [counts[k] for k in KINDS])
    axes[0].set(title='Accepted shape kinds', ylabel='Objects')
    counts = Counter(scene_counts)
    axes[1].bar(range(1, 5), [counts[n] for n in range(1, 5)])
    axes[1].set(title='Generic audit object count', xticks=range(1, 5), ylabel='Groups')

    def hist(index, key, title, limits=None, log=False):
        array = values(rows, key)
        bins = np.geomspace(*limits, 31) if log else np.linspace(*limits, 31) if limits else 30
        axes[index].hist(array, bins=bins, edgecolor='white', linewidth=0.3)
        axes[index].set(title=title, ylabel='Objects')
        if log:
            axes[index].set_xscale('log')

    hist(2, 'circle_radius_m', 'Circle radius (m, log bins)', (0.1, 0.5), True)
    for key, label in [('box_hx_m', 'hx'), ('box_hy_m', 'hy')]:
        axes[3].hist(values(rows, key), bins=np.geomspace(0.1, 0.5, 31), alpha=0.5, label=label)
    axes[3].set(title='Box half-extents (m, log bins)', xscale='log', ylabel='Objects')
    axes[3].legend()
    hist(4, 'triangle_circumradius_m', 'Accepted triangle radius (m, log bins)', (0.18, 0.6), True)
    hist(5, 'triangle_min_angle_deg', 'Triangle minimum angle (degrees)', (20, 60))
    hist(6, 'thickness_m', 'Minimum thickness (m)')
    axes[6].axvline(0.2, color='red', linestyle='--')
    hist(7, 'area_m2', 'Area (m²)')
    axes[7].axvline(MIN_AREA, color='red', linestyle='--')
    for key, label in [('sampled_density', 'Before correction'), ('density', 'After correction')]:
        axes[8].hist(values(rows, key), bins=np.geomspace(0.5, 4, 31), alpha=0.5, label=label)
    axes[8].set(title='Density (kg/m², log bins)', xscale='log', ylabel='Objects')
    axes[8].legend(fontsize=8)
    axes[9].hist(values(rows, 'friction'), bins=np.linspace(0.1, 1, 31),
                 density=True, alpha=0.5, label='Objects')
    axes[9].hist(surfaces, bins=np.linspace(0.3, 1, 31), density=True, alpha=0.5, label='Arena')
    axes[9].set(title='Friction', ylabel='Probability density')
    axes[9].legend()
    hist(10, 'restitution', 'Restitution (includes 30% zero mixture)', (0, 0.6))
    axes[11].hist(ratios, bins=np.linspace(1, 50, 31))
    axes[11].set(title='Heaviest / lightest mass', ylabel='Groups')
    fig.suptitle('Section 1.2 parameter audit: accepted samples after shape rejection', fontsize=13)
    fig.savefig(output / 'parameter_histograms.png', dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenes', type=int, default=5000, help='Number of parameter groups; no simulation.')
    parser.add_argument('--seed', type=int, default=4281)
    parser.add_argument('--output', type=Path, default=OUTPUTS_DIR / 'section_1_2')
    args = parser.parse_args()
    if args.scenes < 1:
        parser.error('--scenes must be positive')
    rng, stats = np.random.default_rng(args.seed), Counter()
    rows, counts, ratios, surfaces = [], [], [], []
    for scene_index in range(args.scenes):
        surface = float(rng.uniform(0.3, 1))
        objects = sample_objects(rng, stats=stats)
        masses = [obj.mass for obj in objects]
        ratio = max(masses) / min(masses)
        assert ratio <= 50
        ratios.append(ratio)
        counts.append(len(objects))
        surfaces.append(surface)
        for obj in objects:
            check_object(obj)
            shape = obj.geometry
            half = np.ptp(shape.vertices, axis=0) / 2 if shape.kind == 'box' else (None, None)
            rows.append({
                'group': scene_index, 'count': len(objects), 'kind': shape.kind,
                'circle_radius_m': shape.radius if shape.kind == 'circle' else None,
                'box_hx_m': half[0], 'box_hy_m': half[1],
                'triangle_circumradius_m': shape.circumradius if shape.kind == 'triangle' else None,
                'triangle_min_angle_deg': shape.min_angle_degrees if shape.kind == 'triangle' else None,
                'area_m2': shape.area, 'thickness_m': shape.thickness,
                'sampled_density': obj.sampled_density, 'density': obj.density,
                'friction': obj.friction, 'restitution': obj.restitution,
                'mass_kg': obj.mass, 'surface_friction': surface,
            })
    kind_counts, count_counts = Counter(row['kind'] for row in rows), Counter(counts)
    proposals = sum(stats[f'{kind}_proposals'] for kind in KINDS)
    rejections = {key.removeprefix('reject_'): value for key, value in stats.items() if key.startswith('reject_')}
    assert proposals - sum(rejections.values()) == len(rows)
    summary = {
        'seed': args.seed, 'parameter_groups': args.scenes, 'objects': len(rows),
        'kind_percent': {k: 100 * kind_counts[k] / len(rows) for k in KINDS},
        'object_count_percent': {str(n): 100 * count_counts[n] / args.scenes for n in range(1, 5)},
        'zero_restitution_percent': float(100 * np.mean(values(rows, 'restitution') == 0)),
        'maximum_mass_ratio': max(ratios),
        'density_adjustments': stats['density_adjustments'],
        'groups_adjusted_percent': 100 * stats['scenes_with_density_adjustments'] / args.scenes,
        'shape_proposals': proposals, 'shape_rejections_by_first_reason': rejections,
        'shape_rejection_percent': 100 * sum(rejections.values()) / proposals,
        'observed_ranges': {key: describe(values(rows, key)) for key in rows[0]
                            if key not in ('group', 'count', 'kind', 'surface_friction') and len(values(rows, key))},
        'surface_friction_range': describe(surfaces),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'samples.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    plot_histograms(rows, counts, surfaces, ratios, args.output)
    print(f'PASS: {args.scenes} parameter groups, {len(rows)} objects; all constraints satisfied.')
    print('Shape mix (%):', {k: round(v, 3) for k, v in summary['kind_percent'].items()})
    print('Zero restitution (%):', round(summary['zero_restitution_percent'], 3))
    print('Maximum mass ratio:', round(max(ratios), 6))
    print('Artifacts:', args.output.resolve())


if __name__ == '__main__':
    main()
