"""Build the English Markdown draft and PNG figures from formal-dataset statistics.

Uses existing NumPy/Matplotlib only. Does not create PDFs or read trajectories.
"""

from rigid_sim.paths import MATPLOTLIB_DIR, OUTPUTS_DIR, PART1_REPORT_DIR

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

os.environ['MPLCONFIGDIR'] = str(MATPLOTLIB_DIR)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

from scripts.reporting.report_statistics import SCENES, summarize


def check_sources(meta_path, histogram_path):
    raw = Path(meta_path).read_bytes()
    meta = json.loads(raw)
    audit = json.loads(Path(histogram_path).read_text(encoding='utf-8'))
    if (audit['status'] != 'complete' or
            audit['source_metadata_sha256'] != hashlib.sha256(raw).hexdigest() or
            audit['split_statistics'] != meta['split_statistics'] or
            set(audit['checked_shards']) != {s['path'] for s in meta['shards']}):
        raise ValueError('Histogram audit does not match the completed metadata.')
    for name, h in audit['histograms'].items():
        if (len(h['edges']) != len(h['counts']) + 1 or
                sum(h['counts']) + h['underflow'] + h['overflow'] != h['n']):
            raise ValueError(f'Histogram accounting disagrees: {name}')
    return meta, audit, summarize(meta)


def panel(ax, histograms, series, title, xlabel, *, log=False):
    colors = plt.get_cmap('tab10').colors
    for i, (key, label) in enumerate(series):
        h = histograms[key]
        ax.stairs(100 * np.array(h['counts']) / h['n'], h['edges'],
                  label=label, color=colors[i], linewidth=1.15)
    ax.set(title=title, xlabel=xlabel, ylabel='% per bin')
    ax.grid(axis='y', alpha=.2, linewidth=.5)
    ax.set_ylim(bottom=0)
    if log:
        ax.set_xscale('log')
        ticks = [.5, 1, 2, 4] if series[0][0] == 'density' else [.2, .3, .4, .6] if series[0][0] == 'triangle_circumradius_m' else [.1, .2, .3, .5]
        ax.set_xticks(ticks, [f'{value:g}' for value in ticks])
        ax.xaxis.set_minor_formatter(NullFormatter())
    if len(series) > 1:
        ax.legend(fontsize=6.5, frameon=False)


def figures(histograms, output):
    with plt.rc_context({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
                         'xtick.labelsize': 7, 'ytick.labelsize': 7}):
        fig, axes = plt.subplots(3, 3, figsize=(10.5, 7.8), layout='constrained')
        specs = [
            ([('circle_radius_m', 'circles')], 'Circle radius', 'm', True),
            ([('box_hx_m', 'hx'), ('box_hy_m', 'hy')], 'Box half-extents (all box roles)', 'm', True),
            ([('triangle_circumradius_m', 'triangles')], 'Triangle circumradius', 'm', True),
            ([('density', 'final density')], 'Density after mass-ratio correction', 'kg/m²', True),
            ([('friction', 'dynamic objects'), ('surface_friction', 'arena')], 'Friction', 'coefficient', False),
            ([('restitution', 'dynamic objects')], 'Restitution (zero spike included)', 'coefficient', False),
            ([('triangle_min_angle_deg', 'triangles')], 'Triangle minimum angle', 'degrees', False),
            ([('triangle_thickness_m', 'triangles')], 'Triangle minimum thickness', 'm', False),
            ([('mass_ratio', 'episodes')], 'Heaviest / lightest dynamic mass', 'ratio', False),
        ]
        for ax, (series, title, xlabel, log) in zip(axes.flat, specs):
            panel(ax, histograms, series, title, xlabel, log=log)
        fig.suptitle('Formal dataset: shapes, materials and constraints', fontsize=12)
        fig.savefig(output / 'parameters_shapes_materials.png', dpi=180)
        plt.close(fig)

        fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.6), layout='constrained')
        for ax, key, title, xlabel in zip(axes.flat,
                ('x_m', 'y_m', 'angle_rad', 'vx_m_s', 'vy_m_s', 'spin_rad_s'),
                ('Initial centre x', 'Initial centre y', 'Initial constructor angle', 'Initial vx', 'Initial vy', 'Initial spin'),
                ('m', 'm', 'rad', 'm/s', 'm/s', 'rad/s')):
            panel(ax, histograms, [(scene + '.' + key, scene) for scene in SCENES], title, xlabel)
            ax.get_legend().remove()
            if key in ('vx_m_s', 'vy_m_s'):
                ax.set_xlim(-10, 10)
            if key == 'y_m':
                ax.set_xlim(-.2, 6.205)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside lower center', ncol=7, fontsize=8, frameon=False)
        fig.suptitle('Formal dataset: initial states by template', fontsize=12)
        fig.savefig(output / 'parameters_initial_states.png', dpi=180)
        plt.close(fig)

        specs = [
            ([('stack.base_x_m', 'stack bases')], 'Stack base x', 'm'),
            ([('stack.tilt_rad', 'stacked bodies'), ('pinned.lever_angle_rad', 'pinned levers')], 'Initial tilt', 'rad'),
            ([('stack.offset_lower_width', 'stacked bodies')], 'Stack offset / lower width', 'fraction'),
            ([('chain.pin_x_m', 'chain pins')], 'Chain pin x', 'm'),
            ([('chain.pin_height_m', 'chain pins')], 'Chain pin height', 'm'),
            ([('chain.group_spin_rad_s', 'chain'), ('articulated.group_spin_rad_s', 'articulated')], 'Attached-group spin', 'rad/s'),
            ([('articulated.translation_vx_m_s', 'vx'), ('articulated.translation_vy_m_s', 'vy')], 'Articulated-group translation', 'm/s'),
            ([('pinned.lever_x_m', 'centre x'), ('pinned.lever_y_m', 'centre y')], 'Pinned lever centre', 'm'),
            ([('pinned.box_lever_length_m', 'both box-lever branches')], 'Pinned box-lever length', 'm'),
            ([('pinned.box_lever_aspect', 'both box-lever branches')], 'Pinned box-lever aspect ratio', 'ratio'),
            ([('pinned.drop_y_m', 'dropped free objects')], 'Pinned-scene drop height', 'm'),
            ([('ramp.length_m', 'ramps')], 'Ramp horizontal length', 'm'),
            ([('ramp.slope_deg', 'ramps')], 'Ramp slope', 'degrees'),
            ([('ramp.along_fraction', 'ramp objects')], 'Position along ramp face', 'fraction'),
            ([('ramp.initial_speed_m_s', 'ramp objects')], 'Ramp initial downhill speed', 'm/s'),
            ([('stack.projectile_speed_m_s', 'stack'), ('pinned.throw_speed_m_s', 'pinned'),
              ('collide.projectile_speed_m_s', 'collide projectile'), ('collide.head_on_speed_m_s', 'head-on')], 'Launch speed', 'm/s'),
            ([('projectile.elevation_rad', 'ballistically aimed projectiles')], 'Projectile elevation', 'rad'),
            ([('collide.meeting_time_s', 'head-on scenes')], 'Head-on meeting time', 's'),
            ([('collide.meeting_x_m', 'meeting x'), ('collide.meeting_y_m', 'meeting y')], 'Head-on meeting point', 'm'),
            ([('collide.head_on_vy_m_s', 'head-on objects')], 'Head-on initial vy', 'm/s'),
        ]
        for part in range(2):
            fig, axes = plt.subplots(5, 2, figsize=(10.5, 12), layout='constrained')
            for ax, (series, title, xlabel) in zip(axes.flat, specs[part * 10:(part + 1) * 10]):
                panel(ax, histograms, series, title, xlabel)
            fig.suptitle(f'Formal dataset: template parameters ({part + 1}/2)', fontsize=12)
            fig.savefig(output / f'parameters_templates_{part + 1}.png', dpi=180)
            plt.close(fig)


def coverage_tables(histograms, output):
    lines = ['# Formal parameter coverage', '',
             'Each row summarizes retained formal-dataset values. Ranges are observed extrema, not proposal limits.',
             'Geometric/kinematic reconstructions use stored values; small float32 differences are expected.', '',
             '| Parameter | Samples | Minimum | Maximum | Mean | Zero (%) | Outside bins |',
             '|---|---:|---:|---:|---:|---:|---:|']
    with (output / 'parameter_coverage.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['parameter', 'n', 'minimum', 'maximum', 'mean', 'zero_percent', 'underflow', 'overflow'])
        for key, h in histograms.items():
            zero = 100 * h['zeros'] / h['n']
            lines.append(f"| {key} | {h['n']:,} | {h['minimum']:.7g} | {h['maximum']:.7g} | {h['mean']:.7g} | {zero:.4f} | {h['underflow'] + h['overflow']} |")
            writer.writerow([key, h['n'], h['minimum'], h['maximum'], h['mean'], zero, h['underflow'], h['overflow']])
    (output / 'parameter_coverage.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def report_text(meta, audit, stats, image_directory):
    h = audit['histograms']
    scene_rows = []
    for scene in SCENES:
        values = [100 * meta['split_statistics'][s]['scene_counts'][scene] /
                  meta['split_statistics'][s]['episodes'] for s in ('train', 'val', 'test')]
        values.append(stats['scene_percentages'][scene]['percent'])
        scene_rows.append('| ' + scene + ' | ' + ' | '.join(f'{v:.3f}%' for v in values) + ' |')
    split_rows = []
    for split, label in [('train', 'Training'), ('val', 'Validation'), ('test', 'Test')]:
        count = meta['generated_counts'][split]
        shards = sum(s['path'].startswith(split + '/') for s in meta['shards'])
        split_rows.append(f'| {label} | {count:,} | {100 * count / stats["episodes"]:.0f}% | {shards} |')
    names = {'invalid': 'Non-finite values', 'hinge_gap': 'Hinge gap', 'pin_drift': 'Pin drift',
             'penetration': 'Penetration', 'speed': 'Speed', 'bounds': 'Bounds'}
    qa_rows = [f"| {names[reason]} | {r['primary_count']:,} | {r['primary_percent_all_attempts']:.5f}% | {r['triggered_count']:,} |"
               for reason, r in stats['qa_reasons'].items()]
    qa_max_rows = []
    for name, label, scale, unit in [('max_hinge_gap', 'Hinge gap', 1000, 'mm'),
                                     ('max_pin_drift', 'Pin drift', 1000, 'mm'),
                                     ('max_penetration', 'Penetration', 1000, 'mm'),
                                     ('max_speed', 'Speed', 1, 'm/s')]:
        qa_max_rows.append(f"| {label} | {scale * h['qa.' + name]['maximum']:.3f} {unit} |")
    range_rows = []
    for name, label, unit in [('circle_radius_m', 'Circle radius', 'm'),
                              ('triangle_circumradius_m', 'Triangle circumradius', 'm'),
                              ('density', 'Density', 'kg/m²')]:
        range_rows.append(f"| {label} | {h[name]['minimum']:.6f} {unit} | {h[name]['maximum']:.6f} {unit} |")
    replacements = {
        'SPLIT_ROWS': '\n'.join(split_rows), 'SCENE_ROWS': '\n'.join(scene_rows),
        'OBJECT_SHARES': ' | '.join(f"{stats['object_count_percentages'][str(n)]['percent']:.3f}%" for n in (1, 2, 3, 4)),
        'SHAPE_SHARES': ' | '.join(f"{stats['shape_percentages'][s]['percent']:.4f}%" for s in ('circle', 'box', 'triangle')),
        'QA_ROWS': '\n'.join(qa_rows), 'QA_MAX_ROWS': '\n'.join(qa_max_rows),
        'REST_MEAN': f"{100 * h['qa.rest_frac']['mean']:.3f}",
        'RANGE_ROWS': '\n'.join(range_rows),
        'ZERO_RESTITUTION': f"{100 * h['restitution']['zeros'] / h['restitution']['n']:.3f}",
        'MAX_MASS_RATIO': f"{h['mass_ratio']['maximum']:.5f}",
        'IMAGE_DIR': image_directory, 'HISTOGRAM_COUNT': str(len(h)),
        'OUTSIDE_COUNT': str(sum(v['underflow'] + v['overflow'] for v in h.values())),
    }
    text = (PART1_REPORT_DIR / 'template.md').read_text(encoding='utf-8')
    for name, value in replacements.items():
        text = text.replace('@@' + name + '@@', value)
    if '@@' in text:
        raise ValueError('Report template has an unresolved placeholder.')
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--meta', type=Path, default=OUTPUTS_DIR / 'section_1_8/cluster_meta.json')
    parser.add_argument('--histograms', type=Path, default=OUTPUTS_DIR / 'section_1_8/cluster_histograms.json')
    parser.add_argument('--output', type=Path, default=OUTPUTS_DIR / 'section_1_8')
    parser.add_argument('--report', type=Path, default=PART1_REPORT_DIR / 'report.md')
    args = parser.parse_args()
    meta, audit, stats = check_sources(args.meta, args.histograms)
    args.output.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    figures(audit['histograms'], args.output)
    coverage_tables(audit['histograms'], args.output)
    image_directory = os.path.relpath(args.output.resolve(), args.report.resolve().parent).replace('\\', '/')
    args.report.write_text(report_text(meta, audit, stats, image_directory), encoding='utf-8')
    print(f'PASS: {len(audit["checked_shards"])} formal shards; Markdown draft and four PNG figures created.')
    print(args.report.resolve())


if __name__ == '__main__':
    main()
