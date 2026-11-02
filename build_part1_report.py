"""Build the English Markdown draft and PNG figures from formal-dataset statistics.

Uses existing NumPy/Matplotlib only. Does not create PDFs or read trajectories.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

os.environ['MPLCONFIGDIR'] = str(Path(__file__).resolve().parent / '.tmp' / 'matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

from report_statistics import SCENES, summarize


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
    zero = 100 * h['restitution']['zeros'] / h['restitution']['n']
    outside = sum(v['underflow'] + v['overflow'] for v in h.values())
    scene_rows = []
    for scene in SCENES:
        percentages = [100 * meta['split_statistics'][s]['scene_counts'][scene] /
                       meta['split_statistics'][s]['episodes'] for s in ('train', 'val', 'test')]
        percentages.append(stats['scene_percentages'][scene]['percent'])
        scene_rows.append('| ' + scene + ' | ' + ' | '.join(f'{v:.3f}%' for v in percentages) + ' |')
    scene_rows = '\n'.join(scene_rows)
    names = {'invalid': 'Non-finite values', 'hinge_gap': 'Hinge gap', 'pin_drift': 'Pin drift',
             'penetration': 'Penetration', 'speed': 'Speed', 'bounds': 'Bounds'}
    qa_rows = '\n'.join(f"| {names[reason]} | {r['primary_count']:,} | {r['primary_percent_all_attempts']:.5f}% | {r['triggered_count']:,} |"
                        for reason, r in stats['qa_reasons'].items())
    return f"""# Part 1 - Rigid-body data generation

## 1. Generator implementation

Each episode has one to four dynamic objects, a 12 x 1 m ground centred at (0, -0.5), and 1 x 8 m walls at (+/-4.5, 3.5). Ramp scenes add a static triangle. Each body has one convex shape centred at its centroid, with polygon vertices counter-clockwise. Exact geometric distances enforce 2 cm clearance, except between stacked neighbours (5 mm) and hinged neighbours (at most 0.1 mm penetration).

For each hinge, a child boundary normal faces the parent, then translation brings their boundary particles together; overlapping placements are rejected. Children attach to earlier dynamic bodies, forming a tree. Connected bodies still collide (`collideConnected = true`); revolute joints have no limits, motor or spring. Each scene has at most one pin, connecting a boundary or interior particle to a shapeless static anchor at the origin. Chains pin the root's highest boundary particle; levers pin their centroid. Attachments store particle indices in the order below.

Geometry is rounded to float32 before particle sampling. Circles have max(8, ceil(2*pi*r/0.05)) boundary points starting at +x; polygon edges have ceil(length/0.05) segments, including corners once. A centred 5 cm grid keeps interior points at least half a spacing from the outline. If the total exceeds 256, interior spacing increases in 1 mm steps; boundary points stay fixed. Order is boundary first, counter-clockwise from stored vertex 0 for polygons, then interior by y and x. Newton iterations fit positive softmax masses to Box2D mass M and inertia I: `sum(m_i)=M`, `sum(m_i*p_i)=0` and `sum(m_i*|p_i|^2)=I`. Errors are below 1e-6, relative to mass/inertia or normalized by the largest particle radius for centroid error.

Box2D v3.1 (pyb2d3 0.11.1) uses gravity (0, -10) m/s^2, zero damping and disabled sleeping. Contacts use stiffness 120 Hz, damping ratio 10 and push-out speed 3 m/s. Between 60 Hz samples, the engine takes eight 1/480 s steps with two substeps each. The 300 recorded centre-of-mass poses include frame 0 and end at 4.9833 s; angles are unwrapped at each engine step. Creation order is bodies with shapes, hinges, the static anchor, then pins, each in stored order.

RNG keys are (4281, split code, index, attempt), with train/val/test codes 0/1/2. Reserved attempt 2^32 - 1 selects each template with probability 1/7; retries keep that template. Shards store index, accepted attempt and constructor inputs; `meta.json` records seed and settings.

QA rejects any recorded frame with non-finite values, hinge gap or pin drift above 2 cm, speed above 20 m/s, or centre outside x [-4.2, 4.2], y [-0.2, 12] m. Every fourth frame also rejects penetration above 2 cm, including contacts with static bodies. Static-static arena overlaps are excluded. Failures stop at the first bad frame and retry with a new key. Accepted episodes store maximum gap, drift, penetration and speed, plus the fraction of frames when every dynamic body has speed < 0.02 m/s and absolute spin < 0.05 rad/s.

## 2. Dataset composition and quality

The dataset has 100,000 episodes: 90,000 train (90%), 5,000 val (5%) and 5,000 test (5%), stored in 90/5/5 compressed shards of 1,000 episodes. Generation took 4 h 10 min 57 s on one cluster CPU core; the directory occupied 478 MiB. Scene percentages use each column's accepted episodes as the denominator.

| Scene | Train | Val | Test | Overall |
|---|---:|---:|---:|---:|
{scene_rows}

Of the episodes, 11.997% have one object, 31.250% have two, 31.252% have three and 25.501% have four. Among 270,257 dynamic objects, 28.3112% are circles, 43.4620% boxes and 28.2268% triangles. Static bodies are excluded. Stack and lever overrides account for the higher box fraction. Episodes with hinges comprise 24.809%; those with pins comprise 28.388%. These groups overlap.

Of 101,878 attempts, 673 failed placement and 1,205 failed QA, giving 1.8434% total rejection. Among the 101,205 simulated attempts, QA rejection was 1.1907%. The table separates exclusive primary reasons from all violations detected at the first rejected frame. Primary priority is invalid, hinge gap, pin drift, penetration, speed, then bounds.

| QA reason | Primary count | % of all attempts | All triggers |
|---|---:|---:|---:|
{qa_rows}

Eight pin-drift triggers overlapped a higher-priority reason, so there are 122 triggers but 114 primary rejections. Saved maxima among accepted episodes were {1000*h['qa.max_hinge_gap']['maximum']:.3f} mm hinge gap, {1000*h['qa.max_pin_drift']['maximum']:.3f} mm pin drift, {1000*h['qa.max_penetration']['maximum']:.3f} mm penetration and {h['qa.max_speed']['maximum']:.3f} m/s speed. Mean rest fraction was {100*h['qa.rest_frac']['mean']:.3f}%.

## 3. Parameter sampling and coverage

U(a,b) is uniform; log-U(a,b) is uniform in log space. These rules describe proposals. Geometry, placement and QA checks condition the accepted distributions.

| Parameter | Sampling rule |
|---|---|
| Kind | Circle, box and triangle equally likely, except template overrides. |
| Circle radius | log-U(0.1, 0.5) m. |
| Box half-extents | Independent log-U(0.1, 0.5) m; aspect ratio at most 4. |
| Triangle | Circumradius log-U(0.18, 0.6) m; three sorted U(0, 2*pi) vertex angles, then centroid recentering. Interior angles at least 20 degrees. |
| Minimum size | Thickness (diameter, short side or smallest altitude) at least 0.2 m; area at least pi*0.1^2 m^2. Redraw invalid geometry without changing its kind. |
| Density | log-U(0.5, 4) kg/m^2; mass = density x area. While mass ratio > 50, multiply the lightest density by 1.5, capped at 4; if capped, divide the heaviest by 1.5, floored at 0.5. |
| Friction | Objects U(0.1, 1); one shared ground/wall/ramp value U(0.3, 1) per episode. |
| Restitution | Zero with probability 0.3; otherwise U(0, 0.6). Static restitution is zero. |

Observed radii span {h['circle_radius_m']['minimum']:.6f}-{h['circle_radius_m']['maximum']:.6f} m for circles and {h['triangle_circumradius_m']['minimum']:.6f}-{h['triangle_circumradius_m']['maximum']:.6f} m for triangle circumcircles. Density spans {h['density']['minimum']:.6f}-{h['density']['maximum']:.6f} kg/m^2; {zero:.3f}% of objects have zero restitution. Maximum mass ratio is {h['mass_ratio']['maximum']:.5f}.

![Figure 1. Size, material and constraint histograms from the formal dataset.](____IMAGE____/parameters_shapes_materials.png)

*Each series is normalized separately to percent per bin. Logarithmic axes use equal-width logarithmic bins; density values include mass-ratio correction.*

Counts are uniform integers within each template's range before rejection. Free orientations are U(-pi, pi), except aligned ramp boxes, stacked bodies and levers. Attached children face their parent, with U(-0.15, 0.15) rad polygon jitter. Group velocities include rotation about the pin or mass-weighted centre.

| Template | Initial conditions |
|---|---|
| Drop (1-4 objects) | x U(-2.5, 2.5) m, y U(0.5, 3.5) m; vx and vy U(-2, 2) m/s, spin U(-3, 3) rad/s. |
| Stack (2-4) | Box/circle/triangle probabilities 0.8/0.1/0.1. Base x U(-1, 1) m, tilt U(-0.1, 0.1) rad, sideways offset U(-0.35, 0.35) times lower-body width. Bodies start at rest. For 3-4 objects, a 50% branch replaces the last body with a projectile at U(3, 6) m/s and spin U(-3, 3) rad/s. |
| Chain (1-4) | Root pin x U(-1.2, 1.2) m, y U(2.5, 4) m; root orientation U(-pi, pi). Children attach to the previous body using direction proposals U(-0.35, 0.35) rad from downward. Group spin U(-3, 3) rad/s about the pin. |
| Articulated (2-4) | Root x U(-2.5, 2.5) m, y U(2, 3.5) m. Children choose an earlier parent uniformly and attachment direction U(-pi, pi). Group translation components U(-2, 2) m/s and spin U(-2, 2) rad/s. |
| Pinned (2-4) | One lever and 1-3 free objects. In 70% of proposals the lever is a box with length U(0.7, 1) m and aspect U(3, 4), conditioned on thickness at least 0.2 m; otherwise it is a generic shape. Lever x U(-0.6, 0.6) m, y U(0.65, 1.1) m, tilt U(-0.15, 0.15) rad. Free objects equally choose release from rest at y U(1.7, 3.5) m or a throw at U(2, 5) m/s. Initial spin is zero. |
| Ramp (1-3) | Length U(2, 3.5) m, slope U(10, 40) degrees, either direction equally likely. Bodies start 2 cm above the face at a U(0.1, 0.9) face-length fraction, subject to fitting. Boxes align with the slope. Each object equally chooses rest or downhill speed U(0, 1.5) m/s; spin is zero. |
| Collide (2-4) | Equal-probability modes: head-on objects at 2-6 m/s, or one projectile at U(3, 7) m/s toward 1-3 stationary bodies. Head-on initial x has magnitude U(1.4, 3) m and vy U(-0.2, 0.8) m/s; vx targets a shared point x U(-0.3, 0.3) m, y U(0.6, 1.3) m at time U(0.5, 0.9) s. Stationary targets use x U(-1.2, 1.2) m and a 2 cm ground gap. Moving-body spin is U(-2, 2) rad/s. |

Projectiles choose a side equally, speed uniformly in the template's range, elevation U(-0.15, 0.25) rad and |x| U(2.3, 3.1) m, or U(2.5, 3.1) m for collide. Ballistic targeting determines y, accepted within 0.3-6 m. Stack/collide targets are existing bodies; pinned-scene targets are 15-40% of the lever's world-space width to either side of its centre.

![Figure 2. Initial states by template; each curve is normalized within its template.](____IMAGE____/parameters_initial_states.png)

![Figure 3. Stack, attachment and lever parameters.](____IMAGE____/parameters_templates_1.png)

*Box-lever plots include both branches; lengths below 0.7 m belong to generic box levers.*

![Figure 4. Ramp and projectile parameters.](____IMAGE____/parameters_templates_2.png)

All 100 shards passed the read-only audit of schema, finite trajectories, initial poses, local body indices, coordinate bounds, stored QA and metadata counts. Across {len(h)} histogram series, {outside} samples fell outside their bins. Derived parameters use stored values, so small float32 differences from original draws are expected. Complete observed ranges are in [parameter_coverage.md](____IMAGE____/parameter_coverage.md).
""".replace('____IMAGE____', image_directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--meta', type=Path, default=Path('outputs/section_1_8/cluster_meta.json'))
    parser.add_argument('--histograms', type=Path, default=Path('outputs/section_1_8/cluster_histograms.json'))
    parser.add_argument('--output', type=Path, default=Path('outputs/section_1_8'))
    parser.add_argument('--report', type=Path, default=Path('report_part1.md'))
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
