"""Render saved validation diagnostics using NumPy/Matplotlib; no model required."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from rigid_sim.paths import MATPLOTLIB_DIR


def build_plots(report_dir, output=None):
    report_dir = Path(report_dir)
    output = Path(output) if output is not None else report_dir / 'figures'
    if output.exists():
        raise FileExistsError(f'Plot directory already exists: {output}')
    report = json.loads((report_dir / 'diagnostics.json').read_text(encoding='utf-8'))
    os.environ['MPLCONFIGDIR'] = str(MATPLOTLIB_DIR)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Circle

    output.mkdir(parents=True, exist_ok=False)
    kinds = list(report['rollout_by_scene'])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    e1_values = [report['one_frame']['by_scene'].get(k, {}).get('e1') for k in kinds]
    axes[0].bar(kinds, [v if v is not None else np.nan for v in e1_values])
    axes[0].axhline(1/3, color='black', ls=':', label='E1 = 1/3')
    axes[0].set(ylabel='One-frame E1', title='Sampled validation windows')
    axes[0].legend(fontsize=8)
    axes[1].bar(kinds, [report['rollout_by_scene'][k]['er_percent'] for k in kinds])
    axes[1].set(ylabel='Rollout ER (%)', title='Evaluated validation episodes')
    for ax in axes:
        ax.tick_params(axis='x', labelrotation=35, labelsize=8)
        ax.grid(axis='y', alpha=.2)
    fig.savefig(output / 'by_scene.png', dpi=160)
    plt.close(fig)
    for kind in kinds:
        with np.load(report_dir / f'example_{kind}.npz', allow_pickle=False) as z:
            data = dict(z)
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout='constrained')
        predicted, target = data['prediction'], data['target']
        times = np.arange(10, 300) / 60
        for b, (pred, true) in enumerate(zip(predicted, target)):
            color = plt.get_cmap('tab10')(b)
            for ax, x_true, y_true, x_pred, y_pred in (
                (axes[0, 0], true[:, 0], true[:, 1], pred[:, 0], pred[:, 1]),
                (axes[0, 1], times, true[:, 1], times, pred[:, 1])):
                ax.plot(x_true, y_true, color=color, lw=1.4, label='True' if b == 0 else None)
                ax.plot(x_pred, y_pred, color=color, lw=1.2, ls='--', label='Predicted' if b == 0 else None)
        for body in np.flatnonzero(data['static']):
            pose = data['pose0'][body]
            if data['kind'][body] == 0:
                patch = Circle(pose[:2], data['radius'][body], color='gray', alpha=.25)
            else:
                verts = data['verts'][body, :data['nverts'][body]]
                c, s = np.cos(pose[2]), np.sin(pose[2])
                rotation = np.array([[c, -s], [s, c]])
                patch = Polygon(verts @ rotation.T + pose[:2], color='gray', alpha=.25)
            axes[0, 0].add_patch(patch)
        axes[0, 0].autoscale_view()
        axes[0, 0].set(xlabel='COM x (m)', ylabel='COM y (m)', title='Each color is one dynamic body')
        axes[0, 1].set(xlabel='Episode time (s)', ylabel='COM y (m)', title='Vertical motion')
        axes[0, 0].legend(fontsize=8)
        axes[0, 1].axhline(0, color='gray', lw=.8)
        axes[1, 0].plot(times, data['errors_m'])
        axes[1, 0].set(xlabel='Episode time (s)', ylabel='Scene particle error (m)')
        checks = [('ground_penetration_m', 'Ground')]
        if bool(data['has_hinge']):
            checks.append(('hinge_gap_m', 'Hinge'))
        if bool(data['has_pin']):
            checks.append(('pin_drift_m', 'Pin'))
        for i, (metric, label) in enumerate(checks):
            color = plt.get_cmap('tab10')(i)
            axes[1, 1].plot(times, data[f'pred_{metric}'], color=color, label=f'{label}: predicted')
            axes[1, 1].plot(times, data[f'true_{metric}'], color=color, ls=':', label=f'{label}: true')
        axes[1, 1].axhline(.02, color='black', ls='--', lw=.8, label='2 cm reference')
        axes[1, 1].set(xlabel='Episode time (s)', ylabel='Gap / depth (m)', title='Geometry checks')
        axes[1, 1].legend(fontsize=7)
        for ax in axes.flat:
            ax.grid(alpha=.2)
        fig.suptitle(f'{kind}, episode {int(data["episode"])}: highest observed ER in this type', fontsize=11)
        fig.savefig(output / f'example_{kind}.png', dpi=160)
        plt.close(fig)
    print(f'Diagnostic plots: {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    build_plots(args.report_dir, args.output)


if __name__ == '__main__':
    main()
