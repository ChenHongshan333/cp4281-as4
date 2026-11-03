"""Plot fixed-checkpoint attachment correction results; no inference."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from rigid_sim.paths import MATPLOTLIB_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    output = args.root / 'comparison.png'
    if output.exists():
        parser.error(f'Plot already exists: {output}')
    report = json.loads((args.root / 'comparison.json').read_text(encoding='utf-8'))
    os.environ['MPLCONFIGDIR'] = str(MATPLOTLIB_DIR)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    x = np.arange(2)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), layout='constrained')
    panels = [('e1', f'E1: {report["windows"]:,} windows', 'Error ratio', 1),
              ('er_percent', f'ER: {report["rollout_episodes"]} episodes', 'Arena width (%)', 1),
              ('ground_fraction_above_2cm', 'Ground penetration above 2 cm', 'Scene frames (%)', 100)]
    for ax, (key, title, ylabel, scale) in zip(axes, panels):
        maximum = 0
        for i, (label, color, mode) in enumerate((('No correction', '#697586', 'none'),
                                                ('Attachment correction', '#287f88', 'attachments'))):
            values = [report['arms'][arm][mode][key] * scale for arm in ('zeros', 'geometry')]
            maximum = max(maximum, *values)
            bars = ax.bar(x + (i-.5)*.36, values, width=.36, color=color, label=label)
            ax.bar_label(bars, fmt='%.3f' if key == 'e1' else '%.2f', padding=3, fontsize=8)
        ax.set(xticks=x, xticklabels=['Zero-input control', 'Contact geometry'],
               title=title, ylabel=ylabel, ylim=(0, maximum*1.25))
        ax.tick_params(axis='x', labelrotation=10, labelsize=8)
        ax.grid(axis='y', alpha=.2)
    axes[0].axhline(1/3, ls=':', color='black', lw=1)
    axes[0].legend(fontsize=8, loc='lower left')
    fig.suptitle('Position-only attachment correction: fixed weights, same validation samples', fontsize=12)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(output)


if __name__ == '__main__':
    main()
