"""Plot the saved fixed-checkpoint tolerance comparison, without inference."""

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

    keys = ['none', 'exact'] + [f'mm_{t:g}' for t in report['tolerances_mm']]
    labels = ['Off', '0\n(exact)'] + [f'{t:g}' for t in report['tolerances_mm']]
    x = np.arange(len(keys))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout='constrained')
    for axis, metric, title, ylabel, scale in (
            (axes[0], 'e1', f'E1: {report["windows"]:,} windows', 'Error ratio', 1),
            (axes[1], 'er_percent', f'ER: {report["rollout_episodes"]} episodes', 'Arena width (%)', 1),
            (axes[2], 'ground_fraction_above_2cm', 'Ground penetration above 2 cm', 'Scene frames (%)', 100)):
        for mode, label, color, marker in (('zeros', 'Zero-input control', '#697586', 's'),
                                           ('geometry', 'Contact geometry', '#287f88', 'o')):
            values = [report['arms'][mode][key][metric]*scale for key in keys]
            axis.plot(x, values, marker=marker, color=color, label=label)
        axis.set(xticks=x, xticklabels=labels, xlabel='Attachment tolerance (mm)', title=title, ylabel=ylabel)
        axis.grid(alpha=.2)
    axes[0].axhline(1/3, color='black', linestyle=':', linewidth=1)
    axes[0].legend(fontsize=8, loc='lower right')
    fig.suptitle('Fixed weights, same validation samples; lower is better', fontsize=12)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(output)


if __name__ == '__main__':
    main()
