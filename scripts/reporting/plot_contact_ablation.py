"""Plot a completed matched contact-feature comparison; no model inference."""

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

    modes = ('zeros', 'geometry')
    labels = ('Zero-input control', 'Contact geometry')
    colors = ('#697586', '#287f88')
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout='constrained')
    for ax, key, title in ((axes[0], 'e1', f'E1: {report["e1_windows"]:,} windows'),
                           (axes[1], 'er_percent', f'ER: {report["rollout_episodes"]} episodes')):
        values = [report['arms'][m][key] for m in modes]
        bars = ax.bar(labels, values, color=colors)
        ax.bar_label(bars, fmt='%.4f' if key == 'e1' else '%.2f', padding=3, fontsize=9)
        ax.set(title=title, ylabel='Error ratio' if key == 'e1' else 'Arena width (%)',
               ylim=(0, max(values)*1.25))
        ax.tick_params(axis='x', labelrotation=15, labelsize=8)
        ax.grid(axis='y', alpha=.2)
    axes[0].axhline(1/3, color='black', ls=':', lw=1, label='1/3 reference')
    axes[0].legend(fontsize=8)
    x = np.arange(3)
    for i, mode in enumerate(modes):
        values = [report['arms'][mode][k] for k in
                  ('ground_fraction_above_2cm', 'hinge_fraction_above_2cm', 'pin_fraction_above_2cm')]
        axes[2].bar(x + (i-.5)*.36, [100*v if v is not None else np.nan for v in values],
                    width=.36, color=colors[i], label=labels[i])
    axes[2].set(xticks=x, xticklabels=['Ground', 'Hinge', 'Pin'], ylim=(0, 105),
                ylabel='Scene frames above 2 cm (%)', title='Physical violations remain')
    axes[2].grid(axis='y', alpha=.2)
    axes[2].legend(fontsize=8, loc='lower right')
    fig.suptitle('Matched short validation ablation; lower is better', fontsize=12)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(output)


if __name__ == '__main__':
    main()
