"""Plot the matched training-loss comparison from saved evaluation scores."""

import argparse
import json
import os
from pathlib import Path

from rigid_sim.paths import MATPLOTLIB_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    args = parser.parse_args()
    output = args.root / 'comparison.png'
    if output.exists():
        parser.error(f'Plot already exists: {output}')
    result = json.loads((args.root / 'comparison.json').read_text(encoding='utf-8'))
    os.environ['MPLCONFIGDIR'] = str(MATPLOTLIB_DIR)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(10, 3.8), layout='constrained')
    arms = ('raw_loss', 'corrected_loss')
    labels = ('Loss before correction', 'Loss after correction')
    panels = [('e1', f'E1: {result["windows"]:,} windows', 'Error ratio', 1),
              ('er_percent', f'ER: {result["rollout_episodes"]} episodes', 'Arena width (%)', 1),
              ('ground_fraction_above_2cm', 'Ground penetration above 2 cm', 'Scene frames (%)', 100)]
    for axis, (key, title, ylabel, scale) in zip(axes, panels):
        values = [result['arms'][arm][key]*scale for arm in arms]
        bars = axis.bar(labels, values, color=('#697586', '#287f88'))
        axis.bar_label(bars, fmt='%.4f' if key == 'e1' else '%.2f', padding=3, fontsize=9)
        axis.set(title=title, ylabel=ylabel, ylim=(0, max(values)*1.25))
        axis.tick_params(axis='x', labelrotation=15, labelsize=8)
        axis.grid(axis='y', alpha=.2)
    axes[0].axhline(1/3, color='black', linestyle=':', linewidth=1)
    tolerance_mm = result['inference_settings']['attachment_tolerance_m']*1000
    figure.suptitle(f'Matched short training: both models use {tolerance_mm:g} mm correction at inference', fontsize=12)
    figure.savefig(output, dpi=160)
    plt.close(figure)
    print(output)


if __name__ == '__main__':
    main()
