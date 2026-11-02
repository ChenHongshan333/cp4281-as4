"""Summarize formal metadata; optionally plot composition using local Matplotlib."""

from rigid_sim.paths import MATPLOTLIB_DIR

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

SCENES = ('drop', 'stack', 'chain', 'articulated', 'pinned', 'ramp', 'collide')
SHAPES = ('circle', 'box', 'triangle')
REASONS = ('invalid', 'hinge_gap', 'pin_drift', 'penetration', 'speed', 'bounds')


def summarize(meta):
    if meta['status'] != 'complete':
        raise ValueError('Dataset generation is not complete.')
    splits = meta['split_statistics']
    total = sum(s['episodes'] for s in splits.values())
    objects = 0
    overall = {key: Counter() for key in ('scene_counts', 'object_count_counts', 'shape_counts')}
    hinges = pins = 0
    for split, stats in splits.items():
        n = stats['episodes']
        if n != meta['generated_counts'][split] or n != meta['requested_counts'][split]:
            raise ValueError(f'Incomplete split: {split}')
        if sum(stats['scene_counts'].values()) != n or sum(stats['object_count_counts'].values()) != n:
            raise ValueError(f'Episode counts disagree: {split}')
        bodies = sum(int(k) * v for k, v in stats['object_count_counts'].items())
        if bodies != sum(stats['shape_counts'].values()):
            raise ValueError(f'Dynamic object counts disagree: {split}')
        if not (0 <= stats['episodes_with_hinges'] <= n and 0 <= stats['episodes_with_pins'] <= n):
            raise ValueError('Invalid attachment counts.')
        objects += bodies
        for key in overall:
            overall[key].update(stats[key])
        hinges += stats['episodes_with_hinges']
        pins += stats['episodes_with_pins']
    gen = meta['generation']
    if (gen['accepted'] != total or
            total + gen['quality_rejected'] != gen['simulated_attempts'] or
            total + gen['quality_rejected'] + gen['layout_rejected'] != gen['attempts'] or
            sum(gen['primary_qa_counts'].values()) != gen['quality_rejected']):
        raise ValueError('Attempt accounting disagrees.')
    if sum(s['episodes'] for s in meta['shards']) != total:
        raise ValueError('Shard episode count disagrees.')

    def percentages(counter, denominator):
        return {str(k): {'count': int(v), 'percent': 100 * v / denominator}
                for k, v in counter.items()}

    reasons = {}
    for reason in REASONS:
        primary = gen['primary_qa_counts'][reason]
        triggered = gen['reasons_at_rejection_counts'][reason]
        reasons[reason] = {
            'primary_count': primary, 'primary_percent_all_attempts': 100 * primary / gen['attempts'],
            'primary_percent_simulated_attempts': 100 * primary / gen['simulated_attempts'],
            'triggered_count': triggered, 'triggered_percent_simulated_attempts': 100 * triggered / gen['simulated_attempts'],
        }
    return {
        'episodes': total, 'dynamic_objects': objects,
        'split_percentages': percentages({k: s['episodes'] for k, s in splits.items()}, total),
        'scene_percentages': percentages(overall['scene_counts'], total),
        'object_count_percentages': percentages(overall['object_count_counts'], total),
        'shape_percentages': percentages(overall['shape_counts'], objects),
        'with_hinges': {'count': hinges, 'percent': 100 * hinges / total},
        'with_pins': {'count': pins, 'percent': 100 * pins / total},
        'per_split': splits, 'attempts': gen['attempts'], 'simulated_attempts': gen['simulated_attempts'],
        'layout_rejected': gen['layout_rejected'], 'quality_rejected': gen['quality_rejected'],
        'all_rejection_percent': 100 * (gen['layout_rejected'] + gen['quality_rejected']) / gen['attempts'],
        'layout_rejection_percent_all_attempts': 100 * gen['layout_rejected'] / gen['attempts'],
        'quality_rejection_percent_simulated': 100 * gen['quality_rejected'] / gen['simulated_attempts'],
        'qa_reasons': reasons, 'shards': len(meta['shards']),
        'compressed_shard_bytes': sum(s['bytes'] for s in meta['shards']),
        'generation_seconds': meta['timings']['total_s'],
        'denominators': {'composition': 'accepted episodes', 'shapes': 'dynamic objects only',
                         'qa_primary': 'exclusive first-failure primary reasons',
                         'qa_triggered': 'all detected reasons at each first rejected frame; may overlap'},
        'scope': 'Metadata counts only; this does not verify shard readability or parameter histograms.',
    }


def markdown(stats):
    lines = ['# Formal dataset statistics', '',
             f"Source: completed dataset metadata; {stats['episodes']:,} episodes and {stats['dynamic_objects']:,} dynamic objects.", '']
    for title, key, order in [('Splits', 'split_percentages', ('train', 'val', 'test')),
                              ('Scene types', 'scene_percentages', SCENES),
                              ('Dynamic objects per episode', 'object_count_percentages', ('1', '2', '3', '4')),
                              ('Dynamic object shapes', 'shape_percentages', SHAPES)]:
        lines += [f'## {title}', '', '| Category | Count | Percent |', '|---|---:|---:|']
        for name in order:
            row = stats[key][name]
            lines.append(f"| {name} | {row['count']:,} | {row['percent']:.4f}% |")
        lines.append('')
    lines += ['## Attachments', '',
              f"Episodes with hinges: {stats['with_hinges']['count']:,} ({stats['with_hinges']['percent']:.4f}%).",
              f"Episodes with pins: {stats['with_pins']['count']:,} ({stats['with_pins']['percent']:.4f}%). These categories overlap.", '',
              '## Rejections', '',
              f"All attempts: {stats['attempts']:,}; simulated attempts: {stats['simulated_attempts']:,}.",
              f"Layout rejections: {stats['layout_rejected']:,} ({stats['layout_rejection_percent_all_attempts']:.4f}% of all attempts).",
              f"Quality rejections: {stats['quality_rejected']:,} ({stats['quality_rejection_percent_simulated']:.4f}% of simulated attempts).", '',
              '| QA reason | Primary count | % all attempts | % simulated | Triggered count |',
              '|---|---:|---:|---:|---:|']
    for reason in REASONS:
        r = stats['qa_reasons'][reason]
        lines.append(f"| {reason} | {r['primary_count']:,} | {r['primary_percent_all_attempts']:.4f}% | {r['primary_percent_simulated_attempts']:.4f}% | {r['triggered_count']:,} |")
    pin = stats['qa_reasons']['pin_drift']
    lines += ['', 'Primary reasons are exclusive. Triggered counts include every detected violation at the first rejected frame and may overlap.',
              f"Pin drift triggered {pin['triggered_count']} times and was the primary reason {pin['primary_count']} times; "
              f"the remaining {pin['triggered_count'] - pin['primary_count']} also triggered a higher-priority reason.", '',
              'Parameter coverage and histograms require reading the actual shards; they are not inferred from metadata.', '']
    return '\n'.join(lines)


def plot(stats, output):
    import os
    os.environ['MPLCONFIGDIR'] = str(MATPLOTLIB_DIR)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout='constrained')
    for ax, key, order, title in [
            (axes[0, 0], 'scene_percentages', SCENES, 'Scene types (% accepted episodes)'),
            (axes[0, 1], 'object_count_percentages', ('1', '2', '3', '4'), 'Dynamic objects per episode (%)'),
            (axes[1, 0], 'shape_percentages', SHAPES, 'Shapes (% dynamic objects)')]:
        values = [stats[key][name]['percent'] for name in order]
        bars = ax.bar(order, values, color='#356e99')
        ax.bar_label(bars, fmt='%.2f', fontsize=8)
        ax.set(title=title, ylabel='Percent', ylim=(0, max(values) * 1.2))
        ax.title.set_fontsize(11)
    axes[0, 0].tick_params(axis='x', rotation=25)
    values = [stats['qa_reasons'][r]['primary_percent_simulated_attempts'] for r in REASONS]
    bars = axes[1, 1].bar(REASONS, values, color='#b56645')
    axes[1, 1].bar_label(bars, fmt='%.3f', fontsize=8)
    axes[1, 1].set(title='QA primary rejections (% simulated attempts)', ylabel='Percent', ylim=(0, max(values) * 1.25))
    axes[1, 1].title.set_fontsize(11)
    axes[1, 1].tick_params(axis='x', rotation=25)
    for suffix in ('png', 'pdf'):
        fig.savefig(output / f'dataset_composition.{suffix}', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--meta', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    data = args.meta.read_bytes()
    stats = summarize(json.loads(data))
    stats['source_metadata_sha256'] = hashlib.sha256(data).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'dataset_statistics.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    (args.output / 'dataset_statistics.md').write_text(markdown(stats), encoding='utf-8')
    if args.plot:
        plot(stats, args.output)
    print(f"Verified metadata accounting: {stats['episodes']:,} episodes, {stats['dynamic_objects']:,} dynamic objects.")


if __name__ == '__main__':
    main()
