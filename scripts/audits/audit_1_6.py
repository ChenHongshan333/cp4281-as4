"""Audit accepted episodes and natural rejection rates; not final data shards."""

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

from rigid_sim.episode_generator import GenerationStats, generate_episode
from rigid_sim.particles import particleize_scene
from rigid_sim.physical_system import PhysicalScene, record
from rigid_sim.quality_checks import LIMITS, QA_KEYS, QA_REASONS, QualityMonitor
from rigid_sim.scene_templates import SCENE_TYPES


def save_example(episode, output):
    generated = episode.generated
    kind = generated.plan.scene_type
    recipe = generated.scene.recipe()
    recipe['source'] = dict(scene_type=kind, seed=generated.seed, split=generated.split,
                            index=generated.index, attempt=generated.attempt)
    path = output / f'{kind}_recipe.json'
    path.write_text(json.dumps(recipe, indent=2, allow_nan=False), encoding='utf-8')
    np.savez_compressed(output / f'{kind}_episode.npz', **episode.data,
                        **{f'qa_{key}': np.float32(value) for key, value in episode.qa.items()})
    restored = PhysicalScene.from_recipe(json.loads(path.read_text(encoding='utf-8')))
    monitor = QualityMonitor(restored, particleize_scene(restored))
    data = record(restored, on_frame=monitor)
    assert data['traj'].tobytes() == episode.data['traj'].tobytes()
    assert monitor.result().accepted and monitor.result().qa == episode.qa


def distributions(rows, stats, output):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout='constrained')
    titles = ['Maximum hinge gap (cm)', 'Maximum pin drift (cm)', 'Maximum penetration (cm)',
              'Maximum speed (m/s)', 'All-objects-at-rest fraction']
    thresholds = [2, 2, 2, 20, None]
    for ax, key, title, threshold in zip(list(axes.flat)[:5], QA_KEYS, titles, thresholds):
        scale = 100 if key in QA_KEYS[:3] else 1
        ax.hist([row[key] * scale for row in rows], bins=25)
        if threshold is not None:
            ax.axvline(threshold, color='red', linestyle='--', label='Rejection threshold')
            ax.legend(fontsize=7)
        ax.set(title=title, ylabel='Accepted episodes')
    reasons = ['layout'] + list(QA_REASONS)
    values = [stats.layout_rejected] + [stats.primary_qa[r] for r in QA_REASONS]
    axes[1, 2].bar(reasons, values)
    axes[1, 2].set(title='Rejections by exclusive primary reason', ylabel='Attempts')
    axes[1, 2].tick_params(axis='x', labelrotation=45)
    fig.savefig(output / 'quality_distributions.png', dpi=140)
    plt.close(fig)


def describe(values):
    return {'min': float(np.min(values)), 'median': float(np.median(values)),
            'mean': float(np.mean(values)), 'p95': float(np.quantile(values, 0.95)),
            'max': float(np.max(values))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=4281)
    parser.add_argument('--per-type', type=int, default=30)
    parser.add_argument('--split-size', type=int, default=35)
    parser.add_argument('--random-index-start', type=int, default=1000000)
    parser.add_argument('--output', type=Path, default=OUTPUTS_DIR / 'section_1_6')
    args = parser.parse_args()
    if min(args.per_type, args.split_size) < 1 or args.random_index_start < 0:
        parser.error('Sample counts must be positive and the index start nonnegative.')
    args.output.mkdir(parents=True, exist_ok=True)
    stats, rows, by_type, split_counts = GenerationStats(), [], {}, {}
    max_checks, max_frames, example_replays = 0, 0, 0
    jobs = [('balanced', 'train', i, kind) for kind in SCENE_TYPES for i in range(args.per_type)]
    jobs += [('random', split, args.random_index_start + i, None)
             for split in ('train', 'val', 'test') for i in range(args.split_size)]
    with (args.output / 'attempts.jsonl').open('w', encoding='utf-8') as log:
        for number, (group, split, index, requested) in enumerate(jobs):
            episode = generate_episode(requested, seed=args.seed, split=split, index=index, stats=stats)
            generated = episode.generated
            kind = generated.plan.scene_type
            for attempt in episode.attempts:
                log.write(json.dumps(dict(group=group, **attempt.to_dict()), allow_nan=False) + '\n')
            row = dict(group=group, split=split, index=index, scene_type=kind,
                       attempt=generated.attempt, objects=len(generated.scene.dynamic), **episode.qa)
            rows.append(row)
            assert episode.data['traj'].shape[1:] == (300, 3) and np.isfinite(episode.data['traj']).all()
            assert episode.qa['max_hinge_gap'] <= LIMITS.max_hinge_gap
            assert episode.qa['max_pin_drift'] <= LIMITS.max_pin_drift
            assert episode.qa['max_penetration'] <= LIMITS.max_penetration
            assert episode.qa['max_speed'] <= LIMITS.max_speed
            assert 0 <= episode.qa['rest_frac'] <= 1
            max_frames = max(max_frames, episode.data['traj'].shape[1])
            max_checks = max(max_checks, len(range(0, 300, LIMITS.penetration_every)))
            if group == 'balanced':
                by_type.setdefault(kind, []).append(row)
                if index == 0:
                    save_example(episode, args.output)
                    example_replays += 1
                if index + 1 == args.per_type:
                    print(f'PASS {kind}: {args.per_type} accepted, fully checked 300-frame episodes', flush=True)
            else:
                split_counts.setdefault(split, Counter())[kind] += 1
                if index - args.random_index_start + 1 == args.split_size:
                    print(f'PASS random {split}: {args.split_size} accepted episodes', flush=True)
            if (number + 1) % 25 == 0:
                print(f'Progress {number+1}/{len(jobs)}; QA rejected {stats.quality_rejected}, layout rejected {stats.layout_rejected}', flush=True)
    summary = {
        'seed': args.seed, 'balanced_per_type': args.per_type, 'random_per_split': args.split_size,
        'random_index_start': args.random_index_start, 'limits': LIMITS.metadata(),
        'generation': stats.summary(), 'accepted_qa': {key: describe([r[key] for r in rows]) for key in QA_KEYS},
        'balanced_qa_by_type': {kind: {key: describe([r[key] for r in samples]) for key in QA_KEYS}
                                 for kind, samples in by_type.items()},
        'random_split_scene_percent': {split: {kind: 100 * counts[kind] / args.split_size for kind in SCENE_TYPES}
                                       for split, counts in split_counts.items()},
        'frames_per_accepted_episode': max_frames, 'penetration_checks_per_accepted_episode': max_checks,
        'saved_example_replays_identical': example_replays,
        'accounting': 'Primary QA reasons are exclusive; all reasons at the first failing frame are also logged. Layout failures are separate. Rejected QA maxima cover only frames through rejection.',
        'scope': 'Small balanced and random audits; percentages must be recomputed on the final dataset. Files are not section 1.7 shards.',
    }
    with (args.output / 'accepted.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    distributions(rows, stats, args.output)
    print('Generation:', json.dumps(stats.summary()), flush=True)
    print('Artifacts:', args.output.resolve(), flush=True)


if __name__ == '__main__':
    main()
