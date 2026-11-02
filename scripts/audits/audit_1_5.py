"""Audit the fixed simulation protocol and replay saved construction recipes."""

from rigid_sim.paths import MATPLOTLIB_DIR, OUTPUTS_DIR

import argparse
import json
import os
from pathlib import Path

os.environ['MPLCONFIGDIR'] = str(MATPLOTLIB_DIR)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from rigid_sim.physical_system import PhysicalScene, record
from rigid_sim.scene_templates import SCENE_TYPES, generate_scene
from rigid_sim.simulation_settings import SETTINGS, check_engine_version


def angle_demo(output):
    scene = PhysicalScene()
    scene.add_circle('spinner', (0, 50), 0.2, spin=300)
    data = record(scene, frames=61)
    continuous = data['traj'][0, :, 2]
    wrapped = (continuous.astype(np.float64) + np.pi) % (2 * np.pi) - np.pi
    naive = np.unwrap(wrapped)
    fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
    ax.plot(data['time'], continuous, label='Unwrap at 480 Hz, then record at 60 Hz')
    ax.plot(data['time'], naive, label='Unwrap only at 60 Hz (aliases)', linestyle='--')
    ax.plot(data['time'], wrapped, label='Wrapped angle', alpha=0.5)
    ax.set(xlabel='Time (s)', ylabel='Angle (rad)', title='Fast-rotation recording check (initial spin 300 rad/s)')
    ax.legend(fontsize=8)
    fig.savefig(output / 'angle_unwrapping.png', dpi=150)
    plt.close(fig)
    return {'frames': 61, 'initial_spin_rad_s': 300,
            'continuous_final_rad': float(continuous[-1]), 'frame_only_final_rad': float(naive[-1]),
            'largest_frame_angle_increment_rad': float(np.abs(np.diff(continuous)).max())}


def replay_file(path, output):
    recipe = json.loads(path.read_text(encoding='utf-8'))
    scene = PhysicalScene.from_recipe(recipe)
    data = record(scene)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'replayed.npz', **data)
    expected = path.with_name(path.stem.removesuffix('_recipe') + '_trajectory.npz')
    if expected.exists():
        with np.load(expected) as reference:
            np.testing.assert_array_equal(data['traj'], reference['traj'])
            assert data['traj'].tobytes() == reference['traj'].tobytes()
        print('PASS: replay is bitwise identical to', expected, flush=True)
    print('Replayed trajectory:', (output / 'replayed.npz').resolve(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=4281)
    parser.add_argument('--per-type', type=int, default=10)
    parser.add_argument('--replay', type=Path, help='Replay a saved recipe instead of running the audit.')
    parser.add_argument('--output', type=Path, default=OUTPUTS_DIR / 'section_1_5')
    args = parser.parse_args()
    if args.replay is not None:
        replay_file(args.replay, args.output)
        return
    if args.per_type < 1:
        parser.error('--per-type must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {'binding_version': check_engine_version(), 'simulation': SETTINGS.metadata(),
               'cases': 0, 'bitwise_identical_replays': 0, 'maximum_pose_difference': 0.0,
               'all_sleeping_disabled': True, 'all_static_bodies_stationary': True, 'per_type': {}}
    for kind in SCENE_TYPES:
        for index in range(args.per_type):
            generated = generate_scene(kind, seed=args.seed, index=index)
            original = generated.scene
            recipe = json.loads(json.dumps(original.recipe()))
            recipe['source'] = {'scene_type': kind, 'seed': args.seed, 'split': generated.split,
                                'index': index, 'attempt': generated.attempt}
            if index == 0:
                path = args.output / f'{kind}_recipe.json'
                path.write_text(json.dumps(recipe, indent=2), encoding='utf-8')
                recipe = json.loads(path.read_text(encoding='utf-8'))
            replayed = PhysicalScene.from_recipe(recipe)
            before = np.array([body.pose() for body in original.bodies if body.static])
            initial = np.array([body.pose() for body in original.dynamic], dtype=np.float32)
            a, b = record(original), record(replayed)
            after = np.array([body.pose() for body in original.bodies if body.static])
            np.testing.assert_array_equal(a['traj'], b['traj'])
            assert a['traj'].tobytes() == b['traj'].tobytes()
            np.testing.assert_array_equal(a['hinge_gap'], b['hinge_gap'])
            np.testing.assert_array_equal(a['pin_drift'], b['pin_drift'])
            np.testing.assert_array_equal(initial, a['traj'][:, 0])
            np.testing.assert_array_equal(before, after)
            assert a['traj'].shape == (len(original.dynamic), 300, 3) and np.isfinite(a['traj']).all()
            assert original.step_count == replayed.step_count == 2392
            assert original.creation_order == replayed.creation_order
            assert all(body.handle.shape_count == 1 for body in original.bodies)
            assert not original.world.sleeping_enabled
            assert all(not body.handle.enabled_sleep for body in original.bodies)
            if original._anchor is not None:
                assert original._anchor.shape_count == 0 and not original._anchor.enabled_sleep
            summary['cases'] += 1
            summary['bitwise_identical_replays'] += 1
            summary['maximum_pose_difference'] = max(summary['maximum_pose_difference'], float(np.abs(a['traj'] - b['traj']).max()))
            if index == 0:
                np.savez_compressed(args.output / f'{kind}_trajectory.npz', **a)
                if kind == 'chain':
                    (args.output / 'creation_order.json').write_text(json.dumps(original.creation_order, indent=2), encoding='utf-8')
        summary['per_type'][kind] = {'episodes': args.per_type, 'frames': 300, 'steps_per_episode': 2392,
                                     'sub_steps_per_episode': 4784, 'maximum_pose_difference': 0.0}
        print(f'PASS {kind}: {args.per_type} saved-construction replays, identical 300-frame trajectories', flush=True)
    summary['angle_demo'] = angle_demo(args.output)
    (args.output / 'settings.json').write_text(json.dumps(SETTINGS.metadata(), indent=2), encoding='utf-8')
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('Artifacts:', args.output.resolve(), flush=True)


if __name__ == '__main__':
    main()
