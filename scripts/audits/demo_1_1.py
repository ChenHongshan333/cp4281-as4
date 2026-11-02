"""Run deterministic section 1.1 checks and save trajectories and previews."""

from rigid_sim.paths import MATPLOTLIB_DIR, OUTPUTS_DIR

import argparse
import json
import os
from pathlib import Path

# Keep Matplotlib's font/config cache on D: when run from this project.
os.environ['MPLCONFIGDIR'] = str(MATPLOTLIB_DIR)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Polygon
import numpy as np

from rigid_sim.physical_system import PhysicalScene, record


def build_scenes():
    scenes = {}
    scene = PhysicalScene()
    scene.add_circle('ball', (0, 2), 0.2)
    scenes['falling_ball'] = scene

    scene = PhysicalScene()
    scene.add_circle('circle', (-1.2, 2), 0.2, density=1.5)
    scene.add_box('box', (0, 2), (0.25, 0.2), angle=0.2, density=1.5)
    scene.add_triangle('triangle', (1.2, 2),
                       [(-0.3, -0.2), (0.3, -0.2), (0, 0.4)], density=1.5)
    scenes['three_shapes'] = scene

    scene = PhysicalScene()
    a = scene.add_box('link_a', (-0.4, 3), (0.4, 0.15), velocity=(0, -0.4), spin=1)
    b = scene.add_box('link_b', (0.4, 3), (0.4, 0.15), velocity=(0, 0.4), spin=1)
    scene.add_hinge(a, b, (0.4, 0), (-0.4, 0))
    scenes['hinge'] = scene

    scene = PhysicalScene()
    lever = scene.add_box('lever', (0, 0.55), (0.4, 0.15))
    scene.add_pin(lever, (-0.4, 0))
    scenes['pin_ground_contact'] = scene

    scene = PhysicalScene()
    scene.add_circle('right_ball', (3, 1), 0.2, velocity=(3, 0))
    scene.add_circle('left_ball', (-3, 1), 0.2, velocity=(-3, 0))
    scenes['wall_contact'] = scene

    scene = PhysicalScene()
    scene.add_triangle('ramp', (-0.5, 0.4),
                       [(-1.5, -0.4), (1.5, -0.4), (-1.5, 0.8)], static=True)
    scene.add_circle('ball', (-1, 1.4), 0.2)
    scenes['static_ramp'] = scene
    return scenes


def world_outline(body, pose):
    x, y, angle = pose
    if body.kind == 'circle':
        return np.array([[x - body.radius, y - body.radius],
                         [x + body.radius, y + body.radius]])
    c, s = np.cos(angle), np.sin(angle)
    return body.vertices @ np.array([[c, s], [-s, c]]) + [x, y]


def check_scene(name, scene, data, static_before):
    poses = data['traj']
    assert poses.shape == (len(scene.dynamic), 300, 3), name
    assert np.isfinite(poses).all(), f'{name}: non-finite trajectory'
    static_after = np.array([body.pose() for body in scene.bodies if body.static])
    assert np.array_equal(static_before, static_after), f'{name}: static body moved'
    assert data['hinge_gap'].max() < 0.02, f'{name}: hinge separated'
    assert data['pin_drift'].max() < 0.02, f'{name}: pin drifted'
    assert not scene.world.sleeping_enabled, f'{name}: sleeping enabled'
    min_y, max_abs_x = float('inf'), 0.0
    for body, trajectory in zip(scene.dynamic, poses):
        assert body.handle.shape_count == 1, f'{name}: expected one shape per body'
        assert body.handle.mass > 0 and body.handle.rotational_inertia() > 0, name
        assert not body.handle.enabled_sleep, f'{name}: body sleeping enabled'
        assert np.linalg.norm(tuple(body.handle.local_center_of_mass())) < 1e-6, name
        for pose in trajectory:
            outline = world_outline(body, pose)
            min_y = min(min_y, float(outline[:, 1].min()))
            max_abs_x = max(max_abs_x, float(np.abs(outline[:, 0]).max()))
    assert min_y >= -0.02, f'{name}: penetrated the ground'
    assert max_abs_x <= 4.02, f'{name}: penetrated a wall'
    result = {
        'dynamic_objects': len(scene.dynamic), 'frames': 300,
        'max_hinge_gap_m': float(data['hinge_gap'].max()),
        'max_pin_drift_m': float(data['pin_drift'].max()),
        'min_outline_y_m': min_y, 'max_outline_abs_x_m': max_abs_x,
        'final_poses': poses[:, -1].tolist(),
    }
    if name == 'falling_ball':
        assert abs(poses[0, -1, 1] - 0.2) < 0.01, 'Ball did not settle on the floor'
        assert abs(poses[0, -1, 0]) < 1e-5, 'Ball drifted sideways'
        assert np.allclose(poses[0, 0], [0, 2, 0]), 'Missing initial frame'
        result['expected_rest_height_m'] = 0.2
    if name == 'three_shapes':
        masses = {body.name: float(body.handle.mass) for body in scene.dynamic}
        expected = [1.5 * np.pi * 0.2**2, 1.5 * 0.5 * 0.4, 1.5 * 0.6 * 0.6 / 2]
        assert np.allclose(list(masses.values()), expected, rtol=1e-6), 'Mass mismatch'
        result['masses_kg'] = masses
    if name == 'pin_ground_contact':
        assert np.ptp(poses[0, :, 2]) > 0.1, 'Pin incorrectly prevented rotation'
        assert min_y < 0.02, 'Pinned lever did not reach the floor'
        assert scene._anchor.shape_count == 0, 'Pin anchor must have no shape'
    if name == 'wall_contact':
        assert max_abs_x > 3.95, 'Balls did not reach the walls'
    if name == 'static_ramp':
        assert poses[0, -1, 0] > poses[0, 0, 0] + 0.5, 'Ball did not roll down the ramp'
    return result


def draw_scene(ax, name, scene, data, frame):
    ax.clear()
    ax.set(xlim=(-5.1, 5.1), ylim=(-1.1, 7.7), aspect='equal',
           title=f'{name} | {data["time"][frame]:.2f} s')
    ax.tick_params(labelsize=7)
    dynamic_poses = {body.name: pose for body, pose in zip(scene.dynamic, data['traj'][:, frame])}
    colours = {'circle': '#3282c6', 'box': '#e6a23c', 'triangle': '#56a66c'}
    for body in scene.bodies:
        pose = body.pose() if body.static else dynamic_poses[body.name]
        colour = '#b9bfc6' if body.static else colours[body.kind]
        if body.kind == 'circle':
            patch = Circle(pose[:2], body.radius, facecolor=colour, edgecolor='#333333')
        else:
            patch = Polygon(world_outline(body, pose), facecolor=colour, edgecolor='#333333')
        ax.add_patch(patch)
    for attachment in scene.hinges + scene.pins:
        pose = dynamic_poses[attachment.body_a.name]
        c, s = np.cos(pose[2]), np.sin(pose[2])
        point = np.array(attachment.local_a) @ np.array([[c, s], [-s, c]]) + pose[:2]
        ax.plot(*point, marker='o' if attachment.body_b else '^', markersize=5,
                markerfacecolor='white' if attachment.body_b else 'black', markeredgecolor='black')


def save_previews(scenes, recordings, output, make_gif):
    names = list(scenes)
    fig, axes = plt.subplots(2, 3, figsize=(9, 6), layout='constrained')
    def update(frame):
        for ax, name in zip(axes.flat, names):
            draw_scene(ax, name, scenes[name], recordings[name], frame)
    update(0)
    fig.savefig(output / 'initial_scenes.png', dpi=130)
    update(299)
    fig.savefig(output / 'final_scenes.png', dpi=130)
    if make_gif:
        animation = FuncAnimation(fig, update, frames=range(0, 300, 5), interval=1000 / 12)
        animation.save(output / 'preview.gif', writer=PillowWriter(fps=12), dpi=90)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.5), layout='constrained')
    drop = recordings['falling_ball']
    ax.plot(drop['time'], drop['traj'][0, :, 1], label='Box2D centre height')
    ax.axhline(0.2, linestyle='--', color='grey', label='Radius = 0.2 m')
    ax.set(xlabel='Time (s)', ylabel='Height (m)', title='One ball falling from 2 m')
    ax.legend()
    fig.savefig(output / 'falling_ball_height.png', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUTS_DIR / 'section_1_1')
    parser.add_argument('--gif', action='store_true', help='Also render an animated preview.')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    scenes, recordings, summary = build_scenes(), {}, {}
    for name, scene in scenes.items():
        before = np.array([body.pose() for body in scene.bodies if body.static])
        data = record(scene)
        summary[name] = check_scene(name, scene, data, before)
        recordings[name] = data
        np.savez_compressed(args.output / f'{name}.npz', **data,
                            body_names=np.array([body.name for body in scene.dynamic]))
        print(f'PASS {name}: {len(scene.dynamic)} objects, 300 frames', flush=True)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    save_previews(scenes, recordings, args.output, args.gif)
    print(f'Artifacts: {args.output.resolve()}', flush=True)


if __name__ == '__main__':
    main()
