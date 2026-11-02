"""Render all seven templates using persistent artists (no external encoder)."""

from rigid_sim.paths import MATPLOTLIB_DIR

import os
from pathlib import Path

os.environ['MPLCONFIGDIR'] = str(MATPLOTLIB_DIR)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Polygon
import numpy as np

from scripts.audits.demo_1_1 import world_outline


def save_preview(previews, output, make_gif):
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), layout='constrained')
    panels = []
    colours = {'circle': '#3282c6', 'box': '#e6a23c', 'triangle': '#56a66c'}
    for ax, (name, (generated, data)) in zip(axes.flat, previews.items()):
        scene = generated.scene
        ax.set(xlim=(-5.1, 5.1), ylim=(-1.1, 7.7), aspect='equal')
        ax.tick_params(labelsize=7)
        title = ax.set_title(name, fontsize=11)
        indices = {body.name: i for i, body in enumerate(scene.dynamic)}
        patches, rotations = [], []
        for body in scene.bodies:
            pose = body.pose() if body.static else data['traj'][indices[body.name], 0]
            colour = '#b9bfc6' if body.static else colours[body.kind]
            if body.kind == 'circle':
                patch = Circle(pose[:2], body.radius, facecolor=colour, edgecolor='#333333')
                if not body.static:
                    line, = ax.plot([], [], color='#333333', linewidth=0.8)
                    rotations.append((body, line))
            else:
                patch = Polygon(world_outline(body, pose), facecolor=colour, edgecolor='#333333')
            ax.add_patch(patch)
            if not body.static:
                patches.append((body, patch))
        joints = []
        for joint in scene.hinges + scene.pins:
            marker, = ax.plot([], [], marker='o' if joint.body_b else '^', markersize=5,
                              markerfacecolor='white' if joint.body_b else 'black', markeredgecolor='black')
            joints.append((joint, marker))
        panels.append((title, name, data, indices, patches, rotations, joints))
    axes.flat[7].axis('off')
    axes.flat[7].text(0.05, 0.9, 'Seven assignment scene types\n\nBlue: circles\nOrange: boxes\nGreen: triangles\nGrey: static arena / ramp\n\nWhite circle: hinge\nBlack triangle: pin\n\nEach episode: 300 frames at 60 Hz',
                      transform=axes.flat[7].transAxes, va='top', fontsize=10)

    def update(frame):
        for title, name, data, indices, patches, rotations, joints in panels:
            poses = data['traj'][:, frame]
            title.set_text(f'{name} | {data["time"][frame]:.2f} s')
            for body, patch in patches:
                pose = poses[indices[body.name]]
                if body.kind == 'circle':
                    patch.center = pose[:2]
                else:
                    patch.set_xy(world_outline(body, pose))
            for body, line in rotations:
                pose = poses[indices[body.name]]
                tip = pose[:2] + body.radius * np.array([np.cos(pose[2]), np.sin(pose[2])])
                line.set_data([pose[0], tip[0]], [pose[1], tip[1]])
            for joint, marker in joints:
                pose = poses[indices[joint.body_a.name]]
                c, s = np.cos(pose[2]), np.sin(pose[2])
                point = np.array(joint.local_a) @ np.array([[c, s], [-s, c]]) + pose[:2]
                marker.set_data([point[0]], [point[1]])

    update(0)
    fig.savefig(output / 'initial_scenes.png', dpi=130)
    update(299)
    fig.savefig(output / 'final_scenes.png', dpi=130)
    if make_gif:
        animation = FuncAnimation(fig, update, frames=range(0, 300, 5), interval=1000 / 12)
        animation.save(output / 'seven_scenes.gif', writer=PillowWriter(fps=12), dpi=90)
    plt.close(fig)
