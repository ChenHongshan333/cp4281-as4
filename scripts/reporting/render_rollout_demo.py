"""Render the README demo: frozen submission rollouts overlaid on true physics.

For each of the seven scene types, the first test-split episode of that type
(seed 4281, the formal dataset seed) is regenerated locally, so nothing is
hand-picked. The frozen model in submission/ receives true frames 6..9 and then
rolls out frames 10..299 autoregressively, exactly as in the scored evaluation.
True poses are drawn as faint dashed ghosts and predictions as solid shapes.

    python -m scripts.reporting.render_rollout_demo --output docs/demo
"""

from rigid_sim.paths import MATPLOTLIB_DIR, TEMP_DIR

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile

os.environ['MPLCONFIGDIR'] = str(MATPLOTLIB_DIR)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Polygon
import numpy as np
import torch

from learned_sim.metrics import ARENA_WIDTH, END_FRAME, START_FRAME, episode_particles, scene_error
from rigid_sim.episode_generator import generate_episode
from rigid_sim.rigid_data import SCENE_TYPES, collate, read_shard
from rigid_sim.scene_templates import choose_scene_type
from rigid_sim.shard_io import episode_arrays, pack_shard, write_shard
from scripts.audits.demo_1_1 import world_outline
from submission.predict import Simulator

COLOURS = {'circle': '#3282c6', 'box': '#e6a23c', 'triangle': '#56a66c'}
HISTORY = Simulator.history


def first_test_episodes(seed=4281, search=500):
    found = {}
    for index in range(search):
        kind = choose_scene_type(seed=seed, split='test', index=index)
        if kind not in found:
            found[kind] = (index, generate_episode(kind, seed=seed, split='test', index=index))
        if len(found) == len(SCENE_TYPES):
            return {kind: found[kind] for kind in SCENE_TYPES}
    raise RuntimeError('Not every scene type appeared in the searched test indices.')


@torch.inference_mode()
def rollout(simulator, episodes):
    items = [{'scene': ep, 'episode': e, 't': START_FRAME - 1, 'n_history': HISTORY,
              'poses': torch.from_numpy(ep.traj[:, START_FRAME - HISTORY:END_FRAME])}
             for e, ep in enumerate(episodes)]
    batch = collate(items)
    history, mask = batch['history'].clone(), batch['mask']
    scenes = [replace(ep, traj=None) for ep in episodes]
    predictions = np.empty((len(episodes), 4, END_FRAME - START_FRAME, 3))
    for k in range(END_FRAME - START_FRAME):
        prediction = simulator.step({'history': history.clone(), 'mask': mask, 'scenes': scenes}).cpu().double()
        predictions[:, :, k] = prediction.numpy()
        feedback = torch.where(mask[:, :, None], prediction.float(), 0.0)
        history = torch.cat((history[:, :, 1:], feedback[:, :, None]), dim=2)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', type=Path, default=Path('docs/demo'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--stride', type=int, default=3, help='Simulation frames per GIF frame.')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    chosen = first_test_episodes()
    TEMP_DIR.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TEMP_DIR) as tmp:
        shard = Path(tmp) / 'demo.npz'
        write_shard(shard, pack_shard([episode_arrays(acc) for _, acc in chosen.values()]))
        episodes = read_shard(shard)
    for (kind, (index, accepted)), ep in zip(chosen.items(), episodes):
        assert ep.scene_type == kind and np.array_equal(ep.traj, accepted.data['traj'].astype(np.float32))

    simulator = Simulator(Path('submission'), device=args.device)
    predictions = rollout(simulator, episodes)

    summary = {}
    full = {}
    for (kind, (index, _)), ep, pred in zip(chosen.items(), episodes, predictions):
        n = len(ep.dynamic)
        errors = scene_error(pred[:n], ep.traj[:, START_FRAME:END_FRAME], episode_particles(ep))
        summary[kind] = {'test_index': index, 'episode_rollout_error_percent':
                         float(errors.mean() * 100 / ARENA_WIDTH)}
        # Frames 0..9 are given truth; the model owns 10..299.
        full[kind] = np.concatenate([ep.traj[:, :START_FRAME], pred[:n]], axis=1)

    fig, axes = plt.subplots(2, 4, figsize=(12, 6.2), layout='constrained')
    fig.patch.set_facecolor('white')
    panels = []
    for ax, (kind, (index, accepted)) in zip(axes.flat, chosen.items()):
        scene, truth, predicted = accepted.generated.scene, accepted.data['traj'], full[kind]
        ax.set(xlim=(-5.1, 5.1), ylim=(-1.1, 7.7), aspect='equal', xticks=[], yticks=[])
        title = ax.set_title(kind, fontsize=11)
        indices = {body.name: i for i, body in enumerate(scene.dynamic)}
        artists = []
        for body in scene.bodies:
            if body.static:
                patch = (Circle(body.pose()[:2], body.radius) if body.kind == 'circle'
                         else Polygon(world_outline(body, body.pose())))
                patch.set(facecolor='#c9ced4', edgecolor='#555555')
                ax.add_patch(patch)
                continue
            colour = COLOURS[body.kind]
            layers = []
            for source, style in ((truth, dict(facecolor='none', edgecolor=colour, linestyle='--',
                                                   linewidth=1.2, alpha=0.9)),
                                  (predicted, dict(facecolor=colour, edgecolor='#222222', alpha=0.85))):
                pose = source[indices[body.name], 0]
                patch = Circle(pose[:2], body.radius, **style) if body.kind == 'circle' else \
                    Polygon(world_outline(body, pose), **style)
                ax.add_patch(patch)
                layers.append((source, patch))
            artists.append((body, indices[body.name], layers))
        joints = []
        for joint in scene.hinges + scene.pins:
            marker, = ax.plot([], [], marker='o' if joint.body_b else '^', markersize=5, zorder=5,
                              markerfacecolor='white' if joint.body_b else 'black', markeredgecolor='black')
            joints.append((indices[joint.body_a.name], np.asarray(joint.local_a, dtype=float), marker))
        panels.append((kind, title, artists, joints))
    legend = axes.flat[7]
    legend.axis('off')
    legend.text(0.02, 0.95,
                'Learned simulator vs. true physics\n\n'
                'Solid: frozen submission model\n'
                'Dashed outline: Box2D ground truth\n'
                'White circle: hinge   Black triangle: pin\n\n'
                'Frames 0-9 are given; from frame 10\n'
                'the model feeds back its own\n'
                'predictions for 290 steps (4.8 s).\n\n'
                'First test-split episode of each\n'
                'scene type, not hand-picked.\n'
                'Per-episode rollout error in titles.',
                transform=legend.transAxes, va='top', fontsize=9.5, linespacing=1.4)

    def update(frame):
        for kind, title, artists, joints in panels:
            phase = 'given' if frame < START_FRAME else 'rollout'
            title.set_text(f'{kind}  |  {frame / 60:.2f} s {phase}  |  '
                           f'ER {summary[kind]["episode_rollout_error_percent"]:.1f}%')
            for body, i, layers in artists:
                for source, patch in layers:
                    pose = source[i, frame]
                    if body.kind == 'circle':
                        patch.center = pose[:2]
                    else:
                        patch.set_xy(world_outline(body, pose))
            for i, local, marker in joints:
                x, y, angle = full[kind][i, frame]
                c, s = np.cos(angle), np.sin(angle)
                point = local @ np.array([[c, s], [-s, c]]) + (x, y)
                marker.set_data([point[0]], [point[1]])

    update(END_FRAME - 1)
    fig.savefig(args.output / 'rollout_final.png', dpi=110)
    frames = list(range(0, END_FRAME, args.stride)) + [END_FRAME - 1] * 8
    animation = FuncAnimation(fig, update, frames=frames, interval=1000 * args.stride / 60)
    animation.save(args.output / 'rollout.gif', writer=PillowWriter(fps=round(60 / args.stride)), dpi=80)
    plt.close(fig)
    (args.output / 'rollout_demo.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
