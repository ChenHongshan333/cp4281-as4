<h1 align="center">2D Rigid-Body Physics with an Interaction Network</h1>

<p align="center"><b>CP4281 (AI for Graphics, AY2026/27 Semester 1) Assignment 4</b></p>

<p align="center">
  <a href="reports/part1_and_part2_combined_report.pdf"><img alt="Report (PDF)" src="https://img.shields.io/badge/Report-PDF-B31B1B?style=for-the-badge&logo=adobeacrobatreader&logoColor=white"></a>
  <a href="reports/part1/report.md"><img alt="Part 1 report (Markdown)" src="https://img.shields.io/badge/Part_1-Markdown-24292F?style=for-the-badge&logo=markdown&logoColor=white"></a>
  <a href="reports/part2/report.md"><img alt="Part 2 report (Markdown)" src="https://img.shields.io/badge/Part_2-Markdown-24292F?style=for-the-badge&logo=markdown&logoColor=white"></a>
  <a href="docs/demo/rollout.gif"><img alt="Demo" src="https://img.shields.io/badge/Demo-Rollouts-C2410C?style=for-the-badge"></a>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white">
  <img alt="Box2D v3.1" src="https://img.shields.io/badge/Box2D-v3.1-555555?style=flat-square">
  <img alt="Slurm" src="https://img.shields.io/badge/Slurm-cluster-76B900?style=flat-square&logo=nvidia&logoColor=white">
</p>

<p align="center">
  <img src="docs/demo/rollout.gif" alt="Learned simulator rollouts (solid) overlaid on Box2D ground truth (dashed) for seven scene types" width="100%">
</p>
<p align="center"><sub><b>Learned simulator vs. true physics.</b> Solid shapes come from the frozen submission model; dashed outlines are the Box2D ground truth. Frames 0–9 are ground truth. From frame 10 the model feeds its own predictions back for 290 steps (4.8 s), using a four-frame history. Each panel is the first test-split episode of its scene type, not hand-picked.</sub></p>

<details>
<summary><b>Part 1 dataset preview:</b> the seven scene types from the generator</summary>
<p align="center"><img src="docs/demo/dataset_seven_scenes.gif" alt="Seven generated scene types" width="90%"></p>
</details>

This project replaces a 2D rigid-body physics engine with a neural network. **Part 1** builds a Box2D data generator that represents rigid bodies as particles and produces a quality-checked dataset of 100,000 episodes. **Part 2** trains an interaction network that predicts every body's next pose from four past poses and the scene, then rolls whole episodes out on its own.

## Contents

- [Highlights](#highlights)
- [Report](#report)
- [Repository layout](#repository-layout)
- [Reproduction guide](#reproduction-guide)
  - [Overview](docs/REPRODUCE.md#overview)
  - [The idea: rigid bodies as particles](docs/REPRODUCE.md#the-idea-rigid-bodies-as-particles)
  - [Conventions](docs/REPRODUCE.md#conventions)
  - [Part 1 · Data generation (40 points)](docs/REPRODUCE.md#part-1--data-generation-40-points)
  - [Part 2 · Learned simulator (60 points)](docs/REPRODUCE.md#part-2--learned-simulator-60-points)
  - [Grading](docs/REPRODUCE.md#grading)

## Highlights

- **Data generation (Part 1).** Seven scene templates (drop, stack, chain, articulated, pinned, ramp, collide) with hinges, pins and up to four dynamic bodies. Every body is represented by deterministic particles whose masses match its mass and moment of inertia. Episodes are filtered by quality checks. The result is 100,000 episodes (90k / 5k / 5k), each 300 frames at 60 Hz, in 100 shards that all passed audit.
- **Learned simulator (Part 2).** A shared body encoder with three rounds of message passing between neighbouring bodies, using contact and hinge features on each edge. It has 80,451 parameters and predicts corrections to a constant-motion-plus-gravity step. A small position solve keeps hinges and pins attached, without calling any physics engine.
- **Results on the 5,000-episode test split.**

| Model | One-step E1 ↓ (target < 1/6) | Rollout error ER ↓ |
|---|---:|---:|
| MLP (first submission candidate) | 0.3215 | 12.19% |
| **Interaction network (final)** | **0.1328** | **8.00%** |

<sub>E1 is the model's total one-step error divided by that of a constant-motion-plus-gravity baseline. ER is the median, over episodes, of the mean particle error across a 290-step rollout, as a percentage of the 8 m arena width.</sub>

## Report

The combined [report (PDF)](reports/part1_and_part2_combined_report.pdf) contains Part 1 (generator implementation, dataset composition and quality, parameter sampling and coverage) and Part 2 (model and representation, training and selection, test evaluation, runtime and limitations). The Markdown sources are [Part 1](reports/part1/report.md) and [Part 2](reports/part2/report.md).

## Repository layout

| Directory | Contents |
|---|---|
| `rigid_sim/` | Physics, scene and particle generation, quality checks, shard I/O and the assignment data reader. |
| `learned_sim/` | Part 2 model, inference interface and evaluation. |
| `scripts/` | Entry points (`python -m scripts.<name>`). `audits/`, `benchmarks/` and `reporting/` group the supporting tools. |
| `tests/` | Unit and integration tests. |
| `cluster/` | Slurm batch scripts. |
| `reports/` | Part 1 and Part 2 reports, figures, frozen selections and verified final scores. |
| `docs/` | Demo media and the [full project log](docs/REPRODUCE.md). |

The demo GIF is produced by `python -m scripts.reporting.render_rollout_demo`. That script needs the packaged `submission/` bundle with the model weights, which is not tracked by Git.

## Reproduction guide

The complete project log has been moved to **[docs/REPRODUCE.md](docs/REPRODUCE.md)**. It follows the assignment's structure and records every verified command, artifact path, ablation and result.
