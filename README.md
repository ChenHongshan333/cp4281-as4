# Neural Rigid-Body Simulator

## Overview

Project log following the structure of [assignment.md](assignment.md). As work progresses, record verified reproduction commands, artifact paths, and results needed for the reports in the relevant sections.

Status: requirements reviewed; generator, dataset, and model not yet implemented. Next: simulate one falling ball, record 300 frames, and inspect its height over time.

## The idea: rigid bodies as particles

TODO: generate rigid-body particles using the prescribed rules. Decide the model representation through experiments.

## Conventions

Use SI units, upward y, and gravity `(0, -10)`. Poses are centre-of-mass `(x, y, θ)` with unwrapped angles.

## Part 1 · Data generation (40 points)

### What you will produce

Target: 100,000 episodes, split into 90,000/5,000/5,000 for train/val/test. Record 300 frames per episode, store 1,000 episodes per `.npz` shard, and save settings in `meta.json`.

Reproduction commands and artifacts: pending implementation. Preserve the global seed and each episode's split, index, and attempt for reproducibility.

### 1.1 The physical system

TODO: implement the ground, two walls, and one falling ball; extend to multiple objects, hinges, and pins after validation.

Report: scene construction and placement methods for avoiding overlaps — pending.

### 1.2 Recommended settings

TODO: sample shapes, sizes, density, friction, and restitution within the specified ranges, and enforce the mass-ratio limit.

Report: actual sampling distributions, ranges, and histogram paths — pending.

### 1.3 Scene types

TODO: implement `drop`, `stack`, `chain`, `articulated`, `pinned`, `ramp`, and `collide`.

Report: scene-type, object-count (1–4), hinge/pin, and shape percentages for each split — pending data generation.

### 1.4 Particles

TODO: implement deterministic boundary/interior sampling with at most 256 particles per object; assign positive masses reproducing total mass, centre of mass, and inertia.

Report: sampling and mass-solving methods, numerical errors, and validation commands — pending.

### 1.5 Simulation settings

Required settings: `pyb2d3==0.11.1` (Box2D v3.1), recording at 60 Hz. Between recorded frames, run eight `1/480 s` steps with two sub-steps each. Disable sleeping and use contact tuning `(120, 10, 3)`.

Environment setup, single-scene validation, and bulk generation commands: pending implementation and verification.

### 1.6 Quality checks

TODO: check hinge gap, pin drift, penetration, speed, bounds, and non-finite values; save QA metrics for accepted episodes.

Report: rejection counts and percentages of total attempts by reason, plus quality statistics for accepted episodes — pending.

### 1.7 Loading the data in PyTorch

TODO: save the provided `Episode`, `read_shard`, `RigidBodyDataset`, and `collate`; verify shard reading/writing and batch shapes.

Data-loading validation commands: pending.

### 1.8 What to submit

Submit a report of at most three pages covering generation methods, dataset percentages, parameter distributions, and histograms. Part 1 requires no code or dataset submission.

Report and figure paths: pending.

## Part 2 · Learned simulator (60 points)

TODO: choose 1–10 history frames, train a next-frame pose predictor, and validate autoregressive rollouts.

Model design, training commands, configuration, random seeds, and weight paths: pending.

### 2.1 Interface

TODO: implement `Simulator` in `submission/predict.py`, declare `history`, and return a `(B, 4, 3)` pose tensor from `step(batch)`.

Interface validation commands: pending.

### 2.2 Rules

Train only on data from our own generator. Inference must use the trained neural network, without calling a physics engine or retaining motion state across calls.

Actual dependencies, GPU memory usage, and average inference time for batches of 256 scenes: pending.

### 2.3 Metrics

Evaluation commands, test-set version, and evaluation random seeds: pending.

#### Error of one object

Compute mean corresponding-particle distance between predicted and true poses using the prescribed particles, then average equally over dynamic objects.

#### The baseline

Extrapolate the previous two poses with gravity, using the same evaluation windows as the model.

#### One-frame error E1 (a ratio, no unit)

Compute the ratio of total model error to total baseline error, rather than averaging per-window ratios. Own test-split result: pending measurement.

#### Rollout error ER (% of the arena width)

Roll out frames 10–299, divide each episode's mean error by 8 m, and take the median. Own test-split result and error-over-time plot path: pending measurement.

#### What the grader passes to `step()`

TODO: verify single-step inputs with true history and rollout inputs progressively replaced by predictions; support `scene.traj = None`.

### 2.4 What to submit

Submit `submission/` containing `predict.py`, weights, and `requirements.txt`, plus a report of at most four pages covering the model, training, E1, ER, and rollout error curve.

Final packaging and reproduction commands, and report path: pending.

## Grading

Part 1: report 25 points, oral exam 15 points. Part 2: oral exam 15 points; E1 < 1/3 earns 10 points, E1 < 1/6 earns 25 total; ER ranking earns up to 20 points.
