# Neural Rigid-Body Simulator

## Overview

Project log following the structure of [assignment.md](assignment.md). As work progresses, record verified reproduction commands, artifact paths, and results needed for the reports in the relevant sections.

Status: section 1.1 implemented and verified locally. Random data generation and model training have not started. Continue to subsequent sections only after the current section is complete and the user requests the next step.

## The idea: rigid bodies as particles

TODO: generate rigid-body particles using the prescribed rules. Decide the model representation through experiments.

## Conventions

Use SI units, upward y, and gravity `(0, -10)`. Poses are centre-of-mass `(x, y, θ)` with unwrapped angles.

## Part 1 · Data generation (40 points)

### What you will produce

Target: 100,000 episodes, split into 90,000/5,000/5,000 for train/val/test. Record 300 frames per episode, store 1,000 episodes per `.npz` shard, and save settings in `meta.json`.

Reproduction commands and artifacts: pending implementation. Preserve the global seed and each episode's split, index, and attempt for reproducibility.

### 1.1 The physical system

Environment: reuse `D:\conda-envs\cp4281-as1` (Python 3.11.16, NumPy 1.26.4, Matplotlib 3.11.1, PyTorch 2.7.1+cu126). Only `pyb2d3==0.11.1` was added; the other packages were retained. Section 1.1 runs locally on CPU; GPU execution has not been tested. Bulk generation and training locations remain undecided.

Install the missing dependency in the existing environment (already completed; 1.3 MB wheel). Keep temporary files on D: and disable pip caching. Discuss any additional downloads before installing them.

```powershell
$env:TMP = Join-Path (Get-Location).Path '.tmp'
$env:TEMP = $env:TMP
New-Item -ItemType Directory -Path $env:TMP -Force | Out-Null
& 'D:\conda-envs\cp4281-as1\python.exe' -m pip install --disable-pip-version-check --no-cache-dir --no-deps --only-binary=:all: pyb2d3==0.11.1
```

Implementation: [physical_system.py](physical_system.py) creates the 12 × 1 m ground at `(0, -0.5)` and 1 × 8 m walls at `(±4.5, 3.5)`. Bodies have one circle, box, or triangle shape; triangle vertices are recentered and ordered counter-clockwise. Hinges use coincident local anchors with connected-body collisions enabled. Pins use a shapeless static anchor. Bodies are created before hinges, then the pin; hinge cycles and multiple pins are rejected.

Reproduce the six deterministic checks and previews (PowerShell, project root):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B demo_1_1.py --gif
```

Artifacts: `outputs/section_1_1/` contains per-scene trajectories, `summary.json`, `initial_scenes.png`, `final_scenes.png`, `falling_ball_height.png`, and `preview.gif`. Omit `--gif` to skip animation rendering. Matplotlib caches are stored under `.tmp/` on D:.

Results: all six checks passed: falling ball, three shapes, hinge, pinned lever contacting the ground, wall collisions, and a static ramp. Each records 300 frames at 60 Hz, starting with the initial state. Checks cover finite poses, stationary arena bodies, ground/wall containment, positive mass/inertia, centred shapes, and disabled sleeping.

| Report result | Measured value |
|---|---:|
| Resting ball centre height (radius 0.2 m) | 0.1999957 m |
| Maximum hinge gap | 1.970 mm |
| Maximum pin drift | 0.385 mm |
| Maximum ground penetration across these checks | 0.227 mm |
| Maximum wall penetration across these checks | 0.0076 mm |
| Circle / box / triangle masses at density 1.5 kg/m² | 0.188496 / 0.300000 / 0.270000 kg |

Scope: these checks use fixed, initially non-overlapping placements. Random placement/rejection, particle-indexed attachments, full episode QA, and the final dataset shard format remain for their respective sections. The preview `.npz` files are validation artifacts, not training shards.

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
