# Neural Rigid-Body Simulator: full project log

[← Back to the project page](../README.md)

## Contents

- [Overview](#overview)
- [The idea: rigid bodies as particles](#the-idea-rigid-bodies-as-particles)
- [Conventions](#conventions)
- [Part 1 · Data generation (40 points)](#part-1--data-generation-40-points)
  - [What you will produce](#what-you-will-produce)
  - [1.1 The physical system](#11-the-physical-system)
  - [1.2 Recommended settings](#12-recommended-settings)
  - [1.3 Scene types](#13-scene-types)
  - [1.4 Particles](#14-particles)
  - [1.5 Simulation settings](#15-simulation-settings)
  - [1.6 Quality checks](#16-quality-checks)
  - [1.7 Loading the data in PyTorch](#17-loading-the-data-in-pytorch)
  - [1.8 What to submit](#18-what-to-submit)
- [Part 2 · Learned simulator (60 points)](#part-2--learned-simulator-60-points)
  - [2.1 Interface](#21-interface)
  - [2.2 Rules](#22-rules)
  - [2.3 Metrics](#23-metrics)
  - [2.4 What to submit](#24-what-to-submit)
- [Grading](#grading)


## Overview

Project log following the structure of [assignment.md](../assignment.md). As work progresses, record verified reproduction commands, artifact paths, and results needed for the reports in the relevant sections.

Status: complete and submitted. The formal 100,000-episode dataset passed audit in all 100 shards. The final Part 2 interaction model (H4, step 47,500) scored own-test E1 0.13276947 and ER 7.99563323% (job 1079455); the original MLP (E1 0.32145235, ER 12.19372345%) is retained as a backup. Final reports: Part 1 three pages, Part 2 four pages, plus the [combined PDF](../reports/part1_and_part2_combined_report.pdf).

Repository layout:

| Directory | Contents |
|---|---|
| `rigid_sim/` | Reusable physics, scene/particle generation, QA, shard I/O and the unchanged assignment reader. |
| `learned_sim/` | Part 2 model, inference interface and runtime requirements, maintained as development sources. |
| `submission/` | Generated standalone hand-in bundle; created only when packaging weights, ignored by Git. |
| `scripts/` | Module entry points; `audits/`, `benchmarks/` and `reporting/` group their respective tools. |
| `tests/` | All unit and integration tests. |
| `cluster/` | Slurm batch scripts. |
| `reports/part1/` | English report, editable prose template and requirement checklist. |
| `reports/part2/` | English report draft, frozen selection, verified final scores, report figures and submission readiness checklist. |
| `figures/` | Original assignment illustrations. |
| `outputs/` | Generated figures, statistics and local benchmark data; ignored by Git. |
| `.tmp/` | Temporary files and Matplotlib caches on the project drive; ignored by Git. |

Run commands from the project root with `python -m ...`; no project installation is required. [paths.py](../rigid_sim/paths.py) defines shared paths. The main generation command is `python -m scripts.generate_dataset`; report generation is `python -m scripts.reporting.build_part1_report`. Run all tests with:

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest discover -s tests -t . -v
```

Restructure validation: all 63 tests and 12 CLI help checks passed. Seven accepted episodes (one per template) retained identical array bytes, QA values and attempt numbers. The assignment reader retained its exact original bytes; assignment text and existing data-file hashes were unchanged. The report regenerated at its new location with unchanged prose, equations and statistics. The current cluster bundle uses a fresh `repo/` checkout and reuses the existing environment/data directories.

## The idea: rigid bodies as particles

Deterministic rigid-body particles and positive moment-matching masses are implemented in section 1.4. The selected H4 Part 2 model predicts rigid-body poses using shared body encoders and message passing; particle positions define its training loss and evaluation metrics. The original MLP is retained separately.

## Conventions

Use SI units, upward y, and gravity `(0, -10)`. Poses are centre-of-mass `(x, y, θ)` with unwrapped angles.

## Part 1 · Data generation (40 points)

### What you will produce

Target: 100,000 episodes, split into 90,000/5,000/5,000 for train/val/test. Record 300 frames per episode, store 1,000 episodes per `.npz` shard, and save settings in `meta.json`.

The formal dataset is stored on the cluster at `~/cp4281-as4/data/rigid_v1/`; reproduction commands, benchmark results, and full-run results are recorded in 1.7. The global seed and each episode's split, index, and attempt are recorded for reproducibility.

### 1.1 The physical system

Environment: reuse `D:\conda-envs\cp4281-as1` (Python 3.11.16, NumPy 1.26.4, Matplotlib 3.11.1, PyTorch 2.7.1+cu126). Only `pyb2d3==0.11.1` was added; the other packages were retained. Section 1.1 runs locally on CPU; GPU execution has not been tested. Formal generation later completed on the cluster; training has not started.

Install the missing dependency in the existing environment (already completed; 1.3 MB wheel). Keep temporary files on D: and disable pip caching. Discuss any additional downloads before installing them.

```powershell
$env:TMP = Join-Path (Get-Location).Path '.tmp'
$env:TEMP = $env:TMP
New-Item -ItemType Directory -Path $env:TMP -Force | Out-Null
& 'D:\conda-envs\cp4281-as1\python.exe' -m pip install --disable-pip-version-check --no-cache-dir --no-deps --only-binary=:all: pyb2d3==0.11.1
```

Implementation: [physical_system.py](../rigid_sim/physical_system.py) creates the 12 × 1 m ground at `(0, -0.5)` and 1 × 8 m walls at `(±4.5, 3.5)`. Bodies have one circle, box, or triangle shape; triangle vertices are recentered and ordered counter-clockwise. Hinges use coincident local anchors with connected-body collisions enabled. Pins use a shapeless static anchor. Bodies are created before hinges, then the pin; hinge cycles and multiple pins are rejected.

Reproduce the six deterministic checks and previews (PowerShell, project root):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.demo_1_1 --gif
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

Scope: these six checks use fixed, initially non-overlapping placements. Sections 1.2–1.4 add parameter sampling, seven randomized templates, and particle-indexed attachments; section 1.6 filters episodes by quality. The dataset shard format is implemented in 1.7. Preview `.npz` files are validation artifacts, not training shards.

### 1.2 Recommended settings

Implementation: [parameters.py](../rigid_sim/parameters.py) samples object parameters from a caller-supplied NumPy RNG, rejects invalid shapes without changing the selected kind, and adjusts densities to enforce a maximum mass ratio of 50. No additional packages were installed.

| Parameter | Sampling rule |
|---|---|
| Shape kind | Circle, box, triangle with equal probability; scene-specific overrides are defined in 1.3. |
| Circle radius | Log-uniform, 0.1–0.5 m. |
| Box half-extents | Independently log-uniform, 0.1–0.5 m; reject aspect ratio > 4. |
| Triangle | Circumradius log-uniform, 0.18–0.6 m; three independent uniform angles on the circle, sorted counter-clockwise; recenter at centroid. Reject minimum angle < 20°. |
| Minimum size | Reject thickness < 0.2 m or area < π × 0.1² m². Triangle thickness is its smallest altitude. |
| Density | Log-uniform, 0.5–4 kg/m²; multiply the lightest object's density by 1.5, capped at 4, until the ratio holds; if already capped, divide the heaviest density by 1.5, floored at 0.5. Recompute lightest/heaviest after each adjustment. |
| Friction | Objects: uniform 0.1–1.0; shared arena surface: uniform 0.3–1.0. |
| Restitution | Zero with probability 0.3; otherwise uniform 0–0.6. Static surfaces remain zero. |
| Object count | Uniform integer 1–4 for this generic audit only; scene-specific counts are defined in 1.3. |

Placement helpers compute shape distances, including rotated polygons and circles. `add_sampled_body` rejects proposals with less than 2 cm clearance before creating a Box2D body. `stack_position` sets a 5 mm vertical gap; touching hinge placements use zero clearance and are checked for penetration ≤ 0.1 mm. Hinges must use boundary points, and pins must lie inside or on the body. Tree structure, one-pin limit, and free revolute joints are enforced. Particle-index membership is validated in 1.4; scene-specific position and velocity draws are defined in 1.3.

Reproduce using the existing environment (PowerShell, project root):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest -v tests.test_parameters
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.audit_1_2 --scenes 5000 --seed 4281
```

Validation: all 9 tests passed, including analytic clearance cases, stack spacing, extreme mass-ratio correction, seed reproducibility, sampled geometry/mass agreement with Box2D, and invalid attachment rejection. All six section 1.1 checks also passed after the attachment changes.

Audit artifacts: [parameter histograms](../outputs/section_1_2/parameter_histograms.png), [summary](../outputs/section_1_2/summary.json), and [sample parameters](../outputs/section_1_2/samples.csv). These are 5,000 parameter groups containing 12,468 objects, not simulated episodes or the final train/val/test statistics.

| Report result (seed 4281) | Measured value |
|---|---:|
| Circle / box / triangle | 33.373% / 33.895% / 32.732% |
| Groups with 1 / 2 / 3 / 4 objects | 25.12% / 24.94% / 25.40% / 24.54% |
| Zero restitution | 30.165% |
| Maximum mass ratio | 49.9374 |
| Groups needing density correction | 0.42% (26 total adjustments) |
| Minimum accepted thickness / area / triangle angle | 0.200015 m / 0.031427 m² / 20.0118° |
| Circle radius range | 0.100018–0.499960 m |
| Box hx / hy ranges | 0.100007–0.499941 m / 0.100012–0.499887 m |
| Triangle circumradius range | 0.180024–0.599989 m |
| Final density range | 0.500220–3.999432 kg/m² |
| Object / arena friction ranges | 0.100004–0.999933 / 0.300022–0.999888 |
| Restitution range | 0–0.599954 |

Shape proposals: 21,550; rejected: 9,082 (42.144%). First failure reasons: triangle angle 7,349; minimum thickness 1,663; box aspect ratio 70; minimum area 0. These are shape-sampling rejections, not section 1.6 episode QA rejections. Accepted triangle radii are conditioned by angle/size rejection, so their histogram need not remain log-uniform; density corrections likewise alter the proposal distribution.

### 1.3 Scene types

Implementation: [scene_templates.py](../rigid_sim/scene_templates.py) builds initial-state plans, rejects invalid placements, adjusts masses, and then creates Box2D bodies and attachments in order. `generate_scene()` chooses each template with probability 1/7 unless a type is supplied. All work uses the existing local CPU environment; no packages were added.

| Template | Initial-state sampling |
|---|---|
| `drop` | 1–4 objects; centre x uniform ±2.5 m, y uniform 0.5–3.5 m subject to clearance; each velocity component uniform ±2 m/s, spin uniform ±3 rad/s. |
| `stack` | 2–4 objects; kind probabilities box/circle/triangle = 0.8/0.1/0.1; tilt uniform ±0.1 rad; base x uniform ±1 m. Subsequent objects have a 5 mm vertical gap and a uniform sideways shift up to 35% of the lower width. For 3–4 objects, a 50% branch replaces the last stacked object with a projectile at 3–6 m/s. |
| `chain` | 1–4 objects; root pinned at x uniform ±1.2 m and y uniform 2.5–4 m. Each later object hinges to the previous one, with attachment directions within ±0.35 rad of downward. Group spin is uniform ±3 rad/s about the pin. |
| `articulated` | 2–4 objects; root centre x uniform ±2.5 m, y uniform 2–3.5 m. Each later object attaches to a uniformly selected earlier object in a random direction. Group translation components are uniform ±2 m/s; spin uniform ±2 rad/s about the mass-weighted centre. |
| `pinned` | One pinned lever plus 1–3 free objects. A 70% branch uses a box of length uniform 0.7–1 m and aspect ratio uniform 3–4, conditioned on thickness ≥ 0.2 m. Lever centre/pin: x uniform ±0.6 m, y uniform 0.65–1.1 m, tilt uniform ±0.15 rad. Each free object either drops from y uniform 1.7–3.5 m or is thrown at 2–5 m/s, with equal probability. |
| `ramp` | 1–3 objects; ramp length uniform 2–3.5 m, slope uniform 10–40°, mirrored with equal probability. Objects start 2 cm above the face to respect initial clearance; boxes align with the slope. Each object has a 50% chance of downhill speed uniform 0–1.5 m/s. |
| `collide` | Equal-probability modes: 2–4 objects launched from both sides at 2–6 m/s toward a common meeting point; or one projectile at 3–7 m/s aimed at 1–3 stationary objects initially 2 cm above the ground. |

Counts are uniform integers within each template's range before placement rejection. Free orientations are uniform ±π unless the table specifies alignment/tilt. Projectile proposals choose a side uniformly, speed uniformly in the listed range, elevation uniform −0.15–0.25 rad, and centre |x| uniform 2.3–3.1 m (2.5–3.1 m for `collide` projectiles); start height is derived from the ballistic target and accepted only within 0.3–6 m. Head-on objects share a meeting time uniform 0.5–0.9 s and meeting point x uniform ±0.3 m, y uniform 0.6–1.3 m, with placements rejected outside the speed/clearance limits. Accepted distributions are therefore conditional on placement validity.

Hinges align supporting boundary points without overlap, using polygon corners or evenly spaced circle points. Pins use a root boundary point (`chain`) or centroid (`pinned`). Group velocities include `ω × offset`, keeping initial hinge velocities consistent; individual body speeds can exceed the sampled group translation. Section 1.4 provides particle masses and attachment indices; boundary anchors now use the same serialized geometry convention. This audit was rerun after integration.

Reproducibility: RNG keys are `(seed, split_code, index, attempt)` with train/val/test codes 0/1/2. Reserved attempt `2**32-1` selects the template independently and keeps it fixed during layout retries. `replay_scene(scene_type, seed=..., split=..., index=..., attempt=...)` directly rebuilds a saved attempt. Preview JSON files contain these keys and complete initial parameters.

Reproduce the tests, audit, and seven-scene animation (PowerShell, project root):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest -v tests.test_parameters tests.test_scene_templates
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.audit_1_3 --per-type 50 --split-size 140 --rollouts-per-type 5 --gif
```

Validation: all 15 tests passed. Checks include per-template parameter ranges, initial clearance, connection structure, consistent joint velocities, reachable variants, independent splits, and identical replayed 300-frame trajectories, including a retried ramp placement.

Artifacts in `outputs/section_1_3/`: [seven-scene GIF](../outputs/section_1_3/seven_scenes.gif), [initial scenes](../outputs/section_1_3/initial_scenes.png), [distributions](../outputs/section_1_3/scene_distributions.png), [summary](../outputs/section_1_3/summary.json), and [initial parameters](../outputs/section_1_3/initial_parameters.csv). Each template also has a preview `.npz` trajectory and `_initial.json` recipe. These are audit/preview files, not final dataset shards.

| Report result (seed 4281) | Measured value |
|---|---:|
| Forced-template initial-state audit | 50 per type; 350 states, 865 objects |
| Additional random initial states | 140 per split; all seven types in each split |
| Forced-audit states with 1 / 2 / 3 / 4 objects | 15.143% / 43.714% / 20.000% / 21.143% |
| Forced-audit circle / box / triangle objects | 30.636% / 39.884% / 29.480% |
| Forced-audit states with hinges / pins | 24.571% / 28.571% |
| Projectile stacks among eligible stacks | 15 / 25 |
| Special long-lever branch | 40 / 50 |
| Initially sliding ramp objects | 35 / 87 |
| Head-on / projectile collision modes | 25 / 25 |
| Forced-audit layout attempts / rejected layouts | 351 / 1 |
| Completed rollouts | 35 × 300 frames; all finite, static bodies stationary |
| Maximum hinge gap / pin drift in those rollouts | 13.547 mm / 1.860 mm |
| Rollouts with hinge gap or pin drift > 2 cm | 0 |

Per-template object/shape/attachment percentages and per-split scene percentages are in `summary.json`; parameter histograms cover positions, velocities, spins, ramp dimensions, lever dimensions, stack tilt/offset, and projectile speeds. These small audit proportions fluctuate around their configured probabilities and must be recomputed on the final dataset for the report. Full quality checks and episode rejection accounting are implemented in 1.6.

### 1.4 Particles

Implementation: [particles.py](../rigid_sim/particles.py), using only the existing NumPy installation. Geometry is rounded to the dataset's float32 radius/vertices before sampling; positions and mass fitting use float64. Sampling original and reloaded geometry therefore gives identical positions and numbering.

Sampling and ordering:

- Boundary first: circles start at +x and proceed counter-clockwise, with `max(8, ceil(2πr / 0.05))` points. Polygons start at stored vertex 0; each edge has `ceil(length / 0.05)` equal segments, including each corner once.
- Interior next: a grid `h × (integer x, integer y)` centred at the origin, keeping points at least `h/2` inside the outline. Sort by y, then x.
- Start with `h = 0.050 m`. If the total exceeds 256, use the first fitting spacing in **1 mm increments**. The assignment does not specify an increment; this convention matches its radius-0.45 m example: **250 points at h = 0.053 m**. Boundary positions remain unchanged.

Mass fitting: use a three-variable Newton solve with positive softmax weights to match total mass, zero first moment, and the Box2D centre-of-mass inertia:

```text
sum(m_i) = M
sum(m_i * p_i) = (0, 0)
sum(m_i * |p_i|²) = I
```

Features are `(x/L, y/L, |p|²/L²)`, where `L` is the largest particle distance from the origin. The Hessian is their weighted covariance. Final checks require positive masses and all relative moment errors < 1e-6; centroid error is normalized by `L` because its target is zero.

Integration: `GeneratedScene.particle_data` contains particle sets in dynamic-body order, episode body indices, and `hinge_body`, `hinge_particle`, `hinge_local`, `pin_body`, `pin_particle`, `pin_local`, and `pin_world` arrays. Hinges require boundary indices; pins may use boundary or interior indices. Dataset-facing validation rejects anchors that are not at sampled particles. Shard serialization is implemented in 1.7.

Reproduce (PowerShell, project root):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest -v tests.test_parameters tests.test_scene_templates tests.test_particles
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.audit_1_4 --samples 3000 --per-type 20 --seed 4281
```

Validation: all 23 tests passed, including boundary spacing/corners, complete interior grids, first-fitting spacing, serialization round trips, positive masses against Box2D moments, invalid-anchor rejection, and attachment indices across all seven templates. The section 1.3 audit and previews were also regenerated.

Artifacts: [particle examples](../outputs/section_1_4/particle_examples.png), [attachment indices](../outputs/section_1_4/attachment_indices.png), [statistics](../outputs/section_1_4/particle_statistics.png), [summary](../outputs/section_1_4/summary.json), and [per-object results](../outputs/section_1_4/objects.csv). `particle_examples.npz` stores the three illustrated point sets and masses.

| Report result (seed 4281) | Measured value |
|---|---:|
| Random object audit | 3,000; 1,000 of each shape |
| Particle count / boundary count ranges | 22–256 / 13–80 |
| Interior spacing range | 0.050–0.067 m |
| Objects requiring a coarser grid | 5.333% |
| Smallest particle mass / body mass | 0.00174535; all masses positive |
| Maximum mass relative error, float64 / float32 | 7.51e-16 / 2.97e-7 |
| Maximum normalized centroid error, float64 / float32 | 6.89e-13 / 4.78e-8 |
| Maximum inertia relative error, float64 / float32 | 2.41e-12 / 2.12e-7 |
| Maximum absolute centroid error, float64 / float32 | 3.96e-13 m / 2.43e-8 m |
| Attachment audit | 140 scenes, 344 dynamic bodies, 60 hinges, 40 pins; all indices valid |

All audited objects satisfy the 256-point limit and 1e-6 moment tolerance, including after positions and masses are cast to float32. These are particle validation results, not final dataset statistics.

### 1.5 Simulation settings

Implementation: [simulation_settings.py](../rigid_sim/simulation_settings.py) centralizes the fixed protocol and checks `pyb2d3==0.11.1` before creating a world. [physical_system.py](../rigid_sim/physical_system.py) records centre-of-mass trajectories and saves/replays construction inputs. No dependencies were added.

| Verified protocol | Value |
|---|---|
| Binding / engine family | `pyb2d3==0.11.1` / Box2D v3.1 |
| Gravity | `(0, -10)` m/s² |
| Recording | 300 frames at 60 Hz; frame 0 is the initial state |
| Between recorded frames | Eight `1/480 s` Box2D steps, two internal sub-steps each |
| Contact tuning | `set_contact_tuning(120, 10, 3)` |
| Sleeping | Disabled for the world, every body, and the shapeless pin anchor |
| Bodies / joints | One shape per stored body; zero linear/angular damping; free revolute joints use binding defaults |
| Creation order | Each body followed by its shape in stored order; hinges in stored order; one shapeless static anchor at the origin; pins in stored order |
| Trajectory | `(D, 300, 3)` float32; centre-of-mass x/y and continuous angle |

Angle recording now accumulates wrapped-angle differences after **each 1/480 s step**, before downsampling to 60 Hz. This preserves full turns when an object rotates more than π between recorded frames.

Replay uses `PhysicalScene.recipe()` and `PhysicalScene.from_recipe()`. Recipes retain the original constructor positions, angles, velocities, shapes, and materials, with protocol/version metadata. The binding's angle readback is not an idempotent constructor input (e.g. input 0.2 becomes approximately 0.20000614 on readback), so exact replay preserves the input angle. Recipes are a full-precision audit format; they are separate from the final float32 shard format in 1.7. Bitwise replay was verified on the current runtime.

Reproduce the tests and seven-template audit (PowerShell, project root):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest -v tests.test_parameters tests.test_scene_templates tests.test_particles tests.test_simulation
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.audit_1_5 --per-type 10 --seed 4281
```

Replay a saved chain directly from disk and compare with its saved trajectory:

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.audit_1_5 --replay outputs/section_1_5/chain_recipe.json
```

Artifacts in `outputs/section_1_5/`: [settings](../outputs/section_1_5/settings.json), [summary](../outputs/section_1_5/summary.json), [creation order](../outputs/section_1_5/creation_order.json), [angle recording check](../outputs/section_1_5/angle_unwrapping.png), and one `_recipe.json` / `_trajectory.npz` pair per template. Standalone replay writes `replayed.npz`.

| Report result (seed 4281) | Measured value |
|---|---:|
| Tests passed | 31 total, including 8 protocol/replay tests |
| Saved-construction replay audit | 70 pairs; 10 per template |
| Bitwise-identical 300-frame trajectories | 70 / 70; maximum pose difference 0 |
| Box2D calls / internal sub-steps per episode | 2,392 / 4,784 |
| Final frame time | 299 / 60 = 4.983333 s |
| Static bodies stationary / sleeping disabled | All audited scenes |
| Positive-spin stress check after 1 s | Continuous angle +290.7695 rad; frame-only unwrapping would give −86.2216 rad |

The spin-300 rad/s stress fixture tests the recorder and is not a training episode. Tests also check actual step/contact API calls, analytic free-flight timing, joint defaults, frame-0 preservation, creation order, and rejection of mismatched recipe protocols or binding versions. Episode quality screening is implemented in 1.6.

### 1.6 Quality checks

Implementation: [quality_checks.py](../rigid_sim/quality_checks.py) provides numeric checks and a live recorded-frame monitor. [episode_generator.py](../rigid_sim/episode_generator.py) supplies `generate_episode(seed=..., split=..., index=...)`, returning only an accepted episode: trajectory in `.data['traj']`, five metrics in `.qa`, and the retained seed/attempt in `.generated`. No dependencies were added.

Checks use the exact assignment limits: hinge gap, pin drift, or penetration > 0.02 m; linear speed > 20 m/s; COM outside x ∈ [−4.2, 4.2], y ∈ [−0.2, 12]; or any non-finite observed value. Equality at the rejection thresholds is allowed. All recorded frames are checked; penetration is measured at frames **0, 4, …, 296** (75 checks).

Hinge/pin gaps use the indexed particles transformed by the live engine. Velocities come directly from Box2D. Penetration uses actual world-space convex outlines, an AABB broad phase, and signed shape distances. All pairs containing a dynamic body are checked, including ground/walls/ramp and hinged neighbours. Static–static pairs are excluded because arena fixtures overlap by design. Rest fraction counts frames where **every** dynamic body has speed < 0.02 m/s and |spin| < 0.05 rad/s.

The pipeline keeps the chosen scene type fixed and increments one shared attempt counter across layout and QA failures. Each rejected attempt stops at its first failing frame; only complete 300-frame passes are retained. The default limit is 100 attempts, with a logged failure if exhausted. Retained fields are `max_hinge_gap`, `max_pin_drift`, `max_penetration`, `max_speed`, and `rest_frac`.

Accounting: layout failures are separate. QA primary reasons are exclusive, with priority `invalid`, `hinge_gap`, `pin_drift`, `penetration`, `speed`, `bounds`. Non-finite frames reject immediately; all detected reasons on a finite failing frame are also logged. Both all-attempt and simulated-attempt percentage denominators are reported. Rejected QA values describe the prefix through rejection; accepted values cover all 300 frames.

Reproduce (PowerShell, project root):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest -v tests.test_parameters tests.test_scene_templates tests.test_particles tests.test_simulation tests.test_quality_checks
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.audit_1_6 --per-type 30 --split-size 35 --seed 4281
```

The audit requests 30 accepted episodes per template plus 35 per random split. Random split indices start at 1,000,000 to avoid overlap with the balanced audit. All 44 tests passed, including 13 QA tests covering every rejection rule, exact thresholds, rest/cadence semantics, safe NaN/Inf rejection, bounded retries, and deterministic accepted replay. The observer also preserves the unmonitored motion trajectory.

Artifacts in `outputs/section_1_6/`: [summary](../outputs/section_1_6/summary.json), [attempt log](../outputs/section_1_6/attempts.jsonl), [accepted metrics](../outputs/section_1_6/accepted.csv), [quality distributions](../outputs/section_1_6/quality_distributions.png), and seven accepted recipe/episode pairs. These are audit files, not final shards.

| Report result (seed 4281) | Measured value |
|---|---:|
| Accepted episodes | 315: 210 balanced + 105 random |
| Total attempts / QA-checked attempts | 320 / 318 |
| Layout failures | 2 ramp placements; 0.625% of all attempts |
| QA failures | 3 hinge-gap failures; 0.9375% of all attempts, 0.9434% of QA-checked attempts |
| Other QA primary reasons | Invalid, pin drift, penetration, speed, bounds: 0 each in this audit |
| Maximum retained hinge gap / pin drift | 19.3378 mm / 7.6666 mm |
| Maximum retained penetration / speed | 9.0703 mm / 14.3787 m/s |
| Mean / median retained rest fraction | 37.269% / 43.333% |
| Saved accepted example replays | 7 / 7: identical trajectory bytes and QA values |

Natural retry example: `articulated`, train index 24, seed 4281 rejected attempts 0/1 at frames 45/42 for hinge gaps; attempt 2 passed. Replaying the first rejected key reproduced its frame, reason, and partial QA exactly. These small-audit rejection rates must be recomputed on the final dataset.

### 1.7 Loading the data in PyTorch

Implementation: [rigid_data.py](../rigid_sim/rigid_data.py) preserves the assignment's `Episode`, `read_shard`, `RigidBodyDataset`, and `collate` code unchanged. [shard_io.py](../rigid_sim/shard_io.py) writes compressed, pickle-free shards with the prescribed offsets, dtypes, episode-local body indices, and frame-0 poses. Optional constructor arrays preserve exact replay and are ignored by the provided reader. [generate_dataset.py](../rigid_sim/dataset_generation.py) streams at most 1,000 episodes into each shard, logs attempts and accepted metrics, and records settings in `meta.json`. Existing output directories are protected against overwriting. Generation uses CPU without importing PyTorch.

Reproduce validation and the bounded benchmark using the existing environment (PowerShell, project root; no additional installations):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest -v tests.test_parameters tests.test_scene_templates tests.test_particles tests.test_simulation tests.test_quality_checks tests.test_data
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.benchmarks.benchmark_1_7
```

The benchmark always uses 1,000/50/50 train/val/test episodes, seed 4281, and never starts formal generation. It keeps temporary files on D:. Its default output already exists; to rerun, select a fresh directory with `--root outputs/section_1_7/benchmark_rerun --report outputs/section_1_7/report_rerun.json`.

Artifacts: [benchmark report](../outputs/section_1_7/benchmark_report.json), [loader measurements](../outputs/section_1_7/loader_benchmark.json), and `outputs/section_1_7/benchmark_data/` containing three shards, `meta.json`, `attempts.jsonl`, and `accepted.csv`. These are benchmark data, not the formal 90,000/5,000/5,000 splits. No formal `data/` directory was created.

Validation: all 56 tests passed, including format round trips, preserved particle/attachment indices, exact trajectory replay for all seven templates, both Dataset modes, padding/masks, and bounded-generation guards. With history 4 and horizon 1, 1,000 episodes yield 296,000 windows; batch size 64 produces history `(64, 4, 4, 3)`, target `(64, 4, 1, 3)`, and mask `(64, 4)`. Episode mode with start frame 10 produces targets `(50, 4, 290, 3)` for the 50 validation episodes.

| Benchmark result | Measured value |
|---|---:|
| Accepted episodes / total attempts | 1,100 / 1,116 |
| Placement / quality rejections | 6 / 10 (all quality rejections: hinge gap) |
| Generation, QA, packing, and writing | 186.13 s (0.1692 s/episode) |
| Packing / compressed writing | 0.311 / 0.418 s |
| Benchmark data including logs and metadata | 5,676,903 bytes (5.41 MiB) |
| Full 1,000-episode training shard | 4,690,729 bytes (4.47 MiB) |
| Same shard's uncompressed array payload | 10,406,755 bytes (9.92 MiB) |
| Generator peak process memory | 87.1 MiB |
| Load 1,000 training episodes | 0.111 s |
| First shuffled batch / subsequent batch median / p95 | 21.37 / 1.51 / 2.63 ms |
| Loader process peak, including PyTorch | 448.2 MiB |

Loading used CPU, one PyTorch thread, and `num_workers=0`; files were just written, so the OS cache may be warm. Importing PyTorch and the reader took another 3.79 s. No model training or GPU memory was measured.

Linear estimates for 100,000 episodes on this machine with one generator process: **4.70 hours**, approximately **469 MB of shards + 45 MB of logs/metadata = 514 MB (0.479 GiB)**. D: had 37.03 GB free after the benchmark. These estimates depend on scene mix and machine load. The 90,000 training trajectories alone would occupy about 0.812 GiB when decompressed; rough extrapolation of Dataset and shuffled-sampler memory adds about 2.60 GiB above the PyTorch baseline, before any model. Loading the full training set has not been tested.

The local run stopped after benchmarking as requested. Formal generation was subsequently completed on the cluster; results are recorded below. The report draft and formal-shard audit are recorded in 1.8.

Cluster preflight (user-supplied output): NUS SoC `xlogin2`, Linux, home `/home/h/hongshan`, system Python 3.12.3 and NumPy 1.26.4. Conda is not on PATH. Slurm lists CPU partitions `normal` (3-hour limit) and `long` (3-day limit). `quota -s` reported no limited resources used; the shared filesystem's free space is not a personal allocation.

Cluster environment setup completed and verified by the user: `~/cp4281-as4/.venv` reuses system NumPy 1.26.4 and adds only `pyb2d3==0.11.1`. PyTorch and psutil have not been installed; the generator needs neither. Reproduce on the cluster:

```bash
mkdir -p "$HOME/cp4281-as4/.tmp"
python3 -m venv --system-site-packages "$HOME/cp4281-as4/.venv"
export TMPDIR="$HOME/cp4281-as4/.tmp"
"$HOME/cp4281-as4/.venv/bin/python" -m pip install --disable-pip-version-check --no-cache-dir --no-deps --only-binary=:all: pyb2d3==0.11.1
"$HOME/cp4281-as4/.venv/bin/python" -c "import numpy, pyb2d3; from importlib.metadata import version; print(numpy.__version__, version('pyb2d3'))"
```

The completed formal run used the earlier flat source bundle in `~/cp4281-as4/src/`. The user has uploaded and extracted the reorganized code into `~/cp4281-as4/repo/`, reusing the existing cluster environment and data paths. The new generation entry point passed `--help` on the cluster. The old flat archive remains available as `outputs/section_1_7/cluster_source.zip`.

Build the current source-only archive with its SHA-256 manifest. It includes packages, tests, batch scripts, report Markdown and assignment text, excluding environments, data, caches and generated figures. Use the same SSH alias as the working login:

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.package_cluster
```

Reproduce the completed upload from local PowerShell, then extract on the cluster:

```powershell
scp "D:\NUS CS\Y3 S1\CP4281\assignments\as4\outputs\section_1_7\cluster_source_structured.zip" soc-cluster:/home/h/hongshan/cp4281-as4/
```

```bash
"$HOME/cp4281-as4/.venv/bin/python" -m zipfile -e "$HOME/cp4281-as4/cluster_source_structured.zip" "$HOME/cp4281-as4/repo"
cd "$HOME/cp4281-as4/repo"
ls
```

Verified on the cluster: `"$HOME/cp4281-as4/.venv/bin/python" -B -m scripts.generate_dataset --help` displayed the expected generation arguments. This check imported the generator successfully and generated no new episodes. Use `~/cp4281-as4/repo/` as the working directory for future commands.

Compute-node validation completed: the user reported all 44 tests passed in 7.534 s. The command uses no PyTorch and generates no dataset:

```bash
export TMPDIR="$HOME/cp4281-as4/.tmp"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
srun --partition=normal --ntasks=1 --cpus-per-task=1 --mem=1G --time=00:10:00 --chdir="$HOME/cp4281-as4/repo" "$HOME/cp4281-as4/.venv/bin/python" -B -m unittest -v tests.test_parameters tests.test_scene_templates tests.test_particles tests.test_simulation tests.test_quality_checks
```

Cluster CPU benchmark completed successfully (user-supplied output): 1,000/50/50 train/val/test episodes, seed 4281. No PyTorch or psutil is required. Keep the terminal connected during this short interactive job. Output roots must be fresh; the generator refuses to overwrite an existing nonempty directory.

```bash
mkdir -p "$HOME/cp4281-as4/logs"
export TMPDIR="$HOME/cp4281-as4/.tmp"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
set -o pipefail
srun --partition=normal --ntasks=1 --cpus-per-task=1 --mem=1G --time=00:20:00 --chdir="$HOME/cp4281-as4/repo" "$HOME/cp4281-as4/.venv/bin/python" -u -B -m scripts.generate_dataset --root "$HOME/cp4281-as4/benchmarks/run_01" --train 1000 --val 50 --test 50 --seed 4281 --purpose benchmark 2>&1 | tee "$HOME/cp4281-as4/logs/benchmark_01.log"
```

Inspect completion metadata and measure disk allocation (user reported `du -sh` as `5.4M`):

```bash
"$HOME/cp4281-as4/.venv/bin/python" -c "import json; from pathlib import Path; m=json.loads((Path.home()/'cp4281-as4/benchmarks/run_01/meta.json').read_text()); print('status:',m['status']); print('episodes:',m['generated_counts']); print('seconds:',round(m['timings']['total_s'],2))"
du -sh "$HOME/cp4281-as4/benchmarks/run_01"
```

| Cluster benchmark result (one CPU core) | Measured value |
|---|---:|
| Accepted train / val / test episodes | 1,000 / 50 / 50 |
| Total elapsed / seconds per accepted episode | 165.102 s / 0.15009 s |
| Simulation and QA / packing / compressed writing | 164.391 / 0.211 / 0.363 s |
| Total attempts / placement rejections / QA rejections | 1,116 / 6 / 10 |
| QA rejection rate among simulated attempts | 0.9009% (all hinge gap) |
| Benchmark dataset disk allocation, including its logs and metadata | 5.4 MiB (`du -sh`, rounded) |

The measured single-process rate projects to approximately **4.17 hours (4 h 10 min)** for 100,000 episodes, excluding Slurm queue time. The rounded `du` measurement projects to approximately **491 MiB (515 MB)** of allocated disk space, including dataset logs and metadata; this is a rough estimate rather than an exact byte count. This excludes the Python environment, source files, the external Slurm/console log, and future training outputs. These are benchmark-based estimates, not completed dataset measurements. PyTorch loading will be checked separately before training.

Formal generation completed with the earlier flat-layout batch script, using one CPU core, 1 GiB RAM and 8 hours in `long`. It generated exactly 90,000/5,000/5,000 episodes with seed 4281 into `~/cp4281-as4/data/rigid_v1/` (90/5/5 shards plus metadata and generation logs). [generate_full.sbatch](../cluster/generate_full.sbatch) now targets the structured checkout with the same resources and generation settings. The batch log records host, Python/package versions and source hashes. No new formal run is needed; the existing nonempty dataset root is protected against overwrite.

Upload the batch script from local PowerShell:

```powershell
scp "D:\NUS CS\Y3 S1\CP4281\assignments\as4\cluster\generate_full.sbatch" soc-cluster:/home/h/hongshan/cp4281-as4/repo/cluster/
```

Submit once from the cluster (create the log directory before submitting):

```bash
mkdir -p "$HOME/cp4281-as4/logs"
sbatch "$HOME/cp4281-as4/repo/cluster/generate_full.sbatch"
squeue -u "$USER"
```

After `sbatch` returns a job ID, execution is independent of the SSH session. The merged stdout/stderr log is `~/cp4281-as4/logs/generate_<JOB_ID>.log`; inspect it with `tail -n 20`. `PD` means pending and `R` means running. Current generation has no resume support: nonempty output roots are rejected, and the batch script disables automatic requeue. Preserve any failed output for inspection instead of deleting it or resubmitting blindly. Completion must be verified from job status and `meta.json`, rather than queue disappearance alone.

Read-only completion checks passed (user-supplied output). Slurm reported `COMPLETED` with exit code `0:0`, metadata status was `complete`, episode counts were 90,000/5,000/5,000, and shard counts were 90/5/5. These checks do not replace later verification that every shard can be read.

```bash
sacct -u "$USER" --starttime=2026-11-01 --name=as4-data --format=JobID,JobName,State,ExitCode,Elapsed
"$HOME/cp4281-as4/.venv/bin/python" - <<'PY'
import json
from pathlib import Path
root = Path.home() / 'cp4281-as4/data/rigid_v1'
meta = json.loads((root / 'meta.json').read_text())
print('status:', meta['status'])
print('episodes:', meta['generated_counts'])
print('shards:', {s: len(list((root / s).glob('shard_*.npz'))) for s in ('train', 'val', 'test')})
print('seconds:', meta.get('timings', {}).get('total_s'))
PY
du -sh "$HOME/cp4281-as4/data/rigid_v1"
```

| Formal dataset result | Verified value from user output |
|---|---:|
| Slurm job ID / state / exit code | 1056483 / COMPLETED / 0:0 |
| Slurm elapsed time | 04:10:57 |
| Generator total elapsed time | 15,056.483 s (4 h 10 min 56.483 s) |
| Metadata status | complete |
| Train / val / test episodes | 90,000 / 5,000 / 5,000 |
| Train / val / test shards | 90 / 5 / 5 (100 total) |
| Dataset directory disk allocation | 478 MiB (`du -sh`: `478M`, rounded) |

The full-run duration and disk allocation replace the benchmark estimates for reporting. Full-run composition and QA rejection rates have now been analyzed in 1.8; parameter histograms still require the formal-shard audit below. Benchmark percentages must not be presented as final dataset statistics. The dataset remains on the cluster. No neural-network training has started.

### 1.8 What to submit

Status: English Markdown draft ready for content review. Submit only a report of at most three pages; no code or dataset submission is required for Part 1. Cover implementation steps 1.1–1.6, full-dataset composition and rejection percentages, and sampling distributions/ranges with histograms for all parameters in 1.2 and 1.3. The user requested Markdown before PDF; final page layout remains pending.

First collect the formal dataset's metadata in local PowerShell (destination directory already prepared on D:):

```powershell
scp soc-cluster:/home/h/hongshan/cp4281-as4/data/rigid_v1/meta.json "D:\NUS CS\Y3 S1\CP4281\assignments\as4\outputs\section_1_8\cluster_meta.json"
```

Metadata retrieval and analysis completed. Reproduce the verified statistics and composition plot locally:

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.reporting.report_statistics --meta outputs/section_1_8/cluster_meta.json --output outputs/section_1_8 --plot
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest -v tests.test_report_statistics
```

Artifacts: [statistics tables](../outputs/section_1_8/dataset_statistics.md), [machine-readable statistics](../outputs/section_1_8/dataset_statistics.json), and [composition figure](../outputs/section_1_8/dataset_composition.png) ([PDF](../outputs/section_1_8/dataset_composition.pdf)). Metadata count/attempt invariants passed. Seven new audit tests passed, covering corrupt trajectories, invalid offsets/frame zero, inconsistent counts, output protection, and unchanged dataset files. The read-only collector also passed on all three local benchmark shards (1,100 episodes); this is not verification of the formal cluster shards.

Verified full-dataset results (100,000 episodes; 270,257 dynamic objects):

- Scene percentages, `drop/stack/chain/articulated/pinned/ramp/collide`: **14.396/14.550/14.321/14.147/14.067/14.249/14.270%**.
- Episodes with 1/2/3/4 dynamic objects: **11.997/31.250/31.252/25.501%**.
- Dynamic circles/boxes/triangles: **28.3112/43.4620/28.2268%**. Static arena and ramp bodies are excluded; stack and lever overrides explain the higher box fraction.
- Episodes with hinges/pins: **24.809/28.388%**. These categories overlap.
- Attempts: **101,878 total, 101,205 simulated, 673 layout rejections, 1,205 QA rejections**. All rejections are **1.8434% of all attempts**; QA rejections are **1.1907% of simulated attempts**.
- Exclusive primary QA rejections: hinge gap **1,077 (1.06418%)**, pin drift **114 (0.11264%)**, penetration **14 (0.01383%)**, invalid/speed/bounds **0**; percentages use simulated attempts. All detected reasons at the first failing frame include **122** pin-drift triggers: eight overlap a higher-priority reason. Do not add overlapping trigger counts as exclusive failures.

Formal-shard readability and parameter aggregation passed. [collect_data_statistics.py](../scripts/reporting/collect_data_statistics.py) reads one shard at a time using NumPy, checks all compressed arrays, schema, episode-local indices, finite trajectories, initial poses, coordinate bounds, saved QA thresholds, and composition against metadata. It does not rerun physics or verify particle-anchor membership. It emits histogram counts/ranges instead of transferring trajectories; float32 rounding and histogram underflow/overflow are retained explicitly. Box-lever histograms combine both pinned-lever branches because the special-branch flag is not stored.

Upload the collector from local PowerShell:

```powershell
scp "D:\NUS CS\Y3 S1\CP4281\assignments\as4\scripts\reporting\collect_data_statistics.py" soc-cluster:/home/h/hongshan/cp4281-as4/repo/scripts/reporting/
```

Reproduce the completed read-only audit on the cluster (keep SSH connected):

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
srun --partition=normal --ntasks=1 --cpus-per-task=1 --mem=1G --time=00:20:00 --chdir="$HOME/cp4281-as4/repo" "$HOME/cp4281-as4/.venv/bin/python" -u -B -m scripts.reporting.collect_data_statistics --root "$HOME/cp4281-as4/data/rigid_v1" --output "$HOME/cp4281-as4/reports/part1_histograms.json"
```

Only after a successful `PASS`, download the compact statistics in local PowerShell:

```powershell
scp soc-cluster:/home/h/hongshan/cp4281-as4/reports/part1_histograms.json "D:\NUS CS\Y3 S1\CP4281\assignments\as4\outputs\section_1_8\cluster_histograms.json"
```

The collector refuses existing output reports and writes outside the dataset; use a fresh report filename for a repeat audit. The downloaded audit checked **100 shards in 10.827 s**. Its metadata SHA-256 and all per-split statistics match the downloaded `cluster_meta.json`. All **100 histogram series** account for every sample, with **zero underflow/overflow values**.

Reproduce the Markdown draft, PNG figures, and complete observed-range table using the existing local environment:

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.reporting.build_part1_report
```

Review artifact: [report.md](../reports/part1/report.md). Figures: [shapes/materials](../outputs/section_1_8/parameters_shapes_materials.png), [initial states](../outputs/section_1_8/parameters_initial_states.png), and [template parameters 1](../outputs/section_1_8/parameters_templates_1.png) / [2](../outputs/section_1_8/parameters_templates_2.png). Detailed [observed parameter coverage](../outputs/section_1_8/parameter_coverage.md) is also available as `parameter_coverage.csv`. The report builder verifies source hashes and histogram accounting before writing; all four figures were visually inspected. It produces Markdown and PNG only and installs nothing.

Report prose is maintained in [template.md](../reports/part1/template.md); the builder fills its tables and observed values from the verified statistics. The readability revision uses natural English for sampling rules, separate display equations for particle counts and mass constraints, and tables for dense numerical results. Humanizer editing removes stiff or repetitive phrasing while preserving technical requirements. No PDF is produced at this review stage.

Additional formal results for the report: zero restitution **30.0481%** of dynamic objects; maximum mass ratio **49.98138**; saved maximum hinge gap/pin drift/penetration **19.9735/19.9554/19.5804 mm**; maximum speed **17.4429 m/s**; mean rest fraction **36.4052%**. Observed radius/density ranges closely approach their proposal endpoints; conditional shape/placement/QA filtering explains departures from ideal proposal histograms.

Markdown content review and final three-page formatting remain pending. Part 2 interface progress is recorded below.

Report review: [requirement checklist](../reports/part1/requirements_check.md) maps the Part 1 requirements in 1.1–1.8 to the report. The content pass added explicit joint collision/default settings, the shapeless pin anchor, deterministic particle indexing, and per-split scene percentages. A separate language pass shortened repeated explanations and clarified sampling rules and statistical denominators. Both the report and its generator were updated. All required Part 1 content is recorded; the three-page limit still requires final layout after Markdown review.

## Part 2 · Learned simulator (60 points)

Interfaces, metrics and cluster CUDA preflight are ready. The provisional model uses history 2 and a scene MLP correcting constant-motion plus gravity. A 3,000-update GPU pilot sampled from the full 90,000-episode formal train split and completed validation. Final architecture/history selection, the final training budget and test evaluation remain pending.

[train.py](../scripts/train.py) implements a bounded first training run, with [training.py](../learned_sim/training.py) providing cached scene features and an unweighted squared-particle loss. The loss averages equally over particles within each body, bodies within each scene, and scenes within the batch; padding is excluded. Unweighted particle first/second moments give the same squared-distance loss as explicit particle transforms, including translation/rotation cross terms. Loss is expressed in cm² for optimization; validation E1 uses the original unsquared metric.

Training uses only `train`; fixed-seed `val` windows select the best trained checkpoint, followed by a short validation rollout. `test` is never loaded. AdamW defaults to learning rate 3e-4, weight decay 1e-6 and gradient-norm clipping at 1. Random train windows are sampled uniformly with replacement, avoiding a full permutation of tens of millions of windows. Fresh output directories are required; resume is not implemented. Checkpoints store training split, seed, dataset metadata hash and optimizer-step count. `run.json` records configuration/source hashes; `train_log.jsonl` records updates; `summary.json` records validation and available GPU allocator peaks. New runs retain every validation snapshot, `best_e1/`, `best_er/` when rollout selection is enabled, and `latest/`; `best/` remains a compatibility copy of `best_e1/`. `initial/` is untrained and excluded from selection.

Training can persist inference correction with `--position-correction attachments --attachment-tolerance-mm 5`. Validation and checkpoint selection use those settings in both training modes. Adding `--train-through-correction` computes the loss after the same differentiable position correction; without it the loss uses raw network poses. [predict_for_loss](../learned_sim/training.py) preserves gradients through rotation, gap capping and the linear solve, and strips scene trajectories before correction. Targets are unchanged. `save_checkpoint` validates/persists correction settings; legacy defaults remain no correction. Manifests now also record initial-parameter hashes and actual train/val shard hashes.

Verified local CPU smoke (**PowerShell**, project root, no new dependencies):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.train --root outputs/section_1_7/benchmark_data --output outputs/part2_training/local_smoke_03 --purpose smoke --device cpu --steps 200 --batch-size 64 --max-train-episodes 128 --val-episodes 50 --val-windows 512 --rollout-episodes 4 --validate-every 100 --seed 4281
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest discover -s tests -t . -v
```

Use a fresh output name for repeats. All **95 tests passed**, including particle-loss agreement with explicit transforms, masked gradients, actual optimizer improvement and trained checkpoint reload. The first direct-pose smoke trial worsened validation E1 (4.393 to 5.137); it was not promoted. The revised reference scales inputs/corrections and learns residuals around the assignment baseline. Its checkpoint format is **v2**; old v1 test checkpoints are rejected explicitly.

The revised 200-step local run used 128 **benchmark** train episodes and 512 fixed windows from 50 benchmark val episodes: initial E1 **1.000003**, best E1 **0.354640** at step 200. On four val episodes, full 290-step rollout **ER = 58.6725%**, so long-term accuracy still needs substantial work. These small validation results do not establish formal test performance or grading thresholds. A verification rerun reproduced the validation values. Current artifacts: [summary.json](../outputs/part2_training/local_smoke_03/summary.json), [run.json](../outputs/part2_training/local_smoke_03/run.json), `train_log.jsonl`, `val_rollout_errors.npz`, and `best/model.pt` under `outputs/part2_training/local_smoke_03/`.

Completed **cluster** smoke configuration: existing formal dataset, first 1,000 train episodes, 200 batches of 128 windows, 512 val windows from the first 50 val episodes, and eight validation rollouts. [train_smoke.sbatch](../cluster/train_smoke.sbatch) requests one GPU, one CPU, **8 GiB host RAM** and a 15-minute limit. The unchanged Dataset eagerly reads the full 90,000-episode train split before applying the episode limit, so the prefix limit does not remove the initial host-memory requirement. No data generation or package installation is part of this job. Formal training/pilot modes now verify actual train/val shards and counts as well as complete 90k/5k/5k metadata; bounded smoke mode permits explicitly recorded partial copies.

Build and upload the current source archive from **local PowerShell**:

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.package_cluster --output outputs/part2_training/cluster_source_training.zip
scp "D:\NUS CS\Y3 S1\CP4281\assignments\as4\outputs\part2_training\cluster_source_training.zip" soc-cluster:/home/h/hongshan/cp4281-as4/
```

Extract the source-only archive and submit the short job in the **cluster terminal** (completed; retry details below):

```bash
"$HOME/cp4281-as4/.venv/bin/python" -B -m zipfile -e "$HOME/cp4281-as4/cluster_source_training.zip" "$HOME/cp4281-as4/repo"
cd "$HOME/cp4281-as4/repo"
mkdir -p "$HOME/cp4281-as4/logs"
sbatch cluster/train_smoke.sbatch
squeue -u "$USER"
```

Each job writes `~/cp4281-as4/logs/train_smoke_<JOB_ID>.log` and a fresh `~/cp4281-as4/runs/smoke_<JOB_ID>/` containing the weights and summary. Inspect the log with `tail -n 30` and check Slurm completion plus `summary.json`; queue disappearance alone does not establish success. The user submitted both cluster attempts; no long training run has been started.

First cluster attempt: user-submitted job **1060902** failed immediately on **xgpe2**, state `FAILED`, exit `6:0`, elapsed `00:00:00`, batch MaxRSS `15,868K`. The log stopped at `nvidia-smi: No devices were found`, before Python training/data loading, so no run directory or weights were created. The original script's `set -e` made this diagnostic query a fatal startup gate. This log does not establish whether the underlying cause was device allocation/visibility or node/driver health.

The batch script now launches an explicit `srun --gres=gpu:1` GPU job step, logs job/step GPU identifiers, treats `nvidia-smi` as diagnostic, and requires a real PyTorch CUDA forward/backward check before training. A missing CUDA device still aborts; it never silently falls back to CPU. See [Slurm GPU job-step documentation](https://slurm.schedmd.com/gres.html). The revised retry completed successfully after temporarily excluding `xgpe2`; that does not establish the root cause of the earlier failure or prove a hardware fault on that node.

Upload only the revised script from **local PowerShell**:

```powershell
scp "D:\NUS CS\Y3 S1\CP4281\assignments\as4\cluster\train_smoke.sbatch" soc-cluster:/home/h/hongshan/cp4281-as4/repo/cluster/
```

Then inspect the old allocation and submit one retry in the **cluster terminal**:

```bash
sacct -j 1060902 --format=JobID,NodeList,ReqTRES%70,AllocTRES%70
cd "$HOME/cp4281-as4/repo"
bash -n cluster/train_smoke.sbatch
sbatch --gres=gpu:1 --exclude=xgpe2 cluster/train_smoke.sbatch
squeue -u "$USER"
```

Read the new log with `tail -n 60 "$HOME/cp4281-as4/logs/train_smoke_<NEW_JOB_ID>.log"`, replacing the placeholder with the new job number. No chmod or dependency reinstall is needed for the observed failure.

Verified retry results from user-supplied Slurm/log output:

| Cluster smoke result | Value |
|---|---|
| Job / node / state / exit | 1063257 / xgpd5 / COMPLETED / 0:0 |
| GPU / visible memory | NVIDIA TITAN V / 11.768 GiB |
| Slurm elapsed / Python run elapsed | 33 s / 20.612 s |
| Training-step MaxRSS | 2,393,968 KiB (about 2.28 GiB host RAM) |
| Updates / batch size / train episodes | 200 / 128 / 1,000 from the formal train split |
| Initial / best val E1 | 1.000003 / 0.339784 at step 200 |
| Val E1 sample | 512 fixed windows from 50 val episodes |
| Val rollout ER | 44.5269%, eight val episodes, all 290 steps |
| Peak PyTorch allocated / reserved | 18.964 / 24.0 MiB |

Best weights: `~/cp4281-as4/runs/smoke_1063257/best/model.pt`; full records are in that run's `run.json`, `train_log.jsonl`, `summary.json` and `val_rollout_errors.npz`. Read the verified log and summary in the **cluster terminal**:

```bash
tail -n 80 "$HOME/cp4281-as4/logs/train_smoke_1063257.log"
cat "$HOME/cp4281-as4/runs/smoke_1063257/summary.json"
```

The pipeline now trains and reloads weights on a single GPU, and fixed-window val E1 improves. E1 0.339784 is still above 1/3 and is not a formal test score. ER remains high, so the smoke run is not a finished simulator. First/last training-batch losses should not be compared as identical samples. GPU allocator peaks exclude CUDA-context/driver allocations and do not certify final batch-256 inference performance. Keep test untouched while enlarging validation and diagnosing rollout drift before choosing a long training run.

The next controlled experiment adds explicit contact geometry through [contact_features.py](../learned_sim/contact_features.py). For each dynamic body and each of eight padded body slots it computes presence, signed separating-axis gap, proximity, neighbour-to-body normal, relative COM normal/tangent speeds, and relative angular speed. Circle/polygon projection uses polygon edge normals and the closest-vertex axis for circles. This is a geometric descriptor, not an exact Euclidean distance for all separated polygons and not a contact solver. Features are recalculated from the current batch on-device; no engine, future poses, contact impulses, position projection or cross-call motion state is used.

`ModelConfig.contact_mode` supports `none` (unchanged original v2 model), `zeros` (extra inputs all zero) and `geometry` (real descriptors). The two experimental arms both have **90,380 parameters**, identical initialization with the same seed, and identical training/validation budgets. The legacy v2 checkpoint still loads without a contact_mode field; its original-scope E1 remains **0.3397840925847839**. Existing weights are retained as the reference, not overwritten or automatically promoted.

[contact_ablation.py](../scripts/contact_ablation.py) launches independent train/evaluate processes for `zeros` and `geometry`, saves stdout, and checks common configuration/source hashes, parameter counts, sampled training-index hashes and identical E1 window pairs. It uses train/val only. `comparison.json` reports both scores and geometry-minus-control differences, without choosing a winner automatically. Timing includes loading/validation and is not an inference benchmark. `--contact-mode` is also available directly in `scripts.train`.

All **108 tests passed**, including eight contact-feature tests: circle/floor, wall, rotated box, triangle slope, circle corner, symmetric/coincident circles, padding/gradient checks, matched initialization and old/new checkpoint loading. An end-to-end two-step guard run also verified equal training-stream hashes. No new packages were installed.

An initial **benchmark-data tooling comparison** used 128 train episodes, 200 updates, batch size 64, 512 selection windows, and final scores on 2,000 windows plus 50 val rollouts (seed 4281):

| Extra input | E1 | ER (%) |
|---|---:|---:|
| zeros | 0.375407 | 41.4884 |
| geometry | 0.375619 | 46.9998 |

This small trial gives no evidence to promote the contact model: one-frame scores are nearly equal and geometry rollout is worse. It is not the planned formal-data comparison, nor does it establish what longer training would do. Artifacts: [comparison.json](../outputs/contact_ablation/local_proxy_01/comparison.json) and per-arm train/eval records. Reproduce with a fresh output directory (**local PowerShell**):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.contact_ablation --root outputs/section_1_7/benchmark_data --output outputs/contact_ablation/local_proxy_01 --steps 200 --train-episodes 128 --batch-size 64 --val-episodes 50 --selection-windows 512 --score-windows 2000 --seed 4281
```

The first formal train shard (4,690,730 bytes) was copied to D: alongside the downloaded formal val data. Reproduce the completed download from **local PowerShell**:

```powershell
Set-Location 'D:\NUS CS\Y3 S1\CP4281\assignments\as4'
New-Item -ItemType Directory -Force -Path outputs/part2_diagnostics/source_data/train | Out-Null
scp soc-cluster:/home/h/hongshan/cp4281-as4/data/rigid_v1/train/shard_00000.npz outputs/part2_diagnostics/source_data/train/shard_00000.npz
```

The bounded comparison completed on **1,000 formal train episodes, 200 updates per arm, batch size 128**, selecting with 2,000 fixed windows from 200 val episodes and scoring with 20,000 fixed windows plus all 290 steps on those 200 val episodes. Reproduce from **local PowerShell**, choosing a fresh output path for repeats:

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.contact_ablation --root outputs/part2_diagnostics/source_data --output outputs/contact_ablation/formal_1k_200 --device cpu --steps 200 --train-episodes 1000 --batch-size 128 --val-episodes 200 --selection-windows 2000 --score-windows 20000 --seed 4281 --plot
```

Matched formal-prefix results (single seed 4281, CPU):

| Extra input | E1 | ER (%) | Ground >2 cm frames | Hinge >2 cm frames | Pin >2 cm frames |
|---|---:|---:|---:|---:|---:|
| zeros | 0.384023 | 43.4709 | 78.3310% | 97.3684% | 95.1473% |
| geometry | 0.377592 | 37.8232 | 77.2879% | 97.3019% | 96.3197% |

Both best checkpoints were at step 200. Contact geometry improves E1 by 0.006431 and ER by 5.6477 percentage points in this trial, but floor/attachment violations remain frequent; pin drift is slightly worse. Mean error on the baseline-accurate subset barely changes (2.6513 to 2.6448 mm), so the excess-correction issue is not resolved. The smaller benchmark proxy had no benefit; retain this as preliminary single-seed evidence, not proof of consistent improvement or a finished model.

Initial parameter tensors were checked equal; training-stream SHA-256 is identical (`0b59b94dbb0e9bd1de3db1a53df2425439b64d0fedd6981a169919dbfeac63e6`). Evaluation pairs also match the original checkpoint's 200-episode diagnosis. Data hashes and these checks are saved in [data_and_pair_checks.json](../outputs/contact_ablation/formal_1k_200/data_and_pair_checks.json). The original GPU checkpoint's SHA-256 is unchanged.

Artifacts: [comparison.json](../outputs/contact_ablation/formal_1k_200/comparison.json), [English analysis](../outputs/contact_ablation/formal_1k_200/analysis.md), [comparison plot](../outputs/contact_ablation/formal_1k_200/comparison.png), and per-arm `train/`, `eval/`, stdout logs and plots under `outputs/contact_ablation/formal_1k_200/`. The comparison plot was visually checked. Candidate weights are `geometry/train/best/model.pt`; the matched control is `zeros/train/best/model.pt`. No default model/checkpoint was automatically replaced.

Reproduce the saved-results plot without training (**local PowerShell**):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.reporting.plot_contact_ablation --root outputs/contact_ablation/formal_1k_200
```

The plotter refuses an existing PNG, so use a fresh copied report directory for a repeat rendering. Only this small paired training experiment ran locally; no long/full-data training, data generation or test evaluation was started. The subsequent fixed-weight attachment-correction experiment is recorded below. Autoregressive training remains a later option.

The **attachment position-correction comparison is complete**, reusing both checkpoints above with no additional training. [attachment_ablation.py](../scripts/attachment_ablation.py) applies correction at every scored step and compares against the saved uncorrected evaluations. Data/weight hashes, baseline errors, all 20,000 window pairs and the 200 rollout episode identities match. Unattached one-frame and rollout error arrays are exactly unchanged. Reproduce in **local PowerShell**, using a fresh output directory for repeats:

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.attachment_ablation --root outputs/part2_diagnostics/source_data --reference outputs/contact_ablation/formal_1k_200 --output outputs/attachment_ablation/formal_1k_200 --device cpu --batch-size 128 --plot
```

| Fixed checkpoint | Position correction | E1 | ER (%) | Ground >2 cm frames |
|---|---|---:|---:|---:|
| zeros | none | 0.384023 | 43.4709 | 78.3310% |
| zeros | attachments | 0.444416 | 35.1592 | 69.5879% |
| geometry | none | 0.377592 | 37.8232 | 77.2879% |
| geometry | attachments | 0.438537 | 31.5074 | 68.8121% |

Correction removes >2 cm hinge/pin violations in both arms. The maximum remaining gap across corrected rollouts is 1.18 micrometres for hinges and 0.244 micrometres for pins. For geometry, chain ER improves from 35.0323% to 9.0547%, but chain E1 worsens from 0.491235 to 0.718644. Overall ER improves by 6.3159 percentage points while E1 worsens by 0.060945; ground penetration remains frequent. This is a trade-off, so correction stays opt-in and no checkpoint/default is promoted.

A **true-pose diagnostic** also applied the correction to the actual next-frame val poses, outside inference. It shifted particles by 0.3025 mm on average over the same windows (1.2573 mm for chain). True rollout hinge gaps average 1.2070 mm (mean of per-scene/frame maximum gaps), with a maximum of 19.4710 mm. Exact anchor coincidence therefore differs from the saved supervision. This establishes target/projection mismatch; it does not decompose the model's E1 regression or prove that mismatch is its only cause. Reproduce without loading a model (**local PowerShell**, fresh output file):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.probe_attachment_correction --root outputs/part2_diagnostics/source_data --reference outputs/contact_ablation/formal_1k_200/geometry/eval --output outputs/attachment_ablation/formal_1k_200/true_pose_probe.json
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.reporting.plot_attachment_ablation --root outputs/attachment_ablation/formal_1k_200
```

Artifacts: [comparison.json](../outputs/attachment_ablation/formal_1k_200/comparison.json), [comparison plot](../outputs/attachment_ablation/formal_1k_200/comparison.png), [English analysis](../outputs/attachment_ablation/formal_1k_200/analysis.md), [true-pose probe](../outputs/attachment_ablation/formal_1k_200/true_pose_probe.json), and per-arm scores, raw errors, diagnostics and plots. The comparison plot was visually checked. The scripts refuse existing output paths. The subsequent tolerance experiment follows; no long training ran in either experiment.

The **fixed-weight tolerance comparison is complete**. [attachment_tolerance_ablation.py](../scripts/attachment_tolerance_ablation.py) evaluated predeclared **1, 2 and 5 mm** tolerances on both existing checkpoints, reusing the saved none/exact controls. All arms use the same 20,000 val windows and 200 complete rollouts. Weight/data hashes, window pairs, baseline errors, rollout identities and unchanged unattached errors passed their checks. No training, test evaluation or dependency installation ran. Reproduce in **local PowerShell**, choosing a fresh output directory for repeats:

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.attachment_tolerance_ablation --root outputs/part2_diagnostics/source_data --reference outputs/contact_ablation/formal_1k_200 --exact-reference outputs/attachment_ablation/formal_1k_200 --output outputs/attachment_tolerance_ablation/formal_1k_200 --tolerances-mm 1 2 5 --device cpu --batch-size 128
```

| Correction tolerance | Zero-input E1 | Zero-input ER (%) | Contact E1 | Contact ER (%) | True-pose mean particle shift (mm) |
|---|---:|---:|---:|---:|---:|
| Off | 0.384023 | 43.4709 | 0.377592 | 37.8232 | — |
| 0 mm (exact) | 0.444416 | 35.1592 | 0.438537 | 31.5074 | 0.3025 |
| 1 mm | 0.400423 | 35.1592 | 0.394233 | 31.5080 | 0.1263 |
| 2 mm | 0.388752 | 35.1591 | 0.382458 | 31.5083 | 0.0621 |
| 5 mm | 0.383311 | 35.1591 | 0.376946 | 31.5115 | 0.0183 |

Five millimetres is a candidate for the next training comparison: for contact geometry, E1 is nearly unchanged versus no correction (lower by 0.000647), while ER improves by 6.3117 percentage points. Chain ER is 9.0624% versus 35.0323% without correction. All corrected hinge/pin gaps stay within the requested cap plus float32 rounding (maximum 5.0010 mm across the 5 mm arms), with no >2 cm attachment violations. Ground penetration remains frequent (68.8310% of scene frames for contact/5 mm), and mean error on the baseline-accurate subset remains 2.6448 mm. Overall E1 is still above 1/3. These single-seed, short-training, reused-val results do not establish a final model or a consistent E1 improvement; defaults/checkpoints remain unchanged.

The true-pose probes use saved next-frame targets only to measure correction-induced shifts. Reproduce the positive-tolerance probes and plot in **local PowerShell** (existing output files are refused):

```powershell
foreach ($tolMm in 1, 2, 5) {
    & 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.probe_attachment_correction --root outputs/part2_diagnostics/source_data --reference outputs/contact_ablation/formal_1k_200/geometry/eval --tolerance-mm $tolMm --output "outputs/attachment_tolerance_ablation/formal_1k_200/true_pose_probe_${tolMm}mm.json"
}
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.reporting.plot_attachment_tolerance_ablation --root outputs/attachment_tolerance_ablation/formal_1k_200
```

Artifacts: [comparison.json](../outputs/attachment_tolerance_ablation/formal_1k_200/comparison.json), [comparison plot](../outputs/attachment_tolerance_ablation/formal_1k_200/comparison.png), [English analysis](../outputs/attachment_tolerance_ablation/formal_1k_200/analysis.md), three true-pose probes and per-arm raw errors/diagnostics. The comparison plot was visually checked. The subsequent training-loss comparison is recorded below.

The **correction-aware training comparison is complete**. [corrected_training_ablation.py](../scripts/corrected_training_ablation.py) trains two contact-geometry models from the same initialization on the first 1,000 formal train episodes: **200 updates, batch size 128, seed 4281**. Both use the same saved 5 mm correction for checkpoint selection (2,000 fixed windows) and final validation (20,000 windows, 200 full rollouts). Only the training loss input differs. Reproduce in **local PowerShell**, with a fresh output directory for repeats:

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.corrected_training_ablation --root outputs/part2_diagnostics/source_data --output outputs/corrected_training_ablation/formal_1k_200 --steps 200 --train-episodes 1000 --val-episodes 200 --selection-windows 2000 --score-windows 20000 --tolerance-mm 5 --batch-size 128 --seed 4281 --device cpu
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.reporting.plot_corrected_training_ablation --root outputs/corrected_training_ablation/formal_1k_200
```

| Training loss input | Selection E1 | Final val E1 | Val ER (%) | Ground >2 cm frames |
|---|---:|---:|---:|---:|
| Raw network poses | 0.375072 | 0.376946 | 31.5115 | 68.8310% |
| Corrected poses | 0.380284 | 0.382320 | 33.1319 | 69.3362% |

Both best checkpoints are at step 200. Correction-aware training worsens E1 by 0.005374 and ER by 1.6204 percentage points in this trial, so it is not promoted. Maximum corrected attachment gaps remain below 5.0011 mm in both arms, but ground/contact failures remain. Error on the baseline-accurate subset changes only from 2.6448 to 2.6112 mm; this does not resolve excess corrections. These results do not establish what longer training or other seeds would do.

All initial parameter tensors match exactly (90,380 parameters), as do train sample streams, source/data hashes, optimizer settings, selection/inference settings, final window pairs and rollout identities. The raw-loss control exactly reproduces the prior contact model's parameter tensors and 5 mm evaluation scores; checkpoint bytes differ because correction settings/new provenance are now saved. Scoring loads the saved settings without overrides. Artifacts: [comparison.json](../outputs/corrected_training_ablation/formal_1k_200/comparison.json), [English analysis](../outputs/corrected_training_ablation/formal_1k_200/analysis.md), [comparison plot](../outputs/corrected_training_ablation/formal_1k_200/comparison.png), [control reproduction](../outputs/corrected_training_ablation/formal_1k_200/control_reproduction.json), and per-arm train/eval records and weights. The comparison plot was visually checked.

No existing checkpoint, default model, test split or submission bundle was changed. The working candidate remains raw-output training with contact features and 5 mm inference correction. Preparation for a larger cluster training pilot follows; no such job has been submitted by the agent.

**Cluster pilot: completed**, user-submitted job **1064788**, `COMPLETED`, exit `0:0`. Original run files and weights have now been downloaded and audited; the local best/latest comparison follows the original cluster results below. [train_pilot.sbatch](../cluster/train_pilot.sbatch) requests one GPU, one CPU, **12 GiB host RAM** and a **45-minute limit**. It uses the existing venv and formal dataset, with no installation or data generation. Configuration:

| Pilot setting | Value |
|---|---|
| Training sample pool | All 90,000 train episodes; uniform windows with replacement |
| Model / loss / inference | Contact geometry MLP, history 2; raw particle loss; 5 mm attachment correction |
| Updates / batch / optimizer | 3,000 / 128 / unchanged AdamW settings |
| Selection E1 | 2,000 fixed windows from the same first 200 val episodes, every 500 steps |
| Intermediate ER | Latest checkpoint, 32 val episodes, every 1,000 steps |
| Final evaluation | Best-by-E1 checkpoint; 20,000 windows and 200 full val rollouts |

This samples from the full train split; 3,000 updates do not cover every possible window or guarantee convergence. Intermediate ER monitors the latest checkpoint; final scoring uses the best E1 checkpoint and a larger rollout sample. Their ER numbers should not be compared as identical samples. No test files are opened by the training inventory or training/evaluation job.

[training_inventory.py](../learned_sim/training_inventory.py) checks contiguous train/val shard names and actual `ep_template` counts before eager loading. Pilot/formal training requires all 90 train and 5 val shards with 1,000 episodes each, then verifies loaded counts independently. The probe reads no trajectory arrays. `--purpose pilot` also forbids a train-prefix limit and caps the update budget at 5,000. [check_training_data.py](../scripts/audits/check_training_data.py) provides the same full train/val header check on the login node without importing PyTorch or allocating a GPU.

Training logs now include update-only wall time/rate, sampled windows per second, cached train-scene count and total elapsed time. Update timing includes sampling, feature construction, transfers, forward/backward, optimization and scalar synchronization; it excludes validation and checkpoint IO. Summary timing separates initial dataset loading, updates and validation (including rollout loading). These measurements expose feature-cache warm-up and CPU work; they are not final batch-256 inference benchmarks. Initial/latest/best checkpoints are preserved even if the Slurm wall limit interrupts later work; resume is still unsupported.

Local verification: **122 tests passed**, including incomplete-data, shard-index and per-shard-count rejection. A two-step CPU plumbing check verified timing fields, intermediate ER logging and checkpoint saving. A separate CLI check rejected the local partial dataset in pilot mode before creating output; the login-node audit rejected it without importing Torch. `bash -n cluster/train_pilot.sbatch` passed locally, and the script uses LF endings. [Check record](../outputs/part2_training/pilot_preflight_checks.json); [two-step summary](../outputs/part2_training/pilot_preflight_local_01/summary.json). Its scores are not model-quality results.

Completed source-only packaging/upload commands, retained for reproduction (**local PowerShell**; no repeat upload is needed for job 1064788):

```powershell
Set-Location 'D:\NUS CS\Y3 S1\CP4281\assignments\as4'
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.package_cluster --output outputs/part2_training/cluster_source_pilot.zip
scp 'D:\NUS CS\Y3 S1\CP4281\assignments\as4\outputs\part2_training\cluster_source_pilot.zip' soc-cluster:/home/h/hongshan/cp4281-as4/
```

Completed **cluster terminal** launch commands, retained for reproduction; do not resubmit job 1064788:

```bash
TASK_PROJECT_ROOT="$HOME/cp4281-as4"
"$TASK_PROJECT_ROOT/.venv/bin/python" -B -m zipfile -e "$TASK_PROJECT_ROOT/cluster_source_pilot.zip" "$TASK_PROJECT_ROOT/repo"
cd "$TASK_PROJECT_ROOT/repo"
mkdir -p "$TASK_PROJECT_ROOT/logs" "$TASK_PROJECT_ROOT/.tmp"
export TMPDIR="$TASK_PROJECT_ROOT/.tmp"
sinfo -p gpu -o "%P %a %l %D %G"
sacctmgr -n show assoc where user="$USER" format=Account,Partition,QOS
"$TASK_PROJECT_ROOT/.venv/bin/python" -B -m scripts.audits.check_training_data --root "$TASK_PROJECT_ROOT/data/rigid_v1" &&
bash -n cluster/train_pilot.sbatch &&
TASK_JOB_ID=$(sbatch --parsable --exclude=xgpe2 cluster/train_pilot.sbatch) &&
printf 'Submitted pilot job %s\n' "$TASK_JOB_ID" &&
squeue -j "$TASK_JOB_ID"
```

The temporary `xgpe2` exclusion retains the earlier failed-allocation workaround; the root cause was not established. The job uses an explicit GPU `srun` step, a required real CUDA smoke test and no CPU fallback. Its 45-minute limit is a resource cap, not a runtime estimate. Existing NumPy/PyTorch are reused. If interrupted, inspect the log/latest/best weights; absence from the queue does not establish success.

Inspect from the **same cluster shell** (or set `TASK_JOB_ID` to the actual job number in a new shell):

```bash
squeue -j "$TASK_JOB_ID"
sacct -j "$TASK_JOB_ID" --format=JobID,State,ExitCode,Elapsed,MaxRSS
tail -n 100 "$HOME/cp4281-as4/logs/train_pilot_${TASK_JOB_ID}.log"
```

Job **1064788** completed training and final evaluation successfully. Artifacts are under `~/cp4281-as4/runs/pilot_1064788/`: `run.json`, `train_log.jsonl`, `summary.json`, `best/model.pt`, `latest/model.pt`, and `eval/scores.json` plus raw validation errors/diagnostics. The pasted output records both Slurm completion and the final evaluation result.

| Observed pilot result | Value |
|---|---|
| Slurm elapsed / training-script elapsed | 244 s / 201.386 s |
| Same-job CUDA preflight GPU | NVIDIA TITAN V, 11.768 GiB |
| Training-step peak host RAM | 3,720,952 KiB (3.549 GiB) |
| Dataset loading / updates / validation | 7.730 / 164.986 / 22.328 s |
| Mean update throughput / final 1,000-update throughput | 18.183 / 49.513 updates/s, excluding validation/checkpoint IO |
| Distinct cached train scenes / sampled windows | 88,730 / 384,000 |
| Peak Torch allocated / reserved GPU memory | 21.826 / 26.0 MiB |
| Best selection E1 / selected step | 0.428077 on 2,000 windows / step 1,000 |
| Final selected-checkpoint E1 / ER | **0.437466 / 21.2255%**, 20,000 windows / 200 val rollouts |

Cache warm-up explains much of the changing update cost: the first 1,000 updates take 107.220 update-only seconds, versus 20.197 for the last 1,000. This is end-to-end update timing, not isolated GPU compute. Allocator peaks exclude CUDA-context/driver memory and do not certify final batch-256 inference limits.

| Update | Selection E1, 2,000 windows | Latest-checkpoint ER, 32 episodes (%) |
|---:|---:|---:|
| 500 | 0.567460 | — |
| 1,000 | 0.428077 | 25.4676 |
| 1,500 | 0.429518 | — |
| 2,000 | 0.513499 | 16.3627 |
| 2,500 | 0.438789 | — |
| 3,000 | 0.436737 | 17.8885 |

E1 is non-monotonic after step 1,000; this run does not establish convergence or that simply extending the budget will help. Best-by-E1 selection and low rollout error favour different observed steps. The step-2,000 checkpoint was overwritten in `latest/` and was not retained separately; current retained trained checkpoints are best/1,000 and latest/3,000. Intermediate 32-episode ER must not be ranked directly against the final 200-episode ER.

Compared with the earlier 1,000-train-episode/200-update contact model plus 5 mm correction (E1 0.376946, ER 31.5115%), the pilot's declared common val scope gives worse E1 but better ER. The train pool, budget, platform/device and initial parameter hashes differ, so this is not a matched causal comparison. Neither model dominates both metrics; no default or final model is promoted. No test evaluation ran.

Local evidence: [parsed observed result](../outputs/part2_training/pilot_1064788_observed/observed_result.json), [pasted terminal output](../outputs/part2_training/pilot_1064788_observed/user_terminal_output.txt), and [English analysis](../outputs/part2_training/pilot_1064788_observed/analysis.md). These are explicitly derived from pasted stdout, not a substitute for the original run manifest or complete training log.

Download the existing run from **local PowerShell** (no new training or cluster job):

```powershell
Set-Location 'D:\NUS CS\Y3 S1\CP4281\assignments\as4'
New-Item -ItemType Directory -Force -Path 'outputs/part2_training/cluster_runs' | Out-Null
scp -r soc-cluster:/home/h/hongshan/cp4281-as4/runs/pilot_1064788 'outputs/part2_training/cluster_runs/'
```

Download destination: `outputs/part2_training/cluster_runs/pilot_1064788/`. **Download audit and local best/latest comparison are complete**; no further training ran. [check_training_run.py](../scripts/audits/check_training_run.py) verified all 3,000 contiguous update records, reconstructed the train-index stream, checked checkpoint configurations/provenance, and matched recorded source hashes to both current code and the source archive. The best checkpoint's file hash matches the cluster evaluation record. Initial parameter tensors also reproduce the manifest hash. Local metadata and the available first train/val shards match recorded hashes; the other 89 train and 4 val shards remain remote and were not independently rehashed locally.

Both retained weights were evaluated on CPU with the same 20,000 window pairs and 200 val episodes, saved 5 mm correction, batch size 128 and seed 4281. Pair/baseline arrays and episode identities match. The CPU best checkpoint reproduces cluster E1 within 6.8e-7 and ER within 0.000094 percentage points. The first 2,000 windows also reproduce each checkpoint's original selection E1 within 6e-9.

| Retained checkpoint | Update | Local E1 | Local ER (%) | Ground >2 cm frames |
|---|---:|---:|---:|---:|
| best, selected by E1 | 1,000 | 0.437465 | 21.2256 | 68.4983% |
| latest | 3,000 | 0.444510 | 14.6285 | 47.4500% |

Latest improves ER by **6.5972 percentage points**, with lower scene-specific ER in all seven types, while E1 worsens by 0.007045. Drop ER falls from 27.5526% to 15.0247%, collide from 45.6348% to 25.2317%, and articulated from 16.7647% to 12.0624%. Both have no >2 cm hinge/pin violations, with maximum attachment gaps below 5.001 mm. Mean predicted speed on true-rest frames falls from 1.1389 to 0.7478 m/s; model error in baseline-accurate windows falls from 2.3479 to 1.8816 mm, versus 0.01284 mm baseline error. Contact/rest failures remain substantial.

The latest weights are the stronger **rollout candidate among these two retained checkpoints**. Preserve best as the one-frame reference and retain the earlier small-data candidate too; neither a default nor final submission was changed. Both pilot E1 values remain above the assignment's 1/3 threshold. Visual checks of the comparison, training progress and highest-ER drop/collide examples show continuing ground/wall escapes; worst-case examples are not random samples. No new training, physics postprocess or test evaluation was introduced.

Completed reproduction commands (**local PowerShell**, use a fresh report root for repeats):

```powershell
$pilotRunDir = 'outputs/part2_training/cluster_runs/pilot_1064788'
$pilotReportDir = 'outputs/part2_diagnostics/pilot_1064788_local'
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.check_training_run --run-dir $pilotRunDir --data-root outputs/part2_diagnostics/source_data --source-archive outputs/part2_training/cluster_source_pilot.zip --output "$pilotReportDir/provenance_check.json"
foreach ($pilotStage in 'best', 'latest') {
    & 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.evaluate --root outputs/part2_diagnostics/source_data --split val --weights-dir "$pilotRunDir/$pilotStage" --device cpu --windows 20000 --seed 4281 --batch-size 128 --max-episodes 200 --diagnostics --plot --output "$pilotReportDir/$pilotStage"
}
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.reporting.compare_pilot_checkpoints --run-dir $pilotRunDir --local-root $pilotReportDir --plot
```

Artifacts: [provenance check](../outputs/part2_diagnostics/pilot_1064788_local/provenance_check.json), [additional tensor/selection checks](../outputs/part2_diagnostics/pilot_1064788_local/additional_checks.json), [comparison.json](../outputs/part2_diagnostics/pilot_1064788_local/comparison.json), [comparison plot](../outputs/part2_diagnostics/pilot_1064788_local/comparison.png), [training progress](../outputs/part2_diagnostics/pilot_1064788_local/training_progress.png), [English analysis](../outputs/part2_diagnostics/pilot_1064788_local/analysis.md), and per-checkpoint scores, raw errors, diagnostics and plots. Historical checkpoint retention and dual-metric selection are now implemented below; further training must still improve E1 and contact stability.

**Checkpoint retention and LR comparison: completed on cluster job 1067140**, `COMPLETED`, exit `0:0`, elapsed **14 min 31 s**. Original run files have now been downloaded and audited, with all 40 retained snapshots rechecked on a common larger E1 sample below. [training_control.py](../learned_sim/training_control.py) preserves immutable `checkpoints/step_XXXXXX/model.pt` snapshots at every E1 validation. `latest/`, `best_e1/`, `best_er/` and legacy `best/` are copied atomically from those snapshots. `validation_checkpoints.jsonl` records metrics, snapshot paths and file hashes; `checkpoint_selection.json` records both winners. ER selection considers only checkpoints with an observed finite validation ER, on the configured fixed rollout sample. It does not imply best ER on the larger final scope. Retaining snapshots does not itself improve accuracy.

The trainer keeps constant LR by default. `--lr-schedule cosine --lr-decay-start 1000 --min-lr 0.00003` keeps the first 1,000 updates at the initial LR, then smoothly reduces it to the minimum on the final update. Every update logs its actual LR, and checkpoints record the schedule/rate in provenance. This changes optimizer updates only; the model, raw particle loss and 5 mm inference correction stay unchanged.

[lr_ablation.py](../scripts/lr_ablation.py) prepares a controlled comparison:

| Setting | Both arms |
|---|---|
| Train pool / update budget | All 90,000 formal train episodes; 10,000 updates each, batch 128 |
| Model / training loss / inference | Contact-geometry MLP, history 2 / raw particle MSE / 5 mm correction |
| Changed setting | Constant 0.0003 versus cosine 0.0003 to 0.00003 after a 1,000-update flat prefix |
| Selection checks | 2,000 fixed windows and 32 full val rollouts every 500 updates |
| Retained snapshots | Every 500 updates: 20 per arm |
| Final scoring | Each distinct best-E1, best-observed-ER and latest candidate; 20,000 windows and 200 val rollouts |

Both arms use identical initialization, sampled training windows, optimizer settings and selection rules. The comparison checks source/data hashes, all historical snapshot hashes, initial parameter tensors, the common flat-prefix parameter tensors, logged LR values, validation pairs and baseline errors. Identical-file candidates reuse one evaluation through `evaluations.json`. The primary result compares best-E1 selection in both arms; best-ER/latest are secondary results, avoiding different selection rules in the primary comparison. No configuration is promoted automatically.

Local verification: **126 tests passed**, including LR endpoints/monotonic decay and a checkpoint sequence whose E1 winner and ER winner differ. An eight-update CPU plumbing run retained four snapshots and reached the configured minimum LR. A separate four-update paired wrapper check passed matching initialization/sample/prefix checks, selection, scoring and duplicate-evaluation reuse. These tiny smoke scores are not evidence for or against LR decay. [Eight-update summary](../outputs/part2_training/lr_control_smoke_01/summary.json); [paired plumbing comparison](../outputs/lr_ablation/local_plumbing_01/comparison.json). Bash syntax for the new job script passed locally. Reproduce the paired plumbing check with a fresh output path (**local PowerShell**):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.lr_ablation --root outputs/part2_diagnostics/source_data --output outputs/lr_ablation/local_plumbing_01 --purpose smoke --device cpu --steps 4 --max-train-episodes 16 --batch-size 8 --decay-start 2 --validate-every 2 --val-episodes 8 --selection-windows 32 --selection-rollouts 2 --score-windows 64 --seed 4281
```

[train_lr_comparison.sbatch](../cluster/train_lr_comparison.sbatch) runs both arms sequentially in one GPU job, using the same existing venv and data. It requests one GPU, one CPU, 12 GiB host RAM and a 45-minute cap. About 15 MB of historical snapshot weights are expected across both arms, plus selected copies, logs and evaluation files (tens of MB overall); outputs stay under `~/cp4281-as4/runs/`. No dependency installation, data regeneration or test evaluation is included. This is a controlled training comparison, not final training or a guarantee that E1 will cross 1/3.

Completed source-only packaging/upload commands, retained for reproduction (**local PowerShell**; no repeat upload needed). The original pilot archive and weights are retained:

```powershell
Set-Location 'D:\NUS CS\Y3 S1\CP4281\assignments\as4'
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.package_cluster --output outputs/part2_training/cluster_source_lr_comparison.zip
scp 'outputs/part2_training/cluster_source_lr_comparison.zip' soc-cluster:/home/h/hongshan/cp4281-as4/
```

Cluster launch commands, retained for reproduction; job 1067140 has finished and should not be resubmitted:

```bash
TASK_PROJECT_ROOT="$HOME/cp4281-as4"
"$TASK_PROJECT_ROOT/.venv/bin/python" -B -m zipfile -e "$TASK_PROJECT_ROOT/cluster_source_lr_comparison.zip" "$TASK_PROJECT_ROOT/repo"
cd "$TASK_PROJECT_ROOT/repo"
mkdir -p "$TASK_PROJECT_ROOT/logs" "$TASK_PROJECT_ROOT/.tmp"
sinfo -p gpu -o "%P %a %l %D %G"
"$TASK_PROJECT_ROOT/.venv/bin/python" -B -m scripts.audits.check_training_data --root "$TASK_PROJECT_ROOT/data/rigid_v1" &&
bash -n cluster/train_lr_comparison.sbatch &&
TASK_JOB_ID=$(sbatch --parsable --exclude=xgpe2,xgpe6 cluster/train_lr_comparison.sbatch) &&
printf 'Submitted LR comparison job %s\n' "$TASK_JOB_ID" &&
squeue -j "$TASK_JOB_ID"
```

The job requires real CUDA forward/backward and has no CPU fallback. The temporary exclusions cover the earlier `xgpe2` incident and the first LR attempt on `xgpe6` below; neither establishes a hardware root cause. Monitor from the same shell:

```bash
sacct -j "$TASK_JOB_ID" --format=JobID,State,ExitCode,Elapsed,MaxRSS
tail -n 100 "$HOME/cp4281-as4/logs/train_lr_${TASK_JOB_ID}.log"
```

Completed run directory: `~/cp4281-as4/runs/lr_1067140/`, containing `constant/`, `cosine/`, `experiment.json` and `comparison.json`. Each arm contains `train/`, candidate evaluations, `evaluations.json` and stdout logs. Old model weights and defaults remain unchanged.

First LR attempt: user-submitted job **1067113** failed on **xgpe6**, exit `1:0`, Slurm elapsed **16 s**, before the experiment/training entry point. Its GPU job step reported GPU index 0, but `nvidia-smi` returned `No devices were found` and PyTorch's required CUDA preflight failed with `PyTorch cannot access CUDA in this process`. Python 3.12.3 and torch 2.7.1+cu126 were found in the expected venv. This is a device-access failure in that allocation; the log does not distinguish node/driver health from allocation/visibility configuration, and the generic warning does not prove the user changed an environment variable. No training weights were produced by this attempt.

The successful retry reused the uploaded code and venv, temporarily excluding both observed failing nodes. No dependency reinstall or code re-upload was needed. Completed retry command (**cluster terminal**, retained for reproduction):

```bash
cd "$HOME/cp4281-as4/repo"
TASK_JOB_ID=$(sbatch --parsable --exclude=xgpe2,xgpe6 cluster/train_lr_comparison.sbatch) &&
printf 'Submitted LR retry job %s\n' "$TASK_JOB_ID" &&
squeue -j "$TASK_JOB_ID"
```

The successful retry is **1067140**; its log is `~/cp4281-as4/logs/train_lr_1067140.log`. Shell variables do not carry into a new SSH session; use the actual job number explicitly there. The failed job's original log remains `~/cp4281-as4/logs/train_lr_1067113.log`.

Observed LR comparison on **20,000 windows and 200 complete val rollouts**, seed 4281:

| Schedule / retained candidate | Update | E1 | ER (%) | Ground >2 cm frames |
|---|---:|---:|---:|---:|
| Constant, best E1 / best observed ER / latest (identical file) | 10,000 | **0.373103** | 11.8136 | 43.4776% |
| Cosine, best E1 | 8,000 | 0.386114 | 11.8821 | 44.9000% |
| Cosine, best observed ER | 9,000 | 0.416950 | 11.3011 | 35.3086% |
| Cosine, latest | 10,000 | 0.420163 | **11.0812** | 32.7276% |

The primary matched comparison (best-E1 selection in both arms) gives cosine-minus-constant **+0.013011 E1** and **+0.06851 ER percentage points**. This cosine schedule does not improve E1 in this single-seed experiment. Cosine/latest trades worse E1 for lower ER and less ground penetration. The lowest reported E1, 0.373103, remains above 1/3 by 0.039769 (about 10.66% reduction from its current value would be needed). No reported candidate has crossed the first E1 threshold; this does not rule out other retained snapshots, which have not all received the larger final evaluation.

The script reports matching initialization and exact flat-prefix parameter tensors, common source/data/settings and identical train/window sampling (train stream SHA-256 `60c17b9ea60b6b974d75bed0086d3c8e171fd522f04caaf30519abecf11b2649`; evaluation pair SHA-256 `de030c208b429ffb7e6effe8f5730fd6368c1f4ff24bc55e3c764e6fdcdf4c72`). Historical snapshot and LR checks completed before `comparison.json` was written. Original manifests and weights still need local verification. Best-observed-ER selection uses 32 episodes, so cosine/latest can score lower ER on the final 200 episodes than cosine/best_er without indicating a selection bug.

Keep constant/10,000 as the current stronger E1 candidate and cosine/latest as a rollout candidate; no final model or default is promoted. The result does not establish that all LR decay schedules are worse, nor that merely extending training will reach 1/3. The next diagnostic step is to inspect full training curves and failure groups before choosing more updates or a changed loss/model. No test evaluation or new training was started in interpreting these results.

Local evidence from the supplied text: [observed result](../outputs/lr_ablation/cluster_1067140_observed/observed_result.json), [parsed comparison](../outputs/lr_ablation/cluster_1067140_observed/comparison_from_paste.json), [terminal output](../outputs/lr_ablation/cluster_1067140_observed/user_terminal_output.txt), [English analysis](../outputs/lr_ablation/cluster_1067140_observed/analysis.md). These are not the original cluster manifests or full training logs. Download the existing two-arm run in **local PowerShell**, without submitting a job:

```powershell
Set-Location 'D:\NUS CS\Y3 S1\CP4281\assignments\as4'
New-Item -ItemType Directory -Force -Path 'outputs/lr_ablation/cluster_runs' | Out-Null
scp -r soc-cluster:/home/h/hongshan/cp4281-as4/runs/lr_1067140 'outputs/lr_ablation/cluster_runs/'
```

Downloaded destination: `outputs/lr_ablation/cluster_runs/lr_1067140/`. **Original-run verification and curve/failure analysis are complete; no new training ran.** Both arms ran on xgpd3 / NVIDIA TITAN V. Each original 10,000-record training log, saved configurations, source/archive hashes, training-index stream and available local train/val data hashes passed the run audit. The comparison was reconstructed on a D:-workspace temporary copy, checking all historical/selected checkpoint hashes and exact initialization/prefix tensor matches. Original files were not edited. Windows/Linux cosine LR recomputation differs by at most 5.42e-20; a relative tolerance of 1e-12 was checked before normalizing rates only in that temporary copy for the original exact-float validator. Actual training and stored scores were unchanged.

[sweep_snapshot_e1.py](../scripts/audits/sweep_snapshot_e1.py) evaluated every retained snapshot on CPU using the same **20,000 val windows, 200 episodes, batch size 128 and seed 4281**. All raw error vectors were saved; there were **zero snapshots below 1/3**:

| Schedule | Retained snapshots checked | Minimum CPU E1 | Update |
|---|---:|---:|---:|
| Constant | 20 | **0.373094** | 10,000 |
| Cosine | 20 | 0.386106 | 8,000 |

This confirms no missed E1-threshold candidate among the 40 saved checkpoints on this reused val prefix. It is not independent validation or a claim about the whole val/test population. ER values in the preceding table remain the original cluster evaluations; the snapshot sweep recomputed E1 only.

Constant/10,000 has mean scene-particle error **1.1546 mm**, while the same sample's baseline mean is 3.0946 mm; the 1/3 boundary corresponds to **1.0315 mm**. True-history resting windows average 0.2962 mm model error; moving windows average 1.6901 mm and contribute **90.15%** of the total scored error. Chain/articulated/pinned scenes contribute about 54.67% combined. The top 1% of error windows contribute 22.78%. Making only the baseline-accurate subset perfect would still leave E1 around 0.3612, so fixing that narrow subset alone is insufficient.

The constant group's best E1 is still at the endpoint, and its first/last 1,000-update mean training loss falls from 0.2570 to 0.1859 cm². This supports testing a larger update budget but does not establish convergence, a future threshold crossing, or a general failure of LR decay. Keep constant/10,000 as the E1 candidate and retain the cosine rollout candidates. The next experiment, **30,000 fixed-LR updates with the same model/loss and retained validation snapshots**, is prepared below and awaits cluster submission. Changes to loss/architecture remain later options if that test stalls.

Completed reproduction commands (**local PowerShell**, use a fresh analysis directory for repeats):

```powershell
$lrRunDir = 'outputs/lr_ablation/cluster_runs/lr_1067140'
$lrAnalysisDir = 'outputs/lr_ablation/cluster_1067140_analysis'
foreach ($lrArm in 'constant', 'cosine') {
    & 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.check_training_run --run-dir "$lrRunDir/$lrArm/train" --evaluation-dir "$lrRunDir/$lrArm/eval/best_e1" --data-root outputs/part2_diagnostics/source_data --source-archive outputs/part2_training/cluster_source_lr_comparison.zip --output "$lrAnalysisDir/${lrArm}_provenance.json"
    & 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.sweep_snapshot_e1 --train-dir "$lrRunDir/$lrArm/train" --root outputs/part2_diagnostics/source_data --output "$lrAnalysisDir/${lrArm}_sweep" --device cpu --windows 20000 --episodes 200 --batch-size 128 --seed 4281
}
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.reporting.analyze_lr_run --run-dir $lrRunDir --analysis-dir $lrAnalysisDir
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.reporting.plot_diagnostics --report-dir "$lrRunDir/constant/eval/best_e1" --output "$lrAnalysisDir/constant_failure_figures"
```

Artifacts: [integrity checks](../outputs/lr_ablation/cluster_1067140_analysis/integrity.json), per-arm provenance and E1 sweep JSON/NPZ files, [diagnosis](../outputs/lr_ablation/cluster_1067140_analysis/diagnosis.json), [learning curves](../outputs/lr_ablation/cluster_1067140_analysis/learning_curves.png), [error groups](../outputs/lr_ablation/cluster_1067140_analysis/error_groups.png), [English analysis](../outputs/lr_ablation/cluster_1067140_analysis/analysis.md), and constant-model worst-per-type plots. Learning/error-group plots and the worst chain example were visually checked. The chain remains attached while its predicted motion drifts from the true swing, showing that attachment consistency alone does not resolve dynamics. No model/trainer change, dependency installation, test evaluation or new cluster job was part of this diagnosis.

**Constant LR, 30,000 updates: job 1067571 completed; downloaded files verified.** Slurm reports `COMPLETED`, exit `0:0`, elapsed **15 min 29 s**. Local audit checked the complete 30,000-update log, all 60 snapshot hashes and finite weights, E1/ER winner selection, candidate metrics, launch script and source hashes. Initialization and step-10,000 tensors exactly match the previous constant run. Available local train/val shards match the manifests; the other remote shards are recorded but were not downloaded for local hashing. [train_constant_30k.sbatch](../cluster/train_constant_30k.sbatch) starts from the same seed and initialization as job 1067140. This is a fresh run because existing checkpoints do not save optimizer state. The update budget increases from 10,000 to 30,000; model, raw training loss, history 2, batch 128, LR 0.0003, geometry features and 5 mm inference attachment tolerance stay fixed. Training still samples the full 90,000-episode training pool. Validation selection uses the same 2,000 windows / 200 episodes for E1 and 32 episodes for ER every 500 updates, retaining 60 snapshots.

The job requests xgpd3, the previous successful TITAN V node, with one GPU, one CPU, 12 GB RAM and a 45-minute limit. Waiting for this node is expected. CUDA must pass the smoke check before training. [evaluate_candidates.py](../scripts/evaluate_candidates.py) checks unchanged settings/source/data and exact initial and step-10,000 tensors against the existing constant run, then evaluates distinct `best_e1`, `best_er` and `latest` weights on the same 20,000 validation windows / 200 rollouts. Identical weights share one evaluation. A failed prefix check stops evaluation and leaves the training output available for inspection. Results go to `runs/constant30k_JOBID/train/` and `candidate_eval/candidate_scores.json`; existing runs remain available.

Local verification completed an eight-update CPU smoke run, reproduced its four-update reference parameters exactly, and exercised candidate deduplication, E1/ER evaluation and reference-score comparison. The tiny run checks the pipeline only. Bash syntax passed. The model and trainer sources remain identical to the downloaded 10,000-update reference; the previous full suite had 126 passing tests. No dependency installation, test-split evaluation or cluster submission was needed for preparation.

Launch commands below are retained for reproduction; job 1067571 has finished and should not be resubmitted. Build and upload in **local PowerShell**:

```powershell
Set-Location 'D:\NUS CS\Y3 S1\CP4281\assignments\as4'
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.package_cluster --output outputs/part2_training/cluster_source_constant30k.zip
scp 'outputs/part2_training/cluster_source_constant30k.zip' soc-cluster:~/cp4281-as4/
ssh soc-cluster
```

Extract and submit in the **cluster terminal**. Keep the existing `runs/lr_1067140/constant/` reference directory:

```bash
TASK_PROJECT_ROOT="$HOME/cp4281-as4"
"$TASK_PROJECT_ROOT/.venv/bin/python" -B -m zipfile -e "$TASK_PROJECT_ROOT/cluster_source_constant30k.zip" "$TASK_PROJECT_ROOT/repo"
cd "$TASK_PROJECT_ROOT/repo"
mkdir -p "$TASK_PROJECT_ROOT/logs" "$TASK_PROJECT_ROOT/.tmp"
export TMPDIR="$TASK_PROJECT_ROOT/.tmp"
"$TASK_PROJECT_ROOT/.venv/bin/python" -B -m scripts.audits.check_training_data --root "$TASK_PROJECT_ROOT/data/rigid_v1" &&
bash -n cluster/train_constant_30k.sbatch &&
TASK_JOB_ID=$(sbatch --parsable cluster/train_constant_30k.sbatch) &&
printf 'Submitted constant-30k job %s\n' "$TASK_JOB_ID" &&
squeue -j "$TASK_JOB_ID"
```

Monitor in the same cluster session; in a new session replace `$TASK_JOB_ID` with the printed job number:

```bash
sacct -j "$TASK_JOB_ID" --format=JobID,State,ExitCode,Elapsed,MaxRSS
tail -n 100 "$HOME/cp4281-as4/logs/train_constant30k_${TASK_JOB_ID}.log"
```

The supplied final JSON reports an exact initialization and step-10,000 parameter match with the previous constant run (`prefix_check: PASS`). Final evaluation used the same 20,000 validation windows and 200 rollout episodes:

| Candidate | Update | E1 | ER (%) |
|---|---:|---:|---:|
| Previous constant run | 10,000 | 0.373103 | 11.813591 |
| Best E1, selected on the smaller validation sample | 26,000 | **0.331595** | 12.372538 |
| Best ER, selected on the smaller validation sample | 21,000 | 0.394460 | 11.145047 |
| Latest | 30,000 | 0.337709 | 11.652526 |

The step-26,000 candidate crosses E1 < 1/3 on this validation sample, with a small margin of 0.001739. Its ER worsens by 0.558947 percentage points against constant/10,000. Local CPU evaluation of the same weights and sample gives **E1 0.33158293, ER 12.372533%**; the CPU/GPU E1 difference is 0.00001164. Mean particle error is 1.02616 mm, compared with 1.03154 mm at the threshold on this sample. This does not establish a test or grading score.

Moving-history windows contribute 90.53% of total one-frame error. Chain, articulated and pinned scene E1 values remain 0.43845, 0.39073 and 0.40957. The mean per-episode fraction of rollout frames with ground penetration above 2 cm remains 43.68%. The worst observed collide episode visibly falls through the floor; this selected failure example is not a random sample. The scene comparison and failure plots were visually checked. Preserve all candidates; no default or submission weights have been promoted. The next evaluation should freeze these weights and expand beyond the repeatedly reused 200 validation episodes before deciding whether more training or a method change is warranted. No new training or test evaluation ran during this audit.

Download the existing result in **local PowerShell**:

```powershell
Set-Location 'D:\NUS CS\Y3 S1\CP4281\assignments\as4'
New-Item -ItemType Directory -Force 'outputs/part2_training/cluster_runs' | Out-Null
scp -r soc-cluster:/home/h/hongshan/cp4281-as4/runs/constant30k_1067571 'outputs/part2_training/cluster_runs/'
scp soc-cluster:/home/h/hongshan/cp4281-as4/logs/train_constant30k_1067571.log 'outputs/part2_training/cluster_runs/'
```

Local audit and CPU repeat commands (**PowerShell**, fresh output paths required on rerun):

```powershell
$constantRun = 'outputs/part2_training/cluster_runs/constant30k_1067571'
$constantAnalysis = 'outputs/part2_training/constant30k_1067571_analysis'
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.check_training_run --run-dir "$constantRun/train" --data-root outputs/part2_diagnostics/source_data --source-archive outputs/part2_training/cluster_source_constant30k.zip --evaluation-dir "$constantRun/candidate_eval/eval/best_e1" --output "$constantAnalysis/provenance.json"
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.evaluate --root outputs/part2_diagnostics/source_data --split val --weights-dir "$constantRun/train/best_e1" --device cpu --windows 20000 --max-episodes 200 --batch-size 128 --diagnostics --output "$constantAnalysis/cpu_best_e1"
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.check_constant_extension --run-dir $constantRun --reference-dir outputs/lr_ablation/cluster_runs/lr_1067140/constant --cpu-dir "$constantAnalysis/cpu_best_e1" --output "$constantAnalysis/integrity.json"
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.reporting.plot_diagnostics --report-dir "$constantRun/candidate_eval/eval/best_e1" --output "$constantAnalysis/figures"
```

Artifacts: [provenance](../outputs/part2_training/constant30k_1067571_analysis/provenance.json), [snapshot/candidate verification](../outputs/part2_training/constant30k_1067571_analysis/integrity.json), [analysis](../outputs/part2_training/constant30k_1067571_analysis/analysis.md), [scene comparison](../outputs/part2_training/constant30k_1067571_analysis/figures/by_scene.png), [worst collide example](../outputs/part2_training/constant30k_1067571_analysis/figures/example_collide.png), and the CPU repeat's score/error/diagnostic files.

**Validation beyond the selection prefix: job 1069052 completed; downloaded results audited.** Slurm reports `COMPLETED`, exit `0:0`, elapsed **20 min 19 s**. The manifest records xgpf4 / Tesla T4. Original results and terminal log are present. Local audit verified source/archive/launch/weight hashes, reconstructed all sample IDs, checked the exclusion of the selection prefix, and recomputed E1 and ER from the saved error arrays. Log, candidate files and comparison JSON agree. [evaluate_holdout.py](../scripts/evaluate_holdout.py) freezes four existing candidates before evaluation: constant/10,000 and constant/30,000 `best_e1`, `best_er`, `latest`. It excludes validation episodes 0..199, samples **100,000** fixed single-frame windows from episodes **200..4999**, and runs all **4,800** remaining episodes autoregressively through frames 10..299. All candidates use identical samples and baseline errors, their saved inference settings, and no optimizer updates. The inference model, core evaluator and assignment reader remain unchanged. This is validation, not the own-test or hidden-grader score. Future tuning against these results makes this range development data too.

The script verifies the complete validation shard inventory and hashes, original source/weight hashes and the recorded selection-prefix size. Output includes copied frozen weights, a manifest, per-candidate E1/ER and diagnostic files, and `comparison.json`. Saved E1 pairs use local holdout indices in `windows` and original split indices in `global_windows`; rollout arrays include `global_episode_ids`, and diagnostic rows include `global_episode`. The full dataset is read once, with shallow episode-range views for both evaluation modes. No data are regenerated or moved.

[evaluate_holdout.sbatch](../cluster/evaluate_holdout.sbatch) requests one GPU, one CPU, 12 GB RAM and 90 minutes. It can use any eligible GPU node except the previously failed xgpe2/xgpe6 nodes; it does not pin xgpd3. All four candidates run sequentially in the same allocation after a CUDA smoke check. Excluding those nodes does not establish the cause of their earlier failures. The job does not require new dependencies. CPU verification passed **16 targeted tests**, covering episode-range boundaries, original reader targets, global-ID mapping, E1 and autoregressive ER. A four-candidate smoke evaluation on eight episodes / 64 windows completed; those tiny scores are pipeline checks and do not select a candidate.

Launch commands below are retained for reproduction; completed job 1069052 should not be resubmitted. Package and upload in **local PowerShell**:

```powershell
Set-Location 'D:\NUS CS\Y3 S1\CP4281\assignments\as4'
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.package_cluster --output outputs/part2_training/cluster_source_holdout.zip
scp 'outputs/part2_training/cluster_source_holdout.zip' soc-cluster:~/cp4281-as4/
ssh soc-cluster
```

Submit in the **cluster terminal**, retaining both existing source runs:

```bash
TASK_PROJECT_ROOT="$HOME/cp4281-as4"
"$TASK_PROJECT_ROOT/.venv/bin/python" -B -m zipfile -e "$TASK_PROJECT_ROOT/cluster_source_holdout.zip" "$TASK_PROJECT_ROOT/repo"
cd "$TASK_PROJECT_ROOT/repo"
mkdir -p "$TASK_PROJECT_ROOT/logs" "$TASK_PROJECT_ROOT/.tmp"
bash -n cluster/evaluate_holdout.sbatch &&
TASK_JOB_ID=$(sbatch --parsable cluster/evaluate_holdout.sbatch) &&
printf 'Submitted validation-holdout job %s\n' "$TASK_JOB_ID" &&
squeue -j "$TASK_JOB_ID"
```

Monitor in the same cluster session, or substitute the printed job number in a new session:

```bash
sacct -j "$TASK_JOB_ID" --format=JobID,State,ExitCode,Elapsed,MaxRSS
tail -n 80 "$HOME/cp4281-as4/logs/eval_holdout_${TASK_JOB_ID}.log"
```

Completed output root: `~/cp4281-as4/runs/holdout_1069052/`. Local checks can be reproduced with fresh output paths:

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest tests.test_holdout tests.test_metrics -v
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.evaluate_holdout --root outputs/part2_diagnostics/source_data --run-dir outputs/part2_training/cluster_runs/constant30k_1067571 --reference-dir outputs/lr_ablation/cluster_runs/lr_1067140/constant --output outputs/part2_training/holdout_plumbing_02 --device cpu --episodes 8 --windows 64 --batch-size 8 --smoke
```

Verified scores on the remaining 4,800 validation episodes:

| Fixed candidate | Update | E1 | ER (%) | Mean fraction of rollout frames with ground penetration > 2 cm |
|---|---:|---:|---:|---:|
| Previous constant run | 10,000 | 0.366666 | 12.469814 | 45.02% |
| Best E1 from selection prefix | 26,000 | **0.316782** | 12.254282 | 45.65% |
| Best ER from selection prefix | 21,000 | 0.378522 | **11.596280** | 50.82% |
| Latest | 30,000 | **0.328611** | 11.681668 | 40.38% |

The step-26,000 candidate remains below E1 1/3 on the larger, previously excluded validation range, with margin 0.016552. Its mean one-frame error is 0.96805 mm. The latest model also crosses the threshold and offers lower ER and ground-penetration frequency than step 26,000, while having less E1 margin (0.004723). The step-21,000 candidate has the lowest ER among these four but misses the E1 threshold. Both step 26,000 and step 30,000 improve E1 and ER against the old constant/10,000 model on this scope. Ground penetration remains frequent. These are verified validation results, not test or grading scores.

Retain step 26,000 as the main E1 candidate and step 30,000 as the rollout alternative. No final candidate or submission default has been changed. Before final test evaluation, the remaining work includes checking the packaged interface and the batch-256 speed/memory requirement for the chosen weights. No new inference, training or test data were needed for this downloaded-result audit. Only the available first local validation shard was independently hashed; the four other shard hashes were cross-checked against recorded manifests and are listed as unavailable locally. The comparison plot was visually checked. Its rollout panel shows the mean error curve; ER is the median of per-episode time means and must not be read directly from that curve.

Download once in **local PowerShell**; no new cluster job is needed:

```powershell
Set-Location 'D:\NUS CS\Y3 S1\CP4281\assignments\as4'
New-Item -ItemType Directory -Force 'outputs/part2_training/cluster_runs' | Out-Null
scp -r soc-cluster:/home/h/hongshan/cp4281-as4/runs/holdout_1069052 'outputs/part2_training/cluster_runs/'
scp soc-cluster:/home/h/hongshan/cp4281-as4/logs/eval_holdout_1069052.log 'outputs/part2_training/cluster_runs/'
```

Reproduce the saved-error audit and comparison plot in **local PowerShell**, using a fresh output directory on rerun:

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.check_holdout --run-dir outputs/part2_training/cluster_runs/holdout_1069052 --data-root outputs/part2_diagnostics/source_data --source-archive outputs/part2_training/cluster_source_holdout.zip --log outputs/part2_training/cluster_runs/eval_holdout_1069052.log --output outputs/part2_training/holdout_1069052_analysis
```

Artifacts: [audit result](../outputs/part2_training/holdout_1069052_analysis/integrity.json), [comparison plot](../outputs/part2_training/holdout_1069052_analysis/comparison.png), [English analysis](../outputs/part2_training/holdout_1069052_analysis/analysis.md). Original downloaded files remain unchanged.

### 2.1 Interface

Status: interface and trained-bundle GPU checks complete. The step-26,000 candidate is now frozen with history 2, geometry features and 5 mm attachment correction; the root `submission/` contains its seven verified files. Own-test metrics and final report remain pending. The earlier history-4 examples do not select the model's history.

[predict.py](../learned_sim/predict.py) defines `Simulator.history`, `__init__(weights_dir: str, device: str = "cuda")`, and `step(batch)`. Initialization loads `weights_dir/model.pt` once; missing weights raise an error. Development imports use `learned_sim.predict`. The generated submission supports direct `import predict` without the project source tree or a physics engine.

| Value | Contract |
|---|---|
| `history` | `(B, 4, H, 3)` float32 poses at frames `t-H+1` through `t`; each pose is COM x/y in metres and an unwrapped angle in radians. |
| `mask` | `(B, 4)` bool; true for real dynamic objects, false for zero-filled padding. |
| `scenes` | B Episodes containing geometry, materials, mass/inertia, static arena bodies, hinges and pins; `traj` is `None` during grading. |
| Return | A finite `(B, 4, 3)` tensor of poses at frame `t+1`, on any device; padding outputs are ignored. |

Dynamic rows follow `scene.dynamic`. Attachment body indices refer to the full Episode body arrays, including static bodies, and must be mapped to dynamic rows. Static geometry uses its stored pose; dynamic poses come from the supplied history. `step()` must work without `target` and must not require episode indices or frame numbers for prediction. Padding must be excluded from interactions and training losses.

Calls can mix episodes and frame numbers. Only scene-description features may be cached; motion information must not persist across calls. Inference must use trained neural weights without calling a physics engine. Section 2.2 also limits grading to one 24 GB GPU and average step time below 1 second at batch size 256.

[model.py](../learned_sim/model.py) now provides a provisional **57,612-parameter** scene MLP predicting corrections to constant-motion plus gravity (history >= 2; history 1 uses the last pose as its base). Positions use a 4 m scale, orientations use sin/cos, and history differences use 0.02 m / 0.05 rad scales. Output corrections use 0.01 m / 0.05 rad scales, while returned angles remain unwrapped. Scene inputs include shape/material/mass descriptors, static poses, and hinge/pin anchors mapped to dynamic slots. It does not read trajectories, QA, seeds, initial dynamic poses or initial velocities. This reference is not a final architecture choice.

Provisional history is **2**, the minimum needed to estimate velocity from poses. `DEFAULT_HISTORY` in `learned_sim/model.py` is the declaration source; checkpoint settings must match `Simulator.history`. Change it before training another history, then compare validation results before making the final choice. Checkpoints store format/model identifiers, configuration and a strict state dict; inference uses evaluation and inference modes.

Reproduce locally from the project root (PowerShell, existing environment; no installation):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest -v tests.test_predict
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.audit_2_1 --root outputs/section_1_7/benchmark_data --smoke
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest discover -s tests -t . -v
```

All **79 tests passed**, including **16 interface/packaging tests** covering weight-dependent predictions, continuous angles, batch sizes 1/256, padding isolation, full-body ID mapping, absent trajectories, unchanged inputs, interleaved calls, training gradients, history/checkpoint mismatch, standalone bundle loading, and packaging guards. The unchanged assignment reader still passed its source-copy check.

The existing 50-episode local benchmark validation shard covered all seven templates and 1–4 objects. The audit passed at batch sizes 1/7/256 with `traj=None`, mixed time windows, repeated calls, and three feedback steps. The original v1 audit after the directory move averaged **0.0278 s** per 256-scene CPU call. The **v2 trained-smoke checkpoint** also passed, averaging **0.0167 s** across five calls with one CPU thread; report: [interface_v2.json](../outputs/part2_training/interface_v2.json). These are interface timings, not GPU-limit certification or accuracy results.

`--smoke` explicitly creates untrained test weights under `.tmp/` and deletes them afterward. Those earlier checks did not create a root submission; the later frozen step-26,000 bundle is recorded in 2.4. To audit supplied weights, replace `--smoke` with `--weights-dir <directory>` and use `--device cuda` inside a GPU allocation. The interface audit itself performs no training or scoring. Runtime requirements list only NumPy and PyTorch; local versions are NumPy 1.26.4 and PyTorch 2.7.1+cu126. Cluster CUDA and trained-bundle checks are recorded above and in 2.2.

Development code lives only in `learned_sim/`. [package_submission.py](../scripts/package_submission.py) validates a supplied checkpoint and copies `predict.py`, `model.py`, `contact_features.py`, `attachments.py`, `__init__.py`, `requirements.txt` and `model.pt` into a fresh `submission/`. It refuses existing destinations and creates no output when weights are missing. Packaging tests use temporary test weights under `.tmp/`; they do not leave a project-root submission behind. Inspect the future packaging command now without creating a bundle:

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.package_submission --help
```

After training, invoke it with `--weights-dir` pointing to the directory containing the chosen `model.pt`; the default output is the project-root `submission/`. Regenerate a fresh bundle from development sources when needed rather than editing generated copies.

The cluster source packager includes `learned_sim/`, its requirements and the submission packager, but excludes generated `submission/`, weights and data. Build a separate interface source archive locally; this does not upload anything:

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.package_cluster --output outputs/section_2_1/cluster_source_interface.zip
```

**Trained-candidate standalone interface checks: local CPU complete; GPU checks prepared.** [check_candidate_interface.py](../scripts/audits/check_candidate_interface.py) packages the frozen step-26,000 and step-30,000 weights from `holdout_1069052` into output-directory candidate bundles. The root `submission/` is not created or promoted. An isolated `python -I` worker imports `predict` directly from each bundle while blocking project and common physics-engine imports. Real validation scenes, with `traj=None` and no target, cover batches 1, 7 and 256, all seven scene types and 1–4 objects; a second 256-scene batch contains four dynamic objects per scene. The original reader, model and checkpoint settings remain unchanged.

Both trained candidates pass shape/finite/padding checks, interleaved calls, reversed batch order, poisoned padding, unchanged inputs/scenes and ten feedback steps. Packaged predictions agree with development inference; copied weight hashes match the holdout manifest. Each 256-scene timing uses five warm-up and 50 measured calls with one CPU thread. CPU inputs remain on CPU, so GPU measurements will include feature processing, transfers and synchronization. CPU results:

| Candidate | Mixed batch 256, mean seconds | Four-object batch 256, mean seconds |
|---|---:|---:|
| Step 26,000 | 0.07905 | 0.08486 |
| Step 30,000 | 0.07767 | 0.08608 |

These local timings do not certify GPU limits. Reports and candidate bundles: `outputs/part2_training/candidate_interface_cpu_01/`. All **16 interface/packaging tests passed** when run alone. An earlier concurrent run failed to load a PyTorch DLL with Windows error 1455 (paging-file shortage); sequential execution passed without an environment change. Avoid overlapping these PyTorch checks on this machine. No dependencies were installed and no test split was read.

Local reproduction (**PowerShell**, use fresh output paths):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.check_candidate_interface --root outputs/part2_diagnostics/source_data --run-dir outputs/part2_training/cluster_runs/holdout_1069052 --output outputs/part2_training/candidate_interface_cpu_01 --device cpu
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest tests.test_predict -v
```

**Interaction H4 standalone candidate: local CPU PASS; GPU job 1078973 PASS; downloaded artifacts verified.** The step-47,500 distance-trained candidate from `distance_val_1078497` is packaged separately, retaining the original MLP submission. Its broader-validation scores are E1 0.132224 and ER 8.176677%; these remain development scores. History is four and the network has 80,451 parameters.

`scripts/package_interaction_submission.py` exports only the scene encoder, interaction model and Simulator inference definitions from their ASTs. Executable definitions are checked for AST identity; only the Simulator class name changes. Training loaders, checkpoint writers and legacy MLP imports are omitted. Contact/attachment helpers and requirements are copied unchanged, and trained weights are copied byte-for-byte. The seven bundle files are `predict.py`, `model.py`, `contact_features.py`, `attachments.py`, `__init__.py`, `requirements.txt` and `model.pt`. Existing destinations are refused; no root submission is replaced.

Three new export tests passed for AST identity, package imports, exact neural prediction agreement, ignored future/seed/QA/initial-dynamic-pose/velocity fields, padding and overwrite/history guards. The complete CPU check also passed in a separate `python -I -B` worker, blocking project and physics-engine imports. Real fixtures cover batches 1, 7, mixed 256 and all-four-body 256, with all seven scene types and 1–4 dynamic bodies. Packaged predictions match development inference **exactly** for all four fixtures. Interleaved calls, reversed batch order, NaN padding, unchanged inputs/scenes and ten feedback steps pass. One-thread CPU batch-256 means are 0.13668 s mixed and 0.14427 s all-four-body (five warm-ups / 50 measured calls each); these do not certify GPU limits.

The CPU candidate bundle is reviewable at `outputs/part2_training/interaction_interface_cpu_v1/prepared/submission/`; `export_manifest.json`, `interface.json`, saved fixture predictions and `comparison.json` record hashes/checks. `scripts/audits/check_interaction_interface.py` runs preparation/reference and isolated-worker stages sequentially so the local parent does not keep a second PyTorch runtime in memory. The original root submission's before/after state is checked. An absent cluster root submission is allowed, so the old MLP weights need not be uploaded solely for this check. No dependency installation, training, test access or promotion occurs.

Reproduce locally with fresh outputs (**PowerShell**, existing environment):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest tests.test_interaction_export -v
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.check_interaction_interface --root outputs/part2_diagnostics/source_data --validation-run outputs/part2_training/cluster_runs/distance_val_1078497 --output outputs/part2_training/interaction_interface_cpu_repeat --device cpu --candidate distance_47500
```

GPU verification is prepared in `cluster/check_interaction_interface.sbatch`: one GPU, one CPU, 8 GB host RAM and a 20-minute time limit. The same isolated worker checks synchronized end-to-end step timing and sampled process/allocator GPU memory. PASS requires mean batch-256 time below one second and observed memory below 24 GiB; unavailable process-memory measurements produce an incomplete result. Existing CUDA/NumPy/PyTorch dependencies are reused. Package/upload (**local PowerShell**):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.package_cluster --output outputs/part2_training/cluster_source_interface_h4.zip
scp 'outputs/part2_training/cluster_source_interface_h4.zip' soc-cluster:~/cp4281-as4/cluster_source_interface_h4.zip
```

Submit once (**cluster terminal**):

```bash
cd "$HOME/cp4281-as4/repo"
"$HOME/cp4281-as4/.venv/bin/python" -B -m zipfile -e "$HOME/cp4281-as4/cluster_source_interface_h4.zip" .
mkdir -p "$HOME/cp4281-as4/logs" "$HOME/cp4281-as4/.tmp"
bash -n cluster/check_interaction_interface.sbatch &&
TASK_JOB_ID=$(sbatch --parsable cluster/check_interaction_interface.sbatch) &&
printf 'Submitted H4 interface job %s\n' "$TASK_JOB_ID"
```

Log: `~/cp4281-as4/logs/interaction_interface_JOBID.log`; results: `~/cp4281-as4/runs/interaction_interface_JOBID/`, including `prepared/submission/`, `interface.json` and `comparison.json`. Source-only upload contains no weights/data; the broader-validation run supplies the candidate weights. Download verification is complete; candidate freezing and final evaluation remain pending.

Job **1078973** reports `COMPLETED`, exit `0:0`, elapsed **21 seconds**, on xgpd0 / NVIDIA TITAN V (11.77 GiB). Downloaded reports and the terminal log agree. The isolated worker reports PASS, history four and GPU limits certified. Mixed batch-256 mean is **0.030704 s** and all-four-body batch-256 mean is **0.034147 s**, each over 50 measured calls after five warm-ups. Peak allocator allocation/reservation is **28.77 / 48 MiB**; sampled process memory peaks at **426 MiB**, below 24 GiB. Development-versus-exported GPU prediction differences are at most 4.77e-7 across the shown fixtures. Input/mask/scene immutability, poisoned padding, interleaved calls, batch reordering and ten feedback steps pass while project/physics-engine imports are blocked. These are interface/runtime checks, not a hidden-grader score.

The cluster report has `original_submission_present=false` and `original_submission_matches_frozen_manifest=false`: the cluster had no root submission before this task. Its before/after state is unchanged. These flags do not indicate a failed candidate check or removal of the local fallback submission. The supplied log reports no test access and no promotion.

Download originals (**local PowerShell**):

```powershell
New-Item -ItemType Directory -Force 'outputs/part2_training/cluster_runs' | Out-Null
scp -r soc-cluster:~/cp4281-as4/runs/interaction_interface_1078973 'outputs/part2_training/cluster_runs/'
scp soc-cluster:~/cp4281-as4/logs/interaction_interface_1078973.log 'outputs/part2_training/cluster_runs/'
```

The downloaded seven-file bundle, source/fixture/launch hashes, saved predictions and broader-validation weight identity passed local audit. Weight SHA-256 is `82ed8e02f0f7292de32b99419b04c4acb7bed1ebe8ff9cd08e77b0a087709fad`. The actual downloaded bundle also passed a fresh isolated CPU replay; its maximum absolute difference from the saved GPU predictions is 4.77e-7. The original root submission and frozen selection remain unchanged. Audit: `outputs/part2_training/interaction_interface_1078973_analysis/audit.json`. This step performed no training, test access or submission replacement.

Reproduce the download audit with a fresh output directory (**local PowerShell**):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.check_downloaded_interaction_interface --interface-run outputs/part2_training/cluster_runs/interaction_interface_1078973 --validation-run outputs/part2_training/cluster_runs/distance_val_1078497 --output outputs/part2_training/interaction_interface_1078973_analysis_repeat
```

### 2.2 Rules

Status: rules review and environment preflight complete. Local inference checks and cluster CUDA forward/backward passed. Training provenance and the final trained-model GPU memory/timing checks remain required before submission; this preflight does not certify a finished model.

| Assignment rule | Current evidence and remaining work |
|---|---|
| Prediction from a trained neural network | `step()` calls the loaded neural corrector. Local/GPU smoke and a 3,000-update full-train-pool GPU pilot produced checkpoints; the final training budget and model selection remain pending. |
| Non-learned processing allowed | Velocity/geometry calculations, particle conversion, rigid fitting, integration, and hinge/pin position correction are permitted around the network. Position-only attachment correction is implemented and tested as an optional postprocess; the fixed-weight validation trade-off is recorded above. |
| No physics engine/simulator in `step()` | Inference sources use NumPy/PyTorch only. The isolated bundle test now executes `step()` while blocking project/generator and common physics-engine imports. |
| Own generator data only | Local smoke used our benchmark train split; GPU smoke used a formal prefix, and pilot 1064788 sampled from all 90,000 formal train episodes. Actual train/val header and loaded counts passed. Test remains untouched; no external training data is used. |
| No hidden motion state | Each call reads its own batch; no motion cache is implemented. Interleaved-call and batch-order checks pass. Only scene-description features may be cached later. |
| History 1–10 | Provisional history 2 is declared and checked against checkpoint settings. Final selection remains pending. |
| One 24 GB GPU; mean step below 1 s for 256 scenes | Job 1069611 passed for both trained bundles on one TITAN V (11.77 GiB): batch-256 means 0.02887–0.03386 s, allocator peak reserved 26 MiB, sampled process memory at most 404 MiB. Downloaded bundle/report hashes and saved predictions passed local audit. |
| Runtime dependencies listed | `learned_sim/requirements.txt` lists NumPy and PyTorch and is copied into the submission. NumPy 1.26.4 and PyTorch 2.7.1+cu126 now work in the cluster venv; finalize reproducible version constraints with the trained model. |

**Candidate GPU interface/limits job: corrected retry 1069611 completed; original files verified.** Slurm reports `COMPLETED`, exit `0:0`, elapsed **27 seconds**, on xgpd1 / NVIDIA TITAN V (11.77 GiB). Both candidates report standalone interface and GPU-limit checks passing, and the parent finishes with `Candidate interface checks PASS`. Local audit verified checker/archive/launch hashes, exactly seven bundle files, validation-candidate weight hashes, fixture hash, and agreement between individual reports, comparison JSON and terminal log. Repeating CPU inference on the downloaded fixtures reproduces saved GPU predictions within a maximum absolute difference of 2.3842e-7. Earlier job **1069416** failed, exit `1:0`, after 15 seconds on xgpd1. CUDA smoke passed on a TITAN V; the worker then failed before candidate inference because `set_per_process_memory_fraction` requires an indexed device and received `torch.device('cuda')`. `indexed_device()` now resolves an unindexed CUDA device to `cuda:current_device`; explicit indices and CPU are preserved. Two regression tests passed. The duplicate submission **1069535** has no confirmed final state in the supplied output and should not be relied on for the corrected check. Preserve the original failed log; no training weights were affected.

Verified trained-bundle GPU results (CPU input, five warm-up and 50 synchronized measured calls per batch):

| Candidate | Mixed batch 256 mean (s) | Four-object batch 256 mean (s) | Peak allocator reserved (MiB) | Largest sampled process memory (MiB) |
|---|---:|---:|---:|---:|
| Step 26,000 | 0.030089 | 0.033859 | 26 | 404 |
| Step 30,000 | 0.028871 | 0.032584 | 26 | 404 |

Both workers report finite shapes/padding, unchanged inputs, call independence, ten feedback steps, isolated imports and `gpu_limits_pass=true`. The parent also checks packaged predictions against development CPU inference. These measurements satisfy the tested time/memory limits on this allocation; they do not establish hidden-grader accuracy. The selected GPU has less than the 24 GiB budget. No training or own-test evaluation ran.

The corrected worker previously executed all interface checks and timed both candidates on the local RTX 4060 Laptop GPU. Step 26,000 averaged 0.04742 / 0.06180 seconds for mixed/four-object batches; step 30,000 averaged 0.05923 / 0.06787 seconds. Both recorded 15.84 MiB peak allocated / 26 MiB peak reserved memory. Windows returned no readable process-memory samples, so both probes exited with an incomplete GPU-memory check rather than certifying the limit. Missing process-memory evidence is now also marked `INCOMPLETE` in the worker JSON (the first probe predates that reporting adjustment). The successful Linux cluster measurements above complete that missing check.

[check_interface.sbatch](../cluster/check_interface.sbatch) requests one GPU, one CPU, 8 GB host RAM and 15 minutes, excluding the previously failed xgpe2/xgpe6 nodes without pinning a node. CUDA must pass before the same two isolated-bundle checks run sequentially. Each worker sees exactly one GPU, records synchronized end-to-end step times, allocator peaks and process GPU-memory samples from `nvidia-smi`. On devices larger than the grading budget, the PyTorch allocator is capped at 23 GiB to leave context headroom. The job fails if either batch-256 mean reaches 1 second, allocator/process memory reaches 24 GiB, or process memory cannot be read. Process samples complement allocator peaks; they are not a continuous measurement of every driver allocation. Actual GPU model is recorded, so this is evidence for the measured environment rather than a hidden-grader guarantee. No training or accuracy evaluation runs.

Launch commands below are retained for reproduction; completed job 1069611 should not be resubmitted. Upload the source-only archive in **local PowerShell**:

```powershell
Set-Location 'D:\NUS CS\Y3 S1\CP4281\assignments\as4'
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.package_cluster --output outputs/part2_training/cluster_source_interface_fix.zip
scp 'outputs/part2_training/cluster_source_interface_fix.zip' soc-cluster:~/cp4281-as4/
ssh soc-cluster
```

Submit in the **cluster terminal**; the existing `runs/holdout_1069052/` result supplies the frozen weights:

```bash
TASK_PROJECT_ROOT="$HOME/cp4281-as4"
"$TASK_PROJECT_ROOT/.venv/bin/python" -B -m zipfile -e "$TASK_PROJECT_ROOT/cluster_source_interface_fix.zip" "$TASK_PROJECT_ROOT/repo"
cd "$TASK_PROJECT_ROOT/repo"
mkdir -p "$TASK_PROJECT_ROOT/logs" "$TASK_PROJECT_ROOT/.tmp"
bash -n cluster/check_interface.sbatch &&
TASK_JOB_ID=$(sbatch --parsable cluster/check_interface.sbatch) &&
printf 'Submitted interface job %s\n' "$TASK_JOB_ID" &&
squeue -j "$TASK_JOB_ID"
```

Check the new task in the **cluster terminal** (replace the variable with the printed number after reconnecting):

```bash
sacct -j "$TASK_JOB_ID" --format=JobID,State,ExitCode,Elapsed,MaxRSS
tail -n 80 "$HOME/cp4281-as4/logs/interface_${TASK_JOB_ID}.log"
```

Completed output root: `~/cp4281-as4/runs/interface_1069611/`, with candidate bundles, individual interface JSON/NPZ reports and `comparison.json`. Root `submission/` and all original weights remain unchanged. Final candidate choice, own-test E1/ER and report preparation remain later steps.

Download the existing output in **local PowerShell**, not the cluster shell:

```powershell
Set-Location 'D:\NUS CS\Y3 S1\CP4281\assignments\as4'
New-Item -ItemType Directory -Force 'outputs/part2_training/cluster_runs' | Out-Null
scp -r soc-cluster:/home/h/hongshan/cp4281-as4/runs/interface_1069611 'outputs/part2_training/cluster_runs/'
scp soc-cluster:/home/h/hongshan/cp4281-as4/logs/interface_1069611.log 'outputs/part2_training/cluster_runs/'
```

Downloaded interface-run audit (**local PowerShell**; use a fresh report path on rerun):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.check_interface_run --run-dir outputs/part2_training/cluster_runs/interface_1069611 --holdout-dir outputs/part2_training/cluster_runs/holdout_1069052 --source-archive outputs/part2_training/cluster_source_interface_fix.zip --log outputs/part2_training/cluster_runs/interface_1069611.log --output outputs/part2_training/interface_1069611_analysis/integrity.json
```

Artifacts: [interface-run audit](../outputs/part2_training/interface_1069611_analysis/integrity.json), [English analysis](../outputs/part2_training/interface_1069611_analysis/analysis.md). This audit repeated CPU inference on saved validation fixtures only. It changed no original files, model weights or submission defaults, and did not read the test split. Candidate choice and final own-test E1/ER remain pending.

Local code verification (PowerShell, project root):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest -v tests.test_predict
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.check_training_env --data-root outputs/section_1_7/benchmark_data
```

[attachments.py](../learned_sim/attachments.py) keeps the network's angles and translates COMs to enforce chosen hinge/pin offsets. Zero tolerance enforces coincidence. Positive tolerance preserves each small gap and caps larger gap vectors at the chosen radius without changing their directions. All constraints are solved together, minimizing mass-weighted squared translation for those chosen offsets; this is not a nearest-point solution over every permissible gap direction. Unpinned components retain their mass-weighted COM. A batched 4-by-4 float64 solve uses the assignment's hinge forest and at most one pin, then returns the original dtype/device. The code reads only scene masses/anchors and this call's predicted poses, with no engine, contact response or motion cache. Geometric consistency alone does not make motion accurate.

Legacy checkpoints default to no correction and zero tolerance. Optional top-level checkpoint fields `position_correction="attachments"` and `attachment_tolerance_m` configure correction when loading. The evaluator accepts `--position-correction attachments --attachment-tolerance-mm 5` for development and records the effective settings; CLI tolerance is in millimetres, checkpoint tolerance in metres. Tolerance must be finite/nonnegative and a CLI override requires active attachment correction. Existing checkpoint files were not modified. Packaging includes the helper; the isolated import-blocking test executes corrected inference with a positive tolerance without the project or a physics engine.

The latest full suite passed **126 tests**, including attachment geometry, gradients, legacy/checkpoint loading, call independence, correction-aware optimization, data completeness, LR policies and conflicting E1/ER checkpoint selection. Run from **local PowerShell**:

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest discover -s tests -t . -v
```

All 16 interface/packaging tests passed after strengthening the isolated inference check. The inventory confirmed local NumPy 1.26.4, PyTorch 2.7.1+cu126 and pyb2d3 0.11.1; inventory mode did not import PyTorch. The local benchmark counts remain 1,000/50/50 and are not the formal training dataset.

[check_training_env.py](../scripts/audits/check_training_env.py) uses only the standard library in inventory mode. It reports the current Python executable, installed package versions/locations, Slurm context, and optional metadata/shard counts without loading trajectories. It installs nothing. Optional `--gpu-smoke` performs a tiny CUDA tensor forward/backward check, without a simulator, optimizer or model training; use it only in a GPU allocation after choosing an environment. It does not certify model accuracy or the final GPU limits.

First upload only the environment probe from **local PowerShell**, using the established SSH alias:

```powershell
scp "D:\NUS CS\Y3 S1\CP4281\assignments\as4\scripts\audits\check_training_env.py" soc-cluster:/home/h/hongshan/cp4281-as4/repo/scripts/audits/
ssh soc-cluster
```

Then run discovery in the **cluster terminal**. These commands do not allocate a GPU, install packages or start training:

```bash
cd "$HOME/cp4281-as4/repo"
export TMPDIR="$HOME/cp4281-as4/.tmp"
mkdir -p "$TMPDIR"
sinfo -o "%P %a %l %D %G"
sacctmgr -n show assoc where user="$USER" format=Account,Partition,QOS
if type module >/dev/null 2>&1; then
  module -t avail 2>&1 | grep -Ei 'torch|cuda|python|conda' || true
fi
"$HOME/cp4281-as4/.venv/bin/python" -B -m scripts.audits.check_training_env --data-root "$HOME/cp4281-as4/data/rigid_v1"
```

Cluster inventory received from the user: login host `xlogin1`, existing venv Python 3.12.3, system NumPy 1.26.4, pyb2d3 0.11.1, and **no PyTorch**. Formal metadata remains complete at 90,000/5,000/5,000 episodes and 90/5/5 shards. `sinfo` lists `gpu` (3 hours) and `gpu-long` (3 days), with H200/H100/A100 and `nv` GRES entries. These are configured resources, not proof of idle capacity or account access. Association output shows account `allusers`, no partition-specific entry, and QOS `normal`; the QOS name does not restrict the association to the CPU partition named `normal`. The module filter produced no output, so no reusable module has been identified. Shared-filesystem free space is not personal quota.

Completed allocation probe, in the **cluster terminal**: request one GPU for at most three minutes, waiting at most 30 seconds for allocation. It prints driver/GPU details and tests the compute node's system Python for existing CUDA-capable PyTorch. It installs nothing and runs no model training:

```bash
cd "$HOME/cp4281-as4/repo"
export TMPDIR="$HOME/cp4281-as4/.tmp"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
srun --partition=gpu --account=allusers --qos=normal \
  --nodes=1 --ntasks=1 --cpus-per-task=1 --gres=gpu:1 \
  --mem=2G --time=00:03:00 --immediate=30 \
  --chdir="$HOME/cp4281-as4/repo" bash -c '
hostname
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
command -v python python3 conda mamba || true
python3 -B -m scripts.audits.check_training_env --gpu-smoke
'
```

User-supplied first-probe result: job **1060671** was allocated successfully on **xgpf11**, using account `allusers`, QOS `normal` and partition `gpu`. The GPU was a **Tesla T4**, with **15,360 MiB (15 GiB)** visible memory and driver **580.178.04**; `CUDA_VISIBLE_DEVICES=0`. System Python `/usr/bin/python3` is 3.12.3 with NumPy 1.26.4, but no PyTorch. No `conda` or `mamba` executable was reported. The final `ModuleNotFoundError: No module named 'torch'` explains exit code 1: allocation and driver query succeeded, while the Python CUDA test could not run. The later venv probe below verifies PyTorch CUDA execution.

Dependency installation completed in `~/cp4281-as4/.venv`: **torch 2.7.1+cu126**, matching the locally tested version, plus its CUDA runtime and Python dependencies. The [official PyTorch instructions](https://pytorch.org/get-started/previous-versions/) list this build, and the [official wheel index](https://download.pytorch.org/whl/cu126/torch/) includes CPython 3.12 Linux x86-64. No torchvision, torchaudio, system driver or separate toolkit was installed by this command. The earlier budget was 5–7 GB additional installed files and 10 GB installation headroom; the user's actual `du -sh` result is **4.0 GiB for the entire venv** (rounded), which replaces the installed-size estimate. Temporary files use `~/cp4281-as4/.tmp` and pip caching is disabled. The existing NumPy and generator environment are reused; no local C: installation is involved.

The installation log confirms torch 2.7.1+cu126, Triton 3.3.1, SymPy 1.14.0 and mpmath 1.3.0. Pip retained the old SymPy/mpmath packages under `/usr/lib/python3/dist-packages` because they are outside the venv, and installed the required versions inside the venv. The `Can't uninstall` messages are followed by a successful installation, not an installation failure.

Completed installation commands, retained for reproduction (**cluster login terminal**; no need to reinstall):

```bash
quota -s
export TMPDIR="$HOME/cp4281-as4/.tmp"
mkdir -p "$TMPDIR"
"$HOME/cp4281-as4/.venv/bin/python" -m pip install \
  --disable-pip-version-check --no-cache-dir --only-binary=:all: \
  torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
du -sh "$HOME/cp4281-as4/.venv"
```

Completed CUDA check using the existing venv in a fresh short GPU allocation (**cluster terminal**):

```bash
cd "$HOME/cp4281-as4/repo"
export TMPDIR="$HOME/cp4281-as4/.tmp"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
srun --partition=gpu --account=allusers --qos=normal \
  --nodes=1 --ntasks=1 --cpus-per-task=1 --gres=gpu:1 \
  --mem=2G --time=00:03:00 --immediate=30 \
  --chdir="$HOME/cp4281-as4/repo" \
  "$HOME/cp4281-as4/.venv/bin/python" -B -m scripts.audits.check_training_env \
  --data-root "$HOME/cp4281-as4/data/rigid_v1" --gpu-smoke
```

User-supplied CUDA result: **PASS** for a small forward/backward tensor calculation. No optimizer or model training was run.

| Verified cluster result | Value |
|---|---|
| Slurm job / node / partition | 1060753 / xgpe1 / gpu |
| Python executable | `~/cp4281-as4/.venv/bin/python` |
| Python / NumPy / PyTorch | 3.12.3 / 1.26.4 / 2.7.1+cu126 |
| CUDA runtime | 12.6 |
| Visible GPUs / device used | 1 / cuda:0 |
| GPU / reported capacity | NVIDIA TITAN RTX / 23.459 GiB |
| Probe peak allocated / reserved | 16.313 / 22.0 MiB (PyTorch allocator only) |
| Formal data metadata / shards | complete, 90,000/5,000/5,000 episodes, 90/5/5 shards |

The `torch_imported=false` field records inventory state before the GPU test imports PyTorch; the later `gpu_smoke` block confirms CUDA execution. The allocator figures describe only this tiny hardware probe and exclude memory outside PyTorch's allocator. They are not model-training or batch-256 inference memory measurements. Generic `--gres=gpu:1` allocated different GPU types across the two probes; future timing reports must record the actual device.

Prefer an existing compatible GPU/PyTorch environment; discuss installation location, purpose and expected disk use before adding dependencies. Final batch-256 memory/timing checks must be repeated with the trained submission before hand-in, within the assignment's single-24-GB-GPU budget even if the cluster device is larger.

#### Experimental interaction model and longer history (2026-11-05)

This separate experiment targets E1 below 1/6. The frozen step-26,000 submission, selection manifest and reported own-test results remain the baseline. New runs use train/validation data only; the previous test split is not used to choose improvements.

`learned_sim/interaction.py` encodes each body with shared weights and exchanges messages between nearby or hinged bodies in three rounds within each call. Nodes contain body geometry/material, current pose, history differences and pin information; edges contain relative pose, contact features and hinge anchors. Static bodies supply scene context. The shared encoder, message/update networks and pose head use width 96, with **80,451 parameters**. H2 and H4 use identical parameter layouts and initial values: H2 zero-pads the two unavailable older differences. Predictions remain neural corrections to the same extrapolation baseline, followed by the existing 5 mm attachment correction.

`scripts/train_interaction.py` trains either this model or the existing MLP. `scripts/interaction_ablation.py` runs three arms sequentially: MLP H2, interaction H2 and interaction H4. Each receives identical `(episode,t)` training draws, seeds, batch size and optimizer settings. Shared training times are `t=3..298`, giving 296 possible targets per episode for both histories; this differs from the historical H2 training pool. The loss remains raw particle MSE, AdamW uses constant LR 3e-4, weight decay 1e-6 and gradient clipping 1. `foreach=False` avoids the local CUDA failure encountered in the first smoke attempt. The runner checks matching data/source hashes, training-pair digests, validation pairs and baseline errors. H2/H4 initial parameter hashes must also agree. It never promotes a model automatically.

Local checks: four new tests passed for matched sampling/initialization, finite gradients and padding, body permutation, checkpoint loading, batch sizes through 256, and interleaved stateless calls. The CPU smoke ran 20 updates per arm on 16 own training episodes, with 64 fixed validation windows and eight complete rollouts per arm. E1 was 0.394257 / 0.374522 / 0.340169 for MLP H2 / interaction H2 / interaction H4; these tiny samples check the pipeline and cannot establish an architecture ranking. Results and matching checks are in `outputs/part2_training/interaction_smoke_cpu_v2/comparison.json`. The first CUDA attempt stopped with a memory-allocation/unknown-CUDA error at an optimizer update; its incomplete outputs remain under `interaction_smoke_local_v1`. After switching all arms to `foreach=False`, interaction H4 completed a separate 20-update CUDA smoke with batch 128 on the local RTX 4060 Laptop GPU: allocator peak allocated 45.91 MiB / reserved 70 MiB, including validation rollouts. This is not the final batch-256 runtime audit. Results are in `outputs/part2_training/interaction_h4_cuda_v2/summary.json`.

Reproduce the CPU smoke with a fresh output directory (**local PowerShell**, existing environment):

The full local suite also passed: **139 tests**, including the four new interaction tests (`outputs/part2_training/interaction_tests_v2.log`).

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest tests.test_interaction -v
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.interaction_ablation --root outputs/part2_diagnostics/source_data --output outputs/part2_training/interaction_smoke_cpu_repeat --purpose smoke --device cpu --steps 20 --batch-size 8 --max-train-episodes 16 --validate-every 20 --val-windows 32 --val-episodes 8 --rollout-episodes 2 --final-windows 64 --final-episodes 8
```

The cluster pilot uses all 90,000 train episodes as its sampling pool and runs each arm for **5,000 updates**, batch 128. Every 500 updates it selects on 2,000 E1 windows from the first 200 validation episodes and checks 32 rollouts; each arm's best-E1 checkpoint then receives 20,000 E1 windows and 200 full rollouts on those same development episodes. This is a budget-matched pilot, not a final quality claim. Remaining validation episodes can support a larger comparison later; they were already used in the earlier model comparison and are development data. Latest optimizer/RNG states and every validation snapshot are retained as inputs to the continuation workflow below.

Job **1075143** completed with exit `0:0` in **14m42s**, according to the supplied Slurm output and terminal-log tail. Downloaded original artifacts passed local audit: all 30 validation snapshot hashes, selected/latest aliases, initial parameters, optimizer/model state agreement, regenerated training draws and final sampler state, common settings/source hashes, matching evaluation pairs/baseline errors, and E1/ER recomputation from saved error arrays. The frozen submission hashes still match. The audit reads no dataset or test files and does not rerun inference. Results and inspected development curves are in `outputs/part2_training/interaction_pilot_1075143_analysis/`.

Reproduce the artifact audit (**local PowerShell**, use a fresh output directory):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.check_interaction_pilot --run-dir outputs/part2_training/cluster_runs/interaction_pilot_1075143 --output outputs/part2_training/interaction_pilot_1075143_analysis_repeat
```

| 5,000-update pilot arm | Selected step | Validation E1 (20,000 windows) | Validation ER (200 episodes) |
|---|---:|---:|---:|
| MLP H2 | 2,500 | 0.413712 | 13.2661% |
| Interaction H2 | 4,000 | 0.302236 | 10.3825% |
| Interaction H4 | 3,500 | 0.288208 | 16.5184% |

At this budget, body-wise encoding/message passing improves both metrics with H2. H4 further reduces E1 but increases ER at its selected best-E1 checkpoint. These are development scores from the same first 200 validation episodes; they cannot be directly compared with the frozen model's full own-test score. Neither new arm reaches E1 below 1/6. Preserve both new histories for curve/checkpoint review before choosing the next training experiment; the frozen submission is unchanged.

Curve review: H4's step-2,000 checkpoint has E1 0.311884 and ER 9.7171% on the small selection scope (2,000 windows / 32 episodes), whereas step 3,500 minimizes selection E1 but has selection ER 15.3212%. H2's best small-scope ER is 9.0492% at step 2,000. This motivated the common-scope comparison below. Chain scenes remain weak at the selected best-E1 checkpoints: E1 0.4813 for H2 and 0.4274 for H4 on the 200-episode development scope.

**Retained-checkpoint comparison (2026-11-05): completed locally, no training.** `scripts.evaluate_interaction_candidates` evaluated the best-ER, best-E1 and latest checkpoint from each interaction arm. All six used the same 20,000 windows and first 200 validation episodes, seed 4281, batch 128 and 290 autoregressive predictions per episode. The local validation shard's hash matches the formal training manifest; it is an exact prefix of the formal split. Runs used the existing local RTX 4060 Laptop GPU and took 211.6 seconds. No cluster job, dependency installation, test access or submission promotion was needed.

| History | Selected by pilot | Step | Common-scope E1 | Common-scope ER |
|---|---|---:|---:|---:|
| 2 | Best ER on 32 episodes | 2,000 | 0.330153 | 9.3771% |
| 2 | Best E1 on 2,000 windows | 4,000 | 0.302236 | 10.3826% |
| 2 | Latest | 5,000 | 0.326110 | 12.3617% |
| 4 | Best ER on 32 episodes | 2,000 | 0.326411 | 9.6844% |
| 4 | Best E1 on 2,000 windows | 3,500 | 0.288208 | 16.5185% |
| 4 | Latest | 5,000 | 0.295691 | 14.0851% |

H4 can produce a rollout score close to H2 at an earlier checkpoint; its worse best-E1 rollout score is a checkpoint trade-off, not evidence that every H4 checkpoint is worse. Neither history is consistently better on both metrics. The last update is also worse than an earlier checkpoint on both metrics in each arm, so retaining snapshots remains necessary. These results do not establish overfitting or the cause of the fluctuations. A longer matched training comparison of both histories is the next proposed experiment; none has started.

Results, per-candidate error arrays/diagnostics and protocol are in `outputs/part2_training/interaction_candidates_1075143/`. Independent array recomputation and pair/baseline checks passed for all six. Repeated best-E1 scores agree with the cluster within 8.72e-9 E1 and 5.10e-5 ER percentage points. Frozen submission hashes still match. Reproduce with a fresh output (**local PowerShell**, existing environment):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.evaluate_interaction_candidates --run-dir outputs/part2_training/cluster_runs/interaction_pilot_1075143 --root outputs/part2_diagnostics/source_data --output outputs/part2_training/interaction_candidates_1075143_repeat --device cuda
```

Historical pilot reproduction (**local PowerShell**; job 1075143 is complete, so do not resubmit it):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.package_cluster --output outputs/part2_training/cluster_source_interaction_pilot.zip
scp 'outputs/part2_training/cluster_source_interaction_pilot.zip' soc-cluster:~/cp4281-as4/cluster_source_interaction_pilot.zip
```

Extract and submit once (**cluster terminal**; existing venv, no installation):

```bash
cd "$HOME/cp4281-as4/repo"
"$HOME/cp4281-as4/.venv/bin/python" -B -m zipfile -e "$HOME/cp4281-as4/cluster_source_interaction_pilot.zip" .
mkdir -p "$HOME/cp4281-as4/logs" "$HOME/cp4281-as4/.tmp"
bash -n cluster/train_interaction_pilot.sbatch &&
TASK_JOB_ID=$(sbatch --parsable cluster/train_interaction_pilot.sbatch) &&
printf 'Submitted interaction pilot %s\n' "$TASK_JOB_ID"
```

The script requests one GPU, one CPU, 12 GB host RAM and a 90-minute time limit; it checks CUDA before running. Outputs are `~/cp4281-as4/runs/interaction_pilot_JOBID/`, with the final comparison in `comparison.json`. Monitor with `sacct -j JOBID --format=JobID,State,ExitCode,Elapsed,MaxRSS` and `tail -n 100 "$HOME/cp4281-as4/logs/interaction_pilot_JOBID.log"`, replacing `JOBID` with the submitted number. An empty queue is not a reason to submit again.

**30,000-update continuation: job 1075377 completed; downloaded artifacts verified.** This experiment extends interaction H2/H4 from job 1075143's latest step-5,000 states to 30,000 total updates, adding 25,000 per arm. Model, constant LR 3e-4, batch 128, raw particle-MSE loss, AdamW settings, seed, sampling and validation scopes stay the same. This isolates the effect of more training. `scripts/extend_interaction.py` restores model/optimizer and CPU/CUDA RNG states, reconstructs and checks the entire sampling prefix, then resumes the next draw. Source/data hashes must match. Original snapshots are copied to a fresh output and remain eligible for best-E1/best-ER selection. Original run artifacts are read-only. Different GPU models need not reproduce bitwise-identical numerical updates.

`learned_sim/continuation.py` holds the restoration/update helpers; `scripts/interaction_long_run.py` runs H2 then H4 in separate child processes and checks identical complete training-pair streams and common settings. After training it evaluates each arm's best-E1, best-ER and latest candidates on the same 20,000 windows / first 200 validation episodes, saving per-window/per-frame arrays and diagnostics. It uses no test data and does not promote a submission.

Validation: two new continuation tests passed, including corrupt sampler rejection and exact CPU equality of model, optimizer and RNG after split versus uninterrupted updates. The full CPU smoke continued both histories from 20 to 22 updates and completed the six-candidate comparison (`outputs/part2_training/interaction_extension_smoke_v2/`). An actual-data replay reproduced both original 20-update models exactly, then matched the resumed 22-update models, optimizer and sampler exactly; see `replay_audit.json`. These smoke scores are not quality estimates.

Local CUDA continuation remains unverified: the first attempt completed step 21, then failed during validation after the step-22 snapshot with CUDA out-of-memory. A synchronous retry failed with an unknown CUDA error. The memory check before retry showed 1.86 GiB available physical RAM and 2.22 GiB available system commit; the cause is unresolved. Preserve `interaction_extension_cuda_v1.log` and `_v2.log`; neither is a successful smoke. The cluster launch therefore enables `--gpu-preflight`: it first continues formal H4 from 5,000 to 5,002 and runs its normal validation in `gpu_preflight/`. Only successful completion starts the two longer runs, each restored independently from the unchanged step-5,000 source. A failure aborts the job. No dependency installation or machine-memory configuration change was made.

Prepare and upload (**local PowerShell**, existing environment):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest tests.test_continuation -v
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.package_cluster --output outputs/part2_training/cluster_source_interaction30k.zip
scp 'outputs/part2_training/cluster_source_interaction30k.zip' soc-cluster:~/cp4281-as4/cluster_source_interaction30k.zip
```

Submit once (**cluster terminal**):

```bash
cd "$HOME/cp4281-as4/repo"
"$HOME/cp4281-as4/.venv/bin/python" -B -m zipfile -e "$HOME/cp4281-as4/cluster_source_interaction30k.zip" .
mkdir -p "$HOME/cp4281-as4/logs" "$HOME/cp4281-as4/.tmp"
bash -n cluster/train_interaction30k.sbatch &&
TASK_JOB_ID=$(sbatch --parsable cluster/train_interaction30k.sbatch) &&
printf 'Submitted interaction 30k job %s\n' "$TASK_JOB_ID"
```

The task requests one GPU, one CPU, 12 GB host RAM and a 2h30m time limit. Log: `~/cp4281-as4/logs/interaction30k_JOBID.log`. Results: `~/cp4281-as4/runs/interaction30k_JOBID/`, containing `gpu_preflight/`, `training/interaction_h2/`, `training/interaction_h4/`, `evaluation/` and the final `comparison.json`. Training summaries alone do not certify that the final evaluation completed; check the top-level comparison and Slurm exit status. The cluster source archive contains code/manifests, with no data or weights; original job-1075143 states supply the starting weights.

Job **1075377** reports `COMPLETED`, exit `0:0`, elapsed **37m57s** in the supplied Slurm output. Downloaded artifacts passed local verification of the terminal comparison, successful 5,000-to-5,002 GPU preflight, source-state hashes, copied pilot prefixes, all 120 main training snapshots, selection aliases, 25,000 logged new updates per arm, optimizer/model state and exact reconstructed sampler streams. All six common-scope E1/ER results were recomputed from saved arrays; evaluation windows and baseline errors match. Code/launch hashes and the frozen submission match. Formal raw dataset files were not independently rehashed during this artifact audit. Common-scope results (20,000 windows / first 200 validation episodes):

| History | Candidate | Step | E1 | ER |
|---|---|---:|---:|---:|
| 2 | Best ER on 32 episodes | 20,000 | 0.287916 | 7.5466% |
| 2 | Best E1 on 2,000 windows | 25,000 | 0.259666 | 9.2139% |
| 2 | Latest | 30,000 | 0.261461 | 7.5118% |
| 4 | Best ER on 32 episodes | 22,500 | 0.223248 | 8.0618% |
| 4 | Best E1 / latest | 30,000 | 0.202897 | 9.5796% |

H4's best common-scope E1 improves by about 29.6% from its 5,000-update pilot result (0.288208), but still needs about 17.9% less total model error on these same windows to reach 1/6. Its 2,000-window selection E1 is 0.195087, which must not replace the 20,000-window result above. The small-scope best-ER label is not a guarantee of lowest ER on 200 episodes: H2 latest slightly outperforms its selected best-ER checkpoint on that larger scope. Continue method selection on validation only; no new model has been promoted to the frozen submission.

Download originals (**local PowerShell**):

```powershell
New-Item -ItemType Directory -Force 'outputs/part2_training/cluster_runs' | Out-Null
scp -r soc-cluster:~/cp4281-as4/runs/interaction30k_1075377 'outputs/part2_training/cluster_runs/'
scp soc-cluster:~/cp4281-as4/logs/interaction30k_1075377.log 'outputs/part2_training/cluster_runs/'
```

Artifact audit and inspected training curves are saved in `outputs/part2_training/interaction30k_1075377_analysis/`. Reproduce with a fresh output (**local PowerShell**, existing environment):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.check_interaction_long_run --run-dir outputs/part2_training/cluster_runs/interaction30k_1075377 --pilot-dir outputs/part2_training/cluster_runs/interaction_pilot_1075143 --output outputs/part2_training/interaction30k_1075377_analysis_repeat
```

Curve review: H4's median selection E1 across the ten checkpoints in updates 5,001–10,000 is 0.262454; it falls to 0.222278 in 15,001–20,000 and 0.218269 in 25,001–30,000. The last 10,000 updates range from 0.195087 to 0.245272 on the fixed 2,000-window selection sample. H2's last two 5,000-update block medians are 0.253679 and 0.255687. This supports H4 as the next E1 development focus, while retaining H2 for its lower observed ER; it does not prove why optimization fluctuates or establish hidden-test performance.

At H4 step 30,000 on the larger 20,000-window scope, moving-labelled windows contribute **90.56%** of total model error (mean 0.92330 mm versus 0.15432 mm for resting-labelled windows). Even removing all resting-window error would leave E1 about **0.18374**, above 1/6. Dynamic prediction therefore needs improvement. Scene E1 is articulated 0.27821, pinned 0.23623, collide 0.22503, chain 0.21727, drop 0.17671, stack 0.14828 and ramp 0.13116; these are diagnostics, not separate grading thresholds.

**LR follow-up: job 1077387 completed; downloaded artifacts verified.** Two H4 branches start from the same step-30,000 model/optimizer state and each train for another 10,000 updates, ending at 40,000. The control keeps LR 3e-4; the other uses 1e-4. Architecture, sampling, particle-MSE loss, AdamW moments, clipping, inference settings and validation scope remain unchanged. No submission has been promoted.

`scripts/train_finetune.py` validates the source state/data/code hashes, restores the model and optimizer memory, and changes only the new-phase LR. Its manifest records the historical and new LR phases separately. `learned_sim/lr_finetune.py` copies optimizer tensors before restoration, preventing CPU branches from sharing mutable checkpoint storage. Each run keeps the source snapshots, a byte-identical `start/model.pt`, every new validation snapshot and its latest optimizer/RNG state in a fresh directory. Original training sources and artifacts remain unchanged.

`scripts/finetune_ablation.py` runs the branches sequentially in separate processes and checks identical starting-state provenance, parameter digests, complete training-pair streams and common settings. It then evaluates the starting 30,000-step model plus both branches' best-E1, best-ER and latest candidates on the same 20,000 windows and first 200 validation episodes (290 autoregressive predictions each). Identical checkpoint files share one saved evaluation, with explicit candidate-to-directory mappings. Earlier checkpoints remain eligible for selection, so a candidate label may still refer to a pre-fine-tuning model. All results remain development validation; no test files are loaded.

Local verification: two LR tests passed for optimizer-memory retention, independent CPU state storage, exact unchanged-LR continuation and the expected first-update scaling after reducing LR. The CPU end-to-end smoke continued H4 from 22 to 24 updates on 16 own train episodes, then evaluated seven labels with four unique checkpoints on 32 windows / two complete rollouts. Starting states/draw streams match and saved E1/ER arrays recompute correctly. The control also exactly matches a direct continuation of the source model and optimizer on actual sampled data. Results are under `outputs/part2_training/finetune_lr_smoke_v1/`; these tiny scores check plumbing only. The cluster script enables a two-update GPU fine-tune/validation preflight at LR 1e-4 before either long branch, using a separate directory and then restoring the unchanged 30,000-step source again.

Prepare/upload (**local PowerShell**, existing environment and source states):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest tests.test_lr_finetune -v
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.package_cluster --output outputs/part2_training/cluster_source_finetune40k.zip
scp 'outputs/part2_training/cluster_source_finetune40k.zip' soc-cluster:~/cp4281-as4/cluster_source_finetune40k.zip
```

Submit once (**cluster terminal**):

```bash
cd "$HOME/cp4281-as4/repo"
"$HOME/cp4281-as4/.venv/bin/python" -B -m zipfile -e "$HOME/cp4281-as4/cluster_source_finetune40k.zip" .
mkdir -p "$HOME/cp4281-as4/logs" "$HOME/cp4281-as4/.tmp"
bash -n cluster/train_finetune_lr.sbatch &&
TASK_JOB_ID=$(sbatch --parsable cluster/train_finetune_lr.sbatch) &&
printf 'Submitted LR fine-tune job %s\n' "$TASK_JOB_ID"
```

The source is `~/cp4281-as4/runs/interaction30k_1075377/training/interaction_h4/`. The job requests one GPU, one CPU, 12 GB host RAM and a 90-minute time limit. Log: `~/cp4281-as4/logs/finetune_lr_JOBID.log`. Output: `~/cp4281-as4/runs/finetune_lr_JOBID/`, with `gpu_preflight/`, `training/constant/`, `training/lower/`, `evaluation/` and the final `comparison.json`. The archive contains source/manifests only and reuses existing dependencies and formal data.

Job **1077387** reports `COMPLETED`, exit `0:0`, elapsed **16m49s** in the supplied Slurm output. Downloaded artifacts passed verification of the terminal comparison, source state/weight hashes, identical starting parameter digests, copied history, all 160 main snapshot files, LR phases, 10,000 new updates per branch, final optimizer/model state and reconstructed complete sampler streams. The 30,000-to-30,002 GPU preflight also passed. All seven candidate labels map consistently to six unique saved evaluations, whose E1/ER arrays recompute correctly and use identical windows/baseline errors. Code/launch and frozen submission hashes match. This is an artifact audit, not an inference rerun or independent rehash of the formal raw dataset. Common-scope results (20,000 windows / first 200 validation episodes):

| Candidate | Step | E1 | ER |
|---|---:|---:|---:|
| Same-job starting reference | 30,000 | 0.202897 | 9.6804% |
| LR 3e-4, selected best E1 | 37,500 | 0.204207 | 9.8782% |
| LR 3e-4, latest | 40,000 | 0.231998 | 12.6982% |
| LR 1e-4, selected best E1 | 38,500 | 0.184752 | 9.1126% |
| LR 1e-4, latest | 40,000 | 0.191787 | 9.7001% |
| Shared earlier best-ER checkpoint | 22,500 | 0.223248 | 8.0571% |

The selected lower-LR candidate improves E1 by about 8.94% versus this job's starting reference and also lowers ER. Its E1 remains above 1/6, requiring about 9.79% less total model error on these windows to reach the threshold. Continuing unchanged LR did not improve the selected candidate on the larger evaluation sample. Both best-E1 candidates were selected on the smaller 2,000-window scope; this is not an exhaustive re-evaluation of every snapshot.

Reference drift investigation: weights, sampled windows and baseline error arrays are identical between jobs 1075377 and 1077387. The recorded GPUs differ (TITAN RTX versus TITAN V). The maximum one-frame error-array difference is 2.36e-7 m; the maximum first-rollout-frame difference is 9.18e-8 m. By the final frame the median episode-wise difference is 0.000135 m, while the largest difference anywhere in the rollout arrays is 8.26 m. Reference ER changes from 9.5796% to 9.6804%, despite E1 agreeing to about 4e-8. Small early numerical differences growing in some rollouts are consistent with sensitivity, but hardware has not been isolated as the cause in a controlled replay. Use the same-job reference for the LR comparison, and do not count cross-job reference drift as a model improvement.

Download originals (**local PowerShell**):

```powershell
New-Item -ItemType Directory -Force 'outputs/part2_training/cluster_runs' | Out-Null
scp -r soc-cluster:~/cp4281-as4/runs/finetune_lr_1077387 'outputs/part2_training/cluster_runs/'
scp soc-cluster:~/cp4281-as4/logs/finetune_lr_1077387.log 'outputs/part2_training/cluster_runs/'
```

Audit details and inspected curves: `outputs/part2_training/finetune_lr_1077387_analysis/`. Reproduce with a fresh output (**local PowerShell**):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.check_finetune_lr --run-dir outputs/part2_training/cluster_runs/finetune_lr_1077387 --source-run outputs/part2_training/cluster_runs/interaction30k_1075377 --output outputs/part2_training/finetune_lr_1077387_analysis_repeat
```

The lower-LR branch's selection-E1 median is 0.187049 over updates 30,001–35,000 and 0.185241 over 35,001–40,000, about a 1% improvement between blocks. Corresponding control medians are 0.213629 and 0.210576. Lower LR reduces error and fluctuations in this run, but later progress is modest. At the selected 38,500-step model, moving-labelled windows account for 91.21% of total model error; mean errors are 0.84677 mm moving and 0.13082 mm resting. Scene E1 is articulated 0.25489, pinned 0.21911, collide 0.20161, chain 0.18964, drop 0.16448, stack 0.13481 and ramp 0.12294.

**Particle-loss comparison: job 1078087 completed; downloaded artifacts verified.** Compare the existing particle-MSE loss with unweighted mean Euclidean particle distance, keeping H4, LR 1e-4, sampling, inference correction handling and other settings identical. Both branches start from the saved latest 40,000-step model/optimizer state and train another 10,000 updates to 50,000. The stronger selected 38,500-step model is retained as a reference. Only the latest optimizer state was saved, so an exact optimizer continuation from step 38,500 is not available. This tests whether a loss closer to E1's distance measure helps refinement; it does not assume loss mismatch caused the remaining error. No submission has been promoted.

`learned_sim/distance_loss.py` caches local particle coordinates and computes the mean matching-particle Euclidean distance, averaging particles within each body, bodies within each scene, then scenes. Particle masses do not weight it. Padded particles/bodies are excluded; masked NaNs do not contaminate the result. Rotation differences are subtracted before adding translation, avoiding cancellation from large world coordinates. Exact matches have finite zero gradients without an epsilon offset. This uses the same geometry and averaging as the scene-error metric, on **raw network poses**; attachment correction remains evaluation-side as before. It is not an E1 ratio, and no individual window is divided by its baseline error.

`scripts/train_objective.py` preserves the original MSE update path for the control and changes only the loss for the distance branch. The source state/code/data hashes, AdamW memory, source LR and sampling cursor are checked. Historical/new loss phases are recorded separately. MSE is expressed in squared centimetres and distance in centimetres; logs use `loss_scaled` and explicit `cm2`/`cm` units. Loss magnitudes across objectives are not comparable; judge E1 and ER.

`scripts/loss_ablation.py` runs MSE and distance sequentially, checks identical starting state, LR history and full training-draw streams, then calls `scripts.compare_saved_models`. Common evaluation uses 20,000 windows and the first 200 validation episodes, seed 4281, batch 128, with all 290 autoregressive predictions per episode. Eight labels cover both source references (latest 40,000 and selected best-E1 38,500), plus each branch's best-E1/best-ER/latest. Identical checkpoint files share one saved evaluation with explicit mappings. Past snapshots remain eligible; test data are not accessed.

Validation: four new tests passed for independent NumPy-metric agreement and gradient checking, equal-body/scene weighting with unequal particle counts and masked NaNs, zero-error/full-turn behavior, cached coordinates and a real distance-loss parameter update. The CPU pipeline continued the existing small H4 run from 24 to 26 updates in both branches and evaluated eight labels / four unique checkpoints on 32 windows and two full rollouts (`outputs/part2_training/loss_compare_smoke_v1/`). Starting states and draws match, E1/ER arrays recompute correctly, and the MSE control exactly matches direct continuation with the original update function, including optimizer tensors. These are pipeline checks, not quality estimates. The cluster job first performs two distance-loss GPU updates plus normal validation; only success starts the longer comparison. Existing dependencies and data are reused.

Prepare/upload (**local PowerShell**):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest tests.test_distance_loss -v
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.package_cluster --output outputs/part2_training/cluster_source_loss50k.zip
scp 'outputs/part2_training/cluster_source_loss50k.zip' soc-cluster:~/cp4281-as4/cluster_source_loss50k.zip
```

Submit once (**cluster terminal**):

```bash
cd "$HOME/cp4281-as4/repo"
"$HOME/cp4281-as4/.venv/bin/python" -B -m zipfile -e "$HOME/cp4281-as4/cluster_source_loss50k.zip" .
mkdir -p "$HOME/cp4281-as4/logs" "$HOME/cp4281-as4/.tmp"
bash -n cluster/train_loss_ablation.sbatch &&
TASK_JOB_ID=$(sbatch --parsable cluster/train_loss_ablation.sbatch) &&
printf 'Submitted particle-loss comparison %s\n' "$TASK_JOB_ID"
```

The source is `~/cp4281-as4/runs/finetune_lr_1077387/training/lower/`. The task requests one GPU, one CPU, 12 GB host RAM and a 90-minute time limit. Log: `~/cp4281-as4/logs/loss_compare_JOBID.log`. Results: `~/cp4281-as4/runs/loss_compare_JOBID/`, containing `gpu_preflight/`, `training/mse/`, `training/distance/`, `evaluation/` and the final `comparison.json`. Source states and the frozen submission are unchanged.

Job **1078087** reports `COMPLETED`, exit `0:0`, elapsed **24m19s** in the supplied Slurm output. Downloaded artifacts passed checks of the terminal comparison, source state/weight hashes, identical starting tensors, copied history, all 200 main snapshot files, LR/loss phase records and units, 10,000 new updates per branch, finite final optimizer/model states and reconstructed complete sampler streams. The distance-loss GPU preflight passed. Eight labels map to six unique evaluations, all of whose saved E1/ER arrays recompute correctly with matched windows/baselines. Code/launch and frozen submission hashes match. Both source-reference E1 and rollout arrays also reproduce job 1077387 bit-for-bit. This is an artifact audit, not an inference rerun or independent rehash of formal raw data. Common-scope results (20,000 windows / first 200 validation episodes):

| Candidate | Step | E1 | ER |
|---|---:|---:|---:|
| Source latest | 40,000 | 0.191787 | 9.7001% |
| Previous selected best E1 | 38,500 | 0.184752 | 9.1126% |
| MSE selected best E1 (retained reference) | 38,500 | 0.184752 | 9.1126% |
| MSE latest | 50,000 | 0.187060 | 9.9792% |
| Distance selected best E1 | 49,500 | 0.138991 | 10.2254% |
| Distance latest | 50,000 | 0.138610 | 9.7898% |
| Shared earlier best-ER checkpoint | 22,500 | 0.223248 | 8.0571% |

Both evaluated distance-trained candidates are below **1/6** on this development scope. Distance latest reduces E1 by about 25.0% against the previous best-E1 reference, with about 16.8% headroom below the threshold. Its ER is worse than the stronger 38,500-step reference, so one-step and rollout quality still require separate assessment. The small-scope best-E1 label selects step 49,500, while step 50,000 is slightly better on the larger evaluation sample. These are selected candidates, not an exhaustive large-scope evaluation of every snapshot. This is not a test/hidden-grader score or a guarantee of grading points. The next priority is artifact verification, broader validation and standalone-interface checks before any promotion, rather than more training.

Download originals (**local PowerShell**):

```powershell
New-Item -ItemType Directory -Force 'outputs/part2_training/cluster_runs' | Out-Null
scp -r soc-cluster:~/cp4281-as4/runs/loss_compare_1078087 'outputs/part2_training/cluster_runs/'
scp soc-cluster:~/cp4281-as4/logs/loss_compare_1078087.log 'outputs/part2_training/cluster_runs/'
```

Audit details, inspected curves and the proposed broader-validation candidate plan are in `outputs/part2_training/loss_compare_1078087_analysis/`. Reproduce with a fresh output (**local PowerShell**):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.check_loss_comparison --run-dir outputs/part2_training/cluster_runs/loss_compare_1078087 --source-run outputs/part2_training/cluster_runs/finetune_lr_1077387 --output outputs/part2_training/loss_compare_1078087_analysis_repeat
```

Distance-loss selection E1 improves consistently: checkpoint-block medians are 0.140977 over updates 40,001–45,000 and 0.135893 over 45,001–50,000, versus MSE 0.183358 and 0.185206. At distance step 50,000, mean particle errors are 0.03755 mm for resting-labelled windows and 0.67309 mm for moving-labelled windows, improving both groups against the selected 38,500-step reference (0.13082 / 0.84677 mm). Scene E1 remains highest for articulated (0.21932) and pinned (0.17776); overall E1, not each scene-type ratio, determines the threshold.

Checkpoint review found a useful rollout trade-off that the global `best_er` alias hides: its 22,500-step MSE checkpoint narrowly beats all new snapshots on the 32-episode selection scope, so it remains the alias even though its E1 is above 1/6. Within the distance phase, step 42,000 has selection E1 0.143641 / ER 6.4898%, and step 47,500 has 0.137208 / 6.5477%. These are not comparable directly with the 200-episode ER table until rescored on the same scope.

**Broader distance-model validation: job 1078497 completed; downloaded artifacts verified.** Keep the distance-phase small-scope E1/ER Pareto candidates (42,000, 47,500, 48,000, 48,500, 49,500), add latest 50,000 because it beat the small-scope best-E1 candidate on the larger sample, and retain the 38,500-step MSE reference. Evaluate on validation episodes 200–4,999 with 100,000 matched windows and all 4,800 full rollouts per model. This remaining validation was used in earlier work and is development data, not a pristine test set. No additional training or submission promotion is planned in this step.

The fixed [distance_validation_plan.json](../reports/part2/distance_validation_plan.json) records all seven candidate hashes and binds them to the completed source-run comparisons before broader scoring. It is an experiment plan, not a submission selection. `scripts/validate_distance_candidates.py` checks source/code/data identity, requires all five original validation shards and exactly 5,000 loaded validation episodes in formal mode, then slices out the first 200. It saves local and global window/episode IDs, original-weight copies, scores, diagnostic arrays and examples. Candidates use the same seed 4281, batch 128, window draws and baseline errors; rollouts make 290 predictions from frame 10 through 299. No train/test split is loaded and no optimizer is created. Standalone submission-interface checks remain a later step.

Validation: three new tests passed for the 200–4,999 global mapping, locked formal scope, incomplete-shard rejection and file hashes. The CPU end-to-end smoke evaluated all seven real candidates on validation episodes 200–201 / 32 windows. Independent checks verified copied-weight hashes, global window/episode IDs (including diagnostics), matching baseline/window arrays, and E1/ER recomputation. Files are in `outputs/part2_training/distance_validation_smoke_v1/`; these tiny scores are pipeline checks only.

Prepare/upload (**local PowerShell**, existing environment):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest tests.test_distance_validation -v
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.package_cluster --output outputs/part2_training/cluster_source_distance_val.zip
scp 'outputs/part2_training/cluster_source_distance_val.zip' soc-cluster:~/cp4281-as4/cluster_source_distance_val.zip
```

Submit once (**cluster terminal**):

```bash
cd "$HOME/cp4281-as4/repo"
"$HOME/cp4281-as4/.venv/bin/python" -B -m zipfile -e "$HOME/cp4281-as4/cluster_source_distance_val.zip" .
mkdir -p "$HOME/cp4281-as4/logs" "$HOME/cp4281-as4/.tmp"
bash -n cluster/validate_distance_candidates.sbatch &&
TASK_JOB_ID=$(sbatch --parsable cluster/validate_distance_candidates.sbatch) &&
printf 'Submitted broader validation %s\n' "$TASK_JOB_ID"
```

The task requests one GPU, one CPU, 12 GB host RAM and a 2h30m time limit, with the existing CUDA smoke gate. It reads weights from jobs 1078087 and 1077387. Log: `~/cp4281-as4/logs/distance_val_JOBID.log`; output: `~/cp4281-as4/runs/distance_val_JOBID/`. Progress is printed periodically, followed by a compact score summary for all seven models. Full provenance is in `protocol.json` and `comparison.json`, with a copy of the fixed plan and per-candidate weights/results. Source artifacts and the frozen submission are unchanged; test data are not accessed.

Job **1078497** reports `COMPLETED`, exit `0:0`, elapsed **41m49s** in the supplied Slurm output. Downloaded artifacts passed verification of the fixed plan, source-run comparisons, model/code/launch hashes, source-to-evaluation weight copies and terminal summary. All seven saved E1/ER results were recomputed, including individual episode scores and mean/median rollout curves. Local/global window IDs, all episode IDs 200–4,999, diagnostic mappings and identical candidate baseline arrays match. The original frozen submission still matches its hashes. This audit loads no raw dataset and reruns no inference; recorded raw-shard hashes were checked for consistency rather than independently rehashing the full formal data.

| Candidate step | E1 | ER |
|---|---:|---:|
| Distance 42,000 | 0.141151 | 8.176002% |
| Distance 47,500 | 0.132224 | 8.176677% |
| Distance 48,000 | 0.131397 | 8.390982% |
| Distance 48,500 | 0.130333 | 8.486433% |
| Distance 49,500 | 0.129924 | 10.083557% |
| Distance 50,000 | 0.129316 | 9.357657% |
| MSE reference 38,500 | 0.177348 | 8.909321% |

All six distance-trained candidates pass E1 < 1/6 on this broader development scope; the MSE reference does not. Step 47,500 is the provisional interface-check candidate: it has about 20.7% E1 headroom below the threshold and ER only 0.000675 percentage points above the numerically lowest ER (step 42,000), with lower E1. Step 50,000 gives the lowest E1 but higher ER. This is a validation-based recommendation pending artifact/interface checks, not an automatic promotion or hidden-grader guarantee. Retain step 42,000 as a close rollout alternative and step 50,000 as the one-step-error reference; no further training is needed before these checks.

Download originals (**local PowerShell**):

```powershell
New-Item -ItemType Directory -Force 'outputs/part2_training/cluster_runs' | Out-Null
scp -r soc-cluster:~/cp4281-as4/runs/distance_val_1078497 'outputs/part2_training/cluster_runs/'
scp soc-cluster:~/cp4281-as4/logs/distance_val_1078497.log 'outputs/part2_training/cluster_runs/'
```

Audit details and inspected candidate/rollout plots are in `outputs/part2_training/distance_val_1078497_analysis/`. Reproduce with a fresh output (**local PowerShell**):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.check_distance_validation --run-dir outputs/part2_training/cluster_runs/distance_val_1078497 --loss-run outputs/part2_training/cluster_runs/loss_compare_1078087 --reference-run outputs/part2_training/cluster_runs/finetune_lr_1077387 --output outputs/part2_training/distance_val_1078497_analysis_repeat
```

An exploratory paired episode bootstrap (1,000 resamples, seed 4281, conditional on the saved validation windows) gives a 95% interval of [-0.00955, -0.00832] for E1 at step 47,500 minus step 42,000, and [-0.1624, +0.1776] percentage points for the ER difference. The empirical ER gap is too small to support a reliable ranking from this sample, while step 47,500 has lower E1. Its descriptive E1 interval is [0.12838, 0.13646]. These intervals do not prove equivalence or quantify hidden-test distribution shift. The recommendation remains **step 47,500 for standalone-interface checks**, with step 42,000 retained as a close rollout alternative. This is advisory; no selection manifest or submission files have been replaced.

For step 47,500, mean particle error is 0.03253 mm on resting-labelled windows and 0.62147 mm on moving-labelled windows. Articulated and pinned scenes remain the weakest one-step categories (E1 0.19756 / 0.17503). Rollout still has limitations: median final-frame scene error is 0.91957 m, and the mean fraction of frames with floor penetration above 2 cm is 37.58%. These diagnostics cover the evaluated scope and do not change the metric definition. The next step is a standalone inference bundle and GPU interface/time/memory checks, followed by a frozen new candidate and final reporting/evaluation; no further training is needed at this stage.

### 2.3 Metrics

Status: metric implementation and the original MLP's own-test evaluation/audit are complete. The improved H4 candidate is frozen separately, with a validation-only end-to-end smoke check passed; final own-test job 1079455 and the downloaded-artifact audit are complete. Report figures and prose now describe H4; the original MLP report and figures are archived.

**Frozen H4 candidate, before final own-test access.** [final_selection_interaction.json](../reports/part2/final_selection_interaction.json) fixes history four, step 47,500, attachment correction at 5 mm, all seven bundle hashes, evaluator source hashes and the test protocol. Weight SHA-256 is `82ed8e02f0f7292de32b99419b04c4acb7bed1ebe8ff9cd08e77b0a087709fad`. The frozen copy is `outputs/part2_submission/interaction_h4_47500/submission/`. The original root `submission/` and `final_selection.json` are retained unchanged. Selection uses validation only: E1 0.132224 and ER 8.176677% on 100,000 windows / 4,800 episodes. No test-based checkpoint selection will follow.

`scripts/final_test_interaction.py` rejects changed bundle/evaluator files before reading test data. `scripts/evaluate_frozen_bundle.py` reuses the existing metric runner, replacing its development model constructor with `Simulator` imported from the actual frozen package. The runner's legacy source list includes unused development inference imports; the actual seven-file inference closure is recorded separately. Formal scope is 20,000 windows, seed 4281, batch 256 and all 5,000 test rollouts over frames 10..299, with no inference overrides. Results retain an exact bundle/selection copy, raw errors, curves, diagnostics and provenance.

Three integrity tests passed, including corrupted-weight rejection before dataset access and changed protocol/evaluator guards. A CPU validation-only smoke run (64 windows / eight episodes, 290 feedback steps each) completed through the final entry point using the exported bundle. Its small-scope scores are plumbing checks, not final results. The Slurm script passed Bash syntax checking; it requests one GPU, one CPU, 8 GB host RAM and 30 minutes. No new dependencies or training are needed.

Preparation commands (**local PowerShell**, existing environment; freeze requires fresh paths):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.freeze_interaction_submission --interface-run outputs/part2_training/cluster_runs/interaction_interface_1078973 --validation-run outputs/part2_training/cluster_runs/distance_val_1078497 --audit outputs/part2_training/interaction_interface_1078973_analysis/audit.json --output outputs/part2_submission/interaction_h4_47500/submission --selection reports/part2/final_selection_interaction.json
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest tests.test_frozen_interaction -v
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.final_test_interaction --root outputs/part2_diagnostics/source_data --bundle outputs/part2_submission/interaction_h4_47500/submission --selection reports/part2/final_selection_interaction.json --output outputs/part2_training/final_test_h4_validation_smoke_repeat --device cpu --validation-smoke
```

The freeze above has already completed; do not rerun it over the existing paths. Upload only the prepared source archive (**local PowerShell**):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.package_cluster --output outputs/part2_training/cluster_source_final_test_h4.zip
scp 'outputs/part2_training/cluster_source_final_test_h4.zip' soc-cluster:~/cp4281-as4/cluster_source_final_test_h4.zip
```

Submit once (**cluster terminal**); the existing GPU-checked bundle is read from job 1078973:

```bash
cd "$HOME/cp4281-as4/repo"
"$HOME/cp4281-as4/.venv/bin/python" -B -m zipfile -e "$HOME/cp4281-as4/cluster_source_final_test_h4.zip" .
mkdir -p "$HOME/cp4281-as4/logs" "$HOME/cp4281-as4/.tmp"
bash -n cluster/final_test_interaction.sbatch &&
TASK_JOB_ID=$(sbatch --parsable cluster/final_test_interaction.sbatch) &&
printf 'Submitted H4 final-test job %s\n' "$TASK_JOB_ID"
```

Log: `~/cp4281-as4/logs/final_test_h4_JOBID.log`; results: `~/cp4281-as4/runs/final_test_h4_JOBID/`. An empty queue is not evidence of failure: inspect `sacct` and the log instead of resubmitting. The historical MLP results below are retained for provenance.

**H4 final own-test job 1079455: completed; downloaded originals verified.** The supplied Slurm output reports `COMPLETED`, exit `0:0`, elapsed **5m38s**, on xgpd0 / NVIDIA TITAN V. All **20,000 E1 windows** and **5,000 autoregressive rollouts** completed. Reported scores are **E1 = 0.1327694676** and **ER = 7.99563323%**. The terminal weight and selection hashes match the frozen H4 manifest (`82ed8e02...` / `f47449b2...`). E1 is about 20.3% below 1/6 on our test split. These are own-test results, not hidden-grader scores; no tuning or reselection follows. The downloaded originals now pass the saved-error and provenance audit; report figures are generated and visually checked.

Download (**local PowerShell**, from the project root):

```powershell
New-Item -ItemType Directory -Force 'outputs/part2_training/cluster_runs' | Out-Null
scp -r soc-cluster:~/cp4281-as4/runs/final_test_h4_1079455 'outputs/part2_training/cluster_runs/'
scp soc-cluster:~/cp4281-as4/logs/final_test_h4_1079455.log 'outputs/part2_training/cluster_runs/'
```

The local audit verified the pre-test selection, local/downloaded seven-file bundles, frozen evaluator, source archive, launch script and final terminal JSON. It reproduced the seeded 20,000 window pairs, E1 totals, all 5,000 episode ER values, rollout mean/median curves, CSV values, grouped scene metrics and saved example error traces. Recorded test-shard hashes match before/after evaluation; raw test shards were not downloaded or independently rehashed locally. No inference, training, test-based reselection or root-submission replacement occurred. The original MLP selection and root bundle still match their hashes.

Verified results: [final_results_interaction.json](../reports/part2/final_results_interaction.json). Mean one-frame particle error is **0.40320 mm**, versus baseline **3.03682 mm**. E1 is **20.34% below 1/6** on this own test split. Continuous prediction remains imperfect: final-frame mean error is **1.75970 m**, median **0.90256 m**, and the mean fraction of frames with floor penetration above 2 cm is **37.22%**. The floor diagnostic measures y=0 rather than every contact. Lower ER does not imply every rollout statistic improves; the original MLP's mean final-frame error was 1.67995 m. Scene E1 is 0.20952 for articulated and 0.17080 for pinned, although the aggregate E1 is below 1/6. The threshold applies to the aggregate score.

Audit and figures: `outputs/part2_training/final_test_h4_1079455_analysis/` and `outputs/part2_training/final_test_h4_1079455_figures/`. Both rollout and per-scene figures are saved as PNG/vector PDF and visually checked. Reproduce with fresh outputs (**local PowerShell**):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.reporting.analyze_final_test_interaction --run-dir outputs/part2_training/cluster_runs/final_test_h4_1079455 --selection reports/part2/final_selection_interaction.json --source-archive outputs/part2_training/cluster_source_final_test_h4.zip --log outputs/part2_training/cluster_runs/final_test_h4_1079455.log --output outputs/part2_training/final_test_h4_1079455_analysis_repeat --figures outputs/part2_training/final_test_h4_1079455_figures_repeat
```

The English Part 2 report and readiness checklist have now been updated for H4 and the verified results. The original MLP report and figures are retained under reports/part2/archive/mlp/. Final layout and hand-in packaging remain separate steps.



**Frozen-model own-test evaluation: job 1072892 completed; original files verified.** Slurm reports `COMPLETED`, exit `0:0`, elapsed **3 min 31 s**, on xgpd1 / TITAN V. Recomputed final results are **E1 = 0.3214523522**, **ER = 12.19372345%**, with all 20,000 E1 windows and 5,000 rollouts completed. The weight and selection hashes match the pre-test freeze and local root submission. E1 is below 1/3 on our test split; this does not establish hidden-grader points. The five recorded test-shard hashes agree before/after evaluation; raw test shards were not downloaded or independently rehashed during local analysis. [final_selection.json](../reports/part2/final_selection.json) records the step-26,000 weight SHA-256 `572d0e3fe478ace75a39be1a91628c76ec286bf7245149af9b178adc4a110b5f`, all seven bundle hashes and the evaluation protocol. Selection uses validation results and the completed interface check. The step-30,000 alternative is retained for provenance but will not be scored on test for model selection.

Mean one-frame particle error is **0.97619 mm**, versus baseline **3.03682 mm**. E1 is below 1/3 by **0.011881**. Rollout error grows through five seconds: at frame 299 the mean error is **1.67995 m** and the median is **1.46416 m**. Mean per-episode fraction of rollout frames with floor penetration above 2 cm is **45.70%**; this diagnostic covers y=0, not all contacts. Short-horizon accuracy does not establish stable long-horizon motion. These limitations will be reported without changing the frozen model.

[final_test.py](../scripts/final_test.py) verifies the frozen bundle and matching development runtime before opening test files. Formal evaluation requires five contiguous 1,000-episode test shards and uses **20,000** uniformly sampled true-history windows across all **5,000 test episodes**, seed **4281**, batch **256**, plus all **5,000** autoregressive rollouts from frames **10..299**. No inference overrides are allowed. The task retains the exact submission copy, selection record, dataset/source hashes, per-window/per-frame errors, diagnostic files and `rollout_curve.csv`. Plotting will run locally after download; no cluster plotting dependency is needed. These are own-test scores, not hidden-grader scores. Do not tune or reselect the model using them.

Local preparation passed **17 targeted tests**, including changed-weight/extra-file guards, incomplete test-header rejection and the metric/rollout protocol. An eight-episode / 64-window **validation-only** smoke run completed through the same entry point without reading formal test data. Its scores are pipeline checks, not final results. [final_test.sbatch](../cluster/final_test.sbatch) requests one GPU, one CPU, 8 GB host RAM and 30 minutes, with a CUDA gate and the same excluded nodes as the previous checks.

Launch commands below are retained for reproduction; completed job 1072892 should not be resubmitted. Upload the source-only archive in **local PowerShell**:

```powershell
Set-Location 'D:\NUS CS\Y3 S1\CP4281\assignments\as4'
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.package_cluster --output outputs/part2_training/cluster_source_final_test.zip
scp 'outputs/part2_training/cluster_source_final_test.zip' soc-cluster:~/cp4281-as4/
ssh soc-cluster
```

Submit **once** in the **cluster terminal**. The existing GPU-checked bundle supplies the weights; the archive includes the frozen selection JSON but no weights/data:

```bash
TASK_PROJECT_ROOT="$HOME/cp4281-as4"
"$TASK_PROJECT_ROOT/.venv/bin/python" -B -m zipfile -e "$TASK_PROJECT_ROOT/cluster_source_final_test.zip" "$TASK_PROJECT_ROOT/repo"
cd "$TASK_PROJECT_ROOT/repo"
mkdir -p "$TASK_PROJECT_ROOT/logs" "$TASK_PROJECT_ROOT/.tmp"
bash -n cluster/final_test.sbatch &&
TASK_JOB_ID=$(sbatch --parsable cluster/final_test.sbatch) &&
printf 'Submitted final-test job %s\n' "$TASK_JOB_ID"
```

For status, use these **cluster** commands instead of repeating `sbatch`; replace the variable with the printed ID after reconnecting:

```bash
sacct -j "$TASK_JOB_ID" --format=JobID,State,ExitCode,Elapsed,MaxRSS
tail -n 80 "$HOME/cp4281-as4/logs/final_test_${TASK_JOB_ID}.log"
```

Completed output root: `~/cp4281-as4/runs/final_test_1072892/`. The final summary is `result.json`; full scores and curve data are under `evaluation/`. No test data have been regenerated and no new dependencies installed. Keep the frozen candidate unchanged; test results will be reported without tuning or reselection.

Download the existing final run and log in **local PowerShell**:

```powershell
Set-Location 'D:\NUS CS\Y3 S1\CP4281\assignments\as4'
New-Item -ItemType Directory -Force 'outputs/part2_training/cluster_runs' | Out-Null
scp -r soc-cluster:/home/h/hongshan/cp4281-as4/runs/final_test_1072892 'outputs/part2_training/cluster_runs/'
scp soc-cluster:/home/h/hongshan/cp4281-as4/logs/final_test_1072892.log 'outputs/part2_training/cluster_runs/'
```

Recompute the saved-error audit and render report figures in **local PowerShell** (fresh output and figure directories required on rerun):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.reporting.analyze_final_test --run-dir outputs/part2_training/cluster_runs/final_test_1072892 --selection reports/part2/final_selection.json --source-archive outputs/part2_training/cluster_source_final_test.zip --log outputs/part2_training/cluster_runs/final_test_1072892.log --output outputs/part2_training/final_test_1072892_analysis --figures reports/part2/figures
```

Artifacts: [audit](../outputs/part2_training/final_test_1072892_analysis/integrity.json), [analysis](../outputs/part2_training/final_test_1072892_analysis/analysis.md), [report result record](../reports/part2/final_results.json), [rollout curve](../reports/part2/figures/rollout_error.png) and [scene comparison](../reports/part2/figures/test_by_scene.png). Both figures also have vector PDF copies. Curves and scene plots were visually checked. The audit uses saved error arrays and opens no raw test trajectories; it runs no model inference, training or candidate selection. Original downloaded files and the frozen submission remain unchanged.

Local verification (**PowerShell**, sequential execution; fresh output on rerun):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest tests.test_final_selection tests.test_metrics -v
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.final_test --root outputs/part2_diagnostics/source_data --bundle submission --selection reports/part2/final_selection.json --output outputs/part2_training/final_test_validation_smoke_01 --device cpu --validation-smoke
```

[metrics.py](../learned_sim/metrics.py) implements the assignment formulas; [evaluation.py](../learned_sim/evaluation.py) handles true-history windows and autoregressive rollouts. [evaluate.py](../scripts/evaluate.py) loads the unchanged assignment Dataset, evaluates a supplied checkpoint, and writes scores plus reproducibility records. Evaluation helpers are development code and are not copied into the inference submission.

Reproduce the analytic tests and bounded local diagnostic (**PowerShell**, project root, existing environment):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest -v tests.test_metrics
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.evaluate --root outputs/section_1_7/benchmark_data --split val --baseline --windows 2000 --seed 4281 --batch-size 64 --output outputs/section_2_3/baseline_check --plot
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest discover -s tests -t . -v
```

Choose a fresh output directory for a repeat run: existing reports and outputs inside the dataset root are refused. All **92 tests passed**, including 13 new metric/protocol tests. The metric suite also passed after adding explicit checks of sampled true-history slices, isolated history storage and malformed predictions. Tests cover known translations/rotations/full turns, equal object weighting, zero-baseline windows, history-independent sampling, a one-frame model's two-frame baseline, median-of-episode-means aggregation, all 290 feedback steps, and unchanged ground truth.

The local diagnostic used the existing **50 benchmark validation episodes**, seed **4281**, **2,000** sampled one-frame windows and all **290** rollout steps per episode. Baseline-versus-baseline **E1 = 1.0**, as required; mean one-frame baseline error was **2.96598 mm**. Diagnostic baseline **ER = 498.3977%**: with no contact response, objects keep falling through the ground. ER is an unbounded distance ratio and may exceed 100%. These are untrained baseline checks, not neural-model results or formal test scores.

Artifacts in `outputs/section_2_3/baseline_check/`: [scores.json](../outputs/section_2_3/baseline_check/scores.json), `e1_windows.npz` (sample pairs and both error vectors), `rollout_errors.npz` (episode/frame errors and curves), [rollout_curve.csv](../outputs/section_2_3/baseline_check/rollout_curve.csv), and the visually checked [rollout_error.png](../outputs/section_2_3/baseline_check/rollout_error.png). Scores record seed, history, versions, split, dataset metadata/shard hashes, source hashes, and checkpoint hash when supplied. Baseline runs are explicitly labelled `diagnostic_baseline_UNTRAINED`; reduced window/episode runs are labelled partial.

For later checkpoint evaluation, replace `--baseline` with `--weights-dir` pointing to the chosen checkpoint directory. Use `--split test`, the default **20,000** windows and no episode limit for the final own-test results. Select `--device cuda` only inside a Slurm GPU allocation. The optional `--plot` needs Matplotlib; omit it on the cluster to write all numeric scores and curves using the existing NumPy/PyTorch environment. No new dependencies were installed.

The current source-only cluster archive is `outputs/section_2_3/cluster_source_metrics.zip`, built locally with `python -B -m scripts.package_cluster --output outputs/section_2_3/cluster_source_metrics.zip`. It includes the new evaluator/tests, excludes weights/data, and has not been uploaded.

Rollout diagnosis is now available with `scripts.evaluate --diagnostics`. [diagnostics.py](../learned_sim/diagnostics.py) groups E1 by scene type, true finite-difference resting/moving state and baseline-error range; subgroup E1 remains a ratio of sums, with undefined zero denominators shown as null. It groups ER by scene type and measures exact shape support below y=0, hinge-anchor gaps, pin drift, original QA COM bounds, and predicted motion on truly resting frames. True-trajectory controls are recorded alongside predictions. Ground checks do not cover object-object or ramp contacts. These are diagnostic measurements, not additional grader metrics or proof of a cause.

The rollout observer runs after prediction and leaves the scored results unchanged. It saves the highest-ER observed episode per scene type (explicitly labelled, not a typical/random example), including poses and physical traces. Outputs add `diagnostics.json`, `diagnostic_episodes.json` and `example_<scene>.npz`. With `--plot`, [plot_diagnostics.py](../scripts/reporting/plot_diagnostics.py) renders scene bars, true/predicted COM paths, height/time curves, particle errors and geometry checks. Saved reports can also be plotted with `python -B -m scripts.reporting.plot_diagnostics --report-dir <report-directory>`.

All **100 tests passed**, including five new diagnostic tests of full-body anchor mapping, circle-outline floor depth, grouped ratios/undefined denominators, rest labels, copied worst examples and unchanged rollout scores. A tooling check on the **local CPU smoke checkpoint** and all 50 **benchmark** val episodes (2,000 windows, seed 4281) produced E1 0.377008 and ER 40.2336%. Reports/plots are under `outputs/part2_diagnostics/local_proxy_check/`; overview and chain plots were visually checked. These values are not measurements of the cluster-trained checkpoint and must not replace job 1063257's recorded results.

Completed stage: diagnose the actual `smoke_1063257` checkpoint on **200 formal val episodes and 20,000 windows**, without training or reading test. Its weights/run manifest, formal metadata and first val shard were downloaded to D:. That shard contains 1,000 of the 5,000 val episodes; the evaluator records loaded/metadata counts and marks the 200-episode diagnosis as partial evaluation. No data was regenerated and no new dependency was installed. Checkpoint configuration, 200-step training provenance, metadata SHA-256 and critical inference/particle-metric source hashes match the training record; see [provenance_check.json](../outputs/part2_diagnostics/smoke_1063257/provenance_check.json).

Download from **local PowerShell**, using the established alias:

```powershell
Set-Location 'D:\NUS CS\Y3 S1\CP4281\assignments\as4'
New-Item -ItemType Directory -Force -Path 'outputs/part2_diagnostics/smoke_1063257', 'outputs/part2_diagnostics/source_data/val' | Out-Null
scp soc-cluster:/home/h/hongshan/cp4281-as4/runs/smoke_1063257/best/model.pt outputs/part2_diagnostics/smoke_1063257/model.pt
scp soc-cluster:/home/h/hongshan/cp4281-as4/runs/smoke_1063257/run.json outputs/part2_diagnostics/smoke_1063257/run.json
scp soc-cluster:/home/h/hongshan/cp4281-as4/data/rigid_v1/meta.json outputs/part2_diagnostics/source_data/meta.json
scp soc-cluster:/home/h/hongshan/cp4281-as4/data/rigid_v1/val/shard_00000.npz outputs/part2_diagnostics/source_data/val/shard_00000.npz
```

Completed diagnosis, reproduced from **local PowerShell** (choose a fresh output directory for repeats):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.evaluate --root outputs/part2_diagnostics/source_data --split val --weights-dir outputs/part2_diagnostics/smoke_1063257 --windows 20000 --seed 4281 --max-episodes 200 --batch-size 128 --device cpu --diagnostics --plot --output outputs/part2_diagnostics/smoke_1063257_val200
```

The broader validation gives **E1 = 0.385944** (model mean error 1.1944 mm; baseline 3.0946 mm) and **ER = 41.1845%**. Repeating the original 512-window/50-episode scope gives **0.33978409**, matching the GPU smoke score 0.33978396. The checkpoint is unchanged; these scopes must not be conflated. Scene E1 ranges from 0.1527 (ramp) to 0.4945 (chain); scene ER ranges from 22.6622% (ramp) to 78.2288% (collide).

Observed failure measurements: predicted outline penetrates y=0 by over 2 cm in **78.89%** of scene frames; hinge gaps exceed 2 cm in **97.43%** of constrained-scene frames (57 episodes); pin drift exceeds 2 cm in **95.13%** (55 episodes). Corresponding true-trajectory controls are all 0%. True-history resting windows have 0.1859 mm mean model error, versus 1.8234 mm for moving windows. In rollout, predicted mean COM speed on truly resting frames is 1.8789 m/s. These measurements show floor/attachment violations and unstable feedback; they do not isolate architecture limitations from the short training budget.

A targeted probe of **655 windows with baseline error <=0.1 mm** found an average model vertical correction of **+2.6978 mm**, versus a required mean of **−0.00034 mm**; all selected windows had mean upward correction above 1 mm. This is evidence of excessive upward compensation when almost no correction is needed. The subset is defined by baseline accuracy, not an exact free-flight label. Reproduce the probe with a fresh output file:

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.probe_motion_corrections --root outputs/part2_diagnostics/source_data --weights-dir outputs/part2_diagnostics/smoke_1063257 --evaluation-dir outputs/part2_diagnostics/smoke_1063257_val200 --output outputs/part2_diagnostics/smoke_1063257_val200/correction_probe.json
```

Detailed English findings and per-scene counts: [analysis.md](../outputs/part2_diagnostics/smoke_1063257_val200/analysis.md). Artifacts include `scores.json`, `diagnostics.json`, `diagnostic_episodes.json`, raw error/example NPZ files, `correction_probe.json` and eight PNGs under `figures/`. The actual scene bars and worst-per-type chain/collision plots were visually checked. Next candidate experiment: add explicit contact/support features, then separately test hinge/pin correction and short autoregressive training, retaining this checkpoint as the control. No model changes or long training run were made during diagnosis.

#### Error of one object

Use all boundary and interior positions from the existing deterministic Part 1 particle sampler. Transform corresponding particles at the predicted and true poses, average Euclidean distances per body, then average equally over dynamic bodies. No particle-mass weighting, size normalization or padding contribution is used. Metric calculations and reductions use float64; full-turn angle differences have zero geometric error up to roundoff.

#### The baseline

Extrapolate the previous two true poses with gravity `(0, -10)` and `dt=1/60`, using the assignment's `g*dt^2` term for translation and constant angular motion. Always read those two true frames in the evaluator, even when the model sees only one history frame. The standalone baseline predictor is a diagnostic and is not packaged as a submission.

#### One-frame error E1 (a ratio, no unit)

Compute the ratio of total model error to total baseline error, including resting objects and windows with zero baseline error. An all-zero denominator is reported as undefined, without adding an arbitrary epsilon. Draw 20,000 `(episode,t)` pairs uniformly with `t=9..298`. Our reproducible local protocol uses independent draws with replacement, seed 4281 and saved pairs; it does not claim to reproduce the hidden grader's unknown random seed. Pair selection is independent of model history. Verified own-test E1 from job 1072892: **0.3214523522**.

#### Rollout error ER (% of the arena width)

Initialize with the model's history immediately before frame 10 and make 290 autoregressive predictions through frame 299. Average scene error over time for each episode, divide by the 8 m arena width and multiply by 100; ER is the median of these episode percentages. Per-frame mean/median curves are saved separately and must not be substituted for the median of episode time means. Curve times use seconds from episode frame 0. Verified own-test ER from job 1072892: **12.19372345%** across 5,000 episodes; the report curve is saved under `reports/part2/figures/rollout_error.pdf` and `.png`.

#### What the grader passes to `step()`

The evaluator passes only `history`, `mask` and scene copies with `traj=None`. History/mask tensors are cloned so future target storage is not reachable through the history view. E1 uses only true input frames; rollout shifts in predictions after every call, without teacher forcing. Ground truth remains evaluator-side. Malformed or non-finite predictions abort evaluation instead of producing a partial score. History lengths 1–10 preserve the same scored frame range.

### 2.4 What to submit

Submit a submission/ folder containing predict.py, trained weights and requirements.txt, plus a report of at most four pages describing the model, training, own-test E1/ER and rollout error against time.

The [English Part 2 report](../reports/part2/report.md) now describes the frozen H4 interaction model: shared 96-dimensional body embeddings, three rounds of message passing, four-frame history and 80,451 parameters. It covers the 40,000-update squared-distance phase followed by 7,500 ordinary-distance updates, LR phases, validation-only checkpoint selection, exact test protocol and verified E1 **0.13276947** / ER **7.99563323%**. The two displayed equations define residual pose prediction and the two training objectives. It includes rollout and per-scene plots, measured runtime/memory, floor penetration and accumulated rollout error. The report focuses on H4, omitting the earlier MLP scores and comparisons; historical records remain retained separately. Approximately 1,300 words does not establish the required four-page limit.

The report's two figure links resolve to H4 test job 1079455's audited, visually checked PNGs; matching vector PDFs are retained. The previous MLP report, readiness checklist, result/selection records and four figure files are preserved under reports/part2/archive/mlp/. Existing top-level final_selection.json / final_results.json still refer to MLP; H4 uses final_selection_interaction.json / final_results_interaction.json.

[Submission readiness review](../reports/part2/requirements_check.md) distinguishes completed content/runtime checks from remaining layout and packaging work. The frozen H4 bundle is outputs/part2_submission/interaction_h4_47500/submission/, identical to the tested standalone package. It contains seven files: predict.py, model.py, contact_features.py, attachments.py, __init__.py, requirements.txt and model.pt. Runtime dependencies remain NumPy and PyTorch. Root submission/ now holds the exact frozen H4 bundle; the step-26,000 MLP is backed up at outputs/part2_submission/mlp_26000_backup/submission/. No weights or inference settings changed during report editing.

Documentation verification checked model dimensions and features against implementation, training/selection numbers against manifests, test/runtime values against audited originals, and report figure hashes/paths. It also checked preservation of the original MLP report/figures and both frozen bundles. The report prose was reviewed with Humanizer. All 37 recorded consistency checks passed; review record: outputs/part2_training/part2_report_h4_review.json. The subsequent H4-focused revision has 1,333 whitespace-separated words; earlier MLP score comparisons were removed without changing final H4 results or figures.

The user-supplied combined PDF has now been inspected on all eight physical pages: a cover/contents page, three Part 1 body pages and four Part 2 body pages. Part 2 content matches H4 and audited results. Part 1 still has the Table 4 static-target error and incomplete scene sampling details; the extra cover has no explicit exemption in assignment.md. Correct these before adding the report to the ready H4 runtime folder. Check course-page upload names, archive rules and deadline separately; assignment.md does not specify them. No further dataset generation or training is required.

Combined PDF review and final runtime packaging: [detailed review](../reports/combined_report_submission_review.md), [package record](../reports/submission_package_review.json). No new dependencies were installed; the existing D-drive PDFium tools rendered all pages and raster table crops. The root H4 package was replayed in isolation on CPU and matched the original GPU fixtures within 4.77e-7. Its seven file hashes match both the frozen manifest and the final-test bundle. The report was left outside submission/ for the user's manual insertion after corrections.

Repeat the actual root interface check with a fresh output directory (**local PowerShell**):

```powershell
New-Item -ItemType Directory -Force 'outputs/part2_training/final_submission_interface_repeat' | Out-Null
& 'D:\conda-envs\cp4281-as1\python.exe' -I -B scripts/audits/bundle_worker.py --bundle submission --fixture outputs/part2_training/cluster_runs/interaction_interface_1078973/prepared/fixtures.json --device cpu --output outputs/part2_training/final_submission_interface_repeat/interface.json
```

After report corrections are approved and the PDF is manually placed in submission/, zip that folder, retaining the submission/ directory in the archive. The assignment requests no Part 1 source/data or Part 2 training logs inside the hand-in package. Historical audits that assumed an MLP root bundle should use its backup after this promotion.

Final separate-report recheck: submission/ now contains exactly **nine files**, the seven unchanged frozen H4 runtime files plus **part1_report.pdf (3 pages)** and **part2_report.pdf (4 pages)**. All seven report pages and raster tables were visually inspected. Earlier static-target wording is corrected and missing scene parameters are supplemented. E1/ER and H4 model/training/runtime details agree with audited records. All runtime hashes remain unchanged, so no additional model/GPU rerun was needed. [Final review](../reports/final_submission_review.md) records three minor wording refinements; [package record](../reports/submission_package_review.json) records current report/runtime hashes. Earlier combined-PDF findings above are historical, superseded by this separate-report review.

The folder covers the hand-in contents stated in assignment.md. It contains no dataset, training logs or obsolete weights. After any final wording edits, replace only the PDFs and compress the whole submission folder; the archive should retain submission/ at its top level. No archive was created during this review.

## Grading

Part 1: report 25 points, oral exam 15 points. Part 2: oral exam 15 points; E1 < 1/3 earns 10 points, E1 < 1/6 earns 25 total; ER ranking earns up to 20 points.
