# Neural Rigid-Body Simulator

## Overview

Project log following the structure of [assignment.md](assignment.md). As work progresses, record verified reproduction commands, artifact paths, and results needed for the reports in the relevant sections.

Status: sections 1.1–1.7 implemented and verified locally. The cluster passed 44 generator tests and generated the formal 100,000-episode dataset; all 100 shards passed the read-only audit. Section 1.8 has an English Markdown report draft and formal-data figures ready for review. Model training has not started. Continue to subsequent sections only when the user requests the next step.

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
| `figures/` | Original assignment illustrations. |
| `outputs/` | Generated figures, statistics and local benchmark data; ignored by Git. |
| `.tmp/` | Temporary files and Matplotlib caches on the project drive; ignored by Git. |

Run commands from the project root with `python -m ...`; no project installation is required. [paths.py](rigid_sim/paths.py) defines shared paths. The main generation command is `python -m scripts.generate_dataset`; report generation is `python -m scripts.reporting.build_part1_report`. Run all tests with:

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest discover -s tests -t . -v
```

Restructure validation: all 63 tests and 12 CLI help checks passed. Seven accepted episodes (one per template) retained identical array bytes, QA values and attempt numbers. The assignment reader retained its exact original bytes; assignment text and existing data-file hashes were unchanged. The report regenerated at its new location with unchanged prose, equations and statistics. The current cluster bundle uses a fresh `repo/` checkout and reuses the existing environment/data directories.

## The idea: rigid bodies as particles

Deterministic rigid-body particles and positive moment-matching masses are implemented in section 1.4. The neural model representation remains a Part 2 decision.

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

Implementation: [physical_system.py](rigid_sim/physical_system.py) creates the 12 × 1 m ground at `(0, -0.5)` and 1 × 8 m walls at `(±4.5, 3.5)`. Bodies have one circle, box, or triangle shape; triangle vertices are recentered and ordered counter-clockwise. Hinges use coincident local anchors with connected-body collisions enabled. Pins use a shapeless static anchor. Bodies are created before hinges, then the pin; hinge cycles and multiple pins are rejected.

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

Implementation: [parameters.py](rigid_sim/parameters.py) samples object parameters from a caller-supplied NumPy RNG, rejects invalid shapes without changing the selected kind, and adjusts densities to enforce a maximum mass ratio of 50. No additional packages were installed.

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

Audit artifacts: [parameter histograms](outputs/section_1_2/parameter_histograms.png), [summary](outputs/section_1_2/summary.json), and [sample parameters](outputs/section_1_2/samples.csv). These are 5,000 parameter groups containing 12,468 objects, not simulated episodes or the final train/val/test statistics.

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

Implementation: [scene_templates.py](rigid_sim/scene_templates.py) builds initial-state plans, rejects invalid placements, adjusts masses, and then creates Box2D bodies and attachments in order. `generate_scene()` chooses each template with probability 1/7 unless a type is supplied. All work uses the existing local CPU environment; no packages were added.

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

Artifacts in `outputs/section_1_3/`: [seven-scene GIF](outputs/section_1_3/seven_scenes.gif), [initial scenes](outputs/section_1_3/initial_scenes.png), [distributions](outputs/section_1_3/scene_distributions.png), [summary](outputs/section_1_3/summary.json), and [initial parameters](outputs/section_1_3/initial_parameters.csv). Each template also has a preview `.npz` trajectory and `_initial.json` recipe. These are audit/preview files, not final dataset shards.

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

Implementation: [particles.py](rigid_sim/particles.py), using only the existing NumPy installation. Geometry is rounded to the dataset's float32 radius/vertices before sampling; positions and mass fitting use float64. Sampling original and reloaded geometry therefore gives identical positions and numbering.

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

Artifacts: [particle examples](outputs/section_1_4/particle_examples.png), [attachment indices](outputs/section_1_4/attachment_indices.png), [statistics](outputs/section_1_4/particle_statistics.png), [summary](outputs/section_1_4/summary.json), and [per-object results](outputs/section_1_4/objects.csv). `particle_examples.npz` stores the three illustrated point sets and masses.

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

Implementation: [simulation_settings.py](rigid_sim/simulation_settings.py) centralizes the fixed protocol and checks `pyb2d3==0.11.1` before creating a world. [physical_system.py](rigid_sim/physical_system.py) records centre-of-mass trajectories and saves/replays construction inputs. No dependencies were added.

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

Artifacts in `outputs/section_1_5/`: [settings](outputs/section_1_5/settings.json), [summary](outputs/section_1_5/summary.json), [creation order](outputs/section_1_5/creation_order.json), [angle recording check](outputs/section_1_5/angle_unwrapping.png), and one `_recipe.json` / `_trajectory.npz` pair per template. Standalone replay writes `replayed.npz`.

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

Implementation: [quality_checks.py](rigid_sim/quality_checks.py) provides numeric checks and a live recorded-frame monitor. [episode_generator.py](rigid_sim/episode_generator.py) supplies `generate_episode(seed=..., split=..., index=...)`, returning only an accepted episode: trajectory in `.data['traj']`, five metrics in `.qa`, and the retained seed/attempt in `.generated`. No dependencies were added.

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

Artifacts in `outputs/section_1_6/`: [summary](outputs/section_1_6/summary.json), [attempt log](outputs/section_1_6/attempts.jsonl), [accepted metrics](outputs/section_1_6/accepted.csv), [quality distributions](outputs/section_1_6/quality_distributions.png), and seven accepted recipe/episode pairs. These are audit files, not final shards.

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

Implementation: [rigid_data.py](rigid_sim/rigid_data.py) preserves the assignment's `Episode`, `read_shard`, `RigidBodyDataset`, and `collate` code unchanged. [shard_io.py](rigid_sim/shard_io.py) writes compressed, pickle-free shards with the prescribed offsets, dtypes, episode-local body indices, and frame-0 poses. Optional constructor arrays preserve exact replay and are ignored by the provided reader. [generate_dataset.py](rigid_sim/dataset_generation.py) streams at most 1,000 episodes into each shard, logs attempts and accepted metrics, and records settings in `meta.json`. Existing output directories are protected against overwriting. Generation uses CPU without importing PyTorch.

Reproduce validation and the bounded benchmark using the existing environment (PowerShell, project root; no additional installations):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest -v tests.test_parameters tests.test_scene_templates tests.test_particles tests.test_simulation tests.test_quality_checks tests.test_data
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.benchmarks.benchmark_1_7
```

The benchmark always uses 1,000/50/50 train/val/test episodes, seed 4281, and never starts formal generation. It keeps temporary files on D:. Its default output already exists; to rerun, select a fresh directory with `--root outputs/section_1_7/benchmark_rerun --report outputs/section_1_7/report_rerun.json`.

Artifacts: [benchmark report](outputs/section_1_7/benchmark_report.json), [loader measurements](outputs/section_1_7/loader_benchmark.json), and `outputs/section_1_7/benchmark_data/` containing three shards, `meta.json`, `attempts.jsonl`, and `accepted.csv`. These are benchmark data, not the formal 90,000/5,000/5,000 splits. No formal `data/` directory was created.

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

Formal generation completed with the earlier flat-layout batch script, using one CPU core, 1 GiB RAM and 8 hours in `long`. It generated exactly 90,000/5,000/5,000 episodes with seed 4281 into `~/cp4281-as4/data/rigid_v1/` (90/5/5 shards plus metadata and generation logs). [generate_full.sbatch](cluster/generate_full.sbatch) now targets the structured checkout with the same resources and generation settings. The batch log records host, Python/package versions and source hashes. No new formal run is needed; the existing nonempty dataset root is protected against overwrite.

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

Artifacts: [statistics tables](outputs/section_1_8/dataset_statistics.md), [machine-readable statistics](outputs/section_1_8/dataset_statistics.json), and [composition figure](outputs/section_1_8/dataset_composition.png) ([PDF](outputs/section_1_8/dataset_composition.pdf)). Metadata count/attempt invariants passed. Seven new audit tests passed, covering corrupt trajectories, invalid offsets/frame zero, inconsistent counts, output protection, and unchanged dataset files. The read-only collector also passed on all three local benchmark shards (1,100 episodes); this is not verification of the formal cluster shards.

Verified full-dataset results (100,000 episodes; 270,257 dynamic objects):

- Scene percentages, `drop/stack/chain/articulated/pinned/ramp/collide`: **14.396/14.550/14.321/14.147/14.067/14.249/14.270%**.
- Episodes with 1/2/3/4 dynamic objects: **11.997/31.250/31.252/25.501%**.
- Dynamic circles/boxes/triangles: **28.3112/43.4620/28.2268%**. Static arena and ramp bodies are excluded; stack and lever overrides explain the higher box fraction.
- Episodes with hinges/pins: **24.809/28.388%**. These categories overlap.
- Attempts: **101,878 total, 101,205 simulated, 673 layout rejections, 1,205 QA rejections**. All rejections are **1.8434% of all attempts**; QA rejections are **1.1907% of simulated attempts**.
- Exclusive primary QA rejections: hinge gap **1,077 (1.06418%)**, pin drift **114 (0.11264%)**, penetration **14 (0.01383%)**, invalid/speed/bounds **0**; percentages use simulated attempts. All detected reasons at the first failing frame include **122** pin-drift triggers: eight overlap a higher-priority reason. Do not add overlapping trigger counts as exclusive failures.

Formal-shard readability and parameter aggregation passed. [collect_data_statistics.py](scripts/reporting/collect_data_statistics.py) reads one shard at a time using NumPy, checks all compressed arrays, schema, episode-local indices, finite trajectories, initial poses, coordinate bounds, saved QA thresholds, and composition against metadata. It does not rerun physics or verify particle-anchor membership. It emits histogram counts/ranges instead of transferring trajectories; float32 rounding and histogram underflow/overflow are retained explicitly. Box-lever histograms combine both pinned-lever branches because the special-branch flag is not stored.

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

Review artifact: [report.md](reports/part1/report.md). Figures: [shapes/materials](outputs/section_1_8/parameters_shapes_materials.png), [initial states](outputs/section_1_8/parameters_initial_states.png), and [template parameters 1](outputs/section_1_8/parameters_templates_1.png) / [2](outputs/section_1_8/parameters_templates_2.png). Detailed [observed parameter coverage](outputs/section_1_8/parameter_coverage.md) is also available as `parameter_coverage.csv`. The report builder verifies source hashes and histogram accounting before writing; all four figures were visually inspected. It produces Markdown and PNG only and installs nothing.

Report prose is maintained in [template.md](reports/part1/template.md); the builder fills its tables and observed values from the verified statistics. The readability revision uses natural English for sampling rules, separate display equations for particle counts and mass constraints, and tables for dense numerical results. Humanizer editing removes stiff or repetitive phrasing while preserving technical requirements. No PDF is produced at this review stage.

Additional formal results for the report: zero restitution **30.0481%** of dynamic objects; maximum mass ratio **49.98138**; saved maximum hinge gap/pin drift/penetration **19.9735/19.9554/19.5804 mm**; maximum speed **17.4429 m/s**; mean rest fraction **36.4052%**. Observed radius/density ranges closely approach their proposal endpoints; conditional shape/placement/QA filtering explains departures from ideal proposal histograms.

Markdown content review and final three-page formatting remain pending. Part 2 interface progress is recorded below.

Report review: [requirement checklist](reports/part1/requirements_check.md) maps the Part 1 requirements in 1.1–1.8 to the report. The content pass added explicit joint collision/default settings, the shapeless pin anchor, deterministic particle indexing, and per-split scene percentages. A separate language pass shortened repeated explanations and clarified sampling rules and statistical denominators. Both the report and its generator were updated. All required Part 1 content is recorded; the three-page limit still requires final layout after Markdown review.

## Part 2 · Learned simulator (60 points)

The section 2.1 interface scaffold is implemented and checked locally. Final model/history selection, training and scored autoregressive rollouts remain pending.

Model design, training commands, configuration, random seeds, and weight paths: pending.

### 2.1 Interface

Status: interface implementation and local checks complete; trained weights and final model/history selection remain pending. The earlier history-4 examples do not select the model's history.

[predict.py](learned_sim/predict.py) defines `Simulator.history`, `__init__(weights_dir: str, device: str = "cuda")`, and `step(batch)`. Initialization loads `weights_dir/model.pt` once; missing weights raise an error. Development imports use `learned_sim.predict`. The generated submission supports direct `import predict` without the project source tree or a physics engine.

| Value | Contract |
|---|---|
| `history` | `(B, 4, H, 3)` float32 poses at frames `t-H+1` through `t`; each pose is COM x/y in metres and an unwrapped angle in radians. |
| `mask` | `(B, 4)` bool; true for real dynamic objects, false for zero-filled padding. |
| `scenes` | B Episodes containing geometry, materials, mass/inertia, static arena bodies, hinges and pins; `traj` is `None` during grading. |
| Return | A finite `(B, 4, 3)` tensor of poses at frame `t+1`, on any device; padding outputs are ignored. |

Dynamic rows follow `scene.dynamic`. Attachment body indices refer to the full Episode body arrays, including static bodies, and must be mapped to dynamic rows. Static geometry uses its stored pose; dynamic poses come from the supplied history. `step()` must work without `target` and must not require episode indices or frame numbers for prediction. Padding must be excluded from interactions and training losses.

Calls can mix episodes and frame numbers. Only scene-description features may be cached; motion information must not persist across calls. Inference must use trained neural weights without calling a physics engine. Section 2.2 also limits grading to one 24 GB GPU and average step time below 1 second at batch size 256.

[model.py](learned_sim/model.py) provides a provisional 57,100-parameter scene MLP predicting increments added to the latest pose. Its inputs include current poses, history differences, shape/material/mass descriptors, static poses, and hinge/pin anchors mapped to dynamic slots. It does not read trajectories, QA, seeds, initial dynamic poses or initial velocities. This reference network establishes the interface and is not a final architecture choice.

Provisional history is **2**, the minimum needed to estimate velocity from poses. `DEFAULT_HISTORY` in `learned_sim/model.py` is the declaration source; checkpoint settings must match `Simulator.history`. Change it before training another history, then compare validation results before making the final choice. Checkpoints store format/model identifiers, configuration and a strict state dict; inference uses evaluation and inference modes.

Reproduce locally from the project root (PowerShell, existing environment; no installation):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest -v tests.test_predict
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.audit_2_1 --root outputs/section_1_7/benchmark_data --smoke
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest discover -s tests -t . -v
```

All **79 tests passed**, including **16 interface/packaging tests** covering weight-dependent predictions, continuous angles, batch sizes 1/256, padding isolation, full-body ID mapping, absent trajectories, unchanged inputs, interleaved calls, training gradients, history/checkpoint mismatch, standalone bundle loading, and packaging guards. The unchanged assignment reader still passed its source-copy check.

The existing 50-episode local benchmark validation shard covered all seven templates and 1–4 objects. The audit passed at batch sizes 1/7/256 with `traj=None`, mixed time windows, repeated calls, and three feedback steps. After the directory move, five timed 256-scene calls on local CPU with one PyTorch thread averaged **0.0278 s**. This is an interface smoke measurement, not a GPU limit certification or an accuracy result. Report: [interface_check.json](outputs/section_2_1/interface_check.json).

`--smoke` explicitly creates untrained test weights under `.tmp/` and deletes them afterward. No formal checkpoint or project-root `submission/` bundle is present. For a future checkpoint, replace `--smoke` with `--weights-dir <directory>` and select `--device cuda` only after GPU preflight. No E1 or ER score is computed here. No formal data was regenerated and no training or dependency installation was performed. Runtime requirements list only NumPy and PyTorch; verified local versions are NumPy 1.26.4 and PyTorch 2.7.1+cu126. Cluster GPU/PyTorch availability remains unverified.

Development code lives only in `learned_sim/`. [package_submission.py](scripts/package_submission.py) validates a supplied checkpoint and copies `predict.py`, `model.py`, `__init__.py`, `requirements.txt` and `model.pt` into a fresh `submission/`. It refuses existing destinations and creates no output when weights are missing. Packaging tests use temporary test weights under `.tmp/`; they do not leave a project-root submission behind. Inspect the future packaging command now without creating a bundle:

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.package_submission --help
```

After training, invoke it with `--weights-dir` pointing to the directory containing the chosen `model.pt`; the default output is the project-root `submission/`. Regenerate a fresh bundle from development sources when needed rather than editing generated copies.

The cluster source packager includes `learned_sim/`, its requirements and the submission packager, but excludes generated `submission/`, weights and data. Build a separate interface source archive locally; this does not upload anything:

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.package_cluster --output outputs/section_2_1/cluster_source_interface.zip
```

### 2.2 Rules

Status: rules review and environment preflight complete. Local inference checks and cluster CUDA forward/backward passed. Training provenance and the final trained-model GPU memory/timing checks remain required before submission; this preflight does not certify a finished model.

| Assignment rule | Current evidence and remaining work |
|---|---|
| Prediction from a trained neural network | `step()` calls the loaded network. Existing smoke weights are untrained and temporary; formal training is still required. |
| Non-learned processing allowed | Velocity/geometry calculations, particle conversion, rigid fitting, integration, and hinge/pin position correction are permitted around the network. |
| No physics engine/simulator in `step()` | Inference sources use NumPy/PyTorch only. The isolated bundle test now executes `step()` while blocking project/generator and common physics-engine imports. |
| Own generator data only | Use the existing formal `rigid_v1` data, with train/val/test kept separate. No training has occurred and no external training data is used. |
| No hidden motion state | Each call reads its own batch; no motion cache is implemented. Interleaved-call and batch-order checks pass. Only scene-description features may be cached later. |
| History 1–10 | Provisional history 2 is declared and checked against checkpoint settings. Final selection remains pending. |
| One 24 GB GPU; mean step below 1 s for 256 scenes | CUDA forward/backward passed on one TITAN RTX. Final model memory/timing remain unmeasured; neither this tiny tensor check nor the local CPU smoke certifies the model limit. |
| Runtime dependencies listed | `learned_sim/requirements.txt` lists NumPy and PyTorch and is copied into the submission. NumPy 1.26.4 and PyTorch 2.7.1+cu126 now work in the cluster venv; finalize reproducible version constraints with the trained model. |

Local code verification (PowerShell, project root):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest -v tests.test_predict
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.audits.check_training_env --data-root outputs/section_1_7/benchmark_data
```

All 16 interface/packaging tests passed after strengthening the isolated inference check. The inventory confirmed local NumPy 1.26.4, PyTorch 2.7.1+cu126 and pyb2d3 0.11.1; inventory mode did not import PyTorch. The local benchmark counts remain 1,000/50/50 and are not the formal training dataset.

[check_training_env.py](scripts/audits/check_training_env.py) uses only the standard library in inventory mode. It reports the current Python executable, installed package versions/locations, Slurm context, and optional metadata/shard counts without loading trajectories. It installs nothing. Optional `--gpu-smoke` performs a tiny CUDA tensor forward/backward check, without a simulator, optimizer or model training; use it only in a GPU allocation after choosing an environment. It does not certify model accuracy or the final GPU limits.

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

### 2.3 Metrics

Status: metric implementation, evaluation entry point and local diagnostic checks complete. Trained-model E1/ER on the formal test split remain pending; no model training or cluster evaluation was started in this section.

[metrics.py](learned_sim/metrics.py) implements the assignment formulas; [evaluation.py](learned_sim/evaluation.py) handles true-history windows and autoregressive rollouts. [evaluate.py](scripts/evaluate.py) loads the unchanged assignment Dataset, evaluates a supplied checkpoint, and writes scores plus reproducibility records. Evaluation helpers are development code and are not copied into the inference submission.

Reproduce the analytic tests and bounded local diagnostic (**PowerShell**, project root, existing environment):

```powershell
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest -v tests.test_metrics
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m scripts.evaluate --root outputs/section_1_7/benchmark_data --split val --baseline --windows 2000 --seed 4281 --batch-size 64 --output outputs/section_2_3/baseline_check --plot
& 'D:\conda-envs\cp4281-as1\python.exe' -B -m unittest discover -s tests -t . -v
```

Choose a fresh output directory for a repeat run: existing reports and outputs inside the dataset root are refused. All **92 tests passed**, including 13 new metric/protocol tests. The metric suite also passed after adding explicit checks of sampled true-history slices, isolated history storage and malformed predictions. Tests cover known translations/rotations/full turns, equal object weighting, zero-baseline windows, history-independent sampling, a one-frame model's two-frame baseline, median-of-episode-means aggregation, all 290 feedback steps, and unchanged ground truth.

The local diagnostic used the existing **50 benchmark validation episodes**, seed **4281**, **2,000** sampled one-frame windows and all **290** rollout steps per episode. Baseline-versus-baseline **E1 = 1.0**, as required; mean one-frame baseline error was **2.96598 mm**. Diagnostic baseline **ER = 498.3977%**: with no contact response, objects keep falling through the ground. ER is an unbounded distance ratio and may exceed 100%. These are untrained baseline checks, not neural-model results or formal test scores.

Artifacts in `outputs/section_2_3/baseline_check/`: [scores.json](outputs/section_2_3/baseline_check/scores.json), `e1_windows.npz` (sample pairs and both error vectors), `rollout_errors.npz` (episode/frame errors and curves), [rollout_curve.csv](outputs/section_2_3/baseline_check/rollout_curve.csv), and the visually checked [rollout_error.png](outputs/section_2_3/baseline_check/rollout_error.png). Scores record seed, history, versions, split, dataset metadata/shard hashes, source hashes, and checkpoint hash when supplied. Baseline runs are explicitly labelled `diagnostic_baseline_UNTRAINED`; reduced window/episode runs are labelled partial.

For later checkpoint evaluation, replace `--baseline` with `--weights-dir` pointing to the chosen checkpoint directory. Use `--split test`, the default **20,000** windows and no episode limit for the final own-test results. Select `--device cuda` only inside a Slurm GPU allocation. The optional `--plot` needs Matplotlib; omit it on the cluster to write all numeric scores and curves using the existing NumPy/PyTorch environment. No new dependencies were installed.

The current source-only cluster archive is `outputs/section_2_3/cluster_source_metrics.zip`, built locally with `python -B -m scripts.package_cluster --output outputs/section_2_3/cluster_source_metrics.zip`. It includes the new evaluator/tests, excludes weights/data, and has not been uploaded.

#### Error of one object

Use all boundary and interior positions from the existing deterministic Part 1 particle sampler. Transform corresponding particles at the predicted and true poses, average Euclidean distances per body, then average equally over dynamic bodies. No particle-mass weighting, size normalization or padding contribution is used. Metric calculations and reductions use float64; full-turn angle differences have zero geometric error up to roundoff.

#### The baseline

Extrapolate the previous two true poses with gravity `(0, -10)` and `dt=1/60`, using the assignment's `g*dt^2` term for translation and constant angular motion. Always read those two true frames in the evaluator, even when the model sees only one history frame. The standalone baseline predictor is a diagnostic and is not packaged as a submission.

#### One-frame error E1 (a ratio, no unit)

Compute the ratio of total model error to total baseline error, including resting objects and windows with zero baseline error. An all-zero denominator is reported as undefined, without adding an arbitrary epsilon. Draw 20,000 `(episode,t)` pairs uniformly with `t=9..298`. Our reproducible local protocol uses independent draws with replacement, seed 4281 and saved pairs; it does not claim to reproduce the hidden grader's unknown random seed. Pair selection is independent of model history. Own trained-model test result: pending.

#### Rollout error ER (% of the arena width)

Initialize with the model's history immediately before frame 10 and make 290 autoregressive predictions through frame 299. Average scene error over time for each episode, divide by the 8 m arena width and multiply by 100; ER is the median of these episode percentages. Per-frame mean/median curves are saved separately and must not be substituted for the median of episode time means. Curve times use seconds from episode frame 0. Own trained-model test result and final report curve: pending.

#### What the grader passes to `step()`

The evaluator passes only `history`, `mask` and scene copies with `traj=None`. History/mask tensors are cloned so future target storage is not reachable through the history view. E1 uses only true input frames; rollout shifts in predictions after every call, without teacher forcing. Ground truth remains evaluator-side. Malformed or non-finite predictions abort evaluation instead of producing a partial score. History lengths 1–10 preserve the same scored frame range.

### 2.4 What to submit

Submit `submission/` containing `predict.py`, weights, and `requirements.txt`, plus a report of at most four pages covering the model, training, E1, ER, and rollout error curve.

Final packaging and reproduction commands, and report path: pending.

## Grading

Part 1: report 25 points, oral exam 15 points. Part 2: oral exam 15 points; E1 < 1/3 earns 10 points, E1 < 1/6 earns 25 total; ER ranking earns up to 20 points.
