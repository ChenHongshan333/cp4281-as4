# Review of the three-page Part 1 PDF draft

Source: `C:/Users/pc/Downloads/part1_draft.pdf`, SHA-256 `6957606a009c3142a33f99f980da3f85efba1b01bccbd70e1c06c4241cda5ddb`.

All three pages were extracted and rendered. Raster tables were also inspected separately because ordinary PDF text extraction omits their contents. This review leaves the PDF, generator, data and model unchanged.

## Overall assessment

The three-page limit is met. The report contains the three main areas required by assignment section 1.8, and the headline dataset counts and QA statistics agree with the formal records. It is not yet a fully complete or technically precise submission: several sampling details and implementation rules need restoring, and some compressed wording changes the meaning of the original implementation.

## Required-content coverage

| Requirement from assignment section 1.8 | PDF evidence | Assessment |
|---|---|---|
| At most three pages | PDF has three A4-sized pages | Met |
| Physical scene, arena, engine, particles and QA implementation | Page 1 | Mostly covered; joint construction and deterministic creation/order details need additions |
| Seven scene types and how they are built | Page 2, Table 4 | All seven present; some placement/kinematic details omitted |
| Train/val/test and scene-type percentages | Page 1, Table 1 and text | Covered; replace the inaccurate ±0.8 percentage-point summary |
| Object-count and shape percentages | Page 1, Object and Scene Diversity | Covered and numerically consistent |
| Hinge and pin percentages | Page 1 | Covered; overlap correctly acknowledged |
| Rejection percentages for every QA reason | Page 2, Table 2 and text | Covered, including zero-count reasons and primary/trigger distinction |
| Every parameter's proposal distribution and range | Page 2, Tables 3–4 and text | Partly covered; see missing details below |
| Histograms supporting parameter coverage | Figures 1–4 on pages 2–3 | Present; small labels reduce readability at normal print size |
| Enough detail to reimplement | Across pages 1–3 | Needs the compact implementation additions listed below |

## Definite corrections

1. **Page 1, Particle Sampling: "float32 boundary and interior particles".** Geometry is first rounded to its serialized float32 representation, but particle coordinates and mass fitting use float64. A direct check of `particleize()` returns float64 positions and masses. Replace with: "Particle sampling uses geometry rounded to float32; coordinates and mass fitting are computed in float64."

2. **Page 1, Mass Distribution Fitting: a relative error for a zero centre of mass.** The implementation uses relative errors for total mass and inertia, but normalizes centroid displacement by the largest local particle radius. Replace the tolerance statement with: "Mass and inertia relative errors, and centroid displacement normalized by the maximum particle radius, are below 10⁻⁶."

3. **Page 1, scene proportions: "14.3% ± 0.8%".** The validation chain share is 15.30%, outside that interval. The actual minimum/maximum across split/type combinations are 13.60% and 15.30%. Replace with: "Scene shares range from 13.60% to 15.30% across splits, close to the uniform target of one seventh."

4. **Page 2, Mass-Ratio Balancing: "particle densities".** The code adjusts rigid-body/object densities before particle mass fitting. Replace with "object densities" or "body densities".

5. **Page 2, Table 4, collide: "static targets".** These are dynamic bodies initially at rest; they can move after impact. Replace with "initially resting dynamic targets".

6. **Page 3, Dataset Integrity: deviations "stem solely" from float32 rounding.** This is too strong. Accepted distributions also reflect shape/placement/QA rejection, density adjustment and derived geometry/kinematics. Replace with: "Float32 storage introduces small numerical differences. Observed distributions also reflect rejection sampling and mass-ratio correction."

7. **Page 2, generic projectile launch range.** Stack and pinned projectiles use horizontal distance 2.3–3.1 m; collide projectiles use 2.5–3.1 m. State the collide exception instead of giving a single range as the complete per-template specification.

8. **Page 2, attached-child angular perturbation.** The uniform ±0.15 rad perturbation applies to polygon children; the code skips it for circles. Add "polygon" before "children" when describing this perturbation.

## Details to restore for full coverage

### Joint and simulator implementation, page 1

The opening sentence can imply that all scene objects are connected in trees. Restrict the tree claim to hinges where present. Use "freely rotating revolute joints" instead of "unconstrained revolute joints", since a hinge still constrains its anchor positions.

Add these compact implementation facts:

- Hinges join two boundary particles: rotate the child to face the parent, translate the anchors into coincidence and reject overlaps. Only dynamic bodies are attached. Hinged bodies still collide (`collideConnected=True`); joints have no limits, motor or spring.
- Each scene has at most one pin, implemented with a shapeless static anchor at the origin and the stored world-space anchor location.
- Creation order is bodies with their shapes, hinges, then the shapeless anchor and pins. Frame 0 is the initial state. Call the eight integrations "Box2D steps between recorded frames", each with two internal substeps, to distinguish the two levels.
- Circle boundary numbering starts on the positive x-axis; polygon numbering starts at vertex 0, with corners included once. Stored attachment indices refer to this order. For an enlarged interior grid, the clearance margin is half its current spacing, not necessarily half the initial 5 cm spacing.
- Penetration checks include dynamic–dynamic and dynamic–static pairs but exclude static–static arena overlaps. The rest fraction requires every dynamic body to meet both thresholds in the same recorded frame.
- Select each template with probability 1/7 and retain that template on retries; the reserved counter alone does not explain this policy.

These additions address details explicitly required by sections 1.2, 1.4 and 1.5 or needed for deterministic reimplementation.

### Sampling specifications, page 2

The opening statement "log-uniform or uniform" does not assign a distribution to all the ranges in Table 4. Add: "Scalar ranges in Table 4 are uniform unless derived or conditioned; counts are uniform integers within each template's limits."

Restore the following missing information, preferably in Table 4 or short footnotes:

- Triangle construction: sample three vertex angles uniformly over a full turn, sort counter-clockwise and recenter at the centroid; retain the stated minimum-angle, thickness and area tests.
- Pinned lever: the special 70% long-box proposal has length 0.7–1.0 m and aspect ratio 3–4, conditioned on thickness at least 0.2 m. The remaining 30% uses a generic shape. Lever tilt is uniform from −0.15 to 0.15 rad. "70% box levers" alone does not describe the generic branch, which can also produce a box.
- Collide: head-on meeting x is uniform from −0.3 to 0.3 m; initial vertical velocity is uniform from −0.2 to 0.8 m/s; moving-body spin is uniform from −2 to 2 rad/s. In projectile mode, resting target x is uniform from −1.2 to 1.2 m, with a 2 cm ground gap. Target height and meeting time already appear in Table 4.
- Attached groups: body velocities combine group translation and rotation about the pin or mass-weighted centre. Listing a group translation and spin alone leaves the per-body initialization underspecified.
- Static restitution is zero. The density proposal is log-uniform before correction; observed density bounds/histograms come from the stored post-correction values. Rename Table 3's density row or add this distinction in a note.

For a fully specified account of the implementation, also retain the equally likely ramp direction and the pinned-scene impact positions 15–40% of lever width to either side of its centre. The PDF already correctly states zero ramp spin; no additional correction is needed there.

## Numerical checks that passed

- 100,000 accepted episodes; 90,000/5,000/5,000 splits; 100 shards; 270,257 dynamic objects.
- Rounded scene percentages in Table 1 agree with formal per-split counts.
- One/two/three/four-object shares: 11.997%, 31.250%, 31.252%, 25.501%; shape shares round to the PDF's 28.31% circles, 43.46% boxes and 28.23% triangles.
- Hinge/pin episode shares: 24.809% / 28.388%.
- 101,878 attempts; 673 placement failures; 1,205 QA failures; overall rejection 1.8434%. The 1.1907% QA rejection rate correctly uses 101,205 simulated attempts, not all attempts.
- Primary QA counts 1,077/114/14 for hinge/pin/penetration, with 122 pin triggers; zero counts for invalid/speed/bounds. The PDF's rounded maxima agree with saved records.
- Mean rest fraction 36.405%; zero restitution share about 30.048%; maximum mass ratio about 49.98138.
- The four parameter figures exist and show the formal-data series. Metadata and histogram records agree for all 100 audited shards and all 100 histogram series.

The 4 h 10 min 57 s duration agrees with the recorded Slurm elapsed time. Clarify the storage figure: **478 MiB** is the rounded `du` disk allocation of the dataset directory, including ancillary files; the 100 compressed `.npz` files sum to **482,430,304 bytes = 460.08 MiB**. The current wording can be read as claiming 478 MiB of compressed shard payload.

## Presentation and self-containment

- Page count and mathematical rendering are acceptable. Tables and figures are present, with no missing-image boxes or obvious clipped page content.
- Tables 3–4 and the many small histogram panels on page 2 have very small type at normal page size. Reallocate space toward the sampling table and reduce oversized figure captions before shrinking labels further.
- "Total Triggers" breaks awkwardly in Table 2; the arena-friction row in Table 3 crowds the next column. These are readability issues rather than numerical errors.
- Part 1 submits only the report. `parameter_coverage.md` is not accessible to the marker unless separately allowed by the course. Required distributions and ranges must appear in the PDF itself; do not use that filename as a substitute for omitted content.
- "Full physical rest" is better described as "rest under the specified speed/spin thresholds" because those thresholds allow small nonzero motion.

## Verification sources

- `assignment.md`, sections 1.1–1.6 and 1.8.
- `rigid_sim/parameters.py`: shape sampling and body-density adjustment.
- `rigid_sim/scene_templates.py`: all template-specific ranges, branches, placements and velocities.
- `rigid_sim/particles.py`: float32 geometry convention, float64 sampling/fitting, deterministic order and normalized moment errors.
- `rigid_sim/physical_system.py` and `rigid_sim/simulation_settings.py`: joints, arena, creation order and engine settings.
- `rigid_sim/quality_checks.py`: rejection tests and the rest criterion.
- `outputs/section_1_8/cluster_meta.json`, `cluster_histograms.json`, `dataset_statistics.json`: completed formal statistics. Raw cluster trajectories were not regenerated or re-audited in this review.
- `README.md`, completed-generation record: Slurm duration and the original rounded directory disk allocation.
