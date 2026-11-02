# Part 1 - Rigid-body data generation

## 1. Generator implementation

Each episode has one to four dynamic objects, a 12 m by 1 m ground centred at (0, −0.5), and 1 m by 8 m walls centred at (±4.5, 3.5). Ramp scenes add a static triangle. Each body has one convex shape centred at the local origin; polygon vertices run counter-clockwise.

Exact geometric distances enforce 2 cm clearance, or 5 mm for stacked neighbours. Hinged neighbours allow at most 0.1 mm initial penetration. The child is rotated to face the parent and translated until their boundary particles coincide; overlapping placements are rejected.

Children attach to earlier dynamic bodies, forming a tree. Connected bodies still collide; revolute joints have no limits, motor or spring. Each scene has at most one pin, joining a boundary or interior particle to a shapeless static anchor at the origin. Chains pin the root's highest boundary particle; levers pin their centroid.

Particle sampling uses float32 geometry. Boundary points are at most 5 cm apart, include corners once, and number at least eight on a circle:

$$
N_{\mathrm{circle}} = \max\left(8,\left\lceil\frac{2\pi r}{h}\right\rceil\right),
\qquad
N_{\mathrm{edge}} = \left\lceil\frac{L}{h}\right\rceil.
$$

Here, r is circle radius, L is edge length, and h is the 5 cm spacing.

Interior points use a centred 5 cm grid, at least half a spacing inside the outline. If the total exceeds 256, interior spacing increases in 1 mm steps; boundary points stay fixed. Boundary order is counter-clockwise from the positive horizontal axis for circles or vertex 0 for polygons. Interior points follow, sorted by height then horizontal position. Attachments store indices into this order.

A Newton solver fits positive softmax masses to the body's mass, centre of mass and inertia:

$$
\begin{aligned}
\sum_i m_i &= M, \\
\sum_i m_i\mathbf{p}_i &= \mathbf{0}, \\
\sum_i m_i\lVert\mathbf{p}_i\rVert^2 &= I.
\end{aligned}
$$

Here, mᵢ and pᵢ are particle mass and local position; M and I are Box2D mass and inertia. Errors must be below one part in a million: relative for mass/inertia, and normalized by the largest particle radius for centroid error.

Simulation settings are:

| Setting | Value |
|---|---|
| Engine | Box2D v3.1 through pyb2d3 0.11.1 |
| Gravity | 10 m/s² downward |
| Recording | 300 frames at 60 Hz, including the initial state; final frame at 4.9833 s |
| Integration | Eight steps per recorded interval, each one 480th of a second, with two internal substeps |
| Contacts | Stiffness 120 Hz, damping ratio 10, push-out speed 3 m/s |
| Sleeping and damping | Sleeping disabled; linear and angular damping zero |

Angles are unwrapped at every engine step. Creation follows stored order: each body with its shape, then hinges, the static anchor and pins.

RNG keys use seed 4281, episode index, attempt number, and split codes 0/1/2 for train/val/test. Reserved attempt counter 4,294,967,295 selects templates with equal probability; retries keep the chosen template. Shards store index, accepted attempt and constructor inputs; `meta.json` records seed and settings.

QA checks each frame for non-finite values, hinge gap or pin drift above 2 cm, speed above 20 m/s, or centres outside horizontal bounds −4.2 to 4.2 m and vertical bounds −0.2 to 12 m. Every fourth frame checks penetration above 2 cm, including static contacts. Static-static arena overlaps are excluded.

Failures stop at the first bad frame and retry with a new key. Accepted episodes store maximum gap, drift, penetration and speed, plus the fraction of frames when every dynamic body has speed below 0.02 m/s and absolute spin below 0.05 rad/s.

## 2. Dataset composition and quality

The dataset contains 100,000 episodes, stored in compressed files of 1,000 episodes each. Generation took 4 h 10 min 57 s on one cluster CPU core and occupied 478 MiB.

| Split | Episodes | Share | Shards |
|---|---:|---:|---:|
| Training | 90,000 | 90% | 90 |
| Validation | 5,000 | 5% | 5 |
| Test | 5,000 | 5% | 5 |

Scene percentages use the accepted episodes in each column as the denominator.

| Scene | Train | Val | Test | Overall |
|---|---:|---:|---:|---:|
| drop | 14.450% | 14.220% | 13.600% | 14.396% |
| stack | 14.593% | 13.920% | 14.400% | 14.550% |
| chain | 14.226% | 15.300% | 15.060% | 14.321% |
| articulated | 14.162% | 13.780% | 14.240% | 14.147% |
| pinned | 14.050% | 14.220% | 14.220% | 14.067% |
| ramp | 14.238% | 14.460% | 14.240% | 14.249% |
| collide | 14.281% | 14.100% | 14.240% | 14.270% |

The distribution of dynamic object counts is:

| Objects per episode | One | Two | Three | Four |
|---|---:|---:|---:|---:|
| Share of episodes | 11.997% | 31.250% | 31.252% | 25.501% |

The 270,257 dynamic objects have the following shape distribution. Static bodies are excluded. Stack and lever overrides explain the larger box fraction.

| Shape | Circle | Box | Triangle |
|---|---:|---:|---:|
| Share of dynamic objects | 28.3112% | 43.4620% | 28.2268% |

Episodes with hinges account for 24.809%; those with pins account for 28.388%. These groups overlap.

Generation made 101,878 attempts. Placement failed 673 times and simulation QA failed 1,205 times, giving 1.8434% total rejection. Of the 101,205 attempts that reached simulation, 1.1907% failed QA.

Each rejection has one primary reason, prioritized as non-finite values, hinge gap, pin drift, penetration, speed, then bounds. All detected violations at that first rejected frame are also counted.

| QA reason | Primary count | Share of all attempts | All triggers |
|---|---:|---:|---:|
| Non-finite values | 0 | 0.00000% | 0 |
| Hinge gap | 1,077 | 1.05715% | 1,077 |
| Pin drift | 114 | 0.11190% | 122 |
| Penetration | 14 | 0.01374% | 14 |
| Speed | 0 | 0.00000% | 0 |
| Bounds | 0 | 0.00000% | 0 |

Eight pin-drift triggers coincided with a higher-priority failure, giving 122 triggers but 114 primary rejections. Saved maxima among accepted episodes remained below the rejection thresholds:

| Metric | Observed maximum |
|---|---:|
| Hinge gap | 19.974 mm |
| Pin drift | 19.955 mm |
| Penetration | 19.580 mm |
| Speed | 17.443 m/s |

The mean all-bodies-at-rest fraction was 36.405%.

## 3. Parameter sampling and coverage

These distributions describe proposals before geometry, placement and QA filtering. Log-uniform sampling gives equal probability to intervals with the same endpoint ratio.

| Parameter | Distribution and range |
|---|---|
| Shape kind | Circle, box and triangle have equal probability, except for template overrides. |
| Circle radius | Log-uniform between 0.1 and 0.5 m. |
| Box half-extents | Independently log-uniform between 0.1 and 0.5 m on each axis. The long side is at most four times the short side. |
| Triangle | Circumradius log-uniform from 0.18 to 0.6 m; three vertex angles uniform over a full turn. Sort counter-clockwise and recenter at the centroid; interior angles must be at least 20°. |
| Density | Log-uniform between 0.5 and 4 kg/m² before mass-ratio correction. |
| Object friction | Uniform between 0.1 and 1. |
| Arena friction | One value per episode, uniform between 0.3 and 1, shared by the ground, walls and ramp. |
| Restitution | Zero with 30% probability; otherwise uniform between 0 and 0.6. Static restitution is zero. |

Shapes need thickness of at least 0.2 m and area at least that of a radius-0.1 m circle, approximately 0.0314 m². Thickness means diameter, short side or smallest altitude. Invalid shapes are redrawn without changing their kind.

Mass follows from density and area. Until the mass ratio is at most 50, multiply the lightest density by 1.5, capped at 4 kg/m²; if capped, divide the heaviest by 1.5, floored at 0.5 kg/m².

Observed values approach both ends of the configured ranges:

| Parameter | Observed minimum | Observed maximum |
|---|---:|---:|
| Circle radius | 0.100001 m | 0.499962 m |
| Triangle circumradius | 0.180002 m | 0.599996 m |
| Density | 0.500001 kg/m² | 3.999998 kg/m² |

Zero restitution occurs in 30.048% of dynamic objects. The largest mass ratio is 49.98138.

![Figure 1. Size, material and constraint histograms from the formal dataset.](../../outputs/section_1_8/parameters_shapes_materials.png)

*Each series is normalized separately to percent per bin. Logarithmic axes use equal-width logarithmic bins. Density values include mass-ratio correction.*

Counts are uniform integers within each template's range. Free orientations are uniform over a full turn unless a tilt or alignment is specified. Attached children face the parent, with polygon-angle perturbation uniform from −0.15 to 0.15 rad. Group velocities include rotation about the pin or mass-weighted centre.

Intervals below are uniform unless described as derived or constrained. Counts and branch probabilities apply before rejection.

| Template | Placement | Initial motion and variants |
|---|---|---|
| Drop: 1-4 objects | Horizontal centre between −2.5 and 2.5 m; height between 0.5 and 3.5 m. | Each velocity component between −2 and 2 m/s; spin between −3 and 3 rad/s. |
| Stack: 2-4 | Boxes, circles and triangles have probabilities 80%, 10% and 10%. Base centre between −1 and 1 m; tilt between −0.1 and 0.1 rad. Sideways shift is at most 35% of the lower body's width in either direction. | Stacked bodies start at rest. For 3-4 objects, a 50% branch replaces the last body with a projectile at 3-6 m/s and spin between −3 and 3 rad/s. |
| Chain: 1-4 | Root pin between −1.2 and 1.2 m horizontally and 2.5-4 m high. Children attach to the previous body, proposing directions within 0.35 rad of downward. | Root orientation covers a full turn; group spin is between −3 and 3 rad/s about the pin. |
| Articulated: 2-4 | Root centre between −2.5 and 2.5 m horizontally and 2-3.5 m high. Each child chooses an earlier parent uniformly and proposes an attachment direction over a full turn. | Group translation components between −2 and 2 m/s; group spin between −2 and 2 rad/s. |
| Pinned: 2-4 | One lever plus 1-3 free objects. Lever centre between −0.6 and 0.6 m horizontally and 0.65-1.1 m high; tilt between −0.15 and 0.15 rad. | In 70% of proposals, the lever is a box 0.7-1 m long with aspect ratio 3-4, conditioned on thickness of at least 0.2 m; otherwise it is a generic shape. Free objects equally choose release from rest at height 1.7-3.5 m or a throw at 2-5 m/s. Initial spin is zero. |
| Ramp: 1-3 | Ramp length 2-3.5 m and slope 10-40°, facing either direction equally often. Bodies start 2 cm above the face, between 10% and 90% of its length, subject to fitting. Boxes align with the slope. | Each body equally chooses rest or downhill speed between 0 and 1.5 m/s. Initial spin is zero. |
| Collide: 2-4 | Head-on launches begin 1.4-3 m from the vertical axis. The shared meeting point is within 0.3 m of that axis and 0.6-1.3 m high, reached after 0.5-0.9 s. Stationary targets use horizontal centres between −1.2 and 1.2 m and a 2 cm ground gap. | The modes are equally likely: head-on speeds constrained to 2-6 m/s, or one projectile at 3-7 m/s toward 1-3 stationary bodies. Head-on vertical velocity is between −0.2 and 0.8 m/s; horizontal velocity is derived from the meeting point and time. Moving-body spin is between −2 and 2 rad/s. |

Projectiles choose a side equally and a speed in the template's range. Launch elevation is between −0.15 and 0.25 rad. Horizontal distance from the vertical axis is 2.3-3.1 m, or 2.5-3.1 m for collide. Ballistic targeting determines the starting height, accepted between 0.3 and 6 m. Stack and collide target existing bodies. Pinned-scene targets lie 15-40% of the lever's world-space width to either side of its centre.

![Figure 2. Initial states by template; each curve is normalized within its template.](../../outputs/section_1_8/parameters_initial_states.png)

![Figure 3. Stack, attachment and lever parameters.](../../outputs/section_1_8/parameters_templates_1.png)

*Box-lever plots include both branches; lengths below 0.7 m belong to generic box levers.*

![Figure 4. Ramp and projectile parameters.](../../outputs/section_1_8/parameters_templates_2.png)

All 100 shards passed the read-only checks of schema, finite trajectories, initial poses, local body indices, bounds, stored QA and metadata counts. Across 100 histogram series, 0 samples fell outside their bins. Derived values may differ slightly from original draws through float32 rounding. Complete ranges are in [parameter_coverage.md](../../outputs/section_1_8/parameter_coverage.md).
