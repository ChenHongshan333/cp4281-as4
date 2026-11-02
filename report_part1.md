# Part 1 - Rigid-body data generation

## 1. Generator implementation

Each episode has one to four dynamic objects, a 12 x 1 m ground centred at (0, -0.5), and 1 x 8 m walls at (+/-4.5, 3.5). Ramp scenes add a static triangle. Each body has one convex shape centred at its centroid, with polygon vertices counter-clockwise. Exact geometric distances enforce 2 cm clearance, except between stacked neighbours (5 mm) and hinged neighbours (at most 0.1 mm penetration).

For each hinge, a child boundary normal faces the parent, then translation brings their boundary particles together; overlapping placements are rejected. Children attach to earlier dynamic bodies, forming a tree. Connected bodies still collide (`collideConnected = true`); revolute joints have no limits, motor or spring. Each scene has at most one pin, connecting a boundary or interior particle to a shapeless static anchor at the origin. Chains pin the root's highest boundary particle; levers pin their centroid. Attachments store particle indices in the order below.

Geometry is rounded to float32 before particle sampling. Circles have max(8, ceil(2*pi*r/0.05)) boundary points starting at +x; polygon edges have ceil(length/0.05) segments, including corners once. A centred 5 cm grid keeps interior points at least half a spacing from the outline. If the total exceeds 256, interior spacing increases in 1 mm steps; boundary points stay fixed. Order is boundary first, counter-clockwise from stored vertex 0 for polygons, then interior by y and x. Newton iterations fit positive softmax masses to Box2D mass M and inertia I: `sum(m_i)=M`, `sum(m_i*p_i)=0` and `sum(m_i*|p_i|^2)=I`. Errors are below 1e-6, relative to mass/inertia or normalized by the largest particle radius for centroid error.

Box2D v3.1 (pyb2d3 0.11.1) uses gravity (0, -10) m/s^2, zero damping and disabled sleeping. Contacts use stiffness 120 Hz, damping ratio 10 and push-out speed 3 m/s. Between 60 Hz samples, the engine takes eight 1/480 s steps with two substeps each. The 300 recorded centre-of-mass poses include frame 0 and end at 4.9833 s; angles are unwrapped at each engine step. Creation order is bodies with shapes, hinges, the static anchor, then pins, each in stored order.

RNG keys are (4281, split code, index, attempt), with train/val/test codes 0/1/2. Reserved attempt 2^32 - 1 selects each template with probability 1/7; retries keep that template. Shards store index, accepted attempt and constructor inputs; `meta.json` records seed and settings.

QA rejects any recorded frame with non-finite values, hinge gap or pin drift above 2 cm, speed above 20 m/s, or centre outside x [-4.2, 4.2], y [-0.2, 12] m. Every fourth frame also rejects penetration above 2 cm, including contacts with static bodies. Static-static arena overlaps are excluded. Failures stop at the first bad frame and retry with a new key. Accepted episodes store maximum gap, drift, penetration and speed, plus the fraction of frames when every dynamic body has speed < 0.02 m/s and absolute spin < 0.05 rad/s.

## 2. Dataset composition and quality

The dataset has 100,000 episodes: 90,000 train (90%), 5,000 val (5%) and 5,000 test (5%), stored in 90/5/5 compressed shards of 1,000 episodes. Generation took 4 h 10 min 57 s on one cluster CPU core; the directory occupied 478 MiB. Scene percentages use each column's accepted episodes as the denominator.

| Scene | Train | Val | Test | Overall |
|---|---:|---:|---:|---:|
| drop | 14.450% | 14.220% | 13.600% | 14.396% |
| stack | 14.593% | 13.920% | 14.400% | 14.550% |
| chain | 14.226% | 15.300% | 15.060% | 14.321% |
| articulated | 14.162% | 13.780% | 14.240% | 14.147% |
| pinned | 14.050% | 14.220% | 14.220% | 14.067% |
| ramp | 14.238% | 14.460% | 14.240% | 14.249% |
| collide | 14.281% | 14.100% | 14.240% | 14.270% |

Of the episodes, 11.997% have one object, 31.250% have two, 31.252% have three and 25.501% have four. Among 270,257 dynamic objects, 28.3112% are circles, 43.4620% boxes and 28.2268% triangles. Static bodies are excluded. Stack and lever overrides account for the higher box fraction. Episodes with hinges comprise 24.809%; those with pins comprise 28.388%. These groups overlap.

Of 101,878 attempts, 673 failed placement and 1,205 failed QA, giving 1.8434% total rejection. Among the 101,205 simulated attempts, QA rejection was 1.1907%. The table separates exclusive primary reasons from all violations detected at the first rejected frame. Primary priority is invalid, hinge gap, pin drift, penetration, speed, then bounds.

| QA reason | Primary count | % of all attempts | All triggers |
|---|---:|---:|---:|
| Non-finite values | 0 | 0.00000% | 0 |
| Hinge gap | 1,077 | 1.05715% | 1,077 |
| Pin drift | 114 | 0.11190% | 122 |
| Penetration | 14 | 0.01374% | 14 |
| Speed | 0 | 0.00000% | 0 |
| Bounds | 0 | 0.00000% | 0 |

Eight pin-drift triggers overlapped a higher-priority reason, so there are 122 triggers but 114 primary rejections. Saved maxima among accepted episodes were 19.974 mm hinge gap, 19.955 mm pin drift, 19.580 mm penetration and 17.443 m/s speed. Mean rest fraction was 36.405%.

## 3. Parameter sampling and coverage

U(a,b) is uniform; log-U(a,b) is uniform in log space. These rules describe proposals. Geometry, placement and QA checks condition the accepted distributions.

| Parameter | Sampling rule |
|---|---|
| Kind | Circle, box and triangle equally likely, except template overrides. |
| Circle radius | log-U(0.1, 0.5) m. |
| Box half-extents | Independent log-U(0.1, 0.5) m; aspect ratio at most 4. |
| Triangle | Circumradius log-U(0.18, 0.6) m; three sorted U(0, 2*pi) vertex angles, then centroid recentering. Interior angles at least 20 degrees. |
| Minimum size | Thickness (diameter, short side or smallest altitude) at least 0.2 m; area at least pi*0.1^2 m^2. Redraw invalid geometry without changing its kind. |
| Density | log-U(0.5, 4) kg/m^2; mass = density x area. While mass ratio > 50, multiply the lightest density by 1.5, capped at 4; if capped, divide the heaviest by 1.5, floored at 0.5. |
| Friction | Objects U(0.1, 1); one shared ground/wall/ramp value U(0.3, 1) per episode. |
| Restitution | Zero with probability 0.3; otherwise U(0, 0.6). Static restitution is zero. |

Observed radii span 0.100001-0.499962 m for circles and 0.180002-0.599996 m for triangle circumcircles. Density spans 0.500001-3.999998 kg/m^2; 30.048% of objects have zero restitution. Maximum mass ratio is 49.98138.

![Figure 1. Size, material and constraint histograms from the formal dataset.](outputs/section_1_8/parameters_shapes_materials.png)

*Each series is normalized separately to percent per bin. Logarithmic axes use equal-width logarithmic bins; density values include mass-ratio correction.*

Counts are uniform integers within each template's range before rejection. Free orientations are U(-pi, pi), except aligned ramp boxes, stacked bodies and levers. Attached children face their parent, with U(-0.15, 0.15) rad polygon jitter. Group velocities include rotation about the pin or mass-weighted centre.

| Template | Initial conditions |
|---|---|
| Drop (1-4 objects) | x U(-2.5, 2.5) m, y U(0.5, 3.5) m; vx and vy U(-2, 2) m/s, spin U(-3, 3) rad/s. |
| Stack (2-4) | Box/circle/triangle probabilities 0.8/0.1/0.1. Base x U(-1, 1) m, tilt U(-0.1, 0.1) rad, sideways offset U(-0.35, 0.35) times lower-body width. Bodies start at rest. For 3-4 objects, a 50% branch replaces the last body with a projectile at U(3, 6) m/s and spin U(-3, 3) rad/s. |
| Chain (1-4) | Root pin x U(-1.2, 1.2) m, y U(2.5, 4) m; root orientation U(-pi, pi). Children attach to the previous body using direction proposals U(-0.35, 0.35) rad from downward. Group spin U(-3, 3) rad/s about the pin. |
| Articulated (2-4) | Root x U(-2.5, 2.5) m, y U(2, 3.5) m. Children choose an earlier parent uniformly and attachment direction U(-pi, pi). Group translation components U(-2, 2) m/s and spin U(-2, 2) rad/s. |
| Pinned (2-4) | One lever and 1-3 free objects. In 70% of proposals the lever is a box with length U(0.7, 1) m and aspect U(3, 4), conditioned on thickness at least 0.2 m; otherwise it is a generic shape. Lever x U(-0.6, 0.6) m, y U(0.65, 1.1) m, tilt U(-0.15, 0.15) rad. Free objects equally choose release from rest at y U(1.7, 3.5) m or a throw at U(2, 5) m/s. Initial spin is zero. |
| Ramp (1-3) | Length U(2, 3.5) m, slope U(10, 40) degrees, either direction equally likely. Bodies start 2 cm above the face at a U(0.1, 0.9) face-length fraction, subject to fitting. Boxes align with the slope. Each object equally chooses rest or downhill speed U(0, 1.5) m/s; spin is zero. |
| Collide (2-4) | Equal-probability modes: head-on objects at 2-6 m/s, or one projectile at U(3, 7) m/s toward 1-3 stationary bodies. Head-on initial x has magnitude U(1.4, 3) m and vy U(-0.2, 0.8) m/s; vx targets a shared point x U(-0.3, 0.3) m, y U(0.6, 1.3) m at time U(0.5, 0.9) s. Stationary targets use x U(-1.2, 1.2) m and a 2 cm ground gap. Moving-body spin is U(-2, 2) rad/s. |

Projectiles choose a side equally, speed uniformly in the template's range, elevation U(-0.15, 0.25) rad and |x| U(2.3, 3.1) m, or U(2.5, 3.1) m for collide. Ballistic targeting determines y, accepted within 0.3-6 m. Stack/collide targets are existing bodies; pinned-scene targets are 15-40% of the lever's world-space width to either side of its centre.

![Figure 2. Initial states by template; each curve is normalized within its template.](outputs/section_1_8/parameters_initial_states.png)

![Figure 3. Stack, attachment and lever parameters.](outputs/section_1_8/parameters_templates_1.png)

*Box-lever plots include both branches; lengths below 0.7 m belong to generic box levers.*

![Figure 4. Ramp and projectile parameters.](outputs/section_1_8/parameters_templates_2.png)

All 100 shards passed the read-only audit of schema, finite trajectories, initial poses, local body indices, coordinate bounds, stored QA and metadata counts. Across 100 histogram series, 0 samples fell outside their bins. Derived parameters use stored values, so small float32 differences from original draws are expected. Complete observed ranges are in [parameter_coverage.md](outputs/section_1_8/parameter_coverage.md).
