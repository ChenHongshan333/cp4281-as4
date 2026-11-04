# Part 1 report requirement check

Scope: Part 1, sections 1.1-1.8 of `../../assignment.md`. The separate Part 2 submission readiness review is in `../part2/requirements_check.md`.

## Pass 1: required content

| Assignment requirement | Location in report.md | Result |
|---|---|---|
| 1.1: dynamic objects, fixed arena, shapes and coordinates | Section 1, opening paragraph | Covered |
| 1.2: hinge boundary particles, coincident anchors and overlap tolerance | Section 1, placements and joints | Covered |
| 1.2: connected-body collision; no joint limits, motor or spring | Section 1, joints | Added explicitly |
| 1.2: dynamic-only attachments, tree structure and at most one pin | Section 1, joints | Covered |
| 1.2: pin boundary/interior particle and shapeless static anchor | Section 1, joints | Added explicitly |
| 1.2: shape mix, dimensions, triangle angles, minimum thickness/area | Section 3, general sampling table; Figure 1 | Covered |
| 1.2: density, bounded mass-ratio adjustment, friction, restitution | Section 3, general sampling table; Figure 1 | Covered |
| 1.3: construction of all seven scene types | Section 3, template table and projectile paragraph | Covered |
| 1.3: template counts, shape overrides, branch probabilities and ranges | Section 3, template table | Covered |
| 1.3: initial positions, orientations, velocities and spins | Section 3, template table; Figures 2-4 | Covered |
| 1.4: boundary/interior spacing, corners, grid enlargement and 256 limit | Section 1, particles | Covered |
| 1.4: deterministic particle order and stored attachment indices | Section 1, joints and particles | Covered |
| 1.4: positive masses matching mass, centroid and inertia below 1e-6 | Section 1, particles and moment equations | Covered |
| 1.5: engine/version, gravity, frame rate/count, steps and substeps | Section 1, simulation | Covered |
| 1.5: contact tuning, sleeping, creation order and unwrapped COM poses | Section 1, simulation | Tuning values labelled explicitly |
| 1.6: all six rejection conditions and penetration cadence | Section 1, QA; Section 2, QA table | Covered |
| 1.6: retained maxima and all-bodies-at-rest fraction | Sections 1 and 2 | Covered |
| Reproducibility: seed, split codes, episode index and attempt | Section 1, RNG paragraph | Split codes and reserved attempt made explicit |
| 1.8: split percentages and scene-type percentages | Section 2, split totals and per-split scene table | Per-split scene percentages added |
| 1.8: percentage of episodes with 1, 2, 3 and 4 objects | Section 2, object-count table | Covered |
| 1.8: percentage with hinges and with pins | Section 2, composition paragraph | Covered; categories may overlap |
| 1.8: circle/box/triangle percentages | Section 2, shape table | Covered; denominator is dynamic objects |
| 1.8: rejection percentages for every reason in 1.6 | Section 2, six-row QA table | Covered; zero-count reasons included |
| 1.8: distributions, ranges and empirical parameter histograms | Section 3, both sampling tables and Figures 1-4 | Covered |
| 1.8: enough implementation detail for reproduction | Sections 1 and 3 | Checked against generator source |
| 1.8: submit only a report, at most three pages | README 1.8; final layout | Three-page limit remains unverified in Markdown |

The report describes penetration checks for dynamic-dynamic and dynamic-static pairs. Static-static arena overlaps are excluded because the mandated ground and wall fixtures overlap by construction.

The retained box-lever histograms combine both lever branches. The report states the 70% proposal rule and explains the mixed histogram; it does not claim to have measured a stored branch flag.

## Pass 2: language and evidence

- Replaced repeated bold labels and dense slash-separated statistics with prose and tables.
- Shortened repeated explanations while keeping units, thresholds, distributions and measured values.
- Kept proposal probabilities separate from accepted-data percentages.
- Made percentage denominators explicit. Primary QA counts are exclusive; trigger counts may overlap.
- Checked numbers against the downloaded formal metadata and histogram audit, not small pilot audits.
- Kept all four figure links and the detailed range-table link intact.
- Updated `scripts/reporting/build_part1_report.py` together with the report so regeneration preserves the revisions.
- Replaced sampling shorthand with natural English. The only two display-math blocks give particle counts and moment constraints, with symbols explained beside them.
- Split the particle discussion into sampling, ordering and mass fitting; moved dense numerical results into labelled tables.
- Kept editable prose in `template.md`, with measured values filled by the report builder.

The remaining work is the user's content review and, when requested, a final layout within three pages. No PDF was created in this review.
