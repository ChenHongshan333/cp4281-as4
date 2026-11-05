# Combined report and submission review

Source PDF: part1_and_part2_combined_report.pdf. All eight physical pages were extracted and rendered; raster tables were inspected at higher resolution. The PDF itself has not been edited. Page references below use the printed body page numbers, with physical PDF page numbers in parentheses.

## Verdict

Part 2 covers all required report topics and matches the final frozen H4 model. Part 1 covers the main required areas and its composition/QA numbers agree with recorded results, but its raster Table 4 still contains a wrong description and incomplete sampling specifications. Correct the entries below before treating the report as ready.

The PDF contains one cover/contents page, three Part 1 pages (printed 1-3), and four Part 2 pages (printed 4-7). Each part's body meets its limit. The assignment does not explicitly exclude a cover/contents page from page limits. Safest hand-in: remove the separate cover, put name/student ID in the first-page header, and submit seven total pages. Separate 3-page and 4-page PDFs are another option if the course upload instructions request separate reports.

## Assignment coverage

| Requirement | Evidence | Verdict |
|---|---|---|
| Part 1: implement physical system, placements, particles, Box2D and QA with enough detail to reproduce | Printed pages 1-3; Tables 3-4 | Mostly covered; restore missing scene proposal details below |
| Split and seven scene percentages | Printed page 1; Table 1 | Covered |
| One/two/three/four-body shares | Printed page 2 | Covered |
| Circle/box/triangle shares and hinge/pin percentages | Printed page 2 | Covered |
| Rejection percentages for every QA reason | Printed page 2; Table 2, including zero-count reasons | Covered; denominator and overlapping triggers explained |
| Parameter distributions/ranges for sections 1.2 and 1.3 | Printed pages 2-3; Tables 3-4 | Generic settings covered; Table 4 needs additions |
| Histograms confirming parameter coverage | Four figures on printed pages 2-3 | Present; small labels need zoom and would benefit from more space |
| Part 1 at most 3 pages | Printed pages 1-3 | Body meets limit; remove separate cover to avoid ambiguity |
| Part 2: model and how trained | Printed pages 4-5 | Covered: H4, shared 96-wide encoder, three rounds, 80,451 parameters, loss/LR phases, selected update 47,500 |
| Part 2: own-test E1 and ER as in 2.3 | Printed page 5 | Covered: E1 0.132769, ER 7.9956%, 20,000 windows and 5,000 rollouts |
| Part 2: rollout error against time | Printed page 6, Figure 1 | Covered and matches audited H4 curve |
| Part 2 at most 4 pages | Printed pages 4-7 | Body meets limit |

## Required Part 1 corrections

All scalar intervals below are uniform proposals unless conditioned or derived. They agree with rigid_sim/scene_templates.py.

| Location | Current text or omission | Replace/add |
|---|---|---|
| Table 4, collide (printed page 2 / PDF page 3) | "static targets" | **"initially resting dynamic targets"**. These bodies are free to move after impact; they are not static arena bodies. |
| Table 4, pinned | "70% box levers (length 0.7-1.0 m)" | **"70% long-box proposals: length 0.7-1.0 m, aspect ratio 3-4, conditioned on thickness >=0.2 m; otherwise a generic shape (30%). Lever tilt: -0.15 to 0.15 rad."** The generic branch can also produce a box, so 70% is a branch probability, not the final box share. |
| Table 4 or Scene Configurations, pinned | Impact/release horizontal positions missing | **"Pinned-scene target offsets are 15-40% of the lever's world-space width to either side of its centre, with sides chosen equally."** |
| Table 4, collide | Head-on meeting x, initial vy and spin missing | **"Head-on meeting x: -0.3 to 0.3 m; initial vy: -0.2 to 0.8 m/s. Horizontal velocity is derived from the meeting point/time; accept total speed 2-6 m/s. Moving-body spin: -2 to 2 rad/s."** Existing meeting y 0.6-1.3 m and time 0.5-0.9 s remain. |
| Table 4, collide | Resting-target placement missing | **"Resting dynamic targets have x from -1.2 to 1.2 m and a 2 cm gap above the ground."** Existing projectile speed 3-7 m/s remains. |
| Table 4 or Scene Configurations, ramp | Direction probability missing | **"Left- and right-facing ramps are equally likely."** |
| Table 4, articulated | Uniform earlier-parent choice is stated, attachment-direction distribution is missing | **"Each child chooses an earlier parent uniformly; attachment direction is uniform over a full turn."** |
| Table 4, stack | "max shift <=35% width" leaves the reference width unclear | **"Horizontal shift is uniform within +/-35% of the supporting body's world-space width."** |

These additions can go in short notes below Table 4 rather than making an already small raster table denser. Remove "static targets" from the image itself or replace that table with editable text.

## Presentation

- The heading "Object and Scene Diversity" is stranded at the bottom of printed page 1. Keep it with its first paragraph on page 2.
- Tables 2-4 and the Part 1 histogram labels are small. They render without missing content, but are difficult to read at normal page size. Prefer vector tables/figures or a layout with larger labels; adding tiny text inside the current image is unsuitable.
- Part 2 equations, scores and plots render, with no missing-image boxes or obvious clipped content. The loss formula is small; a modest size increase would improve readability.
- Printed page 7 is mostly blank; some runtime text can move onto page 6 if desired. This is optional because Part 2 already fits four body pages.

## Submission folder

Before this review, root submission/ held the old H2 MLP. It has now been replaced by a byte-identical copy of the GPU-checked and own-test-evaluated H4 package. The original was moved, without deletion, to outputs/part2_submission/mlp_26000_backup/submission/.

Current seven runtime files:

- predict.py
- model.py
- contact_features.py
- attachments.py
- __init__.py
- model.pt
- requirements.txt

The H4 weight SHA-256 is 82ed8e02f0f7292de32b99419b04c4acb7bed1ebe8ff9cd08e77b0a087709fad. NumPy and PyTorch are the only third-party runtime dependencies. No data, training scripts, generator code, logs, or experiment checkpoints are required inside submission/.

The actual root package passed a fresh isolated CPU check for batches 1, 7, mixed 256 and four-body 256, with missing trajectories, NaN padding, input immutability, interleaved/reordered calls and ten feedback steps. Predictions match the saved GPU fixtures within 4.77e-7 maximum absolute difference. Its exact runtime-file hashes still match the frozen H4 manifest. Existing GPU certification applies to these identical bytes; the new CPU replay does not independently certify GPU speed or memory.

The report has deliberately not been copied into submission/ because the corrections above remain pending and the user will add the approved PDF manually.

## Final hand-in sequence

1. Correct the Part 1 entries and cover/page-limit ambiguity, then export the revised PDF.
2. Recheck that revised PDF. Add the approved combined report to submission/, for example report.pdf.
3. Keep the seven runtime files unchanged; do not include old weights or backups.
4. Zip the submission folder so the archive contains submission/predict.py, submission/model.pt, submission/requirements.txt, the helper modules, and submission/report.pdf.
5. Confirm course-page upload instructions. The assignment does not state a mandatory zip filename or whether the reports have separate upload slots.

The model package is complete. Report approval and manual insertion remain the only content steps identified by this review.
