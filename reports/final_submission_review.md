# Final separate-report package review

The current submission folder contains exactly nine files: seven frozen H4 runtime files plus part1_report.pdf (three pages) and part2_report.pdf (four pages). There is no extra cover page. All seven PDF pages were rendered and visually inspected, including raster tables.

## Assignment coverage

- Part 1 covers generator implementation, scene types and placements, particle construction/mass fitting, simulation and QA, dataset and rejection percentages, parameter distributions/ranges and four histogram figures.
- Previous omissions are supplemented on page 3: pinned lever branch/aspect/thickness/tilt and target offsets; collide target placement, meeting x, vertical velocity and spin; ramp-side sampling and stack offsets. Table 4 now correctly labels initially resting dynamic targets.
- Part 2 covers the actual H4 model, training and checkpoint selection, own-test E1 0.132769 and ER 7.9956%, and a rollout-error plot. Model dimensions, training phases, runtime figures and limitations match audited records.
- Both page limits are met. No missing figures or clipped page content were observed. Part 1 table/plot labels remain small but readable when zoomed; increasing them would improve print readability.
- Runtime files match final_selection_interaction.json byte-for-byte, including the final own-test weight. No rerun of unchanged neural inference was needed; the prior isolated test of this root package and GPU checks apply to identical runtime bytes.
- The two PDFs plus seven runtime files cover the hand-in contents stated in assignment.md. Training scripts, raw data and experiment logs are not required inside this folder.

## Minor wording refinements

These are editorial refinements to an otherwise complete package. The PDFs have not been edited.

1. Page 2, Table 4 pinned row: change **70% box levers** to **70% long-box proposals**. The correct 70/30 proposal rule is already stated on page 3; the generic branch can itself produce boxes.
2. Page 3: replace **Ramp side and attachment direction are uniform** with **Ramp directions are equally likely; articulated attachment directions are uniform over a full turn.** This distinguishes articulated sampling from the chain's downward interval.
3. Page 1, after the particle formulas, add **Here h = 0.05 m is the boundary sampling spacing.** The formula symbol is currently implicit.

## Packaging

After any final wording edits, replace the PDFs in submission/ without changing the seven runtime files. Compress the whole submission folder so the zip contains submission/predict.py, submission/model.pt, submission/requirements.txt, helper modules and both PDFs. No zip was created during this review. Check the course page if it requires separate report uploads or a particular archive name; those administrative details are absent from assignment.md.

The exact reviewed PDF and runtime hashes are recorded in submission_package_review.json.
