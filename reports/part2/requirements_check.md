# Submission readiness review

Reviewed against `assignment.md` sections 1.8, 2.1–2.4 and Grading. Scope is the existing frozen model; no training or model change is needed to finish the current submission.

## Required deliverables

| Requirement | Available evidence | Status |
|---|---|---|
| Part 1 report, at most 3 pages | `reports/part1/report.md`, template, statistics and four linked histogram figures | Content draft and supporting data ready; final layout/page count pending |
| Part 1 implementation description | Draft covers scenes, placements, particles, physics settings and rejection rules | Ready for final editing |
| Part 1 composition and rejection percentages | Formal metadata/statistics for 100,000 episodes, audited across 100 shards | Ready |
| Part 1 parameter distributions/ranges and histograms | Sampling tables, 100 histogram series, coverage tables and four existing figures | Ready |
| Part 2 trained model packaged as `submission/` | Seven frozen files, including `predict.py`, `model.pt` and `requirements.txt` | Complete; all hashes match pre-test selection |
| `Simulator.history`, initialization and `step(batch)` contract | History 2; audited real-weight standalone bundles, masks, missing trajectories and mixed batches | Checked |
| Neural inference, own-generator training, no physics engine or motion state | Runtime source, training manifests and isolated import/call-independence checks | Checked |
| One GPU within 24 GB and mean step below 1 s for batch 256 | TITAN V; selected model means 0.030089 / 0.033859 s, allocator peak reserved 26 MiB, largest process-memory sample 404 MiB | Checked on measured allocation |
| Runtime dependencies listed | `submission/requirements.txt`: NumPy and PyTorch; tested NumPy 1.26.4 and PyTorch 2.7.1+cu126 | Complete |
| Part 2 report, at most 4 pages | English Markdown draft in `reports/part2/report.md`, about 1,400 words with two figures | Draft complete; final layout/page count pending |
| Model/features/history choice and training explanation in Part 2 report | Report sections 1–2 describe the pose MLP, history 2, particle loss, training and selected step 26,000 | Covered |
| Own-test E1 and ER in Part 2 report | Section 3: verified E1 0.3214523522, ER 12.19372345%, 20,000 windows and 5,000 rollouts | Covered |
| Rollout error against time in Part 2 report | Section 3, Figure 1; PNG and vector PDF, underlying CSV/arrays retained | Covered |

The particle-network pipeline in the assignment overview is a suggested starting point. Part 2 explicitly allows changing or replacing that representation. The report must accurately explain the implemented object-pose MLP, geometry features, particle loss/metrics and attachment correction; it must not describe an unimplemented particle message-passing network.

## Evidence and remaining work

- Part 1 source metadata and histogram records agree. All four figure links in its draft resolve. The Markdown draft has about 2,068 whitespace-separated words plus tables, formulas and figures; a three-page layout has not been verified.
- Part 2 selection, final-result and figure hashes agree. All 30,000 training log records and the final test error arrays are available. No additional dataset generation or training is required for the required report content.
- The own-test result is distinct from the hidden grader's E1 thresholds and ER ranking. Include limitations: accumulating rollout error and frequent floor penetration, despite stronger single-step performance.
- Review the English Part 2 Markdown draft, then verify the four-page limit after final layout/export. Equations, validation-versus-test scopes, rounded numbers and image paths were checked against the implementation and saved results; Markdown does not establish a page count.
- Finish the Part 1 report layout within three pages. Part 1 requires only the report: its source code and dataset are not requested for submission.
- Recheck final package/report consistency after layout. Keep frozen weights/settings unchanged while preparing this version.
- The assignment text gives no specific upload filename, archive convention or submission deadline; it points to the course page. Those administrative instructions remain to be checked there. PDF is a practical export format for checking page counts, not an additional format requirement stated in this assignment text.

Supporting records: `reports/part2/final_selection.json`, `reports/part2/final_results.json`, and audited original runs under `outputs/part2_training/cluster_runs/`. These supporting logs/data are not listed as required hand-in items.
