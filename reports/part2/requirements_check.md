# Submission readiness review

Reviewed against assignment.md sections 1.8, 2.1 through 2.4 and Grading. The current report describes the frozen H4 interaction model at update 47,500. The original MLP report, figures and records are preserved under archive/mlp/.

## Required deliverables

| Requirement | Available evidence | Status |
|---|---|---|
| Part 1 report, at most 3 pages | reports/part1/report.md, statistics and histogram figures; user also prepared a separate PDF | Supporting content available; final hand-in version/page count must be checked |
| Part 1 implementation, composition/rejection percentages, parameter distributions and histograms | Existing Part 1 draft, metadata/statistics and prior review records | Retain prior review; Part 1 is unchanged by this update |
| Trained model in a submission/ folder with predict.py, weights and requirements.txt | Seven-file H4 bundle now in root submission/; exact frozen and downloaded final-test hashes | Runtime package complete; corrected report PDF still to be added |
| Simulator interface | History 4, batch sizes 1 through 256, masks, scenes with traj=None and ten prediction-feedback checks | Passed isolated CPU/GPU checks |
| Own-generator training and neural inference | Full 90,000-episode training pool, retained training/continuation manifests and weight identity | Checked |
| No physics engine and no cross-call motion state | Isolated bundle imports, interleaved/reordered calls and input-preservation checks | Passed |
| One GPU within 24 GB; batch-256 mean step below 1 second | TITAN V, mixed/four-body means 0.030704/0.034147 seconds; peak reserved 48 MiB, sampled process peak 426 MiB | Passed on measured allocation |
| Runtime requirements listed | Frozen bundle requirements.txt; tested NumPy 1.26.4 and PyTorch 2.7.1+cu126 | Complete |
| Part 2 report of at most 4 pages | Updated English Markdown report.md, approximately 1,400 words, two displayed equations and two figures | Content complete; final layout/page count pending |
| Model and training explanation | Sections 1 and 2: shared encoder/message passing, H4, residual prediction, attachment correction, loss/LR phases, validation selection | Covered and checked against implementation/manifests |
| Own-test E1 and ER computed as in 2.3 | Section 3: E1 0.13276947, ER 7.99563323%, 20,000 windows and 5,000 complete rollouts | Verified from saved errors and frozen-bundle provenance |
| Plot of rollout error against time | Section 3, Figure 1; PNG and vector PDF with underlying CSV/arrays | Complete; figure inspected |

The assignment permits alternatives to its suggested particle-network pipeline. The implemented model passes messages between body embeddings and predicts body poses; particles define training and evaluation errors. The report describes that implementation.

## Evidence and remaining work

- Frozen selection: final_selection_interaction.json. Verified test results: final_results_interaction.json. Both match the original cluster results and the separately frozen H4 bundle. Training uses squared particle distance through update 40,000, then ordinary distance; the selected update is 47,500.
- The new report and figures use H4 test job 1079455 and GPU interface job 1078973. Original MLP records remain in final_selection.json and final_results.json, with the original report/figures archived. These records are retained for provenance and must not be confused with the new hand-in version.
- The report treats validation episodes as development data. H4 selection used validation, and no further selection or tuning followed its final test. Earlier MLP results and comparisons are omitted from the report; complete historical records remain in README and archived evidence.
- E1 is below 1/6 on the own test split. Hidden-grader scores and rollout ranking remain unknown. The report includes floor penetration and accumulated rollout error.
- The supplied combined PDF has four Part 2 body pages and three Part 1 body pages plus a separate cover/contents page. All eight pages were inspected. Remove the separate cover to avoid unmentioned page-limit exemptions, and correct the Part 1 Table 4 omissions/error before final approval.
- Finish the Part 1 corrections recorded in the combined-report review. Section 1.8 requests only its report, not Part 1 source code or data.
- Root submission/ now contains the exact frozen H4 runtime and passed an isolated CPU replay. The old MLP is backed up at outputs/part2_submission/mlp_26000_backup/submission/. Add the report only after correcting the issues in reports/combined_report_submission_review.md.
- Check administrative upload instructions on the course page. The supplied assignment specifies no particular archive name or deadline. PDF is useful for checking page count; the text does not explicitly require that format.
- No additional generation or training is required to finish the current submission. Logs, manifests, source archives and diagnostic arrays support verification but are not listed as required hand-in items.

## Reproduction and provenance

README.md sections 2.1 through 2.3 contain packaging, training, interface and final-test commands. The result audit is scripts/reporting/analyze_final_test_interaction.py. It verified saved errors, sampled windows, grouped metrics, curves, example traces, exact bundle/selection copies, source archive and terminal log. It did not rerun inference or reopen raw test shards; recorded pre/post-test shard hashes match but were not independently rehashed locally.

The local frozen H4 bundle is under outputs/part2_submission/interaction_h4_47500/submission/. Final cluster artifacts are under outputs/part2_training/cluster_runs/final_test_h4_1079455/. Retain these while preparing the final package.
