# v4: Credit cohort and operating-point robustness

## Design amendment and evidence scope

The v4 source supplied after the feedback conversation is preserved at
`notebooks/v4/Group14_Credit_Graph_Fairness_Audit_v4.ipynb`. It has 34 code cells. It retains the original
five-RQ audit and adds targeted Credit analyses before the final archive cell. These additions were specified
after inspecting the original results; they are not an independent preregistration. The original proposal and
the archived v0.3.0 results are historical references, not v4 empirical observations.

The target journal is AI and Ethics (Springer), following the feedback. This changes the intended venue from
the original Knowledge-Based Systems proposal; it does not change the identity of the Li et al. anchor paper
or convert CFA-GCN into a complete FCLCA reproduction. No journal acceptance or manuscript publication
approval is implied by execution or artifact verification.

## Retained audit and added Credit comparisons

The retained audit uses German Credit (n=1,000, A92-versus-other grouping sensitivity) and the fixed Credit
Default subset (n=5,000, recorded SEX categories). It covers three distance spaces, three graph families,
k in {5,15,30}, five 60/20/20 person splits and the original graph, tabular, control, selection and deployment
analyses. See [research design](research_design.md) and the notebook for the exact definitions and losses.

The added sensitivity analysis compares the released 5,000-person subset with all 30,000 Credit records.
Each cohort is sorted by ID and independently stratified by outcome and recorded SEX, using seeds
11, 23, 37, 47 and 59. Preprocessing and associated-field screening are fitted within the training partition.
The cohorts overlap and their independently drawn splits need not put an overlapping applicant in the same
partition; this is a descriptive within-source cohort-size/sampling sensitivity, not an independent replication
or an intervention isolating only training size.

The space/family/k policies are fixed. Encoders, associated-field identities, numerical distance ceilings, graph edges and model parameters are fitted separately within each cohort/split. A shared policy therefore does not imply identical screened fields or graph geometry.

Three k=15 recipes are declared in configuration:

| Space | Family | Meaning |
|---|---|---|
| unaware | union | Recorded group field removed from predictive inputs and graph distances |
| unaware | admissible | Same distance space, with the declared rank/distance/degree filters |
| legit | mutual | Group-defining and training-screened associated fields removed from graph distances; mutual kNN |

All added candidates use the training-fitted unaware node inputs (`P["Xb"]`): the group-defining field is excluded, while associated fields remain predictive inputs. Screened/legit in this recipe table describes graph distances, not an additional node-feature deletion.

The graph candidates are GCN, GCN-SP, GCN-EO and approximate CFA-GCN for each recipe. Tabular candidates
are LogReg, MLP, HGB and MLP-EO. MLP-EO uses the MLP backbone and the same fixed EO penalty as GCN-EO;
its training/checkpoint objectives follow the existing EO implementation. HGB uses the same declared
three-candidate, validation-balanced-accuracy search. Tabular predictions are shared across the two protocol
labels within the same cohort/split, since there is no graph operator to refit for those methods.

Each graph recipe is evaluated under transductive fitting and inductive refitting. Inductive reference graphs
contain training records only; held-out receiver rows get reference messages without query-query edges or
feedback to references. These recipes are fixed, not selected by an inductive recipe search. In the retained
RQ5 selector analysis, recipe selection originates in transductive validation before inductive refitting.

## Operating-point selection

Original 0.5-cutoff results remain available. Separately, for each cohort/split/protocol, the added analysis
enumerates the distinct validation-score cutoffs, includes 0.5 and an all-negative endpoint, and computes each
candidate's validation balanced accuracy and equalized-odds gap. Equal scores move together. The common
floor is the strongest candidate's maximum validation balanced accuracy minus 2 percentage points.

For each candidate, feasible cutoffs are ranked by lower validation EOdds, higher validation balanced accuracy,
smaller distance from 0.5, then larger threshold. A candidate with no feasible cutoff abstains in that rule's
selected-threshold row; its 0.5 row is retained. The selected shared threshold is applied unchanged to both
test groups. Test outcomes do not choose the threshold. This is a validation floor, not a guarantee of test
utility or population fairness.

In the recorded exports, `feasible` means that the rule supplies a threshold. It is always true for a
`fixed_0.5` row, even when that row's validation balanced accuracy is below the common floor. The floor is
enforced only for available `validation_selected` thresholds. Accordingly, fixed-rule `n_feasible` counts
must not be interpreted as counts passing the floor; compare their `val_bal_acc` with `val_floor_bal_acc`
when that distinction matters. The verifier reports the count of fixed-threshold rows below the floor.

This common cross-candidate floor differs from the original RQ4 selectors' method-relative floor and flagged
automatic relaxation. The new cutoff procedure does not silently replace the original selector policy.

## Additional exports and interpretation

| Output | Contents |
|---|---|
| Figure 11 | Fixed-0.5 paired EOdds gains over matched GCN on the subset and full Credit cohort |
| Figure 12 | Inductive full-cohort differences against MLP-EO under fixed and selected cutoffs, with matched jointly feasible split coverage |
| Table S8 | Operating-point summaries, thresholds, common validation floors, feasibility, validation/test balanced accuracy and test EOdds |
| Table S9 | Paired fairness/utility differences against matched GCN, MLP, HGB and MLP-EO, with split and comparable counts |
| Table S10 | Validation/test group-by-outcome support, TP/FP/FN/TN and TPR/FPR for feasible operating points |
| credit_cohort_provenance.csv | Cohort sizes and sorted-ID hashes |
| credit_operating_points.csv | One record per cohort/split/protocol/candidate/rule, including abstentions |
| credit_paired_comparisons.csv | Paired candidate/reference differences, including unavailable pairs |

The full design expects 640 additional operating-point rows and 1,440 paired-comparison rows. These counts
include infeasible selected-threshold rows; missing metrics in declared abstentions are not missing fits.
Group-confusion exports have four rows per feasible operating point (two groups, validation and test).
Summaries of selected-threshold differences condition on comparable pairs. Report `n_comparable` with them;
an infeasible pair is not an observed zero/harmful effect. Table S8's mean cutoff is a descriptive across-split
summary, not a final deployable cutoff. Figure 12 uses the same jointly feasible splits in both panels.

Intervals over five overlapping splits are descriptive. Cohorts overlap, training initialization is tied to
split seed, and no new independent population inference is obtained from the full-cohort extension. The
retained Table 10 bootstrap conditions on fitted models. Original Figure 5 edge samples and Table 10
person-level probabilities remain unarchived; exact ECDF/bootstrap reconstruction is still unavailable from
aggregate CSVs. The additional confusion counts do allow independent reconstruction of accuracy, balanced
accuracy and group gaps for their own operating points, but not AUC or person-bootstrap intervals.

## Computation and artifact verification

Use the full Kaggle run, not the smoke run, as manuscript evidence. `P10_QUICK=1` reduces the original grid,
epochs and seeds and replaces the added full cohort with a 1,200-person execution check. That smoke cohort
is drawn from the same source; it is not guaranteed disjoint from the released subset. The smoke-only source
comment describing it as disjoint is not used as a scientific design claim.

The source uses CPU operations, defaults to two original-audit workers and processes the added large-cohort
tasks serially after shutting down the original worker pool. Large-reference nearest-neighbour searches use
bounded row blocks and select the top-k boundary with deterministic ID-aware ties. Preflight synthetic checks
compare that branch with stable full sorting and independently check threshold-frontier arithmetic.

The archive saves 12 PDFs, 21 CSV tables, raw results, a manifest, configuration, core scientific package
versions and key findings. Figures/tables are checked for presence and nonzero size before the ZIP is moved
atomically into `/kaggle/working`. Individual files are held in a temporary directory until packaging; a failed
execution must not be described as a completed archived run merely because earlier cells printed figures.

`scripts/08_verify_v4_results.py` inspects the final ZIP without fitting models. It checks inventory, experiment
counts/keys, declared metric bounds, original Table S4 assertions, common-floor arithmetic, feasibility,
confusion-count identities, independently reconstructed validation/test metrics and paired differences.
`scripts/09_verify_v4_source.py` validates notebook schema and targeted synthetic threshold/KNN properties.
The recorded environment pins cover eight scientific packages and the interpreter, not every transitive
dependency or the full Kaggle image. A recorded successful Kaggle run is distinct from a clean-install rerun.

The exact full-run URL, code/file hashes, observed completion state, environment and verification scopes are
recorded in `provenance/kaggle_v4.json` and `provenance/v4_result_verification.json`. The separate smoke
record has no manuscript-evidence status. v3 files and their original 51-asset checksum inventory remain
unchanged. The later check of the public v0.3.0 Zenodo archive is recorded separately from the historical
November review statements. The verified v0.4.0 release was published on 5 December 2026 at
[GitHub](https://github.com/hadikrkc/graph-fairness-audit/releases/tag/v0.4.0) and
[Zenodo](https://doi.org/10.5281/zenodo.24869155). All 165 files in the downloaded Zenodo archive
match the immutable tag byte-for-byte, and both protected-asset manifests pass. The later
`provenance/v4_publication_verification.json` record is a post-publication supplement, not a file
retroactively inserted into the archived tag.
