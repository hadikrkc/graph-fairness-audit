# Constraint-aware auditing of fairness gains in tabular-to-graph learning

Additional analyses (v0.5.0) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25757682.svg)](https://doi.org/10.5281/zenodo.25757682)

Original experiments (v0.4.0) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24869155.svg)](https://doi.org/10.5281/zenodo.24869155)

Group 14 · Mozzarella · Abdulhadi Kirkici and Yash Tiwari. Target journal: **AI and Ethics (Springer)**.

This study audits fairness evidence when credit tables are converted into engineered similarity graphs.
The contribution is a declared edge-admissibility audit and a controlled evaluation of graph-construction,
selection and deployment choices. It is not a new state-of-the-art fair-GNN architecture, a causal fairness
analysis, a legal compliance assessment or journal acceptance.

## v0.5.0: Additional analyses of the archived run

The [post hoc analysis](posthoc/README.md) uses six aggregate exports from v0.4.0 to
reconstruct 19 derived tables and four figures. It includes a cross-version fix for
tied recipe gains. The v0.4.0 DOI above identifies the original experiments only.
For the additional analyses, cite [v0.5.0 on Zenodo](https://doi.org/10.5281/zenodo.25757682).
The [GitHub release](https://github.com/hadikrkc/graph-fairness-audit/releases/tag/v0.5.0)
includes a full code and results ZIP with its checksum. All 196 files in the Zenodo
archive match the tagged repository. See the [verification record](provenance/v5_publication_verification.json)
for both downloads and the three checksum manifests.
No fitted results or operating points have changed.

## v0.4.0: Credit cohort and operating-point robustness

The [v4 source notebook](notebooks/v4/Group14_Credit_Graph_Fairness_Audit_v4.ipynb) retains the original
five-question audit and adds targeted checks requested in the [feedback conversation](https://chatgpt.com/share/6b117e37-76a0-83ed-862b-de9b05ae613a):

- compare the released 5,000-person Credit subset with the full 30,000-person cohort on three declared k=15 recipes;
- evaluate each recipe transductively and through training-reference-only inductive refitting;
- compare fixed 0.5 cutoffs with validation-selected cutoffs under a common validation balanced-accuracy floor;
- add MLP-EO, using the same EO penalty and MLP backbone, as a fairness-aware tabular reference;
- export group-by-outcome support and confusion counts on validation and test, and paired utility/fairness comparisons.

The full v4 run is the source for the fitted results. The prior v0.3.0 results are preserved separately and
are not pooled with v4 or used to fill missing v4 experiments. The 1,200-person smoke cohort is a reduced
execution check only; smoke results are not manuscript evidence. Full and subset cohorts overlap and use
separately fitted splits/models, so their comparison is a descriptive within-source sensitivity analysis.

The original proposal targeted Knowledge-Based Systems. The later feedback recommends AI and Ethics;
the change of target does not rewrite the historical proposal or make the study a reproduction of Li et al.'s
complete FCLCA model. The anchor paper remains Li, Cheng, Zhang & Zhang (2024), Knowledge-Based Systems
305, 112635, [doi:10.1016/j.knosys.2024.112635](https://doi.org/10.1016/j.knosys.2024.112635).

## Research questions

| RQ | Question |
|---|---|
| RQ1 · Construction dependence | When credit records are converted into kNN similarity graphs, how much do the **sign and magnitude** of the equalized-odds gains of fairness-aware GCNs (relative to an otherwise identical GCN) vary across graph families, neighbourhood sizes and attribute spaces, and do the graph models keep any utility advantage over tabular models? |
| RQ2 · Recoverable audit-group information | With the group-defining field excluded from predictive inputs, how does held-out audit-group predictability vary between **node inputs and propagated features**, and how do group error gaps change under crossed removal of associated fields from predictive inputs, graph distances, or both? |
| RQ3 · Edge-admissibility audit | Can declared admissibility constraints (screened-space neighbour rank, distance ceiling, degree cap) identify edges unsupported by the declared non-sensitive feature-space rules? Do models trained or evaluated on admissible edges change group error gaps differently from **matched random edge removal**? |
| RQ4 · Validation-locked graph selection | Under the method-relative validation utility budget, with audit-selector relaxations explicitly reported, how do the three existing selectors compare in held-out utility and group error gaps? |
| RQ5 · Persistence of fairness claims | Which fairness gains, measured against both a plain GCN and a graph-free MLP, persist under **inference on new applicants (inductive)**, edge deletion without retraining, and portability of a source-selected graph recipe to a **second dataset** with separately fitted models? |

The original audit grid and methods are detailed in [research design](docs/research_design.md).
The [v4 protocol and reproducibility notes](docs/v4_experiments.md) describe the added analyses,
recorded environment, artifact identities and interpretation limits.

## Code and recorded results

| Artifact | Location |
|---|---|
| v4 output-free source | `notebooks/v4/Group14_Credit_Graph_Fairness_Audit_v4.ipynb` |
| Executed full v4 Kaggle notebook | `notebooks/executed/Group14_Credit_Graph_Fairness_Audit_v4.kaggle.ipynb` |
| Full v4 results | `results/kaggle_v4/` |
| Original full v4 output ZIP | `results/p10_results_v4.zip` |
| v4 execution/provenance and independent archive checks | `provenance/kaggle_v4.json`, `provenance/v4_result_verification.json`, `provenance/SHA256SUMS-v4` |
| Original v3 source and executed notebook | `notebooks/p10_graph_fairness_audit.ipynb`, `notebooks/executed/p10_graph_fairness_audit.kaggle.ipynb` |
| Original v3 results and provenance | `results/kaggle_v3/`, `results/p10_results.zip`, `provenance/kaggle_v3.json`, `provenance/SHA256SUMS` |

v4 produces **12 PDF figures and 21 CSV tables**, with raw results, a manifest, configuration, environment
record and key findings. Figures 1–10 and the original tables cover RQ1–RQ5. Figures 11–12 and Tables S8–S10
cover Credit cohort/threshold sensitivity, paired comparisons, and group support/error counts.
All numerical interpretation should refer to the recorded full run's `key_findings.md` and CSVs.

The full run completed on 3 December 2026 in approximately 2 h 53 min. All 34 code cells completed
without recorded errors and match the supplied source. The Kaggle version is private; the executed
notebook and complete results are included here for public inspection. Local verification on
5 December passed the 828 built-in assertions, six repository tests and independent group-count/summary
reconstruction; see [release checks](provenance/v4_release_checks.json).

## Re-run or inspect

On Kaggle, import the v4 source, select CPU/no accelerator, enable Internet, leave `P10_QUICK` unset,
and use **Save & Run All**. Download `p10_results_v4.zip` from the saved version's Output tab, plus the
executed notebook. The code uses CPU PyTorch operations; selecting a GPU does not convert it to GPU training.
`P10_JOBS` controls original-audit worker count (default two); added large-cohort fits are processed serially
to limit memory. Runtime depends on hardware and early stopping. The full source downloads UCI CSV exports;
if offline, attach those CSVs and use the notebook's declared input fallback.

For a reduced check, set `P10_QUICK=1` before the first code cell. It uses two seeds, reduced epochs/grid,
and an additional 1,200-person cohort instead of the full 30,000. It writes `p10_results_v4_smoke.zip`.
Do not rename that archive or present it as a full run.

For local work on compatible Linux/CPU, use the Python version in the v4 environment record and `requirements-v4.txt`. Those pins
cover the recorded scientific packages, not a complete historical container or clean-install certification.
The original `requirements.txt` and `.python-version` describe the retained v3 reference environment.
With dependencies available, inspect without retraining:

```bash
python scripts/09_verify_v4_source.py
python scripts/08_verify_v4_results.py results/p10_results_v4.zip --expected-mode full
python scripts/07_verify_repository.py    # retained v3 archive/source checks
python -m unittest discover -s tests -v
```

The v4 result verifier checks archive/manifest coverage, built-in assertions, expected experiment keys/counts,
metric bounds, threshold feasibility and paired arithmetic. It independently reconstructs validation/test
accuracy, balanced accuracy and group-gap metrics from the exported group confusion counts. It cannot
reconstruct AUC or person-bootstrap intervals from aggregate counts alone. Verification scopes and results
are recorded separately from the historical Kaggle provenance.

## Data and interpretation limits

- Credit Default ([UCI 350](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients),
  [doi:10.24432/C55S3H](https://doi.org/10.24432/C55S3H)) is the primary documented-SEX audit.
  German Credit ([UCI 144](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data),
  [doi:10.24432/C5NC77](https://doi.org/10.24432/C5NC77)) is an A92-versus-other grouping sensitivity analysis,
  not verified female/male membership. Data are downloaded from UCI; raw datasets are not redistributed here.
- Graph edges and constraints are declared modelling choices. IER measures rank-rule violations only;
  combined rejection is a different quantity. Edge-count-matched random controls do not match degree sequence/connectivity.
- The original selectors use method-relative utility floors with flagged automatic relaxation. The additional
  Credit threshold analysis instead uses a common validation floor across the candidate operating-point frontiers,
  with abstention when infeasible. These are different policies. Neither is a guarantee of test utility.
- All cutoffs are selected on validation outcomes/groups and applied unchanged to test. A single shared cutoff
  is used for both groups. There is no test-selected deployable recipe or threshold.
- Main-grid transduction uses held-out features; full diagnostic graph distances also use held-out groups.
  Transductive CFA uses held-out groups in its training losses/views. Inductive CFA uses training-reference
  groups for these mechanisms. Group-free predictive inputs do not mean group-free training.
- The shared backbone uses row-mean propagation. CFA-GCN is an approximation, not complete FCLCA.
  CFA view repair can violate base admissibility. An experiment with these models cannot reproduce or refute
  complete published FCLCA.
- Selected-recipe deployment refits transductively selected recipes using training-only references. The added
  Credit recipes are fixed in the configuration; neither procedure is a fully inductive recipe search.
- Five overlapping splits and conditional bootstrap intervals are descriptive. Cohorts overlap, initialization
  and split variation are not separated, and feasibility-conditioned comparisons can have fewer than five splits.
  Report comparable counts with each threshold comparison. Missing Figure 5 edge samples and original
  Table 10 person-level predictions still limit independent reconstruction of those specific outputs.
- The v3 technical-review verdict applies to its reviewed snapshot. v4 runtime/archive verification is a new
  recorded check; it does not transfer publication approval to new findings or establish journal acceptance.

## Versioning, citation and licence

Code is MIT licensed; see [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).
GitHub releases are archived through the existing Zenodo integration. Merely pushing a commit does not create
a Zenodo version. The [concept DOI](https://doi.org/10.5281/zenodo.23982274) represents the version series;
cite v0.4.0 as [doi:10.5281/zenodo.24869155](https://doi.org/10.5281/zenodo.24869155).
The [GitHub release](https://github.com/hadikrkc/graph-fairness-audit/releases/tag/v0.4.0) includes a complete code/results ZIP.
The downloaded v0.4.0 Zenodo archive contains all 165 tagged files byte-for-byte; both manifests (51 v3 and
66 v4 assets) passed. This [post-publication verification](provenance/v4_publication_verification.json)
was recorded after the tag and is supplied separately from the immutable archived snapshot.
The preserved v0.3.0 archive is [doi:10.5281/zenodo.23982275](https://doi.org/10.5281/zenodo.23982275).

The dated [v3 addendum](docs/methods_and_limitations_addendum.md), [correction log](docs/correction_log.md)
and review history preserve the earlier documentation-review process. Statements about what was unverified
on 9 November remain historical; the v4 provenance records the later checks and exact source/version identities.
