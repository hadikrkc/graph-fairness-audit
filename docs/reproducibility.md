# Reproducibility and provenance

## Reported run

| Item | Value |
|---|---|
| Source notebook | `notebooks/p10_graph_fairness_audit.ipynb` |
| Source SHA-256 | `0d46f3a274fc9d1d46f5a31e68ea7b65e811e0e47f61cb27b4d8d7ed07adbffa` |
| Configuration revision | `v3_rq_controls_2026-11-04` (`results/kaggle_v3/config.json`) |
| Platform | Kaggle, CPU, Linux x86-64 |
| Environment | Python 3.13.18, NumPy 2.1.3, pandas 2.3.3, scikit-learn 1.6.1, PyTorch 2.11.0+cpu (`results/kaggle_v3/environment.json`) |
| Date | 4 November 2026 |
| Downloaded executed notebook | `notebooks/executed/p10_graph_fairness_audit.kaggle.ipynb` |
| Executed file SHA-256 | `2db06f72b0b6b4e7beeded68275991117b4413b24bd30021aad3085cb3730cf0` |
| Code-cell SHA-256 (both notebooks) | `4314ad924f2ef46db746b9f7064324944480dff79f3f0be740e565eb629313f5` |
| Recorded compute runtime | 44.0 minutes; Papermill total 2,658.47 seconds |

The environment record lists the core packages only; SciPy, Matplotlib, joblib and threadpoolctl versions were not
recorded and are left unpinned in `requirements.txt`.
Several data/execution dependencies are also unpinned. Missing historical versions have not been inferred;
a new environment capture would document its own run, not recover the historical environment. Fresh installation
and clean-environment training reproduction remain unverified by the supplied Work review and the 9 November checks.

The downloaded executed notebook has been compared with the source: all 33 ordered code cells
match exactly, execution counts run from 1 to 33 and there are no error outputs. Its environment log,
run counts and displayed key findings match the bundled primary result package. The whole-file
hashes differ because outputs/metadata differ; the ordered code-cell hashes are identical.
The record is `provenance/kaggle_v3.json`; `provenance/SHA256SUMS` covers both notebooks, that
record, the original ZIP and all 47 primary output files.

The supplied historical provenance reports unauthenticated access on 5 November 2026 (HTTP 200) to
https://www.kaggle.com/code/hadikrkc/p10-graph-fairness-audit and version
https://www.kaggle.com/code/hadikrkc/p10-graph-fairness-audit?scriptVersionId=365706511 .
Earlier 404 responses remain historical records. The Work review did not verify public contents. Retrieval
attempts on 9 November did not establish current GitHub, Zenodo or Kaggle access/contents either; this is not
proof of broken links. Remote code/archive bytes were not compared. The original JSON flags are preserved as
historical author-side records, separate from the newly repeated local source/executed-file comparison.

Run `.venv/bin/python scripts/07_verify_repository.py` to validate the bundled artifacts,
source/execute match, archive byte identity, local Markdown links and package/citation version
consistency. This does not run models or require a private data download.
The script was inspected and executed against the local repository on 9 November; the new
[verification record](../provenance/documentation_review_2026-11-09.json) records its local scope.
Its public-access output fields are read from historical provenance, not a live HTTP check.

## Checks on the reported outputs

- 47 files: 10 PDF figures, 18 CSV tables, 15 raw result files, manifest, configuration, environment record and key
  findings. Every manifest path exists, and the downloaded archive matches the extracted files byte for byte.
  This comparison is between the supplied local archive and local distribution tree, not independently
  obtained GitHub/Zenodo/Kaggle archive bytes. Public archive identity remains unverified.
- All 828 built-in checks passed (`results/kaggle_v3/tables/TableS4_method_verification.csv`): 90 constraint checks,
  240 filter and control-budget checks, 270 symmetry and self-loop checks, 47 inductive-isolation checks,
  180 retraining edge-budget checks and 1 transductive reproduction check.
  These establish the named properties, not independent proof of all leakage control, source-label correctness,
  canonical GCN implementation, CFA/FCLCA equivalence, population inference or cross-environment reproduction.
  The final reproduction assertion compares aggregate EOdds/balanced accuracy, not all person-level predictions.
  Sequential execution counts 1–33 and no recorded errors support completion, not a fresh training reproduction.
- Raw records: 1,080 main graph fits, 720 random-control fits, 70 tabular-model records, 80 ablation fits,
  1,280 fixed-model interventions, 210 deployment fits and 2,100 edge-deletion evaluations. No experiment key is
  duplicated, and all performance and gap metrics are finite and within 0–100.
- Selector decisions at all five utility budgets were re-derived from the stored validation metrics.

## Archive limitations and input identity

The primary archive does not persist the Figure 5 edge-rank samples or Table 10 bootstrap person-level
predictions. The exact ECDF and bootstrap intervals cannot be independently recomputed from the raw CSVs
alone; reconstructing stored metric summaries is narrower than person-level metric verification. Recommended
future exports include plotted edge endpoints/ranks/group flags, person IDs/split membership, outcome/group
definitions, model/recipe/protocol identifiers, probabilities/threshold, and bootstrap seed/resampling settings.
These records have not been recovered. Reconstruction from another run must have separate provenance and
must not silently replace the historical Kaggle evidence. Graph rebuilding need not train models; missing
historical probabilities require existing saved predictions/checkpoints or a separately identified refit.

The source notebook records input SHA-256 values, subset/split seeds and an asserted Credit subset-ID hash.
The explicit Credit IDs in `data/manifests/credit_default_subset_ids.txt` match that recorded hash. The subset
IDs and manifest exist in this local repository; person split-ID exports are not included. `fetch()` records
input hashes without enforcing equality to pinned historical source hashes. Compare a future run's input
bytes with Table S1 before claiming identical inputs. Current public input bytes and clean-install execution
were not checked on 9 November.

See the [methods and limitations addendum](methods_and_limitations_addendum.md) and
[correction log](correction_log.md) for implementation definitions, utility-floor shortfalls and applied
documentation changes. The original executed/source notebooks, original result ZIP and 47 output files are
preserved; historical cell markdown and figure captions are read with the companion clarifications.

## Author-reported local-environment comparison — independently unverified

This section preserves the authors' documented local execution and numerical comparison. The supplied Work
review did not inspect those local outputs or recalculate the comparisons, and the documentation checks on
9 November did not repeat them. The statistics and local run counts below remain author-reported, rather
than independently reproduced in these reviews, and are not pooled with primary Kaggle results.

The same notebook and configuration were also executed locally (macOS, ARM64; Python 3.14.8, NumPy 2.5.4,
pandas 3.1.0, scikit-learn 1.9.1, PyTorch 2.14.1). Source-data checksums, screened associated fields and the edge
counts of all graph records are identical in both runs. Numerical results are not bitwise identical:

| Comparison | Agreement |
|---|---|
| Matched main-grid runs with absolute EOdds difference below 0.01 pp | 79.6% (mean absolute difference 0.26 pp, maximum 9.81 pp) |
| Pearson correlation of recipe-level mean gains, per dataset and fair method | 0.96–1.00 |
| Agreement of recipe-level mean-gain signs | 96–100% |
| Same graph recipe selected, per dataset and selector | 60–93% |

Differences are more frequent in Credit (32% of its runs differ by at least 0.01 pp, against 9% in German) but
larger in German (95th percentile 2.6 pp against 1.3 pp), whose test groups are small enough for a few changed
predictions to move the equalised-odds gap by several points. Because selectors pick different recipes in some
splits, the local run has 204 deployment fits and 2,040 edge-deletion evaluations instead of 210 and 2,100. The
German ordering of the RQ4 selectors differs between the two environments. RQ4 is therefore
reported as a negative or unstable result, with environment sensitivity stated as a limitation;
the audit selector is not described as generally superior.

Only the Kaggle v3 outputs in `results/kaggle_v3/` are reported. The local run serves as this comparison only.
