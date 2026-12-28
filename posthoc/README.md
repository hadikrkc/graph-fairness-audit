# Post hoc analysis of the v0.4.0 experiments

All inputs are aggregate exports in [results/kaggle_v4](../results/kaggle_v4).
The six files are listed in SHA256SUMS alongside the 19 derived CSVs, four
figures, table extract, scripts and environment pins. No external data or
model training are required after installing the dependencies.

## Reproduce from the repository root

Use a separate environment for analysis. The tested interpreter was Python 3.14.11.
Run with assertions enabled.

```sh
python -m venv .venv-posthoc
. .venv-posthoc/bin/activate
python -m pip install -r posthoc/requirements.txt
shasum -a 256 -c posthoc/SHA256SUMS
python posthoc/verify.py
python posthoc/check_revision.py
python posthoc/audit.py --output /tmp/reproduced-posthoc
for file in posthoc/derived/*.csv; do
    cmp "$file" "/tmp/reproduced-posthoc/$(basename "$file")" || exit 1
done
```

Choose an empty output directory. Without --output, audit.py rewrites posthoc/derived.
Both checkers read the bundled derived directory. verify.py recomputes rates,
paired counts and intervals, then repeats the simulation and shuffles with
seed 20261225 as a numerical check. check_revision.py compares independently
calculated values to the S15–S17 table rows in S15_S17_rows.tex. The extract
contains the tabular rows only. Document layout checks require the separate
manuscript source and are outside this software distribution.

The pinned environment and an additional test with NumPy 2.5.3 and pandas 3.0.5
produced identical CSVs. The validation plot had different PDF bytes with matching
pixels at 180 dpi. Check hashes against distributed files before regeneration.

## Reading the outputs

Differences are in percentage points, group 0 minus group 1. The favourable class is no default.
signed_test.csv contains one row per available test point with group denominators and rates.
signed_means.csv aggregates available splits, including sign counts. Missing selected cutoffs
are never imputed. paired_cutoffs.csv uses the intersection of available splits.
full_vs_mlp_eo.csv reports BA difference (graph minus MLP-EO) and gap gain (MLP-EO minus graph).
utility_wins.csv counts strictly higher BA than the named tabular method in the original grid.
reference_rows.csv contains the 320 fixed points, equal-rate simulation means, percentiles and
Monte Carlo standard errors. reference_summary.csv gives the four panels in S12.
intervals.csv gives 162 recipe means and two half-widths. shuffle_summary.csv includes both
the raw number of exceedances and the adjusted tail fraction. The seed resets in each panel.
The label legit in the source files denotes screened distances. Figure 7 uses all three recipes.
The archived S10 CSV is distinct from typeset Supplement Table S10.

These computations condition on historical outputs. They neither refit models nor address
missing individual predictions, external replication or the validity of dependence assumptions.

## Direction and ranking checks
direction_pairs.csv and direction_summary.csv give the 91 jointly observed comparisons
behind Figure 7 and S15, including five subset pairs with model-specific selected cutoffs.
favourable_rates.csv and union_example.csv give the marginal and equal-rate calculations.
recipe_rank_pairs.csv and recipe_ranks.csv compare test-gain ranks across splits (S16).
validation_ranks.csv compares validation and test rankings within splits (S17).
S16 ranks the paired gains in percentage points after rounding each difference to
10 decimal places. Ties receive average ranks. This rule is confined to S16. S17
uses the original validation and test scores. No model or decision rule changes.


## Cohort comparisons
sp_gain_intervals.csv gives 12 five-split paired mean gain estimates, checked against
archived Table S9. sp_cohort_summary.csv gives the signed TPR starting values, shifts
and mean absolute marginal gaps. Each cohort contributes 30 fixed-cutoff comparisons.
rank_ranges.csv summarises 35 correlations including matched sets of 16 candidates for
both cohorts. S17 gives empirical ranges, which have no confidence-interval meaning.
The four PDFs from audit.py are the revised displays for Figures 4, 6, 7 and S1.
Figure 4 uses selections.csv for the 30 constraint audit choices. Figure 6 uses only
splits available for both models at both cutoffs. The original model fits are unchanged.
