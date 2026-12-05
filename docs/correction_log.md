# Applied documentation corrections and remaining evidence

**Project:** Constraint-aware auditing of fairness gains in tabular-to-graph learning  
**Team:** Group 14 · Mozzarella · Abdulhadi Kirkici and Yash Tiwari  
**Updated:** 9 November 2026, Europe/Berlin

This is the application record for the local review package. The original Work-generated
[proposed correction log](review_history/2026-11-09_initial_correction_log.md),
[initial addendum](review_history/2026-11-09_initial_methods_and_limitations_addendum.md) and supplied
[Work review response](review_history/work_review_response.txt) are preserved as historical inputs.
Those files describe their original review state; this log and the
[integrated addendum](methods_and_limitations_addendum.md) describe subsequent local actions.

## Status and scope

- **Applied locally:** accepted explanatory wording is present in the local documents listed below. It is not
  evidence of publication to GitHub/Zenodo, a new Work verdict, or a training rerun.
- **Verified locally:** the specified file/record comparison was repeated against local artifacts. This does not
  establish remote identity or a fresh independent reproduction of the experiment.
- **Unresolved; disclosed:** the limitation is documented but the absent evidence has not been recovered.

The original 3 November proposal is unchanged. Both source and executed notebooks, the original result ZIP,
the 47 primary output files and the historical Kaggle provenance are preserved byte for byte. Corrections to
historical notebook/caption interpretation are supplied through companion documentation rather than rewriting
the recorded run. No model code, policy, numeric result, raw column or historical dependency pin was changed.

## Issue register

| ID | Action actually taken | Location | Current status and remaining work |
|---|---|---|---|
| C01 | Retained the historical proposal; separated v3 additions from the original plan and dummy outputs | README, design-history notice; addendum, Original plan and executed changes | Applied locally; original proposal is included unchanged in the handoff package |
| C02 | Defined IER as rank-rule violations; separated combined rejection, ratio-of-means aggregation and edge/node denominators | README, Limitations; research design, M6; addendum, Rank-rule violations | Applied locally through companion documentation; historical notebook/captions remain unchanged |
| C03 | Defined method-relative U*, floor and actual shortfalls; reported 6/15 German and 1/15 Credit relaxations | README, Limitations; research design, M11; seven-case addendum table | Applied locally; counts and maximum deficits verified from stored primary selections |
| C04 | Explained strict S6 feasibility conditioning and test-oracle floor/possible negative regret | Research design, M11 and v3 additions; addendum, Descriptive uncertainty | Applied locally through companion documentation; no policy changes |
| C05 | Qualified deployment as inductive refitting of transductively selected recipes; stated reference/query cap scope | README; research design, M12 and exact policy; addendum, Inductive refitting | Applied locally; no new inductive recipe search claimed |
| C06 | Separated held-out features, group-aware transduction and test-outcome use | README, Limitations; research design, M5/M7; addendum, Held-out features and group categories | Applied locally; no group-unavailable training experiment claimed |
| C07 | Stated row-mean backbone, CFA approximation/regularizer and edge-count-only control scope | README, Limitations; research design, M7/M10; addendum, CFA-GCN and graph-model scope | Applied locally; no full FCLCA reproduction or causal mechanism claim |
| C08 | Preserved Credit/German group distinctions and recipe-portability interpretation | README, Data; research design, Comparability/M12; addendum, Held-out features and group categories | Applied locally; no common sex-fairness replication claim |
| C09 | Clarified descriptive overlapping-split uncertainty, conditional bootstrap, mean-utility persistence and negative RQ4 | README, Results/Limitations; research design, M8/M12; addendum, Descriptive uncertainty | Applied locally; original interval values preserved |
| C10 | Disclosed missing edge-rank samples and person-level predictions, and limits of aggregate-only reconstruction | Reproducibility, Archive limitations; README, Limitations; addendum, Missing archived samples | Unresolved; disclosure applied. No historical exports recovered, no replacement predictions generated |
| C11 | Added incomplete-lock comments without inventing historical versions | requirements.txt; reproducibility, Reported run; README, How to run | Unresolved; disclosure applied. No clean install or full rerun performed |
| C12 | Bounded 828 assertions and sequential-execution evidence; distinguished aggregate checks from prediction identity | README, Results; reproducibility, Checks on the reported outputs | Applied locally; Table S4 unchanged |
| C13 | Attributed historical public-access records; disclosed unsuccessful current retrieval and unpublished local edits | README, Provenance/Citation; reproducibility, Reported run; local verification JSON | Unresolved; disclosure applied. No current public file/version/availability verification or publication |
| C14 | Inspected and ran repository verifier; compared separate output-free source with executed notebook, file hashes and normalized ordered-code hash | README, Provenance; reproducibility, Reported run; local verification JSON | Verified locally; all 33 ordered code cells match. Public source/version equality is unverified |
| C15 | Verified all historical checksums and local archive/tree byte identity; distinguished remote archives | Reproducibility, Checks; local verification JSON | Verified locally for 47 output files and 51 historical checksummed assets; independently downloaded public archive identity remains unresolved |
| C16 | Qualified local/Kaggle comparison as author-reported and kept its figures separate | README, Results/Limitations; reproducibility, Author-reported comparison; research design, Limitations | Unresolved; attribution applied. Existing local results were not independently numerically compared in these checks |
| C17 | Inspected input-hash/subset assertions and supplied manifests; checked explicit Credit ID count/hash; disclosed unenforced source hashes | README, How to run; reproducibility, Input identity; local verification JSON | Partially verified locally: 5,000 IDs match the recorded SHA-256. Fresh source-byte identity, person split exports and clean rerun remain unresolved |
| C18 | Applied accepted wording and prepared a complete local review package with preserved notebook/results/proposal | README, Review status; addendum, Readiness; handoff README and package checksums | Corrected-package Work review supplied by the user: no new technical blocker, verdict unchanged. Actual share URL recorded and handoff repackaged; public publication/access remain unverified |
| V01 | Recomputed floor/reference/shortfall arithmetic and checked all seven relaxed selections | Primary selections.csv; local verification JSON | Verified locally using existing records only; no model fit |

## Applied wording and numerical evidence

The exact current explanatory text is in [README](../README.md),
[research design](research_design.md), [reproducibility notes](reproducibility.md),
[requirements comments](../requirements.txt), and the [methods addendum](methods_and_limitations_addendum.md).
These are the corrected local targets, not instructions awaiting insertion. The initial log retains the exact
original proposals for traceability; its statements about missing review attachments are historical and do not
override the new local checks.

The primary 2 pp audit floor relaxes in 6/15 German and 1/15 Credit choices. Maximum deficits below that
already reduced floor are 8.595238 pp (German seed59/GCN-EO) and 3.467357 pp (Credit seed37/CFA-GCN),
equivalent to losses of 10.595238 and 5.467357 pp relative to each method's own U*. All seven records and
their arithmetic were checked from stored selections; no selector was changed. Credit/full/k15 Table 5
records IER=0.217 and retained_share=0.742, which are different rank-only and combined-retention quantities.

S6 feasible counts in the stored table are German SP=4/5, EO=2/5, CFA=3/5 and Credit SP=5/5, EO=5/5,
CFA=4/5. Companion text states this conditioning and does not replace the original relaxed-policy results.

## Verification and outstanding actions

The [local verification record](../provenance/documentation_review_2026-11-09.json) documents the actual
script, file/record checks and public retrieval limitations. `scripts/07_verify_repository.py` was inspected
and run; its public-access fields simply report historical JSON flags. It performs no live network check.
The public GitHub/Zenodo/Kaggle retrieval attempts did not obtain usable counterpart contents. A network
failure in this environment does not prove a broken public link.

The assembled handoff package carries its own inventory, checksums and packaging report. No new model
training, data download, missing historical export recovery, dependency installation or numerical verification
of the separate local/Kaggle comparison was performed. The original Kaggle provenance was not rewritten to
imply those actions.

The user supplied the [corrected-package Work review](review_history/corrected_package_work_review_2026-11-09.md), which retains READY WITH MINOR ISSUES and reports no new technical blocker. The actual conversation URL is https://chatgpt.com/share/6af21979-6eb8-83eb-ad46-29c327cf3d27 . The reviewed 101-file snapshot is identified by SHA-256 8ff6ecb3e8d32e0752f0d212b6c3652dd46223e3f016f42c36bc3ad23c517fba; the response, real link and administrative status updates are added in the final handoff. Experimental files are unchanged. Public contents/version identity and public access to the shared conversation remain unverified in this environment. Any public documentation update requires a separately attributable publication/version; this local supplement does not claim to modify the immutable v0.3.0 Zenodo archive.

The supplied verdict remains **READY WITH MINOR ISSUES** for manuscript drafting. This application record
does not upgrade it, certify novelty, establish clean-environment reproduction, or approve an unwritten
manuscript for journal publication.
