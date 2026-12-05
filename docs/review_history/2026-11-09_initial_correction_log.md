# Documentation correction log

**Project:** Constraint-aware auditing of fairness gains in tabular-to-graph learning  
**Team:** Group 14 · Mozzarella · Abdulhadi Kirkici and Yash Tiwari  
**Prepared:** 9 November 2026, Europe/Berlin  
**Basis:** The supplied 3 November proposal, executed Kaggle v3 notebook, primary result ZIP, README.md, research_design.md, reproducibility.md, requirements.txt, kaggle_v3.json and the completed technical review.

## Status conventions

This log proposes specific edits to existing submission documents. **None of those edits has been applied by preparing this file.** The two new Markdown documents have been created; the proposal, notebook, primary results, existing documentation and public repository have not been modified. No training was rerun. Numerical values below are observations from already inspected Kaggle records, not replacements for those records.

- **verified:** the specified factual check has been completed within its stated scope. This status is not evidence that wording has been applied to another document.
- **proposed but not applied:** exact wording is supplied, but its insertion/replacement in the named existing target remains outstanding.
- **unresolved:** necessary evidence is absent or has not been independently inspected. Any wording supplied for that entry is itself a proposed disclosure, not an implemented correction.

Evidence verification and correction application are separate. Public repository checks, separate source-notebook equality, external archive identity and the local-environment comparison remain unresolved. A historical author-side flag does not change their independent verification status. Supplied standalone documentation filenames are authoritative here; README repository-relative docs/ and results/ paths have not been independently confirmed.

## Issue register

| ID | Issue | Work required | Current status |
|---|---|---|---|
| C01 | Proposal history and v3 design additions | Documentation | proposed but not applied |
| C02 | Rank-only IER and metric denominators | Documentation | proposed but not applied |
| C03 | Method-relative floors and observed relaxation | Documentation | proposed but not applied |
| C04 | Strict selector ablation and oracle interpretation | Documentation | proposed but not applied |
| C05 | Transductive selection followed by inductive refitting | Documentation | proposed but not applied |
| C06 | Held-out feature/group information | Documentation | proposed but not applied |
| C07 | CFA approximation, backbone and controls | Documentation | proposed but not applied |
| C08 | Group definitions and recipe portability | Documentation | proposed but not applied |
| C09 | Descriptive uncertainty and persistence rule | Documentation | proposed but not applied |
| C10 | Missing edge samples and person predictions | Documentation and additional exports | unresolved |
| C11 | Incomplete historical dependency records | Documentation and artifact verification | unresolved |
| C12 | Scope of built-in checks and execution evidence | Documentation | proposed but not applied |
| C13 | Public resources and publication/version claims | Artifact verification and documentation | unresolved |
| C14 | Separate source-notebook equality | Artifact verification and documentation | unresolved |
| C15 | External archive identity | Artifact verification and documentation | unresolved |
| C16 | Local-environment comparison | Artifact verification and documentation | unresolved |
| C17 | Input bytes, subset IDs and fresh-rerun scope | Artifact verification, documentation and optional exports | unresolved |
| C18 | Readiness and final corrected-package inspection | Documentation and package inspection | proposed but not applied |
| V01 | Primary-budget shortfall values used in C03 | Verification of stored Kaggle records only | verified |

The following paragraphs are exact proposed wording. Quotation formatting is not part of the proposed text. Placement in a future manuscript is advisory because no manuscript was supplied. Existing correct statements should not be duplicated unnecessarily.

## C01 Preserve proposal history and document implemented additions

**Affected documents/sections:** Group14_Mozzarella_Proposal.docx §§5.1 M7/M10, 5.2 and 7.2; README.md after “Research questions”; research_design.md “v3 additions.”

**Operation:** Preserve the proposal unchanged. Add the following notice to README.md and refer to the dated addendum when preparing final methods. Do not replace the original proposal paragraphs with retrospective past-tense methods.

> The proposal dated 3 November 2026 is retained as the historical design reference. Its illustrative outputs are dummy data and are not empirical findings. Executed revision v3_rq_controls_2026-11-04 retains the five research questions and core construction grid, and adds HGB, three random retraining draws per applicable configuration, separately edge-count-matched random controls for each fixed-model filter, direct paired audit-minus-random effects (S5), strict feasible-set selector contrasts (S6), and limited topology-only probes (S7). Table 10 also adds HGB comparisons. These are dated implementation/evaluation additions, not statements that all additions appeared in the original proposal or an independent preregistration. See methods_and_limitations_addendum.md for the distinction between the original plan, implemented changes and remaining limitations.

**Evidence:** Proposal §§5.1/5.2; notebook [6–8], [21], [31].

**Work / rerun:** Documentation only; no training rerun.

**Current status:** proposed but not applied. Proposal preservation is a requirement, not a pending proposal rewrite.

## C02 Define IER as a rank-rule violation rate

**Affected documents/sections:** research_design.md “Planned results,” RQ3/Table 5, and M6/M8 definitions; notebook markdown “Cell 18 · Table 5”; manuscript/Table 5/Figure 5 captions if created.

**Operation:** Add the following definition; retain raw column names and recorded values.

> IER denotes the fraction of candidate union edges for which min(rank_i(j), rank_j(i))/k exceeds 2 in the screened feature space. IER_same and IER_cross apply that rank-rule violation definition within same-group and cross-group edges. These are rank-rule violation rates, not the fraction of edges rejected by all admissibility constraints together. Combined rejection is 1−E_admissible/E_union for an individual graph. The complement of Table 5's retained_share uses its reported ratio of mean edge counts across splits and need not equal the mean per-split rejection fraction. Distance violation uses union edges as denominator; degree violation uses nodes. The legacy label legit means screened and does not certify ethical or legal legitimacy.

**Additional Table 5 caption wording:**

> For Credit/full/k15, the recorded IER is 0.217, while retained_share is 0.742; rank-rule violation is approximately 21.7% and combined rejection under the table's ratio-of-means summary is approximately 25.8%. These are distinct summaries.

**Evidence:** Notebook [5] audit()/build_families(), [17–18]; Table05_RQ3_admissibility_audit_card.csv, row Credit/full/k15.

**Work / rerun:** Documentation only. A new combined-rejection column would require aggregation and a new versioned output, not training, and is not created here.

**Current status:** proposed but not applied; the rank-only implementation is verified from source.

## C03 State method-relative floors and actual shortfalls

**Affected documents/sections:** README.md “Limitations”; research_design.md M11/“Exact retained selection and deployment policy”; Table07_RQ4_validation_locked_selection.csv caption or accompanying text, without changing the CSV.

**Operation:** Add the following paragraph.

> Each dataset/split/fair-method selection uses U*=the best eligible validation balanced accuracy for that method, with the primary floor U*−2 pp. The floor is method-relative; it is not a shared absolute utility standard. The audit selector automatically relaxes this floor when no admissible recipe is feasible. At the primary budget it relaxes in 6/15 German and 1/15 Credit method×split choices. Maximum deficits below the already reduced floor are 8.595238 pp for German (seed 59, GCN-EO) and 3.467357 pp for Credit (seed 37, CFA-GCN), equivalent to 10.595238 pp and 5.467357 pp below their respective U*. Consequently, the policy does not guarantee a hard 2 pp loss bound, and validation feasibility does not guarantee test utility. All seven relaxed cases are listed in methods_and_limitations_addendum.md.

**Evidence:** Notebook [21] select(); selections.csv; Table07_RQ4_validation_locked_selection.csv.

**Work / rerun:** Documentation only. Changing the policy to abstain rather than relax would be a new analysis; its results must not replace the original policy silently. No such analysis is requested or performed here.

**Current status:** proposed but not applied. The numerical observations are verified as specified in V01.

## C04 Explain S6 feasibility conditioning and the retrospective oracle

**Affected documents/sections:** research_design.md M11 and v3 additions/S6; notebook markdown “Cell 25 · Table 8”; future discussion of Tables 8 and S6.

**Operation:** Add the following two paragraphs.

> Original selector comparisons change both the admissible-family restriction and the objective. S6 supplements them with strict-floor comparisons that first restrict the family and then change to the minimax objective. Infeasible method×split cases abstain and are excluded from those conditional contrasts. Feasible split counts are German SP=4/5, EO=2/5, CFA=3/5 and Credit SP=5/5, EO=5/5, CFA=4/5. These small conditional samples do not establish a general effect of either component. S6 does not replace the original policies with automatic relaxation.

> Table 8's oracle uses test labels only as a retrospective yardstick. Its floor is recomputed from test balanced accuracy, whereas actual recipes were selected using validation metrics. The feasible decision sets need not coincide; reported EOdds regret can be negative when the selected recipe does not meet the oracle's test-utility floor. It is not a deployable selector or a guarantee of regret on an identical feasible set.

**Evidence:** Notebook [21] controlled_selector_contrasts(), [25]; selector_controlled_contrasts.csv; TableS6_RQ4_controlled_selector_ablation.csv; Table08_RQ4_selection_stability_and_regret.csv.

**Work / rerun:** Documentation only; no training rerun.

**Current status:** proposed but not applied.

## C05 Qualify inductive evaluation

**Affected documents/sections:** README.md opening description and “Limitations”; research_design.md M12; notebook markdown “Cell 26” and “Cell 27”; Figure 9 caption.

**Operation:** Add this wording wherever inductive evaluation is summarized.

> The deployment analysis evaluates inductive refitting of recipes selected using transductive validation. Models are refit on training-only reference graphs, with training-fitted preprocessing/screening and validation-driven early stopping. Query rows receive reference messages without feedback to references or query-query edges. The recipe search itself was not rerun under an independently inductive protocol, so these results do not identify optimal inductively selected recipes. The degree cap covers the undirected reference graph; queries have at most k attachments each, without a total incidence/capacity cap across all queries at reference nodes.

**Evidence:** Notebook [5] inductive_graph()/compose(), [21], [26–27].

**Work / rerun:** Documentation only for existing scope. A new claim about fully inductive recipe selection requires a separately specified search/evaluation and model refitting; no such rerun is performed or authorized by this log.

**Current status:** proposed but not applied.

## C06 Disclose held-out features and group categories

**Affected documents/sections:** README.md “Limitations”; research_design.md M5/M7 and limitations; manuscript transductive/inductive protocol description.

**Operation:** Add the following paragraph.

> Main-grid graphs use held-out features under the declared transductive protocol. The full diagnostic space also uses held-out audit-group categories in graph distances. Transductive CFA uses group categories from all cohort records, including held-out persons, in augmentation and adversarial losses; inductive CFA restricts those mechanisms to training references. Excluding the group-defining field from predictive inputs therefore does not make training group-free. SP/EO training objectives use training outcomes/groups, with validation outcomes/groups used for checkpoint selection. No direct use of test outcomes to optimize these objectives or select deployable recipes was found in the inspected source. Feature-only transduction and group-aware transduction must be reported separately.

**Evidence:** Notebook [4–7], especially fit()/counterfactual_views(), and [26].

**Work / rerun:** Documentation only for the existing assumptions. Experiments requiring test groups to be unavailable during transductive CFA training would require refitting and separate provenance.

**Current status:** proposed but not applied.

## C07 State approximation and control scope

**Affected documents/sections:** README.md “Limitations”; research_design.md M7/M10; model and intervention methods; Table S5 caption/discussion.

**Operation:** Retain the existing approximation warning and supplement it with this wording.

> The GCN-style backbone uses D^-1(A+I) row-mean propagation rather than canonical symmetric GCN normalization. CFA-GCN is a mechanism-inspired approximation with fixed group-conditioned repaired views, sampled-node InfoNCE, a linear discriminator, discriminator-weight norm regularization and encoder confusion. OPT and exact published optimization are omitted or differ; the weight-norm term is not the full published input-gradient penalty. This experiment neither reproduces nor refutes complete FCLCA. CFA view repair may introduce edges outside base admissibility. Matched-random controls match edge count, not full degree sequence or connectivity; their contrasts describe the tested filtering/training pipeline beyond density removal, not a uniquely fairness-related causal mechanism.

**Evidence:** Notebook [5–7], [19–20], [31]; TableS5_RQ3_paired_audit_controls.csv.

**Work / rerun:** Documentation only. Complete FCLCA reproduction or stronger mechanism-isolating controls would be additional experiments, not documentation corrections.

**Current status:** proposed but not applied.

## C08 Retain group definitions and distinguish portability from replication

**Affected documents/sections:** README.md “Data”/RQ5; research_design.md “Comparability”/M12; Table09_RQ5_cross_dataset_agreement.csv discussion.

**Operation:** Use the following statement alongside cross-dataset conclusions.

> Credit is the primary audit of documented SEX categories. German uses Attribute9=A92 versus all other codes solely as a grouping sensitivity analysis; it is not verified female/male membership. Table 9 chooses the eligible recipe with the greatest mean source-validation gain over matched GCN without a utility floor, then reads results from separately fitted destination models without destination recipe reselection. No weights or edges are transferred. This tests recipe portability across different group definitions and is not independent replication of a common sex-fairness effect or evidence of causal/legal fairness.

**Evidence:** Notebook [3], [29]; TableS2_cohorts_group_support.csv; Table09_RQ5_cross_dataset_agreement.csv.

**Work / rerun:** Documentation only; no training rerun.

**Current status:** proposed but not applied. Much of this boundary is already present; the proposal is to preserve it consistently in the final package and manuscript.

## C09 Describe uncertainty without inferential overstatement

**Affected documents/sections:** README.md “Results”/“Limitations”; research_design.md M8/M12 and limitations; all interval/persistence captions.

**Operation:** Add or consistently use the following wording.

> Intervals over the five overlapping person-level splits are descriptive, not independent-replication intervals or confirmatory population inference. Random draws and, where applicable, configuration/method results are averaged within split before intervals; they are not independent additional subjects. One initialization is associated with each split seed, so optimization and sampling variation are not separated. The primary-split bootstrap resamples within outcome×group cells conditional on trained models and does not include full model-refitting or recipe-selection uncertainty. Persistence is a descriptive interval rule. The MLP/HGB criterion additionally permits at most 1 pp loss in mean balanced accuracy, not a utility guarantee per split or applicant. Failure to pass that rule does not demonstrate a zero or harmful population effect. Marginal eta-squared summaries are descriptive effects on metric levels, not causal attribution or a variance decomposition specifically of fairness gains.

**Additional RQ4 wording:**

> The primary Kaggle results do not establish general superiority of the audit selector. RQ4 is answered as a negative or unstable result. The separately documented local-environment comparison is not independent evidence verified by this review.

**Evidence:** Notebook [1], [12], [19–25], [30–31]; Table10_RQ5_persistence_matrix.csv; TableS6_RQ4_controlled_selector_ablation.csv.

**Work / rerun:** Documentation only for exploratory claims. Stronger population or confirmatory claims require a redesigned independent evaluation, not reinterpretation of these intervals.

**Current status:** proposed but not applied.

## C10 Disclose missing archived edge samples and predictions

**Affected documents/sections:** reproducibility.md “Checks on the reported outputs”; README.md results/provenance; manuscript reproducibility limitations.

**Operation:** Add the following paragraph.

> The supplied primary archive does not include the edge-rank sample records used by Figure 5 or person-level prediction records used by Table 10's bootstrap. The exact ECDF and bootstrap intervals cannot be independently recomputed from the archived raw CSVs alone. Stored aggregate metrics support summary reconstruction, which is not independent person-level metric verification. Additional exports are recommended but have not been supplied or verified: plotted edge endpoints/ranks/group flags; person IDs and split membership; outcomes/groups; model/recipe/protocol identifiers; probabilities/threshold; and the bootstrap seed/resampling specification. Any reconstruction from another environment/run must retain separate provenance and must not silently replace the historical Kaggle evidence.

**Evidence:** Notebook [8] EDGES, [17], [26] PREDS, [30] boot_gain(); inspected ZIP inventory.

**Work / rerun:** Documentation and additional exports. Existing session exports would not require retraining. Edge-rank reconstruction needs data/preprocessing/graph rebuilding only. Missing historical probabilities require saved predictions/checkpoints or a separately identified inference/refitting exercise. No additional exports or training were performed here.

**Current status:** unresolved; the archive omission is confirmed, but the requested recoverable records have not been obtained. Proposed disclosure is not applied.

## C11 Preserve uncertainty about historical dependencies

**Affected documents/sections:** requirements.txt header comments; reproducibility.md “Reported run”; README.md local execution instructions.

**Exact proposed requirements.txt comment addition:**

> Historical environment coverage is incomplete. The Kaggle record does not identify SciPy, Matplotlib, joblib or threadpoolctl versions. Unpinned dependencies must not be interpreted as known historical versions. No clean-install reproduction has been verified by the independent review; future environment captures describe their own runs.

When applied to requirements.txt, prefix each line with `# `; do not add invented version pins.

**Exact proposed prose addition:**

> The recorded core environment is Python 3.13.18, NumPy 2.1.3, pandas 2.3.3, scikit-learn 1.6.1 and PyTorch 2.11.0+cpu. It is not a complete environment lock. SciPy, Matplotlib, joblib and threadpoolctl versions are unrecorded; several data/execution dependencies are also unpinned. A current environment export cannot establish missing historical versions. Fresh installation and clean-environment rerun remain unverified by the independent review.

**Evidence:** environment.json; notebook [1]; requirements.txt; reproducibility.md existing missing-version disclosure.

**Work / rerun:** Documentation and recovery/verification of authentic historical records, if available. A later installation test and environment capture need their own provenance. Training is unnecessary to document the gap; a stronger end-to-end reproduction claim would require an actual rerun, which was not performed.

**Current status:** unresolved. Missing historic versions remain unknown; proposed comments/prose are not applied.

## C12 Bound what execution and built-in checks establish

**Affected documents/sections:** README.md “Results”; reproducibility.md “Checks on the reported outputs”; discussion of TableS4_method_verification.csv.

**Operation:** Add this qualification immediately after the 828-check statement.

> Table S4 reports 828 built-in assertions: 90 main-grid admissibility, 240 fixed-model control-budget, 270 symmetry/no-loop, 47 inductive adjacency-isolation, 180 random-retraining edge-budget checks, and one aggregate transductive reproduction assertion over EOdds and balanced accuracy. The categories establish these specified properties, not independent proof of all leakage control, source-label correctness, canonical GCN implementation, CFA/FCLCA equivalence, population inference or cross-environment reproducibility. The reproduction assertion is an aggregate comparison, not a claim that all person-level predictions are identical. Recorded execution counts 1–33 and absence of error outputs support completion evidence, not independent training reproduction.

**Evidence:** Notebook [7], [26], [31]; TableS4_method_verification.csv.

**Work / rerun:** Documentation only; no training rerun.

**Current status:** proposed but not applied.

## C13 Attribute public access/version assertions correctly

**Affected documents/sections:** README.md “Executed notebook and source provenance” public-access paragraph, and “Citation and licence” archive assertion; reproducibility.md public-access paragraph; any interpretation of kaggle_v3.json public-access flags.

**Exact proposed replacement for the public-access paragraph:**

> The supplied provenance record reports author-side unauthenticated Kaggle access on 5 November 2026, including version 365706511. The independent review did not retrieve and inspect the requested GitHub, Zenodo or Kaggle contents and does not independently verify current access, version identity or remote file contents. Retrieval failure in the review environment is not evidence that the links are broken. Historical positive flags remain historical author-side records rather than independent approval.

**Exact proposed replacement for the sentence “The code and results are archived on Zenodo”:**

> The authors identify the following Zenodo DOI links as archive references. Their contents and correspondence to the submitted Kaggle artifacts have not been independently verified in this review.

Retain supplied links/citation metadata as author-provided references. Do not change raw historical flags in kaggle_v3.json to imply that this review repeated those checks; record a new verification separately if performed later.

**Work / rerun:** Artifact verification and documentation. Retrieve exact resources/versions, inspect contents and record an attributable new check before changing this status. No training rerun is required.

**Current status:** unresolved. Proposed qualification is not applied. No new public-resource verification was performed for these documents.

## C14 Separate executed-file integrity from source equality

**Affected documents/sections:** README.md “Executed notebook and source provenance”; reproducibility.md “Reported run” source/code hash rows and source-comparison paragraph; kaggle_v3.json interpretation.

**Exact proposed replacement for the source-comparison paragraph:**

> The attached executed notebook contains 33 sequentially executed code cells and no recorded error outputs. Its whole-file SHA-256 was independently checked against the supplied record: 2db06f72b0b6b4e7beeded68275991117b4413b24bd30021aad3085cb3730cf0. Equality to the separate output-free source notebook was not independently verified because that source was not obtained and inspected. Source-file and ordered-code hashes in kaggle_v3.json remain supplied provenance assertions. Aggregate reconstruction from the executed notebook and result CSVs does not establish separate-source equality.

**Exact proposed note for the source/code hash rows:**

> Source SHA-256 and paired code-cell hash values are quoted from supplied provenance; independent source comparison remains unverified. Verification of the attached executed-file hash is a separate, narrower check.

**Work / rerun:** Obtain exact source bytes and compare all ordered code cells and the documented hash-normalization procedure. No training rerun is required. Preserve the existing historical provenance JSON and add a new comparison record if completed.

**Current status:** unresolved. The executed-file hash match is verified; source-notebook equality is not. Proposed wording is not applied.

## C15 Qualify archive identity claims

**Affected documents/sections:** README.md provenance/archive statements; reproducibility.md first “Checks on the reported outputs” bullet and verification-script claims.

**Exact proposed replacement for that first bullet:**

> The supplied p10_results.zip is readable and contains 47 files: 10 PDF figures, 18 CSV tables, 15 raw CSVs, manifest, configuration, environment record and key findings. The manifest's 28 figure/table paths were inspected. Identity with repository, Zenodo, Kaggle-hosted archives or any independently obtained distribution tree remains unverified. Reading/extracting this attached ZIP and matching its internally derived copies is not an independent external archive identity check.

**Exact proposed addition after verification-script instructions:**

> The repository verification script and provenance/SHA256SUMS were not supplied for independent inspection in this review. Its stated checks are instructions/author-side claims, not checks executed by the reviewer. External archive identity requires an independently obtained, versioned counterpart and comparison of archive bytes and extracted file contents.

**Work / rerun:** Artifact verification and documentation; obtain counterpart bytes, checksums and version context. No training rerun is required.

**Current status:** unresolved. The attached inventory is verified; external archive identity is not. Proposed wording is not applied.

## C16 Attribute the local-environment comparison and keep it separate

**Affected documents/sections:** README.md “Results” paragraph and environment-related limitation bullets; reproducibility.md “Comparison with a local re-execution”; research_design.md environment-sensitivity statements.

**Exact proposed replacement for README's interval/environment/comparison paragraph:**

> The primary empirical results use only the supplied Kaggle v3 run. Its core environment record reports Python 3.13.18, NumPy 2.1.3, pandas 2.3.3, scikit-learn 1.6.1 and PyTorch 2.11.0+cpu. Intervals over five overlapping person-level splits are descriptive. The authors separately document a local-environment comparison, but its local outputs, run identity and numerical comparisons were not independently verified in this review. Those documented observations are not pooled with Kaggle results or used here as independently reproduced evidence of robustness or environment sensitivity.

**Exact proposed replacement heading in reproducibility.md:**

> Author-reported local-environment comparison — independently unverified

**Exact proposed paragraph to insert immediately below that heading:**

> The remainder of this section preserves the authors' reported local execution details and numerical comparison. The independent review did not inspect the underlying local output files or recalculate those comparisons. All figures, agreement percentages, local run counts and statements about changes in German selector ordering in this section remain author-reported and independently unverified. They describe a separate environment comparison and must not be pooled with the primary Kaggle results.

**Exact proposed replacement for README's RQ4/environment limitation bullets:**

> The primary Kaggle evidence does not establish general superiority of the audit selector; RQ4 is negative or unstable. The authors additionally report environment sensitivity, including a change in German selector ordering, in their separate local-comparison documentation. That comparison remains independently unverified by this review, and its numerical findings must be attributed accordingly. Overlapping-split intervals remain descriptive.

**Work / rerun:** Artifact verification and documentation. Obtain both run identities/configurations, local output records and comparison implementation; independently match keys and recompute. Existing files may suffice without training. If unavailable, retain unresolved status rather than rerun and imply historic verification.

**Current status:** unresolved. Proposed qualifications are not applied. No local/Kaggle pooling or training was performed.

## C17 Distinguish a documented rerun path from verified rerun identity

**Affected documents/sections:** README.md “Data”/“How to run”; reproducibility.md input and run verification; research_design.md M1/M2.

**Operation:** Add the following paragraph.

> The notebook specifies data URLs, subset seed, split seeds and a Credit subset-ID hash assertion, providing a documented standalone rerun path. The supplied archive records source-file hashes, but fetch() does not enforce those hashes against pinned historical values. A fresh run should verify source bytes against Table S1 before claiming identical inputs. Explicit subset/split ID lists and repository scripts described in README were not supplied for independent inspection. Fresh installation and full rerun remain unverified; code availability and a recorded completed run do not alone establish a clean-environment reproduction.

**Evidence:** Notebook [2–4]; TableS1_data_provenance.csv; README.md repository layout/instructions.

**Work / rerun:** Artifact verification, documentation and optional explicit-ID exports. No training rerun is required to supply/check existing source bytes and manifests. Full rerun validation, if later requested, requires separate execution/provenance and is not performed here.

**Current status:** unresolved for input-byte/source-manifest and clean-rerun verification; proposed disclosure is not applied.

## C18 Keep the readiness verdict unchanged and gate stronger claims on inspection

**Affected documents/sections:** Submission cover note or future review-status section. Do not alter the original technical review to imply that it inspected a corrected package.

**Exact proposed wording:**

> The existing technical verdict remains READY WITH MINOR ISSUES: write-up may proceed with the identified corrections and disclosures. The dated addendum and correction log provide concrete wording but do not establish application to the existing documents or public repository. The corrected submission package has not yet been assembled and inspected as a whole. Unresolved provenance/export/environment items remain unresolved, and no stronger readiness, reproducibility or publication claim is made.

**Work / rerun:** Apply accepted wording to the correct target versions, assemble the package and inspect it for consistency. Recheck exact filenames, captions, definitions, attribution and unchanged result values. Documentation-only changes do not require training; any later experimental change needs its own rationale and provenance.

**Current status:** proposed but not applied. Final corrected-package inspection is outstanding.

## V01 Verified factual basis for the proposed utility wording

**Affected items:** C03 and the seven-case shortfall table in methods_and_limitations_addendum.md.

**Verification completed:** Read the stored primary-run selections.csv, restrict to selector=constraint_audit at tol=2, count floor_relaxed records and inspect utility_reference_val, utility_floor_val, val_bal_acc and utility_shortfall_val. This yields 15 choices per dataset, German 6 relaxations/max shortfall 8.595238 pp and Credit 1 relaxation/max shortfall 3.467357 pp. Total losses relative to U* equal floor shortfall plus 2 pp for these relaxed choices. These calculations use existing Kaggle records only and do not train models.

**Work / rerun:** Stored-record verification completed; no rerun. This verified status applies only to the calculation, not to application of C03 in another document.

**Current status:** verified.

## Completion record

Prepared deliverables: methods_and_limitations_addendum.md and correction_log.md. No proposed edit has been applied to the existing proposal, notebook, results, documentation, provenance JSON or public repository. Public checks, separate source equality, external archive identity, local-comparison verification, missing prediction/edge exports and missing historical versions remain open as stated above. The prior readiness verdict is unchanged; a corrected-package review remains outstanding.
