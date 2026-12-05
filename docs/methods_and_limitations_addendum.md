# Methods and limitations addendum

**Project:** Constraint-aware auditing of fairness gains in tabular-to-graph learning  
**Team:** Group 14 · Mozzarella · Abdulhadi Kirkici and Yash Tiwari  
**Prepared:** 9 November 2026, Europe/Berlin  
**Design reference:** Group14_Mozzarella_Proposal.docx, dated 3 November 2026  
**Executed revision:** v3_rq_controls_2026-11-04; attached p10_graph_fairness_audit.kaggle.ipynb and p10_results.zip  
**Status:** Documentation integrated into the local review package on 9 November 2026. README.md, research_design.md, reproducibility.md and requirements.txt have been updated. The historical proposal, source/executed notebooks and primary results are preserved. No public repository or Zenodo update is claimed.

## Purpose and document history

This dated addendum records the relationship between the supplied proposal, the executed v3 implementation and the limitations of that implementation. The proposal remains the original design reference. Its text, tables and illustrative dummy outputs have not been rewritten or replaced. The changes described below are documented after execution; they must not be represented as having been planned in the original proposal or independently preregistered.

Here, “original planned design” means the design recorded in the supplied proposal dated 3 November 2026. It does not reconstruct earlier, unavailable versions. The proposal's dummy outputs are illustrations only and are not empirical evidence. Primary empirical findings come exclusively from the attached Kaggle run. The separate local re-execution described in reproducibility.md is not pooled with that run and remains independently unverified in the present review.

The accompanying [correction log](correction_log.md) records the documentation actually applied and distinguishes completed local checks from unresolved evidence. The initial Work-generated documents are preserved in docs/review_history/ as the historical proposal of changes. The local README, research design, reproducibility notes and requirements comments now carry the accepted clarifications. Companion documentation clarifies historical notebook text/captions without modifying either notebook or the recorded outputs. No research training was rerun or public update performed. The subsequent corrected-package review, supplied by the user, retains the same verdict; its response is preserved in the review history.

## Original plan and executed changes

| Component | Plan recorded in the 3 November proposal | Implementation in executed v3 | Classification |
|---|---|---|---|
| Core evaluation | Five RQs; two datasets; five person-level splits; three spaces × three families × three k values; four graph methods, totaling 1,080 main-grid records | Same core grid, RQs and split seeds | Retained design |
| Tabular references | Majority, class-balanced logistic regression and MLP | HGB added alongside those references. Three max-leaf candidates, 7/15/31, are fit on training records and selected by validation balanced accuracy | Implemented evaluation addition |
| Retrained random controls | One density-matched random graph per dataset/split/space/k in full and unaware spaces | Three separately sampled edge-count-matched random graphs per applicable configuration; results averaged within configuration before split summaries | Implemented control addition |
| Fixed-model random controls | Three random deletions matched to the all-constraints budget only | Each of legitimacy/rank, distance, degree and all-constraints filters has its own edge-count-matched random control, with three draws | Implemented control addition |
| Direct paired effects | Comparisons between admissible and matched-random conditions were planned | S5 and audit_paired_controls.csv explicitly report paired audit-minus-random effects | Implemented reporting addition |
| Selector comparison | Three selectors, method-relative floors and flagged automatic audit-floor relaxation | Original policies retained. S6 additionally separates admissible-family restriction from minimax objective changes on a strict feasible set, with abstention when infeasible | Implemented supplementary analysis; no replacement of original policies |
| Group-information probes | Input and propagated-feature probes plus crossed feature/topology removal | Retained, with S7 adding degree, mean-neighbour-degree and isolation probes without node attributes | Implemented supplementary diagnostic |
| Persistence comparisons | Comparisons with same-graph GCN and graph-free MLP | HGB comparison added to Table 10 | Implemented comparator addition |
| Execution evidence | Proposal described an unexecuted submission and pending runtime/output checks | Attached notebook records a completed full Kaggle run on 4 November 2026 | Later execution evidence, not an original-plan statement; independent training reproduction was not performed |

These additions are supported by notebook executions [6–8], [21] and [31], research_design.md “v3 additions,” and the supplied result files. They strengthen evaluation of the existing questions; they do not establish a new state-of-the-art fair-GNN algorithm. The original proposal already describes several limitations, including the CFA approximation and descriptive uncertainty; those limitations are retained and clarified below rather than attributed to v3 as newly introduced facts.

## Executed definitions and selection policy

### Rank-rule violations and combined edge rejection

For an undirected union edge {i,j}, the normalized screened-space rank is

`r_ij = min(rank_i(j), rank_j(i)) / k`.

Ranks use the screened feature space, with person-ID tie-breaking, and the declared threshold is kappa=2. In the executed implementation, **IER is the fraction of candidate union edges for which r_ij > 2**. IER_same and IER_cross condition that same rank-rule violation on same-group and cross-group edges. IER is therefore a rank-rule violation rate; it is not the fraction rejected by the conjunction of rank, distance and degree rules.

Combined admissibility applies the rank rule, a separately calibrated distance ceiling for each space/k, and the distance-ordered degree cap. For a particular graph, combined rejection is `1 − E_admissible/E_union`. Table05_RQ3_admissibility_audit_card.csv reports retained_share as the ratio of mean admissible and mean union edge counts across splits. Its complement is therefore a ratio-of-means rejection summary, not necessarily the mean of per-split rejection fractions. For Credit/full/k15, the table reports IER=0.217 and retained_share=0.742: rank-rule violation is approximately 21.7%, whereas combined rejection under that table's aggregation is approximately 25.8%. These quantities must be labeled separately.

Distance violation is a fraction of union edges. Degree violation is a fraction of nodes whose union-graph degree exceeds the declared cap. They do not share a denominator. The legacy keys “legit,” “legitimacy” and “IER” remain identifiers in the recorded artifacts; “legit” denotes screened features, not ethical or legal certification.

**Evidence:** notebook [5] “Graph families and edge-admissibility audit,” functions build_families() and audit(); [17–18]; Table05_RQ3_admissibility_audit_card.csv and Fig05_RQ3_legitimacy_rank_ecdf.pdf.

### Method-relative utility floors and relaxation

For each dataset, split and fair method m, the eligible recipe set comprises the unaware and screened spaces. The validation reference is `U* = max_r BA_val(m,r)` over that method's eligible recipes. At budget t, the floor is `U* − t`, with t=2 percentage points for the primary analysis. Other methods and tabular models do not define this reference. The budget is consequently method-relative, not a common absolute utility floor across methods.

Utility-only maximizes validation balanced accuracy. Fairness-only minimizes validation EOdds among recipes meeting the method-relative floor. The audit selector restricts candidates to the admissible family; ranks spaces by their worst validation EOdds across all admissible k, including k values below the floor; and chooses an individually feasible candidate using the documented tie-breaking keys. If no admissible candidate meets the floor, it automatically considers all admissible candidates and records floor_relaxed=True. Test outcomes do not determine the recipe choice.

The recorded shortfall is `max(0, utility_floor_val − selected_val_bal_acc)`. It is the deficit below an already reduced floor, not the total loss relative to U*. The original policy therefore provides no unconditional hard 2 pp utility guarantee, and meeting a validation floor does not guarantee the same test utility.

At the primary 2 pp budget, the audit selector relaxes in 6 of 15 German method×split choices and 1 of 15 Credit choices. All seven observed cases are listed below. Values are percentage points, rounded to six decimals from selections.csv.

| Dataset | Split seed | Method | Selected space | k | Best eligible validation BA | Validation floor | Selected validation BA | Shortfall below floor |
|---|---:|---|---|---:|---:|---:|---:|---:|
| German | 11 | CFA-GCN | legit | 30 | 70.476190 | 68.476190 | 67.738095 | 0.738095 |
| German | 23 | GCN-EO | legit | 30 | 77.261905 | 75.261905 | 72.619048 | 2.642857 |
| German | 47 | CFA-GCN | legit | 5 | 72.142857 | 70.142857 | 68.928571 | 1.214286 |
| German | 47 | GCN-EO | unaware | 15 | 71.785714 | 69.785714 | 67.619048 | 2.166667 |
| German | 59 | GCN-EO | unaware | 5 | 72.380952 | 70.380952 | 61.785714 | 8.595238 |
| German | 59 | GCN-SP | legit | 30 | 73.809524 | 71.809524 | 70.714286 | 1.095238 |
| Credit | 37 | CFA-GCN | unaware | 30 | 73.307047 | 71.307047 | 67.839691 | 3.467357 |

The largest German and Credit floor shortfalls correspond to total losses of 10.595238 pp and 5.467357 pp relative to their respective U*. S6 supplies strict-floor comparisons without automatic relaxation, conditional on admissible feasibility: feasible split counts are German SP=4/5, EO=2/5, CFA=3/5; Credit SP=5/5, EO=5/5, CFA=4/5. These conditional contrasts do not replace the original selector results or remove the limitations of small feasible samples.

**Evidence:** notebook [21] “Existing selector policies, retained,” select() and controlled_selector_contrasts(); [22,24–25,31]; selections.csv, selections_budget_scan.csv, Table07_RQ4_validation_locked_selection.csv and TableS6_RQ4_controlled_selector_ablation.csv.

## Limitations of the executed design

### Inductive refitting of transductively selected recipes

The recipes evaluated under the inductive protocol were chosen using the transductive validation experiment. The inductive evaluation then refits models with training-only reference graphs, training-fitted preprocessing and screening, and validation-driven early stopping. Query rows receive reference messages without feedback to reference rows or query-query edges. This is an evaluation of **inductive refitting of transductively selected recipes**, not a fully inductive recipe-search procedure or proof that the selected recipes are optimal under inductive deployment.

The undirected degree cap applies to the base/reference graph. Each deployment query has at most k attachments; aggregate reference incidence across an arbitrary collection or stream of queries is not capacity-capped. Selected unaware/screened attachment does not require query group categories, although the research loader uses group fields for sampling and evaluation. This is not a validated production scoring API.

**Evidence:** notebook [5] inductive_graph()/compose(), [21] and [26–28]; research_design.md “Exact retained selection and deployment policy.”

### Held-out features and group categories

The main grid is transductive: held-out features participate in graph construction and propagation. This declared use of held-out covariates is distinct from use of held-out outcome labels. In addition, the full diagnostic graph space includes the standardized audit-group indicator for all cohort records, including held-out persons. It must not be described as a group-unaware graph.

Transductive CFA augmentation and adversarial losses use group categories for all cohort records, including validation/test persons. Inductive CFA restricts those augmentation/adversarial mechanisms to training references. Predictive inputs exclude the group-defining field, but this does not imply group-free training. SP/EO objectives use training outcomes/groups for training and validation outcomes/groups for checkpoint selection; the inspected source does not use test outcomes to optimize these losses or select deployable recipes. Thus feature-only transduction, group-aware transduction, validation use and test-outcome use must be distinguished explicitly.

Credit is the primary audit of documented SEX categories. German is an A92-versus-other grouping sensitivity analysis, not verified female/male membership. Cross-dataset recipe portability concerns different group definitions and does not replicate a common sex-fairness effect. Table 9 selects a recipe by mean source-validation EOdds gain without a utility floor, then reads separately fitted destination results without destination recipe reselection or weight transfer.

**Evidence:** notebook [3–7], fit()/counterfactual_views(), [26] and [29]; TableS2_cohorts_group_support.csv and Table09_RQ5_cross_dataset_agreement.csv.

### CFA-GCN and graph-model scope

CFA-GCN is a mechanism-inspired approximation, not a complete implementation or reproduction of published FCLCA. It combines fixed group-conditioned repaired views, a two-layer projection, sampled-node InfoNCE, a linear discriminator, discriminator-weight norm regularization and an encoder confusion objective. OPT and exact published optimization are omitted or differ. The discriminator weight-norm term is not the complete published input-gradient penalty. The shared backbone uses two-layer row-mean propagation D^-1(A+I), not canonical symmetric GCN normalization. Results cannot reproduce, defeat or refute the complete FCLCA method.

Base-graph isolation is retained. CFA training-view repair is a separate augmentation mechanism and may add edges that violate base admissibility. Random controls match edge count, not the full degree sequence or connectivity. Accordingly, audit contrasts describe the tested filtering/training pipeline beyond density reduction; they do not isolate a uniquely fairness-related graph mechanism or certify ethically legitimate relations.

**Evidence:** notebook [5–7], [19–20,31]; TableS5_RQ3_paired_audit_controls.csv; README.md “Limitations.”

### Descriptive uncertainty and negative findings

The five person-level splits overlap and reuse the same historical cohorts. The reported 95% t-intervals describe variation over these five split results and must not be treated as independent-replication intervals or confirmatory population inference. The exploratory multiverse does not provide confirmatory significance tests across recipes. Each split also determines initialization; sampling and optimization variation are not estimated separately.

Random draws and, where applicable, k or method results are averaged within split before descriptive intervals. They are not additional independent subjects. The primary-split person bootstrap resamples within outcome×group cells and is conditional on trained models and their predictions; it does not incorporate full model-refitting, recipe-selection or between-cohort uncertainty. Table 10's persistence indicators implement a descriptive interval rule. MLP/HGB comparisons additionally require no more than 1 pp loss in **mean** balanced accuracy, not a utility guarantee on every split or individual. Failure to pass this rule does not prove zero or harmful population effects.

RQ4 is adequately treated as a negative or unstable finding. The primary Kaggle evidence does not establish general audit-selector superiority. The separately documented environment comparison reports further sensitivity, but that comparison is independently unverified here. Marginal eta-squared values are descriptive main-effect summaries of metric levels, not causal attribution or a decomposition specifically of fairness gains. The test oracle is retrospective: it computes its utility floor on test metrics, and its feasible set need not contain the validation-selected recipe; reported regret can consequently be negative.

**Evidence:** notebook [1] ci(), [12], [19–25] and [30–31]; Table08_RQ4_selection_stability_and_regret.csv, Table10_RQ5_persistence_matrix.csv and TableS6_RQ4_controlled_selector_ablation.csv.

### Missing archived samples and predictions

The supplied ZIP does not persist EDGES, the edge-rank samples used by Figure 5, or PREDS, the test-person probability records used for the primary-split bootstrap. Figure 5 can be visually inspected and its generating code examined, but its exact ECDF cannot be independently reconstructed from the archived raw CSVs alone. The bootstrap intervals in Table 10 cannot be independently recomputed from those CSVs alone. Likewise, aggregate utility and group-gap metrics cannot be recalculated at person level without predictions and outcomes/groups. Reproducing aggregate summaries from stored metrics is a narrower verification.

Recommended additional exports are: dataset and person IDs; split membership; outcome/group definitions; model/recipe/protocol identifiers; probabilities and threshold; edge endpoints, screened ranks and same/cross-group flags for the plotted primary-split graphs; and bootstrap seed/resampling specification. These exports are not present or verified merely because they are recommended here. Reconstruction from a new run must be labeled with its own provenance and must not silently replace primary Kaggle evidence. Graph-rank reconstruction need not train models; recovery of missing historical predictions requires an existing saved session/checkpoint or a separately identified inference/refitting exercise. No such recovery or training was performed for this addendum.

**Evidence:** notebook [8] EDGES, [17], [26] PREDS and [30] boot_gain(); inspected contents of p10_results.zip.

### Historical environment and artifact verification

The saved log/environment.json records Python 3.13.18, NumPy 2.1.3, pandas 2.3.3, scikit-learn 1.6.1 and PyTorch 2.11.0+cpu on Linux x86-64. This is a core environment record, not a complete historical lock. SciPy, Matplotlib, joblib and threadpoolctl versions were not recorded; several data/execution dependencies are also unpinned in requirements.txt. No historical versions have been inferred or invented. A new environment capture would document that new environment, not recover the missing historical record. Fresh dependency installation and a clean-environment rerun were not verified in this review.

The notebook records source-data SHA-256 values and asserts the fixed Credit subset-ID hash. Its fetch() function records source-file hashes but does not enforce equality to pinned historical source-file hashes. A future rerun should compare input bytes with TableS1_data_provenance.csv before making an identity claim. The local repository includes the explicit Credit subset IDs, whose SHA-256 matches the notebook assertion; person split-ID exports are not included. This local ID-file check does not establish a fresh input download or rerun.

| Claim | Current independent verification status | Evidence still needed |
|---|---|---|
| Public GitHub, Zenodo and Kaggle contents/accessibility | **Unverified**; prior retrieval did not establish contents. Failed retrieval is not proof of a broken link | Retrieve each exact public resource/version and inspect its contents and access outcome |
| Equality of local output-free source and executed notebook | **Verified locally on 9 November** by the inspected repository verifier: all 33 ordered code cells, both file hashes and the documented normalized code hash match | Remote source/version equality remains separate and unverified |
| Identity of local archive with local results tree | **Verified locally on 9 November**: 47 archive entries match local primary files byte for byte; 51 historical asset checksums pass | Independently downloaded public archive identity remains unverified |
| Local-environment execution and numerical comparison | **Unverified**; supplied documentation reports it | Obtain local outputs/configuration/provenance and the comparison implementation; independently match keys and recalculate comparisons |

The original Work review reports attached-file inspection and aggregate recomputation; its response is retained in docs/review_history/work_review_response.txt. The subsequent local check inspected and ran scripts/07_verify_repository.py, compared source/executed code and historical hashes, checked local ZIP/tree identity, and recalculated the listed selection-floor facts from stored CSVs. The [local verification record](../provenance/documentation_review_2026-11-09.json) documents that narrower scope. Public web retrieval and direct network attempts on 9 November did not establish remote resource contents; this is not evidence that the links are broken. Historical access flags are preserved without treating them as current verification. No training, historical prediction recovery, fresh installation, public archive byte comparison or local-environment numerical comparison was performed.

## Readiness and application status

The supplied Work verdict remains **READY WITH MINOR ISSUES — write-up may proceed with the required corrections and disclosures.** Accepted documentation clarifications are applied locally and this addendum accompanies the preserved proposal, notebooks and primary outputs. Original historical captions are interpreted with these corrections rather than silently rewritten.

The local source/result integrity checks passed. The user subsequently supplied the [corrected-package Work response](review_history/corrected_package_work_review_2026-11-09.md), which confirms applied documentation corrections and finds no new technical blocker. Its verdict remains READY WITH MINOR ISSUES. The reviewed snapshot hash is recorded with that response. The actual share URL is https://chatgpt.com/share/6af21979-6eb8-83eb-ad46-29c327cf3d27; current public accessibility/content was not independently retrieved here. The final handoff adds the supplied response, actual URL and administrative status updates and receives new checksums; experimental artifacts are preserved. Public archive identity/access, missing edge/prediction exports, missing historic dependency versions, fresh-install reproduction and the separate local-environment comparison remain unresolved within their stated scopes. No statement here is journal acceptance, an upgraded readiness verdict or manuscript publication approval.
