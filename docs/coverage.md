# GUIDE 46.3 coverage and remaining work

Updated **2026-11-02**, through algorithm revision **`guide-rs-0.1-experimental-reference29`**.

**guide-rs is a working subset of GUIDE, not a full replacement.** Its strongest native validation is for constant classification/regression, multiple-linear squared-error trees, and pruning. Other implemented losses and ensembles have narrower independent checks. No complete subsystem is certified equivalent to every GUIDE option.

The primary oracle is the pinned GUIDE **46.3** build of July 11, 2026; **46.2** is a secondary regression reference. Documentation comes from the **46.1** manual and history through 46.2. The fixed acceptance corpus contains **682 native captures across 341 distinct cases**, plus separately recorded diagnostics. See [reference provenance](reference-upstream.md) and [validation results](validation.md).

A checked box below means the stated capability exists with tests. It does **not** certify full native parity. Unchecked boxes identify remaining work, including validation of existing implementations.

## Implemented today

- [x] Pure Rust library and CLI; CSV input, typed feature roles, weights/exposures, named prediction columns and JSON model round trips.
- [x] Constant classification with probabilities, priors, costs, numeric/categorical splits, residual/response association tests and interaction search.
- [x] Weighted constant and multiple-linear least-squares leaves; pivoted QR, missing-data terms, numeric/categorical fitting and verified sample guards.
- [x] Multiple-linear SSE prediction limits: none, node range, expanded node range and global range.
- [x] Bounded exhaustive categorical linear search, local child orientation, and checked missing/unseen routes.
- [x] Simple polynomial leaves; experimental, opt-in grouped stepwise leaves with known compatibility gaps.
- [x] Single-quantile constant/linear/polynomial fits; simultaneous lower/upper **constant** quantiles.
- [x] Basic Poisson and Bernoulli logistic constant/linear/polynomial fits, including positive Poisson exposures.
- [x] Periodic interval splits and optional bivariate discriminant splits.
- [x] Missing-value flag (M) variables for constant node models, with per-code selection groups and code-subset split routing.
- [x] Cost-complexity, fixed-size, validation-sample and cross-validation pruning; independently verified correct behavior in documented native counterexamples.
- [x] Extension: classification pruning and out-of-bag loss by log loss or Brier score (`pruning_loss`) instead of misclassification cost.
- [x] Extension (experimental): gradient boosting with GUIDE-style variable selection, on gradient signs for squared error and score tests for bin effects otherwise (squared error, Poisson, logistic, binary and multiclass classification), subsampling, per-node feature sampling and early stopping.
- [x] Basic bagging/forest ensembles, per-node feature sampling, OOB loss and deterministic seeds.
- [x] Constant classification/SSE importance scoring, permutation adjustment and scoped important-variable checks.
- [x] Prediction, JSON conversion, text/DOT/LaTeX tree output, and macOS/Linux/Windows CI.
- [x] Parallel ensemble trees, CV folds, importance permutations and large-node search, with results independent of the thread count.
- [x] Python bindings (`python/`): scikit-learn `GuideRegressor`, `GuideClassifier`, `GuideForestRegressor` and `GuideForestClassifier` with feature roles, periodic features, missing-value flags, every loss and leaf model of the core, prediction truncation and validation pruning, plus `importance`. They pass `sklearn.utils.estimator_checks`, reproduce the core model exactly on all 275 reference cases, and reproduce the native important sets on the importance captures.
- [x] Standalone source-tree verification: all ordinary Rust tests pass in CI from a clean checkout without local manuals, native executables or reference caches.

## Comparison by GUIDE family

| GUIDE family / manual chapters | guide-rs status | Principal remaining gap |
|---|---|---|
| Data, operation, missing flags (3, 5) | Modern CSV/JSON interfaces, missing handling and constant-node missing-value flags | Flags with linear node models (M-to-B conversion) and periodic parents |
| Classification (4) | Constant-node and LDA trees, priors/costs, interactions, optional projected splits and high-cardinality multiclass search | Kernel, nearest-neighbor and QDA **node models** and GUIDE's discriminant coordinate signs |
| Least squares (6) | Constant/multiple-linear core has the strongest differential evidence; polynomial and stepwise subsets exist | Broader selection/default combinations, native polynomial rules, ANCOVA/all-subsets and population mean estimation |
| Quantiles (7) | Constant/linear/polynomial single quantiles; dual constant quantiles | Nonconstant simultaneous quantiles and native growth/model-selection conventions |
| Periodic predictors (8) | Circular split search and modulo prediction | Association rotation invariance and native routing/default validation |
| Poisson, logistic (9, 15) | Basic GLM fitting and prediction | Native residual grouping, growth, inference and specialized options |
| Censored responses (10) | Missing; the Poisson split-point blocker is resolved (reference15) | Survival data, proportional hazards and restricted mean event time |
| Treatments (11–12) | Missing | Randomized/observational subgroup methods, adjustment and inference |
| Multiresponse, longitudinal (13–14) | Missing | Joint responses, repeated measures, time-varying models and smoothing |
| Importance (16) | Scoped constant classification/SSE scoring; native binning and stopping rules of importance trees | Linear splits in classification importance trees, 50% thresholds, flag aggregation and specialized responses |
| Propensity, DIF, bootstrap intervals (17–19) | Missing | Their specialized estimators, data structures and inference |
| Ensembles (20) | Basic bagging/forest/OOB implementation | Native defaults, random missing routing, broader validation and bootstrap/CV handling |
| Pruning and other features (21) | Four pruning interfaces and modern model/tree output | Random multifold/native test-sample acceptance, broader combinations and general feature generation |
| Least median of squares | Missing | Robust LMS fitting; ordinary median/quantile loss is a different method |
| Portability | Pure Rust; CI passes on macOS, Linux and Windows for the Rust crate and the Python package; Python wheels and sdist on PyPI, Rust crate on crates.io | Complete release acceptance |

## Remaining checklist: core compatibility and correctness

These are the next priorities before expanding into the missing specialized families.

- [ ] Establish native tie-breaking among exactly tied interaction-pair and linear-split scores. Zero-gain splitting (`min_gain = 0`) and same-class leaf merging are resolved; the singleton zero-score rule is resolved, and so is the tie order of main-effect tests, which follows GUIDE's sort of all candidates' 1-df values (reference29).
- [ ] Identify how native GUIDE scores the parent cuts of an interaction pair. With constant leaves it runs the two-level search at every depth, with parent cuts on its fixed grid (both now matched, reference17), but its chosen cut still differs from the best two-level loss in about one case in five; most remaining variable differences are exact ties between two equivalent trees. Pairs with linear leaves are unverified ([selection validation](selection-validation.md#interaction-pairs-2026-10-26)).
- [ ] Validate high-cardinality categorical linear searches, near-tied partitions, broader missing patterns and projected/periodic split defaults. Multiclass categorical search above 11 levels is implemented and validated; when both sides have the same number of levels its orientation follows native eigenvector signs, which are not reproduced.
- [x] Match native regression selection tests for few-valued variables: grouping by value with values seen once pooled, and no test for a single observed value ([validation](validation.md#few-valued-selection-tests-2026-10-31)).
- [x] Rank fitting selection tests on GUIDE's 1-df scale (Wilson-Hilferty outside the exact band), stop quartile cuts at the first repeated cut and join one-row groups to the largest ([validation](validation.md#selection-scale-tied-quantiles-and-importance-trees-2026-11-01)).
- [x] Match native classification selection binning (quantile cuts, four groups from 30 rows per class) and interaction-test cuts (one median cut with missing values sorted first) ([validation](validation.md#classification-bins-and-interaction-cuts-2026-11-01)).
- [ ] Match native linear splits (option `0=linear 1st` or `1=univariate 1st`) in classification fits and importance trees; they account for most remaining differences on the manual's fish and CE classification examples (see [manual examples](manual-examples.md)).
- [x] Match native importance-tree binning and stopping: grouping by value, median-cut interaction pairs, exact 1-df inversion and small-node stops; 123 of 201 nodes of native's RHC importance tree match ([importance validation](importance-validation.md#manual-example-rhc-2026-11-01)).
- [ ] Reproduce the linear-split test of native classification importance trees, which accounts for the remaining RHC differences; then finish 50% thresholds, zero-null fallback conventions and missing-flag aggregation.
- [x] Missing-value flags with polynomial node models (split-only) and linear/stepwise node models (converted to categorical `both` features, GUIDE's M-to-B conversion).
- [x] Match native numerical cuts in quantile, two-quantile and Poisson trees: the cut scan on tied values and missing blocks, its longer span once any numeric split variable has a missing value in the file, missing rows sent left, and split losses counting each row once at the weighted node quantile ([validation](validation.md#quantile-and-poisson-cut-scan-2026-11-02)).
- [x] Match native categorical search in constant quantile, two-quantile and Poisson trees and through 11 levels in polynomial trees, with the classes and residual groups selection uses in those trees, the tie order of selected variables and the rule that stops deep nodes ([validation](validation.md#categorical-search-and-selection-by-family-2026-11-02)).
- [ ] Reproduce the second discriminant coordinate of polynomial trees above 11 levels (`ce-polynomial` node 6, the root of `nhtsa-polynomial`), a null direction of the eigenproblem.
- [ ] Match categorical search in Poisson and quantile trees with linear leaves (`lungcancer-poisson-offset`, `ce-quantile-linear`), and in trees with flagged categorical variables.
- [ ] Find the next variable when the selected one has no admissible split: Poisson trees where every cut leaves a child without a positive count (`solder-poisson` nodes 28 and 254) move on natively, and end the node here.
- [ ] Explain the size of the pruned `ce-two-quantiles` tree (24 leaves, native 4), including whether GUIDE's random folds account for it.
- [ ] Confirm the cut scan's trigger for fit-only and periodic columns (no probe yet), and whether linear quantile leaves use weights as guide-rs does.
- [ ] Missing-value flags on periodic parents, and native parity of polynomial and linear trees whose regressors have missing values or that use interaction pairs.
- [ ] Validate GUIDE's polynomial degree selection, missing handling and model-specific fallback rules.
- [ ] Validate native quantile/Poisson/logistic split selection, residual grouping, model selection and fitting-policy combinations. Poisson and quantile cut grids, Poisson positive-count children and the quantile definition now match native (reference15); Poisson Anscombe residual groups, quantile zero-residual groups and constant-response leaves now match GUIDE's history and probes (reference18); on 120 fresh random designs per model, with no gain threshold as in native, 360 of 427 Poisson and 378 of 456 quantile nodes agree, and 257 of 337 with integer quantile responses. Remaining Poisson differences are mostly cut choices in near-binary count data, which no tested criterion (total or mean deviance, minimum child size) explains.
- [ ] Validate periodic association rotation invariance and missing/unknown routing.
- [ ] Validate random multifold CV, native test-sample pruning, broader model-based pruning and prediction-limit combinations.
- [ ] Explain the additional categorical CV-table discrepancy while preserving independently verified CV. Its output, direct native refits and independent values are already frozen and tested.
- [ ] Validate ensemble-specific defaults, fitting policies and random missing routes. CV pruning on bootstrap samples is now rejected; out-of-bag pruning remains unimplemented.
- [ ] Audit 45.x–46.3 defaults and option combinations, including multiple-linear depth, expanded classification settings, priors/costs and weight conventions.
- [ ] Expand fixed-seed smoke checks into prespecified acceptance studies. Root selection bias and weak-signal power now have a [prespecified study](selection-bias-study.md), which passes every criterion and runs in CI. Interaction power and importance familywise calibration remain.

## Remaining checklist: open audit findings

Carried over from the 2026-10-23 repository review; fixed items (log-scale selection, bagging with CV, CSV/CLI diagnostics) are omitted.

- [ ] Minimum rows for linear leaves outside complete numeric least squares: least-squares trees with numeric regressors now follow native's three thresholds (`p+7` training rows, `p+3` for leaves, `p+5` for split children; reference19), and quantile leaves `p+4`. Categorical or flagged least-squares designs, polynomial leaves, Poisson split-child scoring and logistic leaves (which drop terms on separation) remain unmatched.
- [ ] Unseen-category direction and the larger-child missing route are chosen by row count rather than weight; stepwise F tests use the unweighted n.
- [ ] Excluded numeric columns must still parse as numbers at fit and prediction time.
- [ ] Performance at scale: split search refits both child models for every candidate except in the classification lookahead and for squared-error constant leaves, which sweep sorted rows; periodic splits try O(cuts²) intervals; growth of a single tree is sequential below 512 rows per node; `predict` revalidates the model on every call (about 0.1 ms for a 100-tree forest).

## Remaining checklist: missing statistical capabilities

- [ ] Classification kernel and nearest-neighbor node models.
- [x] Classification LDA node models on numeric and categorical features: per-node selection, discriminant-coordinate splits, LDA leaves and GUIDE's stopping rules, with GUIDE's LAPACK coordinate signs; all 28 single-node and 24 tree captures match ([LDA/QDA notes](discriminant-notes.md)).
- [ ] LDA trees with missing values: 128 of 135 synthetic trees match native; the remaining cuts differ in nodes whose candidate children hold one-case classes.
- [ ] LDA trees with categorical features: 50 of 60 synthetic trees match native; the rest cut degenerate coordinates whose near-zero coefficients are rounding noise.
- [x] Linear discriminant splits with constant leaves (46.3 option 7, `lda_splits`); all 3 tree captures match with both versions, and 80 of 80 synthetic trees.
- [ ] Classification QDA and bivariate QDA node models. The two-class QDA null coordinate remains unidentified.
- [ ] Nonconstant simultaneous lower/upper quantile models.
- [ ] Poisson/logistic statistical inference and specialized estimated-probability/treatment behavior.
- [ ] Survival: event/time validation, proportional hazards, restricted mean event time and survival predictions. Parked by user decision (2026-10-25) while native Poisson split points were unexplained; reference15 matches them, so the remaining work is the baseline schedule ([survival notes](survival-notes.md)).
- [ ] Randomized treatment subgroup methods and inference.
- [ ] Observational treatment subgroup methods, prognostic adjustment and inference.
- [ ] Joint multiresponse data, fitting and residual grouping.
- [ ] Longitudinal/repeated-measure models, time dependence and lowess/spline smoothing.
- [ ] Propensity grouping, causal estimators and missing-response imputation.
- [ ] DIF/item-response scoring and pairwise p-value matrices.
- [ ] Calibrated bootstrap post-selection confidence intervals.
- [ ] Least median of squares fitting.
- [ ] Population mean estimation.
- [ ] General power/product feature generation beyond existing polynomial leaves.

## Remaining checklist: acceptance and release

- [ ] Exercise every in-scope manual option and allowed combination under the pinned native versions.
- [ ] Extend per-case comparisons of intermediate statistics, selected variables, coefficients, split structure, pruning paths and held-out predictions.
- [x] Observe passing macOS/Linux/Windows CI runs (first observed 2026-10-25, PR #1).
- [ ] Complete release/package review and verify a committed clean checkout before claiming a GUIDE replacement.

## Deferred and deliberately excluded

- **Deferred:** further exact stepwise selection/fallback parity, all-subsets and stepwise ANCOVA work. Stepwise remains experimental and opt-in by user decision; its existing regression evidence remains supported.
- **Excluded:** R prediction-function export (removed from the CLI and API), legacy interactive menus/DSC/batch compatibility and byte-for-byte native output. Frozen upstream R output can remain evidence; independent R numerical validation remains in scope.
- **Outside the current phase:** R bindings and extra enhancement-roadmap features. Python forests do not support validation pruning, as in the core. Because `fit` rejects missing responses, prediction-only rows cannot contribute to the dummy coding of categorical fit variables, or to the cut scan's check for missing numeric values, as they do in GUIDE and the CLI.
- **Intentional numerical differences:** keep correct weakest-link CV and QR optimality in independently established native counterexamples. These are documented differences, not unchecked tasks to reproduce native defects.

## Evidence and implementation choices

- [Linear fitting and pruning](linear-validation.md): numeric fitting, fallback guards, limits, multilevel trees and the native QR counterexample.
- [Categorical fitting](categorical-linear-validation.md), [selection](selection-validation.md) and [orientation](orientation-validation.md): global/local category rules, the singleton gate, unseen routes and a separate CV-table discrepancy.
- [Importance](importance-validation.md) and [native CV differences](native-cv-difference.md): scoped agreement and explicitly retained differences.
- Double precision, deterministic ties and seeded ChaCha8 randomness are implementation choices; native random streams are not reproduced.
- Unsupported named methods/configurations are rejected. Local manuals/papers and native binaries are optional references; ordinary Rust tests use frozen fixtures and require neither.

Keep this checklist aligned with source changes and their evidence. Passing the current corpus is progress toward GUIDE coverage, not a percentage estimate of full feature parity.
