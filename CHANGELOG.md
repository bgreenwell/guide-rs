# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and the project
adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.3.0] - 2026-11-30

### Changed

- Refitting can give different trees from 0.2.x in every family; models saved by 0.2.x load and predict as before

### Fixed

- Quantile, two-quantile, Poisson and polynomial trees choose numeric cuts as GUIDE does on tied values and when a numeric variable has missing values anywhere in the data
- Quantile, two-quantile and Poisson trees send missing values left at numeric cuts, as GUIDE does
- Quantile and two-quantile trees score splits counting each row once at the weighted node quantile, as GUIDE does
- Constant quantile trees choose categorical splits as GUIDE does, sorting levels by their weighted quantiles with missing values as a level
- Two-quantile trees select variables and categorical splits from GUIDE's three response classes and report node quantiles ignoring weights
- Poisson trees select variables by the bias-corrected Anscombe residual and order categorical levels by mean count, even with an exposure, as GUIDE does
- Polynomial least-squares trees search every category subset through 11 levels, as GUIDE does
- Nodes at depth 4 or below stop as GUIDE does where interaction tests did not run, and a node of exactly twice the minimum size no longer splits
- Variables whose selection tests tie exactly are chosen in the order of GUIDE's sort instead of column order

## [0.2.1] - 2026-11-02

### Added

- `guide.__version__` reports the installed package version
- PyPI page links the documentation, changelog and issue tracker
- Python 3.14 is tested and listed as supported
- Rust crate on crates.io: `cargo install guide-rs` and `cargo add guide-rs`

### Changed

- The Python source distribution leaves out the example notebooks and `uv.lock`

### Fixed

- Python install instructions use `pip install guide-rs` instead of a clone with a Rust toolchain
- Python quick start runs on a bare install, without pandas or matplotlib
- Example notebook links on the PyPI page no longer break

## [0.2.0] - 2026-11-02

### Added

- `lda` node model for classification: GUIDE's linear discriminant splits and leaves on numeric and categorical features
- `node_model="lda"` in the Python `GuideClassifier`
- Importance scores for LDA classification configurations, computed with constant-node trees
- `lda_splits` node model for classification: GUIDE's linear discriminant splits with constant leaves
- Missing-value flags with polynomial, linear and stepwise node models
- `alpha` for polynomial node models: insignificant highest powers are dropped at 0.05 by default, as GUIDE does

### Fixed

- Classification leaves with tied class counts predict the class GUIDE predicts
- Trees without interaction tests stop insignificant nodes at depth 4 and below, as GUIDE does
- Cuts below the root may leave exactly the minimum node size in the right child, as in GUIDE
- Interaction and linear-split tests are skipped on data with about 317 or more split variables, as in GUIDE
- Simple polynomial trees choose cuts and leaves as GUIDE does
- Regression selection tests group categorical and few-valued numeric variables as GUIDE does, pooling values seen once
- Numeric variables with a single observed value are not tested for selection, as in GUIDE
- Tree fitting ranks selection tests on GUIDE's 1-df chi-square scale, whose Wilson-Hilferty tails below 2e-6 can rank a test with a larger p-value first
- Selection quartile cuts stop at the first repeated cut, and a one-row group joins the largest group, as in GUIDE
- Importance trees group categorical and few-valued variables, cut interaction pairs and stop small or nearly pure nodes as GUIDE does
- Classification selection tests bin numeric variables at quantiles and group few-valued ones by value, as GUIDE does
- Interaction tests cut numeric variables at the node median, as GUIDE does

## [0.1.0] - 2026-10-27

### Added

- Experimental GUIDE classification and regression trees targeting GUIDE 46.3, with a CLI and Rust API
- `--threads` CLI option and `n_jobs` estimator parameter set the threads used for parallel fits
- Python package (`import guide`) with scikit-learn tree and forest estimators, feature roles and importance scores
- Python estimators accept periodic features, missing-value flags, logistic and dual-quantile losses, stepwise leaves, prediction truncation and validation pruning
- `guide.plot_tree` draws fitted trees with matplotlib
- Example notebooks comparing GUIDE with scikit-learn decision trees on its bundled datasets
- Example notebook comparing GUIDE bagging, forests and boosting with scikit-learn's ensembles
- Sphinx documentation for the Python package: user guide, API reference and the example notebooks
- Python wheels for Linux, macOS and Windows built and tested in CI, published to PyPI on version tags
- `pruning_loss` prunes classification trees and measures out-of-bag loss by log loss or Brier score instead of misclassification cost
- Experimental gradient boosting with GUIDE variable selection (`fit_boosting`, a `boosting` CLI section, `GuideBoostingRegressor` and `GuideBoostingClassifier`) for squared-error, Poisson and logistic regression and classification, with early stopping
- Multiclass trees split categorical predictors with more than 11 levels instead of rejecting them
- Missing-value flag variables (GUIDE M variables) for constant node models
- `exposures_from_csv` reads prediction exposures with line-numbered errors
- Per-subcommand `--help` output

### Changed

- Classification trees and forests that look ahead on interactions fit 3 to 7 times faster, with unchanged models
- Ensemble trees, cross-validation folds and importance permutations are fitted in parallel, with results independent of the thread count
- Pruning large trees is faster: the pruning sequence no longer copies the tree per stage, and held-out rows are routed once
- Variable selection and split search are faster and run in parallel at large nodes, with unchanged models
- Linear, polynomial and quantile-regression leaves fit faster, with unchanged models
- Squared-error regression trees with constant leaves fit about 2.5 times faster, with unchanged models
- Categorical splits put the side with fewer categories on the left, matching GUIDE; unseen categories may reach a different leaf than before
- Classification trees merge sibling leaves that predict the same class, matching GUIDE
- `min_gain = 0` accepts zero-gain splits on the selected variable, matching GUIDE
- With `min_gain = 0`, classification keeps splits that raise prior- or cost-adjusted impurity, matching GUIDE
- Linear quantile leaves need `p + 4` rows for a linear fit, matching GUIDE; smaller leaves are constant
- Poisson and quantile trees search GUIDE's fixed grid of cutpoints, Poisson children need a positive count, and quantile leaves average at exact ties, matching GUIDE
- Constant-leaf trees use the two-level lookahead for interaction pairs at every depth, with parent cuts on GUIDE's fixed grid, matching GUIDE more often
- Multiple-linear least-squares trees with numeric regressors use GUIDE's separate row minimums for split search and leaves, and keep the best split whatever its gain
- Poisson trees select split variables from Anscombe residual groups and quantile trees place zero residuals as GUIDE does; constant-response Poisson nodes are not split
- CSV parse errors report the line number and column name
- File I/O errors name the file that could not be read or written

### Removed

- R prediction-function export (`export --format r` and `FittedModel::to_r`)

### Fixed

- Blank lines in CSV input no longer cause a field-count error
- Bagged ensembles reject cross-validation pruning on bootstrap samples instead of under-pruning
