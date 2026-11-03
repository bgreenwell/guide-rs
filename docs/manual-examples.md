# GUIDE manual examples

This record compares guide-rs with native GUIDE 46.3 on the examples in the GUIDE 46.1 manual that guide-rs can express. Unlike the acceptance corpus, these examples use the manual's real datasets: larger samples, many missing values, flags and wide feature sets. They are a broad check rather than an acceptance gate, and the mismatches below are open work, not accepted differences.

## Method

`tools/compare_manual_examples.py` runs each batch input in `tests/fixtures/manual-examples/` (see its README for provenance) under native GUIDE, translates it into a guide-rs configuration, fits and predicts on the same data, and counts the training rows whose predictions agree (class labels exactly; numbers to a relative 1e-4).

- **Unpruned** mode rewrites each batch file to grow the tree without pruning. Growth is deterministic, so this mode is an exact comparison.
- **Pruned** mode keeps the manual's cross-validation. GUIDE draws its folds from its own random stream, so these results show broad agreement only (see [native CV differences](native-cv-difference.md)).

Translation details:

- GUIDE's defaults for depth and minimum node size come from the native report.
- `min_gain` is 0.
- Interaction tests are off when the report says native skipped them.
- Poisson fitted values are compared as rates (counts divided by exposure).
- Prediction truncation is off for stepwise and polynomial leaves, since guide-rs truncates only multiple-linear predictions.

## Results

Recorded 2026-11-02 at revision `guide-rs-0.1-experimental-reference29`. Each row shows training rows agreeing, then terminal nodes as native / guide-rs; parenthesized values are from reference28 where they changed.

| Example | Manual | Unpruned rows | Unpruned leaves | Pruned rows | Pruned leaves |
|---|---|---|---|---|---|
| `fish-constant` | 4.1 | 154/159 (152) | 10 / 12 | 156/159 (154) | 8 / 9 |
| `fish-lda` | 4.2 | 159/159 | 1 / 1 | 159/159 | 1 / 1 |
| `ce-classification` | 5.1 | 3295/3965 (3267) | 63 / 40 (39) | 3371/3965 (3341) | 20 / 37 (36) |
| `ce-constant` | 6.1 | 1603/2487 (1572) | 65 / 62 | 2487/2487 | 9 / 9 |
| `ce-polynomial` | 6.2 | 144/2487 (25) | 37 / 33 (25) | 0/2487 | 1 / 4 |
| `ce-stepwise` | 6.3 | 325/2487 | 1 / 1 | not completed | 1 / - |
| `ce-quantile` | 7.1 | 2483/2487 (1397) | 49 / 49 (52) | 1467/2487 (1306) | 24 / 24 |
| `ce-quantile-linear` | 7.2 | 65/2487 | 33 / 18 | 26/2487 (not completed) | 10 / 13 (-) |
| `ce-two-quantiles` | 7.3 | 1656/2487 (2) | 72 / 80 (86) | 0/2487 | 4 / 24 (20) |
| `nhtsa-polynomial` | 8.1 | 2/3276 (1) | 73 / 56 (60) | 0/3276 | 10 / 1 |
| `solder-poisson` | 9.1 | 587/720 (277) | 116 / 113 (172) | 600/720 (342) | 28 / 31 (48) |
| `solder-poisson-linear` | 9.2 | 8/720 (12) | 56 / 61 (60) | 720/720 | 3 / 3 |
| `lungcancer-poisson-offset` | 9.3 | 49/920 (82) | 56 / 25 (16) | 920/920 | 3 / 3 |

Row counts are low wherever the trees first differ near the root, however close the rest is, and pruned counts also depend on GUIDE's random folds. The two falls at reference29 are of this kind: `lungcancer-poisson-offset` and `solder-poisson-linear` both moved closer to native in structure while agreeing on fewer rows. The first agrees on 3 internal nodes instead of 2, with 0 variable differences instead of 2, and the second has 0 variable differences instead of 1; both still first differ at a categorical cut at node 2, so few rows reach a matching leaf either way. The pruned `ce-two-quantiles` tree keeps 24 leaves against native's 4, and whether its folds account for that has not been checked.

The pruned `ce-stepwise` fit does not finish within the 1800-second timeout. The full tree is a single leaf, but each of the ten CV folds grows a stepwise tree, and that is slow on 2487 rows with 383 numeric, 48 categorical and 116 flag variables. The pruned `ce-quantile-linear` fit finishes within 1800 seconds, though not within the 900 allowed in the reference28 run: since reference28 the scan evaluates as many cuts as native does (100 against 40 at the root, 99 against 23 at the next node), each with linear programs for both children.

The importance example (`rhc-importance`, manual section 16.1) compares the variables above GUIDE's 95% and 99% thresholds (its groups A and B) and the rank correlation of the scores. Its permutations come from different random streams, so the sets are not expected to match exactly; see [importance validation](importance-validation.md#manual-example-rhc-2026-11-01).

| Example | Manual | Above 95%, native / guide-rs | Same side of 95% | Above 99%, native / guide-rs | Rank correlation |
|---|---|---|---|---|---|
| `rhc-importance` | 16.1 | 37 / 43 | 47/53 | 32 / 41 | 0.986 |

## Known causes

These are tracked in the [coverage checklist](coverage.md):

- **Linear splits.** Native's classification fits (`fish-constant`, `ce-classification`, both with linear splits after univariate ones) and its classification importance trees (`rhc-importance`) make linear splits that guide-rs reproduces differently or not at all. The fish root ranking now matches native's exactly (reference27).
- **Selection tests of sparse variables.** Reference25 matched native's grouping of categorical and few-valued numeric variables, and reference26 its 1-df ranking scale, tied quartile cuts and one-row groups (see the [validation record](validation.md#selection-scale-tied-quantiles-and-importance-trees-2026-11-01)); together they bring the pruned CE least-squares tree into full agreement. Few-valued numeric variables in interaction tests are still binned as other numeric variables, unverified.
- **Polynomial categorical search above 11 levels.** Native cuts on two discriminant coordinates. guide-rs reproduces the first, the share of positive residuals, but not the second, a null direction of the eigenproblem. This is the first difference at the root of `nhtsa-polynomial` and accounts for node 6 of `ce-polynomial`; nodes 4, 5 and 7 of that tree also differ and have not been traced.
- **Categorical search with linear leaves or flags.** The search rules cover constant leaves and unflagged variables. `lungcancer-poisson-offset` and `solder-poisson-linear` first differ this way at node 2.
- **Selected variables with no admissible cut.** When every cut leaves a child without a positive count, native moves to the next variable and guide-rs ends the node (`solder-poisson` nodes 28 and 254). Variable differences at other `solder-poisson` nodes have not been traced.
- **Remaining two-quantile differences.** At `ce-two-quantiles` node 10, one of 431 selection keys differs (`PSU`: native 1.25, guide-rs 1.80) and diverts the tie sort; native's cut on `GASMOPQ` at node 69 is unexplained.
- **Variable selection in linear quantile trees** (`ce-quantile-linear`, from node 2).
- **Stepwise leaves.** Further stepwise parity is deferred: the root model already differs (325/2487 rows agree with a single leaf on both sides).

Examples omitted as unsupported: censored response (including importance scoring with one, section 16.2), multiresponse, longitudinal, treatment and propensity models, DIF scoring, and logistic regression with an E variable.

## Reproducing

```sh
cargo build --locked --release
python3 tools/compare_manual_examples.py --binary .reference/upstream/macos-arm64/guide --mode both
```

The first run downloads `datafiles.zip` (SHA-256 `8e734235...4e72`) into `.reference/manual-data/`. `--timeout` limits each native or guide-rs run (default 1800 seconds), and `--json` writes the results to a file.
