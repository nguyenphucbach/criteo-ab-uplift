# abkit API

Install from the repo root: `pip install -e ".[data,dev]"`. Every function below has tests in
`tests/`, with 99% line coverage; the Spark code paths need Java and are excluded.

## `abkit.checks`: is the experiment valid?

| Function | Returns |
|---|---|
| `srm_test(n_treated, n_total, expected_share)` | χ² sample-ratio-mismatch test: observed share, χ², p-value |
| `smd(X, t)` | Standardized mean difference per column (flag \|SMD\| > 0.1) |
| `randomization_auc(X, t, seed=0, max_rows=2_000_000)` | Holdout AUC of a classifier predicting `t` from `X`, with a Hanley–McNeil 95% CI. About 0.5 means random |
| `compliance(t, exposure)` | Exposure counts and rates by arm |

## `abkit.ab_stats`: inference

| Function | Returns |
|---|---|
| `two_proportion_test(x_t, n_t, x_c, n_c, alpha=0.05)` | Pooled z-test, Wald CI for the difference, delta-method CI for the relative lift |
| `bootstrap_diff_ci(x_t, n_t, x_c, n_c, n_boot=10_000)` | Percentile bootstrap CI (exact binomial shortcut for binary data) |
| `mde(p_c, n_t, n_c, alpha=0.05, power=0.8)` | Minimum detectable absolute and relative effect |
| `regression_adjusted_ate(y, t, X)` | Lin (2013) adjusted ATE with HC1 SEs, plus the unadjusted ATE and the CI-width reduction (CUPED-style) |
| `cace(y, t, d)` | Complier average causal effect (Wald IV) with a delta-method SE |
| `holm(p_values, alpha=0.05)` | Holm–Bonferroni adjusted p-values and decisions |
| `peeking_simulation(y, n_looks, n_sims, n_per_arm)` | A/A false-positive rate of stopping at the first p < α vs a single final test |
| `msprt_pvalues(diffs, ses, tau)` | Always-valid p-values (normal-mixture mSPRT) |
| `sequential_simulation(...)` | A/A false-positive rate: naive peeking vs mSPRT |

## `abkit.uplift`: learners and metrics

- **Learners:** `RandomModel`, `SLearner`, `TLearner`, `ClassTransformation`, `XLearner` and
  `DRLearner` share the interface `fit(X, y, t)` / `predict(X)`, which returns predicted uplift.
  Keyword arguments go to the LightGBM base learners.
- **Split:** `split(df, outcome, seed)` makes a 60/20/20 split stratified on treatment × outcome.
- **Curves:** `qini_curve(y, t, score)` and `uplift_curve(y, t, score)`.
- **Scores:** `qini_coefficient` and `auuc`, normalized as in scikit-uplift. They are 1 for the
  perfect ordering and about 0 for random.
- **Top-k:** `uplift_at_k(y, t, score, k)` and `evaluate(y, t, score)`.
- **Calibration:** `decile_table(y, t, score)` gives observed versus predicted uplift per
  predicted decile, with CIs.

## `abkit.policy`: targeting

- `policy_curve(y, t, score, ks, population)` gives incremental outcomes from targeting the top k
  by score versus k at random.
- `add_profit(curve, cost_per_user, value_per_visit)` and `best_k(curve)` evaluate a scenario.
  The costs are assumptions.

## `abkit.ingest` / `abkit.bench`: Criteo pipeline

- `python -m abkit.ingest [--engine duckdb|spark]` downloads the data and builds the partitioned
  Parquet, then asserts 13,979,592 rows.
- `load(sample=False, columns=None)` reads the Parquet through DuckDB.
- `python -m abkit.bench` benchmarks pandas, DuckDB and Spark, each in a fresh process.

## Example

```python
from abkit import ab_stats, checks
checks.srm_test(n_treated=11_882_655, n_total=13_979_592, expected_share=0.85)
ab_stats.two_proportion_test(x_t=576_824, n_t=11_882_655, x_c=80_105, n_c=2_096_937)
```
