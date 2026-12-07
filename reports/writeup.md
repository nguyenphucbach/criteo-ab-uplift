# Who should see the ad? Measuring and targeting ad incrementality on 14M users

## Problem

An advertiser wants to know two things: whether showing ads causes more visits, and which users
it should spend its ad budget on. Criteo's Uplift v2.1 dataset answers the first question by
design. It comes from incrementality tests in which a random 15% of 13,979,592 users were held
out from ad targeting. The second question needs a model of *individual* effects (uplift),
judged on data where we never see the same user both treated and untreated.

## Data and engineering

- **Source:** the 3.2 GB CSV (311 MB gzipped). It is converted once to Parquet partitioned by
  treatment: 141 MB, with the row count asserted.
  - DuckDB does this in 11 s (`python -m abkit.ingest`).
  - PySpark local mode on WSL2 takes 108 s (`--engine spark`), because gzip cannot be split and
    the CSV read runs on one core.
- **Analysis access:** all analysis reads Parquet through DuckDB. Benchmark for a group-by over
  all rows, each engine in a fresh process:

  | Engine | Time | Peak memory |
  |---|---|---|
  | DuckDB | 0.22 s | 163 MB |
  | pandas on Parquet | 0.41 s | 769 MB |
  | Spark local[16] | 5.4 s | 134 MB driver, plus the JVM |
  | pandas reading the CSV | 9.5 s | 855 MB |

  On a single machine, Spark's job overhead dominates. Its value is in scaling out to a cluster.
- **Code:** statistics live in the installable `abkit` package as tested functions (38 tests,
  99% coverage). The Qini/AUUC code is
  checked against scikit-uplift, the CI code against statsmodels, and coverage against
  simulation. Notebooks only call them.

## Is the experiment valid?

- **Sample ratio.** The treated share is 85.0000% (χ² p = 0.999 against the 85% design). The
  project plan quoted 84.6%; tested against that number, the experiment would wrongly "fail"
  SRM (p ≈ 0). The expected ratio has to come from the design.
- **Balance.** All twelve features have |SMD| < 0.05.
- **Randomization classifier.** It reaches AUC 0.508 [0.507, 0.510]. The signal is tiny, but at
  this sample size it is not zero.
- **Compliance.** Nobody in control was exposed, and 3.6% of the treated saw an ad, so
  non-compliance is one-sided.
- **Power.** The minimum detectable effects are 1.05% relative for visit and 4.8% for conversion.

## How large is the effect?

- **Intent-to-treat.**
  - Visit: from 3.82% to 4.85%, **+27.1%** relative (95% CI 26.2–28.0%).
  - Conversion: from 0.194% to 0.309%, **+59.4%** (54.4–64.7%).
  - Wald and percentile-bootstrap CIs agree. Both effects survive Holm correction.
- **Regression adjustment.** Adjusting for f0–f11 (Lin's estimator, a CUPED analogue since there
  is no pre-period metric) narrows the visit CI by 10%. It also lowers the estimate from 1.03 to
  0.77 points, a shift several standard errors wide.
  - In a single clean randomization, adjustment should not move the estimate this much.
  - Our reading: features carry a faint trace of treatment (AUC 0.508). The dataset pools
    several tests. Diemert et al. (2021) say v2 subsampled every test to one treatment ratio
    to remove the v1 leak, and their 300-sample C2ST finds nothing (we reproduce p = 0.52).
    At 14M rows, though, the residual is detectable, and adjustment removes the part of the
    raw difference that it explains. The cause cannot be pinned down without a test ID.
  - We report the adjusted figure as the more conservative estimate. Every version is strongly
    positive.
- **Effect of seeing an ad (CACE).** Comparing exposed with unexposed users is biased, because
  exposure happens after randomization. Using assignment as an instrument for exposure gives
  **+28.7 points** of visit probability for users who actually saw an ad (CI 27.9–29.5). The
  matching figure for conversion is +3.2 points.
- **Peeking.** Simulated A/A tests on real control-group outcomes, with 30 interim looks and
  stopping at the first p < 0.05, produce a **26.4%** false positive rate. A normal-mixture
  mSPRT gives 2.0%, below the nominal 5%. A single test at the end gives 6.0% (Monte Carlo noise ±1.5%).

## Whom to target

- **Setup.** The data was split 60/20/20, stratified on treatment × visit, and models were
  scored once on the 2.8M-user test set. Four meta-learners with LightGBM base models were
  compared: S, T, X, and a propensity-weighted transformed outcome (the class transformation
  generalized to the 85/15 split).
- **Model comparison.** All four reach a Qini coefficient of about 0.09, against −0.004 for
  random scores. The gaps between them are within seed-to-seed noise (S-learner: 0.093 ± 0.003
  over three seeds). Tuning on validation did not improve the test score.
- **Calibration.**
  - The top predicted-uplift decile is predicted at +5.9 points and observed at +6.4 points
    (CI 5.9–6.8).
  - Deciles 6–10 are indistinguishable from zero.
  - The effect is concentrated: **the top 10% of users yield 62% of all incremental visits, and
    the top 30% yield 86% (2.9× random targeting).**
- **Cost scenario.** Assume $0.002 per targeted user and $0.10 per visit; these are assumptions,
  not Criteo data. Profit then peaks at targeting the top 11%. Random targeting at that budget
  loses money.
- **SHAP.** A surrogate model (R² = 0.995) ranks f3, f8 and f6 as the main drivers of predicted
  uplift. The features are anonymized, so this says where the signal lives, not what it means.

## Reproducing the benchmark paper

We followed the uplift protocol of Diemert et al. (2021, Sec. 5.2) and compared our results with
theirs (notebook 04).

- **Protocol.**
  - Data: an 80/20 split.
  - Models: linear Two-Model (logistic regression), class-variable transformation (logistic
    regression) and modified outcome (ridge).
  - Tuning: the paper's grids, with a stratified 5-fold CV run on a 1M-row train subsample.
  - Evaluation: Qini on test subsamples from 1k to 2.8M users, 20 draws each.
- **Where we agree with the paper.**
  - Dataset facts (rows, 85% treatment, 4.70% visit and 0.29% conversion rates) are identical.
  - Their 300-sample C2ST finds no treatment signal, and neither does ours (p = 0.52).
  - Features predict outcomes well. We see slightly higher log-loss gains than their Table 4
    (41% and 37% with logistic regression, against 34.7% and 32.2%).
  - All models beat random from about 50k test users onward.
  - The strongest models (LightGBM S-learner, Qini 0.094, and Two-Model LR, 0.089) still cannot
    be told apart at 1M test users. This matches the paper's point that separating uplift
    models takes millions of observations.
- **Limits of the comparison.**
  - The paper reports these results only as a plot, with an AUUC variant it does not define.
  - It used 104 engineered features that the public file does not contain.
  - We therefore compare conclusions, not decimals.
  - Its "relative average uplift" row (68.7% / 37.2%) does not match the plain treated/control
    ratio (27.1% / 59.4%), so that row likely uses another definition.

## Uncertainty on uplift and conversion

- **DR-learner.** It is cross-fitted, and its final model is LightGBM. It reaches Qini 0.087.
  - Doubly robust (AIPW) scores, built on the test set from train-only outcome models, give
    each predicted-uplift decile an honest effect estimate with a CI.
  - The top decile is predicted at +6.3 points; its AIPW estimate is +5.8 points (5.4–6.1).
  - In 7 of 10 deciles the prediction lies inside the CI. The misses are near-zero deciles and
    a bottom decile predicted negative that is actually slightly positive.
- **Causal forest.** We used EconML, trained on 1M rows; it reaches Qini 0.088.
  - 21% of test users have a 95% CI entirely above zero, and almost none (0.05%) entirely below.
    The ad helps a minority of users clearly and hurts essentially no one.
  - The forest shrinks extremes: it predicts +4.2 points for the top decile, where AIPW shows
    +5.9.
- **Conversion uplift.** The test set has 8,155 converters.
  - The S-learner reaches Qini 0.184, with a bootstrap CI of 0.149–0.209.
  - Its top 10% show +0.80 points of conversion uplift, against an overall ATE of 0.12 points.
  - The model ranking is less stable than for visits, and the CIs overlap.
  - Random scores also come out slightly positive (0.019). This is a reminder to read rare-outcome
    Qini values against the random baseline.

## Limitations

- The pooled-test structure may affect both the ATE and the uplift labels. A per-test analysis
  would need the test ID, which the public data does not include.
- Rebuilding the Parquet does not keep row order, so random splits and the randomization AUC
  move slightly between rebuilds (for example, AUC 0.508–0.510). Conclusions do not change.
- Dollar figures are scenarios only.

## Reproduce

```
python -m abkit.ingest
python notebooks/build.py
streamlit run app/streamlit_app.py
```

*Data:* Diemert et al. (2018), *A Large Scale Benchmark for Uplift Modeling*, AdKDD.
Diemert et al. (2021), *A Large Scale Benchmark for Individual Treatment Effect Prediction and
Uplift Modeling*, arXiv:2111.10106. Non-commercial use.
