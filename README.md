# Who should see the ad? A/B testing and uplift modeling on 14M users

End-to-end analysis of **Criteo Uplift v2.1**, a randomized ad experiment with 13,979,592 users
(85% eligible for ads, 15% held out). The project covers big-data processing, experiment
validation, A/B inference, and uplift targeting.

**Headline:** ad eligibility raised visits by **27%** (95% CI 26.2–28.0%). Only **3.6%** of
eligible users actually saw an ad, and among them visit probability rose by **28.7 points**.
Targeting the **top 30%** of users by predicted uplift captures **86%** of all incremental
visits, **2.9×** as many as targeting 30% at random.

**Live app:** [Streamlit app](https://criteo-ab-uplift-eezo9x3nhznxazeaiubmdy.streamlit.app), a targeting simulator to pick the share of users to reach.

```mermaid
flowchart LR
    A[criteo.csv.gz<br/>3.2 GB, 14M rows] -->|abkit/ingest.py<br/>DuckDB or PySpark| B[(Parquet<br/>partitioned by treatment)]
    B --> C[01 Validation<br/>SRM, SMD, randomization AUC,<br/>compliance, power]
    C --> D[02 A/B analysis<br/>z-test, bootstrap, CUPED,<br/>CACE, Holm, peeking/mSPRT]
    B --> E[03 Uplift<br/>S/T/X-learner, class transf.<br/>Qini, AUUC]
    E --> F[Policy simulation<br/>+ SHAP + decile check]
    F --> G[Streamlit app]
    B --> H[04 Extensions<br/>paper reproduction, DR-learner,<br/>causal forest, conversion]
```

## Key results

**Experiment validity** ([notebook 01](notebooks/01_data_validation.ipynb))

| Check | Result | Pass |
|---|---|---|
| Sample ratio mismatch vs 85% design | treated share 85.0000%, p = 0.999 | ✅ |
| Covariate balance | max \|SMD\| = 0.049 (f3), all < 0.1 | ✅ |
| Randomization classifier | AUC 0.508 [0.507, 0.510] | ⚠️ small but real signal |
| Exposure in control | 0 users | ✅ |
| MDE at 80% power | visit 1.05%, conversion 4.76% relative | ✅ |

**A/B test** ([notebook 02](notebooks/02_ab_test_analysis.ipynb))

| Metric | Control | Treated | Relative lift (95% CI) | Holm p | Adjusted abs. lift | CACE |
|---|---|---|---|---|---|---|
| Visit | 3.820% | 4.854% | **+27.1%** [26.2%, 28.0%] | < 1e-300 | +0.77 pts (CI 10% narrower) | +28.7 pts |
| Conversion | 0.194% | 0.309% | **+59.4%** [54.4%, 64.7%] | 7e-179 | +0.10 pts | +3.2 pts |

- The Wald and bootstrap CIs agree to 4 decimal places.
- Regression adjustment moves the visit estimate from 1.03 to 0.77 points, more than sampling
  noise allows. Together with the 0.508 randomization AUC, this points to a faint
  feature–treatment leak. The paper says v2 removed the v1 leak, and its 300-sample test cannot
  see the remaining one (notebook 04). See the write-up.
- **Peeking:** checking an A/A test 30 times and stopping at p < 0.05 gives a **26.4%** false
  positive rate. An always-valid **mSPRT** keeps it at **2.0%**.

**Uplift models** (test set of 2.8M users, target = visit; [notebook 03](notebooks/03_uplift_modeling.ipynb))

| Model | Qini | AUUC | Uplift @10% | Uplift @30% |
|---|---|---|---|---|
| S-learner | **0.092** | 0.036 | 6.40 pts | 2.95 pts |
| Class transformation | 0.091 | 0.036 | 6.37 pts | 2.98 pts |
| X-learner | 0.091 | 0.036 | 6.27 pts | 2.98 pts |
| T-learner | 0.090 | 0.035 | 6.30 pts | 3.04 pts |
| Random | −0.004 | −0.002 | 0.85 pts | 0.99 pts |

All learners are within about 1 seed-SD of each other (S-learner Qini over 3 seeds: 0.093 ± 0.003).
Predicted uplift is close to calibrated: the top decile predicts +5.9 points and shows +6.4
(CI 5.9–6.8), so it slightly underestimates. Deciles 6–10 show no effect.

| Policy | Share of incremental visits | vs random |
|---|---|---|
| Top 10% | 62% | 6.2× |
| Top 20% | 77% | 3.9× |
| Top 30% | 86% | 2.9× |
| Top 50% | 96% | 1.9× |

*Scenario (assumed $0.002 per targeted user, $0.10 per visit; not Criteo data):* profit peaks
at k = 11%, at about $6.2k, while random targeting at the same k loses money.

| | |
|---|---|
| ![Qini curves](reports/figures/qini_curves.png) | ![Policy](reports/figures/policy.png) |
| ![Deciles](reports/figures/deciles.png) | ![Peeking](reports/figures/peeking.png) |

**Extensions** ([notebook 04](notebooks/04_extensions.ipynb))

*Reproducing Diemert et al. (2021).* We followed their Sec. 5.2 protocol: an 80/20 split,
linear Two-Model, CVT and MOM models, and a stratified 5-fold grid search.

| Check | Paper | Ours |
|---|---|---|
| Rows, treatment ratio, visit and conversion rates | 13,979,592; 85%; 4.70%; 0.29% | identical |
| Treatment predictability (C2ST, 300 samples) | p = 0.137 | p = 0.52 (at 14M rows: AUC 0.508, not random) |
| Log-loss gain over a dummy classifier, visit / conversion | 34.7% / 32.2% | 41.0% / 37.2% (LR), 45.8% / 37.4% (LightGBM) |
| Models separate from random | from about 1M test points | from 50k points |
| Best models separate from each other | from 1M points | not at 1M points (LightGBM vs Two-Model LR) |

| Model, paper protocol (2.8M test users) | Qini | Uplift @10% |
|---|---|---|
| S-learner (LightGBM) | **0.094** | 6.65 pts |
| Two-Model (LR) | 0.089 | 6.84 pts |
| MOM (Ridge) | 0.084 | 6.19 pts |
| CVT (LR) | 0.081 | 4.94 pts |
| Random | −0.004 | 1.07 pts |

The paper reports these results only as a plot, so there is no table to match number for
number. Its conclusion holds: telling strong uplift models apart takes millions of test users.

*Uncertainty on uplift.*
- **DR-learner** (Qini 0.087): the top decile is predicted at +6.3 points, and its AIPW estimate
  is +5.8 points (CI 5.4–6.1). In 7 of 10 deciles the prediction falls inside the AIPW 95% CI.
- **Causal forest** (EconML, 1M training rows; Qini 0.088): 21% of users have a 95% CI entirely
  above zero, and 0.05% entirely below. It shrinks the top decile, predicting +4.2 points where
  AIPW shows +5.9.

*Conversion uplift* (8,155 converters in the test set):

| Model | Qini (bootstrap 95% CI) | Uplift @10% |
|---|---|---|
| S-learner | **0.184** [0.149, 0.209] | 0.80 pts (overall ATE 0.12 pts) |
| X-learner | 0.155 [0.118, 0.183] | 0.76 pts |
| Random | 0.019 [0.006, 0.034] | 0.10 pts |

**Engine benchmark** (mean outcome by group over 14M rows, each engine in a fresh process,
Ubuntu 24.04 on WSL2, 16 cores; `python -m abkit.bench`):

| Engine | Time | Peak memory (Python process) |
|---|---|---|
| pandas, read CSV | 9.53 s | 855 MB |
| pandas, read Parquet | 0.41 s | 769 MB |
| DuckDB on Parquet | **0.22 s** | 163 MB |
| PySpark local[16] on Parquet | 5.39 s | 134 MB driver (+ JVM) |

Ingestion (CSV.gz to partitioned Parquet, 13,979,592 rows verified) takes 108 s with PySpark,
which has to read the unsplittable gzip on a single core, and 11 s with DuckDB. On one machine
DuckDB wins. Spark's job overhead only pays off when the data is spread across a cluster.

## How to run

```bash
python -m venv .venv && .venv/Scripts/activate      # or source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python -m abkit.ingest            # download (311 MB) + CSV -> Parquet, checks 13,979,592 rows
python -m abkit.bench             # engine benchmark
python notebooks/build.py         # executes the 4 notebooks, writes reports/results + figures
streamlit run app/streamlit_app.py
pytest -q
```

PySpark is optional (`pip install -r requirements-spark.txt`, Java 17;
`python -m abkit.ingest --engine spark`). On Windows, run it in WSL: native Windows Spark also
needs Hadoop's `winutils.exe` and `hadoop.dll`.

## Repo layout

`abkit/` is a small installable experimentation library (`pip install -e .`), with 38 tests and
99% coverage. See [docs/API.md](docs/API.md).

| Path | Contents |
|---|---|
| `abkit/ingest.py`, `abkit/bench.py` | CSV to Parquet (DuckDB or Spark), loader, engine benchmark |
| `abkit/checks.py` | SRM, SMD, randomization AUC, compliance |
| `abkit/ab_stats.py` | z-test, CIs, bootstrap, MDE, Lin/CUPED, CACE, Holm, peeking, mSPRT |
| `abkit/uplift.py` | S/T/X/DR-learners, class transformation, Qini/AUUC, deciles, AIPW segment effects |
| `abkit/paper.py` | Diemert et al. protocol: TM/CVT/MOM, grid search, separability, C2ST |
| `abkit/policy.py` | targeting and profit simulation |
| `notebooks/` | 4 executed notebooks, built by `build.py` |
| `app/` | Streamlit policy simulator |
| `reports/` | `writeup.md`, `results/`, `figures/` |
| `tests/` | pytest; Qini is checked against scikit-uplift |

## Data and citation

Criteo Uplift Prediction Dataset v2.1, used under Criteo's non-commercial terms. Downloaded
from the scikit-uplift mirror used by `sklift.datasets.fetch_criteo()`.

> Diemert, E., Betlei, A., Renaudin, C., Amini, M.-R. (2018). *A Large Scale Benchmark for Uplift
> Modeling.* AdKDD Workshop, KDD.
>
> Diemert, E., Betlei, A., Renaudin, C., Amini, M.-R., Gregoir, T., Rahier, T. (2021). *A Large Scale
> Benchmark for Individual Treatment Effect Prediction and Uplift Modeling.* arXiv:2111.10106.

The features are anonymized, so SHAP shows which `f` columns drive uplift (f3, f8, f6), not why.
