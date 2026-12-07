# Who should see the ad? A/B testing and uplift modeling on 14M users

End-to-end analysis of **Criteo Uplift v2.1**, a randomized ad experiment with 13,979,592 users
(85% eligible for ads, 15% held out). The project covers big-data processing, experiment
validation, A/B inference, and uplift targeting.

**Headline:** ad eligibility raised visits by **27%** (95% CI 26.2–28.0%). Only **3.6%** of
eligible users actually saw an ad, and among them visit probability rose by **28.7 points**.
Targeting the **top 30%** of users by predicted uplift captures **86%** of all incremental
visits, **2.9×** as many as targeting 30% at random.

```mermaid
flowchart LR
    A[criteo.csv.gz<br/>3.2 GB, 14M rows] -->|abkit/ingest.py<br/>DuckDB or PySpark| B[(Parquet<br/>partitioned by treatment)]
    B --> C[01 Validation<br/>SRM, SMD, randomization AUC,<br/>compliance, power]
    C --> D[02 A/B analysis<br/>z-test, bootstrap, CUPED,<br/>CACE, Holm, peeking/mSPRT]
    B --> E[03 Uplift<br/>S/T/X-learner, class transf.<br/>Qini, AUUC]
    E --> F[Policy simulation<br/>+ SHAP + decile check]
    F --> G[Streamlit app]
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
  noise allows. Together with the 0.508 randomization AUC, this suggests the pooled tests differ
  in treatment ratio and base rate. See the write-up.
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
Predicted uplift is well calibrated: the top decile predicts +5.9 points and shows +6.4
(CI 5.9–6.8). Deciles 6–10 show no effect.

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
pip install -r requirements.txt
python -m abkit.ingest            # download (311 MB) + CSV -> Parquet, checks 13,979,592 rows
python -m abkit.bench             # engine benchmark
python notebooks/build.py       # executes the 3 notebooks, writes reports/results + figures
streamlit run app/streamlit_app.py
pytest -q
```

PySpark is optional (`pip install -r requirements-spark.txt`, Java 17;
`python -m abkit.ingest --engine spark`). On Windows, run it in WSL: native Windows Spark also
needs Hadoop's `winutils.exe` and `hadoop.dll`.

## Repo layout

```
abkit/ingest.py CSV -> Parquet (DuckDB / Spark), loader     abkit/checks.py  SRM, SMD, randomization AUC, compliance
abkit/ab_stats.pyz-test, CIs, bootstrap, MDE, Lin/CUPED,     abkit/uplift.py  meta-learners, Qini/AUUC, deciles
                CACE, Holm, peeking, mSPRT                  abkit/policy.py  targeting + profit simulation
notebooks/      3 executed notebooks (built by build.py)    app/            Streamlit policy simulator
reports/        writeup.md, results/*.csv|json, figures/    tests/          pytest (Qini checked against scikit-uplift)
```

## Data and citation

Criteo Uplift Prediction Dataset v2.1, used under Criteo's non-commercial terms. Downloaded
from the scikit-uplift mirror used by `sklift.datasets.fetch_criteo()`.

> Diemert, E., Betlei, A., Renaudin, C., Amini, M.-R. (2018). *A Large Scale Benchmark for Uplift
> Modeling.* AdKDD Workshop, KDD.

The features are anonymized, so SHAP shows which `f` columns drive uplift (f3, f8, f6), not why.
