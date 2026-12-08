# Resume bullets (every number comes from reports/results/)

**A/B Testing & Uplift Modeling on 14M Users (Criteo)** | Python, PySpark, DuckDB, LightGBM, EconML, Streamlit

Links: [GitHub](https://github.com/nguyenphucbach/criteo-ab-uplift) · [Live app](https://criteo-ab-uplift-eezo9x3nhznxazeaiubmdy.streamlit.app)

- Processed a 14M-row randomized ad experiment with PySpark and DuckDB. DuckDB group-bys over
  Parquet ran in 0.22 s, against 9.5 s for pandas on CSV (43× faster, 5× less memory).
- Validated the experiment (SRM p = 0.999, max |SMD| 0.049) and estimated a 27% lift in visits
  (95% CI 26.2–28.0%). Detected a faint feature–treatment leak (randomization AUC 0.508), and
  showed that regression adjustment moves the effect estimate from 1.03 to 0.77 points.
- Simulated 1,000 A/A tests to show that daily peeking inflates false positives to 26%, and
  implemented an always-valid mSPRT that holds them at 2%.
- Built and compared 9 uplift models (S/T/X/DR-learners, causal forest, linear baselines). The
  best reached Qini 0.094 against −0.004 for random. Checked calibration with AIPW
  confidence intervals: 7 of 10 deciles fell inside them.
- Reproduced the Diemert et al. (2021) benchmark protocol and confirmed that separating strong
  uplift models takes more than 1M test users.
- Built a Streamlit targeting simulator: reaching the top 30% of users by predicted uplift
  captures 86% of incremental visits (2.9× random targeting).
- Packaged the statistics as a pip-installable library (abkit) with 38 tests, 99% coverage, and
  CI on GitHub Actions.

Pick 3–4 bullets for a one-page resume: the 1st, 2nd, 4th and 6th cover big data, inference,
modeling and impact.
