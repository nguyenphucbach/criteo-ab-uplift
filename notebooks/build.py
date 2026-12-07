"""Build and execute the three notebooks from the cell sources below.

    python notebooks/build.py            # all notebooks
    python notebooks/build.py 02         # just one

Notebooks only call tested functions in abkit/ and show results; every number they
print is also saved to reports/results/ for the README and the app."""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

HERE = Path(__file__).resolve().parent

SETUP = """\
import sys, json, warnings
sys.path.insert(0, '..')
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from abkit.ingest import ROOT, load, FEATURES, N_ROWS
RES = ROOT / 'reports' / 'results'; FIG = ROOT / 'reports' / 'figures'
RES.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
pd.set_option('display.float_format', lambda v: f'{v:.6g}')
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False})
def save(name, obj): (RES / f'{name}.json').write_text(json.dumps(obj, indent=2, default=float))
"""

NB01 = [
    ("md", "# 01 · Data validation\n\nIs the Criteo Uplift v2.1 experiment valid enough to read its results? "
           "This notebook checks the data, then runs the standard pre-analysis checks: sample ratio "
           "mismatch, covariate balance, a randomization classifier, non-compliance and power."),
    ("code", SETUP + "from abkit import checks, ab_stats\ndf = load()\nprint(f'{len(df):,} rows'); assert len(df) == N_ROWS"),
    ("md", "## Data dictionary\n\n| Column | Type | Meaning |\n|---|---|---|\n"
           "| `f0`–`f11` | float32 | Anonymized, randomly projected user features (no business meaning) |\n"
           "| `treatment` | int8 | 1 = eligible for ads, 0 = held-out control (randomized) |\n"
           "| `exposure` | int8 | 1 = actually saw an ad; post-randomization, only possible if treated |\n"
           "| `visit` | int8 | 1 = visited the advertiser's site during the test |\n"
           "| `conversion` | int8 | 1 = converted during the test |"),
    ("code", "summary = pd.DataFrame({'nulls': df.isna().sum(), 'min': df.min(), 'mean': df.mean(), 'max': df.max()})\n"
             "summary.to_csv(RES / 'summary.csv'); summary"),
    ("code", "by_group = df.groupby('treatment').agg(users=('visit', 'size'), visit_rate=('visit', 'mean'),\n"
             "    conversion_rate=('conversion', 'mean'), exposure_rate=('exposure', 'mean'))\n"
             "by_group.to_csv(RES / 'by_group.csv'); by_group"),
    ("md", "## Engine benchmark\n\nMean outcome by group over all 14M rows, each engine in a fresh process "
           "(`python -m abkit.bench`)."),
    ("code", "bench = pd.read_csv(RES / 'benchmark.csv'); bench"),
    ("md", "## 1. Sample ratio mismatch\n\nThe 85/15 split is by design, so the test compares the treated "
           "share with the documented share (84.6% in the plan; the Criteo paper describes 85%), not with 50%."),
    ("code", "n_t, n = int(df.treatment.sum()), len(df)\n"
             "srm = {s: checks.srm_test(n_t, n, s) for s in (0.846, 0.85)}\npd.DataFrame(srm).T"),
    ("md", "## 2. Covariate balance (standardized mean difference)"),
    ("code", "smd = checks.smd(df[FEATURES], df.treatment.values)\n"
             "fig, ax = plt.subplots(figsize=(6, 3.2))\n"
             "ax.barh(smd.index, smd.abs(), color='#4C72B0'); ax.axvline(0.1, color='#C44E52', ls='--', label='|SMD| = 0.1')\n"
             "ax.set_xlabel('|SMD| treated vs control'); ax.invert_yaxis(); ax.legend(frameon=False)\n"
             "fig.tight_layout(); fig.savefig(FIG / 'smd.png'); smd.to_frame().T"),
    ("md", "## 3. Randomization check\n\nIf assignment is random, features cannot predict `treatment`: "
           "holdout AUC should be ~0.5."),
    ("code", "rand = checks.randomization_auc(df[FEATURES], df.treatment.values); rand"),
    ("md", "## 4. Non-compliance"),
    ("code", "comp = checks.compliance(df.treatment.values, df.exposure.values); comp"),
    ("md", "## 5. Power: minimum detectable effect (80% power, alpha 0.05)"),
    ("code", "n_c = n - n_t\n"
             "power = {m: ab_stats.mde(df.loc[df.treatment == 0, m].mean(), n_t, n_c) for m in ('visit', 'conversion')}\n"
             "pd.DataFrame(power).T"),
    ("md", "## Verdict\n\nThe treated share is exactly the 85% design, so there is no SRM. The plan's 84.6% "
           "figure does not match the data (p ≈ 0), which shows why the expected ratio must come from "
           "the design, not from memory. Balance passes the usual |SMD| < 0.1 rule, but with 14M rows "
           "the randomization classifier finds a small, real signal (AUC 0.508). Treat the experiment "
           "as valid with one caveat: estimate effects with feature adjustment as a check (notebook 02)."),
    ("code", "max_smd = smd.abs().max()\n"
             "rows = [\n"
             " ('Row count', f'{n:,}', n == N_ROWS),\n"
             " ('SRM vs 85% design', f\"share {srm[0.85]['observed_share']:.4%}, p = {srm[0.85]['p_value']:.3g}\", srm[0.85]['p_value'] > 0.001),\n"
             " ('SRM vs 84.6% (plan)', f\"p = {srm[0.846]['p_value']:.3g}\", srm[0.846]['p_value'] > 0.001),\n"
             " ('Covariate balance', f'max |SMD| = {max_smd:.4f} ({smd.abs().idxmax()})', max_smd < 0.1),\n"
             " ('Randomization AUC', f\"{rand['auc']:.4f} [{rand['ci_low']:.4f}, {rand['ci_high']:.4f}]\", rand['auc'] < 0.55),\n"
             " ('Exposure in control', f\"{comp['exposed_in_control']} users\", comp['exposed_in_control'] == 0),\n"
             " ('Exposure among treated', f\"{comp['exposure_rate_treated']:.2%}\", True),\n"
             " ('MDE visit / conversion', f\"{power['visit']['mde_rel']:.2%} / {power['conversion']['mde_rel']:.2%} relative\", True),\n"
             "]\n"
             "verdict = pd.DataFrame(rows, columns=['check', 'result', 'pass'])\n"
             "verdict.to_csv(RES / 'validity.csv', index=False)\n"
             "save('validation', {'srm': srm, 'max_smd': max_smd, 'smd': smd.to_dict(), 'randomization': rand,\n"
             "                    'compliance': comp, 'mde': power})\n"
             "verdict"),
]

NB02 = [
    ("md", "# 02 · A/B test analysis\n\nIntent-to-treat effect of ad eligibility (`treatment`) on visits "
           "and conversions, with variance reduction, the effect of actually seeing an ad (CACE), "
           "multiple-testing correction and a peeking simulation."),
    ("code", SETUP + "from abkit import ab_stats\ndf = load()\nt = df.treatment.values.astype(bool)\nn_t, n_c = t.sum(), (~t).sum()"),
    ("md", "## 1. Average treatment effect: z-test, Wald CI, bootstrap CI"),
    ("code", "ate = {}\nfor m in ('visit', 'conversion'):\n"
             "    y = df[m].values\n"
             "    r = ab_stats.two_proportion_test(int(y[t].sum()), n_t, int(y[~t].sum()), n_c)\n"
             "    r['boot_low'], r['boot_high'] = ab_stats.bootstrap_diff_ci(int(y[t].sum()), n_t, int(y[~t].sum()), n_c)\n"
             "    ate[m] = r\npd.DataFrame(ate)"),
    ("md", "## 2. Variance reduction: regression adjustment (CUPED-style)\n\n"
           "The dataset has no pre-period outcome, so the pre-treatment features `f0`–`f11` play the "
           "role of the CUPED covariate (Lin 2013 estimator, robust SEs)."),
    ("code", "X = df[FEATURES].values\nadj = {m: ab_stats.regression_adjusted_ate(df[m].values, t, X) for m in ('visit', 'conversion')}\n"
             "pd.DataFrame(adj)"),
    ("md", "**Reading this.** In a clean randomized test, adjustment should narrow the CI but barely move "
           "the point estimate. Here the visit lift drops from about 1.03 to 0.77 points, far more than "
           "either CI allows. That matches notebook 01: features predict treatment slightly (AUC 0.508, "
           "CI excludes 0.5). Criteo v2.1 pools several incrementality tests. Diemert et al. (2021) say v2 subsampled every test to one treatment ratio to remove the v1 leak, and their 300-sample check finds nothing (notebook 04 reproduces that). At 14M rows a faint residual remains, and adjustment removes the part of the raw difference it explains. The cause cannot be pinned down without a test ID. The adjusted estimate is the more defensible one; both say the effect is positive and large."),
    ("md", "## 3. Effect of actually seeing an ad (CACE)\n\n`exposure` happens after randomization, so "
           "exposed vs unexposed is biased. Treatment is the instrument: CACE = ITT / exposure rate."),
    ("code", "cace = {m: ab_stats.cace(df[m].values, t, df.exposure.values) for m in ('visit', 'conversion')}\npd.DataFrame(cace)"),
    ("code", "naive = {m: df.loc[t & (df.exposure == 1), m].mean() - df.loc[~t, m].mean() for m in ('visit', 'conversion')}\n"
             "pd.DataFrame({'naive exposed - control': naive, 'CACE': {m: cace[m]['cace'] for m in cace}})"),
    ("md", "## 4. Multiple metrics: Holm correction"),
    ("code", "holm = dict(zip(ate, ab_stats.holm([ate[m]['p_value'] for m in ate]))); pd.DataFrame(holm)"),
    ("md", "## 5. Peeking: daily looks on A/A data\n\nThe dataset has no timestamps, so each simulation "
           "splits real control-group visits into two random arms of 100k users and \"looks\" after "
           "each of 30 equal daily batches. Stopping at the first p < 0.05 inflates false positives; "
           "an always-valid mSPRT does not."),
    ("code", "y0 = df.loc[~t, 'visit'].values\n"
             "peek = ab_stats.peeking_simulation(y0, n_looks=30, n_sims=1000, n_per_arm=100_000)\n"
             "seq = ab_stats.sequential_simulation(y0, n_looks=30, n_sims=1000, n_per_arm=100_000)\n"
             "peek, seq"),
    ("code", "fig, ax = plt.subplots(figsize=(5, 3))\n"
             "vals = [peek['fpr_fixed'], peek['fpr_peeking'], seq['fpr_msprt']]\n"
             "ax.bar(['single test\\nat the end', 'naive peeking\\n30 looks', 'mSPRT\\n30 looks'], vals, color=['#4C72B0', '#C44E52', '#55A868'])\n"
             "ax.axhline(0.05, color='k', ls='--', lw=1); ax.set_ylabel('false positive rate (A/A)')\n"
             "for i, v in enumerate(vals): ax.text(i, v + 0.005, f'{v:.1%}', ha='center')\n"
             "fig.tight_layout(); fig.savefig(FIG / 'peeking.png')"),
    ("md", "## Results"),
    ("code", "rows = []\nfor m in ('visit', 'conversion'):\n"
             "    a, r = ate[m], adj[m]\n"
             "    rows.append({'metric': m, 'control rate': a['p_control'], 'treated rate': a['p_treated'],\n"
             "        'abs lift': a['abs_lift'], 'rel lift': a['rel_lift'],\n"
             "        '95% CI (rel)': f\"[{a['rel_ci_low']:.2%}, {a['rel_ci_high']:.2%}]\",\n"
             "        'abs lift (adjusted)': r['ate'], 'rel lift (adjusted)': r['ate'] / a['p_control'],\n"
             "        '95% CI (abs, adjusted)': f\"[{r['ci_low']:.5f}, {r['ci_high']:.5f}]\",\n"
             "        'CI narrowed by adj.': r['ci_width_reduction'], 'p-value': a['p_value'],\n"
             "        'Holm p': holm[m]['p_adj'], 'CACE': cace[m]['cace'],\n"
             "        'decision': 'ship (significant lift)' if holm[m]['reject'] and a['abs_lift'] > 0 else 'no significant effect'})\n"
             "results = pd.DataFrame(rows); results.to_csv(RES / 'ab_results.csv', index=False)\n"
             "save('ab', {'ate': ate, 'adjusted': adj, 'cace': cace, 'holm': holm, 'peeking': peek, 'sequential': seq})\n"
             "results.T"),
]

NB03 = [
    ("md", "# 03 · Uplift modeling, targeting policy and explainability\n\n"
           "Who should see ads? Models predict each user's uplift on `visit`; we compare them on a "
           "held-out test set with Qini/AUUC, then simulate targeting the top k%."),
    ("code", SETUP + "import time\nfrom abkit import uplift, policy\n"
             "df = load()\ntrain, val, test = uplift.split(df, outcome='visit')\n"
             "del df\nprint(len(train), len(val), len(test))\n"
             "Xtr, ytr, ttr = train[FEATURES].values, train.visit.values, train.treatment.values\n"
             "Xva, yva, tva = val[FEATURES].values, val.visit.values, val.treatment.values\n"
             "Xte, yte, tte = test[FEATURES].values, test.visit.values, test.treatment.values"),
    ("md", "## 1. Leaderboard (test set, target = visit)"),
    ("code", "board, preds, fitted = [], {}, {}\nfor M in uplift.MODELS:\n"
             "    t0 = time.perf_counter(); m = M(seed=0).fit(Xtr, ytr, ttr)\n"
             "    preds[M.name] = s = m.predict(Xte); fitted[M.name] = m\n"
             "    board.append({'model': M.name, **uplift.evaluate(yte, tte, s), 'fit_s': time.perf_counter() - t0})\n"
             "    print(board[-1])\n"
             "board = pd.DataFrame(board).sort_values('qini', ascending=False)\nboard"),
    ("md", "## 2. Tune the best model on the validation set, check 3 seeds"),
    ("code", "best_name = board.iloc[0].model if board.iloc[0].model != 'Random' else board.iloc[1].model\n"
             "Best = next(M for M in uplift.MODELS if M.name == best_name)\n"
             "grid = [dict(num_leaves=31, n_estimators=300), dict(num_leaves=63, n_estimators=300),\n"
             "        dict(num_leaves=127, n_estimators=300), dict(num_leaves=63, n_estimators=600, learning_rate=0.03)]\n"
             "tune = []\nfor g in grid:\n"
             "    s = Best(seed=0, **g).fit(Xtr, ytr, ttr).predict(Xva)\n"
             "    tune.append({**g, 'val_qini': uplift.qini_coefficient(yva, tva, s)}); print(tune[-1])\n"
             "tune = pd.DataFrame(tune); best_params = {k: v for k, v in tune.loc[tune.val_qini.idxmax()].items() if k != 'val_qini' and pd.notna(v)}\n"
             "best_params = {k: (int(v) if float(v).is_integer() else float(v)) for k, v in best_params.items()}\n"
             "tune"),
    ("code", "seeds = []\nfor seed in (0, 1, 2):\n"
             "    m = Best(seed=seed, **best_params).fit(Xtr, ytr, ttr); s = m.predict(Xte)\n"
             "    seeds.append({'seed': seed, **uplift.evaluate(yte, tte, s)})\n"
             "    if seed == 0: best_model, best_score = m, s\n"
             "seeds = pd.DataFrame(seeds); seeds"),
    ("code", "tuned = {'model': f'{best_name} (tuned)', **uplift.evaluate(yte, tte, best_score)}\n"
             "board = pd.concat([board, pd.DataFrame([tuned])]).sort_values('qini', ascending=False)\n"
             "board.to_csv(RES / 'leaderboard.csv', index=False)\n"
             "save('uplift', {'best_model': best_name, 'best_params': best_params,\n"
             "                'seed_qini_mean': seeds.qini.mean(), 'seed_qini_sd': seeds.qini.std(), 'tuned': tuned})\n"
             "board"),
    ("code", "fig, ax = plt.subplots(figsize=(6.5, 4))\n"
             "for name, s in [*preds.items(), (f'{best_name} (tuned)', best_score)]:\n"
             "    x, q = uplift.qini_curve(yte, tte, s); step = max(1, len(x) // 400)\n"
             "    ax.plot(x[::step] / len(yte), q[::step], label=name, lw=2 if 'tuned' in name else 1)\n"
             "ax.set_xlabel('fraction of users targeted (by predicted uplift)'); ax.set_ylabel('incremental visits (Qini)')\n"
             "ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(FIG / 'qini_curves.png')"),
    ("md", "## 3. Targeting policy simulation\n\nIncremental visits from targeting the top k% by predicted "
           "uplift vs k% at random, scaled to the full 14M users."),
    ("code", "ks = np.round(np.arange(0.01, 1.0001, 0.01), 2)\n"
             "curve = policy.policy_curve(yte, tte, best_score, ks=ks, population=N_ROWS)\n"
             "curve.to_csv(RES / 'policy_curve.csv', index=False)\n"
             "curve[curve.k.isin([0.1, 0.2, 0.3, 0.5, 1.0])]"),
    ("code", "fig, ax = plt.subplots(figsize=(6, 3.8))\n"
             "ax.plot(curve.k * 100, curve.incremental_visits, label='target top k% by uplift', color='#4C72B0', lw=2)\n"
             "ax.plot(curve.k * 100, curve.random_incremental_visits, label='target k% at random', color='#999', ls='--')\n"
             "ax.set_xlabel('% of users targeted'); ax.set_ylabel('incremental visits (14M users)')\n"
             "ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG / 'policy.png')"),
    ("md", "### Cost scenario (assumption, not Criteo data)\n\nAssume serving ads to a user costs \\$0.002 "
           "and a visit is worth \\$0.10. Which k maximizes profit?"),
    ("code", "COST, VALUE = 0.002, 0.10\nprof = policy.add_profit(curve, COST, VALUE); bk = policy.best_k(prof)\n"
             "bk"),
    ("md", "## 4. Segment check: does observed lift follow predicted uplift?"),
    ("code", "dec = uplift.decile_table(yte, tte, best_score); dec.to_csv(RES / 'deciles.csv', index=False)\n"
             "fig, ax = plt.subplots(figsize=(6, 3.5))\n"
             "ax.errorbar(dec.decile, dec.observed, yerr=[dec.observed - dec.ci_low, dec.ci_high - dec.observed], fmt='o', capsize=3, label='observed (95% CI)')\n"
             "ax.plot(dec.decile, dec.predicted, 's--', label='predicted', color='#C44E52')\n"
             "ax.axhline(0, color='k', lw=0.8); ax.set_xlabel('predicted-uplift decile (1 = highest)'); ax.set_ylabel('visit uplift')\n"
             "ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG / 'deciles.png'); dec"),
    ("md", "## 5. SHAP: which features drive predicted uplift\n\nA LightGBM surrogate is fit to the best "
           "model's predicted uplift, then explained with TreeSHAP. The features are anonymized, so this "
           "says which `f` columns matter, not why."),
    ("code", "import shap, lightgbm as lgb\n"
             "rng = np.random.default_rng(0); idx = rng.choice(len(Xva), 200_000, replace=False)\n"
             "s_va = best_model.predict(Xva[idx])\n"
             "sur = lgb.LGBMRegressor(n_estimators=300, num_leaves=63, verbose=-1).fit(pd.DataFrame(Xva[idx], columns=FEATURES), s_va)\n"
             "r2 = sur.score(pd.DataFrame(Xva[idx], columns=FEATURES), s_va); print(f'surrogate R^2 = {r2:.3f}')\n"
             "sub = pd.DataFrame(Xva[idx[:20000]], columns=FEATURES)\n"
             "sv = shap.TreeExplainer(sur).shap_values(sub)\n"
             "shap.summary_plot(sv, sub, show=False, max_display=12); plt.gcf().set_size_inches(6.5, 4.5); plt.tight_layout(); plt.savefig(FIG / 'shap.png')\n"
             "imp = pd.Series(np.abs(sv).mean(0), index=FEATURES).sort_values(ascending=False); imp.to_csv(RES / 'shap_importance.csv'); imp"),
    ("md", "## Headline"),
    ("code", "row = lambda k: curve.loc[np.isclose(curve.k, k)].iloc[0]\n"
             "headline = {k: {'share': row(k).share_of_total_incremental, 'vs_random': row(k).incremental_visits / row(k).random_incremental_visits} for k in (0.1, 0.2, 0.3, 0.5)}\n"
             "save('policy', {'headline': headline, 'best_k': bk.to_dict(), 'cost_per_user': COST, 'value_per_visit': VALUE,\n"
             "                'surrogate_r2': r2, 'top_features': imp.head(3).to_dict()})\n"
             "print(f\"Targeting the top 30% by predicted uplift captures {headline[0.3]['share']:.0%} of incremental visits \"\n"
             "      f\"({headline[0.3]['vs_random']:.1f}x random targeting).\")"),
]

NB04 = [
    ("md", "# 04 · Extensions: reproducing the paper, uncertainty on uplift, conversion\n\n"
           "1. **Reproduce Diemert et al. (2021)** ([arXiv 2111.10106](https://arxiv.org/abs/2111.10106)): "
           "dataset facts, treatment predictability (their Table 3), outcome predictability (Table 4), and "
           "the uplift protocol of Sec. 5.2 (linear TM/CVT/MOM models, 80/20 split, stratified 5-fold grid "
           "search, separability over test sizes, their Fig. 4). The paper reports the uplift results only "
           "as a plot, so we compare protocols and conclusions, not a table of numbers.\n"
           "2. **Uncertainty on uplift:** a DR-learner with AIPW confidence intervals per segment, and a "
           "causal forest (EconML) with per-user intervals; is predicted uplift calibrated?\n"
           "3. **Conversion uplift** (the plan's stretch goal)."),
    ("code", SETUP + r'''import time
from sklearn.model_selection import train_test_split
from abkit import uplift, paper
df = load()
X_all, t_all = df[FEATURES].values, df.treatment.values
paper_res = {}'''),
    ("md", "## 1a. Dataset facts: paper vs this data"),
    ("code", r'''facts = pd.DataFrame({
    'paper (Table 1 / Sec. 3)': ['13,979,592', '85%', '4.70%', '0.29%', '68.7% / 37.2%'],
    'this data': [f'{len(df):,}', f'{t_all.mean():.2%}', f'{df.visit.mean():.2%}', f'{df.conversion.mean():.2%}',
                  f"{df.visit[t_all==1].mean()/df.visit[t_all==0].mean()-1:.1%} / {df.conversion[t_all==1].mean()/df.conversion[t_all==0].mean()-1:.1%}"],
}, index=['rows', 'treatment ratio', 'visit rate', 'conversion rate', 'relative avg. uplift (visit / conversion)'])
facts.to_csv(RES / 'paper_facts.csv'); facts'''),
    ("md", "Rows, treatment ratio and outcome rates match. The paper's relative average uplift "
           "(68.7% / 37.2%) does not match the plain (treated rate / control rate − 1) we get "
           "(27.1% / 59.4%); the paper does not define that row, so it likely uses a different formula."),
    ("md", "## 1b. Treatment predictability (paper Table 3: C2ST on 300 samples, p = 0.137)"),
    ("code", r'''c2 = paper.c2st(X_all, t_all, n_samples=300, n_rep=300)
paper_res['c2st'] = c2
pd.DataFrame({'paper (300 samples)': {'median loss, treatment': 0.42307, 'median loss, random': 0.42269, 'p-value': 0.13667},
              'ours (300 samples)': {'median loss, treatment': c2['median_loss_treatment'], 'median loss, random': c2['median_loss_random'], 'p-value': c2['p_value']}})'''),
    ("md", "At 300 samples both tests find nothing. With the full 14M rows (notebook 01) a classifier "
           "reaches AUC ≈ 0.508 with a CI that excludes 0.5: a leak too small for a 300-sample test to "
           "see, but real. The paper says v2 removed the v1 leak by subsampling every test to one "
           "treatment ratio; at full scale a faint signal remains."),
    ("md", "## 1c. Outcome predictability (paper Table 4: log-loss improvement over a dummy classifier)"),
    ("code", r'''import lightgbm as lgb
tr, te = train_test_split(np.arange(len(df)), train_size=0.8, random_state=0, stratify=2 * t_all + df.visit.values)
imp = {}
for m in ('visit', 'conversion'):
    y = df[m].values
    imp[m] = {'paper': {'visit': 34.74, 'conversion': 32.22}[m],
              'ours, logistic regression': paper.dummy_improvement(X_all[tr], y[tr], X_all[te], y[te]),
              'ours, LightGBM': paper.dummy_improvement(X_all[tr], y[tr], X_all[te], y[te],
                    lgb.LGBMClassifier(n_estimators=300, num_leaves=63, learning_rate=0.05, verbose=-1))}
paper_res['dummy_improvement'] = imp
pd.DataFrame(imp).T'''),
    ("md", "## 1d. Uplift protocol of Sec. 5.2\n\n80/20 split. Grid search with stratified 5-fold CV "
           "(treatment × visit), run on a 1M-row stratified subsample of the train set for time, then "
           "each model is refit on the full 11.2M-row train set. The paper's metric is a \"separate, "
           "relative\" AUUC whose formula it does not give; we report the Qini coefficient and AUUC as "
           "defined in scikit-uplift. The paper's raw features (4 continuous + 100 random projections of "
           "one-hot categoricals) are not in the public file, so all models use `f0`–`f11`."),
    ("code", r'''y = df.visit.values
Xtr, ytr, ttr, Xte, yte, tte = X_all[tr], y[tr], t_all[tr], X_all[te], y[te], t_all[te]
sub = np.random.default_rng(0).choice(len(tr), min(1_000_000, len(tr)), replace=False)
grids, scores = {}, {}
for Model, (param, grid) in paper.PAPER_MODELS.items():
    g = paper.grid_search(Model, param, grid, Xtr[sub], ytr[sub], ttr[sub]); grids[Model.name] = g
    best = g.loc[g.cv_qini.idxmax(), param]
    scores[Model.name] = Model(**{param: best}).fit(Xtr, ytr, ttr).predict(Xte)
    print(Model.name, param, best)
scores['S-learner (LightGBM)'] = uplift.SLearner(seed=0).fit(Xtr, ytr, ttr).predict(Xte)
scores['Random'] = np.random.default_rng(0).random(len(yte))
pd.concat(grids, names=['model']).reset_index(level=0)'''),
    ("code", r'''rep = pd.DataFrame({k: uplift.evaluate(yte, tte, s) for k, s in scores.items()}).T.sort_values('qini', ascending=False)
rep.to_csv(RES / 'paper_protocol.csv'); paper_res['protocol'] = rep.to_dict(); rep'''),
    ("code", r'''sizes = [1_000, 5_000, 50_000, 1_000_000, len(yte)]
sep = paper.separability(scores, yte, tte, sizes, n_rep=20)
sep.to_csv(RES / 'paper_separability.csv', index=False)
fig, ax = plt.subplots(figsize=(7, 4))
for i, (name, g) in enumerate(sep.groupby('model', sort=False)):
    x = np.arange(len(sizes)) + (i - 2) * 0.08
    ax.errorbar(x, g['mean'], yerr=[g['mean'] - g.low, g.high - g['mean']], fmt='o', capsize=3, label=name)
ax.set_xticks(range(len(sizes)), ['1k', '5k', '50k', '1M', f'{len(yte)/1e6:.1f}M (full)'])
ax.axhline(0, color='k', lw=0.8); ax.set_xlabel('test sample size'); ax.set_ylabel('Qini coefficient (95% band over 20 draws)')
ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(FIG / 'paper_separability.png')'''),
    ("code", r'''def overlap(size, a, b):
    g = sep[sep['size'] == size].set_index('model')
    return not (g.loc[a, 'low'] > g.loc[b, 'high'] or g.loc[b, 'low'] > g.loc[a, 'high'])
lin = [m for m in scores if m not in ('Random', 'S-learner (LightGBM)')]
sep_table = pd.DataFrame({s: {'best linear vs random overlap': overlap(s, rep.index[rep.index.isin(lin)][0], 'Random'),
                              'LightGBM vs best linear overlap': overlap(s, 'S-learner (LightGBM)', rep.index[rep.index.isin(lin)][0])}
                          for s in sorted(sep['size'].unique())[:-1]})
paper_res['separability'] = sep_table.to_dict(); save('paper', paper_res); sep_table'''),
    ("md", "**Reading this.** The paper's conclusion was that uplift models are indistinguishable "
           "below about 1M test points and separate only above that. The bands above test the same "
           "claim on our split; the table says at which size the intervals stop overlapping."),
    ("md", "## 2. Uncertainty on uplift\n\n### 2a. DR-learner and AIPW segment CIs\n\n"
           "Same 60/20/20 split as notebook 03. Doubly robust (AIPW) pseudo-outcomes on the *test* set, "
           "built from outcome models fit on train only, give an unbiased estimate of the average uplift "
           "in any group of test users, with a standard error. Grouping by predicted-uplift decile "
           "checks calibration with honest CIs."),
    ("code", r'''train, val, test = uplift.split(df, outcome='visit')
Xtr, ytr, ttr = train[FEATURES].values, train.visit.values, train.treatment.values
Xte, yte, tte = test[FEATURES].values, test.visit.values, test.treatment.values
t0 = time.perf_counter(); dr = uplift.DRLearner(seed=0).fit(Xtr, ytr, ttr); s_dr = dr.predict(Xte)
print(f'DR-learner fit {time.perf_counter()-t0:.0f}s', uplift.evaluate(yte, tte, s_dr))
tl = uplift.TLearner(seed=0).fit(Xtr, ytr, ttr)
psi = uplift.dr_pseudo_outcomes(yte, tte, tl.m0.predict_proba(Xte)[:, 1], tl.m1.predict_proba(Xte)[:, 1], ttr.mean())
dec = pd.qcut(-pd.Series(s_dr).rank(method='first'), 10, labels=False) + 1
seg = uplift.segment_effects(psi, dec.values).assign(predicted=pd.Series(s_dr).groupby(dec.values).mean())
seg.to_csv(RES / 'dr_segments.csv'); seg'''),
    ("code", r'''fig, ax = plt.subplots(figsize=(6, 3.6))
ax.errorbar(seg.index, seg.effect, yerr=[seg.effect - seg.ci_low, seg.ci_high - seg.effect], fmt='o', capsize=3, label='AIPW effect (95% CI)')
ax.plot(seg.index, seg.predicted, 's--', color='#C44E52', label='DR-learner prediction')
ax.axhline(0, color='k', lw=0.8); ax.set_xlabel('predicted-uplift decile (1 = highest)'); ax.set_ylabel('visit uplift')
ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG / 'dr_calibration.png')
covered = ((seg.ci_low <= seg.predicted) & (seg.predicted <= seg.ci_high)).mean()
print(f'{covered:.0%} of deciles have the prediction inside the AIPW 95% CI')'''),
    ("md", "### 2b. Causal forest (EconML) with per-user intervals\n\nTrained on a 1M-row subsample of "
           "train for time (the forest does not scale like LightGBM). Treatment is randomized, so the "
           "treatment model is the constant design propensity."),
    ("code", r'''from econml.dml import CausalForestDML
from sklearn.dummy import DummyClassifier
rng = np.random.default_rng(0); i_tr = rng.choice(len(Xtr), min(1_000_000, len(Xtr)), replace=False)
t0 = time.perf_counter()
cf = CausalForestDML(model_y=lgb.LGBMRegressor(n_estimators=200, num_leaves=63, verbose=-1),
                     model_t=DummyClassifier(strategy='prior'), discrete_treatment=True,
                     n_estimators=200, min_samples_leaf=500, max_samples=0.2, cv=2, random_state=0, n_jobs=-1)
cf.fit(ytr[i_tr], ttr[i_tr], X=Xtr[i_tr]); print(f'causal forest fit {time.perf_counter()-t0:.0f}s')
s_cf = cf.effect(Xte).ravel()
i_te = rng.choice(len(Xte), min(200_000, len(Xte)), replace=False)
lo, hi = cf.effect_interval(Xte[i_te], alpha=0.05)
lo, hi = lo.ravel(), hi.ravel()
cf_res = {**uplift.evaluate(yte, tte, s_cf), 'share_ci_above_0': float((lo > 0).mean()),
          'share_ci_below_0': float((hi < 0).mean()), 'median_ci_width': float(np.median(hi - lo))}
cf_res'''),
    ("code", r'''dec_cf = pd.qcut(-pd.Series(s_cf).rank(method='first'), 10, labels=False) + 1
seg_cf = uplift.segment_effects(psi, dec_cf.values).assign(predicted=pd.Series(s_cf).groupby(dec_cf.values).mean())
seg_cf.to_csv(RES / 'cf_segments.csv')
board_u = pd.DataFrame({'DR-learner': uplift.evaluate(yte, tte, s_dr), 'Causal forest (1M train)': cf_res}).T[['qini', 'auuc', 'uplift@10%', 'uplift@30%']]
save('uncertainty', {'dr': uplift.evaluate(yte, tte, s_dr), 'dr_deciles_covered': covered, 'causal_forest': cf_res,
                     'dr_top_decile': seg.iloc[0].to_dict(), 'cf_top_decile': seg_cf.iloc[0].to_dict()})
board_u'''),
    ("md", "## 3. Conversion uplift (stretch goal)\n\nConversions are rare (0.29%), so the test set holds only "
           "about 8k converters. Same learners, split stratified on treatment × conversion; a bootstrap "
           "over test users gives a CI on each Qini coefficient."),
    ("code", r'''del train, val, test
trc, vac, tec = uplift.split(df, outcome='conversion')
Xtr, ytr, ttr = trc[FEATURES].values, trc.conversion.values, trc.treatment.values
Xte, yte, tte = tec[FEATURES].values, tec.conversion.values, tec.treatment.values
print(f'{yte.sum():,} converters in test')
conv_scores = {M.name: M(seed=0).fit(Xtr, ytr, ttr).predict(Xte) for M in [*uplift.MODELS, uplift.DRLearner]}
rng = np.random.default_rng(0); boots = [rng.integers(0, len(yte), len(yte)) for _ in range(30)]
rows = []
for name, s in conv_scores.items():
    b = [uplift.qini_coefficient(yte[i], tte[i], s[i]) for i in boots]
    rows.append({'model': name, **uplift.evaluate(yte, tte, s), 'qini_ci_low': np.quantile(b, 0.025), 'qini_ci_high': np.quantile(b, 0.975)})
conv = pd.DataFrame(rows).sort_values('qini', ascending=False); conv.to_csv(RES / 'conversion_leaderboard.csv', index=False)
save('conversion', {'converters_in_test': int(yte.sum()), 'leaderboard': conv.to_dict('records')})
conv'''),
]

NOTEBOOKS = {"01": ("01_data_validation", NB01), "02": ("02_ab_test_analysis", NB02),
             "03": ("03_uplift_modeling", NB03), "04": ("04_extensions", NB04)}


def build(key: str) -> None:
    name, cells = NOTEBOOKS[key]
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell(s) if k == "md" else nbformat.v4.new_code_cell(s)
                for k, s in cells]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    ExecutePreprocessor(timeout=None, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(HERE)}})
    nbformat.write(nb, HERE / f"{name}.ipynb")
    print(f"wrote {name}.ipynb")


if __name__ == "__main__":
    for key in sys.argv[1:] or NOTEBOOKS:
        build(key)
