"""Targeting policy simulation on a held-out test set.

Targeting the top k% by predicted uplift: incremental visits are estimated as
(treated rate - control rate) within that group times its size, then scaled to
the full population. Random targeting of k% gets k times the overall effect."""
from __future__ import annotations

import numpy as np
import pandas as pd


def policy_curve(y, t, score, ks=None, population: int | None = None) -> pd.DataFrame:
    y = np.asarray(y, dtype=float)
    t = np.asarray(t).astype(bool)
    ks = np.round(np.arange(0.05, 1.0001, 0.05), 2) if ks is None else np.asarray(ks)
    n = len(y)
    scale = (population or n) / n
    order = np.argsort(-np.asarray(score), kind="mergesort")
    cy_t = np.cumsum((y * t)[order])
    cn_t = np.cumsum(t[order])
    cy_c = np.cumsum((y * ~t)[order])
    cn_c = np.cumsum(~t[order])
    ate = y[t].mean() - y[~t].mean()
    total = ate * n
    rows = []
    for k in ks:
        m = int(np.ceil(k * n)) - 1
        uplift_k = cy_t[m] / cn_t[m] - cy_c[m] / cn_c[m]
        incr = uplift_k * (m + 1)
        rows.append({
            "k": float(k), "users_targeted": (m + 1) * scale,
            "incremental_visits": incr * scale, "random_incremental_visits": k * total * scale,
            "share_of_total_incremental": incr / total, "uplift_in_group": uplift_k,
        })
    return pd.DataFrame(rows)


def add_profit(curve: pd.DataFrame, cost_per_user: float, value_per_visit: float) -> pd.DataFrame:
    """Scenario profit (assumed costs, not real Criteo numbers)."""
    out = curve.copy()
    out["profit"] = out.incremental_visits * value_per_visit - out.users_targeted * cost_per_user
    out["random_profit"] = (out.random_incremental_visits * value_per_visit
                            - out.users_targeted * cost_per_user)
    return out


def best_k(curve: pd.DataFrame) -> pd.Series:
    return curve.loc[curve.profit.idxmax()]
