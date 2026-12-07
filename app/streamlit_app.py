"""Targeting policy simulator.  streamlit run app/streamlit_app.py

Reads the policy curve that notebook 03 computed on the held-out test set
(reports/results/policy_curve.csv), so the app needs no raw data or model."""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from abkit.policy import add_profit, best_k  # noqa: E402

RES = ROOT / "reports" / "results"

st.set_page_config(page_title="Uplift targeting simulator", layout="wide")
st.title("Who should see the ad?")
st.caption("Criteo Uplift v2.1 (13,979,592 users, randomized). Uplift model scored on a held-out "
           "20% test set and scaled to the full population. Dollar figures use your assumptions, "
           "not Criteo revenue.")

curve = pd.read_csv(RES / "policy_curve.csv")
board = pd.read_csv(RES / "leaderboard.csv")

with st.sidebar:
    st.header("Scenario")
    k = st.slider("Target the top k% by predicted uplift", 1, 100, 30)
    cost = st.number_input("Cost per targeted user ($)", 0.0, 1.0, 0.002, step=0.0005, format="%.4f")
    value = st.number_input("Value per incremental visit ($)", 0.0, 10.0, 0.10, step=0.01, format="%.2f")

prof = add_profit(curve, cost, value)
row = prof.loc[(prof.k - k / 100).abs().idxmin()]
best = best_k(prof)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Users targeted", f"{row.users_targeted / 1e6:.2f}M")
c2.metric("Incremental visits", f"{row.incremental_visits:,.0f}",
          f"{row.incremental_visits / row.random_incremental_visits - 1:+.0%} vs random")
c3.metric("Share of all incremental visits", f"{row.share_of_total_incremental:.0%}")
c4.metric("Profit (scenario)", f"${row.profit:,.0f}", f"${row.profit - row.random_profit:+,.0f} vs random")

st.info(f"Under these assumptions profit peaks at k = {best.k:.0%}: "
        f"${best.profit:,.0f} from {best.incremental_visits:,.0f} incremental visits.")

left, right = st.columns(2)
with left:
    st.subheader("Incremental visits")
    st.line_chart(prof.assign(k=prof.k * 100).set_index("k")[
        ["incremental_visits", "random_incremental_visits"]].rename(columns={
            "incremental_visits": "by uplift", "random_incremental_visits": "random"}),
        x_label="% of users targeted")
with right:
    st.subheader("Profit")
    st.line_chart(prof.assign(k=prof.k * 100).set_index("k")[["profit", "random_profit"]].rename(
        columns={"profit": "by uplift", "random_profit": "random"}), x_label="% of users targeted")

st.subheader("Model leaderboard (test set, target = visit)")
st.dataframe(board.drop(columns=["fit_s"], errors="ignore"), hide_index=True)
