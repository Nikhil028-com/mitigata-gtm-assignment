"""Part C measurement: expected funnel, weekly scorecard template, stop/double rules."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def funnel(t, accounts: pd.DataFrame, n_accounts=300):
    act = t["activities"]
    calls = act[act.activity_type.eq("Call")]
    li = act[act.activity_type.eq("LinkedIn Message")]
    connect = calls.outcome.eq("Connected").mean()
    reply = li.outcome.eq("Replied").sum() / li.outcome.isin(["Sent", "Replied", "No reply", "Seen"]).sum()
    a = accounts.head(n_accounts)
    reached = 1 - (1 - connect) ** 3 * (1 - reply)         # 3 call attempts + LinkedIn sequence
    p_opp = a.p_opportunity.mean()
    p_win = a.p_win.mean()
    size = a.est_deal_inr.mean()
    rows = [
        ("Accounts in wave (top-ranked)", n_accounts, ""),
        ("Accounts reached (3 calls + LinkedIn)", n_accounts * reached, f"call connect {connect:.0%}, LinkedIn reply {reply:.0%}"),
        ("CRQ review meetings held", n_accounts * p_opp / 0.8, "assume 80% of meetings turn into a scoped opportunity"),
        ("Qualified opportunities created", n_accounts * p_opp, f"P(opportunity) averages {p_opp:.0%} in the list"),
        ("Deals won by 31 Mar", n_accounts * p_opp * p_win * a.p_close_by_mar.mean(), f"back-tested P(win) {p_win:.0%}"),
        ("Bookings by 31 Mar, gross (INR Cr)", a.account_expected_fy27_inr.sum() / C.CR, f"average deal {size/1e5:.1f} L"),
    ]
    return pd.DataFrame(rows, columns=["stage", "expected", "basis"]).round(1)


def weekly_scorecard_template(weeks=13):
    start = pd.Timestamp("2026-11-02")
    cols = ["week_starting", "accounts_touched", "calls_connected", "linkedin_replies", "crq_reviews_held",
            "opps_created", "opp_value_cr", "wins", "won_cr", "win_rate_closed", "avg_days_to_opp",
            "plan_opps_cumulative", "actual_opps_cumulative", "status (green/amber/red)"]
    df = pd.DataFrame({"week_starting": pd.date_range(start, periods=weeks, freq="7D").date})
    for c in cols[1:]:
        df[c] = ""
    df["plan_opps_cumulative"] = np.round(np.linspace(105 / weeks, 105, weeks)).astype(int)
    return df[cols]


RULES = pd.DataFrame([
    ("Week 4", "CRQ reviews held / accounts touched", "< 15%", "> 35%",
     "Stop: fix message or list before wave 2. Double: add wave 2 early and pull 2 SDRs onto it."),
    ("Week 6", "Qualified opps from top-100 accounts", "< 20", "> 45", "Stop below floor; double above ceiling."),
    ("Week 8", "Win rate on closed motion deals", "< 35%", "> 60%",
     "Below floor: tighten scoring weights to propensity; above: extend to accounts 301-600."),
    ("Every week", "Motion bookings vs forecast line in Part A", "< 70% of plan for 2 weeks", "> 120% for 2 weeks",
     "Update the forecast range and the board commit line."),
], columns=["checkpoint", "metric", "stop_if", "double_if", "action"])
