"""FY27 landing forecast: backtested stage conversion + new-pipeline run-rate.

Method (a board member can recompute it from outputs/forecast_*.csv):

  FY27 landing = Booked YTD (Apr-Oct, reconciles to Finance)
               + Sum over open deals of  clean_amount x P(win within 5 months | stage, pod)
               + New deals created Nov-Mar that also close by 31 Mar  (run-rate)

  * P(win | stage, pod) is not the CRM stage probability. It is measured by
    rebuilding the pipeline at past month-ends from Stage History and checking
    what share of value was actually won in the next 5 months (backtest).
  * Base = average of the most recent BASE_WINDOWS windows. Low / high = the
    worst / best window, applied to both the pipeline and the new-deal term.
  * Timing (which month a win lands in) uses the backtest's month-offset mix.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

HORIZON = 5                         # Nov..Mar
BASE_WINDOWS = 4                    # most recent windows used for the base case
SHRINK_K = 40                       # deals; pod-stage rate shrinks to stage rate


def _stage_at(sh: pd.DataFrame, t: pd.Timestamp) -> pd.Series:
    s = sh[(sh.entered_date <= t) & ((sh.exited_date > t) | sh.exited_date.isna())]
    return s.sort_values("entered_date").groupby("deal_id").stage.last()


def backtest(deals: pd.DataFrame, sh: pd.DataFrame, snap: pd.Timestamp):
    """Rebuild open pipeline at each past month-end and measure 5-month outcomes."""
    d = deals[deals.is_valid].set_index("deal_id")
    sh = sh[sh.deal_id.isin(d.index)]
    last = (snap - pd.DateOffset(months=HORIZON)).to_period("M").to_timestamp("M")
    ends = pd.date_range(end=last, periods=8, freq="ME")
    rows, new_rows = [], []
    for t in ends:
        end = t + pd.DateOffset(months=HORIZON)
        st = _stage_at(sh, t)
        st = st[st.isin(C.OPEN_STAGES)]
        o = d.loc[st.index].assign(stage_t=st, window=t)
        o["won"] = (o.stage == "Closed Won") & (o.close_date > t) & (o.close_date <= end)
        o["offset"] = np.where(o.won, ((o.close_date.dt.year - t.year) * 12 + o.close_date.dt.month - t.month), 0)
        rows.append(o.reset_index()[["deal_id", "window", "pod", "stage_t", "amount_inr", "won", "offset"]])
        nw = d[(d.create_date > t) & (d.stage == "Closed Won") & (d.close_date <= end)]
        off = (nw.close_date.dt.year - t.year) * 12 + nw.close_date.dt.month - t.month
        new_rows.append(nw.assign(window=t, offset=off).reset_index()[["deal_id", "window", "pod", "amount_inr", "offset"]])
    return pd.concat(rows), pd.concat(new_rows), ends


def run(t: dict, out_dir=C.OUT_DIR):
    deals, sh = t["deals"], t["stage_history"].copy()
    snap = pd.Timestamp(t["_meta"].snapshot_date.iloc[0])
    for c in ["entered_date", "exited_date"]:
        sh[c] = pd.to_datetime(sh[c])
    bt, bt_new, ends = backtest(deals, sh, snap)
    bt["won_val"] = bt.amount_inr.where(bt.won, 0)

    # ---- window-level conversion (for the range) -------------------------
    win = bt.groupby("window").agg(open_val=("amount_inr", "sum"), won_val=("won_val", "sum"))
    win["conv"] = win.won_val / win.open_val
    win["new_won"] = bt_new.groupby("window").amount_inr.sum()
    win = win.fillna(0)
    recent = win.index[-BASE_WINDOWS:]

    # ---- stage x pod rates on recent windows, shrunk to stage rate ---------
    r = bt[bt.window.isin(recent)]
    stage = r.groupby("stage_t").agg(v=("amount_inr", "sum"), w=("won_val", "sum"), n=("deal_id", "size"))
    stage["rate"] = stage.w / stage.v
    sp = r.groupby(["pod", "stage_t"]).agg(v=("amount_inr", "sum"), w=("won_val", "sum"), n=("deal_id", "size")).reset_index()
    sp["stage_rate"] = sp.stage_t.map(stage.rate)
    sp["raw_rate"] = sp.w / sp.v
    sp["rate"] = (sp.n * sp.raw_rate.fillna(0) + SHRINK_K * sp.stage_rate) / (sp.n + SHRINK_K)
    for s in C.LATE_STAGES:                     # PO / invoice stages: ~certain
        sp.loc[sp.stage_t == s, "rate"] = stage.loc[s, "rate"] if s in stage.index else 1.0

    # ---- timing mix --------------------------------------------------------
    late = r.stage_t.isin(C.LATE_STAGES + ["Negotiation"])
    def mix(df, wcol):
        m = df[df[wcol] > 0].groupby("offset")[wcol].sum()
        m = m.reindex(range(1, HORIZON + 1), fill_value=0)
        return m / m.sum()
    mix_late = mix(r[late], "won_val")
    mix_early = mix(r[~late], "won_val")
    rn = bt_new[bt_new.window.isin(recent)]
    mix_new = mix(rn.assign(v=rn.amount_inr), "v")

    # ---- apply to the open pipeline at the snapshot -------------------------
    op = deals[deals.is_valid & deals.stage.isin(C.OPEN_STAGES)].copy()
    op = op.merge(sp[["pod", "stage_t", "rate"]].rename(columns={"stage_t": "stage"}), on=["pod", "stage"], how="left")
    op["rate"] = op.rate.fillna(op.stage.map(stage.rate)).fillna(0)
    op["amount_inr"] = op.amount_inr.fillna(0)
    op["expected_inr"] = op.amount_inr * op.rate
    op["crm_weighted_inr"] = op.amount_inr * op.stage_probability_clean

    months = pd.date_range(snap + pd.Timedelta(days=1), periods=HORIZON, freq="MS")
    base_conv = win.loc[recent, "conv"].mean()
    scen = {"low": win.conv.min() / base_conv, "base": 1.0, "high": win.conv.max() / base_conv}
    new_by_pod = rn.groupby("pod").amount_inr.sum() / BASE_WINDOWS     # per 5-month window
    new_base = new_by_pod.sum()
    new_scen = {"low": win.new_won.loc[recent].min() / new_base, "base": 1.0,
                "high": win.new_won.loc[recent].max() / new_base}

    ytd = deals[deals.is_valid & deals.stage.eq("Closed Won") & (deals.fy == "FY27")]
    booked_pod = ytd.groupby("pod").amount_inr.sum()
    pods = sorted(set(booked_pod.index) | set(op.pod.dropna()))
    rows = []
    for pod in pods:
        p = op[op.pod == pod]
        late_p = p[p.stage.isin(C.LATE_STAGES + ["Negotiation"])].expected_inr.sum()
        early_p = p[~p.stage.isin(C.LATE_STAGES + ["Negotiation"])].expected_inr.sum()
        nb = new_by_pod.get(pod, 0)
        for i, mth in enumerate(months, start=1):
            rows.append(dict(pod=pod, month=mth,
                             from_pipeline=late_p * mix_late.get(i, 0) + early_p * mix_early.get(i, 0),
                             from_new_deals=nb * mix_new.get(i, 0)))
    fm = pd.DataFrame(rows)
    out = {}
    for s in scen:
        x = fm.copy()
        x["from_pipeline"] *= scen[s]
        x["from_new_deals"] *= new_scen[s]
        x["forecast_inr"] = x.from_pipeline + x.from_new_deals
        out[s] = x
    base = out["base"]

    by_pod = pd.DataFrame({
        "booked_ytd_cr": booked_pod / C.CR,
        "open_pipeline_cr": op.groupby("pod").amount_inr.sum() / C.CR,
        "from_pipeline_cr": base.groupby("pod").from_pipeline.sum() / C.CR,
        "from_new_deals_cr": base.groupby("pod").from_new_deals.sum() / C.CR,
        "low_rest_cr": out["low"].groupby("pod").forecast_inr.sum() / C.CR,
        "high_rest_cr": out["high"].groupby("pod").forecast_inr.sum() / C.CR,
    }).fillna(0)
    by_pod["landing_base_cr"] = by_pod.booked_ytd_cr + by_pod.from_pipeline_cr + by_pod.from_new_deals_cr
    by_pod["landing_low_cr"] = by_pod.booked_ytd_cr + by_pod.low_rest_cr
    by_pod["landing_high_cr"] = by_pod.booked_ytd_cr + by_pod.high_rest_cr
    plan = t["annual_plan"]
    plan = plan[plan.fiscal_year == "FY27"].groupby("pod").bookings_target_inr.sum() / C.CR
    by_pod["fy27_target_cr"] = plan
    by_pod["gap_to_target_cr"] = by_pod.fy27_target_cr - by_pod.landing_base_cr
    by_pod.loc["Total"] = by_pod.sum()

    by_month = pd.DataFrame({s: out[s].groupby("month").forecast_inr.sum() / C.CR for s in out})
    by_month["from_pipeline_base"] = base.groupby("month").from_pipeline.sum() / C.CR
    by_month["from_new_deals_base"] = base.groupby("month").from_new_deals.sum() / C.CR
    pm = base.pivot_table(index="month", columns="pod", values="forecast_inr", aggfunc="sum") / C.CR

    stage_tbl = stage.assign(crm_prob=stage.index.map(C.STAGE_PROB)).rename(
        columns={"v": "backtest_open_inr", "w": "backtest_won_inr", "n": "backtest_deals", "rate": "actual_5m_win_rate"})
    win_tbl = win.assign(new_won_cr=win.new_won / C.CR, open_cr=win.open_val / C.CR, won_cr=win.won_val / C.CR)
    summary = {
        "booked_ytd_cr": by_pod.loc["Total", "booked_ytd_cr"],
        "landing_low_cr": by_pod.loc["Total", "landing_low_cr"],
        "landing_base_cr": by_pod.loc["Total", "landing_base_cr"],
        "landing_high_cr": by_pod.loc["Total", "landing_high_cr"],
        "from_pipeline_cr": by_pod.loc["Total", "from_pipeline_cr"],
        "from_new_deals_cr": by_pod.loc["Total", "from_new_deals_cr"],
        "open_pipeline_clean_cr": op.amount_inr.sum() / C.CR,
        "crm_weighted_pipeline_cr": op.crm_weighted_inr.sum() / C.CR,
        "pipeline_conv_base": base_conv, "pipeline_conv_low": win.conv.min(), "pipeline_conv_high": win.conv.max(),
        "new_deals_5m_base_cr": new_base / C.CR,
        "target_cr": C.FY_TARGET_INR / C.CR,
    }
    summary["gap_base_cr"] = summary["target_cr"] - summary["landing_base_cr"]

    out_dir.mkdir(parents=True, exist_ok=True)
    by_pod.round(2).to_csv(out_dir / "forecast_by_pod.csv")
    by_month.round(2).to_csv(out_dir / "forecast_by_month.csv")
    pm.round(2).to_csv(out_dir / "forecast_month_x_pod.csv")
    stage_tbl.round(3).to_csv(out_dir / "forecast_stage_conversion_backtest.csv")
    win_tbl.round(3).to_csv(out_dir / "forecast_backtest_windows.csv")
    op[["deal_id", "deal_name", "pod", "stage", "amount_inr", "rate", "expected_inr", "stage_probability_clean",
        "crm_weighted_inr", "is_stale", "is_aged", "close_date"]].to_csv(out_dir / "forecast_open_deals.csv", index=False)
    pd.Series(summary).round(3).to_csv(out_dir / "forecast_summary.csv", header=["value"])
    return dict(summary=summary, by_pod=by_pod, by_month=by_month, month_pod=pm, stage=stage_tbl, windows=win_tbl)
