"""State of the business, CRM-vs-truth bridges and diagnosis tables.

Every headline number is computed here from the clean layer, next to the number
the raw CRM would report, so the deck can show both and explain the difference.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

FY_START = pd.Timestamp(C.FY_START)


def _window(snap):
    return FY_START, snap


# ------------------------------------------------------------ bookings bridge
def bookings_bridge(t, raw_deals: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    snap = pd.Timestamp(t["_meta"].snapshot_date.iloc[0])
    d = t["deals"].set_index("deal_id")
    fx = {k[3:]: v for k, v in t["_meta"].iloc[0].items() if str(k).startswith("fx_")}
    r = raw_deals.set_index("deal_id")
    r_txt = r.close_date.map(lambda v: isinstance(v, str))
    r_cd = pd.to_datetime(r.close_date.where(~r_txt), errors="coerce")
    r_val = (r.amount * r.currency.map(fx)).fillna(0)
    in_raw = r.stage.eq("Closed Won") & ~r_txt & r_cd.between(FY_START, snap)
    in_clean = d.is_valid & d.stage.eq("Closed Won") & d.close_date.between(FY_START, snap)
    clean_val = d.amount_inr.fillna(0)

    buckets = {}
    def add(k, v):
        buckets[k] = buckets.get(k, 0) + v
    for i in r.index[in_raw | in_clean.reindex(r.index, fill_value=False)]:
        a, b = in_raw[i], bool(in_clean.get(i, False))
        rv, cv = r_val[i], clean_val.get(i, 0)
        fix = d.at[i, "amount_fix"] or "amount ok"
        if a and not b:
            add("Test / sandbox deals removed" if d.at[i, "exclude_reason"] else
                "Close date edited after the win (booked in another month)", -rv)
        elif b and not a:
            add("Won deals with text close dates (dropped by the date filter)" if r_txt[i] else
                "Close date edited after the win (booked in another month)", rv)
            if fix != "amount ok":
                add(f"Amount: {fix}", cv - rv)
        else:
            if abs(cv - rv) > 1:
                add(f"Amount: {fix}", cv - rv)
    crm = r_val[in_raw].sum()
    clean = clean_val[in_clean].sum()
    fin = t["finance_bookings"]
    fin_v = fin[pd.to_datetime(fin.month).between(FY_START, snap)].bookings_inr.sum()
    rows = [("CRM report: Closed Won, FY27 YTD (raw)", crm)]
    for k, v in sorted(buckets.items(), key=lambda kv: -abs(kv[1])):
        rows.append((k, v))
    rows.append(("Clean CRM bookings (this pipeline)", clean))
    rows.append(("Residual vs Finance ledger (pod/rounding)", fin_v - clean))
    rows.append(("Finance ledger: the number we stand behind", fin_v))
    br = pd.DataFrame(rows, columns=["step", "inr"])
    br["cr"] = (br.inr / C.CR).round(2)
    check = abs(crm + sum(buckets.values()) - clean)
    return br, dict(crm=crm, clean=clean, finance=fin_v, bridge_check_inr=check,
                    won_deals_raw=int(in_raw.sum()), won_deals_clean=int(in_clean.sum()))


# ----------------------------------------------------------- pipeline bridge
def pipeline_bridge(t, raw_deals):
    snap = pd.Timestamp(t["_meta"].snapshot_date.iloc[0])
    ps = t["pipeline_snapshots"]
    ps = ps[pd.to_datetime(ps.snapshot_date) == snap]
    crm_report = ps.open_value_inr.sum()
    d = t["deals"]
    op = d[d.stage.isin(C.OPEN_STAGES)]
    valid = op[op.is_valid]
    rows = [("CRM pipeline report at snapshot", crm_report)]
    dup = op[op.exclude_reason.eq("duplicate of earlier deal")].raw_amount_inr.fillna(0).sum()
    rows.append(("Duplicate deals (re-created Leads)", -dup))
    # amount fixes on valid open deals
    for fix, g in valid.groupby(valid.amount_fix.replace("", "amount ok")):
        if fix == "amount ok":
            continue
        rows.append((f"Amount: {fix}", (g.amount_inr.fillna(0) - g.raw_amount_inr.fillna(0)).sum()))
    clean_open = valid.amount_inr.fillna(0).sum()
    # test deals already excluded by the CRM report; tie out residual
    tie = clean_open - (crm_report + sum(v for _, v in rows[1:]))
    if abs(tie) > 1e5:
        rows.append(("Other (rounding / FX)", tie))
    rows.append(("Clean open pipeline", clean_open))
    stale = valid[valid.is_stale].amount_inr.fillna(0).sum()
    rows.append(("of which: close date > 30 days past or blank (slipped)", -stale))
    aged_only = valid[valid.is_aged & ~valid.is_stale].amount_inr.fillna(0).sum()
    rows.append(("of which: aged in stage beyond limit", -aged_only))
    rows.append(("Current, in-date pipeline", clean_open - stale - aged_only))
    br = pd.DataFrame(rows, columns=["step", "inr"])
    br["cr"] = (br.inr / C.CR).round(2)
    return br


# ------------------------------------------------------- state of business
def state_of_business(t, raw_deals):
    snap = pd.Timestamp(t["_meta"].snapshot_date.iloc[0])
    d = t["deals"]
    v = d[d.is_valid]
    closed = v[v.stage.isin(C.CLOSED_STAGES) & v.close_date.between(FY_START, snap)].copy()
    closed["won"] = closed.stage.eq("Closed Won")
    op = v[v.stage.isin(C.OPEN_STAGES)]
    fin = t["finance_bookings"]
    fin = fin[pd.to_datetime(fin.month).between(FY_START, snap)]
    plan = t["annual_plan"]; plan = plan[plan.fiscal_year == "FY27"]
    ytd_target = (plan[plan.quarter.isin(["Q1", "Q2"])].groupby("pod").bookings_target_inr.sum()
                  + plan[plan.quarter == "Q3"].groupby("pod").bookings_target_inr.sum() / 3)
    inv = t["invoices"]
    inv = inv[inv.invoice_date.between(FY_START, snap)]
    deal_pod = d.set_index("deal_id").pod
    inv = inv.assign(pod=inv.deal_id.map(deal_pod))

    # raw CRM equivalents
    r = raw_deals.copy()
    fx = {k[3:]: val for k, val in t["_meta"].iloc[0].items() if str(k).startswith("fx_")}
    r["inr"] = r.amount * r.currency.map(fx)
    r_txt = r.close_date.map(lambda x: isinstance(x, str))
    r["cd"] = pd.to_datetime(r.close_date.where(~r_txt), errors="coerce")
    r["cdate"] = pd.to_datetime(r.create_date)
    rc = r[r.stage.isin(C.CLOSED_STAGES) & r.cd.between(FY_START, snap)]
    ps = t["pipeline_snapshots"]; ps = ps[pd.to_datetime(ps.snapshot_date) == snap]

    def block(cl, o, f, inv_, rcl, psx, tgt):
        won = cl[cl.won]
        coll = inv_[inv_.status.ne("Credit Note")]
        paid = coll[coll.status.eq("Paid")]
        return {
            "Bookings YTD - Finance ledger (Cr)": f.bookings_inr.sum() / C.CR,
            "Bookings YTD - CRM raw report (Cr)": rcl[rcl.stage.eq("Closed Won")].inr.sum() / C.CR,
            "YTD target (Cr)": tgt / C.CR,
            "Attainment vs YTD target": f.bookings_inr.sum() / tgt if tgt else np.nan,
            "Won deals YTD": len(won),
            "Open pipeline - CRM report (Cr)": psx.open_value_inr.sum() / C.CR,
            "Open pipeline - clean (Cr)": o.amount_inr.sum() / C.CR,
            "Open deals - clean": len(o),
            "Win rate by count - clean (won / won+lost+cold)": cl.won.mean(),
            "Win rate by value - clean": won.amount_inr.sum() / cl.amount_inr.sum() if len(cl) else np.nan,
            "Win rate - CRM raw (won / won+lost, ignores Cold)":
                (rcl.stage.eq("Closed Won").sum() / rcl.stage.isin(["Closed Won", "Closed Lost"]).sum()) if len(rcl) else np.nan,
            "Median sales cycle, days - clean": won.cycle_days.median(),
            "Average sales cycle, days - CRM raw": (rcl[rcl.stage.eq("Closed Won")].cd - rcl[rcl.stage.eq("Closed Won")].cdate).dt.days.mean(),
            "Average won deal (Lakh)": won.amount_inr.mean() / 1e5,
            "Invoiced YTD ex-tax (Cr)": coll.amount_inr.sum() / C.CR,
            "Collected (Cr)": paid.amount_inr.sum() / C.CR,
            "Collection rate (paid / invoiced)": paid.amount_inr.sum() / coll.amount_inr.sum() if len(coll) else np.nan,
            "Overdue at snapshot (Cr)": coll[coll.is_overdue_now].amount_inr.sum() / C.CR,
            "Median days to pay": paid.days_to_pay.median(),
        }
    rows = {"Company": block(closed, op, fin, inv, rc, ps, ytd_target.sum())}
    for pod in sorted(fin.pod.unique()):
        rows[pod] = block(closed[closed.pod == pod], op[op.pod == pod], fin[fin.pod == pod], inv[inv.pod == pod],
                          rc[rc.pod == pod], ps[ps.pod == pod], ytd_target.get(pod, 0))
    return pd.DataFrame(rows)


# ------------------------------------------------------------- diagnosis
def diagnosis(t):
    snap = pd.Timestamp(t["_meta"].snapshot_date.iloc[0])
    d = t["deals"]
    v = d[d.is_valid].merge(t["accounts"][["account_id", "segment", "industry"]], on="account_id", how="left")
    c = v[v.stage.isin(C.CLOSED_STAGES) & v.close_date.between(FY_START, snap)].copy()
    c["won"] = c.stage.eq("Closed Won")

    def tab(col):
        g = c.groupby(col).agg(closed_deals=("won", "size"), won=("won", "sum"), win_rate=("won", "mean"),
                               won_cr=("amount_inr", lambda s: s[c.loc[s.index, "won"]].sum() / C.CR),
                               median_cycle_days=("cycle_days", lambda s: s[c.loc[s.index, "won"]].median()))
        g.insert(0, "dimension", col)
        return g.reset_index().rename(columns={col: "value"})
    cut = [tab(x) for x in ["pod", "channel", "segment", "pillar", "deal_type", "num_contacts",
                            "discount_pct", "close_date_push_count", "industry"]]
    by_dim = pd.concat(cut, ignore_index=True)

    # target vs history
    fb = t["finance_bookings"]
    ap = t["annual_plan"]
    tv = pd.DataFrame({
        "fy26_actual_cr": fb[fb.fiscal_year == "FY26"].groupby("pod").bookings_inr.sum() / C.CR,
        "fy26_h2_annualised_cr": fb[pd.to_datetime(fb.month).between("2025-10-01", "2026-03-01")].groupby("pod").bookings_inr.sum() * 2 / C.CR,
        "fy27_target_cr": ap[ap.fiscal_year == "FY27"].groupby("pod").bookings_target_inr.sum() / C.CR,
        "fy27_ytd_actual_cr": fb[fb.fiscal_year == "FY27"].groupby("pod").bookings_inr.sum() / C.CR,
    })
    tv["target_x_h2_runrate"] = tv.fy27_target_cr / tv.fy26_h2_annualised_cr
    tv.loc["Total"] = tv.sum(numeric_only=True)
    tv.loc["Total", "target_x_h2_runrate"] = tv.loc["Total", "fy27_target_cr"] / tv.loc["Total", "fy26_h2_annualised_cr"]

    # capacity
    reps, tg, hp = t["reps"], t["targets"], t["hiring_plan"]
    ae = reps[reps.role == "Account Executive"]
    tg27 = tg[pd.to_datetime(tg.month) >= FY_START]
    cap = pd.DataFrame({
        "planned_aes": ap[ap.fiscal_year == "FY27"].groupby("pod").planned_ae_headcount.max(),
        "active_aes": ae[ae.status == "Active"].groupby("pod").size(),
        "left_since_apr": ae[pd.to_datetime(ae.exit_date) >= FY_START].groupby("pod").size(),
        "fy27_quota_loaded_cr": tg27.groupby("pod").quota_inr.sum() / C.CR,
        "fy27_target_cr": ap[ap.fiscal_year == "FY27"].groupby("pod").bookings_target_inr.sum() / C.CR,
        "reqs_offer_accepted": hp[hp.status == "Offer accepted"].groupby("pod").size(),
        "reqs_interviewing": hp[hp.status == "Interviewing"].groupby("pod").size(),
        "reqs_open_or_hold": hp[hp.status.isin(["Open, no pipeline", "On hold"])].groupby("pod").size(),
    }).fillna(0)
    cap["quota_coverage_of_target"] = cap.fy27_quota_loaded_cr / cap.fy27_target_cr
    cap.loc["Total"] = cap.sum()
    cap.loc["Total", "quota_coverage_of_target"] = cap.loc["Total", "fy27_quota_loaded_cr"] / cap.loc["Total", "fy27_target_cr"]

    # campaign ROI
    cp = t["campaigns"].set_index("campaign_id")
    w = v[v.stage.eq("Closed Won")]
    roi = cp[["campaign_name", "campaign_type", "spend_inr"]].join(
        v.groupby("campaign_id").agg(deals=("deal_id", "size")),
    ).join(w.groupby("campaign_id").agg(won=("deal_id", "size"), won_inr=("amount_inr", "sum")))
    roi["spend_cr"] = roi.spend_inr / C.CR
    roi["won_cr"] = roi.won_inr / C.CR
    roi["bookings_per_rupee"] = roi.won_inr / roi.spend_inr
    roi = roi.drop(columns=["spend_inr", "won_inr"]).sort_values("bookings_per_rupee", ascending=False)

    # lead response
    L = t["leads"]
    Lv = L[~L.is_junk].copy()
    Lv["response_band"] = pd.cut(Lv.first_response_minutes, [-1, 15, 60, 240, 1440, 1e7],
                                 labels=["<15 min", "15-60 min", "1-4 h", "4-24 h", ">24 h"])
    lead = Lv.groupby(["intent", "response_band"], observed=True).agg(
        leads=("lead_id", "size"), converted=("lead_status", lambda s: (s == "Converted").mean())).reset_index()
    lead_summary = {
        "leads_total": len(L), "junk_share": L.is_junk.mean(),
        "median_first_response_min": Lv.first_response_minutes.median(),
        "high_intent_answered_within_15m": (Lv[Lv.intent == "High"].first_response_minutes <= 15).mean(),
        "unassigned_leads": L.assigned_sdr_id.isna().sum(),
    }

    # stage conversion reality vs CRM probability lives in forecast outputs
    lost = c[~c.won].lost_reason.value_counts().rename("deals").to_frame()
    lost["share"] = lost.deals / lost.deals.sum()
    return dict(by_dim=by_dim, target_vs_history=tv, capacity=cap, campaign_roi=roi, lead_response=lead,
                lead_summary=lead_summary, lost_reasons=lost)


def signal_lift(t, notes_sig):
    from . import signals
    ds = signals.deal_signals(notes_sig)
    d = t["deals"]
    c = d[d.is_valid & d.stage.isin(C.CLOSED_STAGES)].join(ds.add_prefix("sig_"), on="deal_id", how="inner")
    c["won"] = c.stage.eq("Closed Won")
    rows = []
    for col in ["budget", "authority", "timeline", "objection", "procurement"]:
        g = c.groupby(c["sig_" + col].fillna("not mentioned")).won.agg(["mean", "size"]).reset_index()
        g.columns = ["value", "win_rate", "closed_deals"]
        g.insert(0, "signal", col)
        rows.append(g)
    return pd.concat(rows, ignore_index=True)
