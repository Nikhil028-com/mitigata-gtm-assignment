"""Gap-closure plan: rupee sizing of each motion and the bottoms-up capacity model.

Each motion's FY27 contribution is computed from data with its assumptions
written next to it (assumptions table is exported), so the plan-on-a-page
numbers in the deck trace back to here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

REMAINING_MONTHS = 5
OVERLAP_HAIRCUT = 0.25        # share of motion bookings that would have happened anyway (in run-rate)
CRQ_ACCOUNTS_WORKED = 300     # accounts the existing-client motion can work Nov-Jan
SLA_TARGET_MIN = 15
DEAL_DESK_LIFT_PP = 0.05      # +5pp 5-month conversion on Enterprise Procurement/Negotiation


def motions(t, fc, sc, diag):
    snap = pd.Timestamp(t["_meta"].snapshot_date.iloc[0])
    d = t["deals"]; v = d[d.is_valid]
    rows, assumptions = [], []

    # 1. Existing-client CRQ motion (Part C)
    acc = sc["accounts"]
    gross = acc.head(CRQ_ACCOUNTS_WORKED).account_expected_fy27_inr.sum()
    net = gross * (1 - OVERLAP_HAIRCUT)
    rows.append(dict(motion="Existing clients: CRQ gap to SKU (Part C)", channel="Existing client base",
                     fy27_cr=net / C.CR, low_cr=net * 0.6 / C.CR, high_cr=net * 1.3 / C.CR, confidence="Medium",
                     owner="Pod managers (execution), Founder's Office (list + weekly review)",
                     basis=f"Top {CRQ_ACCOUNTS_WORKED} scored accounts x P(opportunity) x P(win, back-tested) x deal size x P(close by Mar); "
                           f"{int(OVERLAP_HAIRCUT*100)}% removed as already in run-rate"))
    assumptions.append(("Existing-client accounts worked Nov-Jan", CRQ_ACCOUNTS_WORKED, "capacity: ~2.5 accounts per active AE"))
    assumptions.append(("Overlap with run-rate", OVERLAP_HAIRCUT, "existing-client deals already happen at ~3.8 Cr/month"))

    # 2. LinkedIn speed-to-lead SLA
    L = t["leads"]
    L27 = L[(L.created_at >= C.FY_START) & ~L.is_junk & L.intent.isin(["High", "Medium"])]
    per_month = L27.groupby("intent").size() / 7
    lr = diag["lead_response"]
    conv_fast = lr[lr.response_band == "<15 min"].set_index("intent").converted
    conv_now = L27.groupby("intent").lead_status.apply(lambda s: (s == "Converted").mean())
    li_deals = v[v.lead_source.eq("LinkedIn") & v.stage.isin(C.CLOSED_STAGES)]
    li_win = li_deals.stage.eq("Closed Won").mean()
    li_size = li_deals[li_deals.stage.eq("Closed Won")].amount_inr.median()
    li_cycle_ok = (li_deals[li_deals.stage.eq("Closed Won")].cycle_days <= 90).mean()
    extra_opps = sum(per_month.get(i, 0) * max(conv_fast.get(i, 0) - conv_now.get(i, 0), 0) for i in ["High", "Medium"]) * REMAINING_MONTHS
    li_val = extra_opps * li_win * li_size * li_cycle_ok * 0.6     # leads arriving late in the year close after Mar
    rows.append(dict(motion="LinkedIn: 15-minute response SLA on High/Medium intent leads + junk filter",
                     channel="LinkedIn", fy27_cr=li_val / C.CR, low_cr=li_val * 0.5 / C.CR, high_cr=li_val * 1.3 / C.CR,
                     confidence="Medium", owner="SDR team lead",
                     basis=f"{per_month.sum():.0f} High/Medium leads a month; conversion at <15 min vs today; "
                           f"LinkedIn win rate {li_win:.0%}, median deal {li_size/1e5:.1f} L"))
    assumptions.append(("Leads arriving in time to close by Mar", 0.6, "LinkedIn median cycle 75 days"))

    # 3. Enterprise deal desk on late-stage pipeline
    op = pd.read_csv(C.OUT_DIR / "forecast_open_deals.csv")
    late = op[(op.pod == "Enterprise Pod") & op.stage.isin(["Procurement", "Negotiation"])]
    dd = late.amount_inr.sum() * DEAL_DESK_LIFT_PP
    rows.append(dict(motion="Enterprise deal desk: weekly review of Procurement/Negotiation, exec sponsor, multi-threading",
                     channel="Pipeline (all channels)", fy27_cr=dd / C.CR, low_cr=dd * 0.4 / C.CR, high_cr=dd * 1.6 / C.CR,
                     confidence="Low-Medium", owner="Enterprise pod managers + CEO as exec sponsor",
                     basis=f"INR {late.amount_inr.sum()/C.CR:.0f} Cr in Enterprise Procurement/Negotiation converts at "
                           f"{late.rate.mean():.0%} in 5 months; +{int(DEAL_DESK_LIFT_PP*100)}pp lift"))
    assumptions.append(("Deal-desk lift on Enterprise late stage", DEAL_DESK_LIFT_PP,
                        "deals with 4+ contacts win 44% vs 24% single-threaded"))

    # 4. Outbound calling: move capacity from low-yield lists to BFSI/SaaS lists
    roi = diag["campaign_roi"]
    hi = roi.loc[["C13", "C14"]]; lo = roi.loc[["C15", "C16"]]
    lo_spend_m = (t["campaigns"].set_index("campaign_id").loc[["C15", "C16"]].spend_inr.sum()) / 14   # ~ months active
    uplift = (hi.won_cr.sum() / hi.spend_cr.sum() - lo.won_cr.sum() / lo.spend_cr.sum())
    ob = uplift * lo_spend_m / C.CR * REMAINING_MONTHS * 0.35 * C.CR     # 35%: only deals created early enough close in FY
    rows.append(dict(motion="Outbound calling: stop Manufacturing and GCC/US lists, redeploy callers to BFSI CISO and SaaS compliance",
                     channel="Outbound calling", fy27_cr=ob / C.CR, low_cr=ob * 0.5 / C.CR, high_cr=ob * 1.5 / C.CR,
                     confidence="Medium", owner="SDR team lead + Mid-Market pod manager",
                     basis=f"BFSI/SaaS lists return {hi.won_cr.sum()/hi.spend_cr.sum():.0f}x spend vs "
                           f"{lo.won_cr.sum()/lo.spend_cr.sum():.1f}x; same caller cost moved"))
    # 5. Referral asks inside the CRQ review
    ref = v[v.lead_source.eq("Referral") & v.stage.eq("Closed Won") & (v.fy == "FY27")]
    ref_m = ref.amount_inr.sum() / 7
    rf = ref_m * REMAINING_MONTHS * 0.15
    rows.append(dict(motion="Referral ask built into every CRQ review (+15% referral volume)", channel="Existing client base",
                     fy27_cr=rf / C.CR, low_cr=0, high_cr=rf * 2 / C.CR, confidence="Low", owner="Account managers",
                     basis=f"Referral books {ref_m/C.CR:.1f} Cr/month today at 40% win rate"))
    m = pd.DataFrame(rows)
    m.loc[len(m)] = dict(motion="Total plan uplift", channel="", fy27_cr=m.fy27_cr.sum(), low_cr=m.low_cr.sum(),
                         high_cr=m.high_cr.sum(), confidence="", owner="", basis="")
    stops = pd.DataFrame([
        ("Platinum expo booths (FinSec Expo, Gulf Summit)", "Events booked 0.03-0.2 Cr on 0.9-1.4 Cr spend each in FY27"),
        ("Outbound lists: Manufacturing IT heads, GCC & US mid-market", "2.5-3.9x return vs 24-30x on BFSI/SaaS lists"),
        ("Email campaigns", "Not a Mitigata channel"),
        ("Discounts above 15% without deal-desk approval", "Win rate falls from 33% at 0% to 24% at 25% discount"),
        ("New logo hiring for FY27 bookings", "Hires starting Dec-Feb carry 0-25% quota in their first months"),
    ], columns=["stop_or_shrink", "evidence"])
    return m, pd.DataFrame(assumptions, columns=["assumption", "value", "why"]), stops


def capacity(t):
    """Bottoms-up: remaining ramped AE-months x productivity, plus hires, by pod."""
    tg, reps, hp, fb, ap = t["targets"], t["reps"].set_index("rep_id"), t["hiring_plan"], t["finance_bookings"], t["annual_plan"]
    tg = tg.assign(month=pd.to_datetime(tg.month), exit=pd.to_datetime(tg.rep_id.map(reps.exit_date)))
    ytd = tg[(tg.month >= C.FY_START) & (tg.month <= "2026-10-01")]
    ytd = ytd[ytd.exit.isna() | (ytd.exit >= ytd.month)]
    ramped_ytd = ytd.groupby("pod").ramp_pct.sum()
    booked = fb[fb.fiscal_year == "FY27"].groupby("pod").bookings_inr.sum()
    prod = booked / ramped_ytd
    rest = tg[(tg.month >= "2026-11-01") & tg.rep_id.map(reps.status).eq("Active")]
    ramp_rest = rest.groupby("pod").ramp_pct.sum()
    ramp = [0, 0.25, 0.5, 0.75, 1, 1]
    hp = hp.copy(); hp["planned_start_month"] = pd.to_datetime(hp.planned_start_month)
    def hire_months(start):
        if pd.isna(start):
            return 0.0
        n = (2027 - start.year) * 12 + 3 - start.month + 1      # months to end of March inclusive
        return float(sum(ramp[:max(n, 0)]))
    hp["ramped_months_fy27"] = hp.planned_start_month.map(hire_months)
    hp_w = hp.assign(p=hp.status.map({"Offer accepted": 0.9, "Interviewing": 0.5, "Open, no pipeline": 0.2, "On hold": 0}))
    hires = (hp_w.ramped_months_fy27 * hp_w.p).groupby(hp_w.pod).sum()
    target = ap[ap.fiscal_year == "FY27"].groupby("pod").bookings_target_inr.sum()
    cap = pd.DataFrame({
        "booked_ytd_cr": booked / C.CR, "ramped_ae_months_ytd": ramped_ytd,
        "bookings_per_ramped_ae_month_lakh": prod / 1e5,
        "ramped_ae_months_nov_mar": ramp_rest, "hire_ramped_months_expected": hires,
    }).fillna(0)
    cap["capacity_nov_mar_cr"] = (cap.ramped_ae_months_nov_mar + cap.hire_ramped_months_expected) * prod / C.CR
    cap["capacity_landing_cr"] = cap.booked_ytd_cr + cap.capacity_nov_mar_cr
    cap["fy27_target_cr"] = target / C.CR
    cap["needed_nov_mar_cr"] = cap.fy27_target_cr - cap.booked_ytd_cr
    cap["ramped_aes_needed_full_5m"] = cap.needed_nov_mar_cr * C.CR / prod / REMAINING_MONTHS
    cap["ramped_aes_available_avg"] = (cap.ramped_ae_months_nov_mar + cap.hire_ramped_months_expected) / REMAINING_MONTHS
    cap.loc["Total"] = cap.sum(numeric_only=True)
    cap.loc["Total", "bookings_per_ramped_ae_month_lakh"] = cap.loc["Total", "booked_ytd_cr"] * C.CR / cap.loc["Total", "ramped_ae_months_ytd"] / 1e5
    return cap
