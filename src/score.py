"""Part C - Existing-client CRQ motion: gap -> SKU recommendation and scoring.

Every CRQ client is checked against a set of deterministic gap rules. Each rule
that fires creates a candidate (account, SKU). Candidates are scored on:

  NEED       0-40  how big the CRQ gap is (exposure in INR, months overdue, mandate)
  PROPENSITY 0-40  how likely an existing client of this segment is to buy this
                   pillar, given relationship history (validated on past deals)
  TIMING     0-20  is there a reason to call this month (policy renewal window,
                   recent incident, fresh CRQ, buying signal in call notes)

Expected FY27 value = P(win) x expected deal size x P(closes by 31 Mar).
P(win) is calibrated from the propensity back-test, not guessed.

All logic here is deterministic: an LLM is never used to decide who is on the
list or what they are offered.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config as C
from . import signals

OPP_RATE = 0.35   # share of contacted accounts that become a qualified opportunity (assumption)
MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}

# persona to call first for each pillar (ordered preference)
PERSONA = {
    "Insurance": ["CFO", "Finance Controller", "Head of Risk", "Founder / CEO"],
    "Security": ["CISO", "Head of Information Security", "IT Security Manager", "CIO", "CTO"],
    "Compliance": ["Compliance Manager", "Head of Risk", "CISO", "General Counsel", "Head of Information Security"],
    "Gordon AI": ["CISO", "CTO", "Head of Information Security", "CIO", "Head of Risk"],
}


def has(s: pd.Series, k: str) -> pd.Series:
    return s.fillna("").str.contains(k, case=False, regex=False)


# ------------------------------------------------------------------ gap rules
def gap_rules(q: pd.DataFrame, snap: pd.Timestamp) -> list[dict]:
    """Each rule: id, sku, mask, severity (0-1), fact (string used in outreach)."""
    loss = q.estimated_annual_loss_inr_cr.fillna(0)
    si = q.cyber_sum_insured_inr_cr
    rev = q.annual_revenue_inr_cr.fillna(0)
    months_to_renewal = (q.policy_renewal_month.map(MONTHS) - snap.month) % 12
    vapt_m = q.months_since_vapt
    regulated_or_large = q.regulators.notna() | (rev >= 100)
    R = []

    def add(rid, sku, mask, sev, fact):
        sev = pd.Series(np.asarray(sev, dtype=float), index=q.index)
        mask = pd.Series(mask, index=q.index).fillna(False).astype(bool)
        R.append(dict(rule=rid, sku=sku, mask=mask, sev=sev.clip(0, 1).fillna(0), fact=fact))

    shortfall = (loss - si).clip(lower=0)
    add("under_insured", "cyber_excess", q.cyber_insurance_in_place.eq("Yes") & (si < loss),
        0.4 + 0.6 * (shortfall / loss.replace(0, np.nan)),
        q.apply(lambda r: f"cyber sum insured INR {r.cyber_sum_insured_inr_cr:.1f} Cr vs modelled annual loss "
                          f"INR {r.estimated_annual_loss_inr_cr:.1f} Cr", axis=1))
    add("no_cyber_cover", "cyber_ins", q.cyber_insurance_in_place.eq("No") & (loss >= 0.5),
        0.5 + 0.5 * np.minimum(loss / 10, 1),
        q.apply(lambda r: f"no cyber policy in place against a modelled annual loss of INR {r.estimated_annual_loss_inr_cr:.1f} Cr", axis=1))
    add("policy_renewal_window", "cyber_ins", q.cyber_insurance_in_place.eq("Yes") & months_to_renewal.between(1, 4),
        months_to_renewal.map({1: 0.7, 2: 1.0, 3: 1.0, 4: 0.6}).fillna(0),
        q.apply(lambda r: f"your current cyber policy renews in {r.policy_renewal_month}", axis=1))
    add("vapt_overdue", "vapt", vapt_m.isna() | (vapt_m > 12),
        np.where(vapt_m.isna(), 1.0, np.minimum((vapt_m - 12) / 12 + 0.5, 1)),
        q.apply(lambda r: "no VAPT on record" if pd.isna(r.last_vapt_date)
                else f"last VAPT was {r.months_since_vapt:.0f} months ago ({r.last_vapt_date:%b %Y})", axis=1))
    add("no_24x7_monitoring", "managed_soc", q.soc_monitoring.isna() | q.soc_monitoring.isin(["None", "In-house, business hours"]),
        np.where(q.soc_monitoring.eq("In-house, business hours"), 0.7, 1.0),
        q.soc_monitoring.fillna("None").map(lambda s: "no security monitoring in place" if s == "None"
                                            else "alerts are only watched in business hours"))
    add("low_edr", "managed_edr", q.edr_coverage_pct < 70, (70 - q.edr_coverage_pct) / 70 + 0.3,
        q.edr_coverage_pct.map(lambda v: f"EDR covers only {v:.0f}% of endpoints"))
    add("no_ir_retainer", "ir_retainer", q.ir_retainer_in_place.eq("No") &
        (q.incident_in_last_24m.eq("Yes") | q.pii_records_held.isin(["1 lakh to 10 lakh", "Over 10 lakh"])),
        np.where(q.incident_in_last_24m.eq("Yes"), 1.0, 0.6),
        q.incident_in_last_24m.map(lambda v: "had an incident in the last 24 months and has no IR retainer"
                                   if v == "Yes" else "holds over 1 lakh personal records with no IR retainer"))
    add("backup_untested", "tabletop", q.backup_restore_tested_12m.eq("No"), pd.Series(0.5, index=q.index),
        pd.Series("backup restore not tested in the last 12 months", index=q.index))
    add("ai_without_policy", "iso_42001", q.ai_tools_in_production.eq("Yes") & q.ai_governance_policy.eq("No"),
        pd.Series(0.8, index=q.index), pd.Series("AI tools in production with no AI governance policy", index=q.index))
    add("no_iso27001", "iso_27001", ~has(q.certifications_held, "ISO 27001") & regulated_or_large,
        pd.Series(0.6, index=q.index), pd.Series("no ISO 27001 certification", index=q.index))
    add("soc2_mandated", "soc2_type2", has(q.regulators, "SOC 2") & ~has(q.certifications_held, "SOC 2"),
        pd.Series(1.0, index=q.index), pd.Series("customers mandate SOC 2 and it is not yet held", index=q.index))
    add("pci_mandated", "pci_dss", has(q.regulators, "PCI") & ~has(q.certifications_held, "PCI"),
        pd.Series(1.0, index=q.index), pd.Series("PCI SSC applies and PCI DSS is not held", index=q.index))
    for reg, sku in [("RBI", "rbi_cyber"), ("SEBI", "sebi_cyber"), ("IRDAI", "irdai_cyber"), ("DPDPA", "dpdpa"),
                     ("CERT-In", "cert_in"), ("GDPR", "gdpr"), ("HIPAA", "hipaa")]:
        add(f"mandate_{reg.lower()}", sku, has(q.regulators, reg), pd.Series(0.7, index=q.index),
            pd.Series(f"regulated by {reg}", index=q.index))
    add("vendor_sprawl", "gordon_vendor_risk", q.critical_vendors > 50, np.minimum(q.critical_vendors / 150, 1),
        q.critical_vendors.map(lambda v: f"{v:.0f} critical third-party vendors"))
    add("board_wants_number", "gordon_risk", q.top_concern.eq("Board wants a number for cyber risk"),
        pd.Series(0.8, index=q.index), pd.Series("board has asked for a number on cyber risk", index=q.index))
    return R


CONCERN_SKU = {
    "Renewal premium went up sharply": "cyber_ins", "Ransomware and downtime": "ir_retainer",
    "No one monitoring alerts at night": "managed_soc", "Customer audits keep failing us": "soc2_type2",
    "Regulatory inspection due": "iso_27001", "Third-party and vendor risk": "gordon_vendor_risk",
    "AI tools being used without controls": "iso_42001", "Board wants a number for cyber risk": "gordon_risk",
    "Cloud misconfiguration": "vapt", "Phishing and payment fraud": "cyber_ins", "Insider data leakage": "dpdpa",
}


# --------------------------------------------------------------- propensity
def propensity_features(rows: pd.DataFrame, deals: pd.DataFrame, contacts: pd.DataFrame,
                        crq: pd.DataFrame, asof_col: str) -> pd.DataFrame:
    """Relationship features computed using only data before `asof_col`."""
    won = deals[deals.is_valid & deals.stage.eq("Closed Won")][["account_id", "close_date"]]
    m = rows[["key", "account_id", asof_col]].merge(won, on="account_id")
    m = m[m.close_date < m[asof_col]]
    g = m.groupby("key")
    out = pd.DataFrame(index=rows.key)
    out["prior_wins"] = g.size()
    out["days_since_win"] = g.apply(lambda x: (x[asof_col].iloc[0] - x.close_date.max()).days)
    kc = rows[["key", "account_id", asof_col]].merge(contacts[["account_id", "created_date", "seniority"]], on="account_id")
    kc = kc[pd.to_datetime(kc.created_date) < kc[asof_col]]
    out["contacts"] = kc.groupby("key").size()
    out["senior_contacts"] = kc[kc.seniority.isin(["C-Level", "VP"])].groupby("key").size()
    out = out.fillna({"prior_wins": 0, "contacts": 0, "senior_contacts": 0})
    rr = rows.set_index("key")
    ren = (rr.account_id.map(crq.set_index("account_id").policy_renewal_month).map(MONTHS) - rr[asof_col].dt.month) % 12
    out["insurance_renewal_soon"] = (rr.pillar.eq("Insurance") & ren.between(1, 4)).astype(int)
    return out


def propensity_points(f: pd.DataFrame, pillar_seg_rate: pd.Series, rows: pd.DataFrame, glob: float) -> pd.Series:
    """0-40 points. Same function is used in the back-test and in production."""
    rr = rows.set_index("key")
    base = pd.Series(list(zip(rr.pillar, rr.segment)), index=rr.index).map(pillar_seg_rate).fillna(glob)
    pts = base * 40 * 0.55                                    # up to ~22 pts from segment x pillar rate
    pts += np.where(rr.motion_type.eq("Renewal"), 10, np.where(rr.motion_type.eq("Upsell / Cross-sell"), 5, 0))
    pts += np.clip(f.contacts, 0, 5) * 0.6                    # up to 3 pts multi-threading potential
    pts += np.where(f.days_since_win.between(90, 365), 3, 0)  # relationship warm but not just-sold
    pts += f.insurance_renewal_soon * 2
    return pts.clip(0, 40)


def backtest_propensity(deals, contacts, crq, accounts):
    """Score past existing-client deals as of their create date; check wins."""
    d = deals[deals.is_valid].merge(accounts[["account_id", "segment"]], on="account_id", how="left")
    c = d[d.stage.isin(C.CLOSED_STAGES) & ((d.channel == "Existing Client") | (d.deal_type != "New Business"))].copy()
    c["won"] = c.stage.eq("Closed Won")
    c["key"] = c.deal_id
    c["motion_type"] = c.deal_type
    split = c.create_date.quantile(0.35)
    train, test = c[c.create_date < split], c[c.create_date >= split]
    glob = train.won.mean()
    g = train.groupby(["pillar", "segment"]).won.agg(["sum", "size"])
    rate = (g["sum"] + 10 * glob) / (g["size"] + 10)
    res = {}
    for nm, x in [("train", train), ("test", test)]:
        f = propensity_features(x, deals, contacts, crq, "create_date")
        s = propensity_points(f, rate, x, glob)
        x = x.set_index("key").assign(score=s)
        x["quintile"] = pd.qcut(x.score.rank(method="first"), 5, labels=["Q1 (low)", "Q2", "Q3", "Q4", "Q5 (high)"])
        tab = x.groupby("quintile", observed=True).agg(deals=("won", "size"), win_rate=("won", "mean"),
                                                       score_min=("score", "min"), score_max=("score", "max"))
        res[nm] = dict(table=tab, auc=roc_auc_score(x.won, x.score), n=len(x), base=x.won.mean())
    # calibration: score band -> win rate (from out-of-time test)
    calib = res["test"]["table"][["score_min", "score_max", "win_rate"]]
    return res, rate, glob, split, calib


def gap_lift_check(crq, deals, line_items, snap):
    """For each gap rule: did accounts with the gap buy the SKU in the 180 days after the CRQ more
    often than accounts without it? Uses CRQs submitted >= 180 days before the snapshot."""
    q = crq[crq.submitted_date <= snap - pd.Timedelta(days=180)].copy()
    won = deals[deals.is_valid & deals.stage.eq("Closed Won")][["deal_id", "account_id", "close_date"]]
    wl = won.merge(line_items[["deal_id", "sku_code"]], on="deal_id")
    rows = []
    for r in gap_rules(q, snap):
        x = q[["account_id", "submitted_date"]].assign(gap=r["mask"].values)
        b = x.merge(wl[wl.sku_code == r["sku"]], on="account_id", how="left")
        b["hit"] = (b.close_date > b.submitted_date) & (b.close_date <= b.submitted_date + pd.Timedelta(days=180))
        h = b.groupby(["account_id", "gap"]).hit.any().reset_index()
        t = h.groupby("gap").hit.agg(["mean", "size"])
        rows.append(dict(rule=r["rule"], sku=r["sku"],
                         accounts_with_gap=int(t["size"].get(True, 0)),
                         buy_rate_with_gap=t["mean"].get(True, np.nan),
                         accounts_without_gap=int(t["size"].get(False, 0)),
                         buy_rate_without_gap=t["mean"].get(False, np.nan)))
    out = pd.DataFrame(rows)
    out["lift"] = out.buy_rate_with_gap / out.buy_rate_without_gap.replace(0, np.nan)
    return out


# --------------------------------------------------------------------- main
def run(t: dict, notes_sig: pd.DataFrame | None = None):
    snap = pd.Timestamp(t["_meta"].snapshot_date.iloc[0])
    deals, crq, contacts, li = t["deals"], t["crq"].copy(), t["contacts"], t["line_items"]
    accounts, reps, products = t["accounts"], t["reps"], t["products"].set_index("sku_code")
    acc = accounts[~accounts.is_duplicate_account].set_index("account_id")
    vd = deals[deals.is_valid]

    bt, rate, glob, split, calib = backtest_propensity(deals, contacts, crq, accounts)
    lift = gap_lift_check(crq, deals, li, snap)

    # ---- candidates from gap rules -------------------------------------
    crq = crq.reset_index(drop=True)
    cands = []
    for r in gap_rules(crq, snap):
        m = r["mask"].values
        part = crq.loc[m, ["account_id"]].copy()
        part["rule"], part["sku_code"] = r["rule"], r["sku"]
        part["severity"] = np.asarray(r["sev"])[m]
        part["gap_fact"] = np.asarray(r["fact"])[m]
        cands.append(part)
    cand = pd.concat(cands, ignore_index=True)

    # ---- exclusions: already bought / open / recently lost -------------
    dl = vd.merge(li[["deal_id", "sku_code"]], on="deal_id")
    bought = set(zip(dl[dl.stage == "Closed Won"].account_id, dl[dl.stage == "Closed Won"].sku_code))
    open_ = set(zip(dl[dl.stage.isin(C.OPEN_STAGES)].account_id, dl[dl.stage.isin(C.OPEN_STAGES)].sku_code))
    rl = dl[dl.stage.isin(C.EXIT_STAGES) & (dl.close_date > snap - pd.Timedelta(days=120))]
    recent_lost = set(zip(rl.account_id, rl.sku_code))
    key = list(zip(cand.account_id, cand.sku_code))
    cand["excl"] = np.select([pd.Series(key).isin(bought), pd.Series(key).isin(open_), pd.Series(key).isin(recent_lost)],
                             ["already bought", "open deal exists", "lost in last 120 days"], "")
    excl_summary = cand.excl.replace("", "eligible").value_counts()
    cand = cand[cand.excl == ""].drop(columns="excl")
    # account still active as a client? (won something in last 24 months)
    last_win = vd[vd.stage == "Closed Won"].groupby("account_id").close_date.max()
    cand = cand[cand.account_id.map(last_win) > snap - pd.DateOffset(months=24)]

    # merge same account+SKU from several rules: keep strongest, join facts
    cand = (cand.sort_values("severity", ascending=False)
                .groupby(["account_id", "sku_code"])
                .agg(severity=("severity", "max"), rules=("rule", ";".join), gap_fact=("gap_fact", "; ".join))
                .reset_index())
    cand["pillar"] = cand.sku_code.map(products.pillar).fillna("Security")
    cand["product_name"] = cand.sku_code.map(products.product_name)
    cand["segment"] = cand.account_id.map(acc.segment).fillna("Unknown")
    # every candidate is a cross-sell: we do not hold this SKU today (renewals of our
    # own contracts are handled by the renewal desk, not this list)
    cand["motion_type"] = "Upsell / Cross-sell"
    cand["key"] = cand.account_id + "|" + cand.sku_code
    cand["asof"] = snap

    # ---- scoring ------------------------------------------------------------
    f = propensity_features(cand.rename(columns={"asof": "asof"}), deals, contacts, crq, "asof")
    cand = cand.set_index("key")
    # Evidence weight: rules whose gap -> purchase link is confirmed in history (lift >= 1.2)
    # count in full. Rules whose history is contaminated (the CRQ answer changes once the
    # client buys from us, so "no gap" accounts are mostly our existing buyers) count at
    # 70% until the first 4 weeks of the motion measure them directly.
    lift_by_rule = lift.set_index("rule").lift
    cand["evidence_weight"] = cand.rules.str.split(";").map(
        lambda rs: max(1.0 if lift_by_rule.get(r, 0) >= 1.2 else 0.7 for r in rs))
    cand["need_pts"] = (cand.severity * 30 * cand.evidence_weight).round(1)
    cand["propensity_raw"] = propensity_points(f, rate, cand.reset_index(), glob)   # 0-40, back-tested scale
    cand["propensity_pts"] = (cand.propensity_raw * 0.75).round(1)                  # 0-30 in the final score
    q = crq.set_index("account_id")
    concern_match = cand.account_id.map(q.top_concern).map(CONCERN_SKU).eq(cand.sku_code)
    fresh = (snap - cand.account_id.map(q.submitted_date)).dt.days <= 180
    renewal = cand.rules.str.contains("policy_renewal_window")
    incident = cand.account_id.map(q.incident_in_last_24m).eq("Yes") & cand.pillar.isin(["Security", "Insurance"])
    # buying signals from call notes on the account's recent deals
    sig_txt = pd.Series("", index=cand.index)
    note_pts = pd.Series(0.0, index=cand.index)
    if notes_sig is not None:
        ds = signals.deal_signals(notes_sig)
        acc_sig = vd[["deal_id", "account_id", "create_date"]].merge(ds, left_on="deal_id", right_index=True)
        acc_sig = acc_sig.sort_values("create_date").groupby("account_id").last()
        bud = cand.account_id.map(acc_sig.budget).eq("approved")
        auth = cand.account_id.map(acc_sig.authority).eq("approver_engaged")
        need_match = cand.apply(lambda r: isinstance(acc_sig.need_skus.get(r.account_id), str)
                                and r.sku_code in acc_sig.need_skus.get(r.account_id), axis=1)
        note_pts = bud * 2 + auth * 2 + need_match * 4
        sig_txt = np.where(need_match, "Call notes: " + cand.account_id.map(acc_sig.need).fillna(""), "")
        cand["note_need"] = cand.account_id.map(acc_sig.need)
        cand["note_competitor"] = cand.account_id.map(acc_sig.competitor)
        cand["note_objection"] = cand.account_id.map(acc_sig.objection)
    cand["timing_pts"] = (renewal * 8 + concern_match * 4 + fresh * 2 + incident * 2 + note_pts).clip(0, 20)
    # (value points and the final score are added once the deal size is known, below)

    # ---- P(win) from calibration, deal size from history -----------------
    def p_from_score(p):
        for _, row in calib.iterrows():
            if p <= row.score_max:
                return row.win_rate
        return calib.win_rate.iloc[-1]
    cand["p_win"] = cand.propensity_raw.map(p_from_score)
    ex = vd[vd.stage.eq("Closed Won")].merge(accounts[["account_id", "segment"]], on="account_id", how="left")
    size_ss = ex.groupby(["primary_sku_code", "segment"]).amount_inr.median()
    size_s = ex.groupby("primary_sku_code").amount_inr.median()
    size_p = ex.groupby(["pillar", "segment"]).amount_inr.median()
    cand["est_deal_inr"] = [size_ss.get((s, g), size_s.get(s, size_p.get((p, g), np.nan)))
                            for s, g, p in zip(cand.sku_code, cand.segment, cand.pillar)]
    # P(closes by 31 Mar): share of past existing-client wins in this segment with a
    # cycle <= 120 days (snapshot -> 31 Mar is ~150 days; allow 30 days to start).
    exw = ex[ex.channel.eq("Existing Client") | ex.deal_type.ne("New Business")]
    p_close_seg = exw.groupby("segment").cycle_days.apply(lambda s: float((s <= 120).mean()))
    p_in_year = p_close_seg.to_dict()
    cand["p_close_by_mar"] = cand.segment.map(p_close_seg).fillna(0.9)
    cand["value_pts"] = (20 * np.log10(cand.est_deal_inr.clip(1e5, 6e6) / 1e5) / np.log10(60)).round(1)
    cand["score"] = (cand.need_pts + cand.propensity_pts + cand.timing_pts + cand.value_pts).round(1)
    # P(win) is measured on opportunities. Outreach -> qualified opportunity is an
    # assumption (OPP_RATE) until the first 4 weeks of the motion measure it.
    # Need and timing drive whether the client engages: 20% .. 50% (mean ~ OPP_RATE)
    cand["p_opportunity"] = (0.20 + 0.30 * (cand.need_pts + cand.timing_pts) / 60).round(3)
    cand["expected_fy27_inr"] = cand.p_opportunity * cand.p_win * cand.est_deal_inr * cand.p_close_by_mar
    cand["signal"] = cand.gap_fact + np.where(sig_txt != "", " | " + pd.Series(sig_txt, index=cand.index), "")

    # ---- one row per account: lead SKU + second SKU ---------------------
    cand = cand.reset_index().sort_values(["account_id", "score", "expected_fy27_inr"], ascending=[True, False, False])
    top = cand.groupby("account_id").head(1).copy()
    second = cand.groupby("account_id").nth(1).set_index("account_id")
    top["second_sku"] = top.account_id.map(second.product_name)
    top["open_gaps"] = top.account_id.map(cand.groupby("account_id").size())
    top["account_expected_fy27_inr"] = top.account_id.map(
        cand.groupby("account_id").expected_fy27_inr.apply(lambda s: s.nlargest(2).sum()))

    # ---- who to call and who owns it -------------------------------------
    k = contacts.copy()
    resp = q.respondent_contact_id
    def pick_contact(row):
        cc = k[k.account_id == row.account_id]
        if cc.empty:
            return pd.Series({"contact_id": None, "contact_name": None, "contact_title": None, "is_crq_respondent": False})
        for title in PERSONA.get(row.pillar, []):
            hit = cc[cc.job_title == title]
            if len(hit):
                h = hit.iloc[0]
                return pd.Series({"contact_id": h.contact_id, "contact_name": f"{h.first_name} {h.last_name}",
                                  "contact_title": h.job_title, "is_crq_respondent": h.contact_id == resp.get(row.account_id)})
        h = cc[cc.contact_id == resp.get(row.account_id)]
        h = h.iloc[0] if len(h) else cc.sort_values("seniority").iloc[0]
        return pd.Series({"contact_id": h.contact_id, "contact_name": f"{h.first_name} {h.last_name}",
                          "contact_title": h.job_title, "is_crq_respondent": h.contact_id == resp.get(row.account_id)})
    top = pd.concat([top.reset_index(drop=True), top.reset_index(drop=True).apply(pick_contact, axis=1)], axis=1)
    rr = reps.set_index("rep_id")
    lw = (vd[vd.stage.eq("Closed Won")].sort_values("close_date").groupby("account_id").owner_rep_id.last())
    def owner(aid):
        r = lw.get(aid)
        if isinstance(r, str) and rr.status.get(r) == "Active" and rr.role.get(r) == "Account Executive":
            return r
        return None
    top["owner_rep_id"] = top.account_id.map(owner)
    pod_of = vd.sort_values("close_date").groupby("account_id").pod.last()
    top["pod"] = top.account_id.map(pod_of)
    pm = reps[reps.role.eq("Pod Manager") & reps.status.eq("Active")].groupby("pod").rep_id.first()
    top["owner_rep_id"] = top.owner_rep_id.fillna(top.pod.map(pm))
    top["owner_name"] = top.owner_rep_id.map(rr.rep_name)
    top = top.join(acc[["account_name_clean", "industry", "city", "country"]], on="account_id")
    q2 = q[["crq_risk_score", "estimated_annual_loss_inr_cr", "top_concern", "submitted_date", "policy_renewal_month"]]
    top = top.join(q2, on="account_id")
    # Rank by the 0-100 score (need 30, propensity 30, timing 20, value 20).
    top = top.sort_values(["score", "account_expected_fy27_inr"], ascending=False).reset_index(drop=True)
    top.insert(0, "rank", range(1, len(top) + 1))

    return dict(accounts=top, candidates=cand, backtest=bt, gap_lift=lift, calibration=calib,
                exclusions=excl_summary, pillar_segment_rate=rate, p_in_year=p_in_year)
