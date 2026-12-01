"""New-logo target lists for the LinkedIn and outbound-calling motions.

Source: the Accounts tab (prospects = accounts with no won deal). Ranking:
  expected value = P(win | channel, segment, industry) x median deal size (segment)
  + boosts for live intent (recent High/Medium-intent LinkedIn form fill) and a
  reachable buyer persona in Contacts. Lead SKU = the SKU that has won most often
  for that industry + segment on that channel.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

PERSONAS = {"CISO", "Head of Information Security", "CIO", "CTO", "CFO", "Head of Risk", "Compliance Manager",
            "IT Security Manager"}
# Employee-benefit / general insurance lines are sold to HR/admin buyers, not to the
# security and risk personas these motions call, so they cannot be the lead SKU here.
NON_CYBER = {"health_ins", "gtl", "gpa", "wc_ins", "marine_cargo", "property_ins", "liability_ins", "epli",
             "crime_ins", "dno_ins", "pi_ins", "staff_aug", "microsoft-licence", "bundled_package", "sub_annual",
             "advisory", "retainer", "poc_pilot"}
# what the visitor asked for in the form -> the SKU to lead with
INTENT_SKU = [("vapt report", "vapt"), ("evaluating vapt", "vapt"), ("iso 27001 by", "iso_27001"),
              ("soc 2 type 2", "soc2_type2"), ("iso 27001 and soc 2", "soc2_type2"), ("cyber insurance", "cyber_ins"),
              ("ransomware incident", "ir_retainer"), ("managed soc", "managed_soc"), ("red team", "red_team"),
              ("dpdp", "dpdpa"), ("ai risk platform", "gordon_risk")]
FOCUS = {  # where the data says each channel works (see diagnosis)
    "Outbound Calling": {"industry": {"BFSI", "IT/ITES", "Healthcare"}, "country": {"India"}},
    "LinkedIn": {"industry": None, "country": None},
}


def _rates(v, accounts, channel):
    c = v[v.stage.isin(C.CLOSED_STAGES) & v.channel.eq(channel)].merge(
        accounts[["account_id", "segment", "industry"]], on="account_id", how="left", suffixes=("", "_a"))
    c["won"] = c.stage.eq("Closed Won")
    glob = c.won.mean()
    g = c.groupby(["segment", "industry"]).won.agg(["sum", "size"])
    rate = (g["sum"] + 20 * glob) / (g["size"] + 20)
    sku = (c[c.won & ~c.primary_sku_code.isin(NON_CYBER)].groupby(["segment", "industry"]).primary_sku_code
           .agg(lambda s: s.value_counts().index[0]))
    size = c[c.won].groupby("segment").amount_inr.median()
    return rate, glob, sku, size, len(c)


def build(t, top_n=100):
    snap = pd.Timestamp(t["_meta"].snapshot_date.iloc[0])
    d, acc, k, L, p = t["deals"], t["accounts"], t["contacts"], t["leads"], t["products"].set_index("sku_code")
    v = d[d.is_valid]
    acc = acc[~acc.is_duplicate_account].copy()
    customers = set(v[v.stage.eq("Closed Won")].account_id)
    open_acc = set(v[v.stage.isin(C.OPEN_STAGES)].account_id)
    recent_lost = set(v[v.stage.isin(C.EXIT_STAGES) & (v.close_date > snap - pd.Timedelta(days=120))].account_id)
    pros = acc[~acc.account_id.isin(customers | open_acc | recent_lost)].copy()
    persona = k[k.job_title.isin(PERSONAS)].sort_values("seniority").groupby("account_id").first()
    pros["contact_name"] = pros.account_id.map(persona.first_name + " " + persona.last_name)
    pros["contact_title"] = pros.account_id.map(persona.job_title)
    intent = L[(L.created_at > snap - pd.Timedelta(days=120)) & L.intent.isin(["High", "Medium"]) & L.account_id.notna()]
    last_intent = intent.sort_values("created_at").groupby("account_id").last()
    out = {}
    taken: set = set()                     # one motion per account: LinkedIn (intent) first
    for ch in ["LinkedIn", "Outbound Calling"]:
        rate, glob, sku, size, n = _rates(v, t["accounts"], ch)
        x = pros[~pros.account_id.isin(taken)].copy()
        f = FOCUS[ch]
        if f["industry"]:
            x = x[x.industry.isin(f["industry"]) & x.country.isin(f["country"])]
        x["p_win"] = [rate.get((s, i), glob) for s, i in zip(x.segment, x.industry)]
        x["deal_size_inr"] = x.segment.map(size).fillna(size.median())
        x["lead_sku"] = [sku.get((s, i), "vapt") for s, i in zip(x.segment, x.industry)]
        x["intent_signal"] = x.account_id.map(last_intent.message)
        from_intent = x.intent_signal.fillna("").str.lower().map(
            lambda m: next((sk for k, sk in INTENT_SKU if k in m), None))
        x["lead_sku"] = from_intent.fillna(x.lead_sku)
        x["lead_product"] = x.lead_sku.map(p.product_name)
        x["intent_level"] = x.account_id.map(last_intent.intent)
        # a call list needs a named buyer; lookalikes need a known industry
        x = x[x.contact_title.notna() & (x.intent_signal.notna() | x.industry.ne("Unknown"))]
        boost = np.where(x.intent_level.eq("High"), 1.6, np.where(x.intent_level.eq("Medium"), 1.25, 1.0))
        boost = boost * np.where(x.contact_title.notna(), 1.0, 0.6) * np.where(x.is_regulated.eq("Yes"), 1.1, 1.0)
        boost = boost * x.account_tier.map({"Tier 1": 1.1, "Tier 2": 1.05}).fillna(1.0)
        boost = boost * np.where(x.contact_title.isin(["CISO", "Head of Information Security", "CFO"]), 1.05, 1.0)
        x["expected_value_inr"] = x.p_win * x.deal_size_inr * boost
        x["reason_now"] = np.where(x.intent_signal.notna(), "Recent form fill: " + x.intent_signal.fillna(""),
                                   "Lookalike: " + x.segment + " " + x.industry + " wins at "
                                   + (x.p_win * 100).round(0).astype(int).astype(str) + "% on " + ch)
        x = x.sort_values("expected_value_inr", ascending=False).head(top_n)
        taken |= set(x.account_id)
        x.insert(0, "rank", range(1, len(x) + 1))
        out[ch] = x[["rank", "account_id", "account_name_clean", "industry", "segment", "city", "country", "account_tier",
                     "contact_name", "contact_title", "lead_product", "p_win", "deal_size_inr", "expected_value_inr",
                     "reason_now"]].rename(columns={"account_name_clean": "account"})
        out[ch + "_n"] = n
    return out
