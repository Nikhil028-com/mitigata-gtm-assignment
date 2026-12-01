"""Outreach asset generator: call script + LinkedIn sequence per account. No email.

Step 1 (deterministic): build a FACTS block for the account from the clean data
        (contact, CRQ gap, numbers, renewal month, call-note signals, proof points).
Step 2 (deterministic): assemble a draft from persona- and SKU-specific blocks.
Step 3 (optional LLM): polish wording using only FACTS (see llm.py).

Generated assets are drafts for the account owner. Nothing is sent.
"""
from __future__ import annotations

import json

import pandas as pd

from . import llm

SKU_ANGLE = {
    "cyber_ins": ("cyber insurance", "a policy sized to your modelled loss, with ransomware and BI cover that pays",
                  "how your cover compares with your modelled loss and what a claim would actually pay"),
    "cyber_excess": ("a cyber top-up layer", "an excess layer that closes the gap between cover and modelled loss",
                     "the gap between your sum insured and modelled loss, and what a top-up layer costs"),
    "vapt": ("VAPT", "a CERT-In empanelled VAPT with a re-test included",
             "which systems are due for testing and what an auditor will ask for"),
    "managed_soc": ("24x7 managed SOC", "24x7 monitoring and response without hiring a night shift",
                    "who watches your alerts after hours today and what it would take to cover the gap"),
    "managed_edr": ("managed EDR", "full endpoint coverage with a team watching it",
                    "how to get endpoint coverage to 100% quickly"),
    "ir_retainer": ("an incident response retainer", "a pre-agreed IR team on call with guaranteed response times",
                    "what happens in the first 24 hours of an incident today"),
    "tabletop": ("a ransomware tabletop and restore test", "a 3-hour exercise that tests your restore and decision-making",
                 "whether your backups would restore in time"),
    "iso_42001": ("ISO 42001 / AI governance", "an AI usage policy and controls mapped to ISO 42001",
                  "where AI tools are in use and what a light governance policy would cover"),
    "iso_27001": ("ISO 27001", "an ISO 27001 programme run end to end to certification",
                  "a realistic path and timeline to certification"),
    "soc2_type2": ("SOC 2 Type II", "a SOC 2 readiness-to-report programme",
                   "what your customers are asking for and the fastest route to a report"),
    "pci_dss": ("PCI DSS v4.0", "a PCI DSS gap assessment and certification", "your PCI scope and gaps"),
    "rbi_cyber": ("RBI cyber security framework compliance", "an RBI framework gap assessment",
                  "the open items before your next RBI inspection"),
    "sebi_cyber": ("SEBI CSCRF compliance", "a SEBI CSCRF readiness review", "your CSCRF gaps"),
    "irdai_cyber": ("IRDAI cyber guidelines compliance", "an IRDAI guideline gap assessment", "your IRDAI gaps"),
    "dpdpa": ("DPDP Act readiness", "a DPDP gap assessment and consent/notice fixes", "your DPDP obligations"),
    "cert_in": ("CERT-In compliance", "CERT-In directions readiness, including 6-hour reporting", "your CERT-In readiness"),
    "gdpr": ("GDPR compliance", "a GDPR gap assessment", "your GDPR exposure"),
    "hipaa": ("HIPAA compliance", "a HIPAA readiness review", "your HIPAA gaps"),
    "gordon_vendor_risk": ("vendor risk scoring", "continuous risk scores for every critical vendor",
                           "which of your vendors carry the most risk"),
    "gordon_risk": ("cyber risk quantification", "a board-ready rupee number for cyber risk",
                    "how to put a rupee number on cyber risk for the board"),
}
OBJECTIONS = {
    "price": ("We already pay for something similar / it is expensive",
              "Understood. Because you are already a client, we can scope this against what you have so you only pay for the gap. "
              "Can I show you the number we would start from?"),
    "effort": ("Our team is stretched", "That is exactly why this is run by our team end to end. Your side is a 45-minute kick-off and one review."),
    "data_residency": ("Where is the data stored?", "Data stays in India (AWS Mumbai). I can share our data-handling note before the call."),
    "pricing_not_discussed": ("Send me pricing first", "Happy to. The price depends on scope, so a 20-minute call gets you an exact number, not a range."),
    "budget": ("No budget this year", "Many clients fund this from the existing security or insurance line. If it does not fit this FY, we can lock today's price for April."),
    "timing": ("Not now / next FY", "Fair. Can we do the 30-minute CRQ review now so the decision in April is quick? No commitment."),
    "incumbent": ("We already have a vendor", "Makes sense. Most clients use our review as a second opinion before their renewal. If the current setup is right, you will hear that from us."),
}


def facts_for(row: pd.Series, t: dict, sc: dict) -> dict:
    deals, li = t["deals"], t["line_items"]
    v = deals[deals.is_valid & deals.stage.eq("Closed Won")]
    acc = t["accounts"].set_index("account_id")
    owned = (v[v.account_id == row.account_id].merge(li[["deal_id", "product_name"]], on="deal_id")
             .sort_values("close_date").product_name.dropna().unique().tolist())
    ind = acc.industry.get(row.account_id)
    peers = v.merge(t["accounts"][["account_id", "industry"]], on="account_id")
    peers = peers[(peers.industry == ind) & (peers.primary_sku_code == row.sku_code)].account_id.nunique()
    first = (row.contact_name or "").split(" ")[0] if isinstance(row.contact_name, str) else "there"
    f = {
        "account": row.account_name_clean, "industry": ind, "city": row.city,
        "contact_first_name": first, "contact_title": row.contact_title,
        "filled_our_crq": bool(row.is_crq_respondent),
        "lead_product": row.product_name, "second_product": row.second_sku,
        "crq_gap": row.gap_fact, "crq_risk_score": int(row.crq_risk_score) if pd.notna(row.crq_risk_score) else None,
        "modelled_annual_loss_cr": round(float(row.estimated_annual_loss_inr_cr), 1) if pd.notna(row.estimated_annual_loss_inr_cr) else None,
        "top_concern": row.top_concern, "policy_renewal_month": row.policy_renewal_month,
        "already_buys_from_us": owned[-3:], "peer_clients_same_industry_same_product": int(peers),
        "call_note_need": row.get("note_need"), "call_note_competitor": row.get("note_competitor"),
        "call_note_objection": row.get("note_objection"), "account_owner": row.owner_name,
    }
    # NaN -> None so templates and JSON stay clean
    return {k: (None if (not isinstance(v, (list, dict, str, bool)) and pd.isna(v)) else v) for k, v in f.items()}


def draft_for(f: dict, sku: str) -> dict:
    name, offer, topic = SKU_ANGLE.get(sku, (f["lead_product"], f["lead_product"], "the gap in your CRQ"))
    owned = ", ".join(f["already_buys_from_us"]) if f["already_buys_from_us"] else "your earlier work with us"
    crq_line = ("Thank you for filling in our cyber risk questionnaire. " if f["filled_our_crq"]
                else "Your team filled in our cyber risk questionnaire. ")
    loss = f"INR {f['modelled_annual_loss_cr']} Cr" if f["modelled_annual_loss_cr"] is not None else "a material amount"
    peers = (f"{f['peer_clients_same_industry_same_product']} other {f['industry']} clients already use this with us. "
             if f["peer_clients_same_industry_same_product"] >= 2 else "")
    trigger = ""
    if f["policy_renewal_month"] and sku in ("cyber_ins", "cyber_excess"):
        trigger = f"Your cyber policy renews in {f['policy_renewal_month']}, so now is the time to compare. "
    if f["call_note_need"]:
        trigger += f"Our last conversation also flagged: {f['call_note_need'].lower()}. "

    opening = (f"Hi {f['contact_first_name']}, this is {f['account_owner']} from Mitigata. We work with {f['account']} on {owned}. "
               f"{crq_line}One thing stood out: {f['crq_gap']}. Do you have two minutes?")
    script = "\n".join([
        f"OPENER: {opening}",
        f"WHY NOW: {trigger or 'Budgets for next year are being set now. '}Your CRQ puts modelled annual loss at {loss}"
        + (f" with a risk score of {f['crq_risk_score']}/100" if f["crq_risk_score"] is not None else "") + ".",
        f"VALUE: We can offer {offer}. {peers}".strip(),
        "QUALIFY: (1) Who else would be involved in a decision on this? (2) Is there budget in this FY's security or insurance line? "
        "(3) What would need to be true to start before 31 March? (4) What are you using today, and when does it renew?",
        f"ASK: Can we book 30 minutes this week to walk through {topic}? I will bring the CRQ numbers.",
        f"IF NOT NOW: Can I send a one-page summary of your CRQ gaps on LinkedIn and call back on a date that suits you?",
    ])
    note = (f"Hi {f['contact_first_name']}, {f['account_owner']} from Mitigata here. We support {f['account']} and I had "
            f"a look at your CRQ results. Would like to connect and share one finding.")
    trig_m1 = trigger if (f["policy_renewal_month"] or "") not in f["crq_gap"] or not trigger.startswith("Your cyber policy") \
        else trigger.split(". ", 1)[1] if ". " in trigger else ""
    m1 = (f"Thanks for connecting, {f['contact_first_name']}. Your CRQ shows {f['crq_gap']}. "
          f"{trig_m1}{peers}Worth a 30-minute review of {topic}?")
    m2 = (f"{f['contact_first_name']}, a quick follow-up. Modelled annual loss for {f['account']} is {loss}. "
          f"{offer[0].upper() + offer[1:]} is usually the fastest way to reduce it. "
          f"Happy to share a one-page summary first if that helps.")
    m3 = (f"Last note from me, {f['contact_first_name']}. If {name} is not a priority this quarter, "
          f"I can lock today's pricing for April. Shall I send the CRQ summary anyway?")
    obj_key = f["call_note_objection"] if f["call_note_objection"] in OBJECTIONS else None
    objs = [OBJECTIONS[k] for k in [obj_key, "incumbent" if f["call_note_competitor"] else None, "budget", "timing"] if k]
    objection_text = "\n".join(f"- \"{q}\" -> {a}" for q, a in objs[:3])
    return {"call_script": script, "li_connection_note": note[:300], "li_message_1": m1, "li_message_2_day4": m2,
            "li_message_3_day10": m3, "objection_handling": objection_text}


def generate(top: pd.DataFrame, t: dict, sc: dict, n: int = 20) -> pd.DataFrame:
    out = []
    for _, row in top.head(n).iterrows():
        f = facts_for(row, t, sc)
        draft = draft_for(f, row.sku_code)
        final, mode = llm.polish_outreach(f, draft)
        out.append({"rank": row["rank"], "account_id": row.account_id, "account": row.account_name_clean,
                    "contact": row.contact_name, "contact_title": row.contact_title, "owner": row.owner_name,
                    "lead_product": row.product_name, "generation_mode": mode, **final,
                    "facts_json": json.dumps(f, default=str)})
    return pd.DataFrame(out)


def to_markdown(df: pd.DataFrame) -> str:
    parts = ["# Outreach assets - top 20 existing-client accounts\n",
             "_Generated by `run_pipeline.py` from the clean data. Drafts only: nothing has been sent, "
             "and no company or person in the dataset has been contacted. No email channel._\n"]
    for _, r in df.iterrows():
        parts.append(f"\n## {r['rank']}. {r.account} - lead with {r.lead_product}\n")
        parts.append(f"**Call:** {r.contact} ({r.contact_title}) - **Owner:** {r.owner} - _mode: {r.generation_mode}_\n")
        parts.append("\n### Call script\n" + "\n".join(f"- {line}" for line in r.call_script.split("\n")))
        parts.append("\n\n### LinkedIn sequence\n"
                     f"- **Day 0 connection note ({len(r.li_connection_note)} chars):** {r.li_connection_note}\n"
                     f"- **Day 1 after accept:** {r.li_message_1}\n"
                     f"- **Day 4:** {r.li_message_2_day4}\n"
                     f"- **Day 10:** {r.li_message_3_day10}\n")
        parts.append("\n### Likely objections\n" + r.objection_handling + "\n")
    return "\n".join(parts)
