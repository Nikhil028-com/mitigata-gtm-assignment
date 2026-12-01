"""Call-note signal extraction (BANT + competitor + objections).

Two layers:
  1. Deterministic phrase rules (this file). Reps write in a small set of
     recurring phrases, so regex covers the large majority of notes at zero cost
     and with no hallucination risk.
  2. LLM fallback only for notes the rules cannot read (Hinglish, shorthand,
     free text). See src/llm.py -> extract_signals_llm(). Without an API key the
     note is marked 'unparsed' and the pipeline still runs.
"""
from __future__ import annotations

import re

import pandas as pd

RULES = {
    # signal: [(pattern, value)]
    "budget": [
        (r"budget is approved|cfo has signed off|funds earmarked", "approved"),
        (r"budget not approved|needs a business case", "needs_business_case"),
        (r"no budget line|carve it out", "not_allocated"),
        (r"money is tight|budget next quarter|hold pe", "constrained"),
    ],
    "authority": [
        (r"person who signs was on the call|confirmed the decision sits with them|is the approver", "approver_engaged"),
        (r"take it to their boss|final call is with someone|not sure who decides", "approver_not_met"),
        (r"could not find out who approves", "unknown"),
    ],
    "timeline": [
        (r"kick off within the month|audit date is fixed|needs to start in 3 to 4 weeks|po out before quarter end|close this quarter", "this_quarter"),
        (r"next fy project|after diwali|next quarter", "later"),
        (r"timeline is vague|no urgency", "vague"),
    ],
    "procurement": [
        (r"vendor onboarding takes|needs 3 quotes", "slow_procurement"),
    ],
    "objection": [
        (r"pushed back on price|asked for a discount", "price"),
        (r"team is stretched|worried about effort", "effort"),
        (r"where the data is stored", "data_residency"),
        (r"ran out of time before pricing|did not get to commercials", "pricing_not_discussed"),
    ],
}
NEED_RULES = [
    (r"customer is demanding certification|customer is asking for soc 2", "Customer-driven certification", ["soc2_type2", "iso_27001"]),
    (r"board asked for cyber cover|peer got breached", "Board wants cyber cover", ["cyber_ins"]),
    (r"ransomware sub-limit|heavy exclusions|renewal premium", "Unhappy with current policy terms", ["cyber_ins", "cyber_excess", "ransomware_ins"]),
    (r"isms half built", "Half-built ISMS", ["iso_27001", "isms_impl"]),
    (r"phishing incident", "Recent phishing incident", ["gordon_phish", "phishing_assess", "cyber_crime_ins"]),
    (r"nobody watching alerts|no one monitoring", "No out-of-hours monitoring", ["managed_soc", "gordon_ai_soc"]),
    (r"no pentest done|open findings from last vapt", "VAPT overdue / open findings", ["vapt"]),
    (r"one view of risk across vendors", "Vendor risk visibility", ["gordon_vendor_risk"]),
    (r"ai tools with no policy", "Uncontrolled AI use", ["iso_42001", "gordon_risk"]),
    (r"dpdp obligations unclear", "DPDP readiness", ["dpdpa"]),
]
COMPETITOR_RE = re.compile(r"(ShieldCore|Fortiva Labs|Aegis Grid|CyberNest|Big 4 consulting firm)")
HINGLISH_RE = re.compile(r"\b(bhej|bola|hai|mein|diya|abhi|nahi|karna)\b")
LOW_INFO_RE = re.compile(r"^(spoke to client|rnr|call not picked|sent mail|follow up done|as discussed|good call|"
                         r"meeting happened|boss is travelling|call back after|-|discussed|intrested|"
                         r"will share|they liked|pricing bhej|client bola)", re.I)


def extract(note: str) -> dict:
    out = {k: None for k in RULES}
    out.update(need=None, need_skus=None, competitor=None, incumbent_ending=False, parse_status="parsed")
    if not isinstance(note, str) or not note.strip():
        out["parse_status"] = "empty"
        return out
    low = note.lower()
    hit = False
    for sig, rules in RULES.items():
        for pat, val in rules:
            if re.search(pat, low):
                out[sig] = val
                hit = True
                break
    for pat, label, skus in NEED_RULES:
        if re.search(pat, low):
            out["need"], out["need_skus"] = label, ";".join(skus)
            hit = True
            break
    m = COMPETITOR_RE.search(note)
    if m:
        out["competitor"] = m.group(1)
        out["incumbent_ending"] = "contract ends soon" in low
        hit = True
    if HINGLISH_RE.search(low) or not hit:
        # Hinglish or unknown phrasing: rules may be partial -> send to the LLM layer
        if HINGLISH_RE.search(low) or not LOW_INFO_RE.search(note.strip()):
            out["parse_status"] = "needs_llm"
        else:
            out["parse_status"] = "low_info"
    return out


def extract_all(notes: pd.DataFrame) -> pd.DataFrame:
    sig = pd.DataFrame([extract(x) for x in notes.note_text], index=notes.index)
    return pd.concat([notes, sig], axis=1)


def deal_signals(notes_sig: pd.DataFrame) -> pd.DataFrame:
    """Latest non-null value of each signal per deal."""
    s = notes_sig.sort_values("note_date")
    cols = list(RULES) + ["need", "need_skus", "competitor"]
    s = s.rename(columns={"competitor": "competitor"})
    agg = s.groupby("deal_id")[cols].agg(lambda x: x.dropna().iloc[-1] if x.notna().any() else None)
    agg["incumbent_ending"] = s.groupby("deal_id").incumbent_ending.any()
    agg["notes"] = s.groupby("deal_id").size()
    agg["low_info_share"] = s.groupby("deal_id").parse_status.apply(lambda x: (x != "parsed").mean())
    return agg
