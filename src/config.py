"""Central configuration: paths, business rules and normalisation maps.

Every rule that changes a number lives here so a reviewer can see (and change)
it in one place. Nothing in this file is specific to one export: the pipeline
re-runs on a fresh CRM extract dropped into data/raw/.
"""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
OUT_DIR = ROOT / "outputs"

# The newest .xlsx in data/raw is used unless a path is passed explicitly.
RAW_GLOB = "*.xlsx"

# ---------------------------------------------------------------- business
FY_TARGET_INR = 398e7            # board-approved FY27 bookings target (INR 398 Cr)
FY_START = "2026-04-01"
FY_END = "2027-03-31"
CR = 1e7                         # 1 crore

STAGE_ORDER = [
    "Lead", "Meeting Fixed", "Demo & Requirements", "Questionnaire",
    "Scoping (Sales Ops)", "Procurement", "Negotiation", "Signed PO Received",
    "Invoice Request", "Invoice Sent", "Closed Won",
]
EXIT_STAGES = ["Closed Lost", "Cold"]
CLOSED_STAGES = ["Closed Won"] + EXIT_STAGES
OPEN_STAGES = STAGE_ORDER[:-1]
LATE_STAGES = ["Signed PO Received", "Invoice Request", "Invoice Sent"]

# Default CRM probability for each stage (the value the CRM *should* carry).
STAGE_PROB = {
    "Lead": 0.10, "Meeting Fixed": 0.20, "Demo & Requirements": 0.20,
    "Questionnaire": 0.30, "Scoping (Sales Ops)": 0.50, "Procurement": 0.70,
    "Negotiation": 0.90, "Signed PO Received": 0.90, "Invoice Request": 0.90,
    "Invoice Sent": 0.90, "Closed Won": 1.0, "Closed Lost": 0.0, "Cold": 0.10,
}

# ----------------------------------------------------------- cleaning rules
# Deals whose name matches this are test / sandbox records and are excluded.
TEST_DEAL_RE = re.compile(
    r"\b(test|testing|demo deal|dummy|sandbox|sample deal|do not use|"
    r"training|uat|qa automation|mock deal|trial entry|archive me|zzz?)\b|"
    r"^zz|demo - onboarding",
    re.I,
)
# A Lead-stage deal on the same account + primary SKU as an earlier deal,
# created within this many days, is treated as a duplicate (CRM sync re-create).
DUP_WINDOW_DAYS = 7
# Deal amount is accepted if within this tolerance of the line-item value.
AMOUNT_TOLERANCE = 0.03
GST_RATE = 0.18
# Open deals whose expected close date is this many days in the past are stale.
STALE_CLOSE_DAYS = 30
# Open deals sitting in one stage longer than this many days are aged.
AGEING_DAYS = {"Lead": 30, "Meeting Fixed": 30, "Demo & Requirements": 45,
               "Questionnaire": 45, "Scoping (Sales Ops)": 45, "Procurement": 60,
               "Negotiation": 45, "Signed PO Received": 30, "Invoice Request": 30,
               "Invoice Sent": 45}

# ------------------------------------------------------- normalisation maps
COUNTRY_MAP = {
    "india": "India", "bharat": "India", "in": "India", "ind": "India",
    "uae": "UAE", "u.a.e": "UAE", "united arab emirates": "UAE", "dubai": "UAE",
    "usa": "USA", "us": "USA", "u.s.a.": "USA", "united states": "USA",
    "uk": "UK", "gb": "UK", "england": "UK", "united kingdom": "UK",
    "singapore": "Singapore", "sg": "Singapore", "sgp": "Singapore",
}
CITY_MAP = {
    "madras": "Chennai", "chennai": "Chennai",
    "bombay": "Mumbai", "mumbai": "Mumbai", "mumbai suburban": "Mumbai",
    "navi mumbai": "Mumbai",
    "blr": "Bengaluru", "bangalore": "Bengaluru", "bengaluru": "Bengaluru",
    "bengaluru urban": "Bengaluru",
    "hyd": "Hyderabad", "hyderabad": "Hyderabad", "secunderabad": "Hyderabad",
    "pune": "Pune", "pimpri-chinchwad": "Pune",
    "delhi": "Delhi NCR", "new delhi": "Delhi NCR", "gurgaon": "Delhi NCR",
    "gurugram": "Delhi NCR", "noida": "Delhi NCR", "delhi ncr": "Delhi NCR",
}
INDUSTRY_MAP = {
    "bfsi": "BFSI", "banking & financial services": "BFSI", "financial services": "BFSI",
    "it/ites": "IT/ITES", "information technology": "IT/ITES", "it": "IT/ITES",
    "manufacturing": "Manufacturing", "mfg": "Manufacturing",
    "healthcare": "Healthcare", "health care": "Healthcare",
    "retail/e-commerce": "Retail/E-commerce", "retail": "Retail/E-commerce",
    "ecommerce": "Retail/E-commerce",
}
LEAD_SOURCE_MAP = {
    # outbound calling
    "outbound calling": "Outbound Calling", "ob": "Outbound Calling",
    "cold call": "Outbound Calling", "outbound": "Outbound Calling",
    "tele-calling": "Outbound Calling", "cold calling": "Outbound Calling",
    "sdr call": "Outbound Calling",
    # linkedin
    "linkedin": "LinkedIn", "sales navigator": "LinkedIn", "linkedin ads": "LinkedIn",
    "li": "LinkedIn", "linkedin inbound": "LinkedIn", "linkedin dm": "LinkedIn",
    # existing client base
    "existing client": "Existing Client", "upsell": "Existing Client",
    "cross-sell": "Existing Client", "crq": "Existing Client",
    "account mining": "Existing Client",
    # partner / referral / event
    "partner": "Partner", "broker": "Partner", "channel": "Partner",
    "partner referral": "Partner",
    "referral": "Referral", "ref": "Referral", "word of mouth": "Referral",
    "customer referral": "Referral",
    "event": "Event", "events": "Event", "conference": "Event", "expo": "Event",
    "other": "Other",
}
LOST_REASON_MAP = {
    "no decision / went dark": "No decision / went dark", "no response": "No decision / went dark",
    "not responding": "No decision / went dark", "ghosted": "No decision / went dark",
    "nr": "No decision / went dark",
    "price": "Price", "price too high": "Price", "pricing": "Price",
    "commercials": "Price", "too expensive": "Price",
    "no budget": "No budget", "budget issue": "No budget",
    "no budgets this fy": "No budget", "budget": "No budget",
    "lost to competitor": "Lost to competitor", "competition": "Lost to competitor",
    "went with competitor": "Lost to competitor",
    "timing": "Timing", "not now": "Timing", "next year": "Timing",
    "procurement or legal blocked": "Procurement or legal blocked",
    "vendor onboarding issue": "Procurement or legal blocked",
    "legal": "Procurement or legal blocked", "procurement": "Procurement or legal blocked",
    "chose in-house": "Chose in-house", "poor fit": "Poor fit", "other": "Other",
}
# Lead form fills that are clearly not B2B buyers
JUNK_LEAD_TITLES = {"student", "business development executive", "job seeker", "intern"}
FREE_EMAIL_DOMAINS = {"gmail.com", "yahoo.com", "hotmail.com", "outlook.com",
                      "rediffmail.com", "yahoo.co.in", "icloud.com"}
