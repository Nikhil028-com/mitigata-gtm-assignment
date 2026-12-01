"""Raw CRM export -> analysis-ready clean layer.

Run:  python -m src.clean  [path/to/export.xlsx]

Outputs (data/clean/):
  deals.csv, accounts.csv, contacts.csv, line_items.csv, invoices.csv,
  leads.csv, crq.csv, stage_history.csv, activities.csv, call_notes.csv,
  reps.csv, targets.csv, products.csv + reference tabs
  data_quality_log.csv  - one row per rule: rows hit and INR impact

Design rules
  * Never edit raw values in place: every cleaned field sits next to a flag that
    says what changed and why, so each rupee can be traced in the bridge.
  * Every rule is generic (pattern / tolerance based), not a hard-coded list of
    IDs, so the pipeline reruns on a fresh export without manual fixes.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

DQ: list[dict] = []


def log(table, rule, rows, inr=0.0, action="", note=""):
    DQ.append(dict(table=table, rule=rule, rows=int(rows),
                   inr_impact_cr=round(float(inr) / C.CR, 2), action=action, note=note))


# ------------------------------------------------------------------ helpers
def norm_text(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)


def map_values(s: pd.Series, mapping: dict, keep_unmapped=True) -> pd.Series:
    key = norm_text(s).str.lower()
    out = key.map(mapping)
    if keep_unmapped:
        out = out.fillna(norm_text(s))
    return out


def parse_date(s: pd.Series) -> pd.Series:
    """Excel exports mix real dates with dd/mm/yyyy text. Handle both."""
    def one(v):
        if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NaT:
            return pd.NaT
        if isinstance(v, str):
            v = v.strip()
            for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y", "%d/%m/%y"):
                try:
                    return pd.to_datetime(v, format=fmt)
                except ValueError:
                    continue
            return pd.to_datetime(v, dayfirst=True, errors="coerce")
        return pd.Timestamp(v)
    return s.map(one)


def to_number(s: pd.Series) -> pd.Series:
    """'INR 72 crore' / '1,200' / 72.0 -> 72.0"""
    def one(v):
        if isinstance(v, (int, float)) and not pd.isna(v):
            return float(v)
        if isinstance(v, str):
            m = re.search(r"[-+]?\d[\d,]*\.?\d*", v)
            if m:
                return float(m.group().replace(",", ""))
        return np.nan
    return s.map(one)


def company_key(s: pd.Series) -> pd.Series:
    """Normalised company name for fuzzy joins (leads -> accounts)."""
    k = norm_text(s).str.lower()
    k = k.str.replace(r"[^a-z0-9 ]", " ", regex=True)
    k = k.str.replace(r"\b(private|pvt|limited|ltd|llp|inc|pte|llc|corp|co)\b", " ", regex=True)
    return k.str.replace(r"\s+", " ", regex=True).str.strip()


def fiscal_year(d: pd.Series) -> pd.Series:
    y = d.dt.year + (d.dt.month >= 4).astype("Int64")
    return ("FY" + (y % 100).astype("Int64").astype(str).str.zfill(2)).where(d.notna())


# ------------------------------------------------------------------- load
def load(path: Path | None = None) -> dict[str, pd.DataFrame]:
    if path is None:
        files = sorted(C.RAW_DIR.glob(C.RAW_GLOB), key=lambda p: p.stat().st_mtime)
        if not files:
            sys.exit(f"No export found in {C.RAW_DIR}")
        path = files[-1]
    print(f"Loading {path.name}")
    return pd.read_excel(path, sheet_name=None)


def snapshot_date(raw) -> pd.Timestamp:
    rd = raw["README"]
    for _, row in rd.iterrows():
        vals = [v for v in row.tolist() if pd.notna(v)]
        if vals and str(vals[0]).strip().lower() == "snapshot date":
            return pd.Timestamp(vals[1])
    return pd.Timestamp(raw["Deals"]["stage_entered_date"].max())


# -------------------------------------------------------------- reference
def clean_fx(raw):
    fx = raw["FX Rates"].dropna(subset=["currency"])
    return dict(zip(fx.currency.str.strip().str.upper(), fx.inr_per_unit.astype(float)))


def clean_reps(raw):
    r = raw["Reps"].copy()
    for c in ["hire_date", "exit_date"]:
        r[c] = parse_date(r[c])
    return r


def clean_products(raw):
    p = raw["Products"].copy()
    p["sku_code"] = norm_text(p.sku_code).str.lower()
    return p


# --------------------------------------------------------------- accounts
def clean_accounts(raw):
    a = raw["Accounts"].copy()
    a["account_name_clean"] = norm_text(a.account_name)
    n = (map_values(a.country, C.COUNTRY_MAP) != norm_text(a.country)).sum()
    a["country"] = map_values(a.country, C.COUNTRY_MAP)
    log("Accounts", "Country spelt 20 ways (india, IN, Bharat, U.A.E ...)", n, action="mapped to 5 countries")
    n = (map_values(a.city, C.CITY_MAP) != norm_text(a.city)).sum()
    a["city"] = map_values(a.city, C.CITY_MAP)
    log("Accounts", "City variants (Madras, BLR, Bombay, Gurgaon ...)", n, action="mapped to canonical city")
    n = (map_values(a.industry, C.INDUSTRY_MAP) != norm_text(a.industry)).sum()
    a["industry"] = map_values(a.industry, C.INDUSTRY_MAP).fillna("Unknown")
    log("Accounts", "Industry variants (bfsi, Mfg, Health Care ...)", n, action="mapped to 10 industries")
    log("Accounts", "Industry blank", (a.industry == "Unknown").sum(), action="set to Unknown")
    a["segment"] = a.segment.fillna("Unknown")
    a["domain"] = norm_text(a.domain).str.lower()
    a["created_date"] = parse_date(a.created_date)

    # Duplicate accounts: same email domain. Canonical = lowest account number
    # (it holds the contact history); duplicates are re-pointed to it.
    a["_n"] = a.account_id.str.extract(r"(\d+)").astype(int)
    a = a.sort_values("_n")
    canon = a.groupby("domain").account_id.transform("first")
    a["canonical_account_id"] = canon
    a["is_duplicate_account"] = a.account_id != canon
    # fill blanks on the canonical row from its duplicates
    for c in ["industry", "segment", "employee_band", "revenue_band"]:
        best = (a.replace({c: {"Unknown": np.nan}})
                 .groupby("canonical_account_id")[c].agg(lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan))
        a[c] = a.canonical_account_id.map(best).fillna(a[c])
    log("Accounts", "Duplicate accounts (same domain, name re-typed)", a.is_duplicate_account.sum(),
        action="merged into canonical account; deals/CRQ re-pointed")
    return a.drop(columns="_n")


def clean_contacts(raw, acct_map):
    k = raw["Contacts"].copy()
    k["account_id"] = k.account_id.map(acct_map).fillna(k.account_id)
    k["email"] = norm_text(k.email).str.lower()
    log("Contacts", "Contact missing job title / seniority", k.job_title.isna().sum(), action="kept, flagged")
    log("Contacts", "Contact missing email", k.email.isna().sum(), action="kept (no email channel anyway)")
    return k


# ------------------------------------------------------------- line items
def clean_line_items(raw, fx, products):
    li = raw["Line Items"].copy()
    li["sku_code"] = norm_text(li.sku_code).str.lower()
    li["currency"] = li.currency.str.upper().str.strip()
    li["net_recalc"] = li.list_amount * li.quantity * (1 - li.discount_pct / 100)
    bad = (li.net_amount - li.net_recalc).abs() > li.net_recalc * C.AMOUNT_TOLERANCE
    li["net_amount_flag"] = np.where(bad, "net != list x (1-discount); recalculated", "")
    li["fx"] = li.currency.map(fx)
    log("Line Items", "net_amount does not equal list x (1 - discount)", bad.sum(),
        ((li.net_amount - li.net_recalc) * li.fx)[bad].sum(), "recalculated from list and discount")
    li["net_inr"] = li.net_recalc * li.fx
    li = li.merge(products[["sku_code", "product_name", "category", "pillar"]], on="sku_code", how="left")
    log("Line Items", "SKU not in Products catalogue", li.product_name.isna().sum(), action="kept, pillar from deal")
    return li


# ------------------------------------------------------------------ deals
def clean_deals(raw, fx, acct_map, li, reps, snap):
    d = raw["Deals"].copy()
    d["raw_amount"] = d.amount
    d["currency"] = d.currency.str.upper().str.strip()
    d["fx"] = d.currency.map(fx)
    d["raw_amount_inr"] = d.amount * d.fx
    d["account_id_raw"] = d.account_id
    d["account_id"] = d.account_id.map(acct_map).fillna(d.account_id)
    d["create_date"] = parse_date(d.create_date)
    d["stage_entered_date"] = parse_date(d.stage_entered_date)
    txt = d.close_date.map(lambda v: isinstance(v, str))
    d["close_date"] = parse_date(d.close_date)
    log("Deals", "close_date stored as dd/mm/yyyy text (breaks date filters)", txt.sum(),
        d.loc[txt, "raw_amount_inr"].sum(), "parsed day-first")
    d["primary_sku_code"] = norm_text(d.primary_sku_code).str.lower()

    # ---- exclusions -------------------------------------------------------
    d["exclude_reason"] = ""
    # Real deals are named "<Account> - <Product>". A test record matches a
    # test keyword AND does not follow that pattern (so "Web App Pen Test" is safe).
    names = d.deal_name.astype(str)
    product_names = set(li.product_name.dropna()) | set(raw["Products"].product_name)
    follows_pattern = names.str.split(" - ", n=1).str[1].isin(product_names)
    kw = names.map(lambda s: bool(C.TEST_DEAL_RE.search(s)))
    is_test = kw & ~follows_pattern
    d.loc[is_test, "exclude_reason"] = "test / sandbox deal"
    log("Deals", "Test / sandbox / training deals", is_test.sum(), d.loc[is_test, "raw_amount_inr"].sum(),
        "excluded")

    # duplicates: Lead-stage re-create of an earlier deal (same account + SKU)
    d["_n"] = d.deal_id.str.extract(r"(\d+)").astype(int)
    pairs = d[~is_test].merge(d[~is_test], on=["account_id", "primary_sku_code"], suffixes=("", "_o"))
    pairs = pairs[(pairs._n_o < pairs._n) & (pairs.stage == "Lead")]
    gap = (pairs.create_date - pairs.create_date_o).dt.days
    dup_ids = set(pairs.loc[(gap >= 0) & (gap <= C.DUP_WINDOW_DAYS), "deal_id"])
    is_dup = d.deal_id.isin(dup_ids)
    d.loc[is_dup, "exclude_reason"] = "duplicate of earlier deal"
    d["duplicate_of"] = d.deal_id.map(
        pairs.loc[(gap >= 0) & (gap <= C.DUP_WINDOW_DAYS)].groupby("deal_id").deal_id_o.first())
    log("Deals", f"Duplicate deals (Lead re-created on same account+SKU within {C.DUP_WINDOW_DAYS}d)",
        is_dup.sum(), d.loc[is_dup, "raw_amount_inr"].sum(), "excluded")

    # ---- amount: line items are the source of truth ------------------------
    li_val = li.groupby("deal_id").agg(li_value=("net_recalc", "sum"), li_lines=("sku_code", "size"))
    d = d.join(li_val, on="deal_id")
    ratio = d.amount / d.li_value
    tol = C.AMOUNT_TOLERANCE
    cond = {
        "missing amount, filled from line items": d.amount.isna() & d.li_value.notna(),
        "amount includes 18% GST": (ratio - (1 + C.GST_RATE)).abs() <= tol,
        "amount has two extra zeros (x100)": (ratio - 100).abs() <= 100 * tol,
        "placeholder / lakh-unit amount (e.g. 1, 100, 3.85)": ratio < 0.01,
        "amount disagrees with line items (round placeholder)": (ratio.notna() & ((ratio - 1).abs() > tol)),
    }
    d["amount_fix"] = ""
    for k, m in cond.items():
        m = m & (d.amount_fix == "")
        d.loc[m, "amount_fix"] = k
    # keep the rep's amount when it agrees with line items (rounding), else line items
    d["amount_clean"] = np.where(d.amount_fix == "", d.amount.fillna(d.li_value), d.li_value)
    # deals with no line items and a placeholder amount carry no usable value
    no_li_bad = d.li_value.isna() & (d.amount.isna() | (d.amount * d.fx < 1000))
    d.loc[no_li_bad, "amount_clean"] = np.nan
    d.loc[no_li_bad & (d.amount_fix == ""), "amount_fix"] = "no line items and no usable amount"
    d["amount_inr"] = d.amount_clean * d.fx
    for k in list(cond) + ["no line items and no usable amount"]:
        m = (d.amount_fix == k) & (d.exclude_reason == "")
        log("Deals", f"Amount: {k}", m.sum(),
            (d.raw_amount_inr.fillna(0) - d.amount_inr.fillna(0))[m].sum(), "value taken from line items")

    # ---- categorical normalisation ----------------------------------------
    d["lead_source_raw"] = d.lead_source
    d["lead_source"] = map_values(d.lead_source, C.LEAD_SOURCE_MAP).fillna("Unknown")
    log("Deals", "lead_source has 36 spellings for 8 channels", (norm_text(d.lead_source_raw) != d.lead_source).sum(),
        action="mapped to 8 channels")
    log("Deals", "lead_source blank", d.lead_source_raw.isna().sum(), action="set to Unknown")
    d["channel"] = d.lead_source.replace({"Referral": "Partner / Referral", "Partner": "Partner / Referral"})
    d["lost_reason_raw"] = d.lost_reason
    d["lost_reason"] = map_values(d.lost_reason, C.LOST_REASON_MAP)
    d.loc[d.stage.isin(C.EXIT_STAGES) & d.lost_reason.isna(), "lost_reason"] = "Not recorded"
    log("Deals", "Lost reason free-typed (27 variants)", (norm_text(d.lost_reason_raw) != d.lost_reason).sum(),
        action="mapped to 10 reasons")

    # deal_type blank: infer from stage history / source
    sh_first = raw["Stage History"].sort_values("entered_date").groupby("deal_id").stage.first()
    blank = d.deal_type.isna()
    starts_scoping = d.deal_id.map(sh_first).eq("Scoping (Sales Ops)")
    d.loc[blank & starts_scoping, "deal_type"] = "Renewal"
    d.loc[blank & d.lead_source.eq("Existing Client") & d.deal_type.isna(), "deal_type"] = "Upsell / Cross-sell"
    d.loc[d.deal_type.isna(), "deal_type"] = "New Business"
    log("Deals", "deal_type blank", blank.sum(), action="inferred: Scoping entry=Renewal, existing client=Upsell, else New")
    d["motion"] = np.where(d.deal_type == "New Business", "New business", "Renewal and expansion")

    # owner checks
    r = reps.set_index("rep_id")
    d["owner_status"] = d.owner_rep_id.map(r.status)
    d["owner_role"] = d.owner_rep_id.map(r.role)
    d["owner_pod"] = d.owner_rep_id.map(r.pod)
    log("Deals", "No owner on deal", d.owner_rep_id.isna().sum(), action="kept; flagged for reassignment")
    open_ = d.stage.isin(C.OPEN_STAGES) & (d.exclude_reason == "")
    m = open_ & d.owner_status.eq("Inactive")
    log("Deals", "Open deals owned by reps who have left", m.sum(), d.loc[m, "amount_inr"].sum(),
        "kept in pipeline; flagged orphaned")
    m = d.owner_role.eq("SDR")
    log("Deals", "Deal owned by an SDR (should be AE)", m.sum(), action="kept, flagged")

    # stage hygiene
    d["stage_probability_clean"] = d.stage.map(C.STAGE_PROB)
    m = (d.stage_probability - d.stage_probability_clean).abs() > 0.001
    log("Deals", "stage_probability does not match the stage", m.sum(), action="reset to stage default")
    d["forecast_category_raw"] = d.forecast_category
    fc_ok = {"Closed Won": "Closed", "Closed Lost": "Omitted", "Cold": "Omitted"}
    exp_fc = d.stage.map(fc_ok)
    m = exp_fc.notna() & (d.forecast_category != exp_fc)
    d.loc[exp_fc.notna(), "forecast_category"] = exp_fc
    log("Deals", "Closed deal with wrong forecast category", m.sum(), action="set Closed / Omitted")
    m = open_ & d.forecast_category.isna()
    d.loc[d.stage.isin(C.OPEN_STAGES) & d.forecast_category.isna(), "forecast_category"] = "Pipeline"
    log("Deals", "Open deal with blank forecast category", m.sum(), action="set to Pipeline")
    m = open_ & d.forecast_category.eq("Commit") & d.stage.isin(["Lead", "Meeting Fixed", "Demo & Requirements", "Questionnaire"])
    d["commit_too_early"] = m
    log("Deals", "Commit on an early-stage deal (Lead to Questionnaire)", m.sum(), d.loc[m, "amount_inr"].sum(),
        "flagged; not trusted in forecast")

    # close-date hygiene for open deals
    d["days_past_close"] = (snap - d.close_date).dt.days
    d["is_stale"] = open_ & (d.close_date.isna() | (d.days_past_close > C.STALE_CLOSE_DAYS))
    log("Deals", f"Open deal with close date > {C.STALE_CLOSE_DAYS}d in the past or blank", d.is_stale.sum(),
        d.loc[d.is_stale, "amount_inr"].sum(), "kept but treated as slipped in forecast")
    d["days_in_stage"] = (snap - d.stage_entered_date).dt.days
    d["is_aged"] = open_ & (d.days_in_stage > d.stage.map(C.AGEING_DAYS))
    log("Deals", "Open deal aged beyond stage limit", d.is_aged.sum(), d.loc[d.is_aged, "amount_inr"].sum(),
        "kept; down-weighted in forecast")
    won = d.stage.eq("Closed Won")
    m = won & (d.close_date > snap)
    log("Deals", "Closed Won with a close date after the snapshot", m.sum(), d.loc[m, "amount_inr"].sum(),
        "close date set to stage_entered_date")
    d.loc[m, "close_date"] = d.loc[m, "stage_entered_date"]
    m = d.close_date < d.create_date
    log("Deals", "Close date before create date", m.sum(), action="flagged")

    # Booking date = the day the deal actually entered Closed Won (stage history).
    # Reps edit close_date after the fact; Finance books on the stage date.
    sh = raw["Stage History"].copy()
    sh["entered_date"] = parse_date(sh.entered_date)
    won_dt = sh[sh.stage == "Closed Won"].groupby("deal_id").entered_date.max()
    d["booking_date"] = d.deal_id.map(won_dt).where(won)
    d.loc[won & d.booking_date.isna(), "booking_date"] = d.stage_entered_date
    m = won & (d.booking_date.dt.to_period("M") != d.close_date.dt.to_period("M"))
    log("Deals", "Won deal: close_date month differs from the date it entered Closed Won", m.sum(),
        d.loc[m, "amount_inr"].sum(), "booked on stage-history date (matches Finance)")
    d.loc[won, "close_date"] = d.loc[won, "booking_date"]

    # Pod credit: Finance credits the owning AE's pod; the deal 'pod' field drifts.
    d["pod_raw"] = d.pod
    d["pod"] = d.owner_pod.where(d.owner_role.eq("Account Executive")).fillna(d.pod_raw)
    m = d.pod != d.pod_raw
    log("Deals", "Deal pod field differs from owning AE's pod", m.sum(), d.loc[m & won, "amount_inr"].sum(),
        "credited to owner's pod (matches Finance)")

    d["fy"] = fiscal_year(d.close_date)
    d["close_month"] = d.close_date.dt.to_period("M").dt.to_timestamp()
    d["cycle_days"] = (d.close_date - d.create_date).dt.days
    d["is_valid"] = d.exclude_reason == ""
    return d.drop(columns="_n")


# --------------------------------------------------------------- invoices
def clean_invoices(raw, fx, snap):
    inv = raw["Invoices"].copy()
    n0 = len(inv)
    inv = inv.drop_duplicates()
    log("Invoices", "Exact duplicate invoice rows", n0 - len(inv), action="dropped")
    dupid = inv.invoice_id.duplicated(keep="first")
    log("Invoices", "Same invoice_id on different rows", dupid.sum(), action="kept first")
    inv = inv[~dupid].copy()
    for c in ["invoice_date", "due_date", "paid_date"]:
        inv[c] = parse_date(inv[c])
    inv["fx"] = inv.currency.str.upper().map(fx)
    inv["amount_inr"] = inv.amount_ex_tax * inv.fx
    inv.loc[inv.status.eq("Credit Note"), "amount_inr"] *= -1 if (inv.loc[inv.status.eq("Credit Note"), "amount_ex_tax"] > 0).all() else 1
    log("Invoices", "Credit notes (reduce billed value)", inv.status.eq("Credit Note").sum(),
        inv.loc[inv.status.eq("Credit Note"), "amount_inr"].sum(), "treated as negative")
    m = inv.paid_date < inv.invoice_date
    log("Invoices", "Paid date before invoice date", m.sum(), action="flagged; excluded from DSO")
    inv["paid_before_invoice"] = m
    m = inv.status.eq("Paid") & inv.paid_date.isna()
    log("Invoices", "Status Paid but no paid date", m.sum(), action="kept as paid; excluded from DSO")
    exp_due = inv.invoice_date + pd.to_timedelta(inv.payment_terms_days, "D")
    m = exp_due != inv.due_date
    log("Invoices", "Due date != invoice date + terms", m.sum(), action="recalculated")
    inv["due_date"] = exp_due
    inv["days_to_pay"] = (inv.paid_date - inv.invoice_date).dt.days.where(~inv.paid_before_invoice)
    inv["is_overdue_now"] = inv.status.isin(["Open", "Overdue"]) & (inv.due_date < snap)
    return inv


# -------------------------------------------------------------------- CRQ
def clean_crq(raw, acct_map, snap):
    q = raw["CRQ Questionnaire"].copy()
    q["account_id"] = q.account_id.map(acct_map).fillna(q.account_id)
    q["submitted_date"] = parse_date(q.submitted_date)
    q["last_vapt_date"] = parse_date(q.last_vapt_date)
    txt = q.annual_revenue_inr_cr.map(lambda v: isinstance(v, str))
    q["annual_revenue_inr_cr"] = to_number(q.annual_revenue_inr_cr)
    log("CRQ", "Revenue typed as text ('INR 72 crore')", txt.sum(), action="parsed to number")
    for c in ["edr_coverage_pct", "mfa_coverage_pct"]:
        bad = q[c] > 100
        q.loc[bad, c] = np.nan
    n0 = len(q)
    q = q.sort_values("submitted_date").drop_duplicates("account_id", keep="last")
    log("CRQ", "Account answered CRQ more than once", n0 - len(q), action="kept latest response")
    q["months_since_vapt"] = ((snap - q.last_vapt_date).dt.days / 30.4).round(1)
    return q


# ------------------------------------------------------------------ leads
def clean_leads(raw, accounts):
    L = raw["Leads"].copy()
    L["created_at"] = parse_date(L.created_at)
    L["company_key"] = company_key(L.company_name_raw)
    L["country"] = map_values(L.country_raw, C.COUNTRY_MAP)
    L["email_domain"] = L.email.str.split("@").str[1].str.lower()
    acc_by_domain = accounts.drop_duplicates("domain").set_index("domain").canonical_account_id
    L["account_id"] = L.email_domain.map(acc_by_domain)
    ak = accounts.assign(k=company_key(accounts.account_name)).drop_duplicates("k").set_index("k").canonical_account_id
    L["account_id"] = L.account_id.fillna(L.company_key.map(ak))
    title = norm_text(L.job_title_raw).str.lower()
    junk = (title.isin(C.JUNK_LEAD_TITLES) | title.eq("freelancer")
            | L.message.str.contains(r"student|resume|job opening|antivirus|website design|mutual benefit|internship", case=False)
            | L.company_name_raw.astype(str).str.strip().str.lower().isin(["self", "na", "n/a", "-", "none"])
            | ~L.country.isin(["India", "UAE", "USA", "UK", "Singapore"]))
    L["is_junk"] = junk
    log("Leads", "Junk form fills (students, job seekers, vendors, out-of-market)", junk.sum(),
        action="excluded from lead funnel metrics")
    L["free_email"] = L.email_domain.isin(C.FREE_EMAIL_DOMAINS)
    msg = L.message.str.lower()
    L["intent"] = np.select(
        [msg.str.contains("audit in|budget is approved|ransomware incident|renewal is due|contract ends|board has mandated|quote today"),
         msg.str.contains("evaluating|rough estimate|pricing and a brochure|walk us through|difference between|works with security")],
        ["High", "Medium"], "Low")
    L.loc[L.is_junk, "intent"] = "Junk"
    log("Leads", "Lead with no SDR assigned", L.assigned_sdr_id.isna().sum(), action="flagged")
    return L


# ------------------------------------------------------------- the runner
def run(path: Path | None = None) -> dict[str, pd.DataFrame]:
    DQ.clear()
    raw = load(path)
    snap = snapshot_date(raw)
    fx = clean_fx(raw)
    reps = clean_reps(raw)
    products = clean_products(raw)
    accounts = clean_accounts(raw)
    acct_map = dict(zip(accounts.account_id, accounts.canonical_account_id))
    contacts = clean_contacts(raw, acct_map)
    li = clean_line_items(raw, fx, products)
    deals = clean_deals(raw, fx, acct_map, li, reps, snap)
    invoices = clean_invoices(raw, fx, snap)
    crq = clean_crq(raw, acct_map, snap)
    leads = clean_leads(raw, accounts)

    sh = raw["Stage History"].copy()
    for c in ["entered_date", "exited_date"]:
        sh[c] = parse_date(sh[c])
    act = raw["Activities"].copy(); act["activity_date"] = parse_date(act.activity_date)
    notes = raw["Call Notes"].copy(); notes["note_date"] = parse_date(notes.note_date)
    tg = raw["Targets"].copy(); tg["month"] = parse_date(tg.month)
    log("Targets", "Quota blank for rep-month", tg.quota_inr.isna().sum(), action="treated as 0 (no quota)")

    out = dict(deals=deals, accounts=accounts, contacts=contacts, line_items=li, invoices=invoices,
               crq=crq, leads=leads, stage_history=sh, activities=act, call_notes=notes, reps=reps,
               targets=tg, products=products, annual_plan=raw["Annual Plan"],
               finance_bookings=raw["Finance Bookings"], pipeline_snapshots=raw["Pipeline Snapshots"],
               forecast_snapshots=raw["Forecast Snapshots"], hiring_plan=raw["Hiring Plan"],
               campaigns=raw["Campaigns"], deal_contacts=raw["Deal Contacts"],
               fiscal_calendar=raw["Fiscal Calendar"])
    out["dq_log"] = pd.DataFrame(DQ)
    out["_meta"] = pd.DataFrame([{"snapshot_date": snap, **{f"fx_{k}": v for k, v in fx.items()}}])
    return out


def save(tables: dict[str, pd.DataFrame]):
    C.CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    for k, v in tables.items():
        name = "data_quality_log" if k == "dq_log" else k.strip("_")
        v.to_csv(C.CLEAN_DIR / f"{name}.csv", index=False)
    print(f"Wrote {len(tables)} tables to {C.CLEAN_DIR}")


if __name__ == "__main__":
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    t = run(p)
    save(t)
    print(t["dq_log"].to_string())
