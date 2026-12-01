"""One command to run everything on a fresh CRM export.

    python run_pipeline.py                      # newest .xlsx in data/raw/
    python run_pipeline.py path/to/export.xlsx  # a specific export
    ANTHROPIC_API_KEY=... python run_pipeline.py   # also polish outreach + read messy notes with the LLM

Steps: clean -> metrics & bridges -> forecast -> call-note signals -> CRQ scoring
       -> outreach (top 20) -> new-logo lists -> plan sizing -> outputs/
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

from src import clean, config as C, forecast, llm, measure, metrics, newlogo, outreach, plan, score, signals


def main(path: str | None = None):
    t0 = time.time()
    out = C.OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    src = Path(path) if path else None

    print("1/8 cleaning")
    t = clean.run(src)
    clean.save(t)
    raw_path = src or sorted(C.RAW_DIR.glob(C.RAW_GLOB), key=lambda p: p.stat().st_mtime)[-1]
    raw_deals = pd.read_excel(raw_path, sheet_name="Deals")

    print("2/8 metrics and bridges")
    br, br_info = metrics.bookings_bridge(t, raw_deals)
    pbr = metrics.pipeline_bridge(t, raw_deals)
    sob = metrics.state_of_business(t, raw_deals)
    dg = metrics.diagnosis(t)
    br.to_csv(out / "bridge_bookings.csv", index=False)
    pbr.to_csv(out / "bridge_pipeline.csv", index=False)
    sob.round(3).to_csv(out / "state_of_business.csv")
    dg["by_dim"].round(3).to_csv(out / "diagnosis_win_rates.csv", index=False)
    dg["target_vs_history"].round(2).to_csv(out / "diagnosis_target_vs_history.csv")
    dg["capacity"].round(2).to_csv(out / "diagnosis_capacity.csv")
    dg["campaign_roi"].round(2).to_csv(out / "diagnosis_campaign_roi.csv")
    dg["lead_response"].round(3).to_csv(out / "diagnosis_lead_response.csv", index=False)
    dg["lost_reasons"].round(3).to_csv(out / "diagnosis_lost_reasons.csv")

    print("3/8 forecast")
    fc = forecast.run(t)

    print("4/8 call-note signals")
    ns = signals.extract_all(t["call_notes"])
    needs = ns.parse_status.eq("needs_llm")
    if llm.enabled():
        for i in ns.index[needs]:
            r = llm.extract_signals_llm(ns.at[i, "note_text"])
            if r:
                for k2, v2 in r.items():
                    if k2 in ns.columns and v2:
                        ns.at[i, k2] = v2
                ns.at[i, "parse_status"] = "parsed_llm"
    ns.to_csv(out / "call_note_signals.csv", index=False)
    metrics.signal_lift(t, ns).round(3).to_csv(out / "diagnosis_signal_win_rates.csv", index=False)

    print("5/8 CRQ scoring (Part C)")
    sc = score.run(t, ns)
    acc = sc["accounts"]
    cols = ["rank", "account_id", "account_name_clean", "industry", "segment", "city", "pod", "owner_name",
            "contact_name", "contact_title", "is_crq_respondent", "product_name", "second_sku", "open_gaps",
            "signal", "score", "need_pts", "propensity_pts", "timing_pts", "value_pts", "p_opportunity", "p_win",
            "est_deal_inr", "p_close_by_mar", "account_expected_fy27_inr", "crq_risk_score",
            "estimated_annual_loss_inr_cr", "policy_renewal_month", "top_concern"]
    acc[cols].to_csv(out / "partC_scored_accounts_all.csv", index=False)
    acc[cols].head(50).to_csv(out / "partC_top50_target_list.csv", index=False)
    sc["candidates"].to_csv(out / "partC_all_gap_candidates.csv", index=False)
    sc["gap_lift"].round(4).to_csv(out / "partC_validation_gap_lift.csv", index=False)
    bt = pd.concat({k: v["table"] for k, v in sc["backtest"].items()}).round(3)
    bt.to_csv(out / "partC_validation_backtest.csv")

    print("6/8 outreach assets (top 20)")
    oa = outreach.generate(acc, t, sc, n=20)
    oa.to_csv(out / "partC_outreach_top20.csv", index=False)
    (out / "partC_outreach_top20.md").write_text(outreach.to_markdown(oa), encoding="utf-8")

    print("7/8 new-logo lists and plan")
    nl = newlogo.build(t)
    m, assum, stops = plan.motions(t, fc, sc, dg)
    cap = plan.capacity(t)
    m.round(2).to_csv(out / "plan_motions.csv", index=False)
    assum.to_csv(out / "plan_assumptions.csv", index=False)
    stops.to_csv(out / "plan_stop_doing.csv", index=False)
    cap.round(2).to_csv(out / "plan_capacity.csv")
    with pd.ExcelWriter(out / "target_lists_all_motions.xlsx") as xw:
        acc[cols].head(300).to_excel(xw, sheet_name="Existing clients (CRQ)", index=False)
        nl["LinkedIn"].to_excel(xw, sheet_name="LinkedIn new logos", index=False)
        nl["Outbound Calling"].to_excel(xw, sheet_name="Outbound new logos", index=False)

    measure.funnel(t, acc).to_csv(out / "partC_expected_funnel.csv", index=False)
    measure.weekly_scorecard_template().to_csv(out / "partC_weekly_scorecard_template.csv", index=False)
    measure.RULES.to_csv(out / "partC_stop_double_rules.csv", index=False)

    print("8/8 summary")
    cost = llm.cost_estimate(n_outreach=20, n_notes=int(needs.sum()))
    s = fc["summary"]
    total_uplift = float(m.loc[m.motion == "Total plan uplift", "fy27_cr"].iloc[0])
    low_uplift = float(m.loc[m.motion == "Total plan uplift", "low_cr"].iloc[0])
    summary = {
        "snapshot_date": str(t["_meta"].snapshot_date.iloc[0])[:10],
        "bookings_ytd_finance_cr": round(br_info["finance"] / C.CR, 2),
        "bookings_ytd_crm_raw_cr": round(br_info["crm"] / C.CR, 2),
        "bookings_ytd_clean_crm_cr": round(br_info["clean"] / C.CR, 2),
        "open_pipeline_crm_report_cr": round(float(pbr.cr.iloc[0]), 2),
        "open_pipeline_clean_cr": round(s["open_pipeline_clean_cr"], 2),
        "forecast_low_cr": round(s["landing_low_cr"], 1), "forecast_base_cr": round(s["landing_base_cr"], 1),
        "forecast_high_cr": round(s["landing_high_cr"], 1), "target_cr": 398,
        "gap_base_cr": round(s["gap_base_cr"], 1), "plan_uplift_cr": round(total_uplift, 1),
        "commit_recommendation_cr": round(s["landing_base_cr"] + low_uplift, 0),
        "stretch_recommendation_cr": round(s["landing_base_cr"] + total_uplift, 0),
        "partC_top300_expected_net_cr": round(float(m.fy27_cr.iloc[0]), 2),
        "llm_mode": "on" if llm.enabled() else "off (template mode)",
        "llm_cost_estimate": cost, "llm_usage_this_run": llm.USAGE,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
