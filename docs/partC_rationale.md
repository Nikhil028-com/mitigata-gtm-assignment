# Part C: one GTM motion executed end to end

**Motion: Existing clients, CRQ gap to SKU.** It leads with cyber-insurance renewal windows and under-insurance, then managed EDR/SOC, vendor risk and regulatory mandates.

All numbers are produced by `run_pipeline.py` on the 31 Oct 2026 export. File references are in `outputs/`.

## 1. Motion and hypothesis

**Hypothesis.** The 1,549 clients who filled in the CRQ have told us where they are exposed and when their cyber policy renews. If we call the right person with their own numbers in the 2-3 months before a decision, we convert at existing-client rates and close inside FY27.

**Why this is the best first bet** (FY27 closed deals, `diagnosis_win_rates.csv`):

| Channel | Closed deals (n) | Win rate | Median cycle |
|---|---|---|---|
| Existing client | 466 | **59%** | **32 days** |
| Partner / referral | 1,006 | 40% | 69 days |
| LinkedIn | 1,042 | 32% | 75 days |
| Outbound calling | 1,546 | 18% | 69 days |

* It is the only channel whose cycle fits the five months left. Enterprise new business takes a median of 119 days.
* It is the cheapest channel. The existing-client programme booked INR 29.5 Cr on INR 0.09 Cr of spend (`diagnosis_campaign_roi.csv`).
* It is under-worked. Only about 10% of closed deals came from existing clients, and the CRQ data has never been used to pick what to sell.
* It needs no hiring and no new tools. It runs through the AEs who already own the accounts.

**Expected FY27 impact: INR 17.3 Cr (range 10.4-22.5 Cr)** from the top 300 accounts.

| Assumption | Value | Source |
|---|---|---|
| Accounts worked Nov-Jan | 300 | Capacity: about 2.5 accounts per active AE over 3 months |
| P(qualified opportunity) | 20-50% by need and timing, average 37% | **Assumption.** Measured in weeks 1-4 |
| P(win) | 48-52% (calibrated) | Out-of-time back-test of the propensity score |
| Deal size | Median won deal for that SKU x segment | Clean deals |
| P(closes by 31 Mar) | 81% Enterprise, 98% Mid-Market, 100% SMB | Existing-client cycle times |
| Overlap with run-rate | 25% removed | Existing-client deals already book about INR 3.8 Cr a month |

Gross INR 23.1 Cr x 0.75 = **INR 17.3 Cr**. The low case uses 60% of that and the high case 130%.

## 2. Cleaned data layer

`src/clean.py`, with all rules in `src/config.py` and a row and rupee count for each rule in `data/clean/data_quality_log.csv`. It reruns on a fresh export with no manual steps: every rule is a pattern or a tolerance, never a hard-coded ID.

The check that matters: **the clean CRM matches Finance's booked-deal count in every month and is within INR 0.19 Cr of the Finance ledger (0.1%)**.

## 3. Scored target list

`partC_top50_target_list.csv` (top 50) and `partC_scored_accounts_all.csv` (all 1,549).

* 8,749 eligible (account, SKU) gaps from 21 rules. Candidates are excluded where the account already bought the SKU (315), a deal is already open on it (156), or it was lost in the last 120 days (106).
* One row per account, with a lead SKU and a second SKU, the signal that triggered it, the score breakdown, the owner AE (or pod manager if the owner has left), and the person to call (a persona matched to the pillar, preferring the CRQ respondent).
* The top 50 is 34 Enterprise and 13 Mid-Market accounts. They lead with Cyber Insurance (37), Managed EDR/MDR (12) and Managed SOC (1). This points the motion at the Enterprise pod, where the whole FY27 gap sits.

**Score = Need 30 + Propensity 30 + Timing 20 + Value 20.**

**Validation against historical wins** (`partC_validation_backtest.csv`, `partC_validation_gap_lift.csv`):

1. **Propensity, back-tested out of time.** It was trained on the earliest 35% of existing-client deals and tested on the later 381.

   | Test quintile | Q1 | Q2 | Q3 | Q4 | Q5 |
   |---|---|---|---|---|---|
   | Win rate | 29% | 50% | 71% | 63% | 76% |

   AUC is 0.68.

2. **Gap triggers.** For each rule we compare the 180-day purchase rate of the SKU for accounts with and without the gap. The uncontaminated triggers show real lift: policy renewal window 2.8x, under-insured 3.7x, PCI 5.0x, RBI 3.8x, HIPAA 3.8x, AI without policy 2.6x.
3. **A leakage trap.** For control-type gaps (no cyber cover, VAPT overdue, no SOC, no IR retainer, no ISO), accounts *without* the gap are 3-5x more likely to have already bought that SKU from us. The CRQ answer changes after the client buys from Mitigata. Those rules are therefore weighted at 70% until weeks 1-4 of the motion measure them directly.

## 4. Outreach assets

`partC_outreach_top20.md` (readable) and `partC_outreach_top20.csv` (one row per account, ready for CRM import).

For each of the top 20 there is a call script (opener, why now, value, four qualification questions, ask, fallback), a LinkedIn connection note of 300 characters or less, three follow-up messages (day 1, 4 and 10), and the objections most likely for that account. Objections come from that account's call-note signals.

Each asset is generated from a FACTS block: contact, CRQ gap, modelled loss, renewal month, what the client already buys, how many same-industry clients use the SKU, and the call-note need. **Nothing is written by hand and there is no email.**

## 5. Working automation

See `docs/architecture.png`.

* **Tools.** Python 3, pandas, scikit-learn (AUC only), openpyxl. The optional LLM is a Claude Haiku-class model through the Anthropic SDK.
* **Deterministic code** does the cleaning, metrics, forecast, regex signal extraction (96% of notes), gap rules, exclusions, scoring, ranking, owner and persona choice, and the FACTS block and draft.
* **The LLM** is used for (a) the 134 notes the regex cannot read (Hinglish, shorthand) and (b) polishing the wording of the 20 drafts. A guard rejects any LLM output that introduces a number not in FACTS, and it falls back to the template.
* **Cost per weekly run.** About 77k input and 22k output tokens, roughly USD 0.19 / INR 16 at assumed prices. Without a key it costs INR 0 and uses template mode. Runtime is about 40 seconds.
* **Monday-morning operation.** Drop the new export into `data/raw/` and run `python run_pipeline.py`. Import `partC_top50_target_list.csv` and `partC_outreach_top20.csv` as CRM tasks for the owner AEs.

## 6. Measurement

**Expected funnel for the top 300** (`partC_expected_funnel.csv`):

| Stage | Expected |
|---|---|
| Accounts worked | 300 |
| Reached | 254 |
| CRQ reviews held | 139 |
| Qualified opportunities | 111 |
| Won by 31 March | 47 |
| Gross bookings | INR 23.1 Cr |

Reached assumes 38% call connect and 35% LinkedIn reply.

**Weekly view** (`partC_weekly_scorecard_template.csv`). Each week shows accounts touched, connects, replies, CRQ reviews, opportunities and their value, wins and won value, and opportunities against plan.

**Stop or double rules** (`partC_stop_double_rules.csv`):

| Checkpoint | Stop if | Double if |
|---|---|---|
| Week 4: reviews per account touched | Below 15% | Above 35% |
| Week 6: opportunities from the top 100 | Below 20 | Above 45 |
| Week 8: win rate | Below 35% | Above 60% |

Above the ceiling, extend to accounts 301-600, worth a further INR 15-18 Cr of gross expected value.

**Link to the Part A forecast.** The base forecast (INR 311.7 Cr) does not include this motion. The motion is the largest line of the plan uplift (INR 17.3 of 31.6 Cr). Each week its booked value is checked against its line in the plan. Two weeks below 70% moves the board commit to the low case.
