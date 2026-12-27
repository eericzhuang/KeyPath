# Recommended actions

Code: `training/actions.py`. Tests: `tests/test_actions.py`.

KeyPath's third output: a **next-best action** for each lease, built from its renewal
risk and maintenance risk. `score_lease` returns it next to the two risks, under
`"action"`.

**Decision support only.** Every recommendation has `needs_human_approval: true` and
`status: "pending_review"` (QA-10). Nothing in the prototype sends a message, grants a
reward or writes to a lease, ledger or rewards system.

## What comes out

```json
{
  "action": "supportive_check_in_renewal",
  "text": "Supportive check-in + renewal outreach; review reward eligibility",
  "steps": [{"code": "supportive_check_in_renewal", "kind": "retention",
             "reward": 25.0, "cost": 30.0,
             "why": ["lease ends within 90 days", "payment consistency declined",
                     "delinquency indicator"]}],
  "rationale": ["lease ends within 90 days", "payment consistency declined",
                "delinquency indicator"],
  "intervention_cost": 30.0,
  "assumption_set_id": "roi_demo_v1",
  "needs_human_approval": true,
  "status": "pending_review",
  "caution": null
}
```

The fields:
- **`text`** is what staff see, in KeyPath's wording.
- **`steps`**: one retention step, plus a maintenance step when there is an open
  issue. They stay separate so the ROI module can value them apart without counting
  the same saving twice (QA-08).
- **`rationale`** reuses the risk reasons, so the "why" matches the scores.
- **`caution`** is set when confidence is low (QA-03): "treat the risk score as a
  rough guide and do not offer rewards on it".

## The rules

"Near the end" means 90 days or less before lease end, when renewal offers are due.
Rules are checked from the top; the first that applies wins.

**Known facts.** No model is involved.

| Situation | Action | Cost |
|---|---|---|
| Renewal signed | No retention action; confirm renewal transition (QA-01, S05) | $0 |
| Notice given | Flag for human review; do not auto-trigger retention action (QA-02, S06) | $0 |

**Near the end.**

| Situation | Action | Cost |
|---|---|---|
| Payment trouble | Supportive check-in + renewal outreach; review reward eligibility (QA-05, S03) | $30 |
| Renewal offer overdue | Send renewal outreach and renewal offer (S02) | $5 |
| Low confidence, or risk 50 or more | Human review + renewal outreach; do not overstate confidence (S10) | $5 |
| Steady payer (90%+ on time) | Renewal check-in + illustrative $25 reward (S09) | $30 |
| Otherwise | Renewal check-in | $5 |

**Far from the end.** Here the score is only a rough guide (confidence about 0.4), so
the rules act on facts only.

| Situation | Action | Cost |
|---|---|---|
| Payment trouble | Supportive check-in; offer help with payment options (QA-05) | $5 |
| Under 6 months of payment history | Insufficient history; monitor and collect more observations (QA-03, S07) | $0 |
| Otherwise | Routine check-in; no immediate retention action (S01) | $0 |

**Maintenance**, on top of the above:

| Maintenance risk | Action | Cost |
|---|---|---|
| high | Escalate {issue} inspection and resident check-in (S04) | $50 |
| medium | Resolve open maintenance issue and follow up with resident (S08) | $50 |

When the retention step is only "routine check-in" or "monitor", the maintenance step
replaces it. Otherwise both are shown, joined by " + ".

### Definitions

- **Payment trouble**: any of these:
  - the delinquency flag is on;
  - rent is unpaid at the check-in;
  - a payment was returned in the last six due dates;
  - a partial payment in the last six due dates.

  Late but paid in full is not payment trouble.
- **Low confidence**: below 0.35 (`LOW_CONFIDENCE`), or no confidence at all.
  - One month of payment history never reaches 0.35 (at most 0.34).
  - With full history, confidence clears it from 180 days before lease end (0.40).
- The thresholds `LOW_CONFIDENCE`, `LIKELY_TO_LEAVE_RISK` (50) and
  `STEADY_PAYER_ON_TIME_RATE` (0.9) live in `training/conventions.py`.

### Why this order

- **Facts come before predictions.**
  - Payment trouble and an overdue offer are facts, so they apply whatever the
    confidence.
  - Payment trouble comes first, so a resident who is behind on rent always gets the
    supportive version, even when the offer is also overdue.
- **Low confidence never earns a reward.** Spending money on a score the model is
  unsure of is what QA-03 warns against.

### Guardrails

- **Payment trouble only leads to supportive outreach (QA-05).** Every action comes
  from the fixed list `ACTIONS`. None of them is eviction, denial, a rent change, a
  change of lease terms, a penalty or collections, and a test scans every text for
  such words.
- **Human approval is always required (QA-10).** It is set on every recommendation,
  with no exceptions.

## Costs

Costs follow KeyPath's illustrative assumptions (Assumptions sheet, `roi_demo_v1`):

| Action | Cost |
|---|---|
| Reaches out to the resident | $5 program cost |
| Carries a reward | plus the $25 reward |
| Maintenance action | $50 |

These are the "Retention intervention cost" and "Maintenance intervention cost"
columns of KeyPath's sheet.

What an action is *worth* (expected retention value, net value, ROI multiple) is
worked out by the ROI module, `app/roi/`. Each action's lift and reward ($25, not the set's
$50 default) are in the assumption set, `roi_demo_v1`, under `action_assumptions`.
`score_lease` returns the result under `"roi"`. See `docs/roi.md`, "Valuing recommended actions".

## Results

**KeyPath's ten scenarios.** With models trained on 60 properties, all ten match
KeyPath's action text and cost exactly. The table is at the end of
`models/report.txt`.

Across seeds 1, 7 and 42 (20 properties), 29 of 30 match. The exception is S10 on
seed 7: its risk is 43, under 50, so it gets "Renewal check-in" instead of human
review. KeyPath expects 68.

**All 24,329 training snapshots** (60 properties, maintenance left out). The actions
sort leases by how often they really left:

| | Action | Snapshots | Actually left |
|---|---|---|---|
| Far from end | Routine check-in | 10,039 | 40% |
| | Monitor (under 6 months of history) | 2,298 | 40% |
| | Supportive check-in | 3,807 | 63% |
| Near end | Renewal check-in + reward | 918 | 25% |
| | Renewal check-in | 744 | 38% |
| | Send renewal offer | 1,278 | 54% |
| | Human review + renewal outreach | 2,512 | 76% |
| | Supportive check-in + renewal outreach | 2,733 | 79% |

## Not done yet

- **Intervention lift is an assumption, not a measurement.** KeyPath's sheet assumes
  it (for example 6% for sending an offer). Measuring it would need records of which
  actions were taken and what followed.
