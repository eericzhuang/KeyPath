# Owner ROI attribution

Code: `app/roi/`. Tests: `tests/test_roi.py`. Source: KeyPath's *Owner ROI Assumptions
& Formula Guide* (Oct 2026) and the ROI columns of the *Synthetic Scenarios* workbook.

The models estimate risk. They never produce a dollar figure. Every number here comes
from a fixed formula (version `roi_formula_v1`) applied to a versioned assumption set,
and every result carries its lineage: each input with where it came from, and each
step with its formula and the numbers put into it. Nothing here triggers a reward,
payment, lease action or ledger entry.

```bash
python -m app.roi      # prints KeyPath's worked example with its full lineage
```

## Assumption sets

One JSON file per set in `app/roi/assumption_sets/`, named by its id. The default,
`roi_demo_v1`, holds KeyPath's **illustrative** values. They are not production
economics and must be replaced with KeyPath-approved values before any real use.

| Assumption | Default | Unit |
|---|---|---|
| `monthly_rent` | 1,800 | USD/month. Used only when the lease's own rent isn't given |
| `vacancy_days` | 30 | days |
| `day_count_days` | 30 | days per month, for vacancy loss |
| `turn_cost` | 1,500 | USD |
| `leasing_cost` | 750 | USD |
| `other_turnover_costs` | 0 | USD. Approved extra costs; must not overlap the others |
| `retention_incentive` | 50 | USD |
| `incremental_program_cost` | 5 | USD |
| `intervention_lift` | 0.08 | Probability the action prevents turnover |
| `escalation_prevention_probability` | 0.20 | Probability acting prevents escalation |
| `maintenance_intervention_cost` | 50 | USD |

**Per-action values.** `action_assumptions` gives values for one action, keyed by its
code: `"send_renewal_offer": {"intervention_lift": "0.06", "retention_incentive": "0"}`.
A maintenance action can also set `cost_if_escalated` and `cost_if_prompt`, which have
no set-wide default. These values are part of the versioned set, so changing one means
publishing a new set id. "Valuing recommended actions" below lists them.

A property can override any value, including a per-action one:
`"property_overrides": {"prop_001": {"turn_cost": "1800"}}`. The order is property
override, then the action's value, then the set's default. A property override of
`intervention_lift` therefore applies to every action at that property.

An action can also be given values directly in code (`RetentionAction(lift=...)`), for
a what-if. Each value used is listed in `assumptionsUsed` with its `source`:
`assumption_set`, `action_assumption`, `property_override`, `action`, `lease`,
`request` or `what_if`. `what_if` marks a value changed through `overrides`, as the
API's ROI calculator does (`docs/api.md`): it is used in place of the set's value and
keeps the result from passing a changed number off as the set's own. Only the lease's own rent counts
as a fact (`isAssumption: false`). Everything else, including the cost estimates
given for a maintenance request, is labelled as an assumption.

**Lift is not renewal risk.** Renewal risk is how likely a resident is to leave. Lift
is how much a specific action changes that. Until KeyPath has evidence, lift is a
conservative assumption, and the module never takes it from a model score.

## Retention value

`retention_value(lease_id=..., monthly_rent=..., action=RetentionAction(...), assumptions=...)`

| Step | Formula |
|---|---|
| Vacancy loss | monthly rent × (vacancy days / day-count days) |
| Gross turnover cost | vacancy loss + turn cost + leasing cost + other approved costs |
| Expected retention value | gross turnover cost × intervention lift |
| Intervention cost | retention incentive + incremental program cost |
| Net expected owner value | expected retention value − intervention cost |
| ROI multiple | net value / intervention cost |

With no action (`action=None`), the turnover cost is still shown, but value and cost
are 0 and the ROI multiple is null. This matches the scenario sheet, which adds the
program cost only when an action is modeled.

## Maintenance value

`maintenance_value(request_id=..., action=MaintenanceAction(code=...), assumptions=..., cost_if_escalated=..., cost_if_prompt=...)`

The two costs are optional. Given, they are an estimate for this request (source
`request`). Left out, they come from the set's values for the action's code.

| Step | Formula |
|---|---|
| Escalation delta | expected cost if escalated − expected cost if addressed promptly |
| Expected maintenance value | escalation delta × probability of prevented escalation |
| Net maintenance value | expected maintenance value − intervention cost |
| ROI multiple | net value / intervention cost |

Maintenance value is kept apart from retention value so the same money isn't
counted twice.

## Rules

- **Rounding:** each money step is rounded to the cent (half up) before the next step
  uses it. That way every displayed number can be recomputed from the numbers shown
  above it; a test checks this. ROI multiples are rounded to 0.01.
- **Negative values** are returned as they are, never hidden.
- **Zero intervention cost** (QA-07): the ROI multiple is `null`, and `roiMultipleNote`
  says why.
- **Decimals:** money is exact `Decimal` in Python and a plain number in JSON. Output
  fields are camelCase (`expectedNetOwnerValue`, `expectedGrossValue`,
  `interventionCost`, `roiMultiple`, `assumptionSetId`, `formulaVersion`), as in the
  guide's section 7. `reasonCodes` and `confidence` belong to the risk scores and
  will be attached where the API combines a score with its ROI.

## Portfolio totals

`aggregate(results)` follows the guide's section 6:

1. Each resident or request is valued first, then the results are added up. Inputs
   are never averaged.
2. Retention, maintenance and combined totals are reported separately.
3. Results with the same `avoidedCostKey` (`turnover:<lease_id>` or
   `escalation:<request_id>`) are alternatives for one avoided cost (QA-08). Only the
   one with the highest net value is counted (the first one, on a tie). The others
   appear in `notSummed`, each with the action that was counted instead.
4. Property overrides are applied while valuing each result.
5. All results must share one assumption set and formula version. Mixing them raises
   an error, because a total must name the exact assumptions behind it.

## Valuing recommended actions

Code: `training/action_roi.py`. Tests: `tests/test_action_roi.py`.

`score_lease` values each recommended action (`docs/actions.md`) with this module and
returns it under `"roi"`. It returns two results, kept apart: `retention`, and
`maintenance` when the recommendation has a maintenance step. `.results` lists them
for `aggregate`.

`training/action_roi.py` holds no numbers. It hands the module each step with its
action code, and `roi_demo_v1`'s `action_assumptions` supplies the values below. Each
value is listed in the lineage with source `action_assumption`.

| Action | Lift | Incentive | Source |
|---|---|---|---|
| Supportive check-in + renewal outreach (reward review) | 8% | $25 | S03 |
| Send renewal outreach and renewal offer | 6% | $0 | S02 |
| Renewal check-in + illustrative $25 reward | 5% | $25 | S09 |
| Human review + renewal outreach | 4% | $0 | S10 |
| Renewal check-in | 4% | $0 | **our assumption**: outreach without a reward, like S10 |
| Supportive check-in (far from lease end) | 4% | $0 | **our assumption**: as above |
| Confirm renewal, review notice, monitor, routine check-in | no action modeled | | value $0, no ROI multiple (QA-07) |

**Every action must be priced by the set.** An action with no entry in
`action_assumptions` raises an error. It never falls back to the set's 8% lift or $50
incentive, so a rewarded action always gets KeyPath's $25 reward.

**Maintenance** is valued on the request behind the maintenance risk. Its avoided cost
key is `escalation:<request_id>`, so it counts once. KeyPath gives only the escalation
delta, so the set records it as the cost if escalated, with $0 if addressed promptly:

| Maintenance risk | Action | Escalation delta | Chance of preventing it | Source |
|---|---|---|---|---|
| high | Escalate {issue} inspection and resident check-in | $1,200 | 25% | S04 |
| medium | Resolve open maintenance issue and follow up with resident | $800 | 30% | S08 |

**The costs agree with what staff see.**
- The program cost ($5) and maintenance cost ($50) come from the assumption set, so
  a property override applies.
- With `roi_demo_v1` they equal the cost on the recommendation, and a test checks
  every action.

**Example: `lease_00025`, 60 days before lease end.**
- Recommended action: "Supportive check-in + renewal outreach; review reward
  eligibility".
- Rent: $1,241.77, the lease's own rent, counted as a fact.
- Calculation: $3,491.77 turnover cost × 8% = $279.34 value, − $30 cost = **$249.34
  net, 8.31x**.
- The same lease scored 120 and 60 days out claims one turnover, so `aggregate`
  counts it once (QA-08).

**All leases at their 60-day check-in.** The default synthetic data has 60 properties
and 4,902 leases. Rents average $1,283, below KeyPath's $1,800 examples.

| | Results | Expected value | Cost | Net | ROI multiple |
|---|---|---|---|---|---|
| Retention | 4,902 | $578,552 | $44,500 | $534,052 | 12.00x |
| Maintenance | 173 | $44,400 | $8,650 | $35,750 | 4.13x |
| Combined | 5,075 | $622,952 | $53,150 | $569,802 | 10.72x |

Every one of these numbers rests on KeyPath's assumed lift. It shows what the
assumptions imply, not what the actions will earn.

## Checked against KeyPath

- The worked example: $4,050 turnover → $324 value − $55 cost = $269 net, 4.89×.
- All ten scenarios (S01–S10): every ROI column in the sheet matches to the cent.
- QA-07 (zero cost) and QA-08 (no double counting).
- The ten scenarios end to end: the action each one is recommended, valued by
  `training/action_roi.py`, gives the sheet's ROI columns (`tests/test_action_roi.py`,
  and the last table in `models/report.txt`).
