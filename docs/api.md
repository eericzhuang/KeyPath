# The API

Code: `app/main.py`, `app/api/`. Tests: `tests/test_api.py`, `tests/test_api_demo.py`.

The API serves the four outputs KeyPath asks for: renewal risk, maintenance risk, a
recommended action and its owner ROI. It is decision support only. Nothing here
writes to a lease, ledger or rewards system, and every action comes back with
`needsHumanApproval: true` and `status: "pending_review"`.

## Run it

```bash
python -m training.train          # writes models/ (once)
uvicorn app.main:app --reload     # then open http://127.0.0.1:8000/docs
```

http://127.0.0.1:8000/ opens the demo UI (`docs/demo.md`).

The models load once at startup from `models/`, or the folder named in
`SPARC_MODEL_DIR`. If they're missing, the app still starts: `/health` reports
`"status": "unavailable"` with the reason, and the scoring endpoints answer 503.

## Stateless

The API keeps no leases, events or results. Every request carries the data it is
scored on, and the same request always gives the same response. KeyPath owns the
data; the engine works on whatever it is sent (KeyPath product guide, sections 1 and
10). The only files it reads are its configuration: the trained models and the ROI
assumption sets in `app/roi/assumption_sets/`.

## Endpoints

| Endpoint | Accepts | Returns |
|---|---|---|
| `GET /health` | — | Whether the models loaded, the assumption sets available, the ROI formula version |
| `POST /score` | One lease, its unit, its events, `asOf` | Renewal risk, maintenance risk, the recommended action and its ROI with lineage |
| `POST /portfolio` | Up to 500 leases, each with its unit and events, and `asOf` | One row per lease, highest risk first, plus portfolio ROI totals |
| `POST /roi/retention`, `POST /roi/maintenance` | An action (by code, or your own values), optional rent or cost estimates, optional `overrides` | One ROI result with every assumption and formula step: the what-if calculator |
| `GET /assumption-sets`, `GET /assumption-sets/{id}` | — | The sets available; one set's defaults, each action's own values and property overrides |
| `GET /scenarios`, `GET /scenarios/{id}` | — | KeyPath's scenarios S01–S10: KeyPath's expected output next to ours, and whether they match |
| `GET /demo/` | — | The demo UI: the walkthrough, the staff worklist and their data files (`docs/demo.md`) |

## Requests

```json
{
  "asOf": "2024-12-30",
  "assumptionSetId": "roi_demo_v1",
  "lease": {"lease_id": "lease_00025", "unit_id": "unit_00013", "resident_id": "demo_00017",
            "start_date": "2024-03-01", "end_date": "2025-02-28", "monthly_rent": 1241.77,
            "status": "active"},
  "unit": {"unit_id": "unit_00013", "property_id": "prop_001", "bedrooms": 1, "market_rent": 1249.68},
  "events": [
    {"event_id": "evt_1", "event_type": "payment", "event_timestamp": "2024-12-06T10:00:00",
     "resident_id": "demo_00017", "unit_id": "unit_00013", "lease_id": "lease_00025",
     "payload": {"payment_id": "pay_1", "due_date": "2024-12-01", "amount_due": 1241.77,
                 "amount_paid": 1241.77, "days_late": 5}}
  ]
}
```

`POST /portfolio` takes `asOf`, an optional `assumptionSetId`, and `leases`: a list
of `{lease, unit, events}`.

- **Field names.** The lease, unit and event records use the existing models
  (`app/schemas/models.py`), so their fields are snake_case, as in the synthetic data
  and KeyPath's event dictionary. The wrapper fields (`asOf`, `assumptionSetId`) and
  every response are camelCase; the wrapper also accepts `as_of`.
- **`asOf`** is required, so a response never depends on when it was asked. A date
  means its midnight: events from that day are not visible yet. Events after `asOf`
  may be sent and are ignored, so a caller can send a lease's whole history.
- **Events** should include the resident's events and the unit's (the unit's
  maintenance history counts toward repeat issues, whoever lived there).
- **Timezones.** Timestamps with a timezone are converted to UTC; timestamps without
  one are read as UTC.
- **`assumptionSetId`** defaults to `roi_demo_v1`. The action's displayed costs
  (`action.interventionCost`) follow `roi_demo_v1`; the ROI follows the chosen set.

## Responses

`POST /score` (abridged; real output for `lease_00025` with its full event history):

```json
{
  "leaseId": "lease_00025", "residentId": "demo_00017", "unitId": "unit_00013",
  "propertyId": "prop_001", "asOf": "2024-12-30T00:00:00", "daysRemaining": 61,
  "renewal": {"risk": 97, "confidence": 0.66, "basis": "model", "probability": 0.9698,
              "reasons": ["lease ends within 90 days", "renewal not yet signed",
                          "payment consistency declined", "returned payment"]},
  "maintenance": {"level": "low", "issue": null, "requestId": null, "reasons": []},
  "action": {"action": "supportive_check_in_renewal",
             "text": "Supportive check-in + renewal outreach; review reward eligibility",
             "steps": [...], "rationale": [...], "interventionCost": 30.0,
             "assumptionSetId": "roi_demo_v1", "needsHumanApproval": true,
             "status": "pending_review", "caution": null},
  "roi": {"retention": {"expectedGrossValue": 279.34, "interventionCost": 30.0,
                        "expectedNetOwnerValue": 249.34, "roiMultiple": 8.31,
                        "assumptionSetId": "roi_demo_v1", "formulaVersion": "roi_formula_v1",
                        "assumptionsUsed": [...], "lineage": [...]},
          "maintenance": null}
}
```

`roi.retention` and `roi.maintenance` are the ROI module's results as they are
(`docs/roi.md`), with every assumption and formula step. `daysRemaining` counts from
the last visible day, the day before a midnight `asOf`, as the features do.

`POST /portfolio` returns:

- `leases`: one row per lease, highest renewal risk first (ties by lease id). Each
  row has the risk, confidence, maintenance level and issue, the action, its cost,
  and the expected net owner value for retention and for maintenance, kept apart.
  For the full detail of one lease, send it to `POST /score`.
- `skipped`: leases not running at `asOf` (before their start date or after their
  end date), with the reason. They are left out, not an error, so a caller can send
  a whole portfolio.
- `totals`: `app.roi.aggregate` over every lease scored. Retention and maintenance
  are totalled apart before the combined total, and each avoided cost counts once
  (QA-08).

## `GET /scenarios`

KeyPath's ten synthetic scenarios (`training/scenarios.py`), each scored with the
loaded models, given its recommended action, and valued with `roi_demo_v1`, as at the
end of `models/report.txt`. They are built in, so the request carries no data.

```json
{"note": "...", "total": 10, "matched": 10,
 "scenarios": [{"id": "S04", "name": "Recurring HVAC issue",
   "inputs": {"leaseDaysRemaining": 120, "monthsObserved": 14, "repeatIssue": true, "...": "..."},
   "expected": {"risk": 35, "confidence": 0.9, "maintenanceLevel": "high", "reasons": [...],
                "action": "Escalate HVAC inspection and resident check-in", "interventionCost": 50.0,
                "lift": 0.0, "retention": {"expectedValue": 0.0, "cost": 0.0, "net": 0.0},
                "maintenance": {"expectedValue": 300.0, "cost": 50.0, "net": 250.0}},
   "actual": {"risk": 32, "confidence": 0.42, "basis": "model", "...": "same fields", "roiMultiple": 5.0},
   "checks": {"maintenanceLevel": true, "action": true, "roi": true},
   "match": true}]}
```

**What is checked:**
- The maintenance level must match exactly.
- The action text and its cost must match exactly.
- The ROI columns must match exactly: expected value, cost and net, for retention
  and for maintenance.
- KeyPath's renewal risk and confidence are illustrative targets ("compare
  direction, not exact values"), so they are shown but not checked.
- `match` is true when all three checks pass.

**Other rules:**
- `GET /scenarios/{id}` returns one scenario. The id is not case-sensitive (`s04` works).
- An unknown id answers 404.

## The ROI calculator: `POST /roi/retention`, `POST /roi/maintenance`

A what-if over the owner ROI module (`docs/roi.md`), for the demo's sliders. It takes
no lease data and **needs no trained models**, so it works even when `/score` answers
503. The same goes for `GET /assumption-sets`.

Retention request:

```json
{
  "assumptionSetId": "roi_demo_v1",
  "leaseId": "lease_00025",
  "propertyId": "prop_001",
  "monthlyRent": 1800,
  "action": {"code": "supportive_check_in_renewal", "lift": 0.06},
  "overrides": {"turn_cost": 2000}
}
```

Every field is optional:

| Field | Meaning | Without it |
|---|---|---|
| `monthlyRent` | The lease's rent: a fact (`source: "lease"`) | The set's illustrative rent, labelled an assumption |
| `action.code` | A priced action (`GET /assumption-sets/{id}` lists them); its lift and reward come from the set | `action.lift` and `action.incentive` must both be sent |
| `action.lift`, `action.incentive` | Used in place of the action's values (`source: "action"`) | The action's values in the set |
| `action.label` | The name shown in the result | What staff see for the code |
| `action` | — | No action modeled: the turnover cost alone, value 0, no ROI multiple (QA-07) |
| `overrides` | Any other assumption by name, for example `turn_cost`, `vacancy_days`, `incremental_program_cost` (`source: "what_if"`) | The set's value |
| `propertyId` | Applies that property's overrides in the set | — |
| `leaseId` | Used in `avoidedCostKey` | `what-if` |

The maintenance request is the same shape with `requestId`, `costIfEscalated` and
`costIfPrompt` (USD) instead of `leaseId` and `monthlyRent`, and an action with `code`,
`preventionProbability` and `interventionCost`. Without the two costs, the action's
values in the set are used (`escalate_maintenance`: $1,200 and $0).

**Which value wins:** a value sent with the action (or the rent, or a cost estimate),
then `overrides`, then the property's override in the set, then the action's value in
the set, then the set's default.

**The response** is the ROI module's result: a `RetentionValue` or `MaintenanceValue`,
the same shape as `roi.retention` and `roi.maintenance` in `/score`. It keeps the set's
`assumptionSetId`, and each value sent is labelled by its `source` in `assumptionsUsed`,
so a what-if number is never presented as the set's own. A negative net value is
returned as it is.

For the request above, the result is $273.00 expected value
((1,800 + 2,000 + 750) × 6%), $30.00 cost and $243.00 net, with `turn_cost` labelled
`what_if` and `intervention_lift` labelled `action`.

## Errors

| Status | When |
|---|---|
| 422 | Input scoring can't read: a missing `asOf`; a unit that isn't the lease's unit; an event missing a payload field scoring reads, or with a bad date or number in it; an unknown `assumptionSetId`; for `/score`, a lease not running at `asOf`; for `/portfolio`, a repeated lease, no leases, or more than 500 |
| 422 | For `/roi/*`: an action code the set doesn't price (or of the other kind), an action without a code missing its values, a probability above 1, a negative number, an unknown override name, or maintenance with no cost estimate and no action code |
| 404 | `GET /scenarios/{id}` with an id that isn't S01–S10; `GET /assumption-sets/{id}` with an unknown id |
| 503 | The models did not load. `detail` says why |

Payload fields checked, by event type (other event types and extra fields are
accepted and ignored):

| Event type | Payload fields |
|---|---|
| `rent_charged` | `due_date`, `amount_due` |
| `payment` | `due_date`, `amount_paid` |
| `delinquency` | `due_date` |
| `maintenance_requested` | `request_id`, `category` |
| `maintenance_completed` | `request_id` |
| `renewal_offered` | `offered_rent`, `current_rent` |
| `reward_eligible` | `reward_amount` |

## Tests

`tests/test_api.py` checks that:
- `/score` gives what `score_lease` gives;
- every score has confidence and reasons and waits for approval (QA-09, QA-10);
- a signed renewal ends outreach (QA-01);
- free text in a payload never reaches a response (QA-06);
- the same request gives the same response, and events after `asOf` change nothing;
- timestamps with a timezone are read as UTC;
- bad input is a 422, not a 500;
- portfolio rows match `/score`, totals keep retention and maintenance apart (QA-08),
  and ended leases are skipped.

`tests/test_api_demo.py` checks that:
- every KeyPath scenario matches, with KeyPath's numbers next to ours;
- a scenario with no action has no ROI multiple (QA-07);
- signed and notice scenarios are labelled facts;
- the demo pages and their files are served, and the pages call only endpoints that exist;
- the demo portfolio scores over HTTP.

`tests/test_api_roi.py` checks, with no models loaded, that:
- the calculator gives KeyPath's worked example ($269 net, 4.89×) and the scenario
  sheet's ROI columns for each action code;
- every value sent is labelled `action`, `lease`, `request` or `what_if`, and the rest
  keep the set's labels;
- a value sent with the action wins over an override, and a property override applies;
- no action has no ROI multiple (QA-07), and a negative value is shown;
- bad input is a 422;
- the assumption sets list and detail match the set file.

## Not done yet

- Authentication, before anything uses real resident data.
