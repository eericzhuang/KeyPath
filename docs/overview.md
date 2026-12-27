# How KeyPath works: from raw events to risk scores

A walkthrough for teammates who were not part of building the models. It follows one
path: what the data looks like, how it becomes model inputs, how the models are
trained, how good they are, and how a score is turned into something staff can read.
Every example below is real output from the synthetic data (60 properties, seed 42).

## 0. What we are building

KeyPath asks for four outputs per resident:
1. **Renewal risk**: 0–100, with confidence and reasons.
2. **Maintenance risk**: low / medium / high.
3. **Recommended retention action**.
4. **Owner ROI**: deterministic formulas.

This repo now produces all four: **renewal risk** with confidence and reasons,
**maintenance risk** with the issue and reasons, a **recommended action** waiting
for human approval, and **deterministic owner ROI** with full formula lineage
(`docs/roi.md`).

Everything is decision support. Nothing writes to a lease, ledger or rewards system.

## 1. The pipeline at a glance

```
 generate_synthetic.py        features.py                  train.py               scoring.py
 ─────────────────────        ─────────────────────        ──────────────         ─────────────────────
 Layer 1: raw events    ──►   Layer 2: one row per    ──►  learn weights   ──►    Layer 3: outputs
 (what happened, when)        lease / request, using       from past             risk 0-100 + reasons,
                              only what was known then     outcomes              maintenance low/med/high
```

## 2. Layer 1: the data

`python -m training.generate_synthetic` writes five JSONL files. Each line is one
record. All people and money are fictional.

| File | One line looks like |
|---|---|
| `properties.jsonl` | `{"property_id": "prop_001", "name": "Oak Flats", "city": "St. Louis", "state": "MO"}` |
| `units.jsonl` | `{"unit_id": "unit_00001", "property_id": "prop_001", "bedrooms": 1, "market_rent": 935.55}` |
| `residents.jsonl` | `{"resident_id": "demo_00001", "household_id": "hh_00001"}` |
| `leases.jsonl` | `{"lease_id": "lease_00025", ..., "start_date": "2024-03-01", "end_date": "2025-02-28", "monthly_rent": 1241.77, "status": "non_renewed"}` |
| `events.jsonl` | everything that happened, below |

**Events** follow KeyPath's data dictionary: 12 event types, with names in snake_case.
Every event carries `event_id`, `event_type`, `event_timestamp`, the resident,
property, unit and lease IDs, and a `payload`:

| Event | Payload |
|---|---|
| `move_in`, `move_out` | (none) |
| `rent_charged` | `due_date`, `amount_due` |
| `payment` | `payment_id`, `due_date`, `amount_due`, `amount_paid`, `days_late` |
| `payment_returned` | `payment_id`, `due_date`, `amount` |
| `delinquency` | `due_date`, `days_past_due`, `amount_outstanding` |
| `maintenance_requested` | `request_id`, `category`, `repeat_issue_flag` |
| `maintenance_completed` | `request_id`, `category`, `resolution_category`, `urgency`, `days_to_complete` |
| `renewal_offered` | `current_rent`, `offered_rent`, `proposed_start_date` |
| `renewal_signed` | `new_rent`, `new_lease_end_date` |
| `notice_given` | `expected_move_out_date` |
| `reward_eligible` | `trigger_event_type`, `reward_type`, `reward_amount` |

**One lease's story** (`lease_00025`, 2024-03-01 to 2025-02-28; 41 events in total):

| When | Event |
|---|---|
| 2024-03-01 | `move_in`; `rent_charged` every month |
| 2024-03-05 | `payment` 4 days after the due date (inside the 4-day grace period, so on time), then a `reward_eligible` ($25) |
| 2024-05-16 | `delinquency`: May rent still unpaid 15 days after the due date |
| 2024-09-07 | `payment_returned`: September's payment bounced |
| 2024-10-03 | `maintenance_requested` (hvac), `maintenance_completed` 1.7 days later, urgency "high" |
| 2024-11-03 | `renewal_offered`: 117 days before lease end, +2.6% rent |
| 2025-01-25 | `notice_given`: 34 days before end, never signed |
| 2025-02-28 | `move_out` |

**How the generator decides outcomes.** Each household has hidden traits that are
never written out, such as payment reliability and possible financial hardship.
Properties also have a hidden maintenance speed. At each lease end, the chance of
leaving goes up with:
- late or returned payments
- rent still owed
- slow repairs
- big rent increases
- rent above market
- a late or missing renewal offer

It goes down with reward-program activity. Residents who stay sign 5–45 days after
their offer; leavers give notice 30–60 days before the end.

## 3. Layer 2: what the model sees

The golden rule: **a feature may only use events from before the moment we pretend
to be scoring.** Using anything later is "leakage": the model would be peeking at
the answer. Tests check this rule on hundreds of random dates.

### Renewal: one row per lease per check-in day

We "check in" on each past lease at 270, 180, 150, 120, 105, 90, 75, 60, 45 and 35
days before it ends. A check-in becomes a training row only while nothing is
decided. Once a renewal is signed or notice is given, the answer is a known fact,
and a rule handles it instead of the model.

`lease_00025` at its 60-day check-in (some fields left out):

```json
{"lease_days_remaining": 60, "tenure_months": 9, "rent_to_market_ratio": 0.99,
 "on_time_payment_rate_6m": 0.33, "avg_days_late_6m": 13.67,
 "returned_payment_count_6m": 1, "delinquency_flag": false,
 "earlier_late_rate_this_lease": 0.75,
 "maintenance_requests_90d": 1, "avg_days_to_complete": 1.67,
 "renewal_offer_sent": true, "renewal_offer_overdue": false,
 "days_since_renewal_offer": 57, "offered_rent_increase_pct": 0.026,
 "renewal_signed": false, "notice_given": false,
 "reward_eligible_event_count_90d": 2}
```

The training label for every check-in of this lease is **1** ("did not renew"),
taken from `leases.jsonl`. Feature code never reads the label.

The full list of features and their definitions is in `docs/prediction-point.md`.

### Maintenance: one row per request, at the moment it is opened

Urgency is only revealed when a request is completed, so the model has to judge it
at opening time. The row for `req_000061` (the hvac request above):

```json
{"category": "hvac", "repeat_issue_flag": false, "hvac_peak_season": false,
 "unit_requests_90d": 0, "same_category_requests_180d": 0, "unit_open_requests": 0,
 "unit_avg_days_to_complete": null, "unit_urgent_requests_365d": 0}
```

Its label is **"high"**, taken from its `maintenance_completed` event. Definitions are
in `docs/maintenance-features.md`.

## 4. Training: how the models learn

Both models are **logistic regressions**, the simplest model that still gives
honest probabilities and explains itself.

1. Each input is first turned into "how unusual is this value": 0 = average, +1 =
   one typical step above average. This makes the weights comparable.
2. Each input has a **weight**. Positive pushes toward "leaves" (or "urgent"),
   negative pushes away.
3. Score = starting value + Σ (weight × input). That score is squashed into a
   probability between 0% and 100%.
4. Training finds the weights that best match the known outcomes of past leases.

A few inputs are left out on purpose:
- `renewal_signed` and `notice_given`: rules handle them.
- `months_observed` and `prior_renewals`: near-copies of `tenure_months`.
- `historical_reward_amount_90d`: a near-copy of the reward count.

`docs/training.md` has the full list and the reasons.

**Testing fairly.** The rows are split into 5 parts. The model trains on 4 and is
graded on the 5th, rotating through all five. All rows of one resident (or one unit)
stay in the same part, so the model is always graded on residents it has never
seen. The final model is then trained on everything and saved as a small JSON file
in `models/`. The API can use that file without any ML library.

## 5. How good it is

`python -m training.train` prints a report (also saved as `models/report.txt`). The
key numbers:

### Renewal risk

| | |
|---|---|
| **Ranking (AUC) 0.75** | Take one resident who left and one who stayed: 75% of the time the leaver gets the higher score. 0.50 = coin flip, 1.00 = perfect. |
| **Honesty (calibration)** | When it says 24%, 24% actually left; 48% → 50%; 86% → 85%. So the 0–100 score can be read as a real percentage. |
| **Top 10%** | The 10% it scores highest leave 1.8× as often as average. |

It gets sharper as the lease end nears, because "still no signature" starts to mean
something:

| Days before end | 270 | 180 | 150 | 120 | 105 | 90 | 75 | 60 | 45 | 35 |
|---|---|---|---|---|---|---|---|---|---|---|
| AUC | 0.65 | 0.70 | 0.70 | 0.71 | 0.72 | 0.73 | 0.77 | 0.83 | 0.92 | 0.92 |

**What moves the score** (the weights, as the average push on one lease's score):

| Input | Push | Direction |
|---|---|---|
| Renewal stage (days left + offer sent/overdue + days since offer) | 0.48 | late and still no answer → riskier |
| On-time rent rate (last 6 due dates) | 0.37 | more → safer |
| Average days to fix their requests | 0.22 | more → riskier |
| Reward-eligible events (last 90 days) | 0.19 | more → safer |
| Late rent earlier in the lease (share of due dates before the last 6 paid late) | 0.19 | more → riskier |
| Returned payments | 0.11 | more → riskier |
| Delinquency flag | 0.10 | yes → riskier |
| Rent compared with market rent | 0.08 | more → riskier |
| Offered rent increase | 0.06 | more → riskier |

### Maintenance urgency

| | |
|---|---|
| **Spotting urgent (AUC) 0.69** | Take one high/emergency request and one low/medium: 69% of the time the urgent one gets the higher urgent chance. The generator's own rule only allows about 0.69, so the model has learned nearly everything there is to learn. |
| **Exact level** | Right 39% of the time; always guessing the most common level gives 35%. Urgency is noisy, so we use the probabilities, not one guess. |

What moves it, as the chance a typical request is high or emergency:

| Input | Chance |
|---|---|
| Category | electrical 42%, hvac 41%, plumbing 36%, pest 20%, appliance 18%, other 10% |
| Repeat issue | no 30% → yes 45% |
| HVAC in winter or summer | no 41% → yes 55% |

### Is this only on data it trained on? No

None of the numbers above are graded on rows the model learned from.
`python -m training.evaluate` grades both models four ways, side by side, and saves
the result as `models/evaluation.txt`:

| Exam | How | Renewal AUC | Urgent AUC |
|---|---|---|---|
| Seen rows | Graded on the rows it learned from. Only a reference point. | 0.752 | 0.691 |
| Cross-validation | The 5-part rotation above. These are the report's numbers. | 0.749 | 0.687 |
| Time split | Trained on outcomes settled before a cut date, graded on later ones | 0.737 | 0.699 |
| New dataset | Graded on a second synthetic dataset, made with another seed | 0.742 | 0.681 |

- **Seen rows ≈ cross-validation**, so the model is not memorizing rows. With about
  30 weights and 24,000 rows, it cannot.
- **The time split is what going live looks like**: learn from the past, score the
  future. On real data, trust it first.
- **The command flags gaps.**
  - Seen rows far above cross-validation means the model is memorizing.
  - Cross-validation far above the time split or the new dataset means leakage, or
    behavior that changed over time.
  - Predicted rates far from what really happened mean the scores read too high or
    too low.

It has already caught one gap on the synthetic data.
- **What it found.** The data starts in January 2024, so on leases that ended before
  the cut, residents had lived there at most 10 months. The time-split model had never
  seen anyone who had stayed 18 months or more. It read their risk too low: it
  predicted 40% would leave, and 57% did.
- **The fix.** Adding "late rent earlier in the lease" (`docs/training.md`) also told
  the model how far into the lease each row is, so it stopped guessing that from how
  long the resident had lived there. Those residents now get 60% for 57%.
- **The lesson.** A model only knows the range of inputs it was trained on, and this
  check shows when new rows fall outside it.

These numbers show how well the models recover the generator's rules. They say
nothing yet about real residents.

## 6. Layer 3: from a score to something staff can read

`training/scoring.py` turns model output into KeyPath's outputs (details in
`docs/scoring.md`).

**Renewal risk.**
- Renewal signed → 5. Notice given → 95. Both are marked as facts, not predictions
  (QA-01, QA-02).
- Otherwise the model's probability × 100.
- Reasons always come with the score. They use KeyPath's wording ("lease ends within
  90 days", "renewal not yet signed", "payment consistency declined") and always
  describe the resident's actual situation.
- A confidence (0–1) always comes with the score too: how far the score can be
  trusted. It is measured, not guessed: how well the model ranked leavers above
  stayers at that many days before lease end, on residents it did not train on
  (0 = coin flip, 1 = always right). Far from lease end it is low (0.30 at 270
  days), close to it high (0.84 at 35). With under 6 months of payment history it
  drops further: one month keeps 41% of it (QA-03). Facts get 0.96 (signed) and
  0.95 (notice).

**Maintenance risk.**
1. The urgency model gives the chances for each level.
2. Those chances give an expected fix time (targets: 14 / 7 / 3 / 1 days for low /
   medium / high / emergency).
3. A request open past that time → **medium**. Also a repeat issue or probably
   urgent → **high** (QA-04).
4. The category of that request is reported as the issue, for example "hvac".

**Recommended action** (details in `docs/actions.md`).
- Rules, not a model, turn the two risks into one next step in KeyPath's wording. For
  example: "Send renewal outreach and renewal offer", or "Supportive check-in +
  renewal outreach; review reward eligibility".
- Facts come first: signed, notice, unpaid rent, overdue offer.
- Far from lease end, where the score is a rough guide, only facts lead to an action.
- Low confidence never earns a reward.
- Unpaid rent only ever leads to supportive outreach (QA-05).
- Each step carries its cost under KeyPath's illustrative assumptions.
- Every recommendation waits for a person to approve it (QA-10).
- All ten KeyPath scenarios get KeyPath's exact action and cost.

**Owner ROI** (details in `docs/roi.md`).
- `app/roi/` values each recommended action with KeyPath's fixed formulas. No model
  is involved.
- A resident who leaves costs the owner a month of rent, plus $1,500 to turn the unit,
  plus $750 to find the next resident.
- Each action is *assumed* to raise the chance of staying by a few percentage points
  (its lift, for example 6% for sending the offer).
- Expected value = turnover cost × lift. Net value = expected value − cost.
- The risk score is not in the formulas. It only chooses the action.
- Every number comes with its working and says which inputs are assumptions.
- All ten KeyPath scenarios get KeyPath's exact ROI columns.

**Example: `lease_00025` scored over time** (it really did leave):

| Check-in | Risk | Confidence | Reasons shown | Recommended action |
|---|---|---|---|---|
| 180 days before end | 76 | 0.40 | long lease runway; payment consistency declined | Routine check-in (far from end, rent late but paid) |
| 120 days before end | 79 | 0.42 | payment consistency declined; returned payment; … | Supportive check-in; offer help with payment options ($5) |
| 60 days before end | 98 | 0.67 | lease ends within 90 days; renewal not yet signed; payment consistency declined; returned payment | Supportive check-in + renewal outreach; review reward eligibility ($30) |
| 35 days before end | 99 | 0.84 | same, with "late payments earlier in the lease"; one day later the resident gave notice | same |

At 60 days, that $30 action is worth $3,491.77 turnover cost × 8% lift = $279.34, so
$249.34 net (8.31x).

How the 60-day score is built, step by step (each input's push added in turn):

```
  Start: a lease with every input at its average                  54%
+ Renewal stage: 60 days left, offer sent 57 days ago, unsigned   94%
+ On-time rent rate (last 6 due dates): 33%                       98%
+ Returned payments (last 6 due dates): 1                         98%
+ Late rent earlier in the lease: 75%                             99%
+ Everything else together                                        98%
= renewal risk 98 / 100, confidence 0.67
```

The hvac request `req_000061` was judged at opening as: low 25%, medium 35%, high
30%, emergency 10%. It turned out "high".

**KeyPath's ten scenarios.** KeyPath's numbers are illustrative.
- Both rules give exactly KeyPath's values.
- Maintenance risk matches all ten.
- The risk order agrees closely with KeyPath's.
- The new resident (S07) gets the lowest confidence, 0.12.

See the table at the end of `models/report.txt` or in `docs/scoring.md`.

## 7. Run it yourself

See the README. In short, from the `sparc` folder with the virtual environment
active:

```bash
python -m training.generate_synthetic --properties 60 --out data/synthetic
python -m training.train
pytest -q
```

To grade the models four ways, make a second dataset with another seed first:

```bash
python -m training.generate_synthetic --seed 7 --properties 60 --out data/holdout
python -m training.evaluate --holdout data/holdout
```

## 8. Glossary

| Term | Meaning here |
|---|---|
| Event | One thing that happened, with a timestamp (layer 1) |
| Feature | One number or yes/no the model sees, computed from events (layer 2) |
| Check-in / snapshot | The day we pretend to score a past lease; only earlier events count |
| Cutoff | Midnight after the check-in day; events at or after it are invisible |
| Label | The known answer we train on: did not renew (1) / renewed (0), or the urgency level |
| Leakage | A feature that secretly uses information from after the cutoff. Tests guard against it |
| Weight | How strongly one input pushes the score, and in which direction |
| AUC | Chance that a random positive case (leaver, urgent) scores higher than a random negative one |
| Calibration | Whether "30%" really means about 30 in 100 |
| Confidence | How far a score can be trusted: 2 × AUC − 1 at that many days before lease end, lower with under 6 months of history |
| Cross-validation | Grading the model on residents or units it did not train on, rotating through 5 parts |
| Time split | Training on outcomes settled before a date and grading on later ones, as when the model goes live |
| New dataset (holdout) | A separate dataset the model never saw. For synthetic data, another seed; for real data, a later batch |

## 9. Not done yet

- **The rest of the API**: a what-if ROI calculator and the assumption sets over HTTP.
  `POST /score`, `POST /portfolio` and `GET /scenarios` are done (`docs/api.md`), with a
  demo UI (`docs/demo.md`).
- **Measured lift.** ROI rests on KeyPath's assumed lift until there are records of
  which actions were taken and what followed.

## Read more

| Doc | What's in it |
|---|---|
| `docs/decisions/001-prediction-unit.md` | Why the lease is the unit we predict |
| `docs/prediction-point.md` | Check-in days and every renewal feature |
| `docs/maintenance-features.md` | Maintenance request features |
| `docs/training.md` | Training method, inputs left out, full results |
| `docs/scoring.md` | Rules, reasons, maintenance risk, scenario results |
| `docs/actions.md` | Recommended actions: rules, guardrails, costs, results |
| `docs/roi.md` | Owner ROI formulas, assumption sets, portfolio rules |
| `docs/demo.md` | The demo UI (walkthrough and staff worklist) and its data files: how to run it, what it shows |
| `docs/api.md` | The API: endpoints, requests, responses, errors |
