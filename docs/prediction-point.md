# Renewal prediction points and eligible features

- **Code:** `training/features.py` (windows and thresholds in `training/conventions.py`)
- **Tests:** `tests/test_features.py`

## Prediction points: snapshots, not one fixed day

The API scores a lease on whatever day it is asked. KeyPath's scenarios range from
280 days before lease end (S07) down to 25 (S05). So the model is trained on
**snapshots taken at several points before lease end**, not on a single day.

```
snapshot N = end of the day N days before lease end, for N in
             SNAPSHOT_DAYS_BEFORE_END = 270, 180, 150, 120, 105, 90, 75, 60, 45, 35
cutoff     = midnight at the start of the next day; only events with event_timestamp < cutoff count
```

- A lease contributes one training row per snapshot **while it is still undecided**.
- Once a renewal is signed or notice is given, the outcome is a known fact. Those
  snapshots are not training rows. When scoring, a rule handles them and labels the
  result a fact, not a prediction (QA-01, QA-02, see `docs/scoring.md`).
- `test_snapshots_with_a_known_outcome_are_not_training_rows` checks this for every
  lease and snapshot.

**Why snapshots instead of one 90-day point.** The first version trained only at 90
days. At that point no lease had signed yet, so "not signed yet" and "days remaining"
carried no information. Scored closer to lease end, it underrated exactly the cases
KeyPath highlights:

- S02: 70 days left, no offer.
- S09: 85 days left, not signed.
- S10: 35 days left, still undecided.

With snapshots the model sees how risk changes as the end approaches. 90 days is still
the headline point (`PREDICTION_DAYS_BEFORE_END`), and metrics are reported for each
snapshot day.

## Unit and label

- One row per **lease and snapshot** (see `docs/decisions/001-prediction-unit.md` for
  why the lease is the unit). Every snapshot of a lease has the same label.
- Label: `1` if `status == non_renewed`, `0` if `renewed`. Leases with
  `status == active` have no known outcome. They are excluded from training and are the
  population we score.
- `label()` is the only code that reads `Lease.status`.
  `test_features_do_not_depend_on_lease_status` checks this.
- Cross-validation groups rows by resident, so all snapshots of a household stay in the
  same fold.

## Eligible features at a cutoff

All windows end at the cutoff. Payment windows follow the household across its earlier,
renewed leases. Maintenance features use the current lease only, except the repeat-issue
flag, which looks at the unit.

Each `rent_charged` event defines a rent due date and its amount. A due date is
**judged** once it is paid in full, or once its grace period has passed. Due dates
still inside the grace period are left out, because they can't be called on time or
late yet. The `*_6m` payment features use the **last six judged due dates**, so the
window is always the same size.

| Feature | Source | Definition |
|---|---|---|
| `lease_days_remaining` | lease dates | Days from the last visible day to lease end |
| `tenure_months` | `move_in` | Months since the household moved in |
| `prior_renewals` | `renewal_signed` | Renewals signed on earlier leases |
| `rent_to_market_ratio` | lease, unit | `monthly_rent / market_rent` |
| `months_observed` | `payment` | All judged due dates since move-in. This is KeyPath's `monthsObserved`, for confidence |
| `on_time_payment_rate_6m` | `payment`, `payment_returned` | Share of the last 6 judged due dates paid **in full** within `GRACE_DAYS` |
| `avg_days_late_6m` | `payment` | Mean days from due date until paid in full |
| `partial_payment_count_6m` | `payment` | Some payment received, but less than the amount due |
| `returned_payment_count_6m` | `payment_returned` | Returns *visible* before the cutoff |
| `unpaid_at_cutoff_count` | `payment` | No good payment at all, and past the grace period |
| `delinquency_flag` | `delinquency`, `payment` | A delinquency was raised for a due date still not paid in full. Supportive outreach only |
| `earlier_late_rate_this_lease` | `rent_charged`, `payment` | Of this lease's due dates before the last 6 judged ones, the share paid in full but after `GRACE_DAYS`. Empty until there are any. Rent never paid in full is left to `delinquency_flag`, and the last 6 to the `*_6m` fields, so no due date counts twice |
| `maintenance_requests_90d` | `maintenance_requested` | Requests on this lease in the last 90 days |
| `avg_days_to_complete` | requested + completed | Only for requests completed before the cutoff |
| `open_request_count`, `max_unresolved_days` | requested + completed | Requests still open at the cutoff, and the age of the oldest |
| `repeat_issue_flag` | `maintenance_requested` | Same category requested twice on the unit within 180 days |
| `renewal_offer_sent`, `offered_rent_increase_pct` | `renewal_offered` | Latest offer visible at the cutoff |
| `renewal_offer_overdue`, `offer_overdue_days` | `renewal_offered`, lease dates | No offer yet although lease end is `OFFER_EXPECTED_DAYS_BEFORE_END` (90) days or less away, and by how many days. KeyPath's S02 reason: "lease ends within 90 days; renewal offer not sent" |
| `days_since_renewal_offer` | `renewal_offered` | Days since the latest offer, empty if none. The dictionary notes the offer date is "useful for elapsed-response time" |
| `renewal_signed`, `notice_given` | outcome events | Facts. Never true in a training row; scoring applies a rule (`RULE_FACTS`) |
| `reward_eligible_event_count_90d`, `historical_reward_amount_90d` | `reward_eligible` | Reward-eligible events, and their total amount, in the last 90 days |

`docs/training.md` lists which of these the model uses and why the rest are left out.

## Excluded: leakage traps

| Don't use | Why |
|---|---|
| `Lease.status` | It is the label |
| Whether a later lease exists for the resident | Existence of a next lease means the lease renewed |
| `days_to_complete` of requests still open at the cutoff | Known only once completed; use `max_unresolved_days` |
| Any event at or after the cutoff | Future information |
| Snapshots after a signing or notice | The outcome is already known; a rule handles them |

## How leakage is verified

`tests/test_features.py`:

- **Future invariance:** features from all events equal features from only the events
  before the cutoff. This is checked at the 90-day point and at 300 random scoring
  dates.
- **Label isolation:** changing `Lease.status` never changes the features, and no
  feature is named after the label.
- **Known outcomes:** no training row has a signing or notice before its cutoff.
- **Edge cases near the cutoff:** returned payments, late rent, open maintenance, an
  offer made on the snapshot day, overdue offers, and days since the offer.

Mutation checks remove the time filter, or keep decided snapshots, and the tests fail.

## Known limitations

- The generator computes the true non-renewal probability from **all 12 months** of
  the lease. Early snapshots can't see the later months, so their accuracy is capped.
  That is realistic, not leakage.
