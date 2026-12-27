# Training

Code: `training/train.py` and `training/linear_model.py`. Tests: `tests/test_train.py`.
How model output becomes KeyPath's outputs, and the S01–S10 scenario check:
`docs/scoring.md`.

## Run it

```bash
pip install -r requirements.txt
python -m training.generate_synthetic --properties 60 --out data/synthetic
python -m training.train --data data/synthetic --out models
pytest
python -m training.generate_synthetic --seed 7 --properties 60 --out data/holdout
python -m training.evaluate --data data/synthetic --holdout data/holdout
```

The last two lines grade the models four ways. See
[Checking the scores](#checking-the-scores-four-exams).

`train` builds features from the raw events itself, using the same code the API will
use, so there is no features file to regenerate first.

It writes `models/renewal_risk.json`, `models/maintenance_urgency.json` and
`models/report.txt`. `models/` is git-ignored. Training on 60 properties takes about
15 seconds.

The report (`training/report.py`) is written for readers outside the project. For
each model it covers:
- the data it learned from
- how good it is, in plain words
- what moves its score
- one score taken apart step by step

It ends with KeyPath's ten scenarios: their scores, recommended actions and expected
owner value next to KeyPath's. `docs/overview.md` walks through the same material
with examples.

## What gets trained

| Model | One row per | Label | Prediction point | Features |
|---|---|---|---|---|
| `renewal_risk` | lease snapshot while still undecided | 1 = did not renew | 270, 180, 150, 120, 105, 90, 75, 60, 45, 35 days before end | `docs/prediction-point.md` |
| `maintenance_urgency` | completed request | low / medium / high / emergency | request opened | `docs/maintenance-features.md` |

## Method

- **Model.** Logistic regression (L2, `C = 1`) on standardized inputs. It is binary
  for renewal and multinomial for urgency.
- **Days remaining.** Used as ranges (≤45, 45–60, 60–75, 75–90, 90–120, 120–180, >180),
  not a straight line. Risk barely moves while the end is far away, then changes
  quickly once signings and notices start.
- **Missing values.**
  - A number that can be missing is filled with the training mean, plus a
    `<feature>_missing` column.
  - `offered_rent_increase_pct` and `days_since_renewal_offer` are filled with the mean
    but get no extra column, because `renewal_offer_sent` already marks the no-offer
    case.
  - A required number that is missing raises an error.
- **Categories.** Encoded one-hot. A category not seen in training scores as the
  baseline.
- **Evaluation.**
  - 5-fold cross-validation, grouped by `resident_id` (renewal) or `unit_id`
    (maintenance), so a household's snapshots, or a unit's requests, are never in both
    the training and the test fold.
  - Metrics come from out-of-fold predictions, overall and per snapshot day.
  - The saved model is then fit on all rows.
  - `python -m training.evaluate` adds a time split and a separate dataset. See
    [Checking the scores](#checking-the-scores-four-exams).

### Renewal inputs left out on purpose

Every feature is either a model input or listed here with a reason. A test fails if
a new feature is neither.

| Feature | Reason |
|---|---|
| `renewal_signed`, `notice_given` | Known facts that settle the outcome. Those snapshots are not training rows; scoring applies a rule (QA-01, QA-02). |
| `historical_reward_amount_90d` | A fixed $25 per reward event in the synthetic data, so it duplicates the event count |
| `months_observed` | Measures history depth for confidence (KeyPath dictionary), not risk. About 0.99 correlated with `tenure_months`. |
| `prior_renewals` | About 0.99 correlated with `tenure_months` with 12-month leases |

Near-duplicate inputs split their weight with opposite signs. That would produce
reason codes like "longer history raises risk", so `tenure_months` stands in for all
three.

### Late rent earlier in the lease

The `*_6m` payment inputs only see the last six due dates. A resident who was often
late early in the lease and on time lately looks spotless to them.
`earlier_late_rate_this_lease` adds that memory. It is the share of this lease's due
dates before the last six that were paid in full, but after the grace period. It is
empty until the lease has such due dates, and like other numbers that can be missing
it gets a `_missing` column.

Several versions were tried. The evaluation command (below) decided between them.

| Version | Cross-validation | Time split | New dataset | Problem |
|---|---|---|---|---|
| Without it | 0.743 | 0.719 | 0.735 | The time split reads too low for long-tenure residents (see below). |
| Count of late due dates this lease | | | | It counts the last six again. On 20 properties, the on-time rate's weight turned positive ("more on time → riskier") and the scenario order fell to Spearman 0.64. |
| Count before the last six | 0.751 | 0.686 | 0.744 | A count grows with time in the lease, so it tangled with tenure. The time split fell and scored 9% for rows where 39% left. |
| Share before the last six, never-paid rent included | 0.749 | 0.726 | 0.742 | Never-paid rent is what `delinquency_flag` captures. Its weight fell to 0 on 20 properties, and S03 lost "delinquency indicator". |
| Share before the last six, paid late only | 0.749 | 0.725 | 0.742 | The time split still reads too low, as without it. |
| **The same, with a `_missing` column (kept)** | **0.749** | **0.737** | **0.742** | None. Every check passes. |

- **No double counting.** The same rule as above applies: each input covers its own
  ground.
  - The last six due dates go to the `*_6m` inputs.
  - Rent never paid in full goes to `delinquency_flag`.
  - Earlier late payments go to this input.
- **The `_missing` column** marks a lease still within its first six due dates. That
  tells the model how far into the lease it is, so it no longer guesses that from
  tenure.

## Model file

A plain JSON file containing:
- columns (how each input is built, its fill value, mean and scale)
- coefficients and intercepts
- excluded features with their reasons
- training row counts
- the metrics

`LinearModel` scores it in pure Python, so the API needs neither scikit-learn nor
numpy. `contributions()` returns each input's push on the score, and
`feature_contributions()` adds them up per feature. Together with the intercept they
equal the model's logit. A test checks that the JSON scorer matches scikit-learn.

## Results on synthetic data (seed 42)

| | 20 properties (default) | 60 properties |
|---|---|---|
| Renewal rows (leases) | 8,047 (1,067) | 24,329 (3,242) |
| Renewal AUC, all snapshots | 0.735 | 0.749 |
| Renewal Brier / log loss (base rate) | 0.207 / 0.597 (0.691) | 0.202 / 0.586 (0.693) |
| Urgency rows | 3,925 | 11,768 |
| Urgency high/emergency AUC | 0.670 | 0.687 |
| Urgency log loss (class priors) | 1.238 (1.300) | 1.228 (1.300) |

Renewal AUC by days before lease end (60 properties). AUC is the chance the model
ranks a leaver above a stayer; 0.5 is guessing.

| Days | 270 | 180 | 150 | 120 | 105 | 90 | 75 | 60 | 45 | 35 |
|---|---|---|---|---|---|---|---|---|---|---|
| Undecided leases | 3,242 | 3,242 | 3,242 | 3,242 | 3,176 | 2,851 | 2,349 | 1,840 | 844 | 301 |
| Non-renewal rate | 0.45 | 0.45 | 0.45 | 0.45 | 0.46 | 0.51 | 0.62 | 0.77 | 0.83 | 0.80 |
| AUC | 0.65 | 0.70 | 0.70 | 0.71 | 0.72 | 0.73 | 0.77 | 0.83 | 0.92 | 0.92 |

- Far from lease end only payment and maintenance history is available, so AUC is
  about 0.65–0.70.
- As the end nears, "still no signature", "offer overdue" and "days since the offer"
  become strong signals.

Calibration on 60 properties (mean predicted → observed, by quintile): 0.24→0.24,
0.36→0.36, 0.48→0.50, 0.64→0.63, 0.86→0.85.

These numbers show how well the models recover the generator's rules, not how they
would do on real residents. Use 60 properties or more for the saved models.

### Generator behaviors this depends on

- Residents who stay sign 5–45 days after their offer, and never later than 30 days
  before end.
- Leavers give notice 30–60 days before end.
- So a lease still undecided near its end usually leaves (S09, S10).
- Never receiving an offer strongly raises non-renewal (S02).
- Rent still owed raises it too (S03).

Each behavior has a test in `tests/test_generate_synthetic.py`.

## Checking the scores: four exams

Code: `training/evaluate.py`. Tests: `tests/test_evaluate.py`.

```bash
python -m training.generate_synthetic --seed 7 --properties 60 --out data/holdout
python -m training.evaluate --data data/synthetic --holdout data/holdout
```

It refits the models itself, prints the results and writes `models/evaluation.txt`.
It does not touch the saved models. It takes about 20 seconds on 60 properties.

| Exam | Fit on | Graded on |
|---|---|---|
| Seen rows | all rows | the same rows. Only a reference point. |
| Cross-validation | 4 of 5 groups of residents (renewal) or units (maintenance) | the 5th group, rotating through all five. The number in `report.txt`. |
| Time split | outcomes settled before the cut | outcomes settled on or after it |
| New dataset | all of `--data` | all of `--holdout` |

- **Settled** means a lease's end date, or a request's completion time. All rows of
  one lease or request stay on the same side of the cut.
- **The cut** falls after the earliest 70% of outcomes (`--train-share`).
- **No `--holdout`**: the new-dataset exam is skipped.
- **A holdout with the same events as `--data`** is refused, because it would only
  repeat the seen-rows exam.
- **On real data**, use a later batch as the holdout, and trust the time split first:
  it is what going live looks like.

The command checks the gaps between exams:

| Check | Warns when |
|---|---|
| Memorizing | seen-rows AUC is more than 0.02 above cross-validation (`OVERFIT_GAP`) |
| Leakage or drift | cross-validation AUC is more than 0.05 above the time split or the new dataset (`SHIFT_GAP`) |
| Confidence overstated (renewal) | at any check-in day, cross-validation AUC is more than 0.05 above the time split or the new dataset. Confidence is set from that AUC (`docs/scoring.md`) |
| Scores read off (renewal) | in any exam but seen rows, a quintile's predicted and observed rates differ by more than 0.05 (`CALIBRATION_GAP`) |

### Results on synthetic data (60 properties, seed 42; holdout seed 7)

| Renewal | Rows | AUC | 270d | 180d | 120d | 90d | 60d | 45d | 35d |
|---|---|---|---|---|---|---|---|---|---|
| Seen rows | 24,329 | 0.752 | 0.65 | 0.70 | 0.72 | 0.73 | 0.84 | 0.92 | 0.92 |
| Cross-validation | 24,329 | 0.749 | 0.65 | 0.70 | 0.71 | 0.73 | 0.83 | 0.92 | 0.92 |
| Time split (cut 2025-02-28) | 11,582 | 0.737 | 0.63 | 0.69 | 0.70 | 0.71 | 0.82 | 0.91 | 0.89 |
| New dataset | 22,075 | 0.742 | 0.65 | 0.68 | 0.71 | 0.72 | 0.83 | 0.89 | 0.92 |

| Maintenance | Rows | High/emergency AUC | Exact level | Most common level |
|---|---|---|---|---|
| Seen rows | 11,768 | 0.691 | 0.39 | 0.35 |
| Cross-validation | 11,768 | 0.687 | 0.39 | 0.35 |
| Time split (cut 2025-06-13) | 3,531 | 0.699 | 0.39 | 0.36 |
| New dataset | 10,632 | 0.681 | 0.38 | 0.37 |

- **No memorizing.** Seen rows and cross-validation are within 0.004.
- **The new dataset holds up**, for ranking and calibration (renewal 0.24→0.25,
  0.48→0.46, 0.85→0.85).
- **The time split ranks almost as well**, and its calibration holds (0.24→0.27,
  0.50→0.52, 0.88→0.85).

Before `earlier_late_rate_this_lease`, the time split flagged renewal scores reading
too low: 0.19 predicted, 0.31 observed.
- **The cause was the edge of the synthetic data.** History starts in January 2024,
  so residents on leases that ended before the cut had stayed at most 10 months.
  Their tenure was really "months into this lease".
- **Fit on those leases alone**, `tenure_months` got a weight of −0.12 (longer is
  safer). Fit on all rows, it got +0.05.
- **The effect:** on test residents who had stayed 18 months or more, the model
  predicted 0.40 and 0.57 left.
- **The fix:** the new input's `_missing` column says "still early in the lease"
  directly. The weight is now +0.06 either way, and those residents get 0.60 for 0.57.
- **The lesson:** a model only knows the range of inputs it was fit on. On real data,
  this check shows when newer residents fall outside that range.

## Not done yet

- A comparison against gradient boosting.
