# Scoring: from model output to KeyPath's outputs

Code: `training/scoring.py`, `training/scenarios.py`. Tests: `tests/test_scoring.py`,
`tests/test_scenarios.py`, `tests/test_privacy.py`.

Decision support only. Nothing here writes to a lease, ledger or rewards system.

`score_lease(renewal_model, maintenance_model, lease, unit, events, as_of)` gives the
renewal risk, the maintenance risk, a recommended action (`docs/actions.md`) and its
expected owner value (`docs/roi.md`) for one lease on any date, using only the events visible then. Scanning all
64,000 events of the default synthetic data, one call takes about 12 ms (p95 17 ms);
the agreement allows 500 ms (p95).

## Renewal risk (0–100)

| Situation | Risk | Confidence | `basis` | Reasons |
|---|---|---|---|---|
| Renewal signed | 5 | 0.96 | fact | "renewal already signed" (QA-01, S05) |
| Notice given | 95 | 0.95 | fact | "notice given" (+ "lease ends within 90 days") (QA-02, S06) |
| Otherwise | model probability × 100 | see below | model | see below |

A fact never comes with a model probability, so the output can't present a prediction
as if it discovered the notice (QA-02).

**Reasons** (QA-09) have two parts, up to 4 in total.

1. **Renewal stage, in KeyPath's words.** These come from the lease's situation:
   - more than 120 days left: "long lease runway"
   - 90 days or less and the offer is overdue: "lease ends within 90 days", "renewal
     offer not sent"
   - 90 days or less and an offer is out but unsigned: "lease ends within 90 days",
     "renewal not yet signed"

   The model's timing inputs (days remaining, offer sent, offer overdue, days since
   the offer) only make sense together, so they are explained as one stage rather
   than one by one.

2. **The other inputs that moved this lease's score most.** Each push of at least 0.1
   counts. The text describes the actual value, compared with the training average:
   "consistent payments" only when the on-time rate is above average, "delinquency
   indicator" only when the flag is on. It is never chosen just from a weight's sign.
   `test_reasons_are_true_for_the_lease` checks this over every training snapshot.

If neither part gives a reason, the strongest input is used however small its push,
or "no unusual risk signals". A score never comes without a reason.

### Confidence (0–1)

Confidence says how far a score can be trusted, not how high the risk is (QA-03,
QA-09). A risk of 50 can have high confidence: the model is sure it is a coin flip.

**confidence = stage reliability × history**, rounded to two decimals.

1. **Stage reliability is measured.** During training, cross-validation records the
   AUC at each check-in day (270 … 35 days before end), and it is saved in
   `renewal_risk.json` under `metrics.by_days_remaining`. Reliability is
   `2 × AUC − 1`: 0 means no better than guessing, 1 means it always ranks a leaver
   above a stayer. Between check-in days it is interpolated; before 270 days or after
   35 it uses the nearest one.
2. **History is a deliberate caution.** The payment inputs average the last six due
   dates. An average over n of them is √(n / 6) as precise, so the factor is
   √(min(n, 6) / 6), with n = `months_observed`. One month keeps 41%; six or more
   keep everything.

Results with models trained on 60 properties:

| Days before end | 270 | 180 | 120 | 90 | 75 | 60 | 45 | 35 |
|---|---|---|---|---|---|---|---|---|
| AUC (cross-validation) | 0.65 | 0.70 | 0.71 | 0.73 | 0.77 | 0.83 | 0.92 | 0.92 |
| Confidence, 6+ months of history | 0.30 | 0.40 | 0.42 | 0.46 | 0.55 | 0.67 | 0.83 | 0.84 |
| Confidence, 1 month of history | 0.12 | 0.16 | 0.17 | 0.19 | 0.22 | 0.27 | 0.34 | 0.34 |

Why it is built this way:
- **The data says the stage matters, not the history.** At the same check-in day,
  residents with shorter history ranked about as well as those with longer (270
  days: AUC 0.65 under 6 months vs 0.67 at 12+; 180 days: 0.70 at 6–11 months vs
  0.70 at 12+). Across all rows, history only looked important because short
  histories sit far from lease end.
- **Sparse history is still treated with caution** (QA-03), because the synthetic
  data has no resident with under 3 months of history at a check-in day, so it can't
  show how the model does there. S07 (1 month) gets 0.12, the lowest of all.
- **The measurement is checked on new data.** `training.evaluate` compares the AUC at
  each check-in day across the time split and the new dataset (see
  `docs/training.md`). Both stay within 0.03 of cross-validation, so the confidence
  carries over.
- **A model trained with `--folds 0` or `1`** has no cross-validation, so confidence
  is `None`. `python -m training.train` uses 5 folds by default.

## Maintenance risk (low / medium / high)

For each request still open on the unit:

1. The urgency model gives probabilities for low / medium / high / emergency.
2. **Expected fix time** = those probabilities × the service targets in
   `EXPECTED_FIX_DAYS` (14 / 7 / 3 / 1 days, provisional).
3. Then:
   - **medium**: the request has been open longer than its expected fix time
   - **high**: also a repeat issue, or probably high/emergency (QA-04)
   - **low**: nothing is overdue
4. **Issue** (KeyPath's "issue class"): the category of the request behind the level,
   the most serious and then the most overdue. Empty when the level is low.

Reasons: "repeat HVAC issue", "likely urgent … issue", "unresolved issue" (overdue)
or "open issue aging" (more than twice the expected time), and "multiple requests in
90 days".

## No personal information in the output (QA-06)

Real events may carry free text, such as a resident's description of a leak or a
staff note, and it can hold a name or a phone number. None of it may come out.

- **Reasons are fixed phrases.** The only value placed into one is the maintenance
  category ("repeat HVAC issue").
- **The category comes from a fixed list**: plumbing, hvac, electrical, appliance,
  pest, other (`MAINTENANCE_CATEGORIES` in `training/conventions.py`). Any other text
  becomes "other". Before this rule, a category such as "HVAC - Jane Doe 314-555-0199"
  became a column name in `maintenance_urgency.json` and appeared in the reasons.
- **No other text field is read.** Features use only numbers, dates, flags and that
  category.

`tests/test_privacy.py` adds a name, an email, a phone number and an SSN to every
event, and to some categories. It then checks that none of them appears in:
- the feature rows;
- the saved models and `report.txt`;
- the scores.

## KeyPath scenarios S01–S10

`training/scenarios.py` holds the ten scenarios from KeyPath's sheet as model inputs.
Fields a scenario doesn't state are filled as follows:
- A neutral default: rent at market, no partial or unpaid rent.
- Or, for averages it doesn't give, the model's training average. Those never become
  reasons.
- The share of late rent earlier in the lease is empty when the scenario has six
  months of history or less (S07, S10), and the training average otherwise.

`python -m training.train` prints this table after training. Results with models
trained on 60 properties:

| | Scenario | Days left | Risk: KeyPath / model | Confidence: KeyPath / model | Maintenance: KeyPath / model |
|---|---|---|---|---|---|
| S01 | Stable resident, long runway | 150 | 15 / 26 | 0.86 / 0.41 | low / low |
| S02 | No renewal offer yet | 70 | 62 / 44 | 0.88 / 0.59 | low / low |
| S03 | Payments declined, delinquency | 55 | 78 / 86 | 0.82 / 0.72 | low / low |
| S04 | Recurring HVAC issue | 120 | 35 / 32 | 0.90 / 0.42 | high / high |
| S05 | Renewal signed | 25 | 5 / 5 (fact) | 0.96 / 0.96 (fact) | low / low |
| S06 | Notice given | 45 | 95 / 95 (fact) | 0.95 / 0.95 (fact) | low / low |
| S07 | New resident, sparse history | 280 | 30 / 33 | 0.42 / 0.12 | low / low |
| S08 | Open maintenance issue aging | 180 | 40 / 45 | 0.78 / 0.40 | medium / medium |
| S09 | Good resident, not yet signed | 85 | 45 / 34 | 0.90 / 0.49 | low / low |
| S10 | Mixed signals, near end | 35 | 68 / 60 | 0.60 / 0.84 | low / low |

KeyPath calls its scores illustrative ("compare directionally"). The tests check:
- Both rules give exactly KeyPath's values.
- Maintenance risk matches for all ten scenarios.
- S03 is the highest risk.
- Trouble near lease end outranks stable residents with runway.
- The risk order agrees with KeyPath's: Spearman ≥ 0.7. It was 0.79–0.93 across three
  random seeds.
- Key reasons use KeyPath's wording.
- S07 (1 month of history) has the lowest confidence, and both facts are more certain
  than any prediction.

The model is lower than KeyPath on S02, S09 and S10. The scenarios don't say when
the offer was sent, so the model uses an average. That date matters a lot near lease
end. For S10, an offer sent 30 days ago gives 68 (KeyPath: 68). A typical offer 100
days before end, now 65 days unanswered, gives 95.

Our confidence is lower than KeyPath's in the middle of the lease and higher on S10.
That follows the measurement: 120–180 days out, the model ranks only a little better
than a coin flip (AUC 0.70–0.71), while at 35 days it ranks a leaver above a stayer
92% of the time. KeyPath lowers S10 for "mixed signals"; nothing in the data shows
that a score with inputs pushing both ways is less reliable, so we don't.
