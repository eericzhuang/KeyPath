# 001: The prediction unit is the lease, and payer identity is out of scope

- **Status:** Proposed. Waiting for team confirmation on issue #2.
- **Issue:** #2, "Decide whether payment records need payer identity"

## Context

Payment events link to a lease through `lease_id`. The resident on that lease can be
found through `Lease.resident_id`, but the data does not record who actually made a
payment. If several household members can pay rent, we need to decide whether the
renewal-risk model needs to know which person paid.

## Decision

1. **The renewal-risk model predicts per lease.** Renewal is a lease-level outcome: a
   lease either renews or it doesn't. Every feature is aggregated per lease, and the
   training label is that lease's outcome.
2. **Payment history is lease (household) level data.** A payment means "rent was paid
   toward this lease". It does not say anything about an individual.
3. **Payer identity is out of scope.** We will not add a payer field to payment
   events or to the synthetic data.
4. **`resident_id` on payment events is the lease's primary resident.** The API and the
   demo key outputs by `residentId` so they line up with the data dictionary and the
   scenario workbook. That ID is a display and join key for the lease. It does not
   identify a payer.

## Rationale

- **The outcome is per lease.** No outcome exists where one roommate renews and
  another doesn't, so splitting payments by person would add no label signal.
- **Guardrails.** The project agreement prohibits unnecessary tenant PII and requires
  fairness documentation for payment and delinquency features. Tracking payment
  behavior per person would make the data more sensitive and could support judgments
  about individual household members. Delinquency signals are for supportive outreach
  only.
- **The data has nothing to separate.** The generator creates one resident and one
  household per lease, so a payer field would carry no information.

## Consequences

- Feature code (`training/features.py`) builds one row per lease. Trailing payment
  windows follow the household across its earlier, renewed leases, which is the same
  set of people.
- `Resident.household_id` is kept but is not used as a modeling unit.
- If KeyPath later needs per-payer analysis, for example for individual rewards, that
  needs a new decision record. It would add a payer reference to payment events, extend the
  generator to create multi-member households, and get a fairness review first.
