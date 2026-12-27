# Maintenance request features (urgency model)

Code: `training/maintenance_features.py`. Tests: `tests/test_maintenance_features.py`.

## Prediction point

The model scores a maintenance request **at the moment it is opened**. The
`maintenance_requested` event carries the category and repeat flag but not the
urgency. Urgency is only reported in `maintenance_completed`, so a model that
triages at open time is the useful one.

Only the request itself and the unit's maintenance events **strictly before** the
open time count.

## Unit and label

- One row per request.
- Label: the `urgency` field of the request's `maintenance_completed` event
  (`low`, `medium`, `high`, `emergency`).
- Requests still open at the end of the data have no label yet and are left out of
  training, the same way active leases are.

## Features

| Feature | Definition |
|---|---|
| `category` | Request category, lower-cased (`HVAC` and `hvac` are the same), from a fixed list: plumbing, hvac, electrical, appliance, pest, other. Any other text becomes `other`, so free text never reaches the model (QA-06, see `docs/scoring.md`) |
| `repeat_issue_flag` | From the request payload, as set by the source system |
| `hvac_peak_season` | An HVAC request opened in a peak heating or cooling month (`HVAC_PEAK_MONTHS`) |
| `unit_requests_90d` | Earlier requests on the unit, by any resident, opened in the last 90 days |
| `same_category_requests_180d` | Earlier requests on the unit in the same category, last 180 days |
| `unit_open_requests` | Earlier requests on the unit not yet completed when this one is opened |
| `unit_avg_days_to_complete` | Mean completion time of the unit's requests opened in the last 365 days and completed before this one (empty if none) |
| `unit_urgent_requests_365d` | Of those, how many were completed as `high` or `emergency` |

Windows and peak months live in `training/conventions.py` and are provisional.

## Leakage traps

| Trap | How it is handled |
|---|---|
| This request's completion time, `days_to_complete`, `resolution_category` and `urgency` | Outcomes; never features (test checks field names, and changing the label changes nothing) |
| Events at or after the open time, including a later completion of an earlier request | Strictly-before filter (tests compare against past-only events and build a case by hand) |
| Earlier requests' urgency | Used only when that request was completed before this one opened |

## From request urgency to `maintenanceRisk`

KeyPath's `maintenanceRisk` output (low / medium / high) is about the resident's
open issues. It should also rise when an issue stays open for a long time (QA-04,
S04, S08). The model gives urgency probabilities per request at open time. Combining
those with how long each request has been open belongs to the output layer and is
not built yet.

## Synthetic data note

In the generator, urgency depends only on category, HVAC in peak season, and repeat
issues. Unit history features carry no urgency signal in the synthetic data. They
are kept because real data may have it. The best "high or emergency" AUC possible
with the generator's own rule is about 0.69. The trained model is within 0.01 of
it (see `docs/training.md`).
