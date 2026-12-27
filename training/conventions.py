"""Provisional data conventions used by feature building.

Each value is our best guess until KeyPath confirms it. Change values here only,
never inline.
"""

# Headline prediction point: end of the day this many days before lease end.
PREDICTION_DAYS_BEFORE_END = 90

# Training snapshots: each lease contributes one row at the end of the day this many
# days before lease end, while it is still undecided (no renewal signed, no notice).
# This lets the model score a lease on any day, not only at the headline point.
SNAPSHOT_DAYS_BEFORE_END = (270, 180, 150, 120, 105, 90, 75, 60, 45, 35)

# Renewal offers are normally sent at least this many days before lease end. Past
# that point a missing offer is overdue ("lease ends within 90 days; renewal offer
# not sent" in KeyPath scenario S02).
OFFER_EXPECTED_DAYS_BEFORE_END = 90

# Rent counts as on time if paid in full within this many days after the due date.
GRACE_DAYS = 4

# "Last six observed payments": the most recent rent due dates that can be judged.
PAYMENT_WINDOW_DUE_DATES = 6

MAINTENANCE_WINDOW_DAYS = 90

# Recommended actions (training/actions.py, docs/actions.md).
# A model score below this confidence is too uncertain to act on alone (QA-03): one
# month of payment history never reaches it (at most 0.34), and a full history does
# from 180 days before lease end (0.40). Measured on synthetic data; re-check on real data.
LOW_CONFIDENCE = 0.35
# A risk at or above this means the resident is more likely to leave than to stay.
LIKELY_TO_LEAVE_RISK = 50
# A resident who paid at least this share of the last six due dates on time is a
# reward candidate near renewal (KeyPath scenario S09).
STEADY_PAYER_ON_TIME_RATE = 0.9

# Maintenance categories as a controlled list (KeyPath dictionary: "Prefer controlled
# taxonomy"). Category text outside it is read as "other", so free text that may hold
# a name or phone number never becomes a model input name or a reason (QA-06).
MAINTENANCE_CATEGORIES = ("plumbing", "hvac", "electrical", "appliance", "pest", "other")

REWARD_WINDOW_DAYS = 90

# Repeat issue: the same category requested twice on the same unit (any resident)
# within this many days.
REPEAT_ISSUE_WINDOW_DAYS = 180

# Unit maintenance history used by the urgency model looks back this many days.
UNIT_HISTORY_DAYS = 365

# Months when heating or cooling demand peaks (winter and summer).
HVAC_PEAK_MONTHS = frozenset({12, 1, 2, 6, 7, 8})

# Service targets: days a request of each urgency should take to fix. A request open
# longer than its expected target counts as overdue for maintenance risk.
EXPECTED_FIX_DAYS = {"low": 14, "medium": 7, "high": 3, "emergency": 1}
