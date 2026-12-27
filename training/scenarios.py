"""KeyPath's ten synthetic scenarios (S01-S10) as model inputs, with KeyPath's expected outputs.

Source: KeyPath_Synthetic_Resident_Scenarios_and_AI_Outputs.xlsx, sheet "Scenarios &
Outputs". All people and figures there are fictional. KeyPath's scores are
illustrative targets, not labels: compare direction and logic, not exact numbers.

The scenarios give headline fields only. Fields they leave out are either a neutral
default (rent at market, no partial or unpaid rent) or, when they are averages the
scenario does not state, the model's training average, so they never become reasons.
The share of late rent earlier in the lease (before the last six due dates) is not
stated either: it is empty when the scenario has six months of history or less, so
there are no earlier due dates, and the training average otherwise.
"""

from typing import Optional

from training.conventions import PAYMENT_WINDOW_DUE_DATES
from training.features import offer_overdue
from training.linear_model import LinearModel
from training.action_roi import ActionValue, value_action
from training.actions import RecommendedAction, recommend_action
from training.scoring import MaintenanceRisk, RenewalRisk, maintenance_risk, renewal_risk

REWARD_AMOUNT = 25.0  # KeyPath's illustrative reward per event

# KeyPath's ROI columns: monthly_rent, expected_lift, and (expected value, intervention
# cost, net value) for retention and for maintenance, kept apart.

SCENARIOS = [
    dict(id="S01", name="Stable resident, ample lease runway", months_observed=8,
         lease_days_remaining=150, on_time=1.0, returned=0, delinquent=False, requests_90d=1,
         repeat=False, unresolved_days=0, offer_sent=False, signed=False, notice=False, rewards=3,
         expected_risk=15, expected_confidence=0.86, expected_maintenance="low",
         expected_reasons=["long lease runway", "consistent payments"],
         expected_action="Routine check-in; no immediate retention action", expected_cost=0,
         monthly_rent=1800, expected_lift=0,
         expected_retention_roi=(0, 0, 0), expected_maintenance_roi=(0, 0, 0)),
    dict(id="S02", name="Lease nearing end, no renewal offer yet", months_observed=12,
         lease_days_remaining=70, on_time=0.95, returned=0, delinquent=False, requests_90d=0,
         repeat=False, unresolved_days=0, offer_sent=False, signed=False, notice=False, rewards=2,
         expected_risk=62, expected_confidence=0.88, expected_maintenance="low",
         expected_reasons=["lease ends within 90 days", "renewal offer not sent"],
         expected_action="Send renewal outreach and renewal offer", expected_cost=5,
         monthly_rent=1800, expected_lift=0.06,
         expected_retention_roi=(243, 5, 238), expected_maintenance_roi=(0, 0, 0)),
    dict(id="S03", name="Payment consistency declined near renewal", months_observed=10,
         lease_days_remaining=55, on_time=0.67, returned=1, delinquent=True, requests_90d=1,
         repeat=False, unresolved_days=0, offer_sent=True, signed=False, notice=False, rewards=1,
         expected_risk=78, expected_confidence=0.82, expected_maintenance="low",
         expected_reasons=["lease ends within 90 days", "payment consistency declined",
                           "delinquency indicator"],
         expected_action="Supportive check-in + renewal outreach; review reward eligibility", expected_cost=30,
         monthly_rent=1800, expected_lift=0.08,
         expected_retention_roi=(324, 30, 294), expected_maintenance_roi=(0, 0, 0)),
    dict(id="S04", name="Recurring HVAC issue", months_observed=14,
         lease_days_remaining=120, on_time=1.0, returned=0, delinquent=False, requests_90d=3,
         repeat=True, unresolved_days=7, offer_sent=False, signed=False, notice=False, rewards=2,
         expected_risk=35, expected_confidence=0.9, expected_maintenance="high",
         expected_reasons=["repeat HVAC issue", "multiple requests in 90 days", "unresolved issue"],
         expected_action="Escalate HVAC inspection and resident check-in", expected_cost=50,
         monthly_rent=2100, expected_lift=0,
         expected_retention_roi=(0, 0, 0), expected_maintenance_roi=(300, 50, 250),
         open_request_category="hvac"),
    dict(id="S05", name="Renewal already signed", months_observed=18,
         lease_days_remaining=25, on_time=0.92, returned=0, delinquent=False, requests_90d=1,
         repeat=False, unresolved_days=0, offer_sent=True, signed=True, notice=False, rewards=4,
         expected_risk=5, expected_confidence=0.96, expected_maintenance="low",
         expected_reasons=["renewal already signed"],
         expected_action="No retention action; confirm renewal transition", expected_cost=0,
         monthly_rent=1950, expected_lift=0,
         expected_retention_roi=(0, 0, 0), expected_maintenance_roi=(0, 0, 0)),
    dict(id="S06", name="Resident has given notice", months_observed=11,
         lease_days_remaining=45, on_time=0.9, returned=0, delinquent=False, requests_90d=0,
         repeat=False, unresolved_days=0, offer_sent=True, signed=False, notice=True, rewards=1,
         expected_risk=95, expected_confidence=0.95, expected_maintenance="low",
         expected_reasons=["notice given", "lease ends within 90 days"],
         expected_action="Flag for human review; do not auto-trigger retention action", expected_cost=0,
         monthly_rent=1750, expected_lift=0,
         expected_retention_roi=(0, 0, 0), expected_maintenance_roi=(0, 0, 0)),
    dict(id="S07", name="New resident with sparse history", months_observed=1,
         lease_days_remaining=280, on_time=1.0, returned=0, delinquent=False, requests_90d=0,
         repeat=False, unresolved_days=0, offer_sent=False, signed=False, notice=False, rewards=1,
         expected_risk=30, expected_confidence=0.42, expected_maintenance="low",
         expected_reasons=["limited history", "long lease runway"],
         expected_action="Insufficient history; monitor and collect more observations", expected_cost=0,
         monthly_rent=1650, expected_lift=0,
         expected_retention_roi=(0, 0, 0), expected_maintenance_roi=(0, 0, 0)),
    dict(id="S08", name="Open maintenance issue aging", months_observed=9,
         lease_days_remaining=180, on_time=0.96, returned=0, delinquent=False, requests_90d=2,
         repeat=False, unresolved_days=21, offer_sent=False, signed=False, notice=False, rewards=2,
         expected_risk=40, expected_confidence=0.78, expected_maintenance="medium",
         expected_reasons=["open issue aging", "multiple maintenance requests"],
         expected_action="Resolve open maintenance issue and follow up with resident", expected_cost=50,
         monthly_rent=2200, expected_lift=0,
         expected_retention_roi=(0, 0, 0), expected_maintenance_roi=(240, 50, 190)),
    dict(id="S09", name="Positive resident approaching renewal; reward candidate",
         months_observed=16, lease_days_remaining=85, on_time=1.0, returned=0, delinquent=False,
         requests_90d=0, repeat=False, unresolved_days=0, offer_sent=True, signed=False,
         notice=False, rewards=5, expected_risk=45, expected_confidence=0.9,
         expected_maintenance="low",
         expected_reasons=["lease ends within 90 days", "renewal not yet signed",
                           "strong payment consistency"],
         expected_action="Renewal check-in + illustrative $25 reward", expected_cost=30,
         monthly_rent=2000, expected_lift=0.05,
         expected_retention_roi=(212.5, 30, 182.5), expected_maintenance_roi=(0, 0, 0)),
    dict(id="S10", name="Mixed signals near lease end", months_observed=6,
         lease_days_remaining=35, on_time=0.8, returned=0, delinquent=False, requests_90d=0,
         repeat=False, unresolved_days=0, offer_sent=True, signed=False, notice=False, rewards=0,
         expected_risk=68, expected_confidence=0.6, expected_maintenance="low",
         expected_reasons=["lease ends soon", "mixed payment history",
                           "limited observation window"],
         expected_action="Human review + renewal outreach; do not overstate confidence", expected_cost=5,
         monthly_rent=1850, expected_lift=0.04,
         expected_retention_roi=(164, 5, 159), expected_maintenance_roi=(0, 0, 0)),
]


def _training_average(model: LinearModel, feature: str) -> float:
    return next(c.mean for c in model.columns if c.name == feature)


def lease_features(s: dict, model: LinearModel) -> dict:
    """A full renewal feature row for a scenario (see the module docstring for
    how fields the scenario leaves out are filled)."""
    overdue, overdue_days = offer_overdue(s["offer_sent"], s["lease_days_remaining"])
    return {
        "lease_id": f"scenario_{s['id']}", "resident_id": f"demo_{s['id']}", "as_of": None,
        "lease_days_remaining": s["lease_days_remaining"],
        "tenure_months": s["months_observed"],
        "prior_renewals": 0,
        "rent_to_market_ratio": 1.0,
        "months_observed": s["months_observed"],
        "on_time_payment_rate_6m": s["on_time"],
        "avg_days_late_6m": None,
        "partial_payment_count_6m": 0,
        "returned_payment_count_6m": s["returned"],
        "unpaid_at_cutoff_count": 0,
        "delinquency_flag": s["delinquent"],
        "earlier_late_rate_this_lease": (
            None if s["months_observed"] <= PAYMENT_WINDOW_DUE_DATES  # no earlier due dates
            else _training_average(model, "earlier_late_rate_this_lease")),  # not stated
        "maintenance_requests_90d": s["requests_90d"],
        "avg_days_to_complete": (_training_average(model, "avg_days_to_complete")
                                 if s["requests_90d"] else None),
        "open_request_count": 1 if s["unresolved_days"] else 0,
        "max_unresolved_days": s["unresolved_days"],
        "repeat_issue_flag": s["repeat"],
        "renewal_offer_sent": s["offer_sent"],
        "renewal_offer_overdue": overdue,
        "offer_overdue_days": overdue_days,
        "days_since_renewal_offer": None,  # not stated; the model uses its training average
        "offered_rent_increase_pct": None,  # not stated; the model uses its training average
        "renewal_signed": s["signed"],
        "notice_given": s["notice"],
        "reward_eligible_event_count_90d": s["rewards"],
        "historical_reward_amount_90d": REWARD_AMOUNT * s["rewards"],
    }


def open_requests(s: dict) -> list[tuple[dict, float]]:
    """The scenario's open request, if it has one. Only S04 names a category."""
    if not s["unresolved_days"]:
        return []
    request = {
        "request_id": f"scenario_{s['id']}", "unit_id": None, "resident_id": f"demo_{s['id']}",
        "as_of": None,
        "category": s.get("open_request_category", "unspecified"),
        "repeat_issue_flag": s["repeat"],
        "hvac_peak_season": False,  # scenarios have no dates
        "unit_requests_90d": s["requests_90d"] - 1,  # the other requests
        "same_category_requests_180d": 1 if s["repeat"] else 0,
        "unit_open_requests": 0,
        "unit_avg_days_to_complete": None,
        "unit_urgent_requests_365d": 0,
    }
    return [(request, float(s["unresolved_days"]))]


def score(s: dict, renewal_model: LinearModel,
          maintenance_model: Optional[LinearModel]) -> tuple[RenewalRisk, Optional[MaintenanceRisk]]:
    renewal = renewal_risk(renewal_model, lease_features(s, renewal_model))
    maintenance = None
    if maintenance_model is not None:
        maintenance = maintenance_risk(maintenance_model, open_requests(s), s["requests_90d"])
    return renewal, maintenance


def recommend(s: dict, renewal_model: LinearModel, renewal: RenewalRisk,
              maintenance: MaintenanceRisk) -> RecommendedAction:
    """The recommended action for a scenario, from its scores."""
    return recommend_action(lease_features(s, renewal_model), renewal, maintenance)


def value(s: dict, maintenance: MaintenanceRisk, action: RecommendedAction) -> ActionValue:
    """The expected owner value of a scenario's action, at the scenario's rent."""
    return value_action(action, lease_id=f"scenario_{s['id']}", resident_id=f"demo_{s['id']}",
                        monthly_rent=s["monthly_rent"],
                        maintenance_request_id=maintenance.request_id)
