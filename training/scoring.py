"""Turn model output into KeyPath's renewal-risk and maintenance-risk outputs.

Decision support only: nothing here writes to a lease, ledger or rewards system.

Renewal risk (0-100)
  * Known facts come first (QA-01, QA-02). A signed renewal gives SIGNED_RISK and a
    notice gives NOTICE_RISK, both with basis "fact", so a prediction is never shown
    as if it discovered the outcome.
  * Otherwise: the renewal model's probability of non-renewal, times 100.
  * Reasons are the inputs that moved this lease's score most, in plain words.

Confidence (0-1, QA-03, QA-09): how far the score can be trusted, not how high it is.
  * A known fact: SIGNED_CONFIDENCE or NOTICE_CONFIDENCE.
  * A model score: stage reliability times history.
      - Stage reliability is measured. In cross-validation at training, how much better
        than a coin flip the model told leavers from stayers at this many days before
        lease end: 2 * AUC - 1, so 0 is guessing and 1 is always right. Far from the
        end it is low (about 0.3 at 270 days), close to it high (about 0.8 at 45).
      - History is a deliberate caution for residents with little payment history.
        The payment inputs average the last six due dates; an average over n of them
        is sqrt(n / 6) as precise, so one month of history keeps 41% of the confidence.
  * None when the model was trained without cross-validation, so it has no measurement.

Maintenance risk (low / medium / high, QA-04)
  * For each open request, the urgency model says how urgent it probably is, and so
    how many days it should take to fix (EXPECTED_FIX_DAYS, weighted by probability).
  * medium: a request has been open longer than that.
  * high: that request is also a repeat issue or probably high/emergency.
  * issue: the category of the request behind the level (KeyPath's "issue class").
  * request_id: that request, so its value is counted once (training/action_roi.py).
"""

import math
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Iterable, Mapping, Optional, Sequence

from app.roi import AssumptionSet
from app.schemas.models import Event, Lease, Unit
from training.action_roi import ActionValue, value_action
from training.actions import recommend_action
from training.conventions import EXPECTED_FIX_DAYS, PAYMENT_WINDOW_DUE_DATES
from training.features import build_features
from training.linear_model import LinearModel
from training.maintenance_features import URGENT, build_request_features

SIGNED_RISK = 5  # KeyPath scenario S05
NOTICE_RISK = 95  # KeyPath scenario S06
SIGNED_CONFIDENCE = 0.96  # KeyPath scenario S05
NOTICE_CONFIDENCE = 0.95  # KeyPath scenario S06
REASON_MIN_PUSH = 0.1  # inputs that move the score less than this are not reasons
MAX_REASONS = 4
MAINTENANCE_LEVELS = ("low", "medium", "high")

# Inputs that together describe where the lease is in the renewal process. Their
# weights only make sense together, so they are explained as one stage (see
# stage_reasons) rather than one by one.
STAGE_FEATURES = ("lease_days_remaining", "renewal_offer_sent", "renewal_offer_overdue",
                  "offer_overdue_days", "days_since_renewal_offer")

# feature -> (text when its value is above the training average, text when below).
# The text describes the resident's situation; the model's push decides whether it
# is worth mentioning. None: not worth saying.
RENEWAL_REASON_TEXT = {
    "on_time_payment_rate_6m": ("consistent payments", "payment consistency declined"),
    "avg_days_late_6m": ("payments arriving late", None),
    "returned_payment_count_6m": ("returned payment", None),
    "partial_payment_count_6m": ("partial payments", None),
    "unpaid_at_cutoff_count": ("rent currently unpaid", None),
    "delinquency_flag": ("delinquency indicator", None),
    "earlier_late_rate_this_lease": ("late payments earlier in the lease", None),
    "offered_rent_increase_pct": ("rent increase above typical", None),
    "rent_to_market_ratio": ("rent above market", "rent below market"),
    "maintenance_requests_90d": ("multiple maintenance requests", None),
    "avg_days_to_complete": ("slow maintenance resolution", "fast maintenance resolution"),
    "open_request_count": ("unresolved maintenance issue", None),
    "max_unresolved_days": ("unresolved maintenance issue", None),
    "repeat_issue_flag": ("repeat maintenance issue", None),
    "reward_eligible_event_count_90d": ("strong reward program engagement", None),
    "tenure_months": ("long tenure", "limited history"),
}


@dataclass(frozen=True)
class RenewalRisk:
    risk: int  # 0-100
    confidence: Optional[float]  # 0-1, how far the risk can be trusted (see the module docstring)
    basis: str  # "model" or "fact"
    probability: Optional[float]  # model probability of non-renewal; None for a fact
    reasons: list[str]


@dataclass(frozen=True)
class MaintenanceRisk:
    level: str  # low / medium / high
    reasons: list[str]
    issue: Optional[str] = None  # category of the request behind the level; None when low
    request_id: Optional[str] = None  # the request behind the level; None when low


def stage_reasons(features: Mapping) -> list[str]:
    """Where the lease is in the renewal process, in KeyPath's words."""
    days = features["lease_days_remaining"]
    if days > 120:
        return ["long lease runway"]
    if days > 90:
        return []
    if features["renewal_offer_overdue"]:
        return ["lease ends within 90 days", "renewal offer not sent"]
    return ["lease ends within 90 days", "renewal not yet signed"]


def driver_reasons(model: LinearModel, features: Mapping,
                   min_push: float = REASON_MIN_PUSH) -> list[str]:
    """The other inputs that moved this score most, described by their value."""
    main = {c.name: c for c in model.columns}
    reasons = []
    for feature, push in model.feature_contributions(features):
        if (abs(push) < min_push or feature in STAGE_FEATURES
                or features.get(feature) is None or feature not in main):
            continue
        c = main[feature]
        high, low = RENEWAL_REASON_TEXT.get(feature, (None, None))
        value = c.raw(features)
        text = high if value > c.mean else low if value < c.mean else None
        if text and text not in reasons:
            reasons.append(text)
    return reasons


def renewal_reasons(model: LinearModel, features: Mapping) -> list[str]:
    reasons = stage_reasons(features) + driver_reasons(model, features)
    if not reasons:
        # A score always comes with a reason (QA-09). When nothing clears the bar,
        # give the strongest input, however small its push.
        reasons = driver_reasons(model, features, min_push=0.0)[:1] or ["no unusual risk signals"]
    return reasons[:MAX_REASONS]


def stage_reliability(model: LinearModel, days_remaining: float) -> Optional[float]:
    """2 * AUC - 1 at this many days before lease end, from the model's cross-validation.

    Between two prediction points the AUC is interpolated; beyond the first or last one
    it is that point's. None when the model has no cross-validation by days remaining.
    """
    measured = sorted((int(d), m["auc"]) for d, m in
                      model.metrics.get("by_days_remaining", {}).items())
    if not measured:
        return None
    if days_remaining <= measured[0][0]:
        auc = measured[0][1]
    elif days_remaining >= measured[-1][0]:
        auc = measured[-1][1]
    else:
        (d0, a0), (d1, a1) = next((lo, hi) for lo, hi in zip(measured, measured[1:])
                                  if lo[0] <= days_remaining <= hi[0])
        auc = a0 + (a1 - a0) * (days_remaining - d0) / (d1 - d0)
    return max(0.0, 2 * auc - 1)


def history_factor(months_observed: int) -> float:
    """sqrt(n / 6) for n judged due dates, up to the six the payment inputs average."""
    return math.sqrt(min(max(months_observed, 0), PAYMENT_WINDOW_DUE_DATES) / PAYMENT_WINDOW_DUE_DATES)


def model_confidence(model: LinearModel, features: Mapping) -> Optional[float]:
    reliability = stage_reliability(model, features["lease_days_remaining"])
    if reliability is None:
        return None
    return round(reliability * history_factor(features["months_observed"]), 2)


def renewal_risk(model: LinearModel, features: Mapping) -> RenewalRisk:
    if features["renewal_signed"]:
        return RenewalRisk(risk=SIGNED_RISK, confidence=SIGNED_CONFIDENCE, basis="fact",
                           probability=None, reasons=["renewal already signed"])
    if features["notice_given"]:
        timing = ["lease ends within 90 days"] if features["lease_days_remaining"] <= 90 else []
        return RenewalRisk(risk=NOTICE_RISK, confidence=NOTICE_CONFIDENCE, basis="fact",
                           probability=None, reasons=["notice given", *timing])
    p = model.predict_proba(features)[1]
    return RenewalRisk(risk=round(100 * p), confidence=model_confidence(model, features),
                       basis="model", probability=round(p, 4),
                       reasons=renewal_reasons(model, features))


def expected_fix_days(model: LinearModel, request: Mapping) -> float:
    probs = model.predict_proba(request)
    return sum(p * EXPECTED_FIX_DAYS[urgency] for urgency, p in probs.items())


def maintenance_risk(model: LinearModel, open_requests: Sequence[tuple[Mapping, float]],
                     requests_90d: int = 0) -> MaintenanceRisk:
    """`open_requests` holds (request features at opening, days open so far)."""
    level, reasons, issue, request_id, worst = 0, [], None, None, (0, 0.0)
    for request, days_open in open_requests:
        probs = model.predict_proba(request)
        expected = sum(p * EXPECTED_FIX_DAYS[u] for u, p in probs.items())
        if days_open <= expected:
            continue
        name = "HVAC" if request["category"] == "hvac" else request["category"]
        likely_urgent = sum(probs[u] for u in URGENT) >= 0.5
        if request["repeat_issue_flag"]:
            reasons.append(f"repeat {name} issue")
        if likely_urgent:
            reasons.append(f"likely urgent {name} issue")
        reasons.append("open issue aging" if days_open > 2 * expected else "unresolved issue")
        this = 2 if request["repeat_issue_flag"] or likely_urgent else 1
        if (this, days_open / expected) > worst:  # the most serious, then the most overdue
            worst, issue = (this, days_open / expected), request["category"]
            request_id = request["request_id"]
        level = max(level, this)
    if level and requests_90d >= 2:
        reasons.append("multiple requests in 90 days")
    return MaintenanceRisk(MAINTENANCE_LEVELS[level], list(dict.fromkeys(reasons)), issue,
                           request_id)


def open_requests_at(events: Iterable[Event], unit_id: str,
                     as_of: datetime) -> list[tuple[dict, float]]:
    """Requests on the unit opened before `as_of` and not completed by then."""
    events = [e for e in events if e.unit_id == unit_id and e.event_timestamp < as_of]
    done = {e.payload["request_id"] for e in events if e.event_type == "maintenance_completed"}
    return [(asdict(build_request_features(e, events)),
             (as_of - e.event_timestamp).total_seconds() / 86400)
            for e in events
            if e.event_type == "maintenance_requested" and e.payload["request_id"] not in done]


def score_lease(renewal_model: LinearModel, maintenance_model: LinearModel, lease: Lease,
                unit: Unit, events: Sequence[Event], as_of: datetime,
                assumptions: Optional[AssumptionSet] = None) -> dict:
    """Renewal risk, maintenance risk, a recommended action and its expected owner
    value (app/roi/; `assumptions` defaults to roi_demo_v1) for one lease on any date,
    from the events visible then. The action waits for human approval."""
    features = asdict(build_features(lease, unit, events, as_of))
    renewal = renewal_risk(renewal_model, features)
    maintenance = maintenance_risk(maintenance_model,
                                   open_requests_at(events, unit.unit_id, as_of),
                                   features["maintenance_requests_90d"])
    action = recommend_action(features, renewal, maintenance)
    roi: ActionValue = value_action(
        action, lease_id=lease.lease_id, resident_id=lease.resident_id,
        property_id=unit.property_id, monthly_rent=lease.monthly_rent,
        maintenance_request_id=maintenance.request_id, assumptions=assumptions)
    return {"renewal": renewal, "maintenance": maintenance, "action": action, "roi": roi}
