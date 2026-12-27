"""Recommend a next-best action for a lease from its renewal and maintenance risk.

Decision support only. Every recommendation waits for a person to approve it
(QA-10): nothing here sends a message, grants a reward or writes to a lease, ledger
or rewards system.

Rules, in order. "Near the end" means 90 days or less before lease end.

  Known facts (no model)
    renewal signed        -> no retention action; confirm the renewal (QA-01, S05)
    notice given          -> flag for human review; trigger nothing (QA-02, S06)

  Near the end
    payment trouble       -> supportive check-in + renewal outreach (QA-05, S03)
    offer overdue         -> send the renewal offer (S02)
    low confidence        -> human review + renewal outreach, no reward (QA-03)
    likely to leave       -> human review + renewal outreach (S10)
    steady payer          -> renewal check-in + an illustrative reward (S09)
    otherwise             -> renewal check-in

  Far from the end, act only on facts: the score is a rough guide there
    payment trouble       -> supportive check-in (QA-05)
    under 6 months of payment history -> monitor and collect more (QA-03, S07)
    otherwise             -> routine check-in, no retention action (S01)

Offer overdue and payment trouble are facts, so they apply whatever the confidence.
A score with low confidence never earns a reward, and its recommendation carries a
caution.

  Maintenance, on top of any of the above
    high                  -> escalate the inspection of that issue (S04)
    medium                -> resolve the open issue and follow up (S08)

Payment trouble only ever leads to supportive outreach (QA-05). Every action comes
from the fixed list ACTIONS, and none of them is eviction, denial, a rent change, a
change of lease terms or a penalty.

Costs use KeyPath's illustrative assumptions (Assumptions sheet, roi_demo_v1): an
action that reaches out to the resident adds PROGRAM_COST, plus any reward; a
maintenance action costs MAINTENANCE_ACTION_COST. The value of an action (and so
its ROI) is not estimated here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Mapping, Optional

from training.conventions import (
    LIKELY_TO_LEAVE_RISK,
    LOW_CONFIDENCE,
    OFFER_EXPECTED_DAYS_BEFORE_END,
    PAYMENT_WINDOW_DUE_DATES,
    STEADY_PAYER_ON_TIME_RATE,
)

if TYPE_CHECKING:  # training.scoring imports this module
    from training.scoring import MaintenanceRisk, RenewalRisk

ASSUMPTION_SET_ID = "roi_demo_v1"
ILLUSTRATIVE_REWARD = 25.0  # KeyPath scenarios S03 and S09
PROGRAM_COST = 5.0  # added when an action reaches out to the resident
MAINTENANCE_ACTION_COST = 50.0

# code -> (text shown to staff, kind, reaches out to the resident, carries a reward).
# Text follows KeyPath's scenario sheet. "{issue}" is the maintenance category.
ACTIONS = {
    "confirm_renewal": ("No retention action; confirm renewal transition",
                        "retention", False, False),
    "review_notice": ("Flag for human review; do not auto-trigger retention action",
                      "retention", False, False),
    "monitor": ("Insufficient history; monitor and collect more observations",
                "retention", False, False),
    "routine_check_in": ("Routine check-in; no immediate retention action",
                         "retention", False, False),
    "send_renewal_offer": ("Send renewal outreach and renewal offer", "retention", True, False),
    "supportive_check_in_renewal": (
        "Supportive check-in + renewal outreach; review reward eligibility",
        "retention", True, True),
    "supportive_check_in": ("Supportive check-in; offer help with payment options",
                            "retention", True, False),
    "review_and_outreach": ("Human review + renewal outreach; do not overstate confidence",
                            "retention", True, False),
    "renewal_check_in_reward": (f"Renewal check-in + illustrative ${ILLUSTRATIVE_REWARD:.0f} reward",
                                "retention", True, True),
    "renewal_check_in": ("Renewal check-in", "retention", True, False),
    "escalate_maintenance": ("Escalate {issue} inspection and resident check-in",
                             "maintenance", False, False),
    "resolve_maintenance": ("Resolve open maintenance issue and follow up with resident",
                            "maintenance", False, False),
}

# Retention actions that ask nothing of anyone. A maintenance action replaces them.
NO_RETENTION_ACTION = {"routine_check_in", "monitor"}

ISSUE_NAMES = {"hvac": "HVAC"}  # other categories are shown as they are


@dataclass(frozen=True)
class Step:
    code: str  # a key of ACTIONS
    text: str
    kind: str  # retention or maintenance; their values are kept apart for ROI
    reward: float
    cost: float  # reward + program cost, or the maintenance action cost
    why: list[str]


@dataclass(frozen=True)
class RecommendedAction:
    action: str  # the main step's code
    text: str  # all steps, as staff see them
    steps: list[Step]
    rationale: list[str]
    intervention_cost: float
    assumption_set_id: str = ASSUMPTION_SET_ID
    needs_human_approval: bool = True  # always (QA-10)
    status: str = "pending_review"
    caution: Optional[str] = None  # set when the score is too uncertain to act on alone


def _step(code: str, why: list[str], issue: Optional[str] = None) -> Step:
    text, kind, outreach, rewarded = ACTIONS[code]
    if kind == "maintenance":
        cost = MAINTENANCE_ACTION_COST
        text = text.format(issue=ISSUE_NAMES.get(issue, issue) if issue and issue != "other"
                           else "maintenance")
    else:
        cost = (ILLUSTRATIVE_REWARD if rewarded else 0.0) + (PROGRAM_COST if outreach else 0.0)
    return Step(code, text, kind, ILLUSTRATIVE_REWARD if rewarded else 0.0, cost, list(why))


def payment_trouble(features: Mapping) -> bool:
    """Rent not paid in full or returned: a reason for supportive outreach only (QA-05)."""
    return bool(features["delinquency_flag"] or features["unpaid_at_cutoff_count"]
                or features["returned_payment_count_6m"] or features["partial_payment_count_6m"])


def is_low_confidence(renewal: RenewalRisk) -> bool:
    return renewal.basis == "model" and (renewal.confidence is None
                                         or renewal.confidence < LOW_CONFIDENCE)


def retention_code(features: Mapping, renewal: RenewalRisk) -> str:
    """The retention rule that applies, in the order of the module docstring."""
    if renewal.basis == "fact":
        return "confirm_renewal" if features["renewal_signed"] else "review_notice"
    trouble = payment_trouble(features)
    if features["lease_days_remaining"] > OFFER_EXPECTED_DAYS_BEFORE_END:  # far from the end
        if trouble:
            return "supportive_check_in"
        if features["months_observed"] < PAYMENT_WINDOW_DUE_DATES:
            return "monitor"
        return "routine_check_in"
    if trouble:  # first, so a resident behind on rent always gets the supportive version
        return "supportive_check_in_renewal"
    if features["renewal_offer_overdue"]:
        return "send_renewal_offer"
    if is_low_confidence(renewal) or renewal.risk >= LIKELY_TO_LEAVE_RISK:
        return "review_and_outreach"
    on_time = features["on_time_payment_rate_6m"]
    if on_time is not None and on_time >= STEADY_PAYER_ON_TIME_RATE:
        return "renewal_check_in_reward"
    return "renewal_check_in"


def recommend_action(features: Mapping, renewal: RenewalRisk,
                     maintenance: MaintenanceRisk) -> RecommendedAction:
    """One recommendation for a lease, for a person to approve or reject."""
    caution = None
    if is_low_confidence(renewal):
        caution = ("Confidence is low" + (f" ({renewal.confidence:.2f})" if renewal.confidence
                                          is not None else "") +
                   ": treat the risk score as a rough guide and do not offer rewards on it.")
    retention = _step(retention_code(features, renewal), renewal.reasons)
    steps = [retention]
    if maintenance.level in ("high", "medium"):
        code = "escalate_maintenance" if maintenance.level == "high" else "resolve_maintenance"
        fix = _step(code, maintenance.reasons, maintenance.issue)
        steps = [fix] if retention.code in NO_RETENTION_ACTION else [retention, fix]
    rationale = list(dict.fromkeys(why for step in steps for why in step.why))
    return RecommendedAction(
        action=steps[0].code,
        text=" + ".join(step.text for step in steps),
        steps=steps,
        rationale=rationale,
        intervention_cost=sum(step.cost for step in steps),
        caution=caution,
    )
