"""Value a recommended action (training/actions.py) with the owner ROI module (app/roi/).

The ROI module owns the formulas, the assumption set and the lineage. This module
holds no numbers: it hands the module each step with its action code, and the
assumption set supplies that action's values from `action_assumptions`. Each value is
labelled "action_assumption" in the lineage, under the set's id, so changing one
means publishing a new assumption set, and a property override applies to it.

Retention, one result per lease (avoided cost "turnover:<lease_id>"):
  * An action that reaches out to the resident is valued with its own lift and reward
    from the set (in roi_demo_v1: $25 for a rewarded action, KeyPath S03 and S09, else
    $0; the set's default incentive of $50 is never used for a recommended action).
  * An action that reaches no one (confirm renewal, review notice, monitor, routine
    check-in) is "no action modeled": the turnover cost is shown, value and cost are
    0 and there is no ROI multiple (QA-07).

Maintenance, when the recommendation has a maintenance step (avoided cost
"escalation:<request_id>", the request behind the maintenance risk): the set gives
the action's cost if escalated, cost if addressed promptly and chance of preventing
escalation (in roi_demo_v1: $1,200 at 25% for a high-risk repeat issue, S04; $800 at
30% for a medium-risk aging issue, S08).

A set must price every action it is used for: an action missing its values raises an
error instead of falling back to the set's general defaults. The program cost ($5)
and maintenance cost ($50) come from the set too; with roi_demo_v1 they equal the
costs the recommendation shows (a test checks this).

Valuing an action changes nothing: it still waits for a person to approve it (QA-10).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from typing import Optional, Union

from app.roi import (
    AssumptionSet,
    MaintenanceAction,
    MaintenanceValue,
    RetentionAction,
    RetentionValue,
    load_assumption_set,
    maintenance_value,
    retention_value,
)
from training.actions import ACTIONS, RecommendedAction, Step

# What a set must give each kind of action, so that nothing falls back to a default.
RETENTION_VALUES = ("intervention_lift", "retention_incentive")
MAINTENANCE_VALUES = ("cost_if_escalated", "cost_if_prompt",
                      "escalation_prevention_probability")


@dataclass(frozen=True)
class ActionValue:
    """A recommendation's expected owner value, retention and maintenance kept apart."""
    retention: RetentionValue
    maintenance: Optional[MaintenanceValue]

    @property
    def results(self) -> list[Union[RetentionValue, MaintenanceValue]]:
        """For app.roi.aggregate, which counts each avoided cost once (QA-08)."""
        return [self.retention] + ([self.maintenance] if self.maintenance else [])


@lru_cache(maxsize=1)
def default_assumptions() -> AssumptionSet:
    return load_assumption_set()


def required_values(code: str) -> tuple[str, ...]:
    """The values a set must give this action; none for one that reaches no one."""
    _, kind, outreach, _ = ACTIONS[code]
    if kind == "maintenance":
        return MAINTENANCE_VALUES
    return RETENTION_VALUES if outreach else ()


def _check_priced(code: str, a: AssumptionSet) -> None:
    names = required_values(code)
    if not a.defines(code, *names):
        missing = [n for n in names if not a.defines(code, n)]
        raise ValueError(f"assumption set {a.assumption_set_id} has no {', '.join(missing)} "
                         f"for action {code!r}")


def retention_action(step: Optional[Step]) -> Optional[RetentionAction]:
    """What the ROI module values for a retention step; None if it reaches no one."""
    if step is None or not ACTIONS[step.code][2]:
        return None
    return RetentionAction(action=step.text, code=step.code)


def value_action(action: RecommendedAction, *, lease_id: str, monthly_rent: Decimal,
                 maintenance_request_id: Optional[str] = None,
                 resident_id: Optional[str] = None, property_id: Optional[str] = None,
                 assumptions: Optional[AssumptionSet] = None) -> ActionValue:
    """Value each step of one lease's recommendation with the ROI module."""
    a = assumptions or default_assumptions()
    steps = {s.kind: s for s in action.steps}
    for step in steps.values():
        _check_priced(step.code, a)
    retention = retention_value(lease_id=lease_id, resident_id=resident_id,
                                property_id=property_id, monthly_rent=Decimal(str(monthly_rent)),
                                action=retention_action(steps.get("retention")), assumptions=a)
    maintenance = None
    if "maintenance" in steps:
        if maintenance_request_id is None:
            raise ValueError("a maintenance step needs the id of the request it acts on")
        step = steps["maintenance"]
        maintenance = maintenance_value(
            request_id=maintenance_request_id, resident_id=resident_id, property_id=property_id,
            action=MaintenanceAction(action=step.text, code=step.code), assumptions=a)
    return ActionValue(retention, maintenance)
