"""Versioned economic assumptions for owner ROI attribution.

An assumption set is a JSON file in `assumption_sets/`, named by its id. Every value
is an assumption, not a measured fact, and every ROI output names the set it used
and lists each value with where it came from.

Values specific to one recommended action (its intervention lift, its reward, and for
maintenance the costs it is meant to avoid) live in `action_assumptions`, keyed by the
action's code: {"send_renewal_offer": {"intervention_lift": "0.06", ...}}. They are part
of the versioned set, so changing one means publishing a new set id.

A property can override any value (KeyPath ROI guide, section 6 rule 5) through
`property_overrides`: {"prop_001": {"turn_cost": "1800"}}. A property override wins over
an action's value, which wins over the set's default.
"""

import json
from decimal import Decimal
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

ASSUMPTION_SET_DIR = Path(__file__).parent / "assumption_sets"
DEFAULT_ASSUMPTION_SET_ID = "roi_demo_v1"

# Every overridable value, with its unit (shown next to it in the lineage).
UNITS = {
    "monthly_rent": "USD/month",
    "vacancy_days": "days",
    "day_count_days": "days/month",
    "turn_cost": "USD",
    "leasing_cost": "USD",
    "other_turnover_costs": "USD",
    "retention_incentive": "USD",
    "incremental_program_cost": "USD",
    "intervention_lift": "probability 0-1",
    "escalation_prevention_probability": "probability 0-1",
    "maintenance_intervention_cost": "USD",
}
# Values that only make sense for one action, so the set has no default for them: the
# expected cost of a maintenance issue if it escalates, and if it is addressed promptly.
ACTION_ONLY_UNITS = {
    "cost_if_escalated": "USD",
    "cost_if_prompt": "USD",
}
ALL_UNITS = {**UNITS, **ACTION_ONLY_UNITS}
PROBABILITIES = ("intervention_lift", "escalation_prevention_probability")


def check_value(name: str, value: Decimal) -> Decimal:
    if name not in ALL_UNITS:
        raise ValueError(f"unknown assumption {name!r}")
    if value < 0:
        raise ValueError(f"{name} must not be negative, got {value}")
    if name in PROBABILITIES and value > 1:
        raise ValueError(f"{name} is a probability (0-1), got {value}")
    if name == "day_count_days" and value == 0:
        raise ValueError("day_count_days must be positive")
    return value


class AssumptionSet(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    assumption_set_id: str
    status: str
    description: str
    monthly_rent: Decimal  # used only when the lease's own rent is not given
    vacancy_days: Decimal
    day_count_days: Decimal
    turn_cost: Decimal
    leasing_cost: Decimal
    other_turnover_costs: Decimal
    retention_incentive: Decimal
    incremental_program_cost: Decimal
    intervention_lift: Decimal
    escalation_prevention_probability: Decimal
    maintenance_intervention_cost: Decimal
    action_assumptions: dict[str, dict[str, Decimal]] = {}
    property_overrides: dict[str, dict[str, Decimal]] = {}

    @model_validator(mode="after")
    def _check(self) -> "AssumptionSet":
        for name in UNITS:
            check_value(name, getattr(self, name))
        for group in (self.action_assumptions, self.property_overrides):
            for values in group.values():
                for name, value in values.items():
                    check_value(name, value)
        return self

    @field_validator("assumption_set_id")
    @classmethod
    def _id(cls, v: str) -> str:
        if not v:
            raise ValueError("assumption_set_id is required")
        return v

    def value(self, name: str, property_id: Optional[str] = None,
              action_code: Optional[str] = None) -> tuple[Decimal, str]:
        """The value to use for one property and action, and where it came from:
        a property override, then the action's value, then the set's default."""
        if name not in ALL_UNITS:
            raise ValueError(f"unknown assumption {name!r}")
        override = self.property_overrides.get(property_id or "", {})
        if name in override:
            return override[name], "property_override"
        action = self.action_assumptions.get(action_code or "", {})
        if name in action:
            return action[name], "action_assumption"
        if name in UNITS:
            return getattr(self, name), "assumption_set"
        raise ValueError(f"{self.assumption_set_id} has no {name} for action {action_code!r}")

    def defines(self, action_code: str, *names: str) -> bool:
        """Whether the set gives this action its own value for every one of `names`."""
        values = self.action_assumptions.get(action_code, {})
        return all(n in values for n in names)


def load_assumption_set(assumption_set_id: str = DEFAULT_ASSUMPTION_SET_ID,
                        directory: Path = ASSUMPTION_SET_DIR) -> AssumptionSet:
    path = directory / f"{assumption_set_id}.json"
    if not path.is_file():
        raise FileNotFoundError(f"no assumption set {assumption_set_id!r} in {directory}")
    s = AssumptionSet.model_validate(json.loads(path.read_text()))
    if s.assumption_set_id != assumption_set_id:
        raise ValueError(f"{path.name} declares id {s.assumption_set_id!r}")
    return s
