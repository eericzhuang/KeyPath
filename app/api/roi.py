"""The ROI calculator and the assumption sets: POST /roi/*, GET /assumption-sets.

The calculator is the what-if behind the demo's sliders. It runs the owner ROI module
(app/roi/, docs/roi.md) on values the caller sends, so it needs no lease data and no
trained models.

  * An action can be named by its code (send_renewal_offer, escalate_maintenance, ...):
    it then gets that action's values from the assumption set, as a recommendation
    would. Values sent with the action (lift, reward, ...) are used in their place.
  * `overrides` changes any other assumption, for example turn_cost or vacancy_days.
  * Every value sent is labelled in the result's `assumptionsUsed`: "action" for one sent
    with the action, "lease" for the rent, "request" for a maintenance cost estimate,
    and "what_if" for an override. The result keeps the set's id, so a changed number is
    never presented as the set's own.
"""

from decimal import Decimal
from typing import Optional

from pydantic import Field, field_validator, model_validator

from app.api.engine import pick_assumption_set
from app.api.schemas import APIModel
from app.roi import (AssumptionSet, MaintenanceAction, MaintenanceValue, RetentionAction,
                     RetentionValue, maintenance_value, retention_value)
from app.roi.assumptions import ALL_UNITS, UNITS, check_value
from app.schemas.models import Money
from training.actions import ACTIONS

WHAT_IF_ID = "what-if"


class UnknownAction(LookupError):
    pass


def _label(code: Optional[str], label: Optional[str]) -> str:
    if label:
        return label
    if code in ACTIONS:
        return ACTIONS[code][0].replace("{issue}", "maintenance")
    return code or "what-if action"


def _check_code(code: Optional[str], kind: str, a: AssumptionSet) -> None:
    """A code must be one of the set's priced actions of this kind, so it never falls
    back silently to the set's general defaults."""
    if code is None:
        return
    priced = sorted(c for c in a.action_assumptions if ACTIONS.get(c, ("", ""))[1] == kind)
    if code not in priced:
        raise UnknownAction(f"{a.assumption_set_id} has no {kind} action {code!r}; "
                            f"priced {kind} actions: {priced}")


def _check_overrides(overrides: dict[str, Decimal]) -> dict[str, Decimal]:
    for name, value in overrides.items():
        check_value(name, value)  # unknown names and values out of range are errors
    return overrides


# ---- requests ----------------------------------------------------------------------

class _WhatIf(APIModel):
    assumption_set_id: Optional[str] = Field(None, description="Defaults to roi_demo_v1.")
    property_id: Optional[str] = Field(
        None, description="Applies that property's overrides in the set, if it has any.")
    overrides: dict[str, Decimal] = Field(
        default_factory=dict,
        description="Assumptions to change, by name (turn_cost, vacancy_days, ...). "
                    "Labelled what_if in the result.")

    @field_validator("overrides")
    @classmethod
    def _overrides(cls, v: dict[str, Decimal]) -> dict[str, Decimal]:
        return _check_overrides(v)


class RetentionActionIn(APIModel):
    code: Optional[str] = Field(None, description="An action code; its values come from the set")
    label: Optional[str] = None
    lift: Optional[Decimal] = Field(None, ge=0, le=1, description="0-1; in place of the set's")
    incentive: Optional[Decimal] = Field(None, ge=0, description="USD; in place of the set's")

    @model_validator(mode="after")
    def _something(self) -> "RetentionActionIn":
        if self.code is None and (self.lift is None or self.incentive is None):
            raise ValueError("an action without a code needs both lift and incentive")
        return self


class MaintenanceActionIn(APIModel):
    code: Optional[str] = Field(None, description="An action code; its values come from the set")
    label: Optional[str] = None
    prevention_probability: Optional[Decimal] = Field(None, ge=0, le=1)
    intervention_cost: Optional[Decimal] = Field(None, ge=0)


class RetentionWhatIf(_WhatIf):
    lease_id: str = WHAT_IF_ID
    monthly_rent: Optional[Decimal] = Field(
        None, ge=0, description="The lease's rent; without it the set's illustrative rent")
    action: Optional[RetentionActionIn] = Field(
        None, description="Null: no action modeled (the turnover cost alone)")


class MaintenanceWhatIf(_WhatIf):
    request_id: str = WHAT_IF_ID
    cost_if_escalated: Optional[Decimal] = Field(
        None, ge=0, description="USD; without it, the action's value in the set")
    cost_if_prompt: Optional[Decimal] = Field(None, ge=0)
    action: Optional[MaintenanceActionIn] = None


# ---- calculations ------------------------------------------------------------------

def calculate_retention(sets: dict[str, AssumptionSet], req: RetentionWhatIf) -> RetentionValue:
    a = pick_assumption_set(sets, req.assumption_set_id)
    action = None
    if req.action:
        _check_code(req.action.code, "retention", a)
        action = RetentionAction(action=_label(req.action.code, req.action.label),
                                 code=req.action.code, lift=req.action.lift,
                                 incentive=req.action.incentive)
    return retention_value(lease_id=req.lease_id, property_id=req.property_id,
                           monthly_rent=req.monthly_rent, action=action, assumptions=a,
                           overrides=req.overrides)


def calculate_maintenance(sets: dict[str, AssumptionSet],
                          req: MaintenanceWhatIf) -> MaintenanceValue:
    a = pick_assumption_set(sets, req.assumption_set_id)
    code = req.action.code if req.action else None
    for name in ("cost_if_escalated", "cost_if_prompt"):
        if getattr(req, name) is None and name not in req.overrides and code is None:
            raise ValueError(f"send {name}, or an action code whose values include it")
    action = None
    if req.action:
        _check_code(req.action.code, "maintenance", a)
        action = MaintenanceAction(action=_label(req.action.code, req.action.label),
                                   code=req.action.code,
                                   prevention_probability=req.action.prevention_probability,
                                   intervention_cost=req.action.intervention_cost)
    return maintenance_value(request_id=req.request_id, property_id=req.property_id,
                             cost_if_escalated=req.cost_if_escalated,
                             cost_if_prompt=req.cost_if_prompt, action=action, assumptions=a,
                             overrides=req.overrides)


# ---- assumption sets ---------------------------------------------------------------

class AssumptionValue(APIModel):
    name: str
    value: Money
    unit: str


class AssumptionSetSummary(APIModel):
    assumption_set_id: str
    status: str
    description: str


class AssumptionSetDetail(AssumptionSetSummary):
    values: list[AssumptionValue] = Field(description="The set's defaults")
    action_assumptions: dict[str, list[AssumptionValue]] = Field(
        description="Each priced action's own values, by action code")
    property_overrides: dict[str, list[AssumptionValue]]
    action_labels: dict[str, str] = Field(description="What staff see for each action code")


def _values(values: dict[str, Decimal]) -> list[AssumptionValue]:
    return [AssumptionValue(name=n, value=v, unit=ALL_UNITS[n]) for n, v in values.items()]


def summary(a: AssumptionSet) -> AssumptionSetSummary:
    return AssumptionSetSummary(assumption_set_id=a.assumption_set_id, status=a.status,
                                description=a.description)


def detail(a: AssumptionSet) -> AssumptionSetDetail:
    return AssumptionSetDetail(
        **summary(a).model_dump(),
        values=_values({n: getattr(a, n) for n in UNITS}),
        action_assumptions={c: _values(v) for c, v in a.action_assumptions.items()},
        property_overrides={p: _values(v) for p, v in a.property_overrides.items()},
        action_labels={c: _label(c, None) for c in a.action_assumptions},
    )
