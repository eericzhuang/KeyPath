"""Deterministic owner ROI attribution (formula version roi_formula_v1).

Source: KeyPath Owner ROI Assumptions & Formula Guide (Oct 2026), sections 1-7, and
the ROI columns of the Synthetic Scenarios workbook.

Models may estimate risk; they never produce a dollar figure here. Every number comes
from a documented formula applied to a versioned assumption set, and every result
carries its lineage: each assumption with its source, and each step with its formula
and the numbers substituted into it.

Rules this module keeps:
  * Renewal risk is not intervention lift. Lift is the estimated change an action
    causes; it is an assumption (default 8%), never a model score.
  * Negative net values are returned as they are, never hidden.
  * A ROI multiple is null when the intervention cost is 0 (QA-07), with a note.
  * Retention value and maintenance value stay separate (section 5) and are totalled
    separately before any combined total (section 6).
  * One avoided cost is counted once: alternative actions for the same lease or the
    same maintenance request are shown, not summed (QA-08).
  * Nothing here triggers a reward, payment, lease action or ledger entry.

Rounding: each money step is rounded to the cent (half up) before the next step uses
it, so every displayed number can be recomputed from the displayed numbers above it.
ROI multiples are rounded to 0.01.
"""

from decimal import ROUND_HALF_UP, Decimal
from typing import Literal, Mapping, Optional, Sequence, Union

from pydantic import BaseModel, ConfigDict, field_validator
from pydantic.alias_generators import to_camel

from app.roi.assumptions import ALL_UNITS, AssumptionSet, check_value
from app.schemas.models import Money as Number  # exact Decimal in Python, a number in JSON

FORMULA_VERSION = "roi_formula_v1"
CENT = Decimal("0.01")
ZERO = Decimal("0")
NO_ACTION = "no action"


def _round(x: Decimal) -> Decimal:
    return x.quantize(CENT, rounding=ROUND_HALF_UP)


def _n(x: Decimal) -> str:
    """A number as written in a lineage line: 30, 0.08, 1800.00."""
    whole = x.to_integral_value()
    return format(whole if x == whole else x, "f")


class _Model(BaseModel):
    # snake_case in Python, camelCase in JSON (expectedNetOwnerValue, roiMultiple, ...).
    model_config = ConfigDict(frozen=True, alias_generator=to_camel, populate_by_name=True,
                              serialize_by_alias=True)


# ---- inputs -----------------------------------------------------------------------

class _Action(_Model):
    model_config = ConfigDict(extra="forbid")

    action: str  # label shown in results
    # Key into the assumption set's action_assumptions; None for an ad hoc action.
    code: Optional[str] = None

    @field_validator("action")
    @classmethod
    def _label(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("action needs a label")
        return v


class RetentionAction(_Action):
    """A retention action to value. Values left out come from the assumption set."""

    incentive: Optional[Decimal] = None  # reward/incentive cost, USD
    lift: Optional[Decimal] = None  # incremental probability the action prevents turnover

    @field_validator("incentive", "lift")
    @classmethod
    def _range(cls, v: Optional[Decimal], info) -> Optional[Decimal]:
        if v is not None:
            if v < 0:
                raise ValueError(f"{info.field_name} must not be negative")
            if info.field_name == "lift" and v > 1:
                raise ValueError("lift is a probability (0-1)")
        return v


class MaintenanceAction(_Action):
    """A maintenance intervention to value. Values left out come from the assumption set."""

    prevention_probability: Optional[Decimal] = None  # probability it prevents escalation
    intervention_cost: Optional[Decimal] = None  # incremental cost of acting, USD

    @field_validator("prevention_probability", "intervention_cost")
    @classmethod
    def _range(cls, v: Optional[Decimal], info) -> Optional[Decimal]:
        if v is not None:
            if v < 0:
                raise ValueError(f"{info.field_name} must not be negative")
            if info.field_name == "prevention_probability" and v > 1:
                raise ValueError("prevention_probability is a probability (0-1)")
        return v


# ---- outputs ----------------------------------------------------------------------

# Where a value came from. "action": given with the action itself. "action_assumption":
# the assumption set's value for that action's code. "request": an estimate supplied for
# this maintenance request. "what_if": a value changed for a what-if calculation, in
# place of the set's.
Source = Literal["assumption_set", "property_override", "action_assumption", "action",
                 "lease", "request", "what_if"]


class AssumptionUsed(_Model):
    name: str
    value: Number
    unit: str
    source: Source
    is_assumption: bool  # False only for a fact: the lease's own rent. Cost estimates are assumptions.


class Step(_Model):
    metric: str
    formula: str
    calculation: str
    value: Optional[Number]


class ROIResult(_Model):
    kind: Literal["retention", "maintenance"]
    avoided_cost_key: str  # results sharing a key compete for the same avoided cost
    resident_id: Optional[str]
    property_id: Optional[str]
    action: Optional[str]  # None: no action modeled
    expected_gross_value: Number
    intervention_cost: Number
    expected_net_owner_value: Number
    roi_multiple: Optional[Number]
    roi_multiple_note: Optional[str]
    assumption_set_id: str
    formula_version: str
    assumptions_used: list[AssumptionUsed]
    lineage: list[Step]


class RetentionValue(ROIResult):
    kind: Literal["retention"] = "retention"
    lease_id: str
    vacancy_loss: Number
    gross_turnover_cost: Number


class MaintenanceValue(ROIResult):
    kind: Literal["maintenance"] = "maintenance"
    request_id: str
    escalation_delta: Number


class _Trace:
    """Collects the assumptions used and the steps taken for one result."""

    def __init__(self, assumptions: AssumptionSet, property_id: Optional[str],
                 action: Optional[_Action] = None,
                 overrides: Optional[Mapping[str, Decimal]] = None):
        self.assumptions = assumptions
        self.property_id = property_id
        self.action_code = action.code if action else None
        self.overrides = {name: check_value(name, Decimal(v)) for name, v in (overrides or {}).items()}
        self.used: list[AssumptionUsed] = []
        self.steps: list[Step] = []

    def use(self, name: str, given: Optional[Decimal] = None, source: Source = "action") -> Decimal:
        if given is not None:
            value = given
        elif name in self.overrides:
            value, source = self.overrides[name], "what_if"
        else:
            value, source = self.assumptions.value(name, self.property_id, self.action_code)
        unit = ALL_UNITS.get(name, "USD")
        self.used.append(AssumptionUsed(name=name, value=value, unit=unit, source=source,
                                        is_assumption=source != "lease"))
        return value

    def step(self, metric: str, formula: str, calculation: str, value: Decimal) -> Decimal:
        value = _round(value)
        self.steps.append(Step(metric=metric, formula=formula,
                               calculation=f"{calculation} = {_n(value)}", value=value))
        return value

    def roi(self, net: Decimal, cost: Decimal, no_action: bool) -> tuple[Optional[Decimal], Optional[str]]:
        formula = "net expected owner value / intervention cost"
        if no_action:
            note = "not applicable: no action modeled"
        elif cost == 0:
            note = "not applicable: intervention cost is 0"
        else:
            return self.step("roi_multiple", formula, f"{_n(net)} / {_n(cost)}", net / cost), None
        self.steps.append(Step(metric="roi_multiple", formula=formula, calculation=note, value=None))
        return None, note


def _common(trace: _Trace, action: Optional[_Action], gross: Decimal, cost: Decimal,
            net: Decimal) -> dict:
    roi, note = trace.roi(net, cost, action is None)
    return dict(
        property_id=trace.property_id,
        action=action.action if action else None,
        expected_gross_value=gross, intervention_cost=cost, expected_net_owner_value=net,
        roi_multiple=roi, roi_multiple_note=note,
        assumption_set_id=trace.assumptions.assumption_set_id, formula_version=FORMULA_VERSION,
        assumptions_used=trace.used, lineage=trace.steps,
    )


# ---- formulas ---------------------------------------------------------------------

def retention_value(*, lease_id: str, assumptions: AssumptionSet,
                    action: Optional[RetentionAction] = None,
                    resident_id: Optional[str] = None, property_id: Optional[str] = None,
                    monthly_rent: Optional[Decimal] = None,
                    overrides: Optional[Mapping[str, Decimal]] = None) -> RetentionValue:
    """Expected owner value of one retention action for one lease (guide section 3).

    `monthly_rent` is the lease's own rent; without it the assumption set's
    illustrative rent is used and labelled as an assumption. With no action, the
    turnover cost is still shown but the expected value and cost are 0.

    `overrides` changes assumptions for a what-if: each is used in place of the set's
    value (and of a property's or action's) and labelled "what_if". A value given
    directly (the rent, or on the action) still comes first.
    """
    if monthly_rent is not None and monthly_rent < 0:
        raise ValueError("monthly_rent must not be negative")
    t = _Trace(assumptions, property_id, action, overrides)
    rent = t.use("monthly_rent", monthly_rent, source="lease")
    vacancy_days = t.use("vacancy_days")
    day_count = t.use("day_count_days")
    turn = t.use("turn_cost")
    leasing = t.use("leasing_cost")
    other = t.use("other_turnover_costs")

    vacancy_loss = t.step("vacancy_loss", "monthly rent x (vacancy days / day-count days)",
                          f"{_n(rent)} x ({_n(vacancy_days)} / {_n(day_count)})",
                          rent * vacancy_days / day_count)
    turnover = t.step("gross_turnover_cost",
                      "vacancy loss + turn cost + leasing cost + other approved costs",
                      f"{_n(vacancy_loss)} + {_n(turn)} + {_n(leasing)} + {_n(other)}",
                      vacancy_loss + turn + leasing + other)

    if action is None:
        gross = cost = net = ZERO
    else:
        lift = t.use("intervention_lift", action.lift)
        incentive = t.use("retention_incentive", action.incentive)
        program = t.use("incremental_program_cost")
        gross = t.step("expected_retention_value", "gross turnover cost x intervention lift",
                       f"{_n(turnover)} x {_n(lift)}", turnover * lift)
        cost = t.step("intervention_cost", "retention incentive + incremental program cost",
                      f"{_n(incentive)} + {_n(program)}", incentive + program)
        net = t.step("net_expected_owner_value", "expected retention value - intervention cost",
                     f"{_n(gross)} - {_n(cost)}", gross - cost)

    return RetentionValue(avoided_cost_key=f"turnover:{lease_id}", lease_id=lease_id,
                          resident_id=resident_id, vacancy_loss=vacancy_loss,
                          gross_turnover_cost=turnover, **_common(t, action, gross, cost, net))


def maintenance_value(*, request_id: str, assumptions: AssumptionSet,
                      cost_if_escalated: Optional[Decimal] = None,
                      cost_if_prompt: Optional[Decimal] = None,
                      action: Optional[MaintenanceAction] = None,
                      resident_id: Optional[str] = None,
                      property_id: Optional[str] = None,
                      overrides: Optional[Mapping[str, Decimal]] = None) -> MaintenanceValue:
    """Expected owner value of acting on one maintenance request (guide section 5).

    The two costs describe the issue: what it is expected to cost if it escalates,
    and if it is addressed promptly. An estimate given for this request is used as it
    is; otherwise both come from the assumption set's values for the action's code.
    Kept apart from retention value. `overrides` works as in retention_value.
    """
    for name, v in (("cost_if_escalated", cost_if_escalated), ("cost_if_prompt", cost_if_prompt)):
        if v is not None and v < 0:
            raise ValueError(f"{name} must not be negative")
    t = _Trace(assumptions, property_id, action, overrides)
    escalated = t.use("cost_if_escalated", cost_if_escalated, source="request")
    prompt = t.use("cost_if_prompt", cost_if_prompt, source="request")
    delta = t.step("escalation_delta",
                   "expected cost if escalated - expected cost if addressed promptly",
                   f"{_n(escalated)} - {_n(prompt)}", escalated - prompt)

    if action is None:
        gross = cost = net = ZERO
    else:
        p = t.use("escalation_prevention_probability", action.prevention_probability)
        cost = t.use("maintenance_intervention_cost", action.intervention_cost)
        gross = t.step("expected_maintenance_value",
                       "escalation delta x probability of prevented escalation",
                       f"{_n(delta)} x {_n(p)}", delta * p)
        net = t.step("net_maintenance_value", "expected maintenance value - intervention cost",
                     f"{_n(gross)} - {_n(cost)}", gross - cost)

    return MaintenanceValue(avoided_cost_key=f"escalation:{request_id}", request_id=request_id,
                            resident_id=resident_id, escalation_delta=delta,
                            **_common(t, action, gross, cost, net))


# ---- portfolio --------------------------------------------------------------------

class Totals(_Model):
    results_counted: int
    expected_gross_value: Number
    intervention_cost: Number
    expected_net_owner_value: Number
    roi_multiple: Optional[Number]
    roi_multiple_note: Optional[str]


class NotSummed(_Model):
    """An alternative left out of the totals because another result for the same
    avoided cost was counted instead."""

    avoided_cost_key: str
    kind: str
    action: str
    expected_net_owner_value: Number
    counted_instead: str


class Portfolio(_Model):
    assumption_set_id: Optional[str]
    formula_version: str
    retention: Totals
    maintenance: Totals
    combined: Totals
    not_summed: list[NotSummed]


def _totals(results: Sequence[ROIResult]) -> Totals:
    gross = sum((r.expected_gross_value for r in results), ZERO)
    cost = sum((r.intervention_cost for r in results), ZERO)
    net = sum((r.expected_net_owner_value for r in results), ZERO)
    roi, note = (None, "not applicable: intervention cost is 0") if cost == 0 \
        else (_round(net / cost), None)
    return Totals(results_counted=len(results), expected_gross_value=gross,
                  intervention_cost=cost, expected_net_owner_value=net,
                  roi_multiple=roi, roi_multiple_note=note)


def aggregate(results: Sequence[Union[RetentionValue, MaintenanceValue]]) -> Portfolio:
    """Portfolio totals from per-resident results (guide section 6).

    Results are valued one by one first; nothing is averaged. When several results
    compete for the same avoided cost (same lease's turnover, same request's
    escalation), they are mutually exclusive: only the one with the highest net
    expected value is counted (the first, on a tie) and the rest are listed in
    `not_summed`. All results must share one assumption set and formula version.
    """
    sets = {r.assumption_set_id for r in results}
    versions = {r.formula_version for r in results}
    if len(sets) > 1 or len(versions) > 1:
        raise ValueError(f"results mix assumption sets {sorted(sets)} or formula versions "
                         f"{sorted(versions)}; value them with one set before totalling")

    groups: dict[str, list[ROIResult]] = {}
    for r in results:
        groups.setdefault(r.avoided_cost_key, []).append(r)
    counted, not_summed = [], []
    for key, group in groups.items():
        best = max(group, key=lambda r: r.expected_net_owner_value)  # first max wins a tie
        counted.append(best)
        not_summed += [NotSummed(avoided_cost_key=key, kind=r.kind, action=r.action or NO_ACTION,
                                 expected_net_owner_value=r.expected_net_owner_value,
                                 counted_instead=best.action or NO_ACTION)
                       for r in group if r is not best]

    return Portfolio(
        assumption_set_id=next(iter(sets), None),
        formula_version=next(iter(versions), FORMULA_VERSION),
        retention=_totals([r for r in counted if r.kind == "retention"]),
        maintenance=_totals([r for r in counted if r.kind == "maintenance"]),
        combined=_totals(counted),
        not_summed=not_summed,
    )


def lineage_text(result: ROIResult) -> str:
    """A result's lineage as plain text, for reports and the command line."""
    lines = [f"{result.kind} value: {result.action or NO_ACTION}  "
             f"[{result.assumption_set_id} / {result.formula_version}]", "  inputs:"]
    for a in result.assumptions_used:
        label = "assumption" if a.is_assumption else "fact"
        lines.append(f"    {a.name:<36} {_n(a.value):>10} {a.unit:<16} {label}, {a.source}")
    lines.append("  steps:")
    for s in result.lineage:
        lines.append(f"    {s.metric:<28} {s.formula}")
        lines.append(f"    {'':<28} {s.calculation}")
    return "\n".join(lines)


__all__ = ["FORMULA_VERSION", "RetentionAction", "MaintenanceAction",
           "RetentionValue", "MaintenanceValue", "Portfolio", "retention_value",
           "maintenance_value", "aggregate", "lineage_text"]
