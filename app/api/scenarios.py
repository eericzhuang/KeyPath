"""KeyPath's ten scenarios (S01-S10): KeyPath's expected output next to ours.

The scenarios and KeyPath's columns are in training/scenarios.py. Each scenario is
scored with the loaded models, given its recommended action, and that action is
valued with roi_demo_v1, exactly as models/report.txt does.

KeyPath's renewal risk and confidence are illustrative targets ("compare direction,
not exact values"), so they are shown side by side but not checked. What is checked:
  * maintenance risk level,
  * the recommended action and its cost,
  * the ROI columns: expected value, cost and net, for retention and for maintenance.
A scenario matches when all three do.
"""

from typing import Optional

from pydantic import Field

from app.api.engine import Engine
from app.api.schemas import APIModel
from training import scenarios

NOTE = ("KeyPath's renewal risk and confidence are illustrative targets: compare direction, "
        "not exact values. Maintenance level, action, cost and ROI are checked exactly.")


class UnknownScenario(LookupError):
    pass


class ScenarioInputs(APIModel):
    """The headline facts KeyPath gives for the scenario."""
    lease_days_remaining: int
    months_observed: int
    on_time_payment_rate: float
    returned_payments: int
    delinquent: bool
    maintenance_requests_last_90_days: int
    repeat_issue: bool
    unresolved_days: int
    renewal_offer_sent: bool
    renewal_signed: bool
    notice_given: bool
    reward_events: int
    monthly_rent: float


class RoiColumns(APIModel):
    expected_value: float
    cost: float
    net: float


class ScenarioOutput(APIModel):
    risk: int
    confidence: Optional[float]
    maintenance_level: str
    reasons: list[str]
    action: str
    intervention_cost: float
    lift: float
    retention: RoiColumns
    maintenance: RoiColumns


class ScenarioOut(ScenarioOutput):
    basis: str = Field(description='"model", or "fact" when an event settles it')
    roi_multiple: Optional[float] = Field(
        description="Of the step acted on; null when no action is modeled (QA-07)")


class ScenarioChecks(APIModel):
    maintenance_level: bool
    action: bool
    roi: bool


class ScenarioResult(APIModel):
    id: str
    name: str
    inputs: ScenarioInputs
    expected: ScenarioOutput = Field(description="KeyPath's scenario sheet")
    actual: ScenarioOut = Field(description="Our models, actions and ROI")
    checks: ScenarioChecks
    match: bool


class ScenarioList(APIModel):
    note: str
    total: int
    matched: int
    scenarios: list[ScenarioResult]


def _columns(triple) -> RoiColumns:
    value, cost, net = triple
    return RoiColumns(expected_value=value, cost=cost, net=net)


def _result(engine: Engine, s: dict) -> ScenarioResult:
    renewal, maintenance = scenarios.score(s, engine.renewal_model, engine.maintenance_model)
    action = scenarios.recommend(s, engine.renewal_model, renewal, maintenance)
    value = scenarios.value(s, maintenance, action)
    ret, mnt = value.retention, value.maintenance
    lift = next((u.value for u in ret.assumptions_used if u.name == "intervention_lift"), 0)
    roi = next((r.roi_multiple for r in value.results if r.action), None)  # the step acted on
    expected_lift = s["expected_lift"]

    actual = ScenarioOut(
        risk=renewal.risk, confidence=renewal.confidence, basis=renewal.basis,
        maintenance_level=maintenance.level,
        reasons=renewal.reasons + [r for r in maintenance.reasons if r not in renewal.reasons],
        action=action.text, intervention_cost=action.intervention_cost, lift=float(lift),
        retention=_columns((ret.expected_gross_value, ret.intervention_cost,
                            ret.expected_net_owner_value)),
        maintenance=_columns((mnt.expected_gross_value, mnt.intervention_cost,
                              mnt.expected_net_owner_value) if mnt else (0, 0, 0)),
        roi_multiple=roi)
    expected = ScenarioOutput(
        risk=s["expected_risk"], confidence=s["expected_confidence"],
        maintenance_level=s["expected_maintenance"], reasons=s["expected_reasons"],
        action=s["expected_action"], intervention_cost=s["expected_cost"], lift=expected_lift,
        retention=_columns(s["expected_retention_roi"]),
        maintenance=_columns(s["expected_maintenance_roi"]))
    checks = ScenarioChecks(
        maintenance_level=actual.maintenance_level == expected.maintenance_level,
        action=(actual.action == expected.action
                and actual.intervention_cost == expected.intervention_cost),
        roi=(actual.retention == expected.retention
             and actual.maintenance == expected.maintenance))
    inputs = ScenarioInputs(
        lease_days_remaining=s["lease_days_remaining"], months_observed=s["months_observed"],
        on_time_payment_rate=s["on_time"], returned_payments=s["returned"],
        delinquent=s["delinquent"], maintenance_requests_last_90_days=s["requests_90d"],
        repeat_issue=s["repeat"], unresolved_days=s["unresolved_days"],
        renewal_offer_sent=s["offer_sent"], renewal_signed=s["signed"],
        notice_given=s["notice"], reward_events=s["rewards"], monthly_rent=s["monthly_rent"])
    return ScenarioResult(id=s["id"], name=s["name"], inputs=inputs, expected=expected,
                          actual=actual, checks=checks,
                          match=checks.maintenance_level and checks.action and checks.roi)


def all_scenarios(engine: Engine) -> ScenarioList:
    results = [_result(engine, s) for s in scenarios.SCENARIOS]
    return ScenarioList(note=NOTE, total=len(results), matched=sum(r.match for r in results),
                        scenarios=results)


def one_scenario(engine: Engine, scenario_id: str) -> ScenarioResult:
    for s in scenarios.SCENARIOS:
        if s["id"].lower() == scenario_id.lower():
            return _result(engine, s)
    raise UnknownScenario(f"unknown scenario {scenario_id!r}; "
                          f"available: {[s['id'] for s in scenarios.SCENARIOS]}")
