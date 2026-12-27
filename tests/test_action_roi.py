"""Recommended actions valued with the ROI module: KeyPath's scenarios, what each action
hands the module, and counting each saving once (QA-07, QA-08, QA-10)."""

from datetime import datetime, time, timedelta
from decimal import Decimal

import pytest

from pydantic import ValidationError

from app.roi import AssumptionSet, aggregate
from training import scenarios, train
from training.action_roi import default_assumptions, required_values, value_action
from training.actions import ACTIONS, ILLUSTRATIVE_REWARD, RecommendedAction, _step
from training.generate_synthetic import GeneratorConfig, generate
from training.scoring import score_lease


@pytest.fixture(scope="module")
def dataset():
    return generate(GeneratorConfig())


@pytest.fixture(scope="module")
def models(dataset):
    return (train.train_renewal(dataset.leases, dataset.units, dataset.events, folds=3),
            train.train_maintenance(dataset.events, folds=0))


def _action(*steps) -> RecommendedAction:
    return RecommendedAction(action=steps[0].code, text=" + ".join(s.text for s in steps),
                             steps=list(steps), rationale=["x"],
                             intervention_cost=sum(s.cost for s in steps))


def _value(code, request_id="req_1", **kw):
    steps = [_step(code, ["x"], "hvac")]
    return value_action(_action(*steps), lease_id="lease_1", monthly_rent=Decimal("1800"),
                        maintenance_request_id=request_id, **kw)


# KeyPath's scenarios

def test_every_scenarios_action_gets_keypaths_roi_columns(models):
    for s in scenarios.SCENARIOS:
        r, m = scenarios.score(s, *models)
        v = scenarios.value(s, m, scenarios.recommend(s, models[0], r, m))
        ret = v.retention
        assert (ret.expected_gross_value, ret.intervention_cost,
                ret.expected_net_owner_value) == s["expected_retention_roi"], s["id"]
        mnt = (v.maintenance.expected_gross_value, v.maintenance.intervention_cost,
               v.maintenance.expected_net_owner_value) if v.maintenance else (0, 0, 0)
        assert mnt == s["expected_maintenance_roi"], s["id"]
        lift = next((u.value for u in ret.assumptions_used if u.name == "intervention_lift"), 0)
        assert lift == Decimal(str(s["expected_lift"])), s["id"]


# What each action hands the ROI module

def test_the_assumption_set_prices_every_action_that_needs_it_and_only_those():
    a = default_assumptions()
    needed = {code for code in ACTIONS if required_values(code)}
    assert set(a.action_assumptions) == needed
    for code in needed:
        assert a.defines(code, *required_values(code)), code


def test_an_action_the_set_does_not_price_is_an_error_not_a_default():
    """Without its own values, an action would silently get the set's 8% lift and $50
    reward. It must fail instead."""
    a = default_assumptions()
    for code in ("send_renewal_offer", "escalate_maintenance"):
        missing = dict(a.action_assumptions)
        del missing[code]
        with pytest.raises(ValueError, match=code):
            _value(code, assumptions=a.model_copy(update={"action_assumptions": missing}))


def test_action_values_are_checked_when_the_set_loads():
    data = default_assumptions().model_dump(mode="json")
    data["action_assumptions"]["send_renewal_offer"]["intervention_lift"] = "1.5"
    with pytest.raises(ValidationError):
        AssumptionSet.model_validate(data)
    data["action_assumptions"]["send_renewal_offer"] = {"lift": "0.06"}  # unknown name
    with pytest.raises(ValidationError):
        AssumptionSet.model_validate(data)


def test_a_rewarded_action_passes_keypaths_25_dollar_reward_not_the_50_default():
    assert default_assumptions().retention_incentive == 50
    v = _value("renewal_check_in_reward").retention
    incentive = next(u for u in v.assumptions_used if u.name == "retention_incentive")
    assert (incentive.value, incentive.source) == (Decimal(str(ILLUSTRATIVE_REWARD)),
                                                   "action_assumption")
    assert v.intervention_cost == 30


@pytest.mark.parametrize("code", list(ACTIONS))
def test_the_roi_cost_is_the_cost_staff_see(code):
    """actions.py's costs mirror roi_demo_v1, so the two never disagree."""
    v = _value(code)
    shown = _step(code, ["x"], "hvac").cost
    assert sum(r.intervention_cost for r in v.results) == Decimal(str(shown))


@pytest.mark.parametrize("code", [c for c, (_, kind, outreach, _) in ACTIONS.items()
                                  if kind == "retention" and not outreach])
def test_an_action_that_reaches_no_one_has_no_value_and_no_roi(code):  # QA-07
    v = _value(code).retention
    assert v.action is None and v.expected_net_owner_value == 0
    assert v.roi_multiple is None and v.roi_multiple_note == "not applicable: no action modeled"
    assert v.gross_turnover_cost == 4050  # the turnover cost is still shown


def test_maintenance_is_valued_apart_on_its_request():
    v = _value("escalate_maintenance", request_id="req_42")
    assert v.retention.action is None
    assert v.maintenance.avoided_cost_key == "escalation:req_42"
    assert (v.maintenance.escalation_delta, v.maintenance.expected_net_owner_value) == (1200, 250)


def test_a_maintenance_step_needs_its_request():
    with pytest.raises(ValueError):
        _value("resolve_maintenance", request_id=None)


def test_lift_and_escalation_are_labelled_assumptions_from_the_set():
    v = _value("send_renewal_offer")
    used = {u.name: u for u in v.retention.assumptions_used}
    assert used["intervention_lift"].is_assumption
    assert used["intervention_lift"].source == "action_assumption"
    assert v.retention.assumption_set_id == "roi_demo_v1"
    assert not used["monthly_rent"].is_assumption  # the lease's own rent is a fact
    m = {u.name: u for u in _value("escalate_maintenance").maintenance.assumptions_used}
    for name in ("cost_if_escalated", "cost_if_prompt", "escalation_prevention_probability"):
        assert (m[name].source, m[name].is_assumption) == ("action_assumption", True), name


def test_changing_an_action_value_in_the_set_changes_the_result():
    a = default_assumptions()
    actions = {**a.action_assumptions,
               "send_renewal_offer": {**a.action_assumptions["send_renewal_offer"],
                                      "intervention_lift": Decimal("0.10")}}
    v = _value("send_renewal_offer",
               assumptions=a.model_copy(update={"action_assumptions": actions})).retention
    assert v.expected_gross_value == Decimal("405.00")  # 4050 x 0.10


def test_a_property_override_applies():
    a = default_assumptions().model_copy(update={"property_overrides":
                                                 {"prop_001": {"turn_cost": Decimal("2500")}}})
    v = _value("send_renewal_offer", property_id="prop_001", assumptions=a).retention
    assert v.gross_turnover_cost == 1800 + 2500 + 750


def test_a_property_override_wins_over_an_actions_value():
    a = default_assumptions().model_copy(update={"property_overrides": {"prop_001": {
        "intervention_lift": Decimal("0.02"), "cost_if_escalated": Decimal("2000")}}})
    v = _value("send_renewal_offer", property_id="prop_001", assumptions=a).retention
    lift = next(u for u in v.assumptions_used if u.name == "intervention_lift")
    assert (lift.value, lift.source) == (Decimal("0.02"), "property_override")
    assert v.expected_gross_value == Decimal("81.00")  # 4050 x 0.02
    m = _value("escalate_maintenance", property_id="prop_001", assumptions=a).maintenance
    assert m.escalation_delta == 2000
    other = _value("send_renewal_offer", property_id="prop_002", assumptions=a).retention
    assert other.expected_gross_value == Decimal("243.00")  # 4050 x 0.06, the action's value


# End to end, and each saving counted once (QA-08, QA-10)

def test_score_lease_values_the_action(dataset, models):
    units = {u.unit_id: u for u in dataset.units}
    for lease in dataset.leases[:200]:
        unit = units[lease.unit_id]
        as_of = datetime.combine(lease.end_date - timedelta(days=60), time.min)
        out = score_lease(*models, lease, unit, dataset.events, as_of)
        v = out["roi"]
        assert out["action"].status == "pending_review" and out["action"].needs_human_approval
        assert v.retention.lease_id == lease.lease_id
        assert v.retention.property_id == unit.property_id
        assert sum(r.intervention_cost for r in v.results) == \
            Decimal(str(out["action"].intervention_cost))
        assert (v.maintenance is not None) == (out["maintenance"].level != "low")


def test_a_lease_scored_twice_saves_its_turnover_once(dataset, models):  # QA-08
    units = {u.unit_id: u for u in dataset.units}
    lease = next(x for x in dataset.leases if x.lease_id == "lease_00025")
    results = []
    for days in (120, 60):
        as_of = datetime.combine(lease.end_date - timedelta(days=days), time.min)
        results += score_lease(*models, lease, units[lease.unit_id], dataset.events,
                               as_of)["roi"].results
    total = aggregate(results)
    assert total.retention.results_counted == 1
    assert [n.avoided_cost_key for n in total.not_summed] == ["turnover:lease_00025"]
