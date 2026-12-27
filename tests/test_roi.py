"""Owner ROI attribution: KeyPath's worked example, the ten scenarios' ROI columns,
and the guardrails in the ROI guide (QA-07, QA-08, sections 6-8)."""

import json
from decimal import Decimal as D

import pytest
from pydantic import ValidationError

from app.roi import (FORMULA_VERSION, MaintenanceAction, RetentionAction, aggregate,
                     lineage_text, load_assumption_set, maintenance_value, retention_value)
from app.roi.assumptions import AssumptionSet


@pytest.fixture(scope="module")
def a():
    return load_assumption_set("roi_demo_v1")


def with_changes(a, **changes):
    return AssumptionSet.model_validate({**a.model_dump(), **changes})


def worked_example(a, **kw):
    return retention_value(lease_id="lease_884", resident_id="demo_1842",
                           monthly_rent=D("1800"), assumptions=a,
                           action=RetentionAction(action="$50 retention reward"), **kw)


def test_worked_example_matches_the_guide(a):
    """ROI guide section 4: $4,050 turnover, $324 value, $55 cost, $269 net, 4.89x."""
    r = worked_example(a)
    assert r.vacancy_loss == D("1800")
    assert r.gross_turnover_cost == D("4050")
    assert r.expected_gross_value == D("324")
    assert r.intervention_cost == D("55")
    assert r.expected_net_owner_value == D("269")
    assert r.roi_multiple == D("4.89")
    assert (r.assumption_set_id, r.formula_version) == ("roi_demo_v1", "roi_formula_v1")


# Synthetic Scenarios workbook, "Scenarios & Outputs", columns E and U-AF:
# rent, incentive, lift, vacancy loss, gross turnover, expected retention value,
# retention cost, net retention | escalation delta, prevention probability,
# expected maintenance value, maintenance cost, net maintenance.
SHEET = {
    "S01": ("1800", "0", "0", "1800", "4050", "0", "0", "0", "0", "0", "0", "0", "0"),
    "S02": ("1800", "0", "0.06", "1800", "4050", "243", "5", "238", "0", "0", "0", "0", "0"),
    "S03": ("1800", "25", "0.08", "1800", "4050", "324", "30", "294", "0", "0", "0", "0", "0"),
    "S04": ("2100", "0", "0", "2100", "4350", "0", "0", "0", "1200", "0.25", "300", "50", "250"),
    "S05": ("1950", "0", "0", "1950", "4200", "0", "0", "0", "0", "0", "0", "0", "0"),
    "S06": ("1750", "0", "0", "1750", "4000", "0", "0", "0", "0", "0", "0", "0", "0"),
    "S07": ("1650", "0", "0", "1650", "3900", "0", "0", "0", "0", "0", "0", "0", "0"),
    "S08": ("2200", "0", "0", "2200", "4450", "0", "0", "0", "800", "0.3", "240", "50", "190"),
    "S09": ("2000", "25", "0.05", "2000", "4250", "212.5", "30", "182.5",
            "0", "0", "0", "0", "0"),
    "S10": ("1850", "0", "0.04", "1850", "4100", "164", "5", "159", "0", "0", "0", "0", "0"),
}


@pytest.mark.parametrize("sid", SHEET)
def test_scenario_roi_columns_match_the_sheet(a, sid):
    rent, incentive, lift, vac, turnover, gross, cost, net, delta, p, mgross, mcost, mnet = \
        map(D, SHEET[sid])
    # The sheet models a retention action only when lift > 0, a maintenance one when p > 0.
    action = RetentionAction(action="retention", incentive=incentive, lift=lift) if lift else None
    r = retention_value(lease_id=sid, monthly_rent=rent, action=action, assumptions=a)
    assert (r.vacancy_loss, r.gross_turnover_cost) == (vac, turnover)
    assert (r.expected_gross_value, r.intervention_cost, r.expected_net_owner_value) == \
        (gross, cost, net)

    m_action = MaintenanceAction(action="maintenance", prevention_probability=p) if p else None
    m = maintenance_value(request_id=sid, cost_if_escalated=delta, cost_if_prompt=D(0),
                          action=m_action, assumptions=a)
    assert (m.escalation_delta if p else D(0)) == delta
    assert (m.expected_gross_value, m.intervention_cost, m.expected_net_owner_value) == \
        (mgross, mcost, mnet)


def _check_lineage(result):
    for step in result.lineage:
        if step.value is None:
            continue
        expression, shown = step.calculation.rsplit(" = ", 1)
        assert D(shown) == step.value
        assert abs(eval(expression.replace(" x ", " * ")) - float(step.value)) < 0.006, step


def test_every_step_recomputes_from_the_numbers_shown(a):
    """Lineage is not decoration: each step's numbers give its value."""
    _check_lineage(worked_example(a))
    _check_lineage(retention_value(lease_id="l", monthly_rent=D("1241.77"), assumptions=
                                   with_changes(a, vacancy_days=D("17")),
                                   action=RetentionAction(action="call", lift=D("0.033"))))
    _check_lineage(maintenance_value(request_id="r", cost_if_escalated=D("950.10"),
                                     cost_if_prompt=D("120.35"), assumptions=a,
                                     action=MaintenanceAction(action="inspect")))


def test_money_steps_are_rounded_to_the_cent(a):
    r = retention_value(lease_id="l", monthly_rent=D("1241.77"),
                        assumptions=with_changes(a, vacancy_days=D("17")))
    assert r.vacancy_loss == D("703.67")  # 1241.77 x 17/30 = 703.669...


def test_lineage_lists_every_input_with_its_source(a):
    r = worked_example(a)
    used = {u.name: u for u in r.assumptions_used}
    assert set(used) == {"monthly_rent", "vacancy_days", "day_count_days", "turn_cost",
                         "leasing_cost", "other_turnover_costs", "intervention_lift",
                         "retention_incentive", "incremental_program_cost"}
    assert used["monthly_rent"].source == "lease" and not used["monthly_rent"].is_assumption
    assert used["intervention_lift"].is_assumption  # lift is never presented as measured
    assert "4050 x 0.08 = 324" in lineage_text(r)


def test_missing_rent_falls_back_to_the_assumption_and_says_so(a):
    r = retention_value(lease_id="l", assumptions=a)
    rent = next(u for u in r.assumptions_used if u.name == "monthly_rent")
    assert (rent.value, rent.source, rent.is_assumption) == (D("1800"), "assumption_set", True)


def test_maintenance_cost_estimates_are_assumptions(a):
    m = maintenance_value(request_id="r", cost_if_escalated=D(1200), cost_if_prompt=D(0),
                          assumptions=a, action=MaintenanceAction(action="inspect"))
    assert all(u.is_assumption for u in m.assumptions_used)


def test_action_values_override_the_assumption_set(a):
    r = retention_value(lease_id="l", assumptions=a,
                        action=RetentionAction(action="call", incentive=D(0), lift=D("0.06")))
    used = {u.name: u for u in r.assumptions_used}
    assert used["intervention_lift"].source == "action"
    assert used["retention_incentive"].value == D(0)
    assert used["incremental_program_cost"].source == "assumption_set"


def test_property_overrides_apply_to_that_property_only(a):
    s = with_changes(a, property_overrides={"prop_001": {"turn_cost": "2000"}})
    here = retention_value(lease_id="l", property_id="prop_001", assumptions=s)
    there = retention_value(lease_id="l", property_id="prop_002", assumptions=s)
    assert here.gross_turnover_cost == D("4550") and there.gross_turnover_cost == D("4050")
    turn = next(u for u in here.assumptions_used if u.name == "turn_cost")
    assert turn.source == "property_override"


def test_zero_intervention_cost_gives_no_roi_multiple(a):
    """QA-07: no divide-by-zero, no infinite ROI."""
    r = retention_value(lease_id="l", assumptions=with_changes(a, incremental_program_cost=D(0)),
                        action=RetentionAction(action="free check-in", incentive=D(0)))
    assert r.intervention_cost == 0 and r.expected_net_owner_value == D("324")
    assert r.roi_multiple is None and "cost is 0" in r.roi_multiple_note
    assert json.loads(r.model_dump_json())["roiMultiple"] is None


def test_no_action_shows_turnover_cost_but_no_value(a):
    r = retention_value(lease_id="l", assumptions=a)
    assert r.gross_turnover_cost == D("4050")
    assert (r.expected_gross_value, r.intervention_cost, r.expected_net_owner_value) == (0, 0, 0)
    assert r.action is None and r.roi_multiple is None and "no action" in r.roi_multiple_note


def test_negative_value_is_never_suppressed(a):
    r = retention_value(lease_id="l", assumptions=a,
                        action=RetentionAction(action="big reward", incentive=D(500)))
    assert r.expected_net_owner_value == D("-181")  # 324 - 505
    assert r.roi_multiple == D("-0.36")


def test_two_actions_for_one_lease_are_not_summed(a):
    """QA-08: the same avoided turnover is counted once."""
    small = retention_value(lease_id="l1", assumptions=a,
                            action=RetentionAction(action="$25 reward", incentive=D(25)))
    large = retention_value(lease_id="l1", assumptions=a,
                            action=RetentionAction(action="$50 reward"))
    other = retention_value(lease_id="l2", assumptions=a,
                            action=RetentionAction(action="$50 reward"))
    p = aggregate([large, small, other])
    assert p.retention.results_counted == 2
    assert p.retention.expected_gross_value == D("648")  # 324 twice, not three times
    assert p.retention.expected_net_owner_value == D("294") + D("269")
    [skipped] = p.not_summed
    assert (skipped.action, skipped.counted_instead) == ("$50 reward", "$25 reward")


def test_tied_alternatives_count_the_first(a):
    one = retention_value(lease_id="l", assumptions=a, action=RetentionAction(action="A"))
    two = retention_value(lease_id="l", assumptions=a, action=RetentionAction(action="B"))
    assert aggregate([one, two]).not_summed[0].action == "B"


def test_retention_and_maintenance_totals_stay_separate(a):
    r = worked_example(a)
    m = maintenance_value(request_id="req_301", cost_if_escalated=D(1200), cost_if_prompt=D(0),
                          assumptions=a, action=MaintenanceAction(action="inspect",
                                                                  prevention_probability=D("0.25")))
    p = aggregate([r, m])
    assert p.retention.expected_net_owner_value == D("269")
    assert p.maintenance.expected_net_owner_value == D("250")
    assert p.combined.expected_net_owner_value == D("519")
    assert p.combined.roi_multiple == D("4.94")  # 519 / 105, from totals, not averaged
    assert p.not_summed == []


def test_portfolio_refuses_mixed_assumption_sets(a):
    other = with_changes(a, assumption_set_id="roi_other_v1")
    with pytest.raises(ValueError, match="mix assumption sets"):
        aggregate([worked_example(a), retention_value(lease_id="x", assumptions=other)])


def test_empty_portfolio(a):
    p = aggregate([])
    assert p.combined.results_counted == 0 and p.combined.roi_multiple is None


def test_json_has_the_traceability_fields_the_guide_requires(a):
    """ROI guide section 7. reasonCodes and confidence come from the risk models and
    are attached where the ROI result is combined with a score."""
    out = json.loads(worked_example(a).model_dump_json())
    for field in ("expectedNetOwnerValue", "expectedGrossValue", "interventionCost",
                  "roiMultiple", "assumptionSetId", "formulaVersion", "lineage",
                  "assumptionsUsed"):
        assert field in out
    assert out["formulaVersion"] == FORMULA_VERSION


def test_results_are_deterministic(a):
    assert worked_example(a).model_dump_json() == worked_example(a).model_dump_json()
    assert worked_example(a).model_dump_json() == \
        worked_example(load_assumption_set("roi_demo_v1")).model_dump_json()


@pytest.mark.parametrize("bad", [
    dict(incentive=D(-1)), dict(lift=D("1.5")), dict(lift=D(-0.1)), dict(action=" "),
    dict(surprise=1),
])
def test_invalid_actions_are_rejected(bad):
    with pytest.raises(ValidationError):
        RetentionAction(**{"action": "call", **bad})


@pytest.mark.parametrize("changes", [
    dict(turn_cost=D(-1)), dict(intervention_lift=D(2)), dict(day_count_days=D(0)),
    dict(property_overrides={"p": {"unknown": "1"}}),
    dict(property_overrides={"p": {"escalation_prevention_probability": "1.2"}}),
])
def test_invalid_assumption_sets_are_rejected(a, changes):
    with pytest.raises(ValidationError):
        with_changes(a, **changes)


def test_negative_inputs_are_rejected(a):
    with pytest.raises(ValueError):
        retention_value(lease_id="l", monthly_rent=D(-1), assumptions=a)
    with pytest.raises(ValueError):
        maintenance_value(request_id="r", cost_if_escalated=D(-1), cost_if_prompt=D(0),
                          assumptions=a)


def test_assumption_set_file_must_match_its_name(tmp_path, a):
    (tmp_path / "roi_x.json").write_text(a.model_dump_json())
    with pytest.raises(ValueError, match="declares id"):
        load_assumption_set("roi_x", tmp_path)
    with pytest.raises(FileNotFoundError):
        load_assumption_set("missing", tmp_path)
