"""The ROI calculator (POST /roi/retention, POST /roi/maintenance) and the assumption
sets (GET /assumption-sets) over HTTP. Neither needs trained models (docs/api.md)."""

from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.roi import load_assumption_set
from training import scenarios


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """An app with no models: the calculator must still work."""
    with TestClient(create_app(model_dir=tmp_path_factory.mktemp("no_models"))) as c:
        assert c.get("/health").json()["modelsLoaded"] is False
        yield c


def used(result, name):
    return next(u for u in result["assumptionsUsed"] if u["name"] == name)


# POST /roi/retention

def test_keypaths_worked_example(client):
    """ROI guide, section 4: $1,800 rent, 8% lift, $50 reward -> $269 net, 4.89x."""
    r = client.post("/roi/retention", json={
        "monthlyRent": 1800, "action": {"label": "$50 reward", "lift": 0.08, "incentive": 50}})
    assert r.status_code == 200, r.text
    got = r.json()
    assert (got["grossTurnoverCost"], got["expectedGrossValue"], got["interventionCost"],
            got["expectedNetOwnerValue"], got["roiMultiple"]) == (4050, 324, 55, 269, 4.89)
    assert got["lineage"] and got["formulaVersion"]


@pytest.mark.parametrize("s", [s for s in scenarios.SCENARIOS if s["expected_lift"]],
                         ids=lambda s: s["id"])
def test_an_action_code_gives_keypaths_scenario_columns(client, s):
    code = {0.06: "send_renewal_offer", 0.08: "supportive_check_in_renewal",
            0.05: "renewal_check_in_reward", 0.04: "review_and_outreach"}[s["expected_lift"]]
    got = client.post("/roi/retention", json={"monthlyRent": s["monthly_rent"],
                                              "action": {"code": code}}).json()
    assert (got["expectedGrossValue"], got["interventionCost"], got["expectedNetOwnerValue"]) \
        == tuple(float(x) for x in s["expected_retention_roi"])
    assert used(got, "intervention_lift")["source"] == "action_assumption"


def test_a_changed_value_is_labelled_and_never_passed_off_as_the_sets(client):
    got = client.post("/roi/retention", json={
        "monthlyRent": 1800, "action": {"code": "send_renewal_offer", "lift": 0.10},
        "overrides": {"turn_cost": 2000}}).json()
    assert got["assumptionSetId"] == "roi_demo_v1"
    assert (used(got, "turn_cost")["value"], used(got, "turn_cost")["source"]) == (2000, "what_if")
    assert (used(got, "intervention_lift")["value"],
            used(got, "intervention_lift")["source"]) == (0.10, "action")
    assert used(got, "leasing_cost")["source"] == "assumption_set"  # unchanged values say so
    assert got["expectedGrossValue"] == pytest.approx((1800 + 2000 + 750) * 0.10)


def test_a_value_sent_with_the_action_wins_over_an_override(client):
    got = client.post("/roi/retention", json={
        "action": {"code": "send_renewal_offer", "lift": 0.02},
        "overrides": {"intervention_lift": 0.5}}).json()
    assert (used(got, "intervention_lift")["value"],
            used(got, "intervention_lift")["source"]) == (0.02, "action")


def test_without_rent_the_sets_rent_is_used_and_called_an_assumption(client):
    got = client.post("/roi/retention", json={"action": {"code": "send_renewal_offer"}}).json()
    rent = used(got, "monthly_rent")
    assert (rent["value"], rent["source"], rent["isAssumption"]) == (1800, "assumption_set", True)
    with_rent = used(client.post("/roi/retention", json={"monthlyRent": 1500}).json(),
                     "monthly_rent")
    assert (with_rent["source"], with_rent["isAssumption"]) == ("lease", False)


def test_no_action_shows_the_turnover_cost_and_no_roi(client):  # QA-07
    got = client.post("/roi/retention", json={"monthlyRent": 1800}).json()
    assert got["grossTurnoverCost"] == 4050 and got["expectedNetOwnerValue"] == 0
    assert got["roiMultiple"] is None and got["roiMultipleNote"]


def test_a_negative_value_is_shown_not_hidden(client):
    got = client.post("/roi/retention", json={
        "monthlyRent": 1800, "action": {"label": "big reward", "lift": 0.01, "incentive": 500}})
    assert got.json()["expectedNetOwnerValue"] == 40.5 - 505


# POST /roi/maintenance

def test_maintenance_by_action_code(client):
    got = client.post("/roi/maintenance", json={"requestId": "req_1",
                                                "action": {"code": "escalate_maintenance"}}).json()
    assert (got["escalationDelta"], got["expectedGrossValue"], got["interventionCost"],
            got["expectedNetOwnerValue"]) == (1200, 300, 50, 250)  # KeyPath S04
    assert got["avoidedCostKey"] == "escalation:req_1"
    assert used(got, "cost_if_escalated")["source"] == "action_assumption"


def test_maintenance_with_its_own_estimates(client):
    got = client.post("/roi/maintenance", json={
        "costIfEscalated": 3000, "costIfPrompt": 400,
        "action": {"label": "replace the boiler now", "preventionProbability": 0.5,
                   "interventionCost": 200}}).json()
    assert (got["escalationDelta"], got["expectedNetOwnerValue"]) == (2600, 1300 - 200)
    assert used(got, "cost_if_escalated")["source"] == "request"


# Errors

@pytest.mark.parametrize("path, body, message", [
    ("/roi/retention", {"action": {"code": "not_an_action"}}, "no retention action"),
    ("/roi/retention", {"action": {"code": "escalate_maintenance"}}, "no retention action"),
    ("/roi/retention", {"action": {"code": "monitor"}}, "no retention action"),  # reaches no one
    ("/roi/retention", {"action": {"lift": 0.1}}, "needs both lift and incentive"),
    ("/roi/retention", {"action": {"code": "send_renewal_offer", "lift": 1.5}}, "lift"),
    ("/roi/retention", {"overrides": {"turn_cost": -1}}, "must not be negative"),
    ("/roi/retention", {"overrides": {"not_a_name": 1}}, "unknown assumption"),
    ("/roi/retention", {"monthlyRent": -5}, "monthlyRent"),
    ("/roi/retention", {"assumptionSetId": "nope"}, "unknown assumption set"),
    ("/roi/maintenance", {}, "cost_if_escalated"),
    ("/roi/maintenance", {"action": {"code": "send_renewal_offer"}}, "no maintenance action"),
])
def test_bad_input_is_a_422(client, path, body, message):
    r = client.post(path, json=body)
    assert r.status_code == 422, r.text
    assert message in r.text


# GET /assumption-sets

def test_assumption_sets_list_and_detail(client):
    assert [s["assumptionSetId"] for s in client.get("/assumption-sets").json()] == ["roi_demo_v1"]
    got = client.get("/assumption-sets/roi_demo_v1").json()
    a = load_assumption_set("roi_demo_v1")
    values = {v["name"]: v["value"] for v in got["values"]}
    assert values["turn_cost"] == float(a.turn_cost)
    assert values["intervention_lift"] == float(a.intervention_lift)
    assert set(got["actionAssumptions"]) == set(a.action_assumptions)
    reward = {v["name"]: v["value"] for v in got["actionAssumptions"]["renewal_check_in_reward"]}
    assert reward == {"intervention_lift": 0.05, "retention_incentive": 25}
    assert got["actionLabels"]["send_renewal_offer"] == "Send renewal outreach and renewal offer"
    assert client.get("/assumption-sets/nope").status_code == 404


def test_a_property_override_in_the_set_applies(tmp_path):
    a = load_assumption_set("roi_demo_v1")
    a = a.model_copy(update={"property_overrides": {"prop_001": {"turn_cost": Decimal("2500")}}})
    app = create_app(model_dir=tmp_path)
    app.state.assumption_sets = {"roi_demo_v1": a}
    with TestClient(app) as c:
        body = {"monthlyRent": 1800, "action": {"code": "send_renewal_offer"}}
        here = c.post("/roi/retention", json={**body, "propertyId": "prop_001"}).json()
        there = c.post("/roi/retention", json={**body, "propertyId": "prop_002"}).json()
    assert used(here, "turn_cost")["source"] == "property_override"
    assert (here["grossTurnoverCost"], there["grossTurnoverCost"]) == (5050, 4050)
