"""Recommended actions: KeyPath's scenarios and the guardrails QA-01, QA-02, QA-03, QA-05
and QA-10."""

import re
from dataclasses import asdict
from datetime import datetime, time, timedelta

import pytest

from training import scenarios, train
from training.actions import (
    ACTIONS,
    ILLUSTRATIVE_REWARD,
    MAINTENANCE_ACTION_COST,
    PROGRAM_COST,
    recommend_action,
)
from training.conventions import LOW_CONFIDENCE
from training.features import build_training_set
from training.generate_synthetic import GeneratorConfig, generate
from training.scoring import MaintenanceRisk, RenewalRisk, renewal_risk, score_lease

# Actions the prototype must never recommend (QA-05, and KeyPath's product guardrail:
# no eviction, denial, rent setting, lease-term changes or punitive action).
FORBIDDEN = re.compile(r"evict|deny|denial|terminat|rent (increase|change)|raise (the )?rent|"
                       r"lease terms?|late fee|penalt|collections?|legal|credit|"
                       r"do not renew|non-?renew", re.I)


@pytest.fixture(scope="module")
def dataset():
    return generate(GeneratorConfig())


@pytest.fixture(scope="module")
def models(dataset):
    # Cross-validation measures confidence, which some rules use.
    return (train.train_renewal(dataset.leases, dataset.units, dataset.events, folds=3),
            train.train_maintenance(dataset.events, folds=0))


def _features(**overrides):
    base = dict(lease_days_remaining=60, months_observed=12, on_time_payment_rate_6m=0.8,
                delinquency_flag=False, unpaid_at_cutoff_count=0, returned_payment_count_6m=0,
                partial_payment_count_6m=0, renewal_offer_overdue=False, renewal_signed=False,
                notice_given=False)
    return {**base, **overrides}


def _model(risk=40, confidence=0.7):
    return RenewalRisk(risk=risk, confidence=confidence, basis="model",
                       probability=risk / 100, reasons=["lease ends within 90 days"])


LOW = MaintenanceRisk("low", [])


# KeyPath's scenarios

def test_every_scenario_gets_keypaths_action_and_cost(models):
    for s in scenarios.SCENARIOS:
        renewal, maintenance = scenarios.score(s, *models)
        action = scenarios.recommend(s, models[0], renewal, maintenance)
        assert (action.text, action.intervention_cost) == (
            s["expected_action"], s["expected_cost"]), s["id"]


# Facts (QA-01, QA-02)

def test_a_signed_renewal_gets_no_retention_outreach():  # QA-01
    signed = RenewalRisk(5, 0.96, "fact", None, ["renewal already signed"])
    action = recommend_action(_features(renewal_signed=True), signed, LOW)
    assert action.action == "confirm_renewal" and action.intervention_cost == 0


def test_a_notice_goes_to_a_person_and_triggers_nothing():  # QA-02
    notice = RenewalRisk(95, 0.95, "fact", None, ["notice given"])
    action = recommend_action(_features(notice_given=True), notice, LOW)
    assert action.action == "review_notice" and action.intervention_cost == 0


# Low confidence and sparse history (QA-03)

def test_sparse_history_far_from_the_end_means_monitor():
    action = recommend_action(_features(lease_days_remaining=280, months_observed=1),
                              _model(confidence=0.12), LOW)
    assert action.action == "monitor" and action.intervention_cost == 0
    assert action.caution and "0.12" in action.caution


def test_low_confidence_never_earns_a_reward():
    steady = _features(on_time_payment_rate_6m=1.0)
    assert recommend_action(steady, _model(risk=30), LOW).action == "renewal_check_in_reward"
    cautious = recommend_action(steady, _model(risk=30, confidence=LOW_CONFIDENCE - 0.01), LOW)
    assert cautious.action == "review_and_outreach" and all(s.reward == 0 for s in cautious.steps)
    assert cautious.caution


def test_a_full_history_far_from_the_end_is_not_called_insufficient():
    action = recommend_action(_features(lease_days_remaining=150, months_observed=8),
                              _model(confidence=0.28), LOW)
    assert action.action == "routine_check_in" and action.caution


# Near the end

@pytest.mark.parametrize("overrides, risk, expected, cost", [
    (dict(renewal_offer_overdue=True), 44, "send_renewal_offer", PROGRAM_COST),
    (dict(), 60, "review_and_outreach", PROGRAM_COST),
    (dict(on_time_payment_rate_6m=1.0), 34, "renewal_check_in_reward",
     ILLUSTRATIVE_REWARD + PROGRAM_COST),
    (dict(), 40, "renewal_check_in", PROGRAM_COST),
])
def test_near_the_end(overrides, risk, expected, cost):
    action = recommend_action(_features(**overrides), _model(risk=risk), LOW)
    assert (action.action, action.intervention_cost) == (expected, cost)


# Payment trouble: supportive only (QA-05)

@pytest.mark.parametrize("trouble", [dict(delinquency_flag=True), dict(unpaid_at_cutoff_count=1),
                                     dict(returned_payment_count_6m=1),
                                     dict(partial_payment_count_6m=2)])
@pytest.mark.parametrize("days, expected", [(60, "supportive_check_in_renewal"),
                                            (200, "supportive_check_in")])
def test_payment_trouble_leads_to_supportive_outreach(trouble, days, expected):
    action = recommend_action(_features(lease_days_remaining=days, renewal_offer_overdue=days <= 90,
                                        **trouble),
                              _model(risk=90, confidence=0.2), LOW)
    assert action.action == expected
    assert "Supportive" in action.text


def test_no_action_is_punitive():  # QA-05
    for code, (text, *_) in ACTIONS.items():
        assert not FORBIDDEN.search(text), code


# Maintenance

def test_maintenance_replaces_a_routine_check_in():
    hvac = MaintenanceRisk("high", ["repeat HVAC issue"], "hvac")
    action = recommend_action(_features(lease_days_remaining=120), _model(risk=30), hvac)
    assert action.text == "Escalate HVAC inspection and resident check-in"
    assert action.intervention_cost == MAINTENANCE_ACTION_COST


def test_maintenance_and_retention_steps_stay_separate():
    leak = MaintenanceRisk("medium", ["unresolved issue"], "plumbing")
    action = recommend_action(_features(renewal_offer_overdue=True), _model(risk=60), leak)
    assert [s.kind for s in action.steps] == ["retention", "maintenance"]
    assert action.intervention_cost == PROGRAM_COST + MAINTENANCE_ACTION_COST
    assert action.rationale == ["lease ends within 90 days", "unresolved issue"]


def test_an_unnamed_category_is_called_maintenance():
    other = MaintenanceRisk("high", ["likely urgent other issue"], "other")
    action = recommend_action(_features(lease_days_remaining=120), _model(), other)
    assert action.text == "Escalate maintenance inspection and resident check-in"


# Every real snapshot (QA-05, QA-10)

def test_every_snapshot_gets_a_reviewable_recommendation(dataset, models):
    renewal_model, _ = models
    for f, _ in build_training_set(dataset.leases, dataset.units, dataset.events)[:2000]:
        row = asdict(f)
        action = recommend_action(row, renewal_risk(renewal_model, row), LOW)
        assert action.needs_human_approval and action.status == "pending_review"  # QA-10
        assert all(s.code in ACTIONS for s in action.steps)
        assert not FORBIDDEN.search(action.text)
        assert action.rationale
        if row["delinquency_flag"]:
            assert action.action.startswith("supportive_check_in")


def test_score_lease_returns_the_action(dataset, models):
    units = {u.unit_id: u for u in dataset.units}
    lease = dataset.leases[0]
    as_of = datetime.combine(lease.end_date - timedelta(days=60), time.min)
    out = score_lease(*models, lease, units[lease.unit_id], dataset.events, as_of)
    assert set(out) == {"renewal", "maintenance", "action", "roi"}
    assert out["action"].status == "pending_review"
