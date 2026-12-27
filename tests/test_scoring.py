import itertools
import random
import math
from dataclasses import asdict, replace
from datetime import datetime, time, timedelta
from time import perf_counter

import pytest

from app.schemas.models import Event
from training import train
from training.conventions import EXPECTED_FIX_DAYS
from training.features import build_features, build_training_set
from training.generate_synthetic import GeneratorConfig, generate
from training.scoring import (
    MAX_REASONS,
    NOTICE_CONFIDENCE,
    NOTICE_RISK,
    SIGNED_CONFIDENCE,
    SIGNED_RISK,
    expected_fix_days,
    history_factor,
    maintenance_risk,
    open_requests_at,
    renewal_risk,
    score_lease,
    stage_reliability,
)


@pytest.fixture(scope="module")
def dataset():
    return generate(GeneratorConfig(n_properties=8))


@pytest.fixture(scope="module")
def models(dataset):
    return (train.train_renewal(dataset.leases, dataset.units, dataset.events, folds=0),
            train.train_maintenance(dataset.events, folds=0))


@pytest.fixture(scope="module")
def units(dataset):
    return {u.unit_id: u for u in dataset.units}


def _first(dataset, event_type):
    return next(e for e in dataset.events if e.event_type == event_type)


def _lease(dataset, lease_id):
    return next(l for l in dataset.leases if l.lease_id == lease_id)


def test_signed_renewal_overrides_the_model(dataset, models, units):  # QA-01
    signed = _first(dataset, "renewal_signed")
    lease = _lease(dataset, signed.lease_id)
    out = score_lease(*models, lease, units[lease.unit_id], dataset.events,
                      signed.event_timestamp + timedelta(hours=1))
    assert (out["renewal"].risk, out["renewal"].basis) == (SIGNED_RISK, "fact")
    assert out["renewal"].confidence == SIGNED_CONFIDENCE


def test_notice_is_reported_as_a_fact(dataset, models, units):  # QA-02
    notice = _first(dataset, "notice_given")
    lease = _lease(dataset, notice.lease_id)
    out = score_lease(*models, lease, units[lease.unit_id], dataset.events,
                      notice.event_timestamp + timedelta(hours=1))
    assert (out["renewal"].risk, out["renewal"].basis, out["renewal"].probability) == (
        NOTICE_RISK, "fact", None)
    assert out["renewal"].reasons[0] == "notice given"
    assert out["renewal"].confidence == NOTICE_CONFIDENCE


def test_undecided_leases_get_a_model_score_with_reasons(dataset, models):  # QA-09
    renewal, _ = models
    for f, _ in build_training_set(dataset.leases, dataset.units, dataset.events)[:300]:
        r = renewal_risk(renewal, asdict(f))
        assert r.basis == "model" and 0 <= r.risk <= 100
        assert abs(r.risk - 100 * r.probability) <= 0.51  # probability is rounded too
        assert 0 < len(r.reasons) <= MAX_REASONS


# Confidence

MEASURED = {"by_days_remaining": {"270": {"auc": 0.65}, "90": {"auc": 0.73},
                                  "35": {"auc": 0.92}}}


@pytest.fixture(scope="module")
def measured(models):
    """The renewal model with cross-validation AUCs by days before lease end."""
    return replace(models[0], metrics=MEASURED)


def test_stage_reliability_is_how_far_above_a_coin_flip_the_model_ranked(measured):
    assert stage_reliability(measured, 90) == pytest.approx(2 * 0.73 - 1)
    assert stage_reliability(measured, 180) == pytest.approx(2 * 0.69 - 1)  # halfway 90-270
    assert stage_reliability(measured, 400) == pytest.approx(2 * 0.65 - 1)  # before the first point
    assert stage_reliability(measured, 10) == pytest.approx(2 * 0.92 - 1)  # after the last point


def test_history_factor_reaches_one_with_a_full_payment_window():
    assert history_factor(0) == 0
    assert history_factor(1) == pytest.approx(math.sqrt(1 / 6))
    assert history_factor(6) == history_factor(24) == 1


def _undecided(dataset):
    return [asdict(f) for f, _ in build_training_set(dataset.leases, dataset.units,
                                                     dataset.events)[:300]]


def test_every_model_score_has_a_confidence_between_0_and_1(dataset, measured):  # QA-09
    for row in _undecided(dataset):
        assert 0 <= renewal_risk(measured, row).confidence <= 1


def test_sparse_history_lowers_confidence(dataset, measured):  # QA-03
    for row in _undecided(dataset)[:50]:
        full = renewal_risk(measured, {**row, "months_observed": 12}).confidence
        one = renewal_risk(measured, {**row, "months_observed": 1}).confidence
        assert one < full and one <= 0.4


def test_confidence_rises_toward_lease_end_when_the_model_ranks_better_there(dataset, measured):
    row = _undecided(dataset)[0]
    far, mid, near = (renewal_risk(measured, {**row, "lease_days_remaining": d}).confidence
                      for d in (270, 90, 35))
    assert far < mid < near


def test_without_cross_validation_there_is_no_confidence_to_report(dataset, models):
    assert renewal_risk(models[0], _undecided(dataset)[0]).confidence is None


def test_a_lease_with_nothing_unusual_still_gets_a_reason(models):  # QA-09
    renewal, _ = models
    typical = {c.source: c.mean for c in renewal.columns if c.kind == "number"}
    row = {**typical, "lease_days_remaining": 105, "renewal_offer_sent": False,
           "renewal_offer_overdue": False, "offer_overdue_days": 0,
           "days_since_renewal_offer": None, "offered_rent_increase_pct": None,
           "delinquency_flag": False, "repeat_issue_flag": False,
           "renewal_signed": False, "notice_given": False}
    r = renewal_risk(renewal, row)
    assert r.basis == "model" and r.reasons


def test_reasons_are_true_for_the_lease(dataset, models):
    """A reason must describe the lease's actual situation, never just a weight's sign."""
    renewal, _ = models
    average = {c.name: c.mean for c in renewal.columns}
    for f, _ in build_training_set(dataset.leases, dataset.units, dataset.events):
        row = asdict(f)
        reasons = renewal_risk(renewal, row).reasons
        days = row["lease_days_remaining"]
        checks = {
            "long lease runway": days > 120,
            "lease ends within 90 days": days <= 90,
            "renewal offer not sent": row["renewal_offer_overdue"],
            "renewal not yet signed": days <= 90 and row["renewal_offer_sent"],
            "delinquency indicator": row["delinquency_flag"],
            "late payments earlier in the lease": (row["earlier_late_rate_this_lease"] or 0)
                                                  > average["earlier_late_rate_this_lease"],
            "returned payment": row["returned_payment_count_6m"] > 0,
            "consistent payments": (row["on_time_payment_rate_6m"] or 0)
                                   > average["on_time_payment_rate_6m"],
            "limited history": row["tenure_months"] < average["tenure_months"],
        }
        for reason, holds in checks.items():
            if reason in reasons:
                assert holds, (reason, row)


# Maintenance risk, hand-built

def _request(category="plumbing", repeat=False):
    return {"request_id": "req_x", "unit_id": "unit_1", "resident_id": "demo_1", "as_of": None,
            "category": category, "repeat_issue_flag": repeat, "hvac_peak_season": False,
            "unit_requests_90d": 0, "same_category_requests_180d": int(repeat),
            "unit_open_requests": 0, "unit_avg_days_to_complete": None,
            "unit_urgent_requests_365d": 0}


def test_no_open_requests_is_low_risk(models):
    assert maintenance_risk(models[1], [], requests_90d=3) == maintenance_risk(models[1], [])
    assert maintenance_risk(models[1], []).level == "low"


def test_request_within_its_expected_fix_time_is_low_risk(models):
    request = _request()
    expected = expected_fix_days(models[1], request)
    assert min(EXPECTED_FIX_DAYS.values()) <= expected <= max(EXPECTED_FIX_DAYS.values())
    assert maintenance_risk(models[1], [(request, expected * 0.9)]).level == "low"


def test_overdue_routine_request_is_medium_risk(models):
    request = _request("other")
    risk = maintenance_risk(models[1], [(request, expected_fix_days(models[1], request) * 3)],
                            requests_90d=1)
    assert risk.level == "medium"
    assert risk.reasons == ["open issue aging"]


def test_overdue_repeat_issue_is_high_risk(models):  # QA-04
    request = _request("hvac", repeat=True)
    risk = maintenance_risk(models[1], [(request, expected_fix_days(models[1], request) * 1.5)],
                            requests_90d=3)
    assert risk.level == "high"
    assert {"repeat HVAC issue", "unresolved issue", "multiple requests in 90 days"} <= set(risk.reasons)


_ids = itertools.count(1)


def _event(event_type, at, request_id, **payload):
    return Event(event_id=f"evt_{next(_ids)}", event_type=event_type, event_timestamp=at,
                 resident_id="demo_1", property_id="prop_1", unit_id="unit_1", lease_id="lease_1",
                 payload={"request_id": request_id, **payload})


def test_open_requests_are_the_ones_not_completed_by_the_scoring_time():
    now = datetime(2025, 6, 1, 12)
    events = [
        _event("maintenance_requested", now - timedelta(days=10), "req_done", category="plumbing",
               repeat_issue_flag=False),
        _event("maintenance_completed", now - timedelta(days=8), "req_done", category="plumbing",
               urgency="low", resolution_category="repair_completed", days_to_complete=2.0),
        _event("maintenance_requested", now - timedelta(days=4), "req_open", category="hvac",
               repeat_issue_flag=True),
        _event("maintenance_completed", now + timedelta(days=1), "req_open", category="hvac",
               urgency="high", resolution_category="repair_completed", days_to_complete=5.0),
    ]
    open_now = open_requests_at(events, "unit_1", now)
    assert [(r["request_id"], round(days, 3)) for r, days in open_now] == [("req_open", 4.0)]


def test_scoring_one_lease_is_fast(dataset, models, units):
    """The agreement asks for p95 < 500 ms per resident for the whole API call."""
    rng = random.Random(0)
    timings = []
    for lease in rng.sample(dataset.leases, 40):
        as_of = datetime.combine(lease.start_date + timedelta(days=rng.randint(0, 364)), time.min)
        start = perf_counter()
        score_lease(*models, lease, units[lease.unit_id], dataset.events, as_of)
        timings.append(perf_counter() - start)
    assert sorted(timings)[int(len(timings) * 0.95) - 1] < 0.1
