import random
from dataclasses import asdict, fields
from datetime import date, datetime, timedelta
from decimal import Decimal
from time import perf_counter

import pytest

from app.schemas.models import Event, Lease, LeaseStatus, Unit
from training.features import (
    LeaseFeatures,
    build_features,
    build_training_set,
    label,
    prediction_cutoff,
)
from training.conventions import SNAPSHOT_DAYS_BEFORE_END
from training.generate_synthetic import GeneratorConfig, generate

OUTCOME_EVENTS = {"renewal_signed", "notice_given"}


@pytest.fixture(scope="module")
def dataset():
    return generate(GeneratorConfig(n_properties=4))


@pytest.fixture(scope="module")
def labeled_leases(dataset):
    return [l for l in dataset.leases if label(l) is not None]


def _features_for(dataset, lease, events):
    unit = next(u for u in dataset.units if u.unit_id == lease.unit_id)
    return build_features(lease, unit, events)


def test_snapshots_with_a_known_outcome_are_not_training_rows(dataset, labeled_leases):
    """A signed renewal or a notice settles the outcome; scoring uses a rule for those."""
    kept = {(f.lease_id, f.lease_days_remaining)
            for f, _ in build_training_set(dataset.leases, dataset.units, dataset.events)}
    decided = {}
    for e in dataset.events:
        if e.event_type in OUTCOME_EVENTS:
            decided[e.lease_id] = min(decided.get(e.lease_id, e.event_timestamp), e.event_timestamp)
    dropped = 0
    for lease in labeled_leases:
        for days in SNAPSHOT_DAYS_BEFORE_END:
            known = decided.get(lease.lease_id, datetime.max) < prediction_cutoff(lease, days)
            assert ((lease.lease_id, days) in kept) == (not known), (lease.lease_id, days)
            dropped += known
    assert dropped > 0


def test_features_ignore_everything_after_cutoff(dataset, labeled_leases):
    for lease in labeled_leases[:60]:
        cutoff = prediction_cutoff(lease)
        past_only = [e for e in dataset.events if e.event_timestamp < cutoff]
        assert _features_for(dataset, lease, dataset.events) == _features_for(dataset, lease, past_only)


def test_features_do_not_depend_on_lease_status(dataset, labeled_leases):
    for lease in labeled_leases[:30]:
        variants = {
            _features_for(dataset, lease.model_copy(update={"status": s}), dataset.events)
            for s in LeaseStatus
        }
        assert len(variants) == 1


def test_label_is_not_a_feature():
    names = {f.name for f in fields(LeaseFeatures)}
    assert not names & {"status", "label", "renewed", "non_renewed"}


def test_training_set_excludes_unknown_outcomes(dataset):
    rows = build_training_set(dataset.leases, dataset.units, dataset.events)
    active = {l.lease_id for l in dataset.leases if l.status == LeaseStatus.ACTIVE}
    assert rows and not {f.lease_id for f, _ in rows} & active
    assert {y for _, y in rows} == {0, 1}
    for f, _ in rows:
        assert f.lease_days_remaining in SNAPSHOT_DAYS_BEFORE_END
        assert not f.renewal_signed and not f.notice_given


def test_training_set_matches_single_lease_scoring(dataset, labeled_leases):
    """The grouped events used in training give the same result as scoring with every event."""
    rows = {(f.lease_id, f.as_of): f
            for f, _ in build_training_set(dataset.leases, dataset.units, dataset.events)}
    units = {u.unit_id: u for u in dataset.units}
    leases = {l.lease_id: l for l in labeled_leases}
    for lease_id, as_of in list(rows)[:200]:
        lease = leases[lease_id]
        assert rows[lease_id, as_of] == build_features(lease, units[lease.unit_id], dataset.events, as_of)


# Scoring at any date, the way the API will in production

def _random_scoring_dates(dataset, n_leases=100, per_lease=3, seed=0):
    rng = random.Random(seed)
    for lease in rng.sample(dataset.leases, min(n_leases, len(dataset.leases))):
        for _ in range(per_lease):
            day = lease.start_date + timedelta(days=rng.randint(0, 364))
            yield lease, datetime.combine(day, datetime.min.time())


def test_features_at_any_scoring_date_ignore_the_future(dataset):
    units = {u.unit_id: u for u in dataset.units}
    for lease, as_of in _random_scoring_dates(dataset):
        past = [e for e in dataset.events if e.event_timestamp < as_of]
        unit = units[lease.unit_id]
        assert (build_features(lease, unit, dataset.events, as_of=as_of)
                == build_features(lease, unit, past, as_of=as_of)), (lease.lease_id, as_of)


def test_known_facts_are_correct_at_any_scoring_date(dataset):
    """renewal_signed / notice_given / lease_days_remaining reflect what is known that day."""
    units = {u.unit_id: u for u in dataset.units}
    for lease, as_of in _random_scoring_dates(dataset):
        f = build_features(lease, units[lease.unit_id], dataset.events, as_of=as_of)
        known = {e.event_type for e in dataset.events
                 if e.lease_id == lease.lease_id and e.event_timestamp < as_of}
        assert f.renewal_signed == ("renewal_signed" in known)
        assert f.notice_given == ("notice_given" in known)
        assert f.lease_days_remaining == (lease.end_date - (as_of - timedelta(days=1)).date()).days


def test_single_lease_feature_latency(dataset):
    """The agreement asks for p95 < 500 ms per resident for the whole API call;
    feature building should use only a small slice of that budget."""
    lease = dataset.leases[0]
    unit = next(u for u in dataset.units if u.unit_id == lease.unit_id)
    timings = []
    for _ in range(40):
        start = perf_counter()
        build_features(lease, unit, dataset.events, as_of=prediction_cutoff(lease))
        timings.append(perf_counter() - start)
    timings.sort()
    assert timings[int(len(timings) * 0.95) - 1] < 0.05


# Hand-built scenarios around the cutoff

UNIT = Unit(unit_id="unit_1", property_id="prop_1", bedrooms=1, market_rent=Decimal("1000"))
LEASE = Lease(lease_id="lease_1", unit_id="unit_1", resident_id="demo_1",
              start_date=date(2025, 1, 1), end_date=date(2025, 12, 31),
              monthly_rent=Decimal("1000"), status=LeaseStatus.RENEWED)
CUTOFF = prediction_cutoff(LEASE)  # 2025-10-03 00:00


def _event(kind, when, **payload):
    return Event(event_id=f"{kind}-{when.isoformat()}", event_type=kind, event_timestamp=when,
                 resident_id="demo_1", property_id="prop_1", unit_id="unit_1",
                 lease_id="lease_1", payload=payload)


def _charges(months):
    return [_event("rent_charged", datetime(2025, m, 1), due_date=date(2025, m, 1).isoformat(),
                   amount_due=1000.0) for m in months]


CHARGES = _charges(range(1, 11))  # Jan-Oct are all charged before the cutoff


def _payment(pid, due, paid_at, amount_paid=1000.0):
    return _event("payment", paid_at, payment_id=pid, due_date=due.isoformat(),
                  amount_due=1000.0, amount_paid=amount_paid, days_late=(paid_at.date() - due).days)


def _delinquency(due):
    return _event("delinquency", datetime.combine(due + timedelta(days=15), datetime.min.time()),
                  due_date=due.isoformat(), days_past_due=15, amount_outstanding=1000.0)


def _on_time(months):
    return [_payment(f"pay_{m}", date(2025, m, 1), datetime(2025, m, 2, 9)) for m in months]


def _build(events, lease=LEASE, charges=CHARGES):
    return build_features(lease, UNIT, charges + events)


def test_prediction_point_is_end_of_day_90_days_before_lease_end():
    assert CUTOFF == datetime(2025, 10, 3)
    assert (LEASE.end_date - (CUTOFF - timedelta(seconds=1)).date()).days == 90


def test_returned_payment_only_counts_once_return_is_visible():
    pay = _payment("pay_9", date(2025, 9, 1), datetime(2025, 9, 2, 9))
    returned = _event("payment_returned", CUTOFF + timedelta(hours=1),
                      payment_id="pay_9", due_date="2025-09-01", amount=1000.0)
    f = _build(_on_time(range(1, 9)) + [pay, returned])
    assert f.returned_payment_count_6m == 0
    assert f.on_time_payment_rate_6m == 1.0

    returned_before = returned.model_copy(update={"event_timestamp": CUTOFF - timedelta(hours=1)})
    f = _build(_on_time(range(1, 9)) + [pay, returned_before])
    assert f.returned_payment_count_6m == 1
    assert f.unpaid_at_cutoff_count == 1


def test_payment_arriving_after_cutoff_is_unpaid_at_cutoff():
    # Jan-Aug paid on time, September's rent arrives after T, October is still in grace.
    events = _on_time(range(1, 9)) + [
        _payment("pay_9", date(2025, 9, 1), CUTOFF + timedelta(days=3)),
        _delinquency(date(2025, 9, 1)),
    ]
    f = _build(events)
    assert f.unpaid_at_cutoff_count == 1
    assert f.on_time_payment_rate_6m == pytest.approx(5 / 6, abs=1e-4)
    assert f.delinquency_flag


def test_delinquency_clears_once_paid_in_full():
    events = _on_time(range(1, 9)) + [
        _delinquency(date(2025, 9, 1)),
        _payment("pay_9", date(2025, 9, 1), datetime(2025, 9, 20, 9)),
    ]
    assert not _build(events).delinquency_flag


def test_rent_still_in_grace_period_is_not_judged():
    # Rent due 2025-10-01 is only 2 days old at T, so it can't be judged on time or late yet.
    f = _build(_on_time(range(1, 10)))
    assert f.months_observed == 9
    assert f.unpaid_at_cutoff_count == 0
    assert f.on_time_payment_rate_6m == 1.0


def test_rent_paid_early_in_grace_period_is_judged():
    f = _build(_on_time(range(1, 10)) + [
        _payment("pay_10", date(2025, 10, 1), datetime(2025, 10, 1, 9))])
    assert f.months_observed == 10


def test_due_dates_come_from_rent_charges():
    # No rent_charged events means nothing was owed, so nothing can be judged.
    f = build_features(LEASE, UNIT, _on_time(range(1, 10)))
    assert f.months_observed == 0 and f.on_time_payment_rate_6m is None


def test_months_observed_is_full_history_not_capped_at_window():
    """KeyPath's monthsObserved means usable history (S05 = 18, S07 = 1); it drives confidence."""
    assert _build(_on_time(range(1, 10))).months_observed == 9

    new_resident = LEASE.model_copy(update={"start_date": date(2025, 9, 1)})
    move_in = _event("move_in", datetime(2025, 9, 1, 9))
    f = _build([move_in] + _on_time([9]), lease=new_resident, charges=_charges([9, 10]))
    assert f.months_observed == 1


def test_payment_window_is_always_last_six_judged_due_dates():
    late = _payment("pay_2", date(2025, 2, 1), datetime(2025, 2, 20, 9))  # outside the window
    f = _build([late] + _on_time([1] + list(range(3, 10))))
    assert f.on_time_payment_rate_6m == 1.0
    assert f.avg_days_late_6m == 1.0


def test_earlier_late_rate_remembers_lateness_older_than_the_window():
    # January paid 19 days late, February never paid, March to September on time.
    late = _payment("pay_1", date(2025, 1, 1), datetime(2025, 1, 20, 9))
    f = _build([late] + _on_time(range(3, 10)))
    assert f.on_time_payment_rate_6m == 1.0  # the window is April to September
    # January to March are earlier. February is never paid: delinquency covers that.
    assert f.earlier_late_rate_this_lease == round(1 / 3, 4)


def test_late_payments_in_the_window_are_not_counted_again():
    late = _payment("pay_9", date(2025, 9, 1), datetime(2025, 9, 20, 9))
    f = _build(_on_time(range(1, 9)) + [late])
    assert f.on_time_payment_rate_6m == pytest.approx(5 / 6, abs=1e-4)
    assert f.earlier_late_rate_this_lease == 0.0


def test_late_payments_on_a_previous_lease_do_not_count():
    previous = [e.model_copy(update={"lease_id": "lease_0"}) for e in _charges([1, 2])]
    late = [_payment(f"pay_{m}", date(2025, m, 1), datetime(2025, m, 20, 9)) for m in (1, 2)]
    f = _build(late + _on_time(range(3, 10)), charges=previous + CHARGES[2:])
    assert f.earlier_late_rate_this_lease == 0.0  # only March is this lease's and earlier


def test_earlier_late_rate_is_empty_until_the_lease_has_earlier_due_dates():
    f = _build(_on_time(range(1, 7)), charges=_charges(range(1, 7)))
    assert f.months_observed == 6 and f.earlier_late_rate_this_lease is None


def test_partial_payment_within_grace_is_not_on_time():
    events = _on_time(range(1, 9)) + [
        _payment("pay_9", date(2025, 9, 1), datetime(2025, 9, 2, 9), amount_paid=400.0),
        _delinquency(date(2025, 9, 1)),
    ]
    f = _build(events)
    assert f.partial_payment_count_6m == 1
    assert f.on_time_payment_rate_6m == pytest.approx(5 / 6, abs=1e-4)
    assert f.delinquency_flag


def test_split_payment_counts_as_paid_when_total_reaches_amount_due():
    events = _on_time(range(1, 9)) + [
        _payment("pay_9a", date(2025, 9, 1), datetime(2025, 9, 1, 9), amount_paid=600.0),
        _payment("pay_9b", date(2025, 9, 1), datetime(2025, 9, 3, 9), amount_paid=400.0),
    ]
    f = _build(events)
    assert f.on_time_payment_rate_6m == 1.0
    assert f.partial_payment_count_6m == 0
    assert not f.delinquency_flag


def test_reward_history_counts_trailing_90_days():
    reward = dict(trigger_event_type="on_time_payment", reward_type="cash_equivalent",
                  reward_amount=25.0)
    events = [_event("reward_eligible", datetime(2025, m, 2, 10), **reward) for m in range(5, 10)]
    events.append(_event("reward_eligible", CUTOFF + timedelta(hours=1), **reward))
    f = _build(events)
    assert f.reward_eligible_event_count_90d == 2  # Aug, Sep (the window starts Jul 5)
    assert f.historical_reward_amount_90d == 50.0


def test_open_maintenance_reports_age_not_completion_time():
    opened = _event("maintenance_requested", CUTOFF - timedelta(days=10),
                    request_id="MR1", category="hvac", repeat_issue_flag=False)
    closed = _event("maintenance_completed", CUTOFF + timedelta(days=5),
                    request_id="MR1", category="hvac", urgency="medium", days_to_complete=15.0)
    f = build_features(LEASE, UNIT, [opened, closed])
    assert f.open_request_count == 1
    assert f.max_unresolved_days == 10
    assert f.avg_days_to_complete is None


def test_latest_offer_wins_regardless_of_event_order():
    first = _event("renewal_offered", CUTOFF - timedelta(days=20),
                   current_rent=1000.0, offered_rent=1080.0)
    revised = _event("renewal_offered", CUTOFF - timedelta(days=2),
                     current_rent=1000.0, offered_rent=1030.0)
    f = build_features(LEASE, UNIT, [revised, first])
    assert f.offered_rent_increase_pct == pytest.approx(0.03)


def test_renewal_offer_on_prediction_day_is_visible():
    offer = _event("renewal_offered", CUTOFF - timedelta(hours=3),
                   current_rent=1000.0, offered_rent=1050.0)
    f = build_features(LEASE, UNIT, [offer])
    assert f.renewal_offer_sent and f.offered_rent_increase_pct == pytest.approx(0.05)


def test_offer_becomes_overdue_once_lease_end_is_within_90_days():
    f = build_features(LEASE, UNIT, [])  # 90 days before end, no offer
    assert f.renewal_offer_overdue and f.offer_overdue_days == 0
    assert f.days_since_renewal_offer is None
    f = build_features(LEASE, UNIT, [], as_of=prediction_cutoff(LEASE, 70))
    assert f.renewal_offer_overdue and f.offer_overdue_days == 20
    f = build_features(LEASE, UNIT, [], as_of=prediction_cutoff(LEASE, 120))
    assert not f.renewal_offer_overdue and f.offer_overdue_days == 0


def test_days_since_offer_counts_to_the_last_visible_day():
    offer = _event("renewal_offered", datetime(2025, 9, 1, 10), current_rent=1000.0,
                   offered_rent=1040.0)
    f = build_features(LEASE, UNIT, [offer], as_of=prediction_cutoff(LEASE, 60))  # sees Nov 1
    assert f.days_since_renewal_offer == 61
    assert not f.renewal_offer_overdue and f.offer_overdue_days == 0


def test_features_are_json_serializable(dataset, labeled_leases):
    import json
    f = _features_for(dataset, labeled_leases[0], dataset.events)
    json.dumps(asdict(f), default=str)
