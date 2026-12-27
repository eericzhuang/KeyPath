from decimal import Decimal

import pytest

from training.generate_synthetic import (
    GeneratorConfig,
    add_months,
    generate,
    write_jsonl,
)


def _resident_months(dataset, config):
    sim_end = add_months(config.start_date, config.months)
    total = 0
    for lease in dataset.leases:
        month = lease.start_date
        while month <= lease.end_date and month < sim_end:
            total += 1
            month = add_months(month, 1)
    return total


def test_same_seed_produces_identical_output(tmp_path):
    write_jsonl(generate(GeneratorConfig(seed=7)), tmp_path / "a")
    write_jsonl(generate(GeneratorConfig(seed=7)), tmp_path / "b")
    for f in sorted((tmp_path / "a").iterdir()):
        assert f.read_bytes() == (tmp_path / "b" / f.name).read_bytes()


def test_different_seeds_differ():
    assert generate(GeneratorConfig(seed=1)).leases != generate(GeneratorConfig(seed=2)).leases


def test_default_config_meets_resident_month_target():
    config = GeneratorConfig()
    assert _resident_months(generate(config), config) >= 10_000


def test_foreign_keys_resolve():
    d = generate(GeneratorConfig(n_properties=3))
    property_ids = {p.property_id for p in d.properties}
    unit_ids = {u.unit_id for u in d.units}
    resident_ids = {r.resident_id for r in d.residents}
    lease_ids = {l.lease_id for l in d.leases}

    assert all(u.property_id in property_ids for u in d.units)
    assert all(l.unit_id in unit_ids and l.resident_id in resident_ids for l in d.leases)
    for e in d.events:
        assert e.property_id in property_ids
        assert e.unit_id in unit_ids
        assert e.resident_id in resident_ids
        assert e.lease_id is None or e.lease_id in lease_ids


def test_first_leases_start_within_the_spread():
    for spread in (2, 11):
        config = GeneratorConfig(n_properties=3, first_lease_spread_months=spread)
        d = generate(config)
        first = {}
        for lease in sorted(d.leases, key=lambda l: l.start_date):
            first.setdefault(lease.unit_id, lease.start_date)
        latest = add_months(config.start_date, spread)
        assert all(config.start_date <= start <= latest for start in first.values())
        assert max(first.values()) == latest


def test_nothing_emitted_outside_simulation_window():
    config = GeneratorConfig(n_properties=3)
    d = generate(config)
    sim_end = add_months(config.start_date, config.months)
    assert all(config.start_date <= e.event_timestamp.date() < sim_end for e in d.events)


def test_leases_have_all_outcomes_and_active_only_past_window():
    config = GeneratorConfig(n_properties=3)
    d = generate(config)
    sim_end = add_months(config.start_date, config.months)
    statuses = {l.status.value for l in d.leases}
    assert statuses == {"active", "renewed", "non_renewed"}
    for lease in d.leases:
        assert (lease.status.value == "active") == (lease.end_date >= sim_end)


def test_units_never_double_booked():
    d = generate(GeneratorConfig(n_properties=3))
    by_unit = {}
    for lease in d.leases:
        by_unit.setdefault(lease.unit_id, []).append(lease)
    for leases in by_unit.values():
        leases.sort(key=lambda l: l.start_date)
        for prev, nxt in zip(leases, leases[1:]):
            assert nxt.start_date > prev.end_date


def test_maintenance_request_does_not_reveal_urgency():
    """Urgency is the maintenance-risk prediction target, so it must not be an input."""
    d = generate(GeneratorConfig(n_properties=3))
    requests = [e for e in d.events if e.event_type == "maintenance_requested"]
    assert requests
    assert all("urgency" not in e.payload for e in requests)


def test_completed_maintenance_carries_urgency_label():
    d = generate(GeneratorConfig(n_properties=3))
    completed = [e for e in d.events if e.event_type == "maintenance_completed"]
    assert completed
    assert {e.payload["urgency"] for e in completed} <= {"low", "medium", "high", "emergency"}


def test_urgency_is_learnable_from_request_time_signals():
    d = generate(GeneratorConfig())
    by_category = {}
    for e in d.events:
        if e.event_type == "maintenance_completed":
            by_category.setdefault(e.payload["category"], []).append(
                e.payload["urgency"] in ("high", "emergency"))
    rate = {c: sum(v) / len(v) for c, v in by_category.items()}
    assert rate["electrical"] > rate["other"] + 0.15
    assert rate["hvac"] > rate["appliance"] + 0.15


def test_event_timestamps_have_minute_precision():
    d = generate(GeneratorConfig(n_properties=3))
    assert all(e.event_timestamp.second == 0 and e.event_timestamp.microsecond == 0
               for e in d.events)


# Contract with the KeyPath Resident Event & Data Dictionary (our snake_case naming).
EVENT_PAYLOAD_KEYS = {
    "move_in": set(),
    "notice_given": {"expected_move_out_date"},
    "move_out": set(),
    "rent_charged": {"due_date", "amount_due"},
    "payment": {"payment_id", "due_date", "amount_due", "amount_paid", "days_late"},
    "payment_returned": {"payment_id", "due_date", "amount"},
    "delinquency": {"due_date", "days_past_due", "amount_outstanding"},
    "maintenance_requested": {"request_id", "category", "repeat_issue_flag"},
    "maintenance_completed": {"request_id", "category", "resolution_category", "urgency",
                              "days_to_complete"},
    "renewal_offered": {"current_rent", "offered_rent", "proposed_start_date"},
    "renewal_signed": {"new_rent", "new_lease_end_date"},
    "reward_eligible": {"trigger_event_type", "reward_type", "reward_amount"},
}


def test_all_twelve_keypath_events_are_generated_with_their_payloads():
    d = generate(GeneratorConfig(n_properties=5))
    assert {e.event_type for e in d.events} == set(EVENT_PAYLOAD_KEYS)
    for e in d.events:
        assert set(e.payload) == EVENT_PAYLOAD_KEYS[e.event_type], e


def test_every_event_identifies_resident_property_unit_and_lease():
    d = generate(GeneratorConfig(n_properties=3))
    assert all(e.resident_id and e.property_id and e.unit_id and e.lease_id for e in d.events)


def test_amounts_are_json_numbers(tmp_path):
    import json
    write_jsonl(generate(GeneratorConfig(n_properties=2)), tmp_path)
    lease = json.loads((tmp_path / "leases.jsonl").read_text().splitlines()[0])
    unit = json.loads((tmp_path / "units.jsonl").read_text().splitlines()[0])
    assert isinstance(lease["monthly_rent"], float) and isinstance(unit["market_rent"], float)
    for line in (tmp_path / "events.jsonl").read_text().splitlines():
        p = json.loads(line)["payload"]
        for key in ("amount_due", "amount_paid", "amount", "amount_outstanding", "current_rent",
                    "offered_rent", "new_rent", "reward_amount"):
            if key in p:
                assert isinstance(p[key], (int, float)), (key, p)


def test_ids_use_dictionary_style_prefixes():
    d = generate(GeneratorConfig(n_properties=2))
    assert all(p.property_id.startswith("prop_") for p in d.properties)
    assert all(u.unit_id.startswith("unit_") for u in d.units)
    assert all(r.resident_id.startswith("demo_") for r in d.residents)
    assert all(l.lease_id.startswith("lease_") for l in d.leases)
    assert all(e.event_id.startswith("evt_") for e in d.events)


def test_rent_is_charged_every_lease_month():
    config = GeneratorConfig(n_properties=3)
    d = generate(config)
    sim_end = add_months(config.start_date, config.months)
    charged = {(e.lease_id, e.payload["due_date"]) for e in d.events if e.event_type == "rent_charged"}
    for lease in d.leases:
        month = lease.start_date
        while month <= lease.end_date and month < sim_end:
            assert (lease.lease_id, month.isoformat()) in charged
            month = add_months(month, 1)


def test_delinquency_raised_only_when_not_paid_in_full_after_15_days():
    from datetime import date, timedelta
    d = generate(GeneratorConfig(n_properties=5))
    paid = {}
    for e in d.events:
        if e.event_type == "payment":
            paid.setdefault((e.lease_id, e.payload["due_date"]), []).append(e)
    returned = {e.payload["payment_id"] for e in d.events if e.event_type == "payment_returned"}
    delinquent = {(e.lease_id, e.payload["due_date"]) for e in d.events if e.event_type == "delinquency"}
    for e in d.events:
        if e.event_type != "rent_charged":
            continue
        key = (e.lease_id, e.payload["due_date"])
        flag_day = date.fromisoformat(e.payload["due_date"]) + timedelta(days=15)
        if flag_day >= add_months(GeneratorConfig().start_date, GeneratorConfig().months):
            continue
        paid_by_flag = sum((Decimal(str(p.payload["amount_paid"])) for p in paid.get(key, [])
                            if p.payload["payment_id"] not in returned
                            and p.event_timestamp.date() < flag_day), Decimal(0))
        assert (key in delinquent) == (paid_by_flag < Decimal(str(e.payload["amount_due"]))), key


# Behaviors behind the KeyPath scenarios (S02 no offer yet, S03 declining payments,
# S09 reward candidate). Checked on the default seed.

@pytest.fixture(scope="module")
def default_dataset():
    return generate(GeneratorConfig())


def _labeled_by_lease(d):
    events = {}
    for e in d.events:
        events.setdefault(e.lease_id, []).append(e)
    return [(l, events.get(l.lease_id, [])) for l in d.leases if l.status.value != "active"]


def _non_renewal_rate(rows):
    return sum(l.status.value == "non_renewed" for l, _ in rows) / len(rows)


def _offer_days(lease, events):
    offers = [e for e in events if e.event_type == "renewal_offered"]
    return (lease.end_date - offers[0].event_timestamp.date()).days if offers else None


def test_some_renewal_offers_are_late_or_never_sent(default_dataset):
    days = [_offer_days(l, ev) for l, ev in _labeled_by_lease(default_dataset)]
    assert all(d is None or 60 <= d <= 120 for d in days)
    not_sent_by_t = sum(d is None or d <= 90 for d in days) / len(days)
    assert 0.15 < not_sent_by_t < 0.4


def test_missing_offer_makes_non_renewal_more_likely(default_dataset):
    rows = _labeled_by_lease(default_dataset)
    no_offer = [r for r in rows if _offer_days(*r) is None]
    normal = [r for r in rows if (_offer_days(*r) or 0) >= 75]
    assert _non_renewal_rate(no_offer) > _non_renewal_rate(normal) + 0.1


def test_signing_follows_the_offer_and_notices_come_30_to_60_days_before_end(default_dataset):
    for lease, events in _labeled_by_lease(default_dataset):
        offered = [e.event_timestamp.date() for e in events if e.event_type == "renewal_offered"]
        for e in events:
            days_before_end = (lease.end_date - e.event_timestamp.date()).days
            if e.event_type == "notice_given":
                assert 30 <= days_before_end <= 60
            if e.event_type == "renewal_signed":
                assert days_before_end >= 30
                if offered:
                    assert 5 <= (e.event_timestamp.date() - offered[0]).days <= 45
                else:
                    assert days_before_end <= 60


def test_leases_still_undecided_near_the_end_mostly_leave(default_dataset):
    """Behind S10: renewers sign soon after the offer, so silence near the end is a signal."""
    undecided = []
    for lease, events in _labeled_by_lease(default_dataset):
        decided = [e.event_timestamp.date() for e in events
                   if e.event_type in ("renewal_signed", "notice_given")]
        if all((lease.end_date - d).days < 45 for d in decided):
            undecided.append((lease, events))
    assert len(undecided) > 30
    assert _non_renewal_rate(undecided) > 0.65


def test_some_residents_show_declining_payments(default_dataset):
    declining = 0
    rows = _labeled_by_lease(default_dataset)
    for lease, events in rows:
        late = [(e.event_timestamp.date() - lease.start_date).days >= 180
                for e in events if e.event_type == "payment" and e.payload["days_late"] > 4]
        on_time_first = sum(1 for e in events if e.event_type == "payment"
                            and e.payload["days_late"] <= 4
                            and (e.event_timestamp.date() - lease.start_date).days < 180)
        if on_time_first >= 5 and sum(late) >= 4:  # mostly on time, then mostly late
            declining += 1
    assert declining / len(rows) > 0.02


def test_rewards_make_renewal_more_likely_for_on_time_payers(default_dataset):
    on_time = [(l, ev) for l, ev in _labeled_by_lease(default_dataset)
               if not any(e.event_type == "delinquency"
                          or (e.event_type == "payment" and e.payload["days_late"] > 4) for e in ev)]
    rewarded = [r for r in on_time if any(e.event_type == "reward_eligible" for e in r[1])]
    not_rewarded = [r for r in on_time if r not in rewarded]
    assert _non_renewal_rate(rewarded) < _non_renewal_rate(not_rewarded) - 0.05


def test_rent_still_owed_makes_non_renewal_more_likely(default_dataset):
    """Behind S03: a delinquency that never clears is a renewal-risk signal."""
    paid, due_amounts = {}, {}
    returned = {e.payload["payment_id"] for e in default_dataset.events if e.event_type == "payment_returned"}
    for e in default_dataset.events:
        key = (e.resident_id, e.payload.get("due_date"))
        if e.event_type == "rent_charged":
            due_amounts[key] = Decimal(str(e.payload["amount_due"]))
        elif e.event_type == "payment" and e.payload["payment_id"] not in returned:
            paid[key] = paid.get(key, Decimal(0)) + Decimal(str(e.payload["amount_paid"]))
    owed = {}  # resident -> earliest due date never paid in full
    for (resident, due), amount in due_amounts.items():
        if paid.get((resident, due), Decimal(0)) < amount:
            owed[resident] = min(owed.get(resident, due), due)

    rows = _labeled_by_lease(default_dataset)
    owing = [(l, ev) for l, ev in rows
             if l.resident_id in owed and owed[l.resident_id] < l.end_date.isoformat()]
    clear = [r for r in rows if r not in owing]
    assert len(owing) > 30
    assert _non_renewal_rate(owing) > _non_renewal_rate(clear) + 0.1
