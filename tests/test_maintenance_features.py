import itertools
import json
import random
from dataclasses import asdict, fields
from datetime import datetime, timedelta

import pytest

from app.schemas.models import Event
from training.generate_synthetic import GeneratorConfig, generate
from training.maintenance_features import (
    URGENCIES,
    RequestFeatures,
    build_request_features,
    build_training_set,
    urgency_label,
)

OUTCOME_FIELDS = {"urgency", "days_to_complete", "resolution_category", "completed_at", "label"}


@pytest.fixture(scope="module")
def dataset():
    return generate(GeneratorConfig(n_properties=4))


@pytest.fixture(scope="module")
def requests(dataset):
    reqs = [e for e in dataset.events if e.event_type == "maintenance_requested"]
    return random.Random(0).sample(reqs, min(150, len(reqs)))


def test_training_set_has_one_row_per_completed_request(dataset):
    rows = build_training_set(dataset.events)
    completed = {e.payload["request_id"] for e in dataset.events if e.event_type == "maintenance_completed"}
    opened = {e.payload["request_id"] for e in dataset.events if e.event_type == "maintenance_requested"}
    assert [f.request_id for f, _ in rows] == [r for r in (e.payload["request_id"] for e in dataset.events
                                                          if e.event_type == "maintenance_requested")
                                               if r in completed]
    assert opened - completed, "expected some requests still open at the end of the data"
    assert {y for _, y in rows} == set(URGENCIES)


def test_features_ignore_the_outcome_and_everything_after_opening(dataset, requests):
    for request in requests:
        before = [e for e in dataset.events if e.event_timestamp < request.event_timestamp]
        assert build_request_features(request, dataset.events) == build_request_features(request, before)


def test_changing_the_label_does_not_change_features(dataset, requests):
    for request in requests[:40]:
        rid = request.payload["request_id"]
        flipped = [e.model_copy(update={"payload": {**e.payload, "urgency": "emergency",
                                                    "days_to_complete": 0.1}})
                   if e.event_type == "maintenance_completed" and e.payload["request_id"] == rid else e
                   for e in dataset.events]
        assert build_request_features(request, flipped) == build_request_features(request, dataset.events)


def test_outcome_fields_are_not_features():
    assert not {f.name for f in fields(RequestFeatures)} & OUTCOME_FIELDS


def test_training_set_matches_single_request_scoring(dataset):
    rows = {f.request_id: f for f, _ in build_training_set(dataset.events)}
    requests = {e.payload["request_id"]: e for e in dataset.events if e.event_type == "maintenance_requested"}
    for rid in list(rows)[:60]:
        assert rows[rid] == build_request_features(requests[rid], dataset.events)


# Hand-built cases
_ids = itertools.count(1)
T0 = datetime(2025, 7, 15, 10, 0)


def _event(event_type, at, request_id, unit_id="unit_1", **payload):
    return Event(event_id=f"evt_{next(_ids)}", event_type=event_type, event_timestamp=at,
                 resident_id="demo_1", property_id="prop_1", unit_id=unit_id, lease_id="lease_1",
                 payload={"request_id": request_id, **payload})


def _request(request_id, at, category="plumbing", repeat=False, unit_id="unit_1"):
    return _event("maintenance_requested", at, request_id, unit_id,
                  category=category, repeat_issue_flag=repeat)


def _completed(request_id, at, urgency, category="plumbing"):
    return _event("maintenance_completed", at, request_id, category=category, urgency=urgency,
                  resolution_category="repair_completed", days_to_complete=0.0)


def _days(n):
    return timedelta(days=n)


def test_unit_history_windows_and_visibility():
    events = [
        _request("req_old", T0 - _days(400), "electrical"),  # outside the 365-day history
        _completed("req_old", T0 - _days(399), "emergency", "electrical"),
        _request("req_1", T0 - _days(200)),
        _completed("req_1", T0 - _days(198), "high"),  # 2 days, urgent
        _request("req_2", T0 - _days(100)),
        _completed("req_2", T0 - _days(95), "low"),  # 5 days
        _request("req_3", T0 - _days(30), "hvac"),  # still open
        _request("req_4", T0 - _days(5)),
        _completed("req_4", T0 + _days(1), "emergency"),  # completes after the request: invisible
        _request("req_other_unit", T0 - _days(10), unit_id="unit_2"),
        _request("req_same_time", T0, "hvac"),  # not strictly before
    ]
    new = _request("req_new", T0, "plumbing", repeat=True)
    f = build_request_features(new, events + [new])
    assert f.category == "plumbing"
    assert f.repeat_issue_flag is True
    assert f.hvac_peak_season is False
    assert f.unit_requests_90d == 2  # req_3, req_4
    assert f.same_category_requests_180d == 2  # req_2, req_4
    assert f.unit_open_requests == 2  # req_3, req_4 (its completion is in the future)
    assert f.unit_avg_days_to_complete == 3.5  # req_1 and req_2
    assert f.unit_urgent_requests_365d == 1  # req_1 only


def test_no_history_gives_empty_unit_features():
    new = _request("req_new", T0, "pest")
    f = build_request_features(new, [new])
    assert (f.unit_requests_90d, f.same_category_requests_180d, f.unit_open_requests,
            f.unit_avg_days_to_complete, f.unit_urgent_requests_365d) == (0, 0, 0, None, 0)


@pytest.mark.parametrize("category, month, expected", [
    ("hvac", 7, True), ("HVAC", 1, True), ("hvac", 4, False), ("plumbing", 7, False),
])
def test_hvac_peak_season(category, month, expected):
    request = _request("req_x", datetime(2025, month, 10, 9, 0), category)
    f = build_request_features(request, [request])
    assert f.hvac_peak_season is expected
    assert f.category == category.lower()


def test_only_request_events_can_be_scored():
    with pytest.raises(ValueError):
        build_request_features(_completed("req_1", T0, "low"), [])


def test_unknown_urgency_is_rejected():
    with pytest.raises(ValueError):
        urgency_label(_completed("req_1", T0, "critical"))


def test_features_are_json_serializable(dataset):
    features, _ = build_training_set(dataset.events)[0]
    json.dumps(asdict(features), default=str)
