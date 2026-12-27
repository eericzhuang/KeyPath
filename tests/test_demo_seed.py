"""The demo seed file (demo/portfolio.json): up to date, in the request format, apart
from the training data, and varied enough to show every recommended action."""

import json
from datetime import datetime, time
from pathlib import Path

import pytest

from app.roi import aggregate
from app.schemas.models import Event, Lease, LeaseStatus, Unit
from training import train
from training.actions import ACTIONS
from training.demo_seed import (DEFAULT_OUT, DEMO_AS_OF, DEMO_CONFIG, PROPERTIES_FILE,
                                TRAINING_SEEDS, demo_request, properties_json, to_json)
from training.generate_synthetic import GeneratorConfig, generate
from training.scoring import score_lease

FILE = Path(__file__).resolve().parent.parent / DEFAULT_OUT


@pytest.fixture(scope="module")
def request_body():
    return json.loads(FILE.read_text())


@pytest.fixture(scope="module")
def parsed(request_body):
    return [(Lease(**i["lease"]), Unit(**i["unit"]), [Event(**e) for e in i["events"]])
            for i in request_body["leases"]]


@pytest.fixture(scope="module")
def models():
    data = generate(GeneratorConfig())
    return (train.train_renewal(data.leases, data.units, data.events, folds=3),
            train.train_maintenance(data.events, folds=0))


def test_the_files_are_what_the_script_writes():
    """Rerun `python -m training.demo_seed` after changing the generator."""
    assert FILE.read_text() == to_json(demo_request())
    assert (FILE.parent / PROPERTIES_FILE).read_text() == properties_json(generate(DEMO_CONFIG))


def test_every_property_has_a_name(parsed):
    names = {p["property_id"] for p in json.loads((FILE.parent / PROPERTIES_FILE).read_text())}
    assert {unit.property_id for _, unit, _ in parsed} <= names


def test_it_is_not_the_training_data():
    assert DEMO_CONFIG.seed not in TRAINING_SEEDS
    assert GeneratorConfig().seed in TRAINING_SEEDS


def test_it_is_a_portfolio_request(request_body, parsed):
    assert request_body["asOf"] == DEMO_AS_OF.isoformat()
    assert request_body["assumptionSetId"] == "roi_demo_v1"
    assert 0 < len(parsed) <= 500  # the API's portfolio limit
    assert len({lease.lease_id for lease, _, _ in parsed}) == len(parsed)
    for lease, unit, events in parsed:
        assert lease.unit_id == unit.unit_id
        assert lease.start_date <= DEMO_AS_OF <= lease.end_date
        assert lease.status == LeaseStatus.ACTIVE  # the outcome isn't known on asOf
        assert all(e.resident_id == lease.resident_id or e.unit_id == unit.unit_id
                   for e in events)


def test_lease_ends_are_spread_over_the_year(parsed):
    months_left = {(lease.end_date.year - DEMO_AS_OF.year) * 12
                   + lease.end_date.month - DEMO_AS_OF.month for lease, _, _ in parsed}
    assert months_left == set(range(12))


def test_events_after_as_of_are_included_to_move_through_time(parsed):
    as_of = datetime.combine(DEMO_AS_OF, time.min)
    assert all(any(e.event_timestamp >= as_of for e in events) for _, _, events in parsed)


def test_every_action_and_maintenance_level_appears(parsed, models):
    as_of = datetime.combine(DEMO_AS_OF, time.min)
    codes, levels, results = set(), set(), []
    for lease, unit, events in parsed:
        out = score_lease(*models, lease, unit, events, as_of)
        assert out["action"].status == "pending_review"
        codes |= {s.code for s in out["action"].steps}
        levels.add(out["maintenance"].level)
        results += out["roi"].results
    assert codes == set(ACTIONS)
    assert levels == {"low", "medium", "high"}
    assert aggregate(results).retention.results_counted == len(parsed)
