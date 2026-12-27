"""QA-06: personal information typed into free text must never reach a model file, the
training report or a score's output.

Real events can carry free text (a resident's description of a leak, a staff note), and
KeyPath's dictionary asks us to avoid it. These tests add names, an email, a phone
number and an SSN to every event, and to some maintenance categories, then check that
none of it comes out anywhere.
"""

import json
import sys
from dataclasses import asdict, replace
from datetime import datetime, time, timedelta

import pytest

from training import train
from training.conventions import MAINTENANCE_CATEGORIES
from training.features import build_training_set as renewal_rows
from training.generate_synthetic import GeneratorConfig, generate, write_jsonl
from training.maintenance_features import build_request_features
from training.maintenance_features import build_training_set as maintenance_rows
from training.scoring import score_lease

PII = ("Jane Doe", "jane.doe@example.com", "314-555-0199", "123-45-6789")
FREE_TEXT = "Jane Doe (jane.doe@example.com, 314-555-0199, SSN 123-45-6789) says the AC is out"


def _leak(event, i):
    payload = {**event.payload, "description": FREE_TEXT, "notes": FREE_TEXT}
    if event.event_type == "maintenance_requested" and i % 3 == 0:
        payload["category"] = f"HVAC - {FREE_TEXT}"
    return event.model_copy(update={"payload": payload})


@pytest.fixture(scope="module")
def leaky():
    """A small synthetic dataset with personal information in free-text fields."""
    data = generate(GeneratorConfig(n_properties=4))
    return replace(data, events=[_leak(e, i) for i, e in enumerate(data.events)])


def _assert_clean(text: str, where: str):
    found = [p for p in PII if p.lower() in text.lower()]
    assert not found, f"{found} leaked into {where}"


def test_the_fixture_really_carries_personal_information(leaky):
    _assert_clean("nothing here", "a clean string")
    with pytest.raises(AssertionError):
        _assert_clean(json.dumps([e.payload for e in leaky.events[:5]]), "the events")


def test_a_category_outside_the_controlled_list_reads_as_other(leaky):
    request = next(e for e in leaky.events if e.event_type == "maintenance_requested")
    free = request.model_copy(update={"payload": {**request.payload,
                                                  "category": f"HVAC - {FREE_TEXT}"}})
    padded = request.model_copy(update={"payload": {**request.payload, "category": "  HVAC "}})
    assert build_request_features(free, [free]).category == "other"
    assert build_request_features(padded, [padded]).category == "hvac"


def test_free_text_never_reaches_feature_rows(leaky):
    for f, _ in renewal_rows(leaky.leases, leaky.units, leaky.events):
        _assert_clean(str(asdict(f)), f"renewal features of {f.lease_id}")
    for f, _ in maintenance_rows(leaky.events):
        _assert_clean(str(asdict(f)), f"maintenance features of {f.request_id}")
        assert f.category in MAINTENANCE_CATEGORIES


def test_free_text_never_reaches_saved_models_or_the_report(leaky, tmp_path, monkeypatch):
    write_jsonl(leaky, tmp_path / "data")
    monkeypatch.setattr(sys, "argv", ["train", "--data", str(tmp_path / "data"),
                                      "--out", str(tmp_path / "models"), "--folds", "2"])
    train.main()
    written = sorted((tmp_path / "models").iterdir())
    assert [p.name for p in written] == ["maintenance_urgency.json", "renewal_risk.json",
                                         "report.txt"]
    for path in written:
        _assert_clean(path.read_text(), path.name)


def test_free_text_never_reaches_a_score(leaky):
    models = (train.train_renewal(leaky.leases, leaky.units, leaky.events, folds=0),
              train.train_maintenance(leaky.events, folds=0))
    units = {u.unit_id: u for u in leaky.units}
    for lease in leaky.leases[:40]:
        for days in (90, 35):
            as_of = datetime.combine(lease.end_date - timedelta(days=days), time.min)
            out = score_lease(*models, lease, units[lease.unit_id], leaky.events, as_of)
            # The ROI results are pydantic models: dump them as the API would.
            _assert_clean(json.dumps({k: asdict(v) for k, v in out.items()},
                                     default=lambda m: m.model_dump(mode="json")),
                          f"the score of {lease.lease_id}")
