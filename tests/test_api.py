"""The HTTP API: POST /score, POST /portfolio and /health (docs/api.md).

The API is stateless, so every test builds its request from a synthetic dataset and
checks the response against calling the scoring code directly."""

from datetime import date, datetime, time, timedelta

import pytest
from fastapi.testclient import TestClient

from app.api.engine import Engine, load_assumption_sets
from app.api.schemas import MAX_PORTFOLIO_LEASES
from training import train
from training.generate_synthetic import GeneratorConfig, generate
from training.scoring import score_lease


@pytest.fixture(scope="module")
def dataset():
    return generate(GeneratorConfig())


@pytest.fixture(scope="module")
def engine(dataset):
    return Engine(train.train_renewal(dataset.leases, dataset.units, dataset.events, folds=3),
                  train.train_maintenance(dataset.events, folds=0),
                  load_assumption_sets())


@pytest.fixture(scope="module")
def client(engine):
    from app.main import create_app
    with TestClient(create_app(engine=engine)) as c:
        yield c


@pytest.fixture(scope="module")
def units(dataset):
    return {u.unit_id: u for u in dataset.units}


def item(dataset, units, lease):
    """One lease as a request sends it: the lease, its unit and its events."""
    events = [e for e in dataset.events
              if e.resident_id == lease.resident_id or e.unit_id == lease.unit_id]
    return {"lease": lease.model_dump(mode="json"),
            "unit": units[lease.unit_id].model_dump(mode="json"),
            "events": [e.model_dump(mode="json") for e in events]}


def days_before_end(lease, days) -> str:
    return (lease.end_date - timedelta(days=days)).isoformat()


@pytest.fixture(scope="module")
def lease(dataset):
    return next(x for x in dataset.leases if x.lease_id == "lease_00025")


@pytest.fixture(scope="module")
def body(dataset, units, lease):
    return {"asOf": days_before_end(lease, 60), **item(dataset, units, lease)}


# /health

def test_health_reports_the_loaded_models(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["modelsLoaded"] is True
    assert "roi_demo_v1" in h["assumptionSets"]


def test_without_models_health_says_why_and_scoring_answers_503(tmp_path, body):
    from app.main import create_app
    with TestClient(create_app(model_dir=tmp_path)) as c:
        h = c.get("/health").json()
        assert (h["status"], h["modelsLoaded"]) == ("unavailable", False)
        assert "training.train" in h["detail"]
        r = c.post("/score", json=body)
        assert r.status_code == 503 and "training.train" in r.json()["detail"]


# POST /score

def test_score_matches_the_scoring_code(client, engine, dataset, units, lease, body):
    r = client.post("/score", json=body)
    assert r.status_code == 200
    got = r.json()
    as_of = datetime.combine(date.fromisoformat(body["asOf"]), time.min)
    want = score_lease(engine.renewal_model, engine.maintenance_model, lease,
                       units[lease.unit_id], dataset.events, as_of)
    assert got["renewal"]["risk"] == want["renewal"].risk
    assert got["renewal"]["reasons"] == want["renewal"].reasons
    assert got["maintenance"]["level"] == want["maintenance"].level
    assert got["action"]["action"] == want["action"].action
    assert got["roi"]["retention"]["expectedNetOwnerValue"] == \
        float(want["roi"].retention.expected_net_owner_value)
    assert (got["leaseId"], got["propertyId"]) == (lease.lease_id, units[lease.unit_id].property_id)
    assert got["daysRemaining"] == 61  # the last visible day is the day before asOf


def test_every_score_has_confidence_reasons_and_waits_for_approval(client, body):  # QA-09, QA-10
    got = client.post("/score", json=body).json()
    assert got["renewal"]["confidence"] is not None and got["renewal"]["reasons"]
    assert got["action"]["needsHumanApproval"] is True
    assert got["action"]["status"] == "pending_review"


def test_roi_carries_its_lineage_and_versions(client, body):
    roi = client.post("/score", json=body).json()["roi"]["retention"]
    assert roi["assumptionSetId"] == "roi_demo_v1" and roi["formulaVersion"]
    assert roi["lineage"] and roi["assumptionsUsed"]
    assert isinstance(roi["expectedNetOwnerValue"], float)  # money is a JSON number


def test_the_same_request_gives_the_same_response(client, body):
    assert client.post("/score", json=body).json() == client.post("/score", json=body).json()


def test_events_after_as_of_change_nothing(client, body):
    late = {"event_id": "evt_future", "event_type": "notice_given",
            "event_timestamp": "2099-01-01T00:00:00", "resident_id": body["lease"]["resident_id"],
            "lease_id": body["lease"]["lease_id"], "unit_id": body["unit"]["unit_id"],
            "payload": {}}
    more = {**body, "events": body["events"] + [late]}
    assert client.post("/score", json=more).json() == client.post("/score", json=body).json()


def test_timestamps_with_a_timezone_are_read_as_utc(client, body):
    zoned = {**body, "asOf": body["asOf"] + "T00:00:00Z",
             "events": [{**e, "event_timestamp": e["event_timestamp"] + "+00:00"}
                        for e in body["events"]]}
    a, b = client.post("/score", json=zoned), client.post("/score", json=body)
    assert a.status_code == 200
    assert a.json()["renewal"] == b.json()["renewal"]


def test_a_signed_renewal_ends_outreach(client, dataset, units):  # QA-01
    signed = next(e for e in dataset.events if e.event_type == "renewal_signed")
    lease = next(x for x in dataset.leases if x.lease_id == signed.lease_id)
    as_of = (signed.event_timestamp + timedelta(days=1)).date()
    assert as_of <= lease.end_date
    got = client.post("/score", json={"asOf": as_of.isoformat(),
                                      **item(dataset, units, lease)}).json()
    assert got["renewal"]["basis"] == "fact"
    assert got["action"]["action"] == "confirm_renewal"
    assert got["roi"]["retention"]["interventionCost"] == 0


def test_free_text_in_a_payload_never_reaches_the_response(client, body):  # QA-06
    secret = "Jane Doe 555-0100 jane@example.com"
    leaky = {**body, "events": [{**e, "payload": {**e["payload"], "notes": secret}}
                                for e in body["events"]]}
    r = client.post("/score", json=leaky)
    assert r.status_code == 200 and "Jane" not in r.text and "555-0100" not in r.text


@pytest.mark.parametrize("change, message", [
    (lambda b: b["unit"].update(unit_id="unit_other"), "unit"),
    (lambda b: b.update(asOf="2099-01-01"), "outside"),
    (lambda b: b.update(assumptionSetId="nope"), "unknown assumption set"),
    (lambda b: next(e for e in b["events"] if e["event_type"] == "payment")["payload"]
        .pop("due_date"), "payload.due_date"),
    (lambda b: next(e for e in b["events"] if e["event_type"] == "payment")["payload"]
        .update(due_date="soon"), "not a valid date"),
    (lambda b: b.pop("asOf"), "asOf"),
])
def test_input_scoring_cannot_read_is_a_422_not_a_500(client, body, change, message):
    import copy
    bad = copy.deepcopy(body)
    change(bad)
    r = client.post("/score", json=bad)
    assert r.status_code == 422, r.text
    assert message in r.text


# POST /portfolio

@pytest.fixture(scope="module")
def portfolio_leases(dataset):
    """Leases running on one date, plus one that has already ended."""
    as_of = date(2025, 1, 15)
    running = [x for x in dataset.leases if x.start_date <= as_of <= x.end_date][:40]
    ended = next(x for x in dataset.leases if x.end_date < as_of)
    return as_of, running, ended


@pytest.fixture(scope="module")
def portfolio(client, dataset, units, portfolio_leases):
    as_of, running, ended = portfolio_leases
    r = client.post("/portfolio", json={
        "asOf": as_of.isoformat(),
        "leases": [item(dataset, units, x) for x in running + [ended]]})
    assert r.status_code == 200, r.text
    return r.json()


def test_portfolio_ranks_running_leases_by_risk_and_skips_the_rest(portfolio, portfolio_leases):
    _, running, ended = portfolio_leases
    rows = portfolio["leases"]
    assert {r["leaseId"] for r in rows} == {x.lease_id for x in running}
    assert [r["risk"] for r in rows] == sorted((r["risk"] for r in rows), reverse=True)
    assert [s["leaseId"] for s in portfolio["skipped"]] == [ended.lease_id]


def test_portfolio_rows_match_scoring_each_lease(client, dataset, units, portfolio,
                                                 portfolio_leases):
    as_of, running, _ = portfolio_leases
    row = portfolio["leases"][0]
    lease = next(x for x in running if x.lease_id == row["leaseId"])
    one = client.post("/score", json={"asOf": as_of.isoformat(),
                                      **item(dataset, units, lease)}).json()
    assert (row["risk"], row["action"], row["retentionNetValue"]) == \
        (one["renewal"]["risk"], one["action"]["action"],
         one["roi"]["retention"]["expectedNetOwnerValue"])


def test_portfolio_totals_keep_retention_and_maintenance_apart(portfolio):  # QA-08
    rows, totals = portfolio["leases"], portfolio["totals"]
    retention = sum(r["retentionNetValue"] for r in rows)
    maintenance = sum(r["maintenanceNetValue"] or 0 for r in rows)
    assert totals["retention"]["expectedNetOwnerValue"] == pytest.approx(retention)
    assert totals["maintenance"]["expectedNetOwnerValue"] == pytest.approx(maintenance)
    assert totals["combined"]["expectedNetOwnerValue"] == pytest.approx(retention + maintenance)
    assert portfolio["totals"]["notSummed"] == []


def test_portfolio_rejects_a_repeated_lease_and_bad_sizes(client, dataset, units, lease):
    one = item(dataset, units, lease)
    r = client.post("/portfolio", json={"asOf": days_before_end(lease, 60), "leases": [one, one]})
    assert r.status_code == 422 and "repeated" in r.text
    assert client.post("/portfolio", json={"asOf": "2025-01-01", "leases": []}).status_code == 422
    tiny = {"lease": one["lease"], "unit": one["unit"]}
    many = [{**tiny, "lease": {**tiny["lease"], "lease_id": f"l{i}"}}
            for i in range(MAX_PORTFOLIO_LEASES + 1)]
    assert client.post("/portfolio", json={"asOf": "2025-01-01", "leases": many}).status_code == 422


def test_a_portfolio_of_only_ended_leases_scores_nothing(client, dataset, units, portfolio_leases):
    as_of, _, ended = portfolio_leases
    got = client.post("/portfolio", json={"asOf": as_of.isoformat(),
                                          "leases": [item(dataset, units, ended)]}).json()
    assert got["leases"] == [] and len(got["skipped"]) == 1
    assert got["totals"]["combined"]["resultsCounted"] == 0
