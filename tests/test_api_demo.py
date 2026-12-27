"""GET /scenarios and the demo UI (docs/api.md, docs/demo.md)."""

import json

import pytest
from fastapi.testclient import TestClient

from app.api.engine import Engine, load_assumption_sets
from app.main import DEMO_DIR, create_app
from training import scenarios, train
from training.generate_synthetic import GeneratorConfig, generate


@pytest.fixture(scope="module")
def engine():
    data = generate(GeneratorConfig())
    return Engine(train.train_renewal(data.leases, data.units, data.events, folds=3),
                  train.train_maintenance(data.events, folds=0),
                  load_assumption_sets())


@pytest.fixture(scope="module")
def client(engine):
    with TestClient(create_app(engine=engine)) as c:
        yield c


@pytest.fixture(scope="module")
def listing(client):
    r = client.get("/scenarios")
    assert r.status_code == 200
    return r.json()


# GET /scenarios

def test_every_keypath_scenario_matches(listing):
    assert listing["total"] == len(scenarios.SCENARIOS) == 10
    assert [s["id"] for s in listing["scenarios"]] == [s["id"] for s in scenarios.SCENARIOS]
    assert listing["matched"] == 10
    for s in listing["scenarios"]:
        assert s["match"] and all(s["checks"].values()), s["id"]


def test_a_scenario_shows_keypaths_numbers_next_to_ours(listing, engine):
    s04 = next(s for s in listing["scenarios"] if s["id"] == "S04")
    src = next(s for s in scenarios.SCENARIOS if s["id"] == "S04")
    renewal, maintenance = scenarios.score(src, engine.renewal_model, engine.maintenance_model)
    assert s04["expected"]["risk"] == src["expected_risk"]
    assert s04["actual"]["risk"] == renewal.risk
    assert s04["actual"]["maintenanceLevel"] == maintenance.level == "high"
    assert s04["expected"]["maintenance"] == {"expectedValue": 300, "cost": 50, "net": 250}
    assert s04["actual"]["maintenance"] == s04["expected"]["maintenance"]
    assert s04["actual"]["roiMultiple"] == 5.0
    assert s04["inputs"]["leaseDaysRemaining"] == 120


def test_a_scenario_with_no_action_has_no_roi_multiple(listing):  # QA-07
    s01 = next(s for s in listing["scenarios"] if s["id"] == "S01")
    assert s01["actual"]["roiMultiple"] is None


def test_a_settled_scenario_is_labelled_a_fact(listing):
    basis = {s["id"]: s["actual"]["basis"] for s in listing["scenarios"]}
    assert basis["S05"] == basis["S06"] == "fact"
    assert basis["S01"] == "model"


def test_one_scenario_by_id(client, listing):
    r = client.get("/scenarios/s03")
    assert r.status_code == 200
    assert r.json() == next(s for s in listing["scenarios"] if s["id"] == "S03")
    assert client.get("/scenarios/S99").status_code == 404


def test_scenarios_need_the_models(tmp_path):
    with TestClient(create_app(model_dir=tmp_path)) as c:
        assert c.get("/scenarios").status_code == 503


# The demo UI

def test_the_demo_page_and_its_files_are_served(client):
    assert client.get("/", follow_redirects=False).headers["location"] == "/demo/"
    page = client.get("/demo/")
    assert page.status_code == 200 and "<title>KeyPath" in page.text
    for page_name in ("worklist.html", "lab.html"):
        page = client.get(f"/demo/{page_name}")
        assert page.status_code == 200 and "<title>KeyPath" in page.text
    for name in ("portfolio.json", "properties.json", "story.json"):
        r = client.get(f"/demo/{name}")
        assert r.status_code == 200
        assert r.json() == json.loads((DEMO_DIR / name).read_text())


@pytest.mark.parametrize("name", ["index.html", "worklist.html", "lab.html"])
def test_the_pages_only_call_endpoints_that_exist(client, name):
    page = (DEMO_DIR / name).read_text()
    paths = set(client.app.openapi()["paths"])
    for path in ("/health", "/portfolio", "/score"):
        assert f'"{path}"' in page and path in paths
    assert "/scenarios" in paths


def test_the_walkthrough_reads_the_story_file(client):
    page = (DEMO_DIR / "index.html").read_text()
    assert '"/demo/story.json"' in page and 'href="/demo/worklist.html"' in page


def test_the_demo_portfolio_scores_over_http(client):
    body = json.loads((DEMO_DIR / "portfolio.json").read_text())
    r = client.post("/portfolio", json=body)
    assert r.status_code == 200
    out = r.json()
    assert len(out["leases"]) == len(body["leases"]) and not out["skipped"]
    assert all(row["status"] == "pending_review" for row in out["leases"])


def test_the_lab_calls_only_endpoints_that_exist(client):
    """demo/lab.html, the live demo: renaming an endpoint it calls must fail here, not in
    the browser."""
    import re
    page = (DEMO_DIR / "lab.html").read_text()
    spec = client.app.openapi()["paths"]
    called = set(re.findall(r'api\("(?:GET|POST)", "(/[a-z/-]+)"', page))
    assert called == {"/health", "/score", "/portfolio", "/roi/retention"}
    assert called <= set(spec)
