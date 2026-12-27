"""The demo story file (demo/story.json): what the walkthrough shows about the data and
the training, and the two example residents."""

import json
from pathlib import Path

import pytest

from training import train
from training.demo_seed import DEMO_CONFIG
from training.demo_story import DEFAULT_OUT, RISK_POINTS, build_story, turnover
from training.generate_synthetic import GeneratorConfig, generate, write_jsonl

FILE = Path(__file__).resolve().parent.parent / DEFAULT_OUT
PAGE_KEYS = {"turnover", "data", "examples", "renewal", "maintenance"}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """A story from a small dataset and models trained on it, as the script makes one."""
    root = tmp_path_factory.mktemp("story")
    data = generate(GeneratorConfig())
    write_jsonl(data, root / "data")
    train.train_renewal(data.leases, data.units, data.events, folds=3).save(
        root / "models" / "renewal_risk.json")
    train.train_maintenance(data.events, folds=3).save(root / "models" / "maintenance_urgency.json")
    return data, build_story(root / "data", root / "models")


def test_the_committed_file_has_what_the_page_reads():
    story = json.loads(FILE.read_text())
    assert set(story) == PAGE_KEYS
    assert story["examples"]["stayed"]["outcome"] == "renewed"
    assert story["examples"]["left"]["outcome"] == "left"
    assert story["renewal"]["importance"] and story["maintenance"]["urgentByCategory"]


def test_the_examples_are_in_the_demo_portfolio():
    """Step 5 points back at Resident B, so they must be among the leases it scores."""
    story = json.loads(FILE.read_text())
    portfolio = json.loads((FILE.parent / "portfolio.json").read_text())
    ids = {item["lease"]["lease_id"] for item in portfolio["leases"]}
    assert story["examples"]["left"]["leaseId"] in ids


def test_the_data_counts_match_the_files(built):
    data, story = built
    d = story["data"]
    assert (d["properties"], d["units"], d["residents"]) == (
        len(data.properties), len(data.units), len(data.residents))
    assert d["events"] == len(data.events) == sum(e["count"] for e in d["eventsByType"])
    assert d["renewed"] + d["notRenewed"] <= d["leases"] == len(data.leases)


def test_the_model_numbers_come_from_the_models(built):
    _, story = built
    r, m = story["renewal"], story["maintenance"]
    assert 0.5 < r["auc"] <= 1 and len(r["calibration"]) == 5
    assert [b["days"] for b in r["aucByDays"]] == r["snapshotDays"]
    assert all(i["effect"] in ("raises", "lowers") for i in r["importance"])
    assert r["importance"][0]["key"] == "renewal_stage"
    assert m["rows"] == sum(m["labelCounts"].values())
    assert m["repeat"]["yes"] > m["repeat"]["no"]


def test_the_examples_contrast(built):
    _, story = built
    stayed, left = story["examples"]["stayed"], story["examples"]["left"]
    assert {m["rent"] for m in stayed["months"]} == {"on_time"}
    assert sum(m["rent"] != "on_time" for m in left["months"]) >= 2
    assert len(stayed["months"]) == len(left["months"]) == 12
    predicted = [p["risk"] for p in left["risk"] if p["basis"] == "model"]
    assert predicted[-1] >= 70 and predicted[-1] > predicted[0]
    assert {p["daysBeforeEnd"] for p in left["risk"]} <= set(RISK_POINTS)


def test_the_examples_come_from_the_demo_seed(built):
    """Never from the training data: the page says the model did not learn from them."""
    _, story = built
    demo = {lease.lease_id: lease for lease in generate(DEMO_CONFIG).leases}
    for ex in story["examples"].values():
        lease = demo[ex["leaseId"]]
        assert (ex["start"], ex["end"]) == (lease.start_date.isoformat(), lease.end_date.isoformat())


def test_a_move_out_costs_what_roi_demo_v1_says():
    t = turnover()
    assert t["total"] == sum(p["amount"] for p in t["parts"]) == 1800 + 1500 + 750
