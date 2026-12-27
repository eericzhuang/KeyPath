import math

import pytest

from training import report, scenarios, train
from training.generate_synthetic import GeneratorConfig, generate
from training.maintenance_features import URGENCIES


@pytest.fixture(scope="module")
def models():
    d = generate(GeneratorConfig(n_properties=8))
    return (train.train_renewal(d.leases, d.units, d.events, folds=3),
            train.train_maintenance(d.events, folds=3))


@pytest.mark.parametrize("sid", [s["id"] for s in scenarios.SCENARIOS])
def test_waterfall_ends_at_the_models_score(models, sid):
    renewal, _ = models
    features = scenarios.lease_features(next(s for s in scenarios.SCENARIOS if s["id"] == sid),
                                        renewal)
    steps = report.waterfall(renewal, features)
    assert steps[0][1] == pytest.approx(1 / (1 + math.exp(-renewal.intercept[0])))
    assert steps[-1][1] == pytest.approx(renewal.predict_proba(features)[1])


def test_grouped_pushes_add_up_to_the_score(models):
    renewal, _ = models
    features = scenarios.lease_features(scenarios.SCENARIOS[2], renewal)
    pushes = report.grouped_pushes(renewal, features)
    assert sum(1 for key, _ in pushes if key == report.STAGE) == 1
    logit = renewal.intercept[0] + sum(p for _, p in pushes)
    assert 1 / (1 + math.exp(-logit)) == pytest.approx(renewal.predict_proba(features)[1])


def test_input_importance_is_saved_largest_first(models):
    importance = list(models[0].training["input_importance"].values())
    assert importance == sorted(importance, reverse=True) and importance[0] > 0
    assert report.STAGE in models[0].training["input_importance"]


def test_urgent_chance_is_a_probability(models):
    _, maintenance = models
    for category in ("hvac", "other", None):
        kwargs = {"category": category} if category else {}
        assert 0 < report.urgent_chance(maintenance, **kwargs) < 1
    assert report.urgent_chance(maintenance, repeat_issue_flag=True) > report.urgent_chance(maintenance)


def test_report_covers_both_models_and_every_scenario(models):
    text = report.training_report(*models)
    for heading in ("RENEWAL RISK MODEL", "MAINTENANCE URGENCY MODEL", "KEYPATH SCENARIOS"):
        assert heading in text
    for s in scenarios.SCENARIOS:
        assert s["id"] in text
    for urgency in URGENCIES:
        assert urgency in text
