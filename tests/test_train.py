import math
import sys
from dataclasses import asdict, fields
from datetime import datetime, time, timedelta
from time import perf_counter

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from training import features as renewal_features
from training import maintenance_features, train
from training.conventions import SNAPSHOT_DAYS_BEFORE_END
from training.generate_synthetic import GeneratorConfig, generate, write_jsonl
from training.linear_model import LinearModel

FOLDS = 3


@pytest.fixture(scope="module")
def dataset():
    return generate(GeneratorConfig(n_properties=8))


@pytest.fixture(scope="module")
def renewal_data(dataset):
    data = renewal_features.build_training_set(dataset.leases, dataset.units, dataset.events)
    return [asdict(f) for f, _ in data], [y for _, y in data]


@pytest.fixture(scope="module")
def maintenance_data(dataset):
    data = maintenance_features.build_training_set(dataset.events)
    return [asdict(f) for f, _ in data], [y for _, y in data]


@pytest.fixture(scope="module")
def renewal_model(dataset):
    return train.train_renewal(dataset.leases, dataset.units, dataset.events, folds=FOLDS)


@pytest.fixture(scope="module")
def maintenance_model(dataset):
    return train.train_maintenance(dataset.events, folds=FOLDS)


def _sources(spec):
    return {source for source, _, _ in spec}


@pytest.mark.parametrize("feature_class, spec, excluded, ids", [
    (renewal_features.LeaseFeatures, train.RENEWAL_FEATURES, train.RENEWAL_EXCLUDED, train.RENEWAL_IDS),
    (maintenance_features.RequestFeatures, train.MAINTENANCE_FEATURES, train.MAINTENANCE_EXCLUDED,
     train.MAINTENANCE_IDS),
])
def test_every_feature_is_a_model_input_or_excluded_on_purpose(feature_class, spec, excluded, ids):
    """A new feature must be added to the model or excluded with a reason, never silently dropped."""
    names = {f.name for f in fields(feature_class)}
    used, dropped = _sources(spec), set(excluded) | set(ids)
    assert not used & dropped
    assert used | dropped == names


def test_rule_facts_are_not_renewal_inputs(renewal_model):
    sources = {c.source for c in renewal_model.columns}
    assert not sources & set(renewal_features.RULE_FACTS)
    assert set(renewal_model.excluded_features) >= set(renewal_features.RULE_FACTS)


def test_renewal_metrics_cover_every_snapshot_day(renewal_model):
    assert set(renewal_model.metrics["by_days_remaining"]) <= {str(d) for d in SNAPSHOT_DAYS_BEFORE_END}
    assert len(renewal_model.metrics["by_days_remaining"]) >= len(SNAPSHOT_DAYS_BEFORE_END) - 1


def test_days_remaining_ranges_cover_every_day(renewal_model):
    ranges = [c for c in renewal_model.columns if c.source == "lease_days_remaining"]
    for days in range(0, 400):
        assert sum(c.raw({"lease_days_remaining": days}) for c in ranges) == 1


@pytest.mark.parametrize("model_fixture, data_fixture", [
    ("renewal_model", "renewal_data"), ("maintenance_model", "maintenance_data"),
])
def test_json_scorer_matches_scikit_learn(request, model_fixture, data_fixture):
    lm = request.getfixturevalue(model_fixture)
    rows, labels = request.getfixturevalue(data_fixture)
    z = np.array([lm.standardized(r) for r in rows])
    clf = LogisticRegression(C=train.C, max_iter=5000).fit(z, labels)
    expected = clf.predict_proba(z)
    for i, row in enumerate(rows[:300]):
        ours = lm.predict_proba(row)
        for c in lm.classes:
            assert ours[c] == pytest.approx(expected[i, list(clf.classes_).index(c)], abs=1e-6)


def test_artifact_round_trips_through_json(tmp_path, renewal_model, maintenance_model,
                                            renewal_data, maintenance_data):
    for lm, (rows, _) in ((renewal_model, renewal_data), (maintenance_model, maintenance_data)):
        path = tmp_path / f"{lm.model}.json"
        lm.save(path)
        loaded = LinearModel.load(path)
        assert loaded.to_dict() == lm.to_dict()
        assert [loaded.predict_proba(r) for r in rows[:20]] == [lm.predict_proba(r) for r in rows[:20]]


def test_renewal_scores_any_lease_at_any_date(dataset, renewal_model):
    """Scoring early in a lease (sparse history, missing values) still gives a probability."""
    units = {u.unit_id: u for u in dataset.units}
    for lease in dataset.leases[:50]:
        as_of = datetime.combine(lease.start_date + timedelta(days=2), time.min)
        row = asdict(renewal_features.build_features(lease, units[lease.unit_id], dataset.events, as_of))
        p = renewal_model.predict_proba(row)
        assert 0 < p[1] < 1 and math.isclose(p[0] + p[1], 1)


def test_missing_required_feature_is_an_error(renewal_model, renewal_data):
    row = {**renewal_data[0][0], "tenure_months": None}
    with pytest.raises(ValueError):
        renewal_model.predict_proba(row)


def test_unseen_category_still_scores(maintenance_model, maintenance_data):
    row = {**maintenance_data[0][0], "category": "roofing"}
    p = maintenance_model.predict_proba(row)
    assert math.isclose(sum(p.values()), 1)


def test_contributions_add_up_to_the_score(renewal_model, renewal_data):
    for row in renewal_data[0][:20]:
        logit = renewal_model.intercept[0] + sum(v for _, v in renewal_model.contributions(row))
        assert 1 / (1 + math.exp(-logit)) == pytest.approx(renewal_model.predict_proba(row)[1])
        pushes = [abs(v) for _, v in renewal_model.contributions(row)]
        assert pushes == sorted(pushes, reverse=True)


def test_models_beat_their_baselines(renewal_model, maintenance_model):
    r, m = renewal_model.metrics, maintenance_model.metrics
    assert r["auc"] > 0.6 and r["log_loss"] < r["log_loss_base_rate"]
    assert m["urgent_auc"] > 0.6 and m["log_loss"] < m["log_loss_class_priors"]


def test_training_is_deterministic(dataset, renewal_model):
    again = train.train_renewal(dataset.leases, dataset.units, dataset.events, folds=FOLDS)
    assert again.to_dict() == renewal_model.to_dict()


def test_cli_trains_both_models_from_raw_data(tmp_path, monkeypatch, capsys):
    write_jsonl(generate(GeneratorConfig(n_properties=4)), tmp_path / "synthetic")
    monkeypatch.setattr(sys, "argv", ["train", "--data", str(tmp_path / "synthetic"),
                                      "--out", str(tmp_path / "models"), "--folds", str(FOLDS)])
    train.main()
    assert LinearModel.load(tmp_path / "models" / "renewal_risk.json").model == "renewal_risk"
    assert LinearModel.load(tmp_path / "models" / "maintenance_urgency.json").classes == list(
        maintenance_features.URGENCIES)
    out = capsys.readouterr().out
    assert "RENEWAL RISK MODEL" in out and "MAINTENANCE URGENCY MODEL" in out
    assert (tmp_path / "models" / "report.txt").read_text().strip() in out


def test_single_score_latency(renewal_model, renewal_data):
    times = []
    for row in renewal_data[0][:200]:
        start = perf_counter()
        renewal_model.predict_proba(row)
        renewal_model.contributions(row)
        times.append(perf_counter() - start)
    assert sorted(times)[int(len(times) * 0.95)] < 0.005
