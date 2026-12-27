"""KeyPath's ten scenarios (S01-S10) run through the trained models and the scoring rules.

KeyPath's scores are illustrative, so these tests check the logic and direction the
scenario sheet asks for, not exact numbers.
"""

import pytest

from training import scenarios, train
from training.generate_synthetic import GeneratorConfig, generate

MODEL_SCENARIOS = ("S01", "S02", "S03", "S04", "S07", "S08", "S09", "S10")


@pytest.fixture(scope="module")
def results():
    d = generate(GeneratorConfig())
    renewal = train.train_renewal(d.leases, d.units, d.events, folds=3)  # measures confidence
    maintenance = train.train_maintenance(d.events, folds=0)
    return {s["id"]: (s, *scenarios.score(s, renewal, maintenance)) for s in scenarios.SCENARIOS}


def _risk(results, sid):
    return results[sid][1].risk


def _ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2
        i = j + 1
    return ranks


def _spearman(a, b):
    ra, rb = _ranks(a), _ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    return cov / (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5


def test_signed_renewal_is_a_fact_with_minimal_risk(results):  # S05, QA-01
    _, r, _ = results["S05"]
    assert (r.risk, r.basis, r.probability, r.confidence) == (5, "fact", None, 0.96)
    assert r.reasons == ["renewal already signed"]


def test_notice_is_a_fact_not_a_prediction(results):  # S06, QA-02
    _, r, _ = results["S06"]
    assert (r.risk, r.basis, r.probability, r.confidence) == (95, "fact", None, 0.95)
    assert r.reasons[0] == "notice given"


def test_other_scenarios_are_model_predictions_with_reasons(results):  # QA-09
    for sid in MODEL_SCENARIOS:
        _, r, _ = results[sid]
        assert r.basis == "model" and 0 <= r.risk <= 100 and r.reasons, sid
        assert 0 <= r.confidence <= 1, sid


def test_a_new_resident_gets_the_least_confidence(results):  # S07, QA-03
    confidence = {sid: results[sid][1].confidence for sid in MODEL_SCENARIOS}
    assert min(confidence, key=confidence.get) == "S07"
    assert confidence["S07"] < 0.5 * max(confidence.values())


def test_known_facts_are_more_certain_than_any_prediction(results):
    facts = min(results[sid][1].confidence for sid in ("S05", "S06"))
    assert all(results[sid][1].confidence < facts for sid in MODEL_SCENARIOS)


def test_risk_order_agrees_with_keypath(results):
    expected = [results[sid][0]["expected_risk"] for sid in MODEL_SCENARIOS]
    ours = [_risk(results, sid) for sid in MODEL_SCENARIOS]
    assert _spearman(expected, ours) >= 0.7


def test_declining_payments_near_renewal_is_the_highest_risk(results):  # S03
    assert _risk(results, "S03") == max(_risk(results, sid) for sid in MODEL_SCENARIOS)


def test_trouble_near_lease_end_outranks_stable_residents_with_runway(results):
    for near_end in ("S03", "S10"):
        for stable in ("S01", "S07"):
            assert _risk(results, near_end) > _risk(results, stable), (near_end, stable)
    assert _risk(results, "S02") > _risk(results, "S01")


@pytest.mark.parametrize("sid, reason", [
    ("S01", "long lease runway"),
    ("S01", "consistent payments"),
    ("S02", "lease ends within 90 days"),
    ("S02", "renewal offer not sent"),
    ("S03", "lease ends within 90 days"),
    ("S03", "delinquency indicator"),
    ("S07", "long lease runway"),
    ("S09", "renewal not yet signed"),
])
def test_renewal_reasons_use_keypath_wording(results, sid, reason):
    assert reason in results[sid][1].reasons


def test_maintenance_risk_matches_keypath_for_every_scenario(results):  # QA-04
    for sid, (s, _, m) in results.items():
        assert m.level == s["expected_maintenance"], sid


@pytest.mark.parametrize("sid", ["S04", "S08"])
def test_maintenance_reasons_include_keypath_reasons(results, sid):
    s, _, m = results[sid]
    expected = {"S04": ["repeat HVAC issue", "multiple requests in 90 days", "unresolved issue"],
                "S08": ["open issue aging", "multiple requests in 90 days"]}[sid]
    assert set(expected) <= set(m.reasons)
