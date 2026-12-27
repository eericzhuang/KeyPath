import shutil
import sys
from datetime import date

import pytest

from training import evaluate
from training.evaluate import (
    CALIBRATION_GAP,
    EXAM_NAMES,
    OVERFIT_GAP,
    SHIFT_GAP,
    WIDTH,
    Data,
    Evaluation,
    Exam,
    check_holdout,
    confidence_verdicts,
    evaluate_maintenance,
    evaluate_renewal,
    evaluation_report,
    time_split,
    verdicts,
)
from training.generate_synthetic import GeneratorConfig, generate, write_jsonl

FOLDS = 3


def _data(dataset):
    return Data(dataset.leases, dataset.units, dataset.events)


@pytest.fixture(scope="module")
def data():
    return _data(generate(GeneratorConfig(n_properties=8)))


@pytest.fixture(scope="module")
def holdout():
    return _data(generate(GeneratorConfig(seed=7, n_properties=8)))


@pytest.fixture(scope="module")
def renewal(data, holdout):
    return evaluate_renewal(data, holdout, folds=FOLDS)


@pytest.fixture(scope="module")
def maintenance(data, holdout):
    return evaluate_maintenance(data, holdout, folds=FOLDS)


# Time split

def test_time_split_trains_only_on_outcomes_settled_before_the_cut():
    ids = ["a", "a", "b", "c", "c", "c", "d", "e"]
    settled = [date(2025, 1, 1)] * 2 + [date(2025, 2, 1)] + [date(2025, 3, 1)] * 3 + \
              [date(2025, 4, 1), date(2025, 5, 1)]
    train_idx, test_idx, cut = time_split(ids, settled, share=0.6)
    assert cut == date(2025, 4, 1)  # 3 of 5 outcomes settle before it
    assert all(settled[i] < cut for i in train_idx)
    assert all(settled[i] >= cut for i in test_idx)
    assert sorted(train_idx + test_idx) == list(range(len(ids)))


def test_time_split_keeps_each_outcome_on_one_side():
    ids = [f"lease_{i // 3}" for i in range(30)]
    settled = [date(2025, 1 + i // 3 % 12, 1) for i in range(30)]
    train_idx, test_idx, _ = time_split(ids, settled)
    assert not {ids[i] for i in train_idx} & {ids[i] for i in test_idx}
    assert train_idx and test_idx


def test_time_split_needs_two_outcomes():
    with pytest.raises(ValueError):
        time_split(["a", "a"], [date(2025, 1, 1)] * 2)


# The four exams

@pytest.mark.parametrize("which", ["renewal", "maintenance"])
def test_all_four_exams_run(which, request):
    ev = request.getfixturevalue(which)
    assert [e.key for e in ev.exams] == ["seen", "cv", "time", "new"]
    seen, cv, time, new = ev.exams
    assert seen.rows == cv.rows > time.rows > 0 and new.rows > 0
    for e in ev.exams:
        assert 0.5 < e.auc <= 1, (which, e.key, e.auc)
    assert "settled before" in time.detail


def test_without_a_holdout_the_new_dataset_exam_is_skipped(data):
    ev = evaluate_maintenance(data, None, folds=FOLDS)
    assert [e.key for e in ev.exams] == ["seen", "cv", "time"]
    assert not any("New dataset" in v for v in verdicts(ev))


def test_report_names_every_exam_and_fits_the_width(renewal, maintenance):
    text = evaluation_report(renewal, maintenance, "data/x", "data/y")
    for name in EXAM_NAMES.values():
        assert text.count(name) >= 4
    assert max(len(line) for line in text.splitlines()) <= WIDTH


# Verdicts, hand-built

def _calibration(gap):
    return {"calibration_by_quintile": [{"n": 1, "mean_predicted": 0.2, "observed": 0.2 + gap}]}


def _evaluation(seen=0.75, cv=0.74, time=0.72, new=0.73, calibration_gap=0.0):
    aucs = {"seen": seen, "cv": cv, "time": time, "new": new}
    return Evaluation("renewal_risk", [Exam(k, 100, a, _calibration(calibration_gap))
                                       for k, a in aucs.items()])


def test_close_scores_pass_every_check():
    assert all(v.startswith("OK") for v in verdicts(_evaluation()))


def test_seen_rows_far_above_cross_validation_warns_of_memorizing():
    warnings = [v for v in verdicts(_evaluation(seen=0.74 + OVERFIT_GAP + 0.01))
                if v.startswith("WARNING")]
    assert len(warnings) == 1 and "memorizing" in warnings[0]


@pytest.mark.parametrize("key", ["time", "new"])
def test_a_drop_on_newer_or_unseen_data_warns_of_leakage_or_drift(key):
    ev = _evaluation(**{key: 0.74 - SHIFT_GAP - 0.01})
    warnings = [v for v in verdicts(ev) if v.startswith("WARNING")]
    assert len(warnings) == 1 and EXAM_NAMES[key] in warnings[0]


def test_scores_that_read_off_warn_but_seen_rows_are_not_checked():
    warnings = [v for v in verdicts(_evaluation(calibration_gap=CALIBRATION_GAP + 0.02))
                if v.startswith("WARNING")]
    assert {w.split(" scores")[0].split(maxsplit=1)[1] for w in warnings} == {
        "Cross-validation", "Time split", "New dataset"}
    assert all("too low" in w for w in warnings)


def _by_stage(cv, time, new):
    """Exams whose AUC by days before lease end is given per exam, as {days: auc}."""
    def exam(key, aucs):
        return Exam(key, 100, 0.75, {"by_days_remaining": {d: {"auc": a} for d, a in aucs.items()}})
    return Evaluation("renewal_risk", [exam("seen", cv), exam("cv", cv), exam("time", time),
                                       exam("new", new)])


def test_confidence_carries_over_when_every_stage_holds():
    cv = {"270": 0.65, "35": 0.92}
    lines = confidence_verdicts(_by_stage(cv, {"270": 0.64, "35": 0.90}, cv))
    assert len(lines) == 2 and all(v.startswith("OK") for v in lines)


def test_a_stage_that_falls_short_warns_that_confidence_is_overstated():
    cv = {"270": 0.65, "35": 0.92}
    lines = confidence_verdicts(_by_stage(cv, cv, {"270": 0.64, "35": 0.92 - SHIFT_GAP - 0.01}))
    warnings = [v for v in lines if v.startswith("WARNING")]
    assert len(warnings) == 1 and "New dataset" in warnings[0] and "35 days" in warnings[0]


def test_real_renewal_exams_check_confidence_and_maintenance_has_none(renewal, maintenance):
    assert [v.split()[1] for v in confidence_verdicts(renewal)] == ["Time", "New"]
    assert confidence_verdicts(maintenance) == []


# Command line

def test_a_holdout_identical_to_the_training_data_is_refused(tmp_path):
    write_jsonl(generate(GeneratorConfig(n_properties=1)), tmp_path / "a")
    shutil.copytree(tmp_path / "a", tmp_path / "copy")
    with pytest.raises(ValueError):
        check_holdout(tmp_path / "a", tmp_path / "a")
    with pytest.raises(ValueError):
        check_holdout(tmp_path / "a", tmp_path / "copy")
    write_jsonl(generate(GeneratorConfig(seed=7, n_properties=1)), tmp_path / "b")
    check_holdout(tmp_path / "a", tmp_path / "b")


def test_command_writes_the_evaluation(tmp_path, monkeypatch, capsys):
    write_jsonl(generate(GeneratorConfig(n_properties=3)), tmp_path / "data")
    write_jsonl(generate(GeneratorConfig(seed=7, n_properties=3)), tmp_path / "holdout")
    monkeypatch.setattr(sys, "argv", [
        "evaluate", "--data", str(tmp_path / "data"), "--holdout", str(tmp_path / "holdout"),
        "--out", str(tmp_path / "out"), "--folds", "2"])
    evaluate.main()
    text = (tmp_path / "out" / "evaluation.txt").read_text()
    assert "RENEWAL RISK MODEL" in text and "MAINTENANCE URGENCY MODEL" in text
    assert "New dataset" in capsys.readouterr().out
