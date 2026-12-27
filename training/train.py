"""Train the renewal-risk and maintenance-urgency models from raw synthetic data.

    python -m training.train --data data/synthetic --out models

Features are built here from the raw events with the same code the API will use, so
there is no separate features file to keep in sync. Both models are logistic
regressions on standardized inputs. Each is evaluated with cross-validation grouped
by resident (renewal) or unit (maintenance), so the same household or unit is never
in both the training and the test fold. The final model is fit on all rows and saved
as JSON (see training/linear_model.py). See docs/training.md.
"""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, pstdev
from typing import Sequence, Union

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from app.schemas.models import Event, Lease, Unit
from training import features as renewal_features
from training import maintenance_features, report
from training.conventions import SNAPSHOT_DAYS_BEFORE_END
from training.features import RULE_FACTS, load_jsonl
from training.linear_model import Column, LinearModel
from training.maintenance_features import URGENCIES, URGENT

C = 1.0  # inverse L2 regularization strength
FOLDS = 5

# (feature, kind, option). kind is "number", "flag", "category" or "bins".
# For a number, option is the fill: None (must never be missing), "mean" (fill with
# the training mean and add a <feature>_missing column), "mean_only" (fill with the
# training mean, no extra column, because another input already marks the case),
# or a constant.
# For bins, option is the upper edges: one column per range low < value <= high.
FeatureSpec = tuple[str, str, Union[None, str, float, tuple]]

# Ranges, not a straight line: risk barely changes while a lease is far from its end,
# then moves quickly once renewals and notices start coming in.
DAYS_REMAINING_EDGES = (45, 60, 75, 90, 120, 180)

RENEWAL_FEATURES: list[FeatureSpec] = [
    ("lease_days_remaining", "bins", DAYS_REMAINING_EDGES),
    ("tenure_months", "number", None),
    ("rent_to_market_ratio", "number", None),
    ("on_time_payment_rate_6m", "number", "mean"),
    ("avg_days_late_6m", "number", "mean"),
    ("partial_payment_count_6m", "number", None),
    ("returned_payment_count_6m", "number", None),
    ("unpaid_at_cutoff_count", "number", None),
    ("delinquency_flag", "flag", None),
    ("earlier_late_rate_this_lease", "number", "mean"),
    ("maintenance_requests_90d", "number", None),
    ("avg_days_to_complete", "number", "mean"),
    ("open_request_count", "number", None),
    ("max_unresolved_days", "number", None),
    ("repeat_issue_flag", "flag", None),
    ("renewal_offer_sent", "flag", None),
    ("renewal_offer_overdue", "flag", None),
    ("offer_overdue_days", "number", None),
    # Empty when no offer was sent yet; renewal_offer_sent marks that case.
    ("days_since_renewal_offer", "number", "mean_only"),
    ("offered_rent_increase_pct", "number", "mean_only"),
    ("reward_eligible_event_count_90d", "number", None),
]
RENEWAL_EXCLUDED = {
    **{name: "a known fact that settles the outcome; such snapshots are not training rows "
             "and scoring applies a rule instead (QA-01, QA-02)" for name in RULE_FACTS},
    "historical_reward_amount_90d": "a fixed amount per reward event in the synthetic data, "
                                    "so it duplicates reward_eligible_event_count_90d",
    # Near-duplicates split their weight with opposite signs, which makes reason codes
    # contradict each other. tenure_months stands in for all three.
    "months_observed": "measures history depth for confidence (KeyPath dictionary), not risk; "
                       "~0.99 correlated with tenure_months",
    "prior_renewals": "~0.99 correlated with tenure_months with 12-month leases",
}
RENEWAL_IDS = ("lease_id", "resident_id", "as_of")

MAINTENANCE_FEATURES: list[FeatureSpec] = [
    ("category", "category", None),
    ("repeat_issue_flag", "flag", None),
    ("hvac_peak_season", "flag", None),
    ("unit_requests_90d", "number", None),
    ("same_category_requests_180d", "number", None),
    ("unit_open_requests", "number", None),
    ("unit_avg_days_to_complete", "number", "mean"),
    ("unit_urgent_requests_365d", "number", None),
]
MAINTENANCE_EXCLUDED: dict[str, str] = {}
MAINTENANCE_IDS = ("request_id", "unit_id", "resident_id", "as_of")


def build_columns(spec: Sequence[FeatureSpec], rows: Sequence[dict]) -> list[Column]:
    """Turn the feature spec into model columns, with fills and scaling from `rows`."""
    columns = []
    for source, kind, fill in spec:
        values = [r[source] for r in rows]
        if kind == "bins":
            bounds = [None, *fill, None]
            for low, high in zip(bounds, bounds[1:]):
                name = (f"{source}_le{high}" if low is None else f"{source}_gt{low}" if high is None
                        else f"{source}_{low}_{high}")
                columns.append(Column(name, source, "between", low=low, high=high))
        elif kind == "flag":
            columns.append(Column(source, source, "flag"))
        elif kind == "category":
            columns += [Column(f"{source}={v}", source, "equals", value=v)
                        for v in sorted({v for v in values if v is not None})]
        elif kind == "number" and fill in ("mean", "mean_only"):
            present = [float(v) for v in values if v is not None]
            columns.append(Column(source, source, "number", fill=mean(present) if present else 0.0))
            if fill == "mean":
                columns.append(Column(f"{source}_missing", source, "missing"))
        elif kind == "number":
            columns.append(Column(source, source, "number", fill=fill))
        else:
            raise ValueError(f"unknown feature kind {kind!r} for {source}")

    scaled = []
    for c in columns:
        raw = [c.raw(r) for r in rows]
        scaled.append(replace(c, mean=mean(raw), scale=pstdev(raw) or 1.0))
    return scaled


def fit(model: str, version: str, spec: Sequence[FeatureSpec], rows: Sequence[dict],
        labels: Sequence, classes: Sequence) -> LinearModel:
    columns = build_columns(spec, rows)
    lm = LinearModel(model=model, version=version, classes=list(classes), columns=columns,
                     coef=[], intercept=[])
    z = np.array([lm.standardized(r) for r in rows])
    clf = LogisticRegression(C=C, max_iter=5000).fit(z, list(labels))
    if len(classes) == 2:
        if list(clf.classes_) != list(classes):
            raise ValueError(f"expected classes {classes}, got {clf.classes_}")
        lm.coef, lm.intercept = [clf.coef_[0].tolist()], [float(clf.intercept_[0])]
    else:
        order = [list(clf.classes_).index(c) for c in classes]
        lm.coef = clf.coef_[order].tolist()
        lm.intercept = clf.intercept_[order].tolist()
    return lm


def out_of_fold(spec, rows, labels, groups, classes, folds: int, seed: int = 0) -> np.ndarray:
    """Probabilities for each row from a model that never saw its group."""
    probs = np.zeros((len(rows), len(classes)))
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for train_idx, test_idx in splitter.split(np.zeros(len(rows)), labels, groups):
        lm = fit("cv", "cv", spec, [rows[i] for i in train_idx], [labels[i] for i in train_idx], classes)
        for i in test_idx:
            p = lm.predict_proba(rows[i])
            probs[i] = [p[c] for c in classes]
    return probs


def _round(x: float) -> float:
    return round(float(x), 4)


def renewal_metrics(labels: Sequence[int], p: np.ndarray, days_remaining: Sequence[int]) -> dict:
    y = np.array(labels)
    by_days = {}
    for d in sorted(set(days_remaining), reverse=True):
        idx = [i for i, x in enumerate(days_remaining) if x == d]
        if 0 < y[idx].sum() < len(idx):
            by_days[str(d)] = {"rows": len(idx), "non_renewal_rate": _round(y[idx].mean()),
                               "auc": _round(roc_auc_score(y[idx], p[idx]))}
    base = y.mean()
    top = np.argsort(-p)[: max(1, len(p) // 10)]
    order = np.argsort(p)
    calibration = []
    for chunk in np.array_split(order, 5):
        calibration.append({"n": int(len(chunk)), "mean_predicted": _round(p[chunk].mean()),
                            "observed": _round(y[chunk].mean())})
    return {
        "auc": _round(roc_auc_score(y, p)),
        "brier": _round(brier_score_loss(y, p)),
        "log_loss": _round(log_loss(y, p, labels=[0, 1])),
        "log_loss_base_rate": _round(log_loss(y, np.full(len(y), base), labels=[0, 1])),
        "top_decile_lift": _round(y[top].mean() / base),
        "calibration_by_quintile": calibration,
        "by_days_remaining": by_days,
    }


def _log_loss(labels: Sequence[str], probs: np.ndarray, classes: list[str]) -> float:
    """Multiclass log loss with columns in `classes` order (sklearn assumes sorted labels)."""
    picked = probs[np.arange(len(labels)), [classes.index(y) for y in labels]]
    return float(-np.log(np.clip(picked, 1e-15, 1)).mean())


def maintenance_metrics(labels: Sequence[str], probs: np.ndarray) -> dict:
    classes = list(URGENCIES)
    predicted = [classes[i] for i in probs.argmax(axis=1)]
    priors = np.array([[labels.count(c) / len(labels) for c in classes]] * len(labels))
    urgent_cols = [classes.index(c) for c in classes if c in URGENT]
    majority = max(classes, key=labels.count)
    return {
        "accuracy": _round(accuracy_score(labels, predicted)),
        "majority_class_accuracy": _round(labels.count(majority) / len(labels)),
        "macro_f1": _round(f1_score(labels, predicted, labels=classes, average="macro")),
        "log_loss": _round(_log_loss(labels, probs, classes)),
        "log_loss_class_priors": _round(_log_loss(labels, priors, classes)),
        "urgent_auc": _round(roc_auc_score([y in URGENT for y in labels],
                                           probs[:, urgent_cols].sum(axis=1))),
        "confusion_matrix": {"rows_true_cols_predicted": classes,
                             "counts": confusion_matrix(labels, predicted, labels=classes).tolist()},
    }


def train_renewal(leases: list[Lease], units: list[Unit], events: list[Event],
                  folds: int = FOLDS) -> LinearModel:
    """Fit on all rows. With folds >= 2, also cross-validate and record metrics."""
    data = renewal_features.build_training_set(leases, units, events)
    rows = [asdict(f) for f, _ in data]
    labels = [y for _, y in data]
    groups = [r["resident_id"] for r in rows]
    lm = fit("renewal_risk", "renewal_lr_v3", RENEWAL_FEATURES, rows, labels, [0, 1])
    lm.excluded_features = dict(RENEWAL_EXCLUDED)
    lm.training = {
        "rows": len(rows),
        "leases": len({r["lease_id"] for r in rows}),
        "leases_not_renewed": sum({r["lease_id"]: y for r, y in zip(rows, labels)}.values()),
        "label_counts": {"renewed": labels.count(0), "non_renewed": labels.count(1)},
        "label": "1 = did not renew",
        "prediction_points": f"end of the day {list(SNAPSHOT_DAYS_BEFORE_END)} days before lease "
                             "end, while no renewal is signed and no notice is given",
        "input_importance": report.input_importance(lm, rows),
    }
    if folds >= 2:
        oof = out_of_fold(RENEWAL_FEATURES, rows, labels, groups, [0, 1], folds)
        lm.metrics = {"evaluation": f"{folds}-fold cross-validation grouped by resident_id, out-of-fold",
                      **renewal_metrics(labels, oof[:, 1], [r["lease_days_remaining"] for r in rows])}
    return lm


def train_maintenance(events: list[Event], folds: int = FOLDS) -> LinearModel:
    data = maintenance_features.build_training_set(events)
    rows = [asdict(f) for f, _ in data]
    labels = [y for _, y in data]
    groups = [r["unit_id"] for r in rows]
    lm = fit("maintenance_urgency", "maintenance_urgency_lr_v1", MAINTENANCE_FEATURES, rows,
             labels, URGENCIES)
    lm.excluded_features = dict(MAINTENANCE_EXCLUDED)
    lm.training = {
        "rows": len(rows),
        "label_counts": {c: labels.count(c) for c in URGENCIES},
        "label": "urgency reported when the request was completed",
        "prediction_point": "when the request is opened",
    }
    if folds >= 2:
        oof = out_of_fold(MAINTENANCE_FEATURES, rows, labels, groups, URGENCIES, folds)
        lm.metrics = {"evaluation": f"{folds}-fold cross-validation grouped by unit_id, out-of-fold",
                      **maintenance_metrics(labels, oof)}
    return lm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--out", type=Path, default=Path("models"))
    parser.add_argument("--folds", type=int, default=FOLDS)
    args = parser.parse_args()
    if args.folds < 2:
        parser.error("--folds must be at least 2 to evaluate the models")

    events = load_jsonl(args.data / "events.jsonl", Event)
    units = load_jsonl(args.data / "units.jsonl", Unit)
    renewal = train_renewal(load_jsonl(args.data / "leases.jsonl", Lease), units, events, args.folds)
    maintenance = train_maintenance(events, args.folds)
    renewal.save(args.out / "renewal_risk.json")
    maintenance.save(args.out / "maintenance_urgency.json")
    text = report.training_report(renewal, maintenance, report.data_summary(args.data, units, events))
    (args.out / "report.txt").write_text(text + "\n")
    print(text)
    print(f"\nwrote {args.out}/renewal_risk.json, maintenance_urgency.json and report.txt")


if __name__ == "__main__":
    main()
