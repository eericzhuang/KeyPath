"""Grade both models four ways, so a reported score can be trusted.

    python -m training.generate_synthetic --seed 7 --properties 60 --out data/holdout
    python -m training.evaluate --data data/synthetic --holdout data/holdout

1. Seen rows: scored on the rows it was fit on. Only a reference point.
2. Cross-validation: every row scored by a model that never saw that resident (renewal)
   or unit (maintenance). This is the number in models/report.txt.
3. Time split: fit on outcomes settled before a cut date, score the ones settled after.
   This is what going live looks like, so use it first on real data.
4. New dataset: fit on --data, score --holdout. On synthetic data, generate the holdout
   with a different --seed. On real data, use a later batch the model never saw.

A gap between them is a warning sign: seen much better than cross-validation means
memorizing, and cross-validation much better than the time split or the new dataset
means leakage or behavior that changed over time. See docs/training.md.

Renewal confidence comes from the cross-validation AUC at each number of days before
lease end (training/scoring.py), so the time split and the new dataset also check that
those AUCs hold at every stage. If one falls short, confidence there is overstated.
"""

import argparse
import filecmp
import textwrap
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Hashable, Optional, Sequence, Union

import numpy as np

from app.schemas.models import Event, Lease, Unit
from training import features as renewal_features
from training import maintenance_features, train
from training.features import load_jsonl
from training.maintenance_features import URGENCIES

TRAIN_SHARE = 0.7    # time split: the earliest 70% of outcomes train, the rest test
OVERFIT_GAP = 0.02   # seen-rows AUC above cross-validation by more than this: memorizing
SHIFT_GAP = 0.05     # cross-validation AUC above time split or new dataset by more than this
CALIBRATION_GAP = 0.05  # renewal: a quintile's predicted and observed rates differ by more than this
WIDTH = 92

EXAM_NAMES = {
    "seen": "Seen rows",
    "cv": "Cross-validation",
    "time": "Time split",
    "new": "New dataset",
}


@dataclass
class Data:
    leases: list[Lease]
    units: list[Unit]
    events: list[Event]


@dataclass
class Exam:
    key: str            # one of EXAM_NAMES
    rows: int           # rows graded
    auc: float          # renewal: AUC; maintenance: high/emergency AUC
    metrics: dict       # train.renewal_metrics or train.maintenance_metrics
    detail: str = ""    # how it was set up, in plain words


@dataclass
class Evaluation:
    model: str
    exams: list[Exam] = field(default_factory=list)

    def auc(self, key: str) -> Optional[float]:
        return next((e.auc for e in self.exams if e.key == key), None)


def load(path: Path) -> Data:
    return Data(leases=load_jsonl(path / "leases.jsonl", Lease),
                units=load_jsonl(path / "units.jsonl", Unit),
                events=load_jsonl(path / "events.jsonl", Event))


def time_split(outcome_ids: Sequence[Hashable], settled: Sequence[Union[date, datetime]],
               share: float = TRAIN_SHARE) -> tuple[list[int], list[int], Union[date, datetime]]:
    """Row indices settled before the cut (train) and on or after it (test).

    `outcome_ids` names the lease or request each row belongs to, so all rows of one
    outcome land on the same side. The cut falls after the earliest `share` of outcomes.
    """
    per_outcome = sorted(dict(zip(outcome_ids, settled)).values())
    if len(per_outcome) < 2:
        raise ValueError("a time split needs at least two outcomes")
    cut = per_outcome[min(max(int(len(per_outcome) * share), 1), len(per_outcome) - 1)]
    train_idx = [i for i, s in enumerate(settled) if s < cut]
    test_idx = [i for i, s in enumerate(settled) if s >= cut]
    return train_idx, test_idx, cut


def _exams(spec, classes, rows, labels, groups, outcome_ids, settled, metrics, auc_of,
           holdout_rows=None, holdout_labels=None, folds=train.FOLDS,
           share=TRAIN_SHARE) -> list[Exam]:
    """The four exams for one model. `metrics(rows, labels, probs)` grades a set of rows."""
    def grade(key, model, rs, labs, detail):
        p = np.array([[model.predict_proba(r)[c] for c in classes] for r in rs])
        return _graded(key, rs, labs, p, detail)

    def _graded(key, rs, labs, p, detail):
        m = metrics(rs, labs, p)
        return Exam(key, len(labs), auc_of(m), m, detail)

    model = train.fit("eval", "eval", spec, rows, labels, classes)
    exams = [
        grade("seen", model, rows, labels, "fit on all rows, then scored on those same rows"),
        _graded("cv", rows, labels, train.out_of_fold(spec, rows, labels, groups, classes, folds),
                f"{folds} rounds; each row scored by a model that never saw its group"),
    ]

    train_idx, test_idx, cut = time_split(outcome_ids, settled, share)
    early = train.fit("eval", "eval", spec, [rows[i] for i in train_idx],
                      [labels[i] for i in train_idx], classes)
    exams.append(grade("time", early, [rows[i] for i in test_idx], [labels[i] for i in test_idx],
                       f"fit on {len(train_idx):,} rows settled before {cut:%Y-%m-%d}, "
                       f"scored on the {len(test_idx):,} settled on or after it"))

    if holdout_rows is not None:
        exams.append(grade("new", model, holdout_rows, holdout_labels,
                           "fit on all of --data, scored on --holdout"))
    return exams


def _renewal_rows(data: Data) -> tuple[list[dict], list[int]]:
    built = renewal_features.build_training_set(data.leases, data.units, data.events)
    return [asdict(f) for f, _ in built], [y for _, y in built]


def evaluate_renewal(data: Data, holdout: Optional[Data] = None, folds: int = train.FOLDS,
                     share: float = TRAIN_SHARE) -> Evaluation:
    """A lease's outcome counts as settled on its end date."""
    rows, labels = _renewal_rows(data)
    hold_rows, hold_labels = _renewal_rows(holdout) if holdout else (None, None)
    end = {l.lease_id: l.end_date for l in data.leases}
    exams = _exams(train.RENEWAL_FEATURES, [0, 1], rows, labels,
                   groups=[r["resident_id"] for r in rows],
                   outcome_ids=[r["lease_id"] for r in rows],
                   settled=[end[r["lease_id"]] for r in rows],
                   metrics=lambda rs, labs, p: train.renewal_metrics(
                       labs, p[:, 1], [r["lease_days_remaining"] for r in rs]),
                   auc_of=lambda m: m["auc"],
                   holdout_rows=hold_rows, holdout_labels=hold_labels, folds=folds, share=share)
    return Evaluation("renewal_risk", exams)


def _maintenance_rows(events: list[Event]) -> tuple[list[dict], list[str]]:
    built = maintenance_features.build_training_set(events)
    return [asdict(f) for f, _ in built], [y for _, y in built]


def evaluate_maintenance(data: Data, holdout: Optional[Data] = None, folds: int = train.FOLDS,
                         share: float = TRAIN_SHARE) -> Evaluation:
    """A request's outcome counts as settled when it is completed."""
    rows, labels = _maintenance_rows(data.events)
    hold_rows, hold_labels = _maintenance_rows(holdout.events) if holdout else (None, None)
    completed = {e.payload["request_id"]: e.event_timestamp for e in data.events
                 if e.event_type == "maintenance_completed"}
    exams = _exams(train.MAINTENANCE_FEATURES, list(URGENCIES), rows, labels,
                   groups=[r["unit_id"] for r in rows],
                   outcome_ids=[r["request_id"] for r in rows],
                   settled=[completed[r["request_id"]] for r in rows],
                   metrics=lambda rs, labs, p: train.maintenance_metrics(labs, p),
                   auc_of=lambda m: m["urgent_auc"],
                   holdout_rows=hold_rows, holdout_labels=hold_labels, folds=folds, share=share)
    return Evaluation("maintenance_urgency", exams)


def worst_calibration(metrics: dict) -> Optional[dict]:
    """The quintile whose predicted rate is furthest from the observed one, if calibrated."""
    groups = metrics.get("calibration_by_quintile")
    if not groups:
        return None
    return max(groups, key=lambda c: abs(c["mean_predicted"] - c["observed"]))


def verdicts(ev: Evaluation) -> list[str]:
    """Plain-language checks on the exams. Lines starting WARNING need a look."""
    seen, cv = ev.auc("seen"), ev.auc("cv")
    lines = []
    if seen - cv > OVERFIT_GAP:
        lines.append(f"WARNING  Seen rows beat cross-validation by {seen - cv:.3f}. The model may "
                     "be memorizing rows; use more data or fewer inputs.")
    else:
        lines.append(f"OK       Seen rows {seen:.3f} vs cross-validation {cv:.3f}: no sign of "
                     "memorizing. It learned general patterns.")
    for key, what in (("time", "newer outcomes"), ("new", "a dataset it never saw")):
        other = ev.auc(key)
        if other is None:
            continue
        if cv - other > SHIFT_GAP:
            lines.append(f"WARNING  {EXAM_NAMES[key]} AUC is {cv - other:.3f} below cross-validation. "
                         "Look for inputs that use information from after the scoring time, or "
                         "behavior that changed over time.")
        else:
            lines.append(f"OK       {EXAM_NAMES[key]} AUC {other:.3f} vs cross-validation {cv:.3f}: "
                         f"it ranks {what} about as well.")
    lines += confidence_verdicts(ev)
    for e in ev.exams:
        worst = worst_calibration(e.metrics)
        if e.key == "seen" or worst is None:
            continue
        gap = worst["observed"] - worst["mean_predicted"]
        if abs(gap) > CALIBRATION_GAP:
            lines.append(f"WARNING  {EXAM_NAMES[e.key]} scores read too {'low' if gap > 0 else 'high'}: "
                         f"predicted {worst['mean_predicted']:.2f}, observed {worst['observed']:.2f}. "
                         "Ranking can still hold while the 0-100 numbers are off. Check whether "
                         "these rows have input values outside the range the model was fit on.")
    return lines


def confidence_verdicts(ev: Evaluation) -> list[str]:
    """Does the cross-validation AUC at each stage, which sets renewal confidence, hold on
    newer outcomes and on a dataset the model never saw? Only for models scored by stage."""
    cv = next(e for e in ev.exams if e.key == "cv").metrics.get("by_days_remaining")
    if not cv:
        return []
    lines = []
    for e in ev.exams:
        if e.key not in ("time", "new"):
            continue
        got = e.metrics["by_days_remaining"]
        drops = {d: cv[d]["auc"] - got[d]["auc"] for d in cv if d in got}
        if not drops:
            continue
        day = max(drops, key=drops.get)
        if drops[day] > SHIFT_GAP:
            lines.append(f"WARNING  {EXAM_NAMES[e.key]} AUC {drops[day]:.3f} below cross-validation "
                         f"at {day} days before lease end, so confidence there is overstated.")
        else:
            lines.append(f"OK       {EXAM_NAMES[e.key]} AUC holds at every stage (largest drop "
                         f"{max(drops[day], 0):.3f}, at {day} days), so confidence carries over.")
    return lines


def _rule(title: str) -> str:
    return f"=== {title} ".ljust(WIDTH, "=")


def _calibration(m: dict) -> str:
    return "  ".join(f"{c['mean_predicted']:.2f}->{c['observed']:.2f}"
                     for c in m["calibration_by_quintile"])


def _table(ev: Evaluation, header: str, extra: Callable[[Exam], str]) -> list[str]:
    lines = [f"   {'':<18}{'rows':>8}{'AUC':>7}  {header}"]
    for e in ev.exams:
        lines.append(f"   {EXAM_NAMES[e.key]:<18}{e.rows:>8,}{e.auc:>7.3f}  {extra(e)}")
    return lines


def renewal_section(ev: Evaluation) -> list[str]:
    days = list(next(e for e in ev.exams if e.key == "cv").metrics["by_days_remaining"])

    def by_day(e: Exam) -> str:
        got = e.metrics["by_days_remaining"]
        return "".join(f"{got[d]['auc']:>5.2f}" if d in got else f"{'-':>5}" for d in days)

    lines = [_rule("RENEWAL RISK MODEL"),
             "AUC: take one resident who left and one who stayed; how often the leaver scores higher.",
             "0.50 is a coin flip, 1.00 is perfect.", "",
             f"   {'':<35}AUC by days before lease end"]
    lines += _table(ev, "".join(f"{d:>5}" for d in days), by_day)
    lines += ["", "   Calibration, predicted -> observed share that left (5 equal groups):"]
    lines += [f"   {EXAM_NAMES[e.key]:<18}{_calibration(e.metrics)}"
              for e in ev.exams if e.key != "seen"]
    return lines + _footer(ev)


def maintenance_section(ev: Evaluation) -> list[str]:
    def accuracy(e: Exam) -> str:
        m = e.metrics
        return f"{m['accuracy']:>11.2f}{m['majority_class_accuracy']:>13.2f}"

    lines = [_rule("MAINTENANCE URGENCY MODEL"),
             "AUC: take one high/emergency request and one low/medium; how often the urgent one",
             "gets the higher urgent chance. Exact level: share of requests whose most likely level",
             "is right, next to always guessing the most common level.", ""]
    lines += _table(ev, f"{'exact level':>11}{'most common':>13}", accuracy)
    return lines + _footer(ev)


def _wrap(first: str, text: str) -> list[str]:
    return textwrap.wrap(text, WIDTH, initial_indent=first, subsequent_indent=" " * len(first))


def _footer(ev: Evaluation) -> list[str]:
    lines = ["", "   How each exam was set up:"]
    for e in ev.exams:
        lines += _wrap(f"   {EXAM_NAMES[e.key]:<18}", e.detail)
    lines.append("")
    for v in verdicts(ev):
        status, text = v.split(maxsplit=1)
        lines += _wrap(f"   {status:<9}", text)
    return lines + [""]


def evaluation_report(renewal: Evaluation, maintenance: Evaluation, data: Path,
                      holdout: Optional[Path]) -> str:
    lines = [_rule("EVALUATION"),
             f"Data: {data}" + (f"     New dataset: {holdout}" if holdout else
                                "     New dataset: none (pass --holdout DIR)"),
             "Seen rows is only a reference point. Cross-validation is what models/report.txt",
             "shows. On real data, trust the time split first: it is what going live looks like.",
             ""]
    return "\n".join(lines + renewal_section(renewal) + maintenance_section(maintenance))


def check_holdout(data: Path, holdout: Path) -> None:
    """Refuse a holdout that is the training data itself, which would grade seen rows."""
    if data.resolve() == holdout.resolve() or filecmp.cmp(
            data / "events.jsonl", holdout / "events.jsonl", shallow=False):
        raise ValueError(f"{holdout} has the same events as {data}; generate the holdout with a "
                         "different --seed, or use a later batch of real data")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--holdout", type=Path, default=None,
                        help="a separate dataset to score; skipped when not given")
    parser.add_argument("--out", type=Path, default=Path("models"))
    parser.add_argument("--folds", type=int, default=train.FOLDS)
    parser.add_argument("--train-share", type=float, default=TRAIN_SHARE,
                        help="time split: share of outcomes, earliest first, used for fitting")
    args = parser.parse_args()
    if args.folds < 2:
        parser.error("--folds must be at least 2")
    if not 0 < args.train_share < 1:
        parser.error("--train-share must be between 0 and 1")
    if args.holdout:
        try:
            check_holdout(args.data, args.holdout)
        except (ValueError, OSError) as e:
            parser.error(str(e))

    data = load(args.data)
    holdout = load(args.holdout) if args.holdout else None
    text = evaluation_report(
        evaluate_renewal(data, holdout, args.folds, args.train_share),
        evaluate_maintenance(data, holdout, args.folds, args.train_share),
        args.data, args.holdout)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "evaluation.txt").write_text(text + "\n")
    print(text)
    print(f"\nwrote {args.out}/evaluation.txt")


if __name__ == "__main__":
    main()
