"""The demo story file: what the demo page shows about the data and the training.

`demo/story.json` holds what the walkthrough at http://127.0.0.1:8000/ needs before it
gets to live scoring (docs/demo.md):

  * **turnover**: what one move-out costs the owner under roi_demo_v1;
  * **data**: the size of the training data (data/synthetic) and what is in it;
  * **examples**: two residents from the demo seed (training/demo_seed.py, never
    trained on), one who renewed and one who left: their lease month by month, and the
    renewal risk the model gave them as the lease end neared;
  * **renewal** and **maintenance**: what each model learned from, what moves its
    score and how good it is, read from models/.

The data and the models are not in git, so the file is: rerun this after retraining.
Both are deterministic, so the file only changes when the code does.

Usage:
    python -m training.demo_story      # after training.train; writes demo/story.json
"""

import argparse
import json
from collections import Counter
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Optional

from app.roi import load_assumption_set
from app.schemas.models import Event, Lease, LeaseStatus, Unit
from training import report
from training.demo_seed import ASSUMPTION_SET_ID, DEMO_CONFIG, lease_events
from training.generate_synthetic import ON_TIME_DAYS, SyntheticDataset, generate
from training.linear_model import LinearModel
from training.scoring import score_lease

DEFAULT_OUT = Path("demo/story.json")
RISK_POINTS = (270, 180, 120, 90, 60, 30)  # days before lease end, for the examples

EVENT_LABELS = {
    "rent_charged": "Rent charged",
    "payment": "Rent paid",
    "reward_eligible": "Reward earned",
    "maintenance_requested": "Repair requested",
    "maintenance_completed": "Repair finished",
    "renewal_offered": "Renewal offer sent",
    "renewal_signed": "Renewal signed",
    "notice_given": "Notice to move out",
    "move_in": "Moved in",
    "move_out": "Moved out",
    "payment_returned": "Payment bounced",
    "delinquency": "Rent 15+ days overdue",
}
INPUT_LABELS = {  # plainer than report.RENEWAL_LABELS, for people new to the project
    report.STAGE: "Lease end is near and no renewal yet",
    "on_time_payment_rate_6m": "Pays rent on time",
    "avg_days_to_complete": "Repairs take long to fix",
    "reward_eligible_event_count_90d": "Earns rewards",
    "earlier_late_rate_this_lease": "Paid late earlier in the lease",
    "returned_payment_count_6m": "Bounced payments",
    "delinquency_flag": "Rent overdue",
    "rent_to_market_ratio": "Rent above market rent",
    "offered_rent_increase_pct": "Rent increase offered",
    "max_unresolved_days": "Repair still open",
    "partial_payment_count_6m": "Partial payments",
    "tenure_months": "Months living there",
}


CATEGORY_NAMES = {"appliance": "appliance", "electrical": "electrical", "hvac": "HVAC",
                  "plumbing": "plumbing", "pest": "pest control", "other": "general"}


def _month(d: date) -> str:
    return f"{d:%Y-%m}"


# What it costs

def turnover(assumption_set_id: str = ASSUMPTION_SET_ID) -> dict:
    a = load_assumption_set(assumption_set_id)
    parts = [
        {"label": f"{a.vacancy_days:g} days empty (no rent)",
         "amount": float(a.monthly_rent * a.vacancy_days / a.day_count_days)},
        {"label": "Cleaning and repairs", "amount": float(a.turn_cost)},
        {"label": "Finding a new resident", "amount": float(a.leasing_cost)},
    ]
    if a.other_turnover_costs:
        parts.append({"label": "Other", "amount": float(a.other_turnover_costs)})
    return {"assumptionSetId": a.assumption_set_id, "monthlyRent": float(a.monthly_rent),
            "parts": parts, "total": sum(p["amount"] for p in parts)}


# The training data

def data_section(path: Path) -> dict:
    """Counts only, read as plain JSON: the events file is large."""
    def rows(name: str):
        with open(path / f"{name}.jsonl") as f:
            for line in f:
                yield json.loads(line)

    leases = Counter(r["status"] for r in rows("leases"))
    types: Counter = Counter()
    first = last = None
    for e in rows("events"):
        types[e["event_type"]] += 1
        stamp = e["event_timestamp"][:10]
        first = stamp if first is None or stamp < first else first
        last = stamp if last is None or stamp > last else last
    return {
        "properties": sum(1 for _ in rows("properties")),
        "units": sum(1 for _ in rows("units")),
        "residents": sum(1 for _ in rows("residents")),
        "leases": sum(leases.values()),
        "renewed": leases[LeaseStatus.RENEWED.value],
        "notRenewed": leases[LeaseStatus.NON_RENEWED.value],
        "events": sum(types.values()),
        "first": first[:7] if first else None,
        "last": last[:7] if last else None,
        "eventsByType": [{"type": t, "label": EVENT_LABELS.get(t, t), "count": n}
                         for t, n in types.most_common()],
    }


# Two example residents

def _rent_months(lease: Lease, events: list[Event]) -> list[dict]:
    """Each rent due date of the lease: paid on time, late, bounced or overdue."""
    by_due: dict[str, list[Event]] = {}
    for e in events:
        if e.lease_id == lease.lease_id and "due_date" in e.payload:
            by_due.setdefault(e.payload["due_date"], []).append(e)
    months = []
    for due in sorted(d for d, es in by_due.items() if any(e.event_type == "rent_charged" for e in es)):
        es = by_due[due]
        days_late = max((e.payload.get("days_late") or 0 for e in es if e.event_type == "payment"),
                        default=None)
        if any(e.event_type == "payment_returned" for e in es):
            status = "bounced"
        elif any(e.event_type == "delinquency" for e in es):
            status = "overdue"
        elif days_late is None:
            status = "unpaid"
        elif days_late > ON_TIME_DAYS:
            status = "late"
        else:
            status = "on_time"
        months.append({"month": due[:7], "rent": status, "daysLate": days_late, "notes": [],
                       "reward": False})
    return months


def _note(e: Event, lease: Lease, units: dict[str, Unit]) -> Optional[str]:
    p = e.payload
    if e.event_type == "maintenance_requested":
        what = CATEGORY_NAMES.get(p["category"], p["category"])
        return f"Asked for a repair: {what}" + (" (same problem again)"
                                                if p.get("repeat_issue_flag") else "")
    if e.event_type == "maintenance_completed":
        days = max(1, round(p["days_to_complete"]))
        what = CATEGORY_NAMES.get(p["category"], p["category"])
        return f"Repair fixed ({what}) after {days} day{'s' if days != 1 else ''}"
    if e.event_type == "renewal_offered":
        before = (lease.end_date - e.event_timestamp.date()).days
        increase = float(p["offered_rent"]) / float(p["current_rent"]) - 1
        return f"Renewal offer sent {before} days before the end ({increase:+.0%} rent)"
    if e.event_type == "renewal_signed":
        return "Signed the renewal"
    if e.event_type == "notice_given":
        return "Gave notice to move out"
    return None


def _risks(models, lease: Lease, unit: Unit, events: list[Event]) -> list[dict]:
    out = []
    for days in RISK_POINTS:
        day = lease.end_date - timedelta(days=days)
        if day < lease.start_date:
            continue
        as_of = datetime.combine(day + timedelta(days=1), time())  # the end of that day
        renewal = score_lease(*models, lease, unit, events, as_of)["renewal"]
        out.append({"daysBeforeEnd": days, "date": day.isoformat(), "risk": renewal.risk,
                    "basis": renewal.basis})
    return out


def example(dataset: SyntheticDataset, models, lease: Lease) -> dict:
    units = {u.unit_id: u for u in dataset.units}
    unit = units[lease.unit_id]
    events = lease_events(dataset, lease.resident_id, lease.unit_id)
    months = _rent_months(lease, events)
    by_month = {m["month"]: m for m in months}
    for e in sorted(events, key=lambda e: e.event_timestamp):
        if e.lease_id not in (None, lease.lease_id):
            continue
        m = by_month.get(_month(e.event_timestamp.date()))
        if m is None or not lease.start_date <= e.event_timestamp.date() <= lease.end_date:
            continue
        if e.event_type == "reward_eligible":
            m["reward"] = True
        elif (note := _note(e, lease, units)) and note not in m["notes"]:
            m["notes"].append(note)
    return {"leaseId": lease.lease_id, "unitId": lease.unit_id,
            "propertyId": unit.property_id, "monthlyRent": float(lease.monthly_rent),
            "start": lease.start_date.isoformat(), "end": lease.end_date.isoformat(),
            "outcome": "renewed" if lease.status == LeaseStatus.RENEWED else "left",
            "months": months, "risk": _risks(models, lease, unit, events)}


def _predictions(ex: dict) -> list[int]:
    """The risks the model gave while it was still a prediction (before a signed
    renewal or a notice), earliest first."""
    return [r["risk"] for r in ex["risk"] if r["basis"] == "model"]


def _rising(risks: list[int], slack: int = 3) -> bool:
    return all(b >= a - slack for a, b in zip(risks, risks[1:]))


def pick_examples(dataset: SyntheticDataset, models) -> dict:
    """One resident who renewed with a clean record (lowest risk 120 days out), and one
    who left after late rent and repairs, whose risk rose steadily and most as problems
    piled up, ending at 70 or more: picked for contrast, from leases that ended in the
    demo seed."""
    done = [lease for lease in dataset.leases if lease.status != LeaseStatus.ACTIVE]
    stayed, left = [], []
    for lease in sorted(done, key=lambda lease: lease.lease_id):
        ex = example(dataset, models, lease)
        rents = [m["rent"] for m in ex["months"]]
        notes = " ".join(n for m in ex["months"] for n in m["notes"])
        if len(rents) < 12 or "Renewal offer sent" not in notes:
            continue
        if ex["outcome"] == "renewed" and set(rents) == {"on_time"} and "repair" in notes:
            at_120 = [r["risk"] for r in ex["risk"]
                      if r["daysBeforeEnd"] == 120 and r["basis"] == "model"]
            if at_120:
                stayed.append((at_120[0], ex))
        elif (ex["outcome"] == "left" and sum(r != "on_time" for r in rents) >= 2
              and "repair" in notes and "Gave notice" in notes):
            risks = _predictions(ex)
            if len(risks) >= 4 and risks[-1] >= 70 and _rising(risks):
                left.append((risks[0] - risks[-1], ex))
    if not stayed or not left:
        raise ValueError("the demo seed has no clear stayed/left pair")
    return {"stayed": min(stayed, key=lambda t: t[0])[1],
            "left": min(left, key=lambda t: t[0])[1]}


# The models

def _effect(model: LinearModel, key: str) -> str:
    if key == report.STAGE:
        return "raises"
    column = next(c for c in model.columns if c.name == key)
    return "raises" if model.coef[0][model.columns.index(column)] > 0 else "lowers"


def renewal_section(model: LinearModel) -> dict:
    t, m = model.training, model.metrics
    importance = [{"key": k, "label": INPUT_LABELS.get(k, report.RENEWAL_LABELS.get(k, k)),
                   "weight": w, "effect": _effect(model, k)}
                  for k, w in t["input_importance"].items()]
    return {
        "leases": t["leases"], "leasesNotRenewed": t["leases_not_renewed"], "rows": t["rows"],
        "snapshotDays": [int(d) for d in m["by_days_remaining"]],
        "auc": m["auc"], "topDecileLift": m["top_decile_lift"],
        "aucByDays": [{"days": int(d), "auc": v["auc"]} for d, v in m["by_days_remaining"].items()],
        "calibration": [{"predicted": q["mean_predicted"], "observed": q["observed"]}
                        for q in m["calibration_by_quintile"]],
        "importance": importance[:8],
    }


def maintenance_section(model: LinearModel) -> dict:
    t, m = model.training, model.metrics
    categories = [c.value for c in model.columns if c.source == "category"]
    urgent = sorted(({"category": c, "chance": round(report.urgent_chance(model, category=c), 3)}
                     for c in categories), key=lambda u: -u["chance"])
    return {
        "rows": t["rows"], "labelCounts": t["label_counts"],
        "urgentAuc": m["urgent_auc"], "accuracy": m["accuracy"],
        "majorityAccuracy": m["majority_class_accuracy"],
        "urgentByCategory": urgent,
        "repeat": {"no": round(report.urgent_chance(model, repeat_issue_flag=False), 3),
                   "yes": round(report.urgent_chance(model, repeat_issue_flag=True), 3)},
    }


def build_story(data: Path, model_dir: Path) -> dict:
    renewal = LinearModel.load(model_dir / "renewal_risk.json")
    maintenance = LinearModel.load(model_dir / "maintenance_urgency.json")
    return {
        "turnover": turnover(),
        "data": data_section(data),
        "examples": pick_examples(generate(DEMO_CONFIG), (renewal, maintenance)),
        "renewal": renewal_section(renewal),
        "maintenance": maintenance_section(maintenance),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    story = build_story(args.data, args.models)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(story, indent=1) + "\n")
    ex = story["examples"]
    print(f"wrote {args.out}: {story['data']['events']:,} events; examples "
          f"{ex['stayed']['leaseId']} (renewed) and {ex['left']['leaseId']} (left)")


if __name__ == "__main__":
    main()
