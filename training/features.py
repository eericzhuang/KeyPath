"""Point-in-time feature builder for the renewal-risk model.

Every feature for a lease is computed "as of" a cutoff, using only events with
event_timestamp strictly before it. The training label is built separately from
Lease.status and is never visible to the feature code. See docs/prediction-point.md
for the full rationale and feature table.

Prediction points:
  * A snapshot taken N days before lease end uses the end of that day: the cutoff is
    midnight of the following day, and only events strictly before it count.
  * Training uses one snapshot per lease for each N in SNAPSHOT_DAYS_BEFORE_END, as
    long as the lease is still undecided then (no renewal signed, no notice given).
    Decided leases are handled by rules at scoring time, not by the model.

Usage:
    python -m training.features --data data/synthetic --out data/features.jsonl
"""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from statistics import mean
from typing import Iterable, Optional, Sequence

from app.schemas.models import Event, Lease, LeaseStatus, Unit
from training.conventions import (
    GRACE_DAYS,
    MAINTENANCE_WINDOW_DAYS,
    OFFER_EXPECTED_DAYS_BEFORE_END,
    PAYMENT_WINDOW_DUE_DATES,
    PREDICTION_DAYS_BEFORE_END,
    REPEAT_ISSUE_WINDOW_DAYS,
    REWARD_WINDOW_DAYS,
    SNAPSHOT_DAYS_BEFORE_END,
)

# Known facts that settle the outcome. A snapshot where either is true is not a
# training row; scoring applies a rule instead and labels it a fact (QA-01, QA-02).
RULE_FACTS = ("renewal_signed", "notice_given")


@dataclass(frozen=True)
class LeaseFeatures:
    lease_id: str
    resident_id: str
    as_of: datetime
    # Lease context
    lease_days_remaining: int
    tenure_months: int
    prior_renewals: int
    rent_to_market_ratio: float
    # Payments, across this household's leases. A due date is "judged" once it is
    # paid in full or its grace period has passed. The *_6m fields use the last six.
    months_observed: int
    on_time_payment_rate_6m: Optional[float]
    avg_days_late_6m: Optional[float]
    partial_payment_count_6m: int
    returned_payment_count_6m: int
    unpaid_at_cutoff_count: int
    delinquency_flag: bool
    # Of this lease's due dates before the last six judged ones, the share paid in full
    # but after the grace period. Empty until the lease has such due dates. The *_6m
    # fields cover the last six, and delinquency_flag covers rent never paid in full,
    # so no due date is counted twice. A share, not a count: a count grows with time.
    earlier_late_rate_this_lease: Optional[float]
    # Maintenance
    maintenance_requests_90d: int
    avg_days_to_complete: Optional[float]
    open_request_count: int
    max_unresolved_days: int
    repeat_issue_flag: bool
    # Renewal stage. These are known facts at the cutoff, not predictions.
    renewal_offer_sent: bool
    renewal_offer_overdue: bool  # no offer yet and lease end is within OFFER_EXPECTED_DAYS_BEFORE_END
    offer_overdue_days: int  # how many days past that point, 0 if not overdue
    days_since_renewal_offer: Optional[int]  # latest offer; empty if none yet
    offered_rent_increase_pct: Optional[float]
    renewal_signed: bool
    notice_given: bool
    # Rewards program
    reward_eligible_event_count_90d: int
    historical_reward_amount_90d: float


def prediction_cutoff(lease: Lease, days_before_end: int = PREDICTION_DAYS_BEFORE_END) -> datetime:
    """Exclusive cutoff: only events strictly before this moment may be used."""
    t_day = lease.end_date - timedelta(days=days_before_end)
    return datetime.combine(t_day + timedelta(days=1), time.min)


def offer_overdue(offer_sent: bool, lease_days_remaining: int) -> tuple[bool, int]:
    """(overdue, days overdue) for a renewal offer, given what is known on that day."""
    if offer_sent or lease_days_remaining > OFFER_EXPECTED_DAYS_BEFORE_END:
        return False, 0
    return True, OFFER_EXPECTED_DAYS_BEFORE_END - lease_days_remaining


def label(lease: Lease) -> Optional[int]:
    """1 = did not renew, 0 = renewed, None = outcome not yet known (exclude)."""
    if lease.status == LeaseStatus.NON_RENEWED:
        return 1
    if lease.status == LeaseStatus.RENEWED:
        return 0
    return None


def _amount(value) -> Decimal:
    """Payload amounts are JSON numbers; go through str to keep them exact."""
    return Decimal(str(value))


def _months_between(start: date, end: date) -> int:
    return max(0, (end.year - start.year) * 12 + end.month - start.month)


def last_visible_day(as_of: datetime) -> date:
    """The last day fully visible at `as_of`: the day before, when `as_of` is midnight."""
    return (as_of - timedelta(microseconds=1)).date()


def days_remaining(lease: Lease, as_of: datetime) -> int:
    """Days from the last visible day to the lease's end date."""
    return (lease.end_date - last_visible_day(as_of)).days


def build_features(lease: Lease, unit: Unit, events: Iterable[Event],
                   as_of: Optional[datetime] = None) -> LeaseFeatures:
    """Build features for `lease` from the events visible at `as_of`.

    `events` may include anything (even events after `as_of`); filtering by time
    and by resident/lease/unit happens here. `lease.status` is never read.
    """
    as_of = as_of or prediction_cutoff(lease)
    today = last_visible_day(as_of)
    visible = [e for e in events if e.event_timestamp < as_of]
    mine = [e for e in visible if e.resident_id == lease.resident_id]
    this_lease = [e for e in mine if e.lease_id == lease.lease_id]
    on_unit = [e for e in visible if e.unit_id == unit.unit_id]

    # Lease context
    move_ins = [e.event_timestamp.date() for e in mine if e.event_type == "move_in"]
    tenure_start = min(move_ins) if move_ins else lease.start_date
    prior_renewals = sum(1 for e in mine
                         if e.event_type == "renewal_signed" and e.lease_id != lease.lease_id)

    # Payments. Each rent_charged event is a due date; payments are matched to it by due_date.
    charges = sorted((date.fromisoformat(e.payload["due_date"]), _amount(e.payload["amount_due"]),
                      e.lease_id) for e in mine if e.event_type == "rent_charged")
    returned_ids = {e.payload.get("payment_id") for e in mine if e.event_type == "payment_returned"}
    payments_by_due: dict[str, list[Event]] = defaultdict(list)
    for e in mine:
        if e.event_type == "payment" and e.payload.get("payment_id") not in returned_ids:
            payments_by_due[e.payload["due_date"]].append(e)

    # (due, days_late or None if not yet paid in full, paid_anything, paid_in_full,
    #  the lease the rent was charged on)
    judged = []
    for due, amount_due, charged_on_lease in charges:
        paid = sorted(payments_by_due.get(due.isoformat(), []), key=lambda e: e.event_timestamp)
        total, full_on = Decimal(0), None
        for e in paid:
            total += _amount(e.payload["amount_paid"])
            if full_on is None and total >= amount_due:
                full_on = e.event_timestamp.date()
        if full_on is not None or (today - due).days > GRACE_DAYS:
            days_late = (full_on - due).days if full_on else None
            judged.append((due, days_late, bool(paid), full_on is not None, charged_on_lease))
        # Otherwise the rent is still inside its grace period and can't be judged yet.

    window = judged[-PAYMENT_WINDOW_DUE_DATES:]
    earlier = judged[:-PAYMENT_WINDOW_DUE_DATES]
    earlier_mine = [late for _, late, _, _, lease_id in earlier if lease_id == lease.lease_id]
    paid_late = sum(1 for late in earlier_mine if late is not None and late > GRACE_DAYS)
    earlier_late = round(paid_late / len(earlier_mine), 4) if earlier_mine else None
    on_time = sum(1 for _, late, _, _, _ in window if late is not None and late <= GRACE_DAYS)
    days_late = [late for _, late, _, _, _ in window if late is not None]
    partial = sum(1 for _, _, any_paid, full, _ in window if any_paid and not full)
    unpaid = sum(1 for _, _, any_paid, _, _ in window if not any_paid)
    # Delinquent at T: a delinquency event was raised for a due date still not paid in full.
    paid_in_full = {d.isoformat() for d, _, _, full, _ in judged if full}
    delinquent = any(e.event_type == "delinquency" and e.payload["due_date"] not in paid_in_full
                     for e in mine)
    returned_6m = 0
    if window:
        window_start = datetime.combine(window[0][0], time.min)
        returned_6m = sum(1 for e in mine if e.event_type == "payment_returned"
                          and e.event_timestamp >= window_start)

    # Maintenance on this lease
    opened = {e.payload["request_id"]: e for e in this_lease if e.event_type == "maintenance_requested"}
    completed = {e.payload["request_id"]: e for e in this_lease if e.event_type == "maintenance_completed"}
    durations = [(completed[r].event_timestamp - opened[r].event_timestamp).total_seconds() / 86400
                 for r in opened if r in completed]
    open_ages = [(as_of - opened[r].event_timestamp).days for r in opened if r not in completed]
    window_90 = as_of - timedelta(days=MAINTENANCE_WINDOW_DAYS)
    requests_90d = sum(1 for e in opened.values() if e.event_timestamp >= window_90)

    # A repeat issue is the same category requested twice on this unit within the window, by any resident.
    window_repeat = as_of - timedelta(days=REPEAT_ISSUE_WINDOW_DAYS)
    categories = [e.payload["category"] for e in on_unit
                  if e.event_type == "maintenance_requested" and e.event_timestamp >= window_repeat]
    repeat_issue = len(categories) != len(set(categories))

    # Renewal stage
    offers = [e for e in this_lease if e.event_type == "renewal_offered"]
    increase, since_offer = None, None
    if offers:
        latest = max(offers, key=lambda e: e.event_timestamp)
        p = latest.payload
        increase = round(float(_amount(p["offered_rent"]) / _amount(p["current_rent"]) - 1), 4)
        since_offer = (today - latest.event_timestamp.date()).days

    remaining = days_remaining(lease, as_of)
    overdue, overdue_days = offer_overdue(bool(offers), remaining)

    # Rewards program history
    window_reward = as_of - timedelta(days=REWARD_WINDOW_DAYS)
    rewards = [e for e in mine
               if e.event_type == "reward_eligible" and e.event_timestamp >= window_reward]

    return LeaseFeatures(
        lease_id=lease.lease_id,
        resident_id=lease.resident_id,
        as_of=as_of,
        lease_days_remaining=remaining,
        tenure_months=_months_between(tenure_start, today),
        prior_renewals=prior_renewals,
        rent_to_market_ratio=round(float(lease.monthly_rent / unit.market_rent), 4),
        months_observed=len(judged),
        on_time_payment_rate_6m=round(on_time / len(window), 4) if window else None,
        avg_days_late_6m=round(mean(days_late), 2) if days_late else None,
        partial_payment_count_6m=partial,
        returned_payment_count_6m=returned_6m,
        unpaid_at_cutoff_count=unpaid,
        delinquency_flag=delinquent,
        earlier_late_rate_this_lease=earlier_late,
        maintenance_requests_90d=requests_90d,
        avg_days_to_complete=round(mean(durations), 2) if durations else None,
        open_request_count=len(open_ages),
        max_unresolved_days=max(open_ages, default=0),
        repeat_issue_flag=repeat_issue,
        renewal_offer_sent=bool(offers),
        renewal_offer_overdue=overdue,
        offer_overdue_days=overdue_days,
        days_since_renewal_offer=since_offer,
        offered_rent_increase_pct=increase,
        renewal_signed=any(e.event_type == "renewal_signed" for e in this_lease),
        notice_given=any(e.event_type == "notice_given" for e in this_lease),
        reward_eligible_event_count_90d=len(rewards),
        historical_reward_amount_90d=float(sum(_amount(e.payload["reward_amount"]) for e in rewards)),
    )


def build_training_set(leases: list[Lease], units: list[Unit], events: list[Event],
                       snapshot_days: Sequence[int] = SNAPSHOT_DAYS_BEFORE_END,
                       ) -> list[tuple[LeaseFeatures, int]]:
    """(features, label) rows for leases with a known outcome: one per snapshot day
    on which the lease is still undecided."""
    units_by_id = {u.unit_id: u for u in units}
    by_resident: dict[str, list[Event]] = defaultdict(list)
    by_unit: dict[str, list[Event]] = defaultdict(list)
    for e in events:
        by_resident[e.resident_id].append(e)
        by_unit[e.unit_id].append(e)

    rows = []
    for lease in leases:
        y = label(lease)
        if y is None:
            continue
        relevant = list({e.event_id: e for e in by_resident[lease.resident_id]
                         + by_unit[lease.unit_id]}.values())
        for days in snapshot_days:
            features = build_features(lease, units_by_id[lease.unit_id], relevant,
                                      prediction_cutoff(lease, days))
            if not any(getattr(features, fact) for fact in RULE_FACTS):
                rows.append((features, y))
    return rows


def load_jsonl(path: Path, model) -> list:
    with open(path) as f:
        return [model.model_validate_json(line) for line in f]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--out", type=Path, default=Path("data/features.jsonl"))
    args = parser.parse_args()

    rows = build_training_set(load_jsonl(args.data / "leases.jsonl", Lease),
                              load_jsonl(args.data / "units.jsonl", Unit),
                              load_jsonl(args.data / "events.jsonl", Event))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for features, y in rows:
            f.write(json.dumps({**asdict(features), "label": y}, default=str) + "\n")
    positives = sum(y for _, y in rows)
    print(f"{len(rows)} rows ({positives} non-renewed, {len(rows) - positives} renewed) -> {args.out}")


if __name__ == "__main__":
    main()
