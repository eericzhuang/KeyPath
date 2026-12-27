"""Point-in-time features for the maintenance urgency model, one row per request.

A request's urgency is only revealed when it is completed (the `urgency` field of
maintenance_completed), so the model predicts it at the moment the request is opened.
Features use the request itself (category, repeat flag, when it was opened) and the
unit's maintenance events strictly before that moment. For the request being scored,
completion time, days_to_complete, resolution_category and urgency are outcomes and
are never features. See docs/maintenance-features.md.

Usage:
    python -m training.maintenance_features --data data/synthetic --out data/maintenance_features.jsonl
"""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean
from typing import Iterable, Optional

from app.schemas.models import Event
from training.conventions import (
    HVAC_PEAK_MONTHS,
    MAINTENANCE_CATEGORIES,
    MAINTENANCE_WINDOW_DAYS,
    REPEAT_ISSUE_WINDOW_DAYS,
    UNIT_HISTORY_DAYS,
)
from training.features import load_jsonl

URGENCIES = ("low", "medium", "high", "emergency")
URGENT = frozenset({"high", "emergency"})
MAINTENANCE_EVENTS = frozenset({"maintenance_requested", "maintenance_completed"})


@dataclass(frozen=True)
class RequestFeatures:
    request_id: str
    unit_id: str
    resident_id: str
    as_of: datetime  # when the request was opened
    # The request itself, as known when it is opened
    category: str
    repeat_issue_flag: bool
    hvac_peak_season: bool
    # The unit's earlier maintenance, by any resident, strictly before the request
    unit_requests_90d: int
    same_category_requests_180d: int
    unit_open_requests: int
    unit_avg_days_to_complete: Optional[float]
    unit_urgent_requests_365d: int


def _category(event: Event) -> str:
    """The request's category from the controlled list; any other text is "other"."""
    category = str(event.payload.get("category") or "").strip().lower()
    return category if category in MAINTENANCE_CATEGORIES else "other"


def build_request_features(request: Event, events: Iterable[Event]) -> RequestFeatures:
    """Build features for a maintenance_requested event at the moment it was opened.

    `events` may include anything (even events after the request, or on other units);
    filtering happens here.
    """
    if request.event_type != "maintenance_requested":
        raise ValueError(f"expected a maintenance_requested event, got {request.event_type}")
    opened_at = request.event_timestamp
    category = _category(request)
    earlier = [e for e in events if e.unit_id == request.unit_id
               and e.event_type in MAINTENANCE_EVENTS and e.event_timestamp < opened_at]
    opened = {e.payload["request_id"]: e for e in earlier if e.event_type == "maintenance_requested"}
    completed = {e.payload["request_id"]: e for e in earlier if e.event_type == "maintenance_completed"}

    def opened_since(days: int) -> list[Event]:
        start = opened_at - timedelta(days=days)
        return [e for e in opened.values() if e.event_timestamp >= start]

    history = [e for e in opened_since(UNIT_HISTORY_DAYS) if e.payload["request_id"] in completed]
    durations = [(completed[e.payload["request_id"]].event_timestamp - e.event_timestamp)
                 .total_seconds() / 86400 for e in history]
    urgent = sum(1 for e in history
                 if completed[e.payload["request_id"]].payload.get("urgency") in URGENT)

    return RequestFeatures(
        request_id=request.payload["request_id"],
        unit_id=request.unit_id,
        resident_id=request.resident_id,
        as_of=opened_at,
        category=category,
        repeat_issue_flag=bool(request.payload.get("repeat_issue_flag", False)),
        hvac_peak_season=category == "hvac" and opened_at.month in HVAC_PEAK_MONTHS,
        unit_requests_90d=len(opened_since(MAINTENANCE_WINDOW_DAYS)),
        same_category_requests_180d=sum(1 for e in opened_since(REPEAT_ISSUE_WINDOW_DAYS)
                                        if _category(e) == category),
        unit_open_requests=sum(1 for r in opened if r not in completed),
        unit_avg_days_to_complete=round(mean(durations), 2) if durations else None,
        unit_urgent_requests_365d=urgent,
    )


def urgency_label(completed: Event) -> str:
    urgency = completed.payload["urgency"]
    if urgency not in URGENCIES:
        raise ValueError(f"unknown urgency {urgency!r} on {completed.event_id}")
    return urgency


def build_training_set(events: list[Event]) -> list[tuple[RequestFeatures, str]]:
    """One (features, urgency) row per completed request. Open requests have no label yet."""
    by_unit: dict[str, list[Event]] = defaultdict(list)
    completed: dict[str, Event] = {}
    for e in events:
        if e.event_type in MAINTENANCE_EVENTS:
            by_unit[e.unit_id].append(e)
        if e.event_type == "maintenance_completed":
            completed[e.payload["request_id"]] = e

    rows = []
    for e in events:
        if e.event_type == "maintenance_requested" and e.payload["request_id"] in completed:
            done = completed[e.payload["request_id"]]
            rows.append((build_request_features(e, by_unit[e.unit_id]), urgency_label(done)))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--out", type=Path, default=Path("data/maintenance_features.jsonl"))
    args = parser.parse_args()

    rows = build_training_set(load_jsonl(args.data / "events.jsonl", Event))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for features, y in rows:
            f.write(json.dumps({**asdict(features), "label": y}, default=str) + "\n")
    counts = {u: sum(1 for _, y in rows if y == u) for u in URGENCIES}
    print(f"{len(rows)} rows {counts} -> {args.out}")


if __name__ == "__main__":
    main()
