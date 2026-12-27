"""The demo seed file: a small synthetic portfolio for the demo UI, in the request format.

`demo/portfolio.json` is a ready-to-send `POST /portfolio` body (docs/api.md):
`asOf`, `assumptionSetId` and `leases`, each lease with its unit and its events. It is
the "seeded landlord test account" the KeyPath product guide recommends (section 3).

  * **Not the training data.** It is generated with its own seed (DEMO_SEED), not the
    training seed (42) or the holdout seed (7), so the demo never scores leases the
    models were trained on.
  * **Every lease is running on DEMO_AS_OF**, and its status is "active": on that date
    the outcome isn't known yet. (Scoring never reads the status.)
  * **Each lease carries its whole history**, the resident's events and the unit's,
    up to the end of the simulation. Events after `asOf` are ignored by scoring, so the
    demo can move `asOf` forward and send the same file again (issue #12, "moving
    through time").
  * **Lease ends are spread over the next twelve months**, so the worklist has leases
    at every stage. With DEMO_SEED the file gets every recommended action, and both a
    medium and a high maintenance risk (tests/test_demo_seed.py checks this).

`demo/properties.json` holds the property names and cities for the demo UI to show.
They are not part of the request: POST /portfolio takes leases, units and events.

Usage:
    python -m training.demo_seed            # writes demo/portfolio.json, demo/properties.json
"""

import argparse
import json
from datetime import date
from pathlib import Path

from app.schemas.models import Event, LeaseStatus
from training.generate_synthetic import GeneratorConfig, SyntheticDataset, generate

DEMO_SEED = 2037
TRAINING_SEEDS = (42, 7)  # training data and holdout (README, docs/training.md)
DEMO_AS_OF = date(2026, 12, 1)
DEMO_CONFIG = GeneratorConfig(
    seed=DEMO_SEED,
    n_properties=5,
    min_units_per_property=8,
    max_units_per_property=14,
    start_date=date(2025, 1, 1),
    months=30,  # through June 2027, so there is history to move into
    first_lease_spread_months=11,  # lease ends spread over the year
)
ASSUMPTION_SET_ID = "roi_demo_v1"
DEFAULT_OUT = Path("demo/portfolio.json")
PROPERTIES_FILE = "properties.json"  # next to the portfolio file


def _dump(model) -> dict:
    return json.loads(model.model_dump_json())


def lease_events(dataset: SyntheticDataset, resident_id: str, unit_id: str) -> list[Event]:
    """The resident's events and the unit's (the unit's maintenance history counts
    toward repeat issues, whoever lived there)."""
    return [e for e in dataset.events if e.resident_id == resident_id or e.unit_id == unit_id]


def build_request(dataset: SyntheticDataset, as_of: date = DEMO_AS_OF) -> dict:
    """A POST /portfolio body with every lease running on `as_of`."""
    units = {u.unit_id: u for u in dataset.units}
    items = []
    for lease in dataset.leases:
        if not lease.start_date <= as_of <= lease.end_date:
            continue
        items.append({
            "lease": _dump(lease.model_copy(update={"status": LeaseStatus.ACTIVE})),
            "unit": _dump(units[lease.unit_id]),
            "events": [_dump(e) for e in lease_events(dataset, lease.resident_id,
                                                       lease.unit_id)],
        })
    items.sort(key=lambda item: item["lease"]["lease_id"])
    return {"asOf": as_of.isoformat(), "assumptionSetId": ASSUMPTION_SET_ID, "leases": items}


def to_json(request: dict) -> str:
    """Readable and diffable: one lease, unit or event per line."""
    def line(value) -> str:
        return json.dumps(value, separators=(", ", ": "))

    out = ["{",
           f'  "asOf": {line(request["asOf"])},',
           f'  "assumptionSetId": {line(request["assumptionSetId"])},',
           '  "leases": [']
    for i, item in enumerate(request["leases"]):
        out += ["    {",
                f'      "lease": {line(item["lease"])},',
                f'      "unit": {line(item["unit"])},',
                '      "events": [']
        out += [f"        {line(e)}{',' if j < len(item['events']) - 1 else ''}"
                for j, e in enumerate(item["events"])]
        out += ["      ]", "    }" + ("," if i < len(request["leases"]) - 1 else "")]
    out += ["  ]", "}"]
    return "\n".join(out) + "\n"


def properties_json(dataset: SyntheticDataset) -> str:
    return json.dumps([_dump(p) for p in dataset.properties], indent=2) + "\n"


def demo_request() -> dict:
    return build_request(generate(DEMO_CONFIG))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    dataset = generate(DEMO_CONFIG)
    request = build_request(dataset)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(to_json(request))
    (args.out.parent / PROPERTIES_FILE).write_text(properties_json(dataset))
    n_events = sum(len(item["events"]) for item in request["leases"])
    print(f"wrote {args.out}: {len(request['leases'])} leases, {n_events} events, "
          f"asOf {request['asOf']}")


if __name__ == "__main__":
    main()
