"""What the API loads once at startup: the trained models and the ROI assumption sets.

These are configuration, not data. The API keeps no leases, events or results between
requests: every request carries the data it is scored on.
"""

from dataclasses import dataclass
from pathlib import Path

from app.roi import AssumptionSet, load_assumption_set
from app.roi.assumptions import ASSUMPTION_SET_DIR, DEFAULT_ASSUMPTION_SET_ID
from training.linear_model import LinearModel

RENEWAL_MODEL = "renewal_risk.json"
MAINTENANCE_MODEL = "maintenance_urgency.json"


class UnknownAssumptionSet(LookupError):
    pass


@dataclass(frozen=True)
class Engine:
    renewal_model: LinearModel
    maintenance_model: LinearModel
    assumption_sets: dict[str, AssumptionSet]

    def assumptions(self, assumption_set_id: str | None) -> AssumptionSet:
        return pick_assumption_set(self.assumption_sets, assumption_set_id)


def pick_assumption_set(sets: dict[str, AssumptionSet],
                        assumption_set_id: str | None) -> AssumptionSet:
    key = assumption_set_id or DEFAULT_ASSUMPTION_SET_ID
    if key not in sets:
        raise UnknownAssumptionSet(f"unknown assumption set {key!r}; available: {sorted(sets)}")
    return sets[key]


def load_assumption_sets(directory: Path = ASSUMPTION_SET_DIR) -> dict[str, AssumptionSet]:
    return {p.stem: load_assumption_set(p.stem, directory)
            for p in sorted(directory.glob("*.json"))}


def load_engine(model_dir: Path) -> Engine:
    """Load the models written by `python -m training.train --out <model_dir>`."""
    missing = [n for n in (RENEWAL_MODEL, MAINTENANCE_MODEL) if not (model_dir / n).is_file()]
    if missing:
        raise FileNotFoundError(
            f"no {', '.join(missing)} in {model_dir}; run `python -m training.train` first")
    return Engine(renewal_model=LinearModel.load(model_dir / RENEWAL_MODEL),
                  maintenance_model=LinearModel.load(model_dir / MAINTENANCE_MODEL),
                  assumption_sets=load_assumption_sets())
