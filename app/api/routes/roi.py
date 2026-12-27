"""POST /roi/retention, POST /roi/maintenance and GET /assumption-sets.

The what-if calculator and the assumption sets need no trained models, so they work
even when /score answers 503.
"""

from fastapi import APIRouter, HTTPException, Request

from app.api import roi
from app.api.engine import UnknownAssumptionSet
from app.roi import AssumptionSet, MaintenanceValue, RetentionValue

router = APIRouter(tags=["roi"])


def _sets(request: Request) -> dict[str, AssumptionSet]:
    return request.app.state.assumption_sets


@router.post("/roi/retention", response_model=RetentionValue)
def retention(req: roi.RetentionWhatIf, request: Request) -> RetentionValue:
    """Expected owner value of one retention action, with every assumption and formula
    step. Change the action's lift or reward, the rent, or any assumption to see how the
    result moves."""
    try:
        return roi.calculate_retention(_sets(request), req)
    except (UnknownAssumptionSet, roi.UnknownAction, ValueError) as e:
        raise HTTPException(status_code=422, detail=str(e))


@router.post("/roi/maintenance", response_model=MaintenanceValue)
def maintenance(req: roi.MaintenanceWhatIf, request: Request) -> MaintenanceValue:
    """Expected owner value of acting on one maintenance issue, kept apart from
    retention value."""
    try:
        return roi.calculate_maintenance(_sets(request), req)
    except (UnknownAssumptionSet, roi.UnknownAction, ValueError) as e:
        raise HTTPException(status_code=422, detail=str(e))


@router.get("/assumption-sets", response_model=list[roi.AssumptionSetSummary])
def assumption_sets(request: Request) -> list[roi.AssumptionSetSummary]:
    """The assumption sets available, by id."""
    return [roi.summary(a) for _, a in sorted(_sets(request).items())]


@router.get("/assumption-sets/{assumption_set_id}", response_model=roi.AssumptionSetDetail)
def assumption_set(assumption_set_id: str, request: Request) -> roi.AssumptionSetDetail:
    """One set's values: its defaults, each action's own values, property overrides."""
    sets = _sets(request)
    if assumption_set_id not in sets:
        raise HTTPException(status_code=404, detail=f"unknown assumption set "
                                                    f"{assumption_set_id!r}; available: {sorted(sets)}")
    return roi.detail(sets[assumption_set_id])
