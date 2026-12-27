"""POST /score and POST /portfolio. Stateless: every request carries its own data."""

from fastapi import APIRouter, Depends, HTTPException, Request

from app.api import service
from app.api.engine import Engine, UnknownAssumptionSet
from app.api.schemas import PortfolioRequest, PortfolioResponse, ScoreRequest, ScoreResponse

router = APIRouter(tags=["scoring"])


def get_engine(request: Request) -> Engine:
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        detail = getattr(request.app.state, "engine_error", None) or "models are not loaded"
        raise HTTPException(status_code=503, detail=detail)
    return engine


@router.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest, engine: Engine = Depends(get_engine)) -> ScoreResponse:
    """Renewal risk, maintenance risk, a recommended action and its owner ROI for one
    lease, from the events sent with it. The action always waits for human approval."""
    try:
        return service.score(engine, req)
    except (UnknownAssumptionSet, service.LeaseNotRunning) as e:
        raise HTTPException(status_code=422, detail=str(e))


@router.post("/portfolio", response_model=PortfolioResponse)
def portfolio(req: PortfolioRequest, engine: Engine = Depends(get_engine)) -> PortfolioResponse:
    """Score every lease sent, highest renewal risk first, with portfolio ROI totals.
    Leases not running at asOf are listed under `skipped`."""
    try:
        return service.portfolio(engine, req)
    except UnknownAssumptionSet as e:
        raise HTTPException(status_code=422, detail=str(e))
