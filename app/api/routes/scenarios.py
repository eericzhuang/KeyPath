"""GET /scenarios and GET /scenarios/{id}: KeyPath's scenarios S01-S10, their expected
output next to ours. Needs no request data: the scenarios are built in."""

from fastapi import APIRouter, Depends, HTTPException

from app.api.engine import Engine
from app.api.routes.scoring import get_engine
from app.api.scenarios import (ScenarioList, ScenarioResult, UnknownScenario, all_scenarios,
                               one_scenario)

router = APIRouter(tags=["scenarios"])


@router.get("/scenarios", response_model=ScenarioList)
def scenarios(engine: Engine = Depends(get_engine)) -> ScenarioList:
    """All ten scenarios, each with KeyPath's expected output, ours, and whether they match."""
    return all_scenarios(engine)


@router.get("/scenarios/{scenario_id}", response_model=ScenarioResult)
def scenario(scenario_id: str, engine: Engine = Depends(get_engine)) -> ScenarioResult:
    """One scenario, by id (S01-S10)."""
    try:
        return one_scenario(engine, scenario_id)
    except UnknownScenario as e:
        raise HTTPException(status_code=404, detail=str(e))
