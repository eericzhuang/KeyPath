"""Score requests: the API's logic, apart from HTTP.

Each function takes the loaded engine and a validated request and returns a response.
Nothing is stored, and the same request always gives the same response.
"""

from dataclasses import asdict
from datetime import datetime

from app.api.engine import Engine
from app.api.schemas import (ActionOut, LeaseInput, MaintenanceOut, PortfolioRequest,
                             PortfolioResponse, PortfolioRow, RenewalOut, RoiOut,
                             ScoreRequest, ScoreResponse, Skipped)
from app.roi import FORMULA_VERSION, AssumptionSet, aggregate
from training.features import days_remaining, last_visible_day
from training.scoring import score_lease


class LeaseNotRunning(ValueError):
    pass


def check_running(item: LeaseInput, as_of: datetime) -> None:
    """A lease is scored only while it runs: from midnight on its start date until the
    end of its end date (asOf midnight the day after, when the last day is visible)."""
    lease = item.lease
    if not (lease.start_date <= as_of.date() and last_visible_day(as_of) <= lease.end_date):
        raise LeaseNotRunning(f"lease {lease.lease_id} runs {lease.start_date} to "
                              f"{lease.end_date}; asOf {as_of.isoformat()} is outside it")


def score_one(engine: Engine, item: LeaseInput, as_of: datetime,
              assumptions: AssumptionSet) -> ScoreResponse:
    check_running(item, as_of)
    out = score_lease(engine.renewal_model, engine.maintenance_model, item.lease, item.unit,
                      item.events, as_of, assumptions)
    action = asdict(out["action"])
    # The ROI used this set, so the action names it too (the action's costs follow
    # roi_demo_v1; see docs/api.md).
    action["assumption_set_id"] = assumptions.assumption_set_id
    return ScoreResponse(
        lease_id=item.lease.lease_id, resident_id=item.lease.resident_id,
        unit_id=item.unit.unit_id, property_id=item.unit.property_id, as_of=as_of,
        days_remaining=days_remaining(item.lease, as_of),
        renewal=RenewalOut(**asdict(out["renewal"])),
        maintenance=MaintenanceOut(**asdict(out["maintenance"])),
        action=ActionOut(**action),
        roi=RoiOut(retention=out["roi"].retention, maintenance=out["roi"].maintenance),
    )


def score(engine: Engine, req: ScoreRequest) -> ScoreResponse:
    return score_one(engine, req, req.as_of, engine.assumptions(req.assumption_set_id))


def _row(s: ScoreResponse) -> PortfolioRow:
    return PortfolioRow(
        lease_id=s.lease_id, resident_id=s.resident_id, unit_id=s.unit_id,
        property_id=s.property_id, days_remaining=s.days_remaining,
        risk=s.renewal.risk, confidence=s.renewal.confidence, basis=s.renewal.basis,
        maintenance_level=s.maintenance.level, maintenance_issue=s.maintenance.issue,
        action=s.action.action, action_text=s.action.text,
        intervention_cost=s.action.intervention_cost, caution=s.action.caution,
        status=s.action.status,
        retention_net_value=s.roi.retention.expected_net_owner_value,
        maintenance_net_value=(s.roi.maintenance.expected_net_owner_value
                               if s.roi.maintenance else None),
    )


def portfolio(engine: Engine, req: PortfolioRequest) -> PortfolioResponse:
    assumptions = engine.assumptions(req.assumption_set_id)
    scored, skipped, results = [], [], []
    for item in req.leases:
        try:
            s = score_one(engine, item, req.as_of, assumptions)
        except LeaseNotRunning as e:
            skipped.append(Skipped(lease_id=item.lease.lease_id, reason=str(e)))
            continue
        scored.append(s)
        results.append(s.roi.retention)
        if s.roi.maintenance:
            results.append(s.roi.maintenance)
    rows = sorted((_row(s) for s in scored), key=lambda r: (-r.risk, r.lease_id))
    return PortfolioResponse(as_of=req.as_of, assumption_set_id=assumptions.assumption_set_id,
                             formula_version=FORMULA_VERSION, leases=rows, skipped=skipped,
                             totals=aggregate(results))
