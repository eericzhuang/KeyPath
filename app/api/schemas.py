"""Request and response bodies for the API.

Requests wrap the existing `Lease`, `Unit` and `Event` models (app/schemas/models.py),
so lease, unit and event records keep the snake_case field names of the synthetic
data and KeyPath's event dictionary. Request and response wrappers are camelCase, as
the ROI results already are (`expectedNetOwnerValue`); they also accept snake_case.

Validation turns input that scoring cannot read into a 422 instead of a 500:
  * Timestamps with a timezone are converted to UTC and compared without one, as the
    synthetic data is.
  * Each event type the scoring reads must carry the payload fields it reads.
  * The unit must be the lease's unit.
"""

from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.alias_generators import to_camel

from app.roi import MaintenanceValue, Portfolio, RetentionValue
from app.schemas.models import Event, Lease, Money, Unit

MAX_PORTFOLIO_LEASES = 500

# Payload fields the scoring code reads, by event type. Other event types and extra
# fields are accepted and ignored.
REQUIRED_PAYLOAD = {
    "rent_charged": ("due_date", "amount_due"),
    "payment": ("due_date", "amount_paid"),
    "delinquency": ("due_date",),
    "maintenance_requested": ("request_id", "category"),
    "maintenance_completed": ("request_id",),
    "renewal_offered": ("offered_rent", "current_rent"),
    "reward_eligible": ("reward_amount",),
}
DATE_FIELDS = {"due_date"}
AMOUNT_FIELDS = {"amount_due", "amount_paid", "offered_rent", "current_rent", "reward_amount"}


class APIModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True,
                              serialize_by_alias=True)


def naive_utc(t: datetime) -> datetime:
    return t.astimezone(timezone.utc).replace(tzinfo=None) if t.tzinfo else t


def check_event(e: Event) -> Event:
    for name in REQUIRED_PAYLOAD.get(e.event_type, ()):
        if name not in e.payload or e.payload[name] is None:
            raise ValueError(f"event {e.event_id}: {e.event_type} needs payload.{name}")
        value = e.payload[name]
        try:
            if name in DATE_FIELDS:
                date.fromisoformat(str(value))
            elif name in AMOUNT_FIELDS:
                Decimal(str(value))
        except (ValueError, InvalidOperation):
            raise ValueError(f"event {e.event_id}: payload.{name} is not a valid "
                             f"{'date' if name in DATE_FIELDS else 'number'}: {value!r}")
    if e.event_timestamp.tzinfo:
        e = e.model_copy(update={"event_timestamp": naive_utc(e.event_timestamp)})
    return e


# ---- requests ----------------------------------------------------------------------

class LeaseInput(APIModel):
    """One lease with its unit and its events. Events after `asOf` may be included;
    they are ignored, so a caller can send a lease's whole history."""

    lease: Lease
    unit: Unit
    events: list[Event] = []

    @field_validator("events")
    @classmethod
    def _events(cls, events: list[Event]) -> list[Event]:
        return [check_event(e) for e in events]

    @model_validator(mode="after")
    def _unit(self) -> "LeaseInput":
        if self.lease.unit_id != self.unit.unit_id:
            raise ValueError(f"lease {self.lease.lease_id} is on unit {self.lease.unit_id}, "
                             f"but unit {self.unit.unit_id} was sent")
        return self


class _Scored(APIModel):
    as_of: datetime = Field(description="Score as of this moment. A date means its midnight: "
                                        "events from that day are not yet visible.")
    assumption_set_id: Optional[str] = Field(None, description="Defaults to roi_demo_v1.")

    @field_validator("as_of")
    @classmethod
    def _as_of(cls, t: datetime) -> datetime:
        return naive_utc(t)


class ScoreRequest(_Scored, LeaseInput):
    pass


class PortfolioRequest(_Scored):
    leases: list[LeaseInput] = Field(min_length=1, max_length=MAX_PORTFOLIO_LEASES)

    @model_validator(mode="after")
    def _unique(self) -> "PortfolioRequest":
        seen, dupes = set(), set()
        for item in self.leases:
            (dupes if item.lease.lease_id in seen else seen).add(item.lease.lease_id)
        if dupes:
            raise ValueError(f"each lease may appear once; repeated: {sorted(dupes)}")
        return self


# ---- responses ---------------------------------------------------------------------

class RenewalOut(APIModel):
    risk: int = Field(description="0-100, chance of non-renewal")
    confidence: Optional[float] = Field(description="0-1, how far the risk can be trusted")
    basis: str = Field(description='"model", or "fact" when an event settles it')
    probability: Optional[float]
    reasons: list[str]


class MaintenanceOut(APIModel):
    level: str = Field(description="low / medium / high")
    issue: Optional[str] = Field(description="category of the request behind the level")
    request_id: Optional[str]
    reasons: list[str]


class StepOut(APIModel):
    code: str
    text: str
    kind: str = Field(description="retention or maintenance")
    reward: float
    cost: float
    why: list[str]


class ActionOut(APIModel):
    action: str
    text: str
    steps: list[StepOut]
    rationale: list[str]
    intervention_cost: float
    assumption_set_id: str
    needs_human_approval: bool = Field(description="Always true (QA-10)")
    status: str = Field(description="Always pending_review: the API never acts on it")
    caution: Optional[str]


class RoiOut(APIModel):
    retention: RetentionValue
    maintenance: Optional[MaintenanceValue] = Field(
        description="Present when the action has a maintenance step; kept apart from retention")


class ScoreResponse(APIModel):
    lease_id: str
    resident_id: str
    unit_id: str
    property_id: str
    as_of: datetime
    days_remaining: int
    renewal: RenewalOut
    maintenance: MaintenanceOut
    action: ActionOut
    roi: RoiOut


class PortfolioRow(APIModel):
    lease_id: str
    resident_id: str
    unit_id: str
    property_id: str
    days_remaining: int
    risk: int
    confidence: Optional[float]
    basis: str
    maintenance_level: str
    maintenance_issue: Optional[str]
    action: str
    action_text: str
    intervention_cost: float
    caution: Optional[str]
    status: str
    retention_net_value: Money = Field(description="Expected net owner value, retention")
    maintenance_net_value: Optional[Money] = Field(
        description="Expected net owner value, maintenance; null without a maintenance step")


class Skipped(APIModel):
    lease_id: str
    reason: str


class PortfolioResponse(APIModel):
    as_of: datetime
    assumption_set_id: str
    formula_version: str
    leases: list[PortfolioRow] = Field(description="Highest renewal risk first")
    skipped: list[Skipped] = Field(description="Leases not running at asOf, left out")
    totals: Portfolio = Field(description="app.roi.aggregate over every lease scored: "
                                          "retention and maintenance apart, each saving once")


class AssumptionSetInfo(APIModel):
    assumption_set_id: str
    status: str
    description: str


class Health(APIModel):
    status: str = Field(description='"ok", or "unavailable" when the models did not load')
    models_loaded: bool
    detail: Optional[str] = None
    assumption_sets: list[str]
    formula_version: str
