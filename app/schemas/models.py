from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import Annotated, Optional

from pydantic import BaseModel, Field, PlainSerializer

# Exact decimal arithmetic in Python, a plain number in JSON (as in the KeyPath dictionary).
Money = Annotated[Decimal, PlainSerializer(float, return_type=float, when_used="json")]


class LeaseStatus(str, Enum):
    ACTIVE = "active"
    RENEWED = "renewed"
    NON_RENEWED = "non_renewed"


class Property(BaseModel):
    property_id: str
    name: str
    city: str
    state: str


class Unit(BaseModel):
    unit_id: str
    property_id: str
    bedrooms: int
    market_rent: Money


class Resident(BaseModel):
    resident_id: str
    household_id: str


class Lease(BaseModel):
    lease_id: str
    unit_id: str
    resident_id: str
    start_date: date
    end_date: date
    monthly_rent: Money
    status: LeaseStatus


class Event(BaseModel):
    """Generic normalized event. `payload` holds event-type-specific fields
    until individual event types earn their own model."""

    event_id: str
    event_type: str
    event_timestamp: datetime
    resident_id: Optional[str] = None
    property_id: Optional[str] = None
    unit_id: Optional[str] = None
    lease_id: Optional[str] = None
    payload: dict = Field(default_factory=dict)
