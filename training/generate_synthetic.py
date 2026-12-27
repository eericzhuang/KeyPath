"""Synthetic data generator for the renewal-risk pipeline.

Emits the records defined in app/schemas/models.py as JSON Lines, one file per model:
properties, units, residents, leases, events. Payment facts exist only as events.

The simulation walks each unit month by month. Residents have a hidden payment
reliability and properties a hidden maintenance responsiveness; at each lease end
a non-renewal probability is computed from the resident's history (late/returned
payments, maintenance turnaround, offered rent increase, rent vs market, renewal
offer timing, financial hardship, rent still owed, rewards earned). Hidden values
are never written out -- only observable records.

Maintenance urgency is what the maintenance-risk model predicts, so it is never put on
the request. It depends on observable things (category, season, a repeat of the same
category on the unit), plus noise. It is recorded on maintenance_completed as the
assessed urgency, and that is the training label.

Event contract. This covers all twelve events in the KeyPath Resident Event & Data
Dictionary; we keep our own snake_case naming. Every event's time is in
`event_timestamp` (KeyPath's occurredAt, openedAt, completedAt, offeredAt, signedAt,
noticeDate, moveOutDate and paymentDate). Amounts are JSON numbers.

  KeyPath event           ours                   payload
  MoveIn                  move_in                {}
  NoticeGiven             notice_given           expected_move_out_date
  MoveOut                 move_out               {}
  RentCharge              rent_charged           due_date, amount_due
  Rent payment received   payment                payment_id, due_date, amount_due, amount_paid, days_late
  PaymentReturned         payment_returned       payment_id, due_date, amount
  Delinquency             delinquency            due_date, days_past_due, amount_outstanding
  MaintenanceRequest      maintenance_requested  request_id, category, repeat_issue_flag
  MaintenanceCompleted    maintenance_completed  request_id, category, resolution_category,
                                                 days_to_complete, urgency (training label)
  LeaseRenewalOffered     renewal_offered        current_rent, offered_rent, proposed_start_date
  LeaseRenewalSigned      renewal_signed         new_rent, new_lease_end_date
  RewardEligibleEvent     reward_eligible        trigger_event_type, reward_type, reward_amount

Simulation rules (not yet fields on the models):
  * Leases start on the 1st of a month and run 12 months.
  * Each unit's first lease starts 0 to first_lease_spread_months (default 2) months
    into the simulation. The demo seed spreads them over a year (training/demo_seed.py).
  * Rent is charged on the 1st of each month (a rent_charged event). Rent still not
    paid in full DELINQUENCY_DAYS_PAST_DUE days later raises a delinquency event.
  * Renewal offers usually go out 90-120 days before lease end; some go out 60-89 days
    before, and some are never sent.
    Residents who stay sign 5-45 days after the offer (no later than 30 days before
    end); leavers give notice 30-60 days before end. So a lease still undecided
    close to its end usually leaves (KeyPath scenarios S09, S10).
  * Some residents hit a financial hardship partway through, after which they pay
    less reliably (a declining payment pattern).
  * Some partial payments are never caught up. That balance stays owed (its
    delinquency never clears) and makes non-renewal more likely, on later leases too.
  * Half of households are enrolled in the rewards program and earn a reward for each
    month's rent paid in full within ON_TIME_DAYS. Rewards make renewal slightly more
    likely.
  * Nothing on or after the simulation end date is emitted. Leases still
    running at that point are ACTIVE (outcome unknown).

Usage:
    python -m training.generate_synthetic --seed 42 --out data/synthetic
"""

import argparse
import math
import random
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Optional

from app.schemas.models import Event, Lease, LeaseStatus, Property, Resident, Unit
from training.conventions import MAINTENANCE_CATEGORIES

LEASE_TERM_MONTHS = 12

# Renewal offers: most go out 90-120 days before lease end, some later, a few never.
OFFER_TIMING = [((90, 120), 0.75), ((60, 89), 0.17), (None, 0.08)]
LATE_OFFER_DAYS = 75  # an offer this close to lease end leaves little time to decide
# Residents who stay sign 5-45 days after their offer, but no later than 30 days before
# lease end; without an offer they sign 30-60 days before end. Leavers give notice
# 30-60 days before end. So a lease still undecided close to its end usually leaves.
SIGNING_DELAY_DAYS = (5, 45)
LAST_SIGNING_DAYS_BEFORE_END = 30
NO_OFFER_SIGNING_DAYS_BEFORE_END = (30, 60)
NOTICE_DAYS_BEFORE_END = (30, 60)

# Payments
ON_TIME_DAYS = 4
DELINQUENCY_DAYS_PAST_DUE = 15
HARDSHIP_RATE = 0.2  # share of residents who hit a hardship during the simulation
HARDSHIP_RELIABILITY_DROP = (0.25, 0.45)

CITIES = [
    ("St. Louis", "MO"),
    ("Kansas City", "MO"),
    ("Memphis", "TN"),
    ("Indianapolis", "IN"),
    ("Columbus", "OH"),
]
NAME_PREFIXES = ["Oak", "Maple", "Cedar", "River", "Park", "Stone", "Willow", "Lake"]
NAME_SUFFIXES = ["Commons", "Apartments", "Place", "Terrace", "Court", "Flats"]
BASE_RENT_BY_BEDROOMS = {0: 850, 1: 1050, 2: 1350, 3: 1700}

# ID prefixes follow the dictionary's examples (demo_1842, prop_001, unit_2B, lease_884, req_301).
ID_FORMATS = {
    "property": ("prop_", 3),
    "unit": ("unit_", 5),
    "resident": ("demo_", 5),
    "household": ("hh_", 5),
    "lease": ("lease_", 5),
    "payment": ("pay_", 6),
    "request": ("req_", 6),
    "event": ("evt_", 7),
}

MAINTENANCE_CATEGORY_WEIGHTS = [30, 20, 10, 20, 8, 12]
MAINTENANCE_URGENCIES = ["low", "medium", "high", "emergency"]
# Urgency weights (low, medium, high, emergency) by category.
MAINTENANCE_URGENCY_WEIGHTS = {
    "plumbing": [30, 35, 25, 10],
    "hvac": [25, 35, 30, 10],
    "electrical": [25, 35, 28, 12],
    "appliance": [45, 40, 13, 2],
    "pest": [40, 40, 18, 2],
    "other": [55, 35, 9, 1],
}
HVAC_PEAK_MONTHS = {12, 1, 2, 6, 7, 8}
REPEAT_WINDOW_DAYS = 180
# Each unit has one hidden weak-spot category that is this many times more likely to break.
WEAK_SPOT_MULTIPLIER = 3
MAINTENANCE_BASE_DAYS = {"low": 14, "medium": 7, "high": 3, "emergency": 1}
RESOLUTION_CATEGORIES = ["repair_completed", "part_replaced", "no_issue_found", "vendor_referred"]
RESOLUTION_WEIGHTS = [80, 10, 7, 3]

REWARD_ENROLLMENT_RATE = 0.5
ON_TIME_REWARD = {"trigger_event_type": "on_time_payment", "reward_type": "cash_equivalent",
                  "reward_amount": 25.0}


@dataclass
class GeneratorConfig:
    seed: int = 42
    n_properties: int = 20
    min_units_per_property: int = 20
    max_units_per_property: int = 60
    start_date: date = date(2024, 1, 1)
    months: int = 24
    first_lease_spread_months: int = 2  # each unit's first lease starts 0 to this many months in


@dataclass
class SyntheticDataset:
    properties: list[Property] = field(default_factory=list)
    units: list[Unit] = field(default_factory=list)
    residents: list[Resident] = field(default_factory=list)
    leases: list[Lease] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)

    def tables(self) -> dict[str, list]:
        return {
            "properties": self.properties,
            "units": self.units,
            "residents": self.residents,
            "leases": self.leases,
            "events": self.events,
        }


@dataclass
class _Household:
    """Hidden per-household traits. Never written out."""
    reliability: float
    enrolled: bool
    hardship_from: Optional[date] = None
    hardship_drop: float = 0.0
    # Due dates never paid in full. The balance stays owed across this household's leases.
    unpaid_due_dates: int = 0

    def reliability_on(self, d: date) -> float:
        if self.hardship_from is not None and d >= self.hardship_from:
            return max(0.05, self.reliability - self.hardship_drop)
        return self.reliability


def add_months(d: date, n: int) -> date:
    """Add n months to a date that falls on the 1st of a month."""
    years, month_index = divmod(d.month - 1 + n, 12)
    return date(d.year + years, month_index + 1, 1)


def money(value: float) -> Decimal:
    return Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


class _Generator:
    def __init__(self, config: GeneratorConfig):
        self.config = config
        self.rng = random.Random(config.seed)
        self.sim_start = config.start_date.replace(day=1)
        self.sim_end = add_months(self.sim_start, config.months)  # exclusive
        self.data = SyntheticDataset()
        self._counters: dict[str, int] = {}

    def _next_id(self, kind: str) -> str:
        prefix, width = ID_FORMATS[kind]
        self._counters[kind] = self._counters.get(kind, 0) + 1
        return f"{prefix}{self._counters[kind]:0{width}d}"

    def _timestamp(self, d: date) -> datetime:
        return datetime.combine(d, time(self.rng.randint(7, 21), self.rng.randint(0, 59)))

    def _emit(self, event_type: str, when: datetime, *, resident_id: str, unit: Unit,
              lease_id: Optional[str], payload: Optional[dict] = None) -> Optional[datetime]:
        if when.date() >= self.sim_end:
            return None
        self.data.events.append(Event(
            event_id=self._next_id("event"),
            event_type=event_type,
            event_timestamp=when,
            resident_id=resident_id,
            property_id=unit.property_id,
            unit_id=unit.unit_id,
            lease_id=lease_id,
            payload=payload or {},
        ))
        return when

    def run(self) -> SyntheticDataset:
        cfg = self.config
        for _ in range(cfg.n_properties):
            city, state = self.rng.choice(CITIES)
            prop = Property(
                property_id=self._next_id("property"),
                name=f"{self.rng.choice(NAME_PREFIXES)} {self.rng.choice(NAME_SUFFIXES)}",
                city=city,
                state=state,
            )
            self.data.properties.append(prop)
            # Hidden: how slowly this property's maintenance team closes requests.
            slowness = self.rng.uniform(0.6, 2.0)
            n_units = self.rng.randint(cfg.min_units_per_property, cfg.max_units_per_property)
            for _ in range(n_units):
                bedrooms = self.rng.choices([0, 1, 2, 3], weights=[10, 40, 35, 15])[0]
                unit = Unit(
                    unit_id=self._next_id("unit"),
                    property_id=prop.property_id,
                    bedrooms=bedrooms,
                    market_rent=money(BASE_RENT_BY_BEDROOMS[bedrooms] * self.rng.uniform(0.85, 1.25)),
                )
                self.data.units.append(unit)
                self._simulate_unit(unit, slowness)

        self.data.events.sort(key=lambda e: (e.event_timestamp, e.event_id))
        return self.data

    def _new_household(self, move_in: date) -> _Household:
        household = _Household(reliability=self.rng.betavariate(8, 2),
                               enrolled=self.rng.random() < REWARD_ENROLLMENT_RATE)
        if self.rng.random() < HARDSHIP_RATE:
            household.hardship_from = add_months(move_in, self.rng.randint(2, self.config.months))
            household.hardship_drop = self.rng.uniform(*HARDSHIP_RELIABILITY_DROP)
        return household

    def _simulate_unit(self, unit: Unit, slowness: float) -> None:
        maintenance_rate = self.rng.uniform(0.05, 0.35)  # hidden: requests per month
        weak_spot = self.rng.choice(MAINTENANCE_CATEGORIES)  # hidden
        self._unit_category_weights = [
            w * (WEAK_SPOT_MULTIPLIER if c == weak_spot else 1)
            for c, w in zip(MAINTENANCE_CATEGORIES, MAINTENANCE_CATEGORY_WEIGHTS)
        ]
        self._unit_requests: list[tuple[datetime, str]] = []
        cursor = add_months(self.sim_start, self.rng.randint(0, self.config.first_lease_spread_months))
        resident: Optional[Resident] = None
        household: Optional[_Household] = None
        rent = Decimal(0)

        while cursor < self.sim_end:
            lease_id = self._next_id("lease")
            if resident is None:
                resident = Resident(
                    resident_id=self._next_id("resident"),
                    household_id=self._next_id("household"),
                )
                self.data.residents.append(resident)
                household = self._new_household(cursor)
                rent = money(float(unit.market_rent) * self.rng.uniform(0.92, 1.05))
                self._emit("move_in", self._timestamp(cursor), resident_id=resident.resident_id,
                           unit=unit, lease_id=lease_id)

            end_date = add_months(cursor, LEASE_TERM_MONTHS) - timedelta(days=1)
            history = self._simulate_lease_months(unit, resident, household, lease_id, cursor,
                                                  rent, maintenance_rate, slowness)

            window = self.rng.choices([w for w, _ in OFFER_TIMING], [p for _, p in OFFER_TIMING])[0]
            offer_days = self.rng.randint(*window) if window else None
            increase = self.rng.uniform(0.0, 0.08) if offer_days else 0.0
            offered_rent = money(float(rent) * (1 + increase))
            if offer_days:
                self._emit("renewal_offered", self._timestamp(end_date - timedelta(days=offer_days)),
                           resident_id=resident.resident_id, unit=unit, lease_id=lease_id,
                           payload={"current_rent": float(rent), "offered_rent": float(offered_rent),
                                    "proposed_start_date": (end_date + timedelta(days=1)).isoformat()})

            decision_day = end_date - timedelta(days=LAST_SIGNING_DAYS_BEFORE_END)
            renews = self.rng.random() >= self._non_renewal_probability(
                history, offer_days, increase, rent, unit.market_rent,
                in_hardship=household.reliability_on(decision_day) < household.reliability,
                owes_rent=household.unpaid_due_dates > 0)

            if end_date >= self.sim_end:
                status = LeaseStatus.ACTIVE
            elif renews:
                status = LeaseStatus.RENEWED
            else:
                status = LeaseStatus.NON_RENEWED

            self.data.leases.append(Lease(
                lease_id=lease_id,
                unit_id=unit.unit_id,
                resident_id=resident.resident_id,
                start_date=cursor,
                end_date=end_date,
                monthly_rent=rent,
                status=status,
            ))

            if renews:
                if offer_days:  # always at least 5 days after the offer
                    days_before = max(LAST_SIGNING_DAYS_BEFORE_END,
                                      offer_days - self.rng.randint(*SIGNING_DELAY_DAYS))
                else:
                    days_before = self.rng.randint(*NO_OFFER_SIGNING_DAYS_BEFORE_END)
                signed = end_date - timedelta(days=days_before)
                new_end = add_months(cursor, 2 * LEASE_TERM_MONTHS) - timedelta(days=1)
                self._emit("renewal_signed", self._timestamp(signed),
                           resident_id=resident.resident_id, unit=unit, lease_id=lease_id,
                           payload={"new_rent": float(offered_rent),
                                    "new_lease_end_date": new_end.isoformat()})
                rent = offered_rent
                cursor = add_months(cursor, LEASE_TERM_MONTHS)
            else:
                notice = end_date - timedelta(days=self.rng.randint(*NOTICE_DAYS_BEFORE_END))
                self._emit("notice_given", self._timestamp(notice),
                           resident_id=resident.resident_id, unit=unit, lease_id=lease_id,
                           payload={"expected_move_out_date": end_date.isoformat()})
                self._emit("move_out", self._timestamp(end_date),
                           resident_id=resident.resident_id, unit=unit, lease_id=lease_id)
                resident = None
                vacancy_months = self.rng.choice([0, 0, 1, 1, 2])
                cursor = add_months(cursor, LEASE_TERM_MONTHS + vacancy_months)

    def _simulate_lease_months(self, unit: Unit, resident: Resident, household: _Household,
                               lease_id: str, lease_start: date, rent: Decimal,
                               maintenance_rate: float, slowness: float) -> dict:
        history = {"late": 0, "returned": 0, "rewards": 0, "maintenance_days": []}
        for m in range(LEASE_TERM_MONTHS):
            due = add_months(lease_start, m)
            if due >= self.sim_end:
                break
            self._simulate_rent(unit, resident, household, lease_id, due, rent, history)
            if self.rng.random() < maintenance_rate:
                self._simulate_maintenance(unit, resident, lease_id, due, slowness, history)
        return history

    def _simulate_rent(self, unit: Unit, resident: Resident, household: _Household,
                       lease_id: str, due: date, rent: Decimal, history: dict) -> None:
        self._emit("rent_charged", datetime.combine(due, time(0, 0)),
                   resident_id=resident.resident_id, unit=unit, lease_id=lease_id,
                   payload={"due_date": due.isoformat(), "amount_due": float(rent)})

        # Plan this month's payments as (paid_on, amount, returned).
        reliability = household.reliability_on(due)
        plan: list[tuple[date, Decimal, bool]] = []
        roll = self.rng.random()
        p_returned = 0.01 + 0.05 * (1 - reliability)
        if roll < p_returned:
            # Payment bounces, then a make-up payment arrives later.
            paid_on = due + timedelta(days=self.rng.randint(0, 4))
            plan.append((paid_on, rent, True))
            plan.append((paid_on + timedelta(days=self.rng.randint(5, 15)), rent, False))
            history["returned"] += 1
            history["late"] += 1
        elif roll < p_returned + (1 - reliability):
            history["late"] += 1
            if self.rng.random() < 0.15:
                plan.append((due + timedelta(days=self.rng.randint(25, 45)), rent, False))
            else:
                paid_on = due + timedelta(days=self.rng.randint(5, 24))
                if self.rng.random() < 0.3:
                    partial = money(float(rent) * self.rng.uniform(0.4, 0.9))
                    plan.append((paid_on, partial, False))
                    if self.rng.random() < 0.75:  # most households catch up on the rest
                        plan.append((paid_on + timedelta(days=self.rng.randint(5, 20)),
                                     rent - partial, False))
                else:
                    plan.append((paid_on, rent, False))
        else:
            plan.append((due + timedelta(days=self.rng.randint(0, 4)), rent, False))

        paid_in_full_on, paid_in_full_at, total = None, None, Decimal(0)
        for paid_on, amount, returned in plan:
            at = self._record_payment(unit, resident, lease_id, due, paid_on, rent, amount, returned)
            if not returned:
                total += amount
                if paid_in_full_on is None and total >= rent:
                    paid_in_full_on, paid_in_full_at = paid_on, at

        if paid_in_full_on is None:
            household.unpaid_due_dates += 1

        flag_day = due + timedelta(days=DELINQUENCY_DAYS_PAST_DUE)
        if paid_in_full_on is None or paid_in_full_on >= flag_day:
            paid_by_flag = sum((a for d, a, r in plan if not r and d < flag_day), Decimal(0))
            self._emit("delinquency", datetime.combine(flag_day, time(6, 0)),
                       resident_id=resident.resident_id, unit=unit, lease_id=lease_id,
                       payload={"due_date": due.isoformat(),
                                "days_past_due": DELINQUENCY_DAYS_PAST_DUE,
                                "amount_outstanding": float(rent - paid_by_flag)})

        if (household.enrolled and paid_in_full_at is not None
                and (paid_in_full_on - due).days <= ON_TIME_DAYS):
            if self._emit("reward_eligible", paid_in_full_at + timedelta(hours=1),
                          resident_id=resident.resident_id, unit=unit, lease_id=lease_id,
                          payload=dict(ON_TIME_REWARD)):
                history["rewards"] += 1

    def _record_payment(self, unit: Unit, resident: Resident, lease_id: str, due: date,
                        paid_on: date, amount_due: Decimal, amount_paid: Decimal,
                        returned: bool = False) -> Optional[datetime]:
        if paid_on >= self.sim_end:
            return None
        payment_id = self._next_id("payment")
        at = self._emit("payment", self._timestamp(paid_on), resident_id=resident.resident_id,
                        unit=unit, lease_id=lease_id,
                        payload={"payment_id": payment_id, "due_date": due.isoformat(),
                                 "amount_due": float(amount_due), "amount_paid": float(amount_paid),
                                 "days_late": (paid_on - due).days})
        if returned:
            returned_on = paid_on + timedelta(days=self.rng.randint(2, 5))
            self._emit("payment_returned", self._timestamp(returned_on),
                       resident_id=resident.resident_id, unit=unit, lease_id=lease_id,
                       payload={"payment_id": payment_id, "due_date": due.isoformat(),
                                "amount": float(amount_paid)})
        return at

    def _simulate_maintenance(self, unit: Unit, resident: Resident, lease_id: str,
                              month_start: date, slowness: float, history: dict) -> None:
        request_id = self._next_id("request")
        category = self.rng.choices(MAINTENANCE_CATEGORIES, self._unit_category_weights)[0]
        opened = self._timestamp(month_start + timedelta(days=self.rng.randint(0, 27)))
        repeat = any(c == category and (opened - t).days <= REPEAT_WINDOW_DAYS
                     for t, c in self._unit_requests)
        urgency = self._urgency(category, opened, repeat)
        self._unit_requests.append((opened, category))
        self._emit("maintenance_requested", opened, resident_id=resident.resident_id,
                   unit=unit, lease_id=lease_id,
                   payload={"request_id": request_id, "category": category,
                            "repeat_issue_flag": repeat})

        days = max(0.25, MAINTENANCE_BASE_DAYS[urgency] * slowness * self.rng.lognormvariate(0, 0.4))
        history["maintenance_days"].append(days)
        completed = (opened + timedelta(days=days)).replace(second=0, microsecond=0)
        resolution = self.rng.choices(RESOLUTION_CATEGORIES, RESOLUTION_WEIGHTS)[0]
        self._emit("maintenance_completed", completed,
                   resident_id=resident.resident_id, unit=unit, lease_id=lease_id,
                   payload={"request_id": request_id, "category": category,
                            "resolution_category": resolution, "urgency": urgency,
                            "days_to_complete": round(days, 1)})

    def _urgency(self, category: str, opened: datetime, repeat: bool) -> str:
        """Hidden urgency, driven by things a model can see at request time."""
        level = self.rng.choices(range(4), MAINTENANCE_URGENCY_WEIGHTS[category])[0]
        bump = 0.0
        if category == "hvac" and opened.month in HVAC_PEAK_MONTHS:
            bump += 0.35
        if repeat:
            bump += 0.4
        if self.rng.random() < bump:
            level = min(level + 1, 3)
        return MAINTENANCE_URGENCIES[level]

    def _non_renewal_probability(self, history: dict, offer_days: Optional[int], increase: float,
                                 rent: Decimal, market_rent: Decimal, in_hardship: bool,
                                 owes_rent: bool) -> float:
        days = history["maintenance_days"]
        avg_days = sum(days) / len(days) if days else 0.0
        if offer_days is None:
            offer_effect = 2.0  # never offered a renewal: most residents do not renew (S02)
        elif offer_days < LATE_OFFER_DAYS:
            offer_effect = 0.4  # offered late
        else:
            offer_effect = 0.0
        z = (
            -1.9
            + 0.35 * min(history["late"], 6)
            + 0.8 * history["returned"]
            + 0.08 * max(avg_days - 5, 0)
            + 10 * (increase - 0.04)
            + 3 * (float(rent) / float(market_rent) - 1)
            + offer_effect
            + (0.5 if in_hardship else 0.0)
            + (0.8 if owes_rent else 0.0)  # an outstanding balance (delinquency never cleared)
            - 0.06 * history["rewards"]
            + self.rng.gauss(0, 0.7)  # unobserved life events
        )
        return 1 / (1 + math.exp(-z))


def generate(config: Optional[GeneratorConfig] = None) -> SyntheticDataset:
    return _Generator(config or GeneratorConfig()).run()


def write_jsonl(dataset: SyntheticDataset, out_dir: Path) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, records in dataset.tables().items():
        with open(out_dir / f"{name}.jsonl", "w") as f:
            for record in records:
                f.write(record.model_dump_json() + "\n")
        counts[name] = len(records)
    return counts


def main() -> None:
    defaults = GeneratorConfig()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--properties", type=int, default=defaults.n_properties)
    parser.add_argument("--months", type=int, default=defaults.months)
    parser.add_argument("--start", type=date.fromisoformat, default=defaults.start_date)
    parser.add_argument("--out", type=Path, default=Path("data/synthetic"))
    args = parser.parse_args()

    config = GeneratorConfig(seed=args.seed, n_properties=args.properties,
                             months=args.months, start_date=args.start)
    counts = write_jsonl(generate(config), args.out)
    for name, n in counts.items():
        print(f"{name:>10}: {n}")
    print(f"wrote to {args.out}/")


if __name__ == "__main__":
    main()
