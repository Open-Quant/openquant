"""Exact, offline admission of a toy buy leg from qualified synthetic sale receipts."""

from dataclasses import dataclass, replace
from fractions import Fraction as Q
from typing import Literal

from experiments.receipt_availability import Checkpoint, qualify
from experiments.receipt_revision_log import Correct, Fill, replay

Status = Literal["bounded", "unknown_receipts", "unknown_quote", "reserve_shortfall"]
_TARGET_BUY = 3
_SALE_ORDER = "sell-A"


def _tick(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("expected nonnegative integer tick")


def _amount(value: Q) -> None:
    if not isinstance(value, Q) or value < 0:
        raise ValueError("expected nonnegative exact rational amount")


@dataclass(frozen=True)
class BuyBound:
    """Per-share all-in upper bound from the supplied synthetic observation clock."""

    observer: str
    first_seen: int
    through: int
    price_cap: Q
    fee_cap: Q

    def __post_init__(self) -> None:
        _tick(self.first_seen)
        _tick(self.through)
        _amount(self.price_cap)
        _amount(self.fee_cap)
        if not self.observer.strip() or self.first_seen > self.through or not self.price_cap:
            raise ValueError("buy bound requires a clock, valid interval and positive price")


@dataclass(frozen=True)
class Decision:
    status: Status
    sold: Q | None = None
    eligible_proceeds: Q | None = None
    bought: int | None = None
    cash_after_floor: Q | None = None


def _qualified(snap: Checkpoint) -> bool:
    """Recheck the supplied observations and the tape's cached replay before use."""
    try:
        if qualify(snap.tape, snap.observations, snap.pin) != snap:
            return False
        tape = snap.tape
        rebuilt = replay(tape.pin.scope, tape.events, tape.pin)
        # The frozen events exclude retry deliveries; their count is diagnostic.
        return rebuilt is not None and replace(rebuilt, redeliveries=tape.redeliveries) == tape
    except (AttributeError, TypeError, ValueError):
        return False


def _validate_terms(
    effective_at: int, settled_through: int | None, cash: Q, reserve: Q, buy_lot: int
) -> None:
    _tick(effective_at)
    if settled_through is not None:
        _tick(settled_through)
        if settled_through > effective_at:
            raise ValueError("eligibility cannot extend beyond the effective cutoff")
    _amount(cash)
    _amount(reserve)
    if type(buy_lot) is not int or buy_lot < 1:
        raise ValueError("buy lot must be a positive integer")


def assess(
    snap: Checkpoint,
    *,
    known_at: int,
    effective_at: int,
    settled_through: int | None,
    quote: BuyBound | None,
    cash: Q = Q(0),
    reserve: Q = Q(0),
    buy_lot: int = 1,
) -> Decision:
    """Bound A/B toy rebalancing from (8, 2) toward (5, 5), not an order or fill.

    `settled_through` is a caller-attested effective-time watermark for this
    one sell order: every effective fill no later than it is eligible for reuse
    under the toy policy. It is not inferred from a date, a working order or
    the observer cutoff. None explicitly withholds all sale credit.
    """
    _tick(known_at)
    _validate_terms(effective_at, settled_through, cash, reserve, buy_lot)
    if not _qualified(snap):
        return Decision("unknown_receipts")
    try:
        known = snap.require_cut_prefix(known_at, known_at)
    except ValueError:
        # No zero-cash substitution: the account evidence is not qualified.
        return Decision("unknown_receipts")
    return _assess_prefix(
        snap, known, known_at, effective_at, settled_through, quote, cash, reserve, buy_lot
    )


def _assess_prefix(
    snap: Checkpoint,
    known: int,
    known_at: int,
    effective_at: int,
    settled_through: int | None,
    quote: BuyBound | None,
    cash: Q,
    reserve: Q,
    buy_lot: int,
) -> Decision:
    if snap.tape.pin.scope.manifest.request_id != _SALE_ORDER or any(
        isinstance(event, (Fill, Correct))
        and (event.execution.order != _SALE_ORDER or event.execution.shares >= 0)
        for event in snap.tape.events[:known]
    ):
        return Decision("unknown_receipts")
    shares, _, _ = snap.tape.as_of(known, effective_through=effective_at)
    sold = -shares
    if not 0 <= sold <= 3:
        return Decision("unknown_receipts")
    proceeds = (
        Q(0)
        if settled_through is None
        else snap.tape.as_of(known, effective_through=settled_through)[1]
    )
    budget = cash + proceeds - reserve
    if budget < 0:
        return Decision("reserve_shortfall", sold, proceeds, 0, budget)
    if (
        quote is None
        or quote.observer != snap.pin.observer
        or not quote.first_seen <= known_at <= quote.through
    ):
        return Decision("unknown_quote", sold, proceeds)
    lot_debit = buy_lot * (quote.price_cap + quote.fee_cap)
    lots = min(_TARGET_BUY // buy_lot, budget // lot_debit)
    return Decision("bounded", sold, proceeds, lots * buy_lot, budget - lots * lot_debit)


@dataclass(frozen=True)
class WindowDecision:
    status: Status
    guaranteed: int | None = None
    possible: int | None = None
    worst_at: int | None = None
    evaluated_segments: int = 0


def assess_window(
    snap: Checkpoint,
    *,
    start: int,
    through: int,
    effective_at: int,
    settled_through: int | None,
    quote: BuyBound | None,
    cash: Q = Q(0),
    reserve: Q = Q(0),
    buy_lot: int = 1,
) -> WindowDecision:
    """Compute robust lot bounds across a supplied observer clock interval.

    Only receipt transitions can change the decision if one price cap
    covers the entire interval. Possible is an evidence sensitivity
    diagnostic, never a substitute for the guaranteed quantity.
    """
    _tick(start)
    _tick(through)
    if start > through:
        raise ValueError("reversed decision window")
    if not _qualified(snap):
        return WindowDecision("unknown_receipts")
    try:
        segments = snap.cut_segments(start, through)
    except ValueError:
        return WindowDecision("unknown_receipts")
    if any(segment.prefix is None for segment in segments):
        return WindowDecision("unknown_receipts")
    if quote is not None and quote.through < through:
        # Do not allow the valid half of a quote's lifetime to bound the whole window.
        quote = None
    _validate_terms(effective_at, settled_through, cash, reserve, buy_lot)
    capacities: list[tuple[int, int]] = []
    for segment in segments:
        assert segment.prefix is not None
        point = _assess_prefix(
            snap,
            segment.prefix,
            segment.start,
            effective_at,
            settled_through,
            quote,
            cash,
            reserve,
            buy_lot,
        )
        if point.status != "bounded":
            return WindowDecision(point.status)
        assert point.bought is not None
        capacities.append((point.bought, segment.start))
    lower, worst_at = min(capacities)
    return WindowDecision(
        "bounded", lower, max(n for n, _ in capacities), worst_at, len(capacities)
    )
