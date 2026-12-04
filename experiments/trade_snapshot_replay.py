"""Offline synthetic experiment: trade identity, source revisions, and exact bars."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Iterable, Protocol

Namespace = tuple[str, str, str, str]


@dataclass(frozen=True)
class Snapshot:
    archive: str
    sha256: str
    namespace: Namespace

    def __post_init__(self):
        if (not self.archive or len(self.sha256) != 64
                or any(c not in "0123456789abcdef" for c in self.sha256)
                or len(self.namespace) != 4 or not all(self.namespace)):
            raise ValueError("invalid snapshot")


@dataclass(frozen=True)
class Row:
    source_position: int
    id: int
    time_us: int
    price: Decimal
    qty: Decimal

    def __post_init__(self):
        if any(type(x) is not int or x < 0
               for x in (self.source_position, self.id, self.time_us)):
            raise ValueError("coordinates must be nonnegative integers")
        if self.id >= 2**63:
            raise ValueError("trade ID outside signed int64")
        if any(not isinstance(x, Decimal) or not x.is_finite() or x <= 0
               for x in (self.price, self.qty)):
            raise ValueError("invalid price or quantity")

    @property
    def payload(self):
        return self.time_us, self.price, self.qty


@dataclass(frozen=True)
class Difference:
    added: frozenset[int]
    absent: frozenset[int]
    changed: frozenset[int]
    relocated: frozenset[int]


class Replay:
    """One pinned snapshot. Wrong digest/namespace or collisions do not commit."""

    def __init__(self, snapshot: Snapshot):
        self.snapshot = snapshot
        self._rows: dict[int, Row] = {}
        self._positions: dict[int, int] = {}

    def install(self, snapshot: Snapshot, rows: Iterable[Row]) -> int:
        if snapshot != self.snapshot:
            raise ValueError("source snapshot mismatch")
        pending: dict[int, Row] = {}
        positions: dict[int, int] = {}
        for r in rows:
            prior = pending.get(r.id) or self._rows.get(r.id)
            if prior is not None:
                if prior != r:
                    raise ValueError("conflicting trade or row locator")
                continue
            if r.source_position in positions or r.source_position in self._positions:
                raise ValueError("source position collision")
            pending[r.id] = r
            positions[r.source_position] = r.id
        self._rows.update(pending)
        self._positions.update(positions)
        return len(pending)

    def ordered(self) -> tuple[Row, ...]:
        # Matches the pinned archive oracle. Deterministic, not venue causality.
        return tuple(sorted(self._rows.values(), key=lambda r: (r.time_us, r.source_position)))

    def compare(self, other: Replay) -> Difference:
        if (self.snapshot.namespace != other.snapshot.namespace
                or self.snapshot.archive != other.snapshot.archive):
            raise ValueError("different archive or namespace")
        return compare_rows(self._rows, other._rows)


def compare_rows(before: dict[int, Row], after: dict[int, Row]) -> Difference:
    """Compare observed rows; absence is not a cancellation."""
    old, new = before.keys(), after.keys()
    shared = old & new
    return Difference(
        frozenset(new - old),
        frozenset(old - new),
        frozenset(k for k in shared if before[k].payload != after[k].payload),
        frozenset(k for k in shared if before[k].source_position != after[k].source_position),
    )


class OrderedRows(Protocol):
    def ordered(self) -> tuple[Row, ...]: ...


def exact_tick_bars(replay: OrderedRows, size: int) -> list[tuple]:
    """Use exact rational totals, including inside a low Decimal context."""
    if type(size) is not int or size < 1:
        raise ValueError("positive integer bar size required")
    rows = replay.ordered()
    bars = []
    for offset in range(0, len(rows) - size + 1, size):
        g = rows[offset:offset + size]
        p = [r.price for r in g]
        v = [Fraction(r.qty) for r in g]
        bars.append((offset // size, g[0].time_us, g[-1].time_us,
                     p[0], max(p), min(p), p[-1], sum(v),
                     sum(Fraction(price) * qty for price, qty in zip(p, v)), size))
    return bars
