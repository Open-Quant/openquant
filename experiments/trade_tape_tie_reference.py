"""Research-only reference: preserve execution identity separately from time ties."""
from __future__ import annotations

import csv
import sys
import zipfile
from dataclasses import dataclass
from decimal import Decimal
from io import TextIOWrapper
from typing import Iterable


@dataclass(frozen=True)
class Trade:
    venue: str
    market: str
    instrument: str
    trade_id: str
    ts_us: int
    # Archive position is capture order, not a claim about exchange execution order.
    source_order: int
    price: Decimal
    quantity: Decimal

    @property
    def key(self) -> tuple[str, str, str, str]:
        return self.venue, self.market, self.instrument, self.trade_id

    @property
    def payload(self) -> tuple[int, Decimal, Decimal]:
        return self.ts_us, self.price, self.quantity


def order_tape(rows: Iterable[Trade]) -> list[Trade]:
    """Batch event-time mode for a single archive scope; replay is idempotent."""
    unique: dict[tuple[str, str, str, str], Trade] = {}
    positions: dict[int, tuple[str, str, str, str]] = {}
    scope: tuple[str, str, str] | None = None
    for t in rows:
        if any(not x for x in t.key) or t.source_order < 0 or t.ts_us < 0:
            raise ValueError("invalid identity, timestamp, or source order")
        if not (t.price.is_finite() and t.price > 0 and
                t.quantity.is_finite() and t.quantity > 0):
            raise ValueError("invalid trade price or quantity")
        if scope is None:
            scope = t.key[:3]
        if scope != t.key[:3]:
            raise ValueError("split archives into instrument scopes before ordering")
        prior = unique.get(t.key)
        if prior is not None:
            if prior.payload != t.payload or prior.source_order != t.source_order:
                raise ValueError("conflicting replay")
            continue
        if t.source_order in positions:
            raise ValueError("non-unique source position")
        positions[t.source_order] = t.key
        unique[t.key] = t
    return sorted(unique.values(), key=lambda t: (t.ts_us, t.source_order))


def tick_bars(rows: Iterable[Trade], count: int) -> list[tuple]:
    """Exact closed bars; bar ordinal prevents collisions between equal ends."""
    if count < 1:
        raise ValueError("positive tick count required")
    ordered = order_tape(rows)
    bars = []
    for offset in range(0, len(ordered) - count + 1, count):
        group = ordered[offset:offset + count]
        p, q = [t.price for t in group], [t.quantity for t in group]
        bars.append((offset // count, group[0].ts_us, group[-1].ts_us,
                     p[0], max(p), min(p), p[-1], sum(q),
                     sum(a*b for a, b in zip(p, q)), count))
    return bars


def binance_spot_prefix(archive: str, symbol: str, max_rows: int) -> list[Trade]:
    """Read original coordinates from an official single-day spot trades ZIP."""
    from itertools import islice
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        if len(names) != 1 or not names[0].endswith(".csv"):
            raise ValueError("expected one CSV")
        with zf.open(names[0]) as raw:
            out = []
            for position, row in enumerate(islice(csv.reader(TextIOWrapper(raw)), max_rows)):
                trade_id, price, size, _, event_time, *_ = row
                ts = int(event_time)
                if not 10**15 <= ts < 10**16:
                    raise ValueError("this adapter expects 2025+ spot microseconds")
                out.append(Trade("binance", "spot", symbol, trade_id, ts,
                                 position, Decimal(price), Decimal(size)))
            return out


def same_time_probe(rows: list[Trade]) -> tuple[Trade, Trade]:
    ordered = order_tape(rows)
    for a, b in zip(ordered, ordered[1:]):
        if a.ts_us == b.ts_us and a.key != b.key:
            return a, b
    raise ValueError("no distinct same-time trades in inspected prefix")


if __name__ == "__main__":
    a, b = same_time_probe(binance_spot_prefix(sys.argv[1], "BTCUSDT", 10000))
    print(a, b, tick_bars([a, b], 2), sep="\n")
