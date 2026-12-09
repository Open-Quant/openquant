"""Synthetic benchmark-cost bounds when a final-only correction hides the path.

NYSE Daily TAQ v4.3 §3 describes an original/prior-value record and a final
correction, not a complete historical path:
https://www.nyse.com/publicdocs/nyse/data/Daily_TAQ_Client_Spec_v4.3.pdf#page=19

This is an already paired, hand-authored summary, not wire/file admission.
Ticks model event order, not observation or receipt times. We stipulate that
the original price holds at the first tick and the final price holds at and
after the final tick, for this modeled single print only. Between them any
positive integer price is possible unless the caller supplies an explicit
stress band. A revision may leave the price unchanged and change other
fields. The code computes the tight interval hull under that model, not a
confidence interval or a claimed provider/venue bound. No data is loaded.

For context on separating execution from post-trade analysis, see Paleologo:
https://www.wiley.com/en-us/The%2BElements%2Bof%2BQuantitative%2BInvesting-p-9781394265466

Run: python experiments/taq_cost_bounds.py
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class BenchmarkSummary:
    first_tick: int
    final_tick: int
    first_price_cents: int
    final_price_cents: int

    def __post_init__(self):
        if (
            any(type(x) is not int for x in (
                self.first_tick, self.final_tick,
                self.first_price_cents, self.final_price_cents,
            ))
            or not 0 <= self.first_tick < self.final_tick
            or min(self.first_price_cents, self.final_price_cents) <= 0
        ):
            raise ValueError("ordered nonnegative ticks and positive integer prices required")


@dataclass(frozen=True)
class FixedExecution:
    signed_shares: int
    fill_price_cents: int
    fee_cents: int

    def __post_init__(self):
        if (
            any(type(x) is not int for x in (self.signed_shares, self.fill_price_cents, self.fee_cents))
            or self.signed_shares == 0
            or self.fill_price_cents <= 0
            or self.fee_cents < 0
        ):
            raise ValueError("nonzero signed shares, positive integer price and nonnegative fee required")

    def cost(self, benchmark_price_cents: int) -> int:
        return self.signed_shares * (self.fill_price_cents - benchmark_price_cents) + self.fee_cents


def cost_bounds(
    summary: BenchmarkSummary,
    order: FixedExecution,
    cut_tick: int,
    interior_stress_band_cents: tuple[int, int] | None = None,
) -> tuple[int, int] | None:
    """Return exact attainable extrema or None for no finite supported interval.

    A stress band restricts only the queried interior tick. It is not
    inferred from the endpoints and is not used at a known endpoint.
    """
    if type(cut_tick) is not int or cut_tick < 0:
        raise ValueError("nonnegative integer cut tick required")
    band = interior_stress_band_cents
    if band is not None and (
        type(band) is not tuple
        or len(band) != 2
        or any(type(x) is not int for x in band)
        or not 0 < band[0] <= band[1]
    ):
        raise ValueError("a positive ordered integer price band is required")
    if cut_tick < summary.first_tick:
        return None
    if cut_tick == summary.first_tick:
        band = (summary.first_price_cents,) * 2
    elif cut_tick >= summary.final_tick:
        band = (summary.final_price_cents,) * 2
    if band is None:
        return None
    a, b = (order.cost(price) for price in band)
    return min(a, b), max(a, b)


def demo() -> dict[str, object]:
    summary = BenchmarkSummary(2, 5, 10_000, 10_200)
    order = FixedExecution(100, 10_100, 125)
    cut = 4
    band = (10_000, 10_150)
    # Both synthetic histories emit the same endpoint-only summary.
    paths = ((10_000, 10_000, 10_000, 10_200), (10_000, 10_150, 10_150, 10_200))
    return {
        "mode": "synthetic; no receiver availability or market outcome",
        "endpoint_summary": asdict(summary),
        "fixed_execution": asdict(order),
        "interior_cut_tick": cut,
        "witnesses": [
            {"prices_cents": path, "cost_cents": order.cost(path[cut - summary.first_tick])}
            for path in paths
        ],
        "cost_bounds_without_assumption_cents": cost_bounds(summary, order, cut),
        "assumed_interior_price_band_cents": band,
        "stress_cost_bounds_cents": cost_bounds(summary, order, cut, band),
    }


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2))
