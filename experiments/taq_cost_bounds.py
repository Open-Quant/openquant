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
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Literal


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
    scenario = BenchmarkScenario(summary, interior_stress_band_cents)
    if cut_tick < summary.first_tick:
        return None
    band = scenario.price_band(cut_tick)
    if band is None:
        return None
    a, b = (order.cost(price) for price in band)
    return min(a, b), max(a, b)


@dataclass(frozen=True)
class BenchmarkRef:
    """Identity of one synthetic price variable, not a verified provider receipt."""

    source_snapshot: str
    benchmark_id: str
    cut_tick: int

    def __post_init__(self):
        if (
            any(type(x) is not str or not x.strip() for x in (self.source_snapshot, self.benchmark_id))
            or type(self.cut_tick) is not int
            or self.cut_tick < 0
        ):
            raise ValueError("nonempty source snapshot and benchmark ID, nonnegative integer cut required")


@dataclass(frozen=True)
class BenchmarkScenario:
    summary: BenchmarkSummary
    interior_stress_band_cents: tuple[int, int] | None = None

    def __post_init__(self):
        band = self.interior_stress_band_cents
        if band is not None and (
            type(band) is not tuple
            or len(band) != 2
            or any(type(x) is not int for x in band)
            or not 0 < band[0] <= band[1]
        ):
            raise ValueError("a positive ordered integer price band is required")

    def price_band(self, cut_tick: int) -> tuple[int, int] | None:
        if cut_tick < self.summary.first_tick:
            return None
        if cut_tick == self.summary.first_tick:
            return (self.summary.first_price_cents,) * 2
        if cut_tick >= self.summary.final_tick:
            return (self.summary.final_price_cents,) * 2
        return self.interior_stress_band_cents


@dataclass(frozen=True)
class JointBounds:
    status: Literal["bounded", "no_benchmark", "missing_stress_band"]
    interval_cents: tuple[int, int] | None = None


def joint_cost_bounds(
    executions: Iterable[tuple[BenchmarkRef, FixedExecution]],
    scenarios: Mapping[BenchmarkRef, BenchmarkScenario],
) -> JointBounds:
    """Exact extrema over a Cartesian product of modeled price domains.

    Only identical caller-asserted snapshot/benchmark/cut references share a
    price. Endpoints do not authenticate those references. Distinct references
    have no additional coupling constraints in this lab, even across two cuts
    of one print. With real cross-reference constraints this envelope need not
    be tight. A nonexistent benchmark is not a cancellable unknown price.
    Cents and signed quantities are integers, without intermediate rounding.
    """
    return _weighted_cost_bounds(((1, executions),), scenarios)


def relative_cost_bounds(
    candidate: Iterable[tuple[BenchmarkRef, FixedExecution]],
    reference: Iterable[tuple[BenchmarkRef, FixedExecution]],
    scenarios: Mapping[BenchmarkRef, BenchmarkScenario],
) -> JointBounds:
    """Bound candidate cost minus reference cost over the same price scenario.

    The shared map assigns one domain to each asserted reference identity.
    Subtracting separately calculated ranges can lose cancellation. All
    execution fees are validated as nonnegative; their difference can be
    negative. An empty side costs zero in this model. The caller is responsible
    for checking comparability of quantities/mandates before interpreting the
    resulting dollar difference.
    """
    return _weighted_cost_bounds(((1, candidate), (-1, reference)), scenarios)


def _weighted_cost_bounds(
    groups: Iterable[tuple[int, Iterable[tuple[BenchmarkRef, FixedExecution]]]],
    scenarios: Mapping[BenchmarkRef, BenchmarkScenario],
) -> JointBounds:
    constant = 0
    net_shares: dict[BenchmarkRef, int] = {}
    for sign, group in groups:
        for ref, order in group:
            quantity = sign * order.signed_shares
            constant += quantity * order.fill_price_cents + sign * order.fee_cents
            net_shares[ref] = net_shares.get(ref, 0) + quantity
    if not net_shares:
        raise ValueError("at least one execution required")
    if not net_shares.keys() <= scenarios.keys():
        raise ValueError("benchmark scenario missing for a referenced benchmark")
    if any(ref.cut_tick < scenarios[ref].summary.first_tick for ref in net_shares):
        return JointBounds("no_benchmark")

    lower = upper = constant
    for ref, quantity in net_shares.items():
        if quantity == 0:
            continue  # Price exists in the model, but its value cannot affect the total.
        band = scenarios[ref].price_band(ref.cut_tick)
        if band is None:
            return JointBounds("missing_stress_band")
        a, b = (-quantity * price for price in band)
        lower += min(a, b)
        upper += max(a, b)
    return JointBounds("bounded", (lower, upper))


def demo() -> dict[str, object]:
    summary = BenchmarkSummary(2, 5, 10_000, 10_200)
    order = FixedExecution(100, 10_100, 125)
    cut = 4
    band = (10_000, 10_150)
    # Both synthetic histories emit the same endpoint-only summary.
    paths = ((10_000, 10_000, 10_000, 10_200), (10_000, 10_150, 10_150, 10_200))
    buy, sell = order, FixedExecution(-100, 10_100, 125)
    shared = BenchmarkRef("synthetic-v1", "print-1", cut)
    separate = BenchmarkRef("synthetic-v1", "print-2", cut)
    scenario = BenchmarkScenario(summary, band)
    # Equal-size alternative fills: sharing the benchmark resolves the cost
    # comparison; merely equal printed endpoints do not.
    alternative = FixedExecution(100, 10_120, 150)
    return {
        "relative_shared_without_band": asdict(relative_cost_bounds(
            ((shared, buy),), ((shared, alternative),), {shared: BenchmarkScenario(summary)},
        )),
        "relative_distinct_with_explicit_bands": asdict(relative_cost_bounds(
            ((shared, buy),), ((separate, alternative),), {shared: scenario, separate: scenario},
        )),
        "joint_shared_without_band": asdict(joint_cost_bounds(
            ((shared, buy), (shared, sell)), {shared: BenchmarkScenario(summary)},
        )),
        "joint_distinct_with_explicit_bands": asdict(joint_cost_bounds(
            ((shared, buy), (separate, sell)), {shared: scenario, separate: scenario},
        )),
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
