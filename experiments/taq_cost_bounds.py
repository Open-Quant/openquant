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



@dataclass(frozen=True)
class TwoCutMoveCap:
    """Explicit synthetic bound between two ordered cuts of the same asserted print."""

    first: BenchmarkRef
    second: BenchmarkRef
    max_abs_move_cents: int

    def __post_init__(self):
        if not isinstance(self.first, BenchmarkRef) or not isinstance(self.second, BenchmarkRef):
            raise ValueError("two benchmark references required")
        if (self.first.source_snapshot, self.first.benchmark_id) != (
            self.second.source_snapshot, self.second.benchmark_id,
        ) or not self.first.cut_tick < self.second.cut_tick:
            raise ValueError("cap requires the same snapshot and print at two ordered distinct cuts")
        if type(self.max_abs_move_cents) is not int or self.max_abs_move_cents < 0:
            raise ValueError("cap must be a nonnegative integer number of cents")


@dataclass(frozen=True)
class TwoCutBounds:
    status: Literal["bounded", "no_benchmark", "missing_stress_band", "infeasible_move_cap"]
    interval_cents: tuple[int, int] | None = None
    # Each pair is (benchmark at cap.first, benchmark at cap.second), in cents.
    lower_witness: tuple[int, int] | None = None
    upper_witness: tuple[int, int] | None = None


def two_cut_relative_cost_bounds(
    candidate: Iterable[tuple[BenchmarkRef, FixedExecution]],
    reference: Iterable[tuple[BenchmarkRef, FixedExecution]],
    scenarios: Mapping[BenchmarkRef, BenchmarkScenario],
    cap: TwoCutMoveCap,
) -> TwoCutBounds:
    """Exact candidate-minus-reference extrema under a stipulated pairwise move cap.

    Both cuts must have a finite modeled domain: a known endpoint or an
    explicit interior stress band. The cap is not inferred from matching
    endpoints, and never supplies a missing band. It constrains only this
    pair, not intervening ticks or real recipient availability. No cap is
    applied by the separate uncoupled relative_cost_bounds() function.
    """
    if not isinstance(cap, TwoCutMoveCap):
        raise ValueError("explicit two-cut move cap required")
    constant, net_shares = _signed_exposure(((1, candidate), (-1, reference)))
    first, second = cap.first, cap.second
    if net_shares.keys() != {first, second}:
        raise ValueError("executions must reference exactly the cap cuts")
    if not net_shares.keys() <= scenarios.keys():
        raise ValueError("benchmark scenario missing for a referenced benchmark")
    a, b = scenarios[first], scenarios[second]
    if a.summary != b.summary:
        raise ValueError("two cuts of the same print require the same summary")
    if first.cut_tick < a.summary.first_tick:
        return TwoCutBounds("no_benchmark")
    x_band, y_band = a.price_band(first.cut_tick), b.price_band(second.cut_tick)
    if x_band is None or y_band is None:
        return TwoCutBounds("missing_stress_band")

    # A linear objective attains its endpoints at vertices of the box
    # intersected with the closed diagonal strip |x-y| <= d. Every vertex
    # is integer because the box endpoints and strip offsets are integer.
    # Corners and side/strip intersections include degenerate segments/points.
    d = cap.max_abs_move_cents
    corners = {(x, y) for x in x_band for y in y_band}
    crossings = {(x, x + delta) for x in x_band for delta in (-d, d)}
    crossings.update((y + delta, y) for y in y_band for delta in (-d, d))
    values = [
        (constant - net_shares[first] * x - net_shares[second] * y, (x, y))
        for x, y in corners | crossings
        if x_band[0] <= x <= x_band[1] and y_band[0] <= y <= y_band[1] and abs(x - y) <= d
    ]
    if not values:
        return TwoCutBounds("infeasible_move_cap")
    low, low_witness = min(values)
    high, high_witness = max(values)
    return TwoCutBounds("bounded", (low, high), low_witness, high_witness)


def _signed_exposure(
    groups: Iterable[tuple[int, Iterable[tuple[BenchmarkRef, FixedExecution]]]],
) -> tuple[int, dict[BenchmarkRef, int]]:
    constant = 0
    net_shares: dict[BenchmarkRef, int] = {}
    for sign, group in groups:
        for ref, order in group:
            quantity = sign * order.signed_shares
            constant += quantity * order.fill_price_cents + sign * order.fee_cents
            net_shares[ref] = net_shares.get(ref, 0) + quantity
    return constant, net_shares


def _weighted_cost_bounds(
    groups: Iterable[tuple[int, Iterable[tuple[BenchmarkRef, FixedExecution]]]],
    scenarios: Mapping[BenchmarkRef, BenchmarkScenario],
) -> JointBounds:
    constant, net_shares = _signed_exposure(groups)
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
    earlier = BenchmarkRef(shared.source_snapshot, shared.benchmark_id, 3)
    two_cut_new = ((earlier, buy),)
    two_cut_old = ((shared, alternative),)
    two_cut_scenarios = {earlier: scenario, shared: scenario}
    return {
        "relative_same_print_two_cut_cap_sensitivity": {
            "first_cut_tick": earlier.cut_tick,
            "second_cut_tick": shared.cut_tick,
            "witness_order": "earlier price, later price; both in cents",
            "without_cap": asdict(relative_cost_bounds(two_cut_new, two_cut_old, two_cut_scenarios)),
            "cap_20_cents": asdict(two_cut_relative_cost_bounds(
                two_cut_new, two_cut_old, two_cut_scenarios,
                TwoCutMoveCap(earlier, shared, 20),
            )),
            "cap_21_cents": asdict(two_cut_relative_cost_bounds(
                two_cut_new, two_cut_old, two_cut_scenarios,
                TwoCutMoveCap(earlier, shared, 21),
            )),
        },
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
