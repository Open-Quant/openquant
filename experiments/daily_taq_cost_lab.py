"""Synthetic two-state cost comparison motivated by NYSE Daily TAQ 01/12."""
from dataclasses import dataclass
import json


@dataclass(frozen=True)
class Row:
    # Session, source, participant, symbol, trade ID; synthetic, not parsed TAQ.
    scope: tuple[str, str, str, str, str]
    indicator: str
    tick: int
    price_cents: int


@dataclass(frozen=True)
class Reference:
    status: str
    reference_cents: int | None = None


def _integer(value: int, minimum: int | None = None) -> None:
    if type(value) is not int or (minimum is not None and value < minimum):
        raise ValueError(f"expected integer at least {minimum}; got {value!r}")


def reconstruct(rows: tuple[Row, ...], cut: int) -> Reference:
    """Model a single final pair under the declared synthetic two-state assumption.

    The full pair supplies both values retrospectively. This is not a statement
    about intermediate history, live availability, capture completeness or clocks.
    """
    _integer(cut, 0)
    if len(rows) != 2:
        return Reference("unknown")
    for row in rows:
        _integer(row.tick, 0)
        _integer(row.price_cents, 1)
        if (not isinstance(row.scope, tuple) or len(row.scope) != 5
                or not all(isinstance(part, str) and part.strip() for part in row.scope)):
            return Reference("unknown")
    first, second = sorted(rows, key=lambda row: row.tick)
    if (first.indicator, second.indicator) != ("01", "12"):
        return Reference("unknown")
    if first.scope != second.scope or first.tick == second.tick:
        return Reference("unknown")
    if cut < first.tick:
        return Reference("before_original")
    if cut < second.tick:
        return Reference("original", second.price_cents)
    return Reference("final_correction", first.price_cents)


def signed_cost(quantity: int, fill_cents: int, fees_cents: int, reference: Reference) -> int | None:
    """Exact own-fill relative cost in cents; signed quantity (+ buy, - sell)."""
    _integer(quantity)
    _integer(fill_cents, 1)
    _integer(fees_cents, 0)
    if quantity == 0:
        raise ValueError("fill quantity must be nonzero")
    if reference.reference_cents is None:
        return None
    return quantity * (fill_cents - reference.reference_cents) + fees_cents


def demo() -> dict[str, int | str]:
    scope = ("synthetic/day", "C", "X", "SYNTH", "-17")
    pair = (Row(scope, "01", 10, 102_00), Row(scope, "12", 30, 100_00))
    fill = (100, 101_00, 125)
    original = signed_cost(*fill, reconstruct(pair, 10))
    final = signed_cost(*fill, reconstruct(pair, 30))
    assert original is not None and final is not None
    # Unsafe baseline: interpret the already corrected 01 row as live at tick 10.
    naive = signed_cost(*fill, Reference("naive_backfilled", pair[0].price_cents))
    assert naive is not None
    return {
        "clock_policy": "synthetic_two_state_not_receiver_time",
        "quantity": fill[0],
        "fill_cents": fill[1],
        "fee_cents": fill[2],
        "policy_original_cost_cents": original,
        "naive_backfilled_cost_cents": naive,
        "final_correction_cost_cents": final,
        "backfill_minus_original_cents": naive - original,
    }


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2))
