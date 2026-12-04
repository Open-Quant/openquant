from dataclasses import replace
from fractions import Fraction as Q
from itertools import product

import pytest

from experiments.receipt_availability import Observation, freeze_observer, qualify
from experiments.receipt_completion_witness import RequestManifest
from experiments.receipt_content_commitment import RequestScope
from experiments.receipt_funded_lot_lab import BuyBound, assess
from experiments.receipt_order_conformance import Execution
from experiments.receipt_revision_log import Bust, Correct, Fill, freeze, replay

FIRST = Fill(1, "f1", Execution("sell-A", 1, 10, Q(-2), Q(10), Q(2)))
SECOND = Fill(2, "f2", Execution("sell-A", 2, 15, Q(-1), Q(10), Q(1)))
CORRECT = Correct(3, "c1", "f1", replace(FIRST.execution, shares=Q(-1), fee=Q(1)))
ROWS = (FIRST, SECOND, CORRECT, Bust(4, "b2", "f2"))
SEEN = (20, 25, 35, 45)
QUOTE = BuyBound("observer", 18, 50, Q(10), Q(1))


def checkpoint(rows=ROWS, seen=SEEN, *, retry=False, through=55):
    calendar = RequestScope(RequestManifest("sell-A", len(rows)), "fixture-1")
    delivered = (*rows, rows[0]) if retry else rows
    tape = replay(calendar, delivered, freeze(calendar, rows))
    assert tape is not None
    obs = tuple(Observation(row.identity, tick) for row, tick in zip(rows, seen, strict=True))
    snap = qualify(
        tape, (*obs, obs[0]) if retry else obs, freeze_observer(tape, "observer", 15, through, obs)
    )
    assert snap is not None
    return snap


def decision(snap=None, **kwargs):
    inputs = dict(known_at=30, effective_at=20, settled_through=20, quote=QUOTE)
    return assess(snap or checkpoint(), **(inputs | kwargs))


def test_partial_fill_and_settlement_gate():
    pending = decision(known_at=24, settled_through=9)
    assert (pending.sold, pending.eligible_proceeds, pending.bought) == (2, 0, 0)
    early = decision(known_at=24)
    assert (early.sold, early.eligible_proceeds, early.bought, early.cash_after_floor) == (
        2,
        18,
        1,
        7,
    )
    later = decision(settled_through=12)
    assert (later.sold, later.eligible_proceeds, later.bought) == (3, 18, 1)
    credited = decision()
    assert (credited.sold, credited.eligible_proceeds, credited.bought) == (3, 27, 2)
    assert decision(settled_through=None).bought == 0


def test_receipt_order_and_revisions_avoid_double_spend_or_hindsight():
    assert decision(checkpoint(retry=True)) == decision()
    corrected = decision(known_at=35)
    assert (corrected.sold, corrected.eligible_proceeds, corrected.bought) == (2, 18, 1)
    busted = decision(known_at=45)
    assert (busted.sold, busted.eligible_proceeds, busted.bought) == (1, 9, 0)


@pytest.mark.parametrize(
    "bound",
    [
        None,
        replace(QUOTE, first_seen=31),
        replace(QUOTE, through=29),
        replace(QUOTE, observer="other"),
    ],
)
def test_uncertain_quote_is_not_zero_capacity(bound):
    assert decision(quote=bound).status == "unknown_quote"
    assert decision(quote=bound).bought is None


def test_noncontiguous_and_uncovered_receipts_are_unknown():
    assert decision(checkpoint(seen=(20, 35, 25, 45))).status == "unknown_receipts"
    assert decision(known_at=56).status == "unknown_receipts"


def test_stale_observer_pin_cannot_increase_lot_capacity():
    from experiments.receipt_funded_lot_lab import assess_window

    snap = checkpoint()
    inputs = dict(effective_at=20, settled_through=20, quote=QUOTE)
    assert decision(snap, known_at=22).bought == 1
    assert assess_window(snap, start=22, through=24, **inputs).guaranteed == 1

    earlier_second = replace(snap.observations[1], first_seen=21)
    stale = replace(
        snap, observations=(snap.observations[0], earlier_second, *snap.observations[2:])
    )
    assert qualify(stale.tape, stale.observations, stale.pin) is None
    result = decision(stale, known_at=22)
    assert result.status == "unknown_receipts"
    assert result.bought is None
    window = assess_window(stale, start=22, through=24, **inputs)
    assert window.status == "unknown_receipts"
    assert window.guaranteed is None


@pytest.mark.parametrize("observations", [None, (), (object(),)])
def test_malformed_observation_delivery_is_unknown(observations):
    from experiments.receipt_funded_lot_lab import assess_window

    snap = replace(checkpoint(), observations=observations)
    assert decision(snap).status == "unknown_receipts"
    assert (
        assess_window(
            snap, start=22, through=24, effective_at=20, settled_through=20, quote=QUOTE
        ).status
        == "unknown_receipts"
    )


@pytest.mark.parametrize("change", ["events", "deltas"])
def test_tape_payload_and_derived_balances_must_match_the_revision_pin(change):
    from experiments.receipt_funded_lot_lab import assess_window

    snap = checkpoint()
    tape = snap.tape
    if change == "events":
        updated = replace(FIRST, execution=replace(FIRST.execution, price=Q(100)))
        tape = replace(tape, events=(updated, *tape.events[1:]))
    else:
        at, (shares, _, fees) = tape._deltas[0]
        tape = replace(tape, _deltas=((at, (shares, Q(200), fees)), *tape._deltas[1:]))
    stale = replace(snap, tape=tape)
    assert decision(stale, known_at=22).status == "unknown_receipts"
    assert (
        assess_window(
            stale, start=22, through=24, effective_at=20, settled_through=20, quote=QUOTE
        ).status
        == "unknown_receipts"
    )


def test_dont_net_an_unrelated_buy_against_sale_evidence():
    buy = replace(FIRST, execution=replace(FIRST.execution, shares=Q(1)))
    assert decision(checkpoint((buy,), (20,))).status == "unknown_receipts"


def test_reserve_and_whole_lot_rejection():
    assert decision(buy_lot=3).bought == 0
    assert decision(buy_lot=2, cash=Q(12), reserve=Q(18)).bought == 0
    under = decision(cash=Q(1), reserve=Q(2), settled_through=None)
    assert (under.status, under.bought, under.cash_after_floor) == ("reserve_shortfall", 0, Q(-1))


def test_exact_continuous_inequality_matches_discrete_solver():
    snap = checkpoint()
    cases = 0
    for cash, reserve, lot, price, fee in product(
        (Q(0), Q(1, 3), Q(22), Q(30)),
        (Q(0), Q(1, 2), Q(20)),
        range(1, 6),
        (Q(1, 3), Q(9), Q(11)),
        (Q(0), Q(1, 7), Q(5)),
    ):
        result = decision(
            snap,
            cash=cash,
            reserve=reserve,
            buy_lot=lot,
            quote=replace(QUOTE, price_cap=price, fee_cap=fee),
        )
        best = [n for n in range(4) if n % lot == 0 and cash + 27 - n * (price + fee) >= reserve]
        assert result.bought == max(best, default=0)
        assert result.cash_after_floor == cash + 27 - reserve - result.bought * (price + fee)
        cases += 1
    assert cases == 540


@pytest.mark.parametrize(
    "kwargs", [{"buy_lot": True}, {"cash": 3.2}, {"effective_at": -1}, {"settled_through": 21}]
)
def test_malformed_model_parameters_reject(kwargs):
    with pytest.raises(ValueError):
        decision(**kwargs)


def test_clock_uncertainty_crossing_correction_and_bust_requires_worst_case():
    from experiments.receipt_funded_lot_lab import assess_window

    snap = checkpoint()
    inputs = dict(effective_at=20, settled_through=20, quote=QUOTE)
    a = assess_window(snap, start=25, through=35, **inputs)
    assert (a.status, a.guaranteed, a.possible, a.worst_at, a.evaluated_segments) == (
        "bounded",
        1,
        2,
        35,
        2,
    )
    b = assess_window(snap, start=25, through=45, **inputs)
    assert (b.guaranteed, b.possible, b.worst_at, b.evaluated_segments) == (0, 2, 45, 3)


def test_partial_quote_or_gapped_window_abstains():
    from experiments.receipt_funded_lot_lab import assess_window

    inputs = dict(effective_at=20, settled_through=20, quote=QUOTE)
    assert assess_window(checkpoint(), start=17, through=20, **inputs).status == "unknown_quote"
    gap = checkpoint(seen=(20, 35, 25, 45))
    assert assess_window(gap, start=20, through=45, **inputs).status == "unknown_receipts"


def test_window_matches_per_tick_oracle():
    from experiments.receipt_funded_lot_lab import assess_window

    snap = checkpoint()
    checked = 0
    for start in range(18, 51):
        for end in range(start, 51):
            reference = [decision(snap, known_at=t).bought for t in range(start, end + 1)]
            assert all(n is not None for n in reference)
            vals = [n for n in reference if n is not None]
            result = assess_window(
                snap, start=start, through=end, effective_at=20, settled_through=20, quote=QUOTE
            )
            assert (result.guaranteed, result.possible, result.worst_at) == (
                min(vals),
                max(vals),
                start + vals.index(min(vals)),
            )
            checked += 1
    assert checked == 561


def test_window_qualifies_receipts_once_for_multiple_segments(monkeypatch):
    from experiments import receipt_funded_lot_lab as lab

    snap = checkpoint(retry=True)
    checked = 0

    def counted(*args):
        nonlocal checked
        checked += 1
        return qualify(*args)

    monkeypatch.setattr(lab, "qualify", counted)
    result = lab.assess_window(
        snap, start=25, through=45, effective_at=20, settled_through=20, quote=QUOTE
    )
    assert (result.guaranteed, result.possible, result.evaluated_segments) == (0, 2, 3)
    assert checked == 1


def test_reserve_shortfall_anywhere_is_not_a_robust_plan():
    from experiments.receipt_funded_lot_lab import assess_window

    result = assess_window(
        checkpoint(),
        start=25,
        through=45,
        effective_at=20,
        settled_through=20,
        quote=QUOTE,
        reserve=Q(12),
    )
    assert result.status == "reserve_shortfall"
    assert result.guaranteed is None


def test_huge_clock_interval_checks_receipt_transitions_only():
    from experiments.receipt_funded_lot_lab import assess_window

    end = 1 << 100
    result = assess_window(
        checkpoint(through=end),
        start=25,
        through=end,
        effective_at=20,
        settled_through=20,
        quote=replace(QUOTE, through=end),
    )
    assert (result.guaranteed, result.possible, result.worst_at, result.evaluated_segments) == (
        0,
        2,
        45,
        3,
    )
