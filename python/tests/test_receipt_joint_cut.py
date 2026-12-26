from dataclasses import replace
from fractions import Fraction
from itertools import product

import pytest

from experiments.receipt_availability import Observation, freeze_observer, qualify
from experiments.receipt_completion_witness import RequestManifest
from experiments.receipt_content_commitment import RequestScope
from experiments.receipt_joint_cut import fuse
from experiments.receipt_order_conformance import Execution
from experiments.receipt_revision_log import Bust, Correct, Fill, freeze, replay

Q = Fraction


def revision_tape(price=10):
    execution = Execution("order-A", 1, 10, Q(2), Q(price), Q(1, 2))
    events = (
        Fill(1, "fill", execution),
        Correct(2, "correct", "fill", replace(execution, price=Q(price + 1))),
        Bust(3, "bust", "correct"),
    )
    scope = RequestScope(RequestManifest("demo", len(events)), "source-run-1")
    accepted = replay(scope, events, freeze(scope, events))
    assert accepted is not None
    return accepted


def observer(tape, name, ticks, *, start=0):
    rows = tuple(Observation(event.identity, x) for event, x in zip(tape.events, ticks))
    pin = freeze_observer(tape, name, start, start + 10, rows)
    qualified = qualify(tape, rows, pin)
    assert qualified is not None
    return qualified


def test_joint_cut_recovers_prefix_when_no_single_observer_has_it():
    t = revision_tape()
    a = observer(t, "A", (8, 1, 9))
    b = observer(t, "B", (11, 19, 20), start=10)
    with pytest.raises(ValueError, match="gap"):
        a.at(1)
    assert b.at(11) == t.as_of(1)
    joint = fuse(((a, 1, 2), (b, 11, 12)))
    assert joint.status == "exact"
    assert joint.require_prefix() == 2
    assert not joint.terminal_authority
    assert joint == fuse(((b, 11, 12), (a, 1, 2)))


def test_same_balance_cannot_hide_zero_vs_busted_history():
    t = revision_tape()
    a = observer(t, "A", (1, 1, 1))
    b = observer(t, "B", (9, 9, 9))
    assert t.as_of(0) == t.as_of(3)
    joint = fuse(((a, 0, 1), (b, 0, 1)))
    assert joint.status == "varies"
    assert (joint.earliest.prefix, joint.latest.prefix) == (0, 3)
    with pytest.raises(ValueError, match="varies"):
        joint.require_prefix()


def test_fixed_gap_is_distinct_from_uncertain_visibility():
    t = revision_tape()
    a, b = [observer(t, name, (9, 1, 9)) for name in ("A", "B")]
    result = fuse(((a, 1, 2), (b, 1, 2)))
    assert result.status == "gap"
    assert result.earliest.prefix is None
    with pytest.raises(ValueError, match="gap"):
        result.require_prefix()


def test_mixed_pins_duplicate_observers_and_rewritten_metadata_reject():
    t = revision_tape()
    a = observer(t, "A", (1, 1, 1))
    b = observer(t, "B", (9, 9, 9))
    with pytest.raises(ValueError, match="identical source"):
        fuse(((a, 1, 1), (observer(revision_tape(99), "B", (1, 1, 1)), 1, 1)))
    with pytest.raises(ValueError, match="distinct"):
        fuse(((a, 1, 1), (a, 1, 1)))
    forged = replace(
        a, observations=(replace(a.observations[0], first_seen=2), *a.observations[1:])
    )
    with pytest.raises(ValueError, match="qualification"):
        fuse(((forged, 1, 1), (b, 1, 1)))


@pytest.mark.parametrize("lower,upper", [(-1, 1), (0, 11), (2, 1), (True, 2)])
def test_outside_coverage_or_lossy_clock_does_not_admit(lower, upper):
    t = revision_tape()
    a, b = [observer(t, name, (1, 2, 3)) for name in ("A", "B")]
    with pytest.raises(ValueError):
        fuse(((a, lower, upper), (b, 1, 1)))


def test_rectangle_formula_matches_independent_enumeration():
    t = revision_tape()
    schedules = list(product(range(3), repeat=3))
    ranges = ((0, 0), (0, 1), (0, 2), (1, 2))
    left = [observer(t, "A", ticks) for ticks in schedules]
    right = [observer(t, "B", tuple(x + 10 for x in ticks), start=10) for ticks in schedules]
    for a, b in product(left, right):
        for (x, y), (lo, hi), minimum in product(ranges, ranges, (1, 2)):
            result = fuse(((a, x, y), (b, lo + 10, hi + 10)), min_observers=minimum)
            possible_sets = {
                tuple(
                    i
                    for i, (row_a, row_b) in enumerate(zip(a.observations, b.observations), 1)
                    if sum((row_a.first_seen <= u, row_b.first_seen <= v + 10)) >= minimum
                )
                for u, v in product(range(x, y + 1), range(lo, hi + 1))
            }
            if len(possible_sets) > 1:
                assert result.status == "varies"
            else:
                (ids,) = possible_sets
                if ids == tuple(range(1, len(ids) + 1)):
                    assert result.status == "exact"
                    assert result.require_prefix() == len(ids)
                else:
                    assert result.status == "gap"


def test_very_large_intervals_take_only_the_endpoints():
    t = revision_tape()
    far = 1 << 100
    rows = tuple(Observation(event.identity, 0) for event in t.events)
    x = qualify(t, rows, freeze_observer(t, "A", 0, far, rows))
    y = qualify(t, rows, freeze_observer(t, "B", 0, far, rows))
    assert x is not None and y is not None
    assert fuse(((x, 0, far), (y, 0, far))).require_prefix() == 3


def test_corroboration_is_a_deliberate_policy_with_different_latency():
    t = revision_tape()
    a = observer(t, "A", (8, 1, 9))
    b = observer(t, "B", (11, 19, 20), start=10)
    assert fuse(((a, 8, 8), (b, 11, 11))).require_prefix() == 2
    corroborated = fuse(((a, 8, 8), (b, 11, 11)), min_observers=2)
    assert corroborated.require_prefix() == 1
    assert corroborated.min_observers == 2
    delayed = fuse(((a, 8, 8), (b, 11, 19)), min_observers=2)
    assert delayed.status == "varies"
    assert (delayed.earliest.prefix, delayed.latest.prefix) == (1, 2)


@pytest.mark.parametrize("minimum", [0, 3, True, 1.0])
def test_invalid_corroboration_policy_rejects(minimum):
    t = revision_tape()
    a, b = [observer(t, name, (1, 2, 3)) for name in ("A", "B")]
    with pytest.raises(ValueError, match="corroboration"):
        fuse(((a, 1, 1), (b, 1, 1)), min_observers=minimum)
