"""Synthetic correction cases; no exchange packet data."""
from decimal import Decimal

import pytest

from trade_revision_replay import Message, Trade, replay_until

SCOPE = ("2026-09-21", "Q", "A", "TEST")
ORIGINAL = Trade(120, Decimal("10"), Decimal("4"))
REPLACEMENT = Trade(119, Decimal("11"), Decimal("2"))
FIRST = Message((200, 0), SCOPE, 7, "trade", trade=ORIGINAL)
NEXT = Message((210, 1), SCOPE, 8, "correct", 7, REPLACEMENT)
CANCEL = Message((210, 2), SCOPE, None, "cancel", 8)


def test_receive_cut_not_source_time_controls_knowledge():
    tape = [CANCEL, FIRST, NEXT]
    early = replay_until(tape, (209, 99))
    revised = replay_until(tape, (210, 1))
    final = replay_until(tape, (210, 2))
    assert early.trades == (((SCOPE, 7), FIRST),)
    assert revised.trades == (((SCOPE, 7), NEXT),)
    assert final.trades == ()
    assert early == replay_until(tape, (209, 99))


@pytest.mark.parametrize("field", range(4))
def test_unknown_predecessors_cannot_cross_scope(field):
    sibling = tuple("OTHER" if i == field else val for i, val in enumerate(SCOPE))
    foreign = Message((201, 1), sibling, 7, "trade", trade=ORIGINAL)
    view = replay_until([foreign, NEXT], NEXT.at)
    assert view.trades == (((sibling, 7), foreign),)
    assert [r.reason for r in view.rejected] == ["unknown predecessor"]


def test_late_original_does_not_retroactively_accept_revision():
    late = Message((211, 3), SCOPE, 7, "trade", trade=ORIGINAL)
    view = replay_until([NEXT, late], late.at)
    assert view.trades == (((SCOPE, 7), late),)
    assert [r.reason for r in view.rejected] == ["unknown predecessor"]


def test_stale_revision_does_not_overwrite_current_version():
    stale = Message((215, 3), SCOPE, None, "cancel", 7)
    view = replay_until([FIRST, NEXT, stale], stale.at)
    assert view.trades == (((SCOPE, 7), NEXT),)
    assert [r.reason for r in view.rejected] == ["inactive predecessor"]


def test_redelivery_does_not_resurrect_canceled_trade():
    repeated = Message((220, 3), SCOPE, 7, "trade", trade=ORIGINAL)
    view = replay_until([FIRST, NEXT, CANCEL, repeated], repeated.at)
    assert not view.trades and not view.rejected


def test_future_conflict_does_not_change_earlier_result():
    conflict = Message((220, 3), SCOPE, 7, "trade", trade=REPLACEMENT)
    assert replay_until([FIRST, conflict], FIRST.at).trades == (((SCOPE, 7), FIRST),)
    with pytest.raises(ValueError, match="scoped message identity"):
        replay_until([FIRST, conflict], conflict.at)


def test_two_different_messages_cannot_share_capture_coordinate():
    conflict = Message(FIRST.at, SCOPE, 8, "trade", trade=REPLACEMENT)
    with pytest.raises(ValueError, match="capture coordinate"):
        replay_until([FIRST, conflict], FIRST.at)


@pytest.mark.parametrize("at,kind,refers_to,trade", [
    ((True, 1), "trade", None, ORIGINAL),
    ((210, 1), "correct", 8, REPLACEMENT),
    ((210, 1), "cancel", 7, ORIGINAL),
    ((210, 1), "correct", 7, None),
])
def test_invalid_revision_envelopes_are_rejected(at, kind, refers_to, trade):
    with pytest.raises(ValueError):
        Message(at, SCOPE, 8, kind, refers_to, trade)

def test_cancel_replay_needs_no_synthetic_id():
    repeated = Message((220, 3), SCOPE, None, "cancel", 8)
    assert not replay_until([FIRST, NEXT, CANCEL, CANCEL], CANCEL.at).rejected
    view = replay_until([FIRST, NEXT, CANCEL, repeated], repeated.at)
    assert not view.trades
    assert [r.reason for r in view.rejected] == ["inactive predecessor"]


def test_multiple_corrections_keep_root_and_exact_as_of_turnover():
    from fractions import Fraction

    updated = Trade(118, Decimal("12.5"), Decimal("0.7"))
    hop = Message((212, 3), SCOPE, 10, "correct", 8, updated)
    terminate = Message((215, 4), SCOPE, None, "cancel", 10)
    tape = [hop, FIRST, terminate, NEXT]
    views = [replay_until(tape, m.at) for m in (FIRST, NEXT, hop, terminate)]
    assert [tuple(key for key, _ in v.trades) for v in views] == [
        ((SCOPE, 7),), ((SCOPE, 7),), ((SCOPE, 7),), (),
    ]
    turnover = [
        sum(Fraction(m.trade.price) * Fraction(m.trade.size) for _, m in v.trades)
        for v in views
    ]
    assert turnover == [40, 22, Fraction(35, 4), 0]
