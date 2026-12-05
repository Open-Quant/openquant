"""Offline reference for arrival-cut trade revisions; not a wire decoder.

An adapter must supply message identity and normalized replacement payloads.
This model cannot detect feed gaps or certify capture completeness.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Iterable, Literal, TypeAlias

Cut: TypeAlias = tuple[int, int]  # receiver clock in ns, capture ordinal
Scope: TypeAlias = tuple[str, str, str, str]  # session, origin, submarket, symbol
Key: TypeAlias = tuple[Scope, int]


def _uint(value: object) -> bool:
    return type(value) is int and value >= 0


def _valid_cut(cut: Cut) -> bool:
    return type(cut) is tuple and len(cut) == 2 and all(map(_uint, cut))


@dataclass(frozen=True)
class Trade:
    event_ns: int
    price: Decimal
    size: Decimal

    def __post_init__(self) -> None:
        if not _uint(self.event_ns) or not all(
            isinstance(x, Decimal) and x.is_finite() and x > 0
            for x in (self.price, self.size)
        ):
            raise ValueError("invalid trade payload")


@dataclass(frozen=True)
class Message:
    at: Cut
    scope: Scope
    message_id: int | None
    kind: Literal["trade", "correct", "cancel"]
    refers_to: int | None = None
    trade: Trade | None = None

    def __post_init__(self) -> None:
        if (
            not _valid_cut(self.at)
            or type(self.scope) is not tuple
            or len(self.scope) != 4
            or not all(type(x) is str and x for x in self.scope)
        ):
            raise ValueError("invalid capture coordinate or scoped identity")
        if self.kind == "trade":
            valid = _uint(self.message_id) and self.refers_to is None and isinstance(self.trade, Trade)
        elif self.kind == "correct":
            valid = _uint(self.message_id) and _uint(self.refers_to) and isinstance(self.trade, Trade)
        elif self.kind == "cancel":
            valid = self.message_id is None and _uint(self.refers_to) and self.trade is None
        else:
            valid = False
        if not valid or self.refers_to == self.message_id:
            raise ValueError("invalid revision envelope")


@dataclass(frozen=True)
class Rejected:
    message: Message
    reason: Literal["unknown predecessor", "inactive predecessor"]


@dataclass(frozen=True)
class View:
    # Root identity stays stable across replacement message IDs.
    trades: tuple[tuple[Key, Message], ...]
    rejected: tuple[Rejected, ...]


def replay_until(messages: Iterable[Message], cut: Cut) -> View:
    """Replay an inclusive receive cut within one capture and clock domain.

    A correction or cancel must reference the currently active message ID.
    Never guess the missing original or revise a previously returned view.
    Exact capture-coordinate replay and identical ID-bearing redelivery are
    no-ops. A cancel has no trade ID of its own; a second observation at a new
    coordinate is evaluated against the then-current state. Conflicting
    coordinates or IDs fail within the selected prefix.
    """
    if not _valid_cut(cut):
        raise ValueError("invalid receive cut")
    prefix = sorted((m for m in messages if m.at <= cut), key=lambda m: m.at)
    seen: dict[Key, Message] = {}
    active: dict[Key, Key] = {}
    trades: dict[Key, Message] = {}
    rejected: list[Rejected] = []
    last: Message | None = None
    for m in prefix:
        if last is not None and m.at == last.at:
            if m != last:
                raise ValueError("conflicting capture coordinate")
            continue
        last = m
        key = None if m.message_id is None else (m.scope, m.message_id)
        if key is not None:
            prior = seen.get(key)
            if prior is not None:
                if (m.kind, m.refers_to, m.trade) != (prior.kind, prior.refers_to, prior.trade):
                    raise ValueError("conflicting scoped message identity")
                continue
            seen[key] = m
        if m.kind == "trade":
            assert key is not None  # validated by Message
            active[key] = key
            trades[key] = m
            continue
        assert m.refers_to is not None  # validated by Message
        parent = m.scope, m.refers_to
        root = active.pop(parent, None)
        if root is None:
            reason = "inactive predecessor" if parent in seen else "unknown predecessor"
            rejected.append(Rejected(m, reason))
        elif m.kind == "correct":
            assert key is not None  # validated by Message
            active[key] = root
            trades[root] = m
        else:
            del trades[root]
    return View(tuple(sorted(trades.items())), tuple(rejected))
