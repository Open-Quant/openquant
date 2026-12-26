"""Experimental subset decoder for already-framed UTP v4.1 trade messages.

No packet framing, session discovery, sequence repair, or reference timestamp
policy. Only synthetic fixtures have qualified this decoder.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from trade_revision_replay import Cut, Message, Trade

Kind = Literal["trade", "correct", "cancel"]


@dataclass(frozen=True)
class Amounts:
    price: Decimal
    size: Decimal


@dataclass(frozen=True)
class TradePayload:
    wire_type: str
    kind: Kind
    origin: str
    submarket: str
    symbol: str
    sip_ns: int
    participant_ns: int
    finra_ns: int
    participant_token: int
    message_id: int | None
    refers_to: int | None
    amounts: Amounts | None
    predecessor_amounts: Amounts | None
    cancellation_type: str | None

    def to_replay(self, *, session: str, received_at: Cut, trade_event_ns: int | None) -> Message:
        """Use caller-authorized session/capture and event-time policy, never SIP time."""
        trade = None
        if self.amounts is not None:
            if trade_event_ns is None:
                raise ValueError("trade event timestamp must come from an explicit policy")
            trade = Trade(trade_event_ns, self.amounts.price, self.amounts.size)
        elif trade_event_ns is not None:
            raise ValueError("cancel has no replacement trade timestamp")
        return Message(received_at, (session, self.origin, self.submarket, self.symbol),
                       self.message_id, self.kind, self.refers_to, trade)


# UTP Binary Output v4.1 (September 2026), §§2.3.1–2.3.4. The byte for
# protocol version is ASCII 1 in these layouts; it is not the PDF version number.
_LENGTHS = {b"TM": 67, b"TN": 81, b"TO": 146, b"TP": 176}


def _uint(p: bytes, offset: int, width: int = 8) -> int:
    return int.from_bytes(p[offset:offset + width], "big")


def _fixed(value: int, places: int) -> Decimal:
    # A string constructor is exact even under a low Decimal context precision.
    return Decimal(f"{value}e-{places}")


def _amounts(p: bytes, price: int, size: int, *, short: bool = False) -> Amounts:
    return Amounts(_fixed(_uint(p, price, 2 if short else 8), 2 if short else 6),
                   _fixed(_uint(p, size), 6))


def _ascii(value: bytes) -> str:
    if any(c < 32 or c > 126 for c in value):
        raise ValueError("nonprintable ASCII in trade field")
    return value.decode("ascii")


def decode_trade_payload(payload: bytes) -> TradePayload:
    """Decode one exact message, rejecting TQ and every unsupported layout."""
    if type(payload) is not bytes or payload[:1] != b"1":
        raise ValueError("expected ASCII version-1 bytes")
    wire = payload[1:3]
    if wire not in _LENGTHS:
        raise ValueError("unsupported UTDF message type")
    if len(payload) != _LENGTHS[wire]:
        raise ValueError("invalid UTDF message length")
    origin = _ascii(payload[3:4])
    submarket = _ascii(payload[4:5])  # Keep even a literal space in the scope.
    symbol = _ascii(payload[37:42 if wire == b"TM" else 48]).rstrip(" ")
    if not symbol or origin == " ":
        raise ValueError("missing trade scope")
    common = (origin, submarket, symbol, _uint(payload, 5), _uint(payload, 13),
              _uint(payload, 29), _uint(payload, 21))
    if wire == b"TM":
        return TradePayload("TM", "trade", *common, _uint(payload, 42), None,
                            _amounts(payload, 50, 52, short=True), None, None)
    if wire == b"TN":
        return TradePayload("TN", "trade", *common, _uint(payload, 48), None,
                            _amounts(payload, 56, 64), None, None)
    if wire == b"TO":
        cancellation_type = _ascii(payload[48:49])
        if cancellation_type not in ("C", "E"):
            raise ValueError("unsupported UTDF cancel/error code")
        return TradePayload("TO", "cancel", *common, None, _uint(payload, 49), None,
                            _amounts(payload, 57, 65), cancellation_type)
    return TradePayload("TP", "correct", *common, _uint(payload, 79), _uint(payload, 48),
                        _amounts(payload, 87, 95), _amounts(payload, 56, 64), None)
