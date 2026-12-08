"""Offline coverage check for one bounded window of MoldUDP64 datagrams.

This is not a PCAP importer, feed detector, live receiver, or replay policy.
"""
from __future__ import annotations

from dataclasses import dataclass
from struct import Struct
from typing import Iterable, Literal


_HEADER = Struct(">10sQH")
_LENGTH = Struct(">H")
_SEQUENCE_LIMIT = 1 << 64
_MAX_DATAGRAM = 65527  # Upper bound for a non-jumbo UDP payload.
_MAX_WINDOW = 10_000
_MAX_RECORDS = 100_000
_MAX_INSPECTED_BYTES = 16 * 1024 * 1024
_MAX_RETAINED_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True)
class Packet:
    session: bytes
    first: int
    kind: Literal["data", "heartbeat", "end"]
    bodies: tuple[bytes, ...]


@dataclass(frozen=True)
class Datagram:
    ordinal: int
    udp_payload: bytes


@dataclass(frozen=True)
class Observation:
    sequence: int
    ordinal: int
    offset: int
    body: bytes


@dataclass(frozen=True)
class Coverage:
    messages: tuple[Observation, ...]
    missing: tuple[tuple[int, int], ...]
    duplicates: int
    advertised_next: int | None
    end_next: int | None

    @property
    def complete(self) -> bool:
        """No omissions in the caller-declared interval, not feed completeness."""
        return not self.missing


def parse_datagram(wire: bytes) -> Packet:
    """Decode one complete UDP payload as described by MoldUDP64 v1.00."""
    if type(wire) is not bytes or not _HEADER.size <= len(wire) <= _MAX_DATAGRAM:
        raise ValueError("invalid MoldUDP64 datagram length")
    session, first, count = _HEADER.unpack_from(wire)
    cursor = _HEADER.size
    if count in (0, 0xFFFF):
        if cursor != len(wire):
            raise ValueError("unexpected data in MoldUDP64 control")
        return Packet(session, first, "heartbeat" if count == 0 else "end", ())
    if first + count > _SEQUENCE_LIMIT:
        raise ValueError("MoldUDP64 sequence overflow")
    if count > (len(wire) - cursor) // _LENGTH.size:
        raise ValueError("truncated MoldUDP64 message blocks")
    bodies = []
    for _ in range(count):
        if cursor + _LENGTH.size > len(wire):
            raise ValueError("truncated MoldUDP64 message length")
        length, = _LENGTH.unpack_from(wire, cursor)
        cursor += _LENGTH.size
        if cursor + length > len(wire):
            raise ValueError("truncated MoldUDP64 message body")
        bodies.append(wire[cursor:cursor + length])
        cursor += length
    if cursor != len(wire):
        raise ValueError("trailing bytes in MoldUDP64 datagram")
    return Packet(session, first, "data", tuple(bodies))


def inspect_window(
    records: Iterable[Datagram],
    *,
    session: bytes,
    start: int,
    stop: int,
    through_ordinal: int,
    max_retained_bytes: int = _MAX_RETAINED_BYTES,
) -> Coverage:
    """Inspect [start, stop) using only datagram bodies visible by the cut.

    The upstream caller must isolate one trusted feed line. Whole-record
    ordinals, including after-cut metadata, are checked for strict increase.
    Only in-window message bytes are retained/compared for redelivery.
    """
    if type(session) is not bytes or len(session) != 10:
        raise ValueError("expected a byte-exact 10-byte session")
    if (type(start) is not int or type(stop) is not int
            or not 0 <= start < stop <= _SEQUENCE_LIMIT or stop - start > _MAX_WINDOW):
        raise ValueError("invalid bounded window")
    if type(through_ordinal) is not int or through_ordinal < 0:
        raise ValueError("invalid cutoff ordinal")
    if (type(max_retained_bytes) is not int
            or not 0 <= max_retained_bytes <= _MAX_RETAINED_BYTES):
        raise ValueError("invalid retained payload budget")
    seen: dict[int, Observation] = {}
    retained = duplicates = inspected = 0
    previous_ordinal = -1
    data_next: int | None = None
    advertised_next: int | None = None
    end_next: int | None = None
    for count, record in enumerate(records, start=1):
        if count > _MAX_RECORDS:
            raise ValueError("capture record budget exceeded")
        if type(record.ordinal) is not int or record.ordinal <= previous_ordinal:
            raise ValueError("capture ordinal must strictly increase")
        previous_ordinal = record.ordinal
        if record.ordinal > through_ordinal:
            continue
        if type(record.udp_payload) is not bytes:
            raise ValueError("expected datagram payload bytes")
        inspected += len(record.udp_payload)
        if inspected > _MAX_INSPECTED_BYTES:
            raise ValueError("capture byte budget exceeded")
        packet = parse_datagram(record.udp_payload)
        if packet.session != session:
            raise ValueError("MoldUDP64 session mismatch")
        if packet.kind != "data":
            if packet.kind == "end":
                if end_next is not None and packet.first != end_next:
                    raise ValueError("conflicting end-of-session positions")
                end_next = packet.first
                if stop > end_next:
                    raise ValueError("end-of-session precedes bounded window stop")
            if advertised_next is None or packet.first > advertised_next:
                advertised_next = packet.first
        else:
            next_after_packet = packet.first + len(packet.bodies)
            if data_next is None or next_after_packet > data_next:
                data_next = next_after_packet
            for offset, body in enumerate(packet.bodies):
                sequence = packet.first + offset
                if not start <= sequence < stop:
                    continue
                prior = seen.get(sequence)
                if prior is not None:
                    if body != prior.body:
                        raise ValueError(f"conflicting bytes for MoldUDP64 sequence {sequence}")
                    duplicates += 1
                else:
                    retained += len(body)
                    if retained > max_retained_bytes:
                        raise ValueError("retained payload budget exceeded")
                    seen[sequence] = Observation(sequence, record.ordinal, offset, body)
        if end_next is not None and (
                (data_next is not None and data_next > end_next)
                or (advertised_next is not None and advertised_next > end_next)):
            raise ValueError("observed sequence exceeds end-of-session")

    messages = tuple(seen[seq] for seq in sorted(seen))
    missing = []
    next_sequence = start
    for message in messages:
        if message.sequence > next_sequence:
            missing.append((next_sequence, message.sequence))
        next_sequence = message.sequence + 1
    if next_sequence < stop:
        missing.append((next_sequence, stop))
    return Coverage(messages, tuple(missing), duplicates, advertised_next, end_next)
