"""Bounded local import for a pinned 2025+ Binance Spot raw-trades ZIP."""
from __future__ import annotations

import hashlib
import re
import tempfile
import zipfile
import zlib
from dataclasses import dataclass
from decimal import Decimal
from typing import BinaryIO

from trade_snapshot_replay import Difference, Replay, Row, Snapshot, compare_rows

_UINT = re.compile(rb"[0-9]{1,19}")
_DECIMAL = re.compile(rb"[0-9]{1,24}(\.[0-9]{1,18})?")
_BOOL = (b"true", b"false", b"True", b"False")
_CHUNK = 64 * 1024


@dataclass(frozen=True)
class Limits:
    archive_bytes: int = 8 * 1024 * 1024
    payload_bytes: int = 32 * 1024 * 1024
    line_bytes: int = 256
    rows: int = 100_000

    def __post_init__(self):
        if any(type(x) is not int or x <= 0
               for x in (self.archive_bytes, self.payload_bytes, self.line_bytes, self.rows)):
            raise ValueError("positive integer import limits required")


@dataclass(frozen=True)
class ArchiveSpec:
    """An out-of-band manifest; expected rows are not inferred from the ZIP."""

    snapshot: Snapshot
    member: str
    expected_rows: int
    start_us: int
    end_us: int

    def __post_init__(self):
        if (not self.member.endswith(".csv") or self.member == ".csv"
                or any(c in self.member for c in ("/", "\\", "\0"))):
            raise ValueError("one flat CSV member required")
        if self.snapshot.namespace[:2] != ("binance", "spot") or (
                self.snapshot.namespace[3] != "trades"):
            raise ValueError("only Binance Spot raw trades are supported")
        if type(self.expected_rows) is not int or self.expected_rows < 0:
            raise ValueError("nonnegative declared row count required")
        if (type(self.start_us) is not int or type(self.end_us) is not int
                or not 10**15 <= self.start_us < self.end_us <= 10**16):
            raise ValueError("nonempty microsecond event window required")


@dataclass(frozen=True)
class VerifiedArchive:
    """Parsed byte and manifest agreement, not a claim of venue completeness."""

    spec: ArchiveSpec
    payload_bytes: int
    _ordered_rows: tuple[Row, ...]
    _wire_digests: tuple[tuple[int, bytes], ...]

    def ordered(self) -> tuple[Row, ...]:
        return self._ordered_rows


def _parse_row(line: bytes, ordinal: int, spec: ArchiveSpec) -> Row:
    fields = line.removesuffix(b"\n").removesuffix(b"\r").split(b",")
    if (len(fields) != 7 or not _UINT.fullmatch(fields[0]) or not _UINT.fullmatch(fields[4])
            or any(not _DECIMAL.fullmatch(fields[i]) for i in (1, 2, 3))
            or fields[5] not in _BOOL or fields[6] not in _BOOL):
        raise ValueError(f"invalid trade row {ordinal}")
    time_us = int(fields[4])
    if not spec.start_us <= time_us < spec.end_us:
        raise ValueError(f"outside declared event window at row {ordinal}")
    try:
        return Row(ordinal, int(fields[0]), time_us,
                   Decimal(fields[1].decode()), Decimal(fields[2].decode()))
    except ValueError as exc:
        raise ValueError(f"invalid trade row {ordinal}") from exc


def load_verified_archive(source: BinaryIO, spec: ArchiveSpec,
                          limits: Limits = Limits()) -> VerifiedArchive:
    """Snapshot the bounded stream, hash it, then parse exactly those bytes."""
    if spec.expected_rows > limits.rows:
        raise ValueError("declared row budget exceeded")

    digest = hashlib.sha256()
    with tempfile.TemporaryFile() as spool:
        remaining = limits.archive_bytes
        while block := source.read(min(_CHUNK, remaining + 1)):
            remaining -= len(block)
            if remaining < 0:
                raise ValueError("archive byte budget exceeded")
            digest.update(block)
            spool.write(block)
        if digest.hexdigest() != spec.snapshot.sha256:
            raise ValueError("archive digest mismatch")
        spool.seek(0)

        replay = Replay(spec.snapshot)
        row_count = payload_bytes = 0
        wire_digests: list[tuple[int, bytes]] = []

        def rows(member: BinaryIO):
            nonlocal row_count, payload_bytes
            while line := member.readline(min(limits.line_bytes,
                                               limits.payload_bytes - payload_bytes) + 1):
                if len(line) > limits.line_bytes:
                    raise ValueError("line byte budget exceeded")
                payload_bytes += len(line)
                if payload_bytes > limits.payload_bytes:
                    raise ValueError("payload byte budget exceeded")
                if row_count >= spec.expected_rows:
                    raise ValueError("declared row count exceeded")
                result = _parse_row(line, row_count, spec)
                wire_digests.append((result.id, hashlib.sha256(line).digest()))
                row_count += 1
                yield result

        try:
            with zipfile.ZipFile(spool) as zf:
                entries = zf.infolist()
                if len(entries) != 1 or entries[0].filename != spec.member:
                    raise ValueError("expected exactly one declared archive member")
                entry = entries[0]
                if (entry.is_dir() or entry.flag_bits & 1
                        or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
                    raise ValueError("unsupported archive member")
                if entry.file_size > limits.payload_bytes:
                    raise ValueError("payload byte budget exceeded")
                with zf.open(entry) as member:
                    replay.install(spec.snapshot, rows(member))
                if payload_bytes != entry.file_size:
                    raise ValueError("ZIP header and parsed payload byte count disagree")
        except (zipfile.BadZipFile, EOFError, zlib.error) as exc:
            raise ValueError("invalid archive bytes or member integrity") from exc
        if row_count != spec.expected_rows:
            raise ValueError("declared row count mismatch")
        return VerifiedArchive(spec, payload_bytes, replay.ordered(), tuple(wire_digests))


@dataclass(frozen=True)
class VerifiedDifference:
    before: ArchiveSpec
    after: ArchiveSpec
    observed: Difference
    wire_changed: frozenset[int]


def compare_verified(before: VerifiedArchive, after: VerifiedArchive) -> VerifiedDifference:
    """Bind observed revisions to two exact digests and the same declared scope."""
    a, b = before.spec, after.spec
    if a.snapshot.namespace != b.snapshot.namespace or a.snapshot.archive != b.snapshot.archive:
        raise ValueError("different archive or namespace")
    if (a.start_us, a.end_us) != (b.start_us, b.end_us):
        raise ValueError("different declared coverage window")
    observed = compare_rows({r.id: r for r in before.ordered()},
                            {r.id: r for r in after.ordered()})
    prior_wire, next_wire = dict(before._wire_digests), dict(after._wire_digests)
    wire_changed = frozenset(k for k in prior_wire.keys() & next_wire.keys()
                             if prior_wire[k] != next_wire[k])
    return VerifiedDifference(a, b, observed, wire_changed)
