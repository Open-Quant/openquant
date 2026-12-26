"""Offline synthetic observer-cut fusion over a Cartesian clock envelope."""

from dataclasses import dataclass
from typing import Literal

from experiments.receipt_availability import Checkpoint, ObserverPin, _tick, qualify
from experiments.receipt_revision_log import RevisionPin

Window = tuple[Checkpoint, int, int]
MAX_OBSERVERS = 8


@dataclass(frozen=True)
class VisibleEnd:
    """Counts at one corner; highest plus count detects a fragmented prefix."""

    count: int
    highest_sequence: int

    @property
    def prefix(self) -> int | None:
        return self.count if self.count == self.highest_sequence else None


@dataclass(frozen=True)
class JointCut:
    revision: RevisionPin
    windows: tuple[tuple[ObserverPin, int, int], ...]
    min_observers: int
    earliest: VisibleEnd
    latest: VisibleEnd
    status: Literal["exact", "gap", "varies"]

    @property
    def terminal_authority(self) -> bool:
        return False

    def require_prefix(self) -> int:
        """Do not let uncertainty, a stable gap, or equal balances select a history."""
        if self.status != "exact" or self.earliest.prefix is None:
            raise ValueError(f"no usable joint cut: {self.status}")
        return self.earliest.prefix


def fuse(windows: tuple[Window, ...], *, min_observers: int = 1) -> JointCut:
    """Qualify events for one decision with access to all listed observers.

    Bounds are caller-supplied in each observer's own clock; there is no
    comparison between clocks. Treat every combination in the box as possible,
    which is conservative if actual clock bounds are correlated. A threshold
    above one requires corroborating observations, not independent attestation.
    """
    if not 2 <= len(windows) <= MAX_OBSERVERS:
        raise ValueError(f"require between 2 and {MAX_OBSERVERS} observer windows")
    if type(min_observers) is not int or not 1 <= min_observers <= len(windows):
        raise ValueError("corroboration threshold must be an integer within observer count")
    tape = windows[0][0].tape
    names = set()
    for snap, start, through in windows:
        _tick(start)
        _tick(through)
        if snap.tape.pin != tape.pin or snap.tape.events != tape.events:
            raise ValueError("observer windows require an identical source tape")
        if snap.pin.observer in names:
            raise ValueError("observer names must be distinct")
        names.add(snap.pin.observer)
        if not snap.pin.start <= start <= through <= snap.pin.through:
            raise ValueError("observer window is reversed or outside coverage")
        if qualify(snap.tape, snap.observations, snap.pin) != snap:
            raise ValueError("observer qualification does not match the pinned checkpoint")

    lower_count = upper_count = lower_high = upper_high = 0
    for i, _ in enumerate(tape.events):
        if (
            sum(snap.observations[i].first_seen <= start for snap, start, _ in windows)
            >= min_observers
        ):
            lower_count += 1
            lower_high = i + 1
            upper_count += 1
            upper_high = i + 1
        elif (
            sum(snap.observations[i].first_seen <= through for snap, _, through in windows)
            >= min_observers
        ):
            upper_count += 1
            upper_high = i + 1

    earliest = VisibleEnd(lower_count, lower_high)
    latest = VisibleEnd(upper_count, upper_high)
    # Every feasible set is sandwiched by these two in set inclusion. Equal
    # counts therefore prove the same set at every point, not just equal cash.
    status: Literal["exact", "gap", "varies"]
    if lower_count != upper_count:
        status = "varies"
    else:
        status = "exact" if earliest.prefix is not None else "gap"
    return JointCut(
        tape.pin,
        tuple(sorted(((s.pin, lo, hi) for s, lo, hi in windows), key=lambda w: w[0].observer)),
        min_observers,
        earliest,
        latest,
        status,
    )
