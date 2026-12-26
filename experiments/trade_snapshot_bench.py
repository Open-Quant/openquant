"""Synthetic-only parse/replay/bar comparison. No venue data or speed guarantee."""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import statistics
import time
from decimal import Decimal
from fractions import Fraction
from itertools import groupby

from trade_snapshot_replay import Replay, Row, Snapshot, exact_tick_bars

NAMESPACE = ("synthetic", "spot", "XYZ", "raw")


def fixture(n, ties, retry_every):
    rows = [(i, 2**53 + i, i // ties, 10_000 + i % 101, 1 + i % 50)
            for i in range(n)]
    if retry_every:
        rows += rows[::retry_every]
    random.Random(20261203).shuffle(rows)
    return "".join(",".join(map(str, row)) + "\n" for row in rows)


def reference(payload, size):
    """Independent sort/group identity and scaled-integer volume/notional oracle."""
    ids = sorted((int(id_), int(pos), int(ts), int(p), int(q))
                 for pos, id_, ts, p, q in csv.reader(io.StringIO(payload)))
    rows = []
    for _, group in groupby(ids, key=lambda r: r[0]):
        first, *more = group
        if any(r != first for r in more):
            raise ValueError("identity conflict")
        rows.append(first)
    positions = sorted(x[1] for x in rows)
    if any(a == b for a, b in zip(positions, positions[1:])):
        raise ValueError("locator conflict")
    rows.sort(key=lambda r: (r[2], r[1]))
    out = []
    for i in range(0, len(rows)-size+1, size):
        group = rows[i:i+size]
        ps = [r[3] for r in group]
        out.append((i//size, group[0][2], group[-1][2],
                    *(Fraction(p, 100) for p in (ps[0], max(ps), min(ps), ps[-1])),
                    Fraction(sum(r[4] for r in group), 1000),
                    Fraction(sum(r[3]*r[4] for r in group), 100000), size))
    return out


def candidate(payload, size):
    import hashlib
    snapshot = Snapshot("synthetic", hashlib.sha256(payload.encode()).hexdigest(), NAMESPACE)
    tape = Replay(snapshot)
    tape.install(snapshot, (Row(int(pos), int(id_), int(ts), Decimal(p).scaleb(-2),
                                Decimal(q).scaleb(-3))
                            for pos, id_, ts, p, q in csv.reader(io.StringIO(payload))))
    return exact_tick_bars(tape, size)


def run(n, reps):
    results = []
    for ties, retries in ((1, 0), (20, 10), (150, 2)):
        payload = fixture(n, ties, retries)
        wanted = reference(payload, 7)
        assert candidate(payload, 7) == wanted and len(wanted) == n//7
        times = {"candidate": [], "integer_reference": []}
        # Alternate order and exclude equality checks from timed region.
        for rep in range(reps):
            order = [("candidate", candidate), ("integer_reference", reference)]
            for name, fn in order[::(-1 if rep % 2 else 1)]:
                start = time.perf_counter()
                observed = fn(payload, 7)
                times[name].append(time.perf_counter() - start)
                assert observed == wanted
        # Duplicate ID with conflicting price, plus separate duplicate locator.
        line = payload.splitlines()[0].split(",")
        for conflict in ([*line[:3], str(int(line[3]) + 1), line[4]],
                         [line[0], str(2**53+n+1), *line[2:]]):
            bad = payload + ",".join(conflict) + "\n"
            for fn in (reference, candidate):
                try:
                    fn(bad, 7)
                except ValueError:
                    pass
                else:
                    raise AssertionError("accepted conflicting identity/locator")
        results.append(dict(ties=ties, retry_every=retries, bars=len(wanted),
                            input_rows=payload.count("\n"),
                            median_seconds={k: round(statistics.median(v), 5)
                                            for k, v in times.items()}))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=10_000)
    p.add_argument("--reps", type=int, default=3)
    args = p.parse_args()
    if not 7 <= args.rows <= 1_000_000 or not 1 <= args.reps <= 20:
        p.error("rows must be 7–1,000,000 and reps 1–20")
    print(json.dumps(run(args.rows, args.reps), indent=2))
