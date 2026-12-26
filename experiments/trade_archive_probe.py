"""Exact independent synthetic check for a bounded archive-to-bar import."""
import hashlib
from fractions import Fraction
from io import BytesIO
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

from trade_archive_import import ArchiveSpec, load_verified_archive
from trade_snapshot_replay import Snapshot, exact_tick_bars


def probe(n=4096):
    t0 = 1_735_689_600_000_000
    ns = ("binance", "spot", "SYNTHETIC", "trades")
    member = "fixture.csv"
    inputs = [(t0 + ((i * 53) % n) // 13, 10_000 + (i * 137) % 251,
               100 + i % 131, i) for i in range(n)]
    csv = bytearray()
    for ts, pc, q, i in inputs:
        csv.extend(f"{2**53+i},{pc//100}.{pc%100:02},{q},0,{ts},True,False\n".encode())
    out = BytesIO()
    with ZipFile(out, mode="w", compression=ZIP_DEFLATED) as z:
        z.writestr(member, csv)
    wire = out.getvalue()
    manifest = ArchiveSpec(Snapshot("synthetic", hashlib.sha256(wire).hexdigest(), ns),
                           member, n, t0, t0 + n)
    start = perf_counter()
    got = exact_tick_bars(load_verified_archive(BytesIO(wire), manifest), 7)
    receipt_ms = (perf_counter() - start) * 1000
    sorted_independently = sorted(inputs, key=lambda x: (x[0], x[3]))
    assert len(got) == n // 7
    for i, bar in enumerate(got):
        g = sorted_independently[7*i:7*i+7]
        prices = [x[1] for x in g]
        assert bar[:3] == (i, g[0][0], g[-1][0])
        assert tuple(Fraction(x) for x in bar[3:7]) == tuple(
            Fraction(p, 100) for p in (prices[0], max(prices), min(prices), prices[-1])
        )
        assert bar[7:] == (sum(x[2] for x in g), Fraction(sum(x[1]*x[2] for x in g), 100), 7)
    print(f"{n} rows / {len(wire)} ZIP bytes / {len(got)} exact bars / "
          f"{n%7} incomplete-tail rows / {receipt_ms:.1f} ms local diagnostic")


if __name__ == "__main__":
    for n in (257, 4096, 32768):
        probe(n)
