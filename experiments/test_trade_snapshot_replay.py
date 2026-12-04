"""Synthetic tests: no market-data bytes distributed."""
import unittest
from dataclasses import replace
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
from itertools import permutations

from trade_snapshot_replay import Replay, Row, Snapshot, exact_tick_bars
from trade_tape_tie_reference import Trade, tick_bars

S = Snapshot("synthetic-day", "a"*64, ("toy", "spot", "XYZ", "raw"))
A = Row(0, 2**53, 10, D("1.100"), D("0.13"))
B = replace(A, id=A.id+1, source_position=1)
C = replace(B, id=B.id+1, time_us=11, source_position=2, price=D("0.9"))


class ReplayTest(unittest.TestCase):
    def test_synthetic_chunks_permutations_and_retries(self):
        oracle = tick_bars([Trade(*S.namespace[:3], str(r.id), r.time_us,
                                  r.source_position, r.price, r.qty)
                            for r in (A, B, C)], 2)
        for arrival in permutations((A, B, C, B)):
            for cut in range(5):
                with self.subTest(cut=cut, arrival=arrival):
                    x = Replay(S)
                    n = x.install(S, arrival[:cut]) + x.install(S, arrival[cut:])
                    self.assertEqual(n, 3)
                    self.assertEqual(exact_tick_bars(x, 2), oracle)
                    self.assertEqual(exact_tick_bars(x, 2)[0][7:9], (F(26,100),F(286,1000)))

    def test_bad_batch_is_atomic(self):
        for conflict in (replace(A, qty=D(5)), replace(B, source_position=0),
                         replace(A, source_position=9)):
            x = Replay(S)
            x.install(S, [A])
            with self.assertRaises(ValueError):
                x.install(S, iter([C, conflict]))
            self.assertEqual(x.ordered(), (A,))
            self.assertEqual(x.install(S, [C]), 1)

    def test_snapshot_mismatch_cannot_poison_original(self):
        x = Replay(S)
        x.install(S, [A])
        for wrong in (replace(S, sha256="b"*64), replace(S, namespace=("toy","spot","XYZ","agg"))):
            with self.assertRaises(ValueError):
                x.install(wrong, [B])
        self.assertEqual(x.ordered(), (A,))

    def test_revision_report_cannot_silently_amend(self):
        x = Replay(S)
        x.install(S, [A, B, C])
        revised = replace(S, sha256="b"*64)
        y = Replay(revised)
        d = replace(C, id=C.id+1)
        y.install(revised, [replace(B, source_position=0),
                            replace(A, qty=D("0.14"), source_position=1), d])
        diff = x.compare(y)
        self.assertEqual((diff.added, diff.absent, diff.changed),
                         ({d.id}, {C.id}, {A.id}))
        self.assertEqual(diff.relocated, {A.id, B.id})
        self.assertEqual(x.ordered(), (A, B, C))
        with self.assertRaises(ValueError):
            x.compare(Replay(replace(S, archive="different-day")))

    def test_int64_and_numeric_domain(self):
        for bad in (True, 8.0, -1, 2**63):
            with self.assertRaises(ValueError):
                replace(A, id=bad)
        for bad in (D("NaN"), D("Infinity"), D(0)):
            with self.assertRaises(ValueError):
                replace(A, price=bad)

    def test_ambient_decimal_precision_cannot_change_exact_totals(self):
        x = Replay(S)
        x.install(S, [A, B])
        with localcontext() as context:
            context.prec = 1
            self.assertEqual(exact_tick_bars(x, 2)[0][7:9], (F(26,100),F(286,1000)))

    def test_archive_reorder_can_change_bar_even_with_unchanged_payloads(self):
        x = Replay(S)
        expensive = replace(B, price=D("2.20"))
        x.install(S, (A, expensive))
        new = replace(S, sha256="c"*64)
        y = Replay(new)
        y.install(new, (replace(A, source_position=1), replace(expensive, source_position=0)))
        self.assertFalse(x.compare(y).changed)
        self.assertEqual(x.compare(y).relocated, {A.id, B.id})
        self.assertEqual(exact_tick_bars(x, 2)[0][3:7], (D("1.10"), D("2.20"), D("1.10"), D("2.20")))
        self.assertEqual(exact_tick_bars(y, 2)[0][3:7], (D("2.20"), D("2.20"), D("1.10"), D("1.10")))

    def test_timestamp_collapse_can_bias_vwap_either_way_or_not_at_all(self):
        for p, expected in (("2.20", F(55,100)), ("0.60", F(-25,100)), ("1.10", F(0))):
            with self.subTest(price=p):
                second = replace(B, price=D(p))
                x = Replay(S)
                x.install(S, (A, second))
                bar = exact_tick_bars(x, 2)[0]
                # Same window and independent fixed hypothetical fill. Only the tape changes.
                oracle_vwap = bar[8] / bar[7]
                fill = F(1)
                collapse_slippage = fill - F(second.price)
                oracle_slippage = fill - oracle_vwap
                self.assertEqual(oracle_slippage - collapse_slippage, expected)
