from dataclasses import replace
from decimal import Decimal as D
import unittest

from trade_tape_tie_reference import Trade, order_tape, same_time_probe, tick_bars


class TapeTest(unittest.TestCase):
    a = Trade("venue", "spot", "XYZ", "99", 1000, 0, D(100), D(2))
    b = Trade("venue", "spot", "XYZ", "10", 1000, 1, D(103), D(3))
    c = Trade("venue", "spot", "XYZ", "11", 1001, 2, D(101), D(5))

    def test_collision_is_not_replay(self):
        self.assertEqual(same_time_probe([self.b, self.a]), (self.a, self.b))
        self.assertEqual(tick_bars([self.b, self.c, self.a, self.a], 2),
                         [(0, 1000, 1000, 100, 103, 100, 103, 5, 509, 2)])
        self.assertEqual(tick_bars([self.b, self.c], 2)[0][7:9], (8, 814))

    def test_same_timestamp_output_has_unique_bar_identity(self):
        c = replace(self.c, ts_us=1000)
        d = replace(c, trade_id="12", source_order=3)
        bars = tick_bars([d, self.a, c, self.b], 2)
        self.assertEqual([(bar[0], bar[2]) for bar in bars], [(0, 1000), (1, 1000)])

    def test_same_economic_values_are_not_replay_evidence(self):
        b = replace(self.a, trade_id="98", source_order=1)
        self.assertEqual(tick_bars([b, self.a], 2)[0][7:10], (4, 400, 2))

    def test_conflicts_and_scope(self):
        for b in [replace(self.a, price=D(101)), replace(self.a, source_order=1),
                  replace(self.b, source_order=0), replace(self.a, market="future"),
                  replace(self.b, price=D("NaN")), replace(self.b, quantity=D(0))]:
            with self.subTest(b=b), self.assertRaises(ValueError):
                order_tape([self.a, b])

    def test_event_time_mode_distinct_from_capture_order(self):
        c = replace(self.c, ts_us=999)
        self.assertEqual(order_tape([self.a, self.b, c]), [c, self.a, self.b])

    def test_permutations_with_replay(self):
        from itertools import permutations
        wanted = tick_bars([self.a, self.b, self.c], 2)
        for rows in permutations([self.a, self.b, self.c, self.b]):
            with self.subTest(rows=rows):
                self.assertEqual(tick_bars(rows, 2), wanted)
