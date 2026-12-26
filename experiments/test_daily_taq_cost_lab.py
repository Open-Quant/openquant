"""Offline acceptance for the synthetic, retrospective Daily TAQ pair experiment."""
import itertools
import unittest
from dataclasses import replace
from fractions import Fraction

from daily_taq_cost_lab import Row, demo, reconstruct, signed_cost

SCOPE = ("2026-01-02/day", "C", "X", "SYNTH", "-17")
CORRECTED = Row(SCOPE, "01", 10, 102_00)
ORIGINAL = Row(SCOPE, "12", 30, 100_00)


class CorrectionCostLab(unittest.TestCase):
    def test_input_order_and_inclusive_publication_cut(self):
        for pair in itertools.permutations((CORRECTED, ORIGINAL)):
            for cut, expected in [(9, None), (10, 100_00), (29, 100_00), (30, 102_00), (31, 102_00)]:
                with self.subTest(pair=pair, cut=cut):
                    self.assertEqual(reconstruct(pair, cut).reference_cents, expected)
            self.assertEqual(reconstruct(pair, 9).status, "before_original")
            self.assertEqual(reconstruct(pair, 10).status, "original")
            self.assertEqual(reconstruct(pair, 30).status, "final_correction")

    def test_unknown_pair_never_yields_a_price(self):
        bad_pairs = [
            (), (CORRECTED,), (ORIGINAL,), (CORRECTED, ORIGINAL, ORIGINAL),
            (CORRECTED, replace(ORIGINAL, tick=10)),
            (CORRECTED, replace(ORIGINAL, tick=9)),
            (CORRECTED, replace(ORIGINAL, indicator="10")),
            (CORRECTED, replace(ORIGINAL, scope=("another-session", *SCOPE[1:]))),
            (CORRECTED, replace(ORIGINAL, scope=(*SCOPE[:2], "Y", *SCOPE[3:]))),
        ]
        for pair, cut in itertools.product(bad_pairs, (0, 10, 30, 100)):
            with self.subTest(pair=pair, cut=cut):
                result = reconstruct(pair, cut)
                self.assertEqual((result.status, result.reference_cents), ("unknown", None))

    def test_malformed_scope_never_yields_a_price_or_throws(self):
        for scope in ("ABCDE", None, 12345, list(SCOPE), b"ABCDE", ("session", "C", "X", "SYNTH", " ")):
            for cut in (10, 30):
                with self.subTest(scope=scope, cut=cut):
                    result = reconstruct((replace(CORRECTED, scope=scope), replace(ORIGINAL, scope=scope)), cut)
                    self.assertEqual((result.status, result.reference_cents), ("unknown", None))
        self.assertEqual(reconstruct((CORRECTED, ORIGINAL), 10).reference_cents, 100_00)

    def test_invalid_numeric_types_fail_explicitly(self):
        for row in (replace(CORRECTED, price_cents=True), replace(CORRECTED, price_cents=0),
                    replace(CORRECTED, tick=-1), replace(CORRECTED, tick=0.5)):
            with self.subTest(row=row), self.assertRaises(ValueError):
                reconstruct((row, ORIGINAL), 10)
        with self.assertRaises(ValueError):
            reconstruct((CORRECTED, ORIGINAL), True)
        for fill in ((0, 101_00, 0), (True, 101_00, 0), (100, 0, 0), (100, 101_00, -1)):
            with self.subTest(fill=fill), self.assertRaises(ValueError):
                signed_cost(*fill, reconstruct((CORRECTED, ORIGINAL), 15))

    def test_buy_sell_cost_and_fees_match_independent_rational_oracle(self):
        for qty, fill, fee, cut in itertools.product((1, 100, -1, -100), (99_99, 101_00, 10**20),
                                                    (0, 125), (10, 30)):
            with self.subTest(qty=qty, fill=fill, fee=fee, cut=cut):
                benchmark = Fraction(100 if cut < 30 else 102)
                dollars = Fraction(qty) * (Fraction(fill, 100) - benchmark) + Fraction(fee, 100)
                result = reconstruct((CORRECTED, ORIGINAL), cut)
                self.assertEqual(Fraction(signed_cost(qty, fill, fee, result), 100), dollars)
        self.assertIsNone(signed_cost(100, 101_00, 0, reconstruct((CORRECTED,), 10)))
        self.assertIsNone(signed_cost(100, 101_00, 0, reconstruct((CORRECTED, ORIGINAL), 9)))

    def test_demo_exposes_backfill_sign_flip_holding_fill_and_fee_fixed(self):
        result = demo()
        self.assertEqual(result["policy_original_cost_cents"], 10_125)
        self.assertEqual(result["naive_backfilled_cost_cents"], -9_875)
        self.assertEqual(result["final_correction_cost_cents"], -9_875)
        self.assertEqual(result["backfill_minus_original_cents"], -20_000)
        self.assertEqual(result["fee_cents"], 125)


if __name__ == "__main__":
    unittest.main()
