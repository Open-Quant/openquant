import itertools
import unittest

from taq_cost_bounds import BenchmarkSummary, FixedExecution, cost_bounds, demo


class CostBoundsTest(unittest.TestCase):
    def setUp(self):
        self.summary = BenchmarkSummary(2, 5, 10_000, 10_200)
        self.buy = FixedExecution(100, 10_100, 125)
        self.sell = FixedExecution(-100, 10_100, 125)

    def test_cut_endpoints_and_unbounded_interior(self):
        self.assertIsNone(cost_bounds(self.summary, self.buy, 1, (9_900, 10_300)))
        self.assertEqual(cost_bounds(self.summary, self.buy, 2, (9_900, 10_300)), (10_125, 10_125))
        self.assertIsNone(cost_bounds(self.summary, self.buy, 3))
        self.assertEqual(cost_bounds(self.summary, self.buy, 5), (-9_875, -9_875))
        self.assertEqual(cost_bounds(self.summary, self.buy, 6), (-9_875, -9_875))

    def test_explicit_stress_bounds_reverse_for_sell(self):
        band = (9_900, 10_400)
        self.assertEqual(cost_bounds(self.summary, self.buy, 4, band), (-29_875, 20_125))
        self.assertEqual(cost_bounds(self.summary, self.sell, 4, band), (-19_875, 30_125))
        self.assertEqual(cost_bounds(self.summary, self.buy, 3, (10_110, 10_120)), (-1_875, -875))

    def test_two_distinct_histories_share_observation_and_flip_sign(self):
        result = demo()
        paths = result["witnesses"]
        self.assertEqual(paths[0]["prices_cents"][0], paths[1]["prices_cents"][0])
        self.assertEqual(paths[0]["prices_cents"][-1], paths[1]["prices_cents"][-1])
        self.assertEqual([p["cost_cents"] for p in paths], [10_125, -4_875])
        self.assertEqual(result["stress_cost_bounds_cents"], (-4_875, 10_125))
        self.assertIsNone(result["cost_bounds_without_assumption_cents"])

    def test_reject_invalid_domain(self):
        for candidate in [(2, 2, 10, 10), (3, 2, 10, 10), (False, 3, 10, 10), (2, 3, 0, 10)]:
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                BenchmarkSummary(*candidate)
        for candidate in [(0, 100, 0), (1, 0, 0), (1, 100, -1), (True, 100, 0), (1, 100.0, 0)]:
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                FixedExecution(*candidate)
        for band in [(11, 10), (False, 10), [2, 3], (0, 10), (1,), ("1", 2)]:
            with self.subTest(band=band), self.assertRaises(ValueError):
                cost_bounds(self.summary, self.buy, 3, band)
        with self.assertRaises(ValueError):
            cost_bounds(self.summary, self.buy, True)

    def test_exhaustively_check_small_integer_domain(self):
        for lo, hi, quantity, fill, fee in itertools.product(
            range(1, 5), range(1, 5), (-3, -1, 1, 3), range(1, 5), range(3)
        ):
            if lo > hi:
                continue
            with self.subTest(lo=lo, hi=hi, quantity=quantity, fill=fill, fee=fee):
                costs = {quantity * fill + fee - quantity * p for p in range(lo, hi + 1)}
                order = FixedExecution(quantity, fill, fee)
                self.assertEqual(cost_bounds(self.summary, order, 3, (lo, hi)), (min(costs), max(costs)))


if __name__ == "__main__":
    unittest.main()
