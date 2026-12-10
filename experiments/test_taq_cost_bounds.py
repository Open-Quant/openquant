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

class JointBoundsTests(unittest.TestCase):
    def setUp(self):
        from taq_cost_bounds import BenchmarkRef, BenchmarkScenario, joint_cost_bounds

        self.ref = BenchmarkRef
        self.scenario = BenchmarkScenario
        self.bounds = joint_cost_bounds
        self.summary = BenchmarkSummary(2, 5, 10_000, 10_200)
        self.buy = FixedExecution(100, 10_100, 125)
        self.sell = FixedExecution(-100, 10_100, 125)

    def test_matched_buy_and_sell_cancel_only_observed_shared_benchmark(self):
        cut = self.ref("synthetic-archive-a", "print-1", 4)
        inputs = ((cut, self.buy), (cut, self.sell))
        for band in (None, (10_000, 10_150)):
            with self.subTest(band=band):
                result = self.bounds(inputs, {cut: self.scenario(self.summary, band)})
                self.assertEqual((result.status, result.interval_cents), ("bounded", (250, 250)))
        pre_event = self.ref("synthetic-archive-a", "print-1", 1)
        result = self.bounds(
            ((pre_event, self.buy), (pre_event, self.sell)),
            {pre_event: self.scenario(self.summary)},
        )
        self.assertEqual((result.status, result.interval_cents), ("no_benchmark", None))

    def test_identity_cut_and_provenance_each_prevent_cancellation(self):
        first = self.ref("synthetic-archive-a", "print-1", 4)
        for second in (
            self.ref("synthetic-archive-b", "print-1", 4),
            self.ref("synthetic-archive-a", "print-2", 4),
            self.ref("synthetic-archive-a", "print-1", 3),
        ):
            with self.subTest(second=second):
                evidence = self.scenario(self.summary, (10_000, 10_150))
                result = self.bounds(((first, self.buy), (second, self.sell)), {first: evidence, second: evidence})
                self.assertEqual((result.status, result.interval_cents), ("bounded", (-14_750, 15_250)))

    def test_missing_scenario_is_rejected_and_no_band_is_distinct(self):
        cut = self.ref("synthetic-archive-a", "print-1", 4)
        with self.assertRaises(ValueError):
            self.bounds(((cut, self.buy),), {})
        result = self.bounds(((cut, self.buy),), {cut: self.scenario(self.summary)})
        self.assertEqual((result.status, result.interval_cents), ("missing_stress_band", None))

    def test_nonzero_net_exposure_matches_cartesian_enumeration(self):
        from itertools import product

        a = self.ref("synthetic-archive-a", "print-1", 4)
        b = self.ref("synthetic-archive-a", "print-2", 4)
        first, second = (10_000, 10_003), (10_001, 10_006)
        evidence = {a: self.scenario(self.summary, first), b: self.scenario(self.summary, second)}
        cases = 0
        for q, r, s in product((-5, -2, 2, 5), repeat=3):
            for p, f in product((10_000, 10_003, 10_006), (0, 3, 17)):
                orders = ((a, FixedExecution(q, p, f)), (a, FixedExecution(r, p + 2, 4)),
                          (b, FixedExecution(s, p + 1, 1)))
                oracle = [
                    q * (p - x) + f + r * (p + 2 - x) + 4 + s * (p + 1 - y) + 1
                    for x, y in product(range(first[0], first[1] + 1), range(second[0], second[1] + 1))
                ]
                result = self.bounds(orders, evidence)
                self.assertEqual((result.status, result.interval_cents), ("bounded", (min(oracle), max(oracle))))
                self.assertEqual(result, self.bounds(tuple(reversed(orders)), evidence))
                cases += 1
        self.assertEqual(cases, 576)

    def test_first_and_final_prices_are_known_without_an_interior_band(self):
        for tick, benchmark in ((2, 10_000), (5, 10_200), (9, 10_200)):
            with self.subTest(tick=tick):
                cut = self.ref("synthetic-archive-a", "print-1", tick)
                result = self.bounds(((cut, self.buy),), {cut: self.scenario(self.summary)})
                self.assertEqual(result.interval_cents, (self.buy.cost(benchmark),) * 2)

    def test_invalid_identity_band_and_empty_batch_are_rejected(self):
        for fields in (("", "x", 2), ("a", "x", True), ("a", "x", -1), ("a", " ", 3)):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                self.ref(*fields)
        for band in ((0, 10_150), (1, False), (2, 1), [2, 3]):
            with self.subTest(band=band), self.assertRaises(ValueError):
                self.scenario(self.summary, band)
        with self.assertRaises(ValueError):
            self.bounds((), {})


if __name__ == "__main__":
    unittest.main()
