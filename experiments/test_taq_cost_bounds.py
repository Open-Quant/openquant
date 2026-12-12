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



class RelativeCostBoundsTests(unittest.TestCase):
    def setUp(self):
        from taq_cost_bounds import BenchmarkRef, BenchmarkScenario

        self.a = BenchmarkRef("archive-1", "print-1", 3)
        self.b = BenchmarkRef("archive-1", "print-2", 3)
        self.summary = BenchmarkSummary(2, 5, 10_000, 10_200)
        self.band = BenchmarkScenario(self.summary, (9_800, 10_200))

    def test_shared_benchmark_cancels_and_relative_fee_can_be_negative(self):
        from taq_cost_bounds import relative_cost_bounds

        new = ((self.a, FixedExecution(100, 10_001, 100)),)
        old = ((self.a, FixedExecution(100, 10_001, 110)),)
        no_band = {self.a: type(self.band)(self.summary)}
        self.assertEqual(relative_cost_bounds(new, old, no_band).interval_cents, (-10, -10))
        self.assertEqual(relative_cost_bounds(old, new, no_band).interval_cents, (10, 10))
        self.assertEqual(relative_cost_bounds(new, new, no_band).interval_cents, (0, 0))

    def test_same_endpoints_with_different_identity_do_not_cancel(self):
        from taq_cost_bounds import BenchmarkRef, relative_cost_bounds

        new = ((self.a, FixedExecution(100, 10_100, 0)),)
        old_fill = FixedExecution(60, 10_000, 0)
        self.assertEqual(
            relative_cost_bounds(new, ((self.a, old_fill),), {self.a: self.band}).interval_cents,
            (2_000, 18_000),
        )
        for other in (
            self.b,
            BenchmarkRef("archive-2", "print-1", 3),
            BenchmarkRef("archive-1", "print-1", 4),
        ):
            with self.subTest(other=other):
                self.assertEqual(
                    relative_cost_bounds(new, ((other, old_fill),), {
                        self.a: self.band, other: self.band,
                    }).interval_cents,
                    (-22_000, 42_000),
                )

    def test_missing_benchmark_distinguished_from_unbounded_existing_price(self):
        from taq_cost_bounds import BenchmarkRef, relative_cost_bounds

        early = BenchmarkRef("archive-1", "print-1", 1)
        scenario = type(self.band)(self.summary)
        fill = FixedExecution(10, 10_000, 0)
        self.assertEqual(
            relative_cost_bounds(((self.a, fill),), (), {self.a: scenario}).status,
            "missing_stress_band",
        )
        self.assertEqual(
            relative_cost_bounds(((early, fill),), ((early, fill),), {early: scenario}).status,
            "no_benchmark",
        )

    def test_empty_side_is_zero_but_both_empty_and_missing_domains_rejected(self):
        from taq_cost_bounds import joint_cost_bounds, relative_cost_bounds

        new = ((self.a, FixedExecution(1, 10_001, 0)),)
        self.assertEqual(
            relative_cost_bounds(new, (), {self.a: self.band}),
            joint_cost_bounds(new, {self.a: self.band}),
        )
        with self.assertRaisesRegex(ValueError, "at least one execution"):
            relative_cost_bounds((), (), {})
        with self.assertRaisesRegex(ValueError, "scenario missing"):
            relative_cost_bounds(new, new, {})

    def test_matches_integer_oracle_for_generators_and_overlapping_batches(self):
        from taq_cost_bounds import relative_cost_bounds

        x, y = range(10_000, 10_004), range(10_002, 10_007)
        evidence = {
            self.a: type(self.band)(self.summary, (min(x), max(x))),
            self.b: type(self.band)(self.summary, (min(y), max(y))),
        }
        for q, r, s, t in itertools.product((-7, -1, 1, 7), repeat=4):
            new = ((self.a, FixedExecution(q, 10_002, 1)),
                   (self.b, FixedExecution(r, 10_008, 5)))
            old = ((self.a, FixedExecution(s, 10_005, 8)),
                   (self.b, FixedExecution(t, 10_003, 2)))
            oracle = [
                (q * (10_002 - a) + 1 + r * (10_008 - b) + 5)
                - (s * (10_005 - a) + 8 + t * (10_003 - b) + 2)
                for a, b in itertools.product(x, y)
            ]
            lo, hi = min(oracle), max(oracle)
            self.assertEqual(
                relative_cost_bounds(iter(new), iter(old), evidence).interval_cents,
                (lo, hi),
            )
            self.assertEqual(
                relative_cost_bounds(reversed(old), reversed(new), evidence).interval_cents,
                (-hi, -lo),
            )



class TwoCutBoundsTests(unittest.TestCase):
    def setUp(self):
        from taq_cost_bounds import (
            BenchmarkRef, BenchmarkScenario, TwoCutMoveCap, two_cut_relative_cost_bounds,
        )

        self.first = BenchmarkRef("synthetic-src", "print", 2)
        self.second = BenchmarkRef("synthetic-src", "print", 3)
        self.summary = BenchmarkSummary(1, 5, 100, 140)
        self.scenario = BenchmarkScenario
        self.cap = TwoCutMoveCap
        self.bounds = two_cut_relative_cost_bounds

    def test_cap_changes_sign_identification_without_inferred_coupling(self):
        from taq_cost_bounds import relative_cost_bounds

        summary = BenchmarkSummary(1, 5, 10_000, 10_200)
        scenario = self.scenario(summary, (10_000, 10_150))
        evidence = {self.first: scenario, self.second: scenario}
        new = ((self.first, FixedExecution(100, 10_100, 125)),)
        old = ((self.second, FixedExecution(100, 10_120, 150)),)
        self.assertEqual(relative_cost_bounds(new, old, evidence).interval_cents, (-17_025, 12_975))
        for distance, expected in [(20, (-4_025, -25)), (21, (-4_125, 75))]:
            with self.subTest(distance=distance):
                actual = self.bounds(new, old, evidence, self.cap(self.first, self.second, distance))
                self.assertEqual(actual.status, "bounded")
                self.assertEqual(actual.interval_cents, expected)
                for value, pair in zip(expected, (actual.lower_witness, actual.upper_witness), strict=True):
                    self.assertIsNotNone(pair)
                    x, y = pair
                    self.assertTrue(all(10_000 <= z <= 10_150 for z in pair))
                    self.assertLessEqual(abs(x - y), distance)
                    self.assertEqual(new[0][1].cost(x) - old[0][1].cost(y), value)

    def test_touching_strip_returns_exact_witness_and_empty_strip_is_not_a_bound(self):
        evidence = {
            self.first: self.scenario(self.summary, (100, 110)),
            self.second: self.scenario(self.summary, (130, 140)),
        }
        buy = FixedExecution(1, 117, 0)
        sell = FixedExecution(-1, 117, 0)
        new = ((self.first, buy),)
        old = ((self.second, sell),)
        result = self.bounds(new, old, evidence, self.cap(self.first, self.second, 20))
        self.assertEqual(result.status, "bounded")
        self.assertEqual(result.interval_cents, (-6, -6))
        self.assertEqual((result.lower_witness, result.upper_witness), ((110, 130), (110, 130)))
        result = self.bounds(new, old, evidence, self.cap(self.first, self.second, 19))
        self.assertEqual(result.status, "infeasible_move_cap")
        self.assertIsNone(result.interval_cents)
        self.assertIsNone(result.lower_witness)
        self.assertIsNone(result.upper_witness)
        # A flat objective cannot turn a contradictory scenario into a match.
        flat = (*new, *old)
        self.assertEqual(
            self.bounds(flat, flat, evidence, self.cap(self.first, self.second, 19)).status,
            "infeasible_move_cap",
        )

    def test_zero_cap_and_known_endpoint_have_stated_domains_only(self):
        from taq_cost_bounds import BenchmarkRef

        start = BenchmarkRef("synthetic-src", "print", 1)
        scenario = self.scenario(self.summary, (100, 105))
        new = ((start, FixedExecution(2, 120, 3)),)
        old = ((self.second, FixedExecution(2, 130, 4)),)
        result = self.bounds(new, old, {start: scenario, self.second: scenario},
                             self.cap(start, self.second, 0))
        self.assertEqual(result.interval_cents, (-21, -21))
        self.assertEqual((result.lower_witness, result.upper_witness), ((100, 100), (100, 100)))
        # No assumption about the first-to-final move is implied by the queried pair.
        terminal = BenchmarkRef("synthetic-src", "print", 5)
        self.assertEqual(
            self.bounds(new, ((terminal, old[0][1]),), {start: scenario, terminal: scenario},
                        self.cap(start, terminal, 39)).status,
            "infeasible_move_cap",
        )

    def test_scope_errors_and_missing_domains_do_not_drop_a_third_reference(self):
        from taq_cost_bounds import BenchmarkRef

        fill = FixedExecution(1, 120, 0)
        new, old = ((self.first, fill),), ((self.second, fill),)
        for first, second, distance in [
            (self.first, self.first, 1), (self.second, self.first, 1),
            (self.first, BenchmarkRef("foreign", "print", 3), 1),
            (self.first, BenchmarkRef("synthetic-src", "different", 3), 1),
            (self.first, self.second, -1), (self.first, self.second, True),
        ]:
            with self.subTest(first=first, second=second, distance=distance), self.assertRaises(ValueError):
                self.cap(first, second, distance)
        cap = self.cap(self.first, self.second, 1)
        scenario = self.scenario(self.summary, (100, 105))
        evidence = {self.first: scenario, self.second: scenario}
        with self.assertRaisesRegex(ValueError, "exactly the cap"):
            self.bounds(new, (), evidence, cap)
        third = BenchmarkRef("synthetic-src", "print", 4)
        with self.assertRaisesRegex(ValueError, "exactly the cap"):
            self.bounds((*new, (third, fill)), old, {**evidence, third: scenario}, cap)
        with self.assertRaisesRegex(ValueError, "scenario missing"):
            self.bounds(new, old, {self.first: scenario}, cap)
        with self.assertRaisesRegex(ValueError, "same summary"):
            self.bounds(new, old, {
                self.first: scenario, self.second: self.scenario(BenchmarkSummary(1, 5, 101, 140)),
            }, cap)

    def test_no_benchmark_and_no_finite_stress_band_remain_distinct(self):
        from taq_cost_bounds import BenchmarkRef

        unavailable = BenchmarkRef("synthetic-src", "print", 0)
        fill = FixedExecution(1, 120, 0)
        scenario = self.scenario(self.summary)
        for first, status in ((unavailable, "no_benchmark"), (self.first, "missing_stress_band")):
            with self.subTest(first=first):
                result = self.bounds(
                    ((first, fill),), ((self.second, fill),),
                    {first: scenario, self.second: scenario}, self.cap(first, self.second, 3),
                )
                self.assertEqual(result.status, status)
                self.assertIsNone(result.interval_cents)
                self.assertIsNone(result.lower_witness)
                self.assertIsNone(result.upper_witness)

    def test_vertex_answer_matches_direct_integer_price_pairs(self):
        domains = ((1, 1), (1, 4), (2, 5), (4, 6), (6, 6))
        for a, b, distance, q, r in itertools.product(domains, domains, range(7),
                                                       (-3, -1, 1, 3), (-3, -1, 1, 3)):
            evidence = {self.first: self.scenario(self.summary, a),
                        self.second: self.scenario(self.summary, b)}
            first_fill, second_fill = FixedExecution(q, 5, 7), FixedExecution(r, 2, 11)
            new, old = ((self.first, first_fill),), ((self.second, second_fill),)
            values = {
                (x, y): q * (5 - x) + 7 - r * (2 - y) - 11
                for x, y in itertools.product(range(a[0], a[1] + 1), range(b[0], b[1] + 1))
                if abs(x - y) <= distance
            }
            result = self.bounds(iter(new), iter(old), evidence, self.cap(self.first, self.second, distance))
            if not values:
                self.assertEqual((result.status, result.interval_cents), ("infeasible_move_cap", None))
                continue
            self.assertEqual(result.status, "bounded")
            self.assertEqual(result.interval_cents, (min(values.values()), max(values.values())))
            self.assertEqual(values[result.lower_witness], result.interval_cents[0])
            self.assertEqual(values[result.upper_witness], result.interval_cents[1])


if __name__ == "__main__":
    unittest.main()
