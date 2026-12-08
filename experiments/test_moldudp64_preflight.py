import unittest
from itertools import permutations
from struct import pack
from unittest.mock import patch

from moldudp64_preflight import Datagram, inspect_window, parse_datagram
from test_utdf_trade_payload import A, B, correction, short
from utdf_trade_payload import decode_trade_payload

SESSION = b"20260921A "


def packet(first, *bodies, count=None, session=SESSION):
    return pack(">10sQH", session, first, len(bodies) if count is None else count) + b"".join(
        pack(">H", len(body)) + body for body in bodies
    )


class FramingTests(unittest.TestCase):
    def test_literal_wire_fixture_preserves_64_bit_sequences_and_empty_blocks(self):
        # Independent bytes: session, first = 2**53+1, two blocks (abc and empty).
        wire = bytes.fromhex("32303236303932314120 0020000000000001 0002 0003 616263 0000")
        parsed = parse_datagram(wire)
        self.assertEqual((parsed.session, parsed.first, parsed.kind, parsed.bodies),
                         (SESSION, 2**53 + 1, "data", (b"abc", b"")))

    def test_controls_carry_next_sequence_without_contributing_messages(self):
        for count, kind in ((0, "heartbeat"), (65535, "end")):
            with self.subTest(kind=kind):
                p = parse_datagram(packet(190, count=count))
                self.assertEqual((p.first, p.kind, p.bodies), (190, kind, ()))

    def test_reject_every_truncated_prefix_and_any_trailing_data(self):
        wire = packet(20, b"abc", b"def")
        for bad in [wire[:i] for i in range(len(wire))] + [
                wire + b"x", packet(20) + b"x", packet(20, count=65535) + b"x",
                packet(2**64 - 1, b"x", b"y"), b"x" * 65528]:
            with self.subTest(length=len(bad)), self.assertRaises(ValueError):
                parse_datagram(bad)

    def test_largest_sequence_for_one_block_does_not_wrap(self):
        self.assertEqual(parse_datagram(packet(2**64 - 1, b"x")).first, 2**64 - 1)


class WindowTests(unittest.TestCase):
    def inspect(self, records, *, cutoff, start=10, stop=14):
        return inspect_window(records, session=SESSION, start=start,
                              stop=stop, through_ordinal=cutoff)

    def test_late_recovery_cannot_fill_an_earlier_receive_cut(self):
        records = (
            Datagram(4, packet(10, b"original")),
            Datagram(5, packet(12, b"third")),
            Datagram(6, packet(14, count=0)),
            Datagram(9, packet(11, b"late recovery", b"third", b"last")),
        )
        early = self.inspect(records, cutoff=6)
        late = self.inspect(records, cutoff=9)
        self.assertEqual(early, self.inspect(records[:3], cutoff=6))
        self.assertEqual(early.missing, ((11, 12), (13, 14)))
        self.assertEqual(early.advertised_next, 14)
        self.assertFalse(early.complete)
        self.assertTrue(late.complete)
        self.assertEqual(late.duplicates, 1)
        self.assertEqual([(m.sequence, m.ordinal, m.offset) for m in late.messages],
                         [(10, 4, 0), (11, 9, 0), (12, 5, 0), (13, 9, 2)])

    def test_each_cut_matches_independent_set_oracle_under_all_arrival_orders(self):
        for order in permutations(((10, b"a"), (11, b"b"), (13, b"d"), (10, b"a"))):
            records = tuple(Datagram(i, packet(seq, body)) for i, (seq, body) in enumerate(order))
            for cutoff in range(4):
                with self.subTest(order=order, cutoff=cutoff):
                    result = self.inspect(records, cutoff=cutoff)
                    prefix = order[:cutoff + 1]
                    expected = {seq for seq, _ in prefix}
                    self.assertEqual({m.sequence for m in result.messages}, expected)
                    self.assertEqual({x for a, b in result.missing for x in range(a, b)},
                                     set(range(10, 14)) - expected)
                    self.assertEqual(result.duplicates, len(prefix) - len(expected))
                    for m in result.messages:
                        self.assertEqual(m.ordinal, next(i for i, (n, _) in enumerate(prefix)
                                                         if n == m.sequence))

    def test_conflict_checks_full_wire_bytes_not_equivalent_trade_projections(self):
        first = short()
        differing = first[:-1] + b"X"
        self.assertEqual(decode_trade_payload(first), decode_trade_payload(differing))
        records = (Datagram(1, packet(10, first)), Datagram(2, packet(10, differing)))
        self.assertTrue(self.inspect(records, cutoff=1, stop=11).complete)
        with self.assertRaisesRegex(ValueError, "conflicting bytes.*10"):
            self.inspect(records, cutoff=2, stop=11)

    def test_transport_framing_can_feed_existing_trade_decoder(self):
        result = self.inspect((Datagram(2, packet(10, short(), b"admin", correction())),),
                              cutoff=2, stop=13)
        self.assertTrue(result.complete)
        self.assertEqual([(m.sequence, decode_trade_payload(m.body).message_id)
                          for m in result.messages if m.body[1:3] in (b"TM", b"TP")],
                         [(10, A), (12, B)])

    def test_wrong_session_ordinal_regression_and_out_of_scope_end_are_rejected(self):
        for records, pattern in [
            ((Datagram(1, packet(10, b"x", session=b"OTHERSESS ")),), "session"),
            ((Datagram(1, packet(10, b"x")), Datagram(1, packet(11, b"y"))), "ordinal"),
            ((Datagram(1, packet(13, count=65535)),), "bounded window"),
            ((Datagram(1, packet(15, b"x")), Datagram(2, packet(14, count=65535))), "end"),
            ((Datagram(1, packet(15)), Datagram(2, packet(14, count=65535))), "end"),
            ((Datagram(1, packet(14, count=65535)), Datagram(2, packet(15, count=65535))), "end"),
        ]:
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, pattern):
                self.inspect(records, cutoff=2)

    def test_end_allows_recovery_below_announced_next(self):
        records = (Datagram(1, packet(11, count=65535)), Datagram(2, packet(10, b"recovery")))
        self.assertEqual(self.inspect(records, cutoff=1, stop=11).end_next, 11)
        self.assertFalse(self.inspect(records, cutoff=1, stop=11).complete)
        self.assertTrue(self.inspect(records, cutoff=2, stop=11).complete)

    def test_empty_observation_is_missing_and_future_payload_not_inspected(self):
        result = self.inspect((Datagram(2, b"malformed"),), cutoff=1)
        self.assertEqual(result.missing, ((10, 14),))
        self.assertIsNone(result.advertised_next)
        self.assertFalse(result.complete)

    def test_budget_applies_to_duplicate_ingestion_and_not_future_payloads(self):
        records = tuple(Datagram(i, packet(10, b"a")) for i in range(3))
        with patch("moldudp64_preflight._MAX_INSPECTED_BYTES", 2 * len(records[0].udp_payload)):
            self.assertTrue(self.inspect(records, cutoff=1, stop=11).complete)
            with self.assertRaisesRegex(ValueError, "capture byte budget"):
                self.inspect(records, cutoff=2, stop=11)
        with patch("moldudp64_preflight._MAX_RECORDS", 2):
            with self.assertRaisesRegex(ValueError, "capture record budget"):
                self.inspect(records, cutoff=1, stop=11)

    def test_budget_bounded_capture_and_window(self):
        with self.assertRaisesRegex(ValueError, "bounded window"):
            self.inspect((), cutoff=0, start=0, stop=10001)
        with self.assertRaisesRegex(ValueError, "payload budget"):
            inspect_window(
                (Datagram(0, packet(10, b"xxxx")),), session=SESSION, start=10, stop=11,
                through_ordinal=0, max_retained_bytes=3)


if __name__ == "__main__":
    unittest.main()
