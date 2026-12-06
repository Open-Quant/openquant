import unittest
from decimal import Decimal, localcontext
from struct import pack

from trade_revision_replay import replay_until
from utdf_trade_payload import decode_trade_payload

A = 2**53 + 7
B = A + 1


def header(kind: bytes, *, origin: bytes = b"D", submarket: bytes = b"Q") -> bytes:
    finra_ns = 70 if origin == b"D" else 0
    return pack(">c2sccQQQQ", b"1", kind, origin, submarket, 90, 80, 6, finra_ns)


def short() -> bytes:
    return header(b"TM") + pack(">5sQHQ", b"TEST ", A, 65535, 125000) + b" " * 7


def long() -> bytes:
    return header(b"TN", origin=b"Q", submarket=b" ") + pack(">11sQQQ", b"LONGSYMBOL ", A, 10000001, 250000) + b" " * 9


def correction() -> bytes:
    return (header(b"TP") + pack(">11sQQQ", b"TEST       ", A, 655350000, 125000)
            + b" " * 7 + pack(">QQQ", B, 20000125, 750000) + b" " * 73)


def cancel() -> bytes:
    return (header(b"TO") + pack(">11scQQQ", b"TEST       ", b"C", B, 20000125, 750000)
            + b" " * 73)


class UtdfPayloadTests(unittest.TestCase):
    def test_original_layouts_fixed_point_at_low_decimal_precision(self):
        with localcontext() as context:
            context.prec = 2
            parsed = [decode_trade_payload(buf) for buf in (short(), long())]
        self.assertEqual([(x.symbol, x.message_id, x.amounts.price, x.amounts.size)
                          for x in parsed],
                         [("TEST", A, Decimal("655.35"), Decimal(".125")),
                          ("LONGSYMBOL", A, Decimal("10.000001"), Decimal(".25"))])
        self.assertEqual((parsed[0].sip_ns, parsed[0].participant_ns, parsed[0].finra_ns,
                          parsed[0].participant_token, parsed[0].submarket), (90, 80, 70, 6, "Q"))
        self.assertEqual((parsed[1].origin, parsed[1].submarket, parsed[1].finra_ns), ("Q", " ", 0))

    def test_exact_receiver_cuts_with_replacement_and_cancel(self):
        t, c, x = [decode_trade_payload(b) for b in (short(), correction(), cancel())]
        self.assertEqual(c.predecessor_amounts, t.amounts)
        self.assertEqual(x.predecessor_amounts, c.amounts)
        self.assertEqual(x.cancellation_type, "C")
        self.assertIsNone(x.message_id)
        messages = [p.to_replay(session="2026-09-21", received_at=(110, i),
                                 trade_event_ns=75 if i < 2 else None)
                    for i, p in enumerate((t, c, x))]
        self.assertEqual(replay_until(reversed(messages), (110, 0)).trades[0][1].message_id, A)
        self.assertEqual(replay_until(messages, (110, 1)).trades[0][1].message_id, B)
        self.assertEqual(replay_until(messages, (110, 1)).trades[0][1].trade.event_ns, 75)
        self.assertEqual(replay_until(messages, (110, 2)).trades, ())

    def test_session_and_submarket_do_not_alias(self):
        t = decode_trade_payload(short()).to_replay(session="a", received_at=(1, 0), trade_event_ns=3)
        for session, buf in (("b", correction()), ("a", correction()[:4] + b"N" + correction()[5:])):
            with self.subTest(session=session, submarket=buf[4:5]):
                c = decode_trade_payload(buf).to_replay(session=session, received_at=(2, 0), trade_event_ns=3)
                self.assertEqual(replay_until((t, c), (2, 0)).rejected[0].reason, "unknown predecessor")

    def test_protocol_version_is_ascii_digit_not_numeric_byte(self):
        buf = short()
        self.assertEqual(buf[:3].hex(), "31544d")
        with self.assertRaises(ValueError):
            decode_trade_payload(b"\x01" + buf[1:])
        self.assertEqual(decode_trade_payload(buf).wire_type, "TM")

    def test_reject_wrong_type_version_and_any_inexact_length(self):
        for buf in (short(), long(), correction(), cancel()):
            for bad in (buf[:-1], buf + b" ", b"2" + buf[1:], b"\x01" + buf[1:], b"1TQ" + buf[3:],
                        buf[:37] + b"\x00" + buf[38:]):
                with self.subTest(prefix=bad[:3], length=len(bad)), self.assertRaises(ValueError):
                    decode_trade_payload(bad)

    def test_error_is_preserved_and_unknown_cancel_code_is_rejected(self):
        buf = cancel()
        error = decode_trade_payload(buf[:48] + b"E" + buf[49:])
        self.assertEqual((error.kind, error.cancellation_type), ("cancel", "E"))
        with self.assertRaises(ValueError):
            decode_trade_payload(buf[:48] + b" " + buf[49:])

    def test_replay_needs_explicit_event_time(self):
        for buf, timestamp in ((short(), None), (cancel(), 3)):
            with self.subTest(timestamp=timestamp), self.assertRaises(ValueError):
                decode_trade_payload(buf).to_replay(session="a", received_at=(7, 0),
                                                     trade_event_ns=timestamp)


if __name__ == "__main__":
    unittest.main()
