"""Synthetic archive byte-binding and completeness controls; no exchange data."""
import hashlib
from decimal import Decimal
from fractions import Fraction
from io import BytesIO
from unittest import TestCase
from zipfile import ZIP_DEFLATED, ZipFile

from trade_archive_import import ArchiveSpec, Limits, load_verified_archive
from trade_snapshot_replay import Snapshot, exact_tick_bars

T = 1_735_689_600_000_000
NS = ("binance", "spot", "TESTUSD", "trades")
MEMBER = "synthetic.csv"


def row(i, t=T, price="100.25"):
    return f"{i},{price},0.5,50.125,{t},true,false\n".encode()


def archive(payload, name=MEMBER, extra=None):
    out = BytesIO()
    with ZipFile(out, "w", compression=ZIP_DEFLATED) as z:
        z.writestr(name, payload)
        if extra:
            z.writestr(*extra)
    return out.getvalue()


def spec(data, count=2, member=MEMBER):
    return ArchiveSpec(Snapshot("2025-01-01", hashlib.sha256(data).hexdigest(), NS),
                       member, count, T, T + 2)


class VerifiedArchiveTests(TestCase):
    def test_verified_ties_retain_distinct_exact_ids_and_bar_totals(self):
        data = archive(row(2**53+1) + row(2**53+2, price="100.75"))
        result = load_verified_archive(BytesIO(data), spec(data))
        self.assertEqual([r.id for r in result.ordered()], [2**53+1, 2**53+2])
        self.assertEqual(result.payload_bytes, len(row(2**53+1) + row(2**53+2, price="100.75")))
        self.assertEqual(exact_tick_bars(result, 2), [
            (0, T, T, Decimal("100.25"), Decimal("100.75"), Decimal("100.25"),
             Decimal("100.75"), Fraction(1), Fraction(201, 2), 2),
        ])

    def test_valid_replacement_bytes_are_not_the_pinned_source(self):
        expected = archive(row(1)+row(2))
        changed = archive(row(1)+row(2, price="102"))
        self.assertRaisesRegex(ValueError, "archive digest", load_verified_archive,
                               BytesIO(changed), spec(expected))

    def test_hash_matched_archive_can_still_lack_declared_rows(self):
        data = archive(row(1))
        self.assertRaisesRegex(ValueError, "row count", load_verified_archive,
                               BytesIO(data), spec(data))

    def test_hash_matched_out_of_window_event_is_rejected(self):
        data = archive(row(1)+row(2, t=T+2))
        self.assertRaisesRegex(ValueError, "event window", load_verified_archive,
                               BytesIO(data), spec(data))

    def test_wrong_or_extra_member_is_rejected(self):
        for data in (archive(row(1)+row(2), "other.csv"),
                     archive(row(1)+row(2), extra=("other.csv", b"extra"))):
            with self.subTest():
                self.assertRaisesRegex(ValueError, "archive member", load_verified_archive,
                                       BytesIO(data), spec(data))

    def test_budget_guards_refuse_instead_of_returning_a_prefix(self):
        data = archive(row(1)+row(2))
        for limits, match in [
                (Limits(archive_bytes=len(data)-1), "archive byte"),
                (Limits(payload_bytes=len(row(1))), "payload byte"),
                (Limits(line_bytes=20), "line byte"),
                (Limits(rows=1), "row budget")]:
            with self.subTest(match=match):
                self.assertRaisesRegex(ValueError, match, load_verified_archive,
                                       BytesIO(data), spec(data), limits)

    def test_reject_invalid_coordinate_instead_of_dropping_it(self):
        malformed = [row(2).replace(b",true,", b",TRUE,"),
                     row(2, price="1e999999"), row(-2), row(2).replace(b",false", b"")]
        for bad in malformed:
            with self.subTest(bad=bad):
                data = archive(row(1)+bad)
                self.assertRaisesRegex(ValueError, "invalid trade row", load_verified_archive,
                                       BytesIO(data), spec(data))

    def test_duplicate_native_identity_does_not_satisfy_row_claim(self):
        data = archive(row(1)+row(1))
        self.assertRaisesRegex(ValueError, "conflicting trade", load_verified_archive,
                               BytesIO(data), spec(data))

    def test_rejects_same_named_duplicate_members(self):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            data = archive(row(1)+row(2), extra=(MEMBER, row(3)))
        self.assertRaisesRegex(ValueError, "archive member", load_verified_archive,
                               BytesIO(data), spec(data))

    def test_rejects_rehashed_storage_with_stale_member_crc(self):
        out = BytesIO()
        with ZipFile(out, "w") as z:
            z.writestr(MEMBER, row(1)+row(2))
        data = out.getvalue().replace(b"100.25", b"999.25", 1)
        self.assertRaisesRegex(ValueError, "member integrity", load_verified_archive,
                               BytesIO(data), spec(data))

    def test_one_way_short_reads_use_same_verified_bytes(self):
        class OneWay:
            def __init__(self, data):
                self._bytes = BytesIO(data)

            def read(self, size):
                return self._bytes.read(min(3, size))

        data = archive(row(1)+row(2))
        self.assertEqual(len(load_verified_archive(OneWay(data), spec(data)).ordered()), 2)

    def test_verified_diff_separates_absence_revision_and_relocation(self):
        from trade_archive_import import compare_verified
        a = archive(row(1)+row(2)+row(3))
        b = archive(row(2, price="102")+row(1)+row(4))
        old = load_verified_archive(BytesIO(a), spec(a, count=3))
        new = load_verified_archive(BytesIO(b), spec(b, count=3))
        reported = compare_verified(old, new)
        self.assertEqual((reported.before, reported.after), (spec(a, count=3), spec(b, count=3)))
        self.assertEqual(reported.observed.added, {4})
        self.assertEqual(reported.observed.absent, {3})
        self.assertEqual(reported.observed.changed, {2})
        self.assertEqual(reported.observed.relocated, {1, 2})

    def test_verified_diff_rejects_disagreeing_coverage(self):
        from dataclasses import replace

        from trade_archive_import import compare_verified
        a = archive(row(1)+row(2))
        exact = load_verified_archive(BytesIO(a), spec(a))
        wider = load_verified_archive(BytesIO(a), replace(spec(a), end_us=T+20))
        with self.assertRaisesRegex(ValueError, "different declared coverage"):
            compare_verified(exact, wider)

    def test_accepts_title_case_booleans_from_official_spot_table(self):
        data = archive(row(1).replace(b"true,false", b"True,False")+row(2))
        self.assertEqual(len(load_verified_archive(BytesIO(data), spec(data)).ordered()), 2)

    def test_last_row_after_limit_is_not_a_successful_prefix(self):
        data = archive(row(1)+row(2)+row(3))
        self.assertRaisesRegex(ValueError, "row count exceeded", load_verified_archive,
                               BytesIO(data), spec(data))

    def test_nonprojected_source_change_is_visible_separately(self):
        from trade_archive_import import compare_verified
        a = archive(row(1)+row(2))
        b = archive(row(1).replace(b",true,", b",false,")+row(2))
        result = compare_verified(load_verified_archive(BytesIO(a), spec(a)),
                                  load_verified_archive(BytesIO(b), spec(b)))
        self.assertEqual(result.observed.changed, set())
        self.assertEqual(result.wire_changed, {1})
