# Raw trade identity and tied event times (research spike)

Not a change to the public OHLCV contract. Existing OHLCV cleaning deliberately keeps one row per symbol and microsecond, and existing bar wrappers explicitly use that cleaner. A raw execution tape requires a separate adapter and entry point, with preserved identity, ordering, units, and diagnostics.

## Independently reproducible observation

Use the official [Binance spot trade schema](https://github.com/binance/binance-public-data#trades) and the public [BTCUSDT trades ZIP](https://data.binance.vision/data/spot/daily/trades/BTCUSDT/BTCUSDT-trades-2025-01-01.zip) with its [checksum](https://data.binance.vision/data/spot/daily/trades/BTCUSDT/BTCUSDT-trades-2025-01-01.zip.CHECKSUM). Observed downloadable ZIP SHA-256: `088c0401c491b235bf33ef5884633b2f080c9ba6afb8231f11fd71cea6e2d93c`. No market data bytes are included in this patch.

```bash
python3 experiments/trade_tape_tie_reference.py /path/to/BTCUSDT-trades-2025-01-01.zip
python3 -m unittest discover -s experiments -p 'test_trade_tape_tie_reference.py' -v
```

Two distinct trades at zero-based positions 1 and 2 share a microsecond. Exact arithmetic for those two rows in isolation gives a closed two-tick bar: volume 0.00366000 BTC and notional 342.48816000 USDT (not USD). Timestamp-key collapse leaves one row, insufficient to close a two-tick bar. In the first 10,000 source rows, all IDs were distinct but only 2,862 timestamps were distinct, reducing the count from 5,000 to 1,431 closed two-tick bars and deleting 51.67455000 BTC of raw volume under a last-per-timestamp rule. This is one archive prefix, not a generalized incidence claim, a venue ordering proof, or a trading performance result.

## Contract and gates

- Distinguish exact source row replay from coincident timestamps and identical economic fields. The spike scopes identity by venue, market, instrument, and native ID, and fails closed on conflicting payloads or positions. Its one-archive identity contract does not resolve dataset revisions, overlapping shards, correction/cancel semantics or legitimate ID resets.
- Keep immutable source coordinates distinct from event time. This batch reference explicitly uses event time with archive position as deterministic tie breaker. Preserve capture/arrival ordering for causal or as-of replay; never re-sort unavailable events into earlier cuts. [Tardis documents](https://docs.tardis.dev/downloadable-csv-files/overview) its capture-order guarantee; no such exchange execution-order claim is inferred for Binance from the observed file.
- Keep base quantity and quote notional units explicit. Multiply with Decimal for an oracle; implementation should use scaled integers with overflow checks or demonstrate parity with a stated tolerance. Derivatives need contract specifications and cannot inherit spot qty × price blindly.
- A bar ordinal within a scoped immutable bar series prevents key collisions when multiple bars end at the same timestamp. Separate late-event/gap/finalization policy is required for streaming. Do not expose these ordinals as immutable cross-version IDs.
- Release gate: round-trip source-coordinate identity; reject payload conflicts and ambiguous source order; adapter preserves two real same-time executions; preserve existing OHLCV duplicate behavior; verify reversed arrival, exact replay, more-than-one bar per timestamp, chunk boundary and incomplete tail; stage tick bars first, then separately specify volume/dollar bar and streaming behavior. Do not claim exact market reconstruction if original ordering evidence is unavailable.

## Revision isolation and transaction-cost diagnostics (Dec 3)

The companion stdlib experiment adds a logical namespace (venue, market, symbol, feed family), an exact signed-int64-range Spot ID, and a pinned archive receipt. The digest tags one byte snapshot, not the logical trade. The loader rejects a wrong snapshot, stages a chunk atomically, and separates replay, distinct-time collisions and changed payloads. Archive replacement is adjudicated separately: compare imported observed keys as added, absent, changed and relocated, without applying inferred cancels/corrections to the previous snapshot. Position-only reorder is observable even when the event payload is unchanged. This matters because tied rows can reverse a bar's open and close while volume and notional stay unchanged. Preserve both source and event clocks in a real adapter; the current batch order is not causality. Import metadata in production must add measured retrieval/observation time and parser version; a declared digest in this prototype is not independently authenticated.

The exact Fraction totals are insulated from ambient Decimal precision. The synthetic VWAP diagnostic fixes a window, fills and size, changes only deduplication, and produces positive, negative and zero benchmark bias. It measures reference-price sensitivity, not realized costs, returns or execution quality. [Paleologo's publisher overview](https://www.wiley-vch.de/en/areas-interest/finance-economics-law/the-elements-of-quantitative-investing-978-1-394-26545-9) motivates keeping execution and post-trade evidence explicit; this test does not rely on or reproduce any book method.

[Binance Spot REST](https://developers.binance.com/en/docs/catalog/core-trading-spot-trading/api/rest-api/market) takes a symbol with raw trade IDs; do not assume IDs are globally unique, gap-free, or interchangeable with aggregate IDs. [Archive updates](https://github.com/binance/binance-public-data#updates) allow replacement. The checksum does not prove completeness, row-level correction order, or historical first availability. Follow the [Binance Vision dataset terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md#binance-vision-dataset-terms) independently of the importer code license; no exchange data is distributed in this patch. Production instrument aliases, across-shard evidence, URL/receipt canonicalization, durable writes, exact native parity, streaming and caps for untrusted inputs are out of scope.

Next promotion gate: compare a candidate hash-based adapter with a correctness-equivalent exact stable-sort baseline across held-out dates/instruments, tie-density buckets, injected replay/conflicts, and a million-row case. Require zero distinct-trade loss/double counts, all injected conflicts detected, and unchanged legacy OHLCV outputs. Compare p50/p95 parse-to-bars time and peak RSS only after matching outputs; require at least 20% improvement at 1M rows with no more than 10% regression in the no-tie case before a speed claim. Timestamp-dedupe is a negative control, not a speed baseline with equivalent semantics.

A bounded runnable precursor is `python experiments/trade_snapshot_bench.py --rows 12000 --reps 5`. It compares exact results against an independent scaled-integer, sort/group implementation for no time ties, 20-way and 150-way ties and up to 50% extra retry rows. All matched, with both injected conflict types rejected. This microbenchmark includes candidate digest/validation and uses an intentionally leaner integer reference; it is diagnostic, not an apples-to-apples production benchmark. The straightforward Decimal/Fraction candidate was slower, so use it as an exact oracle and prioritize scaled integers before promising speed. No exchange data, hosted or statistical performance claims.

## Byte-verified archive and coverage receipt (Dec 4)

`trade_archive_import.py` is a local, bounded stdlib adapter for the documented
post-2024 Binance Spot **raw** trade wire shape. It never opens a URL. Supply a
trusted out-of-band manifest with the exact archive SHA-256 and member name,
declared count, logical archive/symbol, and half-open microsecond interval.
The adapter copies the input once into a bounded temporary file, checks the
outer hash, and parses that same copy. It rejects wrong or multiple ZIP members,
unexpected row shape, duplicate native IDs, records outside the interval, count
mismatch, and exceeded archive/payload/line/row budgets. A malformed or partial
import yields no published in-memory result. The verified result is an immutable
ordered projection; sorting by archive position only resolves event-time ties,
not exchange causality.

A range agreement means every imported row was inside the manifest range, not
that every real market trade was captured, or that the manifest was accurate.
Do not infer coverage from observed min/max timestamps, gap-free IDs, self-issued
hashes, or equal file names. There is no continuous streaming or on-disk atomic
publication claim. In-memory staging scales with the explicitly bounded rows.
Do not use this narrow parser for futures, aggregate trades, or pre-2025 Spot.

`compare_verified` carries both exact manifests, requires comparable declared
namespace/archive/time coverage, and reports observed additions, absences,
projected payload changes, and relocations. A separate wire-row hash comparison
can flag changes to ignored fields or formatting, not just economic changes.
An absent row is not a cancel, and a changed row is not an authenticated
revision event.

```bash
python -m unittest discover -s experiments -p 'test_trade*.py' -v
python experiments/trade_archive_probe.py
```

Before promotion, predefine receipt trust and observations (who supplied counts,
when seen, and parser version), resolve any data-license and native API
constraints, and re-run both archive and in-memory benchmarks with matched
verification work. No exchange bytes are bundled.
