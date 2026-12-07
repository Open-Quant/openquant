# Synthetic MoldUDP64 receive-window preflight

```sh
python -m unittest discover -s experiments -p 'test_moldudp64_preflight.py'
```

This is a bridge from a **known, already extracted UDP payload** to the
[UTDF trade-body experiment](UTDF_TRADE_PAYLOAD.md). It reads the big-endian
downstream header, exact session bytes, per-message lengths and implied
64-bit sequences specified by [Nasdaq MoldUDP64 v1.00, pp. 3–4](https://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/moldudp64.pdf#page=3).
A heartbeat or end marker advertises the next sequence without filling any
gap. Zero-length data blocks are valid at this transport layer, not valid
UTDF trade bodies. Usage here is **conditional on independent confirmation
that the selected feed line and capture use this framing**. The [UTP v3.0
output specification, p. 7](https://www.utpplan.com/DOC/UtpBinaryOutputSpec_3.0.pdf#page=7)
names this transport; that is not evidence of the actual framing in a
particular v4.1 capture.

Pass one trusted source/flow with exact 10-byte session identity, a fixed
nonempty half-open sequence interval, and an inclusive capture ordinal cutoff.
Strictly increasing datagram ordinals are validated across supplied records;
payloads above the cutoff are not parsed or hashed. The report lists visible
messages in **sequence order**, missing intervals, earliest observed receipt
ordinal and within-packet offset, exact in-window duplicates, the greatest
next sequence advertised by a visible control, and the observed end position
when present. Conflicting body bytes at the same in-window sequence fail,
even if the trade decoder projects them to equal fields. A heartbeat is
advisory; an observed end rules out a window requiring later sequences.
A later datagram can recover an earlier sequence, but never retroactively
fills the earlier receiver cut. No retransmission request is sent.

`complete` means all positions in this **declared interval** were seen by
the cut. It does not authenticate the feed, assert upstream completeness,
establish a trading-day boundary, or prove a revision's predecessor
is in scope. A sequence-sorted transport view is **not** a historical trade
replay: for replay, use the earliest verified receiver coordinate and an
explicit policy for opening a gapped state, preserving distinct SIP,
participant, and receiver clocks. A port match, an advertised watermark,
a file digest or a gap-free sequence interval alone is insufficient.
Packets outside the interval are parsed, but only in-window payloads are
retained and cross-checked. The offline preflight caps the input at 100,000
records, 16 MiB of visible UDP bytes, 10,000 requested messages and 4 MiB
retained bodies.

## First bounded real rehearsal, not run

1. Verify rights and permitted storage/use for the exact capture with the
   [archive provider](https://databento.com/pcaps). Public technical specs do
   not license the data; no capture, redistribution permission or ingestion
   cost was verified.
2. Pin source, archive hash, link format, encapsulation and capture-clock
   provenance. Extract complete UDP payloads from one independently
   identified line within a bounded window; reject unreassembled fragments,
   truncated captures and ambiguous flow/session changes. Preserve receiver
   ordinals and bytes before any trade-message filtering, including controls
   and unrelated message types. Do not silently splice redundant channels.
3. Pick one original/correction pair, establish coverage at the two relevant
   receiver cuts, and compare the correction predecessor's identity and
   amounts against the observed original. If lineage or coverage cannot be
   established, report unknown. Archive only a rights-permitted receipt
   (bounds, hashes, counts and test verdict), not wire excerpts by default.
4. Then hold simulated fills fixed and compare receiver-visible versus
   final-tape transaction-cost benchmark inputs. If either view lacks
   qualified reference data, report missing rather than zero drift.
   The [Paleologo publisher overview](https://www.wiley.com/en-us/shop/general-finance-investments/the-elements-of-quantitative-investing-p-9781394265466)
   motivates the execution-cost question, not a claim of empirical results.
