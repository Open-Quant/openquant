# Synthetic UTP trade-payload adapter rehearsal

Run from the checkout root:

```bash
python -m unittest discover -s experiments -p 'test_utdf_trade_payload.py'
```

`utdf_trade_payload.py` takes one **already framed** ASCII version-1 message body (0x31, not 0x01).
It decodes the identity, price/size and source-clock subset of TM (short
report), TN (long report), TO (cancel/error) and TP (correction) described in
the [September 2026 UTP output specification](https://www.utpplan.com/DOC/UtpBinaryOutputSpec.pdf#page=19),
§§2.3.1–2.3.4. The unsigned big-endian fields and price/volume units follow
§1.2.2; the protocol version is a one-byte ASCII field (§§1.2.3 and 2.1). See also §3.15 for TO's C/E codes. TQ prior-day as-of reports are out of
scope; their IDs do not meet the same uniqueness contract. Unsigned IDs
stay Python integers; decimal scales are exact. Sale conditions and
consolidated statistics are not interpreted.

For replay, supply the session and receiver coordinate explicitly and
decide how the replacement's effective trade-event timestamp is derived.
Neither the SIP nor the participant timestamp is substituted for the
receiver timestamp or automatically chosen as effective trade time.
In the synthetic example the replacement retains the original effective
time while visibility changes only at the correction's receive ordinal.
The decoder preserves predecessor amounts but the replay experiment does
not cross-check them; discarded fields are not retransmission evidence.
Do not compare projections to establish byte-identical redelivery.

The fixtures are fabricated, not captured market data. Databento identifies
[UTDF as Tape C trades](https://databento.com/blog/cta-utp-sip-pcaps), but its
[general PCAP FAQ](https://databento.com/pcaps) has venue-specific exceptions
to usage and redistribution. No sample was fetched. Before any real
rehearsal, verify permission for the exact sample and local purpose, then:

1. Pin the compressed capture digest and wire specification; use one feed
   line/window and validate link type, packet boundaries, framing, source,
   sequence continuity, timestamp units and receiver-clock domain.
2. Look for one original and same-scope correction/cancel. Compare the
   predecessor payload where available; report unknown or inactive targets,
   actual gaps and differing retransmissions rather than fabricating
   coverage or repair.
3. Freeze receiver cuts immediately before/after the revision and retain
   immutable results. Report each source and receiver clock separately.
   Do not publish wire extracts or IDs without permission. One observed
   pair does not establish capture completeness or live compatibility.

Research follow-on: the publisher's description of Giuseppe Paleologo's
[The Elements of Quantitative Investing](https://www.wiley.com/en-us/shop/general-finance-investments/the-elements-of-quantitative-investing-p-9781394265466)
identifies execution, transaction costs and post-trade analysis as topics.
An OpenQuant-specific test would hold fills fixed and compare a transaction
cost benchmark computed from receiver-visible trades with one computed from
the final corrected tape. Label the latter retrospective and report the
benchmark-cost delta separately from realized execution cost. The book's
full text was not used, and no trading result is claimed.
