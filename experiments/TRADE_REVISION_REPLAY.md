# Trade revisions by receive cutoff

This offline reference keeps two questions separate: when a trade occurred and
when a replay could know about a correction. Run the synthetic controls with:

```sh
python -m pytest -q experiments/test_trade_revision_replay.py
```

The fixture has a trade worth 40 currency units, then two corrections (22 and
8.75), then a cancel (0). A correction can carry an earlier event timestamp
without altering the view at the earlier receive cutoff. This is turnover of
one synthetic print, not a fill, P&L result, or strategy performance.
A missing predecessor is explicitly rejected rather than inferred or added
retroactively. The ordered view is scoped to one capture clock domain. Passing
these tests does not show that a real capture is complete or free of clock
regression, late retransmissions, or sequence gaps.

[UTP v4.1 §§2.3–2.3.4](https://www.utpplan.com/DOC/UtpBinaryOutputSpec.pdf#page=19)
provides the scope and trade-ID fields for an adapter, including that a cancel
has an original trade ID but no replacement ID. The reference requires a
currently active predecessor; a production adapter would need to verify actual
feed revision and redelivery rules and preserve source evidence. Corrections
replace an entire **normalized** payload; this is not a wire decoder. An
adapter must derive the corrected trade's economic time separately and must not
assume the replacement message's timestamp is that time.

Next fixture gate: verify permitted sample use, pin the archive digest and
decoder version, and find one original plus correction or cancel in a single
[UTDF A-side capture](https://sample-pcaps-dl.databento.com/utp/20260921/).
Record the exact source locators/sequence and the participant, SIP, and capture
timestamps locally. Check the view between the two arrivals and after the
revision, tally unknown predecessors and report sequence gaps. Do not put raw
records into the repository without redistribution rights. No real pair,
timing, or throughput is validated here.

The [Wiley overview of Paleologo's _Elements of Quantitative Investing_](https://www.wiley.com/en-us/the-elements-of-quantitative-investing-p-9781394265466)
motivates a downstream accounting comparison: keep decisions frozen at their
receive cutoff; compare reported turnover and modeled transaction costs with
final-tape estimates. Do not attribute this replay protocol to the book.
