# Research experiment: one decision, two observer clocks

A complete source sequence is not proof that a decision could see it. Two
observers may have seen complementary parts of the same sequence, and their
local decision ticks may only be known within separate closed intervals. This
offline experiment asks whether exactly one complete history is visible under
every combination of those local ticks, for a decision that was authorized and
actually able to consume both observers' data at its cutoff.

- With one observer required per event, combine the evidence; do not take the
  latest local clock, require each observer to have the whole prefix, or add
  balances independently.
- Requiring two observers per event instead can delay eligibility. Distinct
  names do not establish source independence, source authority, or different
  capture pipelines. Duplication from a common feed is not independent evidence.
- Two different source pins are not interchangeable even if they lead to equal
  balances. The experiment accepts only records on one replayed, pinned tape.
  It projects a source prefix, not task completion or realized P&L.

## Run the synthetic control

From the repository root, the focused test file uses only Python and pytest:

```sh
python -m pytest -q python/tests/test_receipt_joint_cut.py
```

The three-event tape is a fill, correction and bust. At the first decision,
A can see the correction only and B can see the fill only. Neither alone
has the corrected prefix; one-observer fusion recovers it identically across
both uncertain clock windows. At a later decision both see the fill, but only
A sees the correction. A two-observer policy admits just the fill, and
abstains if B's window could include the correction. Equal opening and
post-bust balances are a separate negative control: the optimizer cannot use
balance equivalence as evidence of one history.

## Why endpoints suffice

For each event, count the number of validated observations that arrived by
the decision on their own clock. An event qualifies if this count meets the
declared threshold. Increasing any clock coordinate cannot remove a qualified
event. The set at the all-lower corner is therefore a subset of every
feasible set, which is a subset of the all-upper corner. If their cardinalities
are equal, all sets are identical. A set with count equal to its highest
one-based sequence number is a complete prefix; the empty set is prefix zero.

Different corner counts prove variation within the supplied box, not that a
true jointly constrained clock can attain both corners. Treating a correlated
feasible clock set as the full Cartesian product is a conservative
overapproximation, which can cause unnecessary abstention. An unchanging gap
is distinct from changing evidence. Never silently turn either into zero
exposure, an intermediate prefix, or a terminal decision. The query scan is
linear in event count times observer count, independent of interval width;
the separate per-observer evidence-validation pass is also linear. This is an
algorithmic bound, not a hardware performance measurement.

## Prospective validation, not a live result

Use [ALFRED real-time periods](https://fred.stlouisfed.org/docs/api/fred/realtime_period.html)
and the existing public BEA vintage control for publication-date labels, not
observer availability. [FRED's release-date endpoint](https://fred.stlouisfed.org/docs/api/fred/releases_dates.html)
explicitly distinguishes source release dates from FRED/ALFRED availability.
Wiley's official [Paleologo excerpt](https://catalogimages.wiley.com/images/db/pdf/9781394265459.excerpt.pdf)
organizes the investment process across data, pre-trade, execution, and
post-trade. The product implication here is ours: make the observation boundary
explicit before any feature, exposure, or transaction-cost comparison.

Next protocol, only after approval: choose a permitted future public release
with stable version identifiers and payload retention rights. Capture receipt
time and clock-error bounds from two independently logged pathways, retain
raw payload digest and source/version metadata, and prove the decision had
access to both pathways at the cutoff. Compare date-only baseline, each
observer alone, one-of-two fusion, and two-of-two corroboration. Inject
backdated arrival and tied clocks, test forward/late corrections, and report
qualified history, unresolved gaps, usable decision count and added
qualification latency. Do not label reconstructed publication dates as
observed or claim investment performance.
