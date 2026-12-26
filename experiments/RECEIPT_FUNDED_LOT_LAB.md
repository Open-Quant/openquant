# Can evidence fund the other leg of a rebalance?

Offline synthetic experiment. The output is a conservative buy quantity under
declared inputs, not an order, portfolio recommendation, fill, or production
settlement assessment.

Start from 8 shares of A and 2 shares of B and target 5 of each. The A sale is
already an external fact (never a choice variable in buy admission). A sale
receipt contains a signed fill and fee; the lab consumes a separately pinned
synthetic revision tape and observation checkpoint. A later correction can
replace a fill, a bust can remove one, and a duplicate delivery cannot add cash.
Only the gap-free prefix actually observed by the decision is usable.

The caller supplies **two clocks and one permission boundary**: the observer
cutoff determines what is known, the effective cutoff determines what already
happened, and an explicit effective-time watermark determines which sale fills
may fund the buy. A fill can be known while its net proceeds remain ineligible.
A missing eligibility watermark fully withholds sale credits; no eligibility
time is manufactured from a quote or receipt. The toy single-source policy
assumes all eligible effective fills form that time prefix; this is not
appropriate for selective settlement without a separately modeled predicate.

With available initial cash C, reserve R, qualified net proceeds S, lot size L,
and a visible upper bound p+f on per-share buy cost, the maximum admissible
quantity is L times the lesser of floor(3/L) and floor((C+S−R)/(L(p+f))).
A reserve shortfall, receipt gap, or missing/stale/foreign-clock quote does not
produce an executable bound. The cash slack is measured **above the reserve**
after charging the quote's worst-case cost, not an expected balance. A quote
must cover the whole requested interval before a robust quantity is reported.

| Evidence visible at the chosen cut | Eligible proceeds | Maximum B buy |
| --- | ---: | ---: |
| First two-share fill seen, not yet eligible | 0 | 0 |
| First two-share fill eligible | 18 | 1 |
| Three shares sold and eligible | 27 | 2 |
| Correction known, reducing the first fill | 18 | 1 |
| Later bust known, removing the second fill | 9 | 0 |

Each synthetic sale nets 9 units per share; buying costs at most 11. Executing
the frictionless three-for-three intent would consume six unavailable units
even with all three sale fills eligible. If the observer cutoff could straddle
the correction, the guaranteed buy is one, not the two available at the earlier
cut. If it could straddle the bust too, the guarantee is zero. These are
sensitivity bounds over caller-supplied clock uncertainty, not probabilities.
The implementation visits receipt transitions rather than every tick, but
replaying prefixes makes it a small reference, not a throughput claim.

## Reproduce

```sh
PYTHONPATH=. python -m pytest --noconftest -q python/tests/test_receipt_funded_lot_lab.py
```

An exhaustive discrete grid cross-checks the analytical bound; a separate
tick-by-tick oracle checks all subintervals of the small fixture. Other controls
cover idempotency, corrections, busts, gap detection, quote timing, malformed
values, no reuse, cash reserve failure, and buy lot sizes. There are no live
account feeds, broker locks, order submission, market data, fills on the B leg,
fixed ticket fees, settlement-law conclusions, or recovery after real spend.

The accessible [Wiley excerpt from Paleologo's *The Elements of Quantitative
Investing*](https://catalogimages.wiley.com/images/db/pdf/9781394265459.excerpt.pdf)
motivates separating the portfolio decision, implementation costs and what
happened afterward; the full book was not used. [Boyd et al.'s multi-period
trading paper](https://web.stanford.edu/~boyd/papers/cvx_portfolio.html) treats
trading costs in continuous optimization. The discrete admissibility check here
is a companion acceptance oracle, not a reproduction or a comparison of
investment outcomes. For the continuous comparator in this repository, see
[Self-financing Lab](SELF_FINANCING_LAB.md). For actual cash reservation
concurrency, the next step is choosing explicit simulated settlement records,
then testing revocation after a prior reservation and atomic shared budgets
against [Cash Reservations](CASH_RESERVATION_STUDY.md) without connecting an
external broker.

## Next gate: qualify settlement independently from fills

The watermark is an explicit fixture assumption, not a settlement feed.
For a separate settlement experiment, join a settlement evidence stream to
stable execution keys **and revision identities**, not effective dates alone.
An upward correction to an already eligible fill must not grant incremental
cash until its amendment is independently eligible. A reduction or bust should
withdraw known credit immediately; if cash is already reserved, classify the
shortfall and block new admissions rather than rewriting earlier decisions.
Consider two synthetic $9 fills with only the first eligible: a $3 upward
amendment to the first does not create $3 of immediately spendable cash, and a
bust of the first cannot be offset by the still-ineligible second fill.
Require adversarial controls for reused execution IDs, late settlement
observations, same-notional corrections, duplicate/conflicting settlement
records, and two competing buy reservations. Report both missed admissible
buys and unsupported buys under the baseline (effective time alone) and the
source-bound policy, holding the tape and quote limits fixed. This is an
implementation sketch for a separate offline experiment, not production
requirements or a proposed trading rule.
