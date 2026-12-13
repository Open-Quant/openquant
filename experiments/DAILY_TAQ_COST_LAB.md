# How a corrected price can flip a benchmark cost

Run from the repository root, with Python and no dependencies or data downloads:

```sh
python experiments/daily_taq_cost_lab.py
python -m unittest discover -s experiments -p test_daily_taq_cost_lab.py
```

The [NYSE Daily TAQ Client Specification v4.3, §3](https://www.nyse.com/publicdocs/nyse/data/Daily_TAQ_Client_Spec_v4.3.pdf#page=19)
describes a late correction: the `01` row carries the original time with
**corrected** values; `12` carries the correction time with **original**
values. Only the final correction is published. This lab uses hand-authored
rows with integer ticks and prices in cents, not the NYSE file schema.
It accepts exactly one unambiguous pair from the same defined
session/source/participant/symbol/trade ID, with the original before the
correction. Missing, extra, conflicting, same-time, or cross-scope evidence
does not produce a benchmark price. Other indicators are outside this lab.

Under the **synthetic two-state assumption** (no intermediate corrections),
retrospectively reassign the two prices to inclusive cut ticks: before the
original no reference exists, at the original use the original price, and at
the final correction use the corrected price. This is a deliberately stipulated
model, not a reconstruction of what was live between these rows. A complete
pair proves neither the absence of intermediate revisions nor receiver
arrival, receipt coverage or file completeness. The separate
[MoldUDP64 preflight](MOLDUDP64_PREFLIGHT.md) tests synthetic receiver-window
transport evidence; do not pass these rows to it as receiver observations.

Hold a hypothetical 100-share buy at $101 and a $1.25 fee fixed. The signed
relative cost is quantity × (fill − reference) + fee. At the original
synthetic cut, a $100 benchmark yields **+$101.25**. Using the corrected $102
price too early instead yields **−$98.75**. The $200 swing is entirely due to
changing the benchmark, not execution or P&L. Sell quantity is negative and
uses the same cost formula. This is a single-print comparison, not VWAP,
market impact, or an outcome observed in a real market.

[The Elements of Quantitative Investing](https://www.wiley-vch.de/en/areas-interest/finance-economics-law/the-elements-of-quantitative-investing-978-1-394-26545-9)
provides public context for evaluating execution separately from strategy
selection and post-trade attribution. It is not the source of these fixtures or
results. No licensed or sample data is included. A genuine receiver-cut
rehearsal would require separately authorized data rights, scope and timestamp
provenance, plus a test that holds fills and fees fixed while changing only a
fully documented benchmark.
