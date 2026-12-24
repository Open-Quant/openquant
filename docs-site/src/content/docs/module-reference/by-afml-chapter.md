---
title: By AFML Chapter
description: Map AFML concepts to concrete OpenQuant modules and workflows.
status: authored
last_authored: '2026-12-24'
audience:
  - quant-dev
  - platform-engineering
sidebar:
  order: 2
---

## Chapter-to-Module Mapping

Chapter numbers follow the module pages' `afml_chapter` metadata. Related modules
may appear as cross-references; a chapter link is not a claim of complete chapter coverage.

### Chapter 2: Financial Data Structures

Activity-based bars replace fixed-time sampling with trade-count, volume or value thresholds; the information-driven builders use simplified run and imbalance rules. Independence, normality and constant variance are not guaranteed: measure these properties under the actual sampling policy. CUSUM and z-score filters identify threshold-based events.

- [`data_structures`](/modules/data-structures/) — bar construction (dollar, volume, tick, imbalance, run bars). **Entry point for raw trade data.**
- [`filters`](/modules/filters/) — CUSUM and z-score event filters
- [`etf_trick`](/modules/etf-trick/) — synthetic ETF and futures roll utilities

### Chapter 3: Labeling

Triple-barrier labeling converts filtered events into ML labels with controlled profit-taking, stop-loss, and holding-period barriers. Meta-labeling separates direction from sizing.

- [`labeling`](/modules/labeling/) — triple-barrier and meta-labeling. **Entry point for label generation.**
- [`evaluation`](/modules/evaluation/) — Python meta-label overlay diagnostics
- Related next step: [`bet_sizing`](/modules/bet-sizing/) (Chapter 10) converts predictions into sizes.

### Chapter 4: Sample Weights and Uniqueness

Overlapping labels share observations; sequential bootstrap and uniqueness weighting measure and account for overlap but do not make labels independent.

- [`sampling`](/modules/sampling/) — indicator matrix and sequential bootstrap. **Entry point for overlap-aware sampling.**
- [`sample_weights`](/modules/sample-weights/) — uniqueness and time-decay weighting
- [`sb_bagging`](/modules/sb-bagging/) — sequentially bootstrapped bagging ensembles

### Chapter 5: Fractional Differentiation

Fractional differencing trades off stationarity evidence and memory retention; choose the order using tests on training data, not a guaranteed minimum.

- [`fracdiff`](/modules/fracdiff/) — FFD and standard fractional differencing. **Entry point.**

### Chapter 6: Ensemble Methods

Bias-variance and bagging diagnostics help assess whether an ensemble may improve quality; validate on held-out data.

- [`ensemble_methods`](/modules/ensemble-methods/) — bias/variance diagnostics, aggregation, bagging-vs-boosting recommendation
- [`sb_bagging`](/modules/sb-bagging/) — sequentially bootstrapped ensembles with simple one-feature base learners (also Chapter 4)

### Chapter 7: Cross Validation in Finance

Standard k-fold CV can leak information through overlapping labels. Purging removes intersecting label spans and embargo adds a buffer; neither checks feature availability, preprocessing leakage or repeated holdout selection.

- [`cross_validation`](/modules/cross-validation/) — purged k-fold CV with embargo. **Entry point.**
- Related: [`backtesting_engine`](/modules/backtesting-engine/) (Chapters 11–12) — walk-forward and CPCV validation

### Chapter 8: Feature Importance

Multiple importance methods (MDI, MDA, SFI) are needed to detect substitution effects and unstable features before deploying models.

- [`feature_importance`](/modules/feature-importance/) — MDI, MDA, single-feature importance (Rust)
- [`feature_diagnostics`](/modules/feature-diagnostics/) — Python-native purged-fold importance, substitution and feature-screen diagnostics; its coefficient proxy is not tree MDI
- Related: [`fingerprint`](/modules/fingerprint/) — model fingerprinting for partial and pairwise effects

### Chapter 9: Hyper-parameter Tuning

Tuning must use purged CV to avoid leakage-inflated scores. Randomized search is preferred for large parameter spaces.

- [`hyperparameter_tuning`](/modules/hyperparameter-tuning/) — grid/randomized search with purged CV scoring

### Chapters 10-12: Position Sizing and Robust Backtesting

Backtesting is a scenario sanity check, not a performance estimator. CPCV provides path distributions instead of point estimates.

- [`bet_sizing`](/modules/bet-sizing/) — dynamic and reserve sizing for execution
- [`ef3m`](/modules/ef3m/) — two-Gaussian moment matching for reserve sizing (also Chapter 15)
- [`cross_validation`](/modules/cross-validation/) — purged and combinatorial splits (also Chapter 7)
- [`backtesting_engine`](/modules/backtesting-engine/) — walk-forward, purged CV, and CPCV. **Entry point for validation.**

### Chapter 13: Synthetic Backtesting

Selecting trading rules on a single historical path risks overfitting. Synthetic path ensembles from calibrated O-U processes assess robustness conditional on that fitted model.

- [`synthetic_backtesting`](/modules/synthetic-backtesting/) — O-U calibration, PT/SL mesh search, stability diagnostics

### Chapters 14-15: Diagnostics and Strategy Risk

Strategy risk (probability of failing a Sharpe target) is distinct from portfolio risk (VaR, ES, drawdown).

- [`backtest_statistics`](/modules/backtest-statistics/) — Sharpe, deflated Sharpe, drawdown, holding period
- Related: [`risk_metrics`](/modules/risk-metrics/) — VaR, Expected Shortfall, Conditional Drawdown Risk
- [`strategy_risk`](/modules/strategy-risk/) — strategy failure probability diagnostics
- [`evaluation`](/modules/evaluation/) — Python return-series evaluation and attempted-configuration registry
- [`ef3m`](/modules/ef3m/) — fitted outcome mixtures for strategy-risk diagnostics (also Chapter 10)

### Chapter 16: Portfolio Construction

Hierarchical methods (HRP, HCAA) avoid covariance inversion fragility. CLA traces a bounded mean-variance efficient frontier using numerical tolerances.

- [`hrp`](/modules/hrp/) — Hierarchical Risk Parity
- [`hcaa`](/modules/hcaa/) — Hierarchical Clustering Asset Allocation
- Related: [`onc`](/modules/onc/) — Optimal Number of Clusters
- [`portfolio_optimization`](/modules/portfolio-optimization/) — mean-variance allocators (min-vol, max-Sharpe, efficient risk)
- [`cla`](/modules/cla/) — Critical Line Algorithm

### Chapters 17-19: Microstructure, Dependence, and Regime Detection

Microstructure features capture liquidity and order-flow dynamics invisible in OHLC bars. Structural break tests flag evidence of possible regime changes; they do not establish that a specific model is invalid.

- [`structural_breaks`](/modules/structural-breaks/) — Chow, CUSUM variants, SADF bubble detection
- [`microstructural_features`](/modules/microstructural-features/) — Kyle/Amihud impact, VPIN, entropy
- Related: [`codependence`](/modules/codependence/) — distance correlation, mutual information, variation of information

### Chapters 20-22: HPC and Advanced

Atom/molecule parallelism scales independent computations. Streaming analytics maintain bounded-memory indicators for real-time early warning.

- [`hpc_parallel`](/modules/hpc-parallel/) — partition and dispatch utilities
- [`combinatorial_optimization`](/modules/combinatorial-optimization/) — integer optimization with exact baselines
- [`dynamic_allocation`](/modules/dynamic-allocation/) — Chapter 21 discrete multi-asset trajectories after modeled square-root trading costs; a forecast score, not a backtest
- [`streaming_hpc`](/modules/streaming-hpc/) — VPIN/HHI streaming with bounded-memory state

See the full per-module detail in the [Module Reference Index](/modules/).
