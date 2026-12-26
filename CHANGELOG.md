# Changelog

Notable changes to OpenQuant, newest first within each section. OpenQuant is pre-release:
use the [source installation](README.md#install) until a package release is verified.
The intended registry entries are [`openquant` on crates.io](https://crates.io/crates/openquant)
and [`pyopenquant` on PyPI](https://pypi.org/project/pyopenquant/) (import name `openquant`).
Check the **exact version** for the language you use; confirm the files before installing.
A version in a manifest or changelog is not a registry listing, and a successful dry run does
not publish anything. See the [release evidence checklist](docs/publishing.md#verify-what-was-published).
Changes awaiting release sit under **Unreleased**; maintainers prepare a dated version
section before tagging, then verify registry availability separately.

Each entry links the pull request that made the change; the linked issue, where there is
one, is in parentheses. Entries were seeded from the titles of the merged pull requests.
From now on, a pull request with a user-visible effect adds one line to the right section
below, in the same style as its title. The docs site renders this file as its Changelog
page (`python3 scripts/docs/generate_site_pages.py --write`; CI fails if the page and this
file disagree).

## Unreleased

### Added

- `evaluation`: `efficiency_stats` (per-period and annualised Sharpe, information ratio, PSR and DSR in one report), `strategy_risk_sensitivity` (partial derivatives of the AFML §15.3 Sharpe ratio in p, n, π+ and π-, with the implied-precision margin), and a `log_loss` key in `meta_label_metrics`.
- Research: add point-in-time availability, exact revision association and complete-feature assembly APIs, examples and guides. ([#270](https://github.com/Open-Quant/openquant/pull/270))
- Research: add 20 qualified offline studies, reproducible report replay, lossless storage and numerical-runtime diagnostics; synthetic results do not establish investment performance. ([#270](https://github.com/Open-Quant/openquant/pull/270))
- Example: a runnable synthetic-data research journey through dollar bars, events, labels and forward-only classification evaluation. ([#260](https://github.com/Open-Quant/openquant/pull/260))
- Research: an experimental synthetic selection-validation lab with PSR/DSR and trial-registry adapters; no real-market or trading-performance claim. ([#249](https://github.com/Open-Quant/openquant/pull/249))

### Changed

- Python: consolidate data, screening and estimator helpers, retain current validation rules, correct binding documentation, and extend regression coverage. ([#276](https://github.com/Open-Quant/openquant/pull/276))
- Feature-diagnostic purged folds replace pairwise overlap scans with an equivalent closed-window scan for row-indexed intervals.

- `util::fast_ewma`: speed up `ewma` about 20× (window 64, 100,000 values) by no longer computing `(1 - alpha)^i` weight terms once they are too small to change the weight; results are unchanged bit for bit.
- `structural_breaks`: speed up `get_sadf` about 35× (320 bars, `sm_power`) by growing each row's windows one row at a time on running `XᵀX`/`Xᵀy` sums instead of refitting every window from scratch; same estimator, but the different summation order moves statistics by rounding (about 1e-10 relative, up to about 1e-4 for the quadratic model's ill-conditioned short windows, where the old values were equally far from a QR solve).
- `sampling`: speed up `seq_bootstrap` about 35× (240 draws, 600 labels over 2,000 bars) by visiting only the nonzero indicator cells on each draw, and compute each bar's concurrency once in the uniqueness functions; results and seeded draws are unchanged bit for bit.
- Docs: expand end-to-end workflows and task-based API navigation, and improve narrow-screen layout, tables and keyboard-accessible code examples. ([#270](https://github.com/Open-Quant/openquant/pull/270))
- CI: exercise pinned scientific research tests while retaining optional SciPy dependencies and unchanged production defaults. ([#270](https://github.com/Open-Quant/openquant/pull/270))
- `data`: skip the unused duplicate-count query when `clean_ohlcv` does not return a quality report. ([#255](https://github.com/Open-Quant/openquant/pull/255))
- `structural_breaks`: release the Python GIL during the three owned Rust numerical kernels, without changing public signatures. ([#252](https://github.com/Open-Quant/openquant/pull/252))
- Docs: refine the pinwheel logo, colors and text hierarchy, and add a labeled four-stage research map. ([#250](https://github.com/Open-Quant/openquant/pull/250))
- Docs: clarify human and agent entry points, add a revision-aware `llms.txt` index, and check documentation routes, anchors and redirects. ([#246](https://github.com/Open-Quant/openquant/pull/246))

### Fixed

- Feature screening rejects NaN thresholds, stabilizes overflow-prone and large-offset sample moments/correlations, and reports unrepresentable sample standard deviations with ValueError.
- PCA standardization handles tiny and large finite scales with exact centering and scaled normalization; returned float64 metadata can lose precision at extreme scales.

- Python cross-validation: preserve exact datetime bounds and reject lossy indices, validate CPCV fold partitions before path assembly, and keep bootstrap centering finite and isolated from caller mutations.

- `labeling::drop_labels`: break a tie for rarest label deterministically (the label that appears first is dropped). Counts were kept in a randomly seeded `HashMap`, so repeated calls on the same input could drop different labels.

- `feature_importance::get_orthogonal_features`, `feature_pca_analysis`: a constant column standardises to 0 as documented even when its mean rounds (for example three `0.1`s). It became a constant `-1` column and a spurious principal component with as much variance as a real feature.

- `portfolio_optimization`: a `NaN` portfolio risk now returns the documented `NaNResult` error. The variance was floored with `f64::max(v, 0.0)` before the finiteness check, so a `NaN` covariance reported a risk and Sharpe ratio of 0.

- `hrp`: a `NaN` in the covariance now gives `NaN` weights. The cluster variance was floored with `f64::max(v, 0.0)`, which turns `NaN` into 0, so the cluster with the unknown covariance looked riskless (`[0.5, 0.5, 0.0]` for a `NaN` between the first two of three assets). The bisection split no longer maps a non-finite factor to 0.5; only two zero variances split evenly.

- `codependence::get_mutual_info`, `variation_of_information_score`: keep finite results within their bounds (MI and VI non-negative, normalised values at most 1). For identical series, separately rounded entropies gave a negative VI of about `-9e-16` and a normalised MI of `1.0000000000000002`.

- `codependence::distance_correlation`: keep the result in its documented `[0, 1]`. Rounding made the distance covariance of a product-form (independent) sample slightly negative, so the result was `NaN`, and a linear relation gave `1.0000000000000002`. Non-finite inputs still give `NaN`.

- `sb_bagging::SequentiallyBootstrappedBaggingRegressor`: flatten a line only when its sample's feature values are all equal, and score an out-of-bag R² of 0 only for constant targets. Absolute `1e-12` floors on the feature variance and target sum of squares made the fit depend on units: a feature and target in units of `1e-8` gave flat lines and an R² of 0 for an exact linear relation.

- `synthetic_backtesting::calibrate_ou_params`: reject constant lagged prices whose mean rounds (for example three `0.1`s) with `ConstantPrices`; the rounded mean left a tiny variance and the fit returned a meaningless `phi` (`-0.67` for `[0.1, 0.1, 0.1, 0.2]`).

- `util::stats::covariance` (used by `hrp`, `hcaa`, `cla` and `portfolio_optimization`): keep a finite constant column's mean exact, so its variance and covariances are exactly zero. Rounding in `sum / rows` left a variance near `1e-34`, so HRP and HCAA accepted a constant-return asset and gave it practically all the weight instead of rejecting the non-positive variance.

- `hrp`, `hcaa`: split cluster weight by the plain ratio of the two sides' risks; the absolute `f64::EPSILON` added to the denominator made weights depend on the scale of the covariance or returns (`diag(1e-18, 4e-18)` gave about 0.9955/0.0045 instead of 0.8/0.2). Two zero risks now split evenly.



- Keep trial-registry input and returned configurations detached from its internal
  snapshots, so caller mutation cannot silently change the saved hash association.
- Reject duplicate persisted trial hashes, invalid observation counts and nonfinite
  or non-numeric saved moments instead of silently corrupting trial counts/dispersion.


- Microstructure: stop flooring positive finite BVC sample deviations at a fixed price-unit threshold; preserve the computed-zero fallback and existing nonfinite behavior.
- Bet sizing: retain finite signal values when a tiny positive discretization step overflows the intermediate quotient instead of incorrectly saturating the position.
- Bet sizing: preserve finite sigmoid sizes, inverse prices and calibrated widths when intermediate squares or ratios overflow or underflow, retaining ordinary arithmetic and invalid-input behavior.
- Statistics: recover linear quantiles across overflowing finite endpoint spans with exact intermediate products and one final rounding, including small cancellation residuals.
- Feature diagnostics: reject nonfinite/nonbinary classifier labels and duplicate feature names, including DataFrame screen overrides, instead of fitting invalid targets or merging rejection reasons. ([#278](https://github.com/Open-Quant/openquant/issues/278))
- Bars: reject nonfinite volume/dollar thresholds before per-symbol grouping, including empty inputs, and identify the finite-positive requirement in wrapper/native errors. ([#278](https://github.com/Open-Quant/openquant/issues/278))
- Tuning: preserve weighted log-loss scores and purged-search selection for tiny positive weights without relaxing overflow errors.
- Synthetic backtesting: reject nonfinite profit-taking and stop-loss widths at direct evaluation and grid-search entry points. ([#278](https://github.com/Open-Quant/openquant/issues/278))
- Evaluation: accept NumPy integer trial counts while retaining boolean/float rejection and the minimum count of two. ([#278](https://github.com/Open-Quant/openquant/issues/278))

- Risk and strategy evaluation: recover overflowing finite ES/CDaR tail sums and win/loss payout means using existing exact arithmetic, preserving ordinary results, tail selection and nonfinite-input behavior.

- `sample_weights`: recover log returns when finite positive price ratios underflow, become subnormal or overflow, while preserving ordinary-ratio arithmetic and invalid-price behavior.

- `hyperparameter_tuning`: enforce the documented exact 0/1 label contract before fitting and scoring; previously tolerated near-binary values now raise an error rather than receiving inconsistent class interpretations. Callers must explicitly encode classes before tuning.

- `evaluation.minimum_track_record_length`: require `0 < alpha < 0.5` for confidence strictly above 50%, rejecting mirrored-tail and boundary inputs while preserving supported calculations and the native algebraic API.

- `hyperparameter_tuning`: reject nonfinite labels, weights and scoring aggregates before selecting a model; reject invalid sampler bounds without panics and keep log-uniform draws inside narrow floating-point intervals.

- Numerics and research workflows: recover selected overflow, underflow and cancellation cases; preserve CLA forecasts, validate diagnostic weights, stabilize adapter schemas, and protect experiment outputs and notebook trial identities. Exceptional recovery has documented accuracy and performance limits. ([#269](https://github.com/Open-Quant/openquant/pull/269))
- `util.stats`: preserve exact finite constant means and zero variance, so constant-return Sharpe ratios use signed infinity for nonzero excess returns and NaN at the risk-free rate; identical trial Sharpes have a zero deflation benchmark. ([#267](https://github.com/Open-Quant/openquant/pull/267))
- Docs: check the EF3M search contract without promising fixed parameter accuracy from random starts. ([#266](https://github.com/Open-Quant/openquant/pull/266))
- `codependence`: avoid NaN angular distances from finite correlation roundoff and consistently reject finite constant series when correlation is required. ([#264](https://github.com/Open-Quant/openquant/pull/264))
- Docs: preserve literal cache environment variables and paths in the data guide instead of rendering them as math. ([#263](https://github.com/Open-Quant/openquant/pull/263))
- `data`: restore offset-aware ISO and timezone-aware datetime parsing on newer Polars, preserving the existing timezone-naive UTC output schema. ([#261](https://github.com/Open-Quant/openquant/pull/261))
- `bars`: preserve populated-bar dtypes for empty symbol results so incomplete symbols can be concatenated safely. ([#258](https://github.com/Open-Quant/openquant/pull/258))
- `data`: preserve input order when selecting the first or last OHLCV duplicate. Reload the raw source or refresh affected caches to replace outputs made by the earlier unstable sort. ([#259](https://github.com/Open-Quant/openquant/pull/259))
- `feature_diagnostics`: count the post-fold embargo after the latest test label resolves, preserving the pre-fold window. MDA, SFI and substitution scores can change; folds with no remaining training samples raise `ValueError`. ([#257](https://github.com/Open-Quant/openquant/pull/257))
- `util.volatility`: preserve weight decay across missing returns and report extreme finite-return overflow as nonfinite output instead of false zero volatility. Downstream callers must handle nonfinite estimates. ([#254](https://github.com/Open-Quant/openquant/pull/254), [#256](https://github.com/Open-Quant/openquant/pull/256))
- `feature_diagnostics`: use a complete orthonormal PCA eigendecomposition for anticorrelated columns and repeated eigenvalues. ([#253](https://github.com/Open-Quant/openquant/pull/253))
- `data`: prefer canonical OHLCV columns over aliases, report all-invalid timestamps as nulls, and validate cache path and request identity. ([#248](https://github.com/Open-Quant/openquant/pull/248))
- Benchmarks: reject nonnumeric or nonfinite inputs, nonpositive timings, negative thresholds and booleans before comparing results. ([#247](https://github.com/Open-Quant/openquant/pull/247))

## 0.1.0 - planned

Initial-release inventory, not a published release. This section was originally labeled
2026-10-01; that historical label is not a verified release date. Before the first tag,
consolidate the Unreleased entries into this section and replace “planned” with the actual
release date. Do not create a second 0.1.0 heading: the notes extractor selects the first
matching version section.

### Added

- Release: the PyPI distribution name is `pyopenquant` (#58)
- `cross_validation`: walk-forward splits over the purged k-fold folds, a no-signal null through any splits, and the purged k-fold bias toward features with memory documented; runbooks 11 to 14 audited, no conclusion changed (#217)
- Runbook 14, fracdiff features against returns in a purged-CV classifier, net of costs (#209) ([#216](https://github.com/Open-Quant/openquant/pull/216))
- Docs: a research gallery generated from the executed runbooks, a performance page generated from `benchmarks/`, and this changelog on the site; the governance stubs folded into one page (#55) ([#207](https://github.com/Open-Quant/openquant/pull/207))
- `hcaa`: linkage option (single, complete, average, ward), Ward by default (#197) ([#203](https://github.com/Open-Quant/openquant/pull/203))
- Runbooks 11 and 13: a sequential-bootstrap bagging comparison, and the workarounds for #187 removed ([#199](https://github.com/Open-Quant/openquant/pull/199))
- `hcaa`: `distance` option shared with HRP, pairwise default kept (#188) ([#195](https://github.com/Open-Quant/openquant/pull/195))
- Runbook 13, bet sizing from predicted probabilities (#50) ([#191](https://github.com/Open-Quant/openquant/pull/191))
- Runbook 12, CPCV backtest with PSR and the deflated Sharpe ratio (#48) ([#179](https://github.com/Open-Quant/openquant/pull/179))
- Runbook 11, triple-barrier labeling and meta-labeling (#47) ([#181](https://github.com/Open-Quant/openquant/pull/181))
- Runbook 10, HRP against inverse-variance and CLA out of sample (#51) ([#149](https://github.com/Open-Quant/openquant/pull/149))
- Runbook 09, fracdiff stationarity versus memory (#49) ([#148](https://github.com/Open-Quant/openquant/pull/148))
- Notebooks executed with nbclient, committed with outputs and figures, and run in CI (#45) ([#146](https://github.com/Open-Quant/openquant/pull/146))
- Python bindings for purged CV, CPCV backtesting, feature importance and tuning (#42) ([#143](https://github.com/Open-Quant/openquant/pull/143))
- `openquant.data.fetch` with a Parquet cache, the dataset hash in run manifests, and `DATA_SOURCES.md` (#43) ([#141](https://github.com/Open-Quant/openquant/pull/141))
- `openquant.evaluation`: PSR, DSR, MinTRL and a trial registry (#44) ([#139](https://github.com/Open-Quant/openquant/pull/139))
- Recovered stranded work: purged-CV diagnostics, CPCV and pipeline plots re-ported, outcomes recorded (#33) ([#137](https://github.com/Open-Quant/openquant/pull/137))
- AFML Chapter 21 pigeonhole-partition trajectory search (#112) ([#131](https://github.com/Open-Quant/openquant/pull/131))
- The Critical Line Algorithm; the `cla` module was a stub (#76) ([#83](https://github.com/Open-Quant/openquant/pull/83))
- `streaming_hpc` analytics utilities, AFML Chapter 22 ([#12](https://github.com/Open-Quant/openquant/pull/12))
- Combinatorial optimization adapters, AFML Chapter 21 ([#11](https://github.com/Open-Quant/openquant/pull/11))
- `hpc_parallel` utilities, AFML Chapter 20 ([#10](https://github.com/Open-Quant/openquant/pull/10))
- Typed error APIs for `bet_sizing` and `filters` ([#9](https://github.com/Open-Quant/openquant/pull/9))
- Strategy risk diagnostics, AFML Chapter 15 ([#8](https://github.com/Open-Quant/openquant/pull/8))
- Synthetic backtesting, AFML Chapter 13 ([#7](https://github.com/Open-Quant/openquant/pull/7))
- Backtesting engine and CPCV, AFML Chapters 11–12 ([#6](https://github.com/Open-Quant/openquant/pull/6))
- `hyperparameter_tuning`, AFML Chapter 9 ([#5](https://github.com/Open-Quant/openquant/pull/5))
- `ensemble_methods`, AFML Chapter 6 ([#4](https://github.com/Open-Quant/openquant/pull/4))
- AFML notebook platform and a real-data end-to-end research workflow ([#3](https://github.com/Open-Quant/openquant/pull/3))
- Notebook-first AFML research platform: bindings, pipeline, notebooks, CI ([#2](https://github.com/Open-Quant/openquant/pull/2))

### Fixed

- `onc`: k-means++ initialisation, as in MLAM Snippet 4.1; results were fragile to the random stream; `get_onc_clusters_with_seed` and a Python `seed` argument (#218) ([#224](https://github.com/Open-Quant/openquant/pull/224))
- `data_processing`: `keep_last` keeps the last input row of a duplicated key (stable sort), and the calendar join keeps its order explicitly (#220) ([#222](https://github.com/Open-Quant/openquant/pull/222))
- A binding default that always failed, ignored parameters and silent drops (#194) ([#202](https://github.com/Open-Quant/openquant/pull/202))
- Input validation and minor cleanups from the rustdoc audit (#186) ([#204](https://github.com/Open-Quant/openquant/pull/204))
- Docs/code mismatches in `pipeline`, `hcaa`, `onc`, `cross_validation`, `combinatorial_optimization`, `microstructural_features` and `streaming_hpc` (#185) ([#201](https://github.com/Open-Quant/openquant/pull/201))
- `sb_bagging` rejects a wrong column count and wraps the warm-start seed (#184) ([#196](https://github.com/Open-Quant/openquant/pull/196))
- Typed errors instead of reachable panics, overflows and infinite loops (#184) ([#193](https://github.com/Open-Quant/openquant/pull/193))
- Python API gaps found by the meta-labeling runbook (#187) ([#190](https://github.com/Open-Quant/openquant/pull/190))
- `cla` error variants and panic guard, `data_processing` off-grid report and gap rule, `strategy_risk` unreachable targets (#168) ([#189](https://github.com/Open-Quant/openquant/pull/189))
- `hrp` clusters on AFML's distance of distances by default (#167) ([#183](https://github.com/Open-Quant/openquant/pull/183))
- Chu-Stinchcombe-White: σ²ₜ is the mean of the squared differences (#173) ([#182](https://github.com/Open-Quant/openquant/pull/182))
- `get_sadf` quadratic and sub/super-martingale models follow AFML §17.4 (#166) ([#178](https://github.com/Open-Quant/openquant/pull/178))
- `get_yang_zhang_vol` implements Yang and Zhang (2000) (#165) ([#176](https://github.com/Open-Quant/openquant/pull/176))
- An event on the last bar with no vertical barrier keeps `t1 = None` (#162) ([#175](https://github.com/Open-Quant/openquant/pull/175))
- ETF-trick holdings are sized from the previous bar, per AFML §2.4.1 (#164) ([#174](https://github.com/Open-Quant/openquant/pull/174))
- `bet_sizing` limit price defined for reducing, short and sign-flipping moves (#163) ([#172](https://github.com/Open-Quant/openquant/pull/172))
- `get_weights_ffd` honours `lim` for every value, so `thresh <= 0` cannot hang (#169) ([#171](https://github.com/Open-Quant/openquant/pull/171))
- `PurgedKFold` embargoes only after each test block, from the end of the purge (#134) ([#170](https://github.com/Open-Quant/openquant/pull/170))
- Python binding ergonomics before the API is published (#77) ([#145](https://github.com/Open-Quant/openquant/pull/145))
- `bias_variance_noise` reports real noise only given the noiseless target (#128) ([#140](https://github.com/Open-Quant/openquant/pull/140))
- `ef3m` five-moment variant fits about the mean, so μ₂ can be negative (#115) ([#135](https://github.com/Open-Quant/openquant/pull/135))
- `streaming_hpc` alerts on the CDF of VPIN and weights HHI by volume (#113) ([#133](https://github.com/Open-Quant/openquant/pull/133))
- `feature_importance` and `backtesting_engine` match their AFML references (#94) ([#132](https://github.com/Open-Quant/openquant/pull/132))
- Python bindings keep sub-second timestamps (#87) ([#129](https://github.com/Open-Quant/openquant/pull/129))
- MDA shuffles the test-fold column instead of rotating it (#98) ([#127](https://github.com/Open-Quant/openquant/pull/127))
- `portfolio_optimization` uses simple returns and reports annual risk and Sharpe ratio (#110) ([#126](https://github.com/Open-Quant/openquant/pull/126))
- `sb_bagging` draws each estimator's sample with the sequential bootstrap (#90) ([#125](https://github.com/Open-Quant/openquant/pull/125))
- `feature_diagnostics` fits a real logistic regression (#99) ([#124](https://github.com/Open-Quant/openquant/pull/124))
- Time-decay weights keep one weight per event when starts coincide (#91) ([#122](https://github.com/Open-Quant/openquant/pull/122))
- Conditional drawdown at risk averages the drawdown tail (#102) ([#121](https://github.com/Open-Quant/openquant/pull/121))
- Chu-Stinchcombe-White statistic divides by the standard deviation (#104) ([#120](https://github.com/Open-Quant/openquant/pull/120))
- Hasbrouck's lambda regresses the signed return (#105) ([#119](https://github.com/Open-Quant/openquant/pull/119))
- HCAA allocates down the tree and honours `optimal_num_clusters` (#108) ([#118](https://github.com/Open-Quant/openquant/pull/118))
- ONC keeps the re-clustered partition when it scores higher (#107) ([#117](https://github.com/Open-Quant/openquant/pull/117))
- `ef3m` fit rows report their own error; `fit_m2n` honours `n_runs` ([#116](https://github.com/Open-Quant/openquant/pull/116))
- Nested partitions and the trajectory path cap in the Chapter 20–22 modules ([#114](https://github.com/Open-Quant/openquant/pull/114))
- `efficient_risk` failed on feasible targets ([#111](https://github.com/Open-Quant/openquant/pull/111))
- Weekly and monthly resampling scrambled the price matrix in four modules (#93) ([#96](https://github.com/Open-Quant/openquant/pull/96))
- Invalid arguments return `Err` instead of panicking (#36) ([#84](https://github.com/Open-Quant/openquant/pull/84))
- The constrained mean-variance problems are solved instead of clamping the unconstrained ones ([#82](https://github.com/Open-Quant/openquant/pull/82))
- Daily volatility, event resolution and return attribution match AFML ([#81](https://github.com/Open-Quant/openquant/pull/81))
- Hard-coded HRP, HCAA and ONC answers removed, and the ONC bugs they hid fixed (#75) ([#80](https://github.com/Open-Quant/openquant/pull/80))
- Python matrices are read as rows of observations, not column-major (#74) ([#79](https://github.com/Open-Quant/openquant/pull/79))
- `PurgedKFold::split` leaked: the test window now starts at the first test label's end time (#65) ([#66](https://github.com/Open-Quant/openquant/pull/66))
- The first tick threshold is consumed, so features align with bars (#67) ([#68](https://github.com/Open-Quant/openquant/pull/68))
- Unpurged feature-importance CV can no longer happen silently ([#27](https://github.com/Open-Quant/openquant/pull/27))
- `get_parkinson_vol` spelled correctly in the public API ([#24](https://github.com/Open-Quant/openquant/pull/24))

### Changed

- One `util::stats` module for mean, std_dev, covariance and quantiles (bit-identical results); one shared `dollar_bar_sample.csv` fixture (#38) ([#210](https://github.com/Open-Quant/openquant/pull/210))
- The docs site and README use the Monograph identity (#57) ([#86](https://github.com/Open-Quant/openquant/pull/86))
- Typed errors across the Rust core; the bindings raise the core's message (#35) ([#85](https://github.com/Open-Quant/openquant/pull/85))
- One visual identity: palette, type, logo (#56) ([#72](https://github.com/Open-Quant/openquant/pull/72))
- The Python distribution is named `pyopenquant`, with accurate metadata ([#70](https://github.com/Open-Quant/openquant/pull/70))
- AFML book-scraping tooling removed (#32) ([#69](https://github.com/Open-Quant/openquant/pull/69))
- LazyFrame-native `openquant.data` path and a benchmark scaffold ([#15](https://github.com/Open-Quant/openquant/pull/15))

### Documentation

- Package metadata points at the real docs (rustdoc for the crate, a Changelog URL for Python); README and docs no longer present the PyPI name as decided (#58)
- Rustdoc under `/api/rust/`, a generated Python reference, docstrings and `.pyi` stubs (#54) ([#192](https://github.com/Open-Quant/openquant/pull/192))
- Rustdoc and doctests for the remaining `openquant` modules (#37) ([#180](https://github.com/Open-Quant/openquant/pull/180))
- Rustdoc and doctests for 15 `openquant` modules (#37) ([#144](https://github.com/Open-Quant/openquant/pull/144))
- Contributor and community files; test fixture provenance recorded (#61) ([#136](https://github.com/Open-Quant/openquant/pull/136))
- The vendored pyo3-polars patch documented and guarded with a test (#59) ([#142](https://github.com/Open-Quant/openquant/pull/142))
- Hand-written `hrp`, `hcaa` and `onc` pages; a claim on the `risk_metrics` page corrected ([#109](https://github.com/Open-Quant/openquant/pull/109))
- Hand-written `structural_breaks` and `microstructural_features` pages ([#106](https://github.com/Open-Quant/openquant/pull/106))
- `risk_metrics`, `strategy_risk` and `codependence` pages; a `codependence` panic fixed ([#103](https://github.com/Open-Quant/openquant/pull/103))
- Hand-written backtesting pages (engine, statistics, synthetic) and a phone-width math fix ([#101](https://github.com/Open-Quant/openquant/pull/101))
- Hand-written Chapter 8–9 module pages (feature importance, diagnostics, fingerprint, tuning) ([#100](https://github.com/Open-Quant/openquant/pull/100))
- Hand-written Chapter 5–7 module pages (`fracdiff`, `ensemble_methods`, `cross_validation`) ([#97](https://github.com/Open-Quant/openquant/pull/97))
- Hand-written Chapter 4 module pages (`sampling`, `sample_weights`, `sb_bagging`) ([#92](https://github.com/Open-Quant/openquant/pull/92))
- Hand-written `labeling` and `bet_sizing` pages ([#89](https://github.com/Open-Quant/openquant/pull/89))
- Hand-written Chapter 2 module pages, the `authored` status and the citation gate ([#88](https://github.com/Open-Quant/openquant/pull/88))
- The two serious known defects named on the landing page ([#78](https://github.com/Open-Quant/openquant/pull/78))
- The landing page describes the library, not the documentation (#52) ([#71](https://github.com/Open-Quant/openquant/pull/71))
- The coverage dashboard recomputes itself ([#30](https://github.com/Open-Quant/openquant/pull/30))
- `check:examples` wired into CI, the status badge derived, the information architecture consolidated ([#26](https://github.com/Open-Quant/openquant/pull/26))
- The `get_parkinson_vol` rename propagated into the docs ([#25](https://github.com/Open-Quant/openquant/pull/25))
- The eight setup and workflow pages deliver on their titles ([#22](https://github.com/Open-Quant/openquant/pull/22))
- Every module page says something true and compile-checked ([#21](https://github.com/Open-Quant/openquant/pull/21))
- The API-drift gate sees the whole Rust surface ([#19](https://github.com/Open-Quant/openquant/pull/19))
- The site no longer claims a review that never happened ([#18](https://github.com/Open-Quant/openquant/pull/18))
- Docs site: 13 production redirects fixed, doc gates wired into CI, sitemap emitted ([#17](https://github.com/Open-Quant/openquant/pull/17))
- Notebook-first workflow page on the docs site ([#14](https://github.com/Open-Quant/openquant/pull/14))

### Tests

- Fixtures and inline values regenerated without mlfinlab provenance (#138) ([#147](https://github.com/Open-Quant/openquant/pull/147))
- Measured test-sensitivity audit and reference tests for eight modules (#40) ([#95](https://github.com/Open-Quant/openquant/pull/95))
- Every Python submodule covered and exposed from the package (#39) ([#73](https://github.com/Open-Quant/openquant/pull/73))

### CI, build and tooling

- Release workflow: abi3 wheels for Linux, macOS and Windows plus an sdist, each smoke-tested on Python 3.11 to 3.13; PyPI trusted publishing, `cargo publish` and a GitHub Release with notes from this file, on a `v*` tag only; a dry run from the Actions tab or a packaging pull request (#60)
- The workspace is migrated to Rust edition 2024 ([#200](https://github.com/Open-Quant/openquant/pull/200))
- Rust caching, parallel lint and test jobs, release-mode parallel notebooks, a docs-only skip ([#198](https://github.com/Open-Quant/openquant/pull/198))
- CI gates what it claims to gate (#41) ([#130](https://github.com/Open-Quant/openquant/pull/130))
- Remaining local tooling ignored and the last stale doc lines fixed ([#123](https://github.com/Open-Quant/openquant/pull/123))
- The workspace is clippy-clean under `-D warnings` (#34) ([#64](https://github.com/Open-Quant/openquant/pull/64))
- Repository root cleaned, local tooling ignored, merged branches pruned (#31) ([#63](https://github.com/Open-Quant/openquant/pull/63))
- AI-DLC adopted and the production-readiness backlog recorded ([#62](https://github.com/Open-Quant/openquant/pull/62))
- The documented Python examples run in CI, and the three that were broken fixed ([#29](https://github.com/Open-Quant/openquant/pull/29))
- `ethnum` bumped from 1.5.2 to 1.5.3 so the crate compiles on stable ([#28](https://github.com/Open-Quant/openquant/pull/28))
- `cargo fmt` applied to `pyopenquant` ([#20](https://github.com/Open-Quant/openquant/pull/20))
- Per-function data-processing benchmark metrics ([#16](https://github.com/Open-Quant/openquant/pull/16))
- Beads closure history reconciled with the delivered work ([#13](https://github.com/Open-Quant/openquant/pull/13))

### Dependencies

- `rand` 0.8 → 0.10 and `rand_distr` 0.4 → 0.6, superseding #160. Seeded results change. `seq_bootstrap_with_rng` and `sample_log_uniform` now take a rand 0.10 generator (`R: rand::Rng`, the former `RngCore`), a public API change (#219) ([#225](https://github.com/Open-Quant/openquant/pull/225))
- polars 0.55, PyO3 0.29 and pyo3-polars 0.28 from crates.io; the vendored pyo3-polars patch is gone and Python polars 1.28.1 or later is required (#220) ([#222](https://github.com/Open-Quant/openquant/pull/222))
- The cargo minor/patch group, 4 updates ([#154](https://github.com/Open-Quant/openquant/pull/154))
- The Python minor/patch group, 2 updates ([#152](https://github.com/Open-Quant/openquant/pull/152))
