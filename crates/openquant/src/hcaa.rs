//! Hierarchical Clustering-based Asset Allocation (HCAA): split weight down a hierarchical
//! cluster tree with a choice of risk measure.
//!
//! References: Raffinot (2017), *Hierarchical clustering-based asset allocation*, Journal of
//! Portfolio Management 44(2); AFML Chapter 16 (§16.4, the tree and quasi-diagonalisation,
//! Snippets 16.1–16.2).
//!
//! The tree is built with Ward linkage by default (see [`HcaaLinkage`] for single, complete
//! and average) on the correlation distance `d = sqrt(2 (1 - rho))`. Which
//! matrix is clustered is set by [`HcaaDistance`]: by default `d` itself, pairwise (Mantegna's
//! 1999 distance, which Raffinot builds on, and what mlfinlab's HCAA clusters on); or, with
//! [`HcaaDistance::DistanceOfDistances`], the Euclidean distance between columns of `d`, which
//! is what AFML's Snippet 16.4 clusters on and [`crate::hrp`]'s default. These are the same
//! matrices as HRP's [`HrpDistance`](crate::hrp::HrpDistance) options of the same names (HRP's
//! `d` is half of this one, which does not change the tree); with [`HcaaLinkage::Single`] the
//! trees are HRP's too.
//!
//! Weight starts at 1 at the root. At each of the top `k - 1` merges
//! (`k` = `optimal_num_clusters`) the node's weight is split between its children, the left one receiving a share `alpha`
//! set by `allocation_metric`; below that cut each subtree is one cluster whose weight is
//! shared equally (`"equal_weighting"`) or by inverse variance (every other metric). Each side
//! of a split is scored as its inverse-variance portfolio:
//!
//! | `allocation_metric` | `alpha` (left share) |
//! | --- | --- |
//! | `"minimum_variance"` | `1 - var_L / (var_L + var_R)` |
//! | `"minimum_standard_deviation"` | `1 - sd_L / (sd_L + sd_R)` |
//! | `"expected_shortfall"` | `1 - es_L / (es_L + es_R)` |
//! | `"conditional_drawdown_risk"` | `1 - cdd_L / (cdd_L + cdd_R)` |
//! | `"sharpe_ratio"` | `sr_L / (sr_L + sr_R)` when both are `>= 0` and not both 0; otherwise minimum variance |
//! | `"equal_weighting"` | `0.5` |
//!
//! The Sharpe-ratio share is only meaningful when neither side's Sharpe ratio is negative. With
//! both negative the raw ratio still lies in `[0, 1]` but favours the *worse* side (`-1` against
//! `-3` would give the better, left side 0.25), and with mixed signs it leaves `[0, 1]`. Every
//! such split, and a split where both are 0, uses the minimum-variance share instead.
//!
//! What is **not** implemented: Raffinot's gap-statistic choice of the number of clusters.
//! With `optimal_num_clusters = None` there is no cut and every merge is split down to single
//! assets; pick the count yourself (for example with [`crate::onc`]).
//!
//! Conventions:
//! - Matrices are `T x N`: rows are dates in ascending order, columns are assets in the order
//!   of `asset_names`. Covariance is `N x N` in the same order.
//! - Returns derived from prices are simple returns `p_t / p_{t-1} - 1` (after optional
//!   resampling). Estimated expected returns are **annualised** by 252 periods; covariance and
//!   tail measures are per-period. The 252 assumes daily rows and is intentional: it is a
//!   constant scale that cancels in the `"sharpe_ratio"` split `sr_L / (sr_L + sr_R)`, so the
//!   weights are the same for intraday rows.
//! - `confidence_level` is the **tail probability** (e.g. 0.05) for both tail metrics.
//! - Expected shortfall and conditional drawdown are computed here (on each side's
//!   inverse-variance portfolio), not by [`crate::risk_metrics`]. Expected shortfall is returned
//!   as the negated mean of returns at or below a nearest-quantile threshold, so it can be
//!   negative for an all-positive tail. Drawdown is relative to the running peak of a wealth
//!   curve starting at 1. These differ from the sign, quantile and absolute-drawdown
//!   conventions of `risk_metrics`. Zero risks on both sides split weight equally;
//!   ES has no negative-risk fallback.
//!
//! ```
//! use nalgebra::DMatrix;
//! use openquant::hcaa::{HcaaError, HierarchicalClusteringAssetAllocation};
//!
//! # fn main() -> Result<(), HcaaError> {
//! // a and b are correlated (0.8), c is independent and more volatile.
//! let covariance = DMatrix::from_row_slice(
//!     3,
//!     3,
//!     &[0.010, 0.016, 0.000, 0.016, 0.040, 0.000, 0.000, 0.000, 0.090],
//! );
//! let names: Vec<String> = ["a", "b", "c"].map(String::from).to_vec();
//! let mut model = HierarchicalClusteringAssetAllocation::new("mean");
//! model.allocate(
//!     &names, None, None, Some(&covariance), None, "minimum_variance", 0.05, None, None,
//! )?;
//!
//! // The root splits c from {a, b}. {a, b} as an inverse-variance portfolio (0.8, 0.2) has
//! // variance 0.01312, so c gets 0.01312 / (0.01312 + 0.09).
//! assert_eq!(model.ordered_indices, vec![2, 0, 1]);
//! assert!((model.weights[2] - 0.01312 / 0.10312).abs() < 1e-12);
//! assert!((model.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
//! # Ok(())
//! # }
//! ```

use crate::util::linkage::{
    distance_of_distances, linkage_children, quasi_diagonalization, Linkage,
};
use crate::util::resample::{freq_step, resample_prices};
use crate::util::stats::{self, QuantileMethod};
use nalgebra::DMatrix;

/// Errors returned by [`HierarchicalClusteringAssetAllocation::allocate`].
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum HcaaError {
    /// Missing or unusable data. Returned when no prices, returns or covariance are supplied;
    /// when `asset_names` is empty; when prices have fewer than two rows (after resampling) or a
    /// zero price is divided by; when a covariance must be estimated from fewer than two return
    /// rows; and when a covariance diagonal entry is not strictly positive.
    #[error("no data: supply asset prices or returns")]
    NoData,
    /// Supplied or derived data consumed by the allocation contains a NaN or infinity.
    #[error("{0} must contain only finite values")]
    NonFiniteInput(&'static str),
    /// `allocation_metric` is not one of the six supported names.
    #[error("unknown allocation metric: {0}")]
    UnknownAllocationMetric(String),
    /// The expected-returns method given to
    /// [`HierarchicalClusteringAssetAllocation::new`] is neither `"mean"` nor `"exponential"`
    /// (checked only when it is needed).
    #[error("unknown returns method: {0}")]
    UnknownReturns(String),
    /// `"sharpe_ratio"` was requested with neither `expected_asset_returns` nor a return
    /// history (`asset_returns` or `asset_prices`) to estimate them from.
    #[error("the sharpe_ratio metric needs expected returns")]
    MissingExpectedReturnsForSharpe,
    /// A tail metric (`"expected_shortfall"` or `"conditional_drawdown_risk"`) was requested
    /// without a return history (neither returns nor prices).
    #[error("tail-risk metrics need asset returns")]
    MissingReturnsForTailRisk,
    /// Input shapes disagree; the message names which.
    #[error("dimension mismatch: {0}")]
    DimensionMismatch(&'static str),
    /// `optimal_num_clusters` is zero or exceeds the number of assets.
    #[error(
        "optimal_num_clusters must be between 1 and {assets} (the asset count), got {requested}"
    )]
    InvalidNumClusters {
        /// The requested number of clusters.
        requested: usize,
        /// The number of assets.
        assets: usize,
    },
    /// A distance name given to [`HcaaDistance`]'s `FromStr` is not `"correlation"` or
    /// `"distance_of_distances"`.
    #[error("unknown distance: {0} (expected \"correlation\" or \"distance_of_distances\")")]
    UnknownDistance(String),
    /// A linkage name given to [`HcaaLinkage`]'s `FromStr` is not `"single"`, `"complete"`,
    /// `"average"` or `"ward"`.
    #[error("unknown linkage: {0} (expected \"single\", \"complete\", \"average\" or \"ward\")")]
    UnknownLinkage(String),
}

/// Which distance the tree is built on.
///
/// Both start from the correlation distance `d_ij = sqrt(2 (1 - rho_ij))`. The options and
/// their names match [`HrpDistance`](crate::hrp::HrpDistance), but the default differs: HCAA
/// keeps the pairwise tree its references use, HRP follows AFML's Snippet 16.4.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HcaaDistance {
    /// Cluster on `d` itself, as a pairwise distance matrix. The default: this is Mantegna's
    /// (1999) correlation distance, which Raffinot (2017) builds on, and what mlfinlab's HCAA
    /// clusters on (`linkage(squareform(d))`).
    #[default]
    Correlation,
    /// Cluster on the Euclidean distance between columns of `d`,
    /// `d~_ij = sqrt(sum_n (d_ni - d_nj)^2)`: two assets are close when they are at similar
    /// distances from every asset. This is AFML §16.4.1's second step (Snippet 16.4), the
    /// default of [`crate::hrp`], and what the R package HierPortfolios' HCAA clusters on.
    DistanceOfDistances,
}

impl std::str::FromStr for HcaaDistance {
    type Err = HcaaError;

    /// Parses `"correlation"` or `"distance_of_distances"` (case-insensitive).
    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name.to_ascii_lowercase().as_str() {
            "correlation" => Ok(Self::Correlation),
            "distance_of_distances" => Ok(Self::DistanceOfDistances),
            _ => Err(HcaaError::UnknownDistance(name.to_string())),
        }
    }
}

/// How the distance between two clusters is measured when the tree is built.
///
/// Each step of the tree merges the two closest clusters; the linkage defines "closest" from the
/// distances between their assets (whichever matrix [`HcaaDistance`] chose). The updates are
/// scipy's (`scipy.cluster.hierarchy.linkage` with `method=` the lower-case name), and the trees
/// are pinned against scipy in `tests/fixtures/hcaa/generate.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HcaaLinkage {
    /// Nearest pair: the smallest distance between a member of one cluster and a member of the
    /// other. The tree of [`crate::hrp`] (AFML Snippet 16.4). Prone to chaining: assets join a
    /// growing cluster one at a time, which makes the tree deep and lopsided.
    Single,
    /// Farthest pair: the largest distance between members. Compact clusters of similar
    /// diameter.
    Complete,
    /// Mean distance over all pairs of members (UPGMA): between single and complete.
    Average,
    /// Ward's minimum-variance criterion, scipy's `method="ward"` (R's `ward.D2`): merge the
    /// pair whose union least increases the within-cluster sum of squares. The default: the
    /// published method and its reference implementations (mlfinlab, R HierPortfolios,
    /// jduarte00) use Ward. It builds compact, similar-sized clusters, where single linkage
    /// chains and can give one asset a large share under `"equal_weighting"` or
    /// `"minimum_standard_deviation"`. On universes with many near-copies of one exposure
    /// (share classes, several trackers of one index) Ward isolates that group at the root and
    /// can give it about half the capital under those two metrics; deduplicate the universe,
    /// use `"minimum_variance"`, or choose [`Complete`](Self::Complete) or
    /// [`Single`](Self::Single). `Single` reproduces this module's results from before #197.
    /// The distances are treated as Euclidean, which they are:
    /// `sqrt(2 (1 - rho_ij))` is the Euclidean distance between the two assets' standardised
    /// return series (scaled to unit length), and the distance of distances is Euclidean by
    /// construction.
    #[default]
    Ward,
}

impl std::str::FromStr for HcaaLinkage {
    type Err = HcaaError;

    /// Parses `"single"`, `"complete"`, `"average"` or `"ward"` (case-insensitive).
    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name.to_ascii_lowercase().as_str() {
            "single" => Ok(Self::Single),
            "complete" => Ok(Self::Complete),
            "average" => Ok(Self::Average),
            "ward" => Ok(Self::Ward),
            _ => Err(HcaaError::UnknownLinkage(name.to_string())),
        }
    }
}

impl From<HcaaLinkage> for Linkage {
    fn from(linkage: HcaaLinkage) -> Self {
        match linkage {
            HcaaLinkage::Single => Linkage::Single,
            HcaaLinkage::Complete => Linkage::Complete,
            HcaaLinkage::Average => Linkage::Average,
            HcaaLinkage::Ward => Linkage::Ward,
        }
    }
}

/// HCAA allocator; call [`allocate`](Self::allocate), then read the public fields.
///
/// The fields are empty until the first successful `allocate` and are overwritten by each
/// successful call; a call that returns an error leaves them as they were.
#[derive(Debug, Clone)]
pub struct HierarchicalClusteringAssetAllocation {
    /// Portfolio weights, one per asset in `asset_names` order; non-negative and summing to 1.
    pub weights: Vec<f64>,
    /// Asset indices in quasi-diagonal (dendrogram leaf) order.
    pub ordered_indices: Vec<usize>,
    /// The tree's merges in SciPy linkage convention: row `i` merges the two listed nodes
    /// (smaller id first) into node `N + i`, where ids below `N` are assets.
    pub clusters: Vec<[usize; 2]>,
    /// The distance the tree is built on; set it before calling [`allocate`](Self::allocate)
    /// (or build with [`with_distance`](Self::with_distance)).
    pub distance: HcaaDistance,
    /// The linkage the tree is built with; set it before calling [`allocate`](Self::allocate)
    /// (or build with [`with_linkage`](Self::with_linkage)).
    pub linkage: HcaaLinkage,
    calculate_expected_returns: String,
}

impl Default for HierarchicalClusteringAssetAllocation {
    fn default() -> Self {
        Self::new("mean")
    }
}

impl HierarchicalClusteringAssetAllocation {
    /// Create an allocator that estimates expected returns (for `"sharpe_ratio"` from prices)
    /// with `calculate_expected_returns`: `"mean"` (annualised mean of per-period returns) or
    /// `"exponential"` (annualised exponentially weighted mean, span 500, newest weighted
    /// most). Matching is case-insensitive; an unknown name is only rejected when it is used,
    /// with [`HcaaError::UnknownReturns`]. [`Default`] uses `"mean"`.
    pub fn new(calculate_expected_returns: &str) -> Self {
        Self {
            weights: Vec::new(),
            ordered_indices: Vec::new(),
            clusters: Vec::new(),
            distance: HcaaDistance::default(),
            linkage: HcaaLinkage::default(),
            calculate_expected_returns: calculate_expected_returns.to_string(),
        }
    }

    /// Returns this allocator set to cluster on `distance` (the default is
    /// [`HcaaDistance::Correlation`]).
    ///
    /// ```
    /// use openquant::hcaa::{HcaaDistance, HierarchicalClusteringAssetAllocation};
    ///
    /// let model = HierarchicalClusteringAssetAllocation::new("mean")
    ///     .with_distance(HcaaDistance::DistanceOfDistances);
    /// assert_eq!(model.distance, HcaaDistance::DistanceOfDistances);
    /// assert_eq!("correlation".parse(), Ok(HcaaDistance::Correlation));
    /// ```
    pub fn with_distance(mut self, distance: HcaaDistance) -> Self {
        self.distance = distance;
        self
    }

    /// Returns this allocator set to build its tree with `linkage` (the default is
    /// [`HcaaLinkage::Ward`]).
    ///
    /// ```
    /// use openquant::hcaa::{HcaaLinkage, HierarchicalClusteringAssetAllocation};
    ///
    /// let model = HierarchicalClusteringAssetAllocation::new("mean")
    ///     .with_linkage(HcaaLinkage::Average);
    /// assert_eq!(model.linkage, HcaaLinkage::Average);
    /// assert_eq!("Single".parse(), Ok(HcaaLinkage::Single));
    /// assert_eq!(HierarchicalClusteringAssetAllocation::default().linkage, HcaaLinkage::Ward);
    /// ```
    pub fn with_linkage(mut self, linkage: HcaaLinkage) -> Self {
        self.linkage = linkage;
        self
    }

    /// Compute HCAA weights (Raffinot 2017) and store them with the tree in `self`.
    ///
    /// Arguments:
    /// - `asset_names` — one name per asset; its length `N` fixes the asset count and order.
    /// - `asset_prices` — optional `T x N` price matrix (rows ascending in time). Used only
    ///   when `asset_returns` is `None`; converted to simple returns after resampling.
    /// - `asset_returns` — optional `T x N` matrix of per-period returns; takes precedence
    ///   over prices.
    /// - `covariance_matrix` — optional `N x N` covariance; if `None` it is the sample
    ///   covariance (denominator `T - 1`) of the returns.
    /// - `expected_asset_returns` — `N` expected returns for `"sharpe_ratio"`; if `None` they
    ///   are estimated (annualised by 252) from the return history, `asset_returns` or the
    ///   returns of `asset_prices`. Ignored by other metrics.
    /// - `allocation_metric` — one of `"minimum_variance"`, `"minimum_standard_deviation"`,
    ///   `"sharpe_ratio"`, `"equal_weighting"`, `"expected_shortfall"`,
    ///   `"conditional_drawdown_risk"` (see the [module table](self)).
    /// - `confidence_level` — tail probability for the two tail metrics (e.g. 0.05); not
    ///   validated, clamped into `[0, 1]` when the quantile is taken (nearest-rank, rounded).
    /// - `optimal_num_clusters` — where to cut the tree, in `1..=N`; `None` means `N` (no cut).
    /// - `resample_by` — for prices only: `"W"`/`"week"`/`"weekly"` keeps every 5th row,
    ///   `"M"`/`"month"`/`"monthly"` every 21st (the last row of each block; case-insensitive);
    ///   anything else keeps every row.
    ///
    /// A split whose `alpha` is not finite uses 0.5; `alpha` is clamped to `[0, 1]`.
    ///
    /// # Errors
    ///
    /// - [`HcaaError::NoData`] if prices, returns and covariance are all `None`, or
    ///   `asset_names` is empty, or prices have fewer than two rows after resampling or a zero
    ///   price in a denominator, or the covariance must be estimated from fewer than two
    ///   return rows, or a covariance diagonal entry is `<= 0`.
    /// - [`HcaaError::NonFiniteInput`] if the covariance, consumed prices or returns,
    ///   or expected returns used by Sharpe contain a NaN or infinity. Covariance and
    ///   expected returns are checked even when estimated internally.
    /// - [`HcaaError::UnknownAllocationMetric`] for an unsupported `allocation_metric`.
    /// - [`HcaaError::DimensionMismatch`] if the (non-empty) returns do not have `N` columns,
    ///   the covariance is not `N x N`, or `expected_asset_returns` does not have length `N`
    ///   (checked only for `"sharpe_ratio"`).
    /// - [`HcaaError::MissingExpectedReturnsForSharpe`] for `"sharpe_ratio"` with neither
    ///   `expected_asset_returns` nor a return history (only a covariance matrix).
    /// - [`HcaaError::UnknownReturns`] if expected returns must be estimated and the method
    ///   given to [`new`](Self::new) is unknown.
    /// - [`HcaaError::MissingReturnsForTailRisk`] for a tail metric without a return history.
    /// - [`HcaaError::InvalidNumClusters`] if `optimal_num_clusters` is `Some(0)` or exceeds
    ///   `N`.
    ///
    /// ```
    /// use nalgebra::DMatrix;
    /// use openquant::hcaa::{HcaaError, HierarchicalClusteringAssetAllocation};
    ///
    /// let covariance = DMatrix::from_row_slice(
    ///     3,
    ///     3,
    ///     &[0.010, 0.016, 0.000, 0.016, 0.040, 0.000, 0.000, 0.000, 0.090],
    /// );
    /// let names: Vec<String> = ["a", "b", "c"].map(String::from).to_vec();
    /// let mut model = HierarchicalClusteringAssetAllocation::default();
    /// let metric = "minimum_standard_deviation";
    ///
    /// // No cut: the root splits c from {a, b} by standard deviation (0.3 vs sqrt(0.01312)),
    /// // then {a, b} is split by standard deviation too (0.1 vs 0.2: 2/3 to a).
    /// model.allocate(&names, None, None, Some(&covariance), None, metric, 0.05, None, None)?;
    /// let expected = [0.482459, 0.241230, 0.276311];
    /// for (w, e) in model.weights.iter().zip(expected) {
    ///     assert!((w - e).abs() < 1e-6);
    /// }
    ///
    /// // Cut into two clusters: {a, b} is one cluster, shared by inverse variance (0.8, 0.2).
    /// model.allocate(&names, None, None, Some(&covariance), None, metric, 0.05, Some(2), None)?;
    /// let expected = [0.578951, 0.144738, 0.276311];
    /// for (w, e) in model.weights.iter().zip(expected) {
    ///     assert!((w - e).abs() < 1e-6);
    /// }
    ///
    /// // Tail metrics need a return history, not just a covariance matrix.
    /// assert_eq!(
    ///     model.allocate(
    ///         &names, None, None, Some(&covariance), None, "expected_shortfall", 0.05, None, None,
    ///     ),
    ///     Err(HcaaError::MissingReturnsForTailRisk)
    /// );
    /// # Ok::<(), HcaaError>(())
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn allocate(
        &mut self,
        asset_names: &[String],
        asset_prices: Option<&DMatrix<f64>>,
        asset_returns: Option<&DMatrix<f64>>,
        covariance_matrix: Option<&DMatrix<f64>>,
        expected_asset_returns: Option<&[f64]>,
        allocation_metric: &str,
        confidence_level: f64,
        optimal_num_clusters: Option<usize>,
        resample_by: Option<&str>,
    ) -> Result<(), HcaaError> {
        if asset_prices.is_none() && asset_returns.is_none() && covariance_matrix.is_none() {
            return Err(HcaaError::NoData);
        }
        if !matches!(
            allocation_metric,
            "minimum_variance"
                | "minimum_standard_deviation"
                | "sharpe_ratio"
                | "equal_weighting"
                | "expected_shortfall"
                | "conditional_drawdown_risk"
        ) {
            return Err(HcaaError::UnknownAllocationMetric(allocation_metric.to_string()));
        }
        let n_assets = asset_names.len();
        if n_assets == 0 {
            return Err(HcaaError::NoData);
        }

        let tail_metric =
            matches!(allocation_metric, "expected_shortfall" | "conditional_drawdown_risk");
        let needs_history = covariance_matrix.is_none()
            || tail_metric
            || (allocation_metric == "sharpe_ratio" && expected_asset_returns.is_none());
        let returns_owned = if let Some(r) = asset_returns {
            r.clone_owned()
        } else if let Some(p) = asset_prices {
            let step = freq_step(resample_by);
            let sampled = resample_prices(p, step);
            if needs_history {
                require_finite(sampled.iter(), "asset_prices")?;
            }
            returns_from_prices(&sampled)?
        } else {
            DMatrix::zeros(0, n_assets)
        };
        if returns_owned.ncols() != n_assets && returns_owned.nrows() > 0 {
            return Err(HcaaError::DimensionMismatch(
                "asset_returns columns != asset_names length",
            ));
        }

        if needs_history {
            require_finite(returns_owned.iter(), "asset_returns")?;
        }

        let covariance_owned = if let Some(cov) = covariance_matrix {
            cov.clone_owned()
        } else {
            covariance(&returns_owned)?
        };
        if covariance_owned.nrows() != n_assets || covariance_owned.ncols() != n_assets {
            return Err(HcaaError::DimensionMismatch(
                "covariance matrix dimensions must equal number of assets",
            ));
        }

        require_finite(covariance_owned.iter(), "covariance")?;

        let expected_owned = if allocation_metric == "sharpe_ratio" {
            if let Some(mu) = expected_asset_returns {
                if mu.len() != n_assets {
                    return Err(HcaaError::DimensionMismatch(
                        "expected_asset_returns length != asset_names length",
                    ));
                }
                mu.to_vec()
            } else if returns_owned.nrows() == 0 {
                return Err(HcaaError::MissingExpectedReturnsForSharpe);
            } else if self.calculate_expected_returns.eq_ignore_ascii_case("mean") {
                mean_expected_returns(&returns_owned)
            } else if self.calculate_expected_returns.eq_ignore_ascii_case("exponential") {
                exponential_expected_returns(&returns_owned, 500)
            } else {
                return Err(HcaaError::UnknownReturns(self.calculate_expected_returns.clone()));
            }
        } else {
            vec![0.0; n_assets]
        };

        if allocation_metric == "sharpe_ratio" {
            require_finite(expected_owned.iter(), "expected_asset_returns")?;
        }

        if tail_metric && returns_owned.nrows() == 0 {
            return Err(HcaaError::MissingReturnsForTailRisk);
        }

        let num_clusters = optimal_num_clusters.unwrap_or(n_assets);
        if num_clusters == 0 || num_clusters > n_assets {
            return Err(HcaaError::InvalidNumClusters {
                requested: num_clusters,
                assets: n_assets,
            });
        }

        let distances = corr_to_distances(&cov2corr(&covariance_owned)?);
        let method = Linkage::from(self.linkage);
        self.clusters = match self.distance {
            HcaaDistance::Correlation => linkage_children(&distances, method),
            HcaaDistance::DistanceOfDistances => {
                linkage_children(&distance_of_distances(&distances), method)
            }
        };
        self.ordered_indices = quasi_diagonalization(n_assets, &self.clusters, 2 * n_assets - 2);
        let inputs = MetricInputs {
            expected: &expected_owned,
            returns: &returns_owned,
            cov: &covariance_owned,
            metric: allocation_metric,
            confidence_level,
        };
        let mut weights = vec![0.0; n_assets];
        allocate_down_tree(
            &self.clusters,
            n_assets,
            num_clusters,
            2 * n_assets - 2,
            1.0,
            &inputs,
            &mut weights,
        )?;
        self.weights = weights;

        Ok(())
    }
}

fn require_finite<'a>(
    mut values: impl Iterator<Item = &'a f64>,
    name: &'static str,
) -> Result<(), HcaaError> {
    if values.all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(HcaaError::NonFiniteInput(name))
    }
}

fn returns_from_prices(prices: &DMatrix<f64>) -> Result<DMatrix<f64>, HcaaError> {
    if prices.nrows() < 2 {
        return Err(HcaaError::NoData);
    }
    let rows = prices.nrows();
    let cols = prices.ncols();
    let mut out = DMatrix::zeros(rows - 1, cols);
    for r in 1..rows {
        for c in 0..cols {
            let prev = prices[(r - 1, c)];
            if prev == 0.0 {
                return Err(HcaaError::NoData);
            }
            out[(r - 1, c)] = prices[(r, c)] / prev - 1.0;
        }
    }
    Ok(out)
}

fn covariance(returns: &DMatrix<f64>) -> Result<DMatrix<f64>, HcaaError> {
    stats::covariance(returns).ok_or(HcaaError::NoData)
}

fn mean_expected_returns(returns: &DMatrix<f64>) -> Vec<f64> {
    let rows = returns.nrows();
    let cols = returns.ncols();
    if rows == 0 {
        return vec![0.0; cols];
    }
    (0..cols).map(|c| returns.column(c).sum() / rows as f64 * 252.0).collect()
}

fn exponential_expected_returns(returns: &DMatrix<f64>, span: usize) -> Vec<f64> {
    let rows = returns.nrows();
    let cols = returns.ncols();
    if rows == 0 {
        return vec![0.0; cols];
    }
    let alpha = 2.0 / (span as f64 + 1.0);
    let mut out = vec![0.0; cols];
    for c in 0..cols {
        let mut weight = 1.0;
        let mut num = 0.0;
        let mut denom = 0.0;
        for r in (0..rows).rev() {
            num += weight * returns[(r, c)];
            denom += weight;
            weight *= 1.0 - alpha;
        }
        out[c] = if denom > 0.0 { num / denom * 252.0 } else { 0.0 };
    }
    out
}

fn cov2corr(covariance: &DMatrix<f64>) -> Result<DMatrix<f64>, HcaaError> {
    let n = covariance.nrows();
    if n == 0 || covariance.ncols() != n {
        return Err(HcaaError::DimensionMismatch("covariance must be square and non-empty"));
    }
    let mut corr = DMatrix::zeros(n, n);
    let mut std = vec![0.0; n];
    for i in 0..n {
        let v = covariance[(i, i)];
        if v <= 0.0 {
            return Err(HcaaError::NoData);
        }
        std[i] = v.sqrt();
    }
    for i in 0..n {
        for j in 0..n {
            corr[(i, j)] = covariance[(i, j)] / (std[i] * std[j]);
        }
    }
    Ok(corr)
}

/// `d_ij = sqrt(2 (1 - rho_ij))`, with `rho` clamped to `[-1, 1]`.
fn corr_to_distances(corr: &DMatrix<f64>) -> DMatrix<f64> {
    corr.map(|c| (2.0 * (1.0 - c.clamp(-1.0, 1.0))).max(0.0).sqrt())
}

fn inverse_variance_weights(cov: &DMatrix<f64>, indices: &[usize]) -> Result<Vec<f64>, HcaaError> {
    let mut inv_diag: Vec<f64> = Vec::with_capacity(indices.len());
    for &i in indices {
        let v = cov[(i, i)];
        if v <= 0.0 {
            return Err(HcaaError::NoData);
        }
        inv_diag.push(1.0 / v);
    }
    let mut sum: f64 = inv_diag.iter().sum();
    if sum.is_infinite() {
        // Preserve the usual arithmetic unless taking or summing reciprocals
        // overflowed. Scaling by the smallest variance keeps each term <= 1.
        let min_var = indices.iter().map(|&i| cov[(i, i)]).fold(f64::INFINITY, f64::min);
        for (inv, &i) in inv_diag.iter_mut().zip(indices) {
            *inv = min_var / cov[(i, i)];
        }
        sum = inv_diag.iter().sum();
    }
    if sum <= 0.0 {
        return Err(HcaaError::NoData);
    }
    Ok(inv_diag.into_iter().map(|x| x / sum).collect())
}

fn cluster_variance(cov: &DMatrix<f64>, indices: &[usize]) -> Result<f64, HcaaError> {
    let w = inverse_variance_weights(cov, indices)?;
    let mut v = 0.0;
    for (ii, &i) in indices.iter().enumerate() {
        for (jj, &j) in indices.iter().enumerate() {
            v += w[ii] * cov[(i, j)] * w[jj];
        }
    }
    Ok(v.max(0.0))
}

fn cluster_sharpe(
    expected: &[f64],
    cov: &DMatrix<f64>,
    indices: &[usize],
) -> Result<f64, HcaaError> {
    let w = inverse_variance_weights(cov, indices)?;
    let mut mu = 0.0;
    for (ii, &i) in indices.iter().enumerate() {
        mu += w[ii] * expected[i];
    }
    let var = cluster_variance(cov, indices)?;
    if var <= 0.0 {
        Ok(0.0)
    } else {
        Ok(mu / var.sqrt())
    }
}

/// Nearest-rank quantile ([`QuantileMethod::Nearest`]), 0 for no values.
fn quantile(values: &[f64], q: f64) -> f64 {
    stats::quantile(values, q, QuantileMethod::Nearest).unwrap_or(0.0)
}

fn cluster_expected_shortfall(
    returns: &DMatrix<f64>,
    cov: &DMatrix<f64>,
    confidence_level: f64,
    indices: &[usize],
) -> Result<f64, HcaaError> {
    let w = inverse_variance_weights(cov, indices)?;
    let mut portfolio_returns = Vec::with_capacity(returns.nrows());
    for r in 0..returns.nrows() {
        let mut v = 0.0;
        for (ii, &idx) in indices.iter().enumerate() {
            v += returns[(r, idx)] * w[ii];
        }
        portfolio_returns.push(v);
    }
    let threshold = quantile(&portfolio_returns, confidence_level);
    let tail: Vec<f64> = portfolio_returns.into_iter().filter(|x| *x <= threshold).collect();
    if tail.is_empty() {
        return Ok(0.0);
    }
    Ok(-tail.iter().sum::<f64>() / tail.len() as f64)
}

fn cluster_conditional_drawdown(
    returns: &DMatrix<f64>,
    cov: &DMatrix<f64>,
    confidence_level: f64,
    indices: &[usize],
) -> Result<f64, HcaaError> {
    let w = inverse_variance_weights(cov, indices)?;
    let mut wealth = Vec::with_capacity(returns.nrows() + 1);
    wealth.push(1.0);
    for r in 0..returns.nrows() {
        let mut ret = 0.0;
        for (ii, &idx) in indices.iter().enumerate() {
            ret += returns[(r, idx)] * w[ii];
        }
        let next = wealth.last().copied().unwrap_or(1.0) * (1.0 + ret);
        wealth.push(next);
    }
    let mut peak = wealth[0];
    let mut drawdowns = Vec::with_capacity(wealth.len());
    for v in wealth {
        if v > peak {
            peak = v;
        }
        let dd = if peak > 0.0 { (peak - v) / peak } else { 0.0 };
        drawdowns.push(dd);
    }
    let threshold = quantile(&drawdowns, 1.0 - confidence_level);
    let tail: Vec<f64> = drawdowns.into_iter().filter(|x| *x >= threshold).collect();
    if tail.is_empty() {
        return Ok(0.0);
    }
    Ok(tail.iter().sum::<f64>() / tail.len() as f64)
}

/// What a split needs to score each side.
struct MetricInputs<'a> {
    expected: &'a [f64],
    returns: &'a DMatrix<f64>,
    cov: &'a DMatrix<f64>,
    metric: &'a str,
    confidence_level: f64,
}

fn scaled_shares(left: f64, right: f64) -> (f64, f64) {
    let scale = left.max(right);
    let (left, right) = (left / scale, right / scale);
    let total = left + right;
    // Compute both shares: subtracting a rounded 1 would erase a small weight.
    (left / total, right / total)
}

fn complement_shares(left: f64) -> (f64, f64) {
    // No absolute epsilon: it would make splits depend on scale. Two zero risks
    // produce 0 / 0 and retain the equal allocation.
    let left = if left.is_finite() { left.clamp(0.0, 1.0) } else { 0.5 };
    (left, 1.0 - left)
}

fn minimum_variance_split(left: f64, right: f64) -> (f64, f64) {
    let total = left + right;
    if total.is_infinite() && left.is_finite() && right.is_finite() {
        // A child receives the share proportional to its sibling's variance.
        scaled_shares(right, left)
    } else {
        complement_shares(1.0 - left / total)
    }
}

/// The shares of a node's weight that go to its left and right children.
fn split_shares(
    left: &[usize],
    right: &[usize],
    m: &MetricInputs,
) -> Result<(f64, f64), HcaaError> {
    let left_var = cluster_variance(m.cov, left)?;
    let right_var = cluster_variance(m.cov, right)?;
    let alloc_factor = match m.metric {
        "minimum_variance" => return Ok(minimum_variance_split(left_var, right_var)),
        "minimum_standard_deviation" => {
            let left_sd = left_var.sqrt();
            let right_sd = right_var.sqrt();
            1.0 - left_sd / (left_sd + right_sd)
        }
        "sharpe_ratio" => {
            let left_sr = cluster_sharpe(m.expected, m.cov, left)?;
            let right_sr = cluster_sharpe(m.expected, m.cov, right)?;
            // The share is only meaningful with no negative Sharpe ratio: two negatives
            // give a ratio in [0, 1] that favours the worse side (#185).
            let total = left_sr + right_sr;
            if left_sr >= 0.0 && right_sr >= 0.0 && total > 0.0 {
                if total.is_infinite() && left_sr.is_finite() && right_sr.is_finite() {
                    return Ok(scaled_shares(left_sr, right_sr));
                } else {
                    left_sr / total
                }
            } else {
                return Ok(minimum_variance_split(left_var, right_var));
            }
        }
        "expected_shortfall" => {
            let left_es = cluster_expected_shortfall(m.returns, m.cov, m.confidence_level, left)?;
            let right_es = cluster_expected_shortfall(m.returns, m.cov, m.confidence_level, right)?;
            1.0 - left_es / (left_es + right_es)
        }
        "conditional_drawdown_risk" => {
            let left_cdd =
                cluster_conditional_drawdown(m.returns, m.cov, m.confidence_level, left)?;
            let right_cdd =
                cluster_conditional_drawdown(m.returns, m.cov, m.confidence_level, right)?;
            1.0 - left_cdd / (left_cdd + right_cdd)
        }
        _ => 0.5,
    };
    Ok(complement_shares(alloc_factor))
}

/// Hand `weight` down the dendrogram from `node`. The top `num_clusters - 1` merges are split
/// between their two children by the metric; below that cut each node is one cluster, whose
/// weight is shared equally (`equal_weighting`) or by inverse variance (every other metric, the
/// portfolio the metrics assume inside a cluster).
fn allocate_down_tree(
    children: &[[usize; 2]],
    n_assets: usize,
    num_clusters: usize,
    node: usize,
    weight: f64,
    m: &MetricInputs,
    weights: &mut [f64],
) -> Result<(), HcaaError> {
    if node < n_assets {
        weights[node] = weight;
        return Ok(());
    }
    let row = node - n_assets;
    if row + num_clusters >= n_assets {
        let [left, right] = children[row];
        let (left_share, right_share) = split_shares(
            &quasi_diagonalization(n_assets, children, left),
            &quasi_diagonalization(n_assets, children, right),
            m,
        )?;
        allocate_down_tree(
            children,
            n_assets,
            num_clusters,
            left,
            weight * left_share,
            m,
            weights,
        )?;
        return allocate_down_tree(
            children,
            n_assets,
            num_clusters,
            right,
            weight * right_share,
            m,
            weights,
        );
    }
    let members = quasi_diagonalization(n_assets, children, node);
    let within = if m.metric == "equal_weighting" {
        vec![1.0 / members.len() as f64; members.len()]
    } else {
        inverse_variance_weights(m.cov, &members)?
    };
    for (&asset, w) in members.iter().zip(within) {
        weights[asset] = weight * w;
    }
    Ok(())
}
