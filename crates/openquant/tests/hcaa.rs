use csv::ReaderBuilder;
use nalgebra::DMatrix;
use openquant::hcaa::{HcaaError, HierarchicalClusteringAssetAllocation};
use std::path::Path;

fn load_prices_and_names() -> (DMatrix<f64>, Vec<String>) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/portfolio_optimization/stock_prices.csv");
    let mut rdr = ReaderBuilder::new().has_headers(true).from_path(path).unwrap();
    let headers = rdr.headers().unwrap().clone();
    let names: Vec<String> = headers.iter().skip(1).map(|s| s.to_string()).collect();

    let mut rows: Vec<Vec<f64>> = Vec::new();
    for rec in rdr.records() {
        let row = rec.unwrap();
        rows.push(row.iter().skip(1).map(|x| x.parse::<f64>().unwrap()).collect::<Vec<f64>>());
    }
    let nrows = rows.len();
    let ncols = rows[0].len();
    let flat: Vec<f64> = rows.into_iter().flat_map(|r| r.into_iter()).collect();
    (DMatrix::from_row_slice(nrows, ncols, &flat), names)
}

fn returns_from_prices(prices: &DMatrix<f64>) -> DMatrix<f64> {
    let mut out = DMatrix::zeros(prices.nrows() - 1, prices.ncols());
    for r in 1..prices.nrows() {
        for c in 0..prices.ncols() {
            out[(r - 1, c)] = prices[(r, c)] / prices[(r - 1, c)] - 1.0;
        }
    }
    out
}

fn covariance(returns: &DMatrix<f64>) -> DMatrix<f64> {
    let rows = returns.nrows();
    let cols = returns.ncols();
    let means: Vec<f64> = (0..cols).map(|c| returns.column(c).sum() / rows as f64).collect();
    let mut cov = DMatrix::zeros(cols, cols);
    for i in 0..cols {
        for j in i..cols {
            let mut s = 0.0;
            for r in 0..rows {
                s += (returns[(r, i)] - means[i]) * (returns[(r, j)] - means[j]);
            }
            s /= (rows - 1) as f64;
            cov[(i, j)] = s;
            cov[(j, i)] = s;
        }
    }
    cov
}

fn assert_basic_weights(weights: &[f64], n_assets: usize) {
    assert_eq!(weights.len(), n_assets);
    assert!(weights.iter().all(|w| *w >= 0.0));
    let sum: f64 = weights.iter().sum();
    assert!((sum - 1.0).abs() < 1e-6, "sum={sum}");
}

#[test]
fn test_hcaa_equal_weight() {
    let (prices, names) = load_prices_and_names();
    let mut hcaa = HierarchicalClusteringAssetAllocation::default();
    hcaa.allocate(&names, Some(&prices), None, None, None, "equal_weighting", 0.05, Some(5), None)
        .unwrap();
    assert_basic_weights(&hcaa.weights, names.len());
}

#[test]
fn test_hcaa_min_variance() {
    let (prices, names) = load_prices_and_names();
    let mut hcaa = HierarchicalClusteringAssetAllocation::default();
    hcaa.allocate(&names, Some(&prices), None, None, None, "minimum_variance", 0.05, Some(5), None)
        .unwrap();
    assert_basic_weights(&hcaa.weights, names.len());
}

#[test]
fn test_hcaa_min_standard_deviation() {
    let (prices, names) = load_prices_and_names();
    let mut hcaa = HierarchicalClusteringAssetAllocation::default();
    hcaa.allocate(
        &names,
        Some(&prices),
        None,
        None,
        None,
        "minimum_standard_deviation",
        0.05,
        Some(5),
        None,
    )
    .unwrap();
    assert_basic_weights(&hcaa.weights, names.len());
}

#[test]
fn test_hcaa_sharpe_ratio_mean() {
    let (prices, names) = load_prices_and_names();
    let mut hcaa = HierarchicalClusteringAssetAllocation::new("mean");
    hcaa.allocate(&names, Some(&prices), None, None, None, "sharpe_ratio", 0.05, Some(5), None)
        .unwrap();
    assert_basic_weights(&hcaa.weights, names.len());
}

#[test]
fn test_hcaa_sharpe_ratio_exponential() {
    let (prices, names) = load_prices_and_names();
    let mut hcaa = HierarchicalClusteringAssetAllocation::new("exponential");
    hcaa.allocate(&names, Some(&prices), None, None, None, "sharpe_ratio", 0.05, Some(5), None)
        .unwrap();
    assert_basic_weights(&hcaa.weights, names.len());
}

#[test]
fn test_value_error_for_unknown_returns() {
    let (prices, names) = load_prices_and_names();
    let mut hcaa = HierarchicalClusteringAssetAllocation::new("unknown_returns");
    let err = hcaa
        .allocate(&names, Some(&prices), None, None, None, "sharpe_ratio", 0.05, Some(5), None)
        .unwrap_err();
    assert!(matches!(err, HcaaError::UnknownReturns(_)));
}

#[test]
fn test_sharpe_ratio_estimates_expected_returns_from_asset_returns() {
    // #185 item 13: returns alone are enough to estimate expected returns; the answer matches
    // the one from the prices those returns came from.
    let (prices, names) = load_prices_and_names();
    let returns = returns_from_prices(&prices);
    for method in ["mean", "exponential"] {
        let mut from_returns = HierarchicalClusteringAssetAllocation::new(method);
        from_returns
            .allocate(&names, None, Some(&returns), None, None, "sharpe_ratio", 0.05, Some(5), None)
            .unwrap();
        let mut from_prices = HierarchicalClusteringAssetAllocation::new(method);
        from_prices
            .allocate(&names, Some(&prices), None, None, None, "sharpe_ratio", 0.05, Some(5), None)
            .unwrap();
        assert_basic_weights(&from_returns.weights, names.len());
        for (a, b) in from_returns.weights.iter().zip(&from_prices.weights) {
            assert!((a - b).abs() < 1e-12, "{method}: {a} vs {b}");
        }
    }
}

#[test]
fn test_value_error_for_sharpe_ratio_with_only_a_covariance() {
    let (prices, names) = load_prices_and_names();
    let returns = returns_from_prices(&prices);
    let cov = returns.transpose() * &returns / (returns.nrows() as f64 - 1.0);
    let mut hcaa = HierarchicalClusteringAssetAllocation::default();
    let err = hcaa
        .allocate(&names, None, None, Some(&cov), None, "sharpe_ratio", 0.05, Some(5), None)
        .unwrap_err();
    assert_eq!(err, HcaaError::MissingExpectedReturnsForSharpe);
}

#[test]
fn test_hcaa_expected_shortfall() {
    let (prices, names) = load_prices_and_names();
    let mut hcaa = HierarchicalClusteringAssetAllocation::default();
    hcaa.allocate(
        &names,
        Some(&prices),
        None,
        None,
        None,
        "expected_shortfall",
        0.05,
        Some(5),
        None,
    )
    .unwrap();
    assert_basic_weights(&hcaa.weights, names.len());
}

#[test]
fn test_hcaa_conditional_drawdown_risk() {
    let (prices, names) = load_prices_and_names();
    let mut hcaa = HierarchicalClusteringAssetAllocation::default();
    hcaa.allocate(
        &names,
        Some(&prices),
        None,
        None,
        None,
        "conditional_drawdown_risk",
        0.05,
        Some(5),
        None,
    )
    .unwrap();
    assert_basic_weights(&hcaa.weights, names.len());
}

#[test]
fn test_quasi_diagonalization() {
    let (prices, names) = load_prices_and_names();
    // The reference is HRP's pairwise single-linkage tree, so ask for single linkage (the default
    // is Ward; `hcaa_reference.rs` pins every linkage against scipy).
    let mut hcaa = HierarchicalClusteringAssetAllocation::default()
        .with_linkage(openquant::hcaa::HcaaLinkage::Single);
    hcaa.allocate(&names, Some(&prices), None, None, None, "equal_weighting", 0.05, Some(5), None)
        .unwrap();
    assert_eq!(hcaa.ordered_indices, reference_leaf_order());
}

#[test]
fn test_all_inputs_none() {
    let (_, names) = load_prices_and_names();
    let mut hcaa = HierarchicalClusteringAssetAllocation::default();
    let err = hcaa
        .allocate(&names, None, None, None, None, "equal_weighting", 0.05, Some(5), None)
        .unwrap_err();
    assert_eq!(err, HcaaError::NoData);
}

#[test]
fn test_hcaa_with_input_as_returns() {
    let (prices, names) = load_prices_and_names();
    let returns = returns_from_prices(&prices);
    let mut hcaa = HierarchicalClusteringAssetAllocation::default();
    hcaa.allocate(&names, None, Some(&returns), None, None, "equal_weighting", 0.05, None, None)
        .unwrap();
    assert_basic_weights(&hcaa.weights, names.len());
}

#[test]
fn test_hcaa_with_input_as_covariance_matrix() {
    let (prices, names) = load_prices_and_names();
    let returns = returns_from_prices(&prices);
    let cov = covariance(&returns);
    let mut hcaa = HierarchicalClusteringAssetAllocation::default();
    hcaa.allocate(
        &names,
        None,
        Some(&returns),
        Some(&cov),
        None,
        "equal_weighting",
        0.05,
        Some(6),
        None,
    )
    .unwrap();
    assert_basic_weights(&hcaa.weights, names.len());
}

#[test]
fn test_value_error_for_allocation_metric() {
    let (prices, names) = load_prices_and_names();
    let mut hcaa = HierarchicalClusteringAssetAllocation::default();
    let err = hcaa
        .allocate(&names, Some(&prices), None, None, None, "random_metric", 0.05, Some(5), None)
        .unwrap_err();
    assert!(matches!(err, HcaaError::UnknownAllocationMetric(_)));
}

/// The split between two clusters does not depend on the scale of the risk measure. It used to
/// add `f64::EPSILON` to the sum of the two sides, which dominates when they are tiny:
/// `diag(1e-18, 4e-18)` gave about `[0.9955, 0.0045]` under minimum variance instead of
/// `[0.8, 0.2]`.
#[test]
fn test_split_invariant_to_covariance_scale() {
    let names: Vec<String> = ["a", "b"].map(String::from).to_vec();
    // Minimum variance: 1 - 1 / (1 + 4); minimum standard deviation: 1 - 1 / (1 + 2).
    for (metric, expected) in [("minimum_variance", 0.8), ("minimum_standard_deviation", 2.0 / 3.0)]
    {
        for scale in [1.0, 1e-4, 1e-12, 1e-18, 1e-300] {
            let cov = DMatrix::from_row_slice(2, 2, &[scale, 0.0, 0.0, 4.0 * scale]);
            let mut hcaa = HierarchicalClusteringAssetAllocation::default();
            hcaa.allocate(&names, None, None, Some(&cov), None, metric, 0.05, None, None).unwrap();
            let w = &hcaa.weights;
            assert!((w[0] - expected).abs() < 1e-12, "{metric} scale {scale}: {w:?}");
            assert!((w[1] - (1.0 - expected)).abs() < 1e-12, "{metric} scale {scale}: {w:?}");
        }
    }
}

/// Expected shortfall scales with the returns, so the split must too: asset `b` returns twice
/// asset `a`, so its shortfall is twice as large and `a` gets 2/3 at every scale.
#[test]
fn test_expected_shortfall_split_invariant_to_return_scale() {
    let names: Vec<String> = ["a", "b"].map(String::from).to_vec();
    let base = [[-0.01, -0.02], [0.01, 0.02], [-0.02, -0.04], [0.02, 0.04]];
    for scale in [1.0, 1e-10, 1e-16] {
        let flat: Vec<f64> = base.iter().flat_map(|r| r.iter().map(|v| v * scale)).collect();
        let returns = DMatrix::from_row_slice(4, 2, &flat);
        let mut hcaa = HierarchicalClusteringAssetAllocation::default();
        hcaa.allocate(
            &names,
            None,
            Some(&returns),
            None,
            None,
            "expected_shortfall",
            0.5,
            None,
            None,
        )
        .unwrap();
        let w = &hcaa.weights;
        assert!((w[0] - 2.0 / 3.0).abs() < 1e-9, "scale {scale}: {w:?}");
        assert!((w[1] - 1.0 / 3.0).abs() < 1e-9, "scale {scale}: {w:?}");
    }
}

/// Leaf order of scipy's single-linkage dendrogram on the same prices
/// (tests/fixtures/hrp/generate.py).
fn reference_leaf_order() -> Vec<usize> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/hrp/reference.json");
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    reference["stock_prices"]["order"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect()
}

#[test]
fn test_hcaa_rejects_nonfinite_covariance_without_mutating_previous_allocation() {
    use openquant::hcaa::HcaaDistance;

    let names = ["a", "b", "c"].map(String::from);
    let covariance = DMatrix::from_row_slice(3, 3, &[1.0, 0.1, 0.8, 0.1, 1.0, 0.2, 0.8, 0.2, 1.0]);
    let mut model = HierarchicalClusteringAssetAllocation::default();
    model
        .allocate(&names, None, None, Some(&covariance), None, "minimum_variance", 0.05, None, None)
        .unwrap();
    for (&actual, expected) in model.weights.iter().zip([5.0 / 19.0, 9.0 / 19.0, 5.0 / 19.0]) {
        assert!((actual - expected).abs() < 1e-12);
    }

    let (weights, order, clusters) =
        (model.weights.clone(), model.ordered_indices.clone(), model.clusters.clone());
    for distance in [HcaaDistance::Correlation, HcaaDistance::DistanceOfDistances] {
        model.distance = distance;
        for metric in ["minimum_variance", "equal_weighting"] {
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut bad_covariance = covariance.clone();
                bad_covariance[(0, 1)] = bad;
                bad_covariance[(1, 0)] = bad;
                let err = model
                    .allocate(
                        &names,
                        None,
                        None,
                        Some(&bad_covariance),
                        None,
                        metric,
                        0.05,
                        None,
                        None,
                    )
                    .unwrap_err();
                assert_eq!(err, HcaaError::NonFiniteInput("covariance"));
                assert_eq!(model.weights, weights);
                assert_eq!(model.ordered_indices, order);
                assert_eq!(model.clusters, clusters);
            }
        }
    }
}

#[test]
fn test_hcaa_rejects_nonfinite_inputs_consumed_by_metrics() {
    let names = ["a", "b"].map(String::from);
    let cov = DMatrix::identity(2, 2);
    let history = DMatrix::from_row_slice(2, 2, &[0.01, f64::NAN, -0.01, 0.02]);
    let mut model = HierarchicalClusteringAssetAllocation::default();
    for metric in ["expected_shortfall", "conditional_drawdown_risk", "sharpe_ratio"] {
        let err = model
            .allocate(&names, None, Some(&history), Some(&cov), None, metric, 0.05, None, None)
            .unwrap_err();
        assert_eq!(err, HcaaError::NonFiniteInput("asset_returns"));
    }
    model
        .allocate(
            &names,
            None,
            Some(&history),
            Some(&cov),
            None,
            "equal_weighting",
            0.05,
            None,
            None,
        )
        .unwrap();
    assert_eq!(model.weights, vec![0.5, 0.5]);

    let err = model
        .allocate(
            &names,
            None,
            None,
            Some(&cov),
            Some(&[0.1, f64::INFINITY]),
            "sharpe_ratio",
            0.05,
            None,
            None,
        )
        .unwrap_err();
    assert_eq!(err, HcaaError::NonFiniteInput("expected_asset_returns"));
}

#[test]
fn test_hcaa_minimum_variance_split_stays_scale_invariant() {
    let names = ["a", "b"].map(String::from);
    for (left, right, expected_left) in [
        (1e308, 1e308, 0.5),
        (1e308, 9e307, 9.0 / 19.0),
        (1e-320, 3e-320, 0.75),
        (1e-310, 2e-310, 2.0 / 3.0),
    ] {
        let cov = DMatrix::from_row_slice(2, 2, &[left, 0.0, 0.0, right]);
        for metric in ["minimum_variance", "sharpe_ratio"] {
            let mut model = HierarchicalClusteringAssetAllocation::default();
            model
                .allocate(
                    &names,
                    None,
                    None,
                    Some(&cov),
                    Some(&[-1.0, -1.0]),
                    metric,
                    0.05,
                    None,
                    None,
                )
                .unwrap();
            for (&actual, expected) in
                model.weights.iter().zip([expected_left, 1.0 - expected_left])
            {
                assert!((actual - expected).abs() < 1e-12, "{left}, {right}: {actual}");
            }
        }
    }
}

#[test]
fn positive_sharpe_split_preserves_ratio_when_sum_overflows() {
    let names = ["a", "b"].map(String::from);
    let cov = DMatrix::identity(2, 2);
    for (a, b, expected) in [
        (10.0, 9.0, 10.0 / 19.0),
        (1e308, 9e307, 10.0 / 19.0),
        (9e307, 1e308, 9.0 / 19.0),
        (1e308, 1e308, 0.5),
        (0.0, 1e308, 0.0),
        (0.0, 0.0, 0.5),
    ] {
        // With unit variance, the individual Sharpe scores equal the supplied expected returns.
        let mut model = HierarchicalClusteringAssetAllocation::default();
        model
            .allocate(
                &names,
                None,
                None,
                Some(&cov),
                Some(&[a, b]),
                "sharpe_ratio",
                0.05,
                None,
                None,
            )
            .unwrap();
        for (actual, reference) in model.weights.iter().zip([expected, 1.0 - expected]) {
            assert!((actual - reference).abs() < 1e-12, "{a:e}, {b:e}: {:?}", model.weights);
        }
    }
}

#[test]
fn overflowing_sharpe_sum_keeps_representable_tiny_child_weight() {
    let names = ["a", "b"].map(String::from);
    let cov = DMatrix::identity(2, 2);
    let tiny = 1e292 / f64::MAX;
    for (a, b, small_index) in [(f64::MAX, 1e292, 1), (1e292, f64::MAX, 0)] {
        assert!((a + b).is_infinite());
        let mut model = HierarchicalClusteringAssetAllocation::default();
        model
            .allocate(
                &names,
                None,
                None,
                Some(&cov),
                Some(&[a, b]),
                "sharpe_ratio",
                0.05,
                None,
                None,
            )
            .unwrap();
        assert!((model.weights[small_index] / tiny - 1.0).abs() < 1e-12, "{:?}", model.weights);
        assert_eq!(model.weights.iter().sum::<f64>(), 1.0);
    }
}

#[test]
fn overflowing_minimum_variance_sum_keeps_representable_tiny_child_weight() {
    let names = ["a", "b"].map(String::from);
    let tiny = 1e292 / f64::MAX;
    for (a, b, small_index) in [(1e292, f64::MAX, 1), (f64::MAX, 1e292, 0)] {
        assert!((a + b).is_infinite());
        let cov = DMatrix::from_row_slice(2, 2, &[a, 0.0, 0.0, b]);
        for metric in ["minimum_variance", "sharpe_ratio"] {
            let mut model = HierarchicalClusteringAssetAllocation::default();
            model
                .allocate(
                    &names,
                    None,
                    None,
                    Some(&cov),
                    Some(&[-1.0, -1.0]),
                    metric,
                    0.05,
                    None,
                    None,
                )
                .unwrap();
            assert!(
                (model.weights[small_index] / tiny - 1.0).abs() < 1e-12,
                "{metric}: {:?}",
                model.weights
            );
            assert_eq!(model.weights.iter().sum::<f64>(), 1.0);
        }
    }
}
