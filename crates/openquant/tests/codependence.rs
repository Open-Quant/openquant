use openquant::codependence::{
    absolute_angular_distance, angular_distance, distance_correlation, get_mutual_info,
    get_optimal_number_of_bins, squared_angular_distance, variation_of_information_score,
};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct CodependenceRow {
    x: f64,
    y_1: f64,
    y_2: f64,
}

/// Values computed from the published definitions by
/// tests/fixtures/codependence/generate.py (MLAM ch. 3 snippets 3.1-3.3; Szekely, Rizzo &
/// Bakirov 2007), independently of this crate.
#[derive(Debug, Deserialize)]
struct Reference {
    angular_distance_x_y1: f64,
    absolute_angular_distance_x_y1: f64,
    squared_angular_distance_x_y1: f64,
    distance_correlation_x_y1: f64,
    distance_correlation_x_y2: f64,
    optimal_bins_univariate: usize,
    optimal_bins_bivariate_x_y1: usize,
    mutual_info_x_y1: f64,
    mutual_info_normalised_x_y1: f64,
    mutual_info_x_y1_10_bins: f64,
    variation_of_information_x_y1: f64,
    variation_of_information_normalised_x_y1: f64,
    variation_of_information_x_y1_10_bins: f64,
}

fn load_reference() -> Reference {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/codependence/reference.json");
    serde_json::from_str(&std::fs::read_to_string(path).expect("reference json"))
        .expect("valid reference json")
}

/// The reference performs the same operations up to summation order (and the same histogram
/// bin assignment), so only rounding differences remain.
const TOL: f64 = 1e-12;

fn assert_close(actual: f64, expected: f64, what: &str) {
    assert!((actual - expected).abs() < TOL, "{what}: got {actual}, expected {expected}");
}

fn load_series() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let fixture_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/codependence/random_state_42.csv");
    let mut reader = csv::Reader::from_path(fixture_path).expect("fixture csv");
    let mut x = Vec::new();
    let mut y_1 = Vec::new();
    let mut y_2 = Vec::new();

    for result in reader.deserialize::<CodependenceRow>() {
        let row = result.expect("valid row");
        x.push(row.x);
        y_1.push(row.y_1);
        y_2.push(row.y_2);
    }

    (x, y_1, y_2)
}

fn corrcoef(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len() as f64;
    let mean_x = x.iter().sum::<f64>() / n;
    let mean_y = y.iter().sum::<f64>() / n;

    let mut cov = 0.0;
    let mut var_x = 0.0;
    let mut var_y = 0.0;

    for (xi, yi) in x.iter().zip(y.iter()) {
        let dx = xi - mean_x;
        let dy = yi - mean_y;
        cov += dx * dy;
        var_x += dx * dx;
        var_y += dy * dy;
    }

    cov / (var_x * var_y).sqrt()
}

#[test]
fn test_correlations() {
    let (x, y_1, y_2) = load_series();
    let r = load_reference();

    assert_close(
        angular_distance(&x, &y_1).expect("angular distance"),
        r.angular_distance_x_y1,
        "angular distance",
    );
    assert_close(
        absolute_angular_distance(&x, &y_1).expect("abs angular distance"),
        r.absolute_angular_distance_x_y1,
        "absolute angular distance",
    );
    assert_close(
        squared_angular_distance(&x, &y_1).expect("sq angular distance"),
        r.squared_angular_distance_x_y1,
        "squared angular distance",
    );
    assert_close(
        distance_correlation(&x, &y_1).expect("distance correlation"),
        r.distance_correlation_x_y1,
        "distance correlation x-y1",
    );
    assert_close(
        distance_correlation(&x, &y_2).expect("distance correlation y2"),
        r.distance_correlation_x_y2,
        "distance correlation x-y2",
    );
}

#[test]
fn test_information_metrics() {
    let (x, y_1, _) = load_series();
    let r = load_reference();

    assert_close(
        get_mutual_info(&x, &y_1, None, false).expect("mutual info"),
        r.mutual_info_x_y1,
        "mutual info",
    );
    assert_close(
        get_mutual_info(&x, &y_1, None, true).expect("mutual info norm"),
        r.mutual_info_normalised_x_y1,
        "normalised mutual info",
    );
    assert_close(
        get_mutual_info(&x, &y_1, Some(10), false).expect("mutual info bins"),
        r.mutual_info_x_y1_10_bins,
        "mutual info, 10 bins",
    );

    assert_close(
        variation_of_information_score(&x, &y_1, None, false).expect("information variation"),
        r.variation_of_information_x_y1,
        "variation of information",
    );
    assert_close(
        variation_of_information_score(&x, &y_1, None, true).expect("information variation norm"),
        r.variation_of_information_normalised_x_y1,
        "normalised variation of information",
    );
    assert_close(
        variation_of_information_score(&x, &y_1, Some(10), false)
            .expect("information variation bins"),
        r.variation_of_information_x_y1_10_bins,
        "variation of information, 10 bins",
    );
}

#[test]
fn test_number_of_bins() {
    let (x, y_1, _) = load_series();
    let r = load_reference();
    let n_bins_x = get_optimal_number_of_bins(x.len(), None).expect("n bins x");
    let corr = corrcoef(&x, &y_1);
    let n_bins_x_y = get_optimal_number_of_bins(x.len(), Some(corr)).expect("n bins x y");

    assert_eq!(n_bins_x, r.optimal_bins_univariate);
    assert_eq!(n_bins_x_y, r.optimal_bins_bivariate_x_y1);
}

/// A correlation of -1 used to reach the bivariate bin formula, divide by zero, and ask for
/// isize::MAX bins, which panicked with "capacity overflow" inside the histogram.
#[test]
fn perfectly_anticorrelated_series_do_not_panic() {
    use openquant::codependence::{
        get_mutual_info, get_optimal_number_of_bins, variation_of_information_score,
    };

    assert_eq!(
        get_optimal_number_of_bins(1000, Some(-1.0)).unwrap(),
        get_optimal_number_of_bins(1000, Some(1.0)).unwrap()
    );

    let x: Vec<f64> = (0..50).map(f64::from).collect();
    let mirrored: Vec<f64> = x.iter().map(|v| -v).collect();
    // A deterministic one-to-one relationship is maximal dependence either way round.
    assert!((get_mutual_info(&x, &mirrored, None, true).unwrap() - 1.0).abs() < 1e-12);
    assert!(variation_of_information_score(&x, &mirrored, None, true).unwrap().abs() < 1e-12);
}

/// These ordinary decimal returns put the computed correlation just outside [-1, 1]
/// through rounding. Perfect positive/negative dependence has known boundary distances.
#[test]
fn angular_distances_stay_finite_for_proportional_returns() {
    let x = [-0.019515858338768028, 0.018977241163271315, 0.005709923350367178];
    for scale in [1.7, -1.7] {
        let y: Vec<f64> = x.iter().map(|v| v * scale).collect();
        assert_close(
            angular_distance(&x, &y).unwrap(),
            if scale > 0.0 { 0.0 } else { 1.0 },
            "angular boundary",
        );
        assert_close(absolute_angular_distance(&x, &y).unwrap(), 0.0, "absolute boundary");
        assert_close(squared_angular_distance(&x, &y).unwrap(), 0.0, "squared boundary");
    }
}

/// Summing ten copies of 0.1 rounds the mean away from the input value. That must not
/// turn a constant input into a nonzero-variance series or enable automatic bin selection.
#[test]
fn decimal_constant_returns_are_rejected_by_correlation_consumers() {
    use openquant::codependence::CodependenceError;

    let constant = [0.1; 10];
    let variable: Vec<f64> = (0..10).map(|i| f64::from(i) / 100.0).collect();
    for (x, y) in [(constant.as_slice(), variable.as_slice()), (&variable, &constant)] {
        for result in [
            angular_distance(x, y),
            absolute_angular_distance(x, y),
            squared_angular_distance(x, y),
            get_mutual_info(x, y, None, false),
            variation_of_information_score(x, y, None, false),
        ] {
            assert!(matches!(result, Err(CodependenceError::ZeroVariance)), "{result:?}");
        }
        // Explicit bin counts do not require correlation; their existing contract remains.
        assert_close(get_mutual_info(x, y, Some(2), false).unwrap(), 0.0, "constant MI");
        assert_close(
            variation_of_information_score(x, y, Some(2), true).unwrap(),
            1.0,
            "constant VI",
        );
    }
}

#[test]
fn nonfinite_correlations_are_not_clamped_into_valid_distances() {
    let y = [1.0, 2.0, 3.0];
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let x = [1.0, bad, 3.0];
        assert!(angular_distance(&x, &y).unwrap().is_nan());
        assert!(absolute_angular_distance(&x, &y).unwrap().is_nan());
        assert!(squared_angular_distance(&x, &y).unwrap().is_nan());
    }
    // Truly nonfinite individual variances and zero variance after squaring
    // remain unresolved; neither is promoted into a valid distance.
    let huge = [1e200, 2e200, 3e200];
    assert!(angular_distance(&huge, &huge).unwrap().is_nan());
    let tiny = [1e-200, 2e-200, 3e-200];
    assert!(matches!(
        angular_distance(&tiny, &tiny),
        Err(openquant::codependence::CodependenceError::ZeroVariance)
    ));
}

/// Distance correlation stays in its documented `[0, 1]` at both ends. A sample whose empirical
/// joint distribution is a product of its marginals has a distance covariance of exactly 0;
/// rounding made the computed one about `-7e-19`, and its square root was `NaN`. A linear
/// relation has a distance correlation of exactly 1; rounding gave `1.0000000000000002`.
#[test]
fn distance_correlation_stays_within_its_bounds_under_rounding() {
    let x = [0.1, 0.1, 0.1, 0.3, 0.3, 0.3, 0.7, 0.7, 0.7];
    let y = [0.2, 0.9, 0.3, 0.2, 0.9, 0.3, 0.2, 0.9, 0.3];
    let independent = distance_correlation(&x, &y).unwrap();
    assert!((0.0..1e-6).contains(&independent), "{independent}");

    let x = [0.896, -0.887, -0.83, 0.671, 0.472, 0.339, -0.384, 0.212];
    let y: Vec<f64> = x.iter().map(|v| 7.3 * v).collect();
    let linear = distance_correlation(&x, &y).unwrap();
    assert!(linear <= 1.0 && linear > 1.0 - 1e-12, "{linear}");

    // Non-finite inputs still propagate rather than being clamped into range.
    assert!(distance_correlation(&[1.0, f64::NAN, 3.0], &[1.0, 2.0, 4.0]).unwrap().is_nan());
}

/// Identical series sit on the bounds: variation of information 0 and normalised mutual
/// information 1. The entropies and mutual information round separately, which gave a VI of
/// about `-9e-16` (a negative distance) and a normalised MI of `1.0000000000000002`.
#[test]
fn information_scores_of_identical_series_stay_within_bounds() {
    let mut worst_vi = f64::INFINITY;
    let mut worst_mi = f64::NEG_INFINITY;
    for n in 3..60 {
        let x: Vec<f64> = (0..n).map(|i| ((i * 37 % 101) as f64 * 0.013).sin()).collect();
        for bins in [2, 3, 5, 7, 10] {
            for normalize in [false, true] {
                let vi = variation_of_information_score(&x, &x, Some(bins), normalize).unwrap();
                worst_vi = worst_vi.min(vi);
            }
            let mi = get_mutual_info(&x, &x, Some(bins), true).unwrap();
            worst_mi = worst_mi.max(mi);
        }
    }
    assert!(worst_vi >= 0.0, "{worst_vi}");
    assert!(worst_mi <= 1.0, "{worst_mi}");
}

#[test]
fn angular_distances_at_extreme_normal_variances() {
    let tiny = [1e-100, 2e-100, 3e-100];
    assert!(angular_distance(&tiny, &tiny).unwrap() < 3e-8);
    // Scaling either series by a positive constant must not change correlation.
    // The four centered observations have exactly representable squared norms.
    // Matching, reversed and orthogonal directions have rho = 1, -1 and 0.
    for scale in [2_f64.powi(-300), 2_f64.powi(-260), 2_f64.powi(260), 2_f64.powi(300)] {
        let x = [scale, scale, 3.0 * scale, 3.0 * scale];
        let same = x;
        let opposite = [3.0 * scale, 3.0 * scale, scale, scale];
        let orthogonal = [scale, 3.0 * scale, scale, 3.0 * scale];
        for (y, expected, absolute) in
            [(same, 0.0, 0.0), (opposite, 1.0, 0.0), (orthogonal, 0.5_f64.sqrt(), 0.5_f64.sqrt())]
        {
            assert_close(angular_distance(&x, &y).unwrap(), expected, "angular");
            assert_close(absolute_angular_distance(&x, &y).unwrap(), absolute, "absolute");
            assert_close(squared_angular_distance(&x, &y).unwrap(), absolute, "squared");
        }
    }
}

#[test]
fn extreme_correlation_preserves_automatic_bin_selection() {
    // Perfect linear dependence should use the univariate rule, rather than
    // the bivariate rule for rho = 0 produced by the overflowed denominator.
    let x: Vec<f64> = (0..64).map(|i| f64::from(i) * 2_f64.powi(300)).collect();
    let bins = get_optimal_number_of_bins(x.len(), None).unwrap();
    assert_ne!(bins, get_optimal_number_of_bins(x.len(), Some(0.0)).unwrap());
    assert_close(
        get_mutual_info(&x, &x, None, false).unwrap(),
        get_mutual_info(&x, &x, Some(bins), false).unwrap(),
        "automatic mutual information",
    );
    // The bivariate rule is also used by variation of information.
    assert_close(
        variation_of_information_score(&x, &x, None, false).unwrap(),
        0.0,
        "automatic variation of information",
    );
}

#[test]
fn angular_distances_with_opposite_magnitude_scales() {
    let a = 2_f64.powi(-300);
    let b = 2_f64.powi(300);
    let x = [a, a, 3.0 * a, 3.0 * a];
    let y = [3.0 * b, 3.0 * b, b, b];
    assert_close(angular_distance(&x, &y).unwrap(), 1.0, "mixed scales");
    assert_close(absolute_angular_distance(&x, &y).unwrap(), 0.0, "mixed scales");
    assert_close(squared_angular_distance(&x, &y).unwrap(), 0.0, "mixed scales");
}

#[test]
fn angular_distances_match_integer_dot_product_reference() {
    // Exhaust a small four-observation panel and derive rho with exact integer
    // centered dot products: n*sum(x*y)-sum(x)*sum(y). Skip constants and
    // perfect alignment, where angular sqrt can amplify rounding at the bound.
    let cases: Vec<[i64; 4]> =
        (0..81).map(|i| [i % 3 - 1, i / 3 % 3 - 1, i / 9 % 3 - 1, i / 27 % 3 - 1]).collect();
    let dot = |x: &[i64; 4], y: &[i64; 4]| {
        4 * x.iter().zip(y).map(|(a, b)| a * b).sum::<i64>()
            - x.iter().sum::<i64>() * y.iter().sum::<i64>()
    };
    let mut checked = 0;
    for x in &cases {
        for y in &cases {
            let xx = dot(x, x);
            let yy = dot(y, y);
            let xy = dot(x, y);
            if xx == 0 || yy == 0 || xy * xy == xx * yy {
                continue;
            }
            let rho = xy as f64 / ((xx * yy) as f64).sqrt();
            let expected = [
                (0.5 * (1.0 - rho)).sqrt(),
                (0.5 * (1.0 - rho.abs())).sqrt(),
                (0.5 * (1.0 - rho * rho)).sqrt(),
            ];
            for (sx, sy) in [(-300, -299), (300, 301), (-300, 300), (0, 0)] {
                let a = x.map(|v| v as f64 * 2_f64.powi(sx));
                let b = y.map(|v| v as f64 * 2_f64.powi(sy));
                assert_close(angular_distance(&a, &b).unwrap(), expected[0], "integer angular");
                assert_close(
                    absolute_angular_distance(&a, &b).unwrap(),
                    expected[1],
                    "integer absolute",
                );
                assert_close(
                    squared_angular_distance(&a, &b).unwrap(),
                    expected[2],
                    "integer squared",
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 20_000);
}

#[test]
fn correlation_survives_a_nonzero_rounded_subnormal_variance_product() {
    // Each variance is normal. Their product's exact value is 0.5625*2^-1074,
    // rounded to 2^-1074. The old denominator therefore gave rho = 0.75.
    let a = 2_f64.powi(-269);
    let b = 2_f64.powi(-268);
    let x = [0.0, -a, -a, -a];
    let y = [0.0, -b, -b, -b];
    for distance in [
        angular_distance(&x, &y).unwrap(),
        absolute_angular_distance(&x, &y).unwrap(),
        squared_angular_distance(&x, &y).unwrap(),
    ] {
        assert!(distance < 3e-8, "perfect positive dependence: {distance}");
    }
}

#[test]
fn extreme_variation_of_information_preserves_automatic_bin_selection() {
    // Swapping neighbors 10 and 11 gives rho = 1 - 1/21840, within the
    // univariate bin rule's tolerance. They straddle a boundary with the
    // correct six bins, but not with the four bins selected by false rho=0.
    let x: Vec<f64> = (0..64).map(|i| f64::from(i) * 2_f64.powi(300)).collect();
    let mut y = x.clone();
    y.swap(10, 11);
    let bins = get_optimal_number_of_bins(x.len(), None).unwrap();
    let expected = variation_of_information_score(&x, &y, Some(bins), false).unwrap();
    let wrong_bins = get_optimal_number_of_bins(x.len(), Some(0.0)).unwrap();
    let wrong = variation_of_information_score(&x, &y, Some(wrong_bins), false).unwrap();
    assert!(expected > 0.01 && wrong < 1e-12);
    assert_close(
        variation_of_information_score(&x, &y, None, false).unwrap(),
        expected,
        "automatic variation of information",
    );
}
