use nalgebra::DMatrix;
use openquant::risk_metrics::RiskMetrics;

#[test]
fn variance_keeps_residual_after_overflowing_terms_cancel() {
    let max = f64::MAX;
    let covariance = DMatrix::from_row_slice(3, 3, &[max, max, 0., max, max, 0., 0., 0., 1.]);
    // The hedged rank-one block contributes zero; the last independent asset contributes 3².
    assert_eq!(RiskMetrics.calculate_variance(&covariance, &[2., -2., 3.]).unwrap(), 9.);
}

#[test]
fn variance_recovers_when_partial_sum_alone_overflows() {
    let max = f64::MAX;
    let covariance = DMatrix::from_row_slice(3, 3, &[max, max, max, max, max, max, max, max, max]);
    // The finite terms sum to MAX * (1+1-1)², despite an overflowing initial partial sum.
    assert_eq!(RiskMetrics.calculate_variance(&covariance, &[1., 1., -1.]).unwrap(), max);
}

#[test]
fn variance_retains_real_overflow_and_nonfinite_input_behavior() {
    let covariance = DMatrix::from_element(1, 1, f64::MAX);
    assert_eq!(RiskMetrics.calculate_variance(&covariance, &[2.]).unwrap(), f64::INFINITY);
    let covariance = DMatrix::from_element(1, 1, f64::INFINITY);
    assert!(RiskMetrics.calculate_variance(&covariance, &[0.]).unwrap().is_nan());
}
