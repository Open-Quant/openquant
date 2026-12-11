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

#[test]
fn variance_keeps_positive_subnormal_after_every_term_rounds_to_zero() {
    let tiny = f64::from_bits(1);
    let covariance = DMatrix::from_element(2, 2, tiny);
    assert_eq!(RiskMetrics.calculate_variance(&covariance, &[0.5, 0.5]).unwrap().to_bits(), 1);
}

#[test]
fn variance_keeps_correct_subnormal_when_rounded_terms_are_nonzero() {
    let covariance = DMatrix::from_element(2, 2, f64::from_bits(3));
    assert_eq!(RiskMetrics.calculate_variance(&covariance, &[0.5, 0.5]).unwrap().to_bits(), 3);
}

#[test]
fn variance_retains_exact_zero_and_rounds_genuine_underflow_to_zero() {
    let covariance = DMatrix::from_element(2, 2, f64::from_bits(1));
    assert_eq!(RiskMetrics.calculate_variance(&covariance, &[0.5, -0.5]).unwrap().to_bits(), 0);
    let scalar = DMatrix::from_element(1, 1, f64::from_bits(1));
    assert_eq!(RiskMetrics.calculate_variance(&scalar, &[0.5]).unwrap().to_bits(), 0);
}

#[test]
fn variance_retains_exact_subnormal_products_without_losing_cancellation() {
    let covariance = DMatrix::from_element(2, 2, f64::MIN_POSITIVE);
    assert_eq!(RiskMetrics.calculate_variance(&covariance, &[0.5, -0.5]).unwrap().to_bits(), 0);
    assert_eq!(RiskMetrics.calculate_variance(&covariance, &[0.5, 0.]).unwrap().to_bits(), 1 << 50);
}

#[test]
fn variance_recovers_underflow_rounded_up_to_smallest_normal() {
    let m = f64::MIN_POSITIVE;
    let p = f64::from_bits(1.0_f64.to_bits() - 1);
    // Each off-diagonal term is the tie immediately below m and rounds up.
    let covariance = DMatrix::from_row_slice(2, 2, &[0., m, m, -2. * m]);
    let expected = -f64::from_bits(1);
    assert_eq!(RiskMetrics.calculate_variance(&covariance, &[p, 1.]).unwrap(), expected);
    // If the same tie occurs in the first multiplication, multiplying by 2
    // hides the boundary in the final term. Only the pair check can detect it.
    let covariance = DMatrix::from_row_slice(3, 3, &[0., m, 0., 0., 0., 0., 0., 0., -2. * m]);
    assert_eq!(RiskMetrics.calculate_variance(&covariance, &[p, 2., 1.]).unwrap(), expected);
}

#[test]
fn variance_preserves_exact_zero_at_the_smallest_normal_boundary() {
    let m = f64::MIN_POSITIVE;
    let covariance = DMatrix::from_row_slice(2, 2, &[0., m, m, -2. * m]);
    assert_eq!(RiskMetrics.calculate_variance(&covariance, &[1., 1.]).unwrap().to_bits(), 0);
}
