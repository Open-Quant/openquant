use openquant::risk_metrics::RiskMetrics;

#[test]
fn isolated_overflow_can_average_to_a_finite_drawdown() {
    let m = f64::MAX;
    let observed = RiskMetrics.calculate_conditional_drawdown_risk(&[m, -m, m], 0.5).unwrap();
    // float((Fraction.from_float(MAX) * 2) / 3), rounded once.
    assert_eq!(observed.to_bits(), 0x7fe5_5555_5555_5555);
}

#[test]
fn tied_finite_tail_values_can_bring_an_overflowed_drawdown_to_max() {
    let m = f64::MAX;
    let observed =
        RiskMetrics.calculate_conditional_drawdown_risk(&[m, -m, m / 2.0, m / 2.0], 0.5).unwrap();
    // Rounded threshold m/2 includes both tied draws: (2m + m/2 + m/2)/3.
    assert_eq!(observed.to_bits(), m.to_bits());
}

#[test]
fn genuine_tail_overflow_and_nonfinite_input_behavior_are_retained() {
    let m = f64::MAX;
    for (values, q) in [([m, -m, m], 1.0), ([m, f64::NEG_INFINITY, m], 0.5)] {
        assert_eq!(
            RiskMetrics.calculate_conditional_drawdown_risk(&values, q).unwrap(),
            f64::INFINITY,
        );
    }
}

#[test]
fn exact_mean_rounds_on_both_sides_of_the_overflow_midpoint() {
    let m = f64::MAX;
    let x = 3.0 * 2.0_f64.powi(970);
    let rounded_to_max = [m, -m, -f64::from_bits(x.to_bits() - 1)];
    let rounded_to_infinity = [m, -m, -x];
    assert_eq!(RiskMetrics.calculate_conditional_drawdown_risk(&rounded_to_max, 0.0).unwrap(), m,);
    assert_eq!(
        RiskMetrics.calculate_conditional_drawdown_risk(&rounded_to_infinity, 0.0).unwrap(),
        f64::INFINITY,
    );
}
