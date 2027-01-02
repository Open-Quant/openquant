use openquant::synthetic_backtesting::{evaluate_rule_on_paths, TradingRule};

#[test]
fn rule_sample_deviation_and_sharpe_survive_extreme_pnl_units() {
    for scale in [1e-170, 1e-150, 1.0, 1e150, 1e170] {
        for sign in [1.0, -1.0] {
            let paths = vec![vec![0.0, sign * scale], vec![0.0, sign * 2.0 * scale]];
            let rule = TradingRule { profit_taking: 3.0 * scale, stop_loss: 3.0 * scale };
            let point = evaluate_rule_on_paths(&paths, rule, 1, 1.0).unwrap();
            // For {s, 2s}, sample std is |s|/sqrt(2), mean is 3s/2.
            let expected_std = scale / 2.0_f64.sqrt();
            assert!(
                (point.std_return / expected_std - 1.0).abs() < 1e-12,
                "scale {scale}, std {}",
                point.std_return
            );
            assert!(
                (point.sharpe - sign * 3.0 / 2.0_f64.sqrt()).abs() < 1e-12,
                "scale {scale}, sharpe {}",
                point.sharpe
            );
        }
    }
}

#[test]
fn rule_sample_deviation_survives_adjacent_large_finite_pnl() {
    let x = 2.0_f64.powi(700);
    let y = f64::from_bits(x.to_bits() + 1);
    let paths = vec![vec![0.0, x], vec![0.0, y]];
    let rule = TradingRule { profit_taking: y, stop_loss: y };
    let point = evaluate_rule_on_paths(&paths, rule, 1, 1.0).unwrap();
    let expected_std = (y - x) / 2.0_f64.sqrt();
    assert!((point.std_return / expected_std - 1.0).abs() < 1e-12, "std {}", point.std_return);
}

#[test]
fn rule_mean_does_not_overflow_when_finite_pnl_mean_is_representable() {
    let a = f64::MAX / 2.0;
    let b = f64::MAX;
    let paths = vec![vec![0.0, a], vec![0.0, b]];
    let rule = TradingRule { profit_taking: b, stop_loss: b };
    let point = evaluate_rule_on_paths(&paths, rule, 1, 1.0).unwrap();
    let expected_mean = a / 2.0 + b / 2.0;
    let expected_std = (b - a) / 2.0_f64.sqrt();
    assert!((point.mean_return / expected_mean - 1.0).abs() < 1e-12, "mean {}", point.mean_return);
    assert!((point.std_return / expected_std - 1.0).abs() < 1e-12, "std {}", point.std_return);
}

#[test]
fn rule_scale_fallback_preserves_mixed_sign_and_annualization() {
    for scale in [2.0_f64.powi(-600), 2.0_f64.powi(600)] {
        let paths = vec![vec![0.0, -scale], vec![0.0, 2.0 * scale]];
        let rule = TradingRule { profit_taking: 3.0 * scale, stop_loss: 3.0 * scale };
        let point = evaluate_rule_on_paths(&paths, rule, 1, 4.0).unwrap();
        assert_eq!(point.mean_return, scale / 2.0);
        assert!((point.std_return / (3.0 * scale / 2.0_f64.sqrt()) - 1.0).abs() < 1e-12);
        assert!((point.sharpe - 2.0_f64.sqrt() / 3.0).abs() < 1e-12);
        assert_eq!(point.win_rate, 0.5);
        assert_eq!(point.avg_holding_steps, 1.0);
    }
}

#[test]
fn rule_scale_fallback_recovers_representable_subnormal_std() {
    let s = f64::from_bits(16);
    let paths = vec![vec![0.0, s], vec![0.0, 2.0 * s]];
    let rule = TradingRule { profit_taking: 3.0 * s, stop_loss: 3.0 * s };
    let point = evaluate_rule_on_paths(&paths, rule, 1, 1.0).unwrap();
    assert_eq!(point.mean_return.to_bits(), 24);
    // Exact real std is 16/sqrt(2) minimum-subnormal units, rounding to 11.
    assert_eq!(point.std_return.to_bits(), 11);
    assert_eq!(point.sharpe, point.mean_return / point.std_return);
}

#[test]
fn rule_scale_fallback_does_not_redefine_unrepresentable_or_nonfinite_pnl() {
    let rule = TradingRule { profit_taking: f64::MAX, stop_loss: f64::MAX };
    let point =
        evaluate_rule_on_paths(&[vec![0.0, -f64::MAX], vec![0.0, f64::MAX]], rule, 1, 1.0).unwrap();
    assert_eq!(point.mean_return, 0.0);
    assert_eq!(point.std_return, f64::INFINITY);
    assert_eq!(point.sharpe, 0.0);
    let point =
        evaluate_rule_on_paths(&[vec![-f64::MAX, f64::MAX], vec![0.0, 1.0]], rule, 1, 1.0).unwrap();
    assert_eq!(point.mean_return, f64::INFINITY);
    assert!(point.std_return.is_nan());
    assert_eq!(point.sharpe, 0.0);
    let point = evaluate_rule_on_paths(&[vec![0.0, 0.0], vec![0.0, 0.0]], rule, 1, 1.0).unwrap();
    assert_eq!(point.mean_return, 0.0);
    assert_eq!(point.std_return, 0.0);
    assert_eq!(point.sharpe, 0.0);
}
