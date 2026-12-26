use chrono::{Duration, NaiveDate, NaiveDateTime};
use csv::ReaderBuilder;
use openquant::backtest_statistics::*;
use serde_json::Value;
use std::path::Path;

/// Expected values from tests/fixtures/backtest_statistics/generate.py (AFML ch. 14 and
/// Bailey & Lopez de Prado, computed in numpy/scipy/pandas independently of this crate).
fn reference() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/backtest_statistics/reference.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn expected(reference: &Value, pointer: &str) -> f64 {
    reference
        .pointer(pointer)
        .and_then(Value::as_f64)
        .unwrap_or_else(|| panic!("missing {pointer}"))
}

fn dates(n: usize, start: &str, days: i64) -> Vec<NaiveDateTime> {
    let base = NaiveDate::parse_from_str(start, "%Y-%m-%d").unwrap().and_hms_opt(0, 0, 0).unwrap();
    (0..n).map(|i| base + Duration::days(i as i64 * days)).collect()
}

fn load_dollar_bar_sample() -> Vec<(NaiveDateTime, f64)> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/shared/dollar_bar_sample.csv");
    let mut rdr = ReaderBuilder::new().has_headers(true).from_path(path).unwrap();
    let mut rows: Vec<(NaiveDateTime, f64)> = Vec::new();
    for rec in rdr.records() {
        let rec = rec.unwrap();
        let ts = NaiveDateTime::parse_from_str(&rec[0], "%Y-%m-%d %H:%M:%S%.3f").unwrap();
        let close: f64 = rec[4].parse().unwrap();
        rows.push((ts, close));
    }
    rows
}

fn log_returns(series: &[(NaiveDateTime, f64)]) -> Vec<(NaiveDateTime, f64)> {
    let mut out = Vec::new();
    for i in 1..series.len() {
        let prev = series[i - 1].1;
        let curr = series[i].1;
        out.push((series[i].0, (curr.ln() - prev.ln())));
    }
    out
}

#[test]
fn test_timing_of_flattening_and_flips() {
    let dates = dates(10, "2000-01-01", 1);
    let flip_positions = [1.0, 1.5, 0.5, 0.0, -0.5, -1.0, 0.5, 1.5, 1.5, 1.5];
    let series: Vec<(NaiveDateTime, f64)> =
        dates.iter().copied().zip(flip_positions.iter().copied()).collect();
    let res = timing_of_flattening_and_flips(&series);
    let flips = vec![dates[6]];
    let flattenings = vec![dates[3], dates[9]];
    let mut expected = flips;
    expected.extend(flattenings);
    expected.sort();
    assert_eq!(res.len(), expected.len());
}

#[test]
fn test_timing_of_flips_at_tiny_nonzero_positions() {
    let dates = dates(3, "2000-01-01", 1);
    for magnitude in [1.0, 1e-200] {
        for sign in [1.0, -1.0] {
            let positions = [sign * magnitude, -sign * magnitude, -sign * magnitude];
            let series: Vec<_> = dates.iter().copied().zip(positions).collect();
            assert_eq!(timing_of_flattening_and_flips(&series), vec![dates[1], dates[2]]);
        }
    }
}

#[test]
fn test_average_holding_period() {
    let dates = dates(10, "2000-01-01", 1);
    let hold_positions = [0.0, 1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 2.0, 2.0, 0.0];
    let series: Vec<(NaiveDateTime, f64)> =
        dates.iter().copied().zip(hold_positions.iter().copied()).collect();
    // Hand-derived: long 1 from day 1 flips at day 3 (held 2 days, weight 1), short 1 from
    // day 3 is flattened at day 5 (2 days, weight 1), long 2 from day 7 is flattened at day 9
    // (2 days, weight 2). Weighted mean (2*1 + 2*1 + 2*2) / 4 = 2.
    let avg = average_holding_period(&series).unwrap();
    assert!((avg - 2.0).abs() < 1e-12);

    let no_closed = [0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0];
    let series2: Vec<(NaiveDateTime, f64)> =
        dates.iter().copied().zip(no_closed.iter().copied()).collect();
    assert!(average_holding_period(&series2).is_none());
}

#[test]
fn test_bets_concentration() {
    let series = load_dollar_bar_sample();
    let logret = log_returns(&series);
    let returns: Vec<f64> = logret.iter().map(|(_, r)| *r).collect();
    let reference = reference();
    let pos_conc = bets_concentration(&returns).unwrap();
    let flipped: Vec<f64> = returns.iter().map(|r| -*r).collect();
    let neg_conc = bets_concentration(&flipped).unwrap();
    // Weights r / sum(r) are unchanged by negating every return.
    assert!((pos_conc - neg_conc).abs() < 1e-12);
    assert!((pos_conc - expected(&reference, "/bets_concentration")).abs() < 1e-9);
}

#[test]
fn overflowed_same_sign_concentration() {
    for sign in [1.0, -1.0] {
        let equal = [sign * f64::MAX; 4];
        assert_eq!(bets_concentration(&equal).unwrap(), 0.0);
        let values =
            [sign * f64::MAX, sign * (f64::MAX * 0.5), sign * (f64::MAX * 0.25), -sign * 0.0];
        let actual = bets_concentration(&values).unwrap();
        // Relative magnitudes 4:2:1:0; HHI = 21/49 = 3/7, normalized = 5/21.
        assert!((actual - 5.0 / 21.0).abs() < 1e-15, "{actual}");
    }
}
#[test]
fn ordinary_concentration_preserved() {
    assert_eq!(bets_concentration(&[1.0; 4]), Some(0.0));
    assert_eq!(bets_concentration(&[1.0, 0.0, 0.0]), Some(1.0));
    assert!(bets_concentration(&[0.0; 4]).is_none());
    assert!(bets_concentration(&[1.0, 2.0]).is_none());
    assert!(bets_concentration(&[f64::INFINITY, 1.0, 0.0]).unwrap().is_nan());
    assert!(bets_concentration(&[f64::NAN, 1.0, 0.0]).unwrap().is_nan());
    assert!(bets_concentration(&[0.0, -0.0, 0.0, -0.0]).is_none());
    assert_eq!(bets_concentration(&[2.0, -1.0, 1.0]), Some(1.75));
    // The mixed-sign overflow path remains unchanged; this patch does not
    // redefine concentration for signed portfolios.
    assert_eq!(bets_concentration(&[f64::MAX, f64::MAX, -f64::MAX, 0.0]), Some(-1.0 / 3.0));
}

#[test]
fn test_all_bets_concentration() {
    let series = load_dollar_bar_sample();
    let logret = log_returns(&series);
    let reference = reference();
    let (pos, neg, time) = all_bets_concentration(&logret);
    assert!(pos.is_some());
    assert!(neg.is_some());
    assert!(time.is_some());
    let want = |key: &str| expected(&reference, &format!("/all_bets_concentration/{key}"));
    assert!((pos.unwrap() - want("positive")).abs() < 1e-12);
    assert!((neg.unwrap() - want("negative")).abs() < 1e-12);
    assert!((time.unwrap() - want("time")).abs() < 1e-12);
}

#[test]
fn test_drawdown_and_time_under_water() {
    let dates = dates(10, "2000-01-01", 1);
    let dollar_ret = [100.0, 110.0, 90.0, 100.0, 120.0, 130.0, 100.0, 120.0, 140.0, 130.0];
    let series: Vec<(NaiveDateTime, f64)> =
        dates.iter().copied().zip(dollar_ret.iter().copied()).collect();
    // Hand-derived (AFML snippet 14.4): high-water marks 100, 110, 120, 130, 140. The 110
    // mark falls to 90 (20), 120 is never under water, 130 falls to 100 (30), 140 to 130 (10).
    let (dd, tuw) = drawdown_and_time_under_water(&series, true);
    assert_eq!(dd, vec![20.0, 30.0, 10.0]);
    assert_eq!(tuw.len(), dd.len());
}

#[test]
fn test_sharpe_information_ratios() {
    let reference = reference();
    let normal_ret = [0.01, 0.03, 0.02, 0.01, -0.01, 0.02, 0.01, 0.0, -0.01, 0.01];
    let sharpe = sharpe_ratio(&normal_ret[1..], 12.0, 0.005);
    assert!((sharpe - expected(&reference, "/sharpe_ratio")).abs() < 1e-12);
    let info = information_ratio(&normal_ret[1..], 0.006, 12.0);
    assert!((info - expected(&reference, "/information_ratio")).abs() < 1e-12);
}

#[test]
fn test_probabilistic_deflated_sr() {
    let reference = reference();
    let psr = probabilistic_sharpe_ratio(1.14, 1.0, 250, 0.0, 3.0);
    assert!((psr - expected(&reference, "/psr")).abs() < 1e-9);

    let sr_est = [3.5, 1.01, 1.02];
    let dsr = deflated_sharpe_ratio(1.14, &sr_est, 250, 0.0, 3.0, false, false).unwrap();
    assert!((dsr - expected(&reference, "/dsr")).abs() < 1e-9);
    let bench = deflated_sharpe_ratio(1.14, &[0.4, 100.0], 250, 0.0, 3.0, true, true).unwrap();
    assert!((bench - expected(&reference, "/dsr_benchmark_from_params")).abs() < 1e-9);
    let param = deflated_sharpe_ratio(1.14, &[0.4, 100.0], 250, 0.0, 3.0, true, false).unwrap();
    assert!((param - expected(&reference, "/dsr_from_params")).abs() < 1e-9);
}

#[test]
fn test_minimum_track_record_length() {
    let min_trl = minimum_track_record_length(1.14, 1.0, 0.0, 3.0, 0.05).unwrap();
    assert!((min_trl - expected(&reference(), "/min_trl")).abs() < 1e-7);
}

#[test]
fn constant_return_sharpe_and_information_ratios() {
    for value in [0.01, -0.01] {
        for n in [10, 1000] {
            let returns = vec![value; n];
            for annualization in [1.0, 252.0] {
                for benchmark in [-0.02, 0.0, 0.02] {
                    let expected =
                        if value > benchmark { f64::INFINITY } else { f64::NEG_INFINITY };
                    assert_eq!(sharpe_ratio(&returns, annualization, benchmark), expected);
                    assert_eq!(information_ratio(&returns, benchmark, annualization), expected);
                }
                assert!(sharpe_ratio(&returns, annualization, value).is_nan());
                assert!(information_ratio(&returns, value, annualization).is_nan());
            }
        }
    }
}

#[test]
fn degenerate_sharpe_inputs_keep_ieee_behavior() {
    for returns in [
        vec![],
        vec![0.01],
        vec![0.0; 10],
        vec![-0.0; 10],
        vec![-0.0, 0.0],
        vec![f64::NAN; 10],
        vec![f64::INFINITY; 10],
        vec![f64::NEG_INFINITY; 10],
        vec![0.01, f64::NAN],
        vec![0.01, f64::INFINITY],
        vec![f64::INFINITY, f64::NEG_INFINITY],
    ] {
        assert!(sharpe_ratio(&returns, 1.0, 0.0).is_nan());
        assert!(information_ratio(&returns, 0.0, 1.0).is_nan());
    }
    for annualization in [0.0, -1.0, f64::NAN] {
        assert!(sharpe_ratio(&[0.01; 10], annualization, 0.0).is_nan());
    }
}

#[test]
fn identical_trial_sharpes_have_zero_deflation_benchmark() {
    for value in [0.01, -0.01] {
        for n in [10, 1000] {
            assert_eq!(
                deflated_sharpe_ratio(1.0, &vec![value; n], 250, 0.0, 3.0, false, true).unwrap(),
                0.0
            );
        }
    }
}

#[test]
fn concentration_includes_the_last_representable_calendar_day() {
    let last = NaiveDate::MAX.and_hms_opt(23, 59, 59).unwrap();
    assert_eq!(all_bets_concentration(&[(last, 1.0)]), (None, None, None));
    let first = (NaiveDate::MAX - Duration::days(2)).and_hms_opt(0, 0, 0).unwrap();
    let rows = [(first, 1.0), (first, 1.0), (last, 1.0)];
    let (pos, neg, time) = all_bets_concentration(&rows);
    assert!(pos.unwrap().abs() < 1e-12);
    assert_eq!(neg, None);
    // Counts [2, 0, 1], HHI 5/9, normalized (5/9 - 1/3)/(1 - 1/3) = 1/3.
    assert!((time.unwrap() - 1.0 / 3.0).abs() < 1e-12);
}

#[test]
fn concentration_ordinary_and_minimum_calendar_day_controls() {
    assert_eq!(all_bets_concentration(&[]), (None, None, None));
    for start in [NaiveDate::MIN, NaiveDate::from_ymd_opt(2024, 2, 28).unwrap()] {
        let first = start.and_hms_opt(0, 0, 0).unwrap();
        let last = first + Duration::days(2);
        let (_, _, time) = all_bets_concentration(&[(first, 1.0), (first, 1.0), (last, 1.0)]);
        assert!((time.unwrap() - 1.0 / 3.0).abs() < 1e-12);
    }
}

#[test]
fn test_average_holding_period_tiny_position_reductions() {
    let ts = dates(4, "2000-01-01", 1);
    for magnitude in [1.0, -1.0, 1e-200, -1e-200] {
        for (positions, want) in
            [(vec![1.0, 0.0], 1.0), (vec![1.0, -1.0, 0.0], 1.0), (vec![1.0, 2.0, 1.0, 0.0], 2.0)]
        {
            let series: Vec<_> =
                ts.iter().copied().zip(positions.iter().map(|p| p * magnitude)).collect();
            let actual = average_holding_period(&series).expect("position reduced");
            assert!((actual - want).abs() < 1e-12);
        }
    }
}
