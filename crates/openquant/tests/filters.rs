use chrono::NaiveDateTime;
use csv::ReaderBuilder;
use openquant::filters::{
    cusum_filter_indices, cusum_filter_timestamps, z_score_filter_indices,
    z_score_filter_timestamps, FilterError, Threshold,
};
use serde::Deserialize;
use serde_json::Value;
use std::fs::File;
use std::path::Path;

#[derive(Debug, Deserialize)]
struct Row {
    date_time: String,
    close: f64,
}

fn fixture_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/filters")
        .canonicalize()
        .expect("fixture dir")
}

fn load_data() -> (Vec<NaiveDateTime>, Vec<f64>) {
    let path = fixture_dir().join("../shared/dollar_bar_sample.csv");
    let mut rdr = ReaderBuilder::new().has_headers(true).from_path(&path).expect("read csv");
    let mut timestamps = Vec::new();
    let mut close = Vec::new();
    for result in rdr.deserialize::<Row>() {
        let row = result.expect("row");
        let ts = NaiveDateTime::parse_from_str(&row.date_time, "%Y-%m-%d %H:%M:%S%.f")
            .expect("parse date");
        timestamps.push(ts);
        close.push(row.close);
    }
    (timestamps, close)
}

fn load_events() -> Value {
    let path = fixture_dir().join("events.json");
    let file = File::open(path).expect("events.json");
    serde_json::from_reader(file).expect("parse events")
}

fn parse_ts(strings: &[Value]) -> Vec<NaiveDateTime> {
    strings
        .iter()
        .map(|v| {
            v.as_str()
                .and_then(|s| NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%H:%M:%S%.f").ok())
                .expect("timestamp")
        })
        .collect()
}

fn as_timestamps(indices: &[usize], timestamps: &[NaiveDateTime]) -> Vec<NaiveDateTime> {
    indices.iter().map(|i| *timestamps.get(*i).expect("timestamp idx")).collect()
}

#[test]
fn cusum_filter_matches_fixture() {
    let (timestamps, close) = load_data();
    let events = load_events();
    let thresholds = [0.005, 0.007, 0.01, 0.015, 0.02, 0.03, 0.04];

    for thresh in thresholds.iter() {
        let key_ts = format!("{thresh}_timestamps");
        let key_idx = format!("{thresh}_index");
        let expected_ts = parse_ts(events["cusum"][&key_ts].as_array().expect("cusum timestamps"));
        let expected_idx =
            parse_ts(events["cusum"][&key_idx].as_array().expect("cusum indices as timestamps"));

        let got_ts =
            cusum_filter_timestamps(&close, &timestamps, Threshold::Scalar(*thresh)).unwrap();
        let got_idx = as_timestamps(
            &cusum_filter_indices(&close, Threshold::Scalar(*thresh)).unwrap(),
            &timestamps,
        );

        assert_eq!(got_ts, expected_ts, "threshold={thresh} timestamps");
        assert_eq!(got_idx, expected_idx, "threshold={thresh} indices");
    }
}

#[test]
fn cusum_dynamic_threshold_matches_fixture() {
    let (timestamps, close) = load_data();
    let events = load_events();
    let expected_ts = parse_ts(
        events["cusum_dynamic"]["timestamps"].as_array().expect("cusum_dynamic timestamps"),
    );
    let expected_idx = parse_ts(
        events["cusum_dynamic"]["index"].as_array().expect("cusum_dynamic index as timestamps"),
    );
    let dyn_threshold: Vec<f64> = close.iter().map(|v| v * 1e-5).collect();

    let got_ts =
        cusum_filter_timestamps(&close, &timestamps, Threshold::Dynamic(dyn_threshold.clone()))
            .unwrap();
    let got_idx = as_timestamps(
        &cusum_filter_indices(&close, Threshold::Dynamic(dyn_threshold)).unwrap(),
        &timestamps,
    );

    assert_eq!(got_ts, expected_ts, "dynamic threshold timestamps");
    assert_eq!(got_idx, expected_idx, "dynamic threshold indices");
}

#[test]
fn z_score_filter_matches_fixture() {
    let (timestamps, close) = load_data();
    let events = load_events();
    let expected_ts =
        parse_ts(events["z_score"]["timestamps"].as_array().expect("z_score timestamps"));
    let expected_idx =
        parse_ts(events["z_score"]["index"].as_array().expect("z_score index as timestamps"));

    let got_ts = z_score_filter_timestamps(&close, &timestamps, 100, 100, 2.0).unwrap();
    let got_idx = as_timestamps(&z_score_filter_indices(&close, 100, 100, 2.0), &timestamps);

    assert_eq!(got_ts, expected_ts, "z-score timestamps");
    assert_eq!(got_idx, expected_idx, "z-score indices");
}

#[test]
fn cusum_checked_reports_missing_dynamic_threshold() {
    let (_timestamps, close) = load_data();
    let short_threshold = vec![0.01; close.len() / 4];
    let err = cusum_filter_indices(&close, Threshold::Dynamic(short_threshold))
        .expect_err("dynamic threshold underflow should return typed error");
    assert!(matches!(err, FilterError::MissingDynamicThreshold { index: _, available: _ }));
    assert!(err.to_string().contains("dynamic threshold missing value"));
}

#[test]
fn z_score_checked_reports_timestamp_shape_mismatch() {
    let (timestamps, close) = load_data();
    let short_ts = &timestamps[..1];
    let err = z_score_filter_timestamps(&close, short_ts, 100, 100, 2.0)
        .expect_err("timestamp mismatch should return typed error");
    assert!(matches!(err, FilterError::TimestampIndexOutOfBounds { index: _, available: _ }));
    assert!(err.to_string().contains("out of bounds"));
}

#[test]
fn cusum_extreme_finite_ratios_preserve_log_threshold() {
    // 2^600 / 2^-600 = 2^1200, outside binary64, but the log return is
    // exactly 1200 ln 2 mathematically (~831.7766). Include both directions.
    let low = 2.0_f64.powi(-600);
    let high = 2.0_f64.powi(600);
    let close = [low, high, low];
    assert_eq!(
        cusum_filter_indices(&close, Threshold::Scalar(832.0)).unwrap(),
        Vec::<usize>::new()
    );
    assert_eq!(cusum_filter_indices(&close, Threshold::Scalar(831.0)).unwrap(), [1, 2]);
}

#[test]
fn cusum_subnormal_ratio_rounding_does_not_inflate_event() {
    // The exact ratio 3 * 2^-1076 is 0.75 subnormal ulp and rounds to
    // one ulp. Its true log is ln(3) - 1076 ln(2), about -744.728.
    let low = f64::from_bits(3);
    let close = [4.0, low];
    assert_eq!(cusum_filter_indices(&close, Threshold::Scalar(744.6)).unwrap(), [1]);
    assert_eq!(
        cusum_filter_indices(&close, Threshold::Scalar(745.0)).unwrap(),
        Vec::<usize>::new()
    );
}

#[test]
fn z_score_filter_is_invariant_to_finite_power_of_two_price_scaling() {
    // For [a, 2a], mean = 1.5a and sample std = a/sqrt(2).
    // Hence the last price exceeds the 0.5-sigma band but not the 1-sigma band.
    for exponent in [0, -600, 600] {
        let a = 2.0_f64.powi(exponent);
        let close = [a, 2.0 * a];
        assert_eq!(
            z_score_filter_indices(&close, 2, 2, 0.5),
            [1],
            "exponent={exponent}, 0.5 sigma"
        );
        assert!(
            z_score_filter_indices(&close, 2, 2, 1.0).is_empty(),
            "exponent={exponent}, 1 sigma"
        );
    }
}

#[test]
fn z_score_filter_matches_exact_integer_oracle_away_from_boundary() {
    // For a positive threshold q/2, compare the squares of x - mean
    // and q/2 * std after first checking the sign of x - mean.
    // Integer arithmetic avoids overflow/underflow at the chosen price scales.
    for packed in 0..256 {
        let values: Vec<i64> = (0..4).map(|i| 1 + ((packed >> (2 * i)) & 3)).collect();
        for mean_window in 2..=4 {
            for std_window in 2..=4 {
                for q in [1, 2, 4] {
                    let m = mean_window as i64;
                    let n = std_window as i64;
                    let mut expected = Vec::new();
                    let mut boundary = false;
                    for i in mean_window.max(std_window) - 1..4 {
                        let delta =
                            m * values[i] - values[i + 1 - mean_window..=i].iter().sum::<i64>();
                        let std_slice = &values[i + 1 - std_window..=i];
                        let sum = std_slice.iter().sum::<i64>();
                        let sum_sq = std_slice.iter().map(|x| x * x).sum::<i64>();
                        let lhs = 4 * delta * delta * n * (n - 1);
                        let rhs = q * q * m * m * (n * sum_sq - sum * sum);
                        if delta >= 0 && lhs == rhs && rhs != 0 {
                            boundary = true;
                        }
                        if delta >= 0 && lhs >= rhs {
                            expected.push(i);
                        }
                    }
                    if !boundary {
                        for exponent in [0, -600, 600] {
                            let scale = 2.0_f64.powi(exponent);
                            let close: Vec<_> = values.iter().map(|&x| x as f64 * scale).collect();
                            assert_eq!(
                                z_score_filter_indices(&close, mean_window, std_window, q as f64 / 2.0),
                                expected,
                                "values={values:?}, mean={mean_window}, std={std_window}, q={q}, exponent={exponent}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn z_score_filter_does_not_erase_mean_window_in_mixed_scale_recovery() {
    // The standard-deviation window includes the huge first price, while the
    // mean window contains only the two tiny prices. The last is below mean,
    // so a non-negative threshold cannot fire. Scaling all three by the
    // largest would erase the mean window completely.
    let tiny = 2.0_f64.powi(-600);
    let close = [2.0_f64.powi(600), 2.0 * tiny, tiny];
    assert!(z_score_filter_indices(&close, 2, 3, 0.0).is_empty());
    assert!(z_score_filter_indices(&close, 2, 3, 1.0).is_empty());
}

#[test]
fn z_score_filter_preserves_existing_mixed_scale_decisions_if_recovery_is_lossy() {
    // A common scale can leave nonconstant scaled deviations whose squares
    // still underflow. Preserve the old finite negative band.
    let low = 2.0_f64.powi(-520);
    let close = [2.0_f64.powi(500), low, 2.0 * low];
    assert_eq!(z_score_filter_indices(&close, 3, 2, -2.0_f64.powi(1023)), [2]);

    // A tiny positive threshold still requires a price above the mean.
    let mut close = [2.0_f64.powi(-600); 10];
    close[0] = 2.0_f64.powi(600);
    assert!(z_score_filter_indices(&close, 1, 10, f64::from_bits(1)).is_empty());

    // Two large opposite-sign prices cancel in the original mean.
    let huge = 2.0_f64.powi(600);
    let signed = [huge, -huge, low, 2.0 * low];
    assert!(z_score_filter_indices(&signed, 4, 2, 2.0).is_empty());
}

#[test]
fn z_score_filter_does_not_treat_underflowed_scaled_band_as_zero() {
    // Unlike the earlier erased-price case, these scaled small prices remain
    // exactly representable as normal floats. But threshold * scaled std rounds
    // down to zero, and must not turn a positive band into an equality.
    let mut close = [2.0_f64.powi(-400); 10];
    close[0] = 2.0_f64.powi(600);
    assert!(z_score_filter_indices(&close, 1, 10, f64::from_bits(1)).is_empty());
}

#[test]
fn z_score_filter_does_not_change_signed_price_cancellation_behavior() {
    // Signed prices can cancel so nearly that even losslessly scaled normal
    // inputs produce a rounded-to-zero scaled mean. Recovery is restricted
    // to strictly positive price levels; this legacy signed case stays false.
    let huge = 2.0_f64.powi(600);
    let tiny = 2.0_f64.powi(-422);
    let close = [huge, -huge, -tiny, tiny + 2.0_f64.powi(-474), 0.0];
    assert!(z_score_filter_indices(&close, 5, 5, 0.0).is_empty());
}
