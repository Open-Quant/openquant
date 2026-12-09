use chrono::{Duration, NaiveDateTime};
use openquant::bet_sizing::*;
use serde_json::Value;
use std::fs::File;
use std::path::Path;

fn dates(n: usize, start: &str, days: i64) -> Vec<NaiveDateTime> {
    let base =
        chrono::NaiveDate::parse_from_str(start, "%Y-%m-%d").unwrap().and_hms_opt(0, 0, 0).unwrap();
    (0..n).map(|i| base + Duration::days(i as i64 * days)).collect()
}

fn load_prob_dynamic_budget_fixture() -> Value {
    let fixture_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/bet_sizing/prob_dynamic_budget.json");
    let fixture_file = File::open(fixture_path).unwrap();
    serde_json::from_reader(fixture_file).unwrap()
}

fn standard_events_with_sides(side: [f64; 5]) -> Vec<(NaiveDateTime, NaiveDateTime, f64, f64)> {
    let shift: Vec<Duration> =
        (0..5).map(|i| Duration::hours((24.0 * (0.5 * i as f64 + 1.0)) as i64)).collect();
    let dates_vec = dates(5, "2000-01-01", 1);
    let t1: Vec<(NaiveDateTime, NaiveDateTime)> =
        dates_vec.iter().zip(shift.iter()).map(|(d, s)| (*d, *d + *s)).collect();
    let prob = [0.55, 0.7, 0.95, 0.65, 0.85];
    dates_vec
        .iter()
        .zip(t1.iter())
        .zip(prob.iter())
        .zip(side.iter())
        .map(|(((s, (_st, en)), p), si)| (*s, *en, *p, *si))
        .collect()
}

#[test]
fn test_bet_size_probability_defaults() {
    let events = standard_events_with_sides([1.0, -1.0, 1.0, -1.0, 1.0]);
    let res = bet_size_probability(&events, 2, 0.0, false);
    assert_eq!(res.len(), events.len());
    let fixture = load_prob_dynamic_budget_fixture();
    let expected: Vec<f64> =
        fixture["prob_default"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    for (r, e) in res.iter().map(|(_, v)| *v).zip(expected.iter()) {
        // statrs and scipy evaluate the normal CDF differently in the last ~1e-11.
        assert!((r - e).abs() < 1e-9, "got {r}, reference {e}");
    }
}

#[test]
fn test_bet_size_probability_avg_active() {
    let events = standard_events_with_sides([1.0, -1.0, 1.0, -1.0, 1.0]);
    let res = bet_size_probability(&events, 2, 0.0, true);
    let fixture = load_prob_dynamic_budget_fixture();
    let expected: Vec<f64> =
        fixture["prob_avg"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    assert_eq!(res.len(), expected.len());
    for (r, e) in res.iter().map(|(_, v)| *v).zip(expected.iter()) {
        assert!((r - e).abs() < 1e-9, "got {r}, reference {e}");
    }
}

#[test]
fn test_bet_size_probability_stepsize() {
    let events = standard_events_with_sides([1.0, -1.0, 1.0, -1.0, 1.0]);
    let res = bet_size_probability(&events, 2, 0.1, false);
    let fixture = load_prob_dynamic_budget_fixture();
    let expected: Vec<f64> =
        fixture["prob_step"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    assert_eq!(res.len(), expected.len());
    for (r, e) in res.iter().map(|(_, v)| *v).zip(expected.iter()) {
        assert!((r - e).abs() < 1e-12);
    }
}

#[test]
fn test_bet_size_probability_negative_stepsize_uses_abs() {
    let events = standard_events_with_sides([1.0, -1.0, 1.0, -1.0, 1.0]);
    let pos = bet_size_probability(&events, 2, 0.1, false);
    let neg = bet_size_probability(&events, 2, -0.1, false);
    assert_eq!(pos.len(), neg.len());
    for ((_, p), (_, n)) in pos.iter().zip(neg.iter()) {
        assert!((p - n).abs() < 1e-12);
    }
}

#[test]
fn test_bet_size_dynamic() {
    let _dates = dates(5, "2000-01-01", 1);
    let pos = [25.0, 35.0, 45.0, 40.0, 30.0];
    let max_pos = [55.0; 5];
    let m_p = [75.5, 76.9, 74.1, 67.75, 62.0];
    let f = [80.0, 75.0, 72.5, 65.0, 70.8];
    let res = bet_size_dynamic(&pos, &max_pos, &m_p, &f).unwrap();
    assert_eq!(res.len(), pos.len());
    let fixture = load_prob_dynamic_budget_fixture();
    let exp_bs: Vec<f64> = fixture["dynamic"]["bet_size"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let exp_tpos: Vec<f64> = fixture["dynamic"]["t_pos"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let fixture_col = |key: &str| -> Vec<f64> {
        fixture["dynamic"][key].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
    };
    let exp_lp_book = fixture_col("l_p");
    let exp_lp_path = fixture_col("l_p_path");
    for (i, (b, tp, lp)) in res.iter().enumerate() {
        assert!((b - exp_bs[i]).abs() < 1e-12, "row {i} bet size");
        assert!((tp - exp_tpos[i]).abs() < 1e-12, "row {i} target position");
        // Every row matches the reference's independent implementation of the convention.
        assert!(
            (lp - exp_lp_path[i]).abs() < 1e-9,
            "row {i} limit price {lp}, reference {}",
            exp_lp_path[i]
        );
        // Rows 0 and 4 increase a long position, where Snippet 10.4 as written applies and
        // agrees. Rows 1-3 cross zero, where its loop is empty and it records 0.
        if 0.0 <= pos[i] && pos[i] < *tp {
            assert!((lp - exp_lp_book[i]).abs() < 1e-9, "row {i} vs Snippet 10.4 as written");
        } else {
            assert_eq!(exp_lp_book[i], 0.0, "row {i}: the snippet's loop is empty here");
        }
    }
}

// Hand-worked limit prices (issue #163). With the power curve and w = 1, inv_price is
// f - m, so the limit price is f minus the mean of the positions passed through, over max_pos.
// With the sigmoid and w = 1.44, sizes 0.6 and 0.8 map to f - 0.9 and f - 1.6 (and their
// negatives to f + 0.9 and f + 1.6), since sqrt(1.44 / 0.64) = 1.5 and sqrt(1.44 / 0.36) = 2.

#[test]
fn test_limit_price_power_increasing_long() {
    // 0 -> 4 passes through 1, 2, 3, 4: mean 2.5, limit 100 - 0.25.
    assert!((limit_price_power(4.0, 0.0, 100.0, 1.0, 10.0) - 99.75).abs() < 1e-12);
}

#[test]
fn test_limit_price_power_reducing_long() {
    // 10 -> 5 passes through 9, 8, 7, 6, 5: mean 7, limit 100 - 0.7 (was 0.0).
    let lp = limit_price_power(5.0, 10.0, 100.0, 1.0, 10.0);
    assert!((lp - 99.3).abs() < 1e-12, "{lp}");
}

#[test]
fn test_limit_price_power_sign_flip() {
    // 3 -> -2 passes through 2, 1, 0, -1, -2: mean 0, limit f (was 99.8 / 5 = 19.96).
    let lp = limit_price_power(-2.0, 3.0, 100.0, 1.0, 10.0);
    assert!((lp - 100.0).abs() < 1e-12, "{lp}");
    // -2 -> 3 passes through -1, 0, 1, 2, 3: mean 1, limit 100 - 0.1.
    let lp = limit_price_power(3.0, -2.0, 100.0, 1.0, 10.0);
    assert!((lp - 99.9).abs() < 1e-12, "{lp}");
}

#[test]
fn test_limit_price_power_negative_target() {
    // 0 -> -4 passes through -1, -2, -3, -4: mean -2.5, limit 100 + 0.25 (was 99.75, the
    // price of the matching long).
    let lp = limit_price_power(-4.0, 0.0, 100.0, 1.0, 10.0);
    assert!((lp - 100.25).abs() < 1e-12, "{lp}");
    // Covering a short, -6 -> -2, passes through -5, -4, -3, -2: mean -3.5, limit 100.35.
    let lp = limit_price_power(-2.0, -6.0, 100.0, 1.0, 10.0);
    assert!((lp - 100.35).abs() < 1e-12, "{lp}");
}

#[test]
fn test_limit_price_sigmoid_hand_worked() {
    let (f, w, q) = (100.0, 1.44, 5.0);
    // Increasing 2 -> 4 through 3, 4: (98.4 + 99.1) / 2. Snippet 10.4 gives the same.
    assert!((limit_price_sigmoid(4.0, 2.0, f, w, q) - 98.75).abs() < 1e-12);
    // Reducing 5 -> 3 through 4, 3: the same two prices (was 0.0).
    assert!((limit_price_sigmoid(3.0, 5.0, f, w, q) - 98.75).abs() < 1e-12);
    // Negative target -2 -> -4 through -3, -4: (100.9 + 101.6) / 2 (was 98.75).
    assert!((limit_price_sigmoid(-4.0, -2.0, f, w, q) - 101.25).abs() < 1e-12);
    // Sign flip 4 -> -4 through 3..=-4: 3..=-3 cancel in pairs around f, leaving
    // (7 f + f + 1.6) / 8.
    assert!((limit_price_sigmoid(-4.0, 4.0, f, w, q) - 100.2).abs() < 1e-12);
    // 3 -> -4 through 2..=-4: (7 f + 0.9 + 1.6) / 7.
    assert!((limit_price_sigmoid(-4.0, 3.0, f, w, q) - (100.0 + 2.5 / 7.0)).abs() < 1e-12);
}

#[test]
fn test_limit_price_truncates_positions_and_dispatches() {
    // 4.9 -> 2.2 is the move 4 -> 2, through 3, 2: mean 2.5 over max_pos 10.
    let lp = limit_price(2.2, 4.9, 100.0, 1.0, 10.0, "power").unwrap();
    assert!((lp - 99.75).abs() < 1e-12, "{lp}");
    let lp = limit_price(-4.0, -2.0, 100.0, 1.44, 5.0, "sigmoid").unwrap();
    assert!((lp - 101.25).abs() < 1e-12, "{lp}");
    // Same whole-unit position: nothing to trade.
    assert!(limit_price(3.7, 3.1, 100.0, 1.0, 10.0, "power").unwrap().is_nan());
}

#[test]
fn test_limit_price_short_mirrors_long() {
    // For both curves inv_price(f, w, -m) - f = f - inv_price(f, w, m), so a move and its
    // mirror image have limit prices symmetric about f.
    for (t, p) in [(7.0, 2.0), (2.0, 7.0), (-3.0, 4.0), (0.0, 5.0)] {
        let long = limit_price_sigmoid(t, p, 50.0, 3.0, 12.0);
        let short = limit_price_sigmoid(-t, -p, 50.0, 3.0, 12.0);
        assert!((long + short - 100.0).abs() < 1e-12, "sigmoid {p} -> {t}");
        let long = limit_price_power(t, p, 50.0, 2.0, 12.0);
        let short = limit_price_power(-t, -p, 50.0, 2.0, 12.0);
        assert!((long + short - 100.0).abs() < 1e-12, "power {p} -> {t}");
    }
}

#[test]
fn test_bet_size_budget() {
    let shift: Vec<Duration> =
        (0..5).map(|i| Duration::hours((24.0 * (0.5 * i as f64 + 1.0)) as i64)).collect();
    let t1: Vec<(NaiveDateTime, NaiveDateTime)> =
        dates(5, "2000-01-01", 1).iter().zip(shift.iter()).map(|(d, s)| (*d, *d + *s)).collect();
    let side = [1.0, -1.0, 1.0, -1.0, 1.0];
    let res = bet_size_budget(&t1, &side).unwrap();
    assert_eq!(res.len(), t1.len());
    let fixture = load_prob_dynamic_budget_fixture();
    let exp = fixture["budget"]["bet_size"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect::<Vec<_>>();
    for (r, e) in res.iter().map(|(_, v)| *v).zip(exp.iter()) {
        assert!((r - e).abs() < 1e-12);
    }
}

#[test]
fn test_bet_size_budget_div_zero_short_side() {
    let shift: Vec<Duration> =
        (0..5).map(|i| Duration::hours((24.0 * (0.5 * i as f64 + 1.0)) as i64)).collect();
    let t1: Vec<(NaiveDateTime, NaiveDateTime)> =
        dates(5, "2000-01-01", 1).iter().zip(shift.iter()).map(|(d, s)| (*d, *d + *s)).collect();
    let side = [1.0, 1.0, 1.0, 1.0, 1.0];
    let res = bet_size_budget(&t1, &side).unwrap();
    assert_eq!(res.len(), t1.len());
    for (_, v) in res {
        assert!(v >= 0.0);
    }
}

#[test]
fn test_get_concurrent_sides_counts() {
    let dates_vec = dates(3, "2000-01-01", 1);
    let t1 = vec![
        (dates_vec[0], dates_vec[0] + Duration::days(3)),
        (dates_vec[1], dates_vec[1] + Duration::days(3)),
        (dates_vec[2], dates_vec[2] + Duration::days(1)),
    ];
    let side = [1.0, -1.0, 1.0];
    let res = get_concurrent_sides(&t1, &side).unwrap();
    assert_eq!(res.len(), 3);
    assert_eq!(res[0].1, 1.0);
    assert_eq!(res[0].2, 0.0);
    assert_eq!(res[1].1, 1.0);
    assert_eq!(res[1].2, 1.0);
    assert_eq!(res[2].1, 2.0);
    assert_eq!(res[2].2, 1.0);
}

#[test]
fn test_confirm_and_cast_to_df_all_arrays() {
    let pos = [25.0, 35.0, 45.0];
    let max_pos = [55.0, 55.0, 55.0];
    let m_p = [75.5, 76.9, 74.1];
    let f = [80.0, 75.0, 72.5];
    let res = confirm_and_cast_to_df(&pos, &max_pos, &m_p, &f).unwrap();
    assert_eq!(res.len(), 3);
    assert_eq!(res[0], (25.0, 55.0, 75.5, 80.0));
    assert_eq!(res[2], (45.0, 55.0, 74.1, 72.5));
}

#[test]
fn test_confirm_and_cast_to_df_scalar_like() {
    let pos = [35.0];
    let max_pos = [55.0];
    let m_p = [75.0];
    let f = [80.0];
    let res = confirm_and_cast_to_df(&pos, &max_pos, &m_p, &f).unwrap();
    assert_eq!(res, vec![(35.0, 55.0, 75.0, 80.0)]);
}

#[test]
fn test_confirm_and_cast_to_df_one_series_broadcast() {
    let pos = [25.0, 35.0, 45.0, 40.0, 30.0];
    let max_pos = [55.0];
    let m_p = [75.0];
    let f = [80.0];
    let res = confirm_and_cast_to_df(&pos, &max_pos, &m_p, &f).unwrap();
    assert_eq!(res.len(), 5);
    assert_eq!(res[0], (25.0, 55.0, 75.0, 80.0));
    assert_eq!(res[4], (30.0, 55.0, 75.0, 80.0));
}

#[test]
fn test_confirm_and_cast_to_df_checked_shape_mismatch_error() {
    let pos = [25.0, 35.0, 45.0];
    let max_pos = [55.0, 56.0];
    let m_p = [75.0];
    let f = [80.0];
    let err = confirm_and_cast_to_df(&pos, &max_pos, &m_p, &f)
        .expect_err("shape mismatch should return typed error");
    assert_eq!(err, BetSizingError::ShapeMismatch { name: "max_pos", len: 2, expected: 3 });
    assert!(err.to_string().contains("expected 1 or 3"));
}

#[test]
fn test_cdf_mixture_and_single_above_zero() {
    let fit = [0.0, 1.0, 1.0, 2.0, 0.5];
    let cdf = cdf_mixture(fit[0], fit[1], fit[2], fit[3], fit[4], 0.5).unwrap();
    assert!(cdf > 0.0 && cdf < 1.0);
    let b = single_bet_size_mixed(0.5, &fit).unwrap();
    assert!((-1.0..=1.0).contains(&b));
}

#[test]
fn test_single_bet_size_mixed_below_zero() {
    let fit = [-1.0, 4.0, 2.0, 1.5, 0.4];
    let c0 = cdf_mixture(fit[0], fit[1], fit[2], fit[3], fit[4], 0.0).unwrap();
    let cm = cdf_mixture(fit[0], fit[1], fit[2], fit[3], fit[4], -4.0).unwrap();
    let expected = (cm - c0) / c0;
    let got = single_bet_size_mixed(-4.0, &fit).unwrap();
    assert!((expected - got).abs() < 1e-12);
}

/// Issue #194: a NaN mean used to panic inside `Normal::new(..).unwrap()`.
#[test]
fn test_mixture_functions_reject_non_finite_inputs() {
    fn is_nan_input(err: BetSizingError, want: &str) -> bool {
        matches!(err, BetSizingError::NonFinite { name, value } if name == want && value.is_nan())
    }
    let fit = [0.0, 1.0, 1.0, 2.0, 0.5];
    assert!(is_nan_input(cdf_mixture(f64::NAN, 1.0, 1.0, 2.0, 0.5, 0.0).unwrap_err(), "mu1"));
    assert!(is_nan_input(cdf_mixture(0.0, f64::NAN, 1.0, 2.0, 0.5, 0.0).unwrap_err(), "mu2"));
    assert!(is_nan_input(cdf_mixture(0.0, 1.0, 1.0, f64::NAN, 0.5, 0.0).unwrap_err(), "sigma2"));
    assert!(is_nan_input(cdf_mixture(0.0, 1.0, 1.0, 2.0, f64::NAN, 0.0).unwrap_err(), "p1"));
    assert!(is_nan_input(cdf_mixture(0.0, 1.0, 1.0, 2.0, 0.5, f64::NAN).unwrap_err(), "x"));
    assert_eq!(
        cdf_mixture(f64::INFINITY, 1.0, 1.0, 2.0, 0.5, 0.0).unwrap_err(),
        BetSizingError::NonFinite { name: "mu1", value: f64::INFINITY }
    );
    // An infinite evaluation point is a valid CDF argument.
    assert_eq!(cdf_mixture(0.0, 1.0, 1.0, 2.0, 0.5, f64::INFINITY).unwrap(), 1.0);

    assert!(is_nan_input(single_bet_size_mixed(f64::NAN, &fit).unwrap_err(), "c"));
    let bad_fit = [f64::NAN, 1.0, 1.0, 2.0, 0.5];
    assert!(is_nan_input(single_bet_size_mixed(0.5, &bad_fit).unwrap_err(), "mu1"));

    let d = dates(2, "2000-01-01", 1);
    let t1 = vec![(d[0], d[1]), (d[1], d[1] + Duration::days(1))];
    assert!(is_nan_input(bet_size_reserve(&t1, &[1.0, -1.0], &bad_fit).unwrap_err(), "mu1"));
    let err = bet_size_reserve_with_fit(&t1, &[1.0, -1.0], &bad_fit).unwrap_err();
    assert_eq!(err.to_string(), "input 'mu1' must be finite, got NaN");
}

#[test]
fn test_power_helpers_and_limit_price_equal_pos() {
    let b = bet_size_power(2.0, 0.5).unwrap();
    assert!((b - 0.25).abs() < 1e-12);
    let m = inv_price_power(100.0, 2.0, 0.25);
    assert!((m - 99.5).abs() < 1e-12);
    let p = limit_price_power(10.0, 10.0, 100.0, 2.0, 50.0);
    assert!(p.is_nan());
}

/// AFML 10.2 "reserve" sizing against tests/fixtures/bet_sizing/generate_reserve.py, which
/// counts concurrent long and short bets and maps c_t through a fitted two-Gaussian mixture in
/// scipy. The fit is taken as given (the library fits by EM with a random start, so its own fit
/// is not reproducible); every one of the 500 rows is compared.
#[test]
fn test_bet_size_reserve_matches_reference() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/bet_sizing/reserve_fixture.json");
    let file = File::open(path).expect("fixture");
    let v: Value = serde_json::from_reader(file).expect("json");
    let floats = |key: &str| -> Vec<f64> {
        v["events_active"][key].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
    };
    let fit_vec: Vec<f64> =
        v["fit"].as_array().expect("fit").iter().map(|x| x.as_f64().unwrap()).collect();
    let fit: [f64; 5] = fit_vec.try_into().unwrap();
    let parse = |s: &Value| {
        NaiveDateTime::parse_from_str(s.as_str().unwrap(), "%Y-%m-%d %H:%M:%S%.f").unwrap()
    };
    let t1_vec: Vec<(NaiveDateTime, NaiveDateTime)> = v["events_active"]["index"]
        .as_array()
        .unwrap()
        .iter()
        .zip(v["events_active"]["t1"].as_array().unwrap())
        .map(|(s, e)| (parse(s), parse(e)))
        .collect();
    let side = floats("side");
    let (want_long, want_short, want_c, want_bet) =
        (floats("active_long"), floats("active_short"), floats("c_t"), floats("bet_size"));
    assert_eq!(t1_vec.len(), 500);

    let rows = bet_size_reserve_with_fit(&t1_vec, &side, &fit).unwrap();
    assert_eq!(rows.len(), t1_vec.len());
    for (i, (ts, long, short, c_t, bet)) in rows.iter().enumerate() {
        assert_eq!(*ts, t1_vec[i].0, "row {i} timestamp");
        assert_eq!(*long, want_long[i], "row {i} active_long");
        assert_eq!(*short, want_short[i], "row {i} active_short");
        assert_eq!(*c_t, want_c[i], "row {i} c_t");
        // The mixture CDF is statrs here and scipy there; they differ by ~3e-11.
        assert!((bet - want_bet[i]).abs() < 1e-9, "row {i}: bet {bet}, reference {}", want_bet[i]);
        assert!((single_bet_size_mixed(*c_t, &fit).unwrap() - bet).abs() < 1e-15);
    }
}

#[test]
fn test_bet_size_reserve_fit_and_return_parameters() {
    let dates_vec = dates(8, "2000-01-01", 1);
    let t1 = vec![
        (dates_vec[0], dates_vec[0] + Duration::days(3)),
        (dates_vec[1], dates_vec[1] + Duration::days(3)),
        (dates_vec[2], dates_vec[2] + Duration::days(3)),
        (dates_vec[3], dates_vec[3] + Duration::days(2)),
        (dates_vec[4], dates_vec[4] + Duration::days(2)),
        (dates_vec[5], dates_vec[5] + Duration::days(2)),
        (dates_vec[6], dates_vec[6] + Duration::days(1)),
        (dates_vec[7], dates_vec[7] + Duration::days(1)),
    ];
    let side = [1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0];

    let (rows, params_opt) = bet_size_reserve_full(&t1, &side, 8, 1e-6, 500, true).unwrap();
    assert_eq!(rows.len(), t1.len());
    let params = params_opt.expect("expected fit parameters");
    assert!(params[2] > 0.0);
    assert!(params[3] > 0.0);
    assert!(params[4] > 0.0 && params[4] < 1.0);
    for (_, _, _, _, b) in rows {
        assert!((-1.0..=1.0).contains(&b));
    }
}

#[test]
fn test_sigmoid_finite_inputs_do_not_overflow_intermediate_square() {
    // AFML 10.4: x/sqrt(w+x²) rounds to +/-1 for w=1 and |x|=1e200.
    for sign in [-1.0, 1.0] {
        assert_eq!(bet_size_sigmoid(1.0, sign * 1e200), sign);
        assert_eq!(get_target_pos_sigmoid(1.0, sign * 1e200, 0.0, 50.0), sign * 50.0);
        // w=x² gives 1/sqrt(2); allow a few binary64 ulps for decimal inputs.
        let got = bet_size_sigmoid(1e308, sign * 1e154);
        assert!((got - sign * std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-15);
    }
}

#[test]
fn test_inverse_sigmoid_finite_result_survives_intermediate_overflow() {
    // m=3/5 and sqrt(1-m²)=4/5 imply f - (3/4)*sqrt(w).
    // The decimal m is rounded in binary64; 1e-15 relative allows that rounding.
    let expected = 0.75 * 1.7e308_f64.sqrt();
    for sign in [-1.0, 1.0] {
        let got = inv_price_sigmoid(0.0, 1.7e308, sign * 0.6);
        assert!((got / (-sign * expected) - 1.0).abs() < 1e-15, "got {got}");
    }
}

#[test]
fn test_sigmoid_exceptional_input_contract_is_unchanged() {
    assert!(bet_size_sigmoid(-1.0, 0.5).is_nan());
    assert!(bet_size_sigmoid(1.0, f64::INFINITY).is_nan());
    assert_eq!(bet_size_sigmoid(f64::INFINITY, 1.0), 0.0);
    assert!(inv_price_sigmoid(0.0, 1.0, 1.0).is_infinite());
    assert!(inv_price_sigmoid(0.0, 1.0, 1.1).is_nan());
    assert!(inv_price_sigmoid(0.0, -1.0, 0.5).is_nan());
}

#[test]
fn test_sigmoid_calibration_recovers_finite_width_from_exceptional_products() {
    // x=2^520, m=1-2^-53. Algebra gives
    // w=2^988*(1-2^-54)/(1-2^-53)^2, within 1e-15 relative of 2^988.
    let divergence = 2.0_f64.powi(520);
    let size = f64::from_bits(1.0_f64.to_bits() - 1);
    let expected = 2.0_f64.powi(988);
    for sign in [-1.0, 1.0] {
        let got = get_w_sigmoid(sign * divergence, sign * size);
        assert!((got / expected - 1.0).abs() < 1e-15, "got {got}");
        // x=m, so x²*(1/m²-1)=1-m², which rounds to 1 for m=1e-200.
        assert_eq!(get_w_sigmoid(sign * 1e-200, sign * 1e-200), 1.0);
    }
    assert_eq!(get_w_sigmoid(0.0, 1e-200), 0.0);
    // x² underflows, but x²/m²=1e-200 remains representable.
    assert!((get_w_sigmoid(1e-200, 1e-100) / 1e-200 - 1.0).abs() < 1e-15);
}

#[test]
fn test_zero_width_sigmoid_preserves_nonzero_subnormal_divergence() {
    for x in [1e-200, f64::from_bits(1), -1e-200, -f64::from_bits(1)] {
        // With w=0 and x!=0 the exact expression is x/|x|.
        assert_eq!(bet_size_sigmoid(0.0, x), x.signum());
    }
    assert!(bet_size_sigmoid(0.0, 0.0).is_nan());
}

#[test]
fn test_sigmoid_calibration_preserves_ordinary_and_invalid_domain_behavior() {
    assert_eq!(get_w_sigmoid(2.0, 0.5), 12.0);
    assert_eq!(get_w_sigmoid(2.0, -0.5), 12.0);
    assert_eq!(get_w_sigmoid(1.0, 2.0), -0.75);
    assert_eq!(get_w_sigmoid(1.0, 0.0), f64::INFINITY);
    assert!(get_w_sigmoid(0.0, 0.0).is_nan());
    assert!(get_w_sigmoid(f64::INFINITY, 1.0).is_nan());
}

#[test]
fn test_sigmoid_subnormal_squared_norm_keeps_relative_accuracy() {
    for sign in [-1.0, 1.0] {
        // With w=0, x/sqrt(x²)=sign(x), even when rounded x² is nonzero subnormal.
        assert_eq!(bet_size_sigmoid(0.0, sign * 1.6e-162), sign);
        // Smallest positive w, x=sqrt(w): the exact size is 1/sqrt(2).
        let width = f64::from_bits(1);
        let got = bet_size_sigmoid(width, sign * width.sqrt());
        assert!((got - sign * std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-15);
        // x=(3/4)*sqrt(w) gives (3/4)/sqrt(1+9/16)=3/5 exactly.
        let got = bet_size_sigmoid(width, sign * 0.75 * width.sqrt());
        assert!((got - sign * 0.6).abs() < 1e-15);
    }
}

#[test]
fn test_inverse_sigmoid_keeps_subnormal_variance_quotient_accurate() {
    // w = 2^-1074, m = ±1/2; the exact adjustment is ∓2^-537 / sqrt(3).
    let width = f64::from_bits(1);
    let magnitude = 2.0_f64.powi(-537) / 3.0_f64.sqrt();
    for sign in [-1.0, 1.0] {
        let got = inv_price_sigmoid(0.0, width, sign * 0.5);
        assert!((got / (-sign * magnitude) - 1.0).abs() <= 4.0 * f64::EPSILON, "{got:e}");
    }
}

#[test]
fn test_sigmoid_width_does_not_magnify_subnormal_square_rounding() {
    // (3 * 2^-539)^2 = 9/16 of the least subnormal. With m = 2^-332,
    // the exact width rounds to 9 * 2^-414; the subtracted x^2 is too small to affect it.
    for sign in [-1.0, 1.0] {
        let got = get_w_sigmoid(sign * 3.0 * 2.0_f64.powi(-539), sign * 2.0_f64.powi(-332));
        assert_eq!(got, 9.0 * 2.0_f64.powi(-414));
    }
}
