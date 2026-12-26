use chrono::{Duration, NaiveDate, NaiveDateTime};
use criterion::{criterion_group, criterion_main, BatchSize, Bencher, Criterion};
use openquant::bet_sizing::{bet_size_reserve, bet_size_reserve_full};
use openquant::etf_trick::{EtfTrick, Table};
use openquant::sample_weights::{get_weights_by_return, get_weights_by_time_decay};
use openquant::sampling::{
    get_av_uniqueness_from_triple_barrier, get_ind_mat_average_uniqueness, get_ind_matrix,
};
use openquant::structural_breaks::{
    get_chow_type_stat, get_chu_stinchcombe_white_statistics, get_sadf, SadfLags,
};
use std::hint::black_box;

fn fixture_series(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let t = i as f64;
            100.0 + 0.2 * (t / 9.0).sin() + 0.05 * (t / 17.0).cos() + 0.001 * t
        })
        .collect()
}

fn bench_chow(c: &mut Criterion) {
    let log_prices: Vec<_> = fixture_series(1024).into_iter().map(f64::ln).collect();
    c.bench_function("structural_breaks/chow_1024", |b| {
        b.iter(|| black_box(get_chow_type_stat(black_box(&log_prices), 20).expect("chow")));
    });
}

fn bench_csw_prefix(c: &mut Criterion) {
    let prices = fixture_series(1024);
    c.bench_function("structural_breaks/csw_prefix_1024", |b| {
        b.iter(|| {
            std::hint::black_box(
                get_chu_stinchcombe_white_statistics(std::hint::black_box(&prices), "two_sided")
                    .expect("csw"),
            );
        });
    });
}

fn bench_sadf_sm_power(c: &mut Criterion) {
    let prices = fixture_series(320);
    let logs: Vec<f64> = prices.into_iter().map(f64::ln).collect();

    c.bench_function("structural_breaks/get_sadf_sm_power", |b| {
        b.iter(|| {
            let _ = get_sadf(&logs, "sm_power", true, 20, SadfLags::Fixed(5)).expect("sadf");
        });
    });
}

fn bench_bet_sizing_reserve_fit(c: &mut Criterion) {
    let (t1, sides) = synthetic_events(500);

    c.bench_function("bet_sizing/bet_size_reserve_fit", |b| {
        b.iter_batched(
            || (t1.clone(), sides.clone()),
            |(events, dirs)| {
                let (out, params) =
                    bet_size_reserve_full(&events, &dirs, 100, 1e-5, 200, true).unwrap();
                assert_eq!(out.len(), dirs.len());
                assert!(params.is_some());
            },
            BatchSize::SmallInput,
        );
    });
}

fn bench_bet_sizing_reserve_reuse_fit(c: &mut Criterion) {
    let (t1, sides) = synthetic_events(500);

    let (_, params) = bet_size_reserve_full(&t1, &sides, 100, 1e-5, 200, true).unwrap();
    let params = params.expect("fit params");

    c.bench_function("bet_sizing/bet_size_reserve_reuse_fit", |b| {
        b.iter(|| {
            let out = bet_size_reserve(&t1, &sides, &params).unwrap();
            assert_eq!(out.len(), sides.len());
        });
    });
}

/// Overlapping label spans over `n_bars` bars, 6 to 22 bars long.
fn synthetic_spans(n_bars: usize, n_labels: usize) -> Vec<(usize, usize)> {
    (0..n_labels)
        .map(|i| {
            let start = (i * 3) % (n_bars - 20);
            (start, (start + 5 + (i % 17)).min(n_bars - 1))
        })
        .collect()
}

fn bench_av_uniqueness_from_triple_barrier(c: &mut Criterion) {
    let spans = synthetic_spans(1000, 300);
    c.bench_function("sampling/get_av_uniqueness_from_triple_barrier", |b| {
        b.iter(|| {
            let u = get_av_uniqueness_from_triple_barrier(black_box(&spans), 1000).unwrap();
            black_box(u);
        });
    });
}

fn bench_ind_mat_average_uniqueness(c: &mut Criterion) {
    let bars: Vec<usize> = (0..1000).collect();
    let ind = get_ind_matrix(&synthetic_spans(1000, 300), &bars).unwrap();
    c.bench_function("sampling/get_ind_mat_average_uniqueness", |b| {
        b.iter(|| {
            let u = get_ind_mat_average_uniqueness(black_box(&ind)).unwrap();
            black_box(u);
        });
    });
}

fn bench_sample_weights(c: &mut Criterion) {
    let start = chrono::DateTime::UNIX_EPOCH.naive_utc();
    let prices = fixture_series(4096);
    let bars: Vec<_> = prices
        .into_iter()
        .enumerate()
        .map(|(i, price)| (start + Duration::minutes(i as i64), price))
        .collect();
    let events: Vec<_> = synthetic_spans(bars.len(), 700)
        .into_iter()
        .map(|(first, last)| (bars[first].0, bars[last].0, 1.0))
        .collect();

    c.bench_function("sample_weights/return_4096_700", |b| {
        b.iter(|| black_box(get_weights_by_return(black_box(&events), black_box(&bars)).unwrap()));
    });
    c.bench_function("sample_weights/time_decay_4096_700", |b| {
        b.iter(|| {
            black_box(
                get_weights_by_time_decay(black_box(&events), black_box(&bars), 0.5).unwrap(),
            );
        });
    });
}

fn etf_table(rows: usize, width: usize, f: impl Fn(usize, usize) -> f64) -> Table {
    Table {
        index: (0..rows).map(|i| format!("bar_{i}")).collect(),
        columns: (0..width).map(|i| format!("asset_{i}")).collect(),
        values: (0..rows).map(|i| (0..width).map(|j| f(i, j)).collect()).collect(),
    }
}

fn etf_series_case(width: usize, periodic: bool) -> impl FnMut(&mut Bencher<'_>) {
    let rows = 4096;
    let price = |i, j| 40.0 + 0.73 * j as f64 + (i % 19) as f64 * 0.001;
    let open = etf_table(rows, width, price);
    let close = etf_table(rows, width, |i, j| price(i + 1, j));
    let alloc = etf_table(rows, width, |i, j| {
        let weight = 1.0 + if periodic { ((i / 43 + j) % 7) as f64 * 0.01 } else { 0.0 };
        if j % 3 == 0 {
            -weight
        } else {
            weight
        }
    });
    let carry = etf_table(rows, width, |i, j| if (i + j) % 5 == 0 { 0.000011 } else { -0.000001 });
    let etf = EtfTrick::from_tables(open, close, alloc, carry, None).unwrap();
    let expected = etf.get_etf_series(100).unwrap();
    assert_eq!(expected.len(), rows - 2);
    assert!(expected.iter().all(|(_, nav)| nav.is_finite()));
    move |b| {
        b.iter(|| black_box(black_box(&etf).get_etf_series(100).unwrap()));
    }
}

fn bench_etf_series(c: &mut Criterion) {
    // Literal IDs are also discovered by the performance page generator.
    c.bench_function("etf_trick/series_8_constant", etf_series_case(8, false));
    c.bench_function("etf_trick/series_128_periodic", etf_series_case(128, true));
    c.bench_function("etf_trick/series_512_periodic", etf_series_case(512, true));
}

fn etf_exact_replay_case(width: usize, start: usize) -> impl FnMut(&mut Bencher<'_>) {
    // Flat prices and equal weights give exactly one unit per asset at opening NAV 1.
    // An intermediate same-sign overflow forces exact replay even though the final NAV is 1.
    // Measure the trigger near either end without compounding a poisoned NAV from a prior bar.
    let rows = 4;
    let price = etf_table(rows, width, |_, _| 1.0 / width as f64);
    let alloc = etf_table(rows, width, |_, _| 1.0);
    let carry = etf_table(rows, width, |i, j| {
        if i != 2 || j < start || j >= start + 4 {
            0.0
        } else if j < start + 2 {
            f64::MAX
        } else {
            -f64::MAX
        }
    });
    let etf = EtfTrick::from_tables(price.clone(), price, alloc, carry, None).unwrap();
    assert_eq!(etf.get_etf_series(100).unwrap()[1].1, 1.0);
    move |b| {
        // A batch keeps the reported mean above the CI gate's 50 µs floor.
        b.iter(|| {
            for _ in 0..64 {
                black_box(black_box(&etf).get_etf_series(100).unwrap());
            }
        });
    }
}

fn bench_etf_exact_replay(c: &mut Criterion) {
    let width = 128;
    c.bench_function("etf_trick/exact_replay_128_early", etf_exact_replay_case(width, 0));
    c.bench_function("etf_trick/exact_replay_128_late", etf_exact_replay_case(width, width - 4));
}

fn synthetic_events(n: usize) -> (Vec<(NaiveDateTime, NaiveDateTime)>, Vec<f64>) {
    let start = NaiveDate::from_ymd_opt(2020, 1, 1)
        .expect("valid date")
        .and_hms_opt(0, 0, 0)
        .expect("valid time");

    let mut events = Vec::with_capacity(n);
    let mut side = Vec::with_capacity(n);
    for i in 0..n {
        let s = start + Duration::minutes(i as i64);
        let e = s + Duration::minutes(5 + (i % 7) as i64);
        events.push((s, e));
        side.push(if i % 2 == 0 { 1.0 } else { -1.0 });
    }
    (events, side)
}

criterion_group!(
    perf_hotspots,
    bench_chow,
    bench_csw_prefix,
    bench_sadf_sm_power,
    bench_bet_sizing_reserve_fit,
    bench_bet_sizing_reserve_reuse_fit,
    bench_av_uniqueness_from_triple_barrier,
    bench_ind_mat_average_uniqueness,
    bench_sample_weights,
    bench_etf_series,
    bench_etf_exact_replay
);
criterion_main!(perf_hotspots);
