//! Direct-scan reference for inclusive spans, duplicate bars and stable event order.
use chrono::{Duration, NaiveDateTime};
use openquant::sample_weights::{get_weights_by_return, get_weights_by_time_decay};

type Event = (NaiveDateTime, NaiveDateTime, f64);
type Bar = (NaiveDateTime, f64);

fn time(t: i64) -> NaiveDateTime {
    chrono::DateTime::UNIX_EPOCH.naive_utc() + Duration::seconds(t)
}

fn covered(event: &Event, t: NaiveDateTime) -> bool {
    event.0 <= t && t <= event.1
}

fn direct_reference(events: &[Event], bars: &[Bar], decay: f64) -> (Vec<f64>, Vec<f64>) {
    let mut by_return: Vec<f64> = events
        .iter()
        .map(|event| {
            bars.windows(2)
                .filter(|w| covered(event, w[1].0))
                .map(|w| {
                    let concurrent = events.iter().filter(|e| covered(e, w[1].0)).count();
                    // Return attribution's legacy timestamp-map count includes duplicate rows.
                    let rows = bars.iter().filter(|b| b.0 == w[1].0).count();
                    (w[1].1 / w[0].1).ln() / (concurrent * rows) as f64
                })
                .sum::<f64>()
                .abs()
        })
        .collect();
    let total: f64 = by_return.iter().sum();
    if total > 0.0 {
        let scale = events.len() as f64 / total;
        by_return.iter_mut().for_each(|w| *w *= scale);
    }

    let mut order: Vec<_> = (0..events.len()).collect();
    order.sort_by_key(|&i| (events[i].0, i));
    let mut cum = 0.0;
    let mut by_decay = vec![0.0; events.len()];
    for i in order {
        let mut n = 0;
        let mut sum = -0.0;
        for bar in bars.iter().filter(|bar| covered(&events[i], bar.0)) {
            n += 1;
            sum += 1.0 / events.iter().filter(|e| covered(e, bar.0)).count() as f64;
        }
        if n > 0 {
            cum += sum / n as f64;
        }
        by_decay[i] = cum;
    }
    let slope = if decay >= 0.0 { (1.0 - decay) / cum } else { 1.0 / ((decay + 1.0) * cum) };
    let intercept = 1.0 - slope * cum;
    by_decay.iter_mut().for_each(|w| {
        *w = intercept + slope * *w;
        if *w < 0.0 {
            *w = 0.0;
        }
    });
    (by_return, by_decay)
}

fn check(events: &[Event], bars: &[Bar]) {
    for decay in [-0.75, 0.0, 0.6, 1.0] {
        let expected = direct_reference(events, bars, decay);
        for (actual, reference) in [
            (get_weights_by_return(events, bars).unwrap(), expected.0),
            (get_weights_by_time_decay(events, bars, decay).unwrap(), expected.1),
        ] {
            assert_eq!(actual.len(), events.len());
            for ((got, &want), event) in actual.iter().zip(&reference).zip(events) {
                assert_eq!(got.0, event.0);
                if want.is_nan() {
                    assert!(got.1.is_nan());
                } else {
                    assert_eq!(got.1.to_bits(), want.to_bits(), "decay={decay}, event={event:?}");
                }
            }
        }
    }
}

#[test]
fn indexed_aggregation_matches_interval_scan_bitwise() {
    let mut state = 0x8264_3435_2243_8123_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for seed in 0..128 {
        let mut bars: Vec<_> = (0..(seed % 31))
            .map(|i| (time(i as i64 / 2 * 3), (next() % 120 + 45) as f64))
            .collect();
        let mut events: Vec<_> = (0..(seed % 17))
            .map(|_| {
                let a = (next() % 91) as i64 - 19;
                let b = a + (next() % 51) as i64;
                (time(a), time(b), 1.0)
            })
            .collect();
        if seed % 3 == 0 {
            events.extend([(time(0), time(0), 1.0), (time(0), time(6), -1.0)]);
        }
        check(&events, &bars);
        if seed % 2 == 0 && !bars.is_empty() {
            let rotation = seed % bars.len();
            bars.rotate_left(rotation);
            check(&events, &bars);
        }
    }
}

#[test]
fn uncovered_nonfinite_bar_does_not_poison_later_event() {
    let bars = [(time(0), 100.0), (time(1), f64::NAN), (time(2), 101.0), (time(3), 103.0)];
    let event = (time(3), time(3), 1.0);
    assert!((get_weights_by_return(&[event], &bars).unwrap()[0].1 - 1.0).abs() <= f64::EPSILON);
    check(&[event, (time(1), time(1), -1.0)], &bars);
}
