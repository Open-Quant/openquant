//! Event-sampling filters: the symmetric CUSUM filter (AFML §2.5.2.1, Snippet 2.4) and a
//! rolling z-score filter ported from mlfinlab.
//!
//! A filter decides which bars become events to label. Both filters take a slice of close
//! **prices** (not returns), oldest first, and return either 0-based positions into that
//! slice or the timestamps at those positions.
//!
//! - [`cusum_filter_indices`] accumulates log returns `ln(p_t / p_{t-1})` in separate upward
//!   and downward accumulators: the positive side is floored at zero, the negative side
//!   capped at zero. It fires on a strict threshold crossing of `h` (in log-return units).
//!   Only the side that fired is reset.
//! - [`z_score_filter_indices`] fires when the price is at or above its rolling mean plus
//!   `k` rolling sample standard deviations (ddof = 1, matching pandas). It is one-sided and
//!   has no reset; it is not from AFML.
//!
//! Each decision uses prices up to bar `t`; a caller-supplied dynamic threshold must also
//! use only information available at that bar to avoid look-ahead.
//!
//! ```
//! use openquant::filters::{cusum_filter_indices, Threshold};
//!
//! # fn main() -> Result<(), openquant::filters::FilterError> {
//! let close = vec![100.0, 100.4, 100.9, 101.3, 101.0, 100.2, 99.6, 99.9];
//! // A 1% threshold: one upward event, then one downward.
//! let events = cusum_filter_indices(&close, Threshold::Scalar(0.01))?;
//! assert_eq!(events, vec![3, 5]);
//! # Ok(())
//! # }
//! ```

use crate::util::log_price::log_price_ratio;
use crate::util::stats;
use chrono::NaiveDateTime;
use std::fmt;

/// Errors returned by the filters in this module.
#[derive(Debug, Clone, PartialEq)]
pub enum FilterError {
    /// A [`Threshold::Dynamic`] vector has no value for bar `index`.
    MissingDynamicThreshold {
        /// Bar position that needed a threshold.
        index: usize,
        /// Length of the dynamic threshold vector.
        available: usize,
    },
    /// An event position has no matching entry in the timestamp slice.
    TimestampIndexOutOfBounds {
        /// Event position (index into `close`).
        index: usize,
        /// Length of the timestamp slice.
        available: usize,
    },
}

impl fmt::Display for FilterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FilterError::MissingDynamicThreshold { index, available } => {
                write!(
                    f,
                    "dynamic threshold missing value at index {index} (available={available})"
                )
            }
            FilterError::TimestampIndexOutOfBounds { index, available } => {
                write!(f, "timestamp index {index} out of bounds for length {available}")
            }
        }
    }
}

impl std::error::Error for FilterError {}

/// CUSUM threshold `h`, in log-return units.
pub enum Threshold {
    /// One threshold for every bar.
    Scalar(f64),
    /// One threshold per bar: bar `t` is compared with element `t` (element 0 is never read,
    /// since the first return is at bar 1). Typically a multiple of a daily-volatility
    /// estimate. Must be at least as long as the price series.
    Dynamic(Vec<f64>),
}

fn threshold_at_checked(threshold: &Threshold, idx: usize) -> Result<f64, FilterError> {
    match threshold {
        Threshold::Scalar(v) => Ok(*v),
        Threshold::Dynamic(v) => v
            .get(idx)
            .copied()
            .ok_or(FilterError::MissingDynamicThreshold { index: idx, available: v.len() }),
    }
}

/// Symmetric CUSUM filter returning event positions (AFML Snippet 2.4).
///
/// For each bar `t >= 1`, with `r_t = ln(close[t] / close[t-1])`:
/// `S+ = max(0, S+ + r_t)`, `S- = min(0, S- + r_t)`. Bar `t` is an event when `S- < -h`
/// (checked first) or `S+ > h`; the accumulator that fired is reset to zero. Returns 0-based
/// positions into `close`, in increasing order. Fewer than two prices yield no events.
///
/// `close` must be positive prices, oldest first. Unlike AFML's snippet, which differences
/// whatever series it is given, this always takes log returns.
///
/// # Errors
///
/// [`FilterError::MissingDynamicThreshold`] if `threshold` is [`Threshold::Dynamic`] and
/// shorter than `close`.
pub fn cusum_filter_indices(
    close: &[f64],
    threshold: Threshold,
) -> Result<Vec<usize>, FilterError> {
    let mut events = Vec::new();
    if close.len() < 2 {
        return Ok(events);
    }

    let mut s_pos = 0.0_f64;
    let mut s_neg = 0.0_f64;

    for i in 1..close.len() {
        let log_ret = log_price_ratio(close[i], close[i - 1]);
        let thresh = threshold_at_checked(&threshold, i)?;

        let pos = s_pos + log_ret;
        let neg = s_neg + log_ret;
        s_pos = pos.max(0.0);
        s_neg = neg.min(0.0);

        if s_neg < -thresh {
            s_neg = 0.0;
            events.push(i);
        } else if s_pos > thresh {
            s_pos = 0.0;
            events.push(i);
        }
    }

    Ok(events)
}

/// Symmetric CUSUM filter returning event timestamps.
///
/// Runs [`cusum_filter_indices`] and maps each event position to `timestamps[position]`.
/// `timestamps` should be aligned with `close`.
///
/// # Errors
///
/// - [`FilterError::MissingDynamicThreshold`] as for [`cusum_filter_indices`].
/// - [`FilterError::TimestampIndexOutOfBounds`] if an event falls beyond the end of
///   `timestamps`.
pub fn cusum_filter_timestamps(
    close: &[f64],
    timestamps: &[NaiveDateTime],
    threshold: Threshold,
) -> Result<Vec<NaiveDateTime>, FilterError> {
    let indices = cusum_filter_indices(close, threshold)?;
    indices
        .into_iter()
        .map(|i| {
            timestamps.get(i).copied().ok_or(FilterError::TimestampIndexOutOfBounds {
                index: i,
                available: timestamps.len(),
            })
        })
        .collect()
}

/// Rolling z-score filter returning event positions (ported from mlfinlab, not in AFML).
///
/// Bar `i` is an event when `close[i] >= mean + threshold * std`, where `mean` is the mean of
/// the last `mean_window` prices and `std` the sample standard deviation (ddof = 1) of the
/// last `std_window` prices, both windows including bar `i`. Evaluation starts at bar
/// `max(mean_window, std_window) - 1`. Returns an empty vector if the series is empty, both
/// windows are zero, or the series is shorter than the longer window.
///
/// The filter is one-sided (only upward excursions fire), works on price levels, and has no
/// reset, so consecutive bars above the band are consecutive events.
pub fn z_score_filter_indices(
    close: &[f64],
    mean_window: usize,
    std_window: usize,
    threshold: f64,
) -> Vec<usize> {
    let mut events = Vec::new();
    let n = close.len();
    if n == 0 {
        return events;
    }
    let window = mean_window.max(std_window);
    if window == 0 || n < window {
        return events;
    }

    for i in (window - 1)..n {
        let start_mean = i + 1 - mean_window;
        let start_std = i + 1 - std_window;
        // Sample deviation (ddof = 1, pandas' default), 0 for a one-value window.
        let mean_prices = &close[start_mean..=i];
        let std_prices = &close[start_std..=i];
        let mean = stats::mean(mean_prices).unwrap_or(f64::NAN);
        let variance = stats::variance(std_prices, 1).unwrap_or(0.0);
        let threshold_val = mean + threshold * variance.sqrt();
        let exceptional_variance = !variance.is_finite()
            || (variance < f64::MIN_POSITIVE
                && std_prices.first().is_some_and(|first| std_prices.iter().any(|v| v != first)));
        let fires = if (!mean.is_finite() || exceptional_variance)
            && !mean_prices.is_empty()
            && !std_prices.is_empty()
            && threshold.is_finite()
            && close[start_mean.min(start_std)..=i].iter().all(|x| x.is_finite() && *x > 0.0)
        {
            // The squared deviations can underflow or overflow even when the
            // z-score comparison is well-defined. Use a common power-of-two
            // price unit only for exceptional, strictly positive finite
            // prices. Signed or zero-valued inputs retain legacy behavior.
            let largest =
                close[start_mean.min(start_std)..=i].iter().map(|x| x.abs()).fold(0.0, f64::max);
            let exponent = largest.to_bits() & 0x7ff0_0000_0000_0000;
            let scale = f64::from_bits(exponent).max(f64::MIN_POSITIVE);
            let scaled_mean: Vec<_> = mean_prices.iter().map(|x| x / scale).collect();
            let scaled_std: Vec<_> = std_prices.iter().map(|x| x / scale).collect();
            let scaled_variance = stats::variance(&scaled_std, 1).unwrap_or(0.0);
            // Different windows can occupy disjoint magnitude ranges. In that
            // case common scaling might erase the smaller prices or still
            // underflow their deviations. Preserve the old comparison rather
            // than use a lossy normalization as evidence of an event.
            let lossless = close[start_mean.min(start_std)..=i].iter().all(|x| {
                let scaled = x / scale;
                scaled * scale == *x && scaled.is_normal()
            });
            let resolved = scaled_variance >= f64::MIN_POSITIVE
                || scaled_std.iter().all(|x| *x == scaled_std[0]);
            let scaled_width = threshold * scaled_variance.sqrt();
            let band_resolved =
                threshold == 0.0 || scaled_variance == 0.0 || scaled_width.is_normal();
            if lossless && resolved && band_resolved {
                let band = stats::mean(&scaled_mean).unwrap_or(f64::NAN) + scaled_width;
                close[i] / scale >= band
            } else {
                close[i] >= threshold_val
            }
        } else {
            close[i] >= threshold_val
        };
        if fires {
            events.push(i);
        }
    }

    events
}

/// Rolling z-score filter returning event timestamps.
///
/// Runs [`z_score_filter_indices`] and maps each event position to `timestamps[position]`.
///
/// # Errors
///
/// [`FilterError::TimestampIndexOutOfBounds`] if an event falls beyond the end of
/// `timestamps`.
pub fn z_score_filter_timestamps(
    close: &[f64],
    timestamps: &[NaiveDateTime],
    mean_window: usize,
    std_window: usize,
    threshold: f64,
) -> Result<Vec<NaiveDateTime>, FilterError> {
    let indices = z_score_filter_indices(close, mean_window, std_window, threshold);
    indices
        .into_iter()
        .map(|i| {
            timestamps.get(i).copied().ok_or(FilterError::TimestampIndexOutOfBounds {
                index: i,
                available: timestamps.len(),
            })
        })
        .collect()
}
