// Preserve ordinary quotient rounding and invalid-input behavior. On positive
// finite endpoints, a quotient outside the normal range can round substantially
// or overflow/underflow before taking the log. Subtracting logs then avoids that
// range loss, and the exceptional ratios are far enough from one not to cancel.
pub(crate) fn log_price_ratio(current: f64, previous: f64) -> f64 {
    let ratio = current / previous;
    if ratio.is_normal() {
        ratio.ln()
    } else {
        exceptional_log_price_ratio(current, previous, ratio)
    }
}

#[cold]
#[inline(never)]
fn exceptional_log_price_ratio(current: f64, previous: f64, ratio: f64) -> f64 {
    if current > 0.0 && current.is_finite() && previous > 0.0 && previous.is_finite() {
        current.ln() - previous.ln()
    } else {
        ratio.ln()
    }
}
