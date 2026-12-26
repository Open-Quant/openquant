//! Round the bar's opening NAV and finite instrument contributions together.
//!
//! This addresses reduction error, not rounding inside holdings or instrument P&L.

pub(super) fn sum(opening: f64, mut contributions: impl Iterator<Item = f64> + Clone) -> f64 {
    match contributions.size_hint() {
        (0, Some(0)) => return opening,
        (1, Some(1)) => return opening + contributions.next().unwrap(),
        _ => {}
    }
    let (mut hi, mut lo) = (opening, 0.0);
    for value in contributions.clone() {
        let (sum, residual) = two_sum(hi, value);
        let (low, tail) = two_sum(lo, residual);
        // The two components are exact until one of their updates overflows or
        // needs a third component. Only then replay into the larger accumulator.
        if !sum.is_finite() || !low.is_finite() || tail != 0.0 {
            return exact_sum(opening, contributions);
        }
        (hi, lo) = (sum, low);
    }
    hi + lo
}

// Error-free transform when the result is finite: order operands by magnitude
// before FastTwoSum so the rounding residual is exactly representable.
fn two_sum(mut a: f64, mut b: f64) -> (f64, f64) {
    if a.abs() < b.abs() {
        std::mem::swap(&mut a, &mut b);
    }
    let sum = a + b;
    (sum, b - (sum - a))
}

// A finite f64 is an integer multiple of 2^-1074. The largest coefficient uses
// 2098 bits; 64 more suffice even for usize::MAX contributions plus opening NAV.
const LIMBS: usize = 34;
type Magnitude = [u64; LIMBS];

fn add_word(magnitude: &mut Magnitude, mut index: usize, mut word: u64) {
    while word != 0 {
        let (sum, carry) = magnitude[index].overflowing_add(word);
        magnitude[index] = sum;
        word = u64::from(carry);
        index += 1;
    }
}

fn add(value: f64, positive: &mut Magnitude, negative: &mut Magnitude) {
    let bits = value.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as usize;
    let mut significand = bits & ((1 << 52) - 1);
    if exponent != 0 {
        significand |= 1 << 52;
    }
    let shift = exponent.saturating_sub(1);
    let (word, offset) = (shift / 64, shift % 64);
    let target = if value.is_sign_negative() { negative } else { positive };
    add_word(target, word, significand << offset);
    if offset != 0 {
        add_word(target, word + 1, significand >> (64 - offset));
    }
}

#[cold]
fn exact_sum(opening: f64, contributions: impl Iterator<Item = f64>) -> f64 {
    use std::cmp::Ordering;
    // Nonfinite input has no real-valued sum. Preserve its earlier sequential
    // IEEE behavior even if a finite prefix overflows before reaching it.
    let mut legacy = opening;
    let mut nonfinite = !opening.is_finite();
    let (mut positive, mut negative) = ([0; LIMBS], [0; LIMBS]);
    if !nonfinite {
        add(opening, &mut positive, &mut negative);
    }
    for value in contributions {
        legacy += value;
        nonfinite |= !value.is_finite();
        if !nonfinite {
            add(value, &mut positive, &mut negative);
        }
    }
    if nonfinite {
        return legacy;
    }
    let (large, small, sign) = match positive.iter().rev().cmp(negative.iter().rev()) {
        Ordering::Equal => return 0.0,
        Ordering::Greater => (&mut positive, &negative, 0),
        Ordering::Less => (&mut negative, &positive, 1u64 << 63),
    };
    let mut borrow = false;
    for (large, small) in large.iter_mut().zip(small) {
        let (difference, next) = large.overflowing_sub(*small);
        let (difference, previous) = difference.overflowing_sub(u64::from(borrow));
        *large = difference;
        borrow = next || previous;
    }
    f64::from_bits(sign | rounded_bits(large))
}

fn rounded_bits(coefficient: &Magnitude) -> u64 {
    let top = coefficient.iter().rposition(|word| *word != 0).unwrap();
    let bits = top * 64 + (64 - coefficient[top].leading_zeros() as usize);
    if bits <= 53 {
        // Encoding is contiguous through the first normal binade.
        return coefficient[0];
    }
    let discarded = bits - 53;
    let (word, offset) = (discarded / 64, discarded % 64);
    let mut leading = coefficient[word] >> offset;
    if offset != 0 && top > word {
        leading |= coefficient[word + 1] << (64 - offset);
    }
    let half = discarded - 1;
    let (half_word, half_offset) = (half / 64, half % 64);
    let rounded_up = coefficient[half_word] & (1 << half_offset) != 0
        && (leading & 1 != 0
            || coefficient[half_word] & ((1 << half_offset) - 1) != 0
            || coefficient[..half_word].iter().any(|word| *word != 0));
    // Largest finite binary64 has 2098 coefficient bits. At the midpoint
    // rounding out of that binade naturally encodes infinity.
    if bits > 2098 {
        return f64::INFINITY.to_bits();
    }
    ((discarded as u64) << 52) + leading + u64::from(rounded_up)
}

#[cfg(test)]
mod tests {
    use super::sum;

    #[test]
    fn rounds_normal_ties_and_preserves_signed_subnormal_remainders() {
        let half = f64::EPSILON / 2.0;
        assert_eq!(sum(1.0, [half, 0.0].into_iter()), 1.0);
        assert_eq!(sum(1.0 + f64::EPSILON, [half, 0.0].into_iter()), 1.0 + 2.0 * f64::EPSILON);
        let tiny = f64::from_bits(1);
        for residual in [tiny, -tiny] {
            let max = f64::MAX;
            let values = [max, max, residual, -max, -max];
            assert_eq!(sum(0.0, values.into_iter()).to_bits(), residual.to_bits());
        }
    }

    #[test]
    fn distinguishes_true_overflow_from_rounding_up_at_its_midpoint() {
        // The overflow threshold is MAX + half of the ulp at MAX.
        let half = 2.0f64.powi(970);
        let tiny = f64::from_bits(1);
        assert_eq!(sum(f64::MAX, [half, -tiny].into_iter()), f64::MAX);
        assert_eq!(sum(f64::MAX, [half, 0.0].into_iter()), f64::INFINITY);
        assert_eq!(sum(-f64::MAX, [-half, tiny].into_iter()), -f64::MAX);
        assert_eq!(sum(-f64::MAX, [-half, 0.0].into_iter()), f64::NEG_INFINITY);
    }

    #[test]
    fn preserves_legacy_nonfinite_behavior() {
        let max = f64::MAX;
        // Sequential overflow plus a nonfinite opposing contribution was NaN.
        assert!(sum(max, [max, f64::NEG_INFINITY].into_iter()).is_nan());
        assert!(sum(1.0, [2.0, f64::NAN].into_iter()).is_nan());
    }
}
