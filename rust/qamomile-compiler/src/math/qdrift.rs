//! Classical error planning, coefficient preparation, and weighted qDRIFT draws.
//!
//! The result is ordinary library data. Python constructs quantum kernels from
//! these fixed schedules using the existing Pauli-evolution operation.

use num_bigint::BigInt;
use num_traits::ToPrimitive;
use rand::SeedableRng;
use rand::distributions::{Distribution, WeightedIndex};
use rand::rngs::{OsRng, StdRng};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::binary64::exact_sum;

/// One sampled coefficient index and its signed evolution-time multiplier.
#[derive(Clone, Debug, PartialEq)]
pub struct QDriftStep {
    term: usize,
    time_scale: f64,
}

impl QDriftStep {
    /// Return the index in the supplied coefficient sequence.
    #[must_use]
    pub const fn term(&self) -> usize {
        self.term
    }

    /// Return `sign(coefficient) * sum(abs(coefficients)) / steps`.
    #[must_use]
    pub const fn time_scale(&self) -> f64 {
        self.time_scale
    }
}

/// Failure to prepare finite qDRIFT coefficients or allocate their schedules.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum QDriftError {
    /// A circuit or ensemble has no requested steps.
    #[error("Q7751: qDRIFT steps and num_circuits must be positive")]
    InvalidCounts,
    /// The input contains no coefficient or a zero or nonfinite coefficient.
    #[error("Q7753: qDRIFT requires a nonempty sequence of finite nonzero coefficients")]
    InvalidCoefficients,
    /// Schedule sizes overflow platform arithmetic or an allocation fails.
    #[error("Q7754: qDRIFT schedules exceed platform allocation limits or available memory")]
    Allocation,
    /// Normalization, probabilities, or the positive time scale are not finite.
    #[error("Q7755: qDRIFT normalization and positive time scale must be finite and representable")]
    CoefficientRange,
    /// The operating system cannot initialize the random generator.
    #[error("Q7756: qDRIFT could not initialize its random generator")]
    RandomSource,
    /// The requested tolerance or evolution time is outside its domain.
    #[error("Q7757: qDRIFT epsilon must be finite and positive, and time must be finite")]
    InvalidErrorTarget,
    /// No positive platform-sized step count satisfies the requested bound.
    #[error("Q7758: qDRIFT error target requires more steps than the native index range")]
    StepCountRange,
}

/// Choose a positive step count from Campbell's full averaged-channel bound.
///
/// With `lambda = sum(abs(coefficients))` and `a = lambda * abs(time)`, choose
/// the least positive count satisfying `2*a*a/N * exp(2*a/N) <= epsilon`
/// under binary64 evaluation. This includes the exponential factor rather than
/// using the large-count approximation. The guarantee concerns the average over
/// circuit choices at the supplied signed evolution time.
/// Scalar identity coefficients are excluded because their phase is exact.
///
/// Empty coefficients and zero time require only the minimum count of one.
/// Search uses logarithmic comparisons where direct evaluation would overflow
/// or underflow, takes logarithmic time in the result, and allocates no schedule.
///
/// # Errors
///
/// Returns [`QDriftError`] for invalid inputs, an unrepresentable coefficient
/// normalization, or a required count outside the platform's index range.
pub fn qdrift_step_count(
    coefficients: &[f64],
    time: f64,
    epsilon: f64,
) -> Result<usize, QDriftError> {
    if !time.is_finite() || !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(QDriftError::InvalidErrorTarget);
    }
    if coefficients.is_empty() {
        return Ok(1);
    }
    if coefficients
        .iter()
        .any(|coefficient| !coefficient.is_finite() || *coefficient == 0.0)
    {
        return Err(QDriftError::InvalidCoefficients);
    }
    let normalization = coefficient_normalization(coefficients)?;
    let time = time.abs();
    if time == 0.0 {
        return Ok(1);
    }
    let scale = normalization * time;
    let log_scale = normalization.ln() + time.ln();
    let satisfies = |steps| bound_within_tolerance(scale, log_scale, epsilon, steps);
    let mut lower = 0;
    let mut upper = 1;
    while !satisfies(upper) {
        if upper == usize::MAX {
            return Err(QDriftError::StepCountRange);
        }
        lower = upper;
        upper = upper.saturating_mul(2);
    }
    while upper - lower > 1 {
        let middle = lower + (upper - lower) / 2;
        if satisfies(middle) {
            upper = middle;
        } else {
            lower = middle;
        }
    }
    Ok(upper)
}

/// Compare the full bound without discarding an underflowed squared scale.
fn bound_within_tolerance(scale: f64, log_scale: f64, epsilon: f64, steps: usize) -> bool {
    let count = steps.to_f64().expect("platform indices fit binary64 range");
    let bound = 2.0 * scale * scale / count * (2.0 * scale / count).exp();
    if bound.is_normal() {
        // Direct evaluation retains exact-boundary behavior for ordinary inputs.
        return bound <= epsilon;
    }
    let log_count = count.ln();
    let log_bound = std::f64::consts::LN_2 + 2.0 * log_scale - log_count
        + (std::f64::consts::LN_2 + log_scale - log_count).exp();
    log_bound <= epsilon.ln()
}

/// Use the same correctly rounded coefficient norm in planning and sampling.
fn coefficient_normalization(coefficients: &[f64]) -> Result<f64, QDriftError> {
    exact_sum(coefficients.iter().map(|coefficient| coefficient.abs()))
        .filter(|value| *value > 0.0)
        .ok_or(QDriftError::CoefficientRange)
}

/// Draw independent fixed qDRIFT schedules from real nonzero coefficients.
///
/// Each term is drawn with replacement using `abs(coefficient) / lambda`, where
/// `lambda` is the correctly rounded sum of absolute coefficients. Probabilities
/// use ordinary binary64 arithmetic and `rand::distributions::WeightedIndex`.
/// Every selected term receives the signed time multiplier `lambda / steps`.
///
/// An explicit integer seed initializes `StdRng` from the SHA-256 digest of its
/// canonical signed little-endian bytes. An omitted seed requests operating-system
/// randomness. For a fixed explicit seed, increasing `num_circuits` preserves
/// the existing prefix. Reproducibility is a same-version property.
///
/// No fixed entry limit is imposed. Size arithmetic and fallible reservations
/// reject requests that cannot be represented or allocated on the platform.
///
/// # Errors
///
/// Returns [`QDriftError`] for invalid counts or coefficients, nonfinite or zero
/// normalized scales, allocation failure, or an unavailable random source.
pub fn qdrift_schedules(
    coefficients: &[f64],
    steps: usize,
    num_circuits: usize,
    seed: Option<&BigInt>,
) -> Result<Vec<Vec<QDriftStep>>, QDriftError> {
    if steps == 0 || num_circuits == 0 {
        return Err(QDriftError::InvalidCounts);
    }
    if coefficients.is_empty()
        || coefficients
            .iter()
            .any(|coefficient| !coefficient.is_finite() || *coefficient == 0.0)
    {
        return Err(QDriftError::InvalidCoefficients);
    }
    steps
        .checked_mul(num_circuits)
        .and_then(|count| count.checked_mul(size_of::<QDriftStep>()))
        .and_then(|bytes| {
            num_circuits
                .checked_mul(size_of::<Vec<QDriftStep>>())
                .and_then(|outer_bytes| bytes.checked_add(outer_bytes))
        })
        .ok_or(QDriftError::Allocation)?;

    let normalization = coefficient_normalization(coefficients)?;
    let scale = normalization / steps.to_f64().ok_or(QDriftError::Allocation)?;
    if !scale.is_finite() || scale <= 0.0 {
        return Err(QDriftError::CoefficientRange);
    }
    let mut weights = Vec::new();
    weights
        .try_reserve_exact(coefficients.len())
        .map_err(|_| QDriftError::Allocation)?;
    weights.extend(
        coefficients
            .iter()
            .map(|coefficient| coefficient.abs() / normalization),
    );
    let distribution = WeightedIndex::new(weights).map_err(|_| QDriftError::CoefficientRange)?;
    let mut random = match seed {
        Some(seed) => StdRng::from_seed(Sha256::digest(seed.to_signed_bytes_le()).into()),
        None => StdRng::from_rng(OsRng).map_err(|_| QDriftError::RandomSource)?,
    };
    let mut schedules = Vec::new();
    schedules
        .try_reserve_exact(num_circuits)
        .map_err(|_| QDriftError::Allocation)?;
    for _ in 0..num_circuits {
        let mut schedule = Vec::new();
        schedule
            .try_reserve_exact(steps)
            .map_err(|_| QDriftError::Allocation)?;
        for _ in 0..steps {
            let term = distribution.sample(&mut random);
            schedule.push(QDriftStep {
                term,
                time_scale: coefficients[term].signum() * scale,
            });
        }
        schedules.push(schedule);
    }
    Ok(schedules)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direct_bound(scale: f64, steps: usize) -> f64 {
        let count = steps.to_f64().unwrap();
        2.0 * scale * scale / count * (2.0 * scale / count).exp()
    }

    #[test]
    fn planned_count_satisfies_the_full_bound_and_is_minimal() {
        for (coefficients, time, epsilon) in [
            (vec![0.8, 0.6, -0.4], 1.2, 0.01),
            (vec![1.0], 1.0, 0.1),
            (vec![0.01], 1.0, 0.1),
            (vec![1.0, -3.0], 0.7, 2.0),
        ] {
            let steps = qdrift_step_count(&coefficients, time, epsilon).unwrap();
            let scale = coefficients.iter().map(|c| c.abs()).sum::<f64>() * time.abs();
            assert!(direct_bound(scale, steps) <= epsilon);
            assert!(steps == 1 || direct_bound(scale, steps - 1) > epsilon);
        }
        assert_eq!(qdrift_step_count(&[0.8, 0.6, 0.4], 1.2, 0.01), Ok(938));
        // The asymptotic estimate is insufficient while the exponential matters.
        assert!(qdrift_step_count(&[1.0], 1.0, 0.1).unwrap() > 20);
    }

    #[test]
    fn planning_preserves_exact_binary64_boundaries() {
        for steps in [1, 2, 17, 1000] {
            let epsilon = direct_bound(1.0, steps);
            assert_eq!(qdrift_step_count(&[1.0], 1.0, epsilon), Ok(steps));
            assert!(qdrift_step_count(&[1.0], 1.0, epsilon.next_down()).unwrap() > steps);
        }
    }

    #[test]
    fn tighter_tolerance_or_longer_time_increases_planned_count() {
        let baseline = qdrift_step_count(&[0.8, -0.6, 0.4], 1.2, 0.1).unwrap();
        assert!(qdrift_step_count(&[0.8, -0.6, 0.4], 1.2, 0.01).unwrap() > baseline);
        assert!(qdrift_step_count(&[0.8, -0.6, 0.4], 2.4, 0.1).unwrap() > baseline);
        assert_eq!(
            qdrift_step_count(&[0.8, -0.6, 0.4], 1.2, 0.1),
            qdrift_step_count(&[-0.8, 0.6, -0.4], 1.2, 0.1)
        );
        assert_eq!(
            qdrift_step_count(&[0.8, -0.6, 0.4], -1.2, 0.1),
            qdrift_step_count(&[0.8, -0.6, 0.4], 1.2, 0.1)
        );
    }

    #[test]
    fn zero_time_and_scalar_operators_use_the_minimum_count() {
        assert_eq!(qdrift_step_count(&[], 5.0, 0.001), Ok(1));
        assert_eq!(qdrift_step_count(&[1.0, -3.0], 0.0, 0.001), Ok(1));
        assert_eq!(qdrift_step_count(&[], 0.0, f64::from_bits(1)), Ok(1));
    }

    #[test]
    fn planning_retains_small_scales_and_handles_large_products_without_allocating() {
        assert_eq!(qdrift_step_count(&[1e-160], 1.0, 1e-322), Ok(203));
        assert_eq!(
            qdrift_step_count(&[1e-160], 1e-170, f64::from_bits(1)),
            Ok(1)
        );
        assert_eq!(qdrift_step_count(&[1e308], 1e-308, 0.1), Ok(22));
        assert_eq!(
            qdrift_step_count(&[f64::MAX], f64::MAX, 0.1),
            Err(QDriftError::StepCountRange)
        );
        assert_eq!(
            qdrift_step_count(&[1.0], 1.0, f64::from_bits(1)),
            Err(QDriftError::StepCountRange)
        );
    }

    #[test]
    fn invalid_planning_inputs_fail_before_zero_time_or_empty_fast_paths() {
        for epsilon in [0.0, -0.1, f64::NAN, f64::INFINITY] {
            assert_eq!(
                qdrift_step_count(&[], 0.0, epsilon),
                Err(QDriftError::InvalidErrorTarget)
            );
        }
        for time in [f64::NEG_INFINITY, f64::NAN, f64::INFINITY] {
            assert_eq!(
                qdrift_step_count(&[], time, 0.1),
                Err(QDriftError::InvalidErrorTarget)
            );
        }
        for coefficient in [0.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                qdrift_step_count(&[coefficient], 0.0, 0.1),
                Err(QDriftError::InvalidCoefficients)
            );
        }
        assert_eq!(
            qdrift_step_count(&[f64::MAX, f64::MAX], 0.0, 0.1),
            Err(QDriftError::CoefficientRange)
        );
    }

    #[test]
    fn single_term_preserves_sign_and_scale() {
        for coefficient in [-2.0, 2.0] {
            let schedules = qdrift_schedules(&[coefficient], 8, 3, Some(&BigInt::from(5)))
                .expect("single-term schedule");
            assert_eq!(schedules.len(), 3);
            for schedule in schedules {
                assert_eq!(schedule.len(), 8);
                assert!(schedule.iter().all(|step| step.term() == 0
                    && step.time_scale().to_bits() == (coefficient / 8.0).to_bits()));
            }
        }
    }

    #[test]
    fn weighted_draws_follow_magnitudes_and_keep_signed_scales() {
        let schedules = qdrift_schedules(&[1.0, -3.0], 4000, 1, Some(&BigInt::from(7)))
            .expect("weighted schedules");
        let weak = schedules[0].iter().filter(|step| step.term() == 0).count();
        assert!((900..1100).contains(&weak), "1:3 draw count was {weak}");
        for step in &schedules[0] {
            let expected: f64 = if step.term() == 0 { 0.001 } else { -0.001 };
            assert_eq!(step.time_scale().to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn explicit_arbitrary_integer_seeds_are_reproducible_and_keep_prefixes() {
        let large_seed = (BigInt::from(1_u8) << 300_usize) + 17_u8;
        for seed in [BigInt::from(0), BigInt::from(-1), large_seed.clone()] {
            let short = qdrift_schedules(&[1.0, 2.0, -3.0], 64, 2, Some(&seed)).unwrap();
            let repeated = qdrift_schedules(&[1.0, 2.0, -3.0], 64, 2, Some(&seed)).unwrap();
            let extended = qdrift_schedules(&[1.0, 2.0, -3.0], 64, 4, Some(&seed)).unwrap();
            assert_eq!(short, repeated);
            assert_eq!(short, extended[..2]);
        }
        assert_ne!(
            qdrift_schedules(&[1.0, 1.0], 64, 1, Some(&large_seed)).unwrap(),
            qdrift_schedules(&[1.0, 1.0], 64, 1, Some(&BigInt::from(17))).unwrap()
        );
        assert_ne!(
            qdrift_schedules(&[1.0, 1.0], 64, 1, Some(&large_seed)).unwrap(),
            qdrift_schedules(&[1.0, 1.0], 64, 1, Some(&-large_seed)).unwrap()
        );
    }

    #[test]
    fn omitted_seed_uses_fresh_randomness() {
        let first = qdrift_schedules(&[1.0, 1.0], 128, 1, None).unwrap();
        let second = qdrift_schedules(&[1.0, 1.0], 128, 1, None).unwrap();
        assert_ne!(first, second);
    }

    #[test]
    fn normalization_retains_small_residues_and_supports_large_weights() {
        let tiny = 2.0_f64.powi(-53);
        let schedule = qdrift_schedules(&[1.0, tiny, tiny], 1, 1, Some(&BigInt::from(0))).unwrap();
        assert_eq!(
            schedule[0][0].time_scale().to_bits(),
            (1.0 + f64::EPSILON).to_bits()
        );
        let large = f64::MAX / 4.0;
        let schedule = qdrift_schedules(&[large, -large], 2, 1, Some(&BigInt::from(0))).unwrap();
        assert!(schedule[0].iter().all(|step| step.time_scale().is_finite()));
    }

    #[test]
    fn invalid_inputs_and_unrepresentable_scales_are_rejected() {
        for (steps, count) in [(0, 1), (1, 0)] {
            assert_eq!(
                qdrift_schedules(&[1.0], steps, count, None),
                Err(QDriftError::InvalidCounts)
            );
        }
        for coefficients in [vec![], vec![0.0], vec![f64::NAN], vec![f64::INFINITY]] {
            assert_eq!(
                qdrift_schedules(&coefficients, 1, 1, None),
                Err(QDriftError::InvalidCoefficients)
            );
        }
        for (coefficients, steps) in [(vec![f64::MAX, f64::MAX], 1), (vec![f64::from_bits(1)], 2)] {
            assert_eq!(
                qdrift_schedules(&coefficients, steps, 1, None),
                Err(QDriftError::CoefficientRange)
            );
        }
    }

    #[test]
    fn allocation_overflow_is_rejected_before_generating_schedules() {
        for (steps, count) in [(usize::MAX, 1), (1, usize::MAX), (usize::MAX / 2, 3)] {
            assert_eq!(
                qdrift_schedules(&[1.0], steps, count, None),
                Err(QDriftError::Allocation)
            );
        }
    }
}
