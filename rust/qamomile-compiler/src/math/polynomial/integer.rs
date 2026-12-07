//! Binary64-to-integer objective encoding for bounded GAS arithmetic.

use num_bigint::{BigInt, BigUint};
use num_traits::Signed;
use thiserror::Error;

use super::{CanonicalPolynomial, PolynomialDomain};
use crate::binary64::{
    SUBNORMAL_EXPONENT, float_to_subnormal_units, ratio_to_f64, round_shift_right,
};

/// Maximum sign-inclusive register width for exact GAS integer encoding.
pub const MAX_EXACT_GAS_BITS: usize = 54;

/// Whether approximate GAS encoding scaled the coefficients.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GasQuantization {
    /// No real-valued coefficients required quantization.
    Unscaled,
    /// Some coefficients were aligned to integers without scaling.
    Aligned,
    /// Real-valued coefficients were rounded at the selected precision.
    Scaled,
    /// The automatically selected precision reached the supported limit.
    Clamped,
}

/// Failure to encode a binary GAS objective.
#[derive(Clone, Debug, Eq, PartialEq, Error)]
pub enum IntegerEncodingError {
    /// GAS needs a finite threshold and a BINARY-domain objective.
    #[error("Q7570: GAS encoding requires a BINARY model and finite threshold")]
    InvalidInput,
    /// The common power-of-two scale or scaled coefficients are not finite.
    #[error("Q7570: GAS encoding exceeds finite binary64 scaling")]
    ScaleRange,
    /// Requested precision lies outside the supported integer coefficient domain.
    #[error("Q7570: GAS quantization precision must be between 1 and {MAX_EXACT_GAS_BITS}")]
    Precision,
    /// The exact objective difference would exceed the construction budget.
    #[error(
        "Q7570: exact GAS encoding needs {required} output bits; maximum is {MAX_EXACT_GAS_BITS}"
    )]
    Width {
        /// Sign-inclusive width needed by the exact objective envelope.
        required: usize,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::polynomial::normalize_polynomial;
    use num_bigint::BigUint;

    fn model(coefficients: &[f64], constant: f64) -> CanonicalPolynomial {
        let terms = (0..coefficients.len())
            .map(|index| vec![BigUint::from(index)])
            .collect::<Vec<_>>();
        normalize_polynomial(
            PolynomialDomain::Binary,
            &terms,
            coefficients,
            constant,
            None,
        )
        .expect("valid test polynomial")
    }

    #[test]
    fn fractional_encoding_and_negative_ceil_are_exact() {
        let source = model(&[0.25, -0.5], 0.125);
        let encoded = GasIntegerEncoding::exact(&source, -0.2).expect("exact encoding");
        assert_eq!(encoded.scale().to_bits(), 8.0_f64.to_bits());
        assert_eq!(encoded.offset(), &BigInt::from(2));
        assert_eq!(encoded.polynomial().constant().to_bits(), 1.0_f64.to_bits());
        assert_eq!(
            encoded.polynomial().terms()[0].coefficient().to_bits(),
            2.0_f64.to_bits()
        );
        assert_eq!(
            encoded.polynomial().terms()[1].coefficient().to_bits(),
            (-4.0_f64).to_bits()
        );
        assert_eq!(source.constant().to_bits(), 0.125_f64.to_bits());
        assert_eq!(encoded.output_bits(), 4);
    }

    #[test]
    fn encoding_keeps_small_coefficients_and_rejects_scale_overflow() {
        let encoded = GasIntegerEncoding::exact(&model(&[2.0_f64.powi(-45)], 0.0), 0.0)
            .expect("small exact coefficient");
        assert_eq!(
            encoded.polynomial().terms()[0].coefficient().to_bits(),
            1.0_f64.to_bits()
        );
        assert_eq!(encoded.scale().to_bits(), 2.0_f64.powi(45).to_bits());
        assert_eq!(
            GasIntegerEncoding::exact(&model(&[f64::from_bits(1)], 0.0), 0.0),
            Err(IntegerEncodingError::ScaleRange)
        );
    }

    #[test]
    fn sign_inclusive_width_budget_is_checked_before_scaling() {
        let allowed = GasIntegerEncoding::exact(&model(&[2.0_f64.powi(53) - 1.0], 0.0), 0.0)
            .expect("last allowed positive integer");
        assert_eq!(allowed.output_bits(), MAX_EXACT_GAS_BITS);
        assert_eq!(
            GasIntegerEncoding::exact(&model(&[2.0_f64.powi(53)], 0.0), 0.0),
            Err(IntegerEncodingError::Width { required: 55 })
        );
        assert_eq!(
            GasIntegerEncoding::exact(&model(&[1.0], 0.0), f64::INFINITY),
            Err(IntegerEncodingError::InvalidInput)
        );
    }
}

/// Checked integer objective, strict threshold offset, and safe register width.
#[derive(Clone, Debug, PartialEq)]
pub struct GasIntegerEncoding {
    polynomial: CanonicalPolynomial,
    scale: f64,
    offset: BigInt,
    output_bits: usize,
    quantization: GasQuantization,
}

impl GasIntegerEncoding {
    /// Scale all original coefficients exactly and round only the strict bound.
    ///
    /// The least common power of two makes each binary64 coefficient integral.
    /// An integer objective is below a real threshold exactly when it is below
    /// its ceiling. Bounds are accumulated as integers, without cancellation or
    /// binary64 rounding. No assignment enumeration or circuit expansion occurs.
    ///
    /// # Errors
    ///
    /// Returns [`IntegerEncodingError`] for a non-BINARY model, nonfinite
    /// threshold, nonfinite scale, or an over-budget objective register.
    pub fn exact(
        source: &CanonicalPolynomial,
        threshold: f64,
    ) -> Result<Self, IntegerEncodingError> {
        if source.domain != PolynomialDomain::Binary || !threshold.is_finite() {
            return Err(IntegerEncodingError::InvalidInput);
        }
        let mut fraction_bits = 0_usize;
        for value in
            std::iter::once(source.constant).chain(source.terms.iter().map(|term| term.coefficient))
        {
            let zeros = float_to_subnormal_units(value)
                .trailing_zeros()
                .unwrap_or(1074);
            let required = usize::try_from(1074_u64.saturating_sub(zeros))
                .map_err(|_| IntegerEncodingError::ScaleRange)?;
            fraction_bits = fraction_bits.max(required);
        }
        if fraction_bits > 1023 {
            return Err(IntegerEncodingError::ScaleRange);
        }
        let exponent =
            i32::try_from(fraction_bits).map_err(|_| IntegerEncodingError::ScaleRange)?;
        let scale = 2.0_f64.powi(exponent);
        let shift = SUBNORMAL_EXPONENT - fraction_bits;
        let threshold = ceil_scaled(&float_to_subnormal_units(threshold), shift);
        let constant = float_to_subnormal_units(source.constant) >> shift;
        let offset = constant - threshold;
        let output_bits = objective_width(
            &offset,
            source
                .terms
                .iter()
                .map(|term| float_to_subnormal_units(term.coefficient) >> shift),
        )?;
        if output_bits > MAX_EXACT_GAS_BITS {
            return Err(IntegerEncodingError::Width {
                required: output_bits,
            });
        }
        let mut polynomial = source.clone();
        polynomial.constant *= scale;
        for term in &mut polynomial.terms {
            term.coefficient *= scale;
        }
        if !polynomial.constant.is_finite()
            || polynomial
                .terms
                .iter()
                .any(|term| !term.coefficient.is_finite())
        {
            return Err(IntegerEncodingError::ScaleRange);
        }
        Ok(Self {
            polynomial,
            scale,
            offset,
            output_bits,
            quantization: GasQuantization::Unscaled,
        })
    }

    /// Align decimal noise and quantize a binary objective if necessary.
    ///
    /// Infer up to twelve decimal places within the alignment tolerance.
    /// Quantization rounds each coefficient once using the finite scale.
    /// Account for downward coefficient rounding before taking the threshold
    /// ceiling. The oracle can miss near-threshold assignments, but every
    /// marked assignment satisfies the original strict inequality.
    ///
    /// # Errors
    ///
    /// Rejects invalid input, unsupported precision, and unrepresentable scaling.
    pub fn approximate(
        source: &CanonicalPolynomial,
        threshold: f64,
        precision: Option<usize>,
    ) -> Result<Self, IntegerEncodingError> {
        if source.domain != PolynomialDomain::Binary || !threshold.is_finite() {
            return Err(IntegerEncodingError::InvalidInput);
        }
        if precision.is_some_and(|bits| !(1..=MAX_EXACT_GAS_BITS).contains(&bits)) {
            return Err(IntegerEncodingError::Precision);
        }

        let unit = BigUint::from(1_u8) << SUBNORMAL_EXPONENT;
        let (aligned, denominator) = align_decimal_coefficients(source)?;
        let has_fraction = aligned.iter().any(|value| value.fract() != 0.0);
        let (scale, quantization) = if has_fraction {
            let maximum = aligned.iter().copied().map(f64::abs).fold(0.0, f64::max);
            let maximum_units = float_to_subnormal_units(maximum);
            let maximum_units = maximum_units.magnitude();
            let (bits, quantization) = if let Some(bits) = precision {
                (bits, GasQuantization::Scaled)
            } else {
                let magnitude = maximum_units * denominator;
                let ratio_bits = ceil_log2_ratio(&magnitude, &unit)?;
                let terms = usize::BITS - (aligned.len() - 1).leading_zeros();
                let desired = ratio_bits + i64::from(terms) + 2;
                let clamped = desired
                    > i64::try_from(MAX_EXACT_GAS_BITS)
                        .map_err(|_| IntegerEncodingError::ScaleRange)?;
                let bits = usize::try_from(desired.max(1))
                    .map_err(|_| IntegerEncodingError::ScaleRange)?
                    .min(MAX_EXACT_GAS_BITS);
                let quantization = if clamped {
                    GasQuantization::Clamped
                } else {
                    GasQuantization::Scaled
                };
                (bits, quantization)
            };
            let numerator = BigInt::from(&unit << (bits - 1));
            let scale = ratio_to_f64(&numerator, maximum_units)
                .filter(|scale| *scale > 0.0)
                .ok_or(IntegerEncodingError::ScaleRange)?;
            (scale, quantization)
        } else {
            let source_values = std::iter::once(source.constant)
                .chain(source.terms.iter().map(|term| term.coefficient));
            let changed = aligned
                .iter()
                .zip(source_values)
                .any(|(effective, original)| effective.to_bits() != original.to_bits());
            let quantization = if changed {
                GasQuantization::Aligned
            } else {
                GasQuantization::Unscaled
            };
            (1.0, quantization)
        };

        let scale_units = float_to_subnormal_units(scale);
        let shift = 2 * SUBNORMAL_EXPONENT;
        let integer_unit = BigUint::from(1_u8);
        let coefficients = aligned
            .into_iter()
            .map(|value| {
                let product = float_to_subnormal_units(value) * &scale_units;
                let integer = BigInt::from_biguint(
                    product.sign(),
                    round_shift_right(product.magnitude(), shift),
                );
                ratio_to_f64(&integer, &integer_unit).ok_or(IntegerEncodingError::ScaleRange)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (&constant, coefficients) = coefficients
            .split_first()
            .ok_or(IntegerEncodingError::InvalidInput)?;
        let integers = coefficients
            .iter()
            .map(|&value| float_to_subnormal_units(value) >> SUBNORMAL_EXPONENT);
        let mut relative_threshold = (float_to_subnormal_units(threshold)
            - float_to_subnormal_units(source.constant))
            * &scale_units;
        // Each binary monomial contributes either zero or its rounding error.
        // Sum the negative errors to lower-bound the encoded objective.
        for (encoded, original) in integers.clone().zip(&source.terms) {
            let error =
                (encoded << shift) - float_to_subnormal_units(original.coefficient) * &scale_units;
            if error.is_negative() {
                relative_threshold += error;
            }
        }
        let offset = -ceil_scaled(&relative_threshold, shift);
        let output_bits = objective_width(&offset, integers)?;

        let mut polynomial = source.clone();
        polynomial.constant = constant;
        for (term, &coefficient) in polynomial.terms.iter_mut().zip(coefficients) {
            term.coefficient = coefficient;
        }
        polynomial.terms.retain(|term| term.coefficient != 0.0);
        Ok(Self {
            polynomial,
            scale,
            offset,
            output_bits,
            quantization,
        })
    }

    /// Return the integer polynomial, retaining original variable IDs.
    #[must_use]
    pub const fn polynomial(&self) -> &CanonicalPolynomial {
        &self.polynomial
    }

    /// Return the finite positive coefficient multiplier.
    #[must_use]
    pub const fn scale(&self) -> f64 {
        self.scale
    }

    /// Return the exact integer offset that the circuit adds before its monomials.
    #[must_use]
    pub const fn offset(&self) -> &BigInt {
        &self.offset
    }

    /// Return whether quantization ran and whether its precision was clamped.
    #[must_use]
    pub const fn quantization(&self) -> GasQuantization {
        self.quantization
    }

    /// Return the minimal safe sign-inclusive objective register width.
    #[must_use]
    pub const fn output_bits(&self) -> usize {
        self.output_bits
    }
}

fn align_decimal_coefficients(
    source: &CanonicalPolynomial,
) -> Result<(Vec<f64>, BigUint), IntegerEncodingError> {
    const TOLERANCE: f64 = 1e-12;
    let values =
        std::iter::once(source.constant).chain(source.terms.iter().map(|term| term.coefficient));
    let denominators = (0..=12)
        .map(|digits| BigUint::from(10_u64.pow(digits)))
        .collect::<Vec<_>>();
    let mut digits = 0;
    for value in values.clone() {
        if (value - value.round_ties_even()).abs() <= TOLERANCE {
            continue;
        }
        for (index, denominator) in denominators.iter().enumerate().skip(digits) {
            if (value - round_decimal(value, denominator)?).abs() <= TOLERANCE {
                digits = index;
                break;
            }
        }
    }
    let denominator = &denominators[digits];
    let aligned = values
        .map(|value| {
            let integer = value.round_ties_even();
            if (value - integer).abs() <= TOLERANCE {
                Ok(integer)
            } else {
                round_decimal(value, denominator)
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((aligned, denominator.clone()))
}

fn round_decimal(value: f64, denominator: &BigUint) -> Result<f64, IntegerEncodingError> {
    let scaled = float_to_subnormal_units(value) * BigInt::from(denominator.clone());
    let rounded = BigInt::from_biguint(
        scaled.sign(),
        round_shift_right(scaled.magnitude(), SUBNORMAL_EXPONENT),
    );
    ratio_to_f64(&rounded, denominator).ok_or(IntegerEncodingError::ScaleRange)
}

fn ceil_log2_ratio(
    numerator: &BigUint,
    denominator: &BigUint,
) -> Result<i64, IntegerEncodingError> {
    let numerator_bits =
        i64::try_from(numerator.bits()).map_err(|_| IntegerEncodingError::ScaleRange)?;
    let denominator_bits =
        i64::try_from(denominator.bits()).map_err(|_| IntegerEncodingError::ScaleRange)?;
    let exponent = numerator_bits - denominator_bits;
    let above_power = if exponent >= 0 {
        numerator > &(denominator << exponent.unsigned_abs())
    } else {
        &(numerator << exponent.unsigned_abs()) > denominator
    };
    Ok(exponent + i64::from(above_power))
}

fn ceil_scaled(units: &BigInt, shift: usize) -> BigInt {
    let floor = units >> shift;
    &floor + u8::from(*units != (&floor << shift))
}

fn objective_width(
    offset: &BigInt,
    coefficients: impl IntoIterator<Item = BigInt>,
) -> Result<usize, IntegerEncodingError> {
    let mut minimum = offset.clone();
    let mut maximum = offset.clone();
    for coefficient in coefficients {
        if coefficient.is_negative() {
            minimum += coefficient;
        } else {
            maximum += coefficient;
        }
    }
    let negative_bits = if minimum.is_negative() {
        (-minimum - 1_u8).bits() + 1
    } else {
        1
    };
    let positive_bits = if maximum.is_positive() {
        maximum.bits() + 1
    } else {
        1
    };
    usize::try_from(negative_bits.max(positive_bits).max(2))
        .map_err(|_| IntegerEncodingError::ScaleRange)
}
