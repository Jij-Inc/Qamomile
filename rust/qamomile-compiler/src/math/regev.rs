//! Construction-time coordinates for modular multi-exponentiation and Regev sampling.

use std::f64::consts::PI;

use num_bigint::BigInt;
use num_complex::Complex64;
use thiserror::Error;

use super::number_theory::CheckedModulus;
use super::state_preparation::{
    AmplitudeCoordinates, MAX_AMPLITUDE_COUNT, StatePreparationError,
    mottonen_amplitude_coordinates,
};

use crate::binary64::{SUBNORMAL_EXPONENT, float_to_subnormal_units};

const MAX_COORDINATES: usize = 128;
const MAX_PACKED_COORDINATE_WIDTH: usize = 4096;

/// Failure to prepare a modular or discrete-Gaussian circuit.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum RegevError {
    /// The coordinate count is outside the supported dimensions.
    #[error("bases must contain between 1 and {MAX_COORDINATES} coordinates")]
    CoordinateCount,
    /// The modular circuit cannot represent this modulus.
    #[error("modulus must be greater than two and fit a signed 63-bit word")]
    Modulus,
    /// The base is outside its modular domain.
    #[error("each base must lie between zero and modulus (strictly above one for Regev)")]
    BaseRange,
    /// A base is not a modular unit.
    #[error("each base must be coprime to modulus")]
    NonUnit,
    /// The packed coordinates exceed the circuit construction budget.
    #[error("coordinate_width must be positive and packed coordinates must fit 4096 bits")]
    CoordinateWidth,
    /// The product tree cannot use an unreduced product outside the register.
    #[error("the complete selected-base product must be below modulus")]
    ProductTree,
    /// The radius is not a valid real Gaussian parameter.
    #[error("radius must be finite and positive")]
    Radius,
    /// The finite window exceeds the state-preparation budget.
    #[error("exact Gaussian preparation exceeds the {MAX_AMPLITUDE_COUNT}-entry amplitude budget")]
    GaussianBudget,
    /// The register does not meet the required finite window relation.
    #[error(
        "coordinate_width and radius must satisfy 2 * sqrt(len(bases)) * radius <= 2**coordinate_width < 4 * sqrt(len(bases)) * radius"
    )]
    Window,
    /// The common state-preparation planner rejected the generated amplitudes.
    #[error(transparent)]
    StatePreparation(#[from] StatePreparationError),
}

/// Fixed modular and state-preparation coordinates for Regev sampling.
#[derive(Clone, Debug, PartialEq)]
pub struct RegevPlan {
    squared_bases: Vec<u64>,
    target_width: usize,
    angles: AmplitudeCoordinates,
}

impl RegevPlan {
    /// Return the squared modular bases in input coordinate order.
    #[must_use]
    pub fn squared_bases(&self) -> &[u64] {
        &self.squared_bases
    }

    /// Return the modular product-register width.
    #[must_use]
    pub const fn target_width(&self) -> usize {
        self.target_width
    }

    /// Return fixed amplitude preparation coordinates for one Gaussian window.
    #[must_use]
    pub const fn angles(&self) -> &AmplitudeCoordinates {
        &self.angles
    }
}

/// Validate the packed exponent coordinates and return the modular register width.
///
/// # Errors
///
/// Rejects invalid dimensions, nonunits, and a product tree whose unreduced
/// product does not fit the modular domain.
pub fn modular_multi_exponentiation_width(
    bases: &[u64],
    modulus: u64,
    coordinate_width: usize,
    product_tree: bool,
) -> Result<usize, RegevError> {
    if !(1..=MAX_COORDINATES).contains(&bases.len()) {
        return Err(RegevError::CoordinateCount);
    }
    if coordinate_width == 0 || coordinate_width > MAX_PACKED_COORDINATE_WIDTH / bases.len() {
        return Err(RegevError::CoordinateWidth);
    }
    if !(3..(1_u64 << 62)).contains(&modulus) {
        return Err(RegevError::Modulus);
    }
    let width = modulus.ilog2() + 1;
    let modulus_i64 = i64::try_from(modulus).map_err(|_| RegevError::Modulus)?;
    let domain = CheckedModulus::new(u64::from(width), modulus_i64).ok_or(RegevError::Modulus)?;
    let mut product = 1_u128;
    for &base in bases {
        if !(1..modulus).contains(&base) {
            return Err(RegevError::BaseRange);
        }
        let base_i64 = i64::try_from(base).map_err(|_| RegevError::BaseRange)?;
        if domain.unit(base_i64).is_none() {
            return Err(RegevError::NonUnit);
        }
        if product_tree {
            product *= u128::from(base);
            if product >= u128::from(modulus) {
                return Err(RegevError::ProductTree);
            }
        }
    }
    Ok(width as usize)
}

/// Compute the modular bases and discrete-Gaussian angles for Regev sampling.
///
/// # Errors
///
/// Rejects invalid modular domains, dimension/width budgets and configurations
/// outside the finite-window relation.
pub fn plan_regev(
    bases: &[u64],
    modulus: u64,
    coordinate_width: usize,
    radius: f64,
) -> Result<RegevPlan, RegevError> {
    if coordinate_width > MAX_AMPLITUDE_COUNT.ilog2() as usize {
        return Err(RegevError::GaussianBudget);
    }
    let target_width = modular_multi_exponentiation_width(bases, modulus, coordinate_width, false)?;
    if bases.contains(&1) {
        return Err(RegevError::BaseRange);
    }
    if !radius.is_finite() || radius <= 0.0 {
        return Err(RegevError::Radius);
    }

    let size = 1_u32 << coordinate_width;
    // Square the positive bounds and compare exact binary64 radius units.
    let radius_units = float_to_subnormal_units(radius);
    let scaled_radius_squared = &radius_units * &radius_units * bases.len();
    let size_squared = BigInt::from(u64::from(size).pow(2)) << (2 * SUBNORMAL_EXPONENT);
    if !((&scaled_radius_squared << 2_usize) <= size_squared
        && size_squared < (scaled_radius_squared << 4_usize))
    {
        return Err(RegevError::Window);
    }
    let midpoint = f64::from(size / 2);
    let amplitudes = (0..size)
        .map(|index| {
            let distance = (f64::from(index) - midpoint) / radius;
            Complex64::new((-PI * distance.powi(2)).exp(), 0.0)
        })
        .collect::<Vec<_>>();
    let squared_bases = bases
        .iter()
        .map(|&base| {
            let square = u128::from(base) * u128::from(base);
            u64::try_from(square % u128::from(modulus)).map_err(|_| RegevError::Modulus)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(RegevPlan {
        squared_bases,
        target_width,
        angles: mottonen_amplitude_coordinates(&amplitudes)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_gaussian_window_observes_both_exact_endpoints() {
        assert_eq!(plan_regev(&[2], 3, 2, 1.0), Err(RegevError::Window));
        assert_eq!(
            plan_regev(&[2], 3, 2, 2.0_f64.next_up()),
            Err(RegevError::Window)
        );
        for radius in [1.0_f64.next_up(), 2.0] {
            let plan = plan_regev(&[2], 3, 2, radius).unwrap();
            assert_eq!(plan.squared_bases(), &[1]);
            assert_eq!(plan.angles().width(), 2);
        }
    }
}
