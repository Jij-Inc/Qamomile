//! Construction data and certificates for sparse matrix block encodings.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::{BigInt, BigUint};
use num_complex::Complex64;
use num_traits::{Signed, Zero};
use thiserror::Error;

use super::state_preparation::{
    AmplitudeCoordinates, StatePreparationError, mottonen_amplitude_coordinates,
    mottonen_rotation_schedule,
};
use crate::binary64::{SUBNORMAL_EXPONENT, float_to_subnormal_units, ratio_to_f64};

const MAX_SOURCE_ENTRIES: usize = 1 << 20;
const MAX_LOOKUP_ROWS: usize = 4096;
const MAX_PREPARATION_DIMENSION: usize = 16;
const FRACTION_BITS: usize = 256;

/// Why a sparse matrix block encoding could not be constructed.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum MatrixEncodingError {
    /// An input coordinate, dimension, or entry was invalid.
    #[error("invalid sparse matrix shape, coordinates, or finite entries")]
    InvalidMatrix,
    /// Too many source coordinates to consolidate.
    #[error("sparse coordinate input exceeds the work budget")]
    SourceBudget,
    /// An integer entry or duplicate sum is outside the binary64 integer domain.
    #[error("integer matrix entries exceed exact binary64 range")]
    IntegerRange,
    /// Sparse lookup tables exceeded their row budget.
    #[error("sparse lookup table exceeds the 4096-row work budget")]
    LookupBudget,
    /// Row and column preparations exceeded their dimension budget.
    #[error("matrix dimension exceeds the 16-row budget")]
    PreparationBudget,
    /// The normalization or certified error was not representable.
    #[error("matrix normalization and its certified error bound must be finite")]
    NumericRange,
    /// The requested absolute error limit was too small.
    #[error("max_error={requested} is below the certified error bound {bound}")]
    ErrorBudget {
        /// Requested upper bound.
        requested: f64,
        /// Certified upper bound for the stored coordinates.
        bound: f64,
    },
    /// The requested absolute error limit was invalid.
    #[error("max_error must be nonnegative and finite")]
    InvalidErrorBudget,
    /// The common amplitude planner rejected a preparation vector.
    #[error(transparent)]
    Preparation(#[from] StatePreparationError),
}

/// One source matrix coordinate and its finite value.
pub type SparseMatrixEntry = (usize, usize, Complex64);

/// Common reconstruction scale and certified error in matrix units.
#[derive(Clone, Copy, Debug)]
pub struct MatrixEncodingCertificate {
    normalization: f64,
    error_bound: f64,
}

impl MatrixEncodingCertificate {
    /// Return the multiplier that reconstructs the matrix from the projected block.
    #[must_use]
    pub const fn normalization(self) -> f64 {
        self.normalization
    }

    /// Return the certified absolute spectral-norm reconstruction error.
    #[must_use]
    pub const fn error_bound(self) -> f64 {
        self.error_bound
    }
}

/// Reversible sparse lookups and their certified entry rotations.
#[derive(Clone, Debug)]
pub struct SparseAccessEncoding {
    from_columns: Vec<Vec<usize>>,
    from_values: Vec<Vec<usize>>,
    to_columns: Vec<Vec<usize>>,
    rotations: Vec<(f64, f64)>,
    certificate: MatrixEncodingCertificate,
}

impl SparseAccessEncoding {
    /// Map an input column and slot to its output row.
    #[must_use]
    pub fn from_columns(&self) -> &[Vec<usize>] {
        &self.from_columns
    }

    /// Map an input column and slot to its value ID, with zero for absent slots.
    #[must_use]
    pub fn from_values(&self) -> &[Vec<usize>] {
        &self.from_values
    }

    /// Map an output row and slot to its input column.
    #[must_use]
    pub fn to_columns(&self) -> &[Vec<usize>] {
        &self.to_columns
    }

    /// Return pairs of Y-rotation angle and complex phase starting at value ID one.
    #[must_use]
    pub fn rotations(&self) -> &[(f64, f64)] {
        &self.rotations
    }

    /// Return the certified scale and reconstruction error.
    #[must_use]
    pub const fn certificate(&self) -> MatrixEncodingCertificate {
        self.certificate
    }
}

/// Certified row and column preparation coordinates.
#[derive(Clone, Debug)]
pub struct StatePreparationEncoding {
    rows: Vec<AmplitudeCoordinates>,
    columns: Vec<AmplitudeCoordinates>,
    certificate: MatrixEncodingCertificate,
}

impl StatePreparationEncoding {
    /// Return one preparation per matrix row.
    #[must_use]
    pub fn rows(&self) -> &[AmplitudeCoordinates] {
        &self.rows
    }

    /// Return one preparation per matrix column.
    #[must_use]
    pub fn columns(&self) -> &[AmplitudeCoordinates] {
        &self.columns
    }

    /// Return the certified scale and reconstruction error.
    #[must_use]
    pub const fn certificate(&self) -> MatrixEncodingCertificate {
        self.certificate
    }
}

/// Plan paired sparse lookups and certify their stored rotations.
///
/// # Errors
///
/// Rejects malformed matrices, oversized lookup tables, unrepresentable
/// normalization, and constructions exceeding the requested error budget.
pub fn plan_sparse_access_encoding(
    dimension: usize,
    entries: &[SparseMatrixEntry],
    exact_integer: bool,
    max_error: f64,
) -> Result<SparseAccessEncoding, MatrixEncodingError> {
    if dimension > MAX_LOOKUP_ROWS / 2 {
        return Err(MatrixEncodingError::LookupBudget);
    }
    let input = canonical_entries(dimension, entries, exact_integer, max_error)?;
    let entries = input.entries;
    let (sparsity, magnitude) = matrix_facts(dimension, &entries);
    // Each edge sees at most 2s-2 colors already used at its endpoints.
    let slots = (2 * sparsity).saturating_sub(1).next_power_of_two().max(2);
    if dimension * slots > MAX_LOOKUP_ROWS {
        return Err(MatrixEncodingError::LookupBudget);
    }
    let normalization = normalization(magnitude, slots, entries.is_empty())?;
    let mut rotations = Vec::new();
    let mut value_ids = BTreeMap::new();
    let mut row_used = vec![BTreeSet::new(); dimension];
    let mut column_used = vec![BTreeSet::new(); dimension];
    let mut from_columns = vec![vec![0; slots]; dimension];
    let mut from_values = vec![vec![0; slots]; dimension];
    let mut to_columns = vec![vec![0; slots]; dimension];
    let mut worst = BigInt::zero();
    for (row, column, value) in entries {
        let bits = |x: f64| if x == 0.0 { 0 } else { x.to_bits() };
        let id = *value_ids
            .entry((bits(value.re), bits(value.im)))
            .or_insert_with(|| {
                let normalized = value / magnitude;
                let angle = 2.0 * normalized.norm().min(1.0).acos();
                let phase = normalized.arg();
                let amplitude =
                    ComplexInterval::phase(phase, 0).scale(&Interval::trig(angle, 1, false));
                worst = std::mem::take(&mut worst).max(amplitude.error(value, magnitude));
                rotations.push((angle, phase));
                rotations.len()
            });
        let color = (0..slots)
            .find(|slot| !row_used[row].contains(slot) && !column_used[column].contains(slot))
            .ok_or(MatrixEncodingError::LookupBudget)?;
        row_used[row].insert(color);
        column_used[column].insert(color);
        from_columns[column][color] = row;
        from_values[column][color] = id;
        to_columns[row][color] = column;
    }
    let error = worst * sparsity + (input.rounding_error << FRACTION_BITS);
    let certificate = certify(normalization, &error, max_error)?;
    Ok(SparseAccessEncoding {
        from_columns,
        from_values,
        to_columns,
        rotations,
        certificate,
    })
}

/// Plan and certify row and column state preparations.
///
/// # Errors
///
/// Rejects malformed or oversized matrices, unrepresentable coordinates, and
/// constructions exceeding the requested error budget.
pub fn plan_state_preparation_encoding(
    dimension: usize,
    entries: &[SparseMatrixEntry],
    exact_integer: bool,
    max_error: f64,
) -> Result<StatePreparationEncoding, MatrixEncodingError> {
    if dimension > MAX_PREPARATION_DIMENSION {
        return Err(MatrixEncodingError::PreparationBudget);
    }
    let input = canonical_entries(dimension, entries, exact_integer, max_error)?;
    let entries = input.entries;
    let (sparsity, magnitude) = matrix_facts(dimension, &entries);
    let normalization = normalization(magnitude, sparsity, entries.is_empty())?;
    let mut rows = vec![vec![Complex64::default(); 2 * dimension]; dimension];
    let mut columns = rows.clone();
    let mut row_masses = vec![0.0; dimension];
    let mut column_masses = vec![0.0; dimension];
    let mut matrix = vec![vec![Complex64::default(); dimension]; dimension];
    for (row, column, value) in entries {
        let magnitude = value.norm();
        let mass = magnitude / normalization;
        let amplitude = mass.sqrt();
        rows[row][column] = Complex64::new(amplitude, 0.0);
        columns[column][row] = (value / magnitude) * amplitude;
        row_masses[row] += mass;
        column_masses[column] += mass;
        matrix[row][column] = value;
    }

    let prepare = |mut vectors: Vec<Vec<Complex64>>, masses: Vec<f64>| {
        vectors
            .iter_mut()
            .zip(masses)
            .map(|(vector, mass)| {
                vector[dimension] = Complex64::new((1.0 - mass).max(0.0).sqrt(), 0.0);
                mottonen_amplitude_coordinates(vector)
            })
            .collect::<Result<Vec<_>, _>>()
    };
    let rows = prepare(rows, row_masses)?;
    let columns = prepare(columns, column_masses)?;
    let left = rows
        .iter()
        .map(prepared_intervals)
        .collect::<Result<Vec<_>, _>>()?;
    let right = columns
        .iter()
        .map(prepared_intervals)
        .collect::<Result<Vec<_>, _>>()?;
    let mut worst = BigInt::zero();
    for (row, (target_row, prepared_row)) in matrix.iter().zip(&left).enumerate() {
        for (column, (target, amplitude)) in target_row.iter().zip(prepared_row).enumerate() {
            let product = amplitude.conjugate().multiply(&right[column][row]);
            worst = worst.max(product.error(*target, normalization));
        }
    }
    let error = worst * dimension + (input.rounding_error << FRACTION_BITS);
    let certificate = certify(normalization, &error, max_error)?;
    Ok(StatePreparationEncoding {
        rows,
        columns,
        certificate,
    })
}

struct CanonicalMatrix {
    entries: Vec<SparseMatrixEntry>,
    rounding_error: BigInt,
}

fn canonical_entries(
    dimension: usize,
    entries: &[SparseMatrixEntry],
    exact_integer: bool,
    max_error: f64,
) -> Result<CanonicalMatrix, MatrixEncodingError> {
    if !max_error.is_finite() || max_error < 0.0 {
        return Err(MatrixEncodingError::InvalidErrorBudget);
    }
    if dimension < 2 || !dimension.is_power_of_two() {
        return Err(MatrixEncodingError::InvalidMatrix);
    }
    if entries.len() > MAX_SOURCE_ENTRIES {
        return Err(MatrixEncodingError::SourceBudget);
    }
    let integer_limit = BigInt::from(1_u8) << (SUBNORMAL_EXPONENT + 53);
    let mut sums = BTreeMap::<(usize, usize), (BigInt, BigInt)>::new();
    for &(row, column, value) in entries {
        if row >= dimension || column >= dimension || !value.re.is_finite() || !value.im.is_finite()
        {
            return Err(MatrixEncodingError::InvalidMatrix);
        }
        let real = float_to_subnormal_units(value.re);
        if exact_integer
            && (real.abs() > integer_limit || value.re.fract() != 0.0 || value.im != 0.0)
        {
            return Err(MatrixEncodingError::IntegerRange);
        }
        let (sum_real, sum_imag) = sums.entry((row, column)).or_default();
        *sum_real += real;
        *sum_imag += float_to_subnormal_units(value.im);
    }
    let unit = BigUint::from(1_u8) << SUBNORMAL_EXPONENT;
    let mut canonical = Vec::new();
    let mut rounding_error = BigInt::zero();
    for ((row, column), (real, imag)) in sums {
        if real.is_zero() && imag.is_zero() {
            continue;
        }
        if exact_integer && real.abs() > integer_limit {
            return Err(MatrixEncodingError::IntegerRange);
        }
        let real64 = ratio_to_f64(&real, &unit).ok_or(MatrixEncodingError::NumericRange)?;
        let imag64 = ratio_to_f64(&imag, &unit).ok_or(MatrixEncodingError::NumericRange)?;
        rounding_error += (real - float_to_subnormal_units(real64)).abs()
            + (imag - float_to_subnormal_units(imag64)).abs();
        canonical.push((row, column, Complex64::new(real64, imag64)));
    }
    Ok(CanonicalMatrix {
        entries: canonical,
        rounding_error,
    })
}

fn matrix_facts(dimension: usize, entries: &[SparseMatrixEntry]) -> (usize, f64) {
    let mut rows = vec![0; dimension];
    let mut columns = vec![0; dimension];
    let mut magnitude = 0.0_f64;
    for &(row, column, value) in entries {
        rows[row] += 1;
        columns[column] += 1;
        magnitude = magnitude.max(value.norm());
    }
    (
        rows.into_iter().chain(columns).max().unwrap_or(0),
        magnitude,
    )
}

fn normalization(magnitude: f64, count: usize, empty: bool) -> Result<f64, MatrixEncodingError> {
    if empty {
        return Ok(1.0);
    }
    let multiplier = u32::try_from(count).map_err(|_| MatrixEncodingError::NumericRange)?;
    let normalization = magnitude * f64::from(multiplier);
    if normalization.is_finite() && normalization > 0.0 {
        Ok(normalization)
    } else {
        Err(MatrixEncodingError::NumericRange)
    }
}

fn certify(
    normalization: f64,
    bound: &BigInt,
    max_error: f64,
) -> Result<MatrixEncodingCertificate, MatrixEncodingError> {
    let denominator = BigUint::from(1_u8) << (SUBNORMAL_EXPONENT + FRACTION_BITS);
    let rounded = ratio_to_f64(bound, &denominator).ok_or(MatrixEncodingError::NumericRange)?;
    let error_bound = if float_to_subnormal_units(rounded) << FRACTION_BITS < *bound {
        rounded.next_up()
    } else {
        rounded
    };
    if error_bound > max_error {
        return Err(MatrixEncodingError::ErrorBudget {
            requested: max_error,
            bound: error_bound,
        });
    }
    Ok(MatrixEncodingCertificate {
        normalization,
        error_bound,
    })
}

#[derive(Clone)]
struct Interval {
    low: BigInt,
    high: BigInt,
}

impl Interval {
    fn exact(value: u8) -> Self {
        let scaled = BigInt::from(value) << FRACTION_BITS;
        Self {
            low: scaled.clone(),
            high: scaled,
        }
    }

    fn add(&self, other: &Self) -> Self {
        Self {
            low: &self.low + &other.low,
            high: &self.high + &other.high,
        }
    }

    fn negate(&self) -> Self {
        Self {
            low: -&self.high,
            high: -&self.low,
        }
    }

    fn multiply(&self, other: &Self) -> Self {
        let mut products = [
            &self.low * &other.low,
            &self.low * &other.high,
            &self.high * &other.low,
            &self.high * &other.high,
        ];
        products.sort_unstable();
        Self {
            low: &products[0] >> FRACTION_BITS,
            high: -(-&products[3] >> FRACTION_BITS),
        }
    }

    fn divide_positive(&self, divisor: i64) -> Self {
        let floor = |value: &BigInt| {
            let quotient = value / divisor;
            let adjust = value.is_negative() && (&quotient * divisor != *value);
            quotient - u8::from(adjust)
        };
        Self {
            low: floor(&self.low),
            high: -floor(&-&self.high),
        }
    }

    fn trig(angle: f64, extra_divisor_bits: usize, sine: bool) -> Self {
        debug_assert!(angle.abs() <= std::f64::consts::TAU);
        let shift = SUBNORMAL_EXPONENT + extra_divisor_bits - FRACTION_BITS;
        let exact = float_to_subnormal_units(angle);
        let argument = Self {
            low: &exact >> shift,
            high: -(-exact >> shift),
        };
        let square = argument.multiply(&argument);
        let mut term = if sine { argument } else { Self::exact(1) };
        let mut total = Self::exact(0);
        let degree = i64::from(sine);
        for index in 0..24 {
            total = total.add(&term);
            let next_degree = degree + 2 * index + 2;
            term = term
                .multiply(&square)
                .divide_positive((next_degree - 1) * next_degree)
                .negate();
        }
        // For the bounded gate angles the alternating tail is decreasing.
        let tail = term.low.abs().max(term.high.abs());
        Self {
            low: total.low - &tail,
            high: total.high + tail,
        }
    }

    fn error(&self, target: f64, scale_units: &BigInt) -> BigInt {
        let target = float_to_subnormal_units(target) << FRACTION_BITS;
        (&self.low * scale_units - &target)
            .abs()
            .max((&self.high * scale_units - target).abs())
    }
}

#[derive(Clone)]
struct ComplexInterval {
    real: Interval,
    imag: Interval,
}

impl ComplexInterval {
    fn phase(angle: f64, extra_divisor_bits: usize) -> Self {
        Self {
            real: Interval::trig(angle, extra_divisor_bits, false),
            imag: Interval::trig(angle, extra_divisor_bits, true),
        }
    }

    fn conjugate(&self) -> Self {
        Self {
            real: self.real.clone(),
            imag: self.imag.negate(),
        }
    }

    fn add(&self, other: &Self) -> Self {
        Self {
            real: self.real.add(&other.real),
            imag: self.imag.add(&other.imag),
        }
    }

    fn multiply(&self, other: &Self) -> Self {
        Self {
            real: self
                .real
                .multiply(&other.real)
                .add(&self.imag.multiply(&other.imag).negate()),
            imag: self
                .real
                .multiply(&other.imag)
                .add(&self.imag.multiply(&other.real)),
        }
    }

    fn scale(&self, scale: &Interval) -> Self {
        Self {
            real: self.real.multiply(scale),
            imag: self.imag.multiply(scale),
        }
    }

    fn error(&self, target: Complex64, scale: f64) -> BigInt {
        let units = float_to_subnormal_units(scale);
        self.real.error(target.re, &units) + self.imag.error(target.im, &units)
    }
}

fn prepared_intervals(
    angles: &AmplitudeCoordinates,
) -> Result<Vec<ComplexInterval>, StatePreparationError> {
    let width = angles.width();
    let mut state = vec![
        ComplexInterval {
            real: Interval::exact(0),
            imag: Interval::exact(0)
        };
        1 << width
    ];
    state[0].real = Interval::exact(1);
    let schedule = mottonen_rotation_schedule(width)?;
    rotate_y(&mut state, angles.ry()[0], width - 1);
    for &(angle, target, control) in &schedule {
        rotate_y(&mut state, angles.ry()[angle], target);
        flip_controlled(&mut state, target, control);
    }
    if angles.rz().iter().any(|angle| *angle != 0.0) {
        rotate_z(&mut state, angles.rz()[0], width - 1);
        for &(angle, target, control) in &schedule {
            rotate_z(&mut state, angles.rz()[angle], target);
            flip_controlled(&mut state, target, control);
        }
    }
    if angles.phase() != 0.0 {
        let phase = ComplexInterval::phase(angles.phase(), 0);
        for amplitude in &mut state {
            *amplitude = amplitude.multiply(&phase);
        }
    }
    Ok(state)
}

fn rotate_y(state: &mut [ComplexInterval], angle: f64, target: usize) {
    let cosine = Interval::trig(angle, 1, false);
    let sine = Interval::trig(angle, 1, true);
    let negative = sine.negate();
    let bit = 1 << target;
    for low in (0..state.len()).filter(|index| index & bit == 0) {
        let high = low | bit;
        let (first, second) = (&state[low], &state[high]);
        let low_amplitude = first.scale(&cosine).add(&second.scale(&negative));
        let high_amplitude = first.scale(&sine).add(&second.scale(&cosine));
        state[low] = low_amplitude;
        state[high] = high_amplitude;
    }
}

fn rotate_z(state: &mut [ComplexInterval], angle: f64, target: usize) {
    let positive = ComplexInterval::phase(angle, 1);
    let negative = positive.conjugate();
    for (basis, amplitude) in state.iter_mut().enumerate() {
        let phase = if basis & (1 << target) == 0 {
            &negative
        } else {
            &positive
        };
        *amplitude = amplitude.multiply(phase);
    }
}

fn flip_controlled(state: &mut [ComplexInterval], target: usize, control: usize) {
    let bit = 1 << target;
    for low in (0..state.len()).filter(|index| index & bit == 0 && index & (1 << control) != 0) {
        state.swap(low, low | bit);
    }
}
