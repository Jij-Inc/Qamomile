//! Target-neutral static circuit projection for verified programs.
//!
//! The projection deliberately starts with a closed, exact subset. Unsupported
//! dynamic values fail before any partial circuit escapes, while allocation,
//! primitive discrete gates, measurement, and ordinary calls share the native
//! specialization-time scalar semantics used by resource analysis.
//! Bounded measurement-driven loop exits become scalar selects and conditional
//! instruction blocks at projection, preserving carry values and loop-else flow.
//! Transient values share immutable logical wire-address maps across carries.
//! Shared-definition remapping detaches a map before changing its addresses;
//! this metadata sharing does not relax verified quantum linear ownership.

mod boolean_store;
mod deferred;
pub(crate) use scalars::compact_circuit_scalars;
pub(crate) use scalars::scalar_depends_on_current_shot;
use scalars::{
    compact_retained_result_scalars, scalar_available_at_branch_entry,
    scalar_depends_on_loop_index, scalar_depends_on_measurement, scalar_identifier,
};
mod arithmetic_gates;
mod calls;
mod control_flow;
mod optimization;
mod pauli;
mod scalars;
pub use deferred::CircuitDefinition;
use deferred::{CallCacheEntry, CallCacheKey};

use super::shot_execution::{CircuitScalarCheck, ClosedQuantumFrontier};
use crate::lowering::modular_realization::ModularRequest;
use crate::lowering::realization::{
    ConfiguredRealization, LoweringConfig, Realization, RealizationCapabilities, RealizationError,
};
use crate::operations::{PrimitiveGateSpec, QuantumOpcode, primitive_gate_spec};
use crate::static_values::{StaticScalar, StaticValue, normalize_aggregate_index};
use crate::types::{Dimension, ScalarType, SemanticType, TypeArena, TypeId};
use crate::{phase_lifting, static_values, wire};
use num_bigint::BigInt;
use num_traits::ToPrimitive;
use prost::Message;
use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;
use thiserror::Error;

const MAX_STATIC_CIRCUIT_INSTRUCTIONS: usize = 1_000_000;
const MAX_STATIC_LOOP_ITERATIONS: u128 = 1_000_000;
const MAX_STATIC_CIRCUIT_VARIANTS: usize = 256;
// Bound host stack use and total expansion work when projecting recursive calls.
const MAX_CIRCUIT_CALL_DEPTH: usize = 64;
const MAX_CIRCUIT_OPERATION_VISITS: u128 = 10_000_000;

/// Stable index of one hash-consed scalar circuit expression.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct CircuitScalarId(u32);

impl CircuitScalarId {
    pub(crate) const fn from_index(index: u32) -> Self {
        Self(index)
    }

    #[cfg(test)]
    pub(crate) const fn test_new(index: u32) -> Self {
        Self(index)
    }

    /// Return the zero-based scalar arena index.
    #[must_use]
    pub const fn index(self) -> u32 {
        self.0
    }
}

/// Closed scalar type universe supported by the circuit-expression DAG.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum CircuitScalarType {
    /// Classical truth value.
    Bool,
    /// Signed integer value.
    Int,
    /// IEEE-754 binary64 value.
    Real,
}

/// One canonical structural component selecting a scalar parameter leaf.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum CircuitParameterPath {
    /// Zero-based position in an array, word, or anonymous product.
    Index(u64),
    /// Stable field name in a named record.
    Field(String),
}

/// One closed exact value supplied at a verified launch boundary.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CircuitLaunchValue {
    /// Classical truth value.
    Bool(bool),
    /// Signed integer value.
    Int(i64),
    /// Canonical signed arbitrary-precision integer bytes.
    BigInt(Box<[u8]>),
    /// IEEE-754 binary64 value retained by exact bits.
    RealBits(u64),
    /// Complex binary64 coordinates retained by exact bits.
    ComplexBits(u64, u64),
    /// One source-ordered positional aggregate.
    Aggregate(Box<[Self]>),
    /// One named record in semantic declaration order.
    Record(Box<[(String, Self)]>),
}

/// One named entrypoint value supplied to native execution or materialization.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CircuitLaunchBinding {
    name: String,
    value: CircuitLaunchValue,
}

impl CircuitLaunchBinding {
    /// Construct one named launch binding.
    #[must_use]
    pub fn new(name: String, value: CircuitLaunchValue) -> Self {
        Self { name, value }
    }

    /// Return the entrypoint parameter name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Return the closed launch value.
    #[must_use]
    pub const fn value(&self) -> &CircuitLaunchValue {
        &self.value
    }
}

/// One closed portable value retained as scalar-operation metadata.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum CircuitScalarAttributeValue {
    /// Exact signed integer metadata.
    Int(i64),
    /// Exact Unicode string metadata.
    String(String),
    /// Source-ordered tuple of exact Unicode strings.
    Strings(Box<[String]>),
}

/// One named attribute on a target-neutral scalar operation.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct CircuitScalarAttribute {
    name: String,
    value: CircuitScalarAttributeValue,
}

impl CircuitScalarAttribute {
    /// Construct one checked scalar attribute inside the compiler crate.
    pub(crate) fn from_parts(name: String, value: CircuitScalarAttributeValue) -> Self {
        Self { name, value }
    }

    /// Return the canonical attribute name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Return the closed portable attribute value.
    #[must_use]
    pub const fn value(&self) -> &CircuitScalarAttributeValue {
        &self.value
    }
}

/// One immutable node in the target-neutral scalar expression DAG.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum CircuitScalarNode {
    /// Invocation-local zero-based logical index, evaluated only with checked context.
    CurrentShot,
    /// Adapter-only numeric binding owned by a native shot template.
    HiddenBinding(u32),
    /// Fixed-shape scalar selection evaluated with native index semantics.
    Indexed {
        /// Scalar index expression.
        index: CircuitScalarId,
        /// Source-ordered fixed scalar leaves.
        elements: Box<[CircuitScalarId]>,
        /// Verified selected scalar type.
        scalar_type: CircuitScalarType,
    },
    /// Exact Boolean literal.
    Bool(bool),
    /// Exact signed integer literal.
    Int(i64),
    /// Exact IEEE-754 binary64 literal stored by bits for total equality.
    RealBits(u64),
    /// One source-ordered device measurement available to runtime control.
    Measurement(u64),
    /// Scoped index of one retained loop; never a launch or result value.
    LoopIndex(u32),
    /// One scalar returned by a structured runtime call frame.
    CallValue {
        /// Stable call-result storage index.
        index: u64,
        /// Verified scalar type of the returned leaf.
        scalar_type: CircuitScalarType,
    },
    /// One scalar launch parameter selected by a canonical structural path.
    Parameter {
        /// User-facing entrypoint parameter name.
        name: String,
        /// Zero or more fixed aggregate projections from the launch slot.
        path: Box<[CircuitParameterPath]>,
        /// Verified scalar leaf type.
        scalar_type: CircuitScalarType,
    },
    /// One classical operation over scalar DAG operands and exact metadata.
    Apply {
        /// Canonical classical opcode.
        opcode: String,
        /// Verified operation result type.
        result_type: CircuitScalarType,
        /// Source-ordered operation metadata.
        attributes: Box<[CircuitScalarAttribute]>,
        /// Source-ordered scalar operands.
        operands: Box<[CircuitScalarId]>,
    },
}

impl CircuitScalarNode {
    pub(crate) fn operands(&self) -> Vec<CircuitScalarId> {
        match self {
            Self::Apply { operands, .. } => operands.to_vec(),
            Self::Indexed {
                index, elements, ..
            } => std::iter::once(*index)
                .chain(elements.iter().copied())
                .collect(),
            _ => Vec::new(),
        }
    }
    /// Return the verified result type of this scalar node.
    #[must_use]
    pub const fn scalar_type(&self) -> CircuitScalarType {
        match self {
            Self::Bool(_) | Self::Measurement(_) => CircuitScalarType::Bool,
            Self::Int(_) | Self::LoopIndex(_) | Self::CurrentShot => CircuitScalarType::Int,
            Self::HiddenBinding(_) | Self::RealBits(_) => CircuitScalarType::Real,
            Self::Indexed { scalar_type, .. } => *scalar_type,
            Self::CallValue { scalar_type, .. } | Self::Parameter { scalar_type, .. } => {
                *scalar_type
            }
            Self::Apply { result_type, .. } => *result_type,
        }
    }
}

/// One typed parameter retained by a target-neutral circuit instruction.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CircuitParameter {
    /// Source-ordered measurement-storage index for an instruction.
    MeasurementIndex(u64),
    /// Scalar angle or phase expression retained by a unitary instruction.
    Scalar(CircuitScalarId),
    /// One scalar leaf written when a structured call frame returns.
    CallResult {
        /// Stable call-result storage slot.
        target: u64,
        /// Verified scalar type of the returned leaf.
        scalar_type: CircuitScalarType,
    },
    /// Canonical portable Hamiltonian literal owned by one instruction.
    Hamiltonian(Box<[u8]>),
    /// Compiler-verified ANF, shared with the portable Boolean realization.
    BooleanPlan(phase_lifting::BooleanLiftPlan),
    /// Shared checked local definition, owned for the executable lifetime.
    Definition(CircuitDefinition),
}

/// One target-neutral instruction in a statically projected circuit.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StaticInstruction {
    opcode: String,
    qubits: Box<[u64]>,
    parameters: Box<[CircuitParameter]>,
    controls: Box<[u64]>,
    condition: Option<CircuitScalarId>,
    regions: Box<[StaticBlock]>,
}

/// One nested target-neutral instruction block.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StaticBlock {
    scalar_checks: Box<[CircuitScalarCheck]>,
    instructions: Box<[StaticInstruction]>,
    return_value: Option<StaticCircuitValue>,
}

impl StaticBlock {
    pub(crate) fn scalar_checks(&self) -> &[CircuitScalarCheck] {
        &self.scalar_checks
    }

    pub(crate) fn instructions_mut(&mut self) -> &mut [StaticInstruction] {
        &mut self.instructions
    }

    pub(crate) fn replace_instructions(&mut self, instructions: Vec<StaticInstruction>) {
        self.instructions = instructions.into_boxed_slice();
    }
    #[cfg(test)]
    pub(crate) fn test_new(instructions: Vec<StaticInstruction>) -> Self {
        Self {
            scalar_checks: Box::new([]),
            instructions: instructions.into_boxed_slice(),
            return_value: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn test_returning(
        instructions: Vec<StaticInstruction>,
        return_value: StaticCircuitValue,
    ) -> Self {
        Self {
            scalar_checks: Box::new([]),
            instructions: instructions.into_boxed_slice(),
            return_value: Some(return_value),
        }
    }

    /// Return source-ordered instructions in this block.
    #[must_use]
    pub fn instructions(&self) -> &[StaticInstruction] {
        &self.instructions
    }

    /// Return the typed value carried by a runtime return exit, when present.
    #[must_use]
    pub fn return_value(&self) -> Option<StaticCircuitResultValue> {
        self.return_value
            .as_ref()
            .and_then(project_static_circuit_result)
    }

    /// Return whether this block exits its enclosing callable.
    #[must_use]
    pub const fn has_runtime_return(&self) -> bool {
        self.return_value.is_some()
    }

    pub(crate) const fn runtime_return_value(&self) -> Option<&StaticCircuitValue> {
        self.return_value.as_ref()
    }
}

impl StaticInstruction {
    pub(crate) fn regions_mut(&mut self) -> &mut [StaticBlock] {
        &mut self.regions
    }

    pub(crate) fn parameters_mut(&mut self) -> &mut [CircuitParameter] {
        &mut self.parameters
    }

    pub(crate) fn remap_segment(
        &mut self,
        wires: &HashMap<u64, u64>,
        measurements: &HashMap<u64, u64>,
    ) -> Result<(), StaticCircuitError> {
        for wire in self.qubits.iter_mut().chain(self.controls.iter_mut()) {
            *wire = *wires
                .get(wire)
                .ok_or_else(|| StaticCircuitError::Missing("segment wire".into()))?;
        }
        for parameter in &mut self.parameters {
            if let CircuitParameter::MeasurementIndex(index) = parameter {
                *index = *measurements.get(index).ok_or_else(|| {
                    StaticCircuitError::Missing("segment measurement index".to_owned())
                })?;
            }
        }
        Ok(())
    }
    #[cfg(test)]
    pub(crate) fn test_new(
        opcode: &str,
        qubits: Vec<u64>,
        parameters: Vec<CircuitParameter>,
        controls: Vec<u64>,
        condition: Option<CircuitScalarId>,
        regions: Vec<StaticBlock>,
    ) -> Self {
        Self {
            opcode: opcode.to_owned(),
            qubits: qubits.into_boxed_slice(),
            parameters: parameters.into_boxed_slice(),
            controls: controls.into_boxed_slice(),
            condition,
            regions: regions.into_boxed_slice(),
        }
    }

    /// Return the logical opcode without the `quantum.` prefix.
    #[must_use]
    pub fn opcode(&self) -> &str {
        &self.opcode
    }

    /// Return source-ordered logical wire indices.
    #[must_use]
    pub fn qubits(&self) -> &[u64] {
        &self.qubits
    }

    /// Return typed target-neutral instruction parameters.
    #[must_use]
    pub fn parameters(&self) -> &[CircuitParameter] {
        &self.parameters
    }

    /// Return source-ordered coherent control wires.
    #[must_use]
    pub fn controls(&self) -> &[u64] {
        &self.controls
    }

    /// Return the optional runtime condition expression.
    #[must_use]
    pub const fn condition(&self) -> Option<CircuitScalarId> {
        self.condition
    }

    /// Return source-ordered structured regions.
    #[must_use]
    pub fn regions(&self) -> &[StaticBlock] {
        &self.regions
    }
}

/// A closed target-neutral circuit projected without runtime specialization.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StaticCircuit {
    optimization_stages: Vec<String>,
    closed_cuts: Box<[ClosedQuantumFrontier]>,
    scalar_checks: Box<[CircuitScalarCheck]>,
    realizations: Box<[ConfiguredRealization]>,
    width: u64,
    measurement_count: u64,
    operation_count: usize,
    instructions: Box<[StaticInstruction]>,
    scalars: Box<[CircuitScalarNode]>,
    result_measurements: Box<[u64]>,
    result_value: Option<StaticCircuitValue>,
}

/// Diagnostic work charged while projecting one target-neutral circuit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StaticCircuitWork {
    operation_visits: u128,
}

impl StaticCircuitWork {
    /// Return the number of dynamically visited `QCore` operations.
    ///
    /// This value describes compiler work and is not a circuit resource metric.
    #[must_use]
    pub const fn operation_visits(self) -> u128 {
        self.operation_visits
    }
}

/// One public result expression retained by a target-neutral static circuit.
///
/// Scalar nodes refer to the circuit's compact scalar arena. Literal payloads
/// are canonical `LiteralProto` bytes so this public boundary does not expose
/// the compiler's private constant-propagation representation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StaticCircuitResultValue {
    /// The sole unit value.
    Unit,
    /// One exact portable literal encoded canonically.
    Literal(Box<[u8]>),
    /// One scalar-expression root.
    Scalar(CircuitScalarId),
    /// One positional product or array.
    Aggregate(Box<[Self]>),
    /// One record in semantic declaration order.
    Record(Box<[(String, Self)]>),
}

/// One portable value retained across static-circuit execution.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum StaticCircuitValue {
    /// The sole unit value.
    Unit,
    /// One exact value outside the runtime scalar-expression universe.
    Portable(StaticValue),
    /// One scalar-expression root.
    Scalar(CircuitScalarId),
    /// Compile-time identity of an owned quantum value crossing a return.
    Wires(Box<[u64]>),
    /// One positional product or array.
    Aggregate(Box<[Self]>),
    /// One record in semantic declaration order.
    Record(Box<[(String, Self)]>),
}

/// A retained result paired with its compact, result-reachable scalar arena.
pub(crate) type CompactResultPlan = (Box<[CircuitScalarNode]>, StaticCircuitValue);

/// One finite launch parameter selected by host dispatch.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CircuitDispatchParameter {
    parameter_index: usize,
    name: String,
    uint_width: Option<u64>,
}

impl CircuitDispatchParameter {
    /// Reconstruct one checked parameter identity from a persistent selector.
    pub(crate) fn from_parts(
        parameter_index: usize,
        name: String,
        uint_width: Option<u64>,
    ) -> Self {
        Self {
            parameter_index,
            name,
            uint_width,
        }
    }

    /// Return the source-ordered entrypoint parameter index.
    #[must_use]
    pub const fn parameter_index(&self) -> usize {
        self.parameter_index
    }

    /// Return the user-facing entrypoint parameter name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Return the fixed unsigned-word width represented by one Python integer.
    #[must_use]
    pub const fn uint_width(&self) -> Option<u64> {
        self.uint_width
    }
}

/// One verified Boolean expression evaluated before backend execution.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CircuitDispatchPredicate {
    root: CircuitScalarId,
    scalars: Box<[CircuitScalarNode]>,
}

impl CircuitDispatchPredicate {
    /// Reconstruct one checked predicate from a persistent selection plan.
    pub(crate) fn from_parts(root: CircuitScalarId, scalars: Box<[CircuitScalarNode]>) -> Self {
        Self { root, scalars }
    }

    /// Return the root Boolean expression identifier.
    #[must_use]
    pub const fn root(&self) -> CircuitScalarId {
        self.root
    }

    /// Return the closed, topologically ordered scalar-expression arena.
    #[must_use]
    pub fn scalars(&self) -> &[CircuitScalarNode] {
        &self.scalars
    }

    /// Return unique launch parameter names referenced by this predicate.
    #[must_use]
    pub fn parameter_names(&self) -> Vec<&str> {
        unique_scalar_parameter_names(self.scalars.iter())
    }
}

/// One truth assignment along a circuit-family decision-tree path.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CircuitDispatchDecision {
    predicate_index: usize,
    value: bool,
}

impl CircuitDispatchDecision {
    /// Reconstruct one checked decision from a persistent selection plan.
    pub(crate) const fn from_parts(predicate_index: usize, value: bool) -> Self {
        Self {
            predicate_index,
            value,
        }
    }

    /// Return the zero-based family predicate index.
    #[must_use]
    pub const fn predicate_index(self) -> usize {
        self.predicate_index
    }

    /// Return the truth value required by this variant.
    #[must_use]
    pub const fn value(self) -> bool {
        self.value
    }
}

/// One statically projected circuit and its exact launch dispatch key.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StaticCircuitVariant {
    decisions: Box<[CircuitDispatchDecision]>,
    circuit: StaticCircuit,
}

impl StaticCircuitVariant {
    /// Return the verified predicate assignments selecting this circuit.
    #[must_use]
    pub fn decisions(&self) -> &[CircuitDispatchDecision] {
        &self.decisions
    }

    /// Return the statically projected circuit for these bindings.
    #[must_use]
    pub const fn circuit(&self) -> &StaticCircuit {
        &self.circuit
    }

    /// Transfer the checked circuit without cloning its concrete body.
    #[must_use]
    pub fn into_circuit(self) -> StaticCircuit {
        self.circuit
    }
}

/// A finite target-neutral family for launch-time host dispatch.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StaticCircuitFamily {
    dispatch_parameters: Box<[CircuitDispatchParameter]>,
    predicates: Box<[CircuitDispatchPredicate]>,
    variants: Box<[StaticCircuitVariant]>,
}

impl StaticCircuitFamily {
    pub(crate) fn map_circuits(
        mut self,
        mut transform: impl FnMut(StaticCircuit) -> Result<StaticCircuit, StaticCircuitError>,
    ) -> Result<Self, StaticCircuitError> {
        self.variants = self
            .variants
            .into_vec()
            .into_iter()
            .map(|variant| {
                Ok(StaticCircuitVariant {
                    decisions: variant.decisions,
                    circuit: transform(variant.circuit)?,
                })
            })
            .collect::<Result<Vec<_>, StaticCircuitError>>()?
            .into_boxed_slice();
        Ok(self)
    }
    /// Return the source-ordered scalar parameters used by host control.
    #[must_use]
    pub fn dispatch_parameters(&self) -> &[CircuitDispatchParameter] {
        &self.dispatch_parameters
    }

    /// Return the canonical launch predicates used by the decision tree.
    #[must_use]
    pub fn predicates(&self) -> &[CircuitDispatchPredicate] {
        &self.predicates
    }

    /// Return every circuit leaf in canonical false-first tree order.
    #[must_use]
    pub fn variants(&self) -> &[StaticCircuitVariant] {
        &self.variants
    }

    /// Transfer leaves in canonical order after consuming dispatch metadata.
    #[must_use]
    pub fn into_variants(self) -> impl ExactSizeIterator<Item = StaticCircuitVariant> {
        self.variants.into_vec().into_iter()
    }
}

impl StaticCircuit {
    /// Return source-proved empty quantum frontiers and measurement prefixes.
    #[must_use]
    pub fn closed_cuts(&self) -> &[ClosedQuantumFrontier] {
        &self.closed_cuts
    }

    pub(crate) fn scalar_checks(&self) -> &[CircuitScalarCheck] {
        &self.scalar_checks
    }

    pub(crate) fn from_closed_segment(
        realizations: Vec<ConfiguredRealization>,
        width: u64,
        measurement_count: u64,
        instructions: Vec<StaticInstruction>,
        scalars: Box<[CircuitScalarNode]>,
        result: StaticCircuitValue,
        direct_measurements: bool,
    ) -> Self {
        Self {
            optimization_stages: Vec::new(),
            realizations: realizations.into_boxed_slice(),
            width,
            measurement_count,
            operation_count: instruction_count(&instructions),
            instructions: instructions.into_boxed_slice(),
            scalars,
            result_measurements: if direct_measurements {
                (0..measurement_count).collect()
            } else {
                Box::new([])
            },
            result_value: Some(result),
            closed_cuts: Box::new([]),
            scalar_checks: Box::new([]),
        }
    }
    /// Return the exact implementations selected during this projection.
    #[must_use]
    pub fn realizations(&self) -> &[ConfiguredRealization] {
        &self.realizations
    }
    #[cfg(test)]
    pub(crate) fn test_new(
        width: u64,
        measurement_count: u64,
        instructions: Vec<StaticInstruction>,
        scalars: Vec<CircuitScalarNode>,
        result_measurements: Vec<u64>,
    ) -> Self {
        let operation_count = instruction_count(&instructions);
        Self {
            optimization_stages: Vec::new(),
            realizations: Box::new([]),
            width,
            measurement_count,
            operation_count,
            instructions: instructions.into_boxed_slice(),
            scalars: scalars.into_boxed_slice(),
            result_measurements: result_measurements.into_boxed_slice(),
            result_value: None,
            closed_cuts: Box::new([]),
            scalar_checks: Box::new([]),
        }
    }

    #[cfg(test)]
    pub(crate) fn test_new_with_result(
        width: u64,
        measurement_count: u64,
        instructions: Vec<StaticInstruction>,
        scalars: Vec<CircuitScalarNode>,
        result_value: StaticCircuitValue,
    ) -> Self {
        let operation_count = instruction_count(&instructions);
        Self {
            optimization_stages: Vec::new(),
            realizations: Box::new([]),
            width,
            measurement_count,
            operation_count,
            instructions: instructions.into_boxed_slice(),
            scalars: scalars.into_boxed_slice(),
            result_measurements: Box::new([]),
            result_value: Some(result_value),
            closed_cuts: Box::new([]),
            scalar_checks: Box::new([]),
        }
    }

    /// Return the total number of allocated logical wires.
    #[must_use]
    pub const fn width(&self) -> u64 {
        self.width
    }

    /// Return the number of source-ordered measurement bits.
    #[must_use]
    pub const fn measurement_count(&self) -> u64 {
        self.measurement_count
    }

    /// Return the flat logical instruction sequence.
    #[must_use]
    pub fn instructions(&self) -> &[StaticInstruction] {
        &self.instructions
    }

    /// Return the total number of instructions across every structured block.
    #[must_use]
    pub const fn operation_count(&self) -> usize {
        self.operation_count
    }

    /// Return the hash-consed scalar expression arena.
    #[must_use]
    pub fn scalars(&self) -> &[CircuitScalarNode] {
        &self.scalars
    }

    /// Whether launch values can stay as plain numeric parameters with fixed
    /// paths, including inside retained gate definitions.
    ///
    /// Binding an exact value at launch can fold expressions that an SDK could
    /// not emit symbolically. Such a circuit must keep its materialization path.
    #[must_use]
    pub(crate) fn has_reusable_parameter_bindings(&self) -> bool {
        if !plain_parameter_bindings(self.scalars()) {
            return false;
        }
        let mut visited = HashSet::new();
        let mut blocks = vec![self.instructions()];
        while let Some(instructions) = blocks.pop() {
            for instruction in instructions {
                blocks.extend(instruction.regions().iter().map(StaticBlock::instructions));
                for parameter in instruction.parameters() {
                    if let CircuitParameter::Definition(definition) = parameter
                        && visited.insert(definition.identity())
                    {
                        if !plain_parameter_bindings(definition.scalars()) {
                            return false;
                        }
                        blocks.extend(definition.retained_body());
                    }
                }
            }
        }
        true
    }

    /// Return unique launch parameter names retained by the compact scalar DAG.
    #[must_use]
    pub fn retained_parameter_names(&self) -> Vec<&str> {
        unique_scalar_parameter_names(self.scalars.iter())
    }

    /// Return source-ordered measurements retained by the entrypoint result.
    #[must_use]
    pub fn result_measurements(&self) -> &[u64] {
        &self.result_measurements
    }

    /// Return the public typed result-expression tree.
    ///
    /// Literal leaves use the same canonical protobuf representation as the
    /// rest of the compiler's portable ABI. A missing value is only possible
    /// for an entrypoint with no retained return operand.
    #[must_use]
    pub fn result_value(&self) -> Option<StaticCircuitResultValue> {
        self.result_value
            .as_ref()
            .and_then(project_static_circuit_result)
    }

    /// Return logical wire order for a single quantum-returning component.
    /// This is circuit composition metadata, never an executable result ABI.
    #[must_use]
    pub fn output_wires(&self) -> Option<&[u64]> {
        match self.result_value.as_ref()? {
            StaticCircuitValue::Wires(wires) => Some(wires),
            _ => None,
        }
    }

    /// Borrow the private result tree used by native execution.
    pub(crate) const fn runtime_result_value(&self) -> Option<&StaticCircuitValue> {
        self.result_value.as_ref()
    }

    pub(crate) fn has_ordered_template_checks(&self) -> bool {
        self.has_nested_checks() || self.ordered_scalar_checks().next().is_some()
    }

    pub(crate) fn has_ordered_binary_checks(&self) -> bool {
        self.ordered_scalar_checks().any(|check| {
            self.scalars[check.root.index() as usize].scalar_type() == CircuitScalarType::Bool
        })
    }

    fn ordered_scalar_checks(&self) -> impl Iterator<Item = &CircuitScalarCheck> {
        self.scalar_checks.iter().filter(|check| {
            check.instruction_index != self.instructions.len()
                && (scalar_depends_on_measurement(check.root, &self.scalars)
                    || scalar_depends_on_loop_index(check.root, &self.scalars))
        })
    }

    pub(crate) fn has_nested_checks(&self) -> bool {
        let mut pending = vec![self.instructions()];
        while let Some(instructions) = pending.pop() {
            for instruction in instructions {
                for block in instruction.regions() {
                    if !block.scalar_checks.is_empty() {
                        return true;
                    }
                    pending.push(block.instructions());
                }
            }
        }
        false
    }

    pub(crate) fn has_terminal_checks(&self) -> bool {
        self.scalar_checks
            .iter()
            .any(|check| check.instruction_index == self.instructions.len())
    }

    /// Copy the retained result and only its reachable scalar DAG.
    pub(crate) fn compact_result_plan(
        &self,
    ) -> Result<Option<CompactResultPlan>, StaticCircuitError> {
        let Some(mut result) = self.result_value.clone() else {
            return Ok(None);
        };
        if self.has_terminal_checks() {
            let checks = self
                .scalar_checks
                .iter()
                .filter(|check| check.instruction_index == self.instructions.len())
                .map(|check| StaticCircuitValue::Scalar(check.root))
                .collect();
            result = StaticCircuitValue::Aggregate(
                vec![StaticCircuitValue::Aggregate(checks), result].into(),
            );
        }
        let scalars = compact_retained_result_scalars(&mut result, &self.scalars)?;
        Ok(Some((scalars, result)))
    }

    /// Reconstruct the scalar/result subset carried by a checked result plan.
    pub(crate) fn from_result_plan(
        measurement_count: u64,
        scalars: Box<[CircuitScalarNode]>,
        result: StaticCircuitValue,
    ) -> Self {
        Self {
            width: 0,
            optimization_stages: Vec::new(),
            realizations: Box::new([]),
            measurement_count,
            operation_count: 0,
            instructions: Box::new([]),
            scalars,
            result_measurements: Box::new([]),
            result_value: Some(result),
            closed_cuts: Box::new([]),
            scalar_checks: Box::new([]),
        }
    }
}

fn unique_scalar_parameter_names<'a>(
    nodes: impl Iterator<Item = &'a CircuitScalarNode>,
) -> Vec<&'a str> {
    let mut seen = HashSet::new();
    nodes
        .filter_map(|node| match node {
            CircuitScalarNode::Parameter { name, .. } if seen.insert(name.as_str()) => {
                Some(name.as_str())
            }
            _ => None,
        })
        .collect()
}

fn project_static_circuit_result(value: &StaticCircuitValue) -> Option<StaticCircuitResultValue> {
    match value {
        StaticCircuitValue::Unit => Some(StaticCircuitResultValue::Unit),
        StaticCircuitValue::Portable(value) => Some(StaticCircuitResultValue::Literal(
            static_values::value_to_literal(value)?
                .encode_to_vec()
                .into_boxed_slice(),
        )),
        StaticCircuitValue::Scalar(identifier) => {
            Some(StaticCircuitResultValue::Scalar(*identifier))
        }
        StaticCircuitValue::Wires(_) => None,
        StaticCircuitValue::Aggregate(values) => Some(StaticCircuitResultValue::Aggregate(
            values
                .iter()
                .map(project_static_circuit_result)
                .collect::<Option<Vec<_>>>()?
                .into_boxed_slice(),
        )),
        StaticCircuitValue::Record(fields) => Some(StaticCircuitResultValue::Record(
            fields
                .iter()
                .map(|(name, value)| Some((name.clone(), project_static_circuit_result(value)?)))
                .collect::<Option<Vec<_>>>()?
                .into_boxed_slice(),
        )),
    }
}

/// Failure to project a verified program without inventing target semantics.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum StaticCircuitError {
    /// Exact standard optimization failed before target-neutral projection.
    #[error("{0}")]
    Optimization(String),
    /// A requested realization is unavailable or exceeds its generation budget.
    #[error(transparent)]
    Realization(#[from] RealizationError),
    /// The verified program requires a circuit feature outside this exact slice.
    #[error("Q4301: static native circuit projection does not support {0}")]
    Unsupported(String),
    /// A verified structural reference was unexpectedly unavailable.
    #[error("Q4302: static native circuit projection lost {0}")]
    Missing(String),
    /// A statically known selector is outside the owned logical state.
    #[error("Q4303: invalid static circuit selector: {0}")]
    InvalidSelector(String),
    /// Logical wire or measurement numbering cannot be represented.
    #[error("Q4304: static native circuit projection overflow")]
    Overflow,
    /// Exact Pauli evolution was requested for a non-Hermitian observable.
    #[error("Q8036: Pauli evolution requires a Hermitian observable")]
    NonHermitianPauliEvolution,
    /// Exact Pauli evolution was requested for noncommuting terms.
    #[error("Q8037: exact Pauli evolution requires pairwise-commuting terms")]
    NonCommutingPauliEvolution,
    /// A circuit target cannot retain runtime classical aggregate addressing.
    #[error(
        "Q7246: circuit targets cannot dynamically address a classical aggregate; use a fixed Python for loop or specialize the index"
    )]
    DynamicClassicalAggregateIndex,
    /// Projection discovered a new launch predicate requiring host dispatch.
    #[error("Q4305: static native circuit projection requires launch predicate dispatch")]
    HostDispatch(CircuitDispatchPredicate),
    /// Exact launch values are required to materialize topology or checked scalars.
    #[error("Q4306: static native circuit projection requires launch materialization for {0}")]
    LaunchMaterialization(String),
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
enum CircuitValue {
    Scalar(CircuitScalarId),
    Portable(StaticValue),
    Hamiltonian(Box<[u8]>),
    Parameter {
        name: String,
        path: Box<[CircuitParameterPath]>,
        type_id: TypeId,
    },
    Aggregate(Box<[CircuitValue]>),
    // Addresses only; quantum state and source ownership remain in verified QCore.
    Wires(Arc<[u64]>),
    Unit,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Flow {
    kind: String,
    values: Vec<CircuitValue>,
}

enum OperationFlow {
    Values(Vec<CircuitValue>),
    Exit(Flow),
}

/// Predicates and carried values for one statically expanded loop. Exits are
/// represented with existing scalar selects and conditional blocks, so targets
/// consume the same measured-control representation as ordinary `if` statements.
#[derive(Clone)]
struct ExpandedLoop {
    running: CircuitScalarId,
    continuing: CircuitScalarId,
    exit_values: Vec<CircuitValue>,
}

type CompletedFamilyProjection = (Vec<bool>, Vec<CircuitDispatchPredicate>, StaticCircuit);

/// The dimension substitution for this invocation of a shared function body.
struct CircuitCallFrame {
    scope: Arc<str>,
    dimensions: HashMap<Dimension, Dimension>,
    result_type: wire::TypeProto,
}

impl CircuitCallFrame {
    fn new(
        function: &wire::FunctionProto,
        dimensions: HashMap<Dimension, Dimension>,
    ) -> Result<Self, StaticCircuitError> {
        let result_type = function.result_type.clone().ok_or_else(|| {
            StaticCircuitError::Missing(format!("result type for {:?}", function.symbol))
        })?;
        Ok(Self {
            scope: Arc::from(function.symbol.as_str()),
            dimensions,
            result_type,
        })
    }

    fn type_id(
        &self,
        types: &mut TypeArena,
        source: &wire::TypeProto,
    ) -> Result<TypeId, StaticCircuitError> {
        let id = types
            .resolve_wire_type(source, &self.scope)
            .map_err(StaticCircuitError::Missing)?;
        if self.dimensions.is_empty() {
            return Ok(id);
        }
        types
            .substitute_dimensions(id, &self.dimensions)
            .map_err(StaticCircuitError::Missing)
    }

    fn wire_type<'t>(
        &self,
        types: &mut TypeArena,
        source: &'t wire::TypeProto,
    ) -> Result<Cow<'t, wire::TypeProto>, StaticCircuitError> {
        if self.dimensions.is_empty()
            || (source.arguments.is_empty() && source.dimensions.is_empty())
        {
            return Ok(Cow::Borrowed(source));
        }
        let id = self.type_id(types, source)?;
        types
            .encode_wire_type(id)
            .map(Cow::Owned)
            .map_err(StaticCircuitError::Missing)
    }
}

#[derive(Clone)]
struct StaticLowerer<'a> {
    entry_body: Option<&'a wire::BlockProto>,
    cut_operations: BTreeSet<usize>,
    closed_cuts: Vec<ClosedQuantumFrontier>,
    scalar_checks: Vec<CircuitScalarCheck>,
    measurement_guards: Vec<(CircuitScalarId, bool)>,
    realizations: BTreeSet<ConfiguredRealization>,
    boolean_plans: &'a phase_lifting::VerifiedBooleanLiftPlans,
    call_dimensions: &'a crate::abi::VerifiedCallDimensions,
    lowering: LoweringConfig,
    functions: HashMap<&'a str, &'a wire::FunctionProto>,
    next_wire: u64,
    next_measurement: u64,
    next_call_value: u64,
    instructions: Vec<StaticInstruction>,
    scalar_ids: HashMap<CircuitScalarNode, CircuitScalarId>,
    scalars: Vec<CircuitScalarNode>,
    controls: Vec<u64>,
    next_loop_index: u32,
    loop_projection_work: u128,
    coherent_partitions: HashMap<Box<[u64]>, Box<[usize]>>,
    schoolbook_workspace: Vec<u64>,
    instruction_count: usize,
    host_decisions: &'a [bool],
    dispatch_predicates: Vec<CircuitDispatchPredicate>,
    launch_scalars: &'a HashMap<LaunchScalarKey, StaticValue>,
    known_scalars: HashMap<CircuitScalarId, StaticValue>,
    parameter_types: TypeArena,
    frames: Vec<Arc<CircuitCallFrame>>,
    expanded_loops: Vec<ExpandedLoop>,
    operation_visits: u128,
    aggregate_projection_work: usize,
    call_cache: HashMap<CallCacheKey, CallCacheEntry>,
    arithmetic_definitions: HashMap<
        crate::lowering::arithmetic_permutation::CheckedArithmeticPermutation,
        CircuitDefinition,
    >,
    modular_definitions: HashMap<ModularRequest, (CircuitDefinition, usize)>,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct LaunchScalarKey {
    name: String,
    path: Box<[CircuitParameterPath]>,
}

pub(crate) fn project_with_lowering(
    checked: &crate::CheckedProgramGraph,
    lowering: LoweringConfig,
) -> Result<StaticCircuit, StaticCircuitError> {
    project_with_host_decisions(checked, lowering, &[], &HashMap::new())
        .map(|(circuit, _, _)| circuit)
}

pub(crate) fn project_with_work(
    checked: &crate::CheckedProgramGraph,
    lowering: LoweringConfig,
) -> Result<(StaticCircuit, StaticCircuitWork), StaticCircuitError> {
    project_with_host_decisions(checked, lowering, &[], &HashMap::new())
        .map(|(circuit, _, operation_visits)| (circuit, StaticCircuitWork { operation_visits }))
}

pub(crate) fn project_at(
    checked: &crate::CheckedProgramGraph,
    dispatch_parameter_indices: &[usize],
    bindings: &[CircuitLaunchBinding],
    lowering: LoweringConfig,
) -> Result<StaticCircuit, StaticCircuitError> {
    let package = &checked.package;
    let entry = package
        .functions
        .iter()
        .find(|function| function.symbol == package.entrypoint)
        .ok_or_else(|| StaticCircuitError::Missing("entrypoint".to_owned()))?;
    let runtime_indices =
        unbound_control_parameter_indices(package, entry, dispatch_parameter_indices)?;
    let controlled_parameters = validate_dispatch_parameters(entry, &runtime_indices)?;
    let launch_scalars = validate_launch_bindings(entry, &controlled_parameters, bindings)?;
    project_with_host_decisions(checked, lowering, &[], &launch_scalars)
        .map(|(circuit, _, _)| circuit)
}

pub(crate) fn project_for_invocation(
    checked: &crate::CheckedProgramGraph,
    dispatch_parameter_indices: &[usize],
    bindings: &[CircuitLaunchBinding],
    lowering: LoweringConfig,
) -> Result<StaticCircuit, StaticCircuitError> {
    let package = &checked.package;
    let launch_scalars = validated_launch_scalars(package, bindings)?;
    let entry = package
        .functions
        .iter()
        .find(|function| function.symbol == package.entrypoint)
        .ok_or_else(|| StaticCircuitError::Missing("entrypoint".to_owned()))?;
    let runtime_indices =
        unbound_control_parameter_indices(package, entry, dispatch_parameter_indices)?;
    validate_dispatch_parameters(entry, &runtime_indices)?;
    project_with_host_decisions(checked, lowering, &[], &launch_scalars)
        .map(|(circuit, _, _)| circuit)
}

/// Validate the complete exact entrypoint `Param` ABI without projecting it.
pub(crate) fn validate_launch_parameters(
    package: &wire::QCorePackageProto,
    bindings: &[CircuitLaunchBinding],
) -> Result<(), StaticCircuitError> {
    validated_launch_scalars(package, bindings).map(drop)
}

fn validated_launch_scalars(
    package: &wire::QCorePackageProto,
    bindings: &[CircuitLaunchBinding],
) -> Result<HashMap<LaunchScalarKey, StaticValue>, StaticCircuitError> {
    let entry = package
        .functions
        .iter()
        .find(|function| function.symbol == package.entrypoint)
        .ok_or_else(|| StaticCircuitError::Missing("entrypoint".to_owned()))?;
    let parameter_indices = entry
        .parameters
        .iter()
        .enumerate()
        .filter_map(|(index, parameter)| {
            parameter
                .value
                .as_ref()
                .and_then(|value| value.r#type.as_ref())
                .filter(|type_spec| {
                    type_spec.kind() == wire::type_proto::Kind::Staged && type_spec.name == "Param"
                })
                .map(|_| index)
        })
        .collect::<Vec<_>>();
    let parameters = validate_dispatch_parameters(entry, &parameter_indices)?;
    validate_launch_bindings(entry, &parameters, bindings)
}

pub(crate) fn project_family(
    checked: &crate::CheckedProgramGraph,
    dispatch_parameter_indices: &[usize],
    lowering: LoweringConfig,
) -> Result<StaticCircuitFamily, StaticCircuitError> {
    let package = &checked.package;
    let entry = package
        .functions
        .iter()
        .find(|function| function.symbol == package.entrypoint)
        .ok_or_else(|| StaticCircuitError::Missing("entrypoint".to_owned()))?;
    let mut runtime_indices =
        unbound_control_parameter_indices(package, entry, dispatch_parameter_indices)?;
    let completed = explore_dispatch_tree(checked, lowering)?;
    let mut predicates = Vec::<CircuitDispatchPredicate>::new();
    let mut variants = Vec::with_capacity(completed.len());
    for (decision_values, path_predicates, circuit) in completed {
        let mut decisions = Vec::with_capacity(path_predicates.len());
        for (predicate, value) in path_predicates.into_iter().zip(decision_values) {
            let predicate_index = predicates
                .iter()
                .position(|known| known == &predicate)
                .unwrap_or_else(|| {
                    predicates.push(predicate);
                    predicates.len() - 1
                });
            decisions.push(CircuitDispatchDecision {
                predicate_index,
                value,
            });
        }
        variants.push(StaticCircuitVariant {
            circuit,
            decisions: decisions.into_boxed_slice(),
        });
    }
    let referenced_names = predicates
        .iter()
        .flat_map(|predicate| predicate.scalars.iter())
        .filter_map(|node| match node {
            CircuitScalarNode::Parameter { name, .. } => Some(name.as_str()),
            _ => None,
        })
        .collect::<std::collections::HashSet<_>>();
    let predicate_indices = entry
        .parameters
        .iter()
        .enumerate()
        .filter(|(_, parameter)| referenced_names.contains(parameter.name.as_str()))
        .map(|(index, _)| index)
        .filter(|index| !runtime_indices.contains(index))
        .collect::<Vec<_>>();
    runtime_indices.extend(predicate_indices);
    runtime_indices.sort_unstable();
    let dispatch_parameters = validate_dispatch_parameters(entry, &runtime_indices)?
        .into_iter()
        .filter(|(_, name)| referenced_names.contains(name.as_str()))
        .map(|(parameter_index, name)| {
            let uint_width = entry
                .parameters
                .get(parameter_index)
                .and_then(|parameter| parameter.value.as_ref())
                .and_then(|value| value.r#type.as_ref())
                .and_then(fixed_uint_width);
            CircuitDispatchParameter {
                parameter_index,
                name,
                uint_width,
            }
        })
        .collect::<Vec<_>>();
    Ok(StaticCircuitFamily {
        dispatch_parameters: dispatch_parameters.into_boxed_slice(),
        predicates: predicates.into_boxed_slice(),
        variants: variants.into_boxed_slice(),
    })
}

fn validate_dispatch_parameters(
    entry: &wire::FunctionProto,
    parameter_indices: &[usize],
) -> Result<Vec<(usize, String)>, StaticCircuitError> {
    let mut types = TypeArena::default();
    let scope = types.intern_scope(&entry.symbol);
    parameter_indices
        .iter()
        .map(|parameter_index| {
            let parameter = entry.parameters.get(*parameter_index).ok_or_else(|| {
                StaticCircuitError::Missing(format!(
                    "dispatch parameter #{parameter_index} in {:?}",
                    entry.symbol
                ))
            })?;
            let parameter_type = parameter
                .value
                .as_ref()
                .and_then(|value| value.r#type.as_ref())
                .ok_or_else(|| {
                    StaticCircuitError::Missing(format!(
                        "dispatch parameter type for {:?}",
                        parameter.name
                    ))
                })?;
            if parameter_type.kind() == wire::type_proto::Kind::Staged
                && parameter_type.name == "Param"
            {
                let type_id = types
                    .resolve_wire_type(parameter_type, &scope)
                    .map_err(StaticCircuitError::Missing)?;
                if ParameterType::of(&types, type_id)?.is_some() {
                    return Ok((*parameter_index, parameter.name.clone()));
                }
            }
            Err(StaticCircuitError::Unsupported(format!(
                "host dispatch parameter {:?} is not a supported Param value",
                parameter.name
            )))
        })
        .collect()
}

pub(crate) fn unbound_control_parameter_indices(
    package: &wire::QCorePackageProto,
    entry: &wire::FunctionProto,
    parameter_indices: &[usize],
) -> Result<Vec<usize>, StaticCircuitError> {
    use wire::type_proto::Kind;

    let constants = package
        .const_bindings
        .iter()
        .map(|binding| binding.name.as_str())
        .collect::<std::collections::HashSet<_>>();
    let mut runtime = Vec::with_capacity(parameter_indices.len());
    for parameter_index in parameter_indices.iter().copied() {
        let parameter = entry.parameters.get(parameter_index).ok_or_else(|| {
            StaticCircuitError::Missing(format!(
                "dispatch parameter #{parameter_index} in {:?}",
                entry.symbol
            ))
        })?;
        let type_spec = parameter
            .value
            .as_ref()
            .and_then(|value| value.r#type.as_ref())
            .ok_or_else(|| {
                StaticCircuitError::Missing(format!(
                    "dispatch parameter type for {:?}",
                    parameter.name
                ))
            })?;
        if type_spec.kind() == Kind::Staged
            && type_spec.name == "Const"
            && constants.contains(parameter.name.as_str())
        {
            continue;
        }
        runtime.push(parameter_index);
    }
    Ok(runtime)
}

fn validate_launch_bindings(
    entry: &wire::FunctionProto,
    controlled_parameters: &[(usize, String)],
    bindings: &[CircuitLaunchBinding],
) -> Result<HashMap<LaunchScalarKey, StaticValue>, StaticCircuitError> {
    let supplied = bindings
        .iter()
        .map(|binding| (binding.name.as_str(), binding))
        .collect::<HashMap<_, _>>();
    if supplied.len() != bindings.len() {
        return Err(StaticCircuitError::Unsupported(
            "duplicate launch materialization binding".to_owned(),
        ));
    }
    let expected = controlled_parameters
        .iter()
        .map(|(_, name)| name.as_str())
        .collect::<std::collections::HashSet<_>>();
    if supplied
        .keys()
        .copied()
        .collect::<std::collections::HashSet<_>>()
        != expected
    {
        return Err(StaticCircuitError::Unsupported(
            "launch materialization bindings disagree with the parameter ABI".to_owned(),
        ));
    }
    let mut scalars = HashMap::new();
    for (parameter_index, name) in controlled_parameters {
        let parameter_type = entry
            .parameters
            .get(*parameter_index)
            .and_then(|parameter| parameter.value.as_ref())
            .and_then(|value| value.r#type.as_ref())
            .ok_or_else(|| {
                StaticCircuitError::Missing(format!("launch parameter type for {name:?}"))
            })?;
        let binding = supplied.get(name.as_str()).ok_or_else(|| {
            StaticCircuitError::Missing(format!("launch materialization binding for {name:?}"))
        })?;
        collect_launch_scalars(
            name,
            binding.value(),
            parameter_type,
            &mut Vec::new(),
            &mut scalars,
        )?;
    }
    Ok(scalars)
}

fn collect_launch_scalars(
    name: &str,
    value: &CircuitLaunchValue,
    type_spec: &wire::TypeProto,
    path: &mut Vec<CircuitParameterPath>,
    scalars: &mut HashMap<LaunchScalarKey, StaticValue>,
) -> Result<(), StaticCircuitError> {
    use wire::type_proto::Kind;

    let current = strip_staged_type(type_spec)
        .ok_or_else(|| StaticCircuitError::Missing("launch binding type".to_owned()))?;
    if let Some(expected) = circuit_scalar_type(current) {
        let scalar = launch_scalar(value)
            .filter(|value| circuit_scalar_type_for_value(value) == Some(expected))
            .ok_or_else(|| {
                StaticCircuitError::Unsupported(format!(
                    "launch binding {name:?} disagrees with its scalar ABI"
                ))
            })?;
        let key = LaunchScalarKey {
            name: name.to_owned(),
            path: path.clone().into_boxed_slice(),
        };
        scalars.insert(key, scalar);
        return Ok(());
    }
    if is_complex_scalar_type(current) {
        let scalar = launch_scalar(value)
            .filter(|value| matches!(value, StaticValue::ComplexBits(_, _)))
            .ok_or_else(|| {
                StaticCircuitError::Unsupported(format!(
                    "launch binding {name:?} disagrees with its Complex ABI"
                ))
            })?;
        let key = LaunchScalarKey {
            name: name.to_owned(),
            path: path.clone().into_boxed_slice(),
        };
        scalars.insert(key, scalar);
        return Ok(());
    }
    if current.kind() == Kind::Array && current.name == "UInt" {
        return collect_launch_uint(name, value, current, path, scalars);
    }
    match current.kind() {
        Kind::Array => collect_launch_array(name, value, current, path, scalars),
        Kind::Product => {
            let CircuitLaunchValue::Aggregate(values) = value else {
                return Err(launch_aggregate_error(name));
            };
            if values.len() != current.arguments.len() {
                return Err(launch_aggregate_error(name));
            }
            for (index, (component, component_type)) in
                values.iter().zip(&current.arguments).enumerate()
            {
                path.push(CircuitParameterPath::Index(
                    u64::try_from(index).map_err(|_| StaticCircuitError::Overflow)?,
                ));
                collect_launch_scalars(name, component, component_type, path, scalars)?;
                path.pop();
            }
            Ok(())
        }
        Kind::Record => {
            let CircuitLaunchValue::Record(fields) = value else {
                return Err(launch_aggregate_error(name));
            };
            if fields.len() != current.field_names.len()
                || current.field_names.len() != current.arguments.len()
            {
                return Err(launch_aggregate_error(name));
            }
            let supplied = fields
                .iter()
                .map(|(field, value)| (field.as_str(), value))
                .collect::<HashMap<_, _>>();
            if supplied.len() != fields.len() {
                return Err(launch_aggregate_error(name));
            }
            for (field, field_type) in current.field_names.iter().zip(&current.arguments) {
                let component = supplied
                    .get(field.as_str())
                    .ok_or_else(|| launch_aggregate_error(name))?;
                path.push(CircuitParameterPath::Field(field.clone()));
                collect_launch_scalars(name, component, field_type, path, scalars)?;
                path.pop();
            }
            Ok(())
        }
        _ => Err(StaticCircuitError::Unsupported(format!(
            "launch binding {name:?} has an unsupported control type"
        ))),
    }
}

fn collect_launch_uint(
    name: &str,
    value: &CircuitLaunchValue,
    type_spec: &wire::TypeProto,
    path: &mut Vec<CircuitParameterPath>,
    scalars: &mut HashMap<LaunchScalarKey, StaticValue>,
) -> Result<(), StaticCircuitError> {
    use wire::dimension_proto::Value;

    let [dimension] = type_spec.dimensions.as_slice() else {
        return Err(launch_aggregate_error(name));
    };
    let Some(Value::Fixed(width)) = dimension.value else {
        return Err(StaticCircuitError::Unsupported(
            "launch materialization requires a fixed UInt width".to_owned(),
        ));
    };
    let width = usize::try_from(width).map_err(|_| StaticCircuitError::Overflow)?;
    let integer = match value {
        CircuitLaunchValue::Int(value) => BigInt::from(*value),
        CircuitLaunchValue::BigInt(value) => BigInt::from_signed_bytes_be(value),
        _ => return Err(launch_aggregate_error(name)),
    };
    if integer < BigInt::ZERO || integer.bits() > u64::try_from(width).unwrap_or(u64::MAX) {
        return Err(launch_aggregate_error(name));
    }
    for index in 0..width {
        path.push(CircuitParameterPath::Index(
            u64::try_from(index).map_err(|_| StaticCircuitError::Overflow)?,
        ));
        let key = LaunchScalarKey {
            name: name.to_owned(),
            path: path.clone().into_boxed_slice(),
        };
        let shift = width - index - 1;
        let bit = ((&integer >> shift) & BigInt::from(1_u8)) == BigInt::from(1_u8);
        scalars.insert(key, StaticValue::Scalar(StaticScalar::Bool(bit)));
        path.pop();
    }
    Ok(())
}

fn collect_launch_array(
    name: &str,
    value: &CircuitLaunchValue,
    type_spec: &wire::TypeProto,
    path: &mut Vec<CircuitParameterPath>,
    scalars: &mut HashMap<LaunchScalarKey, StaticValue>,
) -> Result<(), StaticCircuitError> {
    use wire::dimension_proto::Value;

    fn descend(
        name: &str,
        value: &CircuitLaunchValue,
        dimensions: &[wire::DimensionProto],
        element_type: &wire::TypeProto,
        path: &mut Vec<CircuitParameterPath>,
        scalars: &mut HashMap<LaunchScalarKey, StaticValue>,
    ) -> Result<(), StaticCircuitError> {
        let (dimension, remaining) = dimensions
            .split_first()
            .ok_or_else(|| StaticCircuitError::Missing("launch array dimension".to_owned()))?;
        let extent = match dimension.value.as_ref() {
            Some(Value::Fixed(value)) => usize::try_from(*value).ok(),
            Some(Value::Symbol(_)) | None => None,
        }
        .ok_or_else(|| {
            StaticCircuitError::Unsupported(
                "launch materialization requires fixed aggregate shapes".to_owned(),
            )
        })?;
        let CircuitLaunchValue::Aggregate(values) = value else {
            return Err(launch_aggregate_error(name));
        };
        if values.len() != extent {
            return Err(launch_aggregate_error(name));
        }
        for (index, component) in values.iter().enumerate() {
            path.push(CircuitParameterPath::Index(
                u64::try_from(index).map_err(|_| StaticCircuitError::Overflow)?,
            ));
            if remaining.is_empty() {
                collect_launch_scalars(name, component, element_type, path, scalars)?;
            } else {
                descend(name, component, remaining, element_type, path, scalars)?;
            }
            path.pop();
        }
        Ok(())
    }
    let element_type = type_spec
        .arguments
        .first()
        .ok_or_else(|| StaticCircuitError::Missing("launch array element type".to_owned()))?;
    descend(
        name,
        value,
        &type_spec.dimensions,
        element_type,
        path,
        scalars,
    )
}

fn launch_scalar(value: &CircuitLaunchValue) -> Option<StaticValue> {
    match value {
        CircuitLaunchValue::Bool(value) => Some(StaticValue::Scalar(StaticScalar::Bool(*value))),
        CircuitLaunchValue::Int(value) => Some(StaticValue::Scalar(StaticScalar::Int(*value))),
        CircuitLaunchValue::BigInt(value) => Some(StaticValue::BigInt(value.clone().into())),
        CircuitLaunchValue::RealBits(value) => {
            Some(StaticValue::Scalar(StaticScalar::RealBits(*value)))
        }
        CircuitLaunchValue::ComplexBits(real, imaginary) => {
            Some(StaticValue::ComplexBits(*real, *imaginary))
        }
        CircuitLaunchValue::Aggregate(_) | CircuitLaunchValue::Record(_) => None,
    }
}

const fn circuit_scalar_type_for_value(value: &StaticValue) -> Option<CircuitScalarType> {
    match value {
        StaticValue::Scalar(StaticScalar::Bool(_)) => Some(CircuitScalarType::Bool),
        StaticValue::Scalar(StaticScalar::Int(_)) | StaticValue::BigInt(_) => {
            Some(CircuitScalarType::Int)
        }
        StaticValue::Scalar(StaticScalar::RealBits(_)) => Some(CircuitScalarType::Real),
        StaticValue::Unit
        | StaticValue::ComplexBits(_, _)
        | StaticValue::String(_)
        | StaticValue::Bytes(_)
        | StaticValue::Aggregate(_)
        | StaticValue::Record(_)
        | StaticValue::Mapping(_) => None,
    }
}

fn launch_aggregate_error(name: &str) -> StaticCircuitError {
    StaticCircuitError::Unsupported(format!(
        "launch binding {name:?} disagrees with its aggregate ABI"
    ))
}

fn explore_dispatch_tree(
    checked: &crate::CheckedProgramGraph,
    lowering: LoweringConfig,
) -> Result<Vec<CompletedFamilyProjection>, StaticCircuitError> {
    let mut pending = std::collections::VecDeque::from([Vec::<bool>::new()]);
    let mut completed = Vec::new();
    let mut instruction_count = 0_usize;
    while let Some(decisions) = pending.pop_front() {
        match project_with_host_decisions(checked, lowering, &decisions, &HashMap::new()) {
            Ok((circuit, predicates, _)) => {
                if decisions.is_empty() {
                    // The configured projection resolved every potential branch.
                    // Keep the single-circuit launch route instead of sealing a selector.
                    return Err(StaticCircuitError::LaunchMaterialization(
                        "a single circuit without a launch predicate".to_owned(),
                    ));
                }
                instruction_count = instruction_count
                    .checked_add(circuit.operation_count())
                    .filter(|count| *count <= MAX_STATIC_CIRCUIT_INSTRUCTIONS)
                    .ok_or_else(|| {
                        StaticCircuitError::Unsupported(format!(
                            "circuit family exceeds {MAX_STATIC_CIRCUIT_INSTRUCTIONS} total instructions"
                        ))
                    })?;
                completed.push((decisions, predicates, circuit));
            }
            Err(StaticCircuitError::HostDispatch(_)) => {
                if pending.len() + completed.len() + 2 > MAX_STATIC_CIRCUIT_VARIANTS {
                    return Err(StaticCircuitError::Unsupported(format!(
                        "more than {MAX_STATIC_CIRCUIT_VARIANTS} host-dispatch variants"
                    )));
                }
                let mut when_false = decisions.clone();
                when_false.push(false);
                pending.push_back(when_false);
                let mut when_true = decisions;
                when_true.push(true);
                pending.push_back(when_true);
            }
            Err(error) => return Err(error),
        }
    }
    Ok(completed)
}

pub(crate) fn instruction_count(instructions: &[StaticInstruction]) -> usize {
    let mut count = 0_usize;
    let mut pending = vec![instructions];
    while let Some(instructions) = pending.pop() {
        count += instructions.len();
        pending.extend(
            instructions
                .iter()
                .flat_map(|instruction| instruction.regions.iter())
                .map(|region| region.instructions.as_ref()),
        );
    }
    count
}

#[allow(clippy::too_many_lines)]
fn project_with_host_decisions<'a>(
    checked: &'a crate::CheckedProgramGraph,
    lowering: LoweringConfig,
    host_decisions: &'a [bool],
    launch_scalars: &HashMap<LaunchScalarKey, StaticValue>,
) -> Result<(StaticCircuit, Vec<CircuitDispatchPredicate>, u128), StaticCircuitError> {
    let package = &checked.package;
    let mut lowerer = StaticLowerer {
        entry_body: package
            .functions
            .iter()
            .find(|f| f.symbol == package.entrypoint)
            .and_then(|f| f.body.as_ref()),
        cut_operations: super::shot_execution::closed_entry_cuts(package),
        closed_cuts: Vec::new(),
        scalar_checks: Vec::new(),
        measurement_guards: Vec::new(),
        realizations: BTreeSet::new(),
        boolean_plans: &checked.boolean_plans,
        call_dimensions: &checked.call_dimensions,
        lowering,
        functions: package
            .functions
            .iter()
            .map(|function| (function.symbol.as_str(), function))
            .collect(),
        next_wire: 0,
        next_measurement: 0,
        next_call_value: 0,
        instructions: Vec::new(),
        scalar_ids: HashMap::new(),
        scalars: Vec::new(),
        controls: Vec::new(),
        next_loop_index: 0,
        loop_projection_work: 0,
        call_cache: HashMap::new(),
        arithmetic_definitions: HashMap::new(),
        modular_definitions: HashMap::new(),
        coherent_partitions: HashMap::new(),
        schoolbook_workspace: Vec::new(),
        instruction_count: 0,
        host_decisions,
        dispatch_predicates: Vec::new(),
        launch_scalars,
        known_scalars: HashMap::new(),
        parameter_types: TypeArena::default(),
        frames: Vec::new(),
        expanded_loops: Vec::new(),
        operation_visits: 0,
        aggregate_projection_work: 0,
    };
    let entry = lowerer
        .functions
        .get(package.entrypoint.as_str())
        .copied()
        .ok_or_else(|| StaticCircuitError::Missing("entrypoint".to_owned()))?;
    let bindings = package
        .const_bindings
        .iter()
        .map(|binding| (binding.name.as_str(), binding.value.as_ref()))
        .collect::<HashMap<_, _>>();
    let scope = lowerer.parameter_types.intern_scope(&entry.symbol);
    let mut arguments = Vec::with_capacity(entry.parameters.len());
    for parameter in &entry.parameters {
        if parameter
            .value
            .as_ref()
            .is_some_and(|value| value.has_region)
        {
            return Err(StaticCircuitError::Unsupported(
                "external live quantum entry parameter".to_owned(),
            ));
        }
        let parameter_type = parameter
            .value
            .as_ref()
            .and_then(|value| value.r#type.as_ref())
            .ok_or_else(|| {
                StaticCircuitError::Missing(format!(
                    "entry parameter type for {:?}",
                    parameter.name
                ))
            })?;
        let value = if let Some(literal) = bindings.get(parameter.name.as_str()).copied().flatten()
        {
            lowerer.literal_value(literal, parameter_type)?
        } else {
            let type_id = lowerer
                .parameter_types
                .resolve_wire_type(parameter_type, &scope)
                .map_err(StaticCircuitError::Missing)?;
            lowerer.parameter_value(parameter.name.clone(), Box::new([]), type_id)?
        };
        arguments.push(value);
    }
    let mut frame = CircuitCallFrame::new(entry, HashMap::new())?;
    lowerer.bind_integer_arguments(&mut frame, entry, &arguments)?;
    let flow = lowerer.emit_function(entry, &arguments, frame)?;
    if flow.kind != "return" {
        return Err(StaticCircuitError::Missing(format!(
            "return terminator in {:?}",
            entry.symbol
        )));
    }
    let mut result_measurements = Vec::new();
    let mut result_value = if let [value] = flow.values.as_slice() {
        if !collect_measurements(value, &lowerer.scalars, &mut result_measurements) {
            result_measurements.clear();
        }
        entry
            .result_type
            .as_ref()
            .and_then(|result_type| retain_result_value(value, result_type))
    } else if !flow.values.is_empty() {
        return Err(StaticCircuitError::Unsupported(
            "multiple entrypoint return values".to_owned(),
        ));
    } else {
        None
    };
    lowerer.retain_boolean_stores()?;
    let mut instructions = lowerer.instructions;
    let operation_count = instruction_count(&instructions);
    let scalars = compact_circuit_scalars(
        &mut instructions,
        result_value.as_mut(),
        &lowerer.scalars,
        &mut lowerer.scalar_checks,
    )?;
    let circuit = StaticCircuit {
        optimization_stages: Vec::new(),
        closed_cuts: lowerer.closed_cuts.into_boxed_slice(),
        scalar_checks: lowerer.scalar_checks.into_boxed_slice(),
        realizations: lowerer.realizations.into_iter().collect(),
        width: lowerer.next_wire,
        measurement_count: lowerer.next_measurement,
        operation_count,
        instructions: instructions.into_boxed_slice(),
        scalars,
        result_measurements: result_measurements.into_boxed_slice(),
        result_value,
    };
    Ok((
        circuit,
        lowerer.dispatch_predicates,
        lowerer.operation_visits,
    ))
}

impl StaticLowerer<'_> {
    fn callee_frame(
        &self,
        operation: &wire::OperationProto,
        callee: &wire::FunctionProto,
    ) -> Result<CircuitCallFrame, StaticCircuitError> {
        let parent = self
            .frames
            .last()
            .expect("calls are emitted within a function");
        let verified = self
            .call_dimensions
            .get(&parent.scope, operation, &callee.symbol)
            .ok_or_else(|| {
                StaticCircuitError::Missing(format!(
                    "checked call dimensions for {:?}",
                    callee.symbol
                ))
            })?;
        let dimensions = verified
            .iter()
            .map(|(formal, actual)| {
                (
                    formal.clone(),
                    crate::types::instantiate_dimension(actual, &parent.dimensions),
                )
            })
            .collect();
        CircuitCallFrame::new(callee, dimensions)
    }

    /// Integer parameters may name dimensions used only inside the shared body.
    fn bind_integer_arguments(
        &self,
        frame: &mut CircuitCallFrame,
        function: &wire::FunctionProto,
        arguments: &[CircuitValue],
    ) -> Result<(), StaticCircuitError> {
        for (parameter, argument) in function.parameters.iter().zip(arguments) {
            if !matches!(
                argument,
                CircuitValue::Scalar(_) | CircuitValue::Portable(StaticValue::BigInt(_))
            ) {
                continue;
            }
            let Some(integer) = self
                .static_value(argument)
                .as_ref()
                .and_then(crate::numeric_values::integer_value)
            else {
                continue;
            };
            let binder = Dimension::Symbol {
                scope: Arc::clone(&frame.scope),
                name: Arc::from(parameter.name.as_str()),
            };
            let actual = integer.to_u64();
            match (frame.dimensions.get(&binder), actual) {
                (Some(Dimension::Fixed(expected)), value) if value != Some(*expected) => {
                    return Err(StaticCircuitError::Unsupported(format!(
                        "dimension argument {:?} in {:?} disagrees with its verified width {expected}",
                        parameter.name, function.symbol
                    )));
                }
                (None, Some(width)) if width > 0 => {
                    frame.dimensions.insert(binder, Dimension::Fixed(width));
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn operation_result_type<'t>(
        &mut self,
        operation: &'t wire::OperationProto,
    ) -> Result<Cow<'t, wire::TypeProto>, StaticCircuitError> {
        let source = operation
            .results
            .first()
            .and_then(|result| result.r#type.as_ref())
            .ok_or_else(|| {
                StaticCircuitError::Missing(format!("result type for {:?}", operation.opcode))
            })?;
        self.frames
            .last()
            .expect("operations are emitted within a function")
            .wire_type(&mut self.parameter_types, source)
    }

    fn parameter_position(&self, type_id: TypeId, index: i64) -> Result<usize, StaticCircuitError> {
        let extent = match ParameterType::of(&self.parameter_types, type_id)? {
            Some(ParameterType::Array(extent)) => {
                usize::try_from(extent).map_err(|_| StaticCircuitError::Overflow)?
            }
            Some(ParameterType::Product(extent)) => extent,
            Some(ParameterType::Record(fields)) => fields.len(),
            _ => {
                return Err(StaticCircuitError::Missing(
                    "aggregate parameter type".to_owned(),
                ));
            }
        };
        normalize_aggregate_index(extent, &BigInt::from(index)).ok_or_else(|| {
            StaticCircuitError::InvalidSelector(format!(
                "parameter index {index} is outside extent {extent}"
            ))
        })
    }

    fn take_scalar_checks(
        &mut self,
        check_start: usize,
        instruction_start: usize,
    ) -> Box<[CircuitScalarCheck]> {
        let mut checks = self.scalar_checks.split_off(check_start);
        for check in &mut checks {
            check.instruction_index -= instruction_start;
        }
        checks.into_boxed_slice()
    }

    fn take_unconsumed_gate_checks(
        &mut self,
        check_start: usize,
        instruction_start: usize,
    ) -> Box<[CircuitScalarCheck]> {
        let mut scalar_checks = self
            .take_scalar_checks(check_start, instruction_start)
            .into_vec();
        let mut roots_by_instruction = HashMap::<usize, HashSet<CircuitScalarId>>::new();
        scalar_checks.retain(|check| {
            let Some(instruction) = self
                .instructions
                .get(instruction_start + check.instruction_index)
            else {
                return true;
            };
            if QuantumOpcode::parse_name(&instruction.opcode).is_none()
                || self
                    .scalar_node(check.root)
                    .is_some_and(|node| node.scalar_type() == CircuitScalarType::Bool)
            {
                return true;
            }
            let roots = roots_by_instruction
                .entry(check.instruction_index)
                .or_insert_with(|| {
                    let mut pending = instruction
                        .parameters
                        .iter()
                        .filter_map(|parameter| {
                            if let CircuitParameter::Scalar(root) = parameter {
                                Some(*root)
                            } else {
                                None
                            }
                        })
                        .collect::<Vec<_>>();
                    let mut roots = HashSet::new();
                    while let Some(root) = pending.pop() {
                        if roots.insert(root)
                            && let Some(CircuitScalarNode::Apply {
                                opcode, operands, ..
                            }) = self.scalar_node(root)
                            && opcode != "classical.select"
                        {
                            pending.extend(operands.iter().copied());
                        }
                    }
                    roots
                });
            !roots.contains(&check.root)
        });
        scalar_checks.into_boxed_slice()
    }

    fn retain_unconsumed_gate_checks(&mut self, check_start: usize, instruction_start: usize) {
        let checks = self.take_unconsumed_gate_checks(check_start, instruction_start);
        self.scalar_checks
            .extend(checks.into_vec().into_iter().map(|mut check| {
                check.instruction_index += instruction_start;
                check
            }));
    }

    fn hoist_entry_checks(
        &mut self,
        checks: Box<[CircuitScalarCheck]>,
        instruction_start: usize,
        measurement_prefix: u64,
        call_prefix: u64,
    ) -> Box<[CircuitScalarCheck]> {
        checks
            .into_vec()
            .into_iter()
            .filter(|check| {
                if check.instruction_index == 0
                    && scalar_available_at_branch_entry(
                        check.root,
                        &self.scalars,
                        measurement_prefix,
                        call_prefix,
                    )
                {
                    self.scalar_checks.push(CircuitScalarCheck {
                        instruction_index: instruction_start,
                        root: check.root,
                    });
                    false
                } else {
                    true
                }
            })
            .collect::<Vec<_>>()
            .into_boxed_slice()
    }

    fn emit_function(
        &mut self,
        function: &wire::FunctionProto,
        arguments: &[CircuitValue],
        mut frame: CircuitCallFrame,
    ) -> Result<Flow, StaticCircuitError> {
        if self.frames.len() >= MAX_CIRCUIT_CALL_DEPTH {
            return Err(StaticCircuitError::Unsupported(format!(
                "call expansion exceeds the {MAX_CIRCUIT_CALL_DEPTH}-frame depth budget"
            )));
        }
        if function.external {
            return Err(StaticCircuitError::Unsupported(format!(
                "external callable {:?}",
                function.symbol
            )));
        }
        if arguments.len() != function.parameters.len() {
            return Err(StaticCircuitError::Missing(format!(
                "argument ABI for {:?}",
                function.symbol
            )));
        }
        let mut environment = HashMap::with_capacity(arguments.len());
        for (parameter, argument) in function.parameters.iter().zip(arguments) {
            let definition = parameter.value.as_ref().ok_or_else(|| {
                StaticCircuitError::Missing(format!("parameter value in {:?}", function.symbol))
            })?;
            let mut value = argument.clone();
            if !frame.dimensions.is_empty()
                && let CircuitValue::Parameter { type_id, .. } = &mut value
            {
                let formal = definition
                    .r#type
                    .as_ref()
                    .ok_or_else(|| StaticCircuitError::Missing("parameter type".to_owned()))?;
                *type_id = frame.type_id(&mut self.parameter_types, formal)?;
            }
            environment.insert(definition.id, value);
        }
        let body = function.body.as_ref().ok_or_else(|| {
            StaticCircuitError::Missing(format!("body for {:?}", function.symbol))
        })?;
        if let Cow::Owned(concrete) =
            frame.wire_type(&mut self.parameter_types, &frame.result_type)?
        {
            frame.result_type = concrete;
        }
        self.frames.push(Arc::new(frame));
        let outer_loops = std::mem::take(&mut self.expanded_loops);
        let result = self.emit_block(body, &environment, &[]);
        self.expanded_loops = outer_loops;
        self.frames.pop();
        result
    }

    fn emit_block(
        &mut self,
        block: &wire::BlockProto,
        outer: &HashMap<u64, CircuitValue>,
        arguments: &[CircuitValue],
    ) -> Result<Flow, StaticCircuitError> {
        if arguments.len() != block.arguments.len() {
            return Err(StaticCircuitError::Missing(
                "structured-region argument ABI".to_owned(),
            ));
        }
        let mut environment = outer.clone();
        for (definition, value) in block.arguments.iter().zip(arguments) {
            environment.insert(definition.id, value.clone());
        }
        let entry_block = self.frames.len() == 1
            && self
                .entry_body
                .is_some_and(|entry| std::ptr::eq(entry, block));
        for (operation_index, operation) in block.operations.iter().enumerate() {
            self.operation_visits = self.operation_visits.saturating_add(1);
            if self.operation_visits > MAX_CIRCUIT_OPERATION_VISITS {
                return Err(StaticCircuitError::Unsupported(format!(
                    "call expansion exceeds the {MAX_CIRCUIT_OPERATION_VISITS}-operation work budget"
                )));
            }
            let guard = self.expanded_loops.last().map(|frame| frame.continuing);
            let start = self.instructions.len();
            let check_start = self.scalar_checks.len();
            let measurement_prefix = self.next_measurement;
            let call_prefix = self.next_call_value;
            let conditional_guard = guard.filter(|condition| {
                !matches!(
                    self.scalar_node(*condition),
                    Some(CircuitScalarNode::Bool(true))
                )
            });
            if let Some(condition) = conditional_guard {
                self.measurement_guards.push((condition, true));
            }
            let outcome = self.emit_operation(operation, &environment);
            if conditional_guard.is_some() {
                self.measurement_guards.pop();
            }
            let outcome = outcome?;
            if let Some(condition) = guard {
                self.guard_instructions(
                    start,
                    check_start,
                    condition,
                    measurement_prefix,
                    call_prefix,
                )?;
            }
            let values = match outcome {
                OperationFlow::Values(values) => values,
                OperationFlow::Exit(flow) => return Ok(flow),
            };
            if values.len() != operation.results.len() {
                return Err(StaticCircuitError::Missing(format!(
                    "result ABI for {:?}",
                    operation.opcode
                )));
            }
            for (result, value) in operation.results.iter().zip(values) {
                environment.insert(result.id, value);
            }
            if entry_block && self.cut_operations.contains(&operation_index) {
                let cut = ClosedQuantumFrontier {
                    instruction_index: self.instructions.len(),
                    measurement_prefix: self.next_measurement,
                };
                if self.closed_cuts.last() != Some(&cut) {
                    self.closed_cuts.push(cut);
                }
            }
        }
        let terminator = block
            .terminator
            .as_ref()
            .ok_or_else(|| StaticCircuitError::Missing("block terminator".to_owned()))?;
        let values = terminator
            .operands
            .iter()
            .map(|operand| {
                environment.get(operand).cloned().ok_or_else(|| {
                    StaticCircuitError::Missing(format!("terminator operand %{operand}"))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let flow = Flow {
            kind: terminator.kind.clone(),
            values,
        };
        self.record_expanded_loop_exit(&flow)?;
        Ok(flow)
    }

    fn retain_coherent_region(
        &mut self,
        start: usize,
        label: &str,
        controls: Vec<u64>,
    ) -> Result<(), StaticCircuitError> {
        let instructions = self.instructions.split_off(start);
        if !coherent_instructions(&instructions) || contains_structured_loop(&instructions) {
            return Err(StaticCircuitError::Unsupported(
                "nonunitary gate definition".to_owned(),
            ));
        }
        let mut qubits = BTreeSet::new();
        collect_instruction_wires(&instructions, &mut qubits);
        if qubits.iter().any(|wire| controls.contains(wire)) {
            return Err(StaticCircuitError::InvalidSelector(
                "aliased coherent region controls".to_owned(),
            ));
        }
        let qubits = qubits.into_iter().collect::<Vec<_>>();
        let map = qubits
            .iter()
            .copied()
            .enumerate()
            .map(|(local, wire)| (wire, local as u64))
            .collect();
        let mut instructions = instructions;
        deferred::remap_instruction_wires(&mut instructions, &map)?;
        let scalars = compact_circuit_scalars(&mut instructions, None, &self.scalars, &mut [])?;
        let mut parameters = vec![CircuitParameter::Definition(CircuitDefinition::body(
            qubits.len() as u64,
            instructions,
            scalars.clone(),
        ))];
        // Retain launch/index dependencies in the enclosing scalar arena too.
        for node in &scalars {
            if matches!(
                node,
                CircuitScalarNode::Parameter { .. }
                    | CircuitScalarNode::LoopIndex(_)
                    | CircuitScalarNode::CurrentShot
            ) {
                parameters.push(CircuitParameter::Scalar(self.intern_scalar(node.clone())?));
            }
        }
        self.push_instruction(&format!("box:{label}"), qubits, parameters)?;
        let instruction = self.instructions.last_mut().expect("region was inserted");
        instruction.controls = controls.into_boxed_slice();
        Ok(())
    }

    fn emit_operation(
        &mut self,
        operation: &wire::OperationProto,
        environment: &HashMap<u64, CircuitValue>,
    ) -> Result<OperationFlow, StaticCircuitError> {
        let semantic_opcode = if operation.opcode == "qcore.adjoint" {
            string_attribute(operation, "original").unwrap_or(&operation.opcode)
        } else {
            &operation.opcode
        };
        let semantic = matches!(
            semantic_opcode,
            "qcore.phase_by"
                | "qcore.xor_by"
                | "qcore.permute_by"
                | "quantum.add_constant"
                | "quantum.subtract_constant"
                | "quantum.mod_add"
                | "quantum.mod_sub"
                | "quantum.mod_add_constant"
                | "quantum.mod_sub_constant"
                | "quantum.mul_add"
                | "quantum.mul_sub"
                | "quantum.mod_mul_add"
                | "quantum.mod_mul_sub"
                | "quantum.mod_mul"
                | "quantum.mod_div"
                | "quantum.mod_pow"
                | "quantum.mod_pow_inverse"
                | "quantum.mod_multi_pow"
                | "quantum.mod_multi_pow_inverse"
                | "quantum.less_than_xor"
        );
        if !semantic
            || !self
                .lowering
                .capabilities
                .contains(RealizationCapabilities::COHERENT_REGIONS)
        {
            return self.emit_operation_unwrapped(operation, environment);
        }
        let controls = std::mem::take(&mut self.controls);
        let start = self.instructions.len();
        let check_start = self.scalar_checks.len();
        let result = self.emit_operation_unwrapped(operation, environment)?;
        self.retain_unconsumed_gate_checks(check_start, start);
        if self.instructions.len() == start + 1
            && matches!(
                self.instructions[start].opcode.as_str(),
                "deferred"
                    | "phase_oracle"
                    | "xor_oracle"
                    | "linear_function"
                    | "linear_function_inverse"
            )
        {
            self.instructions[start].controls = controls.clone().into_boxed_slice();
        } else if self.scalar_checks.len() == check_start {
            self.retain_coherent_region(start, &operation.opcode, controls.clone())?;
        } else {
            distribute_controls(&mut self.instructions[start..], &controls)?;
        }
        self.controls = controls;
        Ok(result)
    }

    fn emit_operation_unwrapped(
        &mut self,
        operation: &wire::OperationProto,
        environment: &HashMap<u64, CircuitValue>,
    ) -> Result<OperationFlow, StaticCircuitError> {
        let operands = operation
            .operands
            .iter()
            .map(|operand| {
                environment
                    .get(operand)
                    .cloned()
                    .ok_or_else(|| StaticCircuitError::Missing(format!("operand %{operand}")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        match operation.opcode.as_str() {
            "qcore.if" => return self.emit_if(operation, &operands),
            "qcore.for" => return self.emit_for(operation, &operands),
            "qcore.while" => return self.emit_while(operation, &operands),
            _ => {}
        }
        let values = match operation.opcode.as_str() {
            "qcore.constant" => {
                let literal = attribute(operation, "value").ok_or_else(|| {
                    StaticCircuitError::Missing("qcore.constant value".to_owned())
                })?;
                let type_spec = self.operation_result_type(operation)?;
                let value = self.literal_value(literal, &type_spec)?;
                Ok(vec![value])
            }
            "qcore.current_shot" => Ok(vec![CircuitValue::Scalar(
                self.intern_scalar(CircuitScalarNode::CurrentShot)?,
            )]),
            "qcore.stage_lift" => Ok(operands),
            "qcore.reshape" => self.emit_reshape(operation, &operands),
            "tuple" | "array" | "qcore.tuple" => {
                Ok(vec![CircuitValue::Aggregate(operands.into_boxed_slice())])
            }
            "qcore.unpack" => match operands.as_slice() {
                [CircuitValue::Aggregate(values)] => Ok(values.to_vec()),
                _ => Err(StaticCircuitError::Missing(
                    "aggregate qcore.unpack operand".to_owned(),
                )),
            },
            "qcore.call" => self.emit_call(operation, &operands),
            "qcore.phase_by" => self.emit_phase_by(operation, &operands),
            "qcore.xor_by" => self.emit_xor_by(operation, &operands),
            "qcore.permute_by" => self.emit_permute_by(operation, &operands, false),
            "qcore.adjoint_call" => self.emit_adjoint_call(operation, &operands),
            "qcore.adjoint" => self.emit_adjoint(operation, &operands),
            "qcore.control_call" => self.emit_control_call(operation, &operands),
            "qcore.select_call" => self.emit_select_call(operation, &operands),
            "classical.index" => self.emit_parameter_index(operation, &operands),
            "classical.len" if operands.len() == 1 => {
                let length = self.collection_extent(&operands[0]);
                match length {
                    Ok(length) => Ok(vec![CircuitValue::Scalar(self.intern_scalar(
                        CircuitScalarNode::Int(
                            i64::try_from(length).map_err(|_| StaticCircuitError::Overflow)?,
                        ),
                    )?)]),
                    Err(_) => self.emit_symbolic_classical(operation, &operands),
                }
            }
            "classical.slice" => self.emit_classical_slice(operation, &operands),
            "classical.update" => self.emit_classical_update(&operands),
            "classical.project" => self.emit_parameter_project(operation, &operands),
            opcode if opcode.starts_with("classical.") => {
                self.emit_symbolic_classical(operation, &operands)
            }
            opcode if opcode.starts_with("quantum.") => self.emit_quantum(operation, &operands),
            opcode => Err(StaticCircuitError::Unsupported(format!(
                "operation {opcode:?}"
            ))),
        }?;
        Ok(OperationFlow::Values(values))
    }

    fn emit_reshape(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        let [source] = operands else {
            return Err(StaticCircuitError::Missing(
                "qcore.reshape operand ABI".to_owned(),
            ));
        };
        let target = self.operation_result_type(operation)?;
        let target_type = target.as_ref();
        let mut wires = Vec::new();
        flatten_coherent_wires(source, &mut wires)?;
        if is_top_level_quantum_type(target_type) {
            if let (Some(arity), CircuitValue::Aggregate(parts)) =
                (top_level_quantum_product_arity(target_type), source)
                && arity == parts.len()
            {
                let widths = parts
                    .iter()
                    .map(|part| {
                        let mut part_wires = Vec::new();
                        flatten_coherent_wires(part, &mut part_wires)?;
                        Ok(part_wires.len())
                    })
                    .collect::<Result<Vec<_>, StaticCircuitError>>()?;
                self.coherent_partitions
                    .insert(wires.clone().into_boxed_slice(), widths.into_boxed_slice());
            }
            return Ok(vec![CircuitValue::Wires(wires.into())]);
        }
        if let (CircuitValue::Wires(source_wires), Some(arity)) =
            (source, product_of_quantum_arity(target_type))
            && self
                .coherent_partitions
                .get(source_wires.as_ref())
                .is_some_and(|widths| widths.len() == arity)
        {
            let widths = self
                .coherent_partitions
                .get(source_wires.as_ref())
                .expect("partition count checked");
            let mut offset = 0_usize;
            let parts = widths
                .iter()
                .map(|width| {
                    let end = offset
                        .checked_add(*width)
                        .ok_or(StaticCircuitError::Overflow)?;
                    let part = source_wires.get(offset..end).ok_or_else(|| {
                        StaticCircuitError::Missing("qcore.reshape partition width".to_owned())
                    })?;
                    offset = end;
                    Ok(CircuitValue::Wires(part.into()))
                })
                .collect::<Result<Vec<_>, StaticCircuitError>>()?;
            if offset == source_wires.len() {
                return Ok(vec![CircuitValue::Aggregate(parts.into_boxed_slice())]);
            }
        }
        let mut position = 0_usize;
        let reshaped = pack_coherent_wires(target_type, &wires, &mut position)?;
        if position != wires.len() {
            return Err(StaticCircuitError::Missing(
                "qcore.reshape width equation".to_owned(),
            ));
        }
        Ok(vec![reshaped])
    }

    fn emit_phase_by(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        let [state] = operands else {
            return Err(StaticCircuitError::Missing(
                "qcore.phase_by operand ABI".to_owned(),
            ));
        };
        let wires = require_wires(Some(state), "qcore.phase_by")?;
        let predicate = string_attribute(operation, "predicate")
            .ok_or_else(|| StaticCircuitError::Missing("phase predicate".to_owned()))?;
        let plan = self.boolean_plans.get(predicate).ok_or_else(|| {
            StaticCircuitError::Missing(format!("verified phase plan for {predicate:?}"))
        })?;
        if usize::try_from(plan.input_width()).ok() != Some(wires.len()) {
            return Err(StaticCircuitError::Missing(
                "phase predicate width equation".to_owned(),
            ));
        }
        if self
            .lowering
            .capabilities
            .contains(RealizationCapabilities::COHERENT_REGIONS)
        {
            self.push_instruction(
                "phase_oracle",
                wires.iter().copied(),
                [CircuitParameter::BooleanPlan(plan.clone())],
            )?;
            return Ok(vec![state.clone()]);
        }
        for monomial in plan.monomials() {
            if monomial.variables().is_empty() {
                let angle = self
                    .intern_scalar(CircuitScalarNode::RealBits(std::f64::consts::PI.to_bits()))?;
                self.push_instruction(
                    "global_phase",
                    std::iter::empty(),
                    [CircuitParameter::Scalar(angle)],
                )?;
                continue;
            }
            let selected = monomial
                .variables()
                .iter()
                .map(|index| {
                    usize::try_from(*index)
                        .ok()
                        .and_then(|index| wires.get(index))
                        .copied()
                        .ok_or_else(|| {
                            StaticCircuitError::Missing("phase monomial input position".to_owned())
                        })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let (&target, controls) = selected
                .split_last()
                .ok_or_else(|| StaticCircuitError::Missing("phase monomial".to_owned()))?;
            let control_count = self.controls.len();
            self.controls.extend_from_slice(controls);
            let result = self.push_instruction("z", [target], std::iter::empty());
            self.controls.truncate(control_count);
            result?;
        }
        Ok(vec![state.clone()])
    }

    fn emit_xor_by(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        let [CircuitValue::Aggregate(parts)] = operands else {
            return Err(StaticCircuitError::Missing(
                "qcore.xor_by operand ABI".to_owned(),
            ));
        };
        let [source, target] = parts.as_ref() else {
            return Err(StaticCircuitError::Missing(
                "qcore.xor_by packed state ABI".to_owned(),
            ));
        };
        let source_wires = require_wires(Some(source), "qcore.xor_by source")?;
        let target_wires = require_wires(Some(target), "qcore.xor_by target")?;
        let predicate = string_attribute(operation, "predicate")
            .ok_or_else(|| StaticCircuitError::Missing("Boolean predicate".to_owned()))?;
        let plan = self.boolean_plans.get(predicate).ok_or_else(|| {
            StaticCircuitError::Missing(format!("verified Boolean plan for {predicate:?}"))
        })?;
        if usize::try_from(plan.input_width()).ok() != Some(source_wires.len()) {
            return Err(StaticCircuitError::Missing(
                "Boolean predicate source-width equation".to_owned(),
            ));
        }
        if plan.outputs().len() != target_wires.len() {
            return Err(StaticCircuitError::Missing(
                "Boolean predicate target-width equation".to_owned(),
            ));
        }
        if self
            .lowering
            .capabilities
            .contains(RealizationCapabilities::COHERENT_REGIONS)
        {
            self.push_instruction(
                "xor_oracle",
                source_wires.iter().chain(target_wires.iter()).copied(),
                [CircuitParameter::BooleanPlan(plan.clone())],
            )?;
            return Ok(vec![CircuitValue::Aggregate(
                vec![source.clone(), target.clone()].into_boxed_slice(),
            )]);
        }
        for (output, target_wire) in plan.outputs().iter().zip(target_wires.iter()) {
            for monomial in output.monomials() {
                let controls = monomial
                    .variables()
                    .iter()
                    .map(|index| {
                        usize::try_from(*index)
                            .ok()
                            .and_then(|index| source_wires.get(index))
                            .copied()
                            .ok_or_else(|| {
                                StaticCircuitError::Missing(
                                    "Boolean monomial input position".to_owned(),
                                )
                            })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let control_count = self.controls.len();
                self.controls.extend_from_slice(&controls);
                let result = self.push_instruction("x", [*target_wire], std::iter::empty());
                self.controls.truncate(control_count);
                result?;
            }
        }
        Ok(vec![CircuitValue::Aggregate(
            vec![source.clone(), target.clone()].into_boxed_slice(),
        )])
    }

    fn emit_permute_by(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
        adjoint: bool,
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        let [state] = operands else {
            return Err(StaticCircuitError::Missing(
                "qcore.permute_by operand ABI".to_owned(),
            ));
        };
        let wires = require_wires(Some(state), "qcore.permute_by")?;
        let predicate = string_attribute(operation, "predicate")
            .ok_or_else(|| StaticCircuitError::Missing("Boolean permutation".to_owned()))?;
        let plan = self.boolean_plans.get(predicate).ok_or_else(|| {
            StaticCircuitError::Missing(format!("verified Boolean plan for {predicate:?}"))
        })?;
        if plan.outputs().len() != wires.len() {
            return Err(StaticCircuitError::Missing(
                "Boolean permutation width equation".to_owned(),
            ));
        }
        if self
            .lowering
            .capabilities
            .contains(RealizationCapabilities::COHERENT_REGIONS)
            && wires.len() <= 1024
            && plan.outputs().iter().all(|output| {
                output
                    .monomials()
                    .iter()
                    .all(|monomial| monomial.variables().len() == 1)
            })
        {
            self.push_instruction(
                if adjoint {
                    "linear_function_inverse"
                } else {
                    "linear_function"
                },
                wires.iter().copied(),
                [CircuitParameter::BooleanPlan(plan.clone())],
            )?;
            return Ok(vec![state.clone()]);
        }
        match (plan.permutation_order(), plan.basis_transpositions()) {
            (Some(order), None) if order.len() == wires.len() => {
                if adjoint {
                    for target in order.iter().rev() {
                        self.emit_permutation_target(plan, wires, *target, true)?;
                    }
                } else {
                    for target in order {
                        self.emit_permutation_target(plan, wires, *target, false)?;
                    }
                }
            }
            (None, Some(transpositions)) => {
                if adjoint {
                    for transposition in transpositions.iter().rev() {
                        self.emit_basis_transposition(wires, *transposition)?;
                    }
                } else {
                    for transposition in transpositions {
                        self.emit_basis_transposition(wires, *transposition)?;
                    }
                }
            }
            _ => {
                return Err(StaticCircuitError::Missing(format!(
                    "verified permutation plan for {predicate:?}"
                )));
            }
        }
        Ok(vec![state.clone()])
    }

    fn emit_basis_transposition(
        &mut self,
        wires: &[u64],
        transposition: phase_lifting::BooleanBasisTransposition,
    ) -> Result<(), StaticCircuitError> {
        let width = wires.len();
        let differing = transposition.left() ^ transposition.right();
        let state_limit = 1_u64
            .checked_shl(u32::try_from(width).map_err(|_| StaticCircuitError::Overflow)?)
            .ok_or(StaticCircuitError::Overflow)?;
        if differing == 0
            || transposition.left() >= state_limit
            || transposition.right() >= state_limit
        {
            return Err(StaticCircuitError::Missing(
                "Boolean basis transposition range".to_owned(),
            ));
        }
        let mut current = transposition.left();
        let mut gates = Vec::new();
        for target in 0..width {
            if differing & (1_u64 << target) == 0 {
                continue;
            }
            gates.push((target, current));
            current ^= 1_u64 << target;
        }
        if current != transposition.right() {
            return Err(StaticCircuitError::Missing(
                "Boolean basis transposition path".to_owned(),
            ));
        }
        for (target, basis_state) in gates.iter().chain(gates.iter().rev().skip(1)).copied() {
            self.emit_basis_state_flip(wires, target, basis_state)?;
        }
        Ok(())
    }

    fn emit_basis_state_flip(
        &mut self,
        wires: &[u64],
        target: usize,
        basis_state: u64,
    ) -> Result<(), StaticCircuitError> {
        let zero_controls = wires
            .iter()
            .enumerate()
            .filter_map(|(index, wire)| {
                (index != target && basis_state & (1_u64 << index) == 0).then_some(*wire)
            })
            .collect::<Vec<_>>();
        for wire in &zero_controls {
            self.push_instruction("x", [*wire], [])?;
        }
        let outer_control_count = self.controls.len();
        self.controls.extend(
            wires
                .iter()
                .enumerate()
                .filter_map(|(index, wire)| (index != target).then_some(*wire)),
        );
        let result = self.push_instruction("x", [wires[target]], []);
        self.controls.truncate(outer_control_count);
        result?;
        for wire in zero_controls.iter().rev() {
            self.push_instruction("x", [*wire], [])?;
        }
        Ok(())
    }

    fn emit_permutation_target(
        &mut self,
        plan: &phase_lifting::BooleanLiftPlan,
        wires: &[u64],
        target: u64,
        adjoint: bool,
    ) -> Result<(), StaticCircuitError> {
        let target_index = usize::try_from(target)
            .ok()
            .filter(|index| *index < wires.len())
            .ok_or_else(|| {
                StaticCircuitError::Missing("Boolean permutation target position".to_owned())
            })?;
        let output = plan.outputs().get(target_index).ok_or_else(|| {
            StaticCircuitError::Missing("Boolean permutation output position".to_owned())
        })?;
        if adjoint {
            for monomial in output.monomials().iter().rev() {
                self.emit_permutation_monomial(wires, target_index, monomial)?;
            }
        } else {
            for monomial in output.monomials() {
                self.emit_permutation_monomial(wires, target_index, monomial)?;
            }
        }
        Ok(())
    }

    fn emit_permutation_monomial(
        &mut self,
        wires: &[u64],
        target: usize,
        monomial: &phase_lifting::BooleanMonomial,
    ) -> Result<(), StaticCircuitError> {
        if monomial.variables() == [u64::try_from(target).unwrap_or(u64::MAX)] {
            return Ok(());
        }
        let controls = monomial
            .variables()
            .iter()
            .map(|index| {
                usize::try_from(*index)
                    .ok()
                    .filter(|index| *index != target)
                    .and_then(|index| wires.get(index))
                    .copied()
                    .ok_or_else(|| {
                        StaticCircuitError::Missing(
                            "Boolean permutation control position".to_owned(),
                        )
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let control_count = self.controls.len();
        self.controls.extend_from_slice(&controls);
        let result = self.push_instruction("x", [wires[target]], std::iter::empty());
        self.controls.truncate(control_count);
        result
    }

    fn emit_quantum(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        if let Some(gate) = primitive_gate_spec(&operation.opcode) {
            return self.emit_primitive_gate(operation, operands, gate);
        }
        match operation.opcode.as_str() {
            "quantum.alloc" => self.emit_alloc(operands),
            "quantum.prepare" => self.emit_prepare(operands),
            "quantum.measure" => self.emit_measure(operation, operands),
            "quantum.measure_reset" => self.emit_measure_reset(operation, operands),
            "quantum.measure_x" | "quantum.measure_y" | "quantum.measure_z" => {
                self.emit_basis_measurement(operation, operands)
            }
            "quantum.release" => {
                require_wires(operands.first(), "quantum.release")?;
                Ok(Vec::new())
            }
            "quantum.discard" => {
                require_wires(operands.first(), "quantum.discard")?;
                Ok(vec![CircuitValue::Unit])
            }
            "quantum.unprepare" => self.emit_unprepare(operands),
            "quantum.reset" => {
                let state = require_wires(operands.first(), "quantum.reset")?;
                for wire in state.iter() {
                    self.push_instruction("reset", [*wire], [])?;
                }
                Ok(vec![CircuitValue::Wires(Arc::clone(state))])
            }
            "quantum.global_phase" => self.emit_global_phase(operands),
            "quantum.pauli_evolution" => self.emit_pauli_evolution(operands),
            "quantum.add_into" => self.emit_addition(operands, false),
            "quantum.subtract_into" => self.emit_addition(operands, true),
            "quantum.add_constant"
            | "quantum.subtract_constant"
            | "quantum.mod_add"
            | "quantum.mod_sub"
            | "quantum.mod_add_constant"
            | "quantum.mod_sub_constant"
            | "quantum.mul_add"
            | "quantum.mul_sub"
            | "quantum.mod_mul_add"
            | "quantum.mod_mul_sub"
            | "quantum.mod_mul"
            | "quantum.mod_div"
            | "quantum.less_than_xor" => self.emit_arithmetic_permutation(operation, operands),
            "quantum.mod_pow" | "quantum.mod_pow_inverse" => self.emit_mod_pow(operation, operands),
            "quantum.mod_multi_pow" | "quantum.mod_multi_pow_inverse" => {
                self.emit_mod_multi_pow(operation, operands)
            }
            opcode => Err(StaticCircuitError::Unsupported(format!(
                "quantum operation {opcode:?}"
            ))),
        }
    }

    fn emit_alloc(
        &mut self,
        operands: &[CircuitValue],
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        let width = operands
            .first()
            .and_then(|value| self.static_int(value))
            .ok_or_else(|| {
                StaticCircuitError::Unsupported("non-static allocation width".to_owned())
            })?;
        let width = u64::try_from(width)
            .ok()
            .filter(|width| *width > 0)
            .ok_or_else(|| {
                StaticCircuitError::InvalidSelector(format!("allocation width {width}"))
            })?;
        let end = self
            .next_wire
            .checked_add(width)
            .ok_or(StaticCircuitError::Overflow)?;
        let wires = (self.next_wire..end).collect::<Vec<_>>();
        self.next_wire = end;
        Ok(vec![CircuitValue::Wires(wires.into())])
    }

    fn emit_measure(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        let wires = require_wires(operands.first(), "quantum.measure")?;
        let mut measurements = Vec::with_capacity(wires.len());
        for wire in wires.iter() {
            measurements.push(self.push_measurement(*wire)?);
        }
        let result_type = self.operation_result_type(operation)?;
        Ok(vec![pack_measurement_values(measurements, &result_type)?])
    }

    fn emit_prepare(
        &mut self,
        operands: &[CircuitValue],
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        let value = operands
            .first()
            .ok_or_else(|| StaticCircuitError::Missing("quantum.prepare data".to_owned()))?;
        if let CircuitValue::Scalar(condition) = value
            && (scalar_depends_on_measurement(*condition, &self.scalars)
                || !self.measurement_guards.is_empty())
            && self.static_value(value).is_none()
            && self
                .scalar_node(*condition)
                .is_some_and(|node| node.scalar_type() == CircuitScalarType::Bool)
        {
            let wire = self.next_wire;
            self.next_wire = self
                .next_wire
                .checked_add(1)
                .ok_or(StaticCircuitError::Overflow)?;
            let start = self.instructions.len();
            self.push_instruction("x", [wire], [])?;
            let instructions = self.instructions.split_off(start);
            self.instructions.push(StaticInstruction {
                opcode: "if".into(),
                qubits: Box::new([]),
                parameters: Box::new([]),
                controls: Box::new([]),
                condition: Some(*condition),
                regions: vec![
                    StaticBlock {
                        scalar_checks: Box::new([]),
                        instructions: instructions.into_boxed_slice(),
                        return_value: None,
                    },
                    StaticBlock {
                        scalar_checks: Box::new([]),
                        instructions: Box::new([]),
                        return_value: None,
                    },
                ]
                .into_boxed_slice(),
            });
            self.instruction_count += 1;
            return Ok(vec![CircuitValue::Wires(vec![wire].into())]);
        }
        let bits = self.prepare_bits(value)?;
        let width = u64::try_from(bits.len()).map_err(|_| StaticCircuitError::Overflow)?;
        let end = self
            .next_wire
            .checked_add(width)
            .ok_or(StaticCircuitError::Overflow)?;
        let wires = (self.next_wire..end).collect::<Vec<_>>();
        self.next_wire = end;
        for (wire, bit) in wires.iter().zip(bits) {
            if bit {
                self.push_instruction("x", [*wire], [])?;
            }
        }
        Ok(vec![CircuitValue::Wires(wires.into())])
    }

    fn emit_unprepare(
        &mut self,
        operands: &[CircuitValue],
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        let state = require_wires(operands.first(), "quantum.unprepare")?;
        let bits = operands
            .get(1)
            .and_then(|value| self.literal_bits(value))
            .ok_or_else(|| {
                StaticCircuitError::Unsupported("non-static quantum.unprepare data".to_owned())
            })?;
        if state.len() != bits.len() {
            return Err(StaticCircuitError::Missing(
                "quantum.unprepare width equation".to_owned(),
            ));
        }
        for (wire, bit) in state.iter().zip(bits) {
            if bit {
                self.push_instruction("x", [*wire], [])?;
            }
        }
        Ok(Vec::new())
    }

    fn emit_measure_reset(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        let state = require_wires(operands.first(), "quantum.measure_reset")?;
        let mut measurements = Vec::with_capacity(state.len());
        for wire in state.iter() {
            measurements.push(self.push_measurement(*wire)?);
            self.push_instruction("reset", [*wire], [])?;
        }
        let result = self.operation_result_type(operation)?;
        let result_type = strip_staged_type(&result)
            .filter(|result| {
                result.kind() == wire::type_proto::Kind::Product && result.arguments.len() == 2
            })
            .and_then(|result| result.arguments.first())
            .ok_or_else(|| {
                StaticCircuitError::Missing("quantum.measure_reset result type".to_owned())
            })?;
        let measurement_value = pack_measurement_values(measurements, result_type)?;
        Ok(vec![CircuitValue::Aggregate(
            vec![measurement_value, CircuitValue::Wires(Arc::clone(state))].into_boxed_slice(),
        )])
    }

    fn emit_basis_measurement(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        let state = require_wires(operands.first(), &operation.opcode)?;
        let arguments = gate_arguments(operation, operands.get(1..).unwrap_or_default())?;
        let value = arguments
            .keywords
            .get("target")
            .copied()
            .or_else(|| arguments.positional.first());
        let selector = match value {
            Some(value) => self.static_int(value).ok_or_else(|| {
                StaticCircuitError::Unsupported("non-static measurement target".to_owned())
            })?,
            None => 0,
        };
        let wire = wire_at(state, selector, "measurement target")?;
        if self
            .lowering
            .capabilities
            .contains(RealizationCapabilities::PAULI_MEASUREMENT)
        {
            let measurement = self.push_measurement(wire)?;
            operation.opcode.trim_start_matches("quantum.").clone_into(
                &mut self
                    .instructions
                    .last_mut()
                    .expect("measurement was inserted")
                    .opcode,
            );
            return Ok(vec![CircuitValue::Aggregate(
                vec![measurement, CircuitValue::Wires(Arc::clone(state))].into_boxed_slice(),
            )]);
        }
        match operation.opcode.as_str() {
            "quantum.measure_x" => self.push_instruction("h", [wire], [])?,
            "quantum.measure_y" => {
                self.push_instruction("sdg", [wire], [])?;
                self.push_instruction("h", [wire], [])?;
            }
            "quantum.measure_z" => {}
            _ => return Err(StaticCircuitError::Missing("measurement opcode".to_owned())),
        }
        let measurement = self.push_measurement(wire)?;
        match operation.opcode.as_str() {
            "quantum.measure_x" => self.push_instruction("h", [wire], [])?,
            "quantum.measure_y" => {
                self.push_instruction("h", [wire], [])?;
                self.push_instruction("s", [wire], [])?;
            }
            "quantum.measure_z" => {}
            _ => return Err(StaticCircuitError::Missing("measurement opcode".to_owned())),
        }
        Ok(vec![CircuitValue::Aggregate(
            vec![measurement, CircuitValue::Wires(Arc::clone(state))].into_boxed_slice(),
        )])
    }

    fn push_measurement(&mut self, wire: u64) -> Result<CircuitValue, StaticCircuitError> {
        let index = self.next_measurement;
        self.next_measurement = index.checked_add(1).ok_or(StaticCircuitError::Overflow)?;
        self.push_instruction(
            "measure",
            [wire],
            [CircuitParameter::MeasurementIndex(index)],
        )?;
        Ok(CircuitValue::Scalar(
            self.intern_scalar(CircuitScalarNode::Measurement(index))?,
        ))
    }

    fn emit_primitive_gate(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
        gate: PrimitiveGateSpec,
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        let state = require_wires(operands.first(), &operation.opcode)?;
        let arguments = gate_arguments(operation, operands.get(1..).unwrap_or_default())?;
        let angle = if gate.has_angle() {
            Some(
                arguments
                    .positional
                    .first()
                    .and_then(scalar_identifier)
                    .ok_or_else(|| {
                        StaticCircuitError::Missing(format!("angle for {:?}", operation.opcode))
                    })?,
            )
        } else {
            None
        };
        let selector_offset = usize::from(gate.has_angle());
        let has_selector = gate.selectors().iter().enumerate().any(|(position, name)| {
            arguments.keywords.contains_key(name)
                || arguments
                    .positional
                    .get(position + selector_offset)
                    .is_some()
        });
        if gate.broadcasts_when_unselected() && !has_selector {
            for wire in state.iter() {
                let parameters = angle.map(CircuitParameter::Scalar);
                self.push_instruction(gate.name(), [*wire], parameters)?;
            }
            return Ok(vec![CircuitValue::Wires(Arc::clone(state))]);
        }
        let mut selected = Vec::with_capacity(gate.selectors().len());
        for (position, name) in gate.selectors().iter().enumerate() {
            let value = arguments
                .keywords
                .get(name)
                .copied()
                .or_else(|| arguments.positional.get(position + selector_offset));
            let selector = match value {
                Some(value) => self.static_int(value).ok_or_else(|| {
                    StaticCircuitError::Unsupported(format!(
                        "non-static selector {name:?} for {:?}",
                        operation.opcode
                    ))
                })?,
                None => gate
                    .selector_default(position)
                    .and_then(|value| i64::try_from(value).ok())
                    .ok_or(StaticCircuitError::Overflow)?,
            };
            selected.push(wire_at(state, selector, name)?);
        }
        require_distinct_selectors(&operation.opcode, &selected)?;
        let parameters = angle.map(CircuitParameter::Scalar);
        self.push_instruction(gate.name(), selected, parameters)?;
        Ok(vec![CircuitValue::Wires(Arc::clone(state))])
    }

    fn emit_global_phase(
        &mut self,
        operands: &[CircuitValue],
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        let state = require_wires(operands.first(), "quantum.global_phase")?;
        let angle = operands
            .get(1)
            .and_then(scalar_identifier)
            .ok_or_else(|| StaticCircuitError::Missing("global phase angle".to_owned()))?;
        self.push_instruction("global_phase", [], [CircuitParameter::Scalar(angle)])?;
        Ok(vec![CircuitValue::Wires(Arc::clone(state))])
    }

    fn push_instruction(
        &mut self,
        opcode: &str,
        qubits: impl IntoIterator<Item = u64>,
        parameters: impl IntoIterator<Item = CircuitParameter>,
    ) -> Result<(), StaticCircuitError> {
        if self.instruction_count >= MAX_STATIC_CIRCUIT_INSTRUCTIONS {
            return Err(StaticCircuitError::Unsupported(format!(
                "more than {MAX_STATIC_CIRCUIT_INSTRUCTIONS} circuit instructions"
            )));
        }
        self.instruction_count += 1;
        let qubits = qubits.into_iter().collect::<Vec<_>>();
        if qubits.iter().any(|wire| *wire >= self.next_wire) {
            return Err(StaticCircuitError::InvalidSelector(format!(
                "{opcode} references an unallocated wire"
            )));
        }
        if self.controls.iter().any(|wire| *wire >= self.next_wire) {
            return Err(StaticCircuitError::InvalidSelector(format!(
                "{opcode} references an unallocated control wire"
            )));
        }
        let mut distinct_controls = self.controls.clone();
        distinct_controls.sort_unstable();
        distinct_controls.dedup();
        if distinct_controls.len() != self.controls.len()
            || self.controls.iter().any(|wire| qubits.contains(wire))
        {
            return Err(StaticCircuitError::InvalidSelector(format!(
                "{opcode} has aliased coherent controls"
            )));
        }
        let mut instruction = StaticInstruction {
            opcode: opcode.to_owned(),
            qubits: qubits.into_boxed_slice(),
            parameters: parameters
                .into_iter()
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            controls: self.controls.clone().into_boxed_slice(),
            condition: None,
            regions: Box::new([]),
        };
        // A finite choice of launch angles is expressible as quantum control;
        // arbitrary measured arithmetic still requires dynamic-rotation support.
        if matches!(opcode, "rx" | "ry" | "rz" | "p" | "rzz" | "cp")
            && let [CircuitParameter::Scalar(root)] = instruction.parameters.as_ref()
            && let Some(CircuitScalarNode::Apply {
                opcode, operands, ..
            }) = self.scalar_node(*root)
            && opcode == "classical.select"
            && let [condition, left, right] = operands.as_ref()
            && scalar_depends_on_measurement(*condition, &self.scalars)
            && [left, right].iter().all(|id| {
                matches!(
                    self.scalar_node(**id),
                    Some(CircuitScalarNode::RealBits(_) | CircuitScalarNode::Parameter { .. })
                )
            })
        {
            if self.instruction_count > MAX_STATIC_CIRCUIT_INSTRUCTIONS - 2 {
                return Err(StaticCircuitError::Unsupported(
                    "finite angle branch instruction budget".to_owned(),
                ));
            }
            let (condition, left, right) = (*condition, *left, *right);
            self.instruction_count += 2;
            let mut when_true = instruction.clone();
            when_true.parameters = vec![CircuitParameter::Scalar(left)].into_boxed_slice();
            let mut when_false = instruction;
            when_false.parameters = vec![CircuitParameter::Scalar(right)].into_boxed_slice();
            instruction = StaticInstruction {
                opcode: "if".to_owned(),
                qubits: Box::new([]),
                parameters: Box::new([]),
                controls: Box::new([]),
                condition: Some(condition),
                regions: vec![
                    StaticBlock {
                        scalar_checks: Box::new([]),
                        instructions: vec![when_true].into_boxed_slice(),
                        return_value: None,
                    },
                    StaticBlock {
                        scalar_checks: Box::new([]),
                        instructions: vec![when_false].into_boxed_slice(),
                        return_value: None,
                    },
                ]
                .into_boxed_slice(),
            };
        }
        self.instructions.push(instruction);
        Ok(())
    }
}

fn named_call_label(symbol: &str) -> Option<String> {
    const PREFIX: &str = "__qamomile_box_";
    let local = symbol.rsplit('.').next()?;
    let encoded = local.strip_prefix(PREFIX)?.split_once("__")?.0;
    if encoded.is_empty() || encoded.len() % 2 != 0 {
        return None;
    }
    let bytes = encoded
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            let digits = std::str::from_utf8(pair).ok()?;
            u8::from_str_radix(digits, 16).ok()
        })
        .collect::<Option<Vec<_>>>()?;
    String::from_utf8(bytes)
        .ok()
        .filter(|label| !label.is_empty())
}

fn collect_instruction_wires(
    instructions: &[StaticInstruction],
    output: &mut std::collections::BTreeSet<u64>,
) {
    for instruction in instructions {
        output.extend(instruction.qubits.iter().copied());
        output.extend(instruction.controls.iter().copied());
        for region in &instruction.regions {
            collect_instruction_wires(&region.instructions, output);
        }
    }
}

fn contains_structured_loop(instructions: &[StaticInstruction]) -> bool {
    instructions.iter().any(|item| {
        item.opcode == "for"
            || item
                .regions
                .iter()
                .any(|block| contains_structured_loop(&block.instructions))
    })
}

fn distribute_controls(
    instructions: &mut [StaticInstruction],
    controls: &[u64],
) -> Result<(), StaticCircuitError> {
    for instruction in instructions {
        if instruction.opcode == "for" {
            for block in &mut instruction.regions {
                distribute_controls(&mut block.instructions, controls)?;
            }
        } else {
            if controls.iter().any(|wire| {
                instruction.qubits.contains(wire) || instruction.controls.contains(wire)
            }) {
                return Err(StaticCircuitError::InvalidSelector(
                    "aliased coherent region controls".to_owned(),
                ));
            }
            let mut combined = controls.to_vec();
            combined.extend_from_slice(&instruction.controls);
            instruction.controls = combined.into_boxed_slice();
        }
    }
    Ok(())
}

fn coherent_instructions(instructions: &[StaticInstruction]) -> bool {
    instructions.iter().all(|instruction| {
        instruction.condition.is_none()
            && (instruction.opcode.starts_with("box:")
                || instruction.opcode.starts_with("inverse:box:")
                || matches!(
                    instruction.opcode.as_str(),
                    "for"
                        | "phase_oracle"
                        | "xor_oracle"
                        | "linear_function"
                        | "linear_function_inverse"
                )
                || QuantumOpcode::parse_name(&instruction.opcode)
                    .is_some_and(|opcode| opcode.exact_adjoint().is_some()))
            && instruction.regions.iter().all(|block| {
                block.return_value.is_none()
                    && block.scalar_checks.is_empty()
                    && coherent_instructions(&block.instructions)
            })
    })
}

struct GateArguments<'a> {
    positional: &'a [CircuitValue],
    keywords: HashMap<&'a str, &'a CircuitValue>,
}

fn gate_arguments<'a>(
    operation: &'a wire::OperationProto,
    operands: &'a [CircuitValue],
) -> Result<GateArguments<'a>, StaticCircuitError> {
    let names = string_tuple_attribute(operation, "keywords")
        .ok_or_else(|| StaticCircuitError::Missing("gate keywords".to_owned()))?;
    let positional_count = operands
        .len()
        .checked_sub(names.len())
        .ok_or_else(|| StaticCircuitError::Missing("gate argument ABI".to_owned()))?;
    let keywords = names
        .into_iter()
        .zip(&operands[positional_count..])
        .collect();
    Ok(GateArguments {
        positional: &operands[..positional_count],
        keywords,
    })
}

fn require_wires<'a>(
    value: Option<&'a CircuitValue>,
    opcode: &str,
) -> Result<&'a Arc<[u64]>, StaticCircuitError> {
    match value {
        Some(CircuitValue::Wires(wires)) => Ok(wires),
        _ => Err(StaticCircuitError::Missing(format!(
            "logical wires for {opcode:?}"
        ))),
    }
}

fn mapping_entries(literal: &wire::LiteralProto) -> Option<&[wire::literal_proto::Entry]> {
    let wire::literal_proto::Value::MappingValue(mapping) = literal.value.as_ref()? else {
        return None;
    };
    Some(&mapping.entries)
}

fn mapping_entry<'a>(
    operation: &'a wire::OperationProto,
    attribute_name: &str,
    key: &str,
) -> Option<&'a wire::LiteralProto> {
    mapping_entries(attribute(operation, attribute_name)?)?
        .iter()
        .find(|entry| entry.key == key)?
        .value
        .as_ref()
}

fn mapping_string_attribute<'a>(
    operation: &'a wire::OperationProto,
    attribute_name: &str,
    key: &str,
) -> Option<&'a str> {
    literal_string(mapping_entry(operation, attribute_name, key)?)
}

fn mapping_string_tuple_attribute<'a>(
    operation: &'a wire::OperationProto,
    attribute_name: &str,
    key: &str,
) -> Option<Vec<&'a str>> {
    tuple_values(mapping_entry(operation, attribute_name, key)?)?
        .iter()
        .map(literal_string)
        .collect()
}

fn tuple_values(literal: &wire::LiteralProto) -> Option<&[wire::LiteralProto]> {
    let wire::literal_proto::Value::TupleValue(sequence) = literal.value.as_ref()? else {
        return None;
    };
    Some(&sequence.values)
}

fn literal_string(literal: &wire::LiteralProto) -> Option<&str> {
    let wire::literal_proto::Value::StringValue(value) = literal.value.as_ref()? else {
        return None;
    };
    Some(value)
}

fn flatten_coherent_wires(
    value: &CircuitValue,
    output: &mut Vec<u64>,
) -> Result<(), StaticCircuitError> {
    match value {
        CircuitValue::Wires(wires) => output.extend(wires.iter().copied()),
        CircuitValue::Aggregate(values) => {
            for value in values {
                flatten_coherent_wires(value, output)?;
            }
        }
        _ => {
            return Err(StaticCircuitError::Missing(
                "coherent qcore.reshape operand".to_owned(),
            ));
        }
    }
    Ok(())
}

fn pack_coherent_wires(
    source: &wire::TypeProto,
    wires: &[u64],
    position: &mut usize,
) -> Result<CircuitValue, StaticCircuitError> {
    let mut types = TypeArena::default();
    let scope = types.intern_scope("static-circuit");
    let source = types.resolve_wire_type(source, &scope).map_err(|error| {
        StaticCircuitError::Unsupported(format!("coherent circuit type: {error}"))
    })?;
    pack_coherent_type(&types, source, wires, position)
}

fn pack_coherent_type(
    types: &TypeArena,
    source: TypeId,
    wires: &[u64],
    position: &mut usize,
) -> Result<CircuitValue, StaticCircuitError> {
    let current = types.strip_stage(source);
    match types.get(current) {
        Some(SemanticType::Quantum(payload)) => {
            let width = types
                .coherent_payload_width(*payload)
                .map_err(|_| StaticCircuitError::Overflow)?
                .ok_or_else(|| {
                    StaticCircuitError::Unsupported(
                        "qcore.reshape target has no fixed coherent width".to_owned(),
                    )
                })?;
            let width = usize::try_from(width).map_err(|_| StaticCircuitError::Overflow)?;
            let end = position
                .checked_add(width)
                .ok_or(StaticCircuitError::Overflow)?;
            let selected = wires.get(*position..end).ok_or_else(|| {
                StaticCircuitError::Missing("qcore.reshape source width".to_owned())
            })?;
            *position = end;
            Ok(CircuitValue::Wires(selected.into()))
        }
        Some(SemanticType::Product(elements)) => {
            let values = elements
                .iter()
                .map(|element| pack_coherent_type(types, *element, wires, position))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(CircuitValue::Aggregate(values.into_boxed_slice()))
        }
        Some(SemanticType::Record { fields, .. }) => {
            let values = fields
                .iter()
                .map(|(_, field_type)| pack_coherent_type(types, *field_type, wires, position))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(CircuitValue::Aggregate(values.into_boxed_slice()))
        }
        _ => Err(StaticCircuitError::Unsupported(format!(
            "qcore.reshape target type {:?}",
            types.get(current)
        ))),
    }
}

pub(crate) fn require_distinct_selectors<T: Clone + Ord>(
    opcode: &str,
    selected: &[T],
) -> Result<(), StaticCircuitError> {
    let mut distinct = selected.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    if distinct.len() != selected.len() {
        return Err(StaticCircuitError::InvalidSelector(format!(
            "{opcode} selectors must be distinct"
        )));
    }
    Ok(())
}

fn collect_measurements(
    value: &CircuitValue,
    scalars: &[CircuitScalarNode],
    output: &mut Vec<u64>,
) -> bool {
    match value {
        CircuitValue::Scalar(identifier) => {
            let Some(CircuitScalarNode::Measurement(index)) = usize::try_from(identifier.index())
                .ok()
                .and_then(|index| scalars.get(index))
            else {
                return false;
            };
            output.push(*index);
        }
        CircuitValue::Aggregate(values) => {
            return values
                .iter()
                .all(|value| collect_measurements(value, scalars, output));
        }
        CircuitValue::Unit => {}
        CircuitValue::Portable(_)
        | CircuitValue::Hamiltonian(_)
        | CircuitValue::Parameter { .. }
        | CircuitValue::Wires(_) => {
            return false;
        }
    }
    true
}

fn pack_measurement_values(
    mut values: Vec<CircuitValue>,
    type_spec: &wire::TypeProto,
) -> Result<CircuitValue, StaticCircuitError> {
    use wire::type_proto::Kind;

    let current = strip_staged_type(type_spec)
        .ok_or_else(|| StaticCircuitError::Missing("measurement result type".to_owned()))?;
    if current.kind() == Kind::Scalar && matches!(current.name.as_str(), "Bit" | "Bool") {
        if values.len() != 1 {
            return Err(StaticCircuitError::Missing(
                "scalar measurement result width".to_owned(),
            ));
        }
        return Ok(values.pop().expect("one checked measurement value"));
    }
    Ok(CircuitValue::Aggregate(values.into_boxed_slice()))
}

fn retain_result_value(
    value: &CircuitValue,
    type_spec: &wire::TypeProto,
) -> Option<StaticCircuitValue> {
    use wire::type_proto::Kind;

    let mut current = type_spec;
    while Kind::try_from(current.kind).ok()? == Kind::Staged {
        current = current.arguments.first()?;
    }
    match value {
        CircuitValue::Unit => Some(StaticCircuitValue::Unit),
        CircuitValue::Portable(value) => Some(StaticCircuitValue::Portable(value.clone())),
        CircuitValue::Scalar(identifier) => Some(StaticCircuitValue::Scalar(*identifier)),
        CircuitValue::Wires(wires) if Kind::try_from(current.kind).ok()? == Kind::Quantum => {
            Some(StaticCircuitValue::Wires(wires.to_vec().into_boxed_slice()))
        }
        CircuitValue::Aggregate(values) => match Kind::try_from(current.kind).ok()? {
            Kind::Record
                if current.field_names.len() == values.len()
                    && current.arguments.len() == values.len() =>
            {
                Some(StaticCircuitValue::Record(
                    current
                        .field_names
                        .iter()
                        .zip(&current.arguments)
                        .zip(values)
                        .map(|((name, field_type), value)| {
                            Some((name.clone(), retain_result_value(value, field_type)?))
                        })
                        .collect::<Option<Vec<_>>>()?
                        .into_boxed_slice(),
                ))
            }
            Kind::Product if current.arguments.len() == values.len() => {
                Some(StaticCircuitValue::Aggregate(
                    values
                        .iter()
                        .zip(&current.arguments)
                        .map(|(value, element_type)| retain_result_value(value, element_type))
                        .collect::<Option<Vec<_>>>()?
                        .into_boxed_slice(),
                ))
            }
            Kind::Array if current.name == "Array" && !current.dimensions.is_empty() => {
                retain_array_result(values, current.arguments.first()?, current.dimensions.len())
            }
            Kind::Array if current.name == "Bits" && current.dimensions.len() == 1 => {
                // Measured words are scalar-bit rows, but unlike Array their
                // element type is implicit. Retain them when a sibling result
                // (for example a derived success flag) needs postprocessing.
                let element = wire::TypeProto {
                    kind: Kind::Scalar as i32,
                    name: "Bit".to_owned(),
                    ..wire::TypeProto::default()
                };
                retain_array_result(values, &element, 1)
            }
            _ => None,
        },
        CircuitValue::Hamiltonian(_) | CircuitValue::Parameter { .. } | CircuitValue::Wires(_) => {
            None
        }
    }
}

fn collect_runtime_returns<'a>(
    instructions: &'a [StaticInstruction],
    returns: &mut Vec<&'a StaticCircuitValue>,
) {
    for instruction in instructions {
        if instruction.opcode() == "call" {
            continue;
        }
        for region in instruction.regions() {
            if let Some(value) = region.runtime_return_value() {
                returns.push(value);
            }
            collect_runtime_returns(region.instructions(), returns);
        }
    }
}

fn runtime_results_compatible(
    expected: &StaticCircuitValue,
    candidate: &StaticCircuitValue,
    scalars: &[CircuitScalarNode],
) -> bool {
    match (expected, candidate) {
        (StaticCircuitValue::Unit, StaticCircuitValue::Unit) => true,
        (StaticCircuitValue::Portable(expected), StaticCircuitValue::Portable(candidate)) => {
            expected == candidate
        }
        (StaticCircuitValue::Scalar(expected), StaticCircuitValue::Scalar(candidate)) => {
            let scalar_type = |identifier: &CircuitScalarId| {
                usize::try_from(identifier.index())
                    .ok()
                    .and_then(|index| scalars.get(index))
                    .map(CircuitScalarNode::scalar_type)
            };
            scalar_type(expected).is_some() && scalar_type(expected) == scalar_type(candidate)
        }
        (StaticCircuitValue::Wires(expected), StaticCircuitValue::Wires(candidate)) => {
            expected == candidate
        }
        (StaticCircuitValue::Aggregate(expected), StaticCircuitValue::Aggregate(candidate)) => {
            expected.len() == candidate.len()
                && expected.iter().zip(candidate).all(|(expected, candidate)| {
                    runtime_results_compatible(expected, candidate, scalars)
                })
        }
        (StaticCircuitValue::Record(expected), StaticCircuitValue::Record(candidate)) => {
            expected.len() == candidate.len()
                && expected.iter().zip(candidate).all(
                    |((expected_name, expected), (candidate_name, candidate))| {
                        expected_name == candidate_name
                            && runtime_results_compatible(expected, candidate, scalars)
                    },
                )
        }
        _ => false,
    }
}

fn retain_array_result(
    values: &[CircuitValue],
    element_type: &wire::TypeProto,
    rank: usize,
) -> Option<StaticCircuitValue> {
    if rank == 0 {
        return None;
    }
    Some(StaticCircuitValue::Aggregate(
        values
            .iter()
            .map(|value| {
                if rank == 1 {
                    retain_result_value(value, element_type)
                } else if let CircuitValue::Aggregate(values) = value {
                    retain_array_result(values, element_type, rank - 1)
                } else {
                    None
                }
            })
            .collect::<Option<Vec<_>>>()?
            .into_boxed_slice(),
    ))
}

/// Validate concrete quantum selectors at direct SDK emission without a circuit projection.
///
/// Work and storage are proportional to the selector count, never the state width.
/// This shares the bounds and alias checks used by static circuit lowering.
///
/// # Errors
/// Returns `InvalidSelector` for negative, out-of-bounds, or repeated indices,
/// or `Overflow` if a host index cannot be represented as a logical wire.
pub fn validate_circuit_selectors(
    opcode: &str,
    width: usize,
    selectors: &[i64],
) -> Result<(), StaticCircuitError> {
    let selected = selectors
        .iter()
        .map(|selector| {
            let index = circuit_wire_index(width, *selector, opcode)?;
            u64::try_from(index).map_err(|_| StaticCircuitError::Overflow)
        })
        .collect::<Result<Vec<_>, _>>()?;
    require_distinct_selectors(opcode, &selected)
}

fn circuit_wire_index(
    width: usize,
    selector: i64,
    label: &str,
) -> Result<usize, StaticCircuitError> {
    let index = usize::try_from(selector).map_err(|_| {
        StaticCircuitError::InvalidSelector(format!("{label} {selector} is negative"))
    })?;
    if index >= width {
        return Err(StaticCircuitError::InvalidSelector(format!(
            "{label} {selector} is outside width {width}"
        )));
    }
    Ok(index)
}

fn wire_at(state: &[u64], selector: i64, label: &str) -> Result<u64, StaticCircuitError> {
    Ok(state[circuit_wire_index(state.len(), selector, label)?])
}

fn circuit_scalar_type(source: &wire::TypeProto) -> Option<CircuitScalarType> {
    use wire::type_proto::Kind;

    let mut current = source;
    while current.kind() == Kind::Staged {
        let [inner] = current.arguments.as_slice() else {
            return None;
        };
        current = inner;
    }
    if current.kind() != Kind::Scalar {
        return None;
    }
    circuit_scalar_type_from_name(&current.name)
}

fn is_complex_scalar_type(source: &wire::TypeProto) -> bool {
    use wire::type_proto::Kind;

    strip_staged_type(source)
        .is_some_and(|current| current.kind() == Kind::Scalar && current.name == "Complex")
}

fn is_top_level_quantum_type(source: &wire::TypeProto) -> bool {
    use wire::type_proto::Kind;

    strip_staged_type(source).is_some_and(|current| current.kind() == Kind::Quantum)
}

fn top_level_quantum_product_arity(source: &wire::TypeProto) -> Option<usize> {
    use wire::type_proto::Kind;

    let quantum = strip_staged_type(source)?;
    if quantum.kind() != Kind::Quantum {
        return None;
    }
    let [payload] = quantum.arguments.as_slice() else {
        return None;
    };
    let product = strip_staged_type(payload)?;
    (product.kind() == Kind::Product).then_some(product.arguments.len())
}

fn product_of_quantum_arity(source: &wire::TypeProto) -> Option<usize> {
    use wire::type_proto::Kind;

    let product = strip_staged_type(source)?;
    (product.kind() == Kind::Product && product.arguments.iter().all(is_top_level_quantum_type))
        .then_some(product.arguments.len())
}

fn strip_staged_type(source: &wire::TypeProto) -> Option<&wire::TypeProto> {
    use wire::type_proto::Kind;

    let mut current = source;
    while current.kind() == Kind::Staged {
        let [inner] = current.arguments.as_slice() else {
            return None;
        };
        current = inner;
    }
    Some(current)
}

fn fixed_uint_width(source: &wire::TypeProto) -> Option<u64> {
    use wire::dimension_proto::Value;
    use wire::type_proto::Kind;

    let current = strip_staged_type(source)?;
    if current.kind() != Kind::Array || current.name != "UInt" {
        return None;
    }
    let [dimension] = current.dimensions.as_slice() else {
        return None;
    };
    match dimension.value.as_ref()? {
        Value::Fixed(width) if *width > 0 => Some(*width),
        Value::Fixed(_) | Value::Symbol(_) => None,
    }
}

fn aggregate_value_at(
    values: &[CircuitValue],
    index: i64,
    label: &str,
) -> Result<CircuitValue, StaticCircuitError> {
    let normalized =
        normalize_aggregate_index(values.len(), &BigInt::from(index)).ok_or_else(|| {
            StaticCircuitError::InvalidSelector(format!(
                "{label} {index} is outside extent {}",
                values.len()
            ))
        })?;
    values
        .get(normalized)
        .cloned()
        .ok_or(StaticCircuitError::Overflow)
}

fn dynamic_if_result_error() -> StaticCircuitError {
    StaticCircuitError::Unsupported(
        "dynamic qcore.if branches return incompatible values".to_owned(),
    )
}

fn plain_parameter_bindings(scalars: &[CircuitScalarNode]) -> bool {
    scalars.iter().all(|node| match node {
        CircuitScalarNode::Bool(_)
        | CircuitScalarNode::Int(_)
        | CircuitScalarNode::RealBits(_)
        | CircuitScalarNode::Measurement(_)
        | CircuitScalarNode::Parameter {
            scalar_type: CircuitScalarType::Real,
            ..
        } => true,
        // Every parameter-dependent expression has a first operation consuming
        // a parameter leaf. Measurement-only result expressions remain valid.
        CircuitScalarNode::Apply { operands, .. } => operands.iter().all(|operand| {
            !matches!(
                scalars[operand.index() as usize],
                CircuitScalarNode::Parameter { .. }
            )
        }),
        CircuitScalarNode::Parameter { .. }
        | CircuitScalarNode::Indexed { .. }
        | CircuitScalarNode::CurrentShot
        | CircuitScalarNode::HiddenBinding(_)
        | CircuitScalarNode::LoopIndex(_)
        | CircuitScalarNode::CallValue { .. } => false,
    })
}

fn circuit_scalar_type_from_name(name: &str) -> Option<CircuitScalarType> {
    match name {
        "Bit" | "Bool" => Some(CircuitScalarType::Bool),
        "Int" => Some(CircuitScalarType::Int),
        "Real" => Some(CircuitScalarType::Real),
        _ => None,
    }
}

enum ParameterType<'a> {
    Scalar(CircuitScalarType),
    Complex,
    Array(u64),
    Product(usize),
    Record(&'a [(String, TypeId)]),
}

impl<'a> ParameterType<'a> {
    fn of(types: &'a TypeArena, type_id: TypeId) -> Result<Option<Self>, StaticCircuitError> {
        let dimension = match types.get(types.strip_stage(type_id)) {
            Some(SemanticType::Array { shape, .. }) => shape.first(),
            Some(SemanticType::Word { width, .. }) => Some(width),
            Some(SemanticType::Product(elements)) => {
                return Ok(Some(Self::Product(elements.len())));
            }
            Some(SemanticType::Record { fields, .. }) => return Ok(Some(Self::Record(fields))),
            Some(SemanticType::Scalar(ScalarType::Complex)) => return Ok(Some(Self::Complex)),
            Some(SemanticType::Scalar(scalar)) => {
                return Ok(circuit_scalar_type_from_name(scalar.as_str()).map(Self::Scalar));
            }
            _ => return Ok(None),
        };
        if let Some(Dimension::Fixed(extent)) = dimension {
            Ok(Some(Self::Array(*extent)))
        } else {
            Err(StaticCircuitError::Unsupported(
                "aggregate circuit parameters require fixed shapes".to_owned(),
            ))
        }
    }

    fn array_extent(types: &'a TypeArena, type_id: TypeId) -> Option<u64> {
        match Self::of(types, type_id).ok()? {
            Some(Self::Array(extent)) => Some(extent),
            _ => None,
        }
    }
}

fn display_type(source: &wire::TypeProto) -> String {
    let current = strip_staged_type(source).unwrap_or(source);
    if current.name.is_empty() {
        format!("{:?}", current.kind())
    } else {
        current.name.clone()
    }
}

fn attribute<'a>(
    operation: &'a wire::OperationProto,
    name: &str,
) -> Option<&'a wire::LiteralProto> {
    operation
        .attributes
        .iter()
        .find(|attribute| attribute.name == name)
        .and_then(|attribute| attribute.value.as_ref())
}

fn circuit_scalar_attributes(
    operation: &wire::OperationProto,
) -> Result<Box<[CircuitScalarAttribute]>, StaticCircuitError> {
    use wire::literal_proto::Value;

    operation
        .attributes
        .iter()
        .map(|attribute| {
            let literal = attribute.value.as_ref().ok_or_else(|| {
                StaticCircuitError::Missing(format!(
                    "scalar attribute {:?} on {:?}",
                    attribute.name, operation.opcode
                ))
            })?;
            let value = match literal.value.as_ref() {
                Some(Value::IntValue(value)) => CircuitScalarAttributeValue::Int(*value),
                Some(Value::StringValue(value)) => {
                    CircuitScalarAttributeValue::String(value.clone())
                }
                Some(Value::TupleValue(sequence)) => {
                    let values = sequence
                        .values
                        .iter()
                        .map(|literal| match literal.value.as_ref() {
                            Some(Value::StringValue(value)) => Ok(value.clone()),
                            _ => Err(StaticCircuitError::Unsupported(format!(
                                "non-string tuple scalar attribute {:?} on {:?}",
                                attribute.name, operation.opcode
                            ))),
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    CircuitScalarAttributeValue::Strings(values.into_boxed_slice())
                }
                _ => {
                    return Err(StaticCircuitError::Unsupported(format!(
                        "scalar attribute literal {:?} on {:?}",
                        attribute.name, operation.opcode
                    )));
                }
            };
            Ok(CircuitScalarAttribute {
                name: attribute.name.clone(),
                value,
            })
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Vec::into_boxed_slice)
}

fn string_attribute<'a>(operation: &'a wire::OperationProto, name: &str) -> Option<&'a str> {
    use wire::literal_proto::Value;

    match attribute(operation, name)?.value.as_ref()? {
        Value::StringValue(value) => Some(value),
        _ => None,
    }
}

fn bool_attribute(operation: &wire::OperationProto, name: &str) -> Option<bool> {
    use wire::literal_proto::Value;

    match attribute(operation, name)?.value.as_ref()? {
        Value::BoolValue(value) => Some(*value),
        _ => None,
    }
}

fn int_attribute(operation: &wire::OperationProto, name: &str) -> Option<i64> {
    use wire::literal_proto::Value;

    match attribute(operation, name)?.value.as_ref()? {
        Value::IntValue(value) => Some(*value),
        _ => None,
    }
}

fn string_tuple_attribute<'a>(
    operation: &'a wire::OperationProto,
    name: &str,
) -> Option<Vec<&'a str>> {
    use wire::literal_proto::Value;

    let Value::TupleValue(sequence) = attribute(operation, name)?.value.as_ref()? else {
        return None;
    };
    sequence
        .values
        .iter()
        .map(|value| match value.value.as_ref()? {
            Value::StringValue(value) => Some(value.as_str()),
            _ => None,
        })
        .collect()
}

/// Independent scalar arena retained for native numeric launch evaluation.
pub(crate) type CircuitScalarEvaluatorPlan = StaticCircuit;

struct ShotTemplateLifter {
    arenas: Vec<CircuitScalarEvaluatorPlan>,
    slots: Vec<super::shot_template::ShotBindingSlot>,
    roots: HashMap<(usize, CircuitScalarId), u32>,
    definitions: HashMap<usize, CircuitDefinition>,
}
impl ShotTemplateLifter {
    // Numeric launch plans retain only slots and checks. Structured circuit-local
    // nodes remain in their original arenas for device emission and result plans.
    fn compact_arenas(&mut self) -> Result<(), StaticCircuitError> {
        let mut arena_slots = vec![Vec::new(); self.arenas.len()];
        for (index, slot) in self.slots.iter().enumerate() {
            arena_slots[slot.arena].push(index);
        }
        for (arena, slots) in self.arenas.iter_mut().zip(arena_slots) {
            let mut roots = match arena.result_value.take() {
                Some(StaticCircuitValue::Aggregate(checks)) => checks.into_vec(),
                Some(StaticCircuitValue::Unit) => Vec::new(),
                _ => {
                    return Err(StaticCircuitError::Missing(
                        "shot template launch checks".into(),
                    ));
                }
            };
            let check_count = roots.len();
            roots.extend(
                slots
                    .iter()
                    .map(|index| StaticCircuitValue::Scalar(self.slots[*index].root)),
            );
            let mut result = StaticCircuitValue::Aggregate(roots.into_boxed_slice());
            arena.scalars = compact_retained_result_scalars(&mut result, &arena.scalars)?;
            let StaticCircuitValue::Aggregate(roots) = result else {
                unreachable!("scalar compaction preserves result structure");
            };
            let mut checks = roots.into_vec();
            for (index, root) in slots.into_iter().zip(checks.drain(check_count..)) {
                let StaticCircuitValue::Scalar(root) = root else {
                    unreachable!("slot compaction preserves scalar roots");
                };
                self.slots[index].root = root;
            }
            arena.result_value = Some(StaticCircuitValue::Aggregate(checks.into_boxed_slice()));
        }
        Ok(())
    }

    fn arena(&mut self, scalars: &[CircuitScalarNode], measurement_count: u64) -> usize {
        let id = self.arenas.len();
        self.arenas.push(StaticCircuit::from_result_plan(
            measurement_count,
            scalars.into(),
            StaticCircuitValue::Unit,
        ));
        id
    }
    fn instructions(
        &mut self,
        instructions: &mut [StaticInstruction],
        scalars: &mut Vec<CircuitScalarNode>,
        arena: usize,
    ) -> Result<(), StaticCircuitError> {
        for instruction in instructions {
            if instruction
                .parameters
                .iter()
                .any(|parameter| matches!(parameter, CircuitParameter::Definition(_)))
            {
                instruction.parameters = instruction
                    .parameters
                    .iter()
                    .filter(|parameter| !matches!(parameter, CircuitParameter::Scalar(_)))
                    .cloned()
                    .collect::<Vec<_>>()
                    .into_boxed_slice();
            }

            if instruction
                .condition
                .is_some_and(|condition| scalar_depends_on_current_shot(condition, scalars))
            {
                return Err(StaticCircuitError::Unsupported(
                    "logical index changes circuit control topology".into(),
                ));
            }
            for parameter in &mut instruction.parameters {
                match parameter {
                    CircuitParameter::Scalar(root)
                        if scalar_depends_on_current_shot(*root, scalars) =>
                    {
                        if scalars[root.index() as usize].scalar_type() != CircuitScalarType::Real
                            || scalar_depends_on_measurement(*root, scalars)
                            || scalar_depends_on_loop_index(*root, scalars)
                        {
                            return Err(StaticCircuitError::Unsupported(
                                "logical-index numeric argument is not host evaluable".into(),
                            ));
                        }
                        let slot = if let Some(slot) = self.roots.get(&(arena, *root)) {
                            *slot
                        } else {
                            let slot = u32::try_from(self.slots.len())
                                .map_err(|_| StaticCircuitError::Overflow)?;
                            self.slots
                                .push(super::shot_template::ShotBindingSlot { arena, root: *root });
                            self.roots.insert((arena, *root), slot);
                            slot
                        };
                        let id = CircuitScalarId(
                            u32::try_from(scalars.len())
                                .map_err(|_| StaticCircuitError::Overflow)?,
                        );
                        scalars.push(CircuitScalarNode::HiddenBinding(slot));
                        *root = id;
                    }
                    CircuitParameter::Definition(owner) => {
                        if let Some(transformed) = self.definitions.get(&owner.identity()) {
                            *owner = transformed.clone();
                            continue;
                        }
                        if owner.scalars().is_empty() {
                            continue;
                        }
                        let Some(body) = owner.retained_body() else {
                            continue;
                        };
                        let identity = owner.identity();
                        let mut body = body.to_vec();
                        let mut local_scalars = owner.scalars().to_vec();
                        let local_arena = self.arena(&local_scalars, 0);
                        self.instructions(&mut body, &mut local_scalars, local_arena)?;
                        let transformed = CircuitDefinition::body(
                            owner.width(),
                            body,
                            local_scalars.into_boxed_slice(),
                        );
                        self.definitions.insert(identity, transformed.clone());
                        *owner = transformed;
                    }
                    _ => {}
                }
            }
            for region in &mut instruction.regions {
                self.instructions(&mut region.instructions, scalars, arena)?;
            }
        }
        Ok(())
    }
}

pub(crate) fn lift_shot_circuit(
    mut circuit: StaticCircuit,
) -> Result<
    (
        StaticCircuit,
        Vec<CircuitScalarEvaluatorPlan>,
        Vec<super::shot_template::ShotBindingSlot>,
    ),
    StaticCircuitError,
> {
    let mut lifter = ShotTemplateLifter {
        arenas: Vec::new(),
        slots: Vec::new(),
        roots: HashMap::new(),
        definitions: HashMap::new(),
    };
    let mut scalars = circuit.scalars.to_vec();
    let arena = lifter.arena(&scalars, circuit.measurement_count);
    lifter.arenas[arena].result_value = Some(StaticCircuitValue::Aggregate(
        circuit
            .scalar_checks
            .iter()
            .filter(|check| {
                !scalar_depends_on_measurement(check.root, &scalars)
                    && !scalar_depends_on_loop_index(check.root, &scalars)
            })
            .map(|check| StaticCircuitValue::Scalar(check.root))
            .collect::<Vec<_>>()
            .into_boxed_slice(),
    ));
    lifter.instructions(&mut circuit.instructions, &mut scalars, arena)?;
    lifter.compact_arenas()?;
    circuit.scalars = scalars.into_boxed_slice();
    Ok((circuit, lifter.arenas, lifter.slots))
}

pub(crate) fn indexed_result_postprocessing(
    circuit: &StaticCircuit,
) -> Result<Vec<u8>, crate::ResultPostprocessingError> {
    let mut result = circuit.clone();
    result.result_measurements = Box::new([]);
    crate::encode_result_postprocessing(&result)?.ok_or_else(|| {
        crate::ResultPostprocessingError::InvalidPlan(
            "indexed result requires runtime-local call state".into(),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shot_arenas_remap_independent_slots_and_preserve_host_checks() {
        let mut lifter = ShotTemplateLifter {
            arenas: Vec::new(),
            slots: Vec::new(),
            roots: HashMap::new(),
            definitions: HashMap::new(),
        };
        for value in [0.25f64, 0.75] {
            let arena = lifter.arena(
                &[
                    CircuitScalarNode::LoopIndex(0),
                    CircuitScalarNode::CurrentShot,
                    CircuitScalarNode::RealBits(value.to_bits()),
                    CircuitScalarNode::Indexed {
                        index: CircuitScalarId(1),
                        elements: vec![CircuitScalarId(2)].into_boxed_slice(),
                        scalar_type: CircuitScalarType::Real,
                    },
                ],
                0,
            );
            lifter.arenas[arena].result_value = Some(StaticCircuitValue::Aggregate(
                vec![StaticCircuitValue::Scalar(CircuitScalarId(1))].into_boxed_slice(),
            ));
            lifter
                .slots
                .push(super::super::shot_template::ShotBindingSlot {
                    arena,
                    root: CircuitScalarId(3),
                });
        }
        lifter.compact_arenas().expect("reachable launch roots");
        for (arena, value) in lifter.arenas.iter().zip([0.25f64, 0.75]) {
            assert_eq!(arena.scalars().len(), 3);
            assert!(matches!(arena.scalars()[0], CircuitScalarNode::CurrentShot));
            assert!(
                matches!(arena.scalars()[1], CircuitScalarNode::RealBits(bits) if bits == value.to_bits())
            );
            assert!(
                matches!(arena.runtime_result_value(), Some(StaticCircuitValue::Aggregate(checks)) if matches!(checks.as_ref(), [StaticCircuitValue::Scalar(CircuitScalarId(0))]))
            );
        }
        assert_eq!(lifter.slots[0].arena, 0);
        assert_eq!(lifter.slots[1].arena, 1);
        assert!(
            lifter
                .slots
                .iter()
                .all(|slot| slot.root == CircuitScalarId(2))
        );
    }

    #[test]
    fn shot_arena_projection_rejects_missing_and_non_topological_dependencies() {
        for selector in [CircuitScalarId(1), CircuitScalarId(u32::MAX)] {
            let source = [
                CircuitScalarNode::Indexed {
                    index: selector,
                    elements: vec![CircuitScalarId(1)].into_boxed_slice(),
                    scalar_type: CircuitScalarType::Real,
                },
                CircuitScalarNode::CurrentShot,
            ];
            let mut result = StaticCircuitValue::Scalar(CircuitScalarId(0));
            assert!(compact_retained_result_scalars(&mut result, &source).is_err());
        }
    }

    #[test]
    fn direct_emission_selectors_share_bounds_and_alias_checks() {
        assert!(validate_circuit_selectors("quantum.cx", 2, &[0, 1]).is_ok());
        assert!(validate_circuit_selectors("quantum.x", usize::MAX, &[0]).is_ok());
        for selected in [&[-1][..], &[2], &[i64::MIN], &[i64::MAX], &[1, 1]] {
            assert!(matches!(
                validate_circuit_selectors("quantum.cx", 2, selected),
                Err(StaticCircuitError::InvalidSelector(_))
            ));
        }
    }

    #[test]
    fn retained_parameter_names_are_unique_in_scalar_arena_order() {
        let parameter = |name: &str, path| CircuitScalarNode::Parameter {
            name: name.to_owned(),
            path,
            scalar_type: CircuitScalarType::Real,
        };
        let circuit = StaticCircuit::test_new(
            0,
            0,
            vec![],
            vec![
                parameter("theta", Box::new([])),
                CircuitScalarNode::RealBits(0),
                parameter(
                    "values",
                    vec![CircuitParameterPath::Index(0)].into_boxed_slice(),
                ),
                parameter(
                    "theta",
                    vec![CircuitParameterPath::Index(1)].into_boxed_slice(),
                ),
            ],
            vec![],
        );

        assert_eq!(circuit.retained_parameter_names(), vec!["theta", "values"]);
    }

    #[test]
    fn dispatch_predicate_parameter_names_are_unique_in_scalar_arena_order() {
        let parameter = |name: &str, path| CircuitScalarNode::Parameter {
            name: name.to_owned(),
            path,
            scalar_type: CircuitScalarType::Int,
        };
        let predicate = CircuitDispatchPredicate::from_parts(
            CircuitScalarId::from_index(3),
            vec![
                parameter(
                    "values",
                    vec![CircuitParameterPath::Index(1)].into_boxed_slice(),
                ),
                CircuitScalarNode::Int(0.into()),
                parameter(
                    "values",
                    vec![CircuitParameterPath::Index(0)].into_boxed_slice(),
                ),
                CircuitScalarNode::Bool(true),
            ]
            .into_boxed_slice(),
        );

        assert_eq!(predicate.parameter_names(), vec!["values"]);
    }

    #[test]
    fn operation_count_includes_nested_structured_blocks() {
        let leaf = StaticInstruction::test_new("x", vec![0], vec![], vec![], None, vec![]);
        let branch = StaticBlock::test_new(vec![leaf]);
        let structured = StaticInstruction::test_new(
            "if",
            vec![],
            vec![],
            vec![],
            None,
            vec![branch, StaticBlock::test_new(vec![])],
        );
        let circuit = StaticCircuit::test_new(1, 0, vec![structured], vec![], vec![]);

        assert_eq!(circuit.operation_count(), 2);
    }
}
