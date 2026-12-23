//! Scalar interning, classical projection and scalar dependency traversal.
//!
//! The parent owns the lowerer state, dispatch and projection limits.

use num_traits::ToPrimitive;
use prost::Message;

use std::collections::HashSet;

use super::super::shot_execution::CircuitScalarCheck;
use crate::contracts::requires_launch_scalar_evaluation;
use crate::numeric_values::NumericEvaluationError;
use crate::static_values::{StaticScalar, StaticValue, normalize_aggregate_index};
use crate::types::TypeId;
use crate::{static_values, wire};
use num_bigint::BigInt;
use std::collections::HashMap;

use super::{
    CircuitDispatchPredicate, CircuitParameter, CircuitParameterPath, CircuitScalarId,
    CircuitScalarNode, CircuitScalarType, CircuitValue, LaunchScalarKey,
    MAX_STATIC_CIRCUIT_INSTRUCTIONS, ParameterType, StaticCircuitError, StaticCircuitValue,
    StaticInstruction, StaticLowerer, aggregate_value_at, circuit_scalar_attributes,
    circuit_scalar_type, circuit_scalar_type_for_value, display_type, int_attribute,
    string_attribute,
};

impl StaticLowerer<'_> {
    pub(super) fn literal_value(
        &mut self,
        literal: &wire::LiteralProto,
        type_spec: &wire::TypeProto,
    ) -> Result<CircuitValue, StaticCircuitError> {
        let value = static_values::typed_value_literal(literal, type_spec).ok_or_else(|| {
            StaticCircuitError::Unsupported("circuit literal/type relation".to_owned())
        })?;
        self.static_value_to_circuit(&value)
    }

    fn static_value_to_circuit(
        &mut self,
        value: &StaticValue,
    ) -> Result<CircuitValue, StaticCircuitError> {
        match value {
            StaticValue::Unit => Ok(CircuitValue::Unit),
            StaticValue::Scalar(value) => Ok(CircuitValue::Scalar(
                self.intern_literal(&static_values::to_literal(*value))?,
            )),
            StaticValue::Aggregate(values) => Ok(CircuitValue::Aggregate(
                values
                    .iter()
                    .map(|value| {
                        value
                            .as_ref()
                            .ok_or_else(|| {
                                StaticCircuitError::Missing(
                                    "complete circuit aggregate literal".to_owned(),
                                )
                            })
                            .and_then(|value| self.static_value_to_circuit(value))
                    })
                    .collect::<Result<Vec<_>, _>>()?
                    .into_boxed_slice(),
            )),
            StaticValue::Record(fields) => Ok(CircuitValue::Aggregate(
                fields
                    .iter()
                    .map(|(_, value)| {
                        value
                            .as_ref()
                            .ok_or_else(|| {
                                StaticCircuitError::Missing(
                                    "complete circuit record literal".to_owned(),
                                )
                            })
                            .and_then(|value| self.static_value_to_circuit(value))
                    })
                    .collect::<Result<Vec<_>, _>>()?
                    .into_boxed_slice(),
            )),
            StaticValue::Mapping(_) => {
                let literal = static_values::value_to_literal(value).ok_or_else(|| {
                    StaticCircuitError::Missing("complete Hamiltonian literal".to_owned())
                })?;
                Ok(CircuitValue::Hamiltonian(
                    literal.encode_to_vec().into_boxed_slice(),
                ))
            }
            StaticValue::BigInt(_)
            | StaticValue::ComplexBits(_, _)
            | StaticValue::String(_)
            | StaticValue::Bytes(_) => Ok(CircuitValue::Portable(value.clone())),
        }
    }

    pub(super) fn parameter_value(
        &mut self,
        name: String,
        path: Box<[CircuitParameterPath]>,
        type_id: TypeId,
    ) -> Result<CircuitValue, StaticCircuitError> {
        let parameter_type = ParameterType::of(&self.parameter_types, type_id)?;
        let launch_value = self
            .launch_scalars
            .get(&LaunchScalarKey {
                name: name.clone(),
                path: path.clone(),
            })
            .cloned();
        match parameter_type {
            Some(ParameterType::Scalar(scalar_type)) => {
                let identifier = self.intern_scalar(CircuitScalarNode::Parameter {
                    name,
                    path,
                    scalar_type,
                })?;
                if let Some(value) = launch_value {
                    if circuit_scalar_type_for_value(&value) != Some(scalar_type) {
                        return Err(StaticCircuitError::Unsupported(
                            "launch binding scalar type disagrees with the entrypoint ABI"
                                .to_owned(),
                        ));
                    }
                    self.known_scalars.insert(identifier, value);
                }
                Ok(CircuitValue::Scalar(identifier))
            }
            Some(ParameterType::Complex) => {
                let value = launch_value.ok_or_else(|| {
                    StaticCircuitError::Unsupported(
                        "Complex circuit parameters require exact launch materialization"
                            .to_owned(),
                    )
                })?;
                if !matches!(value, StaticValue::ComplexBits(_, _)) {
                    return Err(StaticCircuitError::Unsupported(
                        "Complex launch value disagrees with the entrypoint ABI".to_owned(),
                    ));
                }
                self.static_value_to_circuit(&value)
            }
            Some(
                ParameterType::Array(_) | ParameterType::Product(_) | ParameterType::Record(_),
            ) => Ok(CircuitValue::Parameter {
                name,
                path,
                type_id,
            }),
            None => {
                let source = self
                    .parameter_types
                    .encode_wire_type(type_id)
                    .map_err(StaticCircuitError::Missing)?;
                Err(StaticCircuitError::Unsupported(format!(
                    "circuit parameter with type {:?}",
                    display_type(&source)
                )))
            }
        }
    }

    pub(super) fn intern_scalar(
        &mut self,
        node: CircuitScalarNode,
    ) -> Result<CircuitScalarId, StaticCircuitError> {
        if let Some(identifier) = self.scalar_ids.get(&node) {
            return Ok(*identifier);
        }
        let index = u32::try_from(self.scalars.len()).map_err(|_| StaticCircuitError::Overflow)?;
        let identifier = CircuitScalarId(index);
        self.scalars.push(node.clone());
        self.scalar_ids.insert(node, identifier);
        Ok(identifier)
    }

    fn intern_literal(
        &mut self,
        literal: &wire::LiteralProto,
    ) -> Result<CircuitScalarId, StaticCircuitError> {
        use wire::literal_proto::Value;

        let node = match literal.value.as_ref() {
            Some(Value::BoolValue(value)) => CircuitScalarNode::Bool(*value),
            Some(Value::IntValue(value)) => CircuitScalarNode::Int(*value),
            Some(Value::RealValue(value)) => CircuitScalarNode::RealBits(value.to_bits()),
            _ => {
                return Err(StaticCircuitError::Unsupported(
                    "non-scalar circuit literal".to_owned(),
                ));
            }
        };
        let value = match &node {
            CircuitScalarNode::Bool(value) => StaticScalar::Bool(*value),
            CircuitScalarNode::Int(value) => StaticScalar::Int(*value),
            CircuitScalarNode::RealBits(value) => StaticScalar::RealBits(*value),
            _ => unreachable!("literal nodes are closed scalar values"),
        };
        let identifier = self.intern_scalar(node)?;
        self.known_scalars
            .insert(identifier, StaticValue::Scalar(value));
        Ok(identifier)
    }

    pub(super) fn scalar_node(&self, identifier: CircuitScalarId) -> Option<&CircuitScalarNode> {
        self.scalars.get(usize::try_from(identifier.0).ok()?)
    }

    pub(super) fn static_value(&self, value: &CircuitValue) -> Option<StaticValue> {
        let identifier = match value {
            CircuitValue::Portable(value) => return Some(value.clone()),
            CircuitValue::Hamiltonian(payload) => {
                let literal = wire::LiteralProto::decode(payload.as_ref()).ok()?;
                return static_values::value_literal(&literal);
            }
            CircuitValue::Aggregate(values) => {
                return Some(StaticValue::Aggregate(
                    values
                        .iter()
                        .map(|value| self.static_value(value).map(Some))
                        .collect::<Option<Vec<_>>>()?
                        .into(),
                ));
            }
            CircuitValue::Scalar(identifier) => identifier,
            _ => return None,
        };
        if let Some(value) = self.known_scalars.get(identifier) {
            return Some(value.clone());
        }
        match self.scalar_node(*identifier)? {
            CircuitScalarNode::Bool(value) => Some(StaticValue::Scalar(StaticScalar::Bool(*value))),
            CircuitScalarNode::Int(value) => Some(StaticValue::Scalar(StaticScalar::Int(*value))),
            CircuitScalarNode::RealBits(value) => {
                Some(StaticValue::Scalar(StaticScalar::RealBits(*value)))
            }
            CircuitScalarNode::CurrentShot
            | CircuitScalarNode::HiddenBinding(_)
            | CircuitScalarNode::Indexed { .. }
            | CircuitScalarNode::LoopIndex(_)
            | CircuitScalarNode::Measurement(_)
            | CircuitScalarNode::CallValue { .. }
            | CircuitScalarNode::Parameter { .. }
            | CircuitScalarNode::Apply { .. } => None,
        }
    }

    pub(super) fn static_int(&self, value: &CircuitValue) -> Option<i64> {
        match self.static_value(value)? {
            StaticValue::Scalar(StaticScalar::Int(value)) => Some(value),
            StaticValue::BigInt(value) => BigInt::from_signed_bytes_be(&value).to_i64(),
            _ => None,
        }
    }

    pub(super) fn literal_bits(&self, value: &CircuitValue) -> Option<Vec<bool>> {
        match value {
            CircuitValue::Scalar(_) => match self.static_value(value)? {
                StaticValue::Scalar(StaticScalar::Bool(value)) => Some(vec![value]),
                StaticValue::Scalar(StaticScalar::Int(value @ (0 | 1))) => Some(vec![value == 1]),
                _ => None,
            },
            CircuitValue::Aggregate(values) => values
                .iter()
                .map(|value| match self.static_value(value)? {
                    StaticValue::Scalar(StaticScalar::Bool(value)) => Some(value),
                    StaticValue::Scalar(StaticScalar::Int(value @ (0 | 1))) => Some(value == 1),
                    _ => None,
                })
                .collect(),
            CircuitValue::Parameter {
                name,
                path,
                type_id,
            } => (0..ParameterType::array_extent(&self.parameter_types, *type_id)?)
                .map(|index| {
                    let mut component_path = Vec::with_capacity(path.len() + 1);
                    component_path.extend_from_slice(path);
                    component_path.push(CircuitParameterPath::Index(index));
                    match self.launch_scalars.get(&LaunchScalarKey {
                        name: name.clone(),
                        path: component_path.into_boxed_slice(),
                    })? {
                        StaticValue::Scalar(StaticScalar::Bool(value)) => Some(*value),
                        StaticValue::Scalar(StaticScalar::Int(value @ (0 | 1))) => {
                            Some(*value == 1)
                        }
                        _ => None,
                    }
                })
                .collect(),
            _ => None,
        }
    }

    pub(super) fn host_dispatch_decision(
        &mut self,
        condition: CircuitScalarId,
    ) -> Result<bool, StaticCircuitError> {
        let predicate = compact_dispatch_predicate(condition, &self.scalars)?;
        let predicate_position = self
            .dispatch_predicates
            .iter()
            .position(|known| known == &predicate);
        let decision = if let Some(position) = predicate_position {
            self.host_decisions.get(position).copied()
        } else {
            let position = self.dispatch_predicates.len();
            let decision = self.host_decisions.get(position).copied();
            self.dispatch_predicates.push(predicate.clone());
            decision
        };
        decision.ok_or(StaticCircuitError::HostDispatch(predicate))
    }

    pub(super) fn prepare_bits(
        &mut self,
        value: &CircuitValue,
    ) -> Result<Vec<bool>, StaticCircuitError> {
        if let Some(bits) = self.literal_bits(value) {
            return Ok(bits);
        }
        let CircuitValue::Parameter {
            name,
            path,
            type_id,
        } = value
        else {
            return Err(StaticCircuitError::Unsupported(
                "non-static quantum.prepare data".to_owned(),
            ));
        };
        let name = name.clone();
        let path = path.clone();
        let width =
            ParameterType::array_extent(&self.parameter_types, *type_id).ok_or_else(|| {
                StaticCircuitError::Unsupported("non-static quantum.prepare data".to_owned())
            })?;
        (0..width)
            .map(|index| {
                let mut component_path = Vec::with_capacity(path.len() + 1);
                component_path.extend_from_slice(&path);
                component_path.push(CircuitParameterPath::Index(index));
                let condition = self.intern_scalar(CircuitScalarNode::Parameter {
                    name: name.clone(),
                    path: component_path.into_boxed_slice(),
                    scalar_type: CircuitScalarType::Bool,
                })?;
                self.host_dispatch_decision(condition)
            })
            .collect()
    }

    pub(super) fn select_scalar(
        &mut self,
        condition: CircuitScalarId,
        when_true: CircuitScalarId,
        when_false: CircuitScalarId,
    ) -> Result<CircuitScalarId, StaticCircuitError> {
        let value = self.merge_dynamic_if_value(
            condition,
            &CircuitValue::Scalar(when_true),
            &CircuitValue::Scalar(when_false),
        )?;
        Self::scalar_value_identifier(&value, "loop predicate")
    }

    fn charge_aggregate_projection(&mut self, items: usize) -> Result<(), StaticCircuitError> {
        self.aggregate_projection_work = self
            .aggregate_projection_work
            .checked_add(items)
            .ok_or(StaticCircuitError::Overflow)?;
        if self.aggregate_projection_work > MAX_STATIC_CIRCUIT_INSTRUCTIONS {
            return Err(StaticCircuitError::Unsupported(
                "aggregate projection exceeds its total work budget".to_owned(),
            ));
        }
        Ok(())
    }

    pub(super) fn collection_extent(
        &self,
        source: &CircuitValue,
    ) -> Result<usize, StaticCircuitError> {
        match source {
            CircuitValue::Aggregate(values) => Ok(values.len()),
            CircuitValue::Parameter { type_id, .. }
                if let Some(extent) =
                    ParameterType::array_extent(&self.parameter_types, *type_id) =>
            {
                usize::try_from(extent).map_err(|_| StaticCircuitError::Overflow)
            }
            _ => Err(StaticCircuitError::Unsupported(
                "classical collection projection".to_owned(),
            )),
        }
    }

    fn collection_element(
        &mut self,
        source: &CircuitValue,
        index: usize,
    ) -> Result<CircuitValue, StaticCircuitError> {
        match source {
            CircuitValue::Aggregate(values) => values
                .get(index)
                .cloned()
                .ok_or(StaticCircuitError::Overflow),
            CircuitValue::Parameter {
                name,
                path,
                type_id,
            } => self.project_parameter(name, path, *type_id, index),
            _ => Err(StaticCircuitError::Unsupported(
                "classical collection projection".to_owned(),
            )),
        }
    }

    pub(super) fn emit_classical_slice(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        use crate::core::slice_shape::{SliceBound, operation_bounds};
        let source = operands
            .first()
            .ok_or_else(|| StaticCircuitError::Missing("slice source".to_owned()))?;
        let descriptors = operation_bounds(operation).map_err(StaticCircuitError::Missing)?;
        let mut supplied = operands.iter().skip(1);
        let mut bounds = Vec::new();
        for descriptor in descriptors {
            if descriptor == SliceBound::Omitted {
                bounds.push(None);
            } else {
                let value = supplied
                    .next()
                    .and_then(|v| self.static_int(v))
                    .ok_or(StaticCircuitError::DynamicClassicalAggregateIndex)?;
                bounds.push(Some(BigInt::from(value)));
            }
        }
        let positions = static_values::normalize_aggregate_slice(
            self.collection_extent(source)?,
            bounds[0].as_ref(),
            bounds[1].as_ref(),
            bounds[2].as_ref(),
        )
        .map_err(|e| StaticCircuitError::Unsupported(e.to_string()))?;
        self.charge_aggregate_projection(positions.len())?;
        let values = positions
            .iter()
            .map(|i| self.collection_element(source, *i))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(vec![CircuitValue::Aggregate(values.into_boxed_slice())])
    }

    pub(super) fn emit_classical_update(
        &mut self,
        operands: &[CircuitValue],
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        let [source, index, replacement] = operands else {
            return Err(StaticCircuitError::Missing("update operands".to_owned()));
        };
        let extent = self.collection_extent(source)?;
        if extent > static_values::MAX_AGGREGATE_SLICE_ITEMS {
            return Err(StaticCircuitError::Unsupported(
                "aggregate update exceeds its item budget".to_owned(),
            ));
        }
        let index = self
            .static_int(index)
            .ok_or(StaticCircuitError::DynamicClassicalAggregateIndex)?;
        let position =
            normalize_aggregate_index(extent, &BigInt::from(index)).ok_or_else(|| {
                StaticCircuitError::InvalidSelector(
                    "aggregate update index is out of bounds".to_owned(),
                )
            })?;
        self.charge_aggregate_projection(extent)?;
        let mut values = Vec::with_capacity(extent);
        for i in 0..extent {
            values.push(if i == position {
                replacement.clone()
            } else {
                self.collection_element(source, i)?
            });
        }
        Ok(vec![CircuitValue::Aggregate(values.into_boxed_slice())])
    }

    pub(super) fn emit_parameter_index(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        let [parameter, selector] = operands else {
            return Err(StaticCircuitError::Missing(
                "classical.index operand ABI".to_owned(),
            ));
        };
        let Some(index) = self.static_int(selector) else {
            let index = Self::scalar_value_identifier(selector, "classical.index")?;
            if !scalar_depends_on_current_shot(index, &self.scalars) {
                return Err(StaticCircuitError::DynamicClassicalAggregateIndex);
            }
            let extent = self.collection_extent(parameter)?;
            self.charge_aggregate_projection(extent)?;
            let mut elements = Vec::with_capacity(extent);
            for position in 0..extent {
                let element = self.collection_element(parameter, position)?;
                elements.push(Self::scalar_value_identifier(
                    &element,
                    "indexed scalar element",
                )?);
            }
            let scalar_type = operation
                .results
                .first()
                .and_then(|result| result.r#type.as_ref())
                .and_then(circuit_scalar_type)
                .ok_or_else(|| {
                    StaticCircuitError::Unsupported("indexed aggregate result".into())
                })?;
            return Ok(vec![CircuitValue::Scalar(self.intern_scalar(
                CircuitScalarNode::Indexed {
                    index,
                    elements: elements.into_boxed_slice(),
                    scalar_type,
                },
            )?)]);
        };
        match parameter {
            CircuitValue::Aggregate(values) => {
                Ok(vec![aggregate_value_at(values, index, "classical.index")?])
            }
            CircuitValue::Parameter {
                name,
                path,
                type_id,
            } => {
                let position = self.parameter_position(*type_id, index)?;
                Ok(vec![
                    self.project_parameter(name, path, *type_id, position)?,
                ])
            }
            _ => self.emit_symbolic_classical(operation, operands),
        }
    }

    pub(super) fn emit_parameter_project(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        let [source] = operands else {
            return Err(StaticCircuitError::Missing(
                "classical.project operand ABI".to_owned(),
            ));
        };
        let position = int_attribute(operation, "position").ok_or_else(|| {
            StaticCircuitError::Missing("parameter projection position".to_owned())
        })?;
        match source {
            CircuitValue::Aggregate(values) => Ok(vec![aggregate_value_at(
                values,
                position,
                "classical.project",
            )?]),
            CircuitValue::Parameter {
                name,
                path,
                type_id,
            } => {
                let position = self.parameter_position(*type_id, position)?;
                Ok(vec![
                    self.project_parameter(name, path, *type_id, position)?,
                ])
            }
            _ => self.emit_symbolic_classical(operation, operands),
        }
    }

    fn project_parameter(
        &mut self,
        name: &str,
        path: &[CircuitParameterPath],
        type_id: TypeId,
        position: usize,
    ) -> Result<CircuitValue, StaticCircuitError> {
        let types = &mut self.parameter_types;
        let (component, element) = match ParameterType::of(types, type_id)? {
            Some(ParameterType::Array(_)) => (
                CircuitParameterPath::Index(position as u64),
                types.sequence_element(type_id),
            ),
            Some(ParameterType::Product(_)) => (
                CircuitParameterPath::Index(position as u64),
                types.aggregate_element_at(type_id, position),
            ),
            Some(ParameterType::Record(fields)) => {
                let (field, _) = fields
                    .get(position)
                    .ok_or_else(|| StaticCircuitError::Missing("record field name".to_owned()))?;
                (
                    CircuitParameterPath::Field(field.clone()),
                    types.aggregate_element_at(type_id, position),
                )
            }
            _ => {
                return Err(StaticCircuitError::Missing(
                    "aggregate parameter type".to_owned(),
                ));
            }
        };
        let element = element
            .map_err(StaticCircuitError::Missing)?
            .ok_or_else(|| StaticCircuitError::Missing("projected parameter element".to_owned()))?;
        let mut projected_path = Vec::with_capacity(path.len() + 1);
        projected_path.extend_from_slice(path);
        projected_path.push(component);
        self.parameter_value(name.to_owned(), projected_path.into_boxed_slice(), element)
    }

    pub(super) fn emit_symbolic_classical(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        let opcode = operation.opcode.as_str();
        let scalar_environment = operation
            .operands
            .iter()
            .zip(operands)
            .map(|(operand, value)| (*operand, self.static_value(value)))
            .collect::<HashMap<_, _>>();
        let static_result = self.evaluate_static_classical(operation, &scalar_environment)?;
        if let Some(value) = static_result.as_ref().and_then(StaticValue::scalar) {
            let node = match value {
                StaticScalar::Bool(value) => CircuitScalarNode::Bool(value),
                StaticScalar::Int(value) => CircuitScalarNode::Int(value),
                StaticScalar::RealBits(value) => CircuitScalarNode::RealBits(value),
            };
            return Ok(vec![CircuitValue::Scalar(self.intern_scalar(node)?)]);
        }
        if requires_launch_scalar_evaluation(operation)
            && self.measurement_guards.is_empty()
            && operation
                .results
                .first()
                .and_then(|result| result.r#type.as_ref())
                .is_some_and(|result| {
                    result.kind() == wire::type_proto::Kind::Staged && result.name == "Param"
                })
        {
            let reason = if opcode == "classical.sqrt" {
                "sqrt operands for native domain validation"
            } else if string_attribute(operation, "target") == Some("Bit") {
                "integer preparation for native binary validation"
            } else {
                "Real cast operands for native numeric conversion"
            };
            return Err(StaticCircuitError::LaunchMaterialization(reason.to_owned()));
        }
        let result_type = operation
            .results
            .first()
            .and_then(|result| result.r#type.as_ref())
            .and_then(circuit_scalar_type);
        if result_type.is_none()
            && let Some(value) = &static_result
        {
            return Ok(vec![self.static_value_to_circuit(value)?]);
        }
        let scalar_operands = operands
            .iter()
            .map(|value| Self::scalar_value_identifier(value, opcode))
            .collect::<Result<Vec<_>, _>>();
        if scalar_operands.is_err()
            && let Some(value) = &static_result
        {
            return Ok(vec![self.static_value_to_circuit(value)?]);
        }
        let scalar_operands = scalar_operands?;
        let result_type = result_type.ok_or_else(|| {
            StaticCircuitError::Missing(format!("scalar result type for {opcode:?}"))
        })?;
        let identifier = self.intern_scalar(CircuitScalarNode::Apply {
            opcode: opcode.to_owned(),
            result_type,
            attributes: circuit_scalar_attributes(operation)?,
            operands: scalar_operands.into_boxed_slice(),
        })?;
        if let Some(value) = static_result {
            self.known_scalars.insert(identifier, value);
        }
        if result_type != CircuitScalarType::Bool
            || (opcode == "classical.cast" && string_attribute(operation, "target") == Some("Bit"))
            || matches!(opcode, "classical.index" | "classical.map_get")
        {
            let neutral = self.intern_scalar(match result_type {
                CircuitScalarType::Real => CircuitScalarNode::RealBits(0.0_f64.to_bits()),
                CircuitScalarType::Int => CircuitScalarNode::Int(0),
                CircuitScalarType::Bool => CircuitScalarNode::Bool(false),
            })?;
            let mut root = identifier;
            for (condition, when_true) in self.measurement_guards.clone().into_iter().rev() {
                root = if when_true {
                    self.select_scalar(condition, root, neutral)?
                } else {
                    self.select_scalar(condition, neutral, root)?
                };
            }
            self.scalar_checks.push(CircuitScalarCheck {
                instruction_index: self.instructions.len(),
                root,
            });
        }
        Ok(vec![CircuitValue::Scalar(identifier)])
    }

    fn evaluate_static_classical(
        &self,
        operation: &wire::OperationProto,
        environment: &HashMap<u64, Option<StaticValue>>,
    ) -> Result<Option<StaticValue>, StaticCircuitError> {
        // Successful concrete evaluation is safe even on an untaken path and
        // keeps dependent shapes static. Leave undefined or excessive evaluations
        // to the native lazy evaluator so their guards still control failure.
        if !self.measurement_guards.is_empty() {
            return Ok(static_values::evaluate_value(operation, environment));
        }
        if operation.opcode == "classical.map_get" || requires_launch_scalar_evaluation(operation) {
            static_values::evaluate_value_checked(operation, environment).map_err(|error| {
                let reason = match error {
                    NumericEvaluationError::Undefined(reason)
                    | NumericEvaluationError::Limit(reason) => reason,
                };
                StaticCircuitError::Unsupported(reason.to_owned())
            })
        } else {
            Ok(static_values::evaluate_value(operation, environment))
        }
    }

    pub(super) fn scalar_value_identifier(
        value: &CircuitValue,
        opcode: &str,
    ) -> Result<CircuitScalarId, StaticCircuitError> {
        match value {
            CircuitValue::Scalar(identifier) => Ok(*identifier),
            _ => Err(StaticCircuitError::Unsupported(format!(
                "non-scalar symbolic classical operation {opcode:?}"
            ))),
        }
    }

    pub(super) fn negate_scalar(
        &mut self,
        identifier: CircuitScalarId,
    ) -> Result<CircuitScalarId, StaticCircuitError> {
        let node = match self.scalar_node(identifier) {
            Some(node) if node.scalar_type() == CircuitScalarType::Real => {
                CircuitScalarNode::Apply {
                    opcode: "classical.neg".to_owned(),
                    result_type: CircuitScalarType::Real,
                    attributes: Box::new([]),
                    operands: vec![identifier].into_boxed_slice(),
                }
            }
            _ => {
                return Err(StaticCircuitError::Missing("real adjoint angle".to_owned()));
            }
        };
        self.intern_scalar(node)
    }
}

pub(super) fn scalar_identifier(value: &CircuitValue) -> Option<CircuitScalarId> {
    match value {
        CircuitValue::Scalar(identifier) => Some(*identifier),
        _ => None,
    }
}

pub(super) fn circuit_value_depends_on_parameter(
    value: &CircuitValue,
    scalars: &[CircuitScalarNode],
) -> bool {
    match value {
        CircuitValue::Scalar(identifier) => scalar_depends_on_parameter(*identifier, scalars),
        CircuitValue::Parameter { .. } => true,
        CircuitValue::Aggregate(values) => values
            .iter()
            .any(|value| circuit_value_depends_on_parameter(value, scalars)),
        CircuitValue::Hamiltonian(_)
        | CircuitValue::Portable(_)
        | CircuitValue::Wires(_)
        | CircuitValue::Unit => false,
    }
}

#[derive(Clone, Copy)]
enum ScalarDependency {
    CurrentShot,
    LoopIndex,
    Measurement,
    Parameter,
}

impl ScalarDependency {
    fn matches(self, node: &CircuitScalarNode) -> bool {
        matches!(
            (self, node),
            (Self::CurrentShot, CircuitScalarNode::CurrentShot)
                | (Self::LoopIndex, CircuitScalarNode::LoopIndex(_))
                | (
                    Self::Measurement,
                    CircuitScalarNode::Measurement(_) | CircuitScalarNode::CallValue { .. }
                )
                | (Self::Parameter, CircuitScalarNode::Parameter { .. })
        )
    }
}

fn scalar_depends_on(
    root: CircuitScalarId,
    scalars: &[CircuitScalarNode],
    dependency: ScalarDependency,
) -> bool {
    // Ordinary literal and parameter leaves do not allocate traversal state.
    match scalars.get(root.index() as usize) {
        Some(CircuitScalarNode::Apply { .. } | CircuitScalarNode::Indexed { .. }) => {}
        Some(node) => return dependency.matches(node),
        None => return false,
    }
    let mut pending = vec![root];
    let mut visited = HashSet::new();
    while let Some(identifier) = pending.pop() {
        match scalars.get(identifier.index() as usize) {
            Some(node @ (CircuitScalarNode::Apply { .. } | CircuitScalarNode::Indexed { .. })) => {
                if visited.insert(identifier) {
                    pending.extend(node.operands());
                }
            }
            Some(node) if dependency.matches(node) => return true,
            _ => {}
        }
    }
    false
}

pub(super) fn scalar_depends_on_loop_index(
    identifier: CircuitScalarId,
    scalars: &[CircuitScalarNode],
) -> bool {
    scalar_depends_on(identifier, scalars, ScalarDependency::LoopIndex)
}

pub(super) fn scalar_depends_on_measurement(
    identifier: CircuitScalarId,
    scalars: &[CircuitScalarNode],
) -> bool {
    scalar_depends_on(identifier, scalars, ScalarDependency::Measurement)
}

pub(super) fn scalar_depends_on_parameter(
    identifier: CircuitScalarId,
    scalars: &[CircuitScalarNode],
) -> bool {
    scalar_depends_on(identifier, scalars, ScalarDependency::Parameter)
}

fn compact_dispatch_predicate(
    root: CircuitScalarId,
    scalars: &[CircuitScalarNode],
) -> Result<CircuitDispatchPredicate, StaticCircuitError> {
    let mut compact = Vec::new();
    let compact_root = copy_scalar_node(root, scalars, &mut compact, &mut HashMap::new())?;
    if compact
        .get(compact_root.index() as usize)
        .map(CircuitScalarNode::scalar_type)
        != Some(CircuitScalarType::Bool)
    {
        return Err(StaticCircuitError::Missing(
            "Boolean launch predicate root".to_owned(),
        ));
    }
    Ok(CircuitDispatchPredicate {
        root: compact_root,
        scalars: compact.into_boxed_slice(),
    })
}

pub(crate) fn compact_circuit_scalars(
    instructions: &mut [StaticInstruction],
    result: Option<&mut StaticCircuitValue>,
    scalars: &[CircuitScalarNode],
    checks: &mut [CircuitScalarCheck],
) -> Result<Box<[CircuitScalarNode]>, StaticCircuitError> {
    let mut compact = Vec::new();
    let mut remap = HashMap::new();
    for instruction in instructions {
        remap_instruction_scalars(instruction, scalars, &mut compact, &mut remap)?;
    }
    if let Some(result) = result {
        remap_result_scalars(result, scalars, &mut compact, &mut remap)?;
    }
    for check in checks {
        check.root = copy_scalar_node(check.root, scalars, &mut compact, &mut remap)?;
    }
    Ok(compact.into_boxed_slice())
}

pub(super) fn compact_retained_result_scalars(
    result: &mut StaticCircuitValue,
    source: &[CircuitScalarNode],
) -> Result<Box<[CircuitScalarNode]>, StaticCircuitError> {
    let mut pending = Vec::new();
    collect_result_scalar_roots(result, &mut pending);
    let mut reachable = vec![false; source.len()];
    while let Some(identifier) = pending.pop() {
        let index =
            usize::try_from(identifier.index()).map_err(|_| StaticCircuitError::Overflow)?;
        let node = source
            .get(index)
            .ok_or_else(|| StaticCircuitError::Missing("result scalar".to_owned()))?;
        if std::mem::replace(&mut reachable[index], true) {
            continue;
        }
        pending.extend(node.operands().iter().copied());
    }

    let mut remap = vec![None; source.len()];
    let mut compact = Vec::new();
    for (source_index, node) in source.iter().enumerate() {
        if !reachable[source_index] {
            continue;
        }
        let copied = match node {
            CircuitScalarNode::Apply {
                opcode,
                result_type,
                attributes,
                operands,
            } => CircuitScalarNode::Apply {
                opcode: opcode.clone(),
                result_type: *result_type,
                attributes: attributes.clone(),
                operands: operands
                    .iter()
                    .map(|operand| {
                        remap
                            .get(operand.index() as usize)
                            .copied()
                            .flatten()
                            .ok_or_else(|| {
                                StaticCircuitError::Missing(
                                    "topological result scalar operand".to_owned(),
                                )
                            })
                    })
                    .collect::<Result<Vec<_>, _>>()?
                    .into_boxed_slice(),
            },
            CircuitScalarNode::Indexed {
                index,
                elements,
                scalar_type,
            } => CircuitScalarNode::Indexed {
                index: remap[index.index() as usize]
                    .ok_or_else(|| StaticCircuitError::Missing("indexed result selector".into()))?,
                elements: elements
                    .iter()
                    .map(|element| {
                        remap[element.index() as usize].ok_or_else(|| {
                            StaticCircuitError::Missing("indexed result element".into())
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?
                    .into_boxed_slice(),
                scalar_type: *scalar_type,
            },
            other => other.clone(),
        };
        let identifier = CircuitScalarId(
            u32::try_from(compact.len()).map_err(|_| StaticCircuitError::Overflow)?,
        );
        remap[source_index] = Some(identifier);
        compact.push(copied);
    }
    remap_result_scalar_roots(result, &remap)?;
    Ok(compact.into_boxed_slice())
}

fn collect_result_scalar_roots(result: &StaticCircuitValue, roots: &mut Vec<CircuitScalarId>) {
    match result {
        StaticCircuitValue::Scalar(identifier) => roots.push(*identifier),
        StaticCircuitValue::Aggregate(values) => {
            for value in values {
                collect_result_scalar_roots(value, roots);
            }
        }
        StaticCircuitValue::Record(fields) => {
            for (_, value) in fields {
                collect_result_scalar_roots(value, roots);
            }
        }
        StaticCircuitValue::Unit
        | StaticCircuitValue::Portable(_)
        | StaticCircuitValue::Wires(_) => {}
    }
}

fn remap_result_scalar_roots(
    result: &mut StaticCircuitValue,
    remap: &[Option<CircuitScalarId>],
) -> Result<(), StaticCircuitError> {
    match result {
        StaticCircuitValue::Scalar(identifier) => {
            *identifier = remap
                .get(identifier.index() as usize)
                .copied()
                .flatten()
                .ok_or_else(|| StaticCircuitError::Missing("result scalar root".to_owned()))?;
        }
        StaticCircuitValue::Aggregate(values) => {
            for value in values {
                remap_result_scalar_roots(value, remap)?;
            }
        }
        StaticCircuitValue::Record(fields) => {
            for (_, value) in fields {
                remap_result_scalar_roots(value, remap)?;
            }
        }
        StaticCircuitValue::Unit
        | StaticCircuitValue::Portable(_)
        | StaticCircuitValue::Wires(_) => {}
    }
    Ok(())
}

fn remap_result_scalars(
    result: &mut StaticCircuitValue,
    source: &[CircuitScalarNode],
    target: &mut Vec<CircuitScalarNode>,
    remap: &mut HashMap<CircuitScalarId, CircuitScalarId>,
) -> Result<(), StaticCircuitError> {
    match result {
        StaticCircuitValue::Scalar(identifier) => {
            *identifier = copy_scalar_node(*identifier, source, target, remap)?;
        }
        StaticCircuitValue::Aggregate(values) => {
            for value in values {
                remap_result_scalars(value, source, target, remap)?;
            }
        }
        StaticCircuitValue::Record(fields) => {
            for (_, value) in fields {
                remap_result_scalars(value, source, target, remap)?;
            }
        }
        StaticCircuitValue::Unit
        | StaticCircuitValue::Portable(_)
        | StaticCircuitValue::Wires(_) => {}
    }
    Ok(())
}

fn remap_instruction_scalars(
    instruction: &mut StaticInstruction,
    source: &[CircuitScalarNode],
    target: &mut Vec<CircuitScalarNode>,
    remap: &mut HashMap<CircuitScalarId, CircuitScalarId>,
) -> Result<(), StaticCircuitError> {
    for parameter in &mut instruction.parameters {
        match parameter {
            CircuitParameter::Scalar(identifier) => {
                *identifier = copy_scalar_node(*identifier, source, target, remap)?;
            }
            CircuitParameter::MeasurementIndex(_)
            | CircuitParameter::CallResult { .. }
            | CircuitParameter::Hamiltonian(_)
            | CircuitParameter::BooleanPlan(_)
            | CircuitParameter::Definition(_) => {}
        }
    }
    if let Some(condition) = &mut instruction.condition {
        *condition = copy_scalar_node(*condition, source, target, remap)?;
    }
    for region in &mut instruction.regions {
        for check in &mut region.scalar_checks {
            check.root = copy_scalar_node(check.root, source, target, remap)?;
        }
        if let Some(result) = &mut region.return_value {
            remap_result_scalars(result, source, target, remap)?;
        }
        for nested in &mut region.instructions {
            remap_instruction_scalars(nested, source, target, remap)?;
        }
    }
    Ok(())
}

fn copy_scalar_node(
    identifier: CircuitScalarId,
    source: &[CircuitScalarNode],
    target: &mut Vec<CircuitScalarNode>,
    remap: &mut HashMap<CircuitScalarId, CircuitScalarId>,
) -> Result<CircuitScalarId, StaticCircuitError> {
    if let Some(mapped) = remap.get(&identifier) {
        return Ok(*mapped);
    }
    let node = source
        .get(identifier.index() as usize)
        .ok_or_else(|| StaticCircuitError::Missing("circuit scalar".to_owned()))?;
    let copied = match node {
        CircuitScalarNode::Apply {
            opcode,
            result_type,
            attributes,
            operands,
        } => CircuitScalarNode::Apply {
            opcode: opcode.clone(),
            result_type: *result_type,
            attributes: attributes.clone(),
            operands: operands
                .iter()
                .map(|operand| copy_scalar_node(*operand, source, target, remap))
                .collect::<Result<Vec<_>, _>>()?
                .into_boxed_slice(),
        },
        CircuitScalarNode::Indexed {
            index,
            elements,
            scalar_type,
        } => CircuitScalarNode::Indexed {
            index: copy_scalar_node(*index, source, target, remap)?,
            elements: elements
                .iter()
                .map(|element| copy_scalar_node(*element, source, target, remap))
                .collect::<Result<Vec<_>, _>>()?
                .into_boxed_slice(),
            scalar_type: *scalar_type,
        },
        other => other.clone(),
    };
    let index = u32::try_from(target.len()).map_err(|_| StaticCircuitError::Overflow)?;
    let mapped = CircuitScalarId(index);
    target.push(copied);
    remap.insert(identifier, mapped);
    Ok(mapped)
}

pub(super) fn scalar_available_at_branch_entry(
    root: CircuitScalarId,
    scalars: &[CircuitScalarNode],
    measurement_prefix: u64,
    call_prefix: u64,
) -> bool {
    let mut pending = vec![root];
    let mut visited = HashSet::new();
    while let Some(root) = pending.pop() {
        if !visited.insert(root) {
            continue;
        }
        match scalars.get(root.index() as usize) {
            Some(node @ (CircuitScalarNode::Apply { .. } | CircuitScalarNode::Indexed { .. })) => {
                pending.extend(node.operands());
            }
            Some(CircuitScalarNode::Measurement(index)) if *index >= measurement_prefix => {
                return false;
            }
            Some(CircuitScalarNode::CallValue { index, .. }) if *index >= call_prefix => {
                return false;
            }
            Some(CircuitScalarNode::LoopIndex(_)) | None => return false,
            _ => {}
        }
    }
    true
}

pub(crate) fn scalar_depends_on_current_shot(
    identifier: CircuitScalarId,
    scalars: &[CircuitScalarNode],
) -> bool {
    scalar_depends_on(identifier, scalars, ScalarDependency::CurrentShot)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn apply(operands: Vec<CircuitScalarId>) -> CircuitScalarNode {
        CircuitScalarNode::Apply {
            opcode: "int.add".to_owned(),
            result_type: CircuitScalarType::Int,
            attributes: Box::new([]),
            operands: operands.into_boxed_slice(),
        }
    }

    #[test]
    fn dependency_walk_preserves_leaf_domains_and_invalid_ids() {
        let leaves = vec![
            CircuitScalarNode::Int(1),
            CircuitScalarNode::LoopIndex(0),
            CircuitScalarNode::Measurement(0),
            CircuitScalarNode::CallValue {
                index: 0,
                scalar_type: CircuitScalarType::Int,
            },
            CircuitScalarNode::Parameter {
                name: "n".to_owned(),
                path: Box::new([]),
                scalar_type: CircuitScalarType::Int,
            },
        ];
        for (index, expected) in [
            [false, false, false],
            [true, false, false],
            [false, true, false],
            [false, true, false],
            [false, false, true],
            [false, false, false],
        ]
        .into_iter()
        .enumerate()
        {
            let root = CircuitScalarId::from_index(u32::try_from(index).unwrap());
            assert_eq!(
                [
                    scalar_depends_on_loop_index(root, &leaves),
                    scalar_depends_on_measurement(root, &leaves),
                    scalar_depends_on_parameter(root, &leaves),
                ],
                expected
            );
        }
    }

    #[test]
    fn dependency_walk_handles_deep_expressions_without_host_recursion() {
        let mut scalars = vec![CircuitScalarNode::LoopIndex(0)];
        for index in 0..100_000 {
            scalars.push(apply(vec![CircuitScalarId::from_index(index)]));
        }
        let root = CircuitScalarId::from_index(100_000);
        assert!(scalar_depends_on_loop_index(root, &scalars));
        assert!(!scalar_depends_on_measurement(root, &scalars));
        assert!(!scalar_depends_on_parameter(root, &scalars));
    }

    #[test]
    fn dependency_walk_visits_shared_subexpressions_once() {
        let mut scalars = vec![CircuitScalarNode::Int(1)];
        for index in 0..128 {
            let previous = CircuitScalarId::from_index(index);
            scalars.push(apply(vec![previous, previous]));
        }
        let root = CircuitScalarId::from_index(128);
        assert!(!scalar_depends_on_loop_index(root, &scalars));
        assert!(!scalar_depends_on_measurement(root, &scalars));
        assert!(!scalar_depends_on_parameter(root, &scalars));
    }
}
