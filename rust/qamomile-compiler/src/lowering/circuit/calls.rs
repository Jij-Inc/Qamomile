//! Verified call expansion, retained definitions and coherent adjoints.
//!
//! The parent owns the lowerer state, dispatch and projection limits.

use crate::control_state::ControlState;
use crate::lowering::realization::RealizationCapabilities;
use crate::operations::QuantumOpcode;
use crate::wire;
use std::sync::Arc;

use super::{
    CircuitCallFrame, CircuitParameter, CircuitScalarId, CircuitScalarNode, CircuitValue, Flow,
    MAX_STATIC_CIRCUIT_INSTRUCTIONS, StaticBlock, StaticCircuitError, StaticInstruction,
    StaticLowerer, attribute, coherent_instructions, collect_instruction_wires,
    collect_runtime_returns, contains_structured_loop, distribute_controls, flatten_coherent_wires,
    is_top_level_quantum_type, mapping_entries, mapping_entry, mapping_string_attribute,
    mapping_string_tuple_attribute, named_call_label, pack_coherent_wires, require_wires,
    retain_result_value, runtime_results_compatible, string_attribute, string_tuple_attribute,
    wire_at,
};

impl StaticLowerer<'_> {
    fn emit_retained_callable(
        &mut self,
        callee: &wire::FunctionProto,
        arguments: &[CircuitValue],
        mut frame: CircuitCallFrame,
    ) -> Result<Flow, StaticCircuitError> {
        self.bind_integer_arguments(&mut frame, callee, arguments)?;
        let callee_name = callee.symbol.as_str();
        if !self
            .lowering
            .capabilities
            .contains(RealizationCapabilities::COHERENT_REGIONS)
        {
            return self.emit_function(callee, arguments, frame);
        }
        let cache_key = self.call_cache_key(callee_name, arguments, &frame.dimensions);
        if let Some((key, wires)) = &cache_key
            && let Some(entry) = self.call_cache.get(key).cloned()
        {
            return self.replay_cached_call(&entry, wires);
        }
        let start_wire = self.next_wire;
        let start_measurement = self.next_measurement;
        let start_workspace = self.schoolbook_workspace.len();
        let controls = std::mem::take(&mut self.controls);
        let start = self.instructions.len();
        let check_start = self.scalar_checks.len();
        let result = self.emit_function(callee, arguments, frame);
        let flow = result?;
        self.retain_unconsumed_gate_checks(check_start, start);
        if coherent_instructions(&self.instructions[start..]) {
            if contains_structured_loop(&self.instructions[start..])
                || self.scalar_checks.len() != check_start
            {
                distribute_controls(&mut self.instructions[start..], &controls)?;
            } else if !self.instructions[start..].is_empty() {
                let label = named_call_label(callee_name).unwrap_or_else(|| callee_name.to_owned());
                self.retain_coherent_region(start, &label, controls.clone())?;
            }
        } else if !controls.is_empty() {
            return Err(StaticCircuitError::Unsupported(
                "nonunitary controlled callable".to_owned(),
            ));
        }
        self.controls = controls;
        if self.next_wire.checked_sub(start_wire)
            == u64::try_from(self.schoolbook_workspace.len() - start_workspace).ok()
            && self.next_measurement == start_measurement
            && self.scalar_checks.len() == check_start
            && let Some((key, wires)) = cache_key
        {
            self.cache_call(key, &wires, start, &flow);
        }
        Ok(flow)
    }

    pub(super) fn emit_call(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        let callee_name = string_attribute(operation, "callee")
            .ok_or_else(|| StaticCircuitError::Missing("callee".to_owned()))?;
        let callee = self
            .functions
            .get(callee_name)
            .copied()
            .ok_or_else(|| StaticCircuitError::Missing(format!("callable {callee_name:?}")))?;
        let start = self.instructions.len();
        let check_start = self.scalar_checks.len();
        let flow =
            self.emit_retained_callable(callee, operands, self.callee_frame(operation, callee)?)?;
        if flow.kind != "return" {
            return Err(StaticCircuitError::Missing(format!(
                "return terminator in {callee_name:?}"
            )));
        }
        let instructions = self.instructions.split_off(start);
        let scalar_checks = self.take_scalar_checks(check_start, start);
        let mut runtime_returns = Vec::new();
        collect_runtime_returns(&instructions, &mut runtime_returns);
        if runtime_returns.is_empty() {
            if let Some(label) = named_call_label(callee_name).filter(|_| {
                self.lowering.capabilities.supports_named_call()
                    && !self
                        .lowering
                        .capabilities
                        .contains(RealizationCapabilities::COHERENT_REGIONS)
            }) {
                if self.instruction_count >= MAX_STATIC_CIRCUIT_INSTRUCTIONS {
                    return Err(StaticCircuitError::Unsupported(format!(
                        "more than {MAX_STATIC_CIRCUIT_INSTRUCTIONS} circuit instructions"
                    )));
                }
                self.instruction_count += 1;
                let mut qubits = std::collections::BTreeSet::new();
                collect_instruction_wires(&instructions, &mut qubits);

                self.instructions.push(StaticInstruction {
                    opcode: format!("box:{label}"),
                    qubits: qubits.into_iter().collect::<Vec<_>>().into_boxed_slice(),
                    parameters: Box::new([]),
                    controls: Box::new([]),
                    condition: None,
                    regions: vec![StaticBlock {
                        scalar_checks,
                        instructions: instructions.into_boxed_slice(),
                        return_value: None,
                    }]
                    .into_boxed_slice(),
                });
                return Ok(flow.values);
            }
            self.scalar_checks
                .extend(scalar_checks.into_vec().into_iter().map(|mut check| {
                    check.instruction_index += start;
                    check
                }));
            self.instructions.extend(instructions);
            return Ok(flow.values);
        }
        let result = self.operation_result_type(operation)?;
        let result_type = result.as_ref();
        let [normal_value] = flow.values.as_slice() else {
            return Err(StaticCircuitError::Unsupported(
                "runtime call result ABI".to_owned(),
            ));
        };
        let normal_result = retain_result_value(normal_value, result_type).ok_or_else(|| {
            StaticCircuitError::Unsupported("runtime call result type".to_owned())
        })?;
        for runtime_return in runtime_returns {
            if !runtime_results_compatible(&normal_result, runtime_return, &self.scalars) {
                return Err(StaticCircuitError::Unsupported(
                    "runtime call return alternatives".to_owned(),
                ));
            }
        }
        let mut parameters = Vec::new();
        let value = self.runtime_call_value(normal_value, &mut parameters)?;
        if self.instruction_count >= MAX_STATIC_CIRCUIT_INSTRUCTIONS {
            return Err(StaticCircuitError::Unsupported(format!(
                "more than {MAX_STATIC_CIRCUIT_INSTRUCTIONS} circuit instructions"
            )));
        }
        self.instruction_count += 1;
        self.instructions.push(StaticInstruction {
            opcode: "call".to_owned(),
            qubits: Box::new([]),
            parameters: parameters.into_boxed_slice(),
            controls: Box::new([]),
            condition: None,
            regions: vec![StaticBlock {
                scalar_checks,
                instructions: instructions.into_boxed_slice(),
                return_value: Some(normal_result),
            }]
            .into_boxed_slice(),
        });
        Ok(vec![value])
    }

    fn runtime_call_value(
        &mut self,
        value: &CircuitValue,
        parameters: &mut Vec<CircuitParameter>,
    ) -> Result<CircuitValue, StaticCircuitError> {
        match value {
            CircuitValue::Scalar(identifier) => {
                let scalar_type = self
                    .scalar_node(*identifier)
                    .map(CircuitScalarNode::scalar_type)
                    .ok_or_else(|| StaticCircuitError::Missing("call result scalar".to_owned()))?;
                let index = self.next_call_value;
                self.next_call_value = self
                    .next_call_value
                    .checked_add(1)
                    .ok_or(StaticCircuitError::Overflow)?;
                parameters.push(CircuitParameter::CallResult {
                    target: index,
                    scalar_type,
                });
                Ok(CircuitValue::Scalar(self.intern_scalar(
                    CircuitScalarNode::CallValue { index, scalar_type },
                )?))
            }
            CircuitValue::Portable(value) => Ok(CircuitValue::Portable(value.clone())),
            CircuitValue::Aggregate(values) => Ok(CircuitValue::Aggregate(
                values
                    .iter()
                    .map(|value| self.runtime_call_value(value, parameters))
                    .collect::<Result<Vec<_>, _>>()?
                    .into_boxed_slice(),
            )),
            CircuitValue::Unit => Ok(CircuitValue::Unit),
            CircuitValue::Wires(wires) => Ok(CircuitValue::Wires(wires.clone())),
            CircuitValue::Hamiltonian(_) | CircuitValue::Parameter { .. } => Err(
                StaticCircuitError::Unsupported("runtime call result type".to_owned()),
            ),
        }
    }

    pub(super) fn emit_control_call(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        let callee_name = string_attribute(operation, "callee")
            .ok_or_else(|| StaticCircuitError::Missing("controlled callee".to_owned()))?;
        let callee = self
            .functions
            .get(callee_name)
            .copied()
            .ok_or_else(|| StaticCircuitError::Missing(format!("callable {callee_name:?}")))?;
        let offset = operands
            .len()
            .checked_sub(callee.parameters.len())
            .filter(|offset| matches!(offset, 1 | 2))
            .ok_or_else(|| {
                StaticCircuitError::Missing("controlled callable argument ABI".to_owned())
            })?;
        let all_controls = require_wires(operands.first(), "qcore.control_call")?;
        let selected_controls = if offset == 2 {
            let component = operands
                .get(1)
                .and_then(|value| self.static_int(value))
                .ok_or_else(|| {
                    StaticCircuitError::Unsupported("dynamic controlled-call component".to_owned())
                })?;
            vec![wire_at(
                all_controls,
                component,
                "controlled-call component",
            )?]
        } else {
            all_controls.to_vec()
        };
        let control_state = attribute(operation, "control_state")
            .and_then(ControlState::decode)
            .ok_or_else(|| StaticCircuitError::Missing("controlled basis state".to_owned()))?;
        let result = self.emit_controlled_callee(
            operation,
            callee,
            &selected_controls,
            &control_state,
            &operands[offset..],
        )?;
        Ok(vec![CircuitValue::Aggregate(
            vec![CircuitValue::Wires(Arc::clone(all_controls)), result].into_boxed_slice(),
        )])
    }

    pub(super) fn emit_select_call(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        let index = require_wires(operands.first(), "qcore.select_call")?;
        let mut current = operands
            .get(1)
            .cloned()
            .ok_or_else(|| StaticCircuitError::Missing("selected callable state".to_owned()))?;
        let classical = operands.get(2..).unwrap_or_default();
        let callees = string_tuple_attribute(operation, "callees")
            .ok_or_else(|| StaticCircuitError::Missing("selected callable table".to_owned()))?;
        for (control_state, callee_name) in callees.into_iter().enumerate() {
            let callee =
                self.functions.get(callee_name).copied().ok_or_else(|| {
                    StaticCircuitError::Missing(format!("callable {callee_name:?}"))
                })?;
            let mut arguments = Vec::with_capacity(classical.len() + 1);
            arguments.push(current);
            arguments.extend(classical.iter().cloned());
            current = self.emit_controlled_callee(
                operation,
                callee,
                index,
                &ControlState::exact_u64(
                    u64::try_from(control_state).map_err(|_| StaticCircuitError::Overflow)?,
                ),
                &arguments,
            )?;
        }
        Ok(vec![CircuitValue::Aggregate(
            vec![CircuitValue::Wires(Arc::clone(index)), current].into_boxed_slice(),
        )])
    }

    fn emit_controlled_callee(
        &mut self,
        operation: &wire::OperationProto,
        callee: &wire::FunctionProto,
        controls: &[u64],
        control_state: &ControlState,
        arguments: &[CircuitValue],
    ) -> Result<CircuitValue, StaticCircuitError> {
        let callee_name = &callee.symbol;
        if !control_state
            .fits(u64::try_from(controls.len()).map_err(|_| StaticCircuitError::Overflow)?)
        {
            return Err(StaticCircuitError::InvalidSelector(format!(
                "controlled basis state {control_state}"
            )));
        }
        let zero_controls = controls
            .iter()
            .enumerate()
            .filter_map(|(index, wire)| {
                (!control_state.component_is_active(index)).then_some(*wire)
            })
            .collect::<Vec<_>>();
        for wire in &zero_controls {
            self.push_instruction("x", [*wire], [])?;
        }
        let outer_control_count = self.controls.len();
        self.controls.extend(controls.iter().copied());
        let flow =
            self.emit_retained_callable(callee, arguments, self.callee_frame(operation, callee)?);
        self.controls.truncate(outer_control_count);
        let flow = flow?;
        for wire in zero_controls.iter().rev() {
            self.push_instruction("x", [*wire], [])?;
        }
        if flow.kind != "return" || flow.values.len() != 1 {
            return Err(StaticCircuitError::Missing(format!(
                "controlled return ABI for {callee_name:?}"
            )));
        }
        Ok(flow
            .values
            .into_iter()
            .next()
            .expect("one controlled result was checked"))
    }

    pub(super) fn emit_adjoint_call(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        let callee_name = string_attribute(operation, "callee")
            .ok_or_else(|| StaticCircuitError::Missing("adjoint callee".to_owned()))?;
        let callee = self
            .functions
            .get(callee_name)
            .copied()
            .ok_or_else(|| StaticCircuitError::Missing(format!("callable {callee_name:?}")))?;
        let frame = self.callee_frame(operation, callee)?;
        let packed = operands
            .first()
            .ok_or_else(|| StaticCircuitError::Missing("adjoint packed state".to_owned()))?;
        let mut wires = Vec::new();
        flatten_coherent_wires(packed, &mut wires)?;
        let linear_parameters = callee
            .parameters
            .iter()
            .filter(|parameter| {
                parameter
                    .value
                    .as_ref()
                    .is_some_and(|definition| definition.has_region)
            })
            .collect::<Vec<_>>();
        let direct_quantum_adjoint = linear_parameters.len() == 1
            && linear_parameters.first().is_some_and(|parameter| {
                parameter
                    .value
                    .as_ref()
                    .and_then(|definition| definition.r#type.as_ref())
                    .is_some_and(is_top_level_quantum_type)
            })
            && matches!(packed, CircuitValue::Wires(_));
        let mut wire_position = 0_usize;
        let mut classical = operands.get(1..).unwrap_or_default().iter();
        let arguments = callee
            .parameters
            .iter()
            .map(|parameter| {
                let definition = parameter.value.as_ref().ok_or_else(|| {
                    StaticCircuitError::Missing(format!("parameter value in {callee_name:?}"))
                })?;
                if definition.has_region {
                    if direct_quantum_adjoint {
                        wire_position = wires.len();
                        return Ok(packed.clone());
                    }
                    let parameter_type = definition.r#type.as_ref().ok_or_else(|| {
                        StaticCircuitError::Missing(format!(
                            "linear parameter type in {callee_name:?}"
                        ))
                    })?;
                    pack_coherent_wires(
                        frame
                            .wire_type(&mut self.parameter_types, parameter_type)?
                            .as_ref(),
                        &wires,
                        &mut wire_position,
                    )
                } else {
                    classical.next().cloned().ok_or_else(|| {
                        StaticCircuitError::Missing(format!(
                            "classical adjoint argument in {callee_name:?}"
                        ))
                    })
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        if wire_position != wires.len() || classical.next().is_some() {
            return Err(StaticCircuitError::Missing(format!(
                "adjoint argument ABI for {callee_name:?}"
            )));
        }
        let instruction_start = self.instructions.len();
        let flow = self.emit_retained_callable(callee, &arguments, frame)?;
        if flow.kind != "return" || flow.values.len() != 1 {
            return Err(StaticCircuitError::Missing(format!(
                "adjoint return ABI for {callee_name:?}"
            )));
        }
        let forward = self.instructions.split_off(instruction_start);
        let inverse = forward
            .into_iter()
            .rev()
            .map(|instruction| self.invert_instruction(instruction))
            .collect::<Result<Vec<_>, _>>()?;
        self.instructions.extend(inverse);
        let result = self.operation_result_type(operation)?;
        let result_type = result.as_ref();
        if direct_quantum_adjoint && is_top_level_quantum_type(result_type) {
            return Ok(vec![packed.clone()]);
        }
        let mut result_position = 0_usize;
        let result = pack_coherent_wires(result_type, &wires, &mut result_position)?;
        if result_position != wires.len() {
            return Err(StaticCircuitError::Missing(
                "adjoint result width equation".to_owned(),
            ));
        }
        Ok(vec![result])
    }

    pub(super) fn emit_adjoint(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        let original = string_attribute(operation, "original")
            .ok_or_else(|| StaticCircuitError::Missing("adjoint original".to_owned()))?;
        if matches!(original, "qcore.control_call" | "qcore.select_call") {
            self.emit_coherent_adjoint(operation, operands, original)?;
            return operands
                .first()
                .cloned()
                .map(|value| vec![value])
                .ok_or_else(|| StaticCircuitError::Missing("adjoint state".to_owned()));
        }
        let synthetic = adjoint_original_operation(operation, original)?;
        if matches!(
            original,
            "qcore.phase_by" | "qcore.xor_by" | "qcore.permute_by"
        ) {
            return if original == "qcore.phase_by" {
                self.emit_phase_by(&synthetic, operands)
            } else if original == "qcore.permute_by" {
                self.emit_permute_by(&synthetic, operands, true)
            } else {
                self.emit_xor_by(&synthetic, operands)
            };
        }
        let instruction_start = self.instructions.len();
        let results = self.emit_quantum(&synthetic, operands)?;
        let forward = self.instructions.split_off(instruction_start);
        let inverse = forward
            .into_iter()
            .rev()
            .map(|instruction| self.invert_instruction(instruction))
            .collect::<Result<Vec<_>, _>>()?;
        self.instructions.extend(inverse);
        Ok(results)
    }

    fn emit_coherent_adjoint(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
        original: &str,
    ) -> Result<(), StaticCircuitError> {
        let parts = match operands.first() {
            Some(CircuitValue::Aggregate(parts)) if parts.len() == 2 => parts,
            _ => {
                return Err(StaticCircuitError::Missing(
                    "coherent adjoint packed state".to_owned(),
                ));
            }
        };
        let selector = require_wires(parts.first(), original)?;
        let target = parts
            .get(1)
            .cloned()
            .ok_or_else(|| StaticCircuitError::Missing("coherent adjoint target".to_owned()))?;
        let classical = operands.get(1..).unwrap_or_default();
        if original == "qcore.control_call" {
            let callee_name = mapping_string_attribute(operation, "original_attributes", "callee")
                .ok_or_else(|| {
                    StaticCircuitError::Missing("controlled adjoint callee".to_owned())
                })?;
            let callee =
                self.functions.get(callee_name).copied().ok_or_else(|| {
                    StaticCircuitError::Missing(format!("callable {callee_name:?}"))
                })?;
            let offset = classical
                .len()
                .checked_add(2)
                .and_then(|count| count.checked_sub(callee.parameters.len()))
                .filter(|offset| matches!(offset, 1 | 2))
                .ok_or_else(|| {
                    StaticCircuitError::Missing("controlled adjoint argument ABI".to_owned())
                })?;
            let selected = if offset == 2 {
                let component = classical
                    .first()
                    .and_then(|value| self.static_int(value))
                    .ok_or_else(|| {
                        StaticCircuitError::Unsupported(
                            "dynamic controlled-adjoint component".to_owned(),
                        )
                    })?;
                vec![wire_at(
                    selector,
                    component,
                    "controlled-adjoint component",
                )?]
            } else {
                selector.to_vec()
            };
            let control_state = mapping_entry(operation, "original_attributes", "control_state")
                .and_then(ControlState::decode)
                .ok_or_else(|| {
                    StaticCircuitError::Missing("controlled adjoint state".to_owned())
                })?;
            let mut arguments = Vec::with_capacity(classical.len() - (offset - 1) + 1);
            arguments.push(target);
            arguments.extend(classical[offset - 1..].iter().cloned());
            return self.emit_controlled_adjoint_callee(
                operation,
                callee,
                &selected,
                &control_state,
                &arguments,
            );
        }
        let callees =
            mapping_string_tuple_attribute(operation, "original_attributes", "callees")
                .ok_or_else(|| StaticCircuitError::Missing("selected adjoint table".to_owned()))?;
        for (control_state, callee_name) in callees.into_iter().enumerate().rev() {
            let callee =
                self.functions.get(callee_name).copied().ok_or_else(|| {
                    StaticCircuitError::Missing(format!("callable {callee_name:?}"))
                })?;
            let mut arguments = Vec::with_capacity(classical.len() + 1);
            arguments.push(target.clone());
            arguments.extend(classical.iter().cloned());
            self.emit_controlled_adjoint_callee(
                operation,
                callee,
                selector,
                &ControlState::exact_u64(
                    u64::try_from(control_state).map_err(|_| StaticCircuitError::Overflow)?,
                ),
                &arguments,
            )?;
        }
        Ok(())
    }

    fn emit_controlled_adjoint_callee(
        &mut self,
        operation: &wire::OperationProto,
        callee: &wire::FunctionProto,
        controls: &[u64],
        control_state: &ControlState,
        arguments: &[CircuitValue],
    ) -> Result<(), StaticCircuitError> {
        let callee_name = &callee.symbol;
        if !control_state
            .fits(u64::try_from(controls.len()).map_err(|_| StaticCircuitError::Overflow)?)
        {
            return Err(StaticCircuitError::InvalidSelector(format!(
                "controlled adjoint basis state {control_state}"
            )));
        }
        let zero_controls = controls
            .iter()
            .enumerate()
            .filter_map(|(index, wire)| {
                (!control_state.component_is_active(index)).then_some(*wire)
            })
            .collect::<Vec<_>>();
        for wire in &zero_controls {
            self.push_instruction("x", [*wire], [])?;
        }
        let outer_control_count = self.controls.len();
        self.controls.extend(controls.iter().copied());
        let instruction_start = self.instructions.len();
        let flow =
            self.emit_retained_callable(callee, arguments, self.callee_frame(operation, callee)?);
        self.controls.truncate(outer_control_count);
        let flow = flow?;
        if flow.kind != "return" || flow.values.len() != 1 {
            return Err(StaticCircuitError::Missing(format!(
                "controlled adjoint return ABI for {callee_name:?}"
            )));
        }
        let forward = self.instructions.split_off(instruction_start);
        let inverse = forward
            .into_iter()
            .rev()
            .map(|instruction| self.invert_instruction(instruction))
            .collect::<Result<Vec<_>, _>>()?;
        self.instructions.extend(inverse);
        for wire in zero_controls.iter().rev() {
            self.push_instruction("x", [*wire], [])?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Keep exhaustive structured and primitive adjoint dispatch together"
    )]
    fn invert_instruction(
        &mut self,
        instruction: StaticInstruction,
    ) -> Result<StaticInstruction, StaticCircuitError> {
        if self
            .lowering
            .capabilities
            .contains(RealizationCapabilities::COHERENT_REGIONS)
            && (instruction.opcode.starts_with("box:") || instruction.opcode == "deferred")
        {
            let mut instruction = instruction;
            instruction.opcode = format!("inverse:{}", instruction.opcode);
            return Ok(instruction);
        }
        if instruction.opcode == "inverse:deferred" {
            return Ok(StaticInstruction {
                opcode: "deferred".to_owned(),
                ..instruction
            });
        }
        if let Some(opcode) = instruction.opcode.strip_prefix("inverse:box:") {
            let opcode = format!("box:{opcode}");
            return Ok(StaticInstruction {
                opcode,
                ..instruction
            });
        }
        if instruction.opcode == "for" && instruction.condition.is_none() {
            let mut instruction = instruction;
            let bounds = instruction
                .parameters
                .iter()
                .take(3)
                .map(|parameter| match parameter {
                    CircuitParameter::Scalar(id) => Ok(*id),
                    _ => Err(StaticCircuitError::Missing("loop bound".to_owned())),
                })
                .collect::<Result<Vec<_>, _>>()?;
            let bounds: [CircuitScalarId; 3] = bounds
                .try_into()
                .map_err(|_| StaticCircuitError::Missing("loop bounds".to_owned()))?;
            for (slot, value) in instruction
                .parameters
                .iter_mut()
                .zip(self.reverse_for_bounds(&bounds)?)
            {
                *slot = CircuitParameter::Scalar(value);
            }
            for block in &mut instruction.regions {
                block.instructions = std::mem::take(&mut block.instructions)
                    .into_vec()
                    .into_iter()
                    .rev()
                    .map(|item| self.invert_instruction(item))
                    .collect::<Result<Vec<_>, _>>()?
                    .into_boxed_slice();
            }
            return Ok(instruction);
        }
        if instruction.condition.is_some() || !instruction.regions.is_empty() {
            return Err(StaticCircuitError::Unsupported(
                "adjoint structured circuit instruction".to_owned(),
            ));
        }
        if matches!(instruction.opcode.as_str(), "phase_oracle" | "xor_oracle") {
            return Ok(instruction);
        }
        if matches!(
            instruction.opcode.as_str(),
            "linear_function" | "linear_function_inverse"
        ) {
            let opcode = if instruction.opcode == "linear_function" {
                "linear_function_inverse"
            } else {
                "linear_function"
            }
            .to_owned();
            return Ok(StaticInstruction {
                opcode,
                ..instruction
            });
        }
        let operation = QuantumOpcode::parse_name(&instruction.opcode).ok_or_else(|| {
            StaticCircuitError::Unsupported(format!(
                "adjoint circuit instruction {:?}",
                instruction.opcode
            ))
        })?;
        let opcode = operation
            .exact_adjoint()
            .ok_or_else(|| {
                StaticCircuitError::Unsupported(format!(
                    "adjoint circuit instruction {:?}",
                    instruction.opcode
                ))
            })?
            .name()
            .to_owned();
        let parameters = if operation == QuantumOpcode::PauliEvolution {
            let [hamiltonian, CircuitParameter::Scalar(time)] = instruction.parameters.as_ref()
            else {
                return Err(StaticCircuitError::Missing(
                    "adjoint Pauli evolution operands".to_owned(),
                ));
            };
            vec![
                hamiltonian.clone(),
                CircuitParameter::Scalar(self.negate_scalar(*time)?),
            ]
            .into_boxed_slice()
        } else if operation.adjoint_negates_parameter() {
            let [CircuitParameter::Scalar(identifier)] = instruction.parameters.as_ref() else {
                return Err(StaticCircuitError::Missing(format!(
                    "adjoint angle for {:?}",
                    instruction.opcode
                )));
            };
            vec![CircuitParameter::Scalar(self.negate_scalar(*identifier)?)].into_boxed_slice()
        } else {
            instruction.parameters
        };
        Ok(StaticInstruction {
            opcode,
            qubits: instruction.qubits,
            parameters,
            controls: instruction.controls,
            condition: instruction.condition,
            regions: instruction.regions,
        })
    }

    pub(super) fn take_adjoint_instructions(
        &mut self,
        start: usize,
    ) -> Result<Vec<StaticInstruction>, StaticCircuitError> {
        if self
            .scalar_checks
            .iter()
            .any(|check| check.instruction_index > start)
        {
            return Err(StaticCircuitError::Unsupported(
                "ordered classical checks inside an adjoint region".to_owned(),
            ));
        }
        self.instructions
            .split_off(start)
            .into_iter()
            .rev()
            .map(|instruction| self.invert_instruction(instruction))
            .collect()
    }
}

fn adjoint_original_operation(
    operation: &wire::OperationProto,
    original: &str,
) -> Result<wire::OperationProto, StaticCircuitError> {
    let entries =
        mapping_entries(attribute(operation, "original_attributes").ok_or_else(|| {
            StaticCircuitError::Missing("adjoint original attributes".to_owned())
        })?)
        .ok_or_else(|| StaticCircuitError::Missing("adjoint original attributes".to_owned()))?;
    Ok(wire::OperationProto {
        opcode: original.to_owned(),
        operands: operation.operands.clone(),
        results: operation.results.clone(),
        attributes: entries
            .iter()
            .map(|entry| wire::AttributeProto {
                name: entry.key.clone(),
                value: entry.value.clone(),
            })
            .collect(),
        span: operation.span.clone(),
        ..Default::default()
    })
}
