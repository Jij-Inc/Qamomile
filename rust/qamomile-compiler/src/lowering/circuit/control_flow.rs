//! Static and retained control flow over the shared circuit lowerer.
//!
//! The parent owns the lowerer state, dispatch and projection limits.

use super::scalars::{
    circuit_value_depends_on_parameter, scalar_depends_on_loop_index,
    scalar_depends_on_measurement, scalar_depends_on_parameter,
};
use crate::lowering::realization::RealizationCapabilities;
use crate::operations::QuantumOpcode;
use crate::static_values::{range_len as static_range_len, truth as static_truth};
use crate::wire;
use std::collections::HashMap;

use super::{
    CircuitParameter, CircuitScalarId, CircuitScalarNode, CircuitScalarType, CircuitValue,
    ExpandedLoop, Flow, MAX_STATIC_CIRCUIT_INSTRUCTIONS, MAX_STATIC_LOOP_ITERATIONS, OperationFlow,
    StaticBlock, StaticCircuitError, StaticInstruction, StaticLowerer, bool_attribute,
    coherent_instructions, collect_runtime_returns, dynamic_if_result_error, retain_result_value,
    scalar_depends_on_current_shot, string_attribute,
};

impl StaticLowerer<'_> {
    pub(super) fn emit_dynamic_if(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
        condition: CircuitScalarId,
        adjoint_body: bool,
    ) -> Result<OperationFlow, StaticCircuitError> {
        let captures = operands.get(1..).unwrap_or_default();
        let mut blocks = Vec::with_capacity(operation.regions.len());
        let mut flows = Vec::with_capacity(operation.regions.len());
        let branch_wire_start = self.next_wire;
        let mut branch_wire_end = branch_wire_start;
        let outer_loops = self.expanded_loops.clone();
        let mut branch_loops = Vec::with_capacity(operation.regions.len());
        for (index, region) in operation.regions.iter().enumerate() {
            self.next_wire = branch_wire_start;
            self.expanded_loops.clone_from(&outer_loops);
            self.measurement_guards.push((condition, index == 0));
            let branch = self.emit_dynamic_if_branch(region, captures, adjoint_body);
            self.measurement_guards.pop();
            let (block, flow) = branch?;
            branch_wire_end = branch_wire_end.max(self.next_wire);
            blocks.push(block);
            flows.push(flow);
            branch_loops.push(self.expanded_loops.clone());
        }
        self.next_wire = branch_wire_end;
        self.expanded_loops = outer_loops;
        if let [when_true, when_false] = branch_loops.as_slice() {
            self.expanded_loops = self.merge_expanded_loops(condition, when_true, when_false)?;
        }
        if scalar_depends_on_current_shot(condition, &self.scalars)
            && blocks.iter().any(|block| !block.instructions.is_empty())
        {
            return Err(StaticCircuitError::Unsupported(
                "logical index selects quantum instruction topology".into(),
            ));
        }
        let returning = flows.iter().filter(|flow| flow.kind == "return").count();
        if returning != 0 && returning != flows.len() {
            let result_type = self
                .frames
                .last()
                .map(|frame| &frame.result_type)
                .ok_or_else(|| StaticCircuitError::Missing("function result type".to_owned()))?;
            for (block, flow) in blocks.iter_mut().zip(&flows) {
                if flow.kind != "return" {
                    continue;
                }
                let [value] = flow.values.as_slice() else {
                    return Err(StaticCircuitError::Unsupported(
                        "runtime return value ABI".to_owned(),
                    ));
                };
                block.return_value =
                    Some(retain_result_value(value, result_type).ok_or_else(|| {
                        StaticCircuitError::Unsupported("runtime return value type".to_owned())
                    })?);
            }
        }
        let outcome = self.merge_dynamic_if_flows(condition, captures, &flows, adjoint_body)?;
        if blocks.iter().all(|block| {
            block.instructions.is_empty()
                && block.scalar_checks.is_empty()
                && block.return_value.is_none()
        }) && (flows.iter().all(|flow| flow.kind == "yield")
            || flows.iter().all(|flow| flow.kind == "return"))
        {
            return Ok(outcome);
        }
        if self.instruction_count >= MAX_STATIC_CIRCUIT_INSTRUCTIONS {
            return Err(StaticCircuitError::Unsupported(format!(
                "more than {MAX_STATIC_CIRCUIT_INSTRUCTIONS} circuit instructions"
            )));
        }
        self.instruction_count += 1;
        self.instructions.push(StaticInstruction {
            opcode: "if".to_owned(),
            qubits: Box::new([]),
            parameters: Box::new([]),
            controls: Box::new([]),
            condition: Some(condition),
            regions: blocks.into_boxed_slice(),
        });
        Ok(outcome)
    }

    pub(super) fn guard_instructions(
        &mut self,
        start: usize,
        check_start: usize,
        condition: CircuitScalarId,
        measurement_prefix: u64,
        call_prefix: u64,
    ) -> Result<(), StaticCircuitError> {
        if (self.instructions.len() == start && self.scalar_checks.len() == check_start)
            || matches!(
                self.scalar_node(condition),
                Some(CircuitScalarNode::Bool(true))
            )
        {
            return Ok(());
        }
        let instructions = self.instructions.split_off(start);
        let mut scalar_checks = self.take_scalar_checks(check_start, start);
        for check in &mut scalar_checks {
            let node = match self
                .scalar_node(check.root)
                .map(CircuitScalarNode::scalar_type)
            {
                Some(CircuitScalarType::Bool) => CircuitScalarNode::Bool(false),
                Some(CircuitScalarType::Int) => CircuitScalarNode::Int(0),
                Some(CircuitScalarType::Real) => CircuitScalarNode::RealBits(0.0_f64.to_bits()),
                None => {
                    return Err(StaticCircuitError::Missing(
                        "guarded scalar check".to_owned(),
                    ));
                }
            };
            let neutral = self.intern_scalar(node)?;
            check.root = self.select_scalar(condition, check.root, neutral)?;
        }
        let scalar_checks =
            self.hoist_entry_checks(scalar_checks, start, measurement_prefix, call_prefix);
        if instructions.is_empty() && scalar_checks.is_empty() {
            return Ok(());
        }
        let mut returns = Vec::new();
        collect_runtime_returns(&instructions, &mut returns);
        let (exit_checks, scalar_checks): (Vec<_>, Vec<_>) = scalar_checks
            .into_vec()
            .into_iter()
            .partition(|check| returns.is_empty() && check.instruction_index == instructions.len());
        let scalar_checks = scalar_checks.into_boxed_slice();
        if self.instruction_count >= MAX_STATIC_CIRCUIT_INSTRUCTIONS {
            return Err(StaticCircuitError::Unsupported(format!(
                "more than {MAX_STATIC_CIRCUIT_INSTRUCTIONS} circuit instructions"
            )));
        }
        self.instruction_count += 1;
        self.instructions.push(StaticInstruction {
            opcode: "if".to_owned(),
            qubits: Box::new([]),
            parameters: Box::new([]),
            controls: Box::new([]),
            condition: Some(condition),
            regions: vec![
                StaticBlock {
                    scalar_checks,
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
        self.scalar_checks
            .extend(exit_checks.into_iter().map(|mut check| {
                check.instruction_index = self.instructions.len();
                check
            }));
        Ok(())
    }

    pub(super) fn record_expanded_loop_exit(
        &mut self,
        flow: &Flow,
    ) -> Result<(), StaticCircuitError> {
        if !matches!(flow.kind.as_str(), "break" | "continue") {
            return Ok(());
        }
        let Some(mut frame) = self.expanded_loops.pop() else {
            return Err(StaticCircuitError::Missing(
                "expanded loop exit scope".to_owned(),
            ));
        };
        let inactive = self.intern_scalar(CircuitScalarNode::Bool(false))?;
        frame.exit_values =
            self.merge_dynamic_if_values(frame.continuing, &flow.values, &frame.exit_values)?;
        if flow.kind == "break" {
            frame.running = self.select_scalar(frame.continuing, inactive, frame.running)?;
        }
        frame.continuing = inactive;
        self.expanded_loops.push(frame);
        Ok(())
    }

    pub(super) fn emit_if(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
    ) -> Result<OperationFlow, StaticCircuitError> {
        let adjoint_body = string_attribute(operation, "body_mode") == Some("adjoint");
        let condition_value = operands
            .first()
            .ok_or_else(|| StaticCircuitError::Missing("qcore.if condition".to_owned()))?;
        if let Some(condition) = self
            .static_value(condition_value)
            .and_then(|value| value.scalar())
            .map(static_truth)
        {
            return self.emit_static_if(operation, operands, condition, adjoint_body);
        }
        let condition = Self::scalar_value_identifier(condition_value, "qcore.if")?;
        if scalar_depends_on_parameter(condition, &self.scalars)
            && !scalar_depends_on_current_shot(condition, &self.scalars)
            && !scalar_depends_on_measurement(condition, &self.scalars)
        {
            let decision = self.host_dispatch_decision(condition)?;
            return self.emit_static_if(operation, operands, decision, adjoint_body);
        }
        if !scalar_depends_on_measurement(condition, &self.scalars)
            && !scalar_depends_on_current_shot(condition, &self.scalars)
        {
            return Err(StaticCircuitError::Unsupported(
                "dynamic qcore.if condition without a device measurement".to_owned(),
            ));
        }
        if !self.controls.is_empty() {
            return Err(StaticCircuitError::Unsupported(
                "measurement control inside a coherent controlled call".to_owned(),
            ));
        }
        self.emit_dynamic_if(operation, operands, condition, adjoint_body)
    }

    fn merge_expanded_loops(
        &mut self,
        condition: CircuitScalarId,
        when_true: &[ExpandedLoop],
        when_false: &[ExpandedLoop],
    ) -> Result<Vec<ExpandedLoop>, StaticCircuitError> {
        if when_true.len() != when_false.len() {
            return Err(StaticCircuitError::Missing("branch loop scopes".to_owned()));
        }
        when_true
            .iter()
            .zip(when_false)
            .map(|(when_true, when_false)| {
                Ok(ExpandedLoop {
                    running: self.select_scalar(
                        condition,
                        when_true.running,
                        when_false.running,
                    )?,
                    continuing: self.select_scalar(
                        condition,
                        when_true.continuing,
                        when_false.continuing,
                    )?,
                    exit_values: self.merge_dynamic_if_values(
                        condition,
                        &when_true.exit_values,
                        &when_false.exit_values,
                    )?,
                })
            })
            .collect()
    }

    fn merge_dynamic_if_flows(
        &mut self,
        condition: CircuitScalarId,
        captures: &[CircuitValue],
        flows: &[Flow],
        adjoint_body: bool,
    ) -> Result<OperationFlow, StaticCircuitError> {
        if flows.len() != 2
            || flows.iter().any(|flow| {
                !matches!(
                    flow.kind.as_str(),
                    "yield" | "return" | "break" | "continue" | "dynamic_exit"
                )
            })
        {
            return Err(StaticCircuitError::Unsupported(
                "dynamic qcore.if branch terminator".to_owned(),
            ));
        }
        let yielding = flows
            .iter()
            .filter(|flow| flow.kind == "yield")
            .collect::<Vec<_>>();
        if adjoint_body && yielding.len() != 2 {
            return Err(StaticCircuitError::Unsupported(
                "dynamic qcore.if branch terminator".to_owned(),
            ));
        }
        if adjoint_body {
            return Ok(OperationFlow::Values(captures.to_vec()));
        }
        match yielding.as_slice() {
            [when_true, when_false] => self
                .merge_dynamic_if_values(condition, &when_true.values, &when_false.values)
                .map(OperationFlow::Values),
            [flow] => Ok(OperationFlow::Values(flow.values.clone())),
            [] if flows.iter().all(|flow| flow.kind == "return") => self
                .merge_dynamic_if_values(condition, &flows[0].values, &flows[1].values)
                .map(|values| {
                    OperationFlow::Exit(Flow {
                        kind: "return".to_owned(),
                        values,
                    })
                }),
            [] if flows.iter().all(|flow| flow.kind != "return") => Ok(OperationFlow::Exit(Flow {
                kind: "dynamic_exit".to_owned(),
                values: Vec::new(),
            })),
            _ => Err(StaticCircuitError::Unsupported(
                "dynamic qcore.if branch terminator".to_owned(),
            )),
        }
    }

    fn emit_dynamic_if_branch(
        &mut self,
        region: &wire::RegionProto,
        captures: &[CircuitValue],
        adjoint_body: bool,
    ) -> Result<(StaticBlock, Flow), StaticCircuitError> {
        let block = region
            .blocks
            .first()
            .ok_or_else(|| StaticCircuitError::Missing("qcore.if branch".to_owned()))?;
        let start = self.instructions.len();
        let check_start = self.scalar_checks.len();
        let measurement_prefix = self.next_measurement;
        let call_prefix = self.next_call_value;
        let flow = self.emit_block(block, &HashMap::new(), captures)?;
        let instructions = if adjoint_body {
            self.take_adjoint_instructions(start)?
        } else {
            self.instructions.split_off(start)
        };
        let scalar_checks = self.take_scalar_checks(check_start, start);
        let scalar_checks =
            self.hoist_entry_checks(scalar_checks, start, measurement_prefix, call_prefix);
        Ok((
            StaticBlock {
                scalar_checks,
                instructions: instructions.into_boxed_slice(),
                return_value: None,
            },
            flow,
        ))
    }

    fn merge_dynamic_if_values(
        &mut self,
        condition: CircuitScalarId,
        when_true: &[CircuitValue],
        when_false: &[CircuitValue],
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        if when_true.len() != when_false.len() {
            return Err(dynamic_if_result_error());
        }
        when_true
            .iter()
            .zip(when_false)
            .map(|(when_true, when_false)| {
                self.merge_dynamic_if_value(condition, when_true, when_false)
            })
            .collect()
    }

    pub(super) fn merge_dynamic_if_value(
        &mut self,
        condition: CircuitScalarId,
        when_true: &CircuitValue,
        when_false: &CircuitValue,
    ) -> Result<CircuitValue, StaticCircuitError> {
        if let Some(CircuitScalarNode::Bool(selected)) = self.scalar_node(condition) {
            return Ok(if *selected { when_true } else { when_false }.clone());
        }
        if when_true == when_false {
            return Ok(when_true.clone());
        }
        match (when_true, when_false) {
            (CircuitValue::Scalar(when_true), CircuitValue::Scalar(when_false)) => {
                let true_type = self
                    .scalar_node(*when_true)
                    .map(CircuitScalarNode::scalar_type);
                let false_type = self
                    .scalar_node(*when_false)
                    .map(CircuitScalarNode::scalar_type);
                if true_type.is_none() || true_type != false_type {
                    return Err(dynamic_if_result_error());
                }
                let identifier = self.intern_scalar(CircuitScalarNode::Apply {
                    opcode: "classical.select".to_owned(),
                    result_type: true_type.expect("checked equal scalar types"),
                    attributes: Box::new([]),
                    operands: vec![condition, *when_true, *when_false].into_boxed_slice(),
                })?;
                Ok(CircuitValue::Scalar(identifier))
            }
            (CircuitValue::Aggregate(when_true), CircuitValue::Aggregate(when_false)) => self
                .merge_dynamic_if_values(condition, when_true, when_false)
                .map(|values| CircuitValue::Aggregate(values.into_boxed_slice())),
            _ => Err(dynamic_if_result_error()),
        }
    }

    fn emit_static_if(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
        condition: bool,
        adjoint_body: bool,
    ) -> Result<OperationFlow, StaticCircuitError> {
        let region = operation
            .regions
            .get(usize::from(!condition))
            .and_then(|region| region.blocks.first())
            .ok_or_else(|| StaticCircuitError::Missing("qcore.if branch".to_owned()))?;
        let instruction_start = self.instructions.len();
        let flow = self.emit_block(
            region,
            &HashMap::new(),
            operands.get(1..).unwrap_or_default(),
        )?;
        if flow.kind != "yield" {
            if adjoint_body {
                return Err(StaticCircuitError::Unsupported(format!(
                    "adjoint qcore.if branch terminator {:?}",
                    flow.kind
                )));
            }
            return Ok(OperationFlow::Exit(flow));
        }
        if adjoint_body {
            let inverse = self.take_adjoint_instructions(instruction_start)?;
            self.instructions.extend(inverse);
            return Ok(OperationFlow::Values(
                operands.get(1..).unwrap_or_default().to_vec(),
            ));
        }
        Ok(OperationFlow::Values(flow.values))
    }

    fn emit_static_loop_block(
        &mut self,
        block: &wire::BlockProto,
        arguments: &[CircuitValue],
    ) -> Result<Flow, StaticCircuitError> {
        self.emit_block(block, &HashMap::new(), arguments)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Keep structured-loop eligibility and exact fallback together"
    )]
    pub(super) fn emit_for(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
    ) -> Result<OperationFlow, StaticCircuitError> {
        let [lower, upper, stride] = self.static_for_bounds(operands)?;
        let trip_count = static_range_len(lower, upper, stride)
            .ok_or_else(|| StaticCircuitError::Missing("non-zero qcore.for step".to_owned()))?;
        if trip_count > MAX_STATIC_LOOP_ITERATIONS {
            return Err(StaticCircuitError::Unsupported(format!(
                "qcore.for expansion of {trip_count} iterations"
            )));
        }
        let reverse = bool_attribute(operation, "reverse").unwrap_or(false);
        let adjoint_body = string_attribute(operation, "body_mode") == Some("adjoint");
        let body = operation
            .regions
            .first()
            .and_then(|region| region.blocks.first())
            .ok_or_else(|| StaticCircuitError::Missing("qcore.for body".to_owned()))?;
        let mut carries = operands.get(3..).unwrap_or_default().to_vec();
        if trip_count > 0
            && self.lowering.capabilities.supports_native_for()
            && operands.get(..3).is_some_and(|bounds| {
                bounds
                    .iter()
                    .all(|value| !circuit_value_depends_on_parameter(value, &self.scalars))
            })
            && (native_for_body_eligible(operation, body)
                || (self
                    .lowering
                    .capabilities
                    .contains(RealizationCapabilities::INDEXED_FOR)
                    && structured_for_body_eligible(operation, body)))
        {
            if !self
                .lowering
                .capabilities
                .contains(RealizationCapabilities::INDEXED_FOR)
            {
                return self.emit_native_for(body, operands, &carries, reverse, adjoint_body);
            }
            // Bound the aggregate cost of copying prefixes for speculative loops.
            let work = self.instruction_count as u128
                + self.scalars.len() as u128
                + self.functions.len() as u128
                + u128::from(self.next_wire);
            self.loop_projection_work = self.loop_projection_work.saturating_add(work);
            if self.loop_projection_work <= MAX_STATIC_CIRCUIT_INSTRUCTIONS as u128 {
                // Type IDs are append-only. Move their arena through the trial so
                // speculating on a loop only copies the existing circuit state.
                let parameter_types = std::mem::take(&mut self.parameter_types);
                let mut candidate = self.clone();
                candidate.parameter_types = parameter_types;
                if let Ok(flow) =
                    candidate.emit_native_for(body, operands, &carries, reverse, adjoint_body)
                {
                    *self = candidate;
                    return Ok(flow);
                }
                self.parameter_types = candidate.parameter_types;
            }
        }
        let mut broke = false;
        let mut running = self.intern_scalar(CircuitScalarNode::Bool(true))?;
        for position in 0..trip_count {
            let logical_position = if reverse {
                trip_count - position - 1
            } else {
                position
            };
            let index = static_loop_index(lower, stride, logical_position)?;
            let mut arguments = Vec::with_capacity(carries.len() + 1);
            let index = self.intern_scalar(CircuitScalarNode::Int(index))?;
            arguments.push(CircuitValue::Scalar(index));
            arguments.extend(carries.iter().cloned());
            let instruction_start = self.instructions.len();
            self.expanded_loops.push(ExpandedLoop {
                running,
                continuing: running,
                exit_values: carries.clone(),
            });
            let flow = self.emit_static_loop_block(body, &arguments)?;
            let frame = self
                .expanded_loops
                .pop()
                .ok_or_else(|| StaticCircuitError::Missing("expanded loop scope".to_owned()))?;
            running = frame.running;
            if adjoint_body && !matches!(flow.kind.as_str(), "yield" | "continue") {
                return Err(StaticCircuitError::Unsupported(format!(
                    "adjoint qcore.for body terminator {:?}",
                    flow.kind
                )));
            }
            match flow.kind.as_str() {
                "yield" => {
                    if adjoint_body {
                        let inverse = self.take_adjoint_instructions(instruction_start)?;
                        self.instructions.extend(inverse);
                    } else {
                        carries = self.merge_dynamic_if_values(
                            frame.continuing,
                            &flow.values,
                            &frame.exit_values,
                        )?;
                    }
                }
                "break" | "continue" | "dynamic_exit" => {
                    if adjoint_body {
                        let inverse = self.take_adjoint_instructions(instruction_start)?;
                        self.instructions.extend(inverse);
                    } else {
                        carries = frame.exit_values;
                    }
                    if matches!(
                        self.scalar_node(running),
                        Some(CircuitScalarNode::Bool(false))
                    ) {
                        broke = true;
                        break;
                    }
                }
                kind => {
                    if kind == "return" {
                        return Ok(OperationFlow::Exit(flow));
                    }
                    return Err(StaticCircuitError::Unsupported(format!(
                        "qcore.for body terminator {kind:?}"
                    )));
                }
            }
        }
        if !broke
            && let Some(otherwise) = operation
                .regions
                .get(1)
                .and_then(|region| region.blocks.first())
        {
            if adjoint_body {
                return Ok(OperationFlow::Values(carries));
            }
            let start = self.instructions.len();
            let check_start = self.scalar_checks.len();
            let measurement_prefix = self.next_measurement;
            let call_prefix = self.next_call_value;
            let guarded = !matches!(
                self.scalar_node(running),
                Some(CircuitScalarNode::Bool(true))
            );
            if guarded {
                self.measurement_guards.push((running, true));
            }
            let flow = self.emit_block(otherwise, &HashMap::new(), &carries);
            if guarded {
                self.measurement_guards.pop();
            }
            let flow = flow?;
            self.guard_instructions(start, check_start, running, measurement_prefix, call_prefix)?;
            if flow.kind != "yield" {
                if flow.kind == "return" {
                    if !matches!(
                        self.scalar_node(running),
                        Some(CircuitScalarNode::Bool(true))
                    ) {
                        return Err(StaticCircuitError::Unsupported(
                            "path-dependent qcore.for else return".to_owned(),
                        ));
                    }
                    return Ok(OperationFlow::Exit(flow));
                }
                return Err(StaticCircuitError::Unsupported(format!(
                    "qcore.for else terminator {:?}",
                    flow.kind
                )));
            }
            carries = self.merge_dynamic_if_values(running, &flow.values, &carries)?;
        }
        Ok(OperationFlow::Values(carries))
    }

    pub(super) fn emit_while(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
    ) -> Result<OperationFlow, StaticCircuitError> {
        let mut carries = operands.to_vec();
        let mut iterations = 0;
        loop {
            let flow = self.emit_static_loop_block(&operation.regions[0].blocks[0], &carries)?;
            let test = flow
                .values
                .first()
                .and_then(|value| self.static_value(value))
                .and_then(|value| value.scalar())
                .map(static_truth);
            carries = flow.values[1..].to_vec();
            match test {
                Some(false) => {
                    let flow =
                        self.emit_static_loop_block(&operation.regions[2].blocks[0], &carries)?;
                    return Ok(if flow.kind == "yield" {
                        OperationFlow::Values(flow.values)
                    } else {
                        OperationFlow::Exit(flow)
                    });
                }
                Some(true) => {}
                None => {
                    let id = Self::scalar_value_identifier(&flow.values[0], "qcore.while")?;
                    if scalar_depends_on_parameter(id, &self.scalars)
                        && !scalar_depends_on_measurement(id, &self.scalars)
                    {
                        return Err(StaticCircuitError::LaunchMaterialization(
                            "qcore.while condition".to_owned(),
                        ));
                    }
                    return Err(StaticCircuitError::Unsupported(
                        "dynamic qcore.while condition requires runtime loop support".to_owned(),
                    ));
                }
            }
            if iterations >= MAX_STATIC_LOOP_ITERATIONS {
                return Err(StaticCircuitError::Unsupported(
                    "qcore.while expansion exceeds iteration budget".to_owned(),
                ));
            }
            iterations += 1;
            let flow = self.emit_static_loop_block(&operation.regions[1].blocks[0], &carries)?;
            match flow.kind.as_str() {
                "yield" | "continue" => carries = flow.values,
                "break" => return Ok(OperationFlow::Values(flow.values)),
                "return" => return Ok(OperationFlow::Exit(flow)),
                kind => {
                    return Err(StaticCircuitError::Unsupported(format!(
                        "qcore.while body terminator {kind:?}"
                    )));
                }
            }
        }
    }

    fn emit_native_for(
        &mut self,
        body: &wire::BlockProto,
        operands: &[CircuitValue],
        carries: &[CircuitValue],
        reverse: bool,
        adjoint_body: bool,
    ) -> Result<OperationFlow, StaticCircuitError> {
        let [lower, upper, stride] = operands
            .get(..3)
            .ok_or_else(|| StaticCircuitError::Missing("native qcore.for bounds".to_owned()))?
        else {
            return Err(StaticCircuitError::Missing(
                "native qcore.for bounds".to_owned(),
            ));
        };
        let bounds = [
            Self::scalar_value_identifier(lower, "qcore.for")?,
            Self::scalar_value_identifier(upper, "qcore.for")?,
            Self::scalar_value_identifier(stride, "qcore.for")?,
        ];
        let mut arguments = Vec::with_capacity(carries.len() + 1);
        let index = if self
            .lowering
            .capabilities
            .contains(RealizationCapabilities::INDEXED_FOR)
        {
            let index = self.next_loop_index;
            self.next_loop_index = index.checked_add(1).ok_or(StaticCircuitError::Overflow)?;
            Some(self.intern_scalar(CircuitScalarNode::LoopIndex(index))?)
        } else {
            None
        };
        arguments.push(CircuitValue::Scalar(index.unwrap_or(bounds[0])));
        arguments.extend(carries.iter().cloned());
        let start = self.instructions.len();
        let start_wire = self.next_wire;
        let start_measurement = self.next_measurement;
        let start_workspace = self.schoolbook_workspace.len();
        let start_scalar = self.scalars.len();
        let check_start = self.scalar_checks.len();
        let call_prefix = self.next_call_value;
        let flow = self.emit_static_loop_block(body, &arguments)?;
        let scratch_growth = u64::try_from(self.schoolbook_workspace.len() - start_workspace)
            .map_err(|_| StaticCircuitError::Overflow)?;
        let integer_index_arithmetic = self.scalars[start_scalar..].iter().any(|node| {
            matches!(node, CircuitScalarNode::Apply { result_type: CircuitScalarType::Int, operands, .. }
                if operands.iter().any(|operand| scalar_depends_on_loop_index(*operand, &self.scalars)))
        });
        if flow.kind != "yield"
            || flow.values != carries
            || self.next_wire.checked_sub(start_wire) != Some(scratch_growth)
            || self.next_measurement != start_measurement
            || !coherent_instructions(&self.instructions[start..])
            || integer_index_arithmetic
        {
            return Err(StaticCircuitError::Unsupported(
                "native qcore.for body must preserve its circuit carries".to_owned(),
            ));
        }
        let scalar_checks = self.take_unconsumed_gate_checks(check_start, start);
        let scalar_checks =
            self.hoist_entry_checks(scalar_checks, start, start_measurement, call_prefix);
        if adjoint_body && !scalar_checks.is_empty() {
            return Err(StaticCircuitError::Unsupported(
                "ordered classical checks inside an adjoint loop".to_owned(),
            ));
        }
        let instructions = if adjoint_body {
            self.take_adjoint_instructions(start)?
        } else {
            self.instructions.split_off(start)
        };
        // Require an exactly representable reverse range before retaining it.
        let reversed = self.reverse_for_bounds(&bounds)?;
        let bounds = if reverse { reversed } else { bounds };
        if self.instruction_count >= MAX_STATIC_CIRCUIT_INSTRUCTIONS {
            return Err(StaticCircuitError::Unsupported(format!(
                "more than {MAX_STATIC_CIRCUIT_INSTRUCTIONS} circuit instructions"
            )));
        }
        self.instruction_count += 1;
        self.instructions.push(StaticInstruction {
            opcode: "for".to_owned(),
            qubits: Box::new([]),
            parameters: bounds
                .into_iter()
                .chain(index)
                .map(CircuitParameter::Scalar)
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            controls: Box::new([]),
            condition: None,
            regions: vec![StaticBlock {
                scalar_checks,
                instructions: instructions.into_boxed_slice(),
                return_value: None,
            }]
            .into_boxed_slice(),
        });
        Ok(OperationFlow::Values(carries.to_vec()))
    }

    pub(super) fn reverse_for_bounds(
        &mut self,
        bounds: &[CircuitScalarId; 3],
    ) -> Result<[CircuitScalarId; 3], StaticCircuitError> {
        let values = bounds.map(CircuitValue::Scalar);
        let [lower, upper, stride] = self.static_for_bounds(&values)?;
        let count = static_range_len(lower, upper, stride).ok_or(StaticCircuitError::Overflow)?;
        let last = static_loop_index(lower, stride, count.saturating_sub(1))?;
        let stop = lower
            .checked_sub(stride)
            .ok_or(StaticCircuitError::Overflow)?;
        let reverse_stride = stride.checked_neg().ok_or(StaticCircuitError::Overflow)?;
        Ok([
            self.intern_scalar(CircuitScalarNode::Int(last))?,
            self.intern_scalar(CircuitScalarNode::Int(stop))?,
            self.intern_scalar(CircuitScalarNode::Int(reverse_stride))?,
        ])
    }

    fn static_for_bounds(&self, operands: &[CircuitValue]) -> Result<[i64; 3], StaticCircuitError> {
        let bounds = operands
            .get(..3)
            .ok_or_else(|| StaticCircuitError::Missing("qcore.for bounds".to_owned()))?;
        let mut values = [0_i64; 3];
        for (index, value) in bounds.iter().enumerate() {
            values[index] = self.static_int(value).ok_or_else(|| {
                if circuit_value_depends_on_parameter(value, &self.scalars) {
                    StaticCircuitError::LaunchMaterialization("qcore.for bounds".to_owned())
                } else {
                    StaticCircuitError::Unsupported("non-static qcore.for bounds".to_owned())
                }
            })?;
        }
        Ok(values)
    }
}

fn static_loop_index(
    lower: i64,
    stride: i64,
    logical_position: u128,
) -> Result<i64, StaticCircuitError> {
    let offset = i128::try_from(logical_position)
        .ok()
        .and_then(|position| position.checked_mul(i128::from(stride)))
        .ok_or(StaticCircuitError::Overflow)?;
    i128::from(lower)
        .checked_add(offset)
        .and_then(|value| i64::try_from(value).ok())
        .ok_or(StaticCircuitError::Overflow)
}

fn structured_for_body_eligible(operation: &wire::OperationProto, body: &wire::BlockProto) -> bool {
    let identity_else = operation
        .regions
        .get(1)
        .and_then(|region| region.blocks.first())
        .is_none_or(|otherwise| {
            otherwise.operations.is_empty()
                && otherwise.terminator.as_ref().is_some_and(|term| {
                    term.kind == "yield"
                        && term.operands
                            == otherwise
                                .arguments
                                .iter()
                                .map(|arg| arg.id)
                                .collect::<Vec<_>>()
                })
        });
    identity_else
        && body
            .terminator
            .as_ref()
            .is_some_and(|term| term.kind == "yield")
        && body.operations.iter().all(|item| {
            (item.opcode == "qcore.for"
                && item
                    .regions
                    .first()
                    .and_then(|region| region.blocks.first())
                    .is_some_and(|body| structured_for_body_eligible(item, body)))
                || (item.regions.is_empty()
                    && (matches!(
                        item.opcode.as_str(),
                        "qcore.constant"
                            | "qcore.stage_lift"
                            | "qcore.reshape"
                            | "qcore.tuple"
                            | "qcore.unpack"
                            | "qcore.call"
                            | "qcore.control_call"
                            | "qcore.adjoint_call"
                            | "qcore.select_call"
                            | "qcore.phase_by"
                            | "qcore.xor_by"
                            | "qcore.permute_by"
                            | "classical.add"
                            | "classical.sub"
                            | "classical.mul"
                            | "classical.truediv"
                            | "classical.neg"
                    ) || QuantumOpcode::parse_name(item.opcode.trim_start_matches("quantum."))
                        .is_some_and(|opcode| opcode.exact_adjoint().is_some())))
        })
}

fn native_for_body_eligible(operation: &wire::OperationProto, body: &wire::BlockProto) -> bool {
    const COHERENT_OPCODES: &[&str] = &[
        "qcore.constant",
        "qcore.stage_lift",
        "quantum.ccx",
        "quantum.cp",
        "quantum.cx",
        "quantum.cz",
        "quantum.global_phase",
        "quantum.h",
        "quantum.p",
        "quantum.rx",
        "quantum.ry",
        "quantum.rz",
        "quantum.rzz",
        "quantum.s",
        "quantum.sdg",
        "quantum.swap",
        "quantum.t",
        "quantum.tdg",
        "quantum.x",
        "quantum.y",
        "quantum.z",
    ];
    let Some(index) = body.arguments.first().map(|value| value.id) else {
        return false;
    };
    let dependent = std::collections::HashSet::from([index]);
    for item in &body.operations {
        if !COHERENT_OPCODES.contains(&item.opcode.as_str())
            || !item.regions.is_empty()
            || item
                .operands
                .iter()
                .any(|operand| dependent.contains(operand))
        {
            return false;
        }
    }
    let identity_else = operation
        .regions
        .get(1)
        .and_then(|region| region.blocks.first())
        .is_none_or(|otherwise| {
            otherwise.operations.is_empty()
                && otherwise.terminator.as_ref().is_some_and(|terminator| {
                    terminator.kind == "yield"
                        && terminator.operands
                            == otherwise
                                .arguments
                                .iter()
                                .map(|argument| argument.id)
                                .collect::<Vec<_>>()
                })
        });
    body.terminator
        .as_ref()
        .is_some_and(|terminator| terminator.kind == "yield")
        && identity_else
}
