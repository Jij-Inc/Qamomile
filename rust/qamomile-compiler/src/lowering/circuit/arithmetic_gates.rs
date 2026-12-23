//! Arithmetic realization and workspace emission over shared wire ownership.
//!
//! The parent owns the lowerer state, dispatch and projection limits.

use crate::lowering::arithmetic::plan_addition;
use crate::lowering::arithmetic_permutation::{ArithmeticOperation, plan_arithmetic_permutation};
use crate::lowering::modular_realization::{
    ModularGatePlan, ModularRealizationPlan, ModularRequest, plan_mod_multi_pow, plan_mod_pow,
    plan_schoolbook_mod_mul, plan_schoolbook_mod_mul_add,
};
use crate::lowering::realization::{
    ConfiguredRealization, Realization, RealizationCapabilities, RealizationError,
    RealizationFamily,
};
use crate::types::{SemanticType, TypeArena};
use crate::wire;
use std::sync::Arc;

use super::{
    CircuitDefinition, CircuitParameter, CircuitScalarNode, CircuitValue, StaticCircuitError,
    StaticLowerer, require_wires,
};

impl StaticLowerer<'_> {
    pub(super) fn emit_addition(
        &mut self,
        operands: &[CircuitValue],
        inverse: bool,
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        let state = require_wires(operands.first(), "quantum.add_into")?;
        let plan = plan_addition(state.len() as u64, self.lowering)?;
        self.realizations
            .insert(ConfiguredRealization::exact(plan.realization()));
        let plan = if inverse { plan.into_adjoint() } else { plan };
        for step in plan.into_steps() {
            let select = |indices: &[u64]| {
                indices
                    .iter()
                    .map(|index| {
                        let index =
                            usize::try_from(*index).map_err(|_| StaticCircuitError::Overflow)?;
                        state
                            .get(index)
                            .copied()
                            .ok_or(StaticCircuitError::Realization(
                                crate::RealizationError::AdditionWidth,
                            ))
                    })
                    .collect::<Result<Vec<_>, StaticCircuitError>>()
            };
            let qubits = select(step.indices())?;
            let controls = select(step.controls())?;
            let parameters = match step.angle() {
                Some(angle) => vec![CircuitParameter::Scalar(
                    self.intern_scalar(CircuitScalarNode::RealBits(angle.to_bits()))?,
                )],
                None => Vec::new(),
            };
            let saved = if step.inherits_controls() {
                None
            } else {
                Some(std::mem::take(&mut self.controls))
            };
            let outer = self.controls.len();
            self.controls.extend(controls);
            let result = self.push_instruction(step.gate().as_str(), qubits, parameters);
            self.controls.truncate(outer);
            if let Some(saved) = saved {
                self.controls = saved;
            }
            result?;
        }
        Ok(vec![CircuitValue::Wires(Arc::clone(state))])
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Keep arithmetic realization selection and emission in one dispatch"
    )]
    pub(super) fn emit_arithmetic_permutation(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        let state = require_wires(operands.first(), &operation.opcode)?;
        let constants = operands
            .iter()
            .skip(1)
            .map(|value| {
                self.static_int(value).ok_or_else(|| {
                    StaticCircuitError::Unsupported(format!(
                        "{} requires specialized Const integers",
                        operation.opcode
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        if matches!(
            operation.opcode.as_str(),
            "quantum.mod_mul_add" | "quantum.mod_mul_sub"
        ) {
            let [modulus] = constants.as_slice() else {
                return Err(StaticCircuitError::Realization(
                    crate::RealizationError::ArithmeticParameters,
                ));
            };
            let width = self
                .coherent_partitions
                .get(state.as_ref())
                .and_then(|widths| match widths.as_ref() {
                    [accumulator, left, right] if accumulator == left && left == right => {
                        Some(*accumulator)
                    }
                    _ => None,
                })
                .or_else(|| (state.len() % 3 == 0).then_some(state.len() / 3))
                .filter(|width| *width > 0)
                .ok_or(StaticCircuitError::Realization(
                    crate::RealizationError::ArithmeticWidth,
                ))?;
            if self.try_deferred_modular(
                state,
                ModularRequest::MultiplyAdd {
                    width: width as u64,
                    modulus: *modulus,
                    inverse: operation.opcode == "quantum.mod_mul_sub",
                    capabilities: self.lowering.capabilities,
                },
            )? {
                return Ok(vec![CircuitValue::Wires(Arc::clone(state))]);
            }
            let plan = plan_schoolbook_mod_mul_add(
                u64::try_from(width).map_err(|_| StaticCircuitError::Overflow)?,
                *modulus,
                operation.opcode == "quantum.mod_mul_sub",
                u64::try_from(self.controls.len()).map_err(|_| StaticCircuitError::Overflow)?,
                self.lowering.capabilities,
            )?;
            self.emit_modular_gate_plan(state, plan)?;
            self.realizations.insert(ConfiguredRealization::exact(
                Realization::ModMulAddSchoolbookRipple,
            ));
            return Ok(vec![CircuitValue::Wires(Arc::clone(state))]);
        }
        if matches!(
            operation.opcode.as_str(),
            "quantum.mod_mul" | "quantum.mod_div"
        ) && self.lowering.select(RealizationFamily::ModMul).kind()
            == Realization::ModMulSchoolbookRipple
        {
            let [factor, modulus] = constants.as_slice() else {
                return Err(StaticCircuitError::Realization(
                    crate::RealizationError::ArithmeticParameters,
                ));
            };
            if self.try_deferred_modular(
                state,
                ModularRequest::Multiply {
                    width: state.len() as u64,
                    factor: *factor,
                    modulus: *modulus,
                    inverse: operation.opcode == "quantum.mod_div",
                    capabilities: self.lowering.capabilities,
                },
            )? {
                return Ok(vec![CircuitValue::Wires(Arc::clone(state))]);
            }
            let plan = plan_schoolbook_mod_mul(
                u64::try_from(state.len()).map_err(|_| StaticCircuitError::Overflow)?,
                *factor,
                *modulus,
                operation.opcode == "quantum.mod_div",
                u64::try_from(self.controls.len()).map_err(|_| StaticCircuitError::Overflow)?,
                self.lowering.capabilities,
            )?;
            self.emit_modular_gate_plan(state, plan)?;
            self.realizations.insert(ConfiguredRealization::exact(
                Realization::ModMulSchoolbookRipple,
            ));
            return Ok(vec![CircuitValue::Wires(Arc::clone(state))]);
        }
        let arithmetic = ArithmeticOperation::try_from(operation.opcode.as_str())?;
        if self
            .lowering
            .capabilities
            .contains(RealizationCapabilities::COHERENT_REGIONS)
        {
            let recipe =
                crate::lowering::arithmetic_permutation::CheckedArithmeticPermutation::new(
                    arithmetic,
                    state.len() as u64,
                    &constants,
                )?;
            self.realizations.insert(ConfiguredRealization::exact(
                Realization::ArithmeticPortable,
            ));
            let definition = self
                .arithmetic_definitions
                .entry(recipe.clone())
                .or_insert_with(|| CircuitDefinition::arithmetic(state.len() as u64, recipe))
                .clone();
            self.push_instruction(
                "deferred",
                state.iter().copied(),
                [CircuitParameter::Definition(definition)],
            )?;
            return Ok(vec![CircuitValue::Wires(Arc::clone(state))]);
        }
        let plan = plan_arithmetic_permutation(arithmetic, state.len() as u64, &constants, false)?;
        self.realizations
            .insert(ConfiguredRealization::exact(plan.realization()));
        for step in plan.into_steps() {
            let target = state
                .get(usize::try_from(step.indices()[0]).map_err(|_| StaticCircuitError::Overflow)?)
                .copied()
                .ok_or(StaticCircuitError::Realization(
                    crate::RealizationError::ArithmeticWidth,
                ))?;
            let controls = step
                .controls()
                .iter()
                .map(|index| {
                    state
                        .get(usize::try_from(*index).map_err(|_| StaticCircuitError::Overflow)?)
                        .copied()
                        .ok_or(StaticCircuitError::Realization(
                            crate::RealizationError::ArithmeticWidth,
                        ))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let outer = self.controls.len();
            self.controls.extend(controls);
            debug_assert!(step.angle().is_none());
            debug_assert!(step.inherits_controls());
            let emitted = self.push_instruction(step.gate().as_str(), [target], []);
            self.controls.truncate(outer);
            emitted?;
        }
        Ok(vec![CircuitValue::Wires(Arc::clone(state))])
    }

    pub(super) fn emit_mod_pow(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        let state = require_wires(operands.first(), &operation.opcode)?;
        let constants = operands
            .get(1..)
            .unwrap_or_default()
            .iter()
            .map(|value| {
                self.static_int(value).ok_or_else(|| {
                    StaticCircuitError::Unsupported(format!(
                        "{} requires specialized Const integers",
                        operation.opcode
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let [base, modulus] = constants.as_slice() else {
            return Err(StaticCircuitError::Realization(
                crate::RealizationError::ArithmeticParameters,
            ));
        };
        let (target_width, exponent_width) = self
            .coherent_partitions
            .get(state.as_ref())
            .and_then(|widths| match widths.as_ref() {
                [target, exponent] => Some((*target, *exponent)),
                _ => None,
            })
            .map_or_else(
                || mod_pow_widths(self.operation_result_type(operation)?.as_ref()),
                Ok,
            )?;
        if state.len() != target_width + exponent_width {
            return Err(StaticCircuitError::Realization(
                crate::RealizationError::ArithmeticWidth,
            ));
        }
        let realization = self.lowering.select(RealizationFamily::ModPow);
        if realization.kind() != Realization::ModPowNative
            && self.try_deferred_modular(
                state,
                ModularRequest::Power {
                    target_width: target_width as u64,
                    exponent_width: exponent_width as u64,
                    base: *base,
                    modulus: *modulus,
                    inverse: operation.opcode == "quantum.mod_pow_inverse",
                    config: self.lowering,
                },
            )?
        {
            self.realizations.insert(realization);
            return Ok(vec![CircuitValue::Wires(Arc::clone(state))]);
        }
        let plan = plan_mod_pow(
            u64::try_from(target_width).map_err(|_| StaticCircuitError::Overflow)?,
            u64::try_from(exponent_width).map_err(|_| StaticCircuitError::Overflow)?,
            *base,
            *modulus,
            operation.opcode == "quantum.mod_pow_inverse",
            u64::try_from(self.controls.len()).map_err(|_| StaticCircuitError::Overflow)?,
            self.lowering,
        )?;
        match plan {
            ModularRealizationPlan::PreserveNative(_) => {
                let target_width = self.intern_scalar(CircuitScalarNode::Int(
                    i64::try_from(target_width).map_err(|_| StaticCircuitError::Overflow)?,
                ))?;
                let exponent_width = self.intern_scalar(CircuitScalarNode::Int(
                    i64::try_from(exponent_width).map_err(|_| StaticCircuitError::Overflow)?,
                ))?;
                let base = self.intern_scalar(CircuitScalarNode::Int(*base))?;
                let modulus = self.intern_scalar(CircuitScalarNode::Int(*modulus))?;
                self.push_instruction(
                    operation.opcode.trim_start_matches("quantum."),
                    state.iter().copied(),
                    [
                        CircuitParameter::Scalar(target_width),
                        CircuitParameter::Scalar(exponent_width),
                        CircuitParameter::Scalar(base),
                        CircuitParameter::Scalar(modulus),
                    ],
                )?;
            }
            ModularRealizationPlan::Gates(plan) => {
                self.emit_modular_gate_plan(state, plan)?;
            }
        }
        self.realizations.insert(realization);
        Ok(vec![CircuitValue::Wires(Arc::clone(state))])
    }

    pub(super) fn emit_mod_multi_pow(
        &mut self,
        operation: &wire::OperationProto,
        operands: &[CircuitValue],
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        let state = require_wires(operands.first(), &operation.opcode)?;
        let bases = match operands.get(1) {
            Some(CircuitValue::Aggregate(values)) => values
                .iter()
                .map(|value| {
                    self.static_int(value).ok_or_else(|| {
                        StaticCircuitError::Unsupported(format!(
                            "{} requires specialized Const bases",
                            operation.opcode
                        ))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?,
            _ => {
                return Err(StaticCircuitError::Unsupported(format!(
                    "{} requires a specialized Const base vector",
                    operation.opcode
                )));
            }
        };
        let constants = operands
            .get(2..)
            .unwrap_or_default()
            .iter()
            .map(|value| {
                self.static_int(value).ok_or_else(|| {
                    StaticCircuitError::Unsupported(format!(
                        "{} requires specialized Const integers",
                        operation.opcode
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let [base_width, modulus, coordinate_width] = constants.as_slice() else {
            return Err(StaticCircuitError::Realization(
                crate::RealizationError::ArithmeticParameters,
            ));
        };
        let (coordinate_total, target_width) = self
            .coherent_partitions
            .get(state.as_ref())
            .and_then(|widths| match widths.as_ref() {
                [coordinates, target] => Some((*coordinates, *target)),
                _ => None,
            })
            .map_or_else(
                || mod_multi_pow_widths(self.operation_result_type(operation)?.as_ref()),
                Ok,
            )?;
        let coordinate_width = usize::try_from(*coordinate_width)
            .ok()
            .filter(|width| *width > 0)
            .ok_or(StaticCircuitError::Realization(
                crate::RealizationError::ArithmeticWidth,
            ))?;
        if state.len() != coordinate_total + target_width
            || bases
                .len()
                .checked_mul(coordinate_width)
                .ok_or(StaticCircuitError::Overflow)?
                != coordinate_total
        {
            return Err(StaticCircuitError::Realization(
                crate::RealizationError::ArithmeticWidth,
            ));
        }
        if self.try_deferred_modular(
            state,
            ModularRequest::MultiPower {
                coordinate_count: bases.len() as u64,
                coordinate_width: coordinate_width as u64,
                target_width: target_width as u64,
                base_width: u64::try_from(*base_width).map_err(|_| {
                    StaticCircuitError::Realization(RealizationError::ArithmeticWidth)
                })?,
                bases: bases.clone().into_boxed_slice(),
                modulus: *modulus,
                inverse: operation.opcode == "quantum.mod_multi_pow_inverse",
                config: self.lowering,
            },
        )? {
            return Ok(vec![CircuitValue::Wires(Arc::clone(state))]);
        }
        let plan = plan_mod_multi_pow(
            u64::try_from(bases.len()).map_err(|_| StaticCircuitError::Overflow)?,
            u64::try_from(coordinate_width).map_err(|_| StaticCircuitError::Overflow)?,
            u64::try_from(target_width).map_err(|_| StaticCircuitError::Overflow)?,
            u64::try_from(*base_width).map_err(|_| {
                StaticCircuitError::Realization(crate::RealizationError::ArithmeticWidth)
            })?,
            &bases,
            *modulus,
            operation.opcode == "quantum.mod_multi_pow_inverse",
            u64::try_from(self.controls.len()).map_err(|_| StaticCircuitError::Overflow)?,
            self.lowering,
        )?;
        let realization = ConfiguredRealization::exact(plan.realization());
        self.emit_modular_gate_plan(state, plan)?;
        self.realizations.insert(realization);
        Ok(vec![CircuitValue::Wires(Arc::clone(state))])
    }

    fn try_deferred_modular(
        &mut self,
        state: &[u64],
        request: ModularRequest,
    ) -> Result<bool, StaticCircuitError> {
        if !self
            .lowering
            .capabilities
            .contains(RealizationCapabilities::COHERENT_REGIONS)
            || !self.controls.is_empty()
        {
            return Ok(false);
        }
        if let Some((definition, scratch_width)) = self.modular_definitions.get(&request).cloned() {
            let scratch = self.schoolbook_workspace(scratch_width)?;
            self.push_instruction(
                "deferred",
                state.iter().chain(&scratch).copied(),
                [CircuitParameter::Definition(definition)],
            )?;
            return Ok(true);
        }
        let checked = request.clone().check()?;
        if !checked.is_unitary() {
            return Ok(false);
        }
        let plan = checked.metadata();
        if plan.state_width() != state.len() as u64 {
            return Err(StaticCircuitError::Realization(
                RealizationError::ArithmeticWidth,
            ));
        }
        self.realizations
            .insert(ConfiguredRealization::exact(plan.realization()));
        self.realizations.extend(
            plan.child_realizations()
                .iter()
                .copied()
                .map(ConfiguredRealization::exact),
        );
        let scratch = self.schoolbook_workspace(
            usize::try_from(plan.scratch_width()).map_err(|_| StaticCircuitError::Overflow)?,
        )?;
        let wires = state.iter().chain(&scratch).copied().collect::<Vec<_>>();
        let definition = CircuitDefinition::modular(wires.len() as u64, checked);
        self.modular_definitions
            .insert(request, (definition.clone(), scratch.len()));
        self.push_instruction(
            "deferred",
            wires,
            [CircuitParameter::Definition(definition)],
        )?;
        Ok(true)
    }

    fn emit_modular_gate_plan(
        &mut self,
        state: &[u64],
        plan: ModularGatePlan,
    ) -> Result<(), StaticCircuitError> {
        if plan.state_width()
            != u64::try_from(state.len()).map_err(|_| StaticCircuitError::Overflow)?
            || plan.control_width()
                != u64::try_from(self.controls.len()).map_err(|_| StaticCircuitError::Overflow)?
        {
            return Err(StaticCircuitError::Realization(
                RealizationError::ArithmeticWidth,
            ));
        }
        self.realizations.extend(
            plan.child_realizations()
                .iter()
                .copied()
                .map(ConfiguredRealization::exact),
        );
        let scratch_width =
            usize::try_from(plan.scratch_width()).map_err(|_| StaticCircuitError::Overflow)?;
        let scratch = self.schoolbook_workspace(scratch_width)?;
        let saved_controls = std::mem::take(&mut self.controls);
        let mapped = state
            .iter()
            .chain(&saved_controls)
            .chain(&scratch)
            .copied()
            .collect::<Vec<_>>();
        let emitted = (|| {
            for step in plan.into_steps() {
                let wires = step
                    .wires()
                    .iter()
                    .map(|index| {
                        mapped
                            .get(
                                usize::try_from(*index)
                                    .map_err(|_| StaticCircuitError::Overflow)?,
                            )
                            .copied()
                            .ok_or(StaticCircuitError::Realization(
                                RealizationError::ArithmeticWidth,
                            ))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                self.controls = step
                    .controls()
                    .iter()
                    .map(|index| {
                        mapped
                            .get(
                                usize::try_from(*index)
                                    .map_err(|_| StaticCircuitError::Overflow)?,
                            )
                            .copied()
                            .ok_or(StaticCircuitError::Realization(
                                RealizationError::ArithmeticWidth,
                            ))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                self.push_instruction(step.gate().as_str(), wires, [])?;
                self.controls.clear();
            }
            Ok(())
        })();
        self.controls = saved_controls;
        emitted
    }

    fn reserve_clean_wires(&mut self, count: usize) -> Result<Vec<u64>, StaticCircuitError> {
        let count = u64::try_from(count).map_err(|_| StaticCircuitError::Overflow)?;
        let end = self
            .next_wire
            .checked_add(count)
            .ok_or(StaticCircuitError::Overflow)?;
        let result = (self.next_wire..end).collect();
        self.next_wire = end;
        Ok(result)
    }

    pub(super) fn schoolbook_workspace(
        &mut self,
        count: usize,
    ) -> Result<Vec<u64>, StaticCircuitError> {
        if self.schoolbook_workspace.len() < count {
            let missing = count - self.schoolbook_workspace.len();
            let added = self.reserve_clean_wires(missing)?;
            self.schoolbook_workspace.extend(added);
        }
        Ok(self.schoolbook_workspace[..count].to_vec())
    }
}

fn mod_pow_widths(source: &wire::TypeProto) -> Result<(usize, usize), StaticCircuitError> {
    let mut types = TypeArena::default();
    let scope = types.intern_scope("mod-pow-circuit");
    let source = types.resolve_wire_type(source, &scope).map_err(|error| {
        StaticCircuitError::Unsupported(format!("mod_pow circuit type: {error}"))
    })?;
    let payload = match types.get(types.strip_stage(source)) {
        Some(SemanticType::Quantum(payload)) => *payload,
        _ => {
            return Err(StaticCircuitError::Realization(
                crate::RealizationError::ArithmeticWidth,
            ));
        }
    };
    let Some(SemanticType::Product(elements)) = types.get(types.strip_stage(payload)) else {
        return Err(StaticCircuitError::Realization(
            crate::RealizationError::ArithmeticWidth,
        ));
    };
    let [target, exponent] = elements.as_ref() else {
        return Err(StaticCircuitError::Realization(
            crate::RealizationError::ArithmeticWidth,
        ));
    };
    let width = |element| {
        types
            .coherent_payload_width(element)
            .map_err(|_| StaticCircuitError::Overflow)?
            .and_then(|value| usize::try_from(value).ok())
            .filter(|value| *value > 0)
            .ok_or(StaticCircuitError::Realization(
                crate::RealizationError::ArithmeticWidth,
            ))
    };
    Ok((width(*target)?, width(*exponent)?))
}

fn mod_multi_pow_widths(source: &wire::TypeProto) -> Result<(usize, usize), StaticCircuitError> {
    let mut types = TypeArena::default();
    let scope = types.intern_scope("mod-multi-pow-circuit");
    let source = types.resolve_wire_type(source, &scope).map_err(|error| {
        StaticCircuitError::Unsupported(format!("mod_multi_pow circuit type: {error}"))
    })?;
    let payload = match types.get(types.strip_stage(source)) {
        Some(SemanticType::Quantum(payload)) => *payload,
        _ => {
            return Err(StaticCircuitError::Realization(
                crate::RealizationError::ArithmeticWidth,
            ));
        }
    };
    let Some(SemanticType::Product(elements)) = types.get(types.strip_stage(payload)) else {
        return Err(StaticCircuitError::Realization(
            crate::RealizationError::ArithmeticWidth,
        ));
    };
    let [coordinates, target] = elements.as_ref() else {
        return Err(StaticCircuitError::Realization(
            crate::RealizationError::ArithmeticWidth,
        ));
    };
    let width = |element| {
        types
            .coherent_payload_width(element)
            .map_err(|_| StaticCircuitError::Overflow)?
            .and_then(|value| usize::try_from(value).ok())
            .filter(|value| *value > 0)
            .ok_or(StaticCircuitError::Realization(
                crate::RealizationError::ArithmeticWidth,
            ))
    };
    Ok((width(*coordinates)?, width(*target)?))
}
