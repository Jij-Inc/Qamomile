//! Pauli evolution at the final static circuit boundary.
//!
//! The pure Pauli planner owns validation, ordering and plan limits; this
//! lowering only maps its relative steps onto the current wires and scalars.

use super::scalar_depends_on_current_shot;
use crate::lowering::realization::RealizationFamily;

use super::{
    Arc, CircuitParameter, CircuitScalarId, CircuitScalarNode, CircuitScalarType, CircuitValue,
    ConfiguredRealization, Realization, RealizationCapabilities, StaticCircuitError, StaticLowerer,
    require_wires, scalar_identifier,
};
use crate::pauli_evolution::{
    PauliEvolutionError, PauliEvolutionGate, plan_pauli_evolution_with_capabilities,
    validate_pauli_evolution,
};

impl StaticLowerer<'_> {
    pub(super) fn emit_pauli_evolution(
        &mut self,
        operands: &[CircuitValue],
    ) -> Result<Vec<CircuitValue>, StaticCircuitError> {
        let state = require_wires(operands.first(), "quantum.pauli_evolution")?;
        let Some(CircuitValue::Hamiltonian(hamiltonian)) = operands.get(1) else {
            return Err(StaticCircuitError::Missing(
                "Hamiltonian for quantum.pauli_evolution".to_owned(),
            ));
        };
        let time = operands
            .get(2)
            .and_then(scalar_identifier)
            .ok_or_else(|| StaticCircuitError::Missing("Pauli evolution time".to_owned()))?;
        let width = u64::try_from(state.len()).map_err(|_| StaticCircuitError::Overflow)?;
        let choice = self.lowering.select(RealizationFamily::PauliEvolution);
        // Indexed launch rows must check the actual scaled rotations, not only
        // evolution time, before any adapter submits a shot template.
        let choice = if choice.kind() == Realization::PauliNative
            && scalar_depends_on_current_shot(time, &self.scalars)
        {
            if self.lowering.has_pauli_override() {
                return Err(StaticCircuitError::Unsupported(
                    "shot-dependent pauli.native requires launch materialization".into(),
                ));
            }
            ConfiguredRealization::exact(Realization::PauliParity)
        } else {
            choice
        };
        self.realizations.insert(choice);
        if choice.kind() == Realization::PauliNative {
            validate_pauli_evolution(hamiltonian, width)
                .map_err(|error| static_pauli_evolution_error(&error))?;
            self.push_instruction(
                "pauli_evolution",
                state.iter().copied(),
                [
                    CircuitParameter::Hamiltonian(hamiltonian.clone()),
                    CircuitParameter::Scalar(time),
                ],
            )?;
            return Ok(vec![CircuitValue::Wires(Arc::clone(state))]);
        }
        let schedule = plan_pauli_evolution_with_capabilities(
            hamiltonian,
            width,
            if choice.kind() == Realization::PauliRzz {
                RealizationCapabilities::RZZ
            } else {
                RealizationCapabilities::EMPTY
            },
        )
        .map_err(|error| static_pauli_evolution_error(&error))?;
        for step in schedule {
            match step.gate() {
                PauliEvolutionGate::GlobalPhase => {
                    let angle = self.scale_scalar(step.scale(), time)?;
                    self.push_instruction(
                        step.gate().as_str(),
                        [],
                        [CircuitParameter::Scalar(angle)],
                    )?;
                }
                PauliEvolutionGate::Rz => {
                    let [index] = step.indices() else {
                        return Err(StaticCircuitError::Missing(
                            "native Pauli evolution Rz selector".to_owned(),
                        ));
                    };
                    let angle = self.scale_scalar(step.scale(), time)?;
                    self.push_instruction(
                        step.gate().as_str(),
                        [pauli_wire(state, *index)?],
                        [CircuitParameter::Scalar(angle)],
                    )?;
                }
                PauliEvolutionGate::Rzz => {
                    let [left, right] = step.indices() else {
                        return Err(StaticCircuitError::Missing(
                            "native Pauli evolution Rzz selectors".to_owned(),
                        ));
                    };
                    let angle = self.scale_scalar(step.scale(), time)?;
                    self.push_instruction(
                        step.gate().as_str(),
                        [pauli_wire(state, *left)?, pauli_wire(state, *right)?],
                        [CircuitParameter::Scalar(angle)],
                    )?;
                }
                _ => {
                    let selected = step
                        .indices()
                        .iter()
                        .map(|index| pauli_wire(state, *index))
                        .collect::<Result<Vec<_>, _>>()?;
                    self.push_instruction(step.gate().as_str(), selected, [])?;
                }
            }
        }
        Ok(vec![CircuitValue::Wires(Arc::clone(state))])
    }

    fn scale_scalar(
        &mut self,
        scale: f64,
        identifier: CircuitScalarId,
    ) -> Result<CircuitScalarId, StaticCircuitError> {
        if let Some(CircuitScalarNode::RealBits(value)) = self.scalar_node(identifier) {
            return self.intern_scalar(CircuitScalarNode::RealBits(
                (scale * f64::from_bits(*value)).to_bits(),
            ));
        }
        let scale = self.intern_scalar(CircuitScalarNode::RealBits(scale.to_bits()))?;
        self.intern_scalar(CircuitScalarNode::Apply {
            opcode: "classical.mul".to_owned(),
            result_type: CircuitScalarType::Real,
            attributes: Box::new([]),
            operands: vec![scale, identifier].into_boxed_slice(),
        })
    }
}

fn static_pauli_evolution_error(error: &PauliEvolutionError) -> StaticCircuitError {
    match error {
        PauliEvolutionError::NonHermitian => StaticCircuitError::NonHermitianPauliEvolution,
        PauliEvolutionError::NonCommuting => StaticCircuitError::NonCommutingPauliEvolution,
        PauliEvolutionError::Width {
            observable_width,
            state_width,
        } => StaticCircuitError::InvalidSelector(format!(
            "Hamiltonian width {observable_width} exceeds state width {state_width}"
        )),
        PauliEvolutionError::Observable(_)
        | PauliEvolutionError::CommutationBudget
        | PauliEvolutionError::ScheduleBudget => StaticCircuitError::Unsupported(error.to_string()),
    }
}

fn pauli_wire(state: &[u64], index: u64) -> Result<u64, StaticCircuitError> {
    let position = usize::try_from(index).map_err(|_| StaticCircuitError::Overflow)?;
    state.get(position).copied().ok_or_else(|| {
        StaticCircuitError::InvalidSelector(format!("Pauli index {index} is outside state width"))
    })
}
