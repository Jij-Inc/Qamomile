//! Target capability planning over compiler-derived entry requirements.
//!
//! Target identities and payload formats remain host/plugin protocol facts.
//! This module owns the semantic compatibility question: whether one closed
//! target capability set contains every requirement inferred for the verified
//! entrypoint.

use thiserror::Error;

use crate::{Requirement, RequirementSet, VerifiedProgram};

/// Immutable compatibility result for one verified program and target profile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TargetCapabilityPlan {
    required: RequirementSet,
    supported: RequirementSet,
    missing: RequirementSet,
}

/// One compiler-selected lowering route for a target capability profile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TargetLoweringRoute {
    /// Lower the verified program directly to the target.
    Direct,
    /// Emit a finite family selected by a launch-time host predicate.
    CircuitFamily,
    /// Seal the program for exact launch-time materialization.
    LaunchMaterialized,
    /// Execute source-proved closed circuits with correlated shot cohorts.
    ShotExecution,
    /// Reject because some required capability cannot be discharged.
    Unsupported,
}

impl TargetLoweringRoute {
    /// Return the stable transient bridge spelling of this route.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::CircuitFamily => "circuit_family",
            Self::LaunchMaterialized => "launch_materialized",
            Self::ShotExecution => "shot_execution",
            Self::Unsupported => "unsupported",
        }
    }
}

/// Complete transient lowering decision derived from one target profile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TargetLoweringPlan {
    capabilities: TargetCapabilityPlan,
    materialized: RequirementSet,
    unsupported: RequirementSet,
    route: TargetLoweringRoute,
    reusable_circuit_requirements: Option<RequirementSet>,
}

impl TargetLoweringPlan {
    /// Return the underlying requirement compatibility facts.
    #[must_use]
    pub const fn capabilities(self) -> TargetCapabilityPlan {
        self.capabilities
    }

    /// Return requirements closed or checked by the selected launch route.
    /// Logical shot context remains an execution requirement after its domain
    /// is checked against one exact invocation.
    #[must_use]
    pub const fn materialized(self) -> RequirementSet {
        self.materialized
    }

    /// Return requirements with no implementation in this target profile.
    #[must_use]
    pub const fn unsupported(self) -> RequirementSet {
        self.unsupported
    }

    /// Return the compiler-selected transient lowering route.
    #[must_use]
    pub const fn route(self) -> TargetLoweringRoute {
        self.route
    }

    /// Requirements for a single circuit if the configured projection retains
    /// reusable parameter bindings and the target can emit it.
    #[must_use]
    pub const fn reusable_circuit_requirements(self) -> Option<RequirementSet> {
        self.reusable_circuit_requirements
    }
}

impl TargetCapabilityPlan {
    /// Return the compiler-derived entrypoint requirements.
    #[must_use]
    pub const fn required(self) -> RequirementSet {
        self.required
    }

    /// Return the target capabilities supplied to planning.
    #[must_use]
    pub const fn supported(self) -> RequirementSet {
        self.supported
    }

    /// Return requirements that the target cannot satisfy.
    #[must_use]
    pub const fn missing(self) -> RequirementSet {
        self.missing
    }

    /// Return whether lowering may cross this capability boundary.
    #[must_use]
    pub const fn is_compatible(self) -> bool {
        self.missing.is_empty()
    }
}

/// Rejection at the closed target-capability request boundary.
#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum TargetPlanningError {
    /// Only classical interfaces may become executable artifacts.
    #[error(transparent)]
    InvalidExecutionEntry(#[from] crate::ArtifactAbiError),
    /// A closed continuation cannot preserve source numeric failure ordering.
    #[error(transparent)]
    InvalidShotPlacement(#[from] super::shot_execution::ShotExecutionError),
    /// A capability label is outside the stable requirement vocabulary.
    #[error("Q6301: unknown target capability {0:?}")]
    UnknownCapability(String),
    /// A capability was supplied more than once.
    #[error("Q6302: duplicate target capability {0:?}")]
    DuplicateCapability(String),
    /// A target promises to materialize a requirement outside its protocol.
    #[error("Q6303: target cannot materialize capability {0:?}")]
    InvalidMaterializedCapability(String),
}

/// Plan one target profile against a verified entrypoint.
pub(crate) fn plan(
    program: &VerifiedProgram,
    labels: &[String],
) -> Result<TargetCapabilityPlan, TargetPlanningError> {
    let supported = parse_requirements(labels)?;
    let required = program
        .callable_contract(&program.header().entrypoint)
        .expect("verified entrypoint has a callable contract")
        .requirements();
    let missing = required.difference(supported);
    Ok(TargetCapabilityPlan {
        required,
        supported,
        missing,
    })
}

/// Select a lowering route from verified requirements and transient target facts.
pub(crate) fn plan_lowering<C: std::borrow::Borrow<crate::StaticCircuit>>(
    program: &VerifiedProgram,
    supported_labels: &[String],
    materialized_labels: &[String],
    circuit_family: bool,
    project: impl FnOnce() -> Result<C, crate::StaticCircuitError>,
) -> Result<TargetLoweringPlan, TargetPlanningError> {
    program.validate_execution_entry()?;
    let mut capabilities = plan(program, supported_labels)?;
    let mut segmented = false;
    let mut reusable_circuit_requirements = None;
    if circuit_family && let Ok(circuit) = project() {
        let circuit = circuit.borrow();
        let (required, split) = circuit.shot_placement(capabilities.required);
        capabilities.required = required;
        capabilities.missing = required.difference(capabilities.supported);
        if split || circuit.has_nested_checks() || circuit.has_ordered_binary_checks() {
            circuit.validate_shot_checks()?;
        }
        segmented = split;
        let shape_requirements = RequirementSet::only(Requirement::HostDispatch)
            .with(Requirement::DynamicClassicalIndex);
        if !split
            && !required.contains(Requirement::LogicalShotContext)
            && !capabilities.missing.is_empty()
            && capabilities
                .missing
                .difference(shape_requirements)
                .is_empty()
        {
            reusable_circuit_requirements = Some(required.difference(capabilities.missing));
        }
    }
    let promised = parse_requirements(materialized_labels)?;
    let allowed = launch_closable_requirements(circuit_family);
    if let Some(invalid) = promised.difference(allowed).iter().next() {
        return Err(TargetPlanningError::InvalidMaterializedCapability(
            invalid.as_str().to_owned(),
        ));
    }
    let missing = capabilities.missing();
    let unsupported = missing.difference(promised);
    let mut materialized = missing.difference(unsupported);
    if !circuit_family
        && promised.contains(Requirement::LogicalShotContext)
        && capabilities
            .required
            .contains(Requirement::LogicalShotContext)
    {
        materialized = materialized.with(Requirement::LogicalShotContext);
    }
    let route = if !unsupported.is_empty() {
        TargetLoweringRoute::Unsupported
    } else if segmented {
        TargetLoweringRoute::ShotExecution
    } else if circuit_family && missing == RequirementSet::only(Requirement::HostDispatch) {
        // Selecting a child discharges host dispatch only. Other missing
        // capabilities still require exact launch values.
        TargetLoweringRoute::CircuitFamily
    } else if !materialized.is_empty() {
        TargetLoweringRoute::LaunchMaterialized
    } else {
        TargetLoweringRoute::Direct
    };
    Ok(TargetLoweringPlan {
        capabilities,
        materialized,
        unsupported,
        route,
        reusable_circuit_requirements: reusable_circuit_requirements
            .filter(|_| unsupported.is_empty()),
    })
}

fn parse_requirements(labels: &[String]) -> Result<RequirementSet, TargetPlanningError> {
    let mut requirements = RequirementSet::EMPTY;
    for label in labels {
        let requirement = Requirement::from_contract_str(label)
            .ok_or_else(|| TargetPlanningError::UnknownCapability(label.clone()))?;
        if requirements.contains(requirement) {
            return Err(TargetPlanningError::DuplicateCapability(label.clone()));
        }
        requirements = requirements.with(requirement);
    }
    Ok(requirements)
}

const fn launch_closable_requirements(circuit_family: bool) -> RequirementSet {
    let requirements = RequirementSet::EMPTY
        .with(Requirement::HostDispatch)
        .with(Requirement::DynamicClassicalIndex)
        .with(Requirement::DynamicQubitSelection)
        .with(Requirement::LogicalShotContext);
    if circuit_family {
        requirements
    } else {
        requirements.with(Requirement::ParameterizedExecution)
    }
}

#[cfg(test)]
mod tests {
    use prost::Message;

    use super::*;
    use crate::wire;

    fn package() -> wire::QCorePackageProto {
        let source = crate::tests::projection_reuse_program();
        let mut package = wire::QCorePackageProto::decode(source.canonical_bytes()).unwrap();
        let function = &mut package.functions[0];
        let result_type = wire::TypeProto {
            kind: wire::type_proto::Kind::Staged.into(),
            name: "Shot".into(),
            arguments: crate::tests::quantum_bit().arguments,
            ..Default::default()
        };
        function.result_type = Some(result_type.clone());
        let operation = function
            .body
            .as_mut()
            .unwrap()
            .operations
            .last_mut()
            .unwrap();
        operation.opcode = "quantum.measure".into();
        operation.results[0].r#type = Some(result_type);
        package
    }

    fn verified(package: wire::QCorePackageProto) -> VerifiedProgram {
        VerifiedProgram::from_bytes(&crate::seal_package(package).unwrap()).unwrap()
    }

    fn requirements(program: &VerifiedProgram) -> RequirementSet {
        program
            .callable_contract(&program.header().entrypoint)
            .unwrap()
            .requirements()
    }

    fn labels(required: RequirementSet) -> Vec<String> {
        required
            .iter()
            .map(|item| item.as_str().to_owned())
            .collect()
    }

    fn assert_circuit_route(package: wire::QCorePackageProto, expected: TargetLoweringRoute) {
        let program = verified(package);
        let supported = labels(requirements(&program));
        let prepared = crate::TargetPreparedProgram::from_verified(program).unwrap();
        let plan = prepared
            .plan_target_lowering(&supported, &[], true)
            .unwrap();
        assert!(prepared.default_projection.get().is_some_and(Result::is_ok));
        assert_eq!(plan.route(), expected);
    }

    #[test]
    fn terminal_measurement_uses_projected_placement() {
        assert_circuit_route(package(), TargetLoweringRoute::Direct);
    }

    #[test]
    fn terminal_measurement_rejects_invalid_launch_capabilities() {
        let program = verified(package());
        assert!(matches!(
            program.plan_target_lowering(
                &labels(requirements(&program)),
                &["rotation".into()],
                true
            ),
            Err(TargetPlanningError::InvalidMaterializedCapability(_))
        ));
    }

    #[test]
    fn terminal_measurement_after_call_uses_projected_placement() {
        let mut package = package();
        let mut helper = package.functions[0].clone();
        helper.symbol = "native_cleanup.leaf".into();
        let body = helper.body.as_mut().unwrap();
        helper.parameters.push(wire::ParameterProto {
            name: "state".into(),
            value: Some(body.operations[1].results[0].clone()),
            ..Default::default()
        });
        body.operations = vec![body.operations[2].clone()];
        body.terminator.as_mut().unwrap().operands = vec![3];
        helper.result_type = Some(crate::tests::quantum_bit());
        let operation = &mut package.functions[0].body.as_mut().unwrap().operations[2];
        operation.opcode = "qcore.call".into();
        operation.attributes = vec![wire::AttributeProto {
            name: "callee".into(),
            value: Some(wire::LiteralProto {
                value: Some(wire::literal_proto::Value::StringValue(
                    helper.symbol.clone(),
                )),
            }),
        }];
        package.functions.insert(0, helper);
        assert_circuit_route(package, TargetLoweringRoute::Direct);
    }

    #[test]
    fn hidden_measurement_retains_concrete_segmentation() {
        let mut package = package();
        let mut helper = package.functions[0].clone();
        helper.symbol = "native_cleanup.leaf".into();
        let mut result = helper
            .body
            .as_ref()
            .unwrap()
            .operations
            .last()
            .unwrap()
            .results[0]
            .clone();
        result.id = 10;
        let span = helper.span.clone();
        package.functions[0]
            .body
            .as_mut()
            .unwrap()
            .operations
            .insert(
                0,
                wire::OperationProto {
                    opcode: "qcore.call".into(),
                    span,
                    results: vec![result],
                    attributes: vec![wire::AttributeProto {
                        name: "callee".into(),
                        value: Some(wire::LiteralProto {
                            value: Some(wire::literal_proto::Value::StringValue(
                                helper.symbol.clone(),
                            )),
                        }),
                    }],
                    ..Default::default()
                },
            );
        package.functions.insert(0, helper);
        assert_circuit_route(package, TargetLoweringRoute::ShotExecution);
    }

    #[test]
    fn nonterminal_measurement_retains_projection() {
        let mut package = package();
        let mut operation = package.functions[0].body.as_ref().unwrap().operations[0].clone();
        operation.results[0].id = 10;
        package.functions[0]
            .body
            .as_mut()
            .unwrap()
            .operations
            .push(operation);
        assert_circuit_route(package, TargetLoweringRoute::Direct);
    }
}
