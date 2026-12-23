//! Retained preparation shared by target planning and emission.
//!
//! Preparing a source and selecting an explicit pipeline are exclusive states.
//! The bridge retains this owner; it does not choose a second preparation path.

use std::sync::OnceLock;

use crate::{
    OptimizationPreparation, StandardOptimizationError, StaticCircuitError, TargetLoweringPlan,
    TargetPlanningError, TargetPreparedProgram, VerifiedProgram, planning,
};

/// Compiler-owned preparation lifetime for one immutable verified program.
#[derive(Debug)]
pub struct CompilationPreparation {
    state: PreparationState,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{OptimizationPolicy, TargetLoweringRoute};

    fn requirements(program: &VerifiedProgram) -> Vec<String> {
        program
            .callable_contract(&program.header().entrypoint)
            .unwrap()
            .requirements()
            .iter()
            .map(|requirement| requirement.as_str().to_owned())
            .collect()
    }

    #[test]
    fn standard_planning_and_emission_retain_one_preparation_and_projection() {
        let source = crate::tests::projection_reuse_program();
        let labels = requirements(&source);
        let image = source.canonical_bytes().to_vec();
        let owner = CompilationPreparation::standard(source);
        let plan = owner.plan_target_lowering(&labels, &[], true).unwrap();
        assert_eq!(plan.route(), TargetLoweringRoute::Direct);
        let prepared = owner.prepared().unwrap();
        // Planning must populate this owner's cache, not a temporary program.
        assert!(prepared.default_projection.get().is_some());
        let projection = prepared.default_projection().unwrap();
        assert!(std::ptr::eq(prepared, owner.prepared().unwrap()));
        assert!(std::ptr::eq(
            projection,
            owner.prepared().unwrap().default_projection().unwrap()
        ));
        assert_eq!(prepared.static_circuit().unwrap(), *projection);
        assert_eq!(owner.verified().canonical_bytes(), image);
        assert!(owner.optimization().is_none());
    }

    #[test]
    fn planning_preserves_validation_order_and_defers_unneeded_projection() {
        let source = crate::tests::projection_reuse_program();
        let labels = requirements(&source);
        let owner = CompilationPreparation::standard(source);
        assert!(matches!(
            owner.plan_target_lowering(&["unknown".to_owned()], &[], true),
            Err(TargetPlanningError::UnknownCapability(_))
        ));
        assert_eq!(
            owner
                .plan_target_lowering(&labels, &[], false)
                .unwrap()
                .route(),
            TargetLoweringRoute::Direct
        );
        let PreparationState::Standard { prepared, .. } = &owner.state else {
            panic!("standard owner");
        };
        assert!(prepared.get().is_none());
    }

    #[test]
    fn explicit_selection_keeps_its_preparation_and_portable_provenance() {
        let source = crate::tests::projection_reuse_program();
        let labels = requirements(&source);
        let policy = OptimizationPolicy::new(7, 1000, "target").unwrap();
        let selected =
            OptimizationPreparation::new(source.clone(), source.clone(), vec![], &policy).unwrap();
        let receipt = selected.receipt().to_vec();
        let owner = CompilationPreparation::selected(selected);
        owner.plan_target_lowering(&labels, &[], true).unwrap();
        assert!(std::ptr::eq(
            owner.prepared().unwrap(),
            owner.optimization().unwrap().prepared()
        ));
        assert_eq!(owner.optimization().unwrap().receipt(), receipt);
        assert_eq!(owner.verified().canonical_bytes(), source.canonical_bytes());
        assert_eq!(owner.source().canonical_bytes(), source.canonical_bytes());
    }
}

#[derive(Debug)]
enum PreparationState {
    Standard {
        source: VerifiedProgram,
        prepared: Box<OnceLock<Result<TargetPreparedProgram, StandardOptimizationError>>>,
    },
    Selected(Box<OptimizationPreparation>),
}

impl CompilationPreparation {
    /// Retain a verified source and prepare it only when a consumer needs it.
    #[must_use]
    pub fn standard(source: VerifiedProgram) -> Self {
        Self {
            state: PreparationState::Standard {
                source,
                prepared: Box::new(OnceLock::new()),
            },
        }
    }

    /// Retain an explicitly checked selection without running default passes.
    #[must_use]
    pub fn selected(optimization: OptimizationPreparation) -> Self {
        Self {
            state: PreparationState::Selected(Box::new(optimization)),
        }
    }

    /// Borrow the selected or source graph persisted before target preparation.
    #[must_use]
    pub fn verified(&self) -> &VerifiedProgram {
        match &self.state {
            PreparationState::Standard { source, .. } => source,
            PreparationState::Selected(optimization) => optimization.result(),
        }
    }

    /// Borrow the original source authority retained by either preparation mode.
    #[must_use]
    pub fn source(&self) -> &VerifiedProgram {
        self.optimization()
            .map_or_else(|| self.verified(), OptimizationPreparation::source)
    }

    /// Borrow explicit provenance, absent for the ordinary standard pipeline.
    #[must_use]
    pub fn optimization(&self) -> Option<&OptimizationPreparation> {
        match &self.state {
            PreparationState::Standard { .. } => None,
            PreparationState::Selected(optimization) => Some(optimization),
        }
    }

    /// Borrow the sole selected or lazily standard-prepared target program.
    ///
    /// # Errors
    /// Returns the retained standard preparation failure without retrying passes.
    pub fn prepared(&self) -> Result<&TargetPreparedProgram, &StandardOptimizationError> {
        match &self.state {
            PreparationState::Standard { source, prepared } => prepared
                .get_or_init(|| source.prepare_standard().map(|(program, _)| program))
                .as_ref(),
            PreparationState::Selected(optimization) => Ok(optimization.prepared()),
        }
    }

    /// Plan through the same preparation that subsequent emission consumes.
    ///
    /// # Errors
    /// Preserves entry, capability and shot-placement errors in their existing
    /// order. Source preparation remains inside the placement projection closure.
    pub fn plan_target_lowering(
        &self,
        supported: &[String],
        materialized: &[String],
        circuit_family: bool,
    ) -> Result<TargetLoweringPlan, TargetPlanningError> {
        match &self.state {
            PreparationState::Selected(optimization) => optimization
                .prepared()
                .plan_target_lowering(supported, materialized, circuit_family),
            PreparationState::Standard { source, .. } => {
                planning::plan_lowering(source, supported, materialized, circuit_family, || {
                    self.prepared()
                        .map_err(|error| StaticCircuitError::Optimization(error.to_string()))?
                        .default_projection()
                })
            }
        }
    }
}
