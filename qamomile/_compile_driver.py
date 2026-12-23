"""Execute the public compile request through one checked driver.

The public contract module owns artifact/ABI models and target protocols. It
imports this driver only when compilation is invoked, after those contracts are
initialized. Rust selects preparation and lowering meaning; this driver closes
inputs, handles explicit artifact reuse, dispatches the selected route and
attaches compiler provenance. The execution driver owns launch and job dispatch.
"""

from __future__ import annotations

from dataclasses import replace
from typing import cast

from ._compiler_optimization import (
    OPTIMIZATION_METADATA_KEY,
    OptimizationContext,
    OptimizationPipeline,
    _program_with_owner,
    _target_optimization_stages,
)
from ._target_planning import _plan_target_lowering
from .compilation import (
    ARTIFACT_FAMILY_FORMAT,
    LAUNCH_MATERIALIZER_FORMAT,
    CircuitResultPostprocessingTarget,
    CircuitTarget,
    CompilationReport,
    CompilationTarget,
    CompiledProgram,
    ExecutionContract,
    LoweredProgram,
    ParameterABI,
    Reference,
    ResultABI,
    _ArtifactFamilyPayload,
    _ArtifactFamilyVariant,
    _LaunchMaterializerPayload,
    _OptimizerDefault,
    compilation_report,
)
from .effects import Requirement
from .errors import ArtifactError, VerificationError
from .ir import FrozenMapping, Program
from .resources import ResourceStudy


def compile_program(
    program: object,
    *,
    to: CompilationTarget,
    optimizer: OptimizationPipeline | None | _OptimizerDefault,
    **bindings: object,
) -> CompiledProgram:
    """Compile a classical-input, classical-output execution entry.

    Logical resource detail is computed when observed or persisted. Pass an
    explicit ``resources.logical(program)`` study to analyze costs eagerly.

    Args:
        program (object): Qamomile source, closed program, or retained resource
            study whose entry has no quantum values in its inputs or output.
            Internal quantum helpers are allowed. Use circuit inspection for
            quantum-returning components.
        to (CompilationTarget): Immutable artifact target profile used for
            planning and emission.
        optimizer (OptimizationPipeline | None | _OptimizerDefault): Omit to use
            a retained selection or the standard pipeline. None skips optional passes.
        **bindings (object): Const values, or BlockEncoding values for a
            source qkernel, keyed by parameter name.

    Returns:
        CompiledProgram: Sealed target artifact with ABI and resource evidence.

    Raises:
        TypeError: If a public input has an invalid shape.
        CapabilityError: If the native logical analyzer is unavailable and
            the caller did not supply a study.
        ArtifactError: If target planning or emission fails.
        VerificationError: If native program verification fails.
    """

    if not isinstance(to, CompilationTarget):
        raise TypeError("to= must implement CompilationTarget")
    use_default = optimizer is _OptimizerDefault.STANDARD
    if optimizer is _OptimizerDefault.STANDARD:
        optimizer = OptimizationPipeline.standard()
    elif optimizer is None:
        optimizer = OptimizationPipeline()
    elif not isinstance(optimizer, OptimizationPipeline):
        raise TypeError("optimizer= must be an OptimizationPipeline or None")
    if optimizer.realization is not None or optimizer.circuit is not None:
        # CompilationTarget was checked above; CircuitTarget adds only this
        # member. Keep the early admission check from walking the parent twice.
        if (
            not isinstance(to, Reference)
            and getattr(to, "lower_circuit", None) is None
            and not to.capabilities.circuit_optimization
        ):
            raise ArtifactError(
                "Q7802: selected late optimization requires a circuit target or Reference"
            )
    if optimizer.family_passes:
        from .source import QKernel

        if isinstance(program, QKernel):
            source, bindings = program._bind_source_descriptors(bindings)
            program = source.family()
    optimization_source = program

    if isinstance(program, ResourceStudy):
        if bindings:
            raise TypeError("a ResourceStudy does not accept Const bindings")
        if "display-evaluation" in program.derivations:
            raise TypeError(
                "cannot compile an evaluated ResourceStudy; specialize the source "
                "program so control, liveness, and resources are re-analyzed"
            )
        study: ResourceStudy | None = program
        retained = program._semantic_source()
        if not isinstance(retained, Program):
            raise TypeError("cannot compile an unspecialized ResourceStudy")
        program = retained
    else:
        from .source import _close_program

        program = _close_program(program, bindings)
        study = None
    capabilities = to.capabilities
    if to.name != capabilities.format:
        raise ArtifactError(
            f"Q7014: target {to.name!r} advertises format {capabilities.format!r}"
        )

    from .resources._deferred import deferred_logical
    from .serialization import _verify_native_program

    owner = program._native_program()
    try:
        _verify_native_program(owner)
    except ValueError as error:
        raise VerificationError(str(error)) from error
    # A retained selection has already run its passes. Its result may differ
    # from the verified input associated with the logical study and receipt.
    original = owner.optimization_source()
    if original is not None and not use_default:
        raise ArtifactError(
            "Q7802: cannot override an existing optimization selection; "
            "pass the original program to choose another optimizer"
        )
    if study is None:
        study = deferred_logical(
            program if original is None else _program_with_owner(original)
        )
    if original is not None:
        return _compile_prepared(program, study, to)
    context = OptimizationContext(
        to.fingerprint,
        frozenset(item.value for item in capabilities.requirements),
        profile=capabilities.profile,
    )
    candidate = None
    if optimizer.family_passes:
        family = optimizer.optimize_family(optimization_source, context=context)
        candidate = family.module.specialize(family.entrypoint, **bindings)
    selected = optimizer._prepare(program, context, candidate=candidate)
    return _compile_prepared(selected, study, to)


def _compile_prepared(
    program: Program, study: ResourceStudy, to: CompilationTarget
) -> CompiledProgram:
    """Plan and emit one selected program without rerunning compiler passes.

    Args:
        program (Program): Verified selection with its source association.
        study (ResourceStudy): Logical study of the unoptimized input.
        to (CompilationTarget): Target policy and emitter.

    Returns:
        CompiledProgram: Verified artifact carrying the optimization receipt.

    Raises:
        ArtifactError: If planning or emission fails.
    """
    capabilities = to.capabilities
    plan = _plan_target_lowering(program, to)
    if plan.unsupported:
        raise ArtifactError(
            "Q7015: target lacks required capabilities: "
            + ", ".join(sorted(item.value for item in plan.unsupported))
        )
    required = plan.required
    lowered = None
    if plan.reusable_circuit_requirements is not None:
        from .circuit import _try_lower_reusable_circuit

        if not isinstance(to, CircuitTarget):
            raise ArtifactError("Q7016: reusable circuit requires a circuit target")
        lowered = _try_lower_reusable_circuit(program, to)
    if lowered is not None and plan.reusable_circuit_requirements is not None:
        required = plan.reusable_circuit_requirements
    elif plan.route == "shot_execution":
        from ._shot_execution import compile_shot_program

        if not isinstance(to, CircuitTarget):
            raise ArtifactError("Q7016: shot execution requires a circuit target")
        return _with_optimization_provenance(
            compile_shot_program(program, to, required, study, plan.stage), program
        )
    elif plan.route == "circuit_family":
        if not isinstance(to, CircuitTarget):
            raise ArtifactError(
                "Q7016: native target planner selected an invalid circuit-family route"
            )
        return _with_optimization_provenance(
            _compile_artifact_family(
                program,
                to=to,
                required=required,
                planning_stage=plan.stage,
                study=study,
            ),
            program,
        )
    elif plan.route == "launch_materialized":
        if Requirement.LOGICAL_SHOT_CONTEXT in required:
            indexed = _compile_indexed_shot_template(
                program, to, required, plan.stage, study
            )
            if indexed is not None:
                return _with_optimization_provenance(indexed, program)
        return _with_optimization_provenance(
            _compile_launch_materializer(
                program,
                to=to,
                required=required,
                planning_stage=plan.stage,
                study=study,
            ),
            program,
        )
    elif plan.route == "direct" and not plan.missing:
        lowered = to.lower(program)
    else:
        raise ArtifactError("Q7016: native target planner returned an invalid route")
    contract = ExecutionContract(to.name, required)
    if not isinstance(lowered, LoweredProgram):
        raise ArtifactError("Q7042: target lower() did not return LoweredProgram")
    report = compilation_report(
        program,
        target=to.name,
        stages=(plan.stage, *lowered.stages),
        circuit_qubits=lowered.circuit_qubits,
        circuit_gates=lowered.circuit_gates,
        emitted_instructions=lowered.emitted_instructions,
        assumptions=tuple(
            dict.fromkeys(
                (
                    *lowered.assumptions,
                    *(
                        "user asserts "
                        f"{row.implementation_symbol} implements {row.target_symbol}"
                        for row in capabilities.realizations._custom
                    ),
                )
            )
        ),
        warnings=lowered.warnings,
        resources=study,
    )
    report, metadata = _optimization_provenance(report, lowered.metadata, program)
    return CompiledProgram(
        payload=lowered.payload,
        target_fingerprint=to.fingerprint,
        parameter_abi=lowered.parameter_abi,
        result_abi=lowered.result_abi,
        report=report,
        execution_contract=contract,
        metadata=metadata,
    )


def _optimization_provenance(
    report: CompilationReport, metadata: FrozenMapping, program: Program
) -> tuple[CompilationReport, FrozenMapping]:
    """Attach compiler-owned preparation facts before validating an artifact.

    Args:
        report (CompilationReport): Target emission facts and source resources.
        metadata (FrozenMapping): Target-owned portable metadata.
        program (Program): Selected native preparation used for emission.

    Returns:
        tuple[CompilationReport, FrozenMapping]: Report and metadata retaining
        the native receipt and performed stages.

    Raises:
        ArtifactError: If target metadata shadows compiler-owned facts.
    """
    owner = program._native_program()
    receipt = owner.optimization_receipt()
    if receipt is None:
        return report, metadata
    entries = dict(metadata.entries)
    if len(entries) != len(metadata.entries):
        raise ArtifactError("Q7023: artifact metadata keys must be unique")
    if OPTIMIZATION_METADATA_KEY in entries:
        raise ArtifactError(
            "Q7802: target metadata shadows compiler optimization receipt"
        )
    entries[OPTIMIZATION_METADATA_KEY] = receipt
    return (
        replace(report, stages=(*owner.optimization_stages(), *report.stages)),
        FrozenMapping.from_mapping(entries),
    )


def _with_optimization_provenance(
    artifact: CompiledProgram, program: Program
) -> CompiledProgram:
    """Retain native preparation identity independently of source resources.

    Args:
        artifact (CompiledProgram): Completed emission or deferred execution recipe.
        program (Program): Selected native preparation used by the target.

    Returns:
        CompiledProgram: Artifact retaining portable preparation and performed stages.

    Raises:
        ArtifactError: If target metadata shadows compiler-owned optimization facts.
    """
    report, metadata = _optimization_provenance(
        artifact.report, artifact.metadata, program
    )
    if report is artifact.report:
        return artifact
    payload = artifact.payload
    if isinstance(payload, _ArtifactFamilyPayload):
        payload = replace(
            payload,
            variants=tuple(
                replace(
                    variant,
                    artifact=_with_optimization_provenance(variant.artifact, program),
                )
                for variant in payload.variants
            ),
        )
    return replace(
        artifact,
        payload=payload,
        metadata=metadata,
        report=report,
    )


def _compile_artifact_family(
    program: Program,
    *,
    to: CircuitTarget,
    required: frozenset[Requirement],
    planning_stage: str,
    study: ResourceStudy,
) -> CompiledProgram:
    """Emit and seal every finite Rust-derived host-dispatch variant.

    Args:
        program (Program): Verified source retaining the full launch ABI.
        to (CircuitTarget): Static-circuit target used for every family member.
        required (frozenset[Requirement]): Whole-program execution requirements.
        planning_stage (str): Capability-planning stage retained in reports.
        study (ResourceStudy): Retained logical source study; detail may be deferred.

    Returns:
        CompiledProgram: Portable family artifact selected during submission.

    Raises:
        ArtifactError: If family projection or target emission fails, or a
            target returns inconsistent ABI facts for a variant.
    """

    from .circuit import lower_to_circuit_family, with_circuit_angle_validation
    from .errors import CapabilityError

    try:
        family = lower_to_circuit_family(
            program,
            realization_capabilities=to.capabilities.realization_capabilities,
            realizations=to.capabilities.realizations,
        )
    except CapabilityError as error:
        if error.diagnostic.code == "Q4306":
            return _compile_launch_materializer(
                program,
                to=to,
                required=required,
                planning_stage=planning_stage,
                study=study,
            )
        raise ArtifactError(
            f"Q7043: artifact-family lowering failed: {error}"
        ) from error
    child_contract = ExecutionContract(
        to.name,
        required - {Requirement.HOST_DISPATCH},
    )
    children: list[_ArtifactFamilyVariant] = []
    lowered_variants: list[LoweredProgram] = []
    for variant in family.variants:
        if variant.circuit.requires_result_postprocessing and not (
            isinstance(to, CircuitResultPostprocessingTarget)
            and to.supports_circuit_result_postprocessing is True
        ):
            raise ArtifactError(
                "Q7048: target must opt in to static-circuit result postprocessing"
            )
        lowered = to.lower_circuit(variant.circuit)
        if not isinstance(lowered, LoweredProgram):
            raise ArtifactError(
                "Q7042: target lower_circuit() did not return LoweredProgram"
            )
        if (
            lowered.parameter_abi != variant.circuit.parameter_abi
            or lowered.result_abi != family.result_abi
        ):
            raise ArtifactError("Q7044: target changed a circuit-family variant ABI")
        lowered = with_circuit_angle_validation(lowered, variant.circuit)
        child_report = compilation_report(
            program,
            target=to.name,
            stages=(
                planning_stage,
                *_target_optimization_stages(program),
                "rust-circuit-family-projection",
                "host-dispatch-variant",
                *lowered.stages,
            ),
            circuit_qubits=lowered.circuit_qubits,
            circuit_gates=lowered.circuit_gates,
            emitted_instructions=lowered.emitted_instructions,
            assumptions=lowered.assumptions,
            warnings=lowered.warnings,
            resources=study,
        )
        child = CompiledProgram(
            payload=lowered.payload,
            target_fingerprint=to.fingerprint,
            parameter_abi=lowered.parameter_abi,
            result_abi=lowered.result_abi,
            report=child_report,
            execution_contract=child_contract,
            metadata=lowered.metadata,
        )
        children.append(
            _ArtifactFamilyVariant(
                tuple(
                    (decision.predicate_index, decision.value)
                    for decision in variant.decisions
                ),
                child,
            )
        )
        lowered_variants.append(lowered)
    if not family._native_selection_plan:
        raise ArtifactError("Q7045: compiler omitted the native family selector")
    payload = _ArtifactFamilyPayload(
        target_format=to.name,
        dispatch_parameters=tuple(
            (parameter.parameter_index, parameter.name)
            for parameter in family.dispatch_parameters
        ),
        selection_plan=family._native_selection_plan,
        variants=tuple(children),
    )
    assumptions = tuple(
        sorted({item for lowered in lowered_variants for item in lowered.assumptions})
    )
    warnings = tuple(
        sorted({item for lowered in lowered_variants for item in lowered.warnings})
    )
    stages = lowered_variants[0].stages if lowered_variants else ()
    circuit_qubits = tuple(item.circuit_qubits for item in lowered_variants)
    circuit_gates = tuple(item.circuit_gates for item in lowered_variants)
    emitted_instructions = tuple(item.emitted_instructions for item in lowered_variants)
    report = compilation_report(
        program,
        target=to.name,
        stages=(
            planning_stage,
            *_target_optimization_stages(program),
            "rust-circuit-family-projection",
            "host-dispatch-artifact-family",
            *stages,
        ),
        circuit_qubits=(
            max(cast(tuple[int, ...], circuit_qubits))
            if all(item is not None for item in circuit_qubits)
            else None
        ),
        circuit_gates=(
            sum(cast(tuple[int, ...], circuit_gates))
            if all(item is not None for item in circuit_gates)
            else None
        ),
        emitted_instructions=(
            sum(cast(tuple[int, ...], emitted_instructions))
            if all(item is not None for item in emitted_instructions)
            else None
        ),
        assumptions=assumptions,
        warnings=warnings,
        resources=study,
    )
    return CompiledProgram(
        payload=payload,
        target_fingerprint=to.fingerprint,
        parameter_abi=family.parameter_abi,
        result_abi=family.result_abi,
        report=report,
        execution_contract=ExecutionContract(ARTIFACT_FAMILY_FORMAT, required),
        metadata=FrozenMapping.from_mapping(
            {
                "dispatch_target_format": to.name,
                "dispatch_variants": len(children),
            }
        ),
    )


def _compile_launch_materializer(
    program: Program,
    *,
    to: CompilationTarget,
    required: frozenset[Requirement],
    planning_stage: str,
    study: ResourceStudy,
) -> CompiledProgram:
    """Retain a verified program for bounded target materialization at launch.

    Args:
        program (Program): Verified source retaining launch-dependent topology.
        to (CompilationTarget): Target used after invocation values are known.
        required (frozenset[Requirement]): Whole-program execution requirements.
        planning_stage (str): Capability-planning stage retained in reports.
        study (ResourceStudy): Retained logical source study; detail may be deferred.

    Returns:
        CompiledProgram: Target-bound materialization recipe.

    Raises:
        ArtifactError: If the compilation metadata or retained source is invalid.
    """

    payload = _LaunchMaterializerPayload(to.name, program)
    report = compilation_report(
        program,
        target=to.name,
        stages=(
            planning_stage,
            "rust-launch-materialization-plan",
            "retained-launch-materializer",
        ),
        resources=study,
    )
    return CompiledProgram(
        payload=payload,
        target_fingerprint=to.fingerprint,
        parameter_abi=ParameterABI.from_program(program),
        result_abi=ResultABI.from_program(program),
        report=report,
        execution_contract=ExecutionContract(LAUNCH_MATERIALIZER_FORMAT, required),
        metadata=FrozenMapping.from_mapping({"materialization_target_format": to.name}),
    )


def _compile_indexed_shot_template(
    program: Program,
    target: CompilationTarget,
    required: frozenset[Requirement],
    planning_stage: str,
    study: ResourceStudy,
) -> CompiledProgram | None:
    """Retain a native-selected fixed circuit before the logical count is known.

    Args:
        program (Program): Selected verified source program.
        target (CompilationTarget): Exact compile-time SDK policy.
        required (frozenset[Requirement]): Source execution requirements.
        planning_stage (str): Existing native target-planning report stage.
        study (ResourceStudy): Original logical resource evidence.

    Returns:
        CompiledProgram | None: Sealed fixed template, or None for a source recipe.

    Raises:
        ArtifactError: If the target or its native template changes checked facts.
    """
    from .circuit import ANGLE_VALIDATION_METADATA

    lower = getattr(target, "lower_indexed_shot", None)
    if not callable(lower):
        return None
    lowered = lower(program)
    if lowered is None:
        return None
    if not isinstance(lowered, LoweredProgram):
        raise ArtifactError(
            "Q4481: target returned an invalid indexed circuit template"
        )
    owner = getattr(lowered.payload, "shot_template", None)
    if owner is None:
        raise ArtifactError("Q4481: indexed circuit lost its native numeric plan")
    try:
        plan = bytes(
            owner.to_bytes(
                lowered.parameter_abi._to_bytes(),
                lowered.result_abi._to_bytes(),
                target.fingerprint,
                study.semantic_digest,
            )
        )
    except ValueError as error:
        raise ArtifactError(str(error)) from error
    report = compilation_report(
        program,
        target=target.name,
        stages=(planning_stage, *lowered.stages),
        circuit_qubits=lowered.circuit_qubits,
        circuit_gates=lowered.circuit_gates,
        emitted_instructions=lowered.emitted_instructions,
        assumptions=lowered.assumptions,
        warnings=lowered.warnings,
        resources=study,
    )
    return CompiledProgram(
        payload=lowered.payload,
        target_fingerprint=target.fingerprint,
        parameter_abi=lowered.parameter_abi,
        result_abi=lowered.result_abi,
        report=report,
        execution_contract=ExecutionContract(target.name, required),
        metadata=FrozenMapping.from_mapping(
            {
                **dict(lowered.metadata.entries),
                "qamomile.native_shot_template.v1": plan,
                ANGLE_VALIDATION_METADATA: tuple(owner.projection.angle_validation),
            }
        ),
    )
