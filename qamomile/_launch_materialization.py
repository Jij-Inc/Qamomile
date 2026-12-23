"""Select or materialize sealed launch artifacts before endpoint dispatch.

Only the most recent child is retained by each launch recipe. Native planning
and projection own semantic closure; this module preserves artifact provenance
and checks the emitted child's ABI against the admitted outer artifact.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ._compiler_optimization import (
    OPTIMIZATION_METADATA_KEY,
    _program_with_owner,
    _restore_optimization,
    _target_optimization_stages,
)
from ._native import compiler as native
from ._target_planning import _plan_target_lowering
from .compilation import (
    LAUNCH_MATERIALIZER_FORMAT,
    CircuitResultPostprocessingTarget,
    CircuitTarget,
    CompilationReport,
    CompilationTarget,
    CompiledProgram,
    ExecutionContract,
    ExecutionEndpoint,
    Invocation,
    LaunchTarget,
    LoweredProgram,
    ParameterABI,
    ResultABI,
    _ArtifactFamilyPayload,
    _LaunchMaterializerPayload,
    compilation_report,
    compile,
)
from .effects import Requirement
from .errors import ArtifactError, CapabilityError, ExecutionError, QamomileError
from .ir import FrozenMapping, Program
from .types import StagedType


@dataclass(frozen=True, slots=True)
class _MaterializedLaunch:
    """Retain one child with its immutable provenance and launch key.

    Args:
        report (CompilationReport): Exact source report retained without analysis.
        key (tuple[object, ...]): Target, consumed values, ABI and source metadata.
        artifact (CompiledProgram): Last materialized unbound child.
    """

    report: CompilationReport
    key: tuple[object, ...]
    artifact: CompiledProgram


def _select_artifact_family_variant(
    artifact: CompiledProgram,
    parameters: Mapping[str, object],
    *,
    target_format: str,
) -> CompiledProgram:
    """Validate a family artifact and select one child backend artifact.

    Args:
        artifact (CompiledProgram): Outer family carrying the complete launch ABI.
        parameters (Mapping[str, object]): Validated and default-filled values.
        target_format (str): Format expected by the execution endpoint.

    Returns:
        CompiledProgram: Exact static child artifact for this invocation.

    Raises:
        ExecutionError: If the family disagrees with its outer artifact or no
            verified predicate path matches the launch values.
    """

    family = artifact.execution_payload(_ArtifactFamilyPayload)
    if family.target_format != target_format:
        raise ExecutionError(
            "Q8131: artifact-family target format does not match the endpoint"
        )
    dispatch_names = tuple(name for _, name in family.dispatch_parameters)
    outer_slots = {
        slot.name: (index, slot)
        for index, slot in enumerate(artifact.parameter_abi.slots)
    }
    dispatch_positions: list[int] = []
    for name in dispatch_names:
        outer = outer_slots.get(name)
        if outer is None:
            raise ExecutionError("Q8131: artifact-family dispatch ABI mismatch")
        slot = outer[1]
        if not isinstance(slot.type, StagedType) or slot.type.stage != "Param":
            raise ExecutionError("Q8131: artifact-family dispatch ABI mismatch")
        dispatch_positions.append(outer[0])
    if dispatch_positions != sorted(dispatch_positions):
        raise ExecutionError("Q8131: artifact-family dispatch ABI mismatch")
    expected_requirements = artifact.execution_contract.requirements - {
        Requirement.HOST_DISPATCH
    }
    if Requirement.HOST_DISPATCH not in artifact.execution_contract.requirements:
        raise ExecutionError("Q8131: artifact-family contract omits host dispatch")
    for variant in family.variants:
        child = variant.artifact
        child_positions: list[int] = []
        child_abi_valid = True
        for child_slot in child.parameter_abi.slots:
            outer = outer_slots.get(child_slot.name)
            if outer is None or outer[1] != child_slot:
                child_abi_valid = False
                break
            child_positions.append(outer[0])
        if (
            child.format != family.target_format
            or child.target_fingerprint != artifact.target_fingerprint
            or not child_abi_valid
            or child_positions != sorted(child_positions)
            or child.result_abi != artifact.result_abi
            or child.source_digest != artifact.source_digest
            or child.execution_contract.requirements != expected_requirements
        ):
            raise ExecutionError("Q8131: child artifact disagrees with its family")
    select = getattr(native, "select_circuit_family_variant", None)
    if not callable(select):
        raise ExecutionError("Q8131: native artifact-family selection is unavailable")
    try:
        selected_index = select(
            family.selection_plan,
            {name: parameters[name] for name in dispatch_names},
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ExecutionError(
            f"Q8131: native artifact-family selection failed: {error}"
        ) from error
    if type(selected_index) is not int or not 0 <= selected_index < len(
        family.variants
    ):
        raise ExecutionError(
            "Q8131: native artifact-family selector returned an invalid variant"
        )
    return family.variants[selected_index].artifact


def _materialize_launch_artifact(
    artifact: CompiledProgram,
    parameters: Mapping[str, object],
    *,
    target: CompilationTarget,
    invocation: Invocation | None = None,
) -> CompiledProgram:
    """Reuse the most recent compatible launch materialization without persistence.

    Structured targets require exact shots and seed for preparation reuse.

    Args:
        artifact (CompiledProgram): Verified target-bound launch recipe.
        parameters (Mapping): Complete bound invocation values.
        target (CompilationTarget): Endpoint's exact target profile.
        invocation (Invocation | None): Exact count and policy for a structured
            target. Circuit-only preparation does not consume these facts.

    Returns:
        CompiledProgram: Retained child for these values, with independent shot state.

    Raises:
        ArtifactError: If the native compiler cannot plan the target.
        ExecutionError: If recipe closure, launch materialization, or emitted
            artifact contracts disagree.
        TypeError: If required launch values have invalid ABI shapes.
        ValueError: If native projection rejects the consumed launch values.
    """
    recipe = artifact.execution_payload(_LaunchMaterializerPayload)
    # Structured targets may bake every launch value into their executable.
    # Circuit projection keeps non-control values in the child parameter ABI.
    if isinstance(target, CircuitTarget):
        from .circuit import launch_control_bindings

        consumed = launch_control_bindings(recipe.program, parameters)
    else:
        consumed = parameters
    closed_parameters = FrozenMapping.from_mapping(consumed)
    context = None
    if isinstance(target, LaunchTarget) and invocation is not None:
        context = (invocation.shots, invocation.seed)
    key = (
        target.name,
        target.fingerprint,
        closed_parameters,
        artifact.parameter_abi,
        artifact.result_abi,
        artifact.source_digest,
        artifact.execution_contract,
        artifact.metadata,
        context,
    )
    with recipe._lock:
        last = recipe._last
        if last is not None and last.report is artifact.report and last.key == key:
            return last.artifact
        child = _materialize_launch_artifact_uncached(
            artifact,
            parameters,
            target=target,
            closed_parameters=closed_parameters,
            invocation=invocation,
        )
        object.__setattr__(
            recipe, "_last", _MaterializedLaunch(artifact.report, key, child)
        )
        return child


def _materialize_launch_artifact_uncached(
    artifact: CompiledProgram,
    parameters: Mapping[str, object],
    *,
    target: CompilationTarget,
    closed_parameters: FrozenMapping,
    invocation: Invocation | None = None,
) -> CompiledProgram:
    """Materialize one sealed launch-controlled program for a static target.

    Args:
        artifact (CompiledProgram): Outer target-bound materialization recipe.
        parameters (Mapping[str, object]): Validated and default-filled values.
        target (CompilationTarget): Endpoint target matching the recipe.
        closed_parameters (FrozenMapping): Values consumed by native launch closure.
        invocation (Invocation | None): Exact structured target invocation.

    Returns:
        CompiledProgram: Transient backend artifact for this invocation.

    Raises:
        ExecutionError: If the recipe, native projection, or target emission
            violates the sealed source and ABI contracts.
    """

    program, materialized_requirements = _decode_launch_materializer_program(
        artifact, target=target
    )
    try:
        if isinstance(target, CircuitTarget):
            from .circuit import (
                lower_to_circuit_at,
                validate_circuit_angles,
                with_circuit_angle_validation,
            )

            circuit = lower_to_circuit_at(
                program,
                parameters,
                realization_capabilities=target.capabilities.realization_capabilities,
                realizations=target.capabilities.realizations,
            )
            validate_circuit_angles(circuit, parameters)
            if circuit.requires_result_postprocessing and not (
                isinstance(target, CircuitResultPostprocessingTarget)
                and target.supports_circuit_result_postprocessing is True
            ):
                raise CapabilityError(
                    "Q7246: target must opt in to static-circuit result postprocessing"
                )
            lowered = target.lower_circuit(circuit)
            if isinstance(lowered, LoweredProgram):
                lowered = with_circuit_angle_validation(lowered, circuit)
            expected_parameter_abi = circuit.parameter_abi
            preparation_stages: tuple[str, ...] = _target_optimization_stages(program)
            materialization_stage = "rust-launch-circuit-materialization"
        elif isinstance(target, LaunchTarget):
            if invocation is None:
                raise ExecutionError("Q8134: structured lowering needs an invocation")
            lowered = target.lower_at(
                program,
                Invocation.create(
                    parameters=parameters,
                    shots=invocation.shots,
                    seed=invocation.seed,
                ),
            )
            expected_parameter_abi = (
                ParameterABI()
                if Requirement.PARAMETERIZED_EXECUTION in materialized_requirements
                else lowered.parameter_abi
            )
            preparation_stages = ()
            materialization_stage = "rust-launch-qcore-materialization"
        else:  # pragma: no cover - guarded by the contract helper above
            raise TypeError("target has no launch materialization boundary")
    except (ArtifactError, CapabilityError, TypeError, ValueError) as error:
        raise ExecutionError(
            f"Q8134: launch materialization failed: {error}"
        ) from error
    if not isinstance(lowered, LoweredProgram):
        raise ExecutionError(
            "Q8134: target lower_circuit() did not return LoweredProgram"
        )
    outer_slots = {
        slot.name: (index, slot)
        for index, slot in enumerate(artifact.parameter_abi.slots)
    }
    child_positions: list[int] = []
    for slot in lowered.parameter_abi.slots:
        outer = outer_slots.get(slot.name)
        if outer is None or outer[1] != slot:
            raise ExecutionError("Q8134: materialized target changed the parameter ABI")
        child_positions.append(outer[0])
    if (
        lowered.parameter_abi != expected_parameter_abi
        or child_positions != sorted(child_positions)
        or lowered.result_abi != artifact.result_abi
    ):
        raise ExecutionError("Q8134: materialized target changed the circuit ABI")
    report = compilation_report(
        program,
        target=target.name,
        stages=(
            *artifact.report.stages,
            *preparation_stages,
            materialization_stage,
            *lowered.stages,
        ),
        circuit_qubits=lowered.circuit_qubits,
        circuit_gates=lowered.circuit_gates,
        emitted_instructions=lowered.emitted_instructions,
        assumptions=lowered.assumptions,
        warnings=lowered.warnings,
        resources=artifact.report.resources,
    )
    return CompiledProgram(
        payload=lowered.payload,
        target_fingerprint=artifact.target_fingerprint,
        parameter_abi=lowered.parameter_abi,
        result_abi=lowered.result_abi,
        report=report,
        execution_contract=ExecutionContract(
            target.name,
            artifact.execution_contract.requirements
            - (materialized_requirements - {Requirement.LOGICAL_SHOT_CONTEXT}),
        ),
        metadata=FrozenMapping(
            tuple(
                sorted(
                    (
                        *lowered.metadata.entries,
                        *(
                            (name, value)
                            for name, value in artifact.metadata.entries
                            if name == OPTIMIZATION_METADATA_KEY
                        ),
                        (
                            "qamomile.launch_parameters",
                            closed_parameters,
                        ),
                    )
                )
            )
        ),
    )


def _decode_launch_materializer_program(
    artifact: CompiledProgram,
    *,
    target: CompilationTarget,
) -> tuple[Program, frozenset[Requirement]]:
    """Validate a launch recipe against the target plan used at compilation.

    Args:
        artifact (CompiledProgram): Sealed launch recipe.
        target (CompilationTarget): Target that will emit the child artifact.

    Returns:
        tuple[Program, frozenset[Requirement]]: Verified program and the
            requirements the target can satisfy at launch.

    Raises:
        ArtifactError: If the native compiler cannot plan the target.
        ExecutionError: If the recipe disagrees with the artifact or target.
    """

    recipe = artifact.execution_payload(_LaunchMaterializerPayload)
    if recipe.target_format != target.name:
        raise ExecutionError("Q8133: launch recipe targets a different format")
    program = recipe.program
    receipt = dict(artifact.metadata.entries).get(OPTIMIZATION_METADATA_KEY)
    if receipt is not None:
        source = artifact.report.resources._semantic_source()
        if not isinstance(source, Program) or not isinstance(receipt, bytes):
            raise ExecutionError("Q7802: malformed optimization recipe")
        program = _restore_optimization(source, program, receipt)
    if (
        program._native_program().compilation_source_digest() != artifact.source_digest
        or ParameterABI.from_program(program) != artifact.parameter_abi
        or ResultABI.from_program(program) != artifact.result_abi
    ):
        raise ExecutionError(
            "Q8133: launch recipe disagrees with its artifact contract"
        )
    plan = _plan_target_lowering(program, target)
    if (
        plan.required != artifact.execution_contract.requirements
        or plan.unsupported
        or not plan.materialized
    ):
        raise ExecutionError("Q8133: launch recipe disagrees with target requirements")
    return program, plan.materialized


def _current_shot_children(
    artifact: CompiledProgram,
    endpoint: ExecutionEndpoint,
    invocation: Invocation,
) -> tuple[tuple[CompiledProgram, Invocation], ...]:
    """Materialize native-checked logical indices for one target-bound launch.

    Args:
        artifact (CompiledProgram): Sealed source recipe with a logical context.
        endpoint (ExecutionEndpoint): Exact endpoint selected by compilation.
        invocation (Invocation): Normalized parameters and total logical shots.

    Returns:
        tuple[tuple[CompiledProgram, Invocation], ...]: Ordered one-shot children.

    Raises:
        ExecutionError: If context binding, limits or target materialization fail.
    """

    from .circuit import validate_artifact_angles

    if artifact.target_fingerprint != endpoint.target.fingerprint:
        raise ExecutionError("Q8129: logical shot recipe does not match endpoint")
    program, _ = _decode_launch_materializer_program(artifact, target=endpoint.target)
    owner = program._native_program()
    preflight = getattr(owner, "check_indexed_invocation", None)
    binder = getattr(owner, "bind_current_shot", None)
    if not callable(preflight) or not callable(binder):
        raise ExecutionError(
            "Q4480: native logical shot preflight or binding is unavailable"
        )
    guard_factory = getattr(endpoint, "_indexed_materialization_guard", None)
    if not callable(guard_factory):
        raise ExecutionError(
            "Q4480: indexed target allocation preflight is unavailable"
        )
    children: list[tuple[CompiledProgram, Invocation]] = []
    try:
        preflight(invocation.shots)
        guard = guard_factory()
        selected = owner.optimization_stages() is not None
        for index in range(invocation.shots):
            bound = binder(index, invocation.shots)
            # Rebind the original selection so late circuit passes survive each
            # index without invoking the source optimizer or its callbacks again.
            if selected:
                bound = owner.preserve_optimization(bound)
            child = compile(_program_with_owner(bound), to=endpoint.target)
            values = invocation.values()
            names = {slot.name for slot in child.parameter_abi.slots}
            values = {name: value for name, value in values.items() if name in names}
            if child.format == LAUNCH_MATERIALIZER_FORMAT:
                child = _materialize_launch_artifact(
                    child, values, target=endpoint.target
                )
                names = {slot.name for slot in child.parameter_abi.slots}
                values = {
                    name: value for name, value in values.items() if name in names
                }
            if child.result_abi != artifact.result_abi:
                raise ExecutionError(
                    "Q4480: logical shot binding changed its result ABI"
                )
            validate_artifact_angles(child, values)
            guard.add(child)
            children.append(
                (
                    child,
                    Invocation.create(parameters=values, shots=1, seed=invocation.seed),
                )
            )
    except ExecutionError:
        raise
    except (ValueError, QamomileError) as error:
        raise ExecutionError(
            f"Q4480: logical shot materialization failed: {error}"
        ) from error
    return tuple(children)
