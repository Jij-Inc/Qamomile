"""Normalize target protocols and consume authoritative native lowering plans.

Compile and launch drivers share these checks. This module translates immutable
protocol facts; requirement inference and lowering-route decisions stay in Rust.
"""

from __future__ import annotations

from dataclasses import dataclass

from ._native import compiler as native
from .compilation import CircuitTarget, CompilationTarget, LaunchTarget
from .effects import Requirement
from .errors import ArtifactError
from .ir import Program

_LAUNCH_CLOSABLE_REQUIREMENTS = frozenset(
    {
        Requirement.DYNAMIC_CLASSICAL_INDEX,
        Requirement.DYNAMIC_QUBIT_SELECTION,
        Requirement.HOST_DISPATCH,
        Requirement.PARAMETERIZED_EXECUTION,
        Requirement.LOGICAL_SHOT_CONTEXT,
    }
)


_CIRCUIT_LAUNCH_CLOSABLE_REQUIREMENTS = frozenset(
    {
        Requirement.DYNAMIC_CLASSICAL_INDEX,
        Requirement.DYNAMIC_QUBIT_SELECTION,
        Requirement.HOST_DISPATCH,
    }
)


def _target_launch_profile(
    target: CompilationTarget,
) -> tuple[frozenset[Requirement], bool]:
    """Normalize one target's transient launch-lowering protocols.

    Args:
        target (CompilationTarget): Candidate artifact target.

    Returns:
        tuple[frozenset[Requirement], bool]: Materializable requirements and
        whether the target can emit finite circuit families.

    Raises:
        ArtifactError: If the target advertises ambiguous or invalid launch
            protocols.
    """

    if isinstance(target, CircuitTarget) and isinstance(target, LaunchTarget):
        raise ArtifactError("Q7046: target has ambiguous launch protocols")
    if isinstance(target, CircuitTarget):
        materialized = _CIRCUIT_LAUNCH_CLOSABLE_REQUIREMENTS
        if getattr(target, "supports_indexed_shots", False) is True:
            materialized = materialized | {Requirement.LOGICAL_SHOT_CONTEXT}
        return materialized, True
    if not isinstance(target, LaunchTarget):
        return frozenset(), False
    materialized = target.launch_materialized_requirements
    if (
        not isinstance(materialized, frozenset)
        or not materialized
        or any(not isinstance(item, Requirement) for item in materialized)
        or not materialized.issubset(_LAUNCH_CLOSABLE_REQUIREMENTS)
    ):
        raise ArtifactError("Q7046: invalid launch-materialization contract")
    return materialized, False


def _target_requirements(
    program: Program,
    supported: frozenset[Requirement],
) -> frozenset[Requirement]:
    """Plan semantic target compatibility through the native compiler.

    Args:
        program (Program): Closed verified entry with authoritative requirements.
        supported (frozenset[Requirement]): Immutable target capability profile.

    Returns:
        frozenset[Requirement]: Compiler-derived entry requirements.

    Raises:
        ArtifactError: If an installed native planner rejects the request or
            returns an internally inconsistent capability plan.
    """

    planner = getattr(native, "plan_target", None)
    if not callable(planner):
        raise ArtifactError("Q7016: installed native compiler has no target planner")
    labels = [item.value for item in Requirement if item in supported]
    try:
        plan = planner(program._native_program(), labels)
        required = frozenset(Requirement(item) for item in plan.required)
        native_supported = frozenset(Requirement(item) for item in plan.supported)
        missing = frozenset(Requirement(item) for item in plan.missing)
    except (TypeError, ValueError) as error:
        raise ArtifactError(f"Q7016: native target planning failed: {error}") from error
    if (
        native_supported != supported
        or bool(plan.compatible) != (not missing)
        or missing != required - native_supported
    ):
        raise ArtifactError(
            "Q7016: native target plan disagrees with its input contract"
        )
    return required


@dataclass(frozen=True, slots=True)
class _TargetLoweringPlan:
    """Checked projection of native target planning facts.

    Args:
        required (frozenset[Requirement]): Complete execution requirements.
        missing (frozenset[Requirement]): Requirements absent from the target.
        materialized (frozenset[Requirement]): Requirements satisfied at launch.
        unsupported (frozenset[Requirement]): Missing facts no launch route closes.
        route (str): Native route when a reusable circuit cannot be emitted.
        reusable_circuit_requirements (frozenset[Requirement] | None): Residual
            execution requirements if a certified circuit can be emitted now.
        stage (str): Report identity for this native planning boundary.
    """

    required: frozenset[Requirement]
    missing: frozenset[Requirement]
    materialized: frozenset[Requirement]
    unsupported: frozenset[Requirement]
    route: str
    reusable_circuit_requirements: frozenset[Requirement] | None
    stage: str = "native-lowering-planning"


def _plan_target_lowering(
    program: Program,
    target: CompilationTarget,
) -> _TargetLoweringPlan:
    """Select one transient target-lowering route through Rust.

    Args:
        program (Program): Closed verified entry with authoritative requirements.
        target (CompilationTarget): Capabilities and launch protocol facts.

    Returns:
        _TargetLoweringPlan: Checked native requirements and selected route.

    Raises:
        ArtifactError: If target protocols are invalid or an installed native
            planner rejects or contradicts the request.
    """

    supported = target.capabilities.requirements
    promised, circuit_family = _target_launch_profile(target)
    planner = getattr(native, "plan_target_lowering", None)
    if not callable(planner):
        raise ArtifactError("Q7016: installed native compiler has no lowering planner")
    supported_labels = [item.value for item in Requirement if item in supported]
    promised_labels = [item.value for item in Requirement if item in promised]
    try:
        plan = planner(
            program._native_program(),
            supported_labels,
            promised_labels,
            circuit_family,
        )
        required = frozenset(Requirement(item) for item in plan.required)
        native_supported = frozenset(Requirement(item) for item in plan.supported)
        missing = frozenset(Requirement(item) for item in plan.missing)
        materialized = frozenset(Requirement(item) for item in plan.materialized)
        unsupported = frozenset(Requirement(item) for item in plan.unsupported)
        route = plan.route
        reusable = (
            None
            if plan.reusable_circuit_requirements is None
            else frozenset(
                Requirement(item) for item in plan.reusable_circuit_requirements
            )
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise ArtifactError(
            f"Q7016: native lowering planning failed: {error}"
        ) from error
    if (
        native_supported != supported
        or missing != required - supported
        or materialized
        != (missing & promised)
        | (
            required & promised & {Requirement.LOGICAL_SHOT_CONTEXT}
            if isinstance(target, LaunchTarget)
            else frozenset()
        )
        or unsupported != missing - materialized
        or (
            reusable is not None
            and (
                route not in {"circuit_family", "launch_materialized"}
                or not circuit_family
                or not missing
                or unsupported
                or reusable != required - materialized
            )
        )
        or route
        not in {
            "direct",
            "circuit_family",
            "launch_materialized",
            "shot_execution",
            "unsupported",
        }
    ):
        raise ArtifactError("Q7016: native lowering plan is internally inconsistent")
    return _TargetLoweringPlan(
        required, missing, materialized, unsupported, route, reusable
    )
