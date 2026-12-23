"""Dispatch validated invocations and enforce result contracts at retrieval.

Public lifecycle models stay in compilation. This driver owns transient launch
selection, job wrapping and ordered batching; endpoints own SDK execution.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from ._launch_materialization import (
    _current_shot_children,
    _materialize_launch_artifact,
    _select_artifact_family_variant,
)
from .compilation import (
    ARTIFACT_FAMILY_FORMAT,
    LAUNCH_MATERIALIZER_FORMAT,
    BatchExecutionEndpoint,
    CircuitTarget,
    CompiledProgram,
    ExecutionContract,
    ExecutionEndpoint,
    ExecutionResult,
    ExecutionSnapshot,
    ExecutionSnapshotKind,
    Invocation,
    InvocationPolicyEndpoint,
    Job,
    JobStatus,
    SampleResult,
    SubmittedJob,
    ValidationEndpoint,
    ValidationResult,
)
from .effects import Requirement
from .errors import ExecutionError
from .ir import FrozenMapping

_MAX_EXECUTION_BATCH_INVOCATIONS = 4096


@dataclass(frozen=True, slots=True)
class _ValidatedJob:
    """Enforce program results or an explicitly selected provider validation.

    Args:
        inner (Job): Submitted endpoint job.
        artifact (CompiledProgram): Sealed program with its source result ABI.
        shots (int): Requested logical sample population.
        validation_only (bool): Whether the endpoint explicitly validates the
            request instead of executing it for program results.
    """

    inner: Job
    artifact: CompiledProgram
    shots: int
    validation_only: bool = False

    @property
    def job_id(self) -> str:
        """Return the underlying endpoint job identity.

        Returns:
            str: Endpoint-owned job identity.
        """

        return self.inner.job_id

    @property
    def status(self) -> JobStatus:
        """Return the underlying endpoint job status.

        Returns:
            JobStatus: Current status supplied by the endpoint.
        """

        return self.inner.status

    def metadata(self) -> Mapping[str, object]:
        """Expose optional provider diagnostics without requiring new job methods.

        Returns:
            Mapping[str, object]: Detached top-level metadata with the checked
                job identity, or only that identity for a basic endpoint job.

        Raises:
            ExecutionError: If a provider metadata hook returns an invalid shape.
        """

        metadata = getattr(self.inner, "metadata", None)
        if not callable(metadata):
            return {"job_id": self.job_id}
        values = metadata()
        if not isinstance(values, Mapping) or any(
            not isinstance(key, str) for key in values
        ):
            raise ExecutionError("Q8150: endpoint job metadata must have string keys")
        return {**values, "job_id": self.job_id}

    def result(self, timeout: float | None = None) -> ExecutionResult:
        """Require the result kind selected before submission.

        Args:
            timeout (float | None): Optional nonnegative wait limit in seconds.

        Returns:
            ExecutionResult: Validated program output or provider validation.

        Raises:
            ExecutionError: If the endpoint returns the wrong result kind or
                its program output disagrees with the source ABI.
            TimeoutError: If the endpoint's local wait deadline expires.
        """

        result = self.inner.result(timeout)
        if self.validation_only:
            if not isinstance(result, ValidationResult):
                raise ExecutionError(
                    "Q8151: validation endpoint did not return a validation report"
                )
            return result
        if isinstance(result, ValidationResult):
            raise ExecutionError(
                "Q8151: execution endpoint returned validation instead of program results"
            )
        if self.artifact.result_abi.per_shot or self.artifact.result_abi.width:
            if not isinstance(result, SampleResult):
                raise ExecutionError("Q8118: sampled ResultABI received a value result")
            if (
                result.shots != self.shots
                or result.width != self.artifact.result_abi.width
            ):
                raise ExecutionError(
                    "Q8119: execution result disagrees with the invocation or ResultABI"
                )
            return replace(result, result_abi=self.artifact.result_abi)
        if isinstance(result, SampleResult):
            raise ExecutionError("Q8120: value ResultABI received a sample result")
        return result

    def cancel(self) -> None:
        """Delegate best-effort cancellation to the endpoint job."""

        self.inner.cancel()

    def snapshot(self) -> ExecutionSnapshot:
        """Capture endpoint state while retaining validated local results.

        Returns:
            ExecutionSnapshot: Remote reference tree or typed completed result.
        """

        snapshot = self.inner.snapshot()
        if snapshot.kind is ExecutionSnapshotKind.LOCAL:
            return ExecutionSnapshot.completed(self.result())
        return snapshot


def execute_batch(
    artifact: CompiledProgram,
    *,
    on: ExecutionEndpoint,
    parameters: Sequence[Mapping[str, object]],
    shots: int = 1,
    seed: int | None = None,
) -> tuple[ExecutionResult, ...]:
    """Execute an ordered parameter batch against one compiled artifact.

    Each row is an independent invocation. Explicit integer seeds advance from
    ``seed`` in source order; None remains unspecified for every row.
    Returned results retain that same order. Reference
    execution reuses the retained verified owner; other endpoints retain
    their ordinary per-invocation launch behavior.
    All argument shapes are checked before the first launch. Sequential
    endpoints can still fail on later preparation or execution; the operation
    does not promise atomic submission.

    Args:
        artifact (CompiledProgram): Compiled immutable target artifact reused
            for every invocation.
        on (ExecutionEndpoint): Endpoint whose target and capabilities accept
            ``artifact``.
        parameters (Sequence[Mapping[str, object]]): Ordered runtime parameter
            mappings. At most 4096 invocations may be submitted together.
        shots (int): Positive observation count used for every invocation.
        seed (int | None): Explicit unsigned 64-bit seed for the first row,
            including zero. Each later row uses the next seed, without wrapping.
            None (the default) leaves randomness to the endpoint for every row.

    Returns:
        tuple[ExecutionResult, ...]: Program outputs or validation reports in
            parameter-row order, according to the selected endpoint.

    Raises:
        TypeError: If the artifact, endpoint, or parameter batch has an invalid
            public shape.
        ValueError: If the batch is too large or an invocation value is outside
            its accepted range.
        ExecutionError: If the artifact cannot run on the endpoint or execution
            fails or returns a result inconsistent with the sealed ABI.
    """

    if not isinstance(artifact, CompiledProgram):
        raise TypeError("execute_batch expects an CompiledProgram")
    if not isinstance(on, ExecutionEndpoint):
        raise TypeError("on= must implement ExecutionEndpoint")
    validation_only = isinstance(on, ValidationEndpoint) and on.validation_only
    if not isinstance(parameters, Sequence):
        raise TypeError("parameters= must be an ordered sequence of mappings")
    if len(parameters) > _MAX_EXECUTION_BATCH_INVOCATIONS:
        raise ValueError(
            "execute_batch accepts at most "
            f"{_MAX_EXECUTION_BATCH_INVOCATIONS} invocations"
        )
    if artifact.target_fingerprint != on.target.fingerprint:
        raise ExecutionError(
            "Q8129: artifact target does not match execution endpoint target"
        )

    rows = tuple(parameters)
    if any(not isinstance(row, Mapping) for row in rows):
        raise TypeError("parameters= rows must be mappings")
    base = Invocation.create(shots=shots, seed=seed)
    invocations: list[Invocation] = []
    for index, row in enumerate(rows):
        row_seed = None if base.seed is None else base.seed + index
        invocation = Invocation.create(parameters=row, shots=shots, seed=row_seed)
        bound = artifact.parameter_abi.bind(invocation.values())
        invocation = Invocation(
            FrozenMapping.from_mapping(dict(bound)), invocation.shots, invocation.seed
        )
        if isinstance(on, InvocationPolicyEndpoint):
            on.validate_invocation(invocation)
        invocations.append(invocation)
    if not isinstance(on, BatchExecutionEndpoint) or artifact.format in {
        "qamomile.shot-execution.v1",
        LAUNCH_MATERIALIZER_FORMAT,
        ARTIFACT_FAMILY_FORMAT,
    }:
        return tuple(
            _submit_with_invocation(
                artifact,
                on=on,
                parameters=invocation.values(),
                shots=invocation.shots,
                seed=invocation.seed,
                validation_only=validation_only,
            )[0].result()
            for invocation in invocations
        )

    from .circuit import validate_artifact_angles

    if isinstance(on.target, CircuitTarget):
        for invocation in invocations:
            validate_artifact_angles(artifact, invocation.values())
    jobs = on.launch_batch(artifact, tuple(invocations))
    if (
        not isinstance(jobs, tuple)
        or len(jobs) != len(invocations)
        or any(not isinstance(job, Job) for job in jobs)
    ):
        raise ExecutionError(
            "Q8128: endpoint batch launch did not return one Job per invocation"
        )
    return tuple(
        _ValidatedJob(
            job,
            artifact,
            invocation.shots,
            validation_only,
        ).result()
        for job, invocation in zip(jobs, invocations, strict=True)
    )


def _submit_with_invocation(
    artifact: CompiledProgram,
    *,
    on: ExecutionEndpoint,
    parameters: Mapping[str, object] | None = None,
    shots: int = 1,
    seed: int | None = None,
    validation_only: bool | None = None,
) -> tuple[SubmittedJob, Invocation]:
    """Submit once with a fixed result kind and normalized outer invocation.

    Args:
        artifact (CompiledProgram): Immutable compiled target artifact.
        on (ExecutionEndpoint): Endpoint accepting the artifact's target.
        parameters (Mapping[str, object] | None): Source runtime values, or None
            when no explicit values are supplied.
        shots (int): Positive requested observation count.
        seed (int | None): Explicit unsigned 64-bit seed, including zero;
            None leaves randomness to the endpoint.
        validation_only (bool | None): Result kind already selected by a batch;
            None derives it from the endpoint before preparation.

    Returns:
        tuple[SubmittedJob, Invocation]: Checked job and Rust-normalized request.

    Raises:
        TypeError: If the artifact, endpoint, or arguments have invalid shapes.
        ValueError: If invocation values are outside their accepted range.
        ExecutionError: If endpoint compatibility, preparation, or launch fails.
    """

    if not isinstance(artifact, CompiledProgram):
        raise TypeError("submit expects an CompiledProgram")
    if not isinstance(on, ExecutionEndpoint):
        raise TypeError("on= must implement ExecutionEndpoint")
    if validation_only is None:
        validation_only = isinstance(on, ValidationEndpoint) and on.validation_only
    if artifact.target_fingerprint != on.target.fingerprint:
        raise ExecutionError(
            "Q8129: artifact target does not match execution endpoint target"
        )
    invocation = Invocation.create(parameters=parameters, shots=shots, seed=seed)
    bound = artifact.parameter_abi.bind(invocation.values())
    recorded_invocation = Invocation(
        FrozenMapping.from_mapping(dict(bound)),
        invocation.shots,
        invocation.seed,
    )
    if isinstance(on, InvocationPolicyEndpoint):
        on.validate_invocation(recorded_invocation)
    from ._shot_execution import ShotExecutable, ShotJob
    from .circuit import validate_artifact_angles

    if getattr(artifact.payload, "shot_template", None) is not None:
        validate_artifact_angles(artifact, recorded_invocation.values())
        launch = getattr(on, "_launch_shot_template", None)
        if not callable(launch):
            raise ExecutionError(
                "Q4481: endpoint does not support compiled indexed templates"
            )
        on.capabilities.require(
            ExecutionContract(
                on.target.name,
                artifact.execution_contract.requirements
                - {
                    Requirement.LOGICAL_SHOT_CONTEXT,
                    Requirement.DYNAMIC_CLASSICAL_INDEX,
                    Requirement.HOST_DISPATCH,
                },
            )
        )
        job = launch(artifact, recorded_invocation)
        if not isinstance(job, Job):
            raise ExecutionError("Q8128: indexed template launch did not return a Job")
        return (
            _ValidatedJob(job, artifact, invocation.shots, validation_only),
            recorded_invocation,
        )
    if isinstance(artifact.payload, ShotExecutable):
        if validation_only:
            raise ExecutionError(
                "Q8152: validation endpoints cannot execute segmented shot plans; "
                "subsequent submissions require actual measurement results"
            )
        if artifact.payload.target_format != on.target.name:
            raise ExecutionError("Q8129: shot plan target does not match endpoint")
        on.capabilities.require(
            ExecutionContract(on.target.name, artifact.execution_contract.requirements)
        )
        job = ShotJob(artifact, on, recorded_invocation)
        return (
            _ValidatedJob(job, artifact, invocation.shots, validation_only),
            recorded_invocation,
        )
    selected_artifact = artifact
    if artifact.format == LAUNCH_MATERIALIZER_FORMAT:
        if (
            Requirement.LOGICAL_SHOT_CONTEXT in artifact.execution_contract.requirements
            and isinstance(on.target, CircuitTarget)
        ):
            launch = getattr(on, "_launch_indexed", None)
            if not callable(launch):
                raise ExecutionError(
                    "Q4480: endpoint does not support indexed shot execution"
                )
            children = _current_shot_children(artifact, on, recorded_invocation)
            job = launch(artifact, recorded_invocation, children)
            return (
                _ValidatedJob(job, artifact, invocation.shots, validation_only),
                recorded_invocation,
            )
        selected_artifact = _materialize_launch_artifact(
            artifact,
            dict(bound),
            target=on.target,
            invocation=recorded_invocation,
        )
    elif artifact.format == ARTIFACT_FAMILY_FORMAT:
        selected_artifact = _select_artifact_family_variant(
            artifact,
            dict(bound),
            target_format=on.target.name,
        )
    if selected_artifact is not artifact:
        selected_names = {slot.name for slot in selected_artifact.parameter_abi.slots}
        bound = tuple((name, value) for name, value in bound if name in selected_names)
    on.capabilities.require(selected_artifact.execution_contract)
    normalized = Invocation(
        FrozenMapping.from_mapping(dict(bound)),
        invocation.shots,
        invocation.seed,
    )
    if isinstance(on.target, CircuitTarget):
        validate_artifact_angles(selected_artifact, normalized.values())
    job = on.launch(selected_artifact, normalized)
    if not isinstance(job, Job):
        raise ExecutionError("Q8128: endpoint launch did not return a Job")
    return (
        _ValidatedJob(job, artifact, invocation.shots, validation_only),
        recorded_invocation,
    )
