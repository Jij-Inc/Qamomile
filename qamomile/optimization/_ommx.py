"""Internal OMMX normalization and original-instance evaluation for converters."""

from __future__ import annotations

import math
from dataclasses import dataclass

import ommx.v1

from .model import BinaryDomain, BinaryModel

_MAX_OMMX_EVALUATION_ROWS = 1_000_000


@dataclass(frozen=True, slots=True, init=False)
class OMMXProblem:
    """An OMMX instance paired with the binary model a converter works on.

    Both OMMX instances are retained as immutable serialized values. The
    transformed copy owns the binary substitutions; the original copy remains
    authoritative for objective and constraint evaluation. No mutable
    caller-owned instance is retained.
    """

    _original_bytes: bytes
    _transformed_bytes: bytes
    model: BinaryModel[BinaryDomain]

    @classmethod
    def _from_verified_input(cls, instance: ommx.v1.Instance) -> OMMXProblem:
        """Build a quantum cost from the objective of an accepted instance.

        Args:
            instance (ommx.v1.Instance): Problem already checked by its converter.
                Every remaining active constraint is enforced by that quantum method.

        Returns:
            OMMXProblem: A binary cost and the original evaluation snapshot.

        Raises:
            ValueError: If a free decision variable is neither binary nor
                integer, or an integer variable has an infinite bound.
        """
        analysis = instance.decision_variable_analysis()
        restored_ids = analysis.fixed().keys() | analysis.dependent()
        for variable in instance.decision_variables:
            if variable.id in restored_ids:
                continue
            if variable.kind not in (variable.BINARY, variable.INTEGER):
                raise ValueError(
                    f"OMMX variable {variable.id} of kind {variable.kind} "
                    "requires a user-specified binary encoding"
                )
            if variable.kind == variable.INTEGER and not (
                math.isfinite(variable.lower) and math.isfinite(variable.upper)
            ):
                raise ValueError(
                    f"integer OMMX variable {variable.id} needs finite bounds"
                )
        original_bytes = instance.to_bytes()
        transformed = ommx.v1.Instance.from_bytes(original_bytes)
        for constraint in transformed.constraints:
            transformed.relax_constraint(constraint.id, "enforced_by_converter")
        transformed.as_minimization_problem()
        transformed.log_encode()
        coefficients, constant = transformed.as_hubo_format()
        return cls._from_conversion(original_bytes, transformed, coefficients, constant)

    @classmethod
    def _from_conversion(
        cls,
        original_bytes: bytes,
        transformed: ommx.v1.Instance,
        coefficients: dict[tuple[int, ...], float],
        constant: float,
    ) -> OMMXProblem:
        """Capture OMMX's substitutions alongside the corresponding binary cost.

        Args:
            original_bytes (bytes): Input snapshot for final evaluation.
            transformed (ommx.v1.Instance): Working instance after binary encoding.
            coefficients (dict): Multilinear cost terms keyed by variable IDs.
            constant (float): Scalar offset of the cost.

        Returns:
            OMMXProblem: Frozen correspondence between the two models.
        """
        analysis = transformed.decision_variable_analysis()
        restored_ids = analysis.fixed().keys() | analysis.dependent()
        problem = object.__new__(cls)
        object.__setattr__(problem, "_original_bytes", original_bytes)
        object.__setattr__(problem, "_transformed_bytes", transformed.to_bytes())
        object.__setattr__(
            problem,
            "model",
            BinaryModel.from_hubo(
                coefficients,
                constant,
                variables=tuple(
                    variable.id
                    for variable in transformed.decision_variables
                    if variable.kind == variable.BINARY
                    and variable.id not in restored_ids
                ),
            ),
        )
        return problem

    @property
    def original_instance(self) -> ommx.v1.Instance:
        """Return a fresh copy of the authoritative original instance."""

        return ommx.v1.Instance.from_bytes(self._original_bytes)

    @property
    def transformed_instance(self) -> ommx.v1.Instance:
        """Return a fresh copy owning substitutions and penalty metadata."""

        return ommx.v1.Instance.from_bytes(self._transformed_bytes)

    def _evaluate_rows(
        self, rows: list[tuple[tuple[tuple[int, int], ...], int]]
    ) -> ommx.v1.SampleSet:
        """Restore original variables once per row and keep every observation ID.

        Args:
            rows (list): Validated binary assignments and positive observation counts.

        Returns:
            ommx.v1.SampleSet: Candidates evaluated on the input instance.

        Raises:
            ValueError: If constructing all OMMX observation IDs exceeds the limit.
        """
        if sum(count for _, count in rows) > _MAX_OMMX_EVALUATION_ROWS:
            raise ValueError(
                "OMMX decoding creates one sample ID per observation and supports up to "
                "one million observations per call. Run and decode in smaller batches."
            )
        transformed = self.transformed_instance
        original = self.original_instance
        original_ids = tuple(v.id for v in original.decision_variables)
        observations = ommx.v1.Samples({})
        first_id = 0
        for assignment, count in rows:
            restored = transformed.evaluate(
                ommx.v1.State(dict(assignment))
            ).state.entries
            state = ommx.v1.State({i: restored[i] for i in original_ids})
            observations.append(list(range(first_id, first_id + count)), state)
            first_id += count
        return original.evaluate_samples(observations)


__all__ = ["OMMXProblem"]
