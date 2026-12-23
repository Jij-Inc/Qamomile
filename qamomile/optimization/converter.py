"""Problem verification, quantum program construction and result decoding."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Generic, TypeAlias, TypeVar, overload

import ommx.v1
from typing_extensions import TypeVar as DefaultTypeVar

from qamomile.compilation import RunRecord, SampleResult
from qamomile.ir import Program
from qamomile.types import Bits, Shot, is_type_assignable

from ._ommx import OMMXProblem
from .model import BinaryModel, DecodedSamples

Problem: TypeAlias = BinaryModel | ommx.v1.Instance
ProblemT = DefaultTypeVar("ProblemT", bound=Problem, default=Problem, covariant=True)
_Data = TypeVar("_Data")
_Result = TypeVar("_Result", bound=DecodedSamples | None)


def verify_unconstrained(problem: Problem) -> None:
    """Check whether the user supplied a problem without active constraints.

    Args:
        problem (Problem): User's model or OMMX instance.

    Raises:
        ValueError: If active constraints still require a modeling decision.
    """
    if isinstance(problem, ommx.v1.Instance) and problem.constraints:
        ids = [row.id for row in problem.constraints]
        raise ValueError(
            f"Active OMMX constraints {ids} require an unconstrained formulation. "
            "Apply an OMMX penalty method with your chosen weights before "
            "constructing this converter."
        )


def sample_result(record: RunRecord) -> SampleResult:
    """Read the measured output of a quantum program.

    Args:
        record (RunRecord): Result of running a measurement program.

    Returns:
        SampleResult: Measured bit strings with their occurrence counts.

    Raises:
        TypeError: If the supplied record does not contain sampled measurements.
    """
    if not isinstance(record, RunRecord) or not isinstance(record.result, SampleResult):
        raise TypeError("decode expects a RunRecord containing sampled measurements")
    return record.result


def decision_bits(record: RunRecord, width: int) -> SampleResult:
    """Read a flat measured decision register of the requested width.

    Args:
        record (RunRecord): Completed measurement run.
        width (int): Expected number of decision bits.

    Returns:
        SampleResult: Samples in circuit output order.

    Raises:
        ValueError: If the recorded result signature or width differs.
    """
    result = sample_result(record)
    if (
        result.width != width
        or result.result_abi is None
        or not is_type_assignable(Shot[Bits[width]], result.result_abi.type)
    ):
        raise ValueError(f"expected a Shot[Bits[{width}]] decision register")
    return result


class Converter(ABC, Generic[_Data, _Result, ProblemT]):
    """Build quantum programs for a verified problem and interpret their outputs.

    A new method implements three hooks. In ``verify``, inspect the supplied
    problem while its active constraints and variable types are still visible.
    In ``program``, build the circuit using the normalized ``self.model``. In
    ``_decode_model``, return ``DecodedSamples`` in the working model's
    variable order and value domain. A method that infers one assignment
    returns one row with one occurrence. A postselected method can return
    ``None`` when no shots succeed. The inherited ``decode`` restores the
    caller's variable IDs and evaluates OMMX outputs on the supplied instance.

    The first two generic parameters describe what ``_decode_model`` accepts
    and returns. A converter can propagate the third parameter to preserve the
    input problem type for static checking.
    """

    def __init__(self, problem: ProblemT) -> None:
        """Verify the supplied problem before normalizing its variables.

        Args:
            problem (Problem): Binary or spin polynomial, or an OMMX SDK 2 instance.

        Raises:
            TypeError: If the input has an unsupported type.
            ValueError: If the quantum method cannot represent the problem.
        """
        if not isinstance(problem, (BinaryModel, ommx.v1.Instance)):
            raise TypeError("problem must be a BinaryModel or ommx.v1.Instance")
        self.verify(problem)
        self._ommx: OMMXProblem | None
        if isinstance(problem, BinaryModel):
            self._ommx = None
            self._model = problem
        else:
            self._ommx = self._prepare_ommx(problem)
            self._model = self._ommx.model

    def _prepare_ommx(self, instance: ommx.v1.Instance) -> OMMXProblem:
        """Encode a verified instance and retain its inverse substitutions.

        Override this when a circuit requires a specific integer encoding.

        Args:
            instance (ommx.v1.Instance): Original problem accepted by ``verify``.

        Returns:
            OMMXProblem: Binary cost and snapshots for original-domain evaluation.

        Raises:
            ValueError: If the default binary encoding cannot represent the input.
        """
        return OMMXProblem._from_verified_input(instance)

    @property
    def model(self) -> BinaryModel:
        """Return the polynomial in the converter's working variables."""
        return self._model

    @abstractmethod
    def verify(self, problem: Problem) -> None:
        """Check the method's input requirements before any normalization.

        Args:
            problem (Problem): Unmodified input, including active OMMX constraints.

        Raises:
            ValueError: If the method cannot handle this problem.
        """

    @abstractmethod
    def program(self, *args: Any, **settings: Any) -> Program:
        """Build a quantum program using the concrete converter's settings.

        Args:
            *args: Positional settings defined by the concrete method.
            **settings: Method-specific circuit settings such as layer count.

        Returns:
            Program: A program to run or use to estimate observables.
        """

    @abstractmethod
    def _decode_model(self, data: _Data) -> _Result:
        """Interpret a method's observations in the working model's variable IDs.

        Args:
            data (_Data): Measurements or observable expectations for this method.

        Returns:
            _Result: Model-domain samples or None if no postselected shots succeed.
        """

    @overload
    def decode(
        self: Converter[_Data, DecodedSamples, BinaryModel], data: _Data
    ) -> DecodedSamples: ...

    @overload
    def decode(
        self: Converter[_Data, DecodedSamples, ommx.v1.Instance], data: _Data
    ) -> ommx.v1.SampleSet: ...

    @overload
    def decode(
        self: Converter[_Data, DecodedSamples | None, BinaryModel], data: _Data
    ) -> DecodedSamples | None: ...

    @overload
    def decode(
        self: Converter[_Data, DecodedSamples | None, ommx.v1.Instance], data: _Data
    ) -> ommx.v1.SampleSet | None: ...

    @overload
    def decode(self, data: _Data) -> DecodedSamples | ommx.v1.SampleSet | None: ...

    def decode(self, data: _Data) -> DecodedSamples | ommx.v1.SampleSet | None:
        """Return decoded observations in the input problem's representation.

        Args:
            data (_Data): Method-specific observations, in circuit or observable order.

        Returns:
            DecodedSamples | ommx.v1.SampleSet | None: DecodedSamples for a
                BinaryModel. An OMMX input returns an evaluated SampleSet with
                one sample ID per occurrence. If no postselected shots succeed,
                returns None.

        Raises:
            ValueError: If decoded samples do not match the working model, or if an
                OMMX sample set would exceed one million observation IDs.
            TypeError: If a method returns an unsupported readout.
        """
        decoded = self._decode_model(data)
        if decoded is None:
            return None
        if not isinstance(decoded, DecodedSamples):
            raise TypeError("expected DecodedSamples from _decode_model")
        if decoded.vartype != self.model.vartype or any(
            tuple(key for key, _ in row.assignment) != self.model.variables
            for row in decoded.samples
        ):
            raise ValueError(
                "decoded distribution does not match the model's variables and domain"
            )
        if self._ommx is None:
            return decoded
        return self._ommx._evaluate_rows(
            [(row.assignment, row.occurrences) for row in decoded.samples]
        )
