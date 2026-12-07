"""Pauli Correlation Encoding over the shared optimization model."""

from __future__ import annotations

import math
from collections.abc import Mapping
from types import MappingProxyType

import qamomile as qm
from qamomile._native import compiler as native
from qamomile.observable import Hamiltonian, Pauli, PauliFactor, PauliWord

from .._pauli_readout import (
    ExpectationVector,
    expectation_values,
    verify_quadratic_problem,
)
from ..converter import Converter, Problem, ProblemT
from ..model import DecodedSample, DecodedSamples, VarType
from ._programs import _pce_state


class PCEConverter(Converter[ExpectationVector, DecodedSamples[VarType], ProblemT]):
    """Encode each model variable with one fixed-order Pauli word.

    Estimate ``observables`` on the state returned by ``program()``. Use
    ``relaxed_cost`` to score a continuous spin vector during optimization and
    ``decode`` to sign-round the final measured expectations.
    """

    def __init__(
        self,
        problem: ProblemT,
        *,
        correlator_order: int = 2,
        num_qubits: int | None = None,
    ) -> None:
        """Assign Pauli observables to the model's variable IDs.

        Args:
            problem (Problem): Unconstrained binary/spin model or OMMX instance.
            correlator_order (int): Positive number of factors in each Pauli word.
            num_qubits (int | None): Physical width; defaults to the minimum capacity.

        Raises:
            ValueError: If the problem, register width or order cannot be encoded.
        """

        super().__init__(problem)
        self._correlator_order = correlator_order
        _validate_capacity_inputs(self.model.num_variables, correlator_order)
        if num_qubits is not None and type(num_qubits) is not int:
            raise TypeError("num_qubits must be an integer")
        if num_qubits is not None and num_qubits < 0:
            raise ValueError("num_qubits must be non-negative")
        derive = getattr(self.model._native_model, "pauli_correlation_plan", None)
        if not callable(derive):
            raise TypeError("Q7570: native Pauli correlation planning is unavailable")
        try:
            plan = derive(correlator_order, num_qubits)
        except OverflowError as error:
            raise ValueError(
                "Q7571: PCE request exceeds its capacity budget"
            ) from error
        width, words = _decode_native_plan(
            plan,
            self.model.num_variables,
            self.correlator_order,
        )
        if num_qubits is not None and width != num_qubits:
            raise TypeError("Q7575: malformed native Pauli correlation plan")
        self._num_qubits = width
        self._observables = tuple(
            Hamiltonian(
                ((PauliWord(tuple(PauliFactor(i, axis) for i, axis in word)), 1.0),),
                num_qubits=width,
            )
            for word in words
        )
        self._native_plan = plan

    def verify(self, problem: Problem) -> None:
        """Check that PCE accepts the supplied problem.

        Args:
            problem (Problem): Problem before conversion to the computation model.

        Raises:
            ValueError: If OMMX constraints remain active or a BinaryModel
                exceeds degree two. OMMX degree is checked after binary encoding.
        """

        verify_quadratic_problem(problem)

    @property
    def correlator_order(self) -> int:
        """Return the number of Pauli factors assigned to each variable."""

        return self._correlator_order

    @property
    def num_qubits(self) -> int:
        """Return the number of qubits used by the encoding."""

        return self._num_qubits

    @property
    def observables(self) -> tuple[Hamiltonian, ...]:
        """Return one observable per variable in model order."""

        return self._observables

    def program(self, *, layers: int = 1) -> qm.Program:
        """Return a state preparation for estimating correlations.

        Args:
            layers (int): Positive number of variational layers. The runtime
                parameter ``thetas`` contains ``2 * num_qubits * layers`` angles.

        Returns:
            qm.Program: Unmeasured state-preparation program.

        Raises:
            TypeError: If layers is not an integer.
            ValueError: If layers is less than one.
        """

        width = self.num_qubits
        if type(width) is not int or type(layers) is not int:
            raise TypeError("width and layers must be integers")
        if width < 1 or layers < 1:
            raise ValueError("width and layers must be positive")
        return _pce_state.specialize(width=width, layers=layers)

    @staticmethod
    def min_num_qubits(num_variables: int, correlator_order: int) -> int:
        """Return the smallest ``n >= k`` with enough k-body Pauli words.

        Args:
            num_variables (int): Nonnegative number of model variables.
            correlator_order (int): Number ``k`` of qubits each Pauli word acts on.

        Returns:
            int: Smallest register width that provides one word per variable.

        Raises:
            TypeError: If an input is not an integer, or native Pauli correlation
                planning is unavailable or returns a malformed width.
            ValueError: If an input is out of range or the request exceeds the
                capacity budget.
        """

        _validate_capacity_inputs(num_variables, correlator_order)
        derive = getattr(native, "minimum_pce_qubits", None)
        if not callable(derive):
            raise TypeError("Q7570: native Pauli correlation planning is unavailable")
        try:
            width = derive(num_variables, correlator_order)
        except OverflowError as error:
            raise ValueError(
                "Q7571: PCE request exceeds its capacity budget"
            ) from error
        if type(width) is not int or width < correlator_order:
            raise TypeError("Q7575: malformed native Pauli correlation plan")
        return width

    @property
    def observable_by_variable(self) -> Mapping[int, Hamiltonian]:
        """Return original variable IDs mapped to their observables."""

        return MappingProxyType(
            dict(zip(self.model.variables, self.observables, strict=True))
        )

    def relaxed_cost(self, expectations: ExpectationVector) -> float:
        """Evaluate the spin objective at continuous coordinates.

        Args:
            expectations (ExpectationVector): Relaxed spins in observable order.

        Returns:
            float: Continuous model cost including its constant offset.

        Raises:
            TypeError: If expectations is not a real numeric sequence, or native
                Pauli correlation planning is unavailable or malformed.
            ValueError: If the length differs from the number of variables or a
                value is not finite or lies outside [-1, 1].
        """

        values = expectation_values(expectations, self.model.num_variables)
        evaluate = getattr(self._native_plan, "relaxed_cost", None)
        if not callable(evaluate):
            raise TypeError("Q7570: native Pauli correlation planning is unavailable")
        result = evaluate(values)
        if not isinstance(result, float) or not math.isfinite(result):
            raise TypeError("Q7575: malformed native Pauli correlation plan")
        return result

    def _decode_model(self, expectations: ExpectationVector) -> DecodedSamples[VarType]:
        """Sign-round expectations into one assignment of model variables.

        Args:
            expectations (ExpectationVector): One raw value per observable.

        Returns:
            DecodedSamples[VarType]: One inferred assignment with one occurrence.

        Raises:
            TypeError: If expectations is not a real numeric sequence, or native
                Pauli correlation planning is unavailable or malformed.
            ValueError: If the length differs from the number of variables or a
                value is not finite or lies outside [-1, 1].
        """

        values = expectation_values(expectations, self.model.num_variables)
        decode = getattr(self._native_plan, "decode", None)
        if not callable(decode):
            raise TypeError("Q7570: native Pauli correlation planning is unavailable")
        decoded_values, energy = _decode_native_result(
            decode(values), self.model.num_variables
        )
        allowed = (0, 1) if self.model.vartype is VarType.BINARY else (-1, 1)
        if any(value not in allowed for value in decoded_values):
            raise TypeError("Q7575: malformed native Pauli correlation plan")
        assignment = tuple(zip(self.model.variables, decoded_values, strict=True))
        sample = DecodedSample(assignment, energy, 1)
        return DecodedSamples(self.model.vartype, (sample,))


def _validate_capacity_inputs(num_variables: int, correlator_order: int) -> None:
    """Validate discrete PCE capacity inputs without Boolean coercion."""

    if type(num_variables) is not int:
        raise TypeError("num_variables must be an integer")
    if num_variables < 0:
        raise ValueError("num_variables must be non-negative")
    if type(correlator_order) is not int:
        raise TypeError("correlator_order must be an integer")
    if correlator_order <= 0:
        raise ValueError("correlator_order must be positive")


def _decode_native_plan(
    plan: object,
    count: int,
    order: int,
) -> tuple[int, tuple[tuple[tuple[int, Pauli], ...], ...]]:
    """Validate one transient native PCE word projection."""

    width = getattr(plan, "width", None)
    raw_words = getattr(plan, "words", None)
    if (
        type(width) is not int
        or width < order
        or not isinstance(raw_words, list)
        or len(raw_words) != count
    ):
        raise TypeError("Q7575: malformed native Pauli correlation plan")
    words: list[tuple[tuple[int, Pauli], ...]] = []
    for raw_word in raw_words:
        if not isinstance(raw_word, list):
            raise TypeError("Q7575: malformed native Pauli correlation plan")
        try:
            word = tuple((index, Pauli(pauli)) for index, pauli in raw_word)
        except (TypeError, ValueError) as error:
            raise TypeError("Q7575: malformed native Pauli correlation plan") from error
        indices = tuple(index for index, _ in word)
        if (
            len(word) != order
            or any(
                type(index) is not int or not 0 <= index < width for index in indices
            )
            or tuple(sorted(set(indices))) != indices
        ):
            raise TypeError("Q7575: malformed native Pauli correlation plan")
        words.append(word)
    if len(set(words)) != len(words):
        raise TypeError("Q7575: malformed native Pauli correlation plan")
    return width, tuple(words)


def _decode_native_result(
    projection: object,
    width: int,
) -> tuple[tuple[int, ...], float]:
    """Validate one native PCE sign-decoding result."""

    if (
        not isinstance(projection, tuple)
        or len(projection) != 2
        or not isinstance(projection[0], list)
        or len(projection[0]) != width
        or any(type(value) is not int for value in projection[0])
        or not isinstance(projection[1], float)
        or not math.isfinite(projection[1])
    ):
        raise TypeError("Q7575: malformed native Pauli correlation plan")
    return tuple(projection[0]), projection[1]


__all__ = ["PCEConverter"]
