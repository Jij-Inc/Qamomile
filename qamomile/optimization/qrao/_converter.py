"""Quantum random-access optimization using a selected QRAC geometry."""

from __future__ import annotations

from collections.abc import Mapping

import qamomile as qm
from qamomile.observable import Hamiltonian

from .._pauli_readout import ExpectationVector, verify_quadratic_problem
from ..converter import Converter, Problem, ProblemT
from ..model import DecodedSamples, VarType
from ._encoding import QRACEncoding, QRACVariant
from ._programs import _qrao_state


class QRAOConverter(Converter[ExpectationVector, DecodedSamples[VarType], ProblemT]):
    """Prepare a QRAC relaxation and decode variable-wise Pauli expectations.

    Estimate ``hamiltonian`` to optimize the circuit angles. At the selected
    angles, estimate ``observables`` and pass that vector to ``decode``.
    """

    def __init__(
        self, problem: ProblemT, *, variant: QRACVariant = QRACVariant.QRAC31
    ) -> None:
        """Choose the random-access encoding for an unconstrained problem.

        Args:
            problem (Problem): Unconstrained model with at most quadratic terms.
            variant (QRACVariant): Geometry used for encoding and Pauli rounding.

        Raises:
            ValueError: If the model cannot be represented by this encoding.
        """

        super().__init__(problem)
        self._encoding = QRACEncoding(self.model, variant)
        if not self._encoding.num_qubits:
            raise ValueError("QRAO requires at least one model variable")

    def verify(self, problem: Problem) -> None:
        """Check the QRAO input before encoding.

        Args:
            problem (Problem): Original binary/spin model or OMMX instance.

        Raises:
            ValueError: If OMMX constraints remain active or a BinaryModel
                exceeds degree two. OMMX degree is checked after binary encoding.
        """

        verify_quadratic_problem(problem)

    @property
    def variant(self) -> QRACVariant:
        """Return the geometry selected at construction."""

        return self._encoding.variant

    @property
    def groups(self) -> tuple[tuple[int, ...], ...]:
        """Return the model variable IDs assigned to each code block."""

        return self._encoding.groups

    @property
    def num_qubits(self) -> int:
        """Return the width of the compressed state."""

        return self._encoding.num_qubits

    @property
    def hamiltonian(self) -> Hamiltonian:
        """Return the relaxed cost operator on the compressed state."""

        return self._encoding.hamiltonian

    @property
    def observables(self) -> tuple[Hamiltonian, ...]:
        """Return the rounding operators in model variable order."""

        return self._encoding.observables

    @property
    def observable_by_variable(self) -> Mapping[int, Hamiltonian]:
        """Return the rounding operator for each model variable ID."""

        return self._encoding.observable_by_variable

    def program(self, *, layers: int = 1) -> qm.Program:
        """Prepare the unmeasured state used for cost and variable estimation.

        Args:
            layers (int): Positive number of variational layers. The runtime
                parameter ``thetas`` contains ``2 * num_qubits * layers`` angles.

        Returns:
            qm.Program: Coherent state on the compressed register.

        Raises:
            TypeError: If layers is not an integer.
            ValueError: If layers is less than one.
        """

        width = self.num_qubits
        if type(width) is not int or type(layers) is not int:
            raise TypeError("width and layers must be integers")
        if width < 1 or layers < 1:
            raise ValueError("width and layers must be positive")
        return _qrao_state.specialize(width=width, layers=layers)

    def _decode_model(self, expectations: ExpectationVector) -> DecodedSamples[VarType]:
        """Round each observable's expectation into its source variable.

        Args:
            expectations (ExpectationVector): Raw expectations in observable order.

        Returns:
            DecodedSamples[VarType]: One inferred assignment with one occurrence.

        Raises:
            TypeError: If expectations is not a real numeric sequence, or native
                QRAC planning is unavailable.
            ValueError: If the length differs from the number of variables or a
                value is not finite or lies outside [-1, 1].
        """

        return self._encoding.sign_decode(expectations)


__all__ = ["QRAOConverter"]
