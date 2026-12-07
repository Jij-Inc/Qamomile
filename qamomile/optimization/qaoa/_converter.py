"""QAOA conversion and model-order measurement decoding."""

from __future__ import annotations

import qamomile as qm
from qamomile.ir import Program
from qamomile.observable import Hamiltonian

from ..converter import (
    Converter,
    Problem,
    ProblemT,
    decision_bits,
    verify_unconstrained,
)
from ..model import BinaryModel, DecodedSamples
from ._programs import _qaoa_initial_sample, _qaoa_sample


class QAOAConverter(Converter[qm.RunRecord, DecodedSamples, ProblemT]):
    """Build measured QAOA circuits and decode their samples in model order.

    Args:
        problem (Problem): Nonempty binary or spin model, or an OMMX instance
            whose constraints have already been handled by the caller.
    """

    def __init__(self, problem: ProblemT) -> None:
        """Prepare the model for a QAOA circuit.

        Args:
            problem (Problem): Binary or spin cost, or a compatible OMMX instance.

        Raises:
            ValueError: If the model has no decision bits or has active constraints.
        """
        super().__init__(problem)
        if not self.model.num_variables:
            raise ValueError("QAOA requires at least one model variable")

    def verify(self, problem: Problem) -> None:
        """Check that QAOA can represent the input before lowering.

        Args:
            problem (Problem): The original input.

        Raises:
            ValueError: If the problem contains an active constraint or no variables.
        """
        verify_unconstrained(problem)
        width = (
            problem.num_variables
            if isinstance(problem, BinaryModel)
            else len(problem.decision_variables)
        )
        if not width:
            raise ValueError("QAOA requires at least one model variable")

    @property
    def hamiltonian(self) -> Hamiltonian:
        """Return the cost operator in the same qubit order as the program."""
        return self.model.hamiltonian

    def program(self, *, layers: int = 1) -> Program:
        """Build a measured circuit with one cost and mixer angle per layer.

        Args:
            layers (int): Number of QAOA layers. Zero samples the initial
                uniform state without requiring any runtime parameters.

        Returns:
            Program: A measured circuit with model-ordered decision bits.

        Raises:
            TypeError: If layers is not an integer.
            ValueError: If layers is negative.
        """
        if type(layers) is not int:
            raise TypeError("layers must be an integer")
        if layers < 0:
            raise ValueError("layers must be nonnegative")
        if layers == 0:
            return _qaoa_initial_sample.specialize(width=self.model.num_variables)
        return _qaoa_sample.specialize(
            width=self.model.num_variables, layers=layers, hamiltonian=self.hamiltonian
        )

    def _decode_model(self, data: qm.RunRecord) -> DecodedSamples:
        """Recover assignments and their counts from model-order measurements.

        Args:
            data (qm.RunRecord): Output of a measured QAOA circuit.

        Returns:
            DecodedSamples: Model-domain assignments with their counts and costs.
        """
        return self.model.decode(decision_bits(data, self.model.num_variables))


__all__ = ["QAOAConverter"]
