# ruff: noqa: F821 -- dimensions are Qamomile dependent shape binders.

"""Sampling circuits for zero-layer and layered QAOA."""

from __future__ import annotations

import qamomile as qm
from qamomile.stdlib.variational import qaoa_state, uniform_superposition


@qm.qkernel
def _qaoa_initial_sample(
    width: qm.Const[qm.Int],  # type: ignore[valid-type]
) -> qm.Shot[qm.Bits[width]]:  # type: ignore[valid-type]
    """Sample the uniform initial state without variational coordinates.

    Args:
        width (qm.Const[qm.Int]): Positive number of problem variables.

    Returns:
        qm.Shot[qm.Bits[width]]: One sampled source-ordered bit string.
    """

    return qm.measure(uniform_superposition(qm.qubits(width), width))


@qm.qkernel
def _qaoa_sample(
    width: qm.Const[qm.Int],  # type: ignore[valid-type]
    layers: qm.Const[qm.Int],  # type: ignore[valid-type]
    hamiltonian: qm.Const[qm.Observable],  # type: ignore[valid-type]
    gammas: qm.Param[qm.Vector[qm.Real, layers]],  # type: ignore[valid-type]
    betas: qm.Param[qm.Vector[qm.Real, layers]],  # type: ignore[valid-type]
) -> qm.Shot[qm.Bits[width]]:  # type: ignore[valid-type]
    """Measure one QAOA state through a reusable dependent declaration.

    Args:
        width (qm.Const[qm.Int]): Positive number of problem variables.
        layers (qm.Const[qm.Int]): Positive number of QAOA layers.
        hamiltonian (qm.Const[qm.Observable]): Closed Ising cost operator.
        gammas (qm.Param[qm.Vector[qm.Real, layers]]): Runtime cost angles.
        betas (qm.Param[qm.Vector[qm.Real, layers]]): Runtime mixer angles.

    Returns:
        qm.Shot[qm.Bits[width]]: One sampled source-ordered bit string.

    Raises:
        ValueError: If a dependent width is not positive at specialization.
    """

    return qm.measure(qaoa_state(width, layers, hamiltonian, gammas, betas))
