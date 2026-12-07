# ruff: noqa: F821 -- dimensions are Qamomile dependent shape binders.

"""Sampling circuits for FQAOA with and without a Givens preparation."""

from __future__ import annotations

import qamomile as qm
from qamomile.stdlib.variational import (
    fqaoa_layers,
    fqaoa_state,
    initial_occupations,
)


@qm.qkernel
def _fqaoa_sample_without_givens(
    width: qm.Const[qm.Int],  # type: ignore[valid-type]
    particles: qm.Const[qm.Int],  # type: ignore[valid-type]
    layers: qm.Const[qm.Int],  # type: ignore[valid-type]
    hamiltonian: qm.Const[qm.Observable],  # type: ignore[valid-type]
    hopping: qm.Param[qm.Real],  # type: ignore[valid-type]
    gammas: qm.Param[qm.Vector[qm.Real, layers]],  # type: ignore[valid-type]
    betas: qm.Param[qm.Vector[qm.Real, layers]],  # type: ignore[valid-type]
) -> qm.Shot[qm.Bits[width]]:  # type: ignore[valid-type]
    """Measure an extreme-sector FQAOA state without Givens data.

    Args:
        width (qm.Const[qm.Int]): Positive number of fermionic modes.
        particles (qm.Const[qm.Int]): Occupied leading modes.
        layers (qm.Const[qm.Int]): Positive number of FQAOA layers.
        hamiltonian (qm.Const[qm.Observable]): Closed cost operator.
        hopping (qm.Param[qm.Real]): Runtime hopping coefficient.
        gammas (qm.Param[qm.Vector[qm.Real, layers]]): Runtime cost angles.
        betas (qm.Param[qm.Vector[qm.Real, layers]]): Runtime mixer angles.

    Returns:
        qm.Shot[qm.Bits[width]]: One sampled occupation row.

    Raises:
        ValueError: If a dependent width is not positive at specialization.
    """

    state = initial_occupations(qm.qubits(width), particles)
    state = fqaoa_layers(
        state,
        width,
        layers,
        hamiltonian,
        hopping,
        gammas,
        betas,
    )
    return qm.measure(state)


@qm.qkernel
def _fqaoa_sample(
    width: qm.Const[qm.Int],  # type: ignore[valid-type]
    particles: qm.Const[qm.Int],  # type: ignore[valid-type]
    givens_count: qm.Const[qm.Int],  # type: ignore[valid-type]
    pairs: qm.Const[  # type: ignore[valid-type]
        qm.Vector[tuple[qm.Int, qm.Int], givens_count]
    ],
    givens_angles: qm.Const[  # type: ignore[valid-type]
        qm.Vector[qm.Real, givens_count]
    ],
    layers: qm.Const[qm.Int],  # type: ignore[valid-type]
    hamiltonian: qm.Const[qm.Observable],  # type: ignore[valid-type]
    hopping: qm.Param[qm.Real],  # type: ignore[valid-type]
    gammas: qm.Param[qm.Vector[qm.Real, layers]],  # type: ignore[valid-type]
    betas: qm.Param[qm.Vector[qm.Real, layers]],  # type: ignore[valid-type]
) -> qm.Shot[qm.Bits[width]]:  # type: ignore[valid-type]
    """Measure an FQAOA state with closed topology and preparation.

    Args:
        width (qm.Const[qm.Int]): Positive number of fermionic modes.
        particles (qm.Const[qm.Int]): Occupied-particle count.
        givens_count (qm.Const[qm.Int]): Number of preparation rotations.
        pairs (qm.Const[qm.Vector[tuple[qm.Int, qm.Int], givens_count]]):
            Closed mode pairs for the Givens rotations.
        givens_angles (qm.Const[qm.Vector[qm.Real, givens_count]]): Closed
            preparation angles.
        layers (qm.Const[qm.Int]): Positive number of FQAOA layers.
        hamiltonian (qm.Const[qm.Observable]): Closed cost operator.
        hopping (qm.Param[qm.Real]): Runtime hopping coefficient.
        gammas (qm.Param[qm.Vector[qm.Real, layers]]): Runtime cost angles.
        betas (qm.Param[qm.Vector[qm.Real, layers]]): Runtime mixer angles.

    Returns:
        qm.Shot[qm.Bits[width]]: One sampled occupation row.

    Raises:
        ValueError: If a dependent width is not positive at specialization.
    """

    return qm.measure(
        fqaoa_state(
            width,
            particles,
            givens_count,
            pairs,
            givens_angles,
            layers,
            hamiltonian,
            hopping,
            gammas,
            betas,
        )
    )
