# ruff: noqa: F821 -- dimensions are Qamomile dependent shape binders.

"""Example state preparation for QRAO."""

from __future__ import annotations

import qamomile as qm
from qamomile.stdlib.variational import cx_entangling_layer, uniform_superposition


@qm.qkernel
def _qrao_state(
    width: qm.Const[qm.Int],  # type: ignore[valid-type]
    layers: qm.Const[qm.Int],  # type: ignore[valid-type]
    thetas: qm.Param[qm.Vector[qm.Real, 2 * width * layers]],  # type: ignore[valid-type]
) -> qm.Q[qm.Bits[width]]:  # type: ignore[valid-type]
    """Prepare a trial state for QRAO cost estimation and rounding.

    Args:
        width (qm.Const[qm.Int]): Number of qubits used by the encoding.
        layers (qm.Const[qm.Int]): Positive number of variational layers.
        thetas (qm.Param[qm.Vector[qm.Real, 2 * width * layers]]): Rotation
            angles in radians, with Y angles followed by Z angles in each layer.

    Returns:
        qm.Q[qm.Bits[width]]: Unmeasured trial state.
    """

    state = uniform_superposition(qm.qubits(width), width)
    for layer in range(layers):
        offset = layer * (2 * width)
        for target in range(width):
            state = qm.ry(state, thetas[offset + target], target=target)
        for target in range(width):
            state = qm.rz(state, thetas[offset + width + target], target=target)
        state = cx_entangling_layer(state, width)
    return state
