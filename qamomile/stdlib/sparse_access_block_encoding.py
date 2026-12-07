# ruff: noqa: F821 -- dependent widths are closed into generated source.

"""Sparse-access block encoding from bounded SciPy sparse-array data."""

from __future__ import annotations

import qamomile as qm
from qamomile._native import compiler as native

from ._scipy_sparse import _sparse_matrix_input
from .block_encoding import BlockEncoding
from .lookup import sparse_matrix_lookup


def sparse_access_block_encoding(
    matrix: object, *, max_error: float = 1e-8
) -> BlockEncoding:
    """Build a sparse-access block encoding from a SciPy sparse array.

    Entries are assigned shared row/column edge colors. Reversible column and
    row lookups then select each entry exactly once. The projected block is
    A / (slots * magnitude_scale), including for asymmetric complex matrices.
    Input data is frozen when this factory runs; compilation remains deferred.

    Args:
        matrix (scipy.sparse.sparray): Square finite sparse array with a
            power-of-two dimension of at least two.
        max_error (float): Nonnegative absolute spectral-norm error budget
            for the matrix reconstructed from the projected block.

    Returns:
        BlockEncoding: Sparse-access unitary and its normalization.

    Raises:
        ImportError: If SciPy is unavailable.
        TypeError: If the input type or error budget is invalid.
        ValueError: If shape, values, work budget, or error budget is invalid.
    """

    dimension, entries, exact_integer, checked_error = _sparse_matrix_input(
        matrix,
        max_error,
        maximum_dimension=2048,
        budget_error="sparse lookup table exceeds the 4096-row work budget",
    )
    from_columns, from_values, to_columns, rotation_rows, normalization, error_bound = (
        native.plan_sparse_access_encoding(
            dimension, entries, exact_integer, checked_error
        )
    )
    slots = len(from_columns[0])
    value_width = max(1, len(rotation_rows).bit_length())
    zeros = [[0] * slots for _ in range(dimension)]
    index_width = dimension.bit_length() - 1
    slot_width = slots.bit_length() - 1
    column_lookup = sparse_matrix_lookup(
        from_columns, from_values, column_width=index_width, value_width=value_width
    )
    row_lookup = sparse_matrix_lookup(
        to_columns, zeros, column_width=index_width, value_width=value_width
    )
    copy_index = _copy_index(index_width)
    absent_rotation = _value_rotation(None)
    rotations = [absent_rotation]
    rotations.extend(_value_rotation(row) for row in rotation_rows)
    rotations.extend([absent_rotation] * ((1 << value_width) - len(rotations)))
    rotation_cases = tuple(rotations)
    signal_width = slot_width + 2 * index_width + value_width + 1
    total_width = signal_width + index_width

    @qm.qkernel
    def encoded(
        state: qm.Q[qm.Bits[total_width]],  # type: ignore[valid-type]
    ) -> qm.Q[qm.Bits[total_width]]:  # type: ignore[valid-type]
        """Apply paired lookup, value rotation, and reversible cleanup.

        Args:
            state (qm.Q[qm.Bits[total_width]]): Signal and system state.

        Returns:
            qm.Q[qm.Bits[total_width]]: Encoded state.
        """

        for bit in range(slot_width):
            state = qm.h(state, target=bit)
        slot, rest = qm.split_at(state, slot_width)
        scratch, rest = qm.split_at(rest, index_width)
        index, rest = qm.split_at(rest, index_width)
        value, rest = qm.split_at(rest, value_width)
        flag, system = qm.split_at(rest, 1)
        address, scratch, value = column_lookup(qm.concat(system, slot), scratch, value)
        system, slot = qm.split_at(address, index_width)
        value, flag = qm.multiplex(value, rotation_cases, flag)
        index, scratch = qm.split_at(copy_index(qm.concat(index, scratch)), index_width)
        address, scratch, value = column_lookup(qm.concat(system, slot), scratch, value)
        system, slot = qm.split_at(address, index_width)
        state = qm.concat(slot, scratch, index, value, flag, system)
        for bit in range(index_width):
            state = qm.swap(
                state, left=slot_width + index_width + bit, right=signal_width + bit
            )
        slot, rest = qm.split_at(state, slot_width)
        scratch, rest = qm.split_at(rest, index_width)
        index, rest = qm.split_at(rest, index_width)
        value, rest = qm.split_at(rest, value_width)
        flag, system = qm.split_at(rest, 1)
        address, index, value = row_lookup(qm.concat(system, slot), index, value)
        system, slot = qm.split_at(address, index_width)
        state = qm.concat(slot, scratch, index, value, flag, system)
        for bit in range(slot_width):
            state = qm.h(state, target=bit)
        return state

    return BlockEncoding(
        encoded, normalization, signal_width, index_width, error_bound=error_bound
    )


def _copy_index(width: int) -> qm.QKernel:
    """Return a reversible computational-basis register copy.

    Args:
        width (int): Number of bits in each index.

    Returns:
        qm.QKernel: XOR copy from trailing to leading register.
    """

    @qm.qkernel
    def copied(
        state: qm.Q[qm.Bits[2 * width]],  # type: ignore[valid-type]
    ) -> qm.Q[qm.Bits[2 * width]]:  # type: ignore[valid-type]
        """XOR each trailing source bit into the corresponding target.

        Args:
            state (qm.Q[qm.Bits[2 * width]]): Target and source.

        Returns:
            qm.Q[qm.Bits[2 * width]]: Updated target and retained source.
        """

        for bit in range(width):
            state = qm.cx(state, control=width + bit, target=bit)
        return state

    return copied


def _value_rotation(coordinates: tuple[float, float] | None) -> qm.QKernel:
    """Construct the one-qubit amplitude and complex-phase rotation.

    Args:
        coordinates (tuple[float, float] | None): Certified Y angle and phase,
            or None for an absent slot.

    Returns:
        qm.QKernel: One-qubit unitary with the entry as its zero amplitude.
    """

    if coordinates is None:

        @qm.qkernel
        def absent(
            flag: qm.Q[qm.Bits[1]],  # type: ignore[valid-type]
        ) -> qm.Q[qm.Bits[1]]:  # type: ignore[valid-type]
            """Mark an absent slot as orthogonal to the signal projection.

            Args:
                flag (qm.Q[qm.Bit]): Success flag.

            Returns:
                qm.Q[qm.Bit]: Failed flag.
            """

            return qm.x(flag)

        return absent

    angle, phase = coordinates

    @qm.qkernel
    def present(
        flag: qm.Q[qm.Bits[1]],  # type: ignore[valid-type]
    ) -> qm.Q[qm.Bits[1]]:  # type: ignore[valid-type]
        """Rotate the success amplitude to the selected complex value.

        Args:
            flag (qm.Q[qm.Bit]): Success flag.

        Returns:
            qm.Q[qm.Bit]: Rotated flag.
        """

        flag = qm.ry(flag, angle)
        flag = qm.p(flag, -phase)
        return qm.global_phase(flag, phase)

    return present


__all__ = ["sparse_access_block_encoding"]
