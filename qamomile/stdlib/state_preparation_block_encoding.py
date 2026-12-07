# ruff: noqa: F821 -- dependent widths are closed into generated source.

"""Block encode a bounded SciPy sparse array through paired state preparation."""

from __future__ import annotations

import qamomile as qm
from qamomile._native import compiler as native

from ._scipy_sparse import _sparse_matrix_input
from .block_encoding import BlockEncoding
from .state_preparation import (
    _amplitude_angles_from_projection,
    _amplitude_encoding_from_coordinates,
)


def state_preparation_block_encoding(
    matrix: object,
    *,
    max_error: float = 1e-8,
) -> BlockEncoding:
    r"""Encode a SciPy sparse array with projected block ``A / alpha``.

    The normalization is ``alpha = s * max(abs(A[i, j]))``, where ``s``
    is the larger maximum number of nonzero entries in any row or column.
    Duplicate coordinates are summed before this calculation. The zero matrix
    uses ``alpha = 1``. A fixed-point interval replay of every preparation
    gate bounds the absolute spectral-norm reconstruction error of the full
    projected block. Device noise and backend gate synthesis are excluded.

    Classical sparse-array processing happens at factory time. The returned
    descriptor owns an ordinary Qamomile unitary and is compiled only when
    bound to an algorithm or compiled directly. This construction uses
    ``O(N**2)`` preparation data for an ``N x N`` input, so the dimension
    is bounded.

    Args:
        matrix (scipy.sparse.sparray): Finite square sparse array with
            power-of-two dimension from 2 through 16. Integer entries must
            fit the exact binary64 integer range.
        max_error (float): Nonnegative finite absolute spectral-norm budget
            for the reconstructed matrix.

    Returns:
        BlockEncoding: First-class unitary with signal width
            ``log2(N) + 2`` and system width ``log2(N)``.

    Raises:
        ImportError: If SciPy is not installed.
        TypeError: If input is not a SciPy sparse array or the error budget is
            not a real scalar.
        ValueError: If shape, size, values, normalization, or budget is invalid.

    Example:
        >>> from scipy.sparse import csr_array
        >>> from qamomile.stdlib import state_preparation_block_encoding
        >>> block = state_preparation_block_encoding(
        ...     csr_array([[0.5, 0], [0, 0.25]]), max_error=1e-8
        ... )
        >>> block.normalization
        0.5
    """

    dimension, entries, exact_integer, checked_error = _sparse_matrix_input(
        matrix,
        max_error,
        maximum_dimension=16,
        budget_error="matrix dimension exceeds the 16-row budget",
    )
    rows, columns, alpha, error_bound = native.plan_state_preparation_encoding(
        dimension, entries, exact_integer, checked_error
    )
    width = dimension.bit_length() - 1
    prepared_width = width + 1
    total_width = 2 * width + 2
    left_inverse_cases = tuple(
        _adjoint_preparation(
            _amplitude_encoding_from_coordinates(
                _amplitude_angles_from_projection(row)
            ),
            prepared_width,
        )
        for row in rows
    )
    right_cases = tuple(
        _amplitude_encoding_from_coordinates(_amplitude_angles_from_projection(column))
        for column in columns
    )

    @qm.qkernel
    def prepare_right(
        state: qm.Q[qm.Bits[total_width]],  # type: ignore[valid-type]
    ) -> qm.Q[qm.Bits[total_width]]:  # type: ignore[valid-type]
        """Prepare column amplitudes and their orthogonal failure state.

        Args:
            state (qm.Q[qm.Bits[total_width]]): Joint signal and system state.

        Returns:
            qm.Q[qm.Bits[total_width]]: Column-prepared joint state.
        """

        index, remaining = qm.split_at(state, width)
        left_flag, remaining = qm.split_at(remaining, 1)
        right_flag, system = qm.split_at(remaining, 1)
        system, target = qm.multiplex(system, right_cases, qm.concat(index, right_flag))
        index, right_flag = qm.split_at(target, width)
        return qm.concat(index, left_flag, right_flag, system)

    @qm.qkernel
    def unprepare_left(
        state: qm.Q[qm.Bits[total_width]],  # type: ignore[valid-type]
    ) -> qm.Q[qm.Bits[total_width]]:  # type: ignore[valid-type]
        """Unprepare row amplitudes and their orthogonal failure state.

        Args:
            state (qm.Q[qm.Bits[total_width]]): Joint signal and system state.

        Returns:
            qm.Q[qm.Bits[total_width]]: Row-unprepared joint state.
        """

        index, remaining = qm.split_at(state, width)
        left_flag, remaining = qm.split_at(remaining, 1)
        right_flag, system = qm.split_at(remaining, 1)
        system, target = qm.multiplex(
            system, left_inverse_cases, qm.concat(index, left_flag)
        )
        index, left_flag = qm.split_at(target, width)
        return qm.concat(index, left_flag, right_flag, system)

    @qm.qkernel
    def encoded(
        state: qm.Q[qm.Bits[total_width]],  # type: ignore[valid-type]
    ) -> qm.Q[qm.Bits[total_width]]:  # type: ignore[valid-type]
        """Apply the sparse-array block encoding.

        Args:
            state (qm.Q[qm.Bits[total_width]]): Joint signal and system state.

        Returns:
            qm.Q[qm.Bits[total_width]]: Encoded joint state.
        """

        state = prepare_right(state)
        for bit in range(width):
            state = qm.swap(state, left=bit, right=width + 2 + bit)
        return unprepare_left(state)

    return BlockEncoding(
        encoded, alpha, prepared_width + 1, width, error_bound=error_bound
    )


def _adjoint_preparation(unitary: qm.QKernel, width: int) -> qm.QKernel:
    """Create one direct inverse case for a row preparation.

    Args:
        unitary (qm.QKernel): Row state-preparation unitary.
        width (int): Width of its coherent state.

    Returns:
        qm.QKernel: Inverse unary preparation.
    """

    @qm.qkernel
    def inverse(
        state: qm.Q[qm.Bits[width]],  # type: ignore[valid-type]
    ) -> qm.Q[qm.Bits[width]]:  # type: ignore[valid-type]
        """Apply one adjointed preparation.

        Args:
            state (qm.Q[qm.Bits[width]]): Owned row-preparation state.

        Returns:
            qm.Q[qm.Bits[width]]: Inverse-prepared state.
        """

        return qm.adjoint(unitary, state)

    return inverse


__all__ = ["state_preparation_block_encoding"]
