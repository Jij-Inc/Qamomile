"""Adapt SciPy sparse arrays to native matrix planner inputs."""

from __future__ import annotations

import math


def _sparse_matrix_input(
    matrix: object,
    max_error: float,
    *,
    maximum_dimension: int,
    budget_error: str,
) -> tuple[int, list[tuple[int, int, float, float]], bool, float]:
    """Read SciPy coordinates for native duplicate consolidation.

    Args:
        matrix (object): Expected SciPy sparse array.
        max_error (float): Requested absolute reconstruction error.
        maximum_dimension (int): Largest row count accepted by the planner.
        budget_error (str): Diagnostic for an oversized input.

    Returns:
        tuple[int, list[tuple[int, int, float, float]], bool, float]: Square
            dimension, binary64 coordinate components, exact-integer flag,
            and checked error limit.

    Raises:
        ImportError: If SciPy is unavailable.
        TypeError: If input or error-limit types are unsupported.
        ValueError: If shape, size, integer precision, or the error limit is invalid.
    """
    from scipy.sparse import coo_array, sparray

    if not isinstance(matrix, sparray):
        raise TypeError("matrix must be a SciPy sparse array")
    if isinstance(max_error, bool) or not isinstance(max_error, (int, float)):
        raise TypeError("max_error must be a real scalar")
    try:
        checked_error = float(max_error)
    except OverflowError as error:
        raise ValueError("max_error must be nonnegative and finite") from error
    if not math.isfinite(checked_error) or checked_error < 0:
        raise ValueError("max_error must be nonnegative and finite")
    shape = getattr(matrix, "shape", None)
    if shape is None or len(shape) != 2 or shape[0] != shape[1]:
        raise ValueError("matrix must be square")
    dimension = shape[0]
    if dimension < 2 or dimension & (dimension - 1):
        raise ValueError("matrix dimension must be a power of two of at least two")
    if dimension > maximum_dimension:
        raise ValueError(budget_error)
    if getattr(matrix, "nnz") > 1 << 20:
        raise ValueError("sparse coordinate input exceeds the work budget")
    source = coo_array(matrix, copy=True)
    kind = source.dtype.kind
    if (
        kind not in "iufc"
        or (kind == "f" and source.dtype.itemsize > 8)
        or (kind == "c" and source.dtype.itemsize > 16)
    ):
        raise TypeError("matrix entries must be real or complex numeric scalars")
    exact_integer = kind in "iu"
    if exact_integer and any(abs(int(value)) > (1 << 53) for value in source.data):
        raise ValueError("integer matrix entries exceed exact binary64 range")
    entries = [
        (int(row), int(column), value.real, value.imag)
        for row, column, item in zip(source.row, source.col, source.data, strict=True)
        for value in (complex(item),)
    ]
    return dimension, entries, exact_integer, checked_error
