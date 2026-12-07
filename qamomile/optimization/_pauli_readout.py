"""Input checks shared by compressed Pauli-observable converters."""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Real
from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt

from .converter import Problem, verify_unconstrained
from .model import BinaryModel

ExpectationVector: TypeAlias = (
    Sequence[float] | npt.NDArray[np.integer[Any] | np.floating[Any]]
)


def verify_quadratic_problem(problem: Problem) -> None:
    """Verify the common input domain of PCE and QRAO.

    Args:
        problem (Problem): Source model or OMMX instance.

    Raises:
        ValueError: If OMMX constraints remain active or a BinaryModel
            exceeds degree two. OMMX degree is checked after binary encoding.
    """

    verify_unconstrained(problem)
    # OMMX binary powers collapse only when the objective becomes multilinear.
    # The native plan checks the degree after that conversion.
    if isinstance(problem, BinaryModel) and problem.order > 2:
        raise ValueError("Pauli encoding requires a quadratic or lower-order objective")


def expectation_values(values: object, width: int) -> tuple[float, ...]:
    """Read a complete vector of Pauli expectation values.

    Args:
        values (object): Input vector in observable order.
        width (int): Number of model variables.

    Returns:
        tuple[float, ...]: Finite coordinates in the physical interval.

    Raises:
        TypeError: If the input is not a real numeric sequence.
        ValueError: If the length is wrong or a coordinate is outside [-1, 1].
    """

    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError("expectations must be a one-dimensional vector")
    elif isinstance(values, (str, bytes, bytearray)) or not isinstance(
        values, Sequence
    ):
        raise TypeError("expectations must be a real numeric sequence")
    if len(values) != width:
        raise ValueError(f"expected {width} expectation values, got {len(values)}")
    normalized: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("expectations must contain only real numbers")
        expectation = float(value)
        if not math.isfinite(expectation):
            raise ValueError("expectations must be finite")
        if not -1.0 <= expectation <= 1.0:
            raise ValueError("expectations must lie in [-1, 1]")
        normalized.append(expectation)
    return tuple(normalized)
