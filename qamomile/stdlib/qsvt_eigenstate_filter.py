# ruff: noqa: F821 -- dependent widths are closed into generated source.

"""Real-polynomial eigenstate filters composed from certified QSVT source.

The selected input operator is assumed Hermitian. Rust verifies polynomial
certificates and their projector coordinates. A raw phase sequence makes no
sign-approximation claim. The coherent real-part
extraction is retained because a QSP real-component certificate does not
eliminate the response's complementary imaginary polynomial.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import qamomile as qm

from .block_encoding import BlockEncoding
from .qsvt import (
    CertifiedQSVTPolynomial,
    QSVTPhases,
    _real_polynomial_block_encoding,
    qsvt,
)
from .signals import Signal, sample
from .variational import uniform_superposition

if TYPE_CHECKING:
    from qamomile.optimization.qsvt_eigenstate_filter._synthesis import (
        DEFAULT_POLYNOMIAL_DEGREE as DEFAULT_POLYNOMIAL_DEGREE,
        DEFAULT_POLYNOMIAL_SCALE as DEFAULT_POLYNOMIAL_SCALE,
        DEFAULT_TRANSITION_WIDTH as DEFAULT_TRANSITION_WIDTH,
        synthesize_sign_filter as synthesize_sign_filter,
    )


def __getattr__(name: str) -> object:
    """Load the former sign-filter exports when explicitly requested.

    Args:
        name (str): Attribute requested from the circuit module.

    Returns:
        object: The corresponding optimization helper or default value.

    Raises:
        AttributeError: If the module has no such attribute.
    """
    if name in {
        "synthesize_sign_filter",
        "DEFAULT_POLYNOMIAL_DEGREE",
        "DEFAULT_POLYNOMIAL_SCALE",
        "DEFAULT_TRANSITION_WIDTH",
    }:
        from qamomile.optimization.qsvt_eigenstate_filter import _synthesis

        return getattr(_synthesis, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def qsvt_filter_projector(
    encoding: BlockEncoding,
    *,
    phases: Sequence[float] | QSVTPhases | None = None,
    polynomial: CertifiedQSVTPolynomial | None = None,
) -> BlockEncoding:
    """Encode the filtered Hermitian block ``(I - Re(QSVT)) / 2``.

    The source's selected operator must be Hermitian for a certified polynomial
    to describe its eigenvalues. Its sign-like response selects eigenvalues
    below zero; shift the original Hamiltonian by the desired threshold first.
    One leading extraction qubit removes the complementary imaginary response
    and another performs the projector Hadamard test. Raw phases instead define
    the exact Hermitian part of the chosen QSVT block, with no sign guarantee.

    Args:
        encoding (BlockEncoding): Exact selected encoding of the Hermitian input.
        phases (Sequence[float] | QSVTPhases | None): Explicit projector phases,
            mutually exclusive with ``polynomial``.
        polynomial (CertifiedQSVTPolynomial | None): Replayed real-component
            target, mutually exclusive with ``phases``.

    Returns:
        BlockEncoding: Normalization-one filter with two additional signal
        qubits. Its error is half the supplied polynomial realization error.

    Raises:
        TypeError: If a host value or QSVT phase contract is invalid.
        ValueError: If the source has nonzero reconstruction error or the
            supplied phases or certificate are invalid.
    """
    if not isinstance(encoding, BlockEncoding):
        raise TypeError("encoding must be a BlockEncoding")
    if encoding.error_bound != 0.0:
        raise ValueError("qsvt_filter_projector requires an exact block encoding")
    raw = qsvt(encoding, phases=phases, polynomial=polynomial)
    error = polynomial.uniform_error_bound if polynomial is not None else 0.0
    real = _real_polynomial_block_encoding(
        raw,
        source_signal_width=encoding.signal_width,
        system_width=encoding.system_width,
        error_bound=error,
    )
    response = real.unitary
    width = real.total_width + 1

    @qm.qkernel
    def projector(state: qm.Q[qm.Bits[width]]) -> qm.Q[qm.Bits[width]]:  # type: ignore[valid-type]
        """Retain the coherent filtered block and all of its success qubits.

        Args:
            state (qm.Q[qm.Bits[width]]): Projector, extraction, and source state.

        Returns:
            qm.Q[qm.Bits[width]]: Complete Hadamard-test witness.
        """
        probe, workspace = qm.split_at(state, 1)
        probe = qm.h(probe)
        probe = qm.z(probe)
        probe, workspace = qm.control(response, probe, workspace)
        probe = qm.h(probe)
        return qm.concat(probe, workspace)

    return BlockEncoding(
        projector,
        normalization=1.0,
        signal_width=encoding.signal_width + 2,
        system_width=encoding.system_width,
        error_bound=error / 2.0,
    )


def qsvt_filter_probe(
    encoding: BlockEncoding,
    *,
    phases: Sequence[float] | QSVTPhases | None = None,
    polynomial: CertifiedQSVTPolynomial | None = None,
) -> qm.QKernel:
    """Sample a uniform input after the real-polynomial eigenstate filter.

    Args:
        encoding (BlockEncoding): Exact selected Hermitian input encoding.
        phases (Sequence[float] | QSVTPhases | None): Explicit projector phases,
            mutually exclusive with ``polynomial``.
        polynomial (CertifiedQSVTPolynomial | None): Replayed real-component
            target, mutually exclusive with ``phases``.

    Returns:
        qm.QKernel: Nullary sampler returning ``(Bool, Bits[system_width])``.
        Success means every projector, extraction, and source signal bit is zero.

    Raises:
        TypeError: If a host value or selected-process contract is invalid.
        ValueError: If source errors, phases, or native layout budgets are invalid.
    """
    filtered = qsvt_filter_projector(encoding, phases=phases, polynomial=polynomial)
    system_width = encoding.system_width

    @qm.qkernel
    def uniform(
        state: qm.Q[qm.Bits[system_width]],  # type: ignore[valid-type]
    ) -> qm.Q[qm.Bits[system_width]]:  # type: ignore[valid-type]
        """Prepare the fixed-width uniform logical input.

        Args:
            state (qm.Q[qm.Bits[system_width]]): Fresh zero system register.

        Returns:
            qm.Q[qm.Bits[system_width]]: Uniform system superposition.
        """
        return uniform_superposition(state, system_width)

    return sample(Signal.from_block_encoding(filtered), source=uniform)


__all__ = [
    "qsvt_filter_probe",
    "qsvt_filter_projector",
    "synthesize_sign_filter",
]
