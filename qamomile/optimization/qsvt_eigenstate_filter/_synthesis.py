"""Propose sign-filter phases and verify the polynomial with Rust."""

from __future__ import annotations

import contextlib
import io
import logging
import math

import numpy as np

from qamomile._native import compiler as native
from qamomile.stdlib.qsvt import (
    CertifiedQSVTPolynomial,
    _decode_polynomial_certificate,
    _finite_real,
)

DEFAULT_POLYNOMIAL_DEGREE = 61
DEFAULT_TRANSITION_WIDTH = 20.0
DEFAULT_POLYNOMIAL_SCALE = 1.10
_LOGGER = logging.getLogger(__name__)


def synthesize_sign_filter(
    *,
    degree: int = DEFAULT_POLYNOMIAL_DEGREE,
    delta: float = DEFAULT_TRANSITION_WIDTH,
    scale: float = DEFAULT_POLYNOMIAL_SCALE,
    max_error: float = 1e-6,
) -> CertifiedQSVTPolynomial:
    """Produce an odd sign-like polynomial and certify its QSP realization.

    ``pyqsp`` proposes a bounded Chebyshev approximation to ``erf(delta*x)``.
    Rust replays the full candidate before returning its real-component
    certificate; no sampled magnitude check substitutes for that replay.
    Positive ``scale`` selects lower energies when consumed by the projector.
    ``delta`` controls the transition near zero, without a certified spectral
    gap or an independent uniform approximation claim for the discontinuous
    sign function.

    Args:
        degree (int): Positive odd degree, at most the native degree budget.
        delta (float): Positive finite transition sharpness, default 20.
        scale (float): Finite nonzero multiplier of the proposed polynomial.
            Positive values retain energies below the threshold; negative
            values retain energies above it. Unrealizable targets are rejected.
        max_error (float): Positive uniform polynomial-realization tolerance.

    Returns:
        CertifiedQSVTPolynomial: Independently replayed real-component target.

    Raises:
        TypeError: If host types or the required native boundary are invalid.
        ValueError: If the degree, coordinates, or phase certificate is invalid.
    """
    if type(degree) is not int:
        raise TypeError("degree must be an integer")
    limit = getattr(native, "MAX_CERTIFIED_QSVT_DEGREE", None)
    verify = getattr(native, "verify_qsvt_polynomial", None)
    if type(limit) is not int or limit <= 0 or not callable(verify):
        raise TypeError("Q7700: native QSVT polynomial verification is unavailable")
    if not 1 <= degree <= limit or degree % 2 != 1:
        raise ValueError(f"degree must be positive and odd, and at most {limit}")
    sharpness = _finite_real(delta, name="delta")
    multiplier = _finite_real(scale, name="scale")
    tolerance = _finite_real(max_error, name="max_error")
    if sharpness <= 0.0:
        raise ValueError("delta must be positive")
    if multiplier == 0.0:
        raise ValueError("scale must be nonzero")
    if tolerance <= 0.0:
        raise ValueError("max_error must be positive")
    from pyqsp.angle_sequence import QuantumSignalProcessingPhases
    from pyqsp.poly import PolySign

    _LOGGER.info(
        "synthesizing sign filter: degree=%s, delta=%s, scale=%s",
        degree,
        sharpness,
        multiplier,
    )
    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output):
            generated, _ = PolySign().generate(
                degree=degree,
                delta=sharpness,
                ensure_bounded=True,
                return_scale=True,
                chebyshev_basis=True,
            )
            coefficients = tuple(
                multiplier * float(value) for value in np.asarray(generated).ravel()
            )
            proposed, _, _ = QuantumSignalProcessingPhases(
                list(coefficients), method="sym_qsp", chebyshev_basis=True
            )
    finally:
        for line in output.getvalue().splitlines():
            if line.strip():
                _LOGGER.debug("%s", line)
    # The external producer encodes its target in the imaginary Wx component.
    # These candidate endpoint offsets select its positive real component;
    # Rust independently checks that claim and converts the phase convention.
    candidate = [float(value) for value in proposed]
    candidate[0] -= math.pi / 4.0
    candidate[-1] -= math.pi / 4.0
    projection = verify(list(coefficients), candidate, tolerance)
    return _decode_polynomial_certificate(
        projection,
        expected_coefficients=coefficients,
        allowed_error=tolerance,
    )
