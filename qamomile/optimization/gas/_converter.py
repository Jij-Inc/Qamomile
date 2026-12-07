"""GAS conversion, integer objective encoding and decision-register decoding."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import cast

import qamomile as qm
from qamomile._native import compiler as native
from qamomile.ir import Program

from ..converter import (
    Converter,
    Problem,
    ProblemT,
    decision_bits,
    verify_unconstrained,
)
from ..model import BinaryDomain, BinaryModel, DecodedSamples, VarType
from ._programs import _gas_sample_program


@dataclass(frozen=True, slots=True)
class GASIntegerEncoding:
    """Integer arithmetic for one GAS threshold, in decision-variable order.

    Attributes:
        model (BinaryModel): Integer coefficients encoded by the circuit.
        scale (float): Multiplier from objective energy to integer units.
        threshold (int): Exclusive threshold in the integer model's units.
        output_bits (int): Signed width of the objective register.
    """

    model: BinaryModel[BinaryDomain]
    scale: float
    threshold: int
    output_bits: int


class GASConverter(Converter[qm.RunRecord, DecodedSamples[VarType], ProblemT]):
    """Build a Grover search round and recover samples of the supplied objective."""

    def __init__(
        self,
        problem: ProblemT,
        *,
        approximate_real_coefficients: bool = True,
        quantization_parameter: int | None = None,
    ) -> None:
        """Fix the problem and the policy for representing real coefficients.

        Args:
            problem (Problem): Binary objective or unconstrained OMMX instance.
            approximate_real_coefficients (bool): Enable bounded integer
                approximation. False represents the input floats exactly. The
                approximation can omit near-threshold assignments while every
                marked assignment still satisfies the strict bound.
            quantization_parameter (int | None): Approximation precision from
                1 through 54 bits. None selects a bounded automatic precision.

        Raises:
            TypeError: If the approximation flag is not Boolean.
            ValueError: If the model domain or precision is unsupported.
        """
        if not isinstance(approximate_real_coefficients, bool):
            raise TypeError("approximate_real_coefficients must be a Boolean")
        if quantization_parameter is not None and (
            type(quantization_parameter) is not int
            or not 1 <= quantization_parameter <= native.MAX_EXACT_GAS_BITS
        ):
            raise ValueError(
                "quantization_parameter must be an integer between 1 and "
                f"{native.MAX_EXACT_GAS_BITS}"
            )
        super().__init__(problem)
        if not self.model.num_variables:
            raise ValueError("GAS requires at least one variable")
        self._approximate_real_coefficients = approximate_real_coefficients
        self._quantization_parameter = quantization_parameter

    @property
    def approximate_real_coefficients(self) -> bool:
        """Return whether to approximate real coefficients before integer encoding."""
        return self._approximate_real_coefficients

    @property
    def quantization_parameter(self) -> int | None:
        """Return the chosen approximation precision, or None for automatic selection."""
        return self._quantization_parameter

    def verify(self, problem: Problem) -> None:
        """Check whether the supplied problem admits binary GAS arithmetic.

        Args:
            problem (Problem): Problem as supplied by the caller.

        Raises:
            ValueError: If active constraints remain or the domain is spin.
        """
        verify_unconstrained(problem)
        if isinstance(problem, BinaryModel) and problem.vartype is not VarType.BINARY:
            raise ValueError("GAS requires a BINARY-domain model")

    def integer_encoding(
        self, *, threshold: float, output_bits: int | None = None
    ) -> GASIntegerEncoding:
        """Resolve the signed integer arithmetic for one threshold.

        Args:
            threshold (float): Finite strict bound in the minimization energy
                of ``self.model``, including its constant.
            output_bits (int | None): Objective register width. None chooses
                the minimum safe width for this bound.

        Returns:
            GASIntegerEncoding: Scaled objective and threshold with their width.

        Raises:
            TypeError: If the threshold or width has the wrong type.
            ValueError: If the threshold is nonfinite or the width is unsafe.
        """
        model, scale, offset, width = self._encode(threshold, output_bits)
        # The circuit marks offset + sum(monomials) < 0, so this is its bound on model.
        return GASIntegerEncoding(model, scale, int(model.constant) - offset, width)

    def _encode(
        self, threshold: float, output_bits: int | None
    ) -> tuple[BinaryModel[BinaryDomain], float, int, int]:
        """Validate one threshold and read its native integer circuit coordinates.

        Args:
            threshold (float): Strict bound in the energy of ``self.model``.
            output_bits (int | None): Requested objective register width.

        Returns:
            tuple[BinaryModel[BinaryDomain], float, int, int]: Integer model,
                scale, constant offset added by the circuit and register width.

        Raises:
            TypeError: If the threshold or width has the wrong type.
            ValueError: If the threshold is nonfinite or the width is unsafe.
        """
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise TypeError("threshold must be a real number")
        try:
            bound = float(threshold)
        except OverflowError as error:
            raise ValueError("threshold must be finite") from error
        if isinstance(threshold, int) and bound != threshold:
            raise ValueError(
                "integer threshold must be exactly representable as binary64"
            )
        if not math.isfinite(bound):
            raise ValueError("threshold must be finite")
        if output_bits is not None and type(output_bits) is not int:
            raise TypeError("output_bits must be an integer or None")
        effective, scale, offset, required, quantized, clamped = _gas_integer_model(
            cast(BinaryModel[BinaryDomain], self.model),
            bound,
            approximate=self.approximate_real_coefficients,
            precision=self.quantization_parameter,
        )
        if clamped:
            warnings.warn(
                "GAS automatic quantization was clamped to 54 bits so its "
                "integer coefficients remain exactly representable.",
                UserWarning,
                stacklevel=3,
            )
        if quantized:
            warnings.warn(
                "GAS quantized noninteger coefficients for exact circuit arithmetic; "
                "inspect integer_encoding() for the circuit values.",
                UserWarning,
                stacklevel=3,
            )
        resolved = required if output_bits is None else output_bits
        if (
            not self.approximate_real_coefficients
            and resolved > native.MAX_EXACT_GAS_BITS
        ):
            raise ValueError("exact GAS output_bits exceeds the 54-bit budget")
        if resolved < required:
            raise ValueError(
                f"output_bits={resolved} is too small for f(x) - threshold. "
                f"At least {required} bits are required."
            )
        return effective, scale, offset, resolved

    def program(
        self, *, threshold: float, iterations: int = 1, output_bits: int | None = None
    ) -> Program:
        """Build a sampling program amplifying decisions below a threshold.

        Args:
            threshold (float): Exclusive bound in the minimization energy of
                ``self.model``, including its constant. Negate a score cutoff
                expressed in an OMMX maximization objective's units.
            iterations (int): Nonnegative Grover amplification count.
            output_bits (int | None): Optional signed objective register width.

        Returns:
            Program: Program measuring decision bits in model variable order.

        Raises:
            TypeError: If iterations is not an integer.
            ValueError: If iterations is negative or the encoding is invalid.
        """
        if type(iterations) is not int:
            raise TypeError("iterations must be an integer")
        if iterations < 0:
            raise ValueError("iterations must be nonnegative")
        model, _, offset, width = self._encode(threshold, output_bits)
        return _gas_sample_program(
            model=model, offset=offset, iterations=iterations, output_width=width
        )

    def _decode_model(self, record: qm.RunRecord) -> DecodedSamples[VarType]:
        """Score the measured decisions using the original coefficient precision.

        Args:
            record (qm.RunRecord): Execution with decision bits in model order.

        Returns:
            DecodedSamples: Original variable assignments with counts and costs.
        """
        return self.model.decode(decision_bits(record, self.model.num_variables))


def _gas_integer_model(
    model: BinaryModel[BinaryDomain],
    threshold: float,
    *,
    approximate: bool,
    precision: int | None,
) -> tuple[BinaryModel[BinaryDomain], float, int, int, bool, bool]:
    """Read the native integer objective and exact circuit coordinates.

    Args:
        model (BinaryModel[BinaryDomain]): Original binary objective.
        threshold (float): Finite strict bound on the original objective.
        approximate (bool): Whether decimal alignment and quantization are allowed.
        precision (int | None): Explicit precision, or None for automatic selection.

    Returns:
        tuple[BinaryModel[BinaryDomain], float, int, int, bool, bool]: Integer
            model, scale, exact offset, required width, and flags indicating
            coefficient quantization and an automatic precision clamp.

    Raises:
        TypeError: If native support is unavailable.
        ValueError: If scaling, precision, or register width is unsupported.
    """
    project = getattr(model._native_model, "gas_integer_encoding", None)
    if not callable(project):
        raise TypeError("Q7560: native GAS integer encoding is unavailable")
    try:
        encoded, scale, offset, width, quantized, clamped = project(
            threshold, approximate, precision if approximate else None
        )
    except OverflowError as error:
        raise ValueError(
            "GAS quantization precision must be between 1 and 54"
        ) from error
    effective = cast(
        BinaryModel[BinaryDomain], BinaryModel._from_native(VarType.BINARY, encoded)
    )
    return effective, scale, int(offset), width, quantized, clamped


__all__ = ["GASConverter", "GASIntegerEncoding"]
