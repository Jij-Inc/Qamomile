"""Build eigenstate-filter programs and decode successful model assignments."""

from __future__ import annotations

import math
from collections.abc import Sequence

import qamomile as qm
from qamomile.stdlib import CertifiedQSVTPolynomial, QSVTPhases
from qamomile.stdlib.pauli import pauli_block_encoding
from qamomile.stdlib.qsvt_eigenstate_filter import qsvt_filter_probe
from qamomile.stdlib.signals import estimate_success

from ..converter import (
    Converter,
    Problem,
    ProblemT,
    sample_result,
    verify_unconstrained,
)
from ..model import DecodedSamples, VarType
from ._synthesis import (
    DEFAULT_POLYNOMIAL_DEGREE,
    DEFAULT_POLYNOMIAL_SCALE,
    DEFAULT_TRANSITION_WIDTH,
    synthesize_sign_filter,
)


class QSVTEigenstateFilterConverter(
    Converter[qm.RunRecord, DecodedSamples | None, ProblemT]
):
    """Build filters in the working model's minimization energy units."""

    def __init__(self, problem: ProblemT) -> None:
        """Prepare the model used by each filter threshold.

        Args:
            problem (Problem): Binary or spin model, or an unconstrained OMMX instance.

        Raises:
            ValueError: If the model's decision register would be empty.
        """
        super().__init__(problem)
        if not self.model.num_variables:
            raise ValueError("eigenstate filtering requires at least one variable")

    def verify(self, problem: Problem) -> None:
        """Check that the input can be filtered by its objective alone.

        Args:
            problem (Problem): Binary or spin model, or an OMMX instance.

        Raises:
            ValueError: If active OMMX constraints remain.
        """
        verify_unconstrained(problem)

    def program(
        self,
        *,
        mu: float,
        polynomial: CertifiedQSVTPolynomial | None = None,
        phases: Sequence[float] | QSVTPhases | None = None,
        degree: int = DEFAULT_POLYNOMIAL_DEGREE,
        delta: float = DEFAULT_TRANSITION_WIDTH,
        scale: float = DEFAULT_POLYNOMIAL_SCALE,
    ) -> qm.Program:
        """Prepare a uniform input, apply the filter, then sample success and payload.

        Args:
            mu (float): Threshold in the minimization energy of ``self.model``,
                including its constant. Negate a score cutoff expressed in an
                OMMX maximization objective's units.
            polynomial (CertifiedQSVTPolynomial | None): Certified filter response.
            phases (Sequence[float] | QSVTPhases | None): Projector phases, mutually
                exclusive with polynomial.
            degree (int): Odd degree for default sign-filter synthesis.
            delta (float): Positive transition sharpness for default synthesis.
            scale (float): Nonzero amplitude scale for default synthesis. A
                positive scale selects low-energy states.

        Returns:
            qm.Program: Program measuring a success flag and model-ordered bits.

        Raises:
            TypeError: If the threshold or filter specification has the wrong type.
            ValueError: If the threshold is nonfinite or the filter is invalid.
        """
        if isinstance(mu, bool) or not isinstance(mu, (int, float)):
            raise TypeError("mu must be a real number")
        if not math.isfinite(mu):
            raise ValueError("mu must be finite")
        if phases is not None and polynomial is not None:
            raise ValueError("phases and polynomial are mutually exclusive")
        if phases is None and polynomial is None:
            polynomial = synthesize_sign_filter(degree=degree, delta=delta, scale=scale)
        shifted = pauli_block_encoding(self.model.hamiltonian - mu)
        return qsvt_filter_probe(
            shifted, phases=phases, polynomial=polynomial
        ).specialize()

    def _decode_model(self, record: qm.RunRecord) -> DecodedSamples[VarType] | None:
        """Decode decisions from successful observations in the model's domain.

        Args:
            record (qm.RunRecord): Execution returning a success flag and payload.

        Returns:
            DecodedSamples | None: Counted successful assignments or None if
            all observations failed the filter.

        Raises:
            TypeError: If the execution does not contain a typed success-first result.
            ValueError: If the payload width differs from the decision register.
        """
        result = sample_result(record)
        if result.width != self.model.num_variables + 1:
            raise ValueError("filter result payload width does not match its model")
        if estimate_success(result).successes == 0:
            return None
        accepted = qm.SampleResult.from_counts(
            backend=result.backend,
            counts={
                bits[1:]: count for bits, count in result.counts.items() if bits[0]
            },
            worker_pid=result.worker_pid,
            expected_width=self.model.num_variables,
        )
        return self.model.decode(accepted)


__all__ = ["QSVTEigenstateFilterConverter"]
