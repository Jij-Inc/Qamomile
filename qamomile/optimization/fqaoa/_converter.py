"""FQAOA conversion, mode-layout planning and physical-order decoding."""

from __future__ import annotations

import math
from collections.abc import Mapping
from types import MappingProxyType

import ommx.v1

import qamomile as qm
from qamomile.ir import Program
from qamomile.observable import Hamiltonian, _hamiltonian_from_native_header

from .._ommx import OMMXProblem
from ..converter import Converter, Problem, ProblemT, decision_bits
from ..model import BinaryDomain, BinaryModel, DecodedSamples, VarType
from ._encoding import (
    OccupationSite,
    binary_coordinates,
    encode_occupations,
    mode_coordinates,
    occupation_sites,
)
from ._programs import _fqaoa_sample, _fqaoa_sample_without_givens


class FQAOAConverter(Converter[qm.RunRecord, DecodedSamples, ProblemT]):
    """Encode binary and bounded integer variables in a fixed particle sector.

    An integer with bounds [L, U] occupies U - L modes. Its value is L plus
    the number of occupied modes. An equality fixing the sum to K therefore
    selects K minus the sum of the lower bounds as the particle count.
    Decoding evaluates the original variables and constraints.

    OMMX variables are ordered by subscripts, then by name and ID. If no
    variable has subscripts, only the ID determines the order. Binary inputs
    retain a complete zero-based grid of (site, orbital) subscripts. Other
    binary inputs use one site per variable with one orbital per site.

    Args:
        problem (Problem): A binary model or an OMMX instance with independent
            binary or bounded integer variables.
        particles (int | None): Number of particles conserved by the mixer.
            Omit it when an active OMMX equality fixes the total occupation.
        layout (Mapping[int, tuple[int, int]] | None): Each variable's
            (site, orbital) for a BinaryModel. Omit this for OMMX inputs.
    """

    def __init__(
        self,
        problem: ProblemT,
        *,
        particles: int | None = None,
        layout: Mapping[int, tuple[int, int]] | None = None,
    ) -> None:
        """Prepare the native geometry, cost operator and measurement order.

        Args:
            problem (Problem): Binary polynomial or OMMX instance.
            particles (int | None): Fixed occupation count from zero through
                the encoded width, excluding integer lower bounds. By default,
                infer it from active OMMX equalities fixing the same total.
            layout (Mapping[int, tuple[int, int]] | None): Required mode
                coordinates for a BinaryModel. For OMMX integers, equal widths
                use one site per variable. Unequal widths use a single line
                of modes in site order without padding.

        Raises:
            ValueError: If the particle count is missing and cannot be inferred,
                or the circuit cannot represent the problem or layout.
            TypeError: If problem, particles or layout has the wrong type.
            ImportError: If integer substitution is unavailable in OMMX.
        """
        if particles is not None and type(particles) is not int:
            raise TypeError("particles must be an integer")
        self._particles = particles
        self._sites: tuple[OccupationSite, ...] | None = None
        self._binary_layout = (
            MappingProxyType(dict(layout)) if isinstance(layout, Mapping) else layout
        )
        super().__init__(problem)
        if self.model.order > 2:
            raise ValueError("FQAOA requires a quadratic or linear binary model")
        coordinates: Mapping[int, tuple[int, int]]
        if self._sites:
            coordinates = mode_coordinates(self._sites)
        elif isinstance(problem, ommx.v1.Instance):
            coordinates = binary_coordinates(problem)
        else:
            assert self._binary_layout is not None
            coordinates = self._binary_layout
        positions = [coordinates[i] for i in self.model.variables]
        derive = getattr(self.model._native_model, "fqaoa_plan", None)
        if not callable(derive):
            raise TypeError("Q7590: native FQAOA planning is unavailable")
        self._native_plan = derive(
            [format(i, "x") for i in self.model.variables], positions, self.particles
        )
        (
            self._num_sites,
            self._num_orbitals,
            self._variable_order,
            self._givens_pairs,
            self._givens_angles,
            self._hamiltonian,
            self._decode_row_limit,
            self._decode_cell_limit,
        ) = _decode_native_plan(self._native_plan, self.model.variables)

    def _prepare_ommx(self, instance: ommx.v1.Instance) -> OMMXProblem:
        """Use unit-weight occupations for integers and keep binary IDs intact.

        Args:
            instance (ommx.v1.Instance): Original verified problem.

        Returns:
            OMMXProblem: Working cost paired with the original evaluation.

        Raises:
            ImportError: If integer substitution is unavailable in OMMX.
        """
        if self._sites:
            return encode_occupations(instance, self._sites)
        return super()._prepare_ommx(instance)

    def verify(self, problem: Problem) -> None:
        """Check the mode layout, particle sector and active equalities.

        Construction fixes the occupation sites and count. Later calls check
        the supplied problem against that count without changing the plan.

        Args:
            problem (Problem): Original input, before constraint handling.

        Raises:
            TypeError: If the supplied layout is not a mapping.
            ValueError: If the cost, sector, modes or constraints are unsupported.
        """
        particles = self._particles
        if isinstance(problem, BinaryModel) and particles is None:
            raise ValueError("FQAOA requires particles for a BinaryModel")
        constraints = (
            problem.constraints if isinstance(problem, ommx.v1.Instance) else []
        )
        if particles is None and not constraints:
            raise ValueError(
                "Specify particles when the OMMX instance has no active constraints"
            )

        sites = self._verify_layout(problem)
        if sites:
            width = sum(len(site.bit_ids) for site in sites)
        elif isinstance(problem, BinaryModel):
            width = problem.num_variables
        else:
            width = len(problem.decision_variables)
        if width < 2:
            raise ValueError("FQAOA requires at least two fermionic modes")
        if particles is not None and not 0 <= particles <= width:
            raise ValueError("particles must lie between zero and the mode count")

        if constraints:
            assert isinstance(problem, ommx.v1.Instance)
            variable_ids = {v.id for v in problem.decision_variables}
            lower = sum(site.lower for site in sites)
            atol = ommx.get_default_atol()
            for constraint in constraints:
                count = _particle_count(
                    constraint, variable_ids, lower, width, atol=atol
                )
                if particles is None:
                    particles = count
                elif count != particles:
                    raise ValueError(
                        f"particles={particles} is inconsistent with cardinality constraint {constraint.id}"
                    )
        if self._sites is None:
            self._sites = sites
            self._particles = particles

    def _verify_layout(self, problem: Problem) -> tuple[OccupationSite, ...]:
        """Verify the original variable layout before integer substitution.

        Args:
            problem (Problem): Original binary model or OMMX instance.

        Returns:
            tuple[OccupationSite, ...]: Sites for integer encoding, empty for
            inputs that already have one bit per mode.

        Raises:
            TypeError: If the supplied layout is not a mapping.
            ValueError: If the variables or layout are invalid.
        """
        layout = self._binary_layout
        if layout is not None and not isinstance(layout, Mapping):
            raise TypeError("FQAOA layout must map variable IDs to (site, orbital)")
        if isinstance(problem, BinaryModel):
            if problem.vartype is not VarType.BINARY or problem.order > 2:
                raise ValueError("FQAOA requires a quadratic or linear binary model")
            if (
                layout is None
                or any(type(i) is not int for i in layout)
                or set(layout) != set(problem.variables)
            ):
                raise ValueError(
                    "FQAOA requires a (site, orbital) layout for every model variable"
                )
            for position in layout.values():
                if not isinstance(position, tuple) or len(position) != 2:
                    raise ValueError(
                        "FQAOA layout entries must be (site, orbital) pairs"
                    )
                if any(type(index) is not int or index < 0 for index in position):
                    raise ValueError(
                        "FQAOA site and orbital must be nonnegative integers"
                    )
        else:
            analysis = problem.decision_variable_analysis()
            if analysis.fixed() or analysis.dependent():
                raise ValueError(
                    "FQAOA requires one independent occupation per mode; "
                    "an OMMX variable is fixed or dependent"
                )
            variables = problem.decision_variables
            if any(v.kind not in (v.BINARY, v.INTEGER) for v in variables):
                raise ValueError(
                    "FQAOA decision variables must all be binary or integer"
                )
            if layout is not None:
                raise ValueError(
                    "FQAOA derives the layout automatically for OMMX inputs"
                )
            if any(v.kind == v.INTEGER for v in variables):
                return occupation_sites(problem)
        return ()

    @property
    def particles(self) -> int:
        """Return the fixed number of prepared particles."""
        assert self._particles is not None
        return self._particles

    @property
    def num_sites(self) -> int:
        """Return the number of sites in the fermionic lattice."""
        return self._num_sites

    @property
    def num_orbitals(self) -> int:
        """Return the number of orbitals per site."""
        return self._num_orbitals

    @property
    def variable_order(self) -> tuple[int, ...]:
        """Return the working binary ID at each measured mode position.

        Integer variables use generated mode IDs. Decoding restores the
        original integer IDs and their lower bounds.
        """
        return self._variable_order

    @property
    def hamiltonian(self) -> Hamiltonian:
        """Return the cost operator in physical mode order."""
        return self._hamiltonian

    @property
    def num_qubits(self) -> int:
        """Return the number of physical fermionic modes."""
        return len(self.variable_order)

    def program(self, *, layers: int = 1) -> Program:
        """Build a measured FQAOA circuit with runtime hopping, gammas and betas.

        Args:
            layers (int): Positive number of alternating cost and mixing layers.

        Returns:
            Program: Occupations measured in physical mode order.

        Raises:
            TypeError: If layers is not an integer.
            ValueError: If layers is not positive.
        """
        if type(layers) is not int:
            raise TypeError("layers must be an integer")
        if layers <= 0:
            raise ValueError("layers must be positive")
        const: dict[str, object] = {
            "width": self.num_qubits,
            "particles": self.particles,
            "layers": layers,
            "hamiltonian": self.hamiltonian,
        }
        if not self._givens_pairs:
            return _fqaoa_sample_without_givens.specialize(**const)
        return _fqaoa_sample.specialize(
            **const,
            givens_count=len(self._givens_pairs),
            pairs=self._givens_pairs,
            givens_angles=self._givens_angles,
        )

    def _decode_model(self, data: qm.RunRecord) -> DecodedSamples[BinaryDomain]:
        """Map physical mode-order counts to the model's original variable IDs.

        Args:
            data (qm.RunRecord): Measured occupations in physical mode order.

        Returns:
            DecodedSamples[BinaryDomain]: Model-domain energies, values and counts.

        Raises:
            ValueError: If the measurement signature or width does not match.
            TypeError: If the native plan is unavailable or returns malformed rows.
        """
        result = decision_bits(data, self.num_qubits)
        rows = tuple(
            (bits, occurrences)
            for bits, occurrences in result.counts.items()
            if occurrences > 0
        )
        if (
            len(rows) > self._decode_row_limit
            or len(rows) * self.num_qubits > self._decode_cell_limit
        ):
            raise ValueError("Q7599: FQAOA decoding exceeds its work budget")
        decode = getattr(self._native_plan, "decode", None)
        if not callable(decode):
            raise TypeError("Q7590: native FQAOA planning is unavailable")
        return DecodedSamples[BinaryDomain]._from_native_rows(
            VarType.BINARY,
            self.model.variables,
            decode(rows),
            diagnostic="Q7590: malformed native FQAOA plan",
        )


def _particle_count(
    constraint: ommx.v1.Constraint,
    variable_ids: set[int],
    lower: int,
    width: int,
    *,
    atol: float,
) -> int:
    """Read the occupation count fixed by a total particle-number equality.

    Args:
        constraint (ommx.v1.Constraint): Active constraint on the original problem.
        variable_ids (set[int]): All decision-variable IDs in the problem.
        lower (int): Sum of the lower bounds.
        width (int): Number of binary occupation modes.
        atol (float): Exclusive absolute tolerance for the original equality residual.

    Returns:
        int: The particle count, allowing one ULP of roundoff in the ratio.

    Raises:
        ValueError: If the equality does not fix a valid total occupation.
    """
    function = constraint.function
    terms = function.linear_terms
    weights = set(terms.values())
    if (
        constraint.equality != ommx.v1.Constraint.EQUAL_TO_ZERO
        or function.degree() != 1
        or set(terms) != variable_ids
        or len(weights) != 1
        or 0 in weights
    ):
        raise ValueError(
            f"FQAOA cannot enforce constraint {constraint.id}: expected a total particle-number equality"
        )
    weight = weights.pop()
    rhs = -function.constant_term
    target = rhs / weight
    if not math.isfinite(target):
        raise ValueError(f"Nonfinite particle count in constraint {constraint.id}")
    total = round(target)
    particles = total - lower
    if not 0 <= particles <= width or abs(target - total) > math.ulp(float(total)):
        raise ValueError(
            f"Cardinality constraint {constraint.id} must specify an integer "
            "particle count between zero and the mode count"
        )
    residual = abs(weight * total - rhs)
    if not math.isfinite(residual) or residual >= atol:
        raise ValueError(
            f"particles={particles} is infeasible for cardinality constraint {constraint.id}"
        )
    return particles


def _decode_native_plan(
    plan: object,
    variables: tuple[int, ...],
) -> tuple[
    int,
    int,
    tuple[int, ...],
    tuple[tuple[int, int], ...],
    tuple[float, ...],
    Hamiltonian,
    int,
    int,
]:
    """Validate one transient native FQAOA plan projection."""

    num_sites = getattr(plan, "num_sites", None)
    num_orbitals = getattr(plan, "num_orbitals", None)
    raw_order = getattr(plan, "variable_order", None)
    raw_pairs = getattr(plan, "givens_pairs", None)
    raw_angles = getattr(plan, "givens_angles", None)
    raw_hamiltonian = getattr(plan, "hamiltonian", None)
    row_limit = getattr(plan, "max_decode_rows", None)
    cell_limit = getattr(plan, "max_decode_cells", None)
    width = len(variables)
    if (
        type(num_sites) is not int
        or num_sites <= 0
        or type(num_orbitals) is not int
        or num_orbitals <= 0
        or num_sites * num_orbitals != width
        or not isinstance(raw_order, list)
        or any(type(position) is not int for position in raw_order)
        or sorted(raw_order) != list(range(width))
        or not isinstance(raw_pairs, list)
        or not isinstance(raw_angles, list)
        or len(raw_pairs) != len(raw_angles)
        or type(row_limit) is not int
        or row_limit <= 0
        or type(cell_limit) is not int
        or cell_limit <= 0
    ):
        raise TypeError("Q7590: malformed native FQAOA plan")
    pairs: list[tuple[int, int]] = []
    for pair in raw_pairs:
        if (
            not isinstance(pair, tuple)
            or len(pair) != 2
            or any(type(index) is not int for index in pair)
            or pair[1] != pair[0] + 1
            or not 0 <= pair[0] < pair[1] < width
        ):
            raise TypeError("Q7590: malformed native FQAOA plan")
        pairs.append(pair)
    if any(
        type(angle) is not float or not math.isfinite(angle) for angle in raw_angles
    ):
        raise TypeError("Q7590: malformed native FQAOA plan")
    try:
        variable_order = tuple(variables[position] for position in raw_order)
        hamiltonian = _hamiltonian_from_native_header(raw_hamiltonian)
    except (IndexError, TypeError) as error:
        raise TypeError("Q7590: malformed native FQAOA plan") from error
    if hamiltonian.num_qubits != width:
        raise TypeError("Q7590: malformed native FQAOA plan")
    return (
        num_sites,
        num_orbitals,
        variable_order,
        tuple(pairs),
        tuple(raw_angles),
        hamiltonian,
        row_limit,
        cell_limit,
    )


__all__ = ["FQAOAConverter"]
