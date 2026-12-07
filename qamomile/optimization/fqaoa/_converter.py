"""FQAOA conversion, mode-layout planning and physical-order decoding."""

from __future__ import annotations

import math
from collections.abc import Mapping
from types import MappingProxyType

import ommx.v1

import qamomile as qm
from qamomile.ir import Program
from qamomile.observable import Hamiltonian, _hamiltonian_from_native_header

from ..converter import Converter, Problem, ProblemT, decision_bits
from ..model import BinaryDomain, BinaryModel, DecodedSample, DecodedSamples, VarType
from ._programs import _fqaoa_sample, _fqaoa_sample_without_givens


class FQAOAConverter(Converter[qm.RunRecord, DecodedSamples, ProblemT]):
    """Encode binary variables as fermionic modes in a fixed particle sector.

    Args:
        problem (Problem): A binary model or an OMMX instance of binary modes.
        particles (int): Number of particles conserved by the mixer.
        layout (Mapping[int, tuple[int, int]] | None): For a BinaryModel,
            each variable's (site, orbital). OMMX uses variable subscripts.
    """

    def __init__(
        self,
        problem: ProblemT,
        *,
        particles: int,
        layout: Mapping[int, tuple[int, int]] | None = None,
    ) -> None:
        """Prepare the native geometry, cost operator and measurement order.

        Args:
            problem (Problem): Binary polynomial or OMMX instance.
            particles (int): Fixed occupation count from zero through the width.
            layout (Mapping[int, tuple[int, int]] | None): Required mode
                coordinates for a BinaryModel. OMMX variables provide subscripts.

        Raises:
            ValueError: If the cost, active constraints, coordinates or particle
                count cannot be represented by the fermionic circuit.
            TypeError: If particles or layout has the wrong type.
        """
        if type(particles) is not int:
            raise TypeError("particles must be an integer")
        if layout is not None and not isinstance(layout, Mapping):
            raise TypeError("FQAOA layout must map variable IDs to (site, orbital)")
        self._particles = particles
        self._binary_layout = None if layout is None else MappingProxyType(dict(layout))
        super().__init__(problem)
        if self.model.order > 2:
            raise ValueError("FQAOA requires a quadratic or linear binary model")
        coordinates: Mapping[int, tuple[int, int]]
        if isinstance(problem, ommx.v1.Instance):
            coordinates = {
                variable.id: (variable.subscripts[0], variable.subscripts[1])
                for variable in problem.decision_variables
            }
        else:
            assert self._binary_layout is not None  # Verified for BinaryModel input.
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

    def verify(self, problem: Problem) -> None:
        """Check the binary mode layout, particle sector and active equalities.

        The normalized cost must also have degree at most two. For OMMX, this
        degree is known after binary powers are reduced during conversion.

        Args:
            problem (Problem): The original input, before constraint handling.

        Raises:
            ValueError: If the cost, particle sector, mode coordinates or
                constraints cannot be represented by the fermionic circuit.
        """
        if isinstance(problem, BinaryModel):
            if problem.vartype is not VarType.BINARY or problem.order > 2:
                raise ValueError("FQAOA requires a quadratic or linear binary model")
            width = problem.num_variables
            layout = self._binary_layout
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
            width = len(variables)
            if any(v.kind != v.BINARY for v in variables):
                raise ValueError("FQAOA decision variables must all be binary")
            if self._binary_layout is not None:
                raise ValueError(
                    "FQAOA reads the layout of OMMX variables from their subscripts"
                )
            for variable in variables:
                if len(variable.subscripts) != 2 or any(
                    index < 0 for index in variable.subscripts
                ):
                    raise ValueError(
                        "FQAOA variables must each have two nonnegative subscripts (site, orbital)"
                    )
        if width < 2:
            raise ValueError("FQAOA requires at least two fermionic modes")
        if not 0 <= self.particles <= width:
            raise ValueError("particles must lie between zero and the mode count")
        if isinstance(problem, ommx.v1.Instance):
            _validate_particle_constraints(problem, self.particles)

    @property
    def particles(self) -> int:
        """Return the fixed number of prepared particles."""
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
        """Return the decision-variable ID at each measured mode position."""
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
        samples = _decode_native_samples(
            decode(rows),
            self.model.variables,
        )
        try:
            return DecodedSamples[BinaryDomain](VarType.BINARY, samples)
        except (TypeError, ValueError) as error:
            raise TypeError("Q7590: malformed native FQAOA plan") from error


def _validate_particle_constraints(instance: ommx.v1.Instance, particles: int) -> None:
    """Accept only equalities fixing the total number of occupied modes.

    Args:
        instance (ommx.v1.Instance): Original OMMX problem.
        particles (int): Number of particles prepared by the circuit.

    Raises:
        ValueError: If any active constraint differs from the required sector.
    """
    constraints = instance.constraints
    if not constraints:
        return
    variable_ids = {variable.id for variable in instance.decision_variables}
    for constraint in constraints:
        function = constraint.function
        terms = function.linear_terms
        weights = set(terms.values())
        if (
            constraint.equality != ommx.v1.Constraint.EQUAL_TO_ZERO
            or function.degree() != 1
            or set(terms) != variable_ids
            or len(weights) != 1
        ):
            raise ValueError(
                f"FQAOA cannot enforce constraint {constraint.id}: expected a total particle-number equality"
            )
        target_particles = -function.constant_term / weights.pop()
        if abs(target_particles - particles) > math.ulp(float(particles)):
            raise ValueError(
                f"particles={particles} is inconsistent with cardinality constraint {constraint.id}"
            )
    # Equal coefficients give every state in this sector the same constraint value.
    reference = {
        variable: int(i < particles) for i, variable in enumerate(variable_ids)
    }
    evaluation = instance.evaluate(reference)
    for constraint in constraints:
        if not evaluation.get_constraint_by_id(constraint.id).feasible:
            raise ValueError(
                f"particles={particles} is infeasible for cardinality constraint {constraint.id}"
            )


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


def _decode_native_samples(
    projection: object,
    variables: tuple[int, ...],
) -> tuple[DecodedSample, ...]:
    """Validate one native FQAOA decode projection."""

    if not isinstance(projection, list):
        raise TypeError("Q7590: malformed native FQAOA plan")
    samples: list[DecodedSample] = []
    for row in projection:
        if (
            not isinstance(row, tuple)
            or len(row) != 3
            or not isinstance(row[0], list)
            or len(row[0]) != len(variables)
            or any(type(value) is not int for value in row[0])
            or not isinstance(row[1], float)
            or type(row[2]) is not int
        ):
            raise TypeError("Q7590: malformed native FQAOA plan")
        samples.append(
            DecodedSample._from_native(
                tuple(zip(variables, row[0], strict=True)),
                row[1],
                row[2],
            )
        )
    return tuple(samples)


__all__ = ["FQAOAConverter"]
