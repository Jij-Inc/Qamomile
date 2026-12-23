"""OMMX mode placement and bounded integer occupation encoding for FQAOA."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import count

import ommx.v1 as om

from .._ommx import OMMXProblem


@dataclass(frozen=True, slots=True)
class OccupationSite:
    """One source variable represented by its lower bound plus occupied modes."""

    variable_id: int
    lower: int
    bit_ids: tuple[int, ...]


def _ordered_variables(instance: om.Instance) -> list[om.DecisionVariable]:
    """Order source variables before assigning modes.

    Args:
        instance (om.Instance): Original problem before integer substitution.

    Returns:
        list[om.DecisionVariable]: Variables in subscript order, with ties
        broken by name and ID. Unindexed problems use ID order alone.
    """
    variables = instance.decision_variables
    if not any(v.subscripts for v in variables):
        return sorted(variables, key=lambda v: v.id)
    return sorted(variables, key=lambda v: (v.subscripts, v.name or "", v.id))


def binary_coordinates(instance: om.Instance) -> dict[int, tuple[int, int]]:
    """Preserve a complete binary grid or place the variables on one line.

    Args:
        instance (om.Instance): Original problem with only binary variables.

    Returns:
        dict[int, tuple[int, int]]: Site and orbital keyed by variable ID.
    """
    variables = _ordered_variables(instance)
    if variables and all(len(v.subscripts) == 2 for v in variables):
        orbitals = max(v.subscripts[1] for v in variables) + 1
        if (
            orbitals > 0
            and len(variables) % orbitals == 0
            and all(
                tuple(v.subscripts) == divmod(i, orbitals)
                for i, v in enumerate(variables)
            )
        ):
            return {v.id: (v.subscripts[0], v.subscripts[1]) for v in variables}
    return {v.id: (i, 0) for i, v in enumerate(variables)}


def occupation_sites(instance: om.Instance) -> tuple[OccupationSite, ...]:
    """Assign one mode per unit above each lower bound in site order.

    Args:
        instance (om.Instance): Independent binary and integer variables with
            at least one integer.

    Returns:
        tuple[OccupationSite, ...]: One site per original decision variable.

    Raises:
        ValueError: If the bounds, width or objective are unsupported.
    """
    variables = _ordered_variables(instance)
    widths = {}
    for v in variables:
        if not (v.lower.is_integer() and v.upper.is_integer()):
            raise ValueError(f"FQAOA variable {v.id} requires finite integer bounds")
        if v.lower >= v.upper:
            raise ValueError(f"FQAOA variable {v.id} is fixed or has empty bounds")
        widths[v.id] = int(v.upper) - int(v.lower)
    if sum(widths.values()) > 4096:
        raise ValueError("FQAOA integer encoding supports at most 4096 modes")
    if any(v.lower < -(2**53) or v.upper > 2**53 for v in variables):
        raise ValueError(
            "FQAOA requires integer bounds in [-2**53, 2**53] so OMMX can "
            "represent every integer in the interval exactly"
        )

    objective = instance.objective
    if objective.degree() > 2:
        raise ValueError("FQAOA requires a quadratic or linear integer objective")
    sizes = {v.id: widths[v.id] + int(v.lower != 0) for v in variables}
    work = sum(math.prod(sizes[i] for i in term) for term in objective.terms)
    if work > 1_000_000:
        raise ValueError("FQAOA integer expansion exceeds 1,000,000 objective terms")

    free_ids = (i for i in count() if i not in widths)
    return tuple(
        OccupationSite(
            v.id,
            int(v.lower),
            (v.id,)
            if v.kind == v.BINARY
            else tuple(next(free_ids) for _ in range(widths[v.id])),
        )
        for v in variables
    )


def mode_coordinates(sites: tuple[OccupationSite, ...]) -> dict[int, tuple[int, int]]:
    """Place modes on a rectangle when every site has the same capacity.

    Args:
        sites (tuple[OccupationSite, ...]): Occupations in source site order.

    Returns:
        dict[int, tuple[int, int]]: Coordinates keyed by binary ID. Unequal
        capacities use one dense line so every mode represents a valid unit.
    """
    if len({len(site.bit_ids) for site in sites}) == 1:
        return {
            bit: (i, j)
            for i, site in enumerate(sites)
            for j, bit in enumerate(site.bit_ids)
        }
    bits = (bit for site in sites for bit in site.bit_ids)
    return {bit: (i, 0) for i, bit in enumerate(bits)}


def encode_occupations(
    instance: om.Instance, sites: tuple[OccupationSite, ...]
) -> OMMXProblem:
    """Substitute occupation sums into the cost and keep the original evaluation.

    Args:
        instance (om.Instance): Original problem with verified total constraints.
        sites (tuple[OccupationSite, ...]): Verified integer and binary sites.

    Returns:
        OMMXProblem: Working binary cost with OMMX substitutions for decoding.

    Raises:
        ImportError: If the installed OMMX SDK lacks variable substitution.
    """
    if not callable(getattr(om.Instance, "substitute", None)):
        raise ImportError(
            "FQAOA integer encoding requires Instance.substitute. "
            "Please upgrade to ommx>=2.6.0,<3."
        )
    variables = instance.decision_variables
    substitutions = {}
    for site in sites:
        if site.bit_ids == (site.variable_id,):
            continue
        variables.extend(om.DecisionVariable.binary(i) for i in site.bit_ids)
        substitutions[site.variable_id] = om.Linear(
            terms=dict.fromkeys(site.bit_ids, 1), constant=site.lower
        )
    working = om.Instance.from_components(
        decision_variables=variables,
        objective=instance.objective,
        constraints=[],
        sense=instance.sense,
    )
    working.as_minimization_problem()
    working.substitute(substitutions)
    return OMMXProblem._from_conversion(
        instance.to_bytes(), working, *working.as_hubo_format()
    )
