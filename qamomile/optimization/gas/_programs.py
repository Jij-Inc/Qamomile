# ruff: noqa: F821 -- widths are closed into concrete Qamomile shapes.

"""Quantum dictionary, reflection and sampling circuits for Grover Adaptive Search."""

from __future__ import annotations

import qamomile as qm
from qamomile.ir import Program
from qamomile.stdlib._primitives import flip
from qamomile.stdlib._structure import (
    adjoint_unary,
    compose_unary,
    lift_indices,
    lift_slice,
)
from qamomile.stdlib.arithmetic import add_constant

from ..model import BinaryDomain, BinaryModel


def _decision_superposition(*, total_width: int, decision_width: int) -> qm.QKernel:
    """Construct Hadamards over the decision prefix of a joint register.

    Args:
        total_width (int): Width of the decision and output registers together.
        decision_width (int): Positive decision-register prefix width.

    Returns:
        qm.QKernel: Unary joint-register transform.

    Raises:
        ValueError: If the widths do not describe a nonempty proper prefix.
    """

    if decision_width <= 0 or decision_width >= total_width:
        raise ValueError("GAS decision width must be a nonempty register prefix")

    @qm.qkernel
    def prepare(
        state: qm.Q[qm.Bits[total_width]],  # type: ignore[valid-type]
    ) -> qm.Q[qm.Bits[total_width]]:  # type: ignore[valid-type]
        """Prepare a uniform decision-register superposition.

        Args:
            state (qm.Q[qm.Bits[total_width]]): Owned joint register.

        Returns:
            qm.Q[qm.Bits[total_width]]: Joint register with Hadamards applied to
            the decision prefix.
        """

        for index in range(decision_width):
            state = qm.h(state, target=index)
        return state

    return prepare


def _controlled_term_encoding(
    *,
    decision_width: int,
    output_width: int,
    controls: tuple[int, ...],
    coefficient: float,
) -> qm.QKernel:
    """Lift one monomial-controlled modular addition onto a joint register.

    Args:
        decision_width (int): Number of decision bits in the joint prefix.
        output_width (int): Number of objective bits in the joint suffix.
        controls (tuple[int, ...]): Dense decision-bit positions in the
            monomial.
        coefficient (float): Integer-valued coefficient added when every control is
            one.

    Returns:
        qm.QKernel: Unary transform over decision and output registers.

    Raises:
        ValueError: If the control row is empty, repeated, or out of range.
    """

    if not controls:
        raise ValueError("a controlled GAS term must have at least one variable")
    if len(set(controls)) != len(controls) or any(
        index < 0 or index >= decision_width for index in controls
    ):
        raise ValueError("GAS term controls must be unique decision positions")
    if not float(coefficient).is_integer():
        raise ValueError("GAS arithmetic requires integer-valued coefficients")
    addition = add_constant(width=output_width, value=int(coefficient))
    selected_width = len(controls) + output_width
    degree = len(controls)

    @qm.qkernel
    def controlled(
        state: qm.Q[qm.Bits[selected_width]],  # type: ignore[valid-type]
    ) -> qm.Q[qm.Bits[selected_width]]:  # type: ignore[valid-type]
        """Add one objective term under every monomial control.

        Args:
            state (qm.Q[qm.Bits[selected_width]]): Selected controls followed by
                the objective register.

        Returns:
            qm.Q[qm.Bits[selected_width]]: Updated controls and objective register.
        """

        control_state, output = qm.split_at(state, degree)
        control_state, output = qm.control(addition, control_state, output)
        return qm.concat(control_state, output)

    total_width = decision_width + output_width
    output_indices = tuple(range(decision_width, total_width))
    return lift_indices(
        total_width=total_width,
        indices=(*controls, *output_indices),
        transform=controlled,
    )


def _zero_reflection(*, width: int) -> qm.QKernel:
    """Construct the reflection about the all-zero decision state.

    Args:
        width (int): Positive decision-register width.

    Returns:
        qm.QKernel: Unary zero-state reflection.

    Raises:
        ValueError: If ``width`` is not positive.
    """

    if width <= 0:
        raise ValueError("GAS decision width must be positive")
    if width == 1:

        @qm.qkernel
        def single(
            state: qm.Q[qm.Bits[1]],  # type: ignore[valid-type]
        ) -> qm.Q[qm.Bits[1]]:  # type: ignore[valid-type]
            """Reflect one decision qubit about zero up to global phase.

            Args:
                state (qm.Q[qm.Bits[1]]): Owned decision qubit.

            Returns:
                qm.Q[qm.Bits[1]]: Reflected decision qubit.
            """

            return qm.z(state)

        return single

    control_width = width - 1

    @qm.qkernel
    def reflect(
        state: qm.Q[qm.Bits[width]],  # type: ignore[valid-type]
    ) -> qm.Q[qm.Bits[width]]:  # type: ignore[valid-type]
        """Reflect a multi-bit decision register about the zero state.

        Args:
            state (qm.Q[qm.Bits[width]]): Owned decision register.

        Returns:
            qm.Q[qm.Bits[width]]: Reflected decision register.
        """

        for index in range(width):
            state = qm.x(state, target=index)
        controls, target = qm.split_at(state, control_width)
        target = qm.h(target)
        controls, target = qm.control(flip, controls, target)
        target = qm.h(target)
        state = qm.concat(controls, target)
        for index in range(width):
            state = qm.x(state, target=index)
        return state

    return reflect


def _gas_preparation(
    *,
    model: BinaryModel[BinaryDomain],
    offset: int,
    output_width: int,
) -> qm.QKernel:
    """Construct the reversible quantum dictionary for one fixed model.

    Args:
        model (BinaryModel[BinaryDomain]): Integer binary polynomial encoded by
            the circuit.
        offset (int): Exact integer constant offset for the strict comparison.
        output_width (int): Two's-complement objective-register width.

    Returns:
        qm.QKernel: Unary preparation over decision and objective registers.

    Raises:
        ValueError: If a model term refers to an unknown variable.
    """

    decision_width = model.num_variables
    total_width = decision_width + output_width
    output_indices = tuple(range(decision_width, total_width))
    position = {variable: index for index, variable in enumerate(model.variables)}
    steps: list[qm.QKernel] = [
        _decision_superposition(
            total_width=total_width,
            decision_width=decision_width,
        ),
    ]
    if offset:
        steps.append(
            lift_indices(
                total_width=total_width,
                indices=output_indices,
                transform=add_constant(width=output_width, value=offset),
            )
        )
    for variables, coefficient in model.coefficients.items():
        try:
            controls = tuple(position[variable] for variable in variables)
        except KeyError as error:
            raise ValueError("GAS term refers to an unknown model variable") from error
        steps.append(
            _controlled_term_encoding(
                decision_width=decision_width,
                output_width=output_width,
                controls=controls,
                coefficient=coefficient,
            )
        )
    return compose_unary(width=total_width, steps=steps)


@qm.qkernel
def _gas_transform(
    preparation: qm.QKernel[qm.Q[qm.Bits[n]], qm.Q[qm.Bits[n]]],  # type: ignore[valid-type]
    inverse_preparation: qm.QKernel[qm.Q[qm.Bits[n]], qm.Q[qm.Bits[n]]],  # type: ignore[valid-type]
    reflection: qm.QKernel[qm.Q[qm.Bits[n]], qm.Q[qm.Bits[n]]],  # type: ignore[valid-type]
    state: qm.Q[qm.Bits[n]],  # type: ignore[valid-type]
    sign_index: qm.Const[qm.Int],  # type: ignore[valid-type]
    iterations: qm.Const[qm.Int],  # type: ignore[valid-type]
) -> qm.Q[qm.Bits[n]]:  # type: ignore[valid-type]
    """Apply one fixed-threshold Grover Adaptive Search transform.

    Args:
        preparation (qm.QKernel[qm.Q[qm.Bits[n]], qm.Q[qm.Bits[n]]]): Closed reversible
            objective preparation over the joint register.
        inverse_preparation (qm.QKernel[qm.Q[qm.Bits[n]], qm.Q[qm.Bits[n]]]): Exact
            inverse of ``preparation``.
        reflection (qm.QKernel[qm.Q[qm.Bits[n]], qm.Q[qm.Bits[n]]]): Closed lifted
            zero-state reflection over the same register.
        state (qm.Q[qm.Bits[n]]): Fresh owned joint register.
        sign_index (qm.Const[qm.Int]): Objective sign-bit position.
        iterations (qm.Const[qm.Int]): Nonnegative Grover-operator count.

    Returns:
        qm.Q[qm.Bits[n]]: Joint decision and objective state after amplification.

    Raises:
        ValueError: If a width or iteration count is invalid at specialization.
    """

    state = preparation(state)
    for _ in range(iterations):
        state = qm.z(state, target=sign_index)
        state = inverse_preparation(state)
        state = reflection(state)
        state = preparation(state)
    return state


def _gas_sample_program(
    *,
    model: BinaryModel[BinaryDomain],
    offset: int,
    iterations: int,
    output_width: int,
) -> Program:
    """Build one closed GAS sampling program.

    Args:
        model (BinaryModel[BinaryDomain]): Effective model encoded by the
            quantum dictionary.
        offset (int): Exact integer constant offset for the strict comparison.
        iterations (int): Nonnegative Grover-operator count.
        output_width (int): Objective-register width.

    Returns:
        Program: Specialized backend-neutral GAS sampling program.

    Raises:
        ValueError: If model or register widths are invalid.
    """

    decision_width = model.num_variables
    if decision_width <= 0:
        raise ValueError("GAS requires at least one model variable")
    total_width = decision_width + output_width
    preparation = _gas_preparation(
        model=model,
        offset=offset,
        output_width=output_width,
    )
    reflection = lift_slice(
        total_width=total_width,
        start=0,
        width=decision_width,
        transform=_zero_reflection(width=decision_width),
    )
    inverse_preparation = adjoint_unary(
        width=total_width,
        transform=preparation,
    )

    @qm.qkernel
    def entry() -> qm.Shot[qm.Bits[decision_width]]:  # type: ignore[valid-type]
        """Close the planned transforms at one compiler-visible call site.

        Returns:
            qm.Shot[qm.Bits[decision_width]]: Source-ordered decision bits.
        """

        state = _gas_transform(
            preparation,
            inverse_preparation,
            reflection,
            qm.qubits(total_width),
            total_width - 1,
            iterations,
        )
        decision, objective = qm.split_at(state, decision_width)
        result = qm.measure(decision)
        _ignored_objective = qm.measure(objective)
        return result

    return entry.specialize()
