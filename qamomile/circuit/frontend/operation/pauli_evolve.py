"""Pauli evolution operation for applying exp(-i * gamma * H).

This module provides the `pauli_evolve()` function for applying the
time evolution operator of a Pauli Hamiltonian to a quantum state.
"""

from __future__ import annotations

from typing import cast, overload

from qamomile.circuit.frontend.handle import Float, Observable, Qubit, Vector
from qamomile.circuit.frontend.handle.array import VectorView
from qamomile.circuit.frontend.tracer import get_current_tracer
from qamomile.circuit.ir.operation.pauli_evolve import PauliEvolveOp


@overload
def pauli_evolve(
    q: VectorView[Qubit],
    hamiltonian: Observable,
    gamma: Float,
) -> VectorView[Qubit]: ...


@overload
def pauli_evolve(
    q: Vector[Qubit],
    hamiltonian: Observable,
    gamma: Float,
) -> Vector[Qubit]: ...


def pauli_evolve(
    q: Vector[Qubit],
    hamiltonian: Observable,
    gamma: Float,
) -> Vector[Qubit]:
    """Apply exp(-i * gamma * H) to a qubit register.

    Implements Hamiltonian time evolution using the Pauli gadget technique.
    The actual Hamiltonian is provided via bindings at transpile time.

    Each engine can use native implementations:
    - Qiskit: PauliEvolutionGate
    - QuriParts: PauliRotation gates
    - HUGR: native ZZPhase for uncontrolled two-qubit terms
    - Others: fallback decomposition (basis change + CNOT ladder + RZ)

    Args:
        q (Vector[Qubit] | VectorView[Qubit]): The quantum register to
            evolve. It may have more qubits than the Hamiltonian acts on:
            each Pauli term addresses register elements positionally
            (``PauliOperator.index`` ``i`` acts on ``q[i]``), and qubits
            beyond ``hamiltonian.num_qubits`` evolve under the identity.
        hamiltonian (Observable): Observable parameter referencing the
            Hamiltonian. The actual ``qamomile.observable.Hamiltonian`` is
            provided via bindings. A Hamiltonian acting on more qubits
            than ``q`` provides fails with ``EmitError`` at transpile
            time.
        gamma (Float): Evolution time / variational parameter.

    Returns:
        Vector[Qubit]: The evolved qubit register.

    Example:
        ```python
        import qamomile.circuit as qmc
        import qamomile.observable as qm_o

        H = 0.5 * qm_o.X(0) * qm_o.Z(1) + qm_o.Z(0)

        @qmc.qkernel
        def cost_layer(
            q: qmc.Vector[qmc.Qubit],
            H: qmc.Observable,
            gamma: qmc.Float,
        ) -> qmc.Vector[qmc.Qubit]:
            q = qmc.pauli_evolve(q, H, gamma)
            return q

        transpiler = QiskitTranspiler()
        exe = transpiler.transpile(cost_layer, bindings={"H": H, "gamma": 0.5})
        ```
    """
    # Slice-view input takes the ownership-transfer path so the
    # caller can still slice-assign the result back to the parent
    # under strict-return.  Other paths fall through to the plain
    # consume below.
    input_is_view = isinstance(q, VectorView)
    if input_is_view:
        view_parent = q._slice_parent  # type: ignore[attr-defined]
        view_start = q._slice_start  # type: ignore[attr-defined]
        view_step = q._slice_step  # type: ignore[attr-defined]
        view_length = q._shape[0]

    qubits_value = q.value

    # Bump the SSA version of the input array.  ``next_version`` preserves
    # ``logical_id``, ``shape``, and ``slice_of`` / ``slice_start`` /
    # ``slice_step`` so the result is recognised as the same logical
    # register across the IR (resource allocation, inline-pass remapping
    # for nested @qkernel calls, visualization).  Creating a fresh
    # ArrayValue here would mint a new logical_id and drop the caller-side
    # qubit identity (breaks measurement after nested @qkernel — issue
    # #354), and would also lose the slice chain (breaks ``expval`` on the
    # result of ``pauli_evolve(q[1::2], H, gamma)``, which must walk back
    # to the root parent's physical qubits).
    result_array = qubits_value.next_version()

    op = PauliEvolveOp(
        operands=[qubits_value, hamiltonian.value, gamma.value],
        results=[result_array],
    )

    tracer = get_current_tracer()
    tracer.add_operation(op)

    if input_is_view:
        # Build the new VectorView around the bumped ArrayValue, then
        # hand the parent's bulk-borrow over from the old view to the
        # new one.  ``_transfer_borrow_to`` flips ``q._consumed`` and
        # populates ``new_view._slice_covered_indices`` from ``q`` so
        # the strict-return slice assignment can verify ownership.
        new_view = VectorView._wrap_unregistered(
            parent=view_parent,
            sliced_av=result_array,
            length=view_length,
            start_uint=view_start,
            step_uint=view_step,
        )
        q._transfer_borrow_to(new_view, "pauli_evolve")  # type: ignore[attr-defined]
        return cast(Vector[Qubit], new_view)

    consumed = q.consume("pauli_evolve")
    result_vector = cast(
        Vector[Qubit],
        Vector._create_from_value(value=result_array, shape=consumed._shape),
    )
    return result_vector
