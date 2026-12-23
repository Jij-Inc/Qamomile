"""Reusable functions and types for building and composing quantum circuits."""

from importlib import import_module as _import_module
from typing import TYPE_CHECKING

from .arithmetic import (
    add_constant,
    add_modulo,
    add_register_modulo,
    add_registers,
    compare_unsigned,
    divide_constant_modulo,
    divide_modulo_constant,
    gf2_multiply_add,
    has_duplicates_sorted,
    less_than_registers,
    modular_decrement,
    modular_increment,
    multiply_add,
    multiply_constant_modulo,
    multiply_modulo_constant,
    subtract_constant,
    subtract_modulo,
    subtract_register_modulo,
    subtract_registers,
)
from .block_encoding import BlockEncoding, pad_block_encoding, projected_block_encoding
from .boolean import boolean_isometry
from .fourier import approximate_qft, inverse_qft, qft
from .grover import grover_search
from .lcu import lcu_block_encoding
from .lookup import sparse_matrix_lookup, xor_lookup
from .pauli import pauli_block_encoding
from .periodic_shift import (
    periodic_shift_block_encoding,
    periodic_shift_block_encoding_from_matrix,
)
from .phase_estimation import phase_estimation, windowed_phase_estimation
from .product_formula import suzuki_trotter
from .qdrift import qdrift
from .qsvt import (
    CertifiedQSVTPolynomial,
    CertifiedReciprocalSVT,
    QSVTPhases,
    QSVTSuccess,
    qsvt,
    qsvt_application,
    qsvt_from_phases,
    reciprocal_svt,
)
from .qsvt_eigenstate_filter import (
    qsvt_filter_probe,
    qsvt_filter_projector,
)
from .qubits import on_qubits
from .shor import (
    ekera_hastad_factoring,
    ekera_hastad_factoring_state,
    modular_multi_exponentiation,
    product_tree_multi_exponentiation,
    regev_factoring,
    regev_factoring_state,
    shor_order_finding,
    shor_order_finding_state,
)
from .signals import (
    Region,
    Response,
    Signal,
    SuccessEstimate,
    amplify,
    estimate_success,
    interfere,
    response,
    sample,
    select,
    sequence,
    turn,
)
from .sparse_access_block_encoding import sparse_access_block_encoding
from .state_preparation import (
    AmplitudeAngles,
    amplitude_angles,
    amplitude_encoding,
    amplitude_encoding_from_angles,
)
from .state_preparation_block_encoding import state_preparation_block_encoding
from .uniformly_controlled import (
    uniformly_controlled_ry,
    uniformly_controlled_ry_from_angles,
)
from .variational import (
    cx_entangling_layer,
    cz_entangling_layer,
    fermionic_mixer,
    fqaoa_layers,
    fqaoa_state,
    givens_rotation,
    givens_rotations,
    hopping_gate,
    initial_occupations,
    ising_cost,
    phase_gadget,
    qaoa_layers,
    qaoa_state,
    rx_layer,
    ry_layer,
    rz_layer,
    uniform_superposition,
    x_mixer,
)

if TYPE_CHECKING:
    from qamomile.optimization.qsvt_eigenstate_filter import (
        synthesize_sign_filter as synthesize_sign_filter,
    )

    from .grover import grover_iteration_count as grover_iteration_count
    from .qsvt import synthesize_qsvt_polynomial as synthesize_qsvt_polynomial
    from .signals import inspect_schedule as inspect_schedule
    from .uniformly_controlled import (
        uniformly_controlled_angles as uniformly_controlled_angles,
    )

_LEGACY_HELPERS = {
    "uniformly_controlled_angles": "qamomile.stdlib.uniformly_controlled",
    "synthesize_sign_filter": "qamomile.optimization.qsvt_eigenstate_filter",
    "grover_iteration_count": "qamomile.stdlib.grover",
    "inspect_schedule": "qamomile.stdlib.signals",
    "synthesize_qsvt_polynomial": "qamomile.stdlib.qsvt",
}


def __getattr__(name: str) -> object:
    """Resolve an explicit import of a former stdlib export.

    Args:
        name (str): Requested attribute name.

    Returns:
        object: The helper from its public module.

    Raises:
        AttributeError: If the name is unknown.
    """
    module = _LEGACY_HELPERS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(_import_module(module), name)


__all__ = [
    "on_qubits",
    "approximate_qft",
    "Region",
    "SuccessEstimate",
    "amplify",
    "estimate_success",
    "sample",
    "Response",
    "interfere",
    "response",
    "sequence",
    "Signal",
    "select",
    "turn",
    "BlockEncoding",
    "pad_block_encoding",
    "sparse_access_block_encoding",
    "AmplitudeAngles",
    "add_constant",
    "add_modulo",
    "add_register_modulo",
    "add_registers",
    "amplitude_encoding",
    "amplitude_angles",
    "amplitude_encoding_from_angles",
    "boolean_isometry",
    "compare_unsigned",
    "divide_modulo_constant",
    "divide_constant_modulo",
    "ekera_hastad_factoring",
    "ekera_hastad_factoring_state",
    "modular_multi_exponentiation",
    "product_tree_multi_exponentiation",
    "regev_factoring",
    "regev_factoring_state",
    "cx_entangling_layer",
    "cz_entangling_layer",
    "fermionic_mixer",
    "fqaoa_layers",
    "fqaoa_state",
    "gf2_multiply_add",
    "has_duplicates_sorted",
    "givens_rotation",
    "givens_rotations",
    "grover_search",
    "hopping_gate",
    "initial_occupations",
    "inverse_qft",
    "ising_cost",
    "lcu_block_encoding",
    "less_than_registers",
    "modular_decrement",
    "modular_increment",
    "multiply_add",
    "multiply_modulo_constant",
    "multiply_constant_modulo",
    "pauli_block_encoding",
    "periodic_shift_block_encoding",
    "periodic_shift_block_encoding_from_matrix",
    "phase_estimation",
    "phase_gadget",
    "projected_block_encoding",
    "CertifiedReciprocalSVT",
    "CertifiedQSVTPolynomial",
    "QSVTPhases",
    "QSVTSuccess",
    "qft",
    "qaoa_layers",
    "qaoa_state",
    "qsvt",
    "qsvt_application",
    "qsvt_from_phases",
    "qsvt_filter_probe",
    "qsvt_filter_projector",
    "reciprocal_svt",
    "shor_order_finding",
    "shor_order_finding_state",
    "sparse_matrix_lookup",
    "state_preparation_block_encoding",
    "subtract_constant",
    "subtract_modulo",
    "subtract_register_modulo",
    "subtract_registers",
    "suzuki_trotter",
    "qdrift",
    "rx_layer",
    "ry_layer",
    "rz_layer",
    "uniformly_controlled_ry",
    "uniformly_controlled_ry_from_angles",
    "uniform_superposition",
    "windowed_phase_estimation",
    "x_mixer",
    "xor_lookup",
]
