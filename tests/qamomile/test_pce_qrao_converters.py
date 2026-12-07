"""End-to-end tests for compressed observable-based optimization."""

import math

import numpy as np
import ommx.v1
import pytest

import qamomile as qm
from qamomile.optimization import (
    BinaryModel,
    DecodedSample,
    DecodedSamples,
    PCEConverter,
    QRACVariant,
    QRAOConverter,
)


@pytest.mark.parametrize("converter_type", [PCEConverter, QRAOConverter])
def test_compressed_default_program_reads_sparse_variable_observables(converter_type):
    """The state and the decode mapping agree even when two variables share a qubit."""

    model = BinaryModel.from_hubo({(3,): 1.0, (20,): -2.0})
    if converter_type is PCEConverter:
        conv = PCEConverter(model, correlator_order=1)
    else:
        conv = QRAOConverter(model)
    assert conv.num_qubits == 1
    assert tuple(conv.observable_by_variable) == (3, 20)
    program = conv.program(layers=1)
    # The initial H state followed by RY(pi/2), RZ(0) prepares |1>.
    angles = {"thetas": (math.pi / 2, 0.0)}
    assert qm.expectation(
        program, qm.Z(0), on=qm.Reference(), parameters=angles, shots=32, seed=7
    ).value == pytest.approx(-1.0)
    measured = [
        qm.expectation(
            program, op, on=qm.Reference(), parameters=angles, shots=32, seed=i + 1
        ).value
        for i, op in enumerate(conv.observables)
    ]
    decoded = conv.decode(measured)
    expected = {var: int(val < 0) for var, val in zip((3, 20), measured, strict=True)}
    assert isinstance(decoded, DecodedSamples)
    assert decoded.vartype == model.vartype
    assert decoded.samples == (
        DecodedSample(tuple(expected.items()), model.energy(expected), 1),
    )


@pytest.mark.parametrize("converter_type", [PCEConverter, QRAOConverter])
def test_two_layer_program_uses_separate_angles(converter_type):
    """The second layer starts after the first layer's Y and Z angles."""
    converter = converter_type(BinaryModel.from_ising({(0, 1): 1.0}))
    program = converter.program(layers=2)
    # The first layer leaves both qubits at 1. The second flips only qubit 0.
    thetas = (math.pi / 2, -math.pi / 2, 0.0, 0.0, math.pi, 0.0, 0.0, 0.0)
    observable = qm.Z(0) - qm.Z(1)
    result = qm.expectation(
        program,
        observable,
        on=qm.Reference(),
        parameters={"thetas": thetas},
        shots=32,
        seed=5,
    )
    assert result.value == pytest.approx(2.0)
    with pytest.raises(qm.ExecutionError, match="thetas"):
        qm.expectation(
            program,
            observable,
            on=qm.Reference(),
            parameters={"thetas": thetas[:-1]},
            shots=32,
            seed=5,
        )


@pytest.mark.parametrize("converter_type", [PCEConverter, QRAOConverter])
def test_program_requires_a_positive_integer_layer_count(converter_type):
    """Boolean and zero layer counts are rejected when constructing a program."""
    converter = converter_type(BinaryModel.from_ising({(0, 1): 1.0}))
    with pytest.raises(TypeError):
        converter.program(layers=True)
    with pytest.raises(ValueError):
        converter.program(layers=0)


@pytest.mark.parametrize("variant", list(QRACVariant))
def test_qrao_variants_round_an_ordered_expectation_vector(variant):
    """Each geometry returns one candidate and retains original spin IDs."""

    model = BinaryModel.from_ising({(3,): 1.0, (8,): -2.0, (42,): 0.5})
    conv = QRAOConverter(model, variant=variant)
    assert conv.variant is variant
    assert conv.hamiltonian.num_qubits == conv.num_qubits
    assert tuple(conv.observable_by_variable.values()) == conv.observables
    decoded = conv.decode((0.0, -0.2, 1.0))
    assert decoded.samples == (DecodedSample(((3, 1), (8, -1), (42, 1)), 3.5, 1),)


def test_pce_accepts_numpy_coordinates_from_the_classical_optimizer():
    """The output of tanh can be passed directly to the continuous loss."""

    model = BinaryModel.from_ising({(3,): 1.0, (8,): -2.0})
    conv = PCEConverter(model, correlator_order=1)
    values = np.array([0.3, -0.7], dtype=np.float32)
    relaxed = np.tanh(2 * values)
    assert conv.relaxed_cost(relaxed) == pytest.approx(relaxed[0] - 2 * relaxed[1])
    assert conv.decode(values).lowest.values == {3: 1, 8: -1}
    with pytest.raises(ValueError, match="one-dimensional"):
        conv.decode(values.reshape(1, 2))


@pytest.mark.parametrize("converter_type", [PCEConverter, QRAOConverter])
def test_ommx_binary_powers_are_checked_in_the_normalized_model(converter_type):
    """A cubic power of one binary variable represents a linear objective."""

    x = ommx.v1.DecisionVariable.binary(9)
    instance = ommx.v1.Instance.from_components(
        decision_variables=[x],
        objective=x * x * x,
        constraints=[],
        sense=ommx.v1.Instance.MINIMIZE,
    )
    conv = converter_type(instance)
    assert conv.model.order == 1
    assert conv.decode((-1.0,)).get(0).objective == 1.0
