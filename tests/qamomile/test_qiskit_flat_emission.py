"""Flat SDK append preserves phase, symbolic parameters and operand checks."""

from dataclasses import replace

import numpy as np
import pytest
from qiskit.circuit.exceptions import CircuitError
from qiskit.quantum_info import Operator

import qamomile as qm
from qamomile._native import compiler as native
from qamomile.circuit import (
    CircuitBlock,
    CircuitInstruction,
    ParameterValue,
    lower_to_circuit,
)
from qamomile.compilation import OptimizationPipeline
from qamomile.qiskit import Qiskit, _emission as emission

SOURCE = """import qamomile as qm
@qm.qkernel
def state(angles: qm.Param[qm.Vector[qm.Real, 2]]) -> qm.Q[qm.Bits[3]]:
    q = qm.qubits(3)
    q = qm.h(q, target=0)
    q = qm.x(q, target=1)
    q = qm.y(q, target=2)
    q = qm.z(q, target=0)
    q = qm.s(q, target=0)
    q = qm.h(q, target=0)
    q = qm.sdg(q, target=0)
    q = qm.t(q, target=1)
    q = qm.h(q, target=1)
    q = qm.tdg(q, target=1)
    q = qm.rx(q, angles[0], target=2)
    q = qm.ry(q, angles[1], target=1)
    q = qm.rz(q, angles[0] + angles[1], target=0)
    q = qm.p(q, 0.41, target=2)
    q = qm.cx(q, control=0, target=2)
    q = qm.cz(q, control=2, target=1)
    q = qm.cp(q, angles[0] - 0.2, control=1, target=0)
    q = qm.rzz(q, angles[1], left=0, right=2)
    q = qm.ccx(q, control1=0, control2=1, target=2)
    q = qm.swap(q, left=0, right=1)
    q = qm.global_phase(q, 0.73 + angles[1])
    return q
"""


@pytest.mark.parametrize("rows", [None, (), []])
def test_native_batch_shape_errors_fail_before_sdk_insertion(monkeypatch, rows):
    """Direct batch iteration retains container and length admission checks."""
    program = qm.build_source(SOURCE).specialize("state")
    logical = lower_to_circuit(program)
    monkeypatch.setattr(
        native.CircuitProjection, "flat_instruction_batch", lambda *args, **kwargs: rows
    )
    with pytest.raises(TypeError, match="native flat circuit batch violates"):
        emission.emit_circuit(logical)


def test_native_streaming_preserves_phase_and_sdk_parameters_across_batches(
    monkeypatch,
):
    """SDK emission never requests the full rows and validates each scalar once."""
    from qiskit.circuit import Gate

    program = qm.build_source("""import qamomile as qm
@qm.qkernel
def state(theta: qm.Param[qm.Real]) -> qm.Q[qm.Bits[1]]:
    q = qm.qubits(1)
    for _ in range(1024):
        q = qm.rz(q, theta)
    q = qm.global_phase(q, theta)
    for _ in range(1025):
        q = qm.rz(q, theta)
    return qm.global_phase(q, theta)
""").specialize("state")
    logical = lower_to_circuit(program)
    batches, validations = [], []
    batch = native.CircuitProjection.flat_instruction_batch
    validate = Gate.validate_parameter

    def forbidden(self):
        raise AssertionError("SDK emission materialized complete native rows")

    def sliced(self, offset, count=1024):
        rows = batch(self, offset, count)
        batches.append((offset, len(rows)))
        return rows

    def checked(self, value):
        validations.append(value)
        return validate(self, value)

    with monkeypatch.context() as patch:
        patch.setattr(
            native.CircuitProjection, "flat_instructions", property(forbidden)
        )
        patch.setattr(native.CircuitProjection, "flat_instruction_batch", sliced)
        patch.setattr(Gate, "validate_parameter", checked)
        streamed = emission.emit_circuit(logical)
    assert batches == [(0, 1024), (1024, 1024), (2048, 3)]
    assert len(validations) == 1
    with monkeypatch.context() as patch:
        patch.setattr(emission, "_native_flat_transport", lambda _: None)
        ordinary = emission.emit_circuit(logical)
    for value in (-0.37, 0.29):
        actual = streamed.assign_parameters([value])
        expected = ordinary.assign_parameters([value])
        np.testing.assert_allclose(
            Operator(actual).data, Operator(expected).data, atol=1e-12
        )


@pytest.mark.parametrize(
    "capability", ["flat_instruction_batch", "flat_instruction_signatures"]
)
def test_native_streaming_requires_current_capabilities(monkeypatch, capability):
    """An older native projection cannot silently enter a legacy SDK path."""
    logical = lower_to_circuit(qm.build_source(SOURCE).specialize("state"))
    monkeypatch.setattr(native.CircuitProjection, capability, None)
    with pytest.raises(TypeError, match="native flat circuit streaming"):
        emission.emit_circuit(logical)


def test_native_streaming_rejects_an_sdk_invalid_scalar(monkeypatch):
    """First-use memoization still requires SDK admission before any insertion."""
    logical = lower_to_circuit(qm.build_source(SOURCE).specialize("state"))
    monkeypatch.setattr(emission, "_emit_value", lambda *args: "invalid-angle")
    with pytest.raises(CircuitError, match="Invalid param type"):
        emission.emit_circuit(logical)


def test_flat_append_matches_general_emission_on_arbitrary_input_and_phase(monkeypatch):
    """Every standard gate and affine unbound angle retains the full matrix."""
    program = qm.build_source(SOURCE).specialize("state")
    logical = lower_to_circuit(program)
    assert emission._flat_gate_specs(logical) is not None
    calls = []
    original = emission._emit_block

    def emit(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(emission, "_emit_block", emit)
    fast = emission.emit_circuit(logical)
    assert calls == []
    monkeypatch.setattr(emission, "_native_flat_transport", lambda _: None)
    monkeypatch.setattr(emission, "_flat_gate_specs", lambda _: None)
    general = emission.emit_circuit(logical)
    assert calls == [True]
    assert fast.count_ops() == general.count_ops()
    assert set(fast.parameters) == set(general.parameters)
    for angles in ((0.0, 0.0), (0.23, -0.91), (2.1, 3.0)):
        bindings = dict(zip(fast.parameters, angles, strict=True))
        np.testing.assert_allclose(
            Operator(fast.assign_parameters(bindings)).data,
            Operator(general.assign_parameters(bindings)).data,
            atol=1e-13,
            rtol=0,
        )


def test_flat_measure_reset_preserves_classical_bit_order():
    """The ordinary compiled artifact executes the same asymmetric output bits."""
    from qamomile.qiskit import Aer

    program = qm.build_source("""import qamomile as qm
@qm.qkernel
def sample() -> qm.Shot[qm.Bits[3]]:
    q = qm.qubits(3)
    q = qm.x(q, target=0)
    q = qm.x(q, target=2)
    low, high = qm.split_at(q, 2)
    high = qm.reset(high)
    q = qm.concat(low, high)
    return qm.measure(q)
""").specialize("sample")
    logical = lower_to_circuit(program)
    assert emission._flat_gate_specs(logical) is not None
    artifact = qm.compile(program, to=Qiskit(), optimizer=OptimizationPipeline())
    assert qm.execute(artifact, on=Aer(), shots=8).counts == {(1, 0, 0): 8}


def test_bulk_insertion_keeps_sdk_parameter_validation():
    """A fixed-arity hand-built gate cannot insert a non-angle SDK parameter."""
    program = qm.build_source(SOURCE).specialize("state")
    logical = replace(
        lower_to_circuit(program),
        body=CircuitBlock(
            (CircuitInstruction("h", (0,)), CircuitInstruction("rx", (0,), (None,)))
        ),
    )
    assert emission._flat_gate_specs(logical) is not None
    with pytest.raises(CircuitError, match="Invalid param type"):
        emission.emit_circuit(logical)


def test_native_scalar_reuse_preserves_phase_persistence_and_emission_isolation(
    monkeypatch,
):
    """Repeated angle/phase uses remain independently bindable and portable."""
    import io

    from qiskit import qpy

    program = qm.build_source("""import qamomile as qm
@qm.qkernel
def state(theta: qm.Param[qm.Real]) -> qm.Q[qm.Bits[1]]:
    angle = theta * 2.0
    q = qm.h(qm.qubits(1))
    q = qm.rz(q, angle)
    q = qm.global_phase(q, angle)
    q = qm.rz(q, angle)
    q = qm.global_phase(q, angle)
    q = qm.rz(q, angle)
    return qm.global_phase(q, angle)
""").specialize("state")
    logical = lower_to_circuit(program)
    projection, scalars = emission._native_flat_transport(logical)
    rows = projection.flat_instructions
    angle_ids = [angle for _, _, angle, _ in rows if angle is not None]
    assert len(angle_ids) == 6
    assert len(set(angle_ids)) == 1
    repeated = scalars[angle_ids[0]]
    original = emission._emit_value
    uses = []

    def resolve(value, bindings):
        if value is repeated:
            uses.append(True)
        return original(value, bindings)

    monkeypatch.setattr(emission, "_emit_value", resolve)
    fast = emission.emit_circuit(logical)
    other = emission.emit_circuit(logical)
    assert len(uses) == 2  # One resolution in each independent emission.
    monkeypatch.setattr(emission, "_native_flat_transport", lambda _: None)
    monkeypatch.setattr(emission, "_flat_gate_specs", lambda _: None)
    general = emission.emit_circuit(logical)
    assert fast.global_phase == general.global_phase
    assert fast.parameters == other.parameters == general.parameters
    stream = io.BytesIO()
    qpy.dump(fast, stream)
    stream.seek(0)
    restored = qpy.load(stream)[0]
    for index, theta in enumerate((-0.7, 0.0, 1.2)):
        bindings = {next(iter(fast.parameters)): theta}
        # Binding another circuit in place cannot alter the retained template.
        if index == 0:
            other.assign_parameters(bindings, inplace=True)
        assert fast.num_parameters == restored.num_parameters == 1
        expected = Operator(general.assign_parameters(bindings)).data
        for circuit in (fast, restored):
            np.testing.assert_allclose(
                Operator(circuit.assign_parameters(bindings)).data,
                expected,
                atol=1e-13,
                rtol=0,
            )


def test_batched_parameter_uses_cross_flushes_without_losing_instructions(monkeypatch):
    """Long flat bodies retain repeated parameters around phase writes and tails."""
    program = qm.build_source(SOURCE).specialize("state")
    logical = replace(
        lower_to_circuit(program),
        body=CircuitBlock(
            (
                CircuitInstruction("h", (0,)),
                *(
                    CircuitInstruction("rz", (0,), (ParameterValue("angles", (0,)),))
                    for _ in range(1030)
                ),
                CircuitInstruction(
                    "global_phase", (), (ParameterValue("angles", (1,)),)
                ),
                CircuitInstruction("x", (1,)),
                CircuitInstruction("rz", (0,), (ParameterValue("angles", (0,)),)),
            )
        ),
    )
    fast = emission.emit_circuit(logical)
    monkeypatch.setattr(emission, "_native_flat_transport", lambda _: None)
    monkeypatch.setattr(emission, "_flat_gate_specs", lambda _: None)
    general = emission.emit_circuit(logical)
    assert fast.count_ops() == general.count_ops()
    assert fast.count_ops()["rz"] == 1031
    assert fast.num_parameters == general.num_parameters == 2
    for values in ((0.00023, -0.71), (0.8, 0.2)):
        bindings = dict(zip(fast.parameters, values, strict=True))
        np.testing.assert_allclose(
            Operator(fast.assign_parameters(bindings)).data,
            Operator(general.assign_parameters(bindings)).data,
            atol=1e-13,
            rtol=0,
        )


@pytest.mark.parametrize(
    "instruction",
    [
        CircuitInstruction("cx", (0, 0)),
        CircuitInstruction("x", (3,)),
        CircuitInstruction("measure", (0,), (0,)),
    ],
)
def test_hand_built_invalid_operands_keep_sdk_validation(instruction):
    """Fast append cannot skip duplicate, missing-classical or range checks."""
    program = qm.build_source(SOURCE).specialize("state")
    logical = lower_to_circuit(program)
    malformed = replace(logical, body=CircuitBlock((instruction,)))
    assert emission._flat_gate_specs(malformed) is None
    with pytest.raises(CircuitError):
        emission.emit_circuit(malformed)


def test_structured_control_retains_the_scoped_sdk_emitter(monkeypatch):
    """A measured branch never appends outside its SDK builder scope."""
    source = """import qamomile as qm
@qm.qkernel
def sample() -> qm.Shot[qm.Bits[1]]:
    q = qm.h(qm.qubits(1))
    measured, q = qm.measure_reset(q)
    if bool(measured[0]):
        q = qm.x(q)
    return qm.measure(q)
"""
    program = qm.build_source(source).specialize("sample")
    logical = lower_to_circuit(program)
    assert emission._flat_gate_specs(logical) is None
    calls = []
    original = emission._emit_block

    def emit(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(emission, "_emit_block", emit)
    circuit = emission.emit_circuit(logical)
    assert calls
    assert circuit.count_ops().get("if_else", 0) == 1
