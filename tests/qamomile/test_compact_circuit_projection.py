"""Compact native transport preserves public inspection and bridge rejection."""

import gc

import pytest

import qamomile as qm
from qamomile._native import compiler as native
from qamomile.circuit import lower_to_circuit

from .test_qiskit_flat_emission import SOURCE


class ProjectionView:
    """Override transport fields while retaining all other checked metadata."""

    def __init__(self, projection, **changes):
        self.projection = projection
        self.changes = changes

    def __getattr__(self, name):
        if name in self.changes:
            value = self.changes[name]
            if isinstance(value, Exception):
                raise value
            return value
        return getattr(self.projection, name)


def test_flat_transport_matches_generic_public_instructions(monkeypatch):
    """Scalar identities, phases and wires survive without generic field reads."""
    program = qm.build_source(SOURCE).specialize("state")
    inspect = native.inspect_static_circuit
    projection = inspect(program._native_program(), [], [])
    assert projection.flat_instructions is not None
    rows = projection.flat_instructions
    assert len(rows) == len(projection.instructions) == projection.operation_count
    for (opcode, wires, angle, destination), instruction in zip(
        rows, projection.instructions, strict=True
    ):
        assert (opcode, wires) == (instruction.opcode, instruction.qubits)
        assert not instruction.controls and not instruction.regions
        if angle is not None:
            assert instruction.parameters[0].kind == "scalar"
            assert instruction.parameters[0].index == angle
        assert destination is None
    monkeypatch.setattr(
        native,
        "inspect_static_circuit",
        lambda *args, **kwargs: ProjectionView(projection, flat_instructions=None),
    )
    ordinary = lower_to_circuit(program)
    monkeypatch.setattr(
        native,
        "inspect_static_circuit",
        lambda *args, **kwargs: ProjectionView(
            projection, instructions=AssertionError("generic instructions were read")
        ),
    )
    compact = lower_to_circuit(program)
    assert compact == ordinary
    rows[0][1].append(999)
    assert 999 not in projection.flat_instructions[0][1]
    assert projection.flat_instruction_signatures == sorted(
        {
            (opcode, len(wires), angle is not None, destination is not None)
            for opcode, wires, angle, destination in projection.flat_instructions
        }
    )


def test_native_flat_batches_are_bounded_independent_inspection_copies():
    """Batch ranges are checked before copying while full reflection stays exact."""
    program = qm.build_source("""import qamomile as qm
@qm.qkernel
def state(theta: qm.Param[qm.Real]) -> qm.Q[qm.Bits[1]]:
    q = qm.qubits(1)
    for _ in range(2050):
        q = qm.rz(q, theta)
    return q
""").specialize("state")
    projection = native.inspect_static_circuit(program._native_program(), [], [])
    assert projection.operation_count == 2050
    batches = [projection.flat_instruction_batch(offset) for offset in (0, 1024, 2048)]
    assert list(map(len, batches)) == [1024, 1024, 2]
    assert sum(batches, []) == projection.flat_instructions
    assert projection.flat_instruction_batch(2050, 1) == []
    batches[0][0][1].append(999)
    assert 999 not in projection.flat_instruction_batch(0, 1)[0][1]
    for offset, count in ((0, 0), (0, 1025), (2051, 1)):
        with pytest.raises(ValueError, match="Q4002.*batch range"):
            projection.flat_instruction_batch(offset, count)
    for offset, count in ((-1, 1), (0, -1), (2**128, 1), (0, 2**128)):
        with pytest.raises(OverflowError):
            projection.flat_instruction_batch(offset, count)


@pytest.mark.parametrize("route", ["direct", "materialized", "family", "shot"])
def test_flat_projection_outlives_source_and_dispatch_owners(route):
    """Transferred native circuits survive their producing handles and row edits."""
    from .test_circuit_family import _BOOLEAN_DISPATCH_SOURCE
    from .test_shot_execution import program as shot_program

    def produce():
        if route == "direct":
            program = qm.build_source(SOURCE).specialize("state")
            return native.inspect_static_circuit(program._native_program(), [], [])
        if route in ("materialized", "family"):
            program = qm.build_source(_BOOLEAN_DISPATCH_SOURCE).specialize("sample")
            if route == "materialized":
                return native.inspect_static_circuit_at(
                    program._native_program(), {"enabled": True}, [], []
                )
            family = native.inspect_static_circuit_family(
                program._native_program(), [], []
            )
            assert len(family.variants) == 2
            return family.variants[-1].circuit
        program = shot_program("independent")
        state = native.ShotExecutionHandle(program._native_program(), {}, 4, 7)
        request = state.next_request()
        assert request is not None
        return request.circuit

    projection = produce()
    gc.collect()
    rows = projection.flat_instructions
    assert rows and len(rows) == projection.operation_count
    assert projection.flat_instruction_batch(0) == rows
    assert all(isinstance(row[1], list) for row in rows)
    rows[0][1].append(999)
    assert 999 not in projection.flat_instruction_batch(0)[0][1]
    first = projection.instructions
    assert first
    first[0].qubits.append(999)
    assert 999 not in projection.instructions[0].qubits


@pytest.mark.parametrize("route", ["flat", "structured", "definition", "predicate"])
def test_scalar_children_outlive_native_producers_without_mutable_aliases(route):
    """Retained child views preserve all fields after their wrappers are dropped."""
    from types import SimpleNamespace

    from qamomile.circuit import ParameterValue, _native_scalar_values

    def produce():
        if route == "predicate":
            program = qm.build_source("""import qamomile as qm
@qm.qkernel
def sample(limit: qm.Param[qm.Int]) -> qm.Shot[qm.Bits[1]]:
    q = qm.qubits(1)
    if limit > 0:
        q = qm.x(q)
    return qm.measure(q)
""").specialize("sample")
            family = native.inspect_static_circuit_family(
                program._native_program(), [], []
            )
            return family.predicates[0].scalars, "limit"
        program = qm.build_source("""import qamomile as qm
@qm.qkernel
def turn(q: qm.Q[qm.Bits[1]], theta: qm.Param[qm.Real]) -> qm.Q[qm.Bits[1]]:
    return qm.rz(q, 2.0 * theta)
@qm.qkernel
def sample(theta: qm.Param[qm.Vector[qm.Real, 2]]) -> qm.Shot[qm.Bits[1]]:
    q = qm.qubits(1)
    q = turn(q, theta[1])
    return qm.measure(q)
""").specialize("sample")
        projection = native.inspect_static_circuit(
            program._native_program(),
            [] if route == "flat" else ["coherent_regions"],
            [],
        )
        assert projection.has_flat_instructions is (route == "flat")
        if route == "definition":
            definition = projection.instructions[0].parameters[0].definition
            assert definition is not None
            return definition.scalars, "theta"
        return projection.scalars, "theta"

    nodes, name = produce()
    gc.collect()
    assert nodes and any(
        node.kind == "parameter" and node.name == name for node in nodes
    )
    decoded = _native_scalar_values(SimpleNamespace(scalars=nodes))
    assert ParameterValue(name, () if route == "predicate" else (1,)) in decoded
    for node in nodes:
        assert type(node.scalar_type) is str
        if node.kind == "apply":
            expected = node.operands
            external = node.operands
            external.append(999)
            assert node.operands == expected
        elif node.kind == "parameter":
            expected_path = [(p.kind, p.index, p.field) for p in node.path]
            external = node.path
            external.clear()
            assert node.name == name
            assert [(p.kind, p.index, p.field) for p in node.path] == expected_path
        with pytest.raises((AttributeError, TypeError)):
            setattr(node, "kind", "int")
    with pytest.raises(TypeError):
        native.CircuitScalar()


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [("x", [-1], None, None)],
        [("x", [0], -1, None)],
        [("x", [0], True, None)],
        [("x", [0], 0, 0)],
        [("measure", [0], None, 999)],
    ],
)
def test_compact_transport_rejects_corrupt_rows(monkeypatch, rows):
    """Malformed compact metadata never escapes as a public circuit."""
    program = qm.build_source("""import qamomile as qm
@qm.qkernel
def sample() -> qm.Shot[qm.Bits[1]]:
    return qm.measure(qm.qubits(1))
""").specialize("sample")
    projection = native.inspect_static_circuit(program._native_program(), [], [])
    monkeypatch.setattr(
        native,
        "inspect_static_circuit",
        lambda *args, **kwargs: ProjectionView(projection, flat_instructions=rows),
    )
    with pytest.raises(TypeError, match="native circuit projection violates"):
        lower_to_circuit(program)


def test_structured_projection_keeps_generic_transport():
    """Measured control flow is never encoded as a flat instruction sequence."""
    program = qm.build_source("""import qamomile as qm
@qm.qkernel
def sample() -> qm.Shot[qm.Bits[1]]:
    q = qm.h(qm.qubits(1))
    bit, q = qm.measure_reset(q)
    if bool(bit[0]):
        q = qm.x(q)
    return qm.measure(q)
""").specialize("sample")
    projection = native.inspect_static_circuit(program._native_program(), [], [])
    assert projection.flat_instructions is None
    assert projection.flat_instruction_signatures is None
    with pytest.raises(ValueError, match="Q4002.*no flat"):
        projection.flat_instruction_batch(0)
    assert any(instruction.regions for instruction in projection.instructions)


def test_sdk_emits_without_materializing_the_public_instruction_facade(monkeypatch):
    """SDK transport consumes checked rows while inspection remains ordinary data."""
    import pickle
    from dataclasses import replace

    import qamomile.circuit as circuit_module
    from qamomile.circuit import CircuitBlock, CircuitInstruction
    from qamomile.qiskit import _emission as emission

    program = qm.build_source(SOURCE).specialize("state")
    logical = lower_to_circuit(program)

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "public instructions were materialized during SDK emission"
        )

    with monkeypatch.context() as patch:
        patch.setattr(circuit_module, "_native_flat_instructions", forbidden)
        assert emission.emit_circuit(logical).num_qubits == 3
    body = logical.body
    assert body.instructions is body.instructions
    ordinary = CircuitBlock(body.instructions)
    assert body == ordinary and ordinary == body
    assert hash(body) == hash(ordinary)
    assert repr(body) == repr(ordinary)
    assert pickle.loads(pickle.dumps(body)) == ordinary
    changed = replace(body, instructions=(CircuitInstruction("x", (0,)),))
    replaced = replace(logical, body=changed)
    assert circuit_module._native_flat_transport(replaced) is None
    assert emission.emit_circuit(replaced).count_ops() == {"x": 1}


def test_changed_dimensions_retain_sdk_operand_validation():
    """A native-backed body cannot bypass validation after a public replacement."""
    from dataclasses import replace

    from qiskit.circuit.exceptions import CircuitError

    from qamomile.qiskit import _emission as emission

    logical = lower_to_circuit(qm.build_source(SOURCE).specialize("state"))
    with pytest.raises(CircuitError):
        emission.emit_circuit(replace(logical, width=1))
