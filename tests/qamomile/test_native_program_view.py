"""Verified native sources/preparations project Python IR on observation."""

import pickle
from dataclasses import FrozenInstanceError, replace

import pytest

import qamomile as qm
from qamomile._native import compiler as native
from qamomile.compilation import OptimizationContext, OptimizationPipeline

SOURCE = """import qamomile as qm
@qm.qkernel
def sample() -> qm.Shot[qm.Bits[1]]:
    q = qm.qubits(1)
    q = qm.x(q)
    q = qm.x(q)
    return qm.measure(q)
"""


def _prepared():
    """Return a checked native-selected preparation of a tiny source."""
    program = qm.build_source(SOURCE).specialize("sample")
    return OptimizationPipeline.multilevel(family=False)._prepare(
        program, OptimizationContext(qm.Reference().fingerprint, frozenset())
    )


def test_native_preparation_does_not_decode_until_reflection(monkeypatch):
    """Emission/export keep native authority; reflected fields share one decoder."""
    import qamomile.serialization as serialization

    original = serialization._decode_owned_program
    calls = []

    def decode(owner):
        calls.append(owner)
        return original(owner)

    monkeypatch.setattr(serialization, "_decode_owned_program", decode)
    program = _prepared()
    owner = program._native_program()
    payload = program.to_bytes()
    assert program.canonical_digest == native.inspect_program(owner).package_digest
    assert calls == []
    expected = qm.Program.from_bytes(payload)
    assert program.functions == expected.functions
    assert program.constants == expected.constants
    assert program.const_bindings == expected.const_bindings
    assert calls == [owner, expected._native_program()]
    assert program == expected and expected == program
    assert hash(program) == hash(expected)
    assert program.entry == expected.entry


def test_native_view_replacement_and_persistence_are_ordinary_program_values():
    """Replacing IR fields verifies a new owner; process owners never persist."""
    program = _prepared()
    restored = pickle.loads(pickle.dumps(program))
    assert restored == program
    assert restored.to_bytes() == program.to_bytes()
    replaced = replace(program, module_name="replacement")
    assert replaced.module_name == "replacement"
    assert replaced._native_program() is not program._native_program()
    assert replaced.canonical_digest != program.canonical_digest
    for name, value in [("functions", ()), ("_view", None)]:
        with pytest.raises(FrozenInstanceError):
            setattr(program, name, value)


def test_native_view_export_still_fails_closed_without_inspection(monkeypatch):
    """Retained native authority does not excuse incompatible public capabilities."""
    program = _prepared()
    monkeypatch.setattr(native, "inspect_program", None)
    with pytest.raises(qm.VerificationError, match="Q4002.*unavailable"):
        program.to_bytes()
    monkeypatch.setattr(native, "inspect_program", lambda owner: object())
    with pytest.raises(qm.VerificationError, match="Q4002.*malformed header"):
        program.to_bytes()


def test_custom_target_can_inspect_prepared_ir_before_emission(monkeypatch):
    """A target author sees real verified declarations, not stale source fields."""
    seen = []
    original = qm.Reference.lower

    def inspect(self, program):
        assert isinstance(program, qm.Program)
        expected = qm.Program.from_bytes(program.to_bytes())
        assert program.functions == expected.functions
        seen.append(program.entry)
        return original(self, program)

    monkeypatch.setattr(qm.Reference, "lower", inspect)
    program = qm.build_source(SOURCE).specialize("sample")
    artifact = qm.compile(
        program,
        to=qm.Reference(),
        optimizer=OptimizationPipeline.multilevel(family=False),
    )
    assert len(seen) == 1
    assert qm.execute(artifact, on=qm.Reference(), shots=4).counts == {(0,): 4}


def test_direct_artifact_validates_final_optimization_metadata_once(monkeypatch):
    """Final receipt and ABIs receive ordinary validation without an intermediate artifact."""
    import qamomile.compilation as compilation

    original = compilation._validate_execution_interface
    calls = []

    def validate(resources, parameters, result, metadata):
        calls.append(dict(metadata.entries))
        return original(resources, parameters, result, metadata)

    monkeypatch.setattr(compilation, "_validate_execution_interface", validate)
    program = qm.build_source(SOURCE).specialize("sample")
    artifact = qm.compile(
        program,
        to=qm.Reference(),
        optimizer=OptimizationPipeline.multilevel(family=False),
    )
    assert len(calls) == 1
    assert compilation.OPTIMIZATION_METADATA_KEY in calls[0]
    assert artifact.source_digest.hex() == program.semantic_digest


def test_restored_source_compiles_without_python_ir_reflection(monkeypatch):
    """Source restoration/export and SDK emission need no Python body."""
    import qiskit

    import qamomile.serialization as serialization
    from qamomile.qiskit import Qiskit, load_circuit

    payload = qm.build_source(SOURCE).specialize("sample").to_bytes()

    def forbidden(*args, **kwargs):
        raise AssertionError("IR reflection or SDK compilation was invoked")

    monkeypatch.setattr(serialization, "_decode_owned_program", forbidden)
    monkeypatch.setattr(qiskit, "transpile", forbidden)
    program = qm.Program.from_bytes(payload)
    assert program.to_bytes() == payload
    artifact = qm.compile(
        program, to=Qiskit(), optimizer=OptimizationPipeline.multilevel(family=False)
    )
    assert "measure" in load_circuit(artifact).count_ops()


def test_restored_source_reflection_is_shared_and_remains_an_ordinary_value(
    monkeypatch,
):
    """Concurrent inspection, replacement and persistence retain source fields."""
    from concurrent.futures import ThreadPoolExecutor

    import qamomile.serialization as serialization

    payload = (
        qm.build_source("""import qamomile as qm
@qm.qkernel
def sample(n: qm.Const[qm.Int]) -> qm.Shot[qm.Bits[n]]:
    return qm.measure(qm.qubits(n))
""")
        .specialize("sample", n=2)
        .to_bytes()
    )
    eager = serialization._decode_owned_program(native.VerifiedProgramHandle(payload))
    original = serialization._decode_owned_program
    calls = []

    def decode(owner):
        calls.append(owner)
        return original(owner)

    monkeypatch.setattr(serialization, "_decode_owned_program", decode)
    program = qm.Program.from_bytes(payload)
    assert calls == []

    def inspect(_):
        return program.functions, program.constants, program.const_bindings

    with ThreadPoolExecutor(max_workers=4) as workers:
        values = list(workers.map(inspect, range(8)))
    assert len(calls) == 1
    assert all(
        value == (eager.functions, eager.constants, eager.const_bindings)
        for value in values
    )
    assert program == eager and eager == program
    assert hash(program) == hash(eager)
    assert repr(program) == repr(eager)
    assert pickle.loads(pickle.dumps(program)) == eager
    editable = qm.Program.from_bytes(
        qm.build_source(SOURCE).specialize("sample").to_bytes()
    )
    changed = replace(editable, module_name="changed")
    assert changed._native_program() is not editable._native_program()
    assert changed.canonical_digest != editable.canonical_digest
    assert program.to_bytes() == payload


def test_restored_source_rejects_bad_images_before_python_reflection(monkeypatch):
    """Integrity, canonicality and unknown opcodes remain eager native checks."""
    import hashlib

    import qamomile.serialization as serialization
    from qamomile.proto import qcore_pb2 as wire

    payload = qm.build_source(SOURCE).specialize("sample").to_bytes()

    def forbidden(owner):
        raise AssertionError("invalid source reached Python reflection")

    monkeypatch.setattr(serialization, "_decode_owned_program", forbidden)
    corrupt = payload[:-1] + bytes([payload[-1] ^ 1])
    with pytest.raises(qm.SerializationError):
        qm.Program.from_bytes(corrupt)

    def reseal(package):
        package.package_digest = b""
        package.package_digest = hashlib.sha256(
            package.SerializeToString(deterministic=True)
        ).digest()
        return package.SerializeToString(deterministic=True)

    missing_span = wire.QCorePackageProto.FromString(payload)
    missing_span.functions[0].ClearField("span")
    with pytest.raises(qm.SerializationError, match="Q4014"):
        qm.Program.from_bytes(reseal(missing_span))
    unknown_opcode = wire.QCorePackageProto.FromString(payload)
    gate = next(
        op
        for op in unknown_opcode.functions[0].body.operations
        if op.opcode == "quantum.x"
    )
    gate.opcode = "quantum.clone"
    with pytest.raises(qm.VerificationError, match="unknown.*opcode|unknown operation"):
        qm.Program.from_bytes(reseal(unknown_opcode))


def test_restored_source_rejects_an_authentic_header_for_a_different_package(
    monkeypatch,
):
    """A valid native header still must commit the requested source image."""
    payload = (
        qm.build_source(SOURCE, module_name="expected").specialize("sample").to_bytes()
    )
    other = qm.build_source(SOURCE, module_name="other").specialize("sample")
    wrong_header = native.inspect_program(other._native_program())
    monkeypatch.setattr(native, "inspect_program", lambda owner: wrong_header)
    with pytest.raises(qm.VerificationError, match="Q4002.*disagrees"):
        qm.Program.from_bytes(payload)


@pytest.mark.parametrize("capability", ["VerifiedProgramHandle", "inspect_program"])
def test_restored_source_requires_native_authority_before_exposing_a_view(
    monkeypatch, capability
):
    """A missing constructor or inspector cannot produce a restored facade."""
    payload = qm.build_source(SOURCE).specialize("sample").to_bytes()
    monkeypatch.setattr(native, capability, None)
    with pytest.raises(qm.VerificationError, match="Q4002"):
        qm.Program.from_bytes(payload)
