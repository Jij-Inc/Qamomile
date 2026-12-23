"""Native Module ownership avoids Python IR round trips without skipping checks."""

import pickle
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace

import pytest

import qamomile as qm
from qamomile._native import compiler as native
from qamomile.serialization import encode_analysis_request, encode_selection_request

SOURCE = """import qamomile as qm
@qm.qkernel
def sample(size: qm.Const[qm.Int] = 2) -> qm.Shot[qm.Bits[size]]:
    state = qm.qubits(size)
    state = qm.x(state, target=0)
    return qm.measure(state)
"""


def test_source_build_selection_specialization_and_export_do_not_reflect_ir(
    monkeypatch,
):
    """Native verification remains eager while both Module and Program stay owned."""
    import qamomile.serialization as serialization

    def forbidden(*args, **kwargs):
        raise AssertionError("Python QCore graph was reflected or re-encoded")

    monkeypatch.setattr(serialization, "_decode_function", forbidden)
    monkeypatch.setattr(serialization, "_encode_function", forbidden)
    module = qm.build_source(SOURCE, module_name="retained")
    payload = module.to_bytes()
    restored = qm.Module.from_bytes(payload)
    assert restored.to_bytes() == payload
    family = restored["sample"]
    assert family.semantic_digest == module.selected_digest("sample")
    program = family.specialize(size=3)
    assert program.entrypoint == "retained.sample"
    assert program.to_bytes() == module.specialize("sample", size=3).to_bytes()
    assert encode_analysis_request(module, "sample")
    assert qm.evaluate(program, seed=1) == (1, 0, 0)


def test_module_reflection_is_once_and_retains_ordinary_value_semantics(monkeypatch):
    """Concurrent field observers share a lossless public projection and contracts."""
    import qamomile.serialization as serialization

    module = qm.build_source(SOURCE)
    payload = module.to_bytes()
    calls = []
    original = serialization._decode_owned_module

    def decode(owner):
        calls.append(owner)
        return original(owner)

    monkeypatch.setattr(serialization, "_decode_owned_module", decode)
    assert calls == []
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: module.functions, range(8)))
    assert all(result is results[0] for result in results)
    assert len(calls) == 1
    plain = qm.Module(module.module_name, module.functions, module.constants)
    assert plain == module and module == plain
    assert hash(plain) == hash(module)
    assert repr(plain) == repr(module)
    assert plain.to_bytes() == payload
    assert module.function("sample").contract == plain.function("sample").contract
    restored = pickle.loads(pickle.dumps(module))
    assert isinstance(restored, qm.Module) and restored.to_bytes() == payload
    assert restored == module
    replaced = replace(module, module_name="changed")
    assert replaced.module_name == "changed"
    assert replaced.to_bytes() != payload
    assert module.to_bytes() == payload
    with pytest.raises(FrozenInstanceError):
        module.functions = ()
    with pytest.raises(FrozenInstanceError):
        del module.module_name


def test_compact_requests_match_existing_function_object_encoding():
    """Both native-view and hand-edited Modules retain canonical request bytes."""
    from qamomile.serialization import (
        _ANALYSIS_KIND,
        _SPECIALIZATION_KIND,
        _encode_package,
        _seal_package,
    )

    module = qm.build_source(SOURCE)
    bindings = (("z", 2), ("a", 1))
    for kind, values, actual in (
        (
            _SPECIALIZATION_KIND,
            bindings,
            encode_selection_request(module, "sample", bindings),
        ),
        (_ANALYSIS_KIND, (), encode_analysis_request(module, "sample")),
    ):
        historical = _seal_package(
            _encode_package(
                artifact_kind=kind,
                module_name=module.module_name,
                functions=module.functions,
                constants=module.constants,
                entrypoint="sample",
                bindings=values,
            )
        )
        assert actual == historical


def test_const_maps_and_inferred_dimensions_need_only_signature_facades(monkeypatch):
    """Typed Map normalization and dimension inference retain existing native errors."""
    import qamomile.serialization as serialization

    source = """import qamomile as qm
@qm.qkernel
def lookup(table: qm.Const[qm.Map[qm.Int, qm.Int, 2]]) -> qm.Int:
    return table[7]
@qm.qkernel
def head(size: qm.Const[qm.Int], values: qm.Const[qm.Vector[qm.Int, size]]) -> qm.Int:
    return values[0]
"""
    module = qm.build_source(source)

    def forbidden(*args, **kwargs):
        raise AssertionError("function bodies were reflected for Const binding")

    monkeypatch.setattr(serialization, "_decode_function", forbidden)
    assert qm.evaluate(module.specialize("lookup", table={7: 11, 3: 4})) == 11
    assert qm.evaluate(module.specialize("head", values=(4, 2, 7))) == 4
    with pytest.raises(qm.SpecializationError, match="Q3005"):
        module.specialize("lookup", table=42)
    with pytest.raises(qm.SpecializationError, match="Q3001"):
        module.specialize("missing", table=object())
    with pytest.raises(qm.SpecializationError, match="Q3002"):
        module.specialize("lookup")


@pytest.mark.parametrize("capability", ["inspect_module", "VerifiedModuleHandle"])
def test_native_module_owner_fails_closed_for_missing_capabilities(
    capability, monkeypatch
):
    """Retained data cannot select a Python fallback when native authority disappears."""
    module = qm.build_source(SOURCE)
    payload = module.to_bytes()
    monkeypatch.setattr(native, capability, None)
    with pytest.raises(qm.VerificationError, match="Q4002"):
        module.to_bytes()
    with pytest.raises(qm.SerializationError, match="Q4002"):
        qm.Module.from_bytes(payload)


def test_native_module_restore_rejects_wrong_headers_and_bad_source_eagerly(
    monkeypatch,
):
    """Integrity, header association and local semantic validity precede reflection."""
    from qamomile.proto import qcore_pb2 as wire

    module = qm.build_source(SOURCE)
    payload = module.to_bytes()
    other = qm.build_source(SOURCE, module_name="other")
    wrong = native.inspect_module(other.to_bytes())
    original = native.inspect_module
    monkeypatch.setattr(native, "inspect_module", lambda _: wrong)
    with pytest.raises(qm.SerializationError, match="Q4002.*disagrees"):
        qm.Module.from_bytes(payload)
    monkeypatch.setattr(native, "inspect_module", original)
    package = wire.QCorePackageProto.FromString(payload)
    package.functions[0].body.operations[0].opcode = "unknown.opcode"
    package.package_digest = b""
    bad = native.seal_qcore_package(package.SerializeToString(deterministic=True))
    with pytest.raises(qm.SerializationError):
        qm.Module.from_bytes(bad)
