"""Checked scalar metadata ownership preserves ABI order and SDK identities."""

import hashlib
import uuid
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from qiskit.quantum_info import Operator

import qamomile as qm
from qamomile.circuit import (
    CircuitBlock,
    CircuitInstruction,
    ClassicalExpr,
    ParameterValue,
    _native_scalar_values,
    _scalar_parameter_projection,
    lower_to_circuit,
    scalar_parameters,
)
from qamomile.compilation import ParameterABI, ParameterSlot
from qamomile.qiskit import _emission as emission
from qamomile.types import ArrayType, ProductType, Real, RecordType


@pytest.mark.parametrize("reference", [-1, False, True, 1, 99, 0.0, "0", None])
def test_scalar_decode_rejects_non_topological_or_non_integer_references(reference):
    """Malformed transport cannot use Python's negative or Boolean indexing."""
    projection = SimpleNamespace(
        scalars=[
            SimpleNamespace(kind="real", real_value=0.5),
            SimpleNamespace(
                kind="apply",
                opcode="classical.add",
                operands=[reference, 0],
                attributes=[],
            ),
        ]
    )
    with pytest.raises(TypeError, match="invalid or forward reference"):
        _native_scalar_values(projection)


def test_scalar_decode_preserves_shared_operands_and_nested_parameter_paths():
    """Valid references share the decoded immutable value in source order."""
    projection = SimpleNamespace(
        scalars=[
            SimpleNamespace(
                kind="parameter",
                name="bundle",
                path=[
                    SimpleNamespace(kind="field", field="matrix", index=None),
                    SimpleNamespace(kind="index", index=2, field=None),
                ],
            ),
            SimpleNamespace(
                kind="apply",
                opcode="classical.add",
                operands=[0, 0],
                attributes=[],
            ),
        ]
    )
    parameter, expression = _native_scalar_values(projection)
    assert parameter == ParameterValue("bundle", ("matrix", 2))
    assert isinstance(expression, ClassicalExpr)
    assert expression.operands == (parameter, parameter)
    assert expression.operands[0] is expression.operands[1] is parameter


def nested_abi():
    """Include differently shaped arrays, fields, products and an unused slot."""
    return ParameterABI(
        (
            ParameterSlot(
                "bundle",
                qm.Param[
                    RecordType(
                        "Bundle",
                        (
                            ("matrix", ArrayType(Real, (2, 3))),
                            ("pair", ProductType((Real, Real))),
                        ),
                    )
                ],
            ),
            ParameterSlot("unused", qm.Param[qm.Real]),
        )
    )


def test_native_scalar_owner_is_immutable_and_keeps_nested_row_major_paths():
    """Compact final tuples have the same order and types as the public facades."""
    from qamomile._native import compiler as native

    projection = _scalar_parameter_projection(nested_abi())
    assert type(projection) is native.ScalarParameterProjection
    expected = [
        ("bundle", ("matrix", row, column), "Real")
        for row in range(2)
        for column in range(3)
    ] + [
        ("bundle", ("pair", 0), "Real"),
        ("bundle", ("pair", 1), "Real"),
        ("unused", (), "Real"),
    ]
    assert projection.leaves == expected
    assert [
        (p.value.name, p.value.path, p.type.name)
        for p in scalar_parameters(nested_abi())
    ] == expected
    external = projection.leaves
    external.clear()
    assert projection.leaves == expected
    with pytest.raises((AttributeError, TypeError)):
        setattr(projection, "leaves", [])
    with pytest.raises(TypeError):
        native.ScalarParameterProjection()


@pytest.mark.parametrize(
    "missing", ["project_scalar_parameters", "ScalarParameterProjection"]
)
def test_scalar_owner_requires_the_actual_native_capability(missing, monkeypatch):
    """A stale native module cannot silently select an unchecked Python projection."""
    from qamomile._native import compiler as native

    monkeypatch.setattr(native, missing, None)
    with pytest.raises(qm.CapabilityError, match="Q7245"):
        scalar_parameters(nested_abi())


def test_scalar_owner_rejects_raw_or_forged_projection_rows(monkeypatch):
    """Correct-looking transport rows alone do not establish native ownership."""
    from qamomile._native import compiler as native

    monkeypatch.setattr(
        native,
        "project_scalar_parameters",
        lambda _: [("bundle", ("matrix", 0, 0), "Real")],
    )
    with pytest.raises(TypeError, match="violates the Python ABI"):
        scalar_parameters(nested_abi())


def test_sdk_parameters_keep_historical_ids_and_aggregate_binding_without_facades(
    monkeypatch,
):
    """Compact emission preserves UUIDs, unused ordinals, QPY and independent binding."""
    import io

    from qiskit import qpy

    import qamomile.circuit as circuit_api

    program = qm.build_source("""import qamomile as qm
@qm.qkernel
def state() -> qm.Q[qm.Bits[1]]:
    return qm.qubits(1)
""").specialize("state")
    logical = replace(
        lower_to_circuit(program),
        parameter_abi=nested_abi(),
        body=CircuitBlock(
            (
                CircuitInstruction("h", (0,)),
                CircuitInstruction(
                    "rz", (0,), (ParameterValue("bundle", ("matrix", 1, 2)),)
                ),
                CircuitInstruction(
                    "global_phase", (), (ParameterValue("bundle", ("pair", 1)),)
                ),
            )
        ),
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("emission rebuilt scalar metadata facades")

    monkeypatch.setattr(circuit_api, "scalar_parameters", forbidden)
    actual = emission.emit_circuit(logical)
    other = emission.emit_circuit(logical)
    assert [p.name for p in actual.parameters] == ["p5", "p7"]
    for parameter, path in zip(
        actual.parameters, (("matrix", 1, 2), ("pair", 1)), strict=True
    ):
        historical = hashlib.sha256(
            f"qamomile:{logical.semantic_id}:bundle:{path!r}".encode()
        ).digest()[:16]
        assert parameter.uuid == uuid.UUID(bytes=historical)
    stream = io.BytesIO()
    qpy.dump(actual, stream)
    stream.seek(0)
    restored = qpy.load(stream)[0]
    for angle, phase in ((0.0, 0.0), (-0.7, 0.23), (1.2, -0.9)):
        values = {
            "bundle": {
                "matrix": ((0.0, 0.0, 0.0), (0.0, 0.0, angle)),
                "pair": (0.0, phase),
            },
            "unused": 0.0,
        }
        from qamomile.qiskit import _integration

        expected = (
            np.exp(1j * phase)
            / np.sqrt(2)
            * np.array(
                [
                    [np.exp(-0.5j * angle), np.exp(-0.5j * angle)],
                    [np.exp(0.5j * angle), -np.exp(0.5j * angle)],
                ]
            )
        )
        for emitted in (actual, other, restored):
            np.testing.assert_allclose(
                Operator(
                    _integration._bind_circuit_parameters(
                        emitted, logical.parameter_abi, values
                    )
                ).data,
                expected,
                atol=1e-13,
                rtol=0,
            )
    other.assign_parameters({p: 0.0 for p in other.parameters}, inplace=True)
    assert actual.num_parameters == restored.num_parameters == 2


def test_sdk_still_preflights_unused_oversized_abi_before_parameter_allocation(
    monkeypatch,
):
    """Unused aggregate leaves cannot bypass the native expansion budget."""
    import qiskit.circuit

    program = qm.build_source("""import qamomile as qm
@qm.qkernel
def state() -> qm.Q[qm.Bits[1]]:
    return qm.qubits(1)
""").specialize("state")
    logical = replace(
        lower_to_circuit(program),
        parameter_abi=ParameterABI(
            (ParameterSlot("unused", qm.Param[qm.Vector[qm.Real, 1_000_001]]),)
        ),
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("SDK parameter allocated before projection budget check")

    monkeypatch.setattr(qiskit.circuit, "Parameter", forbidden)
    with pytest.raises(qm.CapabilityError, match="Q7246"):
        emission.emit_circuit(logical)
