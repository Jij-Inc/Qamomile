"""Keep symbolic source separate from concrete target preparation."""

from collections import Counter

from qamomile.compilation import OptimizationContext, OptimizationPipeline
from qamomile.observable import Hamiltonian, Pauli, PauliFactor, PauliWord
from qamomile.optimization.qaoa._programs import _qaoa_sample
from qamomile.proto import qcore_pb2 as wire


def _source_shape(program):
    """Count symbolic operations and closed data without circuit projection."""
    payload = program.to_bytes()
    package = wire.QCorePackageProto.FromString(payload)
    operations = Counter()
    pending = [function.body for function in package.functions]
    while pending:
        for operation in pending.pop().operations:
            operations[operation.opcode] += 1
            pending.extend(b for r in operation.regions for b in r.blocks)
    return {
        "image_bytes": len(payload),
        "closed_data_bytes": sum(
            binding.ByteSize() for binding in package.const_bindings
        ),
        "functions": len(package.functions),
        "operations": operations,
    }


def test_qaoa_layers_remain_symbolic_through_specialization_and_preparation():
    """A thousand layers grow closed dimensions, not the quantum source body."""
    family = _qaoa_sample.family()
    width = 128
    hamiltonian = Hamiltonian(
        terms=tuple(
            (
                PauliWord(
                    (PauliFactor(i, Pauli.Z), PauliFactor((i + 1) % width, Pauli.Z))
                ),
                1.0,
            )
            for i in range(width)
        ),
        num_qubits=width,
    )
    programs = [
        family.specialize(width=width, layers=layers, hamiltonian=hamiltonian)
        for layers in (2, 1000)
    ]
    before, after = [_source_shape(program) for program in programs]
    assert before["functions"] == after["functions"] == 6
    assert before["operations"] == after["operations"]
    assert after["operations"]["qcore.for"] == 3
    assert after["operations"]["quantum.pauli_evolution"] == 1
    assert after["image_bytes"] < 64_000
    assert abs(after["image_bytes"] - before["image_bytes"]) < 64
    assert after["closed_data_bytes"] > 0

    prepared = OptimizationPipeline.multilevel(family=False)._prepare(
        programs[1], OptimizationContext("symbolic-lifecycle", frozenset())
    )
    shape = _source_shape(prepared)
    assert shape["image_bytes"] < 64_000
    assert shape["operations"]["qcore.for"] == 3
    assert shape["operations"]["quantum.pauli_evolution"] == 1
