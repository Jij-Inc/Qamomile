"""Optimization-model replacement tests over Qamomile execution values."""

from __future__ import annotations

import itertools
import math
import pickle
import random
from collections import Counter
from importlib import import_module
from types import SimpleNamespace

import ommx.v1
import pytest
from ommx.v1 import instance_pb2

import qamomile as qm
from qamomile.optimization import (
    BinaryModel,
    DecodedSample,
    DecodedSamples,
    FQAOAConverter,
    LocalSearch,
    LocalSearchMethod,
    PCEConverter,
    QAOAConverter,
    QRACEncoding,
    QRACVariant,
    QRAOConverter,
    VarType,
)
from qamomile.persistence import deserialize, serialize
from qamomile.stdlib import qaoa_state


@qm.qkernel
def optimization_qaoa_sample(
    hamiltonian: qm.Const[qm.Observable],
    gammas: qm.Param[qm.Vector[qm.Real, 1]],
    betas: qm.Param[qm.Vector[qm.Real, 1]],
) -> qm.Shot[qm.Bits[1]]:
    """Sample one typed QAOA state generated from an optimization model."""

    return qm.measure(qaoa_state(1, 1, hamiltonian, gammas, betas))


def test_model_canonicalizes_domain_identities_and_preserves_original_ids() -> None:
    """BINARY and SPIN terms use distinct exact product identities."""

    binary = BinaryModel.from_hubo(
        {
            (9, 9, 2): 3.0,
            (2, 9): -1.0,
            (): 2.0,
            (7,): 0.0,
        },
        constant=0.5,
    )
    spin = BinaryModel.from_ising({(9, 9, 2): 3.0, (2,): -1.0})

    assert binary.vartype is VarType.BINARY
    assert binary.variables == (2, 9)
    assert binary.coefficients == {(2, 9): 2.0}
    assert binary.constant == 2.5
    assert binary.order == 2
    assert spin.coefficients == {(2,): 2.0}
    assert not hasattr(binary, "linear")
    assert not hasattr(binary, "quad")
    assert not hasattr(binary, "higher")
    assert not hasattr(binary, "as_vartype")
    with pytest.raises(TypeError):
        binary.coefficients[(2,)] = 1.0  # type: ignore[index]


def test_model_native_normal_form_retains_exact_sums_and_unbounded_ids() -> None:
    """Canonical aliases and energies use Rust without narrowing Python IDs."""

    huge = (1 << 20_000) + 3
    residue = float.fromhex("0x0.0000000000001p-1022")
    model = BinaryModel.from_hubo(
        {
            (0,): float.fromhex("0x1.fffffffffffffp+1023"),
            (0, 0): -float.fromhex("0x1.fffffffffffffp+1023"),
            (0, 0, 0): residue,
            (huge,): 0.25,
        },
        variables=(huge, 0),
    )

    assert model.variables == (0, huge)
    assert model.coefficients == {(0,): residue, (huge,): 0.25}
    assert model.energy((1, 0)) == residue

    restored = pickle.loads(pickle.dumps(model))
    assert restored == model
    assert restored.energy((1, 0)) == residue


def test_model_coefficient_normalizations_are_native_immutable_and_persistent() -> None:
    """Absolute-maximum and degree-wise RMS scaling retain model identity data."""

    model = BinaryModel.from_hubo(
        {(1,): 1.0, (3,): 2.0, (1, 3): 3.0},
        constant=5.0,
        variables=(8, 3, 1),
    )
    abs_max = model.normalize_by_abs_max()
    rms = model.normalize_by_rms()
    rms_factor = math.sqrt(11.5)

    assert model.coefficients == {(1,): 1.0, (1, 3): 3.0, (3,): 2.0}
    assert model.constant == 5.0
    assert abs_max.vartype is model.vartype
    assert abs_max.variables == rms.variables == model.variables
    assert abs_max.coefficients == {(1,): 1.0 / 3.0, (1, 3): 1.0, (3,): 2.0 / 3.0}
    assert abs_max.constant == 5.0 / 3.0
    assert rms.coefficients == {
        (1,): 1.0 / rms_factor,
        (1, 3): 3.0 / rms_factor,
        (3,): 2.0 / rms_factor,
    }
    assert rms.constant == 5.0 / rms_factor
    assert abs_max.energy({1: 1, 3: 0, 8: 0}) == model.energy({1: 1, 3: 0, 8: 0}) / 3.0
    assert BinaryModel.from_bytes(rms.to_bytes()) == rms


def test_model_coefficient_normalization_handles_constants_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Constant objectives are stable and no Python scaling fallback exists."""

    constant = BinaryModel.from_ising({}, constant=2.0, variables=(7,))
    assert constant.normalize_by_abs_max() == constant
    assert constant.normalize_by_rms() == constant

    extreme = BinaryModel.from_hubo(
        {(0,): float.fromhex("0x0.0000000000001p-1022")},
        constant=float.fromhex("0x1.fffffffffffffp+1023"),
    )
    with pytest.raises(ValueError, match="Q7565"):
        extreme.normalize_by_abs_max()

    from qamomile.optimization import model as model_module

    source = BinaryModel.from_hubo({(0,): 1.0})
    object.__setattr__(source, "_native_model", SimpleNamespace())
    with pytest.raises(TypeError, match="Q7560"):
        source.normalize_by_abs_max()
    with pytest.raises(TypeError, match="Q7560"):
        source.normalize_by_rms()

    class MalformedNormalization:
        """Return an invalid projection from both native normalization methods."""

        def normalized_by_abs_max(self) -> object:
            """Return one malformed absolute-maximum normalization."""

            return object()

        def normalized_by_rms(self) -> object:
            """Return one malformed RMS normalization."""

            return object()

    object.__setattr__(source, "_native_model", MalformedNormalization())
    monkeypatch.setattr(model_module.native, "SparsePolynomial", object)
    with pytest.raises(TypeError, match="Q7568"):
        source.normalize_by_abs_max()
    with pytest.raises(TypeError, match="Q7568"):
        source.normalize_by_rms()


def test_model_problem_artifact_is_canonical_portable_and_integrity_checked() -> None:
    """Equivalent host inputs share one Rust-owned problem identity."""

    first = BinaryModel.from_hubo(
        {(9, 2): 1.5, (2,): -0.25},
        constant=0.5,
        variables=(12, 9, 2),
    )
    second = BinaryModel.from_hubo(
        {(2,): -0.25, (2, 9): 1.5},
        constant=0.5,
        variables=(2, 12, 9),
    )

    payload = first.to_bytes()
    restored = BinaryModel.from_bytes(payload)

    assert payload == second.to_bytes()
    assert first.semantic_digest == second.semantic_digest
    assert restored == first
    assert restored.to_bytes() == payload
    assert pickle.loads(pickle.dumps(first)).to_bytes() == payload

    corrupted = bytearray(payload)
    corrupted[-1] ^= 1
    with pytest.raises(ValueError, match="Q7574"):
        BinaryModel.from_bytes(corrupted)


def test_model_problem_artifact_fails_closed_without_native_persistence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Persistence never falls back to Python coefficient reconstruction."""

    from qamomile.optimization import model as model_module

    model = BinaryModel.from_hubo({(0,): 1.0})
    object.__setattr__(model, "_native_model", SimpleNamespace(semantic_digest="bad"))

    with pytest.raises(TypeError, match="Q7560"):
        model.to_bytes()
    with pytest.raises(TypeError, match="Q7576"):
        _ = model.semantic_digest
    monkeypatch.setattr(model_module.native, "SparsePolynomial", SimpleNamespace())
    with pytest.raises(TypeError, match="Q7560"):
        BinaryModel.from_bytes(b"not-a-problem")


def test_model_requires_a_well_formed_native_normal_form(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Polynomial semantics cannot fall back to Python normalization or evaluation."""

    from qamomile.optimization import model as model_module

    monkeypatch.setattr(model_module.native, "SparsePolynomial", None)
    with pytest.raises(TypeError, match="Q7560"):
        BinaryModel.from_hubo({(0,): 1.0})

    class MalformedPolynomial:
        """Return an invalid noncanonical native projection."""

        def __init__(self, *_args: object) -> None:
            self.domain = "BINARY"
            self.terms = [(["1", "0"], 1.0)]
            self.constant = 0.0
            self.variables = ["0", "1"]

    monkeypatch.setattr(model_module.native, "SparsePolynomial", MalformedPolynomial)
    with pytest.raises(TypeError, match="Q7568"):
        BinaryModel.from_hubo({(0,): 1.0})


def test_model_assignment_semantics_cross_the_native_boundary_once() -> None:
    """Rust alone owns original-ID layout, value-domain checks, and energy."""

    model = BinaryModel.from_hubo({(3,): 1.0, (8,): -2.0}, variables=(13, 8, 3))
    native_model = model._native_model
    calls = 0

    class ObservedPolynomial:
        """Observe the single checked assignment-and-energy entrypoint."""

        def energy_assignment(
            self,
            values: list[str],
            variables: list[str] | None,
        ) -> float:
            nonlocal calls
            calls += 1
            return native_model.energy_assignment(values, variables)

    object.__setattr__(model, "_native_model", ObservedPolynomial())

    assert model.energy({13: 0, 8: 1, 3: 1}) == -1.0
    assert calls == 1


def test_model_assignment_validation_fails_closed_in_native_code() -> None:
    """No Python fallback accepts a wrong layout, value, or native result."""

    model = BinaryModel.from_hubo({(3,): 1.0}, variables=(3, 8))
    with pytest.raises(ValueError, match="Q7567"):
        model.energy({3: 1})
    with pytest.raises(ValueError, match="Q7567"):
        model.energy({3: 1, 9: 0})
    with pytest.raises(ValueError, match="Q7567"):
        model.energy((1, 2))
    with pytest.raises(TypeError, match="integers"):
        model.energy((True, 0))

    class MissingAssignment:
        """Represent a native model predating checked assignments."""

        energy_assignment = None

    object.__setattr__(model, "_native_model", MissingAssignment())
    with pytest.raises(TypeError, match="Q7560"):
        model.energy((1, 0))

    class MalformedAssignment:
        """Return a malformed native energy projection."""

        def energy_assignment(self, *_args: object) -> object:
            return "1.0"

    object.__setattr__(model, "_native_model", MalformedAssignment())
    with pytest.raises(TypeError, match="Q7568"):
        model.energy((1, 0))


def test_model_retains_an_explicit_zero_cost_variable_universe() -> None:
    """Declared disconnected variables survive conversion and sample decoding."""

    binary = BinaryModel.from_hubo(
        {(9,): 2.0},
        variables=(12, 2, 9),
    )
    spin = binary.to_ising()
    decoded = spin.decode(
        qm.SampleResult.from_counts(
            backend="test",
            counts={(0, 1, 0): 2},
        )
    )

    assert binary.variables == (2, 9, 12)
    assert spin.variables == binary.variables
    assert spin.hamiltonian.num_qubits == 3
    assert decoded.samples == (DecodedSample(((2, 1), (9, -1), (12, 1)), 2.0, 2),)


@pytest.mark.parametrize(
    ("variables", "error", "message"),
    (
        ((0, 0), ValueError, "duplicate"),
        ((0, -1), ValueError, "non-negative"),
        ((0, 1.0), TypeError, "integers"),
        ((0,), ValueError, "absent"),
    ),
)
def test_model_rejects_an_invalid_explicit_variable_universe(
    variables: object,
    error: type[Exception],
    message: str,
) -> None:
    """The declared model layout must be a closed set of unique IDs."""

    with pytest.raises(error, match=message):
        BinaryModel.from_hubo({(1,): 1.0}, variables=variables)  # type: ignore[arg-type]


def test_arbitrary_order_domain_roundtrip_preserves_every_energy() -> None:
    """Exact substitution preserves a sparse-ID fifth-order objective."""

    binary = BinaryModel.from_hubo(
        {
            (1,): -0.25,
            (1, 4): 1.5,
            (1, 4, 7): -2.0,
            (1, 4, 7, 8, 12): 0.75,
        },
        constant=0.125,
    )
    spin = binary.to_ising()
    restored = spin.to_binary()

    assert spin.vartype is VarType.SPIN
    assert restored.variables == binary.variables
    for values in itertools.product((0, 1), repeat=binary.num_variables):
        assert restored.energy(values) == pytest.approx(binary.energy(values))
        spin_values = tuple(1 - 2 * value for value in values)
        assert spin.energy(spin_values) == pytest.approx(binary.energy(values))


def test_hamiltonian_is_the_dense_higher_order_ising_objective() -> None:
    """All polynomial degrees map to ordinary commuting Pauli-Z words."""

    model = BinaryModel.from_hubo(
        {(10,): 1.0, (10, 20): -2.0, (10, 20, 30): 0.5},
        constant=0.25,
    )
    hamiltonian = model.hamiltonian

    assert hamiltonian.num_qubits == 3
    assert hamiltonian.is_hermitian
    assert hamiltonian.is_pairwise_commuting
    assert max(len(word.factors) for word, _ in hamiltonian.terms) == 3
    for bits in itertools.product((0, 1), repeat=3):
        diagonal = hamiltonian.constant.real + sum(
            coefficient.real
            * math.prod(1 - 2 * bits[factor.index] for factor in word.factors)
            for word, coefficient in hamiltonian.terms
        )
        assert diagonal == pytest.approx(model.energy(bits))


def test_model_hamiltonian_is_one_fail_closed_native_projection() -> None:
    """Python does not reproduce polynomial-to-Pauli conversion semantics."""

    model = BinaryModel.from_hubo({(3,): 1.0, (3, 8): -2.0}, variables=(13, 8, 3))
    native_model = model._native_model
    calls = 0

    class ObservedPolynomial:
        """Observe only the canonical Hamiltonian projection."""

        def hamiltonian(self) -> object:
            nonlocal calls
            calls += 1
            return native_model.hamiltonian()

    object.__setattr__(model, "_native_model", ObservedPolynomial())
    hamiltonian = model.hamiltonian

    assert calls == 1
    assert hamiltonian.num_qubits == 3
    assert hamiltonian.is_hermitian

    class MissingHamiltonian:
        """Represent a native model predating Hamiltonian projection."""

        hamiltonian = None

    object.__setattr__(model, "_native_model", MissingHamiltonian())
    with pytest.raises(TypeError, match="Q7560"):
        _ = model.hamiltonian

    class MalformedHamiltonian:
        """Return a malformed native observable header."""

        def hamiltonian(self) -> object:
            return object()

    object.__setattr__(model, "_native_model", MalformedHamiltonian())
    with pytest.raises(TypeError, match="observable"):
        _ = model.hamiltonian


def test_decode_returns_typed_immutable_distribution_in_original_id_order() -> None:
    """Logical source-order bits decode without backend-specific conventions."""

    model = BinaryModel.from_ising({(3,): 1.0, (3, 8): -2.0}, constant=0.5)
    result = qm.SampleResult.from_counts(
        backend="test",
        counts={(0, 0): 3, (1, 0): 1},
    )

    decoded = model.decode(result)

    assert decoded.vartype is VarType.SPIN
    assert decoded.total_occurrences == 4
    assert decoded.samples[0].assignment == ((3, 1), (8, 1))
    assert decoded.samples[1].assignment == ((3, -1), (8, 1))
    assert decoded.mean_energy == pytest.approx(0.0)
    assert decoded.lowest.assignment == ((3, 1), (8, 1))
    assert decoded.lowest.energy == pytest.approx(-0.5)


def test_model_decode_crosses_the_native_boundary_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All logical rows decode in one call without row-wise energy crossings."""

    model = BinaryModel.from_hubo({(3,): 1.0, (8,): -2.0})
    native_model = model._native_model
    calls = 0

    class ObservedPolynomial:
        """Observe only the bulk decode entrypoint of one native model."""

        def decode_samples(self, summary: object) -> object:
            nonlocal calls
            calls += 1
            return native_model.decode_samples(summary)

        def energy(self, _values: object) -> float:
            raise AssertionError("sample decoding re-entered per-row energy")

    object.__setattr__(model, "_native_model", ObservedPolynomial())
    result = qm.SampleResult.from_counts(
        backend="test",
        counts={(0, 0): 2, (0, 1): 3, (1, 0): 1},
    )

    decoded = model.decode(result)

    assert calls == 1
    assert decoded.total_occurrences == 6
    assert len(decoded.samples) == 3


def test_decoded_sample_construction_uses_the_native_row_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Standalone rows share Rust layout, numeric, and occurrence semantics."""

    sample = DecodedSample(((3, -7), (8, 2)), 1, 1 << 200)
    assert sample == DecodedSample(((3, -7), (8, 2)), 1.0, 1 << 200)
    with pytest.raises(ValueError, match="Q7569.*ordered"):
        DecodedSample(((8, 2), (3, -7)), 1.0, 1)
    with pytest.raises(ValueError, match="Q7569.*ordered"):
        DecodedSample(((3, 2), (3, -7)), 1.0, 1)
    with pytest.raises(ValueError, match="Q7563"):
        DecodedSample(((-1, 0),), 1.0, 1)
    with pytest.raises(ValueError, match="Q7569.*finite"):
        DecodedSample(((3, 0),), math.nan, 1)
    with pytest.raises(ValueError, match="Q7569.*positive"):
        DecodedSample(((3, 0),), 1.0, 0)

    from qamomile.optimization import model as model_module

    monkeypatch.setattr(model_module.native, "validate_decoded_samples", None)
    with pytest.raises(TypeError, match="Q7560"):
        DecodedSample(((3, 0),), 1.0, 1)
    monkeypatch.setattr(
        model_module.native,
        "validate_decoded_samples",
        lambda _domain, _rows: object(),
    )
    with pytest.raises(TypeError, match="Q7568"):
        DecodedSample(((3, 0),), 1.0, 1)


def test_decoded_distribution_fails_closed_without_native_semantics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Decoded distributions cannot restore Python validation or statistics."""

    from qamomile.optimization import model as model_module

    sample = DecodedSample(((0, 0),), 0.0, 1)
    validator = model_module.native.validate_decoded_samples
    monkeypatch.setattr(model_module.native, "validate_decoded_samples", None)
    with pytest.raises(TypeError, match="Q7560"):
        DecodedSamples(VarType.BINARY, (sample,))
    monkeypatch.setattr(
        model_module.native,
        "validate_decoded_samples",
        lambda _domain, _rows: object(),
    )
    with pytest.raises(TypeError, match="Q7568"):
        DecodedSamples(VarType.BINARY, (sample,))
    monkeypatch.setattr(model_module.native, "validate_decoded_samples", validator)
    with pytest.raises(ValueError, match="Q7569.*empty"):
        DecodedSamples(VarType.BINARY, ())
    with pytest.raises(ValueError, match="Q7569.*domain"):
        DecodedSamples(
            VarType.BINARY,
            (DecodedSample(((0, -1),), 0.0, 1),),
        )


def test_model_hamiltonian_drives_plain_qaoa_and_decodes_the_result() -> None:
    """Problem, standard library, execution, and decode share one public path."""

    model = BinaryModel.from_hubo({(42,): 1.0})
    record = qm.run(
        optimization_qaoa_sample,
        on=qm.Reference(),
        **{"hamiltonian": model.hamiltonian},
        parameters={"gammas": (0.0,), "betas": (0.0,)},
        shots=8,
        seed=4,
    )

    decoded = model.decode(record.result)

    assert decoded.vartype is VarType.BINARY
    assert decoded.total_occurrences == 8
    assert {index for sample in decoded.samples for index, _ in sample.assignment} == {
        42
    }


@pytest.mark.parametrize("seed", (None, 0, 3))
def test_qaoa_converter_closes_topology_and_decodes_execution(seed) -> None:
    """The converter exposes an ordinary parametrized Qamomile program."""
    model = BinaryModel.from_hubo({(4,): -1.0, (4, 9): 0.5})
    converter = QAOAConverter(model)
    endpoint = qm.Reference()
    program = converter.program(layers=2)
    compiled = qm.compile(program, to=endpoint.target)
    parameters = {"gammas": (0.0, 0.0), "betas": (0.0, 0.0)}
    record = qm.run(compiled, on=endpoint, parameters=parameters, shots=6, seed=seed)
    samples = converter.decode(record)

    assert "quantum.qaoa" not in program.inspect()
    assert qm.resources.logical(program).metric(
        qm.resources.logical_operation_count("quantum.pauli_evolution")
    ).numeric_enclosure() == (2, 2)
    assert record.artifact is compiled
    assert record.invocation.values() == parameters
    assert record.invocation.seed == seed
    assert samples.vartype is VarType.BINARY
    assert samples.total_occurrences == 6
    assert serialize(deserialize(serialize(compiled))) == serialize(compiled)


def test_qaoa_rejects_active_constraints_and_evaluates_penalized_samples() -> None:
    """The caller chooses the penalty; SDK v2 retains feasibility diagnostics."""
    x = ommx.v1.DecisionVariable.binary(7)
    original = ommx.v1.Instance.from_components(
        decision_variables=[x],
        objective=x,
        constraints=[(x == 1).set_id(37)],
        sense=ommx.v1.Instance.MINIMIZE,
    )
    with pytest.raises(ValueError, match="37"):
        QAOAConverter(original)
    parametric = original.uniform_penalty_method()
    prepared = parametric.with_parameters({parametric.parameters[0].id: 4.0})
    converter = QAOAConverter(prepared)
    record = qm.run(converter.program(layers=0), on=qm.Reference(), shots=16, seed=7)
    samples = converter.decode(record)
    assert len(samples.sample_ids) == 16
    assert {
        (samples.feasible[i], samples.objectives[i]) for i in samples.sample_ids
    } == {
        (True, 1.0),
        (False, 4.0),
    }


@pytest.mark.parametrize(
    ("model", "layers", "error", "message"),
    (
        (BinaryModel.from_hubo({}), 1, ValueError, "at least one"),
        (BinaryModel.from_hubo({(0,): 1.0}), -1, ValueError, "nonnegative"),
        (BinaryModel.from_hubo({(0,): 1.0}), True, TypeError, "integer"),
    ),
)
def test_qaoa_converter_rejects_invalid_static_topology(
    model, layers, error, message
) -> None:
    """Malformed compile-time topology fails before program construction."""
    with pytest.raises(error, match=message):
        QAOAConverter(model).program(layers=layers)


@pytest.mark.parametrize(
    ("factory", "coefficients", "error", "message"),
    (
        (BinaryModel.from_hubo, {(True,): 1.0}, TypeError, "integers"),
        (BinaryModel.from_hubo, {(-1,): 1.0}, ValueError, "non-negative"),
        (BinaryModel.from_hubo, {(0,): True}, TypeError, "real number"),
        (BinaryModel.from_ising, {(0,): math.inf}, ValueError, "finite"),
    ),
)
def test_model_rejects_ambiguous_or_nonfinite_input(
    factory: object,
    coefficients: dict[tuple[int, ...], float],
    error: type[Exception],
    message: str,
) -> None:
    """Host normalization rejects invalid scientific data eagerly."""

    with pytest.raises(error, match=message):
        factory(coefficients)  # type: ignore[operator]


def test_decode_rejects_a_result_for_another_problem_width() -> None:
    """A sample distribution cannot be silently truncated or padded."""

    model = BinaryModel.from_hubo({(0,): 1.0, (1,): 1.0})
    result = qm.SampleResult.from_counts(backend="test", counts={(0,): 1})

    with pytest.raises(ValueError, match="sample width 1.*model width 2"):
        model.decode(result)


@pytest.mark.parametrize("vartype", (VarType.BINARY, VarType.SPIN))
def test_local_search_reaches_an_arbitrary_order_one_flip_minimum(
    vartype: VarType,
) -> None:
    """Sparse original IDs and cubic terms use the model's native algebra."""

    binary = BinaryModel.from_hubo(
        {
            (2,): 0.5,
            (7,): -1.0,
            (11,): 0.25,
            (2, 7): -1.5,
            (2, 7, 11): -3.0,
        }
    )
    model = binary if vartype is VarType.BINARY else binary.to_ising()
    initial = (0, 0, 0) if vartype is VarType.BINARY else (1, 1, 1)

    result = LocalSearch(model).run(initial)

    assert result.energy <= model.energy(initial)
    values = dict(result.assignment)
    for variable in model.variables:
        neighbor = values.copy()
        neighbor[variable] = (
            1 - neighbor[variable] if vartype is VarType.BINARY else -neighbor[variable]
        )
        assert model.energy(neighbor) >= result.energy


def test_local_search_selection_and_step_bound_are_deterministic() -> None:
    """First and best improvement make their documented one-step choices."""

    model = BinaryModel.from_hubo({(4,): -1.0, (9,): -3.0})

    first = LocalSearch(model, method="first").run((0, 0), max_steps=1)
    best = LocalSearch(model, method=LocalSearchMethod.BEST).run(
        (0, 0),
        max_steps=1,
    )

    assert first.assignment == ((4, 1), (9, 0))
    assert best.assignment == ((4, 0), (9, 1))


def test_local_search_uses_exact_native_delta_accumulation() -> None:
    """A subnormal residue between cancelling extremes still selects a flip."""

    residue = float.fromhex("0x0.0000000000001p-1022")
    model = BinaryModel.from_hubo(
        {
            (0,): float.fromhex("0x1.fffffffffffffp+1023"),
            (0, 1): residue,
            (0, 2): -float.fromhex("0x1.fffffffffffffp+1023"),
        }
    )

    result = LocalSearch(model, method="first").run((1, 1, 1), max_steps=1)

    assert result.assignment == ((0, 0), (1, 1), (2, 1))
    assert result.energy == 0.0


@pytest.mark.parametrize("vartype", (VarType.BINARY, VarType.SPIN))
@pytest.mark.parametrize("method", (LocalSearchMethod.FIRST, LocalSearchMethod.BEST))
def test_local_search_matches_exhaustive_python_reference(
    vartype: VarType,
    method: LocalSearchMethod,
) -> None:
    """Random exact dyadic models retain the prior deterministic search path."""

    generator = random.Random(f"755-{vartype.value}-{method.value}")
    variables = (4, 9, 15)
    products = tuple(
        tuple(variables[index] for index in range(3) if mask & (1 << index))
        for mask in range(1, 8)
    )
    allowed = (0, 1) if vartype is VarType.BINARY else (-1, 1)
    for _ in range(30):
        coefficients = {
            product: coefficient / 4.0
            for product in products
            if (coefficient := generator.randint(-5, 5)) != 0
        }
        model = BinaryModel(
            vartype,
            coefficients,
            generator.randint(-3, 3) / 4.0,
            variables=variables,
        )
        initial = tuple(generator.choice(allowed) for _ in variables)
        max_steps = generator.choice((0, 1, 2, 4, None))
        expected = list(initial)
        steps = 0
        while max_steps is None or steps < max_steps:
            current_energy = model.energy(expected)
            candidates: list[tuple[float, int]] = []
            for position in range(len(expected)):
                neighbor = expected.copy()
                neighbor[position] = (
                    1 - neighbor[position]
                    if vartype is VarType.BINARY
                    else -neighbor[position]
                )
                delta = model.energy(neighbor) - current_energy
                if delta < 0.0:
                    candidates.append((delta, position))
                    if method is LocalSearchMethod.FIRST:
                        break
            if not candidates:
                break
            position = min(candidates)[1]
            expected[position] = (
                1 - expected[position]
                if vartype is VarType.BINARY
                else -expected[position]
            )
            steps += 1

        result = LocalSearch(model, method=method).run(initial, max_steps=max_steps)

        assert result.assignment == tuple(zip(variables, expected, strict=True))
        assert result.energy == model.energy(expected)


def test_local_search_requires_well_formed_native_result() -> None:
    """Search semantics cannot fall back to the former Python implementation."""

    model = BinaryModel.from_hubo({(0,): -1.0})

    class MissingSearch:
        """Represent an outdated native polynomial handle."""

        minimize = None

    object.__setattr__(model, "_native_model", MissingSearch())
    with pytest.raises(TypeError, match="Q7550"):
        LocalSearch(model).run((0,))

    class MalformedSearch:
        """Return an invalid native search projection."""

        def minimize_assignment(self, *_args: object) -> object:
            return ([2], -1.0, 1)

    object.__setattr__(model, "_native_model", MalformedSearch())
    with pytest.raises(TypeError, match="Q7558"):
        LocalSearch(model).run((0,))


def test_local_search_refines_and_merges_a_decoded_distribution() -> None:
    """All decoded rows retain multiplicity while converging to one minimum."""

    model = BinaryModel.from_hubo({(4,): -1.0, (9,): -2.0})
    decoded = model.decode(
        qm.SampleResult.from_counts(
            backend="test",
            counts={(0, 0): 2, (1, 0): 3, (0, 1): 5},
        )
    )

    refined = LocalSearch(model).refine(decoded)

    assert refined.samples == (DecodedSample(((4, 1), (9, 1)), -3.0, 10),)
    assert refined.total_occurrences == decoded.total_occurrences


@pytest.mark.parametrize(
    ("action", "error", "message"),
    (
        (lambda model: LocalSearch(model, method="unknown"), ValueError, "method"),
        (
            lambda model: LocalSearch(model).run((0,), max_steps=-1),
            ValueError,
            "max_steps",
        ),
        (
            lambda model: LocalSearch(model).run((0,), max_steps=True),
            TypeError,
            "max_steps",
        ),
        (
            lambda model: LocalSearch(model).run((0,), max_steps=1_000_001),
            ValueError,
            "Q7556",
        ),
        (lambda model: LocalSearch(model).run((2,)), ValueError, "Q7567"),
        (
            lambda model: LocalSearch(model).run(DecodedSample(((8, 0),), 0.0, 1)),
            ValueError,
            "Q7567",
        ),
    ),
)
def test_local_search_rejects_ambiguous_inputs(
    action: object,
    error: type[Exception],
    message: str,
) -> None:
    """Invalid policies, bounds, layouts, and domain values fail eagerly."""

    model = BinaryModel.from_hubo({(3,): -1.0})
    with pytest.raises(error, match=message):
        action(model)  # type: ignore[operator]


@pytest.mark.parametrize(
    ("num_variables", "order", "expected"),
    (
        (0, 3, 3),
        (9, 2, 2),
        (10, 2, 3),
        (27, 3, 3),
        (28, 3, 4),
    ),
)
def test_pce_capacity_is_the_exact_combinatorial_minimum(
    num_variables: int,
    order: int,
    expected: int,
) -> None:
    """PCE uses the smallest register containing enough distinct words."""

    assert PCEConverter.min_num_qubits(num_variables, order) == expected


def test_pce_enumerates_distinct_observables_in_original_variable_order() -> None:
    """Sparse variable IDs map to deterministic lexicographic Pauli words."""

    model = BinaryModel.from_ising({(10,): 1.0, (20,): 1.0, (30,): 1.0})
    encoding = PCEConverter(model, correlator_order=1)

    assert encoding.num_qubits == 1
    assert tuple(encoding.observable_by_variable) == (10, 20, 30)
    factors = tuple(
        observable.terms[0][0].factors for observable in encoding.observables
    )
    assert factors == (
        (qm.PauliFactor(0, qm.Pauli.X),),
        (qm.PauliFactor(0, qm.Pauli.Y),),
        (qm.PauliFactor(0, qm.Pauli.Z),),
    )
    assert all(observable.num_qubits == 1 for observable in encoding.observables)
    assert len(set(encoding.observables)) == 3


def test_pce_relaxed_cost_and_decode_share_the_spin_polynomial() -> None:
    """Continuous cost and sign rounding use one canonical variable layout."""

    model = BinaryModel.from_ising(
        {(10,): 1.0, (20,): -2.0, (10, 20): 0.5},
        constant=0.25,
    )
    encoding = PCEConverter(model, correlator_order=2)

    assert encoding.relaxed_cost((0.4, -0.5)) == pytest.approx(1.55)
    sample = encoding.decode((0.4, -0.5)).lowest
    assert sample.values == {10: 1, 20: -1}
    assert sample.energy == pytest.approx(2.75)
    assert encoding.relaxed_cost((1.0, -1.0)) == pytest.approx(sample.energy)


def test_pce_decodes_back_to_the_original_binary_domain() -> None:
    """A BINARY problem is not exposed as an internal SPIN assignment."""

    model = BinaryModel.from_hubo({(4,): 1.0, (4, 9): -1.0})
    decoded = PCEConverter(model, correlator_order=2).decode((0.2, -0.7))

    assert decoded.samples == (DecodedSample(((4, 0), (9, 1)), 0.0, 1),)


def test_pce_output_composes_with_ommx_original_evaluation() -> None:
    """PCE and OMMX remain independent adapters over one decoded type."""

    left = ommx.v1.DecisionVariable.binary(4)
    right = ommx.v1.DecisionVariable.binary(19)
    instance = ommx.v1.Instance.from_components(
        decision_variables=[left, right],
        objective=left - right,
        constraints=[(left + right == 1).set_id(0)],
        sense=ommx.v1.Instance.MINIMIZE,
    )
    with pytest.raises(ValueError, match="constraint"):
        PCEConverter(instance, correlator_order=2)

    penalties = instance.uniform_penalty_method()
    prepared = penalties.with_parameters({penalties.parameters[0].id: 4.0})
    encoding = PCEConverter(prepared, correlator_order=2)
    decoded = encoding.decode((-0.8, 0.6))
    assert isinstance(decoded, ommx.v1.SampleSet)
    assert set(decoded.sample_ids) == {0}
    solution = decoded.get(0)
    assert solution.state.entries == {4: 1, 19: 0}
    assert solution.objective == pytest.approx(1.0)
    assert solution.feasible


@pytest.mark.parametrize(
    ("operation", "error", "message"),
    (
        (
            lambda: PCEConverter(
                BinaryModel.from_hubo({(0, 1, 2): 1.0}),
                correlator_order=2,
            ),
            ValueError,
            "quadratic",
        ),
        (
            lambda: PCEConverter(
                BinaryModel.from_ising({(0,): 1.0, (1,): 1.0}),
                correlator_order=2,
                num_qubits=1,
            ),
            ValueError,
            "too small",
        ),
        (
            lambda: PCEConverter.min_num_qubits(1, True),
            TypeError,
            "integer",
        ),
        (
            lambda: PCEConverter.min_num_qubits(-1, 2),
            ValueError,
            "non-negative",
        ),
    ),
)
def test_pce_rejects_invalid_topology(
    operation: object,
    error: type[Exception],
    message: str,
) -> None:
    """Unsupported PCE scientific domains fail at construction."""

    with pytest.raises(error, match=message):
        operation()  # type: ignore[operator]


@pytest.mark.parametrize(
    ("values", "error", "message"),
    (
        ((0.2,), ValueError, "expected 2"),
        ((0.2, math.nan), ValueError, "finite"),
        ((0.2, 1.01), ValueError, r"\[-1, 1\]"),
        ((0.2, True), TypeError, "real numbers"),
    ),
)
def test_pce_rejects_invalid_expectation_coordinates(
    values: tuple[object, ...],
    error: type[Exception],
    message: str,
) -> None:
    """Expectation coordinates are complete, finite, and physically bounded."""

    encoding = PCEConverter(
        BinaryModel.from_ising({(0,): 1.0, (1,): 1.0}),
        correlator_order=2,
    )
    with pytest.raises(error, match=message):
        encoding.decode(values)  # type: ignore[arg-type]


def test_pce_fails_closed_for_missing_or_malformed_native_authority() -> None:
    """PCE never falls back to Python planning, evaluation, or decoding."""

    missing = BinaryModel.from_ising({(0,): 1.0})
    object.__setattr__(missing, "_native_model", SimpleNamespace())
    with pytest.raises(TypeError, match="Q7570"):
        PCEConverter(missing, correlator_order=1)

    malformed = BinaryModel.from_ising({(0,): 1.0, (1,): 1.0})
    object.__setattr__(
        malformed,
        "_native_model",
        SimpleNamespace(
            pauli_correlation_plan=lambda _order, _width: SimpleNamespace(
                width=1,
                words=[[(0, "X")], [(0, "X")]],
            )
        ),
    )
    with pytest.raises(TypeError, match="Q7575"):
        PCEConverter(malformed, correlator_order=1)

    encoding = PCEConverter(
        BinaryModel.from_ising({(0,): 1.0}),
        correlator_order=1,
    )
    object.__setattr__(
        encoding,
        "_native_plan",
        SimpleNamespace(
            relaxed_cost=lambda _values: "not-a-cost",
            decode=lambda _values: ([0], 1.0),
        ),
    )
    with pytest.raises(TypeError, match="Q7575"):
        encoding.relaxed_cost((0.5,))
    with pytest.raises(TypeError, match="Q7575"):
        encoding.decode((0.5,))


@pytest.mark.parametrize(
    ("variant", "capacity"),
    (
        (QRACVariant.QRAC21, 2),
        (QRACVariant.QRAC31, 3),
        (QRACVariant.QRAC32, 3),
    ),
)
def test_qrac_coloring_is_deterministic_independent_and_capacity_bounded(
    variant: QRACVariant,
    capacity: int,
) -> None:
    """Interacting variables never share one random-access code block."""

    model = BinaryModel.from_ising(
        {
            (0,): 1.0,
            (1,): 1.0,
            (2,): 1.0,
            (3,): 1.0,
            (0, 1): -1.0,
            (1, 2): -1.0,
            (2, 3): -1.0,
        }
    )
    encoding = QRACEncoding(model, variant)
    group_of = {
        variable: group_index
        for group_index, group in enumerate(encoding.groups)
        for variable in group
    }

    assert all(len(group) <= capacity for group in encoding.groups)
    assert group_of[0] != group_of[1]
    assert group_of[1] != group_of[2]
    assert group_of[2] != group_of[3]
    assert tuple(encoding.observable_by_variable) == model.variables
    assert all(
        observable.num_qubits == encoding.num_qubits
        for observable in encoding.observables
    )


def test_qrac21_linear_relaxation_uses_occupancy_scaling() -> None:
    """Two noninteracting spins share Z/X coordinates with sqrt(2) scale."""

    encoding = QRACEncoding(
        BinaryModel.from_ising({(4,): 2.0, (9,): -3.0}, constant=0.5),
        QRACVariant.QRAC21,
    )

    assert encoding.groups == ((4, 9),)
    assert encoding.num_qubits == 1
    assert encoding.observables == (qm.Z(0), qm.X(0))
    assert encoding.hamiltonian.constant.real == 0.5
    coefficient_by_pauli = {
        word.factors[0].pauli: coefficient.real
        for word, coefficient in encoding.hamiltonian.terms
    }
    assert coefficient_by_pauli[qm.Pauli.Z] == pytest.approx(2.0 * math.sqrt(2))
    assert coefficient_by_pauli[qm.Pauli.X] == pytest.approx(-3.0 * math.sqrt(2))


def test_qrac32_uses_two_qubit_prime_observables_for_shared_groups() -> None:
    """Three variables share normalized prime coordinates on two qubits."""

    encoding = QRACEncoding(
        BinaryModel.from_ising({(0,): 1.0, (1,): 1.0, (2,): 1.0}),
        QRACVariant.QRAC32,
    )

    assert encoding.groups == ((0, 1, 2),)
    assert encoding.num_qubits == 2
    assert all(observable.num_qubits == 2 for observable in encoding.observables)
    assert all(len(observable.terms) == 3 for observable in encoding.observables)
    assert encoding.hamiltonian.is_hermitian


def test_space_efficient_qrac_uses_z_for_same_qubit_interaction() -> None:
    """The sequential 2:1 encoding retains its special local product rule."""

    encoding = QRACEncoding(
        BinaryModel.from_ising({(0, 1): 2.0}),
        QRACVariant.SPACE_EFFICIENT,
    )

    assert encoding.groups == ((0, 1),)
    assert encoding.num_qubits == 1
    assert encoding.observables == (qm.X(0), qm.Y(0))
    assert encoding.hamiltonian.terms == (
        (
            qm.PauliWord((qm.PauliFactor(0, qm.Pauli.Z),)),
            complex(2.0 * math.sqrt(3.0)),
        ),
    )


def test_qrac_decode_aggregates_rounding_rows_in_the_original_domain() -> None:
    """Repeated rounded rows become occurrences instead of duplicate samples."""

    model = BinaryModel.from_hubo({(10,): 1.0, (10, 20): -2.0})
    encoding = QRACEncoding(model, QRACVariant.QRAC31)
    decoded = encoding.decode_many(((1, -1), (1, -1), (-1, 1)))

    assert decoded.vartype is VarType.BINARY
    assert decoded.total_occurrences == 3
    assert decoded.samples == (
        DecodedSample(((10, 0), (20, 1)), 0.0, 2),
        DecodedSample(((10, 1), (20, 0)), 1.0, 1),
    )
    sign_sample = encoding.sign_decode((0.2, -0.3)).samples[0]
    assert sign_sample.assignment == decoded.samples[0].assignment
    assert sign_sample.energy == decoded.samples[0].energy


def test_qrac_decode_composes_with_ommx_evaluation() -> None:
    """Rounded QRAC rows reuse the same original-problem evaluation boundary."""

    left = ommx.v1.DecisionVariable.binary(4)
    right = ommx.v1.DecisionVariable.binary(19)
    instance = ommx.v1.Instance.from_components(
        decision_variables=[left, right],
        objective=left + 2 * right,
        constraints=[],
        sense=ommx.v1.Instance.MINIMIZE,
    )
    converter = QRAOConverter(instance, variant=QRACVariant.QRAC21)
    decoded = converter.decode((-0.5, 0.0))
    assert isinstance(decoded, ommx.v1.SampleSet)
    assert set(decoded.sample_ids) == {0}
    solution = decoded.get(0)
    assert solution.state.entries == {4: 1, 19: 0}
    assert solution.objective == pytest.approx(1.0)


def test_qrac_pickle_reconstructs_its_native_plan() -> None:
    """Serialization persists the model and variant rather than a native handle."""

    encoding = QRACEncoding(
        BinaryModel.from_ising({(4,): 1.0, (9,): -2.0}),
        QRACVariant.QRAC21,
    )

    restored = pickle.loads(pickle.dumps(encoding))

    assert restored == encoding
    assert restored.sign_decode((0.25, -0.5)) == encoding.sign_decode((0.25, -0.5))


def test_qrac_fails_closed_for_missing_or_malformed_native_authority() -> None:
    """QRAC never selects Python grouping, observable, or decode semantics."""

    missing = BinaryModel.from_ising({(0,): 1.0})
    object.__setattr__(missing, "_native_model", SimpleNamespace())
    with pytest.raises(TypeError, match="Q7580"):
        QRACEncoding(missing)

    malformed = BinaryModel.from_ising({(0,): 1.0})
    object.__setattr__(
        malformed,
        "_native_model",
        SimpleNamespace(
            qrac_plan=lambda _variant: SimpleNamespace(
                width=1,
                max_decode_rows=1_000_000,
                max_decode_cells=10_000_000,
                groups=[[0], [0]],
                observables=[None],
                hamiltonian=None,
            )
        ),
    )
    with pytest.raises(TypeError, match="Q7587"):
        QRACEncoding(malformed)

    encoding = QRACEncoding(BinaryModel.from_ising({(0,): 1.0}))
    object.__setattr__(
        encoding,
        "_native_plan",
        SimpleNamespace(sign_decode=lambda _values: [([0], 0.0, 1)]),
    )
    with pytest.raises(TypeError, match="Q7587"):
        encoding.sign_decode((0.5,))
    bounded = QRACEncoding(BinaryModel.from_ising({(0,): 1.0}))
    with pytest.raises(ValueError, match="Q7585"):
        bounded.decode_many(range(1_000_001))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("operation", "error", "message"),
    (
        (
            lambda: QRACEncoding(
                BinaryModel.from_hubo({(0, 1, 2): 1.0}),
                QRACVariant.QRAC31,
            ),
            ValueError,
            "quadratic",
        ),
        (
            lambda: QRACEncoding(
                BinaryModel.from_ising({(0,): 1.0}),
                "3,1",  # type: ignore[arg-type]
            ),
            TypeError,
            "QRACVariant",
        ),
        (
            lambda: QRACEncoding(
                BinaryModel.from_ising({(0,): 1.0, (1,): 1.0}),
            ).decode((1, 0)),
            ValueError,
            r"-1 or \+1",
        ),
        (
            lambda: QRACEncoding(
                BinaryModel.from_ising({(0,): 1.0, (1,): 1.0}),
            ).sign_decode((0.0, math.inf)),
            ValueError,
            "finite",
        ),
    ),
)
def test_qrac_rejects_invalid_scientific_coordinates(
    operation: object,
    error: type[Exception],
    message: str,
) -> None:
    """QRAC topology and rounded coordinates fail closed."""

    with pytest.raises(error, match=message):
        operation()  # type: ignore[operator]


def _fqaoa_grid_instance(
    *,
    ids: tuple[int, int, int, int] = (0, 1, 2, 3),
    particles: int = 2,
) -> ommx.v1.Instance:
    """Build one two-site, two-orbital binary OMMX instance."""

    variables = [
        ommx.v1.DecisionVariable.binary(
            variable_id,
            name="x",
            subscripts=[site, orbital],
        )
        for variable_id, (site, orbital) in zip(
            ids,
            ((0, 0), (0, 1), (1, 0), (1, 1)),
            strict=True,
        )
    ]
    return ommx.v1.Instance.from_components(
        decision_variables=variables,
        objective=(
            variables[0]
            + 2 * variables[1]
            - variables[2]
            + 0.5 * variables[0] * variables[3]
        ),
        constraints=[(sum(variables) == particles).set_id(17)],
        sense=ommx.v1.Instance.MINIMIZE,
    )


def _fqaoa_vector_instance(
    indices=((2,), (0,), (1,)),
) -> ommx.v1.Instance:
    """Give the modes sparse IDs in a different order from their subscripts."""
    x = [
        ommx.v1.DecisionVariable.binary(i, name="x", subscripts=list(position))
        for i, position in zip((7, 40, 3), indices, strict=True)
    ]
    return ommx.v1.Instance.from_components(
        decision_variables=x,
        objective=x[0] - 2 * x[1],
        constraints=[(sum(x) == 1).set_id(17)],
        sense=ommx.v1.Instance.MINIMIZE,
    )


def _fqaoa_integer_instance(total=4) -> ommx.v1.Instance:
    """Use two sites whose variable IDs run opposite to their physical order."""
    x = ommx.v1.DecisionVariable.integer(40, lower=-1, upper=1, subscripts=[0])
    y = ommx.v1.DecisionVariable.integer(7, lower=2, upper=4, subscripts=[1])
    return ommx.v1.Instance.from_components(
        decision_variables=[x, y],
        objective=3 * x * x - 2 * x * y + y + 5,
        constraints=[(-2 * (x + y) == -2 * total).set_id(17)],
        sense=ommx.v1.Instance.MAXIMIZE,
    )


def _fqaoa_overlapping_arrays() -> ommx.v1.Instance:
    """Build an asymmetric mixed problem with tied indices and sparse IDs."""
    b = ommx.v1.DecisionVariable.binary(40, name="b", subscripts=[0])
    x = ommx.v1.DecisionVariable.integer(7, name="x", subscripts=[0], lower=-1, upper=2)
    return ommx.v1.Instance.from_components(
        decision_variables=[b, x],
        objective=3 * b - x,
        constraints=[b + x == 1],
        sense=ommx.v1.Instance.MINIMIZE,
    )


def test_fqaoa_integer_cost_matches_every_occupation_and_restores_original_ids():
    """Check the shifted sector, physical order and original maximization sense."""
    source = _fqaoa_integer_instance()
    snapshot = source.to_bytes()
    converter = FQAOAConverter(source)
    assert (converter.num_sites, converter.num_orbitals, converter.particles) == (
        2,
        2,
        3,
    )
    assert source.to_bytes() == snapshot
    assert FQAOAConverter(source, particles=3).model == converter.model
    with pytest.raises(ValueError, match="constraint 17"):
        FQAOAConverter(source, particles=4)
    with pytest.raises(ValueError, match="constraint 17"):
        converter.verify(_fqaoa_integer_instance(3))
    assert converter.particles == 3
    for bits in itertools.product((0, 1), repeat=4):
        x, y = -1 + bits[0] + bits[2], 2 + bits[1] + bits[3]
        expected = source.evaluate({40: x, 7: y}).objective
        assignment = dict(zip(converter.variable_order, bits, strict=True))
        assert converter.model.energy(assignment) == pytest.approx(-expected)
        h = converter.hamiltonian
        diagonal = h.constant.real + sum(
            coefficient.real * math.prod(1 - 2 * bits[f.index] for f in word.factors)
            for word, coefficient in h.terms
        )
        assert diagonal == pytest.approx(-expected)

    source.as_minimization_problem()
    record = qm.run(_empty_four_modes, on=qm.Reference(), shots=3, seed=7)
    samples = converter.decode(record)
    assert len(samples.sample_ids) == 3
    for i in samples.sample_ids:
        assert samples.get(i).state.entries == {40: -1, 7: 2}
        assert samples.objectives[i] == 14
        assert not samples.feasible[i]


def test_fqaoa_accepts_a_jijmodeling_integer_vector_directly() -> None:
    """The original integer problem owns the returned values and objective."""
    jm = pytest.importorskip("jijmodeling")
    problem = jm.Problem("Allocation")
    x = problem.IntegerVar("x", shape=(2,), lower_bound=0, upper_bound=2)
    problem += x[0] - 2 * x[1] + x[0] * x[1]
    problem += problem.Constraint("budget", x.sum() == 2)
    source = problem.eval({})
    converter = FQAOAConverter(source)
    assert (converter.num_sites, converter.num_orbitals, converter.particles) == (
        2,
        2,
        2,
    )
    record = qm.run(
        converter.program(),
        on=qm.Reference(),
        parameters={"hopping": 1.0, "gammas": (0.3,), "betas": (0.2,)},
        shots=32,
        seed=37,
    )
    samples = converter.decode(record)
    assert isinstance(samples, ommx.v1.SampleSet)
    assert len(samples.sample_ids) == 32
    assert all(samples.feasible.values())
    expected = Counter()
    for (a, b, c, d), count in record.result.counts.items():
        expected[a + c, b + d] += count
    ids = [v.id for v in sorted(source.decision_variables, key=lambda v: v.subscripts)]
    observed = Counter()
    for i in samples.sample_ids:
        state = samples.get(i).state.entries
        assert set(state) == set(ids)
        observed[state[ids[0]], state[ids[1]]] += 1
        assert sum(state.values()) == 2
        assert samples.objectives[i] == source.evaluate(state).objective
    assert observed == expected


@pytest.mark.parametrize("total", [-3, 1])
def test_fqaoa_mixed_bounds_need_no_padding(total):
    """Negative totals and the full sector work with unequal occupation widths."""
    x = ommx.v1.DecisionVariable.integer(0, lower=-3, upper=0, name="x")
    y = ommx.v1.DecisionVariable.binary(2, name="b")
    source = ommx.v1.Instance.from_components(
        decision_variables=[x, y],
        objective=x * y + 2 * x,
        constraints=[x + y == total],
        sense=ommx.v1.Instance.MINIMIZE,
    )
    converter = FQAOAConverter(source)
    assert converter.num_qubits == 4
    assert converter.variable_order[-1] == y.id
    assert converter.particles == total + 3
    record = qm.run(
        converter.program(),
        on=qm.Reference(),
        parameters={"hopping": 1.0, "gammas": (0.3,), "betas": (0.2,)},
        shots=4,
        seed=7,
    )
    samples = converter.decode(record)
    assert len(samples.sample_ids) == 4
    expected = {0: -3, 2: 0} if total == -3 else {0: 0, 2: 1}
    assert all(samples.get(i).state.entries == expected for i in samples.sample_ids)


@pytest.mark.parametrize("total", [0, 2.5, 6])
def test_fqaoa_rejects_unattainable_integer_totals(total):
    """Check the sum against both endpoints of the original integer domain."""
    with pytest.raises(ValueError, match="constraint 17"):
        FQAOAConverter(_fqaoa_integer_instance(total))


def test_fqaoa_only_requires_substitution_for_integer_encoding(monkeypatch):
    """Older OMMX versions still support binary inputs and give an upgrade path."""
    monkeypatch.delattr(ommx.v1.Instance, "substitute", raising=False)
    assert FQAOAConverter(_fqaoa_vector_instance()).particles == 1
    with pytest.raises(ImportError, match=r"Instance\.substitute.*ommx>=2\.6\.0,<3"):
        FQAOAConverter(_fqaoa_integer_instance())


def test_fqaoa_integer_sector_requires_a_total_or_explicit_occupation_count():
    """A relaxed equality does not select the sector or alter the objective."""
    source = _fqaoa_integer_instance()
    source.relax_constraint(17, "external")
    with pytest.raises(ValueError, match="particles"):
        FQAOAConverter(source)
    assert (
        FQAOAConverter(source, particles=3).model
        == FQAOAConverter(_fqaoa_integer_instance()).model
    )


def test_fqaoa_integer_mode_limit_specializes_without_simulation():
    """An empty sector needs no Givens rotations at the maximum mode count."""
    x = ommx.v1.DecisionVariable.integer(7, lower=0, upper=4096)
    source = ommx.v1.Instance.from_components(
        decision_variables=[x],
        objective=x,
        constraints=[x == 0],
        sense=ommx.v1.Instance.MINIMIZE,
    )
    converter = FQAOAConverter(source)
    assert converter.num_qubits == 4096
    assert converter.program().to_bytes()


def test_fqaoa_checks_integer_bounds_and_expansion_before_allocation():
    """Reject unbounded, oversized or high-degree substitutions at construction."""
    for upper, power, message in [
        (math.inf, 1, "finite"),
        (10**9, 1, "4096"),
        (1500, 2, "1[_,]?000[_,]?000"),
        (2, 3, "quadratic"),
    ]:
        x = ommx.v1.DecisionVariable.integer(3, lower=0, upper=upper)
        source = ommx.v1.Instance.from_components(
            decision_variables=[x],
            objective=math.prod([x] * power),
            constraints=[x == 1],
            sense=ommx.v1.Instance.MINIMIZE,
        )
        with pytest.raises(ValueError, match=message):
            FQAOAConverter(source)


def test_fqaoa_accepts_a_jijmodeling_vector_directly() -> None:
    """JijModeling supplies both the single-index layout and the total count."""
    jm = pytest.importorskip("jijmodeling")
    problem = jm.Problem("Selection")
    x = problem.BinaryVar("x", shape=(3,))
    problem += x[0] + 2 * x[1] - 0.5 * x[0] * x[2]
    problem += problem.Constraint("count", x.sum() == 2)
    converter = FQAOAConverter(problem.eval({}))
    assert converter.particles == 2
    record = qm.run(
        converter.program(layers=1),
        on=qm.Reference(),
        parameters={"hopping": 1.0, "gammas": (0.3,), "betas": (0.2,)},
        shots=32,
        seed=37,
    )
    samples = converter.decode(record)
    assert isinstance(samples, ommx.v1.SampleSet)
    assert len(samples.sample_ids) == 32
    assert all(samples.feasible.values())


def test_fqaoa_vector_matches_explicit_one_orbital_grid() -> None:
    """A vector and its column representation specialize to the same circuit."""
    source = _fqaoa_vector_instance()
    snapshot = source.to_bytes()
    inferred = FQAOAConverter(source)
    column = _fqaoa_vector_instance(((2, 0), (0, 0), (1, 0)))
    explicit = FQAOAConverter(column, particles=1)
    assert (inferred.particles, inferred.num_sites, inferred.num_orbitals) == (1, 3, 1)
    assert inferred.variable_order == (40, 3, 7)
    assert inferred.program().semantic_digest == explicit.program().semantic_digest
    assert FQAOAConverter(source, particles=1).variable_order == inferred.variable_order
    assert source.to_bytes() == snapshot
    with pytest.raises(ValueError, match="constraint 17"):
        inferred.verify(_fqaoa_grid_instance(particles=2))
    assert inferred.particles == 1


@pytest.mark.parametrize(
    ("indices", "order"),
    [
        (((0,), (1, 0), (2,)), (7, 40, 3)),
        (((0,), (1,), (1,)), (7, 3, 40)),
        (((0,), (1,), (3,)), (7, 40, 3)),
        (((0,), (1,), (-1,)), (3, 7, 40)),
        (((0, 1), (0, 0), (1, 0)), (40, 7, 3)),
        (((0, 0), (0, 0), (1, 1)), (7, 40, 3)),
        (((), (), ()), (3, 7, 40)),
    ],
)
def test_fqaoa_assigns_dense_modes_to_irregular_subscripts(indices, order) -> None:
    """OMMX subscripts need not form a rectangular mode layout."""
    converter = FQAOAConverter(_fqaoa_vector_instance(indices))
    assert (converter.num_sites, converter.num_orbitals) == (3, 1)
    assert converter.variable_order == order


def test_fqaoa_breaks_subscript_ties_by_name_before_id() -> None:
    """The binary b[0] precedes the three modes for x[0] despite its larger ID."""
    converter = FQAOAConverter(_fqaoa_overlapping_arrays())
    assert converter.variable_order[0] == 40
    assert (converter.num_sites, converter.num_orbitals) == (4, 1)


@pytest.mark.parametrize(
    ("left_width", "right_width"),
    [
        (1, 1),
        pytest.param(1, 3, marks=pytest.mark.backend_slow),
        pytest.param(2, 2, marks=pytest.mark.backend_slow),
    ],
)
def test_fqaoa_decodes_independent_jijmodeling_arrays(left_width, right_width):
    """Two named arrays can share subscripts without sharing measured modes."""
    jm = pytest.importorskip("jijmodeling")
    problem = jm.Problem("Allocation")

    def array(name, width):
        if width == 1:
            return problem.BinaryVar(name, shape=(2,))
        return problem.IntegerVar(name, shape=(2,), lower_bound=0, upper_bound=width)

    b = array("b", left_width)
    x = array("x", right_width)
    problem += b[0] - b[1] + 2 * x[0] - 3 * x[1]
    problem += problem.Constraint("total", b.sum() + x.sum() == 3)
    source = problem.eval({})
    snapshot = source.to_bytes()
    converter = FQAOAConverter(source)
    assert converter.particles == 3
    assert converter.num_qubits == 2 * (left_width + right_width)
    record = qm.run(
        converter.program(),
        on=qm.Reference(),
        parameters={"hopping": 1.0, "gammas": (0.3,), "betas": (0.2,)},
        shots=16,
        seed=37,
    )
    samples = converter.decode(record)
    ids = {(v.name, v.subscripts[0]): v.id for v in source.decision_variables}
    order = [ids["b", 0], ids["x", 0], ids["b", 1], ids["x", 1]]
    expected = Counter()
    for bits, count in record.result.counts.items():
        if left_width == right_width:
            values = tuple(sum(bits[i::4]) for i in range(4))
        else:
            values = (bits[0], sum(bits[1:4]), bits[4], sum(bits[5:8]))
        expected[values] += count
    observed = Counter()
    for i in samples.sample_ids:
        state = samples.get(i).state.entries
        assert set(state) == set(order)
        observed[tuple(state[j] for j in order)] += 1
        assert samples.feasible[i]
        assert samples.objectives[i] == source.evaluate(state).objective
    assert observed == expected
    assert source.to_bytes() == snapshot


@pytest.mark.parametrize(
    ("backend", "endpoint_name"),
    [
        ("reference", "Reference"),
        ("qiskit", "Aer"),
        pytest.param("cirq", "CirqSimulator", marks=pytest.mark.cirq),
        pytest.param("quri_parts", "Qulacs", marks=pytest.mark.quri_parts),
        pytest.param("braket", "BraketLocal", marks=pytest.mark.braket),
        pytest.param("cudaq", "CudaqLocal", marks=pytest.mark.cudaq),
        pytest.param("hugr", "Selene", marks=pytest.mark.hugr),
    ],
)
@pytest.mark.parametrize(
    "instance",
    [_fqaoa_vector_instance, _fqaoa_integer_instance, _fqaoa_overlapping_arrays],
)
def test_fqaoa_inferred_sector_executes_on_local_backends(
    backend, endpoint_name, instance
):
    """Two launches preserve the inferred count and decode in original ID order."""
    module = qm if backend == "reference" else import_module(f"qamomile.{backend}")
    endpoint = getattr(module, endpoint_name)()
    source = instance()
    converter = FQAOAConverter(source)
    compiled = qm.compile(converter.program(), to=endpoint.target)
    for gamma, beta in ((0.0, 0.0), (0.3, -0.2)):
        record = qm.run(
            compiled,
            on=endpoint,
            parameters={"hopping": 1.0, "gammas": (gamma,), "betas": (beta,)},
            shots=16,
            seed=None if backend == "braket" else 37,
        )
        assert record.artifact is compiled
        samples = converter.decode(record)
        assert len(samples.sample_ids) == 16
        assert all(samples.feasible.values())
        for i in samples.sample_ids:
            values = samples.get(i).state.entries
            assert set(values) == {v.id for v in source.decision_variables}
            assert samples.objectives[i] == source.evaluate(values).objective


@pytest.mark.parametrize(
    ("backend", "target", "dependency"),
    [
        pytest.param("qir", "QIR", "pyqir", marks=pytest.mark.qir),
        pytest.param("quration", "Quration", "pyqret", marks=pytest.mark.quration),
    ],
)
@pytest.mark.parametrize(
    "instance",
    [_fqaoa_vector_instance, _fqaoa_integer_instance, _fqaoa_overlapping_arrays],
)
def test_fqaoa_inference_keeps_runtime_angles_on_static_targets(
    backend, target, dependency, instance
):
    """Inferring the sector still leaves variational parameters for launch."""
    pytest.importorskip(dependency)
    integration = import_module(f"qamomile.{backend}")
    program = FQAOAConverter(instance()).program()
    with pytest.raises(qm.ArtifactError, match="parameterized_execution"):
        qm.compile(program, to=getattr(integration, target)())


def test_fqaoa_converter_closes_geometry_and_retains_runtime_coordinates() -> None:
    """The circuit cost uses physical order and excludes the particle penalty."""
    instance = _fqaoa_grid_instance(ids=(40, 7, 20, 3))
    converter = FQAOAConverter(instance, particles=2)
    program = converter.program(layers=2)
    runtime = tuple(
        p.name
        for p in program.entry.parameters
        if str(p.value.type).startswith("Param[")
    )
    assert runtime == ("hopping", "gammas", "betas")
    assert (converter.num_sites, converter.num_orbitals, converter.num_qubits) == (
        2,
        2,
        4,
    )
    assert converter.variable_order == (40, 20, 7, 3)
    assert qm.resources.logical(program).metric(
        qm.resources.logical_operation_count("quantum.pauli_evolution")
    ).numeric_enclosure() == (2, 2)
    for bits in itertools.product((0, 1), repeat=4):
        diagonal = converter.hamiltonian.constant.real + sum(
            coefficient.real * math.prod(1 - 2 * bits[f.index] for f in word.factors)
            for word, coefficient in converter.hamiltonian.terms
        )
        assignment = dict(zip(converter.variable_order, bits, strict=True))
        assert diagonal == pytest.approx(instance.evaluate(assignment).objective)
        assert diagonal == pytest.approx(converter.model.energy(assignment))


@pytest.mark.parametrize("seed", (None, 0, 9))
def test_fqaoa_decodes_sparse_ids_to_model_and_ommx(seed) -> None:
    """One physical measurement record can be read through either domain."""
    instance = _fqaoa_grid_instance(ids=(40, 7, 20, 3))
    converter = FQAOAConverter(instance, particles=2)
    model_converter = FQAOAConverter(
        converter.model,
        particles=2,
        layout={40: (0, 0), 7: (0, 1), 20: (1, 0), 3: (1, 1)},
    )
    record = qm.run(
        converter.program(),
        on=qm.Reference(),
        shots=12,
        seed=seed,
        parameters={"gammas": (0.0,), "betas": (0.0,), "hopping": 0.0},
    )
    distribution = model_converter.decode(record)
    solutions = converter.decode(record)
    assert len(solutions.sample_ids) == distribution.total_occurrences == 12
    assert all(solutions.feasible.values())
    by_assignment = {
        tuple(row.values[i] for i in converter.variable_order): row.occurrences
        for row in distribution.samples
    }
    assert by_assignment == record.result.counts
    for row in distribution.samples:
        assert row.energy == pytest.approx(
            instance.evaluate(dict(row.values)).objective
        )


@qm.qkernel
def _empty_four_modes() -> qm.Shot[qm.Bits[4]]:
    """Supply a known occupation row outside the requested particle sector."""
    return qm.measure(qm.qubits(4))


def test_fqaoa_reports_occupations_outside_the_particle_sector() -> None:
    """Decoded measurements retain noise or custom-state constraint violations."""
    converter = FQAOAConverter(_fqaoa_grid_instance(), particles=2)
    record = qm.run(_empty_four_modes, on=qm.Reference(), shots=2, seed=3)
    evaluated = converter.decode(record)
    assert evaluated.feasible == {0: False, 1: False}
    assert evaluated.objectives == {0: 0.0, 1: 0.0}


def test_fqaoa_one_particle_givens_preparation_is_uniform_on_the_ring() -> None:
    """The one-particle initial orbital has uniform single-mode marginals."""
    converter = FQAOAConverter(_fqaoa_grid_instance(particles=1), particles=1)
    record = qm.run(
        converter.program(),
        on=qm.Reference(),
        parameters={
            "gammas": (0.0,),
            "betas": (0.0,),
            "hopping": 0.0,
        },
        shots=128,
        seed=23,
    )
    for i in range(converter.num_qubits):
        occupied = sum(n for bits, n in record.result.counts.items() if bits[i])
        assert abs(occupied / 128 - 0.25) <= 6.0 * math.sqrt(0.25 * 0.75 / 128)


@pytest.mark.parametrize("particles", (0, 4))
def test_fqaoa_extreme_sectors_stay_in_their_initial_state(particles) -> None:
    """The empty and full sectors support a program with no preparation rotations."""
    converter = FQAOAConverter(_fqaoa_grid_instance(particles=particles))
    converter.verify(_fqaoa_grid_instance(particles=particles))
    with pytest.raises(ValueError, match="constraint 17"):
        converter.verify(_fqaoa_grid_instance(particles=1))
    assert converter.particles == particles
    record = qm.run(
        converter.program(),
        on=qm.Reference(),
        parameters={
            "gammas": (0.0,),
            "betas": (0.0,),
            "hopping": 0.0,
        },
        shots=4,
        seed=2,
    )
    assert record.result.counts == {(int(particles != 0),) * 4: 4}


def test_fqaoa_rejects_unknown_constraints_and_particle_mismatch() -> None:
    """Only the configured cardinality may be left active during conversion."""
    grid = _fqaoa_grid_instance()
    with pytest.raises(ValueError, match="cardinality constraint 17"):
        FQAOAConverter(grid, particles=1)
    x = list(grid.decision_variables)
    for c in [
        x[0] + x[1] <= 1,
        x[0] + x[1] == 1,
        2 * x[0] + x[1] + x[2] + x[3] == 2,
        sum(x) == 1.5,
        sum(x) == -1,
        sum(x) == 5,
    ]:
        instance = ommx.v1.Instance.from_components(
            decision_variables=x,
            objective=grid.objective,
            constraints=[c.set_id(9)],
            sense=ommx.v1.Instance.MINIMIZE,
        )
        with pytest.raises(ValueError, match="constraint 9"):
            FQAOAConverter(instance, particles=2)
        with pytest.raises(ValueError, match="constraint 9"):
            FQAOAConverter(instance)
    scaled = ommx.v1.Instance.from_components(
        decision_variables=x,
        objective=grid.objective,
        constraints=[(-2 * sum(x) == -4).set_id(9)],
        sense=ommx.v1.Instance.MINIMIZE,
    )
    assert FQAOAConverter(scaled).model == FQAOAConverter(grid, particles=2).model


def test_fqaoa_inference_checks_every_active_equality() -> None:
    """Equivalent constraints agree, but a second incompatible row is an error."""
    grid = _fqaoa_grid_instance()
    x = grid.decision_variables
    for count in (2, 3):
        instance = ommx.v1.Instance.from_components(
            decision_variables=x,
            objective=grid.objective,
            constraints=[*grid.constraints, (-2 * sum(x) == -2 * count).set_id(23)],
            sense=grid.sense,
        )
        if count == 2:
            assert FQAOAConverter(instance).particles == 2
        else:
            with pytest.raises(ValueError, match="constraint (17|23)"):
                FQAOAConverter(instance)


def test_fqaoa_requires_particles_without_an_active_equality() -> None:
    """Neither an objective nor a relaxed equality selects a particle sector."""
    source = _fqaoa_vector_instance()
    source.relax_constraint(17, "external")
    with pytest.raises(ValueError, match="particles"):
        FQAOAConverter(source)
    model = FQAOAConverter(source, particles=1).model
    with pytest.raises(ValueError, match="particles"):
        FQAOAConverter(model, layout={40: (0, 0), 3: (1, 0), 7: (2, 0)})


@pytest.mark.parametrize("particles", [None, 2])
def test_fqaoa_scaled_integer_total_is_independent_of_site_order(particles):
    """Equivalent occupations can have different floating-point residuals."""
    weight = 10_000_000_000.1
    for i, j in [(0, 1), (1, 0)]:
        x = ommx.v1.DecisionVariable.integer(0, lower=-1, upper=1, subscripts=[i])
        y = ommx.v1.DecisionVariable.integer(1, lower=1, upper=3, subscripts=[j])
        source = ommx.v1.Instance.from_components(
            decision_variables=[x, y],
            objective=x - y,
            constraints=[weight * (x + y) == weight * 2],
            sense=ommx.v1.Instance.MINIMIZE,
        )
        assert FQAOAConverter(source, particles=particles).particles == 2


@pytest.mark.parametrize("particles", [None, 3])
def test_fqaoa_uses_ommx_feasibility_for_scaled_cardinality_roundoff(particles) -> None:
    """Require both an integral target and a small residual in the original units."""
    grid = _fqaoa_grid_instance()
    variables = grid.decision_variables

    def instance(weight, target):
        return ommx.v1.Instance.from_components(
            decision_variables=variables,
            objective=grid.objective,
            constraints=[(weight * sum(variables) == target).set_id(22)],
            sense=ommx.v1.Instance.MINIMIZE,
        )

    assert FQAOAConverter(instance(0.1, 0.3), particles=particles).particles == 3
    with pytest.raises(ValueError, match="constraint 22"):
        FQAOAConverter(instance(1e-12, 1.5e-12), particles=particles)
    scaled = instance(1e15, math.nextafter(3e15, math.inf))
    with pytest.raises(ValueError, match="constraint 22"):
        FQAOAConverter(scaled, particles=particles)
    previous = ommx.get_default_atol()
    try:
        ommx.set_default_atol(0.5)
        with pytest.raises(ValueError, match="constraint 22"):
            FQAOAConverter(scaled, particles=particles)
        ommx.set_default_atol(math.nextafter(0.5, math.inf))
        assert FQAOAConverter(scaled, particles=particles).particles == 3
    finally:
        ommx.set_default_atol(previous)


def test_fqaoa_verify_uses_the_configured_layout_and_particle_sector() -> None:
    """Verifying another source checks coordinates without changing the compiled layout."""
    layout = {4: (1, 0), 7: (0, 0)}
    model = BinaryModel.from_hubo({(4, 7): 1.0})
    converter = FQAOAConverter(model, particles=1, layout=layout)
    layout.clear()
    converter.verify(model)
    assert converter.variable_order == (7, 4)
    with pytest.raises(ValueError, match="layout for every model variable"):
        converter.verify(BinaryModel.from_hubo({(4, 9): 1.0}))
    x = [ommx.v1.DecisionVariable.binary(i) for i in (4, 7)]
    unsited = ommx.v1.Instance.from_components(
        decision_variables=x,
        objective=x[0] + x[1],
        constraints=[],
        sense=ommx.v1.Instance.MINIMIZE,
    )
    grid = FQAOAConverter(_fqaoa_grid_instance(), particles=2)
    grid.verify(unsited)
    assert grid.variable_order == (0, 2, 1, 3)


def test_fqaoa_uses_binary_cost_degree_and_independent_occupations() -> None:
    """Binary powers simplify before planning, while each mode must be an independent bit."""
    x, y, z = [ommx.v1.DecisionVariable.binary(i, subscripts=[i, 0]) for i in range(3)]

    def instance(cost):
        return ommx.v1.Instance.from_components(
            decision_variables=[x, y, z],
            objective=cost,
            constraints=[],
            sense=ommx.v1.Instance.MINIMIZE,
        )

    source = instance(x * x * x + y)
    assert FQAOAConverter(source, particles=1).model.order == 1
    assert source.objective.degree() == 3
    with pytest.raises(ValueError, match="quadratic or linear"):
        FQAOAConverter(instance(x * y * z), particles=1)
    with pytest.raises(ValueError, match="fixed or dependent"):
        FQAOAConverter(source.partial_evaluate({1: 0}), particles=1)
    prepared = instance(x * x * x + (1 - x))
    encoded = instance_pb2.Instance.FromString(prepared.to_bytes())
    encoded.decision_variable_dependency[1].ParseFromString(
        ommx.v1.Function(1 - x).to_bytes()
    )
    dependent = ommx.v1.Instance.from_bytes(encoded.SerializeToString())
    with pytest.raises(ValueError, match="fixed or dependent"):
        FQAOAConverter(dependent, particles=1)


@pytest.mark.parametrize(
    ("particles", "layers", "error", "message"),
    (
        (True, 1, TypeError, "integer"),
        (-1, 1, ValueError, "between zero"),
        (5, 1, ValueError, "between zero"),
        (2, 0, ValueError, "positive"),
        (2, True, TypeError, "integer"),
    ),
)
def test_fqaoa_rejects_invalid_static_coordinates(
    particles, layers, error, message
) -> None:
    """Invalid particle sectors and topology fail during construction."""
    with pytest.raises(error, match=message):
        FQAOAConverter(_fqaoa_grid_instance(), particles=particles).program(
            layers=layers
        )


def test_fqaoa_requires_a_complete_rectangular_layout() -> None:
    """A binary model needs one grid position per decision variable."""
    model = BinaryModel.from_hubo({(4, 7): 1.0})
    for layout in [None, {4: (0, 0)}, {4: (0, 0), 7: (0, 0)}, {4: (0, 0), 7: (2, 0)}]:
        with pytest.raises(ValueError, match="layout|rectangular"):
            FQAOAConverter(model, particles=1, layout=layout)


def test_fqaoa_requires_a_valid_native_plan_and_decode_projection() -> None:
    """The Python facade rejects incomplete or unavailable native projections."""
    layout = {7: (1, 0), 40: (0, 0)}
    missing = BinaryModel.from_hubo({(7, 40): 1.0})
    object.__setattr__(missing, "_native_model", SimpleNamespace())
    with pytest.raises(TypeError, match="Q7590"):
        FQAOAConverter(missing, particles=1, layout=layout)
    object.__setattr__(
        missing,
        "_native_model",
        SimpleNamespace(fqaoa_plan=lambda *_: SimpleNamespace(variable_order=[0, 0])),
    )
    with pytest.raises(TypeError, match="Q7590"):
        FQAOAConverter(missing, particles=1, layout=layout)

    converter = FQAOAConverter(_fqaoa_grid_instance(), particles=2)
    record = qm.run(_empty_four_modes, on=qm.Reference(), shots=1, seed=1)
    object.__setattr__(
        converter, "_native_plan", SimpleNamespace(decode=lambda _: [([0], 0.0, 1)])
    )
    with pytest.raises(TypeError, match="Q7590"):
        converter.decode(record)
