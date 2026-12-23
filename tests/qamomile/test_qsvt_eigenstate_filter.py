"""Native-model QSVT filtering preserves energy units and typed samples."""

from __future__ import annotations

import itertools
import math
from dataclasses import replace
from importlib import import_module

import ommx.v1
import pytest

import qamomile as qm
from qamomile.optimization import (
    BinaryModel,
    QSVTEigenstateFilterConverter,
    VarType,
)
from qamomile.persistence import deserialize, serialize
from qamomile.stdlib import (
    QSVTPhases,
    pauli_block_encoding,
    qsvt_filter_projector,
    signals,
)
from qamomile.stdlib.qsvt import synthesize_qsvt_polynomial

from .test_qsvt_filter_stdlib import exercise_qsvt_filter_backend


def _sparse_model():
    """Retain an unused variable and a nonzero BINARY-to-SPIN offset."""

    return BinaryModel.from_hubo({(7,): 2.0}, constant=-0.5, variables=(101, 7))


def _linear_phases() -> QSVTPhases:
    """Encode the independently known Wx polynomial p(x)=x."""

    return QSVTPhases.from_qsp_wx((0.0, 0.0))


def _expected_weights(model, mu):
    """Compute success weights directly from original problem energies."""

    scale = pauli_block_encoding(model.hamiltonian - mu).normalization
    return {
        bits: ((1.0 - (model.energy(bits) - mu) / scale) / 2.0) ** 2
        / (1 << model.num_variables)
        for bits in itertools.product((0, 1), repeat=model.num_variables)
    }


def _uniform_filter_state(filtered):
    """Expose the same coherent projector for the expectation execution path."""

    transform = filtered.unitary
    width = filtered.total_width
    signal_width = filtered.signal_width
    system_width = filtered.system_width

    @qm.qkernel
    def state() -> qm.Q[qm.Bits[width]]:  # type: ignore[valid-type]
        """Prepare a uniform problem input and keep every coherent flag."""

        flags, system = qm.split_at(qm.qubits(width), signal_width)
        for index in range(system_width):
            system = qm.h(system, target=index)
        return transform(qm.concat(flags, system))

    return state


def _zero_signal_projector(filtered) -> qm.Hamiltonian:
    """Expand the complete all-zero flag projector in commuting Z words."""

    observable = qm.Hamiltonian.identity(1.0, num_qubits=filtered.total_width)
    for index in range(filtered.signal_width):
        observable = observable * (qm.Hamiltonian.identity(0.5) + 0.5 * qm.Z(index))
    return observable


@pytest.mark.parametrize("mu", (-0.25, 0.75))
@pytest.mark.parametrize("seed", (None, 0, 31))
def test_filter_threshold_uses_original_energy_units_and_immutable_model(mu, seed):
    """Offsets, either shift sign, sparse IDs, and domain survive composition."""

    model = _sparse_model()
    original = model.to_bytes()
    conv = QSVTEigenstateFilterConverter(model)
    program = conv.program(mu=mu, phases=_linear_phases())
    assert conv.model is model
    assert model.to_bytes() == original
    assert model.variables == (7, 101)
    assert model.vartype is VarType.BINARY
    assert "quantum.qsvt" not in program.inspect()

    endpoint = qm.Reference()
    compiled = qm.compile(program, to=endpoint.target)
    record = qm.run(compiled, on=endpoint, shots=128, seed=seed)
    assert record.invocation.seed == seed
    assert record.artifact is compiled
    success = signals.estimate_success(record.result)
    assert success.shots == record.result.shots == 128
    conv.program(mu=mu + 0.25, phases=_linear_phases())
    samples = conv.decode(record)
    assert samples is not None
    assert samples.vartype is VarType.BINARY
    assert samples.total_occurrences == success.successes
    weights = _expected_weights(model, mu)
    for sample in samples.samples:
        assert tuple(variable for variable, _ in sample.assignment) == (7, 101)
        assert sample.energy == model.energy(sample.values)
        bits = tuple(sample.values[variable] for variable in model.variables)
        expected = weights[bits]
        assert (
            abs(sample.occurrences / 128 - expected)
            <= 6 * math.sqrt(expected * (1 - expected) / 128) + 1 / 128
        )
    restored = deserialize(serialize(compiled))
    assert qm.execute(restored, on=endpoint, shots=4, seed=9).width == 3


def test_filter_accepts_a_native_certified_polynomial():
    """A bounded nontrivial polynomial reaches the ordinary compiler path."""

    polynomial = synthesize_qsvt_polynomial((0.0, 0.2))
    conv = QSVTEigenstateFilterConverter(_sparse_model())
    endpoint = qm.Reference()
    record = qm.run(
        conv.program(mu=0.5, polynomial=polynomial), on=endpoint, shots=128, seed=12
    )
    observed = signals.estimate_success(record.result).probability
    # At mu=offset the normalized eigenvalues are +/-1, so p(x)=0.2*x.
    assert observed == pytest.approx(((0.4**2) + (0.6**2)) / 2, abs=0.10)


def test_filter_successes_compose_with_original_ommx_evaluation():
    """Filtering and original constrained-problem evaluation remain separate."""

    left = ommx.v1.DecisionVariable.binary(7)
    right = ommx.v1.DecisionVariable.binary(101)
    instance = ommx.v1.Instance.from_components(
        decision_variables=[left, right],
        objective=-2.0 * left + 0.75 * right + 3.0,
        constraints=[(left + right == 1).set_id(9)],
        sense=ommx.v1.Instance.MINIMIZE,
    )
    original = instance.to_bytes()
    with pytest.raises(ValueError, match="9"):
        QSVTEigenstateFilterConverter(instance)
    parametric = instance.uniform_penalty_method()
    prepared = parametric.with_parameters({parametric.parameters[0].id: 2.0})
    conv = QSVTEigenstateFilterConverter(prepared)
    record = qm.run(
        conv.program(mu=2.0, phases=_linear_phases()),
        on=qm.Reference(),
        shots=128,
        seed=23,
    )
    assert instance.to_bytes() == original
    samples = conv.decode(record)
    assert isinstance(samples, ommx.v1.SampleSet)
    assert len(samples.sample_ids) == signals.estimate_success(record.result).successes
    for sample_id in samples.sample_ids:
        solution = samples.get(sample_id)
        state = solution.decision_variables_df["value"].to_dict()
        assert solution.objective == prepared.evaluate(state).objective
        assert solution.feasible == instance.evaluate(state).feasible


def test_filter_no_success_is_explicit_and_rejects_untyped_or_wrong_width_results():
    """Failure shots stay in the denominator without inventing decoded rows."""

    conv = QSVTEigenstateFilterConverter(_sparse_model())
    record = qm.run(
        conv.program(mu=0.75, phases=_linear_phases()),
        on=qm.Reference(),
        shots=4,
        seed=19,
    )
    failures = replace(record.result, _counts=(((0, 1, 0), 4),))
    assert signals.estimate_success(failures).successes == 0
    assert conv.decode(replace(record, result=failures)) is None
    untyped = qm.SampleResult.from_counts(backend="test", counts={(1, 0, 1): 4})
    with pytest.raises(TypeError):
        conv.decode(replace(record, result=untyped))
    wrong_width = replace(record.result, _counts=(((1, 0), 4),))
    with pytest.raises(ValueError, match="payload width"):
        conv.decode(replace(record, result=wrong_width))


def test_filter_decodes_spin_values():
    """SPIN payloads use original variable IDs."""

    model = BinaryModel.from_ising({(23,): 1.0}, variables=(23, 81))
    conv = QSVTEigenstateFilterConverter(model)
    record = qm.run(
        conv.program(mu=0.0, phases=_linear_phases()),
        on=qm.Reference(),
        shots=64,
        seed=13,
    )
    samples = conv.decode(record)
    assert samples is not None
    assert samples.vartype is VarType.SPIN
    assert all(sample.values[23] == -1 for sample in samples.samples)
    assert all(set(sample.values) == {23, 81} for sample in samples.samples)
    assert all(sample.energy == -1.0 for sample in samples.samples)


@pytest.mark.parametrize(("mu", "probability"), ((1.0, 0.0), (2.0, 0.25), (3.0, 1.0)))
def test_filter_constant_objective_handles_zero_and_identity_blocks(mu, probability):
    """Constant models retain disconnected variables and can accept no shots."""

    model = BinaryModel.from_ising({}, constant=2.0, variables=(71,))
    conv = QSVTEigenstateFilterConverter(model)
    record = qm.run(
        conv.program(mu=mu, phases=_linear_phases()),
        on=qm.Reference(),
        shots=64,
        seed=21,
    )
    success = signals.estimate_success(record.result)
    samples = conv.decode(record)
    assert success.probability == pytest.approx(probability, abs=0.15)
    if probability == 0.0:
        assert success.successes == 0
        assert samples is None
    else:
        assert samples is not None
        assert samples.total_occurrences == success.successes
        assert all(tuple(sample.values) == (71,) for sample in samples.samples)
        assert all(sample.energy == 2.0 for sample in samples.samples)


@pytest.mark.parametrize(
    ("mu", "error"),
    (
        (True, TypeError),
        ("0.5", TypeError),
        (math.inf, ValueError),
        (math.nan, ValueError),
    ),
)
def test_filter_rejects_invalid_threshold_before_building_a_program(mu, error):
    """Threshold type and finiteness are checked in original model units."""

    with pytest.raises(error, match="mu"):
        QSVTEigenstateFilterConverter(_sparse_model()).program(
            mu=mu, phases=_linear_phases()
        )


@pytest.fixture(scope="module")
def filter_witness():
    """Close one source program once for every local backend integration."""

    conv = QSVTEigenstateFilterConverter(_sparse_model())
    shifted = pauli_block_encoding(conv.model.hamiltonian - 0.75)
    filtered = qsvt_filter_projector(shifted, phases=_linear_phases())
    return (
        conv,
        conv.program(mu=0.75, phases=_linear_phases()),
        filtered,
        _uniform_filter_state(filtered).specialize(),
    )


_BACKENDS = [
    ("reference", "qamomile", "Reference", None),
    ("qiskit", "qamomile.qiskit", "Aer", "qiskit_aer"),
    pytest.param(
        "cirq", "qamomile.cirq", "CirqSimulator", "cirq", marks=pytest.mark.cirq
    ),
    pytest.param(
        "quri_parts",
        "qamomile.quri_parts",
        "Qulacs",
        "qulacs",
        marks=pytest.mark.quri_parts,
    ),
    pytest.param(
        "cudaq", "qamomile.cudaq", "CudaqLocal", "cudaq", marks=pytest.mark.cudaq
    ),
    pytest.param(
        "braket",
        "qamomile.braket",
        "BraketLocal",
        "braket.circuits",
        marks=pytest.mark.braket,
    ),
    pytest.param(
        "hugr", "qamomile.hugr", "Selene", "selene_sim", marks=pytest.mark.hugr
    ),
    pytest.param(
        "quration",
        "qamomile.quration",
        "QurationLocal",
        "pyqret",
        marks=pytest.mark.quration,
    ),
]


@pytest.mark.backend_slow
@pytest.mark.parametrize(
    ("backend", "module", "endpoint_name", "dependency"), _BACKENDS[:6]
)
def test_filter_same_source_executes_sampling_and_expectation_across_backends(
    filter_witness, backend, module, endpoint_name, dependency
):
    """Each local integration executes both paths against analytic p(x)=x.

    The shared witness uses five qubits, degree one, and at most 512 shots.
    Commuting grouping measures the complete signal projector in one basis.
    """

    if dependency:
        pytest.importorskip(dependency)
    endpoint = getattr(import_module(module), endpoint_name)()
    conv, program, filtered, state_program = filter_witness
    expected = sum(_expected_weights(conv.model, 0.75).values())
    tolerance = 6.0 * math.sqrt(expected * (1.0 - expected) / 512)
    compiled = qm.compile(program, to=endpoint.target)
    seed = None if backend == "braket" else 0
    record = qm.run(compiled, on=endpoint, shots=512, seed=seed)
    success = signals.estimate_success(record.result)
    samples = conv.decode(record)
    assert record.artifact is compiled
    assert success.shots == 512
    assert abs(success.probability - expected) <= tolerance
    assert samples is not None
    assert samples.total_occurrences == success.successes
    assert all(
        sample.energy == conv.model.energy(sample.values) for sample in samples.samples
    )
    observed = qm.expectation(
        state_program,
        _zero_signal_projector(filtered),
        on=endpoint,
        shots=512,
        seed=seed,
        grouping="qwc",
    )
    assert abs(observed.value - expected) <= tolerance


@pytest.mark.backend_slow
@pytest.mark.parametrize(
    ("backend", "module", "endpoint_name", "dependency"), _BACKENDS[:-1]
)
def test_filter_pauli_source_executes_across_capable_local_backends(
    backend, module, endpoint_name, dependency
):
    """The same Pauli filter executes typed samples and exact expectations."""

    if dependency:
        pytest.importorskip(dependency)
    endpoint = getattr(import_module(module), endpoint_name)()
    exercise_qsvt_filter_backend(endpoint=endpoint)


@pytest.mark.parametrize(
    ("backend", "module", "dependency", "code"),
    (
        pytest.param("hugr", "qamomile.hugr", "hugr", "Q8660", marks=pytest.mark.hugr),
        pytest.param(
            "quration",
            "qamomile.quration",
            "pyqret",
            "Q8904",
            marks=pytest.mark.quration,
        ),
    ),
)
def test_filter_shifted_lcu_rejects_unsupported_nested_controls(
    filter_witness, backend, module, dependency, code
):
    """LCU preparation under nested controls fails closed on restricted targets.

    Direct HUGR rejects multiply controlled RY. Quration rejects three controls
    on phase gates, including those in the simpler Pauli witness.
    """

    pytest.importorskip(dependency)
    integration = import_module(module)
    target = integration.Hugr() if backend == "hugr" else integration.Quration()
    _, program, _, _ = filter_witness
    with pytest.raises(qm.CapabilityError, match=code):
        qm.compile(program, to=target)


@pytest.mark.quration
def test_filter_pauli_source_rejects_unsupported_quration_phase_controls():
    """Even zero-angle nested phases exceed Quration's declared control profile."""

    pytest.importorskip("pyqret")
    from qamomile.quration import QurationLocal

    with pytest.raises(qm.CapabilityError, match="Q8904.*at most two controls"):
        exercise_qsvt_filter_backend(endpoint=QurationLocal())


def test_filter_uses_minimization_cutoff_for_ommx_maximization():
    """The linear filter selects the score above 10.5 and restores that score."""
    variable = ommx.v1.DecisionVariable.binary(7)
    instance = ommx.v1.Instance.from_components(
        decision_variables=[variable],
        objective=10 + variable,
        constraints=[],
        sense=ommx.v1.Instance.MAXIMIZE,
    )
    conv = QSVTEigenstateFilterConverter(instance)
    record = qm.run(
        conv.program(mu=-10.5, phases=_linear_phases()),
        on=qm.Reference(),
        shots=128,
        seed=29,
    )
    decoded = conv.decode(record)
    assert decoded is not None
    assert len(decoded.sample_ids) == signals.estimate_success(record.result).successes
    assert all(decoded.get(i).objective == 11 for i in decoded.sample_ids)
