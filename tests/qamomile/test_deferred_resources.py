"""Compilation defers optional resource detail without changing its value."""

import pickle
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace

import pytest

import qamomile as qm
from qamomile._native import compiler as native
from qamomile.compilation import OptimizationPipeline
from qamomile.persistence import deserialize, serialize

SOURCE = """import qamomile as qm
@qm.qkernel
def sample(theta: qm.Param[qm.Real]) -> qm.Shot[qm.Bits[1]]:
    q = qm.qubits(1)
    q = qm.rx(q, theta)
    return qm.measure(q)
"""


def _source():
    """Use the same small unbound source for eager and deferred paths."""
    return qm.build_source(SOURCE).specialize("sample")


def test_compile_defers_cost_projection_and_execution_preserves_meaning(monkeypatch):
    """Native semantic verification stays eager; observed costs are reused."""
    original = native.inspect_symbolic_logical_counts
    calls = []

    def inspect(source):
        calls.append(source)
        return original(source)

    monkeypatch.setattr(native, "inspect_symbolic_logical_counts", inspect)
    program = _source()
    artifact = qm.compile(
        program,
        to=qm.Reference(),
        optimizer=OptimizationPipeline.multilevel(family=False),
    )
    assert calls == []
    assert "deferred" in repr(artifact.report.resources)
    study = artifact.report.resources
    assert study.metric(qm.resources.LOGICAL_GATES).numeric_enclosure() == (1, 1)
    assert len(calls) == 1
    # The bounded simulator fixture also observes width resources at launch.
    result = qm.execute(artifact, on=qm.Reference(), parameters={"theta": 0.0}, shots=4)
    assert result.counts == {(0,): 4}
    assert study.trace.children
    study.to_bytes()
    assert len(calls) == 1


def test_emission_metrics_are_immediate_and_full_study_matches_eager(monkeypatch):
    """SDK facts, source-local explanations and canonical bytes stay identical."""
    from qamomile.qiskit import Qiskit

    program = _source()
    target = Qiskit(basis_gates=("rx", "rz", "cx"))
    eager = qm.compile(
        qm.resources.logical(program),
        to=target,
        optimizer=OptimizationPipeline.multilevel(family=False),
    ).report.resources
    calls = []
    original = native.inspect_symbolic_logical_counts

    def inspect(source):
        calls.append(source)
        return original(source)

    monkeypatch.setattr(native, "inspect_symbolic_logical_counts", inspect)
    artifact = qm.compile(
        program, to=target, optimizer=OptimizationPipeline.multilevel(family=False)
    )
    study = artifact.report.resources
    assert calls == []
    emitted = study.metric(qm.resources.EMITTED_INSTRUCTIONS)
    assert emitted == eager.metric(qm.resources.EMITTED_INSTRUCTIONS)
    assert study.semantic_digest == program.semantic_digest
    assert calls == []
    assert study.to_bytes() == eager.to_bytes()
    assert study == eager and eager == study
    assert study.trace == eager.trace
    assert study.digest == eager.digest
    assert study.contributions(qm.resources.LOGICAL_GATES) == eager.contributions(
        qm.resources.LOGICAL_GATES
    )
    assert len(calls) == 1
    restored = deserialize(serialize(artifact))
    assert restored.report.resources == eager


def test_dataclass_replacement_pickle_hash_and_immutability():
    """Existing ResourceStudy value operations resolve ordinary canonical data."""
    program = _source()
    eager = qm.resources.logical(program)
    study = qm.compile(program, to=qm.Reference()).report.resources
    replaced = replace(study, derivations=(*study.derivations, "example"))
    assert replaced == replace(eager, derivations=(*eager.derivations, "example"))
    assert hash(study) == hash(eager)
    assert pickle.loads(pickle.dumps(study)) == eager
    for name, value in [("metrics", ()), ("_ready", None)]:
        with pytest.raises(FrozenInstanceError):
            setattr(study, name, value)


def test_resource_diagnostics_are_deferred_and_failed_projection_is_retryable(
    monkeypatch,
):
    """Optional-analysis errors appear on observation, never as zero-cost facts."""
    original = native.inspect_symbolic_logical_counts

    def unavailable(source):
        raise ValueError("Q4233: resource-expression diagnostic probe")

    monkeypatch.setattr(native, "inspect_symbolic_logical_counts", unavailable)
    program = _source()
    with pytest.raises(qm.CapabilityError, match="Q4233"):
        qm.resources.logical(program)
    study = qm.compile(program, to=qm.Reference()).report.resources
    with pytest.raises(qm.CapabilityError, match="Q4233"):
        study.metric(qm.resources.LOGICAL_GATES)
    monkeypatch.setattr(native, "inspect_symbolic_logical_counts", original)
    assert study.metric(qm.resources.LOGICAL_GATES).numeric_enclosure() == (1, 1)


def test_missing_native_analysis_capability_still_fails_closed(monkeypatch):
    """Deferral cannot mint a report under an incompatible native distribution."""
    program = _source()
    monkeypatch.setattr(native, "inspect_symbolic_logical_counts", None)
    with pytest.raises(qm.CapabilityError, match="Q4214"):
        qm.compile(program, to=qm.Reference())


@pytest.mark.parametrize(
    "options", [{}, {"optimizer": None}, {"optimizer": OptimizationPipeline()}]
)
def test_logical_analysis_support_is_checked_before_planning(monkeypatch, options):
    """Missing logical analysis takes precedence over a missing target planner."""
    program = _source()
    monkeypatch.setattr(native, "inspect_symbolic_logical_counts", None)
    monkeypatch.setattr(native, "plan_target_lowering", None)
    with pytest.raises(qm.CapabilityError, match="Q4214"):
        qm.compile(program, to=qm.Reference(), **options)


@pytest.mark.parametrize(
    "options", [{}, {"optimizer": None}, {"optimizer": OptimizationPipeline()}]
)
def test_explicit_study_needs_no_new_analysis(monkeypatch, options):
    """An existing study bypasses deferred setup with each optimizer choice."""
    study = qm.resources.logical(_source())
    monkeypatch.setattr(native, "inspect_symbolic_logical_counts", None)
    artifact = qm.compile(study, to=qm.Reference(), **options)
    assert artifact.report.resources.semantic_digest == study.semantic_digest
    assert artifact.report.resources.metric(qm.resources.LOGICAL_GATES) == study.metric(
        qm.resources.LOGICAL_GATES
    )


def test_parallel_observation_runs_the_native_projection_once(monkeypatch):
    """Several report readers share one checked projection, not repeated work."""
    original = native.inspect_symbolic_logical_counts
    calls = []

    def inspect(source):
        calls.append(source)
        return original(source)

    monkeypatch.setattr(native, "inspect_symbolic_logical_counts", inspect)
    study = qm.compile(_source(), to=qm.Reference()).report.resources
    with ThreadPoolExecutor(max_workers=4) as pool:
        values = list(
            pool.map(lambda _: study.metric(qm.resources.LOGICAL_GATES), range(4))
        )
    assert values == [values[0]] * 4
    assert len(calls) == 1


def test_dynamic_branch_enclosure_is_not_replaced_by_a_placeholder():
    """Unknown branch work retains the existing native interval and evidence."""
    source = """import qamomile as qm
@qm.qkernel
def sample(enabled: qm.Param[qm.Bool]) -> qm.Shot[qm.Bits[1]]:
    q = qm.qubits(1)
    if enabled:
        q = qm.h(q)
    return qm.measure(q)
"""
    program = qm.build_source(source).specialize("sample")
    expected = qm.resources.logical(program)
    study = qm.compile(program, to=qm.Reference()).report.resources
    assert study.metric(qm.resources.LOGICAL_GATES).numeric_enclosure() == (0, 1)
    assert study == expected


def test_emission_and_logical_overwrite_checks_are_preserved():
    """The fast emitted coordinates cannot bypass normal non-overlap rules."""
    from qamomile.qiskit import Qiskit

    study = qm.compile(_source(), to=Qiskit()).report.resources
    emitted = qm.resources.EMITTED_INSTRUCTIONS
    with pytest.raises(ValueError, match="overwrite"):
        study.with_metrics(
            {emitted.identifier: study.metric(emitted)}, derivation="again"
        )
    gates = qm.resources.LOGICAL_GATES
    with pytest.raises(ValueError, match="overwrite"):
        study.with_metrics({gates.identifier: study.metric(gates)}, derivation="again")
