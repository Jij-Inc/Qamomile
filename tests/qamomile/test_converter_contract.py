"""Public converter contracts shared by the problem and algorithm boundaries."""

from __future__ import annotations

from collections.abc import Mapping

import ommx.v1 as ommx
import pytest
from ommx.v1 import instance_pb2

import qamomile as qm
from qamomile.optimization import (
    BinaryModel,
    Converter,
    DecodedSample,
    DecodedSamples,
    GASConverter,
    LocalSearch,
    PCEConverter,
    QAOAConverter,
    QRAOConverter,
    QSVTEigenstateFilterConverter,
    VarType,
)
from qamomile.optimization.converter import Problem, verify_unconstrained


class SingleCandidate(Converter[Mapping[int, int], DecodedSamples]):
    """Example third-party readout which supplies a single working assignment."""

    def verify(self, problem: Problem) -> None:
        verify_unconstrained(problem)

    def program(self) -> qm.Program:
        return QAOAConverter(self.model).program(layers=0)

    def _decode_model(self, data: Mapping[int, int]) -> DecodedSamples:
        row = DecodedSample(tuple(sorted(data.items())), self.model.energy(data), 1)
        return DecodedSamples(self.model.vartype, (row,))


class SampleReadout(Converter[DecodedSamples, DecodedSamples]):
    """Example custom algorithm that already produced model-ordered rows."""

    def verify(self, problem: Problem) -> None:
        verify_unconstrained(problem)

    def program(self) -> qm.Program:
        return QAOAConverter(self.model).program(layers=0)

    def _decode_model(self, data: DecodedSamples) -> DecodedSamples:
        return data


def test_custom_candidate_uses_sparse_ids_and_original_maximization() -> None:
    """One hook can serve both model evaluation and OMMX integer reconstruction."""
    spin = SingleCandidate(BinaryModel.from_ising({(7,): -2.0, (40,): 1.0}))
    result = spin.decode({40: -1, 7: 1})
    assert isinstance(result, DecodedSamples)
    assert result.samples == (DecodedSample(((7, 1), (40, -1)), -3.0, 1),)
    with pytest.raises(ValueError):
        spin.decode({0: 1, 1: -1})

    x = ommx.DecisionVariable.integer(12, lower=-3, upper=2)
    original = ommx.Instance.from_components(
        decision_variables=[x],
        objective=2 * x + 7,
        constraints=[],
        sense=ommx.Instance.MAXIMIZE,
    )
    snapshot = original.to_bytes()
    converter = SingleCandidate(original)
    assert original.to_bytes() == snapshot
    original.as_minimization_problem()
    for bit, expected in ((0, -3), (1, 2)):
        bits = dict.fromkeys(converter.model.variables, bit)
        decoded = converter.decode(bits)
        assert isinstance(decoded, ommx.SampleSet)
        assert set(decoded.sample_ids) == {0}
        solution = decoded.get(0)
        assert solution.state.entries == {12: expected}
        assert solution.objective == 2 * expected + 7
        assert converter.model.energy(bits) == -solution.objective


def test_explicit_ommx_penalty_preserves_counts_and_violation() -> None:
    """Reject active constraints and evaluate prepared candidates against SDK 2."""
    x = ommx.DecisionVariable.binary(7)
    y = ommx.DecisionVariable.binary(40)
    raw = ommx.Instance.from_components(
        decision_variables=[x, y],
        objective=x + y,
        constraints=[(x + y == 1).set_id(23)],
        sense=ommx.Instance.MINIMIZE,
    )
    for method in (
        QAOAConverter,
        GASConverter,
        PCEConverter,
        QRAOConverter,
        QSVTEigenstateFilterConverter,
    ):
        with pytest.raises(ValueError, match="23"):
            method(raw)

    parametric = raw.uniform_penalty_method()
    prepared = parametric.with_parameters({parametric.parameters[0].id: 4.0})
    converter = SampleReadout(prepared)
    rows = DecodedSamples(
        VarType.BINARY,
        (
            DecodedSample(((7, 0), (40, 0)), 4.0, 3),
            DecodedSample(((7, 1), (40, 0)), 1.0, 2),
        ),
    )
    result = converter.decode(rows)
    assert isinstance(result, ommx.SampleSet)
    assert sorted(result.feasible.values()) == [False, False, False, True, True]
    assert sorted(result.objectives.values()) == [1, 1, 4, 4, 4]
    assert result.best_feasible.objective == 1
    with pytest.raises(ValueError, match="one million"):
        converter.decode(
            DecodedSamples(
                VarType.BINARY, (DecodedSample(((7, 0), (40, 0)), 4, 10**30),)
            )
        )


@pytest.mark.parametrize("kind", ["continuous", "semi_continuous", "semi_integer"])
@pytest.mark.parametrize("in_objective", [False, True])
def test_input_requiring_an_encoding_identifies_variable(
    kind: str, in_objective: bool
) -> None:
    """Report independent unsupported variables even when absent from the cost."""
    var = getattr(ommx.DecisionVariable, kind)(18, lower=1, upper=3)
    original = ommx.Instance.from_components(
        decision_variables=[var],
        objective=var if in_objective else 0,
        constraints=[],
        sense=ommx.Instance.MINIMIZE,
    )
    with pytest.raises(ValueError, match="18"):
        QAOAConverter(original)


@pytest.mark.parametrize("fixed", [False, True])
def test_prepared_input_reconstructs_dependent_or_fixed_binary(fixed: bool) -> None:
    """Restored variables cannot introduce spurious quantum decision coordinates."""
    left = ommx.DecisionVariable.binary(4)
    right = ommx.DecisionVariable.binary(19)
    unused = ommx.DecisionVariable.binary(30)
    right_value = right if fixed else 1 - left
    source = ommx.Instance.from_components(
        decision_variables=[left, right, unused],
        objective=left + 2 * right_value,
        constraints=[],
        sense=ommx.Instance.MINIMIZE,
    )
    if fixed:
        source = source.partial_evaluate({19: 1})
    else:
        encoded = instance_pb2.Instance.FromString(source.to_bytes())
        encoded.decision_variable_dependency[19].ParseFromString(
            ommx.Function(right_value).to_bytes()
        )
        source = ommx.Instance.from_bytes(encoded.SerializeToString())
    conv = SingleCandidate(source)
    assert conv.model.variables == (4, 30)
    for value in (0, 1):
        expected_right = 1 if fixed else 1 - value
        solution = conv.decode({4: value, 30: 0}).get(0)
        assert solution.state.entries == {4: value, 19: expected_right, 30: 0}
        assert solution.objective == value + 2 * expected_right


def test_refined_rows_decode_on_the_original_instance() -> None:
    """Classically refined rows keep their shot count through the OMMX readout."""
    variable = ommx.DecisionVariable.binary(3)
    instance = ommx.Instance.from_components(
        decision_variables=[variable],
        objective=-variable,
        constraints=[],
        sense=ommx.Instance.MINIMIZE,
    )
    converter = SampleReadout(instance)
    measured = converter.model.decode(
        qm.SampleResult.from_counts(backend="test", counts={(0,): 4})
    )
    refined = LocalSearch(converter.model).refine(measured)
    result = converter.decode(refined)
    assert refined.samples == (DecodedSample(((3, 1),), -1.0, 4),)
    assert len(result.sample_ids) == 4
    assert set(result.objectives.values()) == {-1.0}


def test_working_model_keeps_unused_binaries_and_encodes_integers() -> None:
    """A disconnected binary stays measurable; an integer becomes encoding bits."""
    active = ommx.DecisionVariable.binary(0)
    integer = ommx.DecisionVariable.integer(1, lower=0, upper=3)
    unused = ommx.DecisionVariable.binary(9)
    instance = ommx.Instance.from_components(
        decision_variables=[active, integer, unused],
        objective=active + 2 * integer,
        constraints=[],
        sense=ommx.Instance.MINIMIZE,
    )
    model = SampleReadout(instance).model
    assert {0, 9} <= set(model.variables)
    assert 1 not in model.variables
    assert model.num_variables == 4


def test_decode_rejects_rows_keyed_by_another_model() -> None:
    """Rows with a coincidental bit width cannot be read as this problem."""
    variable = ommx.DecisionVariable.binary(7)
    instance = ommx.Instance.from_components(
        decision_variables=[variable],
        objective=variable,
        constraints=[],
        sense=ommx.Instance.MINIMIZE,
    )
    other = BinaryModel.from_hubo({(8,): 1.0}).decode(
        qm.SampleResult.from_counts(backend="test", counts={(0,): 1})
    )
    with pytest.raises(ValueError, match="does not match the model"):
        SampleReadout(instance).decode(other)


def test_decode_rejects_a_custom_hook_returning_a_mapping(monkeypatch) -> None:
    """Custom converters must attach an occurrence count to inferred assignments."""
    converter = SingleCandidate(BinaryModel.from_hubo({(7,): 2.0}))
    monkeypatch.setattr(converter, "_decode_model", lambda data: data)
    with pytest.raises(TypeError, match="DecodedSamples"):
        converter.decode({7: 1})
