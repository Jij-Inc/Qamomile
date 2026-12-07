"""Grover Adaptive Search composition and cross-backend witnesses."""

from __future__ import annotations

import math
from fractions import Fraction
from itertools import product

import pytest

import qamomile as qm
from qamomile.compilation import ExecutionEndpoint
from qamomile.optimization import (
    BinaryModel,
    GASConverter,
    VarType,
)
from qamomile.persistence import deserialize, serialize


def _search_model() -> BinaryModel[VarType]:
    """Return a two-variable objective with one marked assignment.

    Returns:
        BinaryModel[VarType]: The objective ``x4 + x9``.
    """

    return BinaryModel.from_hubo({(4,): 1.0, (9,): 1.0}, variables=(4, 9))


def exercise_gas_backend(
    *, endpoint: ExecutionEndpoint, seed: int | None = None
) -> None:
    """Compile and execute the same closed GAS source on one endpoint.

    GAS exposes sampling rather than expectation-value semantics. With a
    threshold of one half, exactly ``00`` is marked; one Grover iteration over
    four assignments therefore returns that assignment deterministically.

    Args:
        endpoint (ExecutionEndpoint): Backend endpoint under test.
        seed (int | None): Explicit simulator seed or endpoint-default randomness.

    Raises:
        AssertionError: If compilation, execution, or source-order decoding
            differs across targets.
    """

    conv = GASConverter(_search_model())
    record = qm.run(conv.program(threshold=0.5), on=endpoint, shots=8, seed=seed)
    samples = conv.decode(record)
    assert samples.vartype is VarType.BINARY
    assert samples.total_occurrences == 8
    assert len(samples.samples) == 1
    assert samples.lowest.assignment == ((4, 0), (9, 0))
    assert samples.lowest.energy == 0.0
    assert samples.lowest.occurrences == 8

    exact = GASConverter(
        BinaryModel.from_hubo({(4,): 0.25, (9,): 0.5}, variables=(4, 9)),
        approximate_real_coefficients=False,
    )
    compiled = qm.compile(exact.program(threshold=0.2), to=endpoint.target)
    exact_samples = exact.decode(qm.run(compiled, on=endpoint, shots=8, seed=seed))
    assert exact.integer_encoding(threshold=0.2).scale == 4.0
    assert exact_samples.lowest.assignment == ((4, 0), (9, 0))
    assert exact_samples.lowest.occurrences == 8
    assert exact_samples.lowest.energy == 0.0


def test_gas_amplifies_the_only_assignment_below_threshold() -> None:
    """The reference semantics implement the fixed-threshold Grover step."""

    exercise_gas_backend(endpoint=qm.Reference(), seed=4)


@pytest.mark.parametrize("seed", (None, 0, 2))
def test_gas_reuses_programs_for_multiple_thresholds(seed) -> None:
    """A converter decodes an earlier threshold after preparing another."""

    conv = GASConverter(_search_model())
    endpoint = qm.Reference()
    program = conv.program(threshold=0.5)
    compiled = qm.compile(program, to=endpoint.target)
    second = conv.program(threshold=1.5)
    assert second.semantic_digest != program.semantic_digest

    record = qm.run(compiled, on=endpoint, shots=4, seed=seed)
    assert "quantum.gas" not in program.inspect()
    assert conv.decode(record).lowest.assignment == ((4, 0), (9, 0))
    assert record.artifact is compiled
    restored = deserialize(serialize(compiled))
    assert serialize(restored) == serialize(compiled)


def test_gas_preserves_arbitrary_variable_ids_and_higher_order_terms() -> None:
    """Dense qubit positions decode back to the original HUBO variable IDs."""

    model = BinaryModel.from_hubo(
        {(3,): 1.0, (8,): 1.0, (11,): 1.0, (3, 8, 11): -1.0},
        variables=(3, 8, 11),
    )
    conv = GASConverter(model)
    samples = conv.decode(
        qm.run(
            conv.program(threshold=0.5, iterations=0),
            on=qm.Reference(),
            shots=16,
            seed=3,
        )
    )

    assert samples.total_occurrences == 16
    assert {
        variable for sample in samples.samples for variable, _ in sample.assignment
    } == {3, 8, 11}


def test_gas_quantizes_real_coefficients_and_threshold_together() -> None:
    """Real objectives expose the exact integer circuit approximation."""

    with pytest.warns(UserWarning, match="quantized"):
        converter = GASConverter(
            BinaryModel.from_hubo({(0,): 0.25, (1,): 0.5}), quantization_parameter=4
        )
        encoding = converter.integer_encoding(threshold=0.3)

    assert encoding.scale == 16.0
    assert tuple(encoding.model.coefficients.values()) == (4.0, 8.0)


def test_gas_quantized_dictionary_leaves_ties_unmarked() -> None:
    """Downward coefficient rounding must not cause an exact tie to be marked."""
    from qamomile.optimization.gas._programs import _gas_preparation

    model = BinaryModel.from_hubo({(0,): 0.4})
    with pytest.warns(UserWarning, match="quantized"):
        encoding = GASConverter(model, quantization_parameter=4).integer_encoding(
            threshold=0.4
        )
    projection = model._native_model.gas_integer_encoding(0.4, True, 4)
    assert encoding.scale == 20.0
    assert 0.4 * encoding.scale == 8.0
    assert Fraction(0.4) * Fraction(encoding.scale) > 8
    offset = int(projection[2])
    assert offset == -8
    assert encoding.threshold == 8

    width = encoding.output_bits
    prepare = _gas_preparation(model=encoding.model, offset=offset, output_width=width)
    initial = (1, *(0 for _ in range(width)))

    @qm.qkernel
    def sample() -> qm.Shot[qm.Bits[1 + width]]:
        """Read the signed objective on the nonzero assignment."""
        state = qm.h(qm.prepare(initial), target=0)
        return qm.measure(prepare(state))

    counts = qm.run(sample, on=qm.Reference(), shots=4, seed=7).result.counts
    assert counts == {initial: 4}


def test_gas_warns_when_alignment_removes_small_coefficients() -> None:
    """A scale of one still reports an approximation when coefficients change."""
    model = BinaryModel.from_hubo({(0,): 1e-13, (1,): -1e-13})
    with pytest.warns(UserWarning, match="quantized"):
        encoding = GASConverter(model).integer_encoding(threshold=0.0)
    assert encoding.scale == 1.0
    assert not encoding.model.coefficients
    assert encoding.model.variables == (0, 1)


def test_gas_quantized_encoding_keeps_an_offset_above_binary64_integer_precision() -> (
    None
):
    """The native offset can differ by one from a large binary64 coefficient."""
    model = BinaryModel.from_hubo({(0,): -(2.0**60)}, constant=2.0**60)
    objective, scale, offset, width, quantized, clamped = (
        model._native_model.gas_integer_encoding(0.5, True, None)
    )
    assert objective.constant == 2.0**60
    assert scale == 1.0
    assert int(offset) == (1 << 60) - 1
    assert width == 61
    assert not quantized and not clamped


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    (
        ({"iterations": -1}, ValueError, "nonnegative"),
        ({"iterations": True}, TypeError, "integer"),
        ({"output_bits": 1}, ValueError, "too small"),
        ({"threshold": float("inf")}, ValueError, "finite"),
        ({"threshold": (1 << 53) + 1}, ValueError, "exactly representable"),
    ),
)
def test_gas_rejects_invalid_static_configuration(
    kwargs: dict[str, object],
    error: type[Exception],
    message: str,
) -> None:
    """Malformed host configuration fails before target compilation.

    Args:
        kwargs (dict[str, object]): Invalid constructor arguments.
        error (type[Exception]): Expected diagnostic class.
        message (str): Expected diagnostic fragment.
    """

    options: dict[str, object] = {"threshold": 0.5}
    options.update(kwargs)
    with pytest.raises(error, match=message):
        GASConverter(_search_model()).program(**options)  # type: ignore[arg-type]


@pytest.mark.parametrize("threshold", [0.0, 0.2, 0.5, -0.2])
def test_gas_exact_fractional_encoding_preserves_strict_threshold(threshold):
    """Every small assignment has the same exact strict comparison after scaling."""
    model = BinaryModel.from_hubo(
        {(0,): 0.25, (1,): -0.5, (0, 1): 0.125}, constant=-0.125
    )
    encoding = GASConverter(
        model, approximate_real_coefficients=False
    ).integer_encoding(threshold=threshold)
    assert encoding.scale == 8.0
    scale = Fraction(encoding.scale)
    for bits in product((0, 1), repeat=2):
        value = Fraction(model.constant) + sum(
            Fraction(coefficient) * product_value(variables, bits)
            for variables, coefficient in model.coefficients.items()
        )
        encoded = Fraction(encoding.model.constant) + sum(
            Fraction(coefficient) * product_value(variables, bits)
            for variables, coefficient in encoding.model.coefficients.items()
        )
        assert encoded == value * scale
        assert (value < Fraction(threshold)) == (
            encoded < -(-Fraction(threshold) * scale // 1)
        )


def product_value(variables, bits):
    """Evaluate one tiny binary monomial for the differential test oracle."""
    result = 1
    for variable in variables:
        result *= bits[variable]
    return result


def test_gas_exact_mode_does_not_snap_small_coefficients():
    """The no-approximation path preserves scientific coefficients near zero."""
    encoding = GASConverter(
        BinaryModel.from_hubo({(0,): 2.0**-45}), approximate_real_coefficients=False
    ).integer_encoding(threshold=0.0)
    assert encoding.scale == 2.0**45
    assert encoding.model.coefficients[(0,)] == 1.0


def test_gas_exact_mode_rejects_unsafe_width_before_building(monkeypatch):
    """A huge exact scale difference fails before constructing a qkernel graph."""

    def fail_build(**kwargs):
        raise AssertionError("over-budget encoding reached circuit construction")

    import importlib

    module = importlib.import_module("qamomile.optimization.gas._converter")
    monkeypatch.setattr(module, "_gas_sample_program", fail_build)
    for coefficients in ({(0,): 2.0**-60, (1,): 1.0}, {(0,): 5e-324}):
        with pytest.raises(ValueError, match="Q7570"):
            GASConverter(
                BinaryModel.from_hubo(coefficients), approximate_real_coefficients=False
            ).program(threshold=0.0)


def test_gas_exact_mode_fails_closed_without_native_support():
    """An unavailable native encoding never selects the approximation path."""
    model = BinaryModel.from_hubo({(0,): 0.25})
    object.__setattr__(model, "_native_model", object())
    with pytest.raises(TypeError, match="Q7560.*unavailable"):
        GASConverter(model, approximate_real_coefficients=False).program(threshold=0.0)


@pytest.mark.parametrize(
    "threshold",
    [
        0.2,
        -0.2,
        0.125,
        math.nextafter(0.125, -math.inf),
        math.nextafter(0.125, math.inf),
    ],
)
def test_exact_fractional_quantum_dictionary_encodes_each_assignment(threshold):
    """The emitted arithmetic sign matches the original exact objective."""
    from qamomile.optimization.gas._programs import _gas_preparation

    model = BinaryModel.from_hubo({(0,): 0.25, (1,): -0.5}, constant=0.125)
    encoding = GASConverter(
        model, approximate_real_coefficients=False
    ).integer_encoding(threshold=threshold)
    projection = model._native_model.gas_integer_encoding(threshold, False, None)
    offset = int(projection[2])
    assert encoding.threshold == int(encoding.model.constant) - offset
    width = encoding.output_bits
    prepare = _gas_preparation(model=encoding.model, offset=offset, output_width=width)
    for bits in product((0, 1), repeat=2):
        initial = (*bits, *(0 for _ in range(width)))

        @qm.qkernel
        def sample() -> qm.Shot[qm.Bits[2 + width]]:
            state = qm.prepare(initial)
            state = qm.h(state, target=0)
            state = qm.h(state, target=1)
            return qm.measure(prepare(state))

        counts = qm.run(sample, on=qm.Reference(), shots=4, seed=7).result.counts
        assert len(counts) == 1
        observed = next(iter(counts))
        exact = Fraction(model.constant) + sum(
            Fraction(coefficient) * product_value(variables, bits)
            for variables, coefficient in model.coefficients.items()
        )
        assert observed[:2] == bits
        assert bool(observed[-1]) is (exact < Fraction(threshold))


def test_gas_rejects_invalid_coefficient_policy():
    with pytest.raises(TypeError, match="Boolean"):
        GASConverter(_search_model(), approximate_real_coefficients=1)
    with pytest.raises(ValueError, match="between 1 and 54"):
        GASConverter(_search_model(), quantization_parameter=55)


def test_gas_precision_policy_is_fixed_after_construction():
    """All generated thresholds share the converter's validated arithmetic policy."""
    conv = GASConverter(_search_model(), quantization_parameter=3)
    assert conv.approximate_real_coefficients is True
    assert conv.quantization_parameter == 3
    with pytest.raises(AttributeError):
        conv.approximate_real_coefficients = False
    with pytest.raises(AttributeError):
        conv.quantization_parameter = 0


def test_gas_rejects_spin_domains():
    with pytest.raises(ValueError, match="BINARY"):
        GASConverter(BinaryModel.from_ising({(3,): -1.0}))


def test_gas_accepts_prepared_ommx_and_retains_sampling_counts():
    """A user-selected penalty remains the score and the removed constraint is evaluated."""
    import ommx.v1

    x = ommx.v1.DecisionVariable.binary(4)
    y = ommx.v1.DecisionVariable.binary(9)
    original = ommx.v1.Instance.from_components(
        decision_variables=[x, y],
        objective=x + y,
        constraints=[(x + y == 1).set_id(3)],
        sense=ommx.v1.Instance.MINIMIZE,
    )
    with pytest.raises(ValueError, match="3"):
        GASConverter(original)
    penalized = original.uniform_penalty_method()
    prepared = penalized.with_parameters({penalized.parameters[0].id: 4.0})
    converter = GASConverter(prepared)
    record = qm.run(
        converter.program(threshold=2, iterations=0),
        on=qm.Reference(),
        shots=64,
        seed=9,
    )
    samples = converter.decode(record)
    assert isinstance(samples, ommx.v1.SampleSet)
    assert len(samples.sample_ids) == 64
    assert not all(samples.feasible.values())
    assert any(samples.feasible.values())
    for sample_id in samples.sample_ids:
        row = samples.get(sample_id)
        state = row.decision_variables_df["value"].to_dict()
        total = sum(state.values())
        assert row.objective == total + 4.0 * (total - 1) ** 2
        assert row.feasible == (total == 1)


def test_gas_uses_minimization_cutoff_for_ommx_maximization():
    """Only (1, 1) improves a maximized score of 11.5."""
    import ommx.v1

    left = ommx.v1.DecisionVariable.binary(4)
    right = ommx.v1.DecisionVariable.binary(9)
    instance = ommx.v1.Instance.from_components(
        decision_variables=[left, right],
        objective=10 + left + right,
        constraints=[],
        sense=ommx.v1.Instance.MAXIMIZE,
    )
    conv = GASConverter(instance)
    decoded = conv.decode(
        qm.run(conv.program(threshold=-11.5), on=qm.Reference(), shots=16, seed=11)
    )
    assert len(decoded.sample_ids) == 16
    assert all(decoded.get(i).objective == 12 for i in decoded.sample_ids)
