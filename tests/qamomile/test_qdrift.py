"""Seeded qDRIFT composition through ordinary Pauli evolution."""

from __future__ import annotations

import importlib
import math
import random
import sys

import pytest

import qamomile as qm
from qamomile.stdlib import qdrift

_XYZ_EVOLUTION = qdrift(qm.X(0) * qm.Y(1) * qm.Z(2), steps=3, num_circuits=1, seed=7)[0]
_FIXED_XYZ_EVOLUTION = qdrift(
    qm.X(0) * qm.Y(1) * qm.Z(2),
    t=math.pi / 2.0,
    epsilon=1.0,
    num_circuits=1,
    seed=7,
)[0]
# Each draw turns one qubit by pi about X, so a qubit ends in one exactly when
# it was drawn an odd number of times. Three words take two bits per step, so
# the forty steps are read from an 80-bit integer.
_WIDE_HAMILTONIAN = -qm.X(0) + qm.X(1) - qm.X(2)
_WIDE_STEPS = 40
_WIDE_OPTIONS = {
    "t": math.pi * _WIDE_STEPS / 6.0,
    "steps": _WIDE_STEPS,
    "num_circuits": 1,
    "seed": 5,
}
_WIDE_EVOLUTION = qdrift(_WIDE_HAMILTONIAN, **_WIDE_OPTIONS)[0]
_WIDE_OUTCOME = (1, 0, 1)
# A launch duration, the outcome it gives, and the value of Z0 + Z2. Zero time
# leaves |000>; pi / 2 sets the qubits where the XYZ word has an X or a Y.
_XYZ_LAUNCHES = (
    (0.0, (0, 0, 0), 2.0),
    (math.pi / 2.0, (1, 1, 0), 0.0),
)


@qm.qkernel
def qdrift_state(time: qm.Param[qm.Real]) -> qm.Q[qm.Bits[3]]:
    """Apply an XYZ evolution with a launch-time duration."""

    return _XYZ_EVOLUTION(qm.qubits(3), time)


@qm.qkernel
def qdrift_sample(time: qm.Param[qm.Real]) -> qm.Shot[qm.Bits[3]]:
    """Measure an XYZ evolution with a launch-time duration."""

    return qm.measure(qdrift_state(time))


@qm.qkernel
def static_qdrift_state() -> qm.Q[qm.Bits[3]]:
    """Prepare the asymmetric XYZ witness using a fixed duration."""

    return _FIXED_XYZ_EVOLUTION(qm.qubits(3))


@qm.qkernel
def static_qdrift_sample() -> qm.Shot[qm.Bits[3]]:
    """Measure the fixed-duration XYZ witness."""

    return qm.measure(static_qdrift_state())


@qm.qkernel
def wide_qdrift_sample() -> qm.Shot[qm.Bits[3]]:
    """Measure three qubits that forty sampled draws flip one at a time."""

    return qm.measure(_WIDE_EVOLUTION(qm.qubits(3)))


def exercise_qdrift_backend(*, endpoint: object, seed: int | None = 0) -> None:
    """Execute launch-timed qDRIFT at two durations, then the fixed-time forms.

    The sampling kernel is compiled once for the endpoint's target, so both
    durations run the same sampled circuit.
    """

    artifact = qm.compile(qdrift_sample, to=endpoint.target)  # type: ignore[attr-defined]
    for time, outcome, expectation in _XYZ_LAUNCHES:
        result = qm.execute(  # type: ignore[arg-type]
            artifact,
            on=endpoint,
            parameters={"time": time},
            shots=4,
            seed=seed,
        )
        assert result.counts == {outcome: 4}
        estimate = qm.expectation(  # type: ignore[arg-type]
            qdrift_state,
            qm.Z(0) + qm.Z(2),
            on=endpoint,
            parameters={"time": time},
            shots=8,
            seed=seed,
        )
        assert estimate.value == pytest.approx(expectation, abs=1e-12)
    exercise_static_qdrift_backend(endpoint=endpoint, seed=seed)


def exercise_static_qdrift_backend(*, endpoint: object, seed: int | None = 0) -> None:
    """Execute statically timed qDRIFT samples and an expectation."""

    result = qm.run(  # type: ignore[arg-type]
        static_qdrift_sample,
        on=endpoint,
        shots=4,
        seed=seed,
    ).result
    assert result.counts == {(1, 1, 0): 4}
    estimate = qm.expectation(  # type: ignore[arg-type]
        static_qdrift_state,
        qm.Z(0) + qm.Z(2),
        on=endpoint,
        shots=8,
        seed=seed,
    )
    assert estimate.value == pytest.approx(0.0, abs=1e-12)
    wide = qm.run(  # type: ignore[arg-type]
        wide_qdrift_sample,
        on=endpoint,
        shots=4,
        seed=seed,
    ).result
    assert wide.counts == {_WIDE_OUTCOME: 4}


def test_qdrift_executes_xyz_samples_and_expectations() -> None:
    """Pauli products keep source bit order on both timing paths.

    The launch-timed circuit is compiled once and run at two durations.
    """

    exercise_qdrift_backend(endpoint=qm.Reference(), seed=5)


def test_qdrift_rejects_a_different_state_width() -> None:
    """The returned transform retains the Hamiltonian's register width."""

    @qm.qkernel
    def wrong_width() -> qm.Q[qm.Bits[2]]:
        """Attempt to apply a three-qubit transform to a two-qubit register."""

        return _XYZ_EVOLUTION(qm.qubits(2), 0.5)

    with pytest.raises(qm.TypeCheckError):
        wrong_width.specialize()


@pytest.mark.parametrize(
    ("coefficient", "axis", "time", "measure_x", "expected"),
    (
        (2.0, "X", math.pi / 4.0, False, (1,)),
        (2.0, "Y", math.pi / 8.0, True, (0,)),
        (-2.0, "Y", math.pi / 8.0, True, (1,)),
    ),
)
def test_single_term_evolution_preserves_coefficient_and_sign(
    coefficient: float,
    axis: str,
    time: float,
    measure_x: bool,
    expected: tuple[int, ...],
) -> None:
    """A single sampled term evolves exactly without double-counting its weight."""

    hamiltonian = coefficient * (qm.X(0) if axis == "X" else qm.Y(0))
    evolutions = qdrift(hamiltonian, steps=5, num_circuits=2, seed=19)
    assert isinstance(evolutions, tuple)
    assert len(evolutions) == 2
    for evolve in evolutions:

        @qm.qkernel
        def sample() -> qm.Shot[qm.Bits[1]]:
            """Read a signed rotation in its deterministic basis."""

            state = evolve(qm.qubits(1), time)
            if measure_x:
                state = qm.h(state)
            return qm.measure(state)

        assert qm.run(sample, on=qm.Reference(), shots=4).result.counts == {expected: 4}


def test_qdrift_sparse_pauli_word_preserves_untouched_lanes() -> None:
    """An internal identity factor does not renumber the sampled Pauli word."""

    evolve = qdrift(qm.X(0) * qm.Y(2), steps=2, num_circuits=1)[0]

    @qm.qkernel
    def sample() -> qm.Shot[qm.Bits[3]]:
        """Flip the nonadjacent selected lanes and retain the middle lane."""

        state = evolve(qm.prepare((0, 1, 0)), qm.pi / 2.0)
        return qm.measure(state)

    assert qm.run(sample, on=qm.Reference(), shots=4).result.counts == {(1, 1, 1): 4}


@pytest.mark.parametrize("initial", (0, 1, 2))
def test_noncommuting_draws_match_explicit_ordered_rotations(
    initial: int, emitted_schedules: list[tuple[tuple[int, float], ...]]
) -> None:
    """Every sampled word is applied in order with its normalized duration."""

    hamiltonian = 0.7 * qm.X(0) - 1.3 * qm.Z(0)
    evolve = qdrift(hamiltonian, steps=7, num_circuits=1, seed=42)[0]
    schedule = tuple(
        (index == 0, 2.0 / 7.0 if index == 0 else -2.0 / 7.0)
        for index, _ in emitted_schedules[0]
    )
    assert {is_x for is_x, _ in schedule} == {False, True}

    @qm.qkernel
    def explicit(state: qm.Q[qm.Bits[1]], time: qm.Param[qm.Real]) -> qm.Q[qm.Bits[1]]:
        """Apply the sampled one-qubit rotations without Pauli evolution."""

        for operation in schedule:
            if operation[0]:
                state = qm.rx(state, 2.0 * operation[1] * time)
            else:
                state = qm.rz(state, 2.0 * operation[1] * time)
        return state

    @qm.qkernel
    def roundtrip(time: qm.Param[qm.Real]) -> qm.Shot[qm.Bits[1]]:
        """Compare both operators on three independent input directions."""

        state = qm.qubits(1)
        if initial > 0:
            state = qm.h(state)
        if initial == 2:
            state = qm.s(state)
        state = evolve(state, time)
        state = qm.adjoint(explicit, state, time)
        if initial == 2:
            state = qm.sdg(state)
        if initial > 0:
            state = qm.h(state)
        return qm.measure(state)

    program = roundtrip.specialize()
    restored = qm.Program.from_bytes(program.to_bytes())
    assert restored.to_bytes() == program.to_bytes()
    for time in (0.83, -1.37):
        for execution_seed in (3, 21):
            result = qm.run(
                restored,
                on=qm.Reference(),
                parameters={"time": time},
                shots=16,
                seed=execution_seed,
            ).result
            assert result.counts == {(0,): 16}


def test_qdrift_selects_between_different_pauli_word_lengths(
    emitted_schedules: list[tuple[tuple[int, float], ...]],
) -> None:
    """One observable table retains distinct sparse word lengths."""

    hamiltonian = qm.X(0) + qm.Y(0) * qm.Z(2)
    evolve = qdrift(hamiltonian, steps=8, num_circuits=1, seed=42)[0]
    one_factor = tuple(index == 0 for index, _ in emitted_schedules[0])
    assert set(one_factor) == {False, True}

    @qm.qkernel
    def explicit(state: qm.Q[qm.Bits[3]], time: qm.Param[qm.Real]) -> qm.Q[qm.Bits[3]]:
        """Implement the same selected X and YZ rotations using basic gates."""

        for is_single in one_factor:
            if is_single:
                state = qm.rx(state, time / 2.0, target=0)
            else:
                state = qm.sdg(state, target=0)
                state = qm.h(state, target=0)
                state = qm.cx(state, control=0, target=2)
                state = qm.rz(state, time / 2.0, target=2)
                state = qm.cx(state, control=0, target=2)
                state = qm.h(state, target=0)
                state = qm.s(state, target=0)
        return state

    @qm.qkernel
    def roundtrip(time: qm.Param[qm.Real]) -> qm.Shot[qm.Bits[3]]:
        """Recover the input after generated and explicit inverse evolutions."""

        state = qm.prepare((0, 1, 0))
        state = qm.h(state, target=0)
        state = qm.h(state, target=2)
        state = evolve(state, time)
        state = qm.adjoint(explicit, state, time)
        state = qm.h(state, target=2)
        state = qm.h(state, target=0)
        return qm.measure(state)

    result = qm.run(
        roundtrip,
        on=qm.Reference(),
        parameters={"time": 0.73},
        shots=16,
        seed=17,
    ).result
    assert result.counts == {(0, 1, 0): 16}


@pytest.mark.parametrize("mixed", (False, True))
def test_qdrift_keeps_identity_phase_under_control(mixed: bool) -> None:
    """A scalar term remains observable when the evolution is controlled."""

    hamiltonian = qm.X(0) + 1.0 if mixed else qm.Hamiltonian.identity(2.0, num_qubits=1)
    time = math.pi if mixed else math.pi / 2.0
    expected = (0, 0) if mixed else (1, 0)
    evolve = qdrift(hamiltonian, steps=2, num_circuits=1)[0]

    @qm.qkernel
    def interferometer() -> qm.Shot[qm.Bits[2]]:
        """Read the exact global phase as a controlled relative phase."""

        control = qm.h(qm.qubits(1))
        target = qm.qubits(1)
        control, target = qm.control(evolve, control, target, time)
        control = qm.h(control)
        return qm.measure(qm.concat(control, target))

    assert qm.run(interferometer, on=qm.Reference(), shots=4).result.counts == {
        expected: 4
    }


def test_zero_qdrift_returns_identity_kernels() -> None:
    """A zero operator returns the requested number of reusable identities."""

    evolutions = qdrift(qm.Hamiltonian.zero(num_qubits=2), steps=4, num_circuits=3)
    assert len(evolutions) == 3
    for evolve in evolutions:

        @qm.qkernel
        def sample(time: qm.Param[qm.Real]) -> qm.Shot[qm.Bits[2]]:
            """Retain the input when no term can be sampled."""

            return qm.measure(evolve(qm.prepare((1, 0)), time))

        assert qm.run(
            sample,
            on=qm.Reference(),
            parameters={"time": 1.7},
            shots=4,
        ).result.counts == {(1, 0): 4}


@pytest.mark.parametrize("seed", (-1, 0, 42, 1 << 128))
def test_qdrift_seed_canonicalization_and_prefix_are_reproducible(seed: int) -> None:
    """Canonical input and the factory seed fix every returned source circuit."""

    hamiltonian = qm.X(0) + 2.0 * qm.Z(0)
    random_state = random.getstate()
    short = qdrift(hamiltonian, steps=7, num_circuits=2, seed=seed)
    repeated = qdrift(2.0 * qm.Z(0) + qm.X(0), steps=7, num_circuits=2, seed=seed)
    extended = qdrift(hamiltonian, steps=7, num_circuits=4, seed=seed)
    assert all(isinstance(kernel, qm.QKernel) for kernel in short)
    assert short == repeated == extended[:2]
    assert random.getstate() == random_state


def test_qdrift_different_seeds_can_change_the_circuit_ensemble() -> None:
    """Independent construction seeds can select different Pauli sequences."""

    hamiltonian = qm.X(0) + 2.0 * qm.Z(0)
    first = qdrift(hamiltonian, steps=32, num_circuits=2, seed=11)
    second = qdrift(hamiltonian, steps=32, num_circuits=2, seed=23)
    assert first != second


def test_qdrift_default_and_none_seed_request_fresh_sampling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Omitted and explicit None seeds request native entropy without a fixed seed."""

    module = importlib.import_module("qamomile.stdlib.qdrift")
    generate = module.native.qdrift_schedules
    seeds: list[object] = []

    def record(*arguments: object) -> object:
        """Observe the seed forwarded to the normal native sampler."""

        seeds.append(arguments[3])
        return generate(*arguments)

    monkeypatch.setattr(module.native, "qdrift_schedules", record)
    hamiltonian = qm.X(0) + 2.0 * qm.Z(0)
    implicit = qdrift(hamiltonian, steps=32, num_circuits=2)
    explicit = qdrift(hamiltonian, steps=32, num_circuits=2, seed=None)
    assert seeds == [None, None]
    assert len(implicit) == len(explicit) == 2
    assert all(isinstance(kernel, qm.QKernel) for kernel in (*implicit, *explicit))


def test_qdrift_keeps_abstract_evolution_and_body_derived_resources() -> None:
    """A sampled schedule remains ordinary data and abstract Pauli evolution."""

    program = qdrift_sample.specialize()
    inspection = program.inspect()
    assert "quantum.pauli_evolution" in inspection
    assert "quantum.qdrift" not in inspection
    study = qm.resources.logical(program)
    assert study.metric(
        qm.resources.logical_operation_count("quantum.pauli_evolution")
    ).numeric_enclosure() == (3, 3)


@pytest.mark.parametrize("initial", (0, 1, 2))
def test_orders_split_over_several_integers_match_explicit_rotations(
    initial: int,
    emitted_schedules: list[tuple[tuple[int, float], ...]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An order that spans several packed integers is applied as sampled.

    Executed circuits must stay shallow, so the integers are shortened to
    eight bits here. Three words need two bits per step, which splits the
    fifteen steps into three integers of four steps and one of three. Every
    step turns the state by a large angle, so a misplaced step does not
    restore the input.
    """

    module = importlib.import_module("qamomile.stdlib.qdrift")
    monkeypatch.setattr(module, "_MAX_PACKED_BITS", 8)
    pack = module._packed_order
    packed: list[tuple[int, ...]] = []

    def record(*arguments: object) -> tuple[int, ...]:
        """Record the integers that hold the order."""

        packed.append(pack(*arguments))
        return packed[-1]

    monkeypatch.setattr(module, "_packed_order", record)
    steps = 15
    hamiltonian = 0.7 * qm.X(0) + 0.5 * qm.Y(0) - 1.3 * qm.Z(0)
    evolve = qdrift(hamiltonian, steps=steps, num_circuits=1, seed=42)[0]
    assert len(packed[0]) == 4
    assert max(packed[0]) < 1 << 8
    signs = (1.0, 1.0, -1.0)
    schedule = tuple(
        (index, signs[index] * 2.5 / steps) for index, _ in emitted_schedules[0]
    )
    assert {index for index, _ in schedule} == {0, 1, 2}

    @qm.qkernel
    def explicit(state: qm.Q[qm.Bits[1]], time: qm.Param[qm.Real]) -> qm.Q[qm.Bits[1]]:
        """Apply the sampled one-qubit rotations without Pauli evolution."""

        for operation in schedule:
            if operation[0] == 0:
                state = qm.rx(state, 2.0 * operation[1] * time)
            elif operation[0] == 1:
                state = qm.ry(state, 2.0 * operation[1] * time)
            else:
                state = qm.rz(state, 2.0 * operation[1] * time)
        return state

    @qm.qkernel
    def roundtrip(time: qm.Param[qm.Real]) -> qm.Shot[qm.Bits[1]]:
        """Undo the sampled evolution on one of three input directions."""

        state = qm.qubits(1)
        if initial > 0:
            state = qm.h(state)
        if initial == 2:
            state = qm.s(state)
        state = evolve(state, time)
        state = qm.adjoint(explicit, state, time)
        if initial == 2:
            state = qm.sdg(state)
        if initial > 0:
            state = qm.h(state)
        return qm.measure(state)

    for time in (4.1, -6.3):
        result = qm.run(
            roundtrip,
            on=qm.Reference(),
            parameters={"time": time},
            shots=16,
            seed=3,
        ).result
        assert result.counts == {(0,): 16}


def test_wide_order_witness_flips_each_qubit_once_per_draw(
    emitted_schedules: list[tuple[tuple[int, float], ...]],
) -> None:
    """The shared forty-step outcome is the parity of each qubit's draws.

    The first thirty-two steps alone give another outcome, so an endpoint
    that reads only 64 bits of the packed order does not reproduce it.
    """

    qdrift(_WIDE_HAMILTONIAN, **_WIDE_OPTIONS)
    drawn = [term for term, _ in emitted_schedules[0]]

    def parity(order: list[int]) -> tuple[int, ...]:
        """Return whether each qubit was drawn an odd number of times."""

        return tuple(order.count(qubit) % 2 for qubit in range(3))

    assert parity(drawn) == _WIDE_OUTCOME
    assert parity(drawn[:32]) != _WIDE_OUTCOME


def long_order_witness(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[qm.QKernel, tuple[tuple[str, float], ...]]:
    """Build a measured order that fills two packed integers and part of a third.

    Three one-qubit words take two bits per step, so 2,500 steps need 5,000
    bits. The circuit is too deep to execute in a test; a backend test checks
    the operations it emits instead.

    Args:
        monkeypatch (pytest.MonkeyPatch): Patch context that records the draws.

    Returns:
        tuple[qm.QKernel, tuple[tuple[str, float], ...]]: Measured kernel, and
        the Pauli letter and coefficient sign of every step in sampled order.
    """

    schedules = _record_schedules(monkeypatch)
    evolution = qdrift(
        0.7 * qm.X(0) + 0.5 * qm.Y(0) - 1.3 * qm.Z(0),
        t=1.0,
        steps=2_500,
        num_circuits=1,
        seed=42,
    )[0]

    @qm.qkernel
    def sample() -> qm.Shot[qm.Bits[1]]:
        """Measure the evolved zero state."""

        return qm.measure(evolution(qm.qubits(1)))

    words = (("X", 1.0), ("Y", 1.0), ("Z", -1.0))
    return sample, tuple(words[term] for term, _ in schedules[0])


def _two_word_program(steps: int) -> qm.Program:
    """Specialize a measured two-word qDRIFT circuit with ``steps`` draws."""

    evolution = qdrift(
        0.6 * qm.Z(0) + 0.4 * qm.X(0), t=1.5, steps=steps, num_circuits=1, seed=42
    )[0]

    @qm.qkernel
    def sample() -> qm.Shot[qm.Bits[1]]:
        """Measure the evolved zero state."""

        return qm.measure(evolution(qm.qubits(1)))

    return sample.specialize()


def test_qdrift_steps_add_bits_rather_than_operations() -> None:
    """A further step costs a few bits of the saved program, not an operation.

    Holding one constant per step used about 160 bytes per step. The bound
    leaves a wide margin above the packed order and far below that form.
    """

    small = len(_two_word_program(4_096).to_bytes())
    large = len(_two_word_program(8_192).to_bytes())
    assert large - small < 16 * 4_096


def test_qdrift_orders_fit_the_strictest_integer_text_limit() -> None:
    """A long order is built under Python's lowest integer-to-text digit limit.

    Captured integers reach the compiler as decimal text, which Python can be
    configured to refuse beyond a digit count.
    """

    previous = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(sys.int_info.str_digits_check_threshold)
    try:
        program = _two_word_program(6_000)
    finally:
        sys.set_int_max_str_digits(previous)
    assert qm.resources.logical(program).metric(
        qm.resources.logical_operation_count("quantum.pauli_evolution")
    ).numeric_enclosure() == (6_000, 6_000)


@pytest.mark.parametrize(
    ("hamiltonian", "options", "steps"),
    (
        (qm.X(0), {"t": 1.0, "epsilon": 1e-4}, 20_002),
        (0.6 * qm.Z(0) + 0.4 * qm.X(0), {"t": 1.5, "steps": 6_000}, 6_000),
    ),
)
def test_qdrift_specializes_and_estimates_large_step_counts(
    hamiltonian: qm.Hamiltonian, options: dict[str, float], steps: int
) -> None:
    """Step counts of ordinary error targets fit the QCore node budget.

    The first case derives its count from a 1e-4 target error. Both sizes
    used to exceed the budget or end the process during resource analysis.
    """

    evolution = qdrift(hamiltonian, num_circuits=1, seed=42, **options)[0]

    @qm.qkernel
    def sample() -> qm.Shot[qm.Bits[1]]:
        """Measure the evolved zero state."""

        return qm.measure(evolution(qm.qubits(1)))

    program = sample.specialize()
    assert qm.resources.logical(program).metric(
        qm.resources.logical_operation_count("quantum.pauli_evolution")
    ).numeric_enclosure() == (steps, steps)


def _six_qubit_words(last: qm.Hamiltonian) -> qm.Hamiltonian:
    """Sum every Pauli word on five qubits times each term of ``last``."""

    hamiltonian = last
    for index in range(5):
        hamiltonian = hamiltonian * (1.0 + qm.X(index) + qm.Y(index) + qm.Z(index))
    return hamiltonian


def test_qdrift_table_holds_only_the_sampled_words(
    emitted_schedules: list[tuple[tuple[int, float], ...]],
) -> None:
    """One draw from 2,048 terms builds a one-word table and its exact rotation.

    The time gives the sampled word an angle of pi / 2 only when its scale
    keeps the normalization over all 2,048 terms, so the outcome flips exactly
    the qubits where that word has an X or a Y.
    """

    hamiltonian = _six_qubit_words(qm.X(5) + qm.Z(5))
    assert len(hamiltonian.terms) == 2_048
    evolution = qdrift(hamiltonian, steps=1, num_circuits=1, seed=3)[0]
    ((term, scale),) = emitted_schedules[0]
    assert scale == 2_048.0
    flipped = {
        factor.index
        for factor in hamiltonian.terms[term][0].factors
        if factor.pauli in (qm.Pauli.X, qm.Pauli.Y)
    }

    @qm.qkernel
    def sample(time: qm.Param[qm.Real]) -> qm.Shot[qm.Bits[6]]:
        """Measure the evolved zero state."""

        return qm.measure(evolution(qm.qubits(6), time))

    program = sample.specialize()
    assert qm.resources.logical(program).metric(
        qm.resources.logical_operation_count("quantum.pauli_evolution")
    ).numeric_enclosure() == (1, 1)
    result = qm.run(
        sample,
        on=qm.Reference(),
        parameters={"time": math.pi / 2.0 / 2_048.0},
        shots=4,
    ).result
    assert result.counts == {tuple(int(qubit in flipped) for qubit in range(6)): 4}


def test_qdrift_draws_keep_their_word_and_sign_in_a_sampled_table(
    emitted_schedules: list[tuple[tuple[int, float], ...]],
) -> None:
    """Draws keep their word and sign when a table omits earlier terms.

    The terms alternate in sign, and some circuits never draw the first one,
    so a table position then differs from the term index and from that term's
    sign. Undoing each qubit's expected rotation restores the zero state; a
    wrong word or sign leaves a qubit rotated by an odd multiple of pi.
    """

    hamiltonian = -1.0 * qm.X(0) + qm.X(1) - qm.X(2)
    signs = {
        word.factors[0].index: math.copysign(1.0, coefficient.real)
        for word, coefficient in hamiltonian.terms
    }
    assert signs == {0: -1.0, 1: 1.0, 2: -1.0}
    evolutions = qdrift(hamiltonian, steps=3, num_circuits=12, seed=5)
    assert any(0 not in {term for term, _ in s} for s in emitted_schedules)
    for schedule, evolution in zip(emitted_schedules, evolutions):
        drawn = [hamiltonian.terms[term][0].factors[0].index for term, _ in schedule]
        undo = tuple(
            -2.0 * (math.pi / 4.0) * signs[qubit] * drawn.count(qubit)
            for qubit in range(3)
        )

        @qm.qkernel
        def roundtrip() -> qm.Shot[qm.Bits[3]]:
            """Evolve the zero state, then undo each qubit's expected rotation."""

            state = evolution(qm.qubits(3), qm.pi / 4.0)
            state = qm.rx(state, undo[0], target=0)
            state = qm.rx(state, undo[1], target=1)
            state = qm.rx(state, undo[2], target=2)
            return qm.measure(state)

        assert qm.run(roundtrip, on=qm.Reference(), shots=4).result.counts == {
            (0, 0, 0): 4
        }


def test_qdrift_accepts_a_table_of_hundreds_of_sampled_words() -> None:
    """A circuit that samples 359 words of one to six factors fits the budget."""

    hamiltonian = _six_qubit_words(qm.X(5) + qm.Z(5))
    evolution = qdrift(hamiltonian, steps=400, num_circuits=1, seed=3)[0]

    @qm.qkernel
    def sample() -> qm.Shot[qm.Bits[6]]:
        """Measure the evolved zero state."""

        return qm.measure(evolution(qm.qubits(6), 0.001))

    program = sample.specialize()
    assert qm.resources.logical(program).metric(
        qm.resources.logical_operation_count("quantum.pauli_evolution")
    ).numeric_enclosure() == (400, 400)


@pytest.mark.parametrize(
    ("name", "value", "error"),
    (
        ("steps", 0, ValueError),
        ("steps", -1, ValueError),
        ("steps", True, TypeError),
        ("steps", 1.5, TypeError),
        ("num_circuits", 0, ValueError),
        ("num_circuits", -1, ValueError),
        ("num_circuits", True, TypeError),
        ("num_circuits", 1.5, TypeError),
        ("seed", True, TypeError),
        ("seed", 0.5, TypeError),
    ),
)
def test_qdrift_rejects_invalid_configuration(
    name: str, value: object, error: type[Exception]
) -> None:
    """Invalid counts and seeds are rejected before circuit construction."""

    options: dict[str, object] = {"steps": 2, "num_circuits": 1, "seed": 0}
    options[name] = value
    with pytest.raises(error):
        qdrift(qm.X(0), **options)  # type: ignore[arg-type]


def test_qdrift_rejects_invalid_hamiltonians_and_time_scales() -> None:
    """Invalid Hamiltonians and unrepresentable time scales are rejected."""

    with pytest.raises(TypeError):
        qdrift("X", steps=1, num_circuits=1)  # type: ignore[arg-type]
    for hamiltonian in (
        1j * qm.X(0),
        qm.Hamiltonian.identity(1j, num_qubits=1),
        qm.Hamiltonian.zero(),
    ):
        with pytest.raises(ValueError):
            qdrift(hamiltonian, steps=1, num_circuits=1)
    with pytest.raises(ValueError):
        qdrift(1e308 * qm.X(0) + 1e308 * qm.Z(0), steps=1, num_circuits=1)
    with pytest.raises(ValueError):
        qdrift(
            float.fromhex("0x0.0000000000001p-1022") * qm.X(0), steps=2, num_circuits=1
        )


def test_qdrift_requires_native_schedule_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing native sampling cannot silently fall back to a Python sampler."""

    module = importlib.import_module("qamomile.stdlib.qdrift")
    monkeypatch.delattr(module.native, "qdrift_schedules")
    with pytest.raises(TypeError):
        qdrift(qm.X(0), steps=2, num_circuits=1)


@pytest.mark.parametrize(
    "projection",
    (
        None,
        [],
        [[]],
        [[(0, 0.5)]],
        [[(0, 0.5), (0, 0.5)], [(0, 0.5), (0, 0.5)]],
        [[(0, 0.5, 1.0), (0, 0.5)]],
        [[(1, 0.5), (0, 0.5)]],
        [[(False, 0.5), (0, 0.5)]],
        [[(0, math.nan), (0, 0.5)]],
        [[(0, math.inf), (0, 0.5)]],
        [[(0, 0.0), (0, 0.5)]],
        [[(0, True), (0, 0.5)]],
        [[(0, 0.5), (0, 0.25)]],
        [[(0, -0.5), (0, -0.5)]],
    ),
)
def test_qdrift_rejects_malformed_native_schedules(
    monkeypatch: pytest.MonkeyPatch, projection: object
) -> None:
    """Malformed native indices and time scales never become source kernels.

    The last two cases have unequal magnitudes and a sign that contradicts
    the positive coefficient; the shared-scale kernels cannot represent them.
    """

    module = importlib.import_module("qamomile.stdlib.qdrift")
    monkeypatch.setattr(module.native, "qdrift_schedules", lambda *_args: projection)
    with pytest.raises(TypeError):
        qdrift(qm.X(0), steps=2, num_circuits=1)


def test_qdrift_rejects_native_scales_that_differ_between_circuits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One ensemble shares one scale, so circuits may not disagree on it."""

    module = importlib.import_module("qamomile.stdlib.qdrift")
    projection = [[(0, 0.5), (0, 0.5)], [(0, 0.25), (0, 0.25)]]
    monkeypatch.setattr(module.native, "qdrift_schedules", lambda *_args: projection)
    with pytest.raises(TypeError):
        qdrift(qm.X(0), steps=2, num_circuits=2)


@pytest.fixture
def emitted_schedules(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[tuple[int, float], ...]]:
    """Observe sampled operations while retaining normal kernel construction."""

    return _record_schedules(monkeypatch)


def _record_schedules(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[tuple[int, float], ...]]:
    """Record the schedule of every circuit built until the patch is undone."""

    module = importlib.import_module("qamomile.stdlib.qdrift")
    original = module._evolution
    schedules: list[tuple[tuple[int, float], ...]] = []

    def record(
        width: int,
        constant: float,
        schedule: tuple[tuple[int, float], ...],
        *table: object,
    ) -> qm.QKernel:
        """Record the operations passed to the normal circuit emitter."""

        schedules.append(schedule)
        return original(width, constant, schedule, *table)

    monkeypatch.setattr(module, "_evolution", record)
    return schedules


def test_qdrift_weighted_draws_follow_coefficient_magnitudes(
    emitted_schedules: list[tuple[tuple[int, float], ...]],
) -> None:
    """A seeded 1:3 Pauli mixture produces the expected sampling frequencies."""

    qdrift(qm.X(0) + 3.0 * qm.Z(0), steps=4_000, num_circuits=1, seed=7)
    schedule = emitted_schedules[0]
    assert len(schedule) == 4_000
    assert 900 < sum(index == 0 for index, _ in schedule) < 1_100
    assert all(scale == pytest.approx(0.001) for _, scale in schedule)


@pytest.mark.parametrize(
    ("coefficients", "steps", "expected_scale"),
    (
        ((0.1, -0.2), 3, 0.1),
        ((2.0, -6.0), 4, 2.0),
        ((-0.75,), 3, 0.25),
    ),
)
def test_qdrift_normalizes_time_scales_and_preserves_signs(
    emitted_schedules: list[tuple[tuple[int, float], ...]],
    coefficients: tuple[float, ...],
    steps: int,
    expected_scale: float,
) -> None:
    """Every sampled term uses the total absolute weight and its own sign."""

    hamiltonian = qm.Hamiltonian.zero(num_qubits=1)
    for coefficient, pauli in zip(coefficients, (qm.X(0), qm.Y(0), qm.Z(0))):
        hamiltonian = hamiltonian + coefficient * pauli
    qdrift(hamiltonian, steps=steps, num_circuits=1)
    assert all(
        scale == pytest.approx(math.copysign(expected_scale, coefficients[index]))
        for index, scale in emitted_schedules[0]
    )


@pytest.mark.parametrize("time", (-1.2, 1.2))
def test_qdrift_automatic_steps_satisfy_full_bound_and_match_manual_steps(
    emitted_schedules: list[tuple[tuple[int, float], ...]], time: float
) -> None:
    """Automatic construction uses the full bound and ignores exact scalar phase."""

    coefficients = (0.8, -0.6, 0.4)
    hamiltonian = 0.8 * qm.X(0) - 0.6 * qm.Z(0) + 0.4 * qm.Y(0) + 7.0
    epsilon = 0.1
    automatic = qdrift(hamiltonian, t=time, epsilon=epsilon, num_circuits=2, seed=17)
    steps = len(emitted_schedules[0])
    scale = math.fsum(abs(value) for value in coefficients) * abs(time)
    bound = 2 * scale**2 / steps * math.exp(2 * scale / steps)
    previous_bound = 2 * scale**2 / (steps - 1) * math.exp(2 * scale / (steps - 1))
    assert bound <= epsilon < previous_bound
    manual = qdrift(hamiltonian, t=time, steps=steps, num_circuits=2, seed=17)
    extended = qdrift(hamiltonian, t=time, epsilon=epsilon, num_circuits=3, seed=17)
    assert automatic == manual == extended[:2]
    assert len(emitted_schedules[1]) == steps


@pytest.mark.parametrize("epsilon", (0.1, math.nan, -1.0))
def test_qdrift_explicit_steps_override_epsilon_with_caller_warning(
    monkeypatch: pytest.MonkeyPatch, epsilon: float
) -> None:
    """An explicit count wins without evaluating an ignored tolerance."""

    module = importlib.import_module("qamomile.stdlib.qdrift")

    def unexpected_derivation(*_args: object) -> int:
        """Fail if explicit steps trigger automatic selection."""

        pytest.fail("explicit steps must not derive another count")

    monkeypatch.setattr(module.native, "qdrift_step_count", unexpected_derivation)
    with pytest.warns(UserWarning, match="steps.*precedence|using steps") as captured:
        actual = qdrift(qm.X(0), t=0.5, steps=2, epsilon=epsilon, num_circuits=1)
    assert captured[0].filename == __file__
    assert actual == qdrift(qm.X(0), t=0.5, steps=2, num_circuits=1)


@pytest.mark.parametrize(
    "options",
    ({}, {"t": 1.0}, {"epsilon": 0.1}, {"steps": 2, "epsilon": 0.1}),
)
def test_qdrift_requires_a_count_or_a_timed_error_target(options: dict) -> None:
    """An error target always needs a fixed time, including override cases."""

    with pytest.raises(ValueError):
        qdrift(qm.X(0), num_circuits=1, **options)


@pytest.mark.parametrize("value", (True, "1", 1j))
@pytest.mark.parametrize("name", ("t", "epsilon"))
def test_qdrift_rejects_nonreal_automatic_options(name: str, value: object) -> None:
    """Boolean, textual, and complex configuration values are not real times."""

    options = {"t": 0.5, "epsilon": 0.1, name: value}
    with pytest.raises(TypeError):
        qdrift(qm.X(0), num_circuits=1, **options)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("name", "value"),
    (
        ("t", math.nan),
        ("t", math.inf),
        ("t", -math.inf),
        ("epsilon", 0.0),
        ("epsilon", -0.1),
        ("epsilon", math.nan),
        ("epsilon", math.inf),
    ),
)
def test_qdrift_rejects_invalid_automatic_ranges(name: str, value: float) -> None:
    """Finite signed times and positive finite tolerances define automatic mode."""

    options = {"t": 0.5, "epsilon": 0.1, name: value}
    with pytest.raises(ValueError):
        qdrift(qm.X(0), num_circuits=1, **options)


@pytest.mark.parametrize("time", (math.nan, math.inf, -math.inf))
def test_qdrift_rejects_nonfinite_bound_time_with_explicit_steps(time: float) -> None:
    """A bound time must remain finite when no step-count calculation is needed."""

    with pytest.raises(ValueError):
        qdrift(qm.X(0), t=time, steps=2, num_circuits=1)


@pytest.mark.parametrize(
    "time,expected", ((math.pi / 4.0, (0,)), (-math.pi / 4.0, (1,)))
)
def test_qdrift_fixed_time_preserves_signed_evolution(
    time: float, expected: tuple[int, ...]
) -> None:
    """Captured positive and negative times produce the expected X-basis states."""

    evolution = qdrift(qm.Y(0), t=time, epsilon=0.5, num_circuits=1, seed=9)[0]

    @qm.qkernel
    def sample() -> qm.Shot[qm.Bits[1]]:
        """Read the sign of the captured Y rotation."""

        return qm.measure(qm.h(evolution(qm.qubits(1))))

    assert qm.run(sample, on=qm.Reference(), shots=4).result.counts == {expected: 4}


def test_qdrift_fixed_time_rejects_a_runtime_time_argument() -> None:
    """A fixed-time kernel has only the state argument."""

    @qm.qkernel
    def extra_time() -> qm.Q[qm.Bits[3]]:
        """Attempt to override the time captured by the factory."""

        return _FIXED_XYZ_EVOLUTION(qm.qubits(3), 0.1)

    with pytest.raises(qm.FrontendError, match="Q5048"):
        extra_time.specialize()


def test_qdrift_zero_time_uses_one_draw_and_preserves_state(
    emitted_schedules: list[tuple[tuple[int, float], ...]],
) -> None:
    """Zero-time planning needs no approximation budget or long schedule."""

    evolution = qdrift(qm.X(0) + qm.Z(0), t=0.0, epsilon=0.01, num_circuits=1)[0]
    assert len(emitted_schedules[0]) == 1

    @qm.qkernel
    def sample() -> qm.Shot[qm.Bits[1]]:
        """Retain a nonzero basis state under zero-time evolution."""

        return qm.measure(evolution(qm.prepare((1,))))

    assert qm.run(sample, on=qm.Reference(), shots=4).result.counts == {(1,): 4}


@pytest.mark.parametrize("constant,expected", ((0.0, (0, 0)), (2.0, (1, 0))))
def test_qdrift_automatic_scalar_evolution_keeps_exact_controlled_phase(
    constant: float, expected: tuple[int, ...]
) -> None:
    """Automatic zero and scalar-identity kernels keep their exact phases."""

    evolution = qdrift(
        qm.Hamiltonian.identity(constant, num_qubits=1),
        t=math.pi / 2.0,
        epsilon=0.01,
        num_circuits=1,
    )[0]

    @qm.qkernel
    def sample() -> qm.Shot[qm.Bits[2]]:
        """Read the scalar phase through an ancilla interferometer."""

        control = qm.h(qm.qubits(1))
        control, target = qm.control(evolution, control, qm.qubits(1))
        control = qm.h(control)
        return qm.measure(qm.concat(control, target))

    assert qm.run(sample, on=qm.Reference(), shots=4).result.counts == {expected: 4}


def test_qdrift_requires_native_step_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Automatic counts cannot silently fall back to Python arithmetic."""

    module = importlib.import_module("qamomile.stdlib.qdrift")
    monkeypatch.delattr(module.native, "qdrift_step_count")
    with pytest.raises(TypeError, match="native"):
        qdrift(qm.X(0), t=1.0, epsilon=0.1, num_circuits=1)
    assert len(qdrift(qm.X(0), t=1.0, steps=2, num_circuits=1)) == 1


@pytest.mark.parametrize("projection", (None, 0, -1, True, 2.0))
def test_qdrift_rejects_malformed_native_step_count(
    monkeypatch: pytest.MonkeyPatch, projection: object
) -> None:
    """Only a native positive integer may determine the circuit topology."""

    module = importlib.import_module("qamomile.stdlib.qdrift")
    monkeypatch.setattr(module.native, "qdrift_step_count", lambda *_args: projection)
    with pytest.raises(TypeError):
        qdrift(qm.X(0), t=1.0, epsilon=0.1, num_circuits=1)
