# ruff: noqa: F821 -- widths are closed into generated source annotations.

"""Seeded qDRIFT ensembles composed from ordinary Pauli time evolution.

Rust computes step counts, coefficient normalization, and weighted sampling;
Python closes the resulting immutable schedules into source kernels. Randomness
never enters their build, compilation, or execution paths.

Each kernel packs its sampled order into integers, a fixed number of bits per
step, and reads them in counted loops with a single time scale shared by every
step. Its word table lists only the Pauli words that the circuit sampled, so a
kernel grows with its step count and with the words it sampled, not with the
Hamiltonian's term count.

The compiler alone decides whether a kernel fits its QCore package limits. This
module does not check them, so an oversized circuit is rejected by the compiler
when it is specialized or compiled.
"""

from __future__ import annotations

import hashlib
import math
import warnings

import qamomile as qm
from qamomile._native import compiler as native

_Schedule = tuple[tuple[int, float], ...]

# Captured integers reach the compiler as decimal source text, and Python can
# be configured to refuse such text beyond a digit count that is never lower
# than 640. An integer of this many bits has at most 617 digits.
_MAX_PACKED_BITS = 2_048


def qdrift(
    hamiltonian: qm.Hamiltonian,
    *,
    steps: int | None = None,
    num_circuits: int,
    seed: int | None = None,
    t: float | None = None,
    epsilon: float | None = None,
) -> tuple[qm.QKernel, ...]:
    """Construct independently sampled, reproducible qDRIFT evolution kernels.

    With ``t=None``, each returned kernel accepts ``state: Q[Bits[n]]`` and
    ``time: Param[Real]``. With a finite ``t``, the time is embedded and each
    kernel accepts only ``state``. Both return an evolved register of the same
    width.
    For ``H = c0 I + sum_j cj Pj``, nonidentity Pauli words are sampled with
    probability ``abs(cj) / sum_j abs(cj)``. Every draw evolves its unit Pauli
    word for ``sign(cj) * sum_j abs(cj) * time / steps``. The scalar identity
    contribution is retained exactly as a global phase.

    Specify ``steps`` directly, or provide ``epsilon`` and ``t`` to
    derive a step count from Campbell's full bound
    ``2 * (lambda * t)**2 / N * exp(2 * lambda * abs(t) / N)``.
    Here ``lambda`` excludes the identity coefficient. ``epsilon`` is an
    absolute diamond-distance tolerance for the average over circuit draws,
    not an individual-circuit or finite-shot error rate. ``epsilon`` requires
    a supplied ``t``, including when ``steps`` is also given. If both ``steps``
    and ``epsilon`` are supplied, a ``UserWarning`` is emitted and ``steps``
    takes precedence; ``epsilon`` is ignored and no tolerance is guaranteed.

    Sampling happens only here. Reusing a kernel preserves its sampled order,
    including at another runtime time when ``t=None``. Measurement shots and their
    random seed belong to ordinary execution. Equal circuits are valid independent draws. With an
    explicit seed, increasing ``num_circuits`` preserves the existing prefix
    for the same other inputs. Seed reproducibility assumes the same Qamomile
    version; save built programs to retain an ensemble across versions. Invert
    a circuit with ``qm.adjoint`` rather than merely negating its time.

    This factory samples individual Pauli words. It does not perform the
    excitation-group sampling or classical diagonalization of molecular SqDRIFT.
    The standard qDRIFT error guarantee concerns the average over circuit draws,
    not the error of every individual returned kernel.

    The returned kernels are not specialized here. A circuit with too many
    steps or sampled words for the compiler's QCore package limits is rejected
    by the compiler when it is specialized or compiled.

    Args:
        hamiltonian (qm.Hamiltonian): Finite Hermitian Pauli sum with positive
            register width. Zero and scalar-identity operators are supported.
        steps (int | None): Positive number of draws per circuit, not measurement
            shots. If None, derive it from epsilon and t.
        num_circuits (int): Positive number of independently sampled kernels.
        seed (int | None): Circuit-generation seed. The default, None, draws a
            fresh ensemble; an integer makes construction reproducible.
        t (float | None): Finite signed evolution time to embed in each kernel.
            The default, None, leaves time as a runtime kernel parameter.
        epsilon (float | None): Positive finite target diamond-distance error.
            Requires t. Required when steps is None; ignored with a warning
            when steps is supplied.

    Returns:
        tuple[qm.QKernel, ...]: Exactly ``num_circuits`` fixed-width evolution
        kernels, including a one-element tuple when ``num_circuits`` is one.

    Raises:
        TypeError: If input types or installed native capabilities are invalid.
        ValueError: If steps and epsilon are both absent, epsilon lacks t, or an
            input or computed count is outside its supported domain.
    """

    if not isinstance(hamiltonian, qm.Hamiltonian):
        raise TypeError("hamiltonian must be a Hamiltonian")
    for name, value in (("steps", steps), ("num_circuits", num_circuits)):
        if name == "steps" and value is None:
            continue
        if type(value) is not int:
            raise TypeError(f"{name} must be an integer")
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    if seed is not None and type(seed) is not int:
        raise TypeError("seed must be an integer or None")
    if t is not None:
        if isinstance(t, bool) or not isinstance(t, (int, float)):
            raise TypeError("t must be a real number or None")
        try:
            t = float(t)
        except OverflowError as error:
            raise ValueError("t must be finite") from error
        if not math.isfinite(t):
            raise ValueError("t must be finite")
    if epsilon is not None and t is None:
        raise ValueError("t must be provided when epsilon is specified")

    width = hamiltonian.num_qubits
    if width <= 0:
        raise ValueError("qDRIFT requires a positive Hamiltonian width")
    if not hamiltonian.is_hermitian:
        raise ValueError("qDRIFT requires a Hermitian Hamiltonian")
    coefficients = tuple(coefficient.real for _, coefficient in hamiltonian.terms)
    if steps is None:
        if epsilon is None or t is None:
            raise ValueError("provide steps, or both epsilon and t")
        steps = _automatic_steps(coefficients, epsilon, t)
    elif epsilon is not None:
        warnings.warn(
            "Both steps and epsilon were provided; steps takes precedence. "
            "epsilon is ignored.",
            UserWarning,
            stacklevel=2,
        )
    constant = hamiltonian.constant.real
    if not hamiltonian.terms:
        evolutions = (_phase_evolution(width, constant),) * num_circuits
    else:
        schedules = _native_schedules(coefficients, steps, num_circuits, seed)
        words = tuple(word for word, _ in hamiltonian.terms)
        negative = tuple(coefficient < 0.0 for coefficient in coefficients)
        evolutions = tuple(
            _evolution(width, constant, schedule, words, negative)
            for schedule in schedules
        )
    if t is None:
        return evolutions
    return tuple(_at_time(evolution, width, t) for evolution in evolutions)


def _automatic_steps(
    coefficients: tuple[float, ...], epsilon: float, time: float
) -> int:
    """Request an error-bound step count from the Rust mathematical kernel.

    Args:
        coefficients (tuple[float, ...]): Nonidentity real coefficients in
            canonical Hamiltonian term order; empty for an exact scalar phase.
        epsilon (float): Requested positive finite diamond-distance tolerance.
        time (float): Finite signed evolution time.

    Returns:
        int: Positive number of steps satisfying the full qDRIFT bound.

    Raises:
        TypeError: If values are not real numbers, native selection is missing,
            or its count projection is invalid.
        ValueError: If values or the resulting count are not representable or
            outside their supported domain.
    """

    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
        raise TypeError("epsilon must be a real number")
    derive = getattr(native, "qdrift_step_count", None)
    if not callable(derive):
        raise TypeError("native qDRIFT step selection is unavailable")
    try:
        steps = derive(list(coefficients), time, float(epsilon))
    except OverflowError as error:
        raise ValueError("epsilon must be finite") from error
    if type(steps) is not int or steps <= 0:
        raise TypeError("native qDRIFT step count must be a positive integer")
    return steps


def _at_time(evolution: qm.QKernel, width: int, time: float) -> qm.QKernel:
    """Bind a fixed evolution time through ordinary kernel composition.

    Args:
        evolution (qm.QKernel): Sampled transform accepting state and time.
        width (int): Positive register width.
        time (float): Finite signed evolution time to embed.

    Returns:
        qm.QKernel: Transform accepting only the state to evolve.
    """

    @qm.qkernel
    def evolve_at_time(
        state: qm.Q[qm.Bits[width]],  # type: ignore[valid-type]
    ) -> qm.Q[qm.Bits[width]]:  # type: ignore[valid-type]
        """Apply the sampled evolution at its fixed time.

        Args:
            state (qm.Q[qm.Bits[width]]): Owned register to evolve.

        Returns:
            qm.Q[qm.Bits[width]]: Evolved register.
        """

        return evolution(state, time)

    return evolve_at_time


def _native_schedules(
    coefficients: tuple[float, ...], steps: int, num_circuits: int, seed: int | None
) -> tuple[_Schedule, ...]:
    """Obtain immutable sampled schedules from the Rust mathematical kernel.

    Args:
        coefficients (tuple[float, ...]): Nonzero finite real coefficients in
            canonical Hamiltonian term order.
        steps (int): Positive number of sampled terms per circuit.
        num_circuits (int): Positive number of independently sampled circuits.
        seed (int | None): Circuit-generation seed, or None for fresh randomness.

    Returns:
        tuple[_Schedule, ...]: Immutable sampled term indices and time scales.
        Every scale has the same magnitude and the sign of its term's
        coefficient.

    Raises:
        TypeError: If native sampling is unavailable or returns an invalid shape.
        ValueError: If counts, normalization, or time scales are unrepresentable.
    """

    sample = getattr(native, "qdrift_schedules", None)
    if not callable(sample):
        raise TypeError("native qDRIFT sampling is unavailable")
    seed_bytes = (
        None
        if seed is None
        else seed.to_bytes((seed.bit_length() + 8) // 8, "little", signed=True)
    )
    try:
        projection = sample(list(coefficients), steps, num_circuits, seed_bytes)
    except OverflowError as error:
        raise ValueError("qDRIFT counts exceed the native index range") from error
    shape_error = "native qDRIFT schedules have an invalid shape"
    if not isinstance(projection, list) or len(projection) != num_circuits:
        raise TypeError(shape_error)
    schedules: list[_Schedule] = []
    magnitude: float | None = None
    for schedule in projection:
        if not isinstance(schedule, list) or len(schedule) != steps:
            raise TypeError(shape_error)
        for operation in schedule:
            if (
                not isinstance(operation, tuple)
                or len(operation) != 2
                or type(operation[0]) is not int
                or not 0 <= operation[0] < len(coefficients)
                or type(operation[1]) is not float
                or not math.isfinite(operation[1])
                or operation[1] == 0.0
            ):
                raise TypeError(shape_error)
            if magnitude is None:
                magnitude = abs(operation[1])
            # The kernels store one shared scale and each word's sign, so a
            # schedule that needs a scale per step cannot be represented.
            if abs(operation[1]) != magnitude or (operation[1] < 0.0) != (
                coefficients[operation[0]] < 0.0
            ):
                raise TypeError(shape_error)
        schedules.append(tuple(schedule))
    return tuple(schedules)


def _sampled_terms(schedule: _Schedule) -> tuple[int, ...]:
    """List the distinct Hamiltonian terms that one schedule draws.

    Args:
        schedule (_Schedule): Sampled term indices and signed time scales.

    Returns:
        tuple[int, ...]: Distinct term indices in ascending order.
    """

    return tuple(sorted({index for index, _ in schedule}))


def _term_builder(
    width: int, words: tuple[qm.PauliWord, ...], negative: tuple[bool, ...]
) -> qm.QKernel:
    """Close signed unit Pauli words into one constant observable table.

    Args:
        width (int): Positive register width.
        words (tuple[qm.PauliWord, ...]): Words sampled by one circuit, in
            Hamiltonian term order.
        negative (tuple[bool, ...]): Whether each word's coefficient is negative.

    Returns:
        qm.QKernel: Constant observable-table builder for those words.
    """

    # List literals give the source compiler indexable arrays. Captured Python
    # tuples are products and cannot be indexed by a symbolic Const parameter.
    digest = hashlib.sha256(repr((width, words, negative)).encode()).hexdigest()[:16]
    name = f"qdrift_terms_{digest}"
    statements: list[str] = []
    names: list[str] = []
    for number, (pauli_word, is_negative) in enumerate(zip(words, negative)):
        word = f"word_{number}"
        names.append(word)
        sign = "-" if is_negative else "+"
        statements.append(f"    {word} = qm.zero_observable({width}) {sign} 1.0")
        for factor in pauli_word.factors:
            statements.append(
                f"    {word} = {word} * qm.{factor.pauli.value}({factor.index})"
            )
    statements.append(f"    return [{', '.join(names)}]")
    body = "\n".join(statements)
    source = f'''import qamomile as qm

@qm.qkernel
def {name}() -> qm.Const[qm.Vector[qm.Observable, {len(words)}]]:
    """Construct signed unit Pauli words once before the sampled loop.

    Returns:
        qm.Const[qm.Vector[qm.Observable, {len(words)}]]: Constant signed words.
    """
{body}
'''
    return qm.QKernel(
        module_name=f"qamomile.stdlib.qdrift_terms_{digest}",
        function_name=name,
        source_text=source,
        display_name="qdrift_terms.py",
    )


def _packed_order(
    indices: tuple[int, ...], bits_per_step: int, per_run: int
) -> tuple[int, ...]:
    """Pack one sampled order into integers that each hold a run of steps.

    Args:
        indices (tuple[int, ...]): Table index of the word applied at each
            step; not empty.
        bits_per_step (int): Number of bits that hold one index; zero when
            the table has a single word.
        per_run (int): Positive number of steps held by every integer but
            the last.

    Returns:
        tuple[int, ...]: One integer per run of consecutive steps, in order.
        The index of step ``k`` within a run occupies ``bits_per_step`` bits
        starting at bit ``bits_per_step * k``. The last run holds the
        remaining one to ``per_run`` steps.
    """

    return tuple(
        sum(index << (bits_per_step * step) for step, index in enumerate(run))
        for run in (
            indices[start : start + per_run]
            for start in range(0, len(indices), per_run)
        )
    )


def _evolution(
    width: int,
    constant: float,
    schedule: _Schedule,
    words: tuple[qm.PauliWord, ...],
    negative: tuple[bool, ...],
) -> qm.QKernel:
    """Close one sampled order into a time-parametric quantum transform.

    Args:
        width (int): Positive register width.
        constant (float): Exact scalar-identity Hamiltonian coefficient.
        schedule (_Schedule): Sampled term indices and signed time scales.
        words (tuple[qm.PauliWord, ...]): Words in Hamiltonian term order.
        negative (tuple[bool, ...]): Whether each word's coefficient is negative.

    Returns:
        qm.QKernel: Fixed-schedule transform accepting a state and time.
    """

    has_phase = constant != 0.0
    # The signs live in the table, so every step shares this positive scale.
    # It keeps the normalization over every Hamiltonian term.
    scale = abs(schedule[0][1])
    # The table lists only the sampled words, and each draw refers to its
    # word's position in that table.
    sampled = _sampled_terms(schedule)
    position = {term: slot for slot, term in enumerate(sampled)}
    term_table = _term_builder(
        width,
        tuple(words[term] for term in sampled),
        tuple(negative[term] for term in sampled),
    )
    # One integer constant per step costs far more in QCore than the few bits
    # an index needs, so the order is packed and each step reads its own bits.
    # Every loop below has a step count fixed when the kernel is built, which
    # resource analysis and loop expansion need. The integers that hold a full
    # run share one loop, and a shorter run left at the end has its own.
    steps = len(schedule)
    bits_per_step = (len(sampled) - 1).bit_length()
    mask = (1 << bits_per_step) - 1
    per_run = min(steps, _MAX_PACKED_BITS // bits_per_step) if bits_per_step else steps
    packed = _packed_order(
        tuple(position[term] for term, _ in schedule), bits_per_step, per_run
    )
    runs = packed[: steps // per_run]
    tail_steps = steps % per_run
    has_tail = tail_steps > 0
    tail = packed[-1] if has_tail else 0

    @qm.qkernel
    def evolve(
        state: qm.Q[qm.Bits[width]],  # type: ignore[valid-type]
        time: qm.Param[qm.Real],  # type: ignore[valid-type]
    ) -> qm.Q[qm.Bits[width]]:  # type: ignore[valid-type]
        """Apply the sampled Pauli evolutions in their original order.

        Args:
            state (qm.Q[qm.Bits[width]]): Owned register to evolve.
            time (qm.Param[qm.Real]): Finite signed evolution time.

        Returns:
            qm.Q[qm.Bits[width]]: Evolved register.
        """

        hamiltonians = term_table()
        # These are the same for every step, so they are bound once here. Used
        # inside a loop, each would be computed again in every step.
        angle = time * scale
        field = bits_per_step
        low = mask
        for run in runs:
            for step in range(per_run):
                state = qm.pauli_evolve(
                    state, hamiltonians[(run >> (field * step)) & low], angle
                )
        if has_tail:
            for step in range(tail_steps):
                state = qm.pauli_evolve(
                    state, hamiltonians[(tail >> (field * step)) & low], angle
                )
        if has_phase:
            state = qm.global_phase(state, -constant * time)
        return state

    return evolve


def _phase_evolution(width: int, constant: float) -> qm.QKernel:
    """Construct the exact evolution of a zero or scalar-identity Hamiltonian.

    Args:
        width (int): Positive register width.
        constant (float): Scalar-identity Hamiltonian coefficient.

    Returns:
        qm.QKernel: Transform with the same state/time signature as qDRIFT.
    """

    has_phase = constant != 0.0

    @qm.qkernel
    def evolve_phase(
        state: qm.Q[qm.Bits[width]],  # type: ignore[valid-type]
        time: qm.Param[qm.Real],  # type: ignore[valid-type]
    ) -> qm.Q[qm.Bits[width]]:  # type: ignore[valid-type]
        """Retain the exact scalar phase without sampling any Pauli terms.

        Args:
            state (qm.Q[qm.Bits[width]]): Owned register to evolve.
            time (qm.Param[qm.Real]): Finite signed evolution time.

        Returns:
            qm.Q[qm.Bits[width]]: Register with its scalar phase applied.
        """

        if has_phase:
            state = qm.global_phase(state, -constant * time)
        return state

    return evolve_phase


__all__ = ["qdrift"]
