# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# ---
# tags: [algorithm, simulation]
# ---
#
# # qDRIFT: Randomized Time Evolution
#
# This notebook simulates the Rabi oscillation of a single qubit with the quantum stochastic drift protocol (qDRIFT), using `qamomile.stdlib.qdrift`. We compare the measured distribution with the ideal distribution computed exactly from small matrices, and compare the distance between the circuit-averaged measurement distribution and the ideal distribution with the upper bound proved in the original paper. Finally, we use Qamomile's resource estimation to count the term evolutions for a target error and compare the count with the paper's estimate.

# %%
# Install Qamomile; the ideal reference uses NumPy.
# # !pip install qamomile

# %%
import itertools
import os
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

import qamomile as qm
from qamomile.stdlib import qdrift

docs_test_mode = os.environ.get("QAMOMILE_DOCS_TEST") == "1"

# %% [markdown]
# ## Background
#
# Understanding molecules and materials involves studying how their quantum states change over time. These calculations become difficult for classical computers as the systems grow. Hamiltonian simulation uses a quantum computer to reproduce that evolution. It also supports phase estimation, for example when computing molecular energies {cite:p}`10.1103/PhysRevLett.123.070503`.
#
# For a Hamiltonian $H$, the target operation is $e^{-itH}$. Suzuki–Trotter decompositions are a standard **deterministic method**: they combine short evolutions under individual terms in a fixed sequence. Finer time steps improve accuracy but require more quantum gates. The more terms a problem has, the longer the circuit becomes. In a long circuit, the noise from gate operations accumulates and can affect the measurement results.
#
# Campbell proposed qDRIFT as a **randomized method** for reducing this circuit cost {cite:p}`10.1103/PhysRevLett.123.070503`. It samples terms with probabilities proportional to their coefficient magnitudes and builds a circuit from short evolutions under those terms. A circuit need not visit every Hamiltonian term. The paper compares term-evolution counts sufficient to guarantee a target accuracy and finds smaller counts for qDRIFT in molecular examples with many terms. The advantage depends on the coefficients, time, and target accuracy; higher-order Suzuki–Trotter decompositions can be preferable for long times or high precision.
#
# The qDRIFT approximation guarantee concerns the **averaged quantum channel**: the state transformation averaged over all circuit choices. It does not promise the same error for each sampled circuit. Our small two-term example illustrates how qDRIFT works and how this error behaves.

# %% [markdown]
# ## Problem Settings
#
# Consider a driven two-level system described in a rotating frame by the Rabi Hamiltonian
#
# $$H=\frac{\omega}{2}Z+\frac{\Omega}{2}X.$$
#
# Here, $\omega$ is the detuning angular frequency and $\Omega$ is the drive's Rabi angular frequency. Use $\omega=1.2$ and $\Omega=0.8$, so $H=0.6Z+0.4X$.
#
# Define this Hamiltonian with Qamomile's Pauli operators.

# %%
n_qubits = 1
omega = 1.2
drive = 0.8
hamiltonian = 0.5 * omega * qm.Z(0) + 0.5 * drive * qm.X(0)

assert len(hamiltonian.terms) == 2
term_labels = [
    f"{coefficient.real:g} * "
    + " ".join(f"{factor.pauli.value}{factor.index}" for factor in word.factors)
    for word, coefficient in hamiltonian.terms
]
print("Hamiltonian terms:", ", ".join(term_labels))


# %% [markdown]
# As the output shows, this Hamiltonian consists of two terms, $0.4X$ and $0.6Z$.
#
# Start in $|0\rangle$ and evolve for $t=1.5$. We compare the probabilities of measuring 0 and 1 after qDRIFT evolution with those from the ideal evolution $e^{-itH}|0\rangle$. The operators $Z$ and $X$ do not commute, so simply applying their individual evolutions once does not in general reproduce evolution under the full Hamiltonian.

# %% [markdown]
# ## Algorithm

# %% [markdown]
# Write the target Hamiltonian as $H=\sum_{j=1}^{L}h_jH_j$, where each coefficient $h_j$ is real and each $H_j$ is a Hermitian operator normalized so that its largest singular value is 1. We assume that the evolution $e^{-i\tau H_j}$ under each $H_j$ can be implemented on a quantum computer. The paper takes each $h_j$ to be positive; here we use signed coefficients and handle the sign inside $V_j$ below. Define the sum of the coefficient magnitudes,
#
# $$\lambda=\sum_j|h_j|,$$
#
# and use it to define the sampling probability for each index $j$:
#
# $$p_j=|h_j|/\lambda.$$
#
# These probabilities define a qDRIFT circuit with $N$ steps:
#
# 1. Draw $N$ indices independently with replacement, using probabilities $p_j$.
# 2. For each draw $j$, construct and apply the following operation to the circuit:
#    $$V_j=\exp\!\left[-i\,\mathrm{sign}(h_j)\frac{\lambda t}{N}H_j\right].$$
#
# These $N$ term evolutions make one circuit.

# %% [markdown]
# (qdrift-error-guarantee)=
# ### Error guarantee

# %% [markdown]
# Campbell's analysis {cite:p}`10.1103/PhysRevLett.123.070503` gives the following upper bound on the difference between evolution averaged over **all circuit choices** and ideal evolution under $H$ ([Appendix B, Eq. (B13)](https://arxiv.org/pdf/1811.08017#page=7)).
#
# $$B_N = \frac{2\lambda^2t^2}{N}e^{2\lambda|t|/N} \approx \frac{2\lambda^2t^2}{N}.$$
#
# Note that $B_N$ is a label introduced for this notebook. The approximation on the right applies for sufficiently large $N$; the calculations in this notebook retain the exponential factor. Choosing $N$ such that $B_N\le\epsilon$ guarantees error at most the target $\epsilon$. Note also that this error does not directly concern each sampled circuit or empirical results obtained from finitely many circuits and shots; it concerns the difference between the qDRIFT state transformation averaged over all circuit choices and the state transformation under ideal evolution.

# %% [markdown]
# (qdrift-probability-error)=
# ### Probability error compared in this notebook
#
# To summarize the difference between measurement probabilities, this notebook uses the classical trace distance. For two probability distributions $p,q$ over measured bit strings $b$, define
#
# $$D(p,q)=\frac12\sum_b|p(b)-q(b)|$$
#
# (Section 9.1 of {cite:t}`10.1017/CBO9780511976667`).
#
# The classical trace distance between the distribution of measurement outcomes under qDRIFT evolution averaged over all circuit choices and the distribution of measurement outcomes under ideal evolution is at most $B_N$ from the [error guarantee](#qdrift-error-guarantee). This follows from the facts below.
#
# First, the quantum trace distance, which measures the difference between two quantum states, equals the maximum classical trace distance between the probability distributions obtained from any measurement (Theorem 9.1 in Section 9.2.1 of {cite:t}`10.1017/CBO9780511976667`). The classical trace distance between the probabilities from a computational-basis measurement is therefore at most the quantum trace distance between the two states before measurement: the averaged qDRIFT output state and the ideal output state.
#
# Second, this quantum trace distance is at most the diamond distance that the paper uses to evaluate the error, for any input state ([Appendix A](https://arxiv.org/pdf/1811.08017#page=6) of {cite:t}`10.1103/PhysRevLett.123.070503`). The diamond distance is at most $B_N$, so the classical trace distance is also at most $B_N$.
#
# We omit the derivations here; see the references above for details.

# %% [markdown]
# ## Implementation
#
# Qamomile's `qdrift` accepts a Hamiltonian written as a sum of **Pauli words** and treats each nonidentity Pauli word as an $H_j$. A Pauli word is a tensor product of single-qubit $I$, $X$, $Y$, and $Z$ operators. For example, $Y_1X_2$ acts on two qubits: qubit 1 and qubit 2. A Pauli word is a Hermitian operator whose largest singular value is 1, so it satisfies the conditions in the Algorithm section. Each $V_j$ is then an evolution under a single Pauli word, which we call a Pauli evolution below. A term proportional to the identity is not sampled; it is applied as a global phase.
#
# The `hamiltonian` defined in Problem Settings has this form. `qdrift` computes $\lambda$ and the sampling probabilities $p_j$ internally from the coefficients $h_j$ of the Hamiltonian, so you do not need to compute them yourself.

# %% [markdown]
# ### Constructing and running qDRIFT circuits
#
# In addition to the step count $N$, let $K$ be the number of circuits generated and $S$ the number of measurements of each circuit.
#
# | Quantity | Meaning | API setting |
# | --- | --- | --- |
# | $N$ | Pauli evolutions in one circuit | `qdrift(..., steps=N)` |
# | $K$ | Independently drawn circuits | `qdrift(..., num_circuits=K)` |
# | $S$ | Measurements of each circuit | `qm.run(..., shots=S)` |
# | $t$ | Evolution time fixed during circuit generation | `qdrift(..., t=t)` |
# | $\epsilon$ | Target error for the averaged evolution | `qdrift(..., t=t, epsilon=epsilon)` |
#
# `qdrift` is a Python function returning a tuple of `QKernel`s. Each kernel takes the qubit register to evolve as its `state` argument and returns the evolved register. With a numeric `t`, `state` is the only argument. With `t=None` (the default), the kernel also takes the time as a `time` argument, so the evolution time can be supplied at execution.
#
# The sampled terms are fixed when the circuits are generated. An integer `seed` makes the draws reproducible; the default `seed=None` draws a fresh ensemble on each call. Changing the measurement seed or shots does not resample the terms. Changing the execution time of a kernel created with `t=None` also retains the sampled terms.
#
# Below, we define `qdrift_sampler` to prepare for execution and `counted_pauli_evolutions` to inspect qDRIFT circuits. `qdrift_sampler` adds preparation of $|0\rangle$ and measurement to a kernel with fixed time. `counted_pauli_evolutions` checks the number of Pauli evolutions in a circuit.


# %%
def qdrift_sampler(evolution: qm.QKernel) -> qm.QKernel:
    """Wrap one fixed random evolution with preparation and measurement."""

    @qm.qkernel
    def sample() -> qm.Shot[qm.Bits[1]]:
        """Measure the evolved one-qubit zero state."""

        return qm.measure(evolution(qm.qubits(1)))

    return sample


def counted_pauli_evolutions(program) -> int:
    """Read the exact abstract Pauli-evolution count from a program."""

    metric = qm.resources.logical_operation_count("quantum.pauli_evolution")
    lower, upper = qm.resources.logical(program).metric(metric).numeric_enclosure()
    assert lower == upper
    return int(lower)


# %% [markdown]
# ### Choosing the step count from a target error
#
# Supply `epsilon` with a numeric `t` to choose $N$ automatically using $B_N\le\epsilon$ from the [error guarantee](#qdrift-error-guarantee). The calculation includes the exponential factor. This example fixes the evolution time and generates four circuits with a target error of 0.1. We inspect their operation counts to see the selected $N$.
#
# When choosing steps automatically, `epsilon` must be positive and finite. It requires `t` because the required step count depends on the evolution time. Specifying `epsilon` with `t=None` raises an error, even if `steps` is also present. If both `steps` and `epsilon` are supplied with a numeric `t`, Qamomile warns and uses `steps`, without checking or using `epsilon`; the supplied step count need not satisfy the target error.
#
# The target applies to evolution averaged over **all circuit choices**. Note that it does not guarantee that the measurement error from these four circuits will be below 0.1.

# %%
evolution_time = 1.5
target_error = 0.1
target_evolutions = qdrift(
    hamiltonian,
    t=evolution_time,
    epsilon=target_error,
    num_circuits=4,
    seed=42,
)
automatic_steps = counted_pauli_evolutions(qdrift_sampler(target_evolutions[0]))
assert all(
    counted_pauli_evolutions(qdrift_sampler(evolution)) == automatic_steps
    for evolution in target_evolutions
)
print(f"Target error: {target_error:g}; selected steps N: {automatic_steps}")


# %% [markdown]
# For a target error of 0.1, $N=48$ is selected. The Result section checks that the bound at this $N$ is within the target error.

# %% [markdown]
# ## Result
#
# Use the classical trace distance defined in [Probability error](#qdrift-probability-error) to compare measurements with ideal probabilities. In each experiment, measure $K$ circuits $S$ times each, sum their counts, and divide by the total shot count $KS$. Equal shots per circuit give each circuit equal weight.
#
# To show variability, we repeat the experiment five times with different circuit-generation and measurement seeds. Within each repeat, we measure each circuit once. The point for a given $K$ pools the counts of the first $K$ circuits of the same ensemble, so points at different $K$ share measurements and are not independent. Circuits generated for another $N$ are measured with the same seeds. Changing $N$ also changes the angle $\lambda t/N$ of each step, so we generate circuits for that step count.

# %% [markdown]
# ### Ideal evolution under the full Hamiltonian
#
# Compute the comparison target directly from the full $2\times2$ matrix of $H$:
#
# $$|\psi_{\mathrm{ideal}}\rangle=e^{-itH}|0\rangle,\qquad
# p_{\mathrm{ideal}}(b)=|\langle b|\psi_{\mathrm{ideal}}\rangle|^2.$$
#
# NumPy evaluates this small matrix calculation without measurement sampling. For qDRIFT, we execute the generated circuits on `qm.Reference()` and pool their measurement counts.


# %%
def unitary(matrix: np.ndarray, time: float) -> np.ndarray:
    """Exponentiate a small Hermitian matrix through its eigendecomposition."""

    values, vectors = np.linalg.eigh(matrix)
    return (vectors * np.exp(-1j * time * values)) @ vectors.conj().T


basis = tuple(itertools.product((0, 1), repeat=n_qubits))
h_matrix = qm.linalg.subspace_hamiltonian(basis, hamiltonian)
initial_state = np.zeros(len(basis), dtype=complex)
initial_state[0] = 1.0

assert h_matrix.shape == (2, 2)
assert np.allclose(h_matrix, h_matrix.conj().T)

ideal_state = unitary(h_matrix, evolution_time) @ initial_state
ideal_probabilities = np.abs(ideal_state) ** 2


assert ideal_probabilities.shape == (len(basis),)
assert np.all(ideal_probabilities >= 0)
assert np.isclose(ideal_probabilities.sum(), 1.0, atol=1e-12, rtol=0)
assert np.allclose(unitary(h_matrix, 0.0) @ initial_state, initial_state)


# %% [markdown]
# Qamomile returns measurements as tuples in qubit order, `(b_0,)`. We pass all bit strings in the same order to `subspace_hamiltonian`, keeping the matrix and measurement probabilities aligned. Here, we define helper functions for this.


# %%
def probabilities_from_counts(counts: dict) -> np.ndarray:
    """Place measured bit tuples in the explicitly chosen basis order."""

    total = sum(counts.values())
    assert total > 0
    assert all(bits in basis for bits in counts)
    probabilities = np.asarray([counts.get(bits, 0) / total for bits in basis])
    assert np.isclose(probabilities.sum(), 1.0)
    return probabilities


def classical_trace_distance(
    probabilities: np.ndarray, ideal_probabilities: np.ndarray
) -> float:
    """Compare one computational-basis distribution with the exact target."""

    return float(np.abs(probabilities - ideal_probabilities).sum() / 2.0)


# %% [markdown]
# ### Probabilities averaged over all circuit choices and the bound
#
# $B_N$ from the [error guarantee](#qdrift-error-guarantee) bounds the classical trace distance between **measurement probabilities averaged over all circuit choices** and the ideal probabilities. We prepare the calculation of this distance and of $B_N$ here, so that we can compare them directly with the experimental results later. Instead of sampling finitely many circuits or measurement outcomes, we evaluate the average directly with small matrices, removing circuit- and measurement-sampling variability.
#
# The code uses a density matrix to represent the state. It applies each possible term evolution, averages the resulting states with their sampling probabilities, and repeats this step $N$ times. The final diagonal entries give the measurement probabilities. This computes the average output over all $N$-step circuits; it does not apply an $N$-step circuit another $N$ times.
#
# This calculation gives the probability error for this initial state and measurement. It does not compute the diamond distance analyzed in the paper.
#
# :::{note}
# Matrix calculations are practical for this one-qubit example, but are not intended to replace quantum simulation for large systems.
# :::
#
# This calculation needs $\lambda$ and the sampling probabilities $p_j$. Here, we compute the same values that `qdrift` uses internally from the Hamiltonian coefficients.

# %%
coefficients = np.asarray([coefficient.real for _, coefficient in hamiltonian.terms])
lambda_value = float(np.abs(coefficients).sum())
draw_probabilities = np.abs(coefficients) / lambda_value

assert np.isclose(draw_probabilities.sum(), 1.0)
print(f"lambda = {lambda_value:g}; probabilities =", draw_probabilities)

# %% [markdown]
# Here $\lambda=1$, and the $X$ and $Z$ terms are drawn with probabilities 0.4 and 0.6.
#
# Next, prepare the matrix of each term and the density matrix of the initial state. We also check that the term matrices weighted by their coefficients sum to the matrix of $H$.

# %%
pauli_matrices = tuple(
    qm.linalg.subspace_hamiltonian(
        basis, qm.Hamiltonian(((word, 1.0),), num_qubits=n_qubits)
    )
    for word, _ in hamiltonian.terms
)
initial_density = np.outer(initial_state, initial_state.conj())

assert np.allclose(
    sum(
        coefficient * matrix
        for coefficient, matrix in zip(coefficients, pauli_matrices)
    ),
    h_matrix,
)


# %% [markdown]
# Define a function that computes the averaged state. `check_density` checks that the result satisfies the conditions of a density matrix.


# %%
def check_density(density: np.ndarray) -> None:
    """Check a small density matrix within floating-point tolerance."""

    assert np.allclose(density, density.conj().T, atol=1e-12, rtol=0)
    assert np.isclose(np.trace(density), 1.0, atol=1e-12, rtol=0)
    assert np.linalg.eigvalsh(density).min() >= -1e-12


def qdrift_average_density(steps: int, time: float) -> np.ndarray:
    """Apply the averaged qDRIFT step repeatedly to the initial state."""

    operators = tuple(
        unitary(matrix, np.sign(coefficient) * lambda_value * time / steps)
        for matrix, coefficient in zip(pauli_matrices, coefficients)
    )
    density = initial_density.copy()
    for _ in range(steps):
        density = sum(
            probability * operator @ density @ operator.conj().T
            for probability, operator in zip(draw_probabilities, operators)
        )
    check_density(density)
    return density


assert np.allclose(qdrift_average_density(3, 0.0), initial_density)


# %% [markdown]
# Define a function for the classical trace distance between the averaged probabilities and the ideal probabilities, and a function for the upper bound $B_N$.


# %%
def qdrift_average_distance(steps: int, time: float) -> float:
    """Compare averaged qDRIFT probabilities with the ideal ones at one time."""

    average_probabilities = np.diag(qdrift_average_density(steps, time)).real
    ideal = np.abs(unitary(h_matrix, time) @ initial_state) ** 2
    return classical_trace_distance(average_probabilities, ideal)


def paper_error_bound(steps: int, time: float) -> float:
    """Evaluate Campbell's diamond-distance upper bound, including its exponential."""

    scale = lambda_value * abs(time)
    return float(2 * scale**2 / steps * np.exp(2 * scale / steps))


assert qdrift_average_distance(3, 0.0) <= 1e-12
assert paper_error_bound(3, 0.0) == 0.0

# %% [markdown]
# In the Implementation section, we chose $N$ automatically from a target error of 0.1. Check that $B_N$ at that $N$ is within the target error.

# %%
automatic_bound = paper_error_bound(automatic_steps, evolution_time)
assert automatic_bound <= target_error
print(f"Automatically chosen N={automatic_steps}: B_N={automatic_bound:.6f}")

# %% [markdown]
# The bound at $N=48$ is about 0.0998, within the target error of 0.1.

# %% [markdown]
# ### Experiment settings
#
# Hold $H$, the initial state, $t$, and shots per circuit $S$ fixed, and investigate:
#
# - How close the probabilities get to the ideal as the step count $N$ increases.
# - How close the probabilities get to the ideal as the circuit count $K$ increases.
#
# Vary one setting while holding the other at its baseline. Here, $N$ counts draws including repeated terms; it differs from the number of distinct Hamiltonian terms, $L=2$.
#
# The defaults use $N=96$, $K=64$, and $S=4096$ as the baseline and explore up to $N=384$ and $K=256$. These are not equal-cost comparisons: increasing $N$ lengthens each circuit, while increasing $K$ increases the total shot count. Note also that these experiments include finite-shot variability, but shots are not a parameter of the paper's bound $B_N$.
#
# :::{note}
# These experiments include random circuit selection and measurement sampling, but no device noise. One Pauli evolution need not correspond to one hardware gate, and this comparison does not measure hardware execution time.
# :::

# %%
baseline_steps = 1 if docs_test_mode else 96
baseline_num_circuits = 1 if docs_test_mode else 64
shots_per_circuit = 1 if docs_test_mode else 4096
repeats = 1 if docs_test_mode else 5
step_counts = (1,) if docs_test_mode else (6, 24, 96, 384)
circuit_counts = (1,) if docs_test_mode else (1, 4, 16, 64, 256)
factory_seed_base = 42
measurement_seed_base = 1000

print(f"Baseline: N={baseline_steps}, K={baseline_num_circuits}, S={shots_per_circuit}")
print(
    f"Total shots per baseline experiment: {baseline_num_circuits * shots_per_circuit}"
)


# %% [markdown]
# At the baseline settings, one experiment measures 262144 shots in total.
#
# First, define three functions. One compiles a set of qDRIFT circuits, one measures each compiled circuit once and keeps its counts, and one pools the counts of several circuits into probabilities.


# %%
def compile_ensemble(evolutions: tuple, steps: int) -> tuple:
    """Compile already drawn evolution kernels for repeated measurement."""

    assert isinstance(evolutions, tuple) and len(evolutions) > 0
    artifacts = []
    for evolution in evolutions:
        sampler = qdrift_sampler(evolution)
        assert counted_pauli_evolutions(sampler) == steps
        artifacts.append(qm.compile(sampler, to=endpoint.target))
    return tuple(artifacts)


def measure_circuits(artifacts: tuple, shots: int, seed: int) -> tuple:
    """Measure each fixed circuit once and keep its counts."""

    counts_per_circuit = []
    for index, artifact in enumerate(artifacts):
        result = qm.run(
            artifact,
            on=endpoint,
            shots=shots,
            seed=seed + index,
        ).result
        assert sum(result.counts.values()) == shots
        counts_per_circuit.append(Counter(result.counts))
    return tuple(counts_per_circuit)


def pooled_probabilities(counts_per_circuit: tuple) -> np.ndarray:
    """Pool the counts of the given circuits with equal weight."""

    assert len({sum(counts.values()) for counts in counts_per_circuit}) == 1
    return probabilities_from_counts(sum(counts_per_circuit, Counter()))


# %% [markdown]
# Use `qm.Reference()` as the execution target, and collect the baseline settings and the settings to vary.

# %%
endpoint = qm.Reference()
measurement_seed_stride = max(1000, baseline_num_circuits, *circuit_counts)

baseline = {
    "steps": baseline_steps,
    "num_circuits": baseline_num_circuits,
    "shots": shots_per_circuit,
}
sweeps = {
    "steps": step_counts,
    "num_circuits": circuit_counts,
}

# %% [markdown]
# Now run the experiments with these functions.

# %%
results = []
pool_size = max((*circuit_counts, baseline_num_circuits))
for repeat in range(repeats):
    factory_seed = factory_seed_base + 100 * repeat
    measurement_seed = measurement_seed_base + measurement_seed_stride * repeat
    baseline_evolutions = qdrift(
        hamiltonian,
        t=evolution_time,
        steps=baseline_steps,
        num_circuits=pool_size,
        seed=factory_seed,
    )
    baseline_counts = measure_circuits(
        compile_ensemble(baseline_evolutions, baseline_steps),
        shots_per_circuit,
        measurement_seed,
    )
    if repeat == 0:
        example_probabilities = pooled_probabilities(
            baseline_counts[:baseline_num_circuits]
        )
    for setting, values in sweeps.items():
        for value in values:
            config = baseline | {setting: value}
            steps, circuits, shots = (
                config["steps"],
                config["num_circuits"],
                config["shots"],
            )
            if steps == baseline_steps:
                counts_per_circuit = baseline_counts[:circuits]
            else:
                evolutions = qdrift(
                    hamiltonian,
                    t=evolution_time,
                    steps=steps,
                    num_circuits=circuits,
                    seed=factory_seed,
                )
                counts_per_circuit = measure_circuits(
                    compile_ensemble(evolutions, steps), shots, measurement_seed
                )
            probabilities = pooled_probabilities(counts_per_circuit)
            row = {
                "setting": setting,
                "value": value,
                "repeat": repeat,
                **config,
                "total_shots": circuits * shots,
                "probabilities": probabilities,
                "sample_distance": classical_trace_distance(
                    probabilities, ideal_probabilities
                ),
            }
            assert 0 <= row["sample_distance"] <= 1.0 + 1e-12
            results.append(row)

assert len(results) == repeats * sum(len(values) for values in sweeps.values())
print(f"Collected {len(results)} result rows")

# %% [markdown]
# With the default settings, the two sweeps have nine points in total. The baseline setting ($N=96$, $K=64$) belongs to both sweeps and is measured once, so there are eight distinct settings. Each of the five repeats records all nine points, which gives 45 result rows.

# %% [markdown]
# ### Compare the probabilities directly
#
# First, look at **one** executed repeat at the baseline settings. For the probabilities estimated from the pooled counts of $K$ qDRIFT circuits, compute the classical trace distance $D$ to the ideal probabilities. For comparison, we also show the distance for probabilities averaged over all circuit choices and the upper bound $B_N$.

# %%
example_distance = classical_trace_distance(example_probabilities, ideal_probabilities)
baseline_average_distance = qdrift_average_distance(baseline_steps, evolution_time)
baseline_bound = paper_error_bound(baseline_steps, evolution_time)

assert 0 <= baseline_average_distance <= min(1.0, baseline_bound) + 1e-12
print(f"Measured, repeat 1:              D = {example_distance:.6f}")
print(f"Circuit-averaged distribution:   D = {baseline_average_distance:.6f}")
print(f"Paper upper bound:             B_N = {baseline_bound:.6f}")

# %% [markdown]
# With the default settings, the measured $D$ is about 0.016. It is larger than the value of about 0.005 for probabilities averaged over all circuit choices and smaller than the bound of about 0.048.
#
# The bar chart below shows the ideal probabilities from the full Hamiltonian and the probabilities estimated in this experiment.

# %%
positions = np.arange(len(basis))
fig, axis = plt.subplots(figsize=(9, 4), layout="constrained")
axis.bar(positions - 0.2, ideal_probabilities, 0.4, label="Ideal evolution under H")
axis.bar(
    positions + 0.2,
    example_probabilities,
    0.4,
    label="qDRIFT measured (repeat 1)",
)
axis.set_xticks(positions, ["".join(map(str, bits)) for bits in basis])
axis.set_xlabel("Measurement outcome (q0)")
axis.set_ylabel("Probability")
axis.set_title(
    f"Baseline: N={baseline_steps}, K={baseline_num_circuits}, "
    f"S={shots_per_circuit}; D={example_distance:.4f}"
)
axis.legend(fontsize=8)
plt.show()

# %% [markdown]
# This example has two measurement outcomes, so $D$ equals the height difference between the two sets of bars. The measured $D$ comes from a single experiment and includes circuit- and measurement-sampling variability. The bound $B_N$ applies to the distance for probabilities averaged over all circuit choices, not to the measured value.

# %% [markdown]
# ### Vary one setting at a time
#
# Now look at the experiments that vary $N$ and $K$. For each setting, the table lists the mean, minimum, and maximum classical trace distance over the five repeats. We compute a distance for each experiment before averaging; we do not pool counts across all repeats. The baseline setting appears in both sweeps, so its two rows show the same measurements.

# %%
print(
    "Changed setting | value |  N |  K |     S | total shots |  mean D |  min D |  max D"
)
mean_distances = {}
for setting, values in sweeps.items():
    for value in values:
        rows = [r for r in results if r["setting"] == setting and r["value"] == value]
        errors = np.asarray([r["sample_distance"] for r in rows])
        mean_distances[setting, value] = float(errors.mean())
        row = rows[0]
        print(
            f"{setting:15s} | {value:5d} | {row['steps']:2d} | "
            f"{row['num_circuits']:2d} | {row['shots']:5d} | "
            f"{row['total_shots']:11d} | {errors.mean():7.4f} | "
            f"{errors.min():.4f} | {errors.max():.4f}"
        )

if not docs_test_mode:
    # Check |mean - 0.005| <= 0.004 for the mean distance at N=384, K=64:
    # - 0.005: value reported in the text (0.0048 with these seeds).
    # - atol=0.004: sampling variation. Over 4,000 simulated seed sets the
    #   mean is 0.0035 with standard deviation 0.001.
    # - rtol=0: no relative term, so the tolerance is exactly atol.
    assert np.isclose(mean_distances["steps", 384], 0.005, atol=0.004, rtol=0)

# %% [markdown]
# In the default results, the mean distance decreases from about 0.048 to about 0.005 as $N$ increases from 6 to 384, and from about 0.064 to about 0.007 as $K$ increases from 1 to 256. The gap between the minimum and maximum also shows the variability between repeats.
#
# To compare with the measured values, compute the distance for probabilities averaged over all circuit choices and the upper bound $B_N$ at each $N$.

# %%
average_distances = {
    steps: qdrift_average_distance(steps, evolution_time)
    for steps in sorted({*step_counts, baseline_steps})
}
paper_bounds = {
    steps: paper_error_bound(steps, evolution_time) for steps in average_distances
}
assert all(
    0 <= average_distances[steps] <= min(1.0, paper_bounds[steps]) + 1e-12
    for steps in average_distances
)

print("Steps N | D of circuit-averaged distribution | paper bound B_N")
for steps in average_distances:
    print(
        f"{steps:7d} | {average_distances[steps]:33.6f} | {paper_bounds[steps]:15.6f}"
    )

# %% [markdown]
# At every $N$, the distance for the averaged probabilities is smaller than the bound $B_N$. At $N=6$, $B_N$ exceeds 1; since the distance is at most 1, the bound gives no meaningful restriction there.
#
# The figure below combines these results. Blue points show the measured value of each repeat, and the blue line shows their mean. The orange line is the distance for probabilities averaged over all circuit choices, and the dashed line is the upper bound $B_N$. The right panel fixes $N$ at its baseline, so the orange and dashed lines are horizontal. The vertical axis is logarithmic.
#
# The five repeats illustrate variability. Neither individual points nor their mean must decrease monotonically.

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
labels = {
    "steps": (
        "Pauli evolutions per circuit, N",
        f"K={baseline_num_circuits}, S={shots_per_circuit}",
    ),
    "num_circuits": (
        "Random circuits, K",
        f"N={baseline_steps}, S={shots_per_circuit}",
    ),
}
for axis, (setting, values) in zip(axes, sweeps.items()):
    means = []
    for value in values:
        rows = [r for r in results if r["setting"] == setting and r["value"] == value]
        errors = [r["sample_distance"] for r in rows]
        axis.scatter([value] * len(errors), errors, color="C0", alpha=0.35, s=25)
        means.append(float(np.mean(errors)))
    axis.plot(
        values, means, "o-", color="C0", label=f"Measured mean ({repeats} repeats)"
    )
    steps_at_values = values if setting == "steps" else [baseline_steps] * len(values)
    axis.plot(
        values,
        [average_distances[steps] for steps in steps_at_values],
        "s-",
        color="C1",
        label="Circuit-averaged distribution",
    )
    axis.plot(
        values,
        [paper_bounds[steps] for steps in steps_at_values],
        "--",
        color="C3",
        label=r"Paper upper bound $B_N$",
    )
    axis.set_xscale("log", base=2)
    axis.set_yscale("log")
    axis.set_xticks(values, [str(value) for value in values])
    axis.set_xlabel(labels[setting][0])
    axis.set_title(labels[setting][1])
    axis.grid(alpha=0.25, which="both")
axes[0].set_ylabel("Classical trace distance to ideal probabilities")
axes[0].legend(fontsize=8)
plt.show()

# %% [markdown]
# ### What each setting changes
#
# The orange line is the error of the qDRIFT approximation itself, without circuit- or measurement-sampling variability. It stays within the dashed bound $B_N$ at every $N$ and decreases as $N$ increases. This is a numerical example consistent with the paper's guarantee.
#
# The blue measured values deviate from the orange line by the circuit- and measurement-sampling variability. The bound $B_N$ does not directly bound the measured values; with the default settings, some points at small $K$ in the right panel lie above the dashed line. Increasing $K$ reduces circuit-sampling variability and increases the total shots even with fixed $S$, so the measured values approach the orange line rather than zero. In the left panel, too, the measured values need not decrease at the same rate as the bound.
#
# The bound is a ceiling on the error, not a prediction of its value. The orange and dashed lines need not coincide, and this comparison does not numerically prove the guarantee for every input state.

# %% [markdown]
# ### Compare the paper's gate count with resource estimates
#
# The paper counts the evolutions $V_j$ in a circuit as its gates. For a target error $\epsilon$, its pseudocode uses the following estimate of the count, which holds for large $N$ {cite:p}`10.1103/PhysRevLett.123.070503`.
#
# $$N_{\mathrm{paper}}=\left\lceil\frac{2\lambda^2t^2}{\epsilon}\right\rceil.$$
#
# $N_{\mathrm{paper}}$ is a label introduced for this notebook. The formula follows from the approximation $2\lambda^2t^2/N\le\epsilon$ in the [error guarantee](#qdrift-error-guarantee). This estimate omits the exponential factor, so the guarantee applies only to a count that satisfies $B_N\le\epsilon$. The formula contains only $\lambda$, $t$, and $\epsilon$; the number of Hamiltonian terms $L$ does not appear directly.
#
# Qamomile's [resource estimation](../tutorial/04_resource_estimation.ipynb) counts the operations in a QKernel without executing the circuit. Here, we generate circuits with `qdrift` for several `epsilon` values, count the Pauli evolutions in each, and compare the counts with the paper's formula. We obtain the counts with `counted_pauli_evolutions` from the Implementation section, which analyzes a circuit with `qm.resources.logical`.
#
# In `qdrift`, every $H_j$ is a Pauli word, so one gate in the paper corresponds to one Pauli evolution. The count does not depend on which terms are drawn, so we generate a single circuit for each target error.

# %%
target_errors = (0.5, 0.2, 0.1, 0.05, 0.02, 0.01)
gate_count_results = []
for epsilon in target_errors:
    evolution = qdrift(
        hamiltonian,
        t=evolution_time,
        epsilon=epsilon,
        num_circuits=1,
        seed=42,
    )[0]
    estimated_steps = counted_pauli_evolutions(evolution)
    paper_steps = max(
        1, int(np.ceil(2 * (lambda_value * evolution_time) ** 2 / epsilon))
    )
    assert estimated_steps >= paper_steps
    assert paper_error_bound(estimated_steps, evolution_time) <= epsilon
    assert (
        estimated_steps == 1
        or paper_error_bound(estimated_steps - 1, evolution_time) > epsilon
    )
    gate_count_results.append(
        {
            "epsilon": epsilon,
            "paper_steps": paper_steps,
            "estimated_steps": estimated_steps,
            "paper_bound": paper_error_bound(paper_steps, evolution_time),
            "estimated_bound": paper_error_bound(estimated_steps, evolution_time),
        }
    )

# %% [markdown]
# For each target error, the table lists $N$ from the paper's formula, $N$ from the resource estimate, and $B_N$ at each of them.

# %%
print("Target error | formula N | estimated N | B_N (formula) | B_N (estimated)")
for row in gate_count_results:
    print(
        f"{row['epsilon']:12g} | {row['paper_steps']:9d} | "
        f"{row['estimated_steps']:11d} | {row['paper_bound']:13.6f} | "
        f"{row['estimated_bound']:15.6f}"
    )

# %% [markdown]
# For every target error, $N$ from the resource estimate is larger than $N$ from the paper's formula by 3. At the formula's $N$, $B_N$ exceeds the target error (about 0.107 for a target of 0.1); at the estimated $N$, it stays within it.
#
# The figure below compares the two counts.

# %%
fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
axis.plot(
    target_errors,
    [row["paper_steps"] for row in gate_count_results],
    "--",
    label=r"Paper formula $\lceil 2\lambda^2t^2/\epsilon\rceil$",
)
axis.plot(
    target_errors,
    [row["estimated_steps"] for row in gate_count_results],
    "o",
    label="Qamomile resource estimate",
)
axis.set_xscale("log")
axis.set_yscale("log")
axis.set_xticks(target_errors, [f"{epsilon:g}" for epsilon in target_errors])
axis.minorticks_off()
axis.set_xlabel(r"Target error $\epsilon$")
axis.set_ylabel("Pauli evolutions per circuit, N")
axis.set_title("Gate count required for a target error")
axis.grid(alpha=0.25, which="both")
axis.legend(fontsize=8)
plt.show()

# %% [markdown]
# In the figure, the two counts almost coincide. Their difference stays at 3, so the ratio of the two counts approaches 1 as the target error decreases.
#
# The resource estimates are slightly larger because `qdrift` chooses the smallest $N$ satisfying $B_N\le\epsilon$ with the exponential factor included. The paper's pseudocode also mentions solving the exact expression in its appendix instead of using the formula above.
#
# This comparison counts Pauli evolutions. The number of gates after decomposing each evolution for a device depends on the Pauli words and the execution target.
#
# ## Summary
#
# - We generated multiple circuits with `qdrift`, pooled their measurements, and compared with ideal probabilities under the full Hamiltonian.
# - `steps` changes the length of each circuit; `num_circuits` changes how many circuits contribute to the average. Increasing either increases execution cost.
# - The paper's bound concerns evolution averaged over all circuit choices. Here, we compute the distance between the circuit-averaged measurement distribution and the ideal distribution and compare it, alongside the measured values, with that bound. Empirical results from finitely many circuits and shots have additional variability.
# - Use `epsilon` with a fixed `t` to choose a step count from the paper's bound, or specify `steps` directly to explore the circuit cost.
# - We counted the Pauli evolutions for each target error with resource estimation and compared them with the paper's gate-count formula. Because `qdrift` chooses $N$ from the bound with the exponential factor, the counts are slightly larger than the formula's values.
