# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# ---
# tags: [algorithm, optimization, variational]
# ---
#
# # Warm-Starting QAOA
#
# We solve the continuous relaxation of a six-variable quadratic unconstrained binary optimization (QUBO) problem and use its solution to construct a warm-start initial state and mixer with Qamomile. We compare the sampled mean energies of three QAOA variants at a fixed layer count of $p=2$.

# %%
# Install Qamomile and JijModeling through pip!
# # !pip install qamomile "jijmodeling>=2,<3"

# %%
from __future__ import annotations

import itertools
import os
from statistics import fmean

import jijmodeling as jm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy.optimize import minimize

import qamomile as qm
from qamomile.optimization import QAOAConverter
from qamomile.stdlib import ising_cost, x_mixer

docs_test_mode = os.environ.get("QAMOMILE_DOCS_TEST") == "1"

# %% [markdown]
# ## Background
#
# The Quantum Approximate Optimization Algorithm (QAOA) alternates cost and mixer operations to approximate solutions to combinatorial optimization problems {cite:p}`10.48550/arXiv.1411.4028`. Increasing the layer count $p$ increases circuit depth. On noisy quantum devices, the challenge is to obtain low-energy samples with few layers so the circuit stays shallow.
#
# Standard QAOA generally starts in a uniform superposition of all bit strings, an initial state that is independent of the optimization problem. Encoding information from classical optimization into the initial state can make low-energy samples more likely with few layers. Warm-start QAOA (WS-QAOA) applies this idea by preparing an initial state from the solution of a classical relaxation and choosing a mixer Hamiltonian whose ground state is that initial state {cite:p}`10.22331/q-2021-06-17-479`.

# %% [markdown]
# ## Problem Settings
#
# Write the QUBO objective as
#
# :::{math}
# :label: ws-qubo
# \min_{\boldsymbol{x} \in \{0, 1 \}^n} \boldsymbol{x}^\top \Sigma \boldsymbol{x} + \boldsymbol{\mu}^\top \boldsymbol{x}
# :::
#
# Here, $\boldsymbol{x}$ is a vector of $n$ binary variables, $\Sigma \in \mathbb{R}^{n \times n}$ is a symmetric matrix, and $\boldsymbol{\mu} \in \mathbb{R}^n$ is a real vector. Because binary variables satisfy $x_i^2=x_i$, the entries of $\boldsymbol{\mu}$ can also be added to the diagonal of $\Sigma$.
#
# ### Setting Up the Convex Quadratic Program
#
# Define $\Sigma$ and $\boldsymbol{\mu}$ from Eq. {eq}`ws-qubo`. Use a symmetric positive-definite matrix for $\Sigma$.

# %%
n = 6

Sigma = np.array(
    [
        [2.00, 0.40, 0.00, 0.00, 0.00, 0.00],
        [0.40, 1.80, 0.30, 0.00, 0.00, 0.00],
        [0.00, 0.30, 1.60, 0.20, 0.00, 0.00],
        [0.00, 0.00, 0.20, 1.70, 0.35, 0.00],
        [0.00, 0.00, 0.00, 0.35, 1.90, 0.25],
        [0.00, 0.00, 0.00, 0.00, 0.25, 1.50],
    ],
    dtype=float,
)

mu = np.array([-0.976, -3.226, -1.900, -2.714, -1.638, -2.790], dtype=float)

assert Sigma.shape == (n, n)
assert mu.shape == (n,)
assert np.allclose(Sigma, Sigma.T), "Sigma must be symmetric."

eigenvalues = np.linalg.eigvalsh(Sigma)
assert eigenvalues.min() >= -1e-10, (
    "Continuous WS-QAOA in this notebook assumes Sigma is PSD."
)

print("eigenvalues(Sigma) =", np.round(eigenvalues, 6))

# %% [markdown]
# ### Formulating the Binary Optimization Problem with JijModeling
#
# We formulate the binary optimization problem with [JijModeling](https://jij-inc-jijmodeling-tutorials-en.readthedocs-hosted.com/en/latest/introduction.html). Because binary variables satisfy $x_i^2=x_i$, we can expand the objective as follows.
#
# :::{math}
# :label: ws-qubo-coefficients
# \boldsymbol{x}^\top \Sigma \boldsymbol{x} + \boldsymbol{\mu}^\top \boldsymbol{x}
# = \sum_i (\Sigma_{ii} + \mu_i) x_i + 2 \sum_{i<j} \Sigma_{ij} x_i x_j
# = \sum_i Q_{ii} x_i + \sum_{i<j} Q_{ij} x_i x_j
# :::
#
# Define the binary variables with JijModeling’s `BinaryVar` and set the objective in Eq. {eq}`ws-qubo-coefficients`. Call `formulation.eval({})` to produce an instance in [OMMX](https://jij-inc.github.io/ommx/en/introduction.html), a standard data format for mathematical optimization models. The formulation already contains the coefficients, so pass an empty dictionary to `eval()`. The resulting instance carries the QUBO coefficients into Qamomile.
#
# The problem is small enough to evaluate the original objective on every bit string and use the exact optimum as a reference.

# %%
# Define the binary optimization problem with JijModeling.
formulation = jm.Problem("Warm-start QAOA QUBO")
x = formulation.BinaryVar("x", shape=(n,))

# Binary objective: x_i**2 = x_i on {0, 1}.
for i in range(n):
    formulation += float(Sigma[i, i] + mu[i]) * x[i]

for i in range(n):
    for j in range(i + 1, n):
        if Sigma[i, j] != 0.0:
            formulation += float(2.0 * Sigma[i, j]) * x[i] * x[j]

display(formulation)

# Create an OMMX instance (no placeholders in this formulation).
instance = formulation.eval({})

# Enumerate all bitstrings using the original objective for validation.
all_bits = np.array(list(itertools.product([0, 1], repeat=n)), dtype=int)
exact_energies = np.einsum("bi,ij,bj->b", all_bits, Sigma, all_bits) + all_bits @ mu

exact_energy = float(exact_energies.min())
optimal_mask = np.isclose(exact_energies, exact_energy, atol=1e-10, rtol=0.0)
optimal_bits = all_bits[optimal_mask]

print()
print("Exact binary optimum (validation only)")
print("  f(x*)               =", exact_energy)
print("  number of optima    =", len(optimal_bits))
for bits in optimal_bits:
    print("  optimal bit string  =", bits.tolist())

# %% [markdown]
# ## Algorithm
#
# ### Preparing an Initial State with a Continuous Relaxation
#
# If $\Sigma$ is positive semidefinite, we can relax the QUBO as follows.
#
# :::{math}
# :label: ws-qp
# \min_{\boldsymbol{c} \in [0, 1]^n} \boldsymbol{c}^\top \Sigma \boldsymbol{c} + \boldsymbol{\mu}^\top \boldsymbol{c}
# :::
#
# This is a convex quadratic program (QP). Classical optimization methods can efficiently find its optimum $\boldsymbol{c}^\ast$. For a QUBO with an indefinite quadratic form, see {cite:t}`10.22331/q-2021-06-17-479` for semidefinite programming (SDP) relaxation and rounding.
#
# ### Continuous Warm-Start QAOA
#
# Encode the optimum $\boldsymbol{c}^\ast$ of Eq. {eq}`ws-qp` in the initial state
#
# :::{math}
# :label: ws-initial-state
# \vert \phi^\ast \rangle
# = \bigotimes_{i=0}^{n-1} \hat{R}_Y (\theta_i) \vert 0 \rangle.
# :::
#
# With $\theta_i = 2 \mathrm{arcsin} \sqrt{c_i^\ast}$, measuring qubit $i$ yields $\vert 1 \rangle$ with probability $\sin^2(\theta_i/2)=c_i^\ast$.
#
# Standard QAOA commonly uses the mixer Hamiltonian $\hat{H}_M = - \sum_i X_i$ and takes its ground state $\bigotimes_{i=0}^{n-1} \vert + \rangle = \vert + \rangle^{\otimes n}$ as the initial state. To make the warm-start state in Eq. {eq}`ws-initial-state` the ground state, modify the mixer Hamiltonian for each qubit as follows.
#
# :::{math}
# :label: ws-mixer
# \hat{H}_{M, i}^{(\mathrm{ws})}
# = \left( \begin{array}{cc}
# 2 c_i^\ast -1 & - 2 \sqrt{c_i^\ast (1 - c_i^\ast)} \\
# - 2 \sqrt{c_i^\ast (1 - c_i^\ast)} & 1 - 2 c_i^\ast
# \end{array} \right)
# = -\sin \theta_i \hat{X} - \cos \theta_i \hat{Z}.
# :::
#
# This Hamiltonian has ground state $\hat{R}_Y (\theta_i) \vert 0 \rangle$ with eigenvalue $-1$. The full mixer $\hat{H}_M^{(\mathrm{ws})} = \sum_i \hat{H}_{M, i}^{(\mathrm{ws})}$ therefore has the ground state in Eq. {eq}`ws-initial-state` with eigenvalue $-n$. On the Bloch sphere, the standard QAOA mixer generates rotations about the $x$ axis. The WS-QAOA mixer generates rotations about $(-\sin \theta_i, 0, -\cos \theta_i)$.
#
# The mixer Hamiltonian generates the time evolution operator $e^{-i \beta_k \hat{H}_M^{(\mathrm{ws})}}$. Express the operator on each qubit using single-qubit rotations.
#
# :::{math}
# :label: ws-mixer-evolution
# e^{-i \beta_k \hat{H}_{M, i}^{(\mathrm{ws})}}
# = \hat{R}_Y (\theta_i) \hat{R}_Z (-2\beta_k) \hat{R}_Y (- \theta_i).
# :::
#
# This construction can make some bit strings unreachable. When $c_i^\ast = 0$, the angle $\theta_i = 0$, so $\vert \phi_i^\ast \rangle = \vert 0 \rangle$ and the mixer is $\hat{H}_{M, i}^{(\mathrm{ws})} = - \hat{Z}_i$. If the cost Hamiltonian contains only $\hat{Z}_i$ and $\hat{Z}_i \hat{Z}_j$ terms, the qubit stays in $\vert 0 \rangle$ because $\hat{Z} \vert 0 \rangle = \vert 0 \rangle$.
#
# Let $\boldsymbol{d}^\ast$ be the optimal solution to Eq. {eq}`ws-qubo`. If $c_i^\ast = 0$ and $d_i^\ast = 1$, the circuit cannot reach the optimal solution. The same issue occurs when $c_i^\ast = 1$ and $d_i^\ast = 0$.
#
# To address this reachability issue, {cite:t}`10.22331/q-2021-06-17-479` introduces a regularization parameter $\epsilon \in [0, 0.5]$ and defines the rotation angles as follows.
#
# :::{math}
# :label: ws-regularization
# \theta_i
# = \left\{ \begin{array}{ll}
# 2 \mathrm{arcsin} (\sqrt{c_i^\ast}) & \mathrm{if} \ c_i^\ast \in [\epsilon, 1 -\epsilon] \\
# 2 \mathrm{arcsin} (\sqrt{\epsilon}) & \mathrm{if} \ c_i^\ast \leq \epsilon \\
# 2 \mathrm{arcsin} (\sqrt{1-\epsilon}) & \mathrm{if} \ c_i^\ast \geq 1 - \epsilon
# \end{array} \right.
# :::
#
# Use $c_i^\ast$ directly when it lies in $[\epsilon, 1-\epsilon]$. Outside this interval, use the nearer endpoint, $\epsilon$ or $1-\epsilon$. Even when $c_i^\ast$ is close to zero, the probability of measuring $x_i=1$ is at least $\epsilon$.
#
# At $\epsilon=0$, the circuit has no regularization and the reachability issue can occur. At $\epsilon=0.5$, every qubit has $\theta_i=\pi/2$ and $\hat{H}_{M,i}^{(\mathrm{ws})}=-X_i$. This recovers the initial state and mixer of standard QAOA.

# %% [markdown]
# ## Implementation
#
# We now implement WS-QAOA with Qamomile.
#
# ### Solving the Continuous QP Relaxation
#
# Solve the continuous relaxation in Eq. {eq}`ws-qp` to prepare the QAOA warm-start state. Use SciPy’s L-BFGS-B method to minimize the objective over $0 \leq c_i \leq 1$.
#
# The identity $x_i^2=x_i$ applies to binary variables. Folding the diagonal quadratic terms into linear terms changes the objective on the continuous interval. For the relaxation, minimize the quadratic objective with the original $\Sigma$ and $\boldsymbol{\mu}$.

# %%
qp_result = minimize(
    fun=lambda c: float(c @ Sigma @ c + mu @ c),
    x0=np.full(n, 0.5, dtype=float),
    jac=lambda c: 2.0 * Sigma @ c + mu,
    bounds=[(0.0, 1.0)] * n,
    method="L-BFGS-B",
    options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 1000},
)

if not qp_result.success:
    raise RuntimeError(f"QP solver failed: {qp_result.message}")

c_star = np.clip(qp_result.x, 0.0, 1.0)
qp_energy = float(c_star @ Sigma @ c_star + mu @ c_star)

print("QP status :", qp_result.message)
print("c*        :", np.round(c_star, 6))
print("f(c*)     :", qp_energy)

# %% [markdown]
# ### Setting the Regularization Parameter and Initial Distribution
#
# Set the regularization parameter $\epsilon$ and clip each $c_i^\ast$ to $[\epsilon, 1-\epsilon]$. Then use Eq. {eq}`ws-regularization` to calculate the rotation angle for each qubit.
#
# At $\epsilon = 0.5$, warm-start QAOA recovers standard QAOA. This example uses $0 \leq \epsilon < 0.5$ to evaluate the effect of warm starting.

# %%
epsilon = 0.10

if not (0.0 <= epsilon < 0.5):
    raise ValueError("epsilon must satisfy 0 <= epsilon < 0.5")

c_tilde = np.clip(c_star, epsilon, 1.0 - epsilon)
thetas = 2.0 * np.arcsin(np.sqrt(c_tilde))
theta_binding = [float(value) for value in thetas]

uniform_probabilities = np.full(len(all_bits), 1.0 / len(all_bits), dtype=float)
warm_probabilities = np.prod(
    np.where(all_bits == 1, c_tilde[None, :], 1.0 - c_tilde[None, :]),
    axis=1,
)

assert np.isclose(uniform_probabilities.sum(), 1.0)
assert np.isclose(warm_probabilities.sum(), 1.0)

standard_initial_optimum_probability = float(uniform_probabilities[optimal_mask].sum())
warm_initial_optimum_probability = float(warm_probabilities[optimal_mask].sum())
standard_initial_mean_energy = float(uniform_probabilities @ exact_energies)
warm_initial_mean_energy = float(warm_probabilities @ exact_energies)

print("epsilon   :", epsilon)
print("c_tilde   :", np.round(c_tilde, 6))
print("theta     :", np.round(thetas, 6))

initial_summary = pd.DataFrame(
    {
        "initial mean energy": [
            standard_initial_mean_energy,
            warm_initial_mean_energy,
            warm_initial_mean_energy,
        ],
        "initial mean optimality gap": [
            standard_initial_mean_energy - exact_energy,
            warm_initial_mean_energy - exact_energy,
            warm_initial_mean_energy - exact_energy,
        ],
        "initial P(optimum)": [
            standard_initial_optimum_probability,
            warm_initial_optimum_probability,
            warm_initial_optimum_probability,
        ],
    },
    index=[
        "Standard QAOA",
        "Warm initial state + X mixer",
        "Continuous WS-QAOA",
    ],
)

display(initial_summary.round(6))

# %% [markdown]
# ### Building the Binary and Ising Models with Qamomile
#
# Pass the OMMX instance from JijModeling to `QAOAConverter` to obtain Qamomile’s binary model. Call `to_ising()` to convert it to an Ising model expressed in spin variables. Drop the constant term from the circuit’s cost Hamiltonian because it only contributes a global phase.
#
# Verify that the binary model’s energy matches the original objective for all 64 bit strings.

# %%
# Convert the OMMX instance into a Qamomile binary model.
converter = QAOAConverter(instance)
binary_model = converter.model
spin_model = binary_model.to_ising()
cost_hamiltonian = spin_model.hamiltonian - qm.Hamiltonian.identity(
    spin_model.constant, num_qubits=n
)

assert binary_model.num_variables == n
assert spin_model.num_variables == n
# Verify all 2**n bitstrings against the original objective.
model_energies = np.array(
    [binary_model.energy(bits.tolist()) for bits in all_bits],
    dtype=float,
)
assert np.allclose(model_energies, exact_energies, atol=1e-12, rtol=0.0)
max_energy_error = float(np.max(np.abs(model_energies - exact_energies)))

print("Binary model vartype :", binary_model.vartype)
print("Number of qubits     :", spin_model.num_variables)
print("Maximum energy error :", max_energy_error)
print(
    "Ising linear terms   :",
    {
        indices[0]: value
        for indices, value in spin_model.coefficients.items()
        if len(indices) == 1
    },
)
print(
    "Ising quadratic terms:",
    {
        indices: value
        for indices, value in spin_model.coefficients.items()
        if len(indices) == 2
    },
)
print("Ising constant       :", spin_model.constant)


# %% [markdown]
# ### Implementing the Quantum Kernels
#
# Compare three QAOA variants that use the same cost operation in each layer.
#
# 1. **Standard QAOA** uses a uniform superposition and an X mixer.
# 2. **Warm initial state + X mixer** uses the warm-start initial state and an X mixer.
# 3. **Continuous WS-QAOA** uses the warm-start initial state and a mixer adapted to it.
#
# Use Qamomile’s built-in `QAOAConverter` for standard QAOA. It constructs the standard circuit from the binary model and layer count. Write out the two warm-start kernels to show how each variant prepares its initial state and applies its mixer.
#
# This article defines the mixer Hamiltonian as $\hat{H}_M=-\sum_i X_i$. Qamomile’s standard QAOA uses the sign convention for $\sum_i X_i$, so reverse the sign of $\beta$ when launching the standard circuit.
#
# The second variant changes only the initial state, using the warm-start state in Eq. {eq}`ws-initial-state`.


# %%
@qm.qkernel
def warm_initial_only_qaoa_sampling(
    layers: qm.Const[qm.Int],
    hamiltonian: qm.Const[qm.Observable],
    thetas: qm.Const[qm.Vector[qm.Real, size]],  # noqa: F821
    gammas: qm.Param[qm.Vector[qm.Real, layers]],  # noqa: F821
    betas: qm.Param[qm.Vector[qm.Real, layers]],  # noqa: F821
    size: qm.Const[qm.Int],
) -> qm.Shot[qm.Bits[size]]:  # noqa: F821
    q = qm.qubits(size)

    for i in range(size):
        q = qm.ry(q, thetas[i], target=i)

    for layer in range(layers):
        q = ising_cost(q, hamiltonian, gammas[layer])
        q = x_mixer(q, size, -betas[layer])

    return qm.measure(q)


# %% [markdown]
# Continuous WS-QAOA also replaces the X mixer with the mixer in Eq. {eq}`ws-mixer`. Eq. {eq}`ws-mixer-evolution` gives its time evolution operator.


# %%
@qm.qkernel
def continuous_ws_qaoa_sampling(
    layers: qm.Const[qm.Int],
    hamiltonian: qm.Const[qm.Observable],
    thetas: qm.Const[qm.Vector[qm.Real, size]],  # noqa: F821
    gammas: qm.Param[qm.Vector[qm.Real, layers]],  # noqa: F821
    betas: qm.Param[qm.Vector[qm.Real, layers]],  # noqa: F821
    size: qm.Const[qm.Int],
) -> qm.Shot[qm.Bits[size]]:  # noqa: F821
    q = qm.qubits(size)

    for i in range(size):
        q = qm.ry(q, thetas[i], target=i)

    for layer in range(layers):
        q = ising_cost(q, hamiltonian, gammas[layer])

        for i in range(size):
            q = qm.ry(q, -thetas[i], target=i)
            q = qm.rz(q, -2.0 * betas[layer], target=i)
            q = qm.ry(q, thetas[i], target=i)

    return qm.measure(q)


# %% [markdown]
# At $\epsilon=0.5$ ($\theta_i=\pi/2$), both warm-start circuits recover the initial state and mixer of standard QAOA. Use `qm.Reference()` and the test angles for $p=1,2$ to check that the two warm-start circuits give the same counts for each bit string with the same random seed.

# %%
reference = qm.Reference()
simulator_seed = 901
run_equivalence_check = True


def counts_at_half_epsilon(kernel, layers):
    return qm.run(
        kernel,
        on=reference,
        layers=layers,
        hamiltonian=cost_hamiltonian,
        size=n,
        thetas=(float(np.pi / 2.0),) * n,
        parameters={"gammas": (0.37,) * layers, "betas": (-0.41,) * layers},
        shots=512,
        seed=simulator_seed,
    ).result.counts


if run_equivalence_check:
    for sanity_p in (1, 2):
        initial_only_counts = counts_at_half_epsilon(
            warm_initial_only_qaoa_sampling, sanity_p
        )
        continuous_counts = counts_at_half_epsilon(
            continuous_ws_qaoa_sampling, sanity_p
        )
        assert initial_only_counts == continuous_counts
        print(
            f"At epsilon=0.5, the two warm-start circuits give the same counts for p={sanity_p}."
        )

# %% [markdown]
# Compile the standard QAOA circuit and the two warm-start kernels for execution on `qm.Reference()`.

# %%
p = 2

# Built-in standard QAOA baseline.
standard_executable = qm.compile(converter.program(layers=p), to=reference)
initial_only_executable = qm.compile(
    warm_initial_only_qaoa_sampling,
    to=reference,
    layers=p,
    hamiltonian=cost_hamiltonian,
    thetas=tuple(theta_binding),
    size=n,
)
continuous_executable = qm.compile(
    continuous_ws_qaoa_sampling,
    to=reference,
    layers=p,
    hamiltonian=cost_hamiltonian,
    thetas=tuple(theta_binding),
    size=n,
)

print(f"Compilation finished: n={n}, p={p}")

# %% [markdown]
# Set the initial angles shared by the three methods and configure COBYLA.

# %%
METHOD_STANDARD = "Standard QAOA"
METHOD_INITIAL_ONLY = "Warm initial state + X mixer"
METHOD_CONTINUOUS = "Continuous WS-QAOA"

sample_shots = 1 if docs_test_mode else 512
optimizer_options = {"maxiter": 100}
if docs_test_mode:
    # COBYLA requires a budget of at least the parameter count plus two.
    optimizer_options.update(maxiter=2 * p + 2, f_target=float("inf"))
optimizer_seed = 900

rng = np.random.default_rng(optimizer_seed)
shared_initial_params = np.concatenate(
    [
        rng.uniform(0.0, np.pi, p),
        rng.uniform(-np.pi, np.pi, p),
    ]
)

print("shared initial gammas:", np.round(shared_initial_params[:p], 6))
print("shared initial betas :", np.round(shared_initial_params[p:], 6))
print("sample_shots         :", sample_shots)
print("maxiter              :", optimizer_options["maxiter"])


# Check whether the published experimental settings are used.
published_sigma = (
    np.diag([2.00, 1.80, 1.60, 1.70, 1.90, 1.50])
    + np.diag([0.40, 0.30, 0.20, 0.35, 0.25], k=1)
    + np.diag([0.40, 0.30, 0.20, 0.35, 0.25], k=-1)
)

published_mu = np.array([-0.976, -3.226, -1.900, -2.714, -1.638, -2.790])

is_published_settings = (
    not docs_test_mode
    and n == 6
    and np.array_equal(Sigma, published_sigma)
    and np.array_equal(mu, published_mu)
    and epsilon == 0.10
    and p == 2
    and sample_shots == 512
    and optimizer_options == {"maxiter": 100}
    and optimizer_seed == 900
    and simulator_seed == 901
)


# %% [markdown]
# ## Result
#
# Before applying any QAOA layers, the initial-state table shows an expected energy of $-0.62200$ for the uniform superposition and $-2.50552$ for the initial state shared by both warm-start methods.
#
# Compare the sampled mean energies after applying two layers at the same initial angles for all three methods. Then optimize the QAOA parameters for each method independently. Draw samples with `qm.run()`, decode them with `converter.decode()`, and pass their mean energy to the classical optimizer COBYLA.


# %%
def sampled_mean_energy(params, executable, method_name):
    gammas = [float(value) for value in params[:p]]
    betas = [float(value) for value in params[p:]]

    # The built-in QAOA mixer uses the opposite beta
    # convention from H_M = -sum_i X_i in this article.
    run_betas = [-beta for beta in betas] if method_name == METHOD_STANDARD else betas

    record = qm.run(
        executable,
        on=reference,
        shots=sample_shots,
        seed=simulator_seed,
        parameters={
            "gammas": tuple(gammas),
            "betas": tuple(run_betas),
        },
    )

    samples = converter.decode(record)
    objectives = samples.objectives
    assert len(objectives) == sample_shots

    lowest = samples.best_feasible
    previous = lowest_samples.get(method_name)
    if previous is None or lowest.objective < previous.objective:
        lowest_samples[method_name] = lowest

    mean_energy = fmean(objectives.values())
    cost_histories[method_name].append(mean_energy)
    return mean_energy


cost_histories = {
    METHOD_STANDARD: [],
    METHOD_INITIAL_ONLY: [],
    METHOD_CONTINUOUS: [],
}

optimization_specs = [
    (METHOD_STANDARD, standard_executable),
    (METHOD_INITIAL_ONLY, initial_only_executable),
    (METHOD_CONTINUOUS, continuous_executable),
]

optimization_results = {}
lowest_samples = {}

for method_name, executable in optimization_specs:
    result = minimize(
        sampled_mean_energy,
        shared_initial_params.copy(),
        args=(executable, method_name),
        method="COBYLA",
        options=optimizer_options,
    )
    assert len(cost_histories[method_name]) == result.nfev
    if docs_test_mode:
        assert result.nfev == 1

    optimization_results[method_name] = result
    lowest = lowest_samples[method_name]
    x_values = lowest.extract_decision_variables("x")
    sampled_bits = [int(x_values[(i,)]) for i in range(n)]

    print()
    print(method_name)
    print("  message :", result.message)
    print("  nfev    :", result.nfev)
    print("  estimate:", result.fun)
    print("  lowest sampled energy:", round(lowest.objective, 6))
    print("  lowest-energy bits   :", sampled_bits)
    print("  gammas  :", np.round(result.x[:p], 6))
    print("  betas   :", np.round(result.x[p:], 6))

    # All three methods must sample an exact optimal bitstring
    # under the published experimental settings.
    if is_published_settings:
        assert np.isclose(
            lowest.objective,
            exact_energy,
            atol=1e-10,
            rtol=0.0,
        ), f"{method_name} did not sample the exact optimal energy."

        assert np.any(np.all(optimal_bits == sampled_bits, axis=1)), (
            f"{method_name} did not sample an exact optimal bitstring."
        )


# Validate the reported optimization results in normal execution.
if not docs_test_mode:
    best_mean_energies = {
        method_name: float(np.min(history))
        for method_name, history in cost_histories.items()
    }

    standard_mean = best_mean_energies[METHOD_STANDARD]
    initial_only_mean = best_mean_energies[METHOD_INITIAL_ONLY]
    continuous_mean = best_mean_energies[METHOD_CONTINUOUS]

    if is_published_settings:
        # Validate the ranking under the published settings.
        assert continuous_mean < standard_mean, (
            "Continuous WS-QAOA must outperform standard QAOA."
        )
        assert continuous_mean < initial_only_mean, (
            "Continuous WS-QAOA must outperform the warm initial state "
            "with the X mixer."
        )

        print("Optimization result checks passed.")

    else:
        print("Ranking checks skipped for non-default settings.")

    print()
    print("Best sampled mean energies:")

    for method_name, energy in best_mean_energies.items():
        print(f"  {method_name}: {energy:.6f}")


# %% [markdown]
# Plot the sampled mean energy at each objective evaluation and the best sampled mean energy reached so far.

# %%
if not docs_test_mode:
    plt.figure(figsize=(9, 4))
    for method_name, history in cost_histories.items():
        plt.plot(np.arange(1, len(history) + 1), history, label=method_name)
    plt.axhline(exact_energy, linestyle="--", label="exact binary optimum")
    plt.xlabel("objective evaluation")
    plt.ylabel("sampled mean energy")
    plt.title("Raw optimization histories")
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(9, 4))
    for method_name, history in cost_histories.items():
        best_so_far = np.minimum.accumulate(np.asarray(history, dtype=float))
        plt.plot(np.arange(1, len(history) + 1), best_so_far, label=method_name)
    plt.axhline(exact_energy, linestyle="--", label="exact binary optimum")
    plt.xlabel("objective evaluation")
    plt.ylabel("best sampled mean energy so far")
    plt.title("Best-so-far optimization histories")
    plt.legend()
    plt.tight_layout()
    plt.show()

# %% [markdown]
# With the default settings, Continuous WS-QAOA reached the lowest sampled mean energy over the course of optimization. The ranking of the three methods can change with the regularization parameter or other experimental settings.

# %% [markdown]
# ## Summary
#
# We implemented the warm-start QAOA proposed by {cite:t}`10.22331/q-2021-06-17-479` with Qamomile.
#
# * All three methods sampled the exact optimal bit string, with energy $-3.73$.
# * Adapting the mixer to the initial state makes the warm-start state the ground state of the mixer Hamiltonian.
