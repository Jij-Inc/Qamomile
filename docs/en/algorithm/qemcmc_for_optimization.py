# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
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
# tags: [algorithm, optimization, variational]
# ---
#
# # Quantum-enhanced Markov chain Monte Carlo for combinatorial optimization
#
# This notebook implements the optimization method of {cite:t}`10.48550/arXiv.2602.06171` in Qamomile. The method combines quantum-enhanced Markov chain Monte Carlo (QeMCMC) proposals, dynamic warm starts, and parallel tempering to search for low-energy solutions. We use a maximum independent set example to build a model with JijModeling and OMMX, implement the proposal circuit in Qamomile, run the classical acceptance and replica exchange steps, and evaluate the result. See the [QeMCMC notebook](qe_mcmc.ipynb) for the fundamentals and prior work.

# %%
# Install Qamomile and JijModeling.
# # !pip install qamomile "jijmodeling>=2,<3" networkx matplotlib

# %%
from __future__ import annotations

import os

import jijmodeling as jm
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from IPython.display import display
from matplotlib.lines import Line2D

import qamomile as qm
from qamomile.optimization import BinaryModel
from qamomile.stdlib import ising_cost

docs_test_mode = os.environ.get("QAMOMILE_DOCS_TEST") == "1"

# %% [markdown]
# ## Background
#
# ### Combinatorial optimization and quantum computing
#
# Combinatorial optimization is an important application of quantum computing. Quantum optimization algorithms are being studied for their potential to speed up classical optimization tasks. One prominent example is the quantum approximate optimization algorithm (QAOA), introduced by {cite:t}`10.48550/arXiv.1411.4028`.
#
# Noise in current quantum hardware limits the number of qubits and the circuit depth that can be used. One proposed improvement to QAOA is to warm-start the circuit from a solution obtained through classical optimization. Warm-start QAOA can depend strongly on the solution used to prepare its initial state. The search favors states near that initial solution. A good initial solution supports detailed exploration nearby, while energy barriers can make better solutions harder to reach.
#
# ### Combinatorial optimization with MCMC
#
# Treat the objective function as an energy $E(\mathbf{s})$. Optimization then amounts to searching for low-energy states. Markov chain Monte Carlo (MCMC) explores the state space by repeatedly proposing a candidate $\mathbf{s}'$ from the current state $\mathbf{s}$ and deciding whether to accept it. The state is the solution retained by the chain at each iteration. In this binary optimization problem, it is a classical bitstring $\mathbf{s}\in\{0,1\}^n$.
#
# When MCMC samples from a Boltzmann distribution, lower temperatures make low-energy states more likely. This makes the method useful for optimization.
#
# ### Prior work on QeMCMC
#
# QeMCMC uses a quantum circuit to generate MCMC proposals {cite:p}`10.1038/s41586-023-06095-4`. See the [QeMCMC notebook](qe_mcmc.ipynb) for the basic principles and an implementation. For a current bitstring $\mathbf{s}$ and candidate $\mathbf{s}'$, the quantum circuit $U=e^{-iHt}$ gives the proposal probability
#
# $$
# Q(\mathbf{s}' \vert \mathbf{s})
# = \vert \langle \mathbf{s}' \vert U \vert \mathbf{s} \rangle \vert^2
# $$
#
# When the proposal probabilities are symmetric, Metropolis–Hastings uses the following acceptance probability.
#
# $$
# A(\mathbf{s}' \vert \mathbf{s})
# = \min \left[ 1, e^{-\Delta E / T} \right]
# $$ (eq:qemcmc-acceptance)
#
# Here $\Delta E=E(\mathbf{s}')-E(\mathbf{s})$ is the change in energy and $T$ is the temperature. Asymmetric proposals generally require a correction using the ratio of proposal probabilities.
#
# The original QeMCMC method uses the following Hamiltonian to generate time evolution.
#
# $$
# H
# = (1-\kappa)\alpha H_\mathrm{prob}
# + \kappa H_\mathrm{mix}
# $$
#
# The problem Hamiltonian $H_\mathrm{prob}$ encodes the energy, and $H_\mathrm{mix}=\sum_i X_i$ is the mixer Hamiltonian. The factor $\alpha=\|H_\mathrm{mix}\|_F/\|H_\mathrm{prob}\|_F$ provides normalization, $\kappa$ controls the relative weights of the two terms, and $t$ is the evolution time.

# %% [markdown]
# ## Problem Settings
#
# The maximum independent set (MIS) problem asks for the largest set of vertices in a graph with no edge between any two selected vertices. We use a 3 × 6 grid graph with 18 vertices.
#
# Pairing horizontally adjacent vertices partitions the grid into nine disjoint pairs. An independent set can include at most one vertex from each pair, so its size is at most nine. A checkerboard selection contains nine vertices and is an independent set, so the exact optimum is nine.

# %%
# 18-node graph: 3 x 6 grid
n_rows = 3
n_cols = 6
n = n_rows * n_cols

edges = []
for row in range(n_rows):
    for col in range(n_cols):
        node = row * n_cols + col
        if col + 1 < n_cols:
            edges.append((node, node + 1))
        if row + 1 < n_rows:
            edges.append((node, node + n_cols))

# %% [markdown]
# Plot the grid graph.

# %%
graph = nx.Graph()
graph.add_nodes_from(range(n))
graph.add_edges_from(edges)

# Shared vertex positions for the instance and solution plots.
positions = {
    row * n_cols + col: (col, -row)
    for row in range(n_rows)
    for col in range(n_cols)
}

fig, ax = plt.subplots(figsize=(9, 5))

nx.draw_networkx_edges(
    graph,
    pos=positions,
    ax=ax,
    edge_color="#888888",
    width=1.5,
)

# All input vertices use a neutral appearance.
nx.draw_networkx_nodes(
    graph,
    pos=positions,
    ax=ax,
    node_size=850,
    node_color="#D9D9D9",
    edgecolors="#444444",
    linewidths=1.8,
)

nx.draw_networkx_labels(
    graph,
    pos=positions,
    ax=ax,
    font_size=11,
    font_color="#222222",
)

ax.set_title("18-node MIS instance: 3 x 6 grid graph", fontsize=14)
ax.set_xlim(-0.6, n_cols - 0.4)
ax.set_ylim(-n_rows + 0.4, 0.6)
ax.set_aspect("equal")
ax.axis("off")
fig.tight_layout()
plt.show()

# %% [markdown]
# Use [JijModeling](https://jij-inc-jijmodeling-tutorials-en.readthedocs-hosted.com/en/latest/introduction.html) to formulate the MIS problem on this grid. Assign each vertex $i$ a binary variable $x_i\in\{0,1\}$ and set $x_i=1$ when the vertex is selected.
#
# $$
# \begin{aligned}
# \max_{\boldsymbol{x}}\quad &\sum_{i\in V}x_i \\
# \mathrm{subject\ to}\quad &x_i x_j=0 \qquad \forall (i,j)\in E, \\
# &x_i\in\{0,1\}.
# \end{aligned}
# $$
#
# For binary variables, $x_i x_j=0$ is equivalent to $x_i+x_j\leq 1$. Using the equality lets us form the quadratic unconstrained binary optimization (QUBO) problem without introducing slack variables.
#
# Call `formulation.eval({})` to create an [OMMX](https://jij-inc.github.io/ommx/en/introduction.html) instance. The formulation already contains the vertex and edge data, so the instance data is an empty dictionary. See [QAOA for graph partitioning](qaoa_graph_partition.ipynb) for another example of passing a JijModeling model to Qamomile through OMMX.

# %%
# One binary variable per vertex and one constraint per edge.
formulation = jm.Problem(
    "Maximum Independent Set",
    sense=jm.ProblemSense.MAXIMIZE,
)
x = formulation.BinaryVar("x", shape=(n,))
formulation += x.sum()

for i, j in edges:
    formulation += formulation.Constraint(
        f"edge ({i},{j})",
        x[i] * x[j] == 0,
    )

display(formulation)
instance = formulation.eval({})

# Record the OMMX ID -> vertex mapping before penalty conversion.
variables_df = instance.decision_variables_df
assert len(variables_df) == n
assert len(instance.constraints_df) == len(edges)
id_to_vertex = {
    int(variable_id): int(subscripts[0])
    for variable_id, subscripts in variables_df["subscripts"].items()
}
assert set(id_to_vertex.values()) == set(range(n))
assert len(id_to_vertex) == n

print("Number of vertices    =", n)
print("Number of edges       =", len(edges))
print("Number of variables   =", len(variables_df))
print("Number of constraints =", len(instance.constraints_df))

# %% [markdown]
# ## Algorithm
#
# {cite:t}`10.48550/arXiv.2602.06171` build on the quantum proposal circuit of {cite:t}`10.1038/s41586-023-06095-4` to search for ground states in combinatorial optimization.
#
# ### Quantum circuit for MCMC proposals
#
# Replace $H_\mathrm{prob}$ with an Ising Hamiltonian that represents the optimization problem.
#
# $$
# H
# = (1 - \kappa) \alpha H_\mathrm{cost} + \kappa H_\mathrm{mix}
# $$
#
# A first-order Trotter approximation gives the following evolution operator.
#
# $$
# U
# = e^{-it\{(1-\kappa) \alpha H_\mathrm{cost} + \kappa H_\mathrm{mix}\}}
# \underbrace{\approx}_{\mathrm{Trotter \ decomposition}} e^{-it \kappa H_\mathrm{mix}} e^{-it(1-\kappa) \alpha H_\mathrm{cost}}
# $$
#
# Trotter decomposition approximates time evolution under a sum of generally noncommuting Hamiltonians by a product of evolutions under the individual Hamiltonians. See [Hamiltonian simulation with Suzuki–Trotter decomposition](hamiltonian_simulation.ipynb) for details and a Qamomile implementation.
#
# Splitting the evolution into two identical Trotter steps gives
#
# $$
# e^{-itH}
# \approx \left(e^{-i\beta H_\mathrm{mix}} e^{-i\gamma H_\mathrm{cost}} \right)^2, \quad
# \left( \gamma = \frac{t}{2} (1 - \kappa) \alpha, \ \beta = \frac{t}{2} \kappa \right)
# $$ (eq:qeopt-qaoa-p2)
#
# This has the form of a QAOA-like circuit with $p = 2$.
#
# ### Warm starting
#
# {cite:t}`10.48550/arXiv.2602.06171` use the currently accepted state $\vert \mathbf{s}_k \rangle$ as the basis for the warm start. For more on warm-start QAOA, see {cite:t}`10.22331/q-2021-06-17-479`. Introduce a regularization parameter $0 < \epsilon < 1/2$ to soften each binary value.
#
# $$
# \tilde{s}_i
# = \left\{ \begin{array}{ll}
# \epsilon & s_i = 0 \\
# 1 - \epsilon & s_i = 1
# \end{array} \right.
# $$
#
# Set $\theta_i = 2 \mathrm{arcsin} \sqrt{\tilde{s}_i}$ to prepare the corresponding quantum state.
#
# $$
# \vert \psi_\mathrm{WS} (s_k) \rangle
# = \bigotimes_i R_y (\theta_i) \vert 0 \rangle
# $$
#
# As in warm-start QAOA, adapt the mixer to the initial state. Use the following single-qubit mixer Hamiltonian.
#
# $$
# H_{\mathrm{mix}, i}^{(\mathrm{WS})}
# = - \sin \theta_i X_i - \cos \theta_i Z_i
# $$
#
# With this choice, $\vert \psi_\mathrm{WS} \rangle$ is the ground state of the mixer. Whenever the current state $s_k$ changes, its angles $\theta_i(s_k)$ change as well. The algorithm updates both the initial state and the mixer accordingly. The warm-start QAOA circuit therefore generates proposals dynamically for the Markov chain.
#
# ### Parallel tempering (replica exchange)
#
# Parallel tempering runs several Markov chains at distinct temperatures $T_r$. Each chain is called a replica. The acceptance rule {eq}`eq:qemcmc-acceptance` shows that hot replicas accept energy increases more readily, while cold replicas favor low-energy states. Probabilistic swaps between replicas combine these forms of exploration.
#
# The exchange probability for replicas $r$ and $r'$ is
#
# $$
# A_\mathrm{exchange} (\mathbf{s}_r, \mathbf{s}_{r'})
# = \min \left[ 1, \exp \left\{ \left( \frac{1}{T_r} - \frac{1}{T_{r'}} \right) (E(\mathbf{s}_{r}) - E(\mathbf{s}_{r'})) \right\} \right]
# $$
#
# ### Algorithm overview
#
# The algorithm of {cite:t}`10.48550/arXiv.2602.06171` proceeds as follows.
#
# 1. Choose the QAOA parameters $\beta$ and $\gamma$, the warm-start regularization parameter $\epsilon$, and the replica temperatures $T_r$ for $r = 1, 2, \dots, R$.
# 2. Initialize replicas at the chosen temperatures.
# 3. For each replica, prepare $\vert \psi_\mathrm{WS}(\mathbf{s}_k^{(r)}) \rangle$ from its current solution $\mathbf{s}_k^{(r)}$ and set up the corresponding warm-start mixer.
# 4. Run a QAOA-like circuit with $p = 2$ to generate candidate states.
# 5. Rank the measurement outcomes by energy and choose a proposal from those at or below the energy cutoff.
# 6. Use a Metropolis-style acceptance heuristic based on the energy difference and the replica temperature to decide whether to accept the proposal.
# 7. At regular intervals, attempt to exchange states between replicas at neighboring temperatures.
# 8. Repeat steps 3–7.
#
# Filtering for low-energy candidates can make the proposal distribution asymmetric. The acceptance heuristic in step 6 omits the proposal probability ratio needed for detailed balance with asymmetric proposals.
#
# The algorithm searches for an optimum by repeatedly running shallow quantum circuits. It also updates the warm-start state as the search progresses. Rebuilding the warm start from the current solution lets each iteration explore a new neighborhood.

# %% [markdown]
# ## Implementation
#
# We now implement the QeMCMC optimization procedure in Qamomile.
#
# ### Setting the parameters
#
# Set the parameters for the example.
#
# * `penalty` is the penalty coefficient in the MIS QUBO.
# * `epsilon` sets the warm-start regularization. Choose a value with $0 < \epsilon < 0.5$.
# * `gamma` and `beta` are the QAOA-like circuit parameters defined in {eq}`eq:qeopt-qaoa-p2`.
# * `shots` is the number of circuit measurements.
# * `top_k` is the rank of the energy cutoff for the proposal pool. Choose an integer from 1 through `shots`. Outcomes tied at the cutoff can make the pool larger than `top_k`.
# * `num_replicas` is the number of replicas used for replica exchange. Set it to an integer of at least two.
# * `temperatures` contains one finite, strictly positive temperature per replica.
# * `swap_interval` is the number of iterations between replica exchange attempts. Set it to a positive integer.
# * `max_iterations` is the maximum number of iterations.

# %%
# Seed the classical search and the simulator runs.
rng = np.random.default_rng(42)

# MIS penalty
penalty = 2.0
assert penalty > 1.0, (
    "The MIS penalty must be greater than 1.0."
)

# Warm-start / QAOA-like proposal parameters
epsilon = 0.25
gamma = 0.70
beta = 0.40

# Validate the warm-start regularization parameter.
if not 0.0 < epsilon < 0.5:
    raise ValueError(
        f"epsilon must satisfy 0 < epsilon < 0.5 "
        f"(epsilon={epsilon})."
    )

# Multi-shot low-energy selection
shots = 1 if docs_test_mode else 128
top_k = 1 if docs_test_mode else 10
# Validate sampling and filtering parameters.
if shots < 1:
    raise ValueError("shots must be at least 1.")

if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)):
    raise TypeError("top_k must be an integer.")

if not 1 <= top_k <= shots:
    raise ValueError(
        f"top_k must satisfy 1 <= top_k <= shots "
        f"(top_k={top_k}, shots={shots})."
    )

# Parallel tempering
num_replicas = 2 if docs_test_mode else 5

# Validate the number of replicas.
if isinstance(num_replicas, (bool, np.bool_)) or not isinstance(
    num_replicas, (int, np.integer)
):
    raise TypeError("num_replicas must be an integer.")

if num_replicas < 2:
    raise ValueError("num_replicas must be at least 2.")

# Generate and validate replica temperatures.
try:
    temperatures = np.asarray(
        np.geomspace(0.05, 2.0, num_replicas), dtype=float
    )
except (TypeError, ValueError) as exc:
    raise ValueError(
        "temperatures must be valid numeric temperatures."
    ) from exc

if temperatures.shape != (num_replicas,):
    raise ValueError(
        "temperatures must contain one temperature per replica."
    )

if not np.all(np.isfinite(temperatures)) or not np.all(temperatures > 0):
    raise ValueError(
        "temperatures must be finite and strictly positive."
    )

# Validate the replica-exchange interval.
swap_interval = 1

if isinstance(swap_interval, (bool, np.bool_)) or not isinstance(
    swap_interval, (int, np.integer)
):
    raise TypeError("swap_interval must be an integer.")

if swap_interval < 1:
    raise ValueError("swap_interval must be at least 1.")

max_iterations = 1 if docs_test_mode else 20

print("docs test mode =", docs_test_mode)
print("n              =", n)
print("number edges   =", len(edges))
print("shots          =", shots)
print("num replicas   =", num_replicas)
print("max iterations =", max_iterations)
print("temperatures   =", temperatures)

# %% [markdown]
# ### Constructing the Ising Hamiltonian
#
# Use OMMX to add a penalty for each MIS constraint to the objective. Negate the maximization objective and use the binary identity $(x_i x_j)^2=x_i x_j$ to obtain the following QUBO.
#
# $$
# H_\mathrm{QUBO}
# = - \sum_{i \in V} x_i
# + \lambda \sum_{(i,j) \in E} x_i x_j
# $$
#
# Substituting $x_i=(1-Z_i)/2$ gives the Ising Hamiltonian.
#
# $$
# H_\mathrm{Ising}
# = C
# + \sum_i \left(\frac{1}{2}-\frac{\lambda d_i}{4}\right) Z_i
# + \frac{\lambda}{4}\sum_{(i,j)\in E} Z_i Z_j
# $$
#
# Here $d_i$ is the degree of vertex $i$ and $C=-n/2+\lambda|E|/4$ is the constant offset. With $n=18$, $|E|=27$, and $\lambda=2$, the offset is $C=4.5$. Subtracting it from the proposal Hamiltonian shifts every state's energy by the same amount, preserving energy differences. In the circuit, the offset contributes a global phase, so measurement probabilities stay the same.
#
# Pass the penalty weight to OMMX's `to_hubo()` and use the resulting coefficients and constant in Qamomile's `BinaryModel.from_hubo()`. Map OMMX variable IDs to graph vertex numbers and convert the binary model with `to_ising()`. Keep the Hamiltonian coefficients at their original scale.

# %%
# Convert the OMMX instance to a penalized binary polynomial.
# Evaluate again so the original constrained instance remains unchanged.
penalty_instance = formulation.eval({})
assert penalty_instance.decision_variables_df["subscripts"].to_dict() == (
    variables_df["subscripts"].to_dict()
)
hubo, hubo_constant = penalty_instance.to_hubo(
    uniform_penalty_weight=penalty,
)

# Relabel OMMX IDs by graph vertex number, preserving the coefficients.
vertex_hubo = {
    tuple(sorted(id_to_vertex[int(variable_id)] for variable_id in term)): coefficient
    for term, coefficient in hubo.items()
}
binary_model = BinaryModel.from_hubo(
    vertex_hubo,
    constant=hubo_constant,
    variables=range(n),
)
spin_model = binary_model.to_ising()

assert binary_model.num_variables == n
assert binary_model.variables == tuple(range(n))
assert binary_model.order == 2
assert spin_model.num_variables == n

# Omit the constant term in the quantum proposal circuit.
cost_hamiltonian = spin_model.hamiltonian - qm.Hamiltonian.identity(
    spin_model.constant,
    num_qubits=n,
)

print("Number of qubits =", cost_hamiltonian.num_qubits)
print("Number of terms  =", len(cost_hamiltonian.terms))
print("Ising constant   =", spin_model.constant)

# %% [markdown]
# Compare the Pauli coefficients of the proposal Hamiltonian with the coefficients derived above to verify that it represents the intended QUBO up to the constant offset.

# %% tags=["hide-cell"]
# Analytical reference coefficients (validation only).
degree = np.array([graph.degree[i] for i in range(n)], dtype=int)
expected_constant = float(-n / 2.0 + penalty * len(edges) / 4.0)
expected_terms = {
    (i,): float(0.5 - penalty * degree[i] / 4.0)
    for i in range(n)
}
expected_terms.update({
    tuple(sorted((i, j))): float(penalty / 4.0)
    for i, j in edges
})

# Inspect the actual Hamiltonian that will be passed to qm.compile.
actual_terms = {}
for word, coefficient in dict(cost_hamiltonian.terms).items():
    factors = getattr(word, "factors", word)
    assert all(factor.pauli.value == "Z" for factor in factors)
    indices = tuple(sorted(factor.index for factor in factors))
    assert np.isclose(complex(coefficient).imag, 0.0, atol=1e-12, rtol=0.0)
    actual_terms[indices] = (
        actual_terms.get(indices, 0.0) + float(complex(coefficient).real)
    )

assert cost_hamiltonian.num_qubits == n
assert np.isclose(spin_model.constant, expected_constant, atol=1e-12, rtol=0.0)
assert np.isclose(cost_hamiltonian.constant, 0.0, atol=1e-12, rtol=0.0)
for term in set(actual_terms) | set(expected_terms):
    assert np.isclose(
        actual_terms.get(term, 0.0),
        expected_terms.get(term, 0.0),
        atol=1e-12,
        rtol=0.0,
    ), f"Proposal Hamiltonian coefficient mismatch: {term}"

print("Proposal Hamiltonian coefficient checks passed.")
print("Constant offset =", expected_constant)

# %% [markdown]
# ### Stopping criterion
#
# The grid graph has a maximum independent set of nine vertices. With a penalty weight of $\lambda>1$, whenever two adjacent vertices are selected, removing either one lowers the QUBO energy. Every QUBO minimizer therefore corresponds to an independent set, and the optimum energy is $-9$. The search uses this known energy as its stopping criterion.

# %%
# One exact optimum for a 3 x 6 grid.
exact_state = np.zeros(n, dtype=int)

for row in range(n_rows):
    for col in range(n_cols):
        if (row + col) % 2 == 0:
            exact_state[row * n_cols + col] = 1

# Use the known optimal energy as the stopping criterion.
exact_energy = float(-exact_state.sum())

print("known optimum energy =", exact_energy)
print("MIS size             =", int(exact_state.sum()))

# %% [markdown]
# Use representative bitstrings to check that the energies from the QUBO, the binary model, the Ising model, and the proposal Hamiltonian agree after accounting for the constant offset.

# %% tags=["hide-cell"]
zero_state = np.zeros(n, dtype=int)

edge_state = np.zeros(n, dtype=int)
i, j = edges[0]
edge_state[i] = 1
edge_state[j] = 1

test_cases = [
    ("all-zero", zero_state, 0.0),
    ("edge endpoints", edge_state, penalty - 2.0),
    ("checkerboard", exact_state, -9.0),
]

for name, bits, expected_energy in test_cases:
    # Independent reference: the intended MIS QUBO.
    qubo_energy = float(
        -bits.sum()
        + penalty * sum(bits[i] * bits[j] for i, j in edges)
    )

    binary_energy = float(binary_model.energy(bits.tolist()))
    z = 1 - 2 * bits
    ising_energy = float(spin_model.energy(z.tolist()))

    # Evaluate the actual proposal Hamiltonian.
    circuit_energy = float(
        complex(cost_hamiltonian.constant).real
    ) + sum(
        coefficient * float(np.prod(z[list(indices)]))
        for indices, coefficient in actual_terms.items()
    )

    assert np.isclose(
        qubo_energy, expected_energy,
        atol=1e-12, rtol=0.0,
    ), name

    assert np.isclose(
        binary_energy, qubo_energy,
        atol=1e-12, rtol=0.0,
    ), name

    assert np.isclose(
        ising_energy, qubo_energy,
        atol=1e-12, rtol=0.0,
    ), name

    assert np.isclose(
        circuit_energy + expected_constant,
        qubo_energy,
        atol=1e-12, rtol=0.0,
    ), name

    print(
        f"{name:15s}: QUBO={qubo_energy:6.2f}, "
        f"Binary={binary_energy:6.2f}, "
        f"Ising={ising_energy:6.2f}, "
        f"Circuit={circuit_energy:6.2f}"
    )

print("QUBO/Ising/Hamiltonian checks passed.")
print("one optimum =", np.flatnonzero(exact_state).tolist())

# %% [markdown]
# ### Implementing the quantum kernel
#
# Compute the rotation angles $\theta_i$ from the bitstring $\mathbf{s}$ currently held by each replica and use them to prepare the warm-start initial state.


# %%
@qm.qkernel
def marshall_warm_qaoa_sampling(
    width: qm.Const[qm.Int],
    hamiltonian: qm.Const[qm.Observable],
    thetas: qm.Param[qm.Vector[qm.Real, width]],  # noqa: F821
    gamma: qm.Param[qm.Real],
    beta: qm.Param[qm.Real],
) -> qm.Shot[qm.Bits[width]]:  # noqa: F821
    q = qm.qubits(width)

    # Warm-start initial state
    for i in range(width):
        q = qm.ry(q, thetas[i], target=i)

    # p = 2, gamma_1 = gamma_2 = gamma, beta_1 = beta_2 = beta
    q = ising_cost(q, hamiltonian, gamma)
    for i in range(width):
        q = qm.ry(q, -thetas[i], target=i)
        q = qm.rz(q, -2.0 * beta, target=i)
        q = qm.ry(q, thetas[i], target=i)

    q = ising_cost(q, hamiltonian, gamma)
    for i in range(width):
        q = qm.ry(q, -thetas[i], target=i)
        q = qm.rz(q, -2.0 * beta, target=i)
        q = qm.ry(q, thetas[i], target=i)

    return qm.measure(q)


# %% tags=["hide-cell"]
# Qubit 1 stays in |0>, so the ZZ cost acts as Z on qubit 0.
# Starting from |+>, two layers of Rz(pi/4) then Rx(-pi/2) give <Z> = -1/2.
check_result = qm.run(
    marshall_warm_qaoa_sampling,
    on=qm.Reference(),
    width=2,
    hamiltonian=qm.Z(0) * qm.Z(1),
    parameters={"thetas": (np.pi / 2, 0.0), "gamma": np.pi / 8, "beta": np.pi / 4},
    shots=1 if docs_test_mode else 2048,
    seed=42,
).result

assert set(check_result.counts) <= {(0, 0), (1, 0)}

# Statistical accuracy is checked only in normal reader runs.
if not docs_test_mode:
    assert abs(check_result.probability((1, 0)) - 0.75) < 0.05


# %% [markdown]
# ### Compiling the quantum circuit
#
# Compile the quantum kernel for execution on Qamomile's built-in simulator, `qm.Reference()`. Fix the register width and the verified `cost_hamiltonian` derived from OMMX at compile time. Pass `thetas`, `gamma`, and `beta` at runtime.

# %%
executor = qm.Reference()
executable = qm.compile(
    marshall_warm_qaoa_sampling,
    to=executor.target,
    width=n,
    hamiltonian=cost_hamiltonian,
)

print("Compiled for qm.Reference().")

# %% [markdown]
# ### Initializing the replicas
#
# Generate `num_replicas` random bitstrings as initial states for replica exchange. Compute their energies and record the lowest-energy replica at initialization.

# %%
replica_states = [rng.integers(0, 2, size=n) for _ in range(num_replicas)]
replica_energies = np.array(
    [
        -state.sum() + penalty * sum(state[i] * state[j] for i, j in edges)
        for state in replica_states
    ],
    dtype=float,
)

best_replica = int(np.argmin(replica_energies))
best_state = replica_states[best_replica].copy()
best_energy = float(replica_energies[best_replica])

# Store the best-so-far curve and every temperature slot after each full iteration.
history_best = [best_energy]
history_replicas = [replica_energies.copy()]

print("initial energies =", replica_energies.tolist())
print("initial best     =", best_energy)

# %% [markdown]
# ### Main loop
#
# Combine the quantum proposal circuit with the classical update and exchange steps. For each replica, use its current state to prepare the warm start and its mixer, then run the QAOA-like circuit to sample candidates. Sort the measurement outcomes by energy, retain every outcome at or below the energy of the outcome ranked `top_k`, and choose one proposal from that pool. Ties at the cutoff can make the pool larger than `top_k`.
#
# Decide whether to accept the proposal using a Metropolis-style heuristic based on the energy difference and the replica temperature. An accepted proposal becomes the replica's current state and seeds the next warm start. A rejection leaves the current state in place.
#
# The state-dependent warm start and low-energy filtering can make the effective proposal distribution asymmetric. With asymmetric proposals, detailed balance requires the proposal probability ratio, which this heuristic omits. After updating every replica, attempt exchanges between replicas at neighboring temperatures.

# %%
for iteration in range(1, max_iterations + 1):
    # ----- Local QeMCMC-inspired update for every replica -----
    for r in range(num_replicas):
        state = replica_states[r]
        current_energy = float(replica_energies[r])
        temperature = float(temperatures[r])

        # Dynamic warm start from the currently accepted state.
        soft = np.where(state == 0, epsilon, 1.0 - epsilon)
        thetas = (2.0 * np.arcsin(np.sqrt(soft))).tolist()

        sample_result = qm.run(
            executable,
            on=executor,
            shots=shots,
            seed=int(rng.integers(2**31)),
            parameters={
                "thetas": tuple(thetas),
                "gamma": gamma,
                "beta": beta,
            },
        ).result

        # Preserve multiplicity of measured bitstrings.
        shot_states = np.asarray([
            outcome
            for outcome, count in sample_result.counts.items()
            for _ in range(count)
        ])
        assert shot_states.shape == (shots, n), "Expected one n-bit outcome per shot."
        assert np.isin(shot_states, [0, 1]).all(), "Measurement outcomes must be binary."
        shot_states = shot_states.astype(int, copy=False)

        shot_energies = np.array(
            [
                -bits.sum() + penalty * sum(bits[i] * bits[j] for i, j in edges)
                for bits in shot_states
            ],
            dtype=float,
        )

        # Keep the low-energy tail. Include all ties at the top_k cutoff.
        sorted_energy = np.sort(shot_energies)
        cutoff_energy = sorted_energy[top_k - 1]
        pool_indices = np.flatnonzero(shot_energies <= cutoff_energy)
        proposal_index = int(rng.choice(pool_indices))
        proposal_state = shot_states[proposal_index].copy()
        proposal_energy = float(shot_energies[proposal_index])

        # Heuristic Metropolis step (effective Q is asymmetric after filtering).
        delta_energy = proposal_energy - current_energy
        if delta_energy <= 0.0:
            acceptance = 1.0
        else:
            acceptance = np.exp(-delta_energy / temperature)

        if rng.random() < acceptance:
            replica_states[r] = proposal_state
            replica_energies[r] = proposal_energy

        if replica_energies[r] < best_energy:
            best_energy = float(replica_energies[r])
            best_state = replica_states[r].copy()

    # ----- Replica exchange: alternate even / odd neighboring pairs -----
    if iteration % swap_interval == 0:
        start = (iteration // swap_interval - 1) % 2

        for i in range(start, num_replicas - 1, 2):
            j = i + 1
            log_ratio = (1.0 / temperatures[i] - 1.0 / temperatures[j]) * (
                replica_energies[i] - replica_energies[j]
            )
            swap_acceptance = 1.0 if log_ratio >= 0.0 else np.exp(log_ratio)

            if rng.random() < swap_acceptance:
                replica_states[i], replica_states[j] = (
                    replica_states[j].copy(),
                    replica_states[i].copy(),
                )
                replica_energies[i], replica_energies[j] = (
                    replica_energies[j],
                    replica_energies[i],
                )

    history_best.append(best_energy)
    history_replicas.append(replica_energies.copy())

    print(
        f"iter={iteration:2d}  cold={replica_energies[0]:6.1f}  best={best_energy:5.1f}"
    )

    if best_energy <= exact_energy + 1e-12:
        print("Reached the exact optimum.")
        break

# %% [markdown]
# ## Result
#
# Recompute the QUBO energy of the best bitstring and check it against the recorded best energy. Check whether the selected vertices form an independent set. If the search reaches the known optimum energy of $-9$, also verify that the independent set contains nine vertices.

# %%
# Recompute the QUBO energy of the best solution.
best_qubo_energy = float(
    -best_state.sum()
    + penalty * sum(
        best_state[i] * best_state[j]
        for i, j in edges
    )
)

# The stored best energy must match the actual QUBO energy.
assert np.isclose(best_qubo_energy, best_energy)
assert best_energy >= exact_energy - 1e-12, (
    "The best energy is below the known optimum."
)

# Check independence and the number of selected vertices.
selected_vertices = np.flatnonzero(best_state).tolist()

feasible = all(
    not (best_state[i] == 1 and best_state[j] == 1)
    for i, j in edges
)

# Validate optimal solutions only when the run reaches the optimum.
if best_energy <= exact_energy + 1e-12:
    assert np.isclose(best_energy, -9.0, atol=1e-12, rtol=0.0)
    assert feasible, "The best solution is not an independent set."
    assert len(selected_vertices) == 9, (
        "The optimal independent set must contain nine vertices."
    )

print("best energy       =", best_energy)
print("recomputed energy =", best_qubo_energy)
print("known optimum     =", exact_energy)
print("best bitstring    =", best_state.tolist())
print("selected vertices =", selected_vertices)
print("independent set?  =", feasible)
print("matches optimum?  =", np.isclose(best_energy, exact_energy))

# %% [markdown]
# Plot the energy of each replica across the iterations.

# %%

history_replicas_array = np.asarray(history_replicas)

fig, ax = plt.subplots(figsize=(11, 6))

# Sequential colors ordered from cold to hot.
colors = plt.get_cmap("Blues")(
    np.linspace(0.40, 0.95, num_replicas)
)

# Optimization trajectory of every temperature slot.
for r, color in enumerate(colors):
    ax.plot(
        history_replicas_array[:, r],
        color=color,
        linewidth=2.0,
        alpha=0.9,
        label=f"replica {r} (T={temperatures[r]:.3f})",
        zorder=2,
    )

# Best solution found anywhere up to each iteration.
ax.plot(
    history_best,
    color="tab:red",
    linewidth=3.0,
    linestyle="-",
    label="best found",
    zorder=4,
)

# Known optimum for the 3 x 6 grid.
ax.axhline(
    exact_energy,
    color="black",
    linestyle="--",
    linewidth=2.2,
    label="known optimum",
    zorder=5,
)

# Increase text sizes for readability in rendered documentation.
ax.set_xlabel("iteration", fontsize=14)
ax.set_ylabel("QUBO energy", fontsize=14)
ax.set_title("Optimization history of all replicas", fontsize=15)
ax.tick_params(axis="both", labelsize=12)

ax.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    fontsize=12,
    frameon=True,
)

ax.grid(alpha=0.25)
fig.tight_layout()
plt.show()


# %% [markdown]
# In the run shown, the best energy reached the known optimum of $-9$ at the fifth iteration. Plot the best candidate on the grid graph.

# %%
# Classify vertices using the optimized bitstring.
selected_nodes = [i for i in range(n) if best_state[i] == 1]
unselected_nodes = [i for i in range(n) if best_state[i] == 0]

fig, ax = plt.subplots(figsize=(9, 5))

# Same edges and positions as the input graph.
nx.draw_networkx_edges(
    graph,
    pos=positions,
    ax=ax,
    edge_color="#888888",
    width=1.5,
)

# Unselected (0): red-outlined hollow circles.
nx.draw_networkx_nodes(
    graph,
    pos=positions,
    nodelist=unselected_nodes,
    ax=ax,
    node_size=850,
    node_color="white",
    edgecolors="#C63D3D",
    linewidths=2.5,
    node_shape="o",
)

# Selected (1): filled blue circles.
nx.draw_networkx_nodes(
    graph,
    pos=positions,
    nodelist=selected_nodes,
    ax=ax,
    node_size=850,
    node_color="#2166AC",
    edgecolors="#173A63",
    linewidths=1.8,
    node_shape="o",
)

# Use readable label colors on each background.
nx.draw_networkx_labels(
    graph,
    pos=positions,
    labels={i: str(i) for i in unselected_nodes},
    ax=ax,
    font_size=11,
    font_color="#222222",
)

nx.draw_networkx_labels(
    graph,
    pos=positions,
    labels={i: str(i) for i in selected_nodes},
    ax=ax,
    font_size=11,
    font_color="white",
)

# Legend matching the visual encoding.
legend_handles = [
    Line2D(
        [0], [0],
        marker="o",
        linestyle="None",
        markerfacecolor="#2166AC",
        markeredgecolor="#173A63",
        markersize=12,
        label="selected (1)",
    ),
    Line2D(
        [0], [0],
        marker="o",
        linestyle="None",
        markerfacecolor="white",
        markeredgecolor="#C63D3D",
        markeredgewidth=2,
        markersize=12,
        label="unselected (0)",
    ),
]

ax.legend(
    handles=legend_handles,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.03),
    ncol=2,
    frameon=False,
    fontsize=11,
)

ax.set_title(
    f"Best candidate: |S| = {len(selected_nodes)}, E = {best_energy:.1f}",
    fontsize=14,
)
ax.set_xlim(-0.6, n_cols - 0.4)
ax.set_ylim(-n_rows + 0.4, 0.6)
ax.set_aspect("equal")
ax.axis("off")
fig.tight_layout()
plt.show()


# %% [markdown]
# The plot highlights the selected vertices. When the run reaches the known optimum, those vertices form a checkerboard pattern. The result depends on the random draws and the iteration budget.

# %% [markdown]
# ## Summary
#
# * We introduced the method of {cite:t}`10.48550/arXiv.2602.06171`, which combines QeMCMC with warm-start QAOA and replica exchange.
# * Shallow quantum circuits generate proposals for an iterative classical search.
# * The current solution supplies the next warm start, allowing the search to adapt as it progresses.
# * Qamomile's `ising_cost` implements Ising evolution of the form $e^{-i H_\mathrm{Ising} t}$.
# * JijModeling expresses the MIS objective and constraints, and OMMX converts that formulation into a Qamomile binary model.
# * The coefficient and energy checks verify that the proposal Hamiltonian reproduces the original QUBO energy differences at the chosen penalty weight.
