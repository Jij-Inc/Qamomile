# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.18.1
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# ---
# tags: [algorithm, sample-based]
# ---
#
# # Sample-based Krylov Quantum Diagonalization
#
# In this notebook, we use Qamomile to implement sample-based Krylov quantum diagonalization (SKQD) and estimate the ground-state energy of an eight-spin XXZ chain. We sample the chain at several evolution times and use the observed bitstrings to construct a smaller Hamiltonian that we diagonalize classically.

# %%
# Install the latest Qamomile through pip!
# # !pip install qamomile

# %%
from __future__ import annotations

import itertools
import os

import matplotlib.pyplot as plt
import numpy as np

import qamomile as qm
from qamomile.stdlib import suzuki_trotter

docs_test_mode = os.environ.get("QAMOMILE_DOCS_TEST") == "1"

# %% [markdown]
# ## Background
#
# A basic question in quantum chemistry and many-body physics is how low the energy of a system can be. This ground-state energy is the lowest eigenvalue of the Hamiltonian. We use one qubit for each spin-½ particle in a chain of $n$ spins. The full space has dimension $N=2^n$. Can we estimate the energy using only a small fraction of these $N$ spin configurations?
#
# **Sample-based quantum diagonalization (SQD)** uses measured bitstrings to select computational basis states for classical diagonalization. The [quantum selected configuration interaction (QSCI) example](qsci.ipynb) illustrates this approach. Configurations with low probability in the input state are easy to miss.
#
# **Krylov quantum diagonalization (KQD)** evolves a reference state for several equally spaced times and diagonalizes the Hamiltonian in the span of the resulting states. These states need not be orthogonal, so standard KQD requires both their overlaps and the Hamiltonian matrix elements between them.
#
# [Yu et al.](https://doi.org/10.48550/arXiv.2501.09702) combine these ideas in **SKQD**. Time evolution can make configurations that are rare in the reference state easier to observe. We measure each evolved state in the computational basis. The distinct bitstrings select orthonormal basis states for classical diagonalization, so we do not need to measure overlaps between the evolved states.
#
# Let $|g\rangle$ denote the ground state. Order the bitstrings $x_1,x_2,\ldots$ by decreasing weight $|\langle x_j|g\rangle|^2$. SKQD is most promising when the reference state has appreciable overlap with $|g\rangle$ and the first $L$ bitstrings account for nearly all the weight, so that
#
# $$
# \sum_{j=1}^{L}|\langle x_j|g\rangle|^2\approx 1,\qquad L\ll N.
# $$
#
# The accuracy depends on which of these bitstrings we sample.

# %% [markdown]
# ## Problem Settings
#
# Consider a one-dimensional chain of $n$ spins with open boundaries. The index $i$ labels a site along the chain. The Pauli operators $X_i$, $Y_i$, and $Z_i$ correspond to the $x$, $y$, and $z$ components of the spin at that site. For each neighboring pair, the XXZ Hamiltonian couples matching spin components with strength $J_{xy}$ for $x$ and $y$ and $J_z$ for $z$.
#
# $$
# H=\sum_{i=0}^{n-2}\left[J_{xy}(X_iX_{i+1}+Y_iY_{i+1})+J_z Z_iZ_{i+1}\right].
# $$
#
# We group the bonds by whether their left site is even or odd. Bonds within each group act on disjoint pairs of spins, so we can evolve each group separately when we approximate the time evolution.
#
# For this example, we set $n=8$, $J_{xy}=0.3$, and $J_z=1$.

# %%
n_spins = 8
j_xy, j_z = 0.3, 1.0


def bond_layer(start):
    layer = qm.Hamiltonian.zero(num_qubits=n_spins)
    for i in range(start, n_spins - 1, 2):
        layer += j_xy * (qm.X(i) * qm.X(i + 1) + qm.Y(i) * qm.Y(i + 1))
        layer += j_z * qm.Z(i) * qm.Z(i + 1)
    return layer


layers = (bond_layer(0), bond_layer(1))
hamiltonian = layers[0] + layers[1]

# %% [markdown]
# We use $|0\rangle$ for spin up and $|1\rangle$ for spin down along the $z$ axis. In a Néel state, the spins alternate between up and down along the chain. For our reference state, we choose the Néel state with spin up at site 0, $|01010101\rangle$ in site order.
#
# This chain is small enough to diagonalize in the full computational basis.

# %%
all_configs = tuple(itertools.product((0, 1), repeat=n_spins))
full_matrix = qm.linalg.subspace_hamiltonian(all_configs, hamiltonian)
assert full_matrix.shape == (2**n_spins, 2**n_spins)

full_energies, full_states = np.linalg.eigh(full_matrix)
exact_energy = full_energies[0]
ground_state = full_states[:, 0]
print(f"Exact ground-state energy: {exact_energy:.8f}")

# %% [markdown]
# We use this energy as a benchmark for the SKQD estimate.

# %% [markdown]
# (skqd-algorithm)=
# ## Algorithm
#
# Each distinct bitstring we observe selects one row and the corresponding column of the Hamiltonian matrix.
#
# **1. Evolve the reference state.** Choose a time step $\Delta t$ and a number of time points $d$. Starting from the Néel state $|\psi_0\rangle$, prepare the following states in units where $\hbar=1$:
#
# $$
# |\psi_k\rangle=e^{-iHk\Delta t}|\psi_0\rangle,\qquad k=0,\ldots,d-1.
# $$
#
# **2. Collect configurations.** At each of the $d$ times, measure $M$ independently prepared copies of the state in the computational basis. Let $S$ be the set of distinct bitstrings from all $dM$ shots. Each bitstring contributes one basis state, so $|S|\le dM$.
#
# **3. Diagonalize the projected Hamiltonian.** For bitstrings $x,y\in S$, compute the matrix elements
#
# $$
# (H_S)_{xy}=\langle x|H|y\rangle.
# $$
#
# Let $E_S$ be the lowest eigenvalue of $H_S$ and $E_0$ the ground-state energy of $H$. With exact matrix elements, the [Rayleigh–Ritz principle](https://doi.org/10.1137/1.9781611970739) gives $E_S\ge E_0$. Adding bitstrings to $S$ can only lower $E_S$ or leave it unchanged.

# %% [markdown]
# ### What determines the energy error?
#
# Recall the bitstrings $x_1,\ldots,x_L$ with the largest ground-state weights. Let $\alpha_L=\sum_{j=1}^{L}|\langle x_j|g\rangle|^2$ denote their total weight. If $S$ contains all $L$ of them, [Theorem 1 of Yu et al.](https://arxiv.org/pdf/2501.09702v3#page=3) and the Rayleigh–Ritz principle give
#
# $$
# 0\le E_S-E_0\le \sqrt{8}\,\|H\|\sqrt{1-\sqrt{\alpha_L}}.
# $$
#
# Here $\|H\|$ is the largest absolute eigenvalue of $H$. For fixed $H$, the bound approaches zero as $\alpha_L$ approaches one.

# %% [markdown]
# ### How many shots suffice?
#
# Suppose each of these $L$ bitstrings has probability at least $p_*>0$ at some sampled time. That time may differ for each bitstring. For a failure tolerance $0<\eta<1$, [Eq. (S44) of Yu et al.](https://arxiv.org/pdf/2501.09702v3#page=18) implies that we observe all $L$ with probability at least $1-\eta$ if
#
# $$
# M\ge \frac{\ln(L/\eta)}{p_*}.
# $$
#
# More shots reduce the risk of missing a bitstring. The energy bound for a fixed $L$ stays the same.
#
# **When is the shot count polynomial?** Let $E_0 \le E_1 \le \cdots \le E_{N-1}$ be the eigenvalues of $H$, counted with multiplicity. For this sampling argument, we assume that the ground state is nondegenerate, so $E_0 < E_1$. The spectral gap is $\Delta E_1 = E_1 - E_0$, and the spectral width is $\Delta E_{N-1} = E_{N-1} - E_0$.
#
# For fixed accuracy and confidence, consider a family of $n$-qubit systems with the following properties.
#
# - The energy bound meets the target accuracy for some $L$ that grows at most polynomially in $n$.
# - The spectral gap divided by the spectral width, the squared overlap between the reference and ground states, and the smallest of the $L$ weights are each at least inverse polynomial in $n$.
#
# For exact time evolution with $\Delta t$ equal to $\pi$ divided by the spectral width, [Yu et al.’s analysis](https://arxiv.org/pdf/2501.09702v3#page=3) then lets us choose $d$ so that both $d$ and $1/p_*$ grow at most polynomially in $n$. The sufficient shot count $dM$ is then also polynomial in $n$.
#
# Our circuits approximate time evolution. In the [Result](#skqd-result) section, we check directly whether we sampled all $L$ bitstrings.

# %% [markdown]
# ## Implementation
#
# ### Prepare and evolve the Néel state
#
# We apply an X gate to each odd-numbered qubit, counting from zero. We then repeat the same approximate time step $k$ times. Each [second-order Suzuki–Trotter step](hamiltonian_simulation.ipynb) evolves the even bonds for half a step, the odd bonds for a full step, and the even bonds for another half step.

# %%
step = suzuki_trotter(term_count=2, order=2, steps=1)


@qm.qkernel
def sample_chain(
    width: qm.Const[qm.Int],
    k: qm.Const[qm.Int],
    terms: qm.Const[qm.Vector[qm.Observable, 2]],
    dt: qm.Param[qm.Real],
) -> qm.Shot[qm.Bits[width]]:  # noqa: F821
    state = qm.qubits(width)
    for i in range(width // 2):
        state = qm.x(state, target=2 * i + 1)
    for _ in range(k):
        state = step(state, terms, dt)
    return qm.measure(state)


def chain_program(k):
    return qm.specialize(sample_chain, width=n_spins, k=k, terms=layers)


# %% [markdown]
# ### Sample at successive times
#
# We use Qamomile’s reference simulator with $\Delta t=0.2$ and 256 shots at each of eight time points. The keys of each counts dictionary are bit tuples in qubit order. At time zero, every shot should give `01010101`.

# %%
dt = 0.2
num_times = 2 if docs_test_mode else 8
shots = 1 if docs_test_mode else 256
engine = qm.Reference()
counts_by_time = []

for k in range(num_times):
    artifact = qm.compile(chain_program(k), to=engine)
    record = qm.run(
        artifact, on=engine, parameters={"dt": dt}, shots=shots, seed=42 + k
    )
    counts = record.result.counts
    assert sum(counts.values()) == shots
    counts_by_time.append(counts)

reference_bits = tuple(i % 2 for i in range(n_spins))
assert counts_by_time[0] == {reference_bits: shots}

# %% [markdown]
# ### Diagonalize the sampled subspace
#
# We keep a running set of configurations. After each time point, we pass the accumulated bitstrings and the original Hamiltonian to `qm.linalg.solve_subspace`. The first eigenvalue it returns is the lowest energy in that subspace.

# %%
selected = set()
dimensions = []
energies = []

for counts in counts_by_time:
    selected.update(counts)
    eigenvalues, _ = qm.linalg.solve_subspace(sorted(selected), hamiltonian)
    dimensions.append(len(selected))
    energies.append(eigenvalues[0])

# %% [markdown]
# (skqd-result)=
# ## Result
#
# Each row uses all measurements up to and including that time point. The energy error $E_S-E_0$ is the difference between the estimate and the exact ground-state energy. We report the relative error $|E_S-E_0|/|E_0|$ as a percentage.

# %%
time_points = np.arange(1, num_times + 1)
errors = np.array(energies) - exact_energy
relative_errors = np.abs(errors) / abs(exact_energy)

assert dimensions[0] == 1
assert np.all(np.diff(dimensions) >= 0)
assert np.all(errors >= -1e-10)
assert np.all(np.diff(energies) <= 1e-10)
if not docs_test_mode:
    assert errors[-1] < errors[1] < errors[0]
    assert errors[-1] < 0.05
    assert relative_errors[3] >= 0.01 > relative_errors[4]
    assert np.isclose(relative_errors[-1], 0.00575, atol=5e-6, rtol=0)

print(
    "Time points  Total shots  Basis size  Energy estimate  Energy error  Relative error"
)
for d, size, energy, error, relative in zip(
    time_points, dimensions, energies, errors, relative_errors
):
    print(
        f"{d:11d}  {d * shots:11d}  {size:10d}  {energy:15.6f}  "
        f"{error:12.6f}  {relative:14.3%}"
    )

# %% [markdown]
# At time zero, all 256 shots return the same configuration. Adding the first nonzero time brings the basis size to 11 and reduces the energy error from about 0.85 to 0.18. With eight time points, we use 39 of the 256 possible configurations. The energy error falls to about 0.045, corresponding to a relative error of 0.575%.
#
# For this small chain, we can use the exact ground state $|g\rangle$ to check how much of its weight the sampled configurations capture.
#
# $$
# \text{Coverage}(S)=\sum_{x\in S}|\langle x|g\rangle|^2.
# $$

# %%
coverage = sum(
    abs(amplitude) ** 2
    for bits, amplitude in zip(all_configs, ground_state)
    if bits in selected
)
assert 0 <= coverage <= 1 + 1e-12
if not docs_test_mode:
    assert np.isclose(coverage, 0.9823, atol=5e-5, rtol=0)
print(f"Ground-state coverage ({len(selected)} configurations): {coverage:.2%}")

# %% [markdown]
# We compute the energy error bound from the [Algorithm](#skqd-algorithm) section. We select bitstrings in decreasing order of their weights in the exact ground state until the total reaches at least 90%, including all ties at the cutoff.

# %%
weights = np.abs(ground_state) ** 2
ranked = np.sort(weights)[::-1]
cutoff = ranked[np.searchsorted(np.cumsum(ranked), 0.90)]
tied = np.isclose(weights, cutoff, atol=1e-12, rtol=0)
leading = np.flatnonzero((weights > cutoff) | tied)

alpha_L = weights[leading].sum()
h_norm = np.max(np.abs(full_energies))
bound = np.sqrt(8) * h_norm * np.sqrt(1 - np.sqrt(alpha_L))

assert len(leading) == 12
assert np.isclose(alpha_L, 0.9319, atol=5e-5, rtol=0)
assert np.isclose(bound, 4.136, atol=5e-4, rtol=0)
print(f"L = {len(leading)}, alpha_L = {alpha_L:.2%}")
print(f"Energy error bound: {bound:.3f}")

# %% [markdown]
# The 12 leading bitstrings account for 93.19% of the ground-state weight. If we observe all 12, the energy error is guaranteed to be at most 4.136.
#
# Let's check when we first observed all 12 bitstrings and compare the measured energy error with the bound from that point onward.

# %%
missing = {all_configs[j] for j in leading}
compared = []

for d, (counts, error) in enumerate(zip(counts_by_time, errors), start=1):
    missing.difference_update(counts)
    if not missing:
        assert error <= bound + 1e-10
        compared.append(d)
        print(f"d = {d} | Bound: {bound:.3f} | Error: {error:.6f}")

if not docs_test_mode:
    assert compared == [7, 8]
if missing:
    print("Some leading configurations are missing.")

# %% [markdown]
# Let's compare the energy error with the theoretical upper bound as we include more time points $d$. The vertical axis uses a logarithmic scale.

# %%
fig, ax = plt.subplots(figsize=(8.8, 4.6), layout="constrained")
ax.semilogy(
    time_points,
    errors,
    "o-",
    color="#0072b2",
    linewidth=2,
    label="Absolute energy error",
)
if compared:
    ax.axvspan(compared[0], num_times + 0.3, color="#fff3e5", zorder=0)
    ax.axvline(compared[0], color="#a94706", linestyle=":", zorder=1)
    ax.plot(
        compared,
        [bound] * len(compared),
        "o--",
        color="#a94706",
        linewidth=2,
        label=f"Theoretical upper bound ({bound:.3f})",
    )

ax.set(
    xticks=time_points,
    xlim=(0.7, num_times + 0.3),
    xlabel=r"Number of time points, $d$",
    ylabel=r"Absolute energy error, $E_S-E_0$",
)
ax.margins(y=0.12)
ticks = [0.03, 0.05, 0.1, 0.2, 0.5, 1, 2, 5]
ax.set_yticks(ticks, labels=[str(tick) for tick in ticks])
ax.minorticks_off()
ax.grid(axis="y", color="#dee6eb")
ax.spines[:].set_visible(False)
ax.tick_params(length=0, pad=7)
ax.legend(loc="upper left", ncols=2, fontsize=11, frameon=False, borderaxespad=2.2)
plt.show()

# %% [markdown]
# The solid blue line shows the absolute energy error. The dashed orange line shows the theoretical upper bound (4.136). We first observed all 12 leading bitstrings at $d=7$. The orange shading marks the range where the bound applies.
#
# We use 1% relative error as an empirical benchmark for this example. The orange region shows where the absolute error bound of 4.136 applies. Dividing by $|E_0|$ gives a relative error bound of about 52.67%, so observing all 12 leading bitstrings does not guarantee a relative error below 1%.
#
# Diagonalizing the Hamiltonian using only those 12 bitstrings gives a relative error of 4.03%. At $d=5$, the 31 sampled bitstrings included only 11 of the 12, yet the relative error was already 0.931%.
#
# :::{note}
# Even after we observe all $L$ leading bitstrings, the theoretical error bound may still be too loose to guarantee the target accuracy. The accuracy depends on the Hamiltonian, the reference state, and the bitstrings we observe.
# :::
#
# Each additional time point also adds 256 shots. This comparison does not isolate the effect of using more time points at a fixed shot budget.

# %% [markdown]
# ## Summary
#
# In this notebook, we implemented SKQD with Qamomile and estimated the ground-state energy of an eight-spin XXZ chain.
#
# - SKQD combines ideas from SQD and KQD. We evolve a reference state to different times and use the measured bitstrings to construct a subspace. We then diagonalize the Hamiltonian in that subspace on a classical computer.
# - For exact time evolution, [Yu et al.](https://arxiv.org/pdf/2501.09702v3#page=3) give conditions under which we can sample all $L$ leading bitstrings with high probability. These include a nondegenerate ground state with most of its weight on a few configurations and sufficient overlap with the reference state. Since our circuits approximate time evolution, we checked directly that we had observed all 12 leading bitstrings and could apply the energy error bound.
# - The accuracy depends on which configurations we sample. In this example, the 39 configurations we sampled out of 256 accounted for 98.23% of the ground-state weight. The absolute error in our energy estimate was about 0.045.
# - In Qamomile, `suzuki_trotter` approximates time evolution and `qm.linalg.solve_subspace` diagonalizes the Hamiltonian in the subspace spanned by the observed configurations.
