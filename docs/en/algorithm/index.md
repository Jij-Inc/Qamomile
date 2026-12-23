---
slug: algorithm
---

# Algorithms

Each page explains one quantum algorithm or one application of it: what it does, when it is useful, how accurate it is, and how to implement it with Qamomile. The pages assume that you have read the [Tutorials](../tutorial/index.md) and know the basics of the application domain, such as what an objective value is in optimization. Most derivations and detailed theory are left to the cited literature. Results are shown as examples of running the implementation.

::::{grid} 1 1 1 1

:::{card}
:header: **Grover Adaptive Search**
:link: grover_adaptive_search
Minimize a binary portfolio objective with `BinaryModel`, a Grover oracle, and a classical threshold-update loop.
:::

:::{card}
:header: **Hamiltonian Simulation**
:link: hamiltonian_simulation
Simulate Rabi oscillations with a Suzuki product formula and compare the result with the analytic solution.
:::

:::{card}
:header: **qDRIFT: Randomized Time Evolution**
:link: qdrift.ipynb
Simulate Rabi oscillations with qDRIFT, choose steps from a target error, and compare measurements with ideal evolution as the step and circuit counts change. Compare the distance between the circuit-averaged measurement distribution and the ideal distribution with the original paper's bound.
:::

:::{card}
:header: **Hybrid Quantum Neural Network**
:link: hybrid_qnn
Combine a quantum circuit with PyTorch and train it using parameter-shift gradients.
:::

:::{card}
:header: **Möttönen Amplitude Encoding**
:link: mottonen_amplitude_encoding
Prepare a quantum state from classical amplitudes and verify its measurement probabilities.
:::

:::{card}
:header: **Quantum Fourier Transform (QFT)**
:link: qft.ipynb
Implement QFT from scratch and with the built-in `qft`, then compare their frequency estimates and examine the required gate count.
:::

:::{card}
:header: **Option Pricing with Quantum Amplitude Estimation**
:link: option_pricing
Encode an asset distribution and payoff, estimate the expected payoff, and calculate a discounted option price.
:::

:::{card}
:header: **Multidimensional Quantum Fourier Transform**
:link: multidimensional_qft
Apply a reusable QFT to each logical axis of a quantum register.
:::

:::{card}
:header: **Pauli Correlation Encoding**
:link: pce_maxcut
Encode a 20-variable MaxCut problem with three qubits and recover a partition from estimated Pauli correlations.
:::

:::{card}
:header: **Portfolio Optimization with Pauli Correlation Encoding**
:link: portfolio_pce
Recursively partition a correlation graph of 30 assets with PCE, select one asset per cluster, and compare the portfolio with an equal-weight baseline.
:::

:::{card}
:header: **QAOA for Constrained Graph Partitioning**
:link: qaoa_graph_partition
Formulate a constrained problem with JijModeling and OMMX, run QAOA, and check feasibility and objective values.
:::

:::{card}
:header: **QAOA for MaxCut**
:link: qaoa_maxcut
This example implements the Quantum Approximate Optimization Algorithm (QAOA) with Qamomile. It presents two approaches to MaxCut: building the circuit from scratch and using the built-in `qaoa_state`.
:::

:::{card}
:header: **QSVT Eigenstate Filtering for Graph Partitioning**
:link: qsvt_eigenstate_filter_graph_partitioning
Build a real-polynomial eigenstate filter, estimate its success probability, and recover a balanced graph partition.
:::

:::{card}
:header: **Quantum-Enhanced Markov Chain Monte Carlo**
:link: qe_mcmc
This example implements Quantum-enhanced MCMC (QeMCMC) with Qamomile. It runs QeMCMC to sample from the Boltzmann distribution of an Ising model and compares the results with classical MCMC.
:::

:::{card}
:header: **Quantum-enhanced Markov chain Monte Carlo for combinatorial optimization**
:link: qemcmc_for_optimization.ipynb
Apply QeMCMC to solve combinatorial optimization problems.
:::

:::{card}
:header: **Quantum Selected Configuration Interaction**
:link: qsci
Sample trial states, construct their subspace Hamiltonian, and solve for a variational energy.
:::

:::{card}
:header: **Sample-based Krylov Quantum Diagonalization**
:link: skqd.ipynb
Estimate the ground-state energy of an eight-spin XXZ chain by sampling time-evolved states and diagonalizing the Hamiltonian in the sampled basis.
:::

:::{card}
:header: **Quantum Singular Value Transformation (QSVT)**
:link: qsvt.ipynb
Block encode a non-Hermitian matrix, apply a degree-two singular-value polynomial, verify the projected matrix, and estimate logical resources.
:::

:::{card}
:header: **Repetition Codes**
:link: repetition_code.ipynb
Implement a three-qubit repetition code and see how to correct a bit flip and a phase flip in separate examples.
:::

:::{card}
:header: **Nine-Qubit Shor Code**
:link: shor_code.ipynb
Combine bit-flip and phase-flip encoding in the nine-qubit Shor code, and use the syndrome to correct a single-qubit Pauli error.
:::

:::{card}
:header: **Quantum Phase Estimation (QPE)**
:link: qpe
Implement quantum phase estimation from individual operations and with `phase_estimation` from `qamomile.stdlib`, then compare precision and logical gate counts.
:::

:::{card}
:header: **Quantum Kernel Classification**
:link: quantum_kernel_classification
Estimate a quantum overlap kernel and use it with a support-vector classifier.
:::

:::{card}
:header: **Stabilizers and the Steane Code**
:link: steane_code
Construct the Steane code and use its syndrome to correct a Pauli error.
:::

:::{card}
:header: **VQE for the Hydrogen Molecule: Energy Estimation and Variational Optimization**
:link: vqe_for_hydrogen
Build a four-qubit molecular Hamiltonian, estimate energies with `Estimator`, and optimize a trial state across H–H distances.
:::

:::{card}
:header: **ADAPT-VQE**
:link: adapt_vqe
Improved version of VQE that constructs the ansatz by adaptively adding operators.
:::

:::{card}
:header: **Warm-Starting QAOA**
:link: warm_starting_qaoa.ipynb
Prepare a relaxation-informed initial state and a matching mixer so QAOA can reach lower energies.
:::

::::
