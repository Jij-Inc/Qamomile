---
slug: tutorial
---

# Tutorials

These tutorials cover what you need to run common quantum computations with Qamomile, such as defining quantum kernels, estimating resources, and executing programs. Each page takes one topic far enough for you to use it for the first time. The pages assume that you can write Python and know the basics of quantum circuits, and they do not teach quantum computing itself. Start with the first chapter if you are new to Qamomile; later chapters link to the earlier ones they build on. [Usage](../usage/index.md) covers individual features in more depth.

::::{grid} 1 1 1 1

:::{card}
:header: **1. Your First Quantum Kernel**
:link: 01_your_first_quantum_kernel
Define and run a quantum function, then read its measurement counts.
:::

:::{card}
:header: **2. Parameters and Specialization**
:link: 02_parameterized_kernels
Choose circuit sizes with `Const` and reuse compiled programs with `Param`.
:::

:::{card}
:header: **3. Controlled Gates and Functions**
:link: 03_controlled_gates
Apply gates and reusable functions conditionally on quantum controls.
:::

:::{card}
:header: **4. Resource Estimation**
:link: 04_resource_estimation
Estimate qubits and gates before execution and compare resource models.
:::

:::{card}
:header: **5. Running Quantum Programs and Estimating Expectation Values**
:link: 05_execution_models
Read per-shot results, summarize sampling statistics, and estimate observable expectation values.
:::

:::{card}
:header: **6. Classical Control Flow**
:link: 06_classical_flow_patterns
Learn to use loops, branches, and measurement feedback in quantum programs.
:::

:::{card}
:header: **7. Reusing Quantum Kernels**
:link: 07_reuse_patterns
Prepare a GHZ state with reusable QKernels and pass kernels as arguments.
:::

:::{card}
:header: **8. Hermitian Operators**
:link: 08_hermitian_decomposition
Decompose a small Hermitian matrix into a sum of Pauli operators and simulate its time evolution.
:::

::::

Continue with [Algorithms](../algorithm/index.md) for worked applications.
