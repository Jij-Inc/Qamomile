---
slug: usage
---

# Usage

Each page covers one Qamomile feature in more depth than the [Tutorials](../tutorial/index.md): its options, constraints, common patterns, and points to watch. The pages assume that you have read the Tutorials, and the code on each page runs on its own. For quantum algorithms, see [Algorithms](../algorithm/index.md). For an exhaustive list of classes and functions, see the [API Reference](../api/index.md).

::::{grid} 1 1 1 1

:::{card}
:header: **How to use `BinaryModel`**
:link: binary_model
Build a model from polynomial coefficients, evaluate assignments, and map measurement results back to the original variable IDs.
:::

:::{card}
:header: **Writing Your Own Converter**
:link: custom_converter
Implement recursive QAOA as a `Converter` subclass, run it on an OMMX instance, and get an OMMX solution from the inherited `decode`.
:::

:::{card}
:header: **Working with Qubit Arrays**
:link: qubit_arrays
Apply gates to selected qubits, split arrays for separate processing, and combine arrays for the next operation.
:::

:::{card}
:header: **Resource Estimation in Detail**
:link: resource_estimation
Understand individual resource metrics, save and restore studies, and interpret physical estimates and their assumptions.
:::

::::
