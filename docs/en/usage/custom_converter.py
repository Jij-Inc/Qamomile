# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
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
# tags: [usage, optimization]
# ---
#
# # Writing Your Own Converter
#
# Qamomile's optimization methods, such as `QAOAConverter`, are provided as subclasses of `Converter`. `Converter` sets the minimum rules that an optimization method must follow. This notebook shows how to write your own subclass of `Converter`. As the example, we implement recursive QAOA (RQAOA) and solve a MaxCut problem.

# %%
# Install the latest Qamomile through pip!
# # !pip install qamomile jijmodeling

# %%
# ruff: noqa: F821 -- dimensions are Qamomile dependent shape binders.

from __future__ import annotations

import itertools
import math
import os
from collections.abc import Mapping

import jijmodeling as jm
import ommx.v1
from scipy.optimize import minimize

import qamomile as qm
from qamomile.optimization import (
    BinaryModel,
    Converter,
    DecodedSample,
    DecodedSamples,
    VarType,
)
from qamomile.optimization.converter import (
    Problem,
    decision_bits,
    verify_unconstrained,
)
from qamomile.stdlib import qaoa_state

docs_test_mode = os.environ.get("QAMOMILE_DOCS_TEST") == "1"

# %% [markdown]
# (custom-converter-provides)=
# ## What a Converter Provides
#
# Every converter has two main responsibilities. It turns a problem into a quantum program (encoding), and it turns the output of that program back into a solution of the same problem (decoding). Each converter, such as `QAOAConverter`, also holds the operations and properties that its method uses. Running the program is not a responsibility of the converter, and neither is the classical loop that a run may need.
#
# As the base class, `Converter` does the following.
#
# - It accepts a `BinaryModel` or an `ommx.v1.Instance` as the problem and calls the `verify` method of the subclass with it.
# - It stores the cost as a `BinaryModel` in `self.model` (see [How to use `BinaryModel`](binary_model.ipynb)).
# - Its `decode` method calls the `_decode_model` of the subclass, which does the decoding specific to that subclass, and returns the result in the form that matches the problem (`BinaryModel` or `ommx.v1.Instance`).
#    - For a `BinaryModel`, it returns the values with their energy in that model as `DecodedSamples`. For an OMMX instance, it evaluates the values on that instance and returns an `ommx.v1.SampleSet`.
#
# `Converter` also declares the following three abstract methods. They leave the encoding and decoding of each method to the subclass.
#
# | Method | What you write |
# | --- | --- |
# | `verify(problem)` | Reject a problem that the method cannot handle. |
# | `program(...)` | Build the quantum program from `self.model`. |
# | `_decode_model(data)` | Turn the method's output into values for the variables of `self.model` and return them as `DecodedSamples`. |
#
# When you inherit from `Converter`, you give it two type arguments, written as `Converter[Data, Result]`. Type checkers and editors use the type arguments. They do not change what the code does when it runs.
#
# | Type argument | Meaning |
# | --- | --- |
# | `Data` | What the user passes to `decode` and `_decode_model` receives. It is the output of the method, such as a measurement record or a vector of expectation values. |
# | `Result` | What `_decode_model` returns. Use `DecodedSamples`. It holds assignments of the variables of `self.model`, each with its energy and its occurrence count. A method that finds a single assignment returns that assignment with an occurrence count of 1. |

# %% [markdown]
# ## The Problem
#
# MaxCut splits the vertices of a graph into two groups so that as many edges as possible connect the two groups. The binary variable $x_v$ says which group vertex $v$ belongs to.
#
# We write the problem with [JijModeling](https://jij-inc-jijmodeling-tutorials-en.readthedocs-hosted.com/en/latest/introduction.html) {cite:p}`jijmodeling-en`. The number of vertices and the edge list are placeholders, so the formulation does not depend on one graph. As shown below, giving instance data to a problem formulated with JijModeling produces an [OMMX](https://jij-inc.github.io/ommx/en/introduction.html) instance {cite:p}`ommx-en`.

# %%
maxcut = jm.Problem("MaxCut", sense=jm.ProblemSense.MAXIMIZE)


@maxcut.update
def _(problem: jm.DecoratedProblem):
    # Graph data. `eval` fills it in later.
    num_vertices = problem.Dim()
    # Edge list, one row [u, v] per edge
    edges = problem.Natural(ndim=2)

    # x[v] is the group of vertex v.
    x = problem.BinaryVar(shape=(num_vertices,))

    # One term per edge. It is 1 when the edge is cut.
    problem += (
        edges.rows()
        .map(lambda edge: x[edge[0]] + x[edge[1]] - 2 * x[edge[0]] * x[edge[1]])
        .sum()
    )


maxcut

# %% [markdown]
# We use a graph with 8 vertices and 12 edges. `eval` fills in the graph and returns an `ommx.v1.Instance`.

# %%
edges = [
    (0, 1),
    (0, 2),
    (1, 2),
    (1, 3),
    (2, 4),
    (3, 4),
    (3, 5),
    (4, 5),
    (4, 6),
    (5, 6),
    (5, 7),
    (6, 7),
]
num_vertices = 8

instance = maxcut.eval({"num_vertices": num_vertices, "edges": edges})

assert isinstance(instance, ommx.v1.Instance)
for variable in instance.decision_variables:
    assert variable.subscripts == [variable.id]

# %% [markdown]
# This graph has only 8 vertices, so we can try all $2^8 = 256$ assignments. We find the largest cut by brute force here, to compare it with the result of RQAOA later.

# %%
exact_cut = max(
    instance.evaluate(dict(enumerate(bits))).objective
    for bits in itertools.product((0, 1), repeat=num_vertices)
)
print("largest cut:", exact_cut)
assert exact_cut == 9

# %% [markdown]
# ## Recursive QAOA
#
# RQAOA {cite:p}`10.1103/PhysRevLett.125.260505` removes one variable from the problem in each round. We write the cost with spin variables $z_i \in \{+1, -1\}$. One round has three steps.
#
# 1. Run QAOA on the current spin model and measure it.
# 2. For each term of the model, average the product of its spins over the shots. This average is the correlation of the term. Pick the term whose correlation has the largest absolute value.
# 3. Assume that the product of that term always equals the sign of its correlation, and rebuild the model. For a term $z_i z_j$, for example, this gives $z_i = \pm z_j$. We call this equation a relation. Replacing $z_i$ in the model leaves one variable fewer.
#
# Repeating the rounds makes the model smaller. We continue until the current model is small enough to solve classically by trying every assignment. Applying the recorded relations in reverse order to that solution then gives a value for every original variable.
#
# :::{note}
# RQAOA does not always find the best solution. The relations are estimated from a finite number of shots, and a relation that is wrong cannot be undone in a later round.
# :::
#
# :::{note}
# For ordinary QAOA with Qamomile, see pages such as [QAOA for MaxCut](../algorithm/qaoa_maxcut.ipynb).
# :::
#
# The table shows what each item of the section [What a Converter Provides](#custom-converter-provides) becomes in the RQAOA converter.
#
# | Item | In RQAOA |
# | --- | --- |
# | `verify(problem)` | Rejects a problem that still has constraints. |
# | `program(...)` | Builds the QAOA program for the current spin model. |
# | `_decode_model(data)` | Computes the value of every variable from the remaining ones, using the recorded relations, and returns that one assignment as `DecodedSamples`. |
# | `Data` | The spins of the remaining variables. It maps a variable ID to a spin, so its type is `Mapping[int, int]`. |
# | `Result` | `DecodedSamples` with one assignment that gives a value to every variable. RQAOA finds a single assignment, so its occurrence count is 1. |
# | Operations and properties specific to the method | A method that chooses a term and removes one variable, the recorded relations, and the current spin model. |
#
# Searching for angles, repeating the rounds, and solving the small model are not responsibilities of a converter, so the class has no methods or properties for them.

# %% [markdown]
# ## The `RQAOAConverter` Class
#
# Here we implement the `RQAOAConverter` class. We define the following `Relation` type for the relation of step 3 in the previous section. For example, `(i, (j,), -1)` means $z_i = -z_j$. In general, `(i, rest, sign)` means that $z_i$ equals `sign` times the product of the spins in `rest`.

# %%
Relation = tuple[int, tuple[int, ...], int]

# %% [markdown]
# The quantum part of one round is ordinary QAOA. We first define the qkernel `qaoa_sample` that `RQAOAConverter` uses. `qaoa_state` from the standard library prepares the QAOA state for a cost Hamiltonian, and `qaoa_sample` measures every qubit. The two angle vectors stay as parameters, so they can be changed at each run.


# %%
@qm.qkernel
def qaoa_sample(
    width: qm.Const[qm.Int],
    layers: qm.Const[qm.Int],
    hamiltonian: qm.Const[qm.Observable],
    gammas: qm.Param[qm.Vector[qm.Real, layers]],
    betas: qm.Param[qm.Vector[qm.Real, layers]],
) -> qm.Shot[qm.Bits[width]]:
    """Measure the QAOA state of a cost Hamiltonian."""
    return qm.measure(qaoa_state(width, layers, hamiltonian, gammas, betas))


# %% [markdown]
# We define the `RQAOAConverter` class with the `qaoa_sample` qkernel. `RQAOAConverter` keeps the relations found in the rounds so far and the spin model that remains after applying them. The `update_model` method updates both. A program built before `update_model` belongs to the model before the update, so `program` is called in every round. Each method says what it does in a one-line docstring. `_substitute`, `_correlation`, and `update_model` are the methods specific to RQAOA.


# %%
class RQAOAConverter(Converter[Mapping[int, int], DecodedSamples]):
    """Remove one variable per round and decode the remaining spins."""

    def __init__(self, problem: Problem) -> None:
        """Start from the spin model of the problem with no variable removed."""
        super().__init__(problem)
        self._relations: list[Relation] = []
        self._reduced_model = self.model.to_ising()

    @staticmethod
    def _substitute(model: BinaryModel, relation: Relation) -> BinaryModel:
        """Return the spin model with one variable replaced by a relation."""
        removed, rest, sign = relation
        terms: dict[tuple[int, ...], float] = {}
        constant = model.constant
        for variables, coefficient in model.coefficients.items():
            if removed in variables:
                # A spin squared is 1, so a variable that appears twice cancels.
                variables = tuple(sorted(set(variables) ^ {removed} ^ set(rest)))
                coefficient *= sign
            if variables:
                terms[variables] = terms.get(variables, 0.0) + coefficient
            else:
                constant += coefficient
        return BinaryModel.from_ising(
            {key: value for key, value in terms.items() if value != 0.0},
            constant,
            variables=[v for v in model.variables if v != removed],
        )

    def verify(self, problem: Problem) -> None:
        """Reject a problem that still has constraints."""
        verify_unconstrained(problem)

    @property
    def relations(self) -> tuple[Relation, ...]:
        """Return the relations in the order they were found."""
        return tuple(self._relations)

    @property
    def reduced_model(self) -> BinaryModel:
        """Return the spin model that remains after the relations."""
        return self._reduced_model

    def program(self, *, layers: int = 1) -> qm.Program:
        """Build the QAOA program for the current model."""
        model = self.reduced_model
        return qm.specialize(
            qaoa_sample,
            width=model.num_variables,
            layers=layers,
            hamiltonian=model.hamiltonian,
        )

    @staticmethod
    def _correlation(samples, variables: tuple[int, ...]) -> float:
        """Average the product of the given spins over all shots."""
        total = sum(
            math.prod(row.values[v] for v in variables) * row.occurrences
            for row in samples.samples
        )
        return total / samples.total_occurrences

    def update_model(self, record: qm.RunRecord) -> Relation:
        """Remove one variable of the most correlated term and return its relation."""
        model = self.reduced_model
        samples = model.decode(decision_bits(record, model.num_variables))
        term = max(model.coefficients, key=lambda t: abs(self._correlation(samples, t)))
        sign = 1 if self._correlation(samples, term) >= 0 else -1
        relation = (term[0], term[1:], sign)
        self._relations.append(relation)
        self._reduced_model = self._substitute(model, relation)
        return relation

    def _decode_model(self, data: Mapping[int, int]) -> DecodedSamples:
        """Compute every variable from the spins of the remaining ones."""
        spins = dict(data)
        # Apply the relations from the last one to the first.
        for removed, rest, sign in reversed(self.relations):
            spins[removed] = sign * math.prod(spins[v] for v in rest)
        if self.model.vartype is VarType.BINARY:
            values = {v: (1 - spins[v]) // 2 for v in self.model.variables}
        else:
            values = {v: spins[v] for v in self.model.variables}
        # One assignment with its energy in `self.model`, counted once.
        sample = DecodedSample(tuple(values.items()), self.model.energy(values), 1)
        return DecodedSamples(self.model.vartype, (sample,))


# %% [markdown]
# The diagram shows how the methods of `RQAOAConverter` are used in one run of RQAOA. Rectangles are methods of the converter, rounded boxes are code that you write yourself, and the diamond is a branch.
#
# ```mermaid
# flowchart TD
#     create["RQAOAConverter(problem)"]
#     program["program()<br>QAOA program for the current model"]
#     search(["Search for angles and measure"])
#     update["update_model(record)<br>removes one variable from the current model"]
#     small{"Is the current model<br>small enough?"}
#     solve(["Solve the current model exactly"])
#     decode["decode(spins)<br>solution of the original problem"]
#     create --> program --> search --> update --> small
#     small -- No --> program
#     small -- Yes --> solve --> decode
# ```

# %% [markdown]
# ## One Round
#
# From here on, we go through the workflow of using this `RQAOAConverter`. This section covers one round. First, we create an `RQAOAConverter` from the OMMX instance. No variable has been removed yet, so the current model has all 8 variables.

# %%
converter = RQAOAConverter(instance)
print("variables:", converter.reduced_model.variables)
assert converter.reduced_model.num_variables == num_vertices

# %% [markdown]
# A converter is not responsible for running programs or for classical loops, so we write the classical processing ourselves, such as the search for angles. The search has the following three settings, which we define first.

# %%
# Shots for one energy estimate
search_shots = 16 if docs_test_mode else 256
# Shots for measuring correlations
correlation_shots = 32 if docs_test_mode else 1024
# Energy estimates in one angle search
max_energy_evaluations = 4 if docs_test_mode else 30

# %% [markdown]
# We define `tune_and_sample`, a function that tunes the QAOA parameters. It compiles the program once and estimates the energy of the current model from measurements. It lets `scipy.optimize.minimize` adjust the two angles $\gamma$ and $\beta$, then runs the quantum program once more at the tuned angles and returns the measurements.


# %%
def tune_and_sample(converter: RQAOAConverter, seed: int) -> qm.RunRecord:
    endpoint = qm.Reference()
    compiled = qm.compile(converter.program(layers=1), to=endpoint.target)

    def run(angles, shots):
        parameters = {"gammas": (angles[0],), "betas": (angles[1],)}
        return qm.run(
            compiled, on=endpoint, shots=shots, seed=seed, parameters=parameters
        )

    def energy(angles):
        result = run(angles, search_shots).result
        samples = converter.reduced_model.decode(result)
        return samples.mean_energy

    best = minimize(
        energy, [0.4, 0.4], method="COBYLA", options={"maxiter": max_energy_evaluations}
    )
    return run(best.x, correlation_shots)


# %% [markdown]
# For one round, we run the search and pass the final record to `update_model`. The converter then holds one relation, and the current model has one variable fewer.

# %%
record = tune_and_sample(converter, seed=7)
relation = converter.update_model(record)

print("relation:", relation)
print("variables:", converter.reduced_model.variables)
assert converter.relations == (relation,)
assert converter.reduced_model.num_variables == num_vertices - 1
if not docs_test_mode:
    assert relation == (6, (7,), -1)

# %% [markdown]
# The relation `(6, (7,), -1)` reads $z_6 = -z_7$. The signs differ, so vertices 6 and 7 go to different groups. Variable 6 is no longer in the current model, so the next round runs on 7 qubits.

# %% [markdown]
# ## The Recursion Loop
#
# We now run the remaining rounds. Here we stop when 3 variables remain.

# %%
cutoff = 3

while converter.reduced_model.num_variables > cutoff:
    record = tune_and_sample(converter, seed=7 + len(converter.relations))
    converter.update_model(record)

for relation in converter.relations:
    print("relation:", relation)

# %% [markdown]
# Each line of the output is the relation found in one round. We started with 8 variables, so the 5 relations removed 5 variables, and the loop ended when 3 remained. The first line is the relation from the previous section.

# %%
reduced = converter.reduced_model
print("remaining variables:", reduced.variables)
print("remaining terms:", dict(reduced.coefficients))
assert len(converter.relations) + reduced.num_variables == num_vertices
if not docs_test_mode:
    assert reduced.num_variables == cutoff

# %% [markdown]
# ## Solve the Current Model and Decode
#
# The current model is now small enough. We try every assignment of its spins and find the one with the lowest energy.

# %%
best_spins = min(
    itertools.product((1, -1), repeat=reduced.num_variables), key=reduced.energy
)
remaining_spins = dict(zip(reduced.variables, best_spins))
print("remaining spins:", remaining_spins)

# %% [markdown]
# Finally, we pass the solution we found to the `decode` method to get a solution of the original problem, the one formulated with JijModeling. So far `RQAOAConverter` has worked with a model converted to spin variables. Note that `decode` is the method responsible for returning a solution of the original problem. The original problem was an OMMX instance, so `decode` returns an `ommx.v1.SampleSet` evaluated on that instance. `_decode_model` returned one assignment, so the only sample ID is 0, and `decoded.get(0)` gives its `ommx.v1.Solution`. The objective of that solution is the number of cut edges. With the settings of this notebook, RQAOA reaches the largest cut.

# %%
decoded = converter.decode(remaining_spins)
solution = decoded.get(0)
groups = {v: int(value) for v, value in sorted(solution.state.entries.items())}

print("type:", type(decoded).__name__)
print("sample IDs:", list(decoded.sample_ids))
print("groups:", groups)
print("cut by RQAOA:", solution.objective)
print("largest cut:", exact_cut)

assert isinstance(decoded, ommx.v1.SampleSet)
assert list(decoded.sample_ids) == [0]
assert set(groups) == set(range(num_vertices))
assert solution.objective == sum(groups[u] != groups[v] for u, v in edges)
assert solution.objective <= exact_cut

spins = {v: 1 - 2 * group for v, group in groups.items()}
for removed, rest, sign in converter.relations:
    assert spins[removed] == sign * math.prod(spins[v] for v in rest)

if not docs_test_mode:
    assert solution.objective == exact_cut

# %% [markdown]
# ## Summary
#
# In this notebook, we learned:
#
# - A converter turns a problem into a quantum program and turns the program's output back into a solution. A subclass implements `verify`, `program`, and `_decode_model`.
# - A converter also holds the operations and properties specific to its method. For RQAOA these are the recorded relations and the `update_model` method. Running the program and every classical loop stay in your own code.
# - The inherited `decode` evaluates the values on the OMMX instance and returns an OMMX `SampleSet`, without any extra code in the subclass.
