# Compose library algorithms

Inspect `qamomile.stdlib` for QFT/QPE, Grover, state preparation, block encoding,
QSVT, lookup, reversible arithmetic, and variational building blocks. Factories
produce ordinary typed components that are called inside qkernels.

Use `on_qubits(process, width=..., indices=(...))` to apply a closed unary
unitary helper to noncontiguous positions. Helper coordinate zero corresponds
to the first supplied index, including reverse-order selections. The lifted
kernel consumes and returns the whole register in its original order. Owned
splits and concatenations perform the selection without additional SWAP gates.

```python
from qamomile.stdlib import on_qubits

@qm.qkernel
def flip_pair(state: qm.Q[qm.Bits[2]]) -> qm.Q[qm.Bits[2]]:
    return qm.x(state)

flip_evens = on_qubits(flip_pair, width=4, indices=(0, 2))

@qm.qkernel
def noncontiguous_sample() -> qm.Shot[qm.Bits[4]]:
    return qm.measure(flip_evens(qm.qubits(4)))
```

This example produces `(1, 0, 1, 0)`. Use a nonempty tuple of unique in-range
indices and an ambient width from 1 through 128. Wrap additional fixed helper
arguments in a closed unary qkernel. The generated component supports ordinary
adjoint and control transformations; runtime-selected positions and borrowed
quantum slice assignment remain outside this API.

Use `approximate_qft(register, size, max_distance)` to omit controlled rotations
whose control-target distance exceeds a Const cutoff. The cutoff changes the
operator; values at least `size - 1` recover exact QFT, and nonpositive values
leave only Hadamards and reversal swaps. `qm.adjoint` gives the matching inverse:

```python
from qamomile.stdlib import approximate_qft

@qm.qkernel
def approximate_roundtrip() -> qm.Shot[qm.Bits[3]]:
    register = qm.prepare((1, 0, 1))
    register = approximate_qft(register, 3, 1)
    register = qm.adjoint(approximate_qft, register, 3, 1)
    return qm.measure(register)
```

For two-term second-order Suzuki evolution:

```python
from qamomile.stdlib import suzuki_trotter

evolve = suzuki_trotter(term_count=2, order=2, steps=4)

@qm.qkernel
def state(terms: qm.Const[qm.Vector[qm.Observable, 2]], time: qm.Param[qm.Real]) -> qm.Q[qm.Bits[2]]:
    register = qm.h(qm.qubits(2), target=0)
    return evolve(register, terms, time)
```

Use `qdrift(hamiltonian, steps=..., num_circuits=..., seed=...)` to construct
a tuple of independently sampled time-evolution kernels. `steps` is the number
of term draws inside each circuit; `num_circuits` is the number of kernels
returned, even when it is one. With the default `t=None`, each kernel accepts
`(state, time)` and returns the evolved state; time remains a runtime `Param`
on capable targets. Supplying a finite signed `t` captures that time, and each
returned kernel accepts only `(state)`.

For automatic step selection, supply `t` and a positive finite `epsilon`
instead of `steps`. The factory chooses a count using Campbell's full bound,
including its exponential factor. `epsilon` is an absolute diamond-distance
tolerance on evolution averaged over all circuit choices, not the error of one
circuit or finite-shot results. `epsilon` requires a fixed `t`, even if `steps`
is also supplied. With both `steps` and `epsilon`, the factory emits a
`UserWarning` and uses `steps`; `t` is still captured.

The factory does not check circuit size. A circuit grows with its step count
and with the distinct Pauli words it samples, and one that exceeds the
compiler's QCore package limits is rejected by the compiler when it is
specialized or compiled; reduce `steps` or increase `epsilon`.

```python
from qamomile.stdlib import qdrift

qdrift_evolutions = qdrift(
    qm.X(0) * qm.Y(1) * qm.Z(2),
    t=qm.pi / 2,
    epsilon=0.1,
    num_circuits=2,
    seed=42,
)

def qdrift_sampler(evolution: qm.QKernel) -> qm.QKernel:
    @qm.qkernel
    def sample() -> qm.Shot[qm.Bits[3]]:
        state = evolution(qm.qubits(3))
        return qm.measure(state)

    return sample

qdrift_samplers = tuple(qdrift_sampler(evolution) for evolution in qdrift_evolutions)
qdrift_results = tuple(
    qm.run(
        sample,
        on=qm.Reference(),
        shots=8,
        seed=7,
    ).result
    for sample in qdrift_samplers
)
```

Both results contain only `(1, 1, 0)`: a single Pauli term makes every sampled
circuit exact. For multiple terms, qDRIFT samples each nonidentity Pauli word
with probability proportional to its coefficient magnitude; its sign enters
the evolution angle. Independent draws may repeat terms or whole circuits.
Constant identity terms retain their exact global phase.

The factory's `seed` controls circuit construction, while `qm.run(..., seed=...)`
controls local measurement sampling. The default `seed=None` draws a fresh
ensemble on each factory call; pass an integer seed for reproducible construction.
Changing `shots` does not resample a
kernel's term sequence. A kernel created with `t=None` also reuses its sequence
when executed at another time; use another construction seed when independent
sequences are needed.
Use `qm.adjoint` for an exact inverse of a sampled circuit, since negating time
does not reverse the order of noncommuting factors. Treat the returned tuple
on the Python side as above, rather than passing it as a collection argument
to another qkernel. qDRIFT's usual approximation guarantee concerns the average
over circuit randomizations, not every individual kernel. This factory samples
individual Pauli words; fermionic grouping and the sample collection and
classical diagonalization of a complete SqDRIFT workflow remain separate.

Construct Hamiltonians/Pauli terms and dense decompositions on the host with
`qm.X`, `qm.Z`, or `qm.linalg.HermitianMatrix`. Library contracts check commuting
terms, normalization, particle sectors, and polynomial certificates where needed.

## Optimization programs and decoding

Construct a method-specific converter with a `BinaryModel` or an
`ommx.v1.Instance` from OMMX SDK 2. The constructor verifies the unmodified
problem. Prepare unsupported constraints explicitly in OMMX and choose the
penalty weights before constructing the converter. The caller chooses the
endpoint, parameters, shots and classical iterations.

`QAOAConverter`, `FQAOAConverter` and `GASConverter` produce measured programs.
Pass the full `RunRecord` to the same converter. A model returns a
`DecodedSamples` distribution; an OMMX input returns an `ommx.v1.SampleSet`
with observation counts represented by sample IDs. For a measured QAOA
program, use the shot-weighted mean energy to train angles. A zero-layer
QAOA program samples its uniform initial state with no angle arguments.

```python
from qamomile.optimization import BinaryModel, QAOAConverter

initial = QAOAConverter(BinaryModel.from_hubo({(4,): -1.0}))
initial_run = qm.run(initial.program(layers=0), on=qm.Reference(), shots=8, seed=7)
initial_samples = initial.decode(initial_run)
```

`FQAOAConverter` keeps the number of ones fixed. Set that number with
`particles`. For a `BinaryModel`, give each variable its `(site, orbital)` in
`layout`; the coordinates form a dense rectangular grid of at least two modes.
An OMMX instance supplies them as the two subscripts of each variable and can
keep equality constraints that fix the total number of ones to `particles`.
The program takes `hopping`, `gammas` and `betas` at run time.
`variable_order` lists the variable ID at each measured position.

```python
from qamomile.optimization import BinaryModel, FQAOAConverter

fermionic = FQAOAConverter(
    BinaryModel.from_hubo({(4,): 1.0, (9,): -1.0, (4, 9): 0.5}),
    particles=1,
    layout={4: (0, 0), 9: (1, 0)},
)
fqaoa_run = qm.run(
    fermionic.program(layers=1),
    on=qm.Reference(),
    shots=8,
    seed=7,
    parameters={"hopping": 1.0, "gammas": (0.3,), "betas": (0.2,)},
)
fqaoa_samples = fermionic.decode(fqaoa_run)
assert all(sum(row.values.values()) == 1 for row in fqaoa_samples.samples)
```

For GAS, set the coefficient conversion policy on the converter. Set the
threshold and number of amplification iterations on each program.
`integer_encoding(threshold=...)` exposes the circuit-specific integer
representation. Exact conversion preserves the binary64 coefficients.
The default mode aligns and quantizes real coefficients in Rust. It uses a
conservative cutoff so every marked assignment still satisfies the original
strict inequality. Assignments near the cutoff can be missed. Set
`quantization_parameter` from 1 through 54 bits to control the approximation.

```python
from qamomile.optimization import BinaryModel, GASConverter

exact_gas = GASConverter(
    BinaryModel.from_hubo({(4,): 0.25, (9,): 0.5}),
    approximate_real_coefficients=False,
)
record = qm.run(exact_gas.program(threshold=0.2), on=qm.Reference(), shots=8, seed=7)
gas_samples = exact_gas.decode(record)
```

The QSVT eigenstate filter returns a success flag and a decision register.
Read the success probability from the original measurements. Decoding returns
the successful candidates, or `None` when no shot passes.

```python
from qamomile.optimization import BinaryModel, QSVTEigenstateFilterConverter
from qamomile.stdlib import QSVTPhases, estimate_success

filter_model = BinaryModel.from_hubo({(0,): 1.0})
filter_phases = QSVTPhases.from_qsp_wx((0.0, 0.0), odd=True)
conv = QSVTEigenstateFilterConverter(filter_model)
filter_result = qm.run(
    conv.program(mu=0.5, phases=filter_phases), on=qm.Reference(), shots=32, seed=7
)
filter_success = estimate_success(filter_result.result)
filtered_samples = conv.decode(filter_result)
assert filtered_samples is not None
assert filtered_samples.lowest.energy == 0.0
```

`PCEConverter` and `QRAOConverter` prepare an unmeasured state. Use
`qm.expectation` with each element of `conv.observables`, then pass the
numeric estimates to `conv.decode` in that order. Sign rounding produces one
assignment with one occurrence. For a `BinaryModel`, read the assignment
from `decoded.lowest` in the returned `DecodedSamples`. For an OMMX instance,
use `decoded.get(0)` on the returned `SampleSet`. To inspect the observable for a
particular model variable ID, use `conv.observable_by_variable[id]`. A custom
state preparation with the same qubit layout can use the same observables.
For QRAO, choose the encoding with `variant=QRACVariant.QRAC31`.
The standard state takes `thetas` with `2 * num_qubits * layers` angles. To
train them, minimize `pce.relaxed_cost(values)` for PCE and the expectation
of `qrao.hamiltonian` for QRAO.

```python
from qamomile.optimization import (
    BinaryModel,
    PCEConverter,
    QRACVariant,
    QRAOConverter,
)


def estimate(conv, thetas):
    state = conv.program(layers=1)
    return [
        qm.expectation(
            state,
            observable,
            on=qm.Reference(),
            parameters={"thetas": thetas},
            shots=64,
            seed=7,
        ).value
        for observable in conv.observables
    ]


spin_model = BinaryModel.from_ising({(4, 9): 1.0})
pce = PCEConverter(spin_model, correlator_order=2)
pce_samples = pce.decode(estimate(pce, (0.4,) * (2 * pce.num_qubits)))
qrao = QRAOConverter(spin_model, variant=QRACVariant.QRAC31)
qrao_samples = qrao.decode(estimate(qrao, (0.4,) * (2 * qrao.num_qubits)))
assert pce_samples.total_occurrences == qrao_samples.total_occurrences == 1
assert set(pce_samples.lowest.values) == set(qrao_samples.lowest.values) == {4, 9}
```

To write a circuit variant, keep the converter's measurement layout or
observable order and reuse its `decode`. To add a method with a different
readout, subclass `Converter`. Implement `verify(problem)` for the accepted
input, `program(...)` to build the circuit using `self.model`, and
`_decode_model(data)` to return `DecodedSamples` in the working model's
variable order and domain. For one inferred assignment, include one
`DecodedSample` with its model energy and `occurrences=1`. The inherited
`decode` restores the original variables and evaluates OMMX results.
