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
# tags: [algorithm, error-correction]
# ---
#
# # Repetition Codes
#
# Encode one logical qubit, diagnose a bit flip without measuring its logical value, and recover the input with Qamomile. Then reuse the correction circuit for a phase flip.

# %%
# Install the latest Qamomile through pip!
# # !pip install qamomile

# %%
import math
import os

import qamomile as qm

docs_test_mode = os.environ.get("QAMOMILE_DOCS_TEST") == "1"

# %% [markdown]
# ## Background
#
# Qubits can undergo unwanted changes through interactions with their environment or imperfect gate operations. A **bit flip** exchanges $|0\rangle$ and $|1\rangle$, as an $X$ gate does. A **phase flip** leaves $|0\rangle$ unchanged and maps $|1\rangle$ to $-|1\rangle$, as a $Z$ gate does.
#
# Without knowing a qubit's initial state, we cannot determine from its final state alone whether it flipped. Quantum error correction introduces redundancy so that we can detect and correct certain errors without reading out the logical state. For example, the repetition code we use here encodes one logical qubit in several physical qubits.
#
# The [Shor code](shor_code.ipynb) combines a phase-flip repetition code with a bit-flip repetition code. It uses nine data qubits to correct an arbitrary error on any one qubit ([Shor, 1995](https://doi.org/10.1103/PhysRevA.52.R2493)). In this notebook, we explore the two repetition codes separately.

# %% [markdown]
# ## Problem Settings
#
# We allow at most one bit flip in the first example and at most one phase flip in the second. In both examples, any error occurs after encoding and before correction. All circuit operations are ideal.
#
# The goal is to recover the unknown input state from the encoded data without knowing in advance whether an error occurred.

# %% [markdown]
# ## Algorithm
#
# A **repetition code** encodes one logical qubit in $n$ data qubits. For an input $\alpha|0\rangle+\beta|1\rangle$ with $|\alpha|^2+|\beta|^2=1$, the encoding preserves the amplitudes $\alpha,\beta$. The error we want to correct determines which basis states we repeat ([Fern & Whaley](https://doi.org/10.1103/PhysRevA.78.062335)).
#
# | Error to correct | Encoded state |
# | --- | --- |
# | Bit flip ($X$) | $\alpha\lvert 0\rangle^{\otimes n}+\beta\lvert 1\rangle^{\otimes n}$ |
# | Phase flip ($Z$) | $\alpha\lvert +\rangle^{\otimes n}+\beta\lvert -\rangle^{\otimes n}$ |
#
# Here $|0\rangle^{\otimes n}$ means $n$ qubits all in state $|0\rangle$, and $|\pm\rangle=(|0\rangle\pm|1\rangle)/\sqrt{2}$.
#
# A repetition code with $n=2t+1$ data qubits can correct up to $t$ errors of the type it targets. The result for phase flips ([Huang et al., §III](https://doi.org/10.1103/PhysRevA.99.022313)) also applies to bit flips because changing the basis with an $H$ gate maps each phase flip to a bit flip on the same qubit ($HZH=X$).
#
# To locate bit flips without reading out the logical value, we check the parity of $q_0$ with each of the other data qubits. The corresponding parity operators are $Z_0Z_1,Z_0Z_2,\ldots,Z_0Z_{n-1}$ ([DiVincenzo et al., Eq. (31)](https://doi.org/10.48550/arXiv.quant-ph/9706061)).
#
# Since both examples assume at most one error ($t=1$), we use **three-qubit repetition codes** ($n=3$) in what follows.
#
# ### Correcting a bit flip
#
# Setting $n=3$ in the bit-flip row of the table gives the following encoding, with the data qubits ordered as $q_0,q_1,q_2$.
#
# $$
# \alpha|0\rangle+\beta|1\rangle
# \longmapsto
# \alpha|000\rangle+\beta|111\rangle.
# $$
#
# We store the parity $s_0$ of $(q_0,q_1)$ in the ancilla $q_3$. We initialize $q_3$ to $|0\rangle$ and apply two CX gates targeting $q_3$, first with $q_0$ as the control and then with $q_1$. We store the parity $s_1$ of $(q_0,q_2)$ in $q_4$ in the same way.
#
# The pair $(s_0,s_1)$ is the **syndrome**. A syndrome of $(1,1)$ means that $q_0$ disagrees with both $q_1$ and $q_2$, so $q_0$ must have flipped.
#
# For example, a bit flip on $q_1$ leads to
#
# $$
# (\alpha|010\rangle+\beta|101\rangle)|00\rangle
# \longmapsto
# (\alpha|010\rangle+\beta|101\rangle)|10\rangle.
# $$
#
# Both components give syndrome $(1,0)$, so extracting it preserves their superposition. Use the syndrome to select a correction. Here $X_j$ denotes $X$ acting on data qubit $q_j$.
#
# | Error | Syndrome $(s_0,s_1)$ | Correction |
# | --- | --- | --- |
# | None | $(0,0)$ | None |
# | $X_0$ | $(1,1)$ | $X_0$ |
# | $X_1$ | $(1,0)$ | $X_1$ |
# | $X_2$ | $(0,1)$ | $X_2$ |
#
# Correction restores the encoded state. **Decoding** then reverses the encoding gates to recover the input state on $q_0$.
#
# ### Correcting a phase flip
#
# To correct a phase flip, we apply an $H$ gate to each data qubit immediately after encoding, before any error can occur. This gives $\alpha\lvert{+}{+}{+}\rangle+\beta\lvert{-}{-}{-}\rangle$.
#
# We apply an $H$ gate to each data qubit again before extracting the syndrome. A phase flip on $q_1$ now gives the same syndrome $(1,0)$ as a bit flip on $q_1$, so we can reuse the correction table and decoding circuit.

# %% [markdown]
# ## Implementation
#
# ### Encoding
#
# The input is a single qubit $q_0$. We use `qm.concat` to append $q_1,q_2$ initialized to $|00\rangle$, then apply two CX gates to encode the input state across the three data qubits.


# %%
@qm.qkernel
def encode_repetition(state: qm.Q[qm.Bits[1]]) -> qm.Q[qm.Bits[3]]:
    state = qm.concat(state, qm.qubits(2))
    state = qm.cx(state, control=0, target=1)
    return qm.cx(state, control=0, target=2)


# %% [markdown]
# ### Syndrome extraction
#
# We append two ancillas $q_3,q_4$ initialized to $|00\rangle$ to the three data qubits. Four CX gates then store the two parities in $q_3,q_4$.


# %%
@qm.qkernel
def extract_syndrome(state: qm.Q[qm.Bits[3]]) -> qm.Q[qm.Bits[5]]:
    state = qm.concat(state, qm.qubits(2))
    state = qm.cx(state, control=0, target=3)
    state = qm.cx(state, control=1, target=3)
    state = qm.cx(state, control=0, target=4)
    return qm.cx(state, control=2, target=4)


# %% [markdown]
# ### Correction
#
# The circuit in [Figure 1](#repetition-code-correction-controls) implements the correction table by using the ancillas $q_3,q_4$ directly as controls, without measuring them. A filled circle requires the control qubit to be in state $|1\rangle$, and an open circle requires it to be in state $|0\rangle$.
#
# For example, the syndrome $(1,0)$ matches only the middle gate, which has a filled circle on $q_3$ and an open circle on $q_4$. This gate flips $q_1$ back and restores the encoded state. For $(0,0)$, none of the three gates flips a data qubit.
#
# ```{figure} assets/repetition_code_correction_controls.png
# :name: repetition-code-correction-controls
# :alt: Three controlled-X corrections targeting q0, q1, and q2, selected by syndrome values 11, 10, and 01 on q3 and q4
# :width: 360px
#
# Each gate flips the target qubit marked $\oplus$ only when both conditions hold.
# ```
#
# A CCX gate flips its target only when both control qubits are in state $|1\rangle$. Since an open circle in Figure 1 requires state $|0\rangle$, the circuit in [Figure 2](#repetition-code-correction-gates) first applies an X gate to the qubit marked with the open circle. After the CCX gate, a second X gate restores that qubit to its original state.
#
# ```{figure} assets/repetition_code_correction_gates.png
# :name: repetition-code-correction-gates
# :alt: The same correction implemented with three CCX gates and pairs of X gates on q4 and q3 to implement the two zero controls
# :width: 600px
#
# The circuit from Figure 1 implemented with CCX and X gates.
# ```


# %%
@qm.qkernel
def apply_correction(state: qm.Q[qm.Bits[5]]) -> qm.Q[qm.Bits[5]]:
    state = qm.ccx(state, control1=3, control2=4, target=0)
    state = qm.x(state, target=4)
    state = qm.ccx(state, control1=3, control2=4, target=1)
    state = qm.x(state, target=4)
    state = qm.x(state, target=3)
    state = qm.ccx(state, control1=3, control2=4, target=2)
    return qm.x(state, target=3)


# %% [markdown]
# ### Decoding
#
# Apply the CX gates used for encoding in reverse order. After correction, this returns the input state to $q_0$ and leaves $q_1q_2=00$.


# %%
@qm.qkernel
def decode_repetition(state: qm.Q[qm.Bits[5]]) -> qm.Q[qm.Bits[5]]:
    state = qm.cx(state, control=0, target=2)
    return qm.cx(state, control=0, target=1)


# %% [markdown]
# ### Bit-flip example
#
# We prepare a single-qubit input with an $R_y(\theta)$ gate and pass it to `encode_repetition`. We inject an X error after encoding and measure all five qubits after correction and decoding.


# %%
@qm.qkernel
def bit_flip_samples(
    theta: qm.Param[qm.Real],
    error_position: qm.Const[qm.Int],
) -> qm.Shot[qm.Bits[5]]:
    state = qm.ry(qm.qubits(1), theta)
    state = encode_repetition(state)
    state = qm.x(state, target=error_position)
    state = extract_syndrome(state)
    state = apply_correction(state)
    state = decode_repetition(state)
    return qm.measure(state)


# %% [markdown]
# ### Phase-flip example
#
# We apply an $H$ gate to each data qubit before and after the Z error. From syndrome extraction through measurement, the steps are the same as in the bit-flip example.


# %%
@qm.qkernel
def phase_flip_samples(
    theta: qm.Param[qm.Real],
    error_position: qm.Const[qm.Int],
) -> qm.Shot[qm.Bits[5]]:
    state = qm.ry(qm.qubits(1), theta)
    state = encode_repetition(state)
    for index in range(3):
        state = qm.h(state, target=index)
    state = qm.z(state, target=error_position)
    for index in range(3):
        state = qm.h(state, target=index)
    state = extract_syndrome(state)
    state = apply_correction(state)
    state = decode_repetition(state)
    return qm.measure(state)


# %% [markdown]
# ## Result
#
# Prepare $R_y(\theta)|0\rangle=\cos(\theta/2)|0\rangle+\sin(\theta/2)|1\rangle$ and choose `error_position` for the injected error.

# %%
theta = math.pi / 3
error_position = 1
assert error_position in (0, 1, 2)

# %% [markdown]
# We run both circuits on `Reference`, Qamomile's built-in simulator. Each output tuple lists the measurements in the order $(q_0,q_1,q_2,s_0,s_1)$. After correction and decoding, $q_1q_2=00$ and the last two bits hold the syndrome. The probability of measuring 1 on $q_0$ is $P(1)=\sin^2(\theta/2)$.

# %%
endpoint = qm.Reference()
shots = 1 if docs_test_mode else 256
expected_syndrome = ((1, 1), (1, 0), (0, 1))[error_position]
expected_p1 = math.sin(theta / 2) ** 2

# %% [markdown]
# ### Bit-flip results
#
# With the default setting (`error_position = 1`), we inject a bit flip on $q_1$.

# %%
bit_result = qm.run(
    bit_flip_samples,
    on=endpoint,
    error_position=error_position,
    parameters={"theta": theta},
    shots=shots,
    seed=2,
).result
bit_p1 = sum(n for bits, n in bit_result.counts.items() if bits[0]) / shots
print(bit_result.counts)
print(f"P(1) = {bit_p1:.3f} (expected {expected_p1:.3f})")

assert bit_result.shots == shots
assert sum(bit_result.counts.values()) == shots
assert all(bits[1:3] == (0, 0) for bits in bit_result.counts)
assert all(bits[3:5] == expected_syndrome for bits in bit_result.counts)
if not docs_test_mode:
    assert abs(bit_p1 - expected_p1) < 0.15

# %% [markdown]
# Every measurement ends in $(1,0)$, matching the row for $q_1$ in the correction table. The fraction of samples with a 1 in the first position is close to the predicted $1/4$ for $\theta=\pi/3$.

# %% [markdown]
# ### Phase-flip results
#
# Next, we inject a phase flip on the same qubit, $q_1$. The change of basis with $H$ gates gives us the same syndrome as a bit flip on $q_1$.

# %%
phase_result = qm.run(
    phase_flip_samples,
    on=endpoint,
    error_position=error_position,
    parameters={"theta": theta},
    shots=shots,
    seed=2,
).result
phase_p1 = sum(n for bits, n in phase_result.counts.items() if bits[0]) / shots
print(phase_result.counts)
print(f"P(1) = {phase_p1:.3f} (expected {expected_p1:.3f})")

assert phase_result.shots == shots
assert sum(phase_result.counts.values()) == shots
assert all(bits[1:3] == (0, 0) for bits in phase_result.counts)
assert all(bits[3:5] == expected_syndrome for bits in phase_result.counts)
if not docs_test_mode:
    assert abs(phase_p1 - expected_p1) < 0.15

# %% [markdown]
# The phase-flip example also gives syndrome $(1,0)$ and a frequency of 1 on $q_0$ close to $1/4$.

# %% [markdown]
# ## Summary
#
# This notebook illustrated two key points.
#
# - With $n=2t+1$ data qubits, a repetition code can correct up to $t$ errors of the chosen type. The two codes in this notebook correct one bit flip and one phase flip, respectively.
# - The three-qubit repetition code uses two parities to locate a single bit flip without reading the logical value. Changing the basis with $H$ gates lets us use the same correction circuit for a phase flip.
