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
# tags: [algorithm, error-correction]
# ---
#
# # Nine-Qubit Shor Code
#
# Combine the bit-flip and phase-flip encodings from [Repetition Codes](repetition_code.ipynb) to build the nine-qubit Shor code in Qamomile. Encode a single-qubit input state across nine physical qubits, then introduce a Pauli error on one of them. Use the syndrome to select a correction and decode the state to recover the input.

# %%
# Install Qamomile if needed.
# # !pip install qamomile

# %%
import math
import os

import qamomile as qm

docs_test_mode = os.environ.get("QAMOMILE_DOCS_TEST") == "1"


# %% [markdown]
# ## Background
#
# The three-qubit bit-flip code corrects a single $X$ error but not a $Z$ error. The three-qubit phase-flip code corrects a single $Z$ error but not an $X$ error.
#
# A bit flip and a phase flip can also occur on the same qubit. Since $Y=iXZ$, their combined effect is equivalent to a $Y$ error up to a global phase.
#
# The Shor code combines the bit-flip and phase-flip codes to correct any error on a single qubit {cite:p}`10.1103/PhysRevA.52.R2493`.
#
# The nine data qubits form three blocks of three. In each block, we check whether the first qubit agrees with each of the other two. These two checks identify which qubit flipped.
#
# To locate a phase flip, we compare the signs of the superpositions in pairs of blocks. A phase flip on any of the three qubits in a block has the same effect on the encoded state. It is therefore enough to identify the affected block to correct the phase flip {cite:p}`10.48550/arXiv.quant-ph/9705052`.

# %% [markdown]
# ## Problem Settings
#
# We want to store an arbitrary single-qubit state
#
# $$
# |\psi\rangle=\alpha|0\rangle+\beta|1\rangle,\qquad
# |\alpha|^2+|\beta|^2=1
# $$
#
# by encoding it across multiple qubits.
#
# After encoding, we assume that exactly one data qubit experiences one of the following errors:
#
# - A bit flip ($X$)
# - A phase flip ($Z$)
# - Both a bit flip and a phase flip on the same qubit ($Y$)
#
# The type of error and the location of the affected qubit are unknown. All other operations are ideal.
#
# The goal is to correct the error without directly measuring the input state and to recover $|\psi\rangle$ by decoding.
#
# We use one superposition as the input and test all 27 combinations of three error types and nine positions.
#
# :::{note}
# The nine-qubit Shor code detects and corrects bit flips and phase flips independently. It can therefore also correct one $X$ error on one qubit and one $Z$ error on a different qubit {cite:p}`10.1088/0034-4885/76/7/076001`. This does not guarantee correction of arbitrary errors on two qubits. The examples here cover errors on a single qubit only.
# :::

# %% [markdown]
# ## Algorithm
#
# In the Shor code, we first encode a single-qubit input state across nine data qubits. We then use the results of checks within and between blocks to correct bit flips and phase flips, respectively. For a $Y$ error, we apply both corrections. Finally, we decode the corrected state to recover the input.
#
# ### Encoding the input state
#
# Let $q_0$ hold the input state $|\psi\rangle=\alpha|0\rangle+\beta|1\rangle$. Add eight qubits $q_1,\ldots,q_8$, each initialized to $|0\rangle$. We divide these nine data qubits into three blocks, with $(q_0,q_1,q_2)$ in block 0, $(q_3,q_4,q_5)$ in block 1, and $(q_6,q_7,q_8)$ in block 2.
#
# We begin by applying **phase-flip encoding** to the first qubit of each block. Applying two CX gates from $q_0$ to $q_3$ and $q_6$ puts $(q_0,q_3,q_6)$ in the state $\alpha|000\rangle+\beta|111\rangle$. We then apply an $H$ gate to each of these three qubits.
#
# $$
# \alpha|000\rangle+\beta|111\rangle
# \xrightarrow{H^{\otimes 3}}
# \alpha|{+}{+}{+}\rangle+\beta|{-}{-}{-}\rangle.
# $$
#
# Here $|\pm\rangle=(|0\rangle\pm|1\rangle)/\sqrt{2}$.
#
# Next, we apply **bit-flip encoding** within each block. Two CX gates from the first qubit to the other two encode $|+\rangle$ and $|-\rangle$ as follows.
#
# $$
# |\pm\rangle|00\rangle
# \longmapsto \frac{1}{\sqrt{2}}(|000\rangle\pm|111\rangle).
# $$
#
# Together, these two steps encode $|0\rangle$ and $|1\rangle$ as follows. The three factors on the right correspond to blocks 0, 1, and 2, respectively.
#
# $$
# \begin{aligned}
# |0\rangle &\longmapsto |0_L\rangle\coloneqq \frac{1}{2\sqrt{2}}
# (|000\rangle+|111\rangle)(|000\rangle+|111\rangle)(|000\rangle+|111\rangle),\\
# |1\rangle &\longmapsto |1_L\rangle\coloneqq \frac{1}{2\sqrt{2}}
# (|000\rangle-|111\rangle)(|000\rangle-|111\rangle)(|000\rangle-|111\rangle).
# \end{aligned}
# $$
#
# Shor encoding preserves the amplitudes $\alpha$ and $\beta$ of the input state $|\psi\rangle$. The resulting state of the nine data qubits is therefore
#
# $$
# |\psi_L\rangle=\alpha|0_L\rangle+\beta|1_L\rangle.
# $$
#
# [Figure 1](#shor-code-encoding) shows the gates used in both encoding steps and the order in which we apply them.
#
# ```{figure} assets/shor_code_encoding.png
# :name: shor-code-encoding
# :alt: Phase-flip encoding on the first qubit of each block (q0, q3, q6), followed by bit-flip encoding within each block.
# :width: 400px
#
# The gates to the left of the dashed line implement phase-flip encoding on $q_0,q_3,q_6$. Those on the right implement bit-flip encoding within each block.
# ```
#
# ### Extracting the syndrome
#
# Suppose an $X$, $Y$, or $Z$ error occurs on one data qubit after encoding. The Shor code uses two types of checks.
#
# - **Within each block**, we compare bit values to detect bit flips. Two comparisons per block give six comparisons in total.
# - **Between neighboring blocks**, we compare the signs of the superpositions to detect phase flips. We make two comparisons, one between blocks 0 and 1 and one between blocks 1 and 2.
#
# We initialize eight auxiliary qubits (ancillas) $q_9,\ldots,q_{16}$ to $|0\rangle$ and record one check result on each. We record $0$ for a match and $1$ for a mismatch. Together, the eight bits form the **syndrome**.
#
# After extracting the syndrome, we use the state of the unmeasured ancillas to correct bit flips first and then phase flips.
#
# ### Correcting a bit flip
#
# In block $k$, where $k=0,1,2$, we compare $q_{3k}$ with $q_{3k+1}$ and then with $q_{3k+2}$. For each term of the superposition, let $x_j\in\{0,1\}$ be the value of qubit $q_j$. The two check results are
#
# $$
# s_0=x_{3k}\oplus x_{3k+1},\qquad
# s_1=x_{3k}\oplus x_{3k+2}.
# $$
#
# Here, $\oplus$ denotes exclusive OR, which gives $1$ only when the two bits differ.
#
# We implement each exclusive OR with two CX gates, one controlled by each of the two data qubits being compared. Both gates target the same ancilla. If the bits match, the ancilla flips either zero or two times. If they differ, it flips exactly once. This records $(s_0,s_1)$ on the ancillas $(q_{9+2k},q_{10+2k})$ in that order.
#
# $$
# |x_{3k}\,x_{3k+1}\,x_{3k+2}\rangle|00\rangle
# \xrightarrow[\mathrm{CX}(3k\to 10+2k),\;\mathrm{CX}(3k+2\to 10+2k)]
# {\mathrm{CX}(3k\to 9+2k),\;\mathrm{CX}(3k+1\to 9+2k)}
# |x_{3k}\,x_{3k+1}\,x_{3k+2}\rangle|s_0\,s_1\rangle.
# $$
#
# Below, $X_j$, $Y_j$, and $Z_j$ denote the $X$, $Y$, and $Z$ gates on $q_j$.
#
# | Check results $(s_0,s_1)$ | Flipped qubit | Correction |
# | --- | --- | --- |
# | $(0,0)$ | None | None |
# | $(1,1)$ | $q_{3k}$ | $X_{3k}$ |
# | $(1,0)$ | $q_{3k+1}$ | $X_{3k+1}$ |
# | $(0,1)$ | $q_{3k+2}$ | $X_{3k+2}$ |
#
# For example, a bit flip on $q_4$ in block 1 changes $|000\rangle$ and $|111\rangle$ to $|010\rangle$ and $|101\rangle$, respectively. Both terms give $(1,0)$, so we can locate the bit flip without distinguishing the two terms. Following the table, we apply $X$ to $q_4$.
#
# ### Correcting a phase flip
#
# After encoding, the signs of the $|111\rangle$ terms are all positive in $|0_L\rangle$ and all negative in $|1_L\rangle$. Applying $Z$ to any qubit reverses the sign in its block alone.
#
# Write $p_k=0$ for a positive sign in block $k$ and $p_k=1$ for a negative sign. Comparing the signs of adjacent blocks gives
#
# $$
# t_0=p_0\oplus p_1,\qquad t_1=p_1\oplus p_2.
# $$
#
# Applying $X$ to all three qubits in a block exchanges $|000\rangle$ and $|111\rangle$. This leaves $|000\rangle+|111\rangle$ unchanged and multiplies $|000\rangle-|111\rangle$ by $-1$. Each operation below therefore multiplies the state by $-1$ only when the two blocks have different signs.
#
# $$
# T_0=X_0X_1X_2X_3X_4X_5,\qquad
# T_1=X_3X_4X_5X_6X_7X_8.
# $$
#
# We apply $H$ to the ancillas $q_{15}$ and $q_{16}$, then use them to control $T_0$ and $T_1$, respectively, with six CX gates per check. Through phase kickback, each ancilla stays in $|+\rangle$ if the signs match and becomes $|-\rangle$ if they differ. A final $H$ on each ancilla records $(t_0,t_1)$ on $(q_{15},q_{16})$.
#
# Applying $Z$ to any qubit in the affected block $k$ restores the original sign. We use $Z_{3k}$.
#
# | Check results $(t_0,t_1)$ | Block with a phase flip | Correction |
# | --- | --- | --- |
# | $(0,0)$ | None | None |
# | $(1,0)$ | Block 0 | $Z_0$ |
# | $(1,1)$ | Block 1 | $Z_3$ |
# | $(0,1)$ | Block 2 | $Z_6$ |
#
# For example, a phase flip on $q_4$ changes the signs of the three blocks to $(+,-,+)$ for the $|0_L\rangle$ component and $(-,+,-)$ for the $|1_L\rangle$ component. Both components give the same check results, $(t_0,t_1)=(1,1)$. The ancillas therefore end up in the same state for both components, leaving their superposition intact. Following the table, we apply $Z$ to $q_3$.
#
# A simultaneous bit flip preserves the relative sign of the two terms, leaving the phase checks unchanged. Since $Y=iXZ$, we correct a $Y$ error using the bit-flip table first and the phase-flip table second.
#
# ### Decoding
#
# After correcting any of the three types of error, we apply the encoding gates in reverse order. For any input $|\psi\rangle$, the nine data qubits return to their initial state up to a global phase.
#
# $$
# |\psi_L\rangle\longmapsto|\psi\rangle_{q_0}\otimes|0\rangle^{\otimes 8}.
# $$
#
# At this point, $q_0$ holds the original input state.

# %% [markdown]
# ## Implementation
#
# ### Encoding
#
# We encode the input state $|\psi\rangle$ of one qubit into nine data qubits. The `encode_shor` quantum kernel uses `qm.concat` to append eight qubits initialized to $|0\rangle$, then applies the gates in [Figure 1](#shor-code-encoding) in order. In the final loop, `block_head` is the index of the first qubit in each block (0, 3, or 6).


# %%
@qm.qkernel
def encode_shor(state: qm.Q[qm.Bits[1]]) -> qm.Q[qm.Bits[9]]:
    state = qm.concat(state, qm.qubits(8))

    # Apply phase-flip encoding to the first qubit of each block (0, 3, and 6).
    state = qm.cx(state, control=0, target=3)
    state = qm.cx(state, control=0, target=6)
    for target in range(0, 9, 3):
        state = qm.h(state, target=target)

    # Inner bit-flip encoding in each three-qubit block.
    for block in range(3):
        block_head = 3 * block
        state = qm.cx(state, control=block_head, target=block_head + 1)
        state = qm.cx(state, control=block_head, target=block_head + 2)
    return state


# %% [markdown]
# ### Syndrome extraction
#
# We extract the eight syndrome bits needed for correction without measuring the data qubits directly. The `extract_shor_syndrome` quantum kernel appends eight ancillas to the nine data qubits and records the syndrome on the ancillas.


# %%
@qm.qkernel
def extract_shor_syndrome(state: qm.Q[qm.Bits[9]]) -> qm.Q[qm.Bits[17]]:
    state = qm.concat(state, qm.qubits(8))

    # Record the syndrome for bit-flip correction.
    for block in range(3):
        block_head = 3 * block
        first_syndrome = 9 + 2 * block
        second_syndrome = first_syndrome + 1
        state = qm.cx(state, control=block_head, target=first_syndrome)
        state = qm.cx(state, control=block_head + 1, target=first_syndrome)
        state = qm.cx(state, control=block_head, target=second_syndrome)
        state = qm.cx(state, control=block_head + 2, target=second_syndrome)

    # Record the syndrome for phase-flip correction.
    for parity in range(2):
        syndrome = 15 + parity
        state = qm.h(state, target=syndrome)
        for target in range(3 * parity, 3 * parity + 6):
            state = qm.cx(state, control=syndrome, target=target)
        state = qm.h(state, target=syndrome)
    return state


# %% [markdown]
# ### Correction
#
# We use the syndrome to correct bit flips first and then phase flips without measuring the ancillas.
#
# #### Bit flips
#
# The `flip_shor_data` quantum kernel applies $X$ to the data qubit at `position`.


# %%
@qm.qkernel
def flip_shor_data(state: qm.Q[qm.Bits[9]], position: qm.Int) -> qm.Q[qm.Bits[9]]:
    """Apply X to the data qubit at the specified position."""

    return qm.x(state, target=position)


# %% [markdown]
# Next, we use the bit-flip correction table to decide which qubit in a block should receive $X$. The `correct_bit_flip` quantum kernel considers three possible targets, `block_head`, `block_head + 1`, and `block_head + 2`.


# %%
@qm.qkernel
def correct_bit_flip(
    pair: qm.Q[qm.Bits[2]], data: qm.Q[qm.Bits[9]], block_head: qm.Int
) -> tuple[qm.Q[qm.Bits[2]], qm.Q[qm.Bits[9]]]:
    pair, data = qm.control(
        flip_shor_data,  # quantum kernel to apply
        pair,  # ancillas that control the operation
        data,  # data qubits to act on
        position=block_head,
        control_state=3,
    )
    pair, data = qm.control(
        flip_shor_data, pair, data, position=block_head + 1, control_state=1
    )
    pair, data = qm.control(
        flip_shor_data, pair, data, position=block_head + 2, control_state=2
    )
    return pair, data


# %% [markdown]
# We use the two ancillas in `pair` to control the application of $X$. The check results $(s_0,s_1)$ stored in `pair` correspond to the integer $s_0+2s_1$. Each call to `qm.control` applies `flip_shor_data` only when this value matches `control_state`. A result of $(0,0)$ means that no bit flip occurred in this block, so we skip the correction.
#
# #### Phase flips
#
# The `phase_shor_data` quantum kernel applies $Z$ to the data qubit at `position`.


# %%
@qm.qkernel
def phase_shor_data(state: qm.Q[qm.Bits[9]], position: qm.Int) -> qm.Q[qm.Bits[9]]:
    """Apply Z to the data qubit at the specified position."""

    return qm.z(state, target=position)


# %% [markdown]
# Following the phase-flip correction table, we apply $Z$ to the first qubit of the block whose sign has changed. The `correct_phase_flip` quantum kernel compares $t_0+2t_1$, the integer corresponding to the check results $(t_0,t_1)$ between blocks, with `control_state`. A result of $(0,0)$ means that no phase flip occurred, so we skip the correction.


# %%
@qm.qkernel
def correct_phase_flip(
    phase: qm.Q[qm.Bits[2]], data: qm.Q[qm.Bits[9]]
) -> tuple[qm.Q[qm.Bits[2]], qm.Q[qm.Bits[9]]]:
    phase, data = qm.control(
        phase_shor_data,  # quantum kernel to apply
        phase,  # ancillas that control the operation
        data,  # data qubits to act on
        position=0,
        control_state=1,
    )
    phase, data = qm.control(phase_shor_data, phase, data, position=3, control_state=3)
    phase, data = qm.control(phase_shor_data, phase, data, position=6, control_state=2)
    return phase, data


# %% [markdown]
# #### Combining the two corrections
#
# The `correct_shor` quantum kernel corrects bit flips in each of the three blocks before correcting a phase flip.


# %%
@qm.qkernel
def correct_shor(state: qm.Q[qm.Bits[17]]) -> qm.Q[qm.Bits[17]]:
    data, syndromes = qm.split_at(state, 9)
    x0, syndromes = qm.split_at(syndromes, 2)
    x1, syndromes = qm.split_at(syndromes, 2)
    x2, phase = qm.split_at(syndromes, 2)

    x0, data = correct_bit_flip(x0, data, 0)
    x1, data = correct_bit_flip(x1, data, 3)
    x2, data = correct_bit_flip(x2, data, 6)

    phase, data = correct_phase_flip(phase, data)
    return qm.concat(data, x0, x1, x2, phase)


# %% [markdown]
# We use `qm.split_at` to separate the nine data qubits from the eight ancillas, then split the ancillas into four pairs. The pairs `x0`, `x1`, and `x2` hold the bit-flip syndromes for blocks 0, 1, and 2, respectively. The pair `phase` holds the phase-flip syndrome.
#
# For example, a $Y$ error on $q_4$ gives `x1` = $(1,0)$ and `phase` = $(1,1)$. The first pair selects $X_4$ in `correct_bit_flip` with `control_state=1`. The second selects $Z_3$ in `correct_phase_flip` with `control_state=3`.

# %% [markdown]
# ### Decoding the data qubits
#
# We decode the nine corrected data qubits to recover the original input state on $q_0$. The `decode_shor` quantum kernel reverses the bit-flip encoding within each block and then the phase-flip encoding on $q_0,q_3,q_6$.
#
# After decoding, the eight qubits $q_1,\ldots,q_8$ used for encoding are all back in $|0\rangle$. Qamomile uses linear types to track how each value representing a quantum state is used. We explicitly discard these eight qubits with `qm.discard` because we no longer need them.
#
# Finally, we measure the ancillas $q_9,\ldots,q_{16}$ so we can inspect the syndrome. We return the eight-bit syndrome and the unmeasured qubit $q_0$.


# %%
@qm.qkernel
def decode_shor(
    state: qm.Q[qm.Bits[17]],
) -> tuple[qm.Shot[qm.Bits[8]], qm.Q[qm.Bits[1]]]:
    data, ancillas = qm.split_at(state, 9)
    for block in range(3):
        block_head = 3 * block
        data = qm.cx(data, control=block_head, target=block_head + 2)
        data = qm.cx(data, control=block_head, target=block_head + 1)
    for target in range(0, 9, 3):
        data = qm.h(data, target=target)
    data = qm.cx(data, control=0, target=6)
    data = qm.cx(data, control=0, target=3)

    decoded, unused = qm.split_at(data, 1)
    qm.discard(unused)
    return qm.measure(ancillas), decoded


# %% [markdown]
# ### From encoding to measurement
#
# We combine these steps in the `shor_code_samples` quantum kernel to check whether we recover the input state as we vary the error type and position.
#
# We prepare the input $R_y(\theta)|0\rangle$ and insert one error immediately after encoding. Set `error_type` to `1`, `2`, or `3` for $X$, $Y$, or $Z$, respectively, and `error_position` to a data-qubit index from `0` to `8`.
#
# Before measuring $q_0$, we undo the rotation that prepared the input by applying $R_y(-\theta)$. If decoding recovered the input state, this rotation returns $q_0$ to $|0\rangle$, so the measurement always gives 0.
#
# $$
# R_y(-\theta)|\psi\rangle=R_y(-\theta)R_y(\theta)|0\rangle=|0\rangle.
# $$


# %%
@qm.qkernel
def shor_code_samples(
    theta: qm.Param[qm.Real],
    error_type: qm.Const[qm.Int],
    error_position: qm.Const[qm.Int],
) -> tuple[qm.Shot[qm.Bits[8]], qm.Shot[qm.Bits[1]]]:  # type: ignore[valid-type]
    """Encode, correct, decode, and sample one Shor-code experiment."""

    state = qm.ry(qm.qubits(1), theta)
    state = encode_shor(state)

    if error_type == 1:
        state = qm.x(state, target=error_position)
    elif error_type == 2:
        state = qm.y(state, target=error_position)
    elif error_type == 3:
        state = qm.z(state, target=error_position)

    state = extract_shor_syndrome(state)
    state = correct_shor(state)
    syndrome, decoded = decode_shor(state)
    check = qm.ry(decoded, -theta)
    return syndrome, qm.measure(check)


# %% [markdown]
# ## Result
#
# We set $\theta=\pi/3$ to prepare the following superposition.
#
# $$
# |\psi\rangle=R_y(\pi/3)|0\rangle=\frac{\sqrt{3}}{2}|0\rangle+\frac{1}{2}|1\rangle.
# $$
#
# Measuring this state directly gives 1 with probability $1/4$ even if the coefficient of $|1\rangle$ changes sign. Applying $R_y(-\pi/3)$ before measurement makes the sign change detectable. We always get 0 if the original state is restored, but we get 1 with probability $3/4$ if the sign is still flipped.
#
# We use Qamomile’s built-in `Reference` simulator to run 32 shots for each combination of error type and position.

# %%
endpoint = qm.Reference()
theta = math.pi / 3
shots = 1 if docs_test_mode else 32
error_types = {"Y": 2} if docs_test_mode else {"X": 1, "Z": 3, "Y": 2}
positions = (4,) if docs_test_mode else range(9)

results = {}
for name, error_type in error_types.items():
    for position in positions:
        counts = qm.run(
            shor_code_samples,
            on=endpoint,
            error_type=error_type,
            error_position=position,
            parameters={"theta": theta},
            shots=shots,
            seed=10 + position,
        ).result.values
        assert sum(counts.values()) == shots
        results[name, position] = counts

# %% [markdown]
# ### Comparing syndromes by error type
#
# First, we compare the syndromes for $X$, $Z$, and $Y$ errors at the same position, $q_4$. `Bit flip` shows the check within block 1 and `Phase flip` shows the check between blocks. `q0` is the measurement after the inverse rotation, and `Count` is the number of shots with that outcome.

# %%
print("Error   Bit flip   Phase flip   q0   Count")
for name in error_types:
    for (syndrome, check), count in results[name, 4].items():
        s = syndrome[2:4]
        t = syndrome[6:]
        print(f"  {name}     {s}     {t}       {check[0]}     {count}")
        assert s == ((0, 0) if name == "Z" else (1, 0))
        assert t == ((0, 0) if name == "X" else (1, 1))

# %% [markdown]
# In the $Y$ row, the bit-flip syndrome $(1,0)$ matches the $X$ row, and the phase-flip syndrome $(1,1)$ matches the $Z$ row. The $Y$ error therefore triggers both $X_4$ and $Z_3$. In each row, all 32 measurements of $q_0$ gave 0.
#
# ### All 27 error cases
#
# We now include every position from $q_0$ to $q_8$ and count how many of the 27 cases gave 0 on every shot.

# %%
passed = 0
for counts in results.values():
    zeros = sum(count for (_, check), count in counts.items() if check == (0,))
    if zeros == shots:
        passed += 1

print(f"All {shots} shots gave 0 in {passed}/{len(results)} cases.")
assert passed == len(results)

# %% [markdown]
# All 27 cases gave 0 on every shot after the inverse rotation. This is the expected result when the chosen superposition is recovered for every error type and position.

# %% [markdown]
# ## Summary
#
# This notebook illustrated two key points.
#
# - The nine-qubit Shor code combines the bit-flip and phase-flip repetition codes to correct any $X$, $Y$, or $Z$ error on a single data qubit.
# - Checks within a block identify the qubit with a bit flip. Checks between blocks identify the block with a phase flip. For a $Y$ error, we apply both corrections in sequence.
