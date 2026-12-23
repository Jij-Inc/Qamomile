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
# # 9量子ビットShor符号
#
# [反復符号](repetition_code.ipynb)で扱ったビット反転符号化と位相反転符号化を組み合わせ、Qamomileで9量子ビットのShor符号を構成します。1量子ビットの入力状態を9個の物理量子ビットに符号化した後、そのうちの1個にPauli誤りを加えます。シンドロームに応じて訂正を選び、復号によって入力状態を復元します。

# %%
# 必要に応じてQamomileをインストールします。
# # !pip install qamomile

# %%
import math
import os

import qamomile as qm

docs_test_mode = os.environ.get("QAMOMILE_DOCS_TEST") == "1"


# %% [markdown]
# ## 背景
#
# 3量子ビットのビット反転符号は、単一の$X$誤りを訂正できますが、$Z$誤りは訂正できません。3量子ビットの位相反転符号は、単一の$Z$誤りを訂正できますが、$X$誤りは訂正できません。
#
# 一方で、同じ量子ビットにビット反転と位相反転の両方が生じることも考えられます。$Y=iXZ$なので、この場合の誤りは、全体位相を除いて$Y$誤りと同じです。
#
# Shor符号は、ビット反転符号と位相反転符号を組み合わせることで、1つの量子ビットに生じる任意の誤りを訂正できます{cite:p}`10.1103/PhysRevA.52.R2493`。
#
# 9量子ビットShor符号では、9個のデータ量子ビットを3個ずつのブロックに分けます。各ブロックの先頭の量子ビットと残りの2個をそれぞれ比較し、値が一致するかどうかを調べることで、ビット反転が起きた量子ビットを特定します。
#
# 位相反転が起きたブロックは、ブロック同士で重ね合わせの符号を比べることで特定できます。同じブロック内のどの量子ビットに位相反転が起きても、符号化された状態に与える影響は同じです。そのため、位相反転の訂正にはブロックを特定するだけで十分です{cite:p}`10.48550/arXiv.quant-ph/9705052`。

# %% [markdown]
# ## 問題設定
#
# 任意の1量子ビット状態
#
# $$
# |\psi\rangle=\alpha|0\rangle+\beta|1\rangle,\qquad
# |\alpha|^2+|\beta|^2=1
# $$
#
# を複数の量子ビットに符号化して保存することを考えます。
#
# 符号化後、1つのデータ量子ビットに次のいずれかの誤りが生じると仮定します。
#
# - ビット反転（$X$）
# - 位相反転（$Z$）
# - 同じ量子ビットに生じるビット反転と位相反転の両方（$Y$）
#
# 誤りの種類と、誤りが生じた量子ビットの位置は未知とします。この誤りを除き、すべての量子操作は理想的であると仮定します。
#
# 目標は、入力状態を直接測定せずに誤りを訂正し、復号によって元の状態$|\psi\rangle$を復元することです。
#
# このノートブックでは、入力に重ね合わせ状態を1つ選び、誤りの種類3通りと位置9通りを組み合わせた全27通りを調べます。
#
# :::{note}
# 9量子ビットShor符号では、ビット反転と位相反転を別々に検出して訂正できます。そのため、ある量子ビットに$X$誤りが1つ、別の量子ビットに$Z$誤りが1つ生じた場合も、両方を訂正できます{cite:p}`10.1088/0034-4885/76/7/076001`。ただし、2つの量子ビットに生じるあらゆる誤りを訂正できるわけではありません。このノートブックでは、誤りが生じる量子ビットが1つの場合に限定します。
# :::

# %% [markdown]
# ## アルゴリズム
#
# Shor符号では、まず1量子ビットの入力状態を9個のデータ量子ビットに符号化します。次に、ブロック内とブロック間の検査結果をもとに、ビット反転と位相反転をそれぞれ訂正します。$Y$誤りには両方の訂正を適用します。最後に、訂正後の状態を復号して入力状態を復元します。
#
# ### 入力状態の符号化
#
# 入力状態$|\psi\rangle=\alpha|0\rangle+\beta|1\rangle$を持つ量子ビットを$q_0$とします。ここに、$|0\rangle$に初期化した8個の量子ビット$q_1,\ldots,q_8$を加えます。この9個のデータ量子ビットを3個ずつに分け、$(q_0,q_1,q_2)$をブロック0、$(q_3,q_4,q_5)$をブロック1、$(q_6,q_7,q_8)$をブロック2と呼びます。
#
# まず、各ブロックの先頭の量子ビットに対して**位相反転符号化**を行います。$q_0$から$q_3$と$q_6$にそれぞれCXゲートを適用すると、$(q_0,q_3,q_6)$の状態は$\alpha|000\rangle+\beta|111\rangle$になります。続いて、この3個にそれぞれ$H$ゲートを適用します。
#
# $$
# \alpha|000\rangle+\beta|111\rangle
# \xrightarrow{H^{\otimes 3}}
# \alpha|{+}{+}{+}\rangle+\beta|{-}{-}{-}\rangle.
# $$
#
# ここで、$|\pm\rangle=(|0\rangle\pm|1\rangle)/\sqrt{2}$です。
#
# 次に、各ブロック内で**ビット反転符号化**を行います。先頭の量子ビットから残りの2個にそれぞれCXゲートを適用すると、$|+\rangle$と$|-\rangle$は次のように符号化されます。
#
# $$
# |\pm\rangle|00\rangle
# \longmapsto \frac{1}{\sqrt{2}}(|000\rangle\pm|111\rangle).
# $$
#
# この2段階の操作で、$|0\rangle$と$|1\rangle$はそれぞれ次のように符号化されます。右辺の3つの括弧は、左から順にブロック0、1、2に対応します。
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
# Shorの符号化では、入力状態$|\psi\rangle$の係数$\alpha,\beta$がそのまま保たれます。したがって、符号化後の9個のデータ量子ビット全体の状態は次のようになります。
#
# $$
# |\psi_L\rangle=\alpha|0_L\rangle+\beta|1_L\rangle.
# $$
#
# [図1](#shor-code-encoding)に、2段階の符号化に使うゲートとその適用順序を示します。
#
# ```{figure} assets/shor_code_encoding.png
# :name: shor-code-encoding
# :alt: q0、q3、q6に位相反転符号化を行い、続いて各ブロック内でビット反転符号化を行うゲートの配置
# :width: 400px
#
# 点線の左側が$q_0,q_3,q_6$を使った位相反転符号化、右側が各ブロック内でのビット反転符号化です。
# ```
#
# ### シンドロームの抽出
#
# 符号化後、データ量子ビットの1つに$X$、$Y$、$Z$のいずれかの誤りが生じたとします。Shor符号では、次の2種類の検査を行います。
#
# - **ブロック内の検査**では、ビットの値を比べてビット反転を検出します。各ブロックで2回ずつ、合計6回の比較を行います。
# - **ブロック間の検査**では、隣り合うブロックの重ね合わせの符号を比べて位相反転を検出します。ブロック0と1、ブロック1と2で合計2回の比較を行います。
#
# 8個の補助量子ビット$q_9,\ldots,q_{16}$をすべて$|0\rangle$に初期化します。各補助量子ビットには、1回の検査で比較した値や符号が一致すれば$0$、異なれば$1$を記録します。こうして得られる8ビットの検査結果の組を**シンドローム**と呼びます。
#
# シンドロームの抽出後、補助量子ビットを測定せず、その状態に応じてビット反転、位相反転の順に訂正します。
#
# ### ビット反転の訂正
#
# ブロック$k$（$k=0,1,2$）では、$q_{3k}$と$q_{3k+1}$、$q_{3k}$と$q_{3k+2}$の2組でビットの値を比べます。重ね合わせの各項で、量子ビット$q_j$の値を$x_j\in\{0,1\}$と書くと、2つの検査結果は次のようになります。
#
# $$
# s_0=x_{3k}\oplus x_{3k+1},\qquad
# s_1=x_{3k}\oplus x_{3k+2}.
# $$
#
# ここで、$\oplus$は排他的論理和で、2つのビットが異なるときだけ$1$になります。
#
# これは比較する2個のデータ量子ビットから、同じ補助量子ビットにそれぞれCXゲートを適用することで実現できます。値が一致すれば補助量子ビットは0回または2回、異なれば1回だけ反転するため、$(s_0,s_1)$を補助量子ビット$(q_{9+2k},q_{10+2k})$に記録することができます。
#
# $$
# |x_{3k}\,x_{3k+1}\,x_{3k+2}\rangle|00\rangle
# \xrightarrow[\mathrm{CX}(3k\to 10+2k),\;\mathrm{CX}(3k+2\to 10+2k)]
# {\mathrm{CX}(3k\to 9+2k),\;\mathrm{CX}(3k+1\to 9+2k)}
# |x_{3k}\,x_{3k+1}\,x_{3k+2}\rangle|s_0\,s_1\rangle.
# $$
#
# 以下では、$q_j$に作用する$X$、$Y$、$Z$ゲートをそれぞれ$X_j$、$Y_j$、$Z_j$と書きます。
#
# | 検査結果$(s_0,s_1)$ | 反転した量子ビット | 訂正 |
# | --- | --- | --- |
# | $(0,0)$ | なし | なし |
# | $(1,1)$ | $q_{3k}$ | $X_{3k}$ |
# | $(1,0)$ | $q_{3k+1}$ | $X_{3k+1}$ |
# | $(0,1)$ | $q_{3k+2}$ | $X_{3k+2}$ |
#
# 例えば、ブロック1の$q_4$にビット反転が起きると、$|000\rangle$と$|111\rangle$はそれぞれ$|010\rangle$と$|101\rangle$になります。どちらも検査結果は$(1,0)$なので、2つの項を区別せずに反転した位置を特定できます。表に従って、$q_4$に$X$ゲートを適用します。
#
# ### 位相反転の訂正
#
# 符号化直後、$|111\rangle$の前の符号は3ブロックとも、$|0_L\rangle$では正、$|1_L\rangle$では負です。ブロック$k$のどの量子ビットに$Z$が作用しても、そのブロックの符号だけが反転します。
#
# ブロック$k$の符号が正なら$p_k=0$、負なら$p_k=1$と書くと、隣り合うブロックの符号を比べた結果は次のようになります。
#
# $$
# t_0=p_0\oplus p_1,\qquad t_1=p_1\oplus p_2.
# $$
#
# ブロック内の3個の量子ビットすべてに$X$を適用すると、$|000\rangle$と$|111\rangle$が入れ替わります。このとき、$|000\rangle+|111\rangle$は変わらず、$|000\rangle-|111\rangle$だけが$-1$倍になります。そのため、次の操作では2つのブロックの符号が異なるときだけ全体が$-1$倍になります。
#
# $$
# T_0=X_0X_1X_2X_3X_4X_5,\qquad
# T_1=X_3X_4X_5X_6X_7X_8.
# $$
#
# 補助量子ビット$q_{15},q_{16}$に$H$ゲートを適用し、それぞれを制御として$T_0,T_1$を6個ずつのCXゲートで実行します。位相キックバックにより、符号が一致すれば補助量子ビットは$|+\rangle$のまま、異なれば$|-\rangle$になります。もう一度$H$ゲートを適用すると、$(q_{15},q_{16})$に$(t_0,t_1)$が記録されます。
#
# ブロック$k$のどの量子ビットに$Z$を適用しても符号を元に戻せるので、ここでは$Z_{3k}$を使います。
#
# | 検査結果$(t_0,t_1)$ | 位相反転が起きたブロック | 訂正 |
# | --- | --- | --- |
# | $(0,0)$ | なし | なし |
# | $(1,0)$ | ブロック0 | $Z_0$ |
# | $(1,1)$ | ブロック1 | $Z_3$ |
# | $(0,1)$ | ブロック2 | $Z_6$ |
#
# 例えば、$q_4$に位相反転が起きると、3ブロックの符号は$|0_L\rangle$の項では$(+,-,+)$、$|1_L\rangle$の項では$(-,+,-)$になります。どちらの項でも検査結果は$(t_0,t_1)=(1,1)$です。したがって、補助量子ビットの状態は両方の項で同じになり、重ね合わせが保たれます。表に従って、$q_3$に$Z$ゲートを適用します。
#
# ビット反転が同時に起きても、2つの項の間の符号は変わらず、位相反転の検査結果は同じです。$Y=iXZ$なので、$Y$誤りにはビット反転、位相反転の順に2つの訂正表を使います。
#
# ### 復号
#
# どの種類の誤りを訂正した場合も、最後に符号化に使ったゲートを逆順に適用します。任意の入力状態$|\psi\rangle$について、9個のデータ量子ビットは全体位相を除いて次のように元の状態に戻ります。
#
# $$
# |\psi_L\rangle\longmapsto|\psi\rangle_{q_0}\otimes|0\rangle^{\otimes 8}.
# $$
#
# この時点で、$q_0$に入力状態が復元されています。

# %% [markdown]
# ## 実装
#
# ### 符号化
#
# 1量子ビットの入力状態$|\psi\rangle$を、9個のデータ量子ビットに符号化します。`encode_shor`量子カーネルでは、$|0\rangle$に初期化した8個の量子ビットを`qm.concat`で入力に追加し、[図1](#shor-code-encoding)のゲートを順に適用します。最後のループの`block_head`は、各ブロックの先頭の量子ビットの番号（0、3、6）です。


# %%
@qm.qkernel
def encode_shor(state: qm.Q[qm.Bits[1]]) -> qm.Q[qm.Bits[9]]:
    state = qm.concat(state, qm.qubits(8))

    # 各ブロックの先頭（0、3、6）に位相反転符号化を行います。
    state = qm.cx(state, control=0, target=3)
    state = qm.cx(state, control=0, target=6)
    for target in range(0, 9, 3):
        state = qm.h(state, target=target)

    # 各3量子ビットブロックで内側のビット反転符号化を行います。
    for block in range(3):
        block_head = 3 * block
        state = qm.cx(state, control=block_head, target=block_head + 1)
        state = qm.cx(state, control=block_head, target=block_head + 2)
    return state


# %% [markdown]
# ### シンドロームの抽出
#
# データ量子ビットを直接測定せずに、訂正に必要な8ビットのシンドロームを取り出します。`extract_shor_syndrome`量子カーネルでは、9個のデータ量子ビットに8個の補助量子ビットを追加し、そこにシンドロームを記録します。


# %%
@qm.qkernel
def extract_shor_syndrome(state: qm.Q[qm.Bits[9]]) -> qm.Q[qm.Bits[17]]:
    state = qm.concat(state, qm.qubits(8))

    # ビット反転の訂正に使うシンドロームを記録します。
    for block in range(3):
        block_head = 3 * block
        first_syndrome = 9 + 2 * block
        second_syndrome = first_syndrome + 1
        state = qm.cx(state, control=block_head, target=first_syndrome)
        state = qm.cx(state, control=block_head + 1, target=first_syndrome)
        state = qm.cx(state, control=block_head, target=second_syndrome)
        state = qm.cx(state, control=block_head + 2, target=second_syndrome)

    # 位相反転の訂正に使うシンドロームを記録します。
    for parity in range(2):
        syndrome = 15 + parity
        state = qm.h(state, target=syndrome)
        for target in range(3 * parity, 3 * parity + 6):
            state = qm.cx(state, control=syndrome, target=target)
        state = qm.h(state, target=syndrome)
    return state


# %% [markdown]
# ### 訂正
#
# 補助量子ビットを測定せずに、シンドロームに応じてビット反転、位相反転の順に訂正します。
#
# #### ビット反転
#
# `flip_shor_data`量子カーネルは、`position`で指定したデータ量子ビットに$X$ゲートを適用します。


# %%
@qm.qkernel
def flip_shor_data(state: qm.Q[qm.Bits[9]], position: qm.Int) -> qm.Q[qm.Bits[9]]:
    """Apply X to the data qubit at the specified position."""

    return qm.x(state, target=position)


# %% [markdown]
# 次に、ビット反転の訂正表に従って、ブロック内のどの量子ビットに$X$ゲートを適用するかを決めます。`correct_bit_flip`量子カーネルでは、`block_head`、`block_head + 1`、`block_head + 2`の3か所を訂正の候補とします。


# %%
@qm.qkernel
def correct_bit_flip(
    pair: qm.Q[qm.Bits[2]], data: qm.Q[qm.Bits[9]], block_head: qm.Int
) -> tuple[qm.Q[qm.Bits[2]], qm.Q[qm.Bits[9]]]:
    pair, data = qm.control(
        flip_shor_data,  # 制御対象の量子カーネル
        pair,  # 制御に使う補助量子ビット
        data,  # 操作対象のデータ量子ビット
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
# `pair`の2個の補助量子ビットを制御に使い、$X$ゲートを適用します。`pair`に記録された検査結果$(s_0,s_1)$は、整数$s_0+2s_1$に対応します。`qm.control`は、この値が`control_state`で指定した値と一致したときだけ、`flip_shor_data`を実行します。$(0,0)$のときは、このブロックでビット反転が起きていないため、訂正は行いません。
#
# #### 位相反転
#
# `phase_shor_data`量子カーネルは、`position`で指定したデータ量子ビットに$Z$ゲートを適用します。


# %%
@qm.qkernel
def phase_shor_data(state: qm.Q[qm.Bits[9]], position: qm.Int) -> qm.Q[qm.Bits[9]]:
    """Apply Z to the data qubit at the specified position."""

    return qm.z(state, target=position)


# %% [markdown]
# 位相反転の訂正表に従って、符号が反転したブロックの先頭の量子ビットに$Z$ゲートを適用します。`correct_phase_flip`量子カーネルでは、ブロック間の検査結果$(t_0,t_1)$に対応する$t_0+2t_1$を`control_state`の値と照合します。$(0,0)$のときは、位相反転が起きていないため、訂正は行いません。


# %%
@qm.qkernel
def correct_phase_flip(
    phase: qm.Q[qm.Bits[2]], data: qm.Q[qm.Bits[9]]
) -> tuple[qm.Q[qm.Bits[2]], qm.Q[qm.Bits[9]]]:
    phase, data = qm.control(
        phase_shor_data,  # 制御対象の量子カーネル
        phase,  # 制御に使う補助量子ビット
        data,  # 操作対象のデータ量子ビット
        position=0,
        control_state=1,
    )
    phase, data = qm.control(phase_shor_data, phase, data, position=3, control_state=3)
    phase, data = qm.control(phase_shor_data, phase, data, position=6, control_state=2)
    return phase, data


# %% [markdown]
# #### 2つの訂正の組み合わせ
#
# `correct_shor`量子カーネルでは、3つのブロックでそれぞれビット反転を訂正してから、位相反転を訂正します。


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
# `qm.split_at`で9個のデータ量子ビットと8個の補助量子ビットを分け、補助量子ビットをさらに2個ずつ4組に分けます。`x0`、`x1`、`x2`にはそれぞれブロック0、1、2のビット反転のシンドロームが、`phase`には位相反転のシンドロームが入っています。
#
# 例えば、$q_4$に$Y$誤りが起きると、`x1`は$(1,0)$、`phase`は$(1,1)$になります。`correct_bit_flip`で`control_state=1`に対応する$X_4$が作用し、続いて`correct_phase_flip`で`control_state=3`に対応する$Z_3$が作用します。

# %% [markdown]
# ### データ量子ビットの復号
#
# 訂正後の9個のデータ量子ビットを復号し、元の入力状態を$q_0$に復元します。`decode_shor`量子カーネルでは、まず各ブロックのビット反転符号化を元に戻し、次に$q_0,q_3,q_6$の位相反転符号化を元に戻します。
#
# 復号後、符号化に使った$q_1,\ldots,q_8$はすべて$|0\rangle$に戻ります。Qamomileは線形型を使って、量子状態を表す値がどこで使われるかを追跡します。ここでは、この8個の量子ビットを以降の処理で使わないため、`qm.discard`で明示的に破棄します。
#
# 最後に、シンドロームを確認するため、補助量子ビット$q_9,\ldots,q_{16}$を測定し、8ビットのシンドロームと、測定せずに残した$q_0$を返します。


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
# ### 符号化から測定まで
#
# ここまでの処理を`shor_code_samples`量子カーネルにまとめ、誤りの種類と位置を変えて、入力状態が復元されるかを確認します。
#
# 入力状態$R_y(\theta)|0\rangle$を準備し、符号化の直後に誤りを1つ加えます。`error_type`には$X$、$Y$、$Z$に対応する`1`、`2`、`3`のいずれかを、`error_position`にはデータ量子ビットの番号を`0`から`8`の範囲で指定します。
#
# 復号後の$q_0$に、入力状態を準備したときとは逆向きの回転$R_y(-\theta)$を適用してから測定します。入力状態が復元されていれば、次の式のとおり$q_0$は$|0\rangle$に戻り、測定結果は必ず0になります。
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
# ## 結果
#
# $\theta=\pi/3$とし、次の重ね合わせ状態を入力します。
#
# $$
# |\psi\rangle=R_y(\pi/3)|0\rangle=\frac{\sqrt{3}}{2}|0\rangle+\frac{1}{2}|1\rangle.
# $$
#
# この状態をそのまま測定すると、$|1\rangle$の係数が$1/2$でも$-1/2$でも、1を得る確率は$1/4$です。測定前に$R_y(-\pi/3)$を適用すると、元の状態なら必ず0が得られます。一方、$|1\rangle$の係数の符号が反転したままなら、確率$3/4$で1が得られます。
#
# Qamomileの組み込みシミュレータ`Reference`で、誤りの種類と位置の組み合わせごとに32回ずつ実行します。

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
# ### 誤りの種類とシンドローム
#
# まず、誤りの位置を$q_4$に固定して、$X$、$Z$、$Y$のシンドロームを比べます。`Bit flip`はブロック1のビット反転の検査結果、`Phase flip`はブロック間の位相反転の検査結果です。`q0`は逆向きに回転した後の測定値、`Count`はその結果を得た回数です。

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
# $Y$誤りの行を見ると、ビット反転の検査結果は$X$誤りと同じ$(1,0)$、位相反転の検査結果は$Z$誤りと同じ$(1,1)$です。このため、$Y$誤りには$X_4$と$Z_3$の両方が適用されます。どの行でも、32回すべてで$q_0$の測定結果は0です。
#
# ### 全27通りの結果
#
# 次に、誤りの位置を$q_0$から$q_8$まで変えた全27通りのうち、32回すべてで0が得られた組み合わせを数えます。

# %%
passed = 0
for counts in results.values():
    zeros = sum(count for (_, check), count in counts.items() if check == (0,))
    if zeros == shots:
        passed += 1

print(f"All {shots} shots gave 0 in {passed}/{len(results)} cases.")
assert passed == len(results)

# %% [markdown]
# 全27通りで、逆向きの回転後の測定結果は毎回0でした。これは、今回選んだ重ね合わせ状態が、誤りの種類や位置によらず復元された場合に期待される結果です。

# %% [markdown]
# ## まとめ
#
# このノートブックでは、次のことを学びました。
#
# - 9量子ビットのShor符号は、ビット反転用と位相反転用の反復符号を組み合わせることで、1個のデータ量子ビットに起きた$X$、$Y$、$Z$のいずれの誤りも訂正できます。
# - ブロック内の検査でビット反転が起きた量子ビットを、ブロック間の検査で位相反転が起きたブロックを特定します。$Y$誤りには両方の訂正を順に適用します。
