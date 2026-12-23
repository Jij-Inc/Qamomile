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
# # 反復符号
#
# Qamomileを使って1つの論理量子ビットを符号化し、論理値を測定せずにビット反転を検出して、元の状態を復元します。続いて、同じ訂正回路を位相反転の訂正にも利用します。

# %%
# pipで最新版のQamomileをインストールします。
# # !pip install qamomile

# %%
import math
import os

import qamomile as qm

docs_test_mode = os.environ.get("QAMOMILE_DOCS_TEST") == "1"

# %% [markdown]
# ## 背景
#
# 量子ビットの状態は、環境との相互作用や不完全なゲート操作によって、意図せず変化することがあります。**ビット反転**は、$|0\rangle$と$|1\rangle$が入れ替わる誤りで、$X$ゲートで表されます。**位相反転**は、$|0\rangle$を変えずに$|1\rangle$を$-|1\rangle$に変える誤りで、$Z$ゲートで表されます。
#
# 量子ビットの初期状態がわからなければ、その後の状態だけからビット反転が起きたかどうかは判別できません。量子誤り訂正では、量子情報に冗長性を持たせることで、論理状態を読み出さずに特定の誤りを検出・訂正できるようにします。例えば、今回紹介する反復符号では、1つの論理量子ビットを複数の物理量子ビットに符号化します。
#
# [Shor符号](shor_code.ipynb)は、位相反転用とビット反転用の反復符号を組み合わせたものです。9個のデータ量子ビットを使い、そのうちの1個に起きた任意の誤りを訂正できます（[Shor, 1995](https://doi.org/10.1103/PhysRevA.52.R2493)）。本ノートブックでは、この2種類の反復符号を別々に扱います。

# %% [markdown]
# ## 問題設定
#
# 1つ目の例ではビット反転が高々1つ、2つ目の例では位相反転が高々1つ起きると仮定します。どちらも、誤りは符号化の後、訂正の前に起きるものとし、回路の操作はすべて理想的とします。
#
# 目標は、誤りの有無をあらかじめ知らなくても、符号化されたデータから未知の入力状態を復元することです。

# %% [markdown]
# ## アルゴリズム
#
# **反復符号**では、1つの論理量子ビットを$n$個のデータ量子ビットに符号化します。入力状態$\alpha|0\rangle+\beta|1\rangle$（$|\alpha|^2+|\beta|^2=1$）の振幅$\alpha,\beta$を保ったまま、訂正したい誤りの種類に応じて次のように基底状態を繰り返します（[Fern & Whaley](https://doi.org/10.1103/PhysRevA.78.062335)）。
#
# | 訂正する誤り | 符号化後の状態 |
# | --- | --- |
# | ビット反転（$X$） | $\alpha\lvert 0\rangle^{\otimes n}+\beta\lvert 1\rangle^{\otimes n}$ |
# | 位相反転（$Z$） | $\alpha\lvert +\rangle^{\otimes n}+\beta\lvert -\rangle^{\otimes n}$ |
#
# ここで、$|0\rangle^{\otimes n}$は$n$個の量子ビットがすべて$|0\rangle$にある状態を表し、$|\pm\rangle=(|0\rangle\pm|1\rangle)/\sqrt{2}$です。
#
# $n=2t+1$個のデータ量子ビットを用いる反復符号は、想定した種類の誤りを最大$t$個まで訂正できます。$H$ゲートで基底を変えると、各位相反転が同じ位置のビット反転に変わるため（$HZH=X$）、位相反転に対する結果（[Huang et al., §III](https://doi.org/10.1103/PhysRevA.99.022313)）はビット反転にも当てはまります。
#
# 論理値を読み出さずにビット反転の位置を特定するため、$q_0$と残りのデータ量子ビットを1つずつ組にしてパリティを調べます。対応するパリティ演算子は$Z_0Z_1,Z_0Z_2,\ldots,Z_0Z_{n-1}$です（[DiVincenzo et al., 式(31)](https://doi.org/10.48550/arXiv.quant-ph/9706061)）。
#
# 本ノートブックでは、どちらの例でも誤りは高々1つ（$t=1$）と仮定するため、以下では**3量子ビット反復符号**（$n=3$）を扱います。
#
# ### ビット反転の訂正
#
# 上の表のビット反転符号に$n=3$を代入すると、符号化は次のようになります。データ量子ビットの並び順は$q_0,q_1,q_2$です。
#
# $$
# \alpha|0\rangle+\beta|1\rangle
# \longmapsto
# \alpha|000\rangle+\beta|111\rangle.
# $$
#
# 補助量子ビット$q_3$を$|0\rangle$に初期化し、$q_0$から$q_3$へ、次に$q_1$から$q_3$へCXゲートを適用します。これで$q_3$に$(q_0,q_1)$のパリティ$s_0$が記録されます。同様に、$(q_0,q_2)$のパリティ$s_1$を$q_4$に記録します。
#
# この組$(s_0,s_1)$を**シンドローム**と呼びます。$(1,1)$なら、$q_1$と$q_2$はどちらも$q_0$と値が異なるため、反転したのは$q_0$だとわかります。
#
# 例えば$q_1$にビット反転が起きた場合、シンドロームの抽出は次のようになります。
#
# $$
# (\alpha|010\rangle+\beta|101\rangle)|00\rangle
# \longmapsto
# (\alpha|010\rangle+\beta|101\rangle)|10\rangle.
# $$
#
# どちらの成分もシンドロームは$(1,0)$なので、抽出しても重ね合わせは保たれます。シンドロームに応じて、次の表から訂正を選びます。ここで、$X_j$はデータ量子ビット$q_j$に作用する$X$ゲートです。
#
# | 誤り | シンドローム$(s_0,s_1)$ | 訂正 |
# | --- | --- | --- |
# | なし | $(0,0)$ | なし |
# | $X_0$ | $(1,1)$ | $X_0$ |
# | $X_1$ | $(1,0)$ | $X_1$ |
# | $X_2$ | $(0,1)$ | $X_2$ |
#
# 訂正によって、誤りが起きる前の符号化状態を復元します。続く**復号**では、符号化に使ったゲートを逆順に適用して、入力状態を$q_0$に戻します。
#
# ### 位相反転の訂正
#
# 位相反転を訂正するには、上の符号化の直後に、各データ量子ビットに$H$ゲートを適用します。これで符号化後の状態は$\alpha\lvert{+}{+}{+}\rangle+\beta\lvert{-}{-}{-}\rangle$になります。
#
# シンドロームを抽出する前に、各データ量子ビットにもう一度$H$ゲートを適用します。すると、$q_1$の位相反転でも、$q_1$のビット反転と同じシンドローム$(1,0)$が得られるので、上の訂正表と復号回路をそのまま使えます。

# %% [markdown]
# ## 実装
#
# ### 符号化
#
# 入力として1量子ビット$q_0$を受け取ります。`qm.concat`で$|00\rangle$に初期化した$q_1,q_2$を追加し、2つのCXゲートで入力状態を3量子ビットに符号化します。


# %%
@qm.qkernel
def encode_repetition(state: qm.Q[qm.Bits[1]]) -> qm.Q[qm.Bits[3]]:
    state = qm.concat(state, qm.qubits(2))
    state = qm.cx(state, control=0, target=1)
    return qm.cx(state, control=0, target=2)


# %% [markdown]
# ### シンドロームの抽出
#
# 3つのデータ量子ビットに、$|00\rangle$に初期化した補助量子ビット$q_3,q_4$を追加します。次に、4つのCXゲートで2つのパリティを$q_3,q_4$に記録します。


# %%
@qm.qkernel
def extract_syndrome(state: qm.Q[qm.Bits[3]]) -> qm.Q[qm.Bits[5]]:
    state = qm.concat(state, qm.qubits(2))
    state = qm.cx(state, control=0, target=3)
    state = qm.cx(state, control=1, target=3)
    state = qm.cx(state, control=0, target=4)
    return qm.cx(state, control=2, target=4)


# %% [markdown]
# ### 訂正
#
# [図1](#repetition-code-correction-controls)は、先ほどの訂正表を回路で表したものです。補助量子ビット$q_3,q_4$を測定せず、そのまま制御量子ビットとして使います。黒丸は「制御量子ビットが$|1\rangle$のとき」、白丸は「制御量子ビットが$|0\rangle$のとき」という条件を表します。
#
# 例えば、シンドローム$(1,0)$に対応するのは、$q_3$に黒丸、$q_4$に白丸が付いた中央のゲートです。このゲートだけが$q_1$を反転させ、元の符号化状態に戻します。誤りがない場合は$(0,0)$なので、どのゲートもデータ量子ビットを反転させません。
#
# ```{figure} assets/repetition_code_correction_controls.png
# :name: repetition-code-correction-controls
# :alt: q3とq4のシンドローム11、10、01に応じて、それぞれq0、q1、q2を反転させる3つの制御Xゲート
# :width: 360px
#
# 各ゲートは、2つの条件をともに満たすときだけ、$\oplus$で示した標的量子ビットを反転させます。
# ```
#
# CCXゲートは、2つの制御量子ビットがともに$|1\rangle$のときだけ、標的量子ビットを反転させます。図1の白丸が示す条件は$|0\rangle$なので、[図2](#repetition-code-correction-gates)では、白丸の付いた量子ビットをXゲートであらかじめ反転させます。CCXゲートを適用した後、同じ量子ビットにもう一度Xゲートを適用して元の状態に戻します。
#
# ```{figure} assets/repetition_code_correction_gates.png
# :name: repetition-code-correction-gates
# :alt: 3つのCCXゲートとq4およびq3に適用するXゲートの対を用いて、2つの0を条件とする制御を実装した等価な訂正回路
# :width: 600px
#
# 図1の回路をCCXゲートとXゲートで実装したものです。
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
# ### 復号
#
# 符号化に使ったCXゲートを逆順に適用します。訂正後にこの処理を行うと、入力状態が$q_0$に戻り、$q_1q_2=00$となります。


# %%
@qm.qkernel
def decode_repetition(state: qm.Q[qm.Bits[5]]) -> qm.Q[qm.Bits[5]]:
    state = qm.cx(state, control=0, target=2)
    return qm.cx(state, control=0, target=1)


# %% [markdown]
# ### ビット反転の例
#
# 1量子ビットの入力状態を$R_y(\theta)$ゲートで準備し、`encode_repetition`に渡します。符号化後にX誤りを入れ、訂正と復号の後に5量子ビットを測定します。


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
# ### 位相反転の例
#
# Z誤りを入れる前後に、各データ量子ビットへ$H$ゲートを1回ずつ適用します。シンドロームの抽出から測定までは、ビット反転の例と同じです。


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
# ## 結果
#
# 角度$\theta$を指定して$R_y(\theta)|0\rangle=\cos(\theta/2)|0\rangle+\sin(\theta/2)|1\rangle$を準備し、`error_position`で誤りを入れる位置を選びます。

# %%
theta = math.pi / 3
error_position = 1
assert error_position in (0, 1, 2)

# %% [markdown]
# Qamomileの組み込みシミュレータ`Reference`で2つの回路を実行します。出力の各タプルには、測定結果が$(q_0,q_1,q_2,s_0,s_1)$の順に並びます。訂正と復号の後には$q_1q_2=00$となり、最後の2ビットにシンドロームが残ります。$q_0$を測定して1を得る確率は$P(1)=\sin^2(\theta/2)$です。

# %%
endpoint = qm.Reference()
shots = 1 if docs_test_mode else 256
expected_syndrome = ((1, 1), (1, 0), (0, 1))[error_position]
expected_p1 = math.sin(theta / 2) ** 2

# %% [markdown]
# ### ビット反転の結果
#
# 既定の設定（`error_position = 1`）では、$q_1$にビット反転を入れます。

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
# どの測定結果でも末尾の2ビットは$(1,0)$で、訂正表の$q_1$の行と一致します。先頭のビットが1になった割合は、$\theta=\pi/3$のときの理論値$1/4$に近い値です。

# %% [markdown]
# ### 位相反転の結果
#
# 次に、同じ$q_1$に位相反転を入れます。$H$ゲートで基底を変えると、$q_1$のビット反転と同じシンドロームが得られます。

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
# 位相反転の例でも、シンドロームは$(1,0)$となり、$q_0$の測定で1を得た割合は$1/4$に近い値です。

# %% [markdown]
# ## まとめ
#
# このノートブックでは、次のことを学びました。
#
# - 反復符号は、$n=2t+1$個のデータ量子ビットで、想定した種類の誤りを最大$t$個まで訂正できます。今回の例では、ビット反転用と位相反転用の符号がそれぞれ1つの誤りを訂正します。
# - 3量子ビット反復符号では、論理値を読み出さずに、2つのパリティから1つのビット反転の位置を特定できます。$H$ゲートで基底を変えると、位相反転も同じ回路で訂正できます。
