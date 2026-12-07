# ---
# jupyter:
#   jupytext:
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
# tags: [algorithm, simulation]
# ---
#
# # qDRIFT：ランダムな回路による時間発展
#
# このノートブックでは、1量子ビットのラビ振動の時間発展を、`qamomile.stdlib.qdrift`を使ってquantum stochastic drift protocol（qDRIFT）でシミュレーションします。測定で得た分布を、小さな行列から厳密に計算した理想的な分布と比較します。また、全ての回路の選び方で平均した測定分布と理想的な分布との距離を、原論文で証明された上界と比較します。最後に、目標誤差から決まる時間発展操作の回数をQamomileのリソース推定で求め、原論文の見積もりと比較します。

# %%
# Install Qamomile; the ideal reference uses NumPy.
# # !pip install qamomile

# %%
import itertools
import os
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

import qamomile as qm
from qamomile.stdlib import qdrift

docs_test_mode = os.environ.get("QAMOMILE_DOCS_TEST") == "1"

# %% [markdown]
# ## 背景
#
# 分子や物質の性質を理解するには、それらを構成する量子系が時間とともにどう変化するかを調べることが重要です。量子系が大きくなると、こうした計算は古典計算機では難しくなります。そこで、量子計算機上でその時間発展を再現するハミルトニアンシミュレーションを考えます。これは時間変化を調べるだけでなく、分子のエネルギーを求める位相推定にも使われます{cite:p}`10.1103/PhysRevLett.123.070503`。
#
# ハミルトニアンを$H$とすると、実現したい操作は$e^{-itH}$です。代表的な近似方法であるSuzuki–Trotter分解は、各項による短い時間発展を決まった順序で組み合わせる**決定論的な方法**です。時間の分割を細かくして精度を上げると、必要な量子ゲートの数も増えます。項数が多い問題ほど、回路は長くなります。長い回路では、ゲート操作に伴うノイズが蓄積し、測定結果に影響することがあります。
#
# この回路コストを減らす方法として、Campbellは**ランダム化された方法**であるqDRIFTを提案しました{cite:p}`10.1103/PhysRevLett.123.070503`。係数の絶対値に比例する確率で項を選び、その項による短い時間発展を並べて回路を作ります。各回路でハミルトニアンの全ての項を使う必要はありません。原論文では、目標精度を保証するのに十分な時間発展操作数を比較し、多数の項を含む分子の例でqDRIFTの方が少ないことを示しています。優位性は係数、時間、目標精度に依存し、長時間や高精度では高次のSuzuki–Trotter分解が有利になる場合もあります。
#
# qDRIFTの近似保証が対象とするのは、**平均した量子チャネル**、すなわち全ての回路の選び方について平均した状態変換です。抽出した個々の回路に、同じ誤差を保証するものではありません。このページでは、2項の小さな例でqDRIFTの仕組みとこの誤差の関係を確かめます。

# %% [markdown]
# ## 問題設定
#
# 回転座標系で記述される、駆動された2準位系のラビ振動ハミルトニアンを考えます。
#
# $$H=\frac{\omega}{2}Z+\frac{\Omega}{2}X.$$
#
# ここで、$\omega$は離調角周波数、$\Omega$は駆動強度を表すラビ角周波数です。$\omega=1.2$、$\Omega=0.8$とすると、$H=0.6Z+0.4X$となります。
#
# このハミルトニアンをQamomileのPauli演算子で定義します。

# %%
n_qubits = 1
omega = 1.2
drive = 0.8
hamiltonian = 0.5 * omega * qm.Z(0) + 0.5 * drive * qm.X(0)

assert len(hamiltonian.terms) == 2
term_labels = [
    f"{coefficient.real:g} * "
    + " ".join(f"{factor.pauli.value}{factor.index}" for factor in word.factors)
    for word, coefficient in hamiltonian.terms
]
print("Hamiltonian terms:", ", ".join(term_labels))


# %% [markdown]
# 出力のとおり、このハミルトニアンは$0.4X$と$0.6Z$の2項からなります。
#
# 初期状態を$|0\rangle$とし、$t=1.5$だけ時間発展させます。qDRIFTで時間発展させた後に0と1を測定する確率を、理想的な時間発展$e^{-itH}|0\rangle$の確率と比較します。$Z$と$X$は非可換なので、それぞれの時間発展を1回ずつ適用するだけでは、一般に全ハミルトニアンによる時間発展を再現できません。

# %% [markdown]
# ## アルゴリズム

# %% [markdown]
# 対象となるハミルトニアンを$H=\sum_{j=1}^{L}h_jH_j$と書きます。ここで、係数$h_j$は実数で、各$H_j$は最大特異値が1になるように規格化したエルミート演算子です。各$H_j$による時間発展$e^{-i\tau H_j}$は、量子計算機上で実行できるものとします。原論文は$h_j$を正に取りますが、ここでは符号付きの係数を使い、その符号を後述の$V_j$の中で扱います。各係数の絶対値を取ったものの合計
#
# $$\lambda=\sum_j|h_j|$$
#
# を定義して、これを使って各添字$j$に対して抽出確率
#
# $$p_j=|h_j|/\lambda$$
#
# を定義します。この抽出確率を使って、$N$ステップからなるqDRIFT回路を以下のように構成できます。
#
# 1. 確率$p_j$に従って、添字を独立に$N$回抽出します。同じ添字を繰り返し選ぶこともあります。
# 2. 抽出した各$j$について、次の操作を構成して量子回路へ適用します。
#    $$V_j=\exp\!\left[-i\,\mathrm{sign}(h_j)\frac{\lambda t}{N}H_j\right].$$
#
# この$N$回の時間発展で1本の回路になります。

# %% [markdown]
# (qdrift-error-guarantee)=
# ### 誤差の保証

# %% [markdown]
# Campbellの解析{cite:p}`10.1103/PhysRevLett.123.070503`は、**全ての回路の選び方で平均した**時間発展と、$H$による理想的な時間発展との差に、次の上界を与えています（[付録Bの式(B13)](https://arxiv.org/pdf/1811.08017#page=7)）。
#
# $$B_N = \frac{2\lambda^2t^2}{N}e^{2\lambda|t|/N} \approx \frac{2\lambda^2t^2}{N}.$$
#
# $B_N$は、このノートブックで便宜的に付けた記号であることに注意してください。右側の近似は$N$が十分大きい場合のもので、このノートブックでの計算では指数関数を含む式を使います。$B_N\le\epsilon$となる$N$を選べば、目標とする誤差$\epsilon$以下を保証できます。なお、この誤差そのものは、抽出した個々の回路や、有限本の回路・有限ショットで得た実測値についての直接的なものではなく、あくまで全ての回路の選び方で平均したqDRIFTの状態変換と、理想的な時間発展による状態変換との差に関する誤差であることに注意してください。

# %% [markdown]
# (qdrift-probability-error)=
# ### このノートブックで比較する確率の誤差
#
# 測定確率の違いを1つの数値で表すため、このノートブックでは古典のトレース距離を使います。測定結果のビット列$b$に対する2つの確率分布$p,q$について、
#
# $$D(p,q)=\frac12\sum_b|p(b)-q(b)|$$
#
# と定義します（{cite:t}`10.1017/CBO9780511976667`の9.1節）。
#
# 全ての回路の選び方で平均したqDRIFTの時間発展に対する測定結果の分布と、理想的な時間発展に対する測定結果の分布の古典のトレース距離は、[誤差の保証](#qdrift-error-guarantee)で示した$B_N$以下になります。これは以下から従います。
#
# まず、2つの量子状態の違いを測る量子のトレース距離は、あらゆる測定で得られる確率分布どうしの古典のトレース距離の最大値に等しくなります（{cite:t}`10.1017/CBO9780511976667`の9.2.1節、定理9.1）。そのため、計算基底での測定で得た確率どうしの古典のトレース距離は、測定前の2つの状態、すなわち平均したqDRIFTの出力状態と理想的な出力状態の量子のトレース距離以下になります。
#
# 次に、この量子のトレース距離は、入力状態によらず、原論文が誤差の評価に使うダイヤモンド距離以下になります（{cite:t}`10.1103/PhysRevLett.123.070503`の[付録A](https://arxiv.org/pdf/1811.08017#page=6)）。ダイヤモンド距離は$B_N$以下なので、古典のトレース距離も$B_N$以下になります。
#
# 式変形はここでは扱いません。詳しくは上の文献を参照してください。

# %% [markdown]
# ## 実装
#
# Qamomileの`qdrift`は、**Pauli文字列**の和で表したハミルトニアンを受け取り、単位演算子以外の各Pauli文字列を$H_j$として扱います。Pauli文字列は、1量子ビットに作用する$I$、$X$、$Y$、$Z$のテンソル積です。例えば$Y_1X_2$は2つの量子ビット、量子ビット1と量子ビット2に作用します。Pauli文字列は最大特異値が1のエルミート演算子なので、アルゴリズムの節の条件を満たします。このとき$V_j$は1つのPauli文字列による時間発展になり、以下ではこれをPauli時間発展と呼びます。単位演算子に比例する項は、抽出の対象にせず、全体の位相として扱います。
#
# 問題設定で定義した`hamiltonian`は、この形のハミルトニアンです。$\lambda$と抽出確率$p_j$は、`qdrift`がハミルトニアンの係数$h_j$から内部で計算するので、自分で計算する必要はありません。

# %% [markdown]
# ### qDRIFT回路の生成と実行
#
# ステップ数$N$に加え、生成する回路数を$K$、各回路を測定する回数を$S$とします。
#
# | 量 | 意味 | APIの設定 |
# | --- | --- | --- |
# | $N$ | 1回路内のPauli時間発展の回数 | `qdrift(..., steps=N)` |
# | $K$ | 独立に抽出して生成する回路の数 | `qdrift(..., num_circuits=K)` |
# | $S$ | 各回路の測定回数 | `qm.run(..., shots=S)` |
# | $t$ | 回路生成時に固定する時間発展の時間 | `qdrift(..., t=t)` |
# | $\epsilon$ | 平均した時間発展の目標誤差 | `qdrift(..., t=t, epsilon=epsilon)` |
#
# `qdrift`は、`QKernel`のタプルを返すPython関数です。それぞれのQKernelは、時間発展させる量子ビット列を引数`state`として受け取り、時間発展後の量子ビット列を返します。`t`に数値を指定した場合、引数は`state`だけです。既定の`t=None`では、`state`に加えて時間`time`も引数になり、実行時に時間を指定できます。
#
# 項の抽出結果は回路の生成時に固定されます。整数の`seed`を指定すると抽出結果を再現でき、既定の`seed=None`では呼び出すたびに新しく抽出します。実行時の測定シードやショット数を変えても、回路の項は選び直されません。`t=None`で作った回路の実行時の時間を変える場合も、抽出済みの項を使います。
#
# 以下では、実行の準備として`qdrift_sampler`、qDRIFTの回路を確認するための関数として`counted_pauli_evolutions`を定義します。`qdrift_sampler`は、時間を固定した各回路に初期状態$|0\rangle$の準備と測定を追加します。`counted_pauli_evolutions`は、回路内のPauli時間発展の回数を確認します。


# %%
def qdrift_sampler(evolution: qm.QKernel) -> qm.QKernel:
    """Wrap one fixed random evolution with preparation and measurement."""

    @qm.qkernel
    def sample() -> qm.Shot[qm.Bits[1]]:
        """Measure the evolved one-qubit zero state."""

        return qm.measure(evolution(qm.qubits(1)))

    return sample


def counted_pauli_evolutions(program) -> int:
    """Read the exact abstract Pauli-evolution count from a program."""

    metric = qm.resources.logical_operation_count("quantum.pauli_evolution")
    lower, upper = qm.resources.logical(program).metric(metric).numeric_enclosure()
    assert lower == upper
    return int(lower)


# %% [markdown]
# ### 目標誤差からステップ数を決める
#
# `t`に数値を指定して`epsilon`を渡すと、[誤差の保証](#qdrift-error-guarantee)で示した$B_N\le\epsilon$を満たす$N$を自動で計算します。計算には指数関数の部分も含まれます。次の例では時間を固定し、目標誤差を0.1として4本の回路を生成します。生成された回路の操作数から、選ばれた$N$を確認しましょう。
#
# ステップ数の自動計算に使う`epsilon`には、正の有限値を指定します。必要なステップ数は時間にも依存するため、`t`の指定が必要です。`epsilon`を指定して`t=None`にすると、`steps`の有無にかかわらずエラーになります。数値の`t`とともに`steps`と`epsilon`を両方指定した場合は、`epsilon`の値の検証や計算への使用はせず、警告を出して`steps`を優先します。その場合、指定したステップ数が目標誤差を満たすとは限りません。
#
# 目標誤差が対象とするのは、**全ての回路の選び方で平均した**時間発展です。この4本の回路の測定結果の誤差が0.1以下になるという保証ではないことに注意してください。

# %%
evolution_time = 1.5
target_error = 0.1
target_evolutions = qdrift(
    hamiltonian,
    t=evolution_time,
    epsilon=target_error,
    num_circuits=4,
    seed=42,
)
automatic_steps = counted_pauli_evolutions(qdrift_sampler(target_evolutions[0]))
assert all(
    counted_pauli_evolutions(qdrift_sampler(evolution)) == automatic_steps
    for evolution in target_evolutions
)
print(f"Target error: {target_error:g}; selected steps N: {automatic_steps}")


# %% [markdown]
# 目標誤差0.1に対して、$N=48$が選ばれました。この$N$で上界が目標誤差以下になることは、結果の節で確認します。

# %% [markdown]
# ## 結果
#
# [確率の誤差](#qdrift-probability-error)で定義した古典のトレース距離を使い、測定結果を理想的な確率と比較します。各実験では$K$個の回路をそれぞれ$S$回測定し、カウントを合計して総ショット数$KS$で割ります。各回路を同じ回数測定するので、回路ごとの重みは等しくなります。
#
# ばらつきを見るため、回路生成と測定のシードを変えて5回繰り返します。各繰り返しの中では、それぞれの回路を1回だけ測定します。$K$ごとの点は、同じ回路集合の先頭$K$個のカウントを合計して求めるので、異なる$K$の点は測定を共有していて、独立ではありません。別の$N$のために生成した回路も、同じ測定シードで測定します。$N$を変えると1ステップの角度$\lambda t/N$も変わるので、その$N$に合わせて回路を生成します。

# %% [markdown]
# ### 全ハミルトニアンによる理想的な時間発展
#
# $H$全体の$2\times2$行列から、比較の基準を直接計算します。
#
# $$|\psi_{\mathrm{ideal}}\rangle=e^{-itH}|0\rangle,\qquad
# p_{\mathrm{ideal}}(b)=|\langle b|\psi_{\mathrm{ideal}}\rangle|^2.$$
#
# この小さな行列計算をNumPyで行うため、測定のばらつきは入りません。qDRIFT側は、生成した回路を`qm.Reference()`上で実行して測定結果を集計します。


# %%
def unitary(matrix: np.ndarray, time: float) -> np.ndarray:
    """Exponentiate a small Hermitian matrix through its eigendecomposition."""

    values, vectors = np.linalg.eigh(matrix)
    return (vectors * np.exp(-1j * time * values)) @ vectors.conj().T


basis = tuple(itertools.product((0, 1), repeat=n_qubits))
h_matrix = qm.linalg.subspace_hamiltonian(basis, hamiltonian)
initial_state = np.zeros(len(basis), dtype=complex)
initial_state[0] = 1.0

assert h_matrix.shape == (2, 2)
assert np.allclose(h_matrix, h_matrix.conj().T)

ideal_state = unitary(h_matrix, evolution_time) @ initial_state
ideal_probabilities = np.abs(ideal_state) ** 2


assert ideal_probabilities.shape == (len(basis),)
assert np.all(ideal_probabilities >= 0)
assert np.isclose(ideal_probabilities.sum(), 1.0, atol=1e-12, rtol=0)
assert np.allclose(unitary(h_matrix, 0.0) @ initial_state, initial_state)


# %% [markdown]
# Qamomileの測定結果は、量子ビット順のタプル`(b_0,)`です。`subspace_hamiltonian`にも同じ順序で全てのビット列を渡し、行列と測定確率の並びを揃えます。ここではそのための補助となる関数を定義しておきます。


# %%
def probabilities_from_counts(counts: dict) -> np.ndarray:
    """Place measured bit tuples in the explicitly chosen basis order."""

    total = sum(counts.values())
    assert total > 0
    assert all(bits in basis for bits in counts)
    probabilities = np.asarray([counts.get(bits, 0) / total for bits in basis])
    assert np.isclose(probabilities.sum(), 1.0)
    return probabilities


def classical_trace_distance(
    probabilities: np.ndarray, ideal_probabilities: np.ndarray
) -> float:
    """Compare one computational-basis distribution with the exact target."""

    return float(np.abs(probabilities - ideal_probabilities).sum() / 2.0)


# %% [markdown]
# ### 全ての回路の選び方で平均した確率と上界
#
# [誤差の保証](#qdrift-error-guarantee)の$B_N$が抑えるのは、**全ての回路の選び方で平均した測定確率**と理想的な確率の古典のトレース距離です。後の実験結果と直接比べられるように、この距離と$B_N$を計算する準備をしておきます。有限本の回路や測定結果を抽出する代わりに、小さな行列で平均を直接計算するため、回路抽出と測定によるばらつきは入りません。
#
# コードでは、状態を表す密度行列に対して「各項の時間発展を適用し、その結果を抽出確率で平均する」処理を$N$回繰り返します。最後に対角成分から測定確率を取り出します。これは全ての$N$ステップの回路の出力を平均する計算であり、$N$ステップの回路をさらに$N$回適用する処理ではありません。
#
# ここで計算するのは、この初期状態と測定方法での確率の誤差です。論文が評価するダイヤモンド距離そのものを計算するわけではありません。
#
# :::{note}
# 行列による計算は、この1量子ビットの例では実用的ですが、大規模な量子シミュレーションを置き換えるためのものではありません。
# :::
#
# この計算には$\lambda$と抽出確率$p_j$が必要です。`qdrift`の内部で使われるものと同じ値を、ここではハミルトニアンの係数から求めます。

# %%
coefficients = np.asarray([coefficient.real for _, coefficient in hamiltonian.terms])
lambda_value = float(np.abs(coefficients).sum())
draw_probabilities = np.abs(coefficients) / lambda_value

assert np.isclose(draw_probabilities.sum(), 1.0)
print(f"lambda = {lambda_value:g}; probabilities =", draw_probabilities)

# %% [markdown]
# $\lambda=1$で、$X$の項は確率0.4、$Z$の項は確率0.6で選ばれます。
#
# 次に、各項の行列と、初期状態の密度行列を用意します。各項の行列を係数で足し合わせると$H$の行列に戻ることも確認します。

# %%
pauli_matrices = tuple(
    qm.linalg.subspace_hamiltonian(
        basis, qm.Hamiltonian(((word, 1.0),), num_qubits=n_qubits)
    )
    for word, _ in hamiltonian.terms
)
initial_density = np.outer(initial_state, initial_state.conj())

assert np.allclose(
    sum(
        coefficient * matrix
        for coefficient, matrix in zip(coefficients, pauli_matrices)
    ),
    h_matrix,
)


# %% [markdown]
# 平均した状態を計算する関数を定義します。`check_density`は、結果が密度行列の条件を満たすことを確認するための関数です。


# %%
def check_density(density: np.ndarray) -> None:
    """Check a small density matrix within floating-point tolerance."""

    assert np.allclose(density, density.conj().T, atol=1e-12, rtol=0)
    assert np.isclose(np.trace(density), 1.0, atol=1e-12, rtol=0)
    assert np.linalg.eigvalsh(density).min() >= -1e-12


def qdrift_average_density(steps: int, time: float) -> np.ndarray:
    """Apply the averaged qDRIFT step repeatedly to the initial state."""

    operators = tuple(
        unitary(matrix, np.sign(coefficient) * lambda_value * time / steps)
        for matrix, coefficient in zip(pauli_matrices, coefficients)
    )
    density = initial_density.copy()
    for _ in range(steps):
        density = sum(
            probability * operator @ density @ operator.conj().T
            for probability, operator in zip(draw_probabilities, operators)
        )
    check_density(density)
    return density


assert np.allclose(qdrift_average_density(3, 0.0), initial_density)


# %% [markdown]
# 平均した確率と理想的な確率の古典のトレース距離を計算する関数と、上界$B_N$を計算する関数を定義します。


# %%
def qdrift_average_distance(steps: int, time: float) -> float:
    """Compare averaged qDRIFT probabilities with the ideal ones at one time."""

    average_probabilities = np.diag(qdrift_average_density(steps, time)).real
    ideal = np.abs(unitary(h_matrix, time) @ initial_state) ** 2
    return classical_trace_distance(average_probabilities, ideal)


def paper_error_bound(steps: int, time: float) -> float:
    """Evaluate Campbell's diamond-distance upper bound, including its exponential."""

    scale = lambda_value * abs(time)
    return float(2 * scale**2 / steps * np.exp(2 * scale / steps))


assert qdrift_average_distance(3, 0.0) <= 1e-12
assert paper_error_bound(3, 0.0) == 0.0

# %% [markdown]
# 実装の節では、目標誤差0.1から$N$を自動で選びました。その$N$で$B_N$が目標誤差以下になっていることを確認します。

# %%
automatic_bound = paper_error_bound(automatic_steps, evolution_time)
assert automatic_bound <= target_error
print(f"Automatically chosen N={automatic_steps}: B_N={automatic_bound:.6f}")

# %% [markdown]
# $N=48$での上界は約0.0998で、目標誤差0.1以下に収まっています。

# %% [markdown]
# ### 実験の設定
#
# $H$、初期状態、$t$、1回路あたりのショット数$S$を固定し、次の2つを調べます。
#
# - ステップ数$N$を増やしたとき、理想的な確率にどれくらい近づくか。
# - 回路数$K$を増やしたとき、理想的な確率にどれくらい近づくか。
#
# 片方を変える間、もう片方は基準値に固定します。ここで$N$は同じ項の繰り返しを含む抽出回数で、ハミルトニアンに含まれる異なる項の数$L=2$とは別です。
#
# 既定では$N=96$、$K=64$、$S=4096$を基準に、$N=384$、$K=256$まで調べます。これらは同じコストでの比較ではありません。$N$を増やすと各回路が長くなり、$K$を増やすと総ショット数も増えます。また、この実験には有限ショットによるばらつきが含まれますが、ショット数は論文の上界$B_N$のパラメータには含まれていないことにも注意してください。
#
# :::{note}
# 以下の実験には、回路のランダムな選択と測定のばらつきが含まれますが、装置のノイズは含まれません。Pauli時間発展1回は実機のゲート1個とは限らず、この比較だけで実機での実行時間を評価することはできません。
# :::

# %%
baseline_steps = 1 if docs_test_mode else 96
baseline_num_circuits = 1 if docs_test_mode else 64
shots_per_circuit = 1 if docs_test_mode else 4096
repeats = 1 if docs_test_mode else 5
step_counts = (1,) if docs_test_mode else (6, 24, 96, 384)
circuit_counts = (1,) if docs_test_mode else (1, 4, 16, 64, 256)
factory_seed_base = 42
measurement_seed_base = 1000

print(f"Baseline: N={baseline_steps}, K={baseline_num_circuits}, S={shots_per_circuit}")
print(
    f"Total shots per baseline experiment: {baseline_num_circuits * shots_per_circuit}"
)


# %% [markdown]
# 基準の設定では、1回の実験で合計262144ショットを測定します。
#
# まずは、3つの関数を定義しておきます。qDRIFTの回路列を一気にコンパイルする関数、コンパイルした回路を1つずつ1回だけ測定してカウントを保持する関数、複数の回路のカウントを合計して確率を求める関数です。


# %%
def compile_ensemble(evolutions: tuple, steps: int) -> tuple:
    """Compile already drawn evolution kernels for repeated measurement."""

    assert isinstance(evolutions, tuple) and len(evolutions) > 0
    artifacts = []
    for evolution in evolutions:
        sampler = qdrift_sampler(evolution)
        assert counted_pauli_evolutions(sampler) == steps
        artifacts.append(qm.compile(sampler, to=endpoint.target))
    return tuple(artifacts)


def measure_circuits(artifacts: tuple, shots: int, seed: int) -> tuple:
    """Measure each fixed circuit once and keep its counts."""

    counts_per_circuit = []
    for index, artifact in enumerate(artifacts):
        result = qm.run(
            artifact,
            on=endpoint,
            shots=shots,
            seed=seed + index,
        ).result
        assert sum(result.counts.values()) == shots
        counts_per_circuit.append(Counter(result.counts))
    return tuple(counts_per_circuit)


def pooled_probabilities(counts_per_circuit: tuple) -> np.ndarray:
    """Pool the counts of the given circuits with equal weight."""

    assert len({sum(counts.values()) for counts in counts_per_circuit}) == 1
    return probabilities_from_counts(sum(counts_per_circuit, Counter()))


# %% [markdown]
# 実行先を`qm.Reference()`とし、基準の設定と、変える設定をまとめておきます。

# %%
endpoint = qm.Reference()
measurement_seed_stride = max(1000, baseline_num_circuits, *circuit_counts)

baseline = {
    "steps": baseline_steps,
    "num_circuits": baseline_num_circuits,
    "shots": shots_per_circuit,
}
sweeps = {
    "steps": step_counts,
    "num_circuits": circuit_counts,
}

# %% [markdown]
# 定義した関数たちを利用して実際に実行をしていきます。

# %%
results = []
pool_size = max((*circuit_counts, baseline_num_circuits))
for repeat in range(repeats):
    factory_seed = factory_seed_base + 100 * repeat
    measurement_seed = measurement_seed_base + measurement_seed_stride * repeat
    baseline_evolutions = qdrift(
        hamiltonian,
        t=evolution_time,
        steps=baseline_steps,
        num_circuits=pool_size,
        seed=factory_seed,
    )
    baseline_counts = measure_circuits(
        compile_ensemble(baseline_evolutions, baseline_steps),
        shots_per_circuit,
        measurement_seed,
    )
    if repeat == 0:
        example_probabilities = pooled_probabilities(
            baseline_counts[:baseline_num_circuits]
        )
    for setting, values in sweeps.items():
        for value in values:
            config = baseline | {setting: value}
            steps, circuits, shots = (
                config["steps"],
                config["num_circuits"],
                config["shots"],
            )
            if steps == baseline_steps:
                counts_per_circuit = baseline_counts[:circuits]
            else:
                evolutions = qdrift(
                    hamiltonian,
                    t=evolution_time,
                    steps=steps,
                    num_circuits=circuits,
                    seed=factory_seed,
                )
                counts_per_circuit = measure_circuits(
                    compile_ensemble(evolutions, steps), shots, measurement_seed
                )
            probabilities = pooled_probabilities(counts_per_circuit)
            row = {
                "setting": setting,
                "value": value,
                "repeat": repeat,
                **config,
                "total_shots": circuits * shots,
                "probabilities": probabilities,
                "sample_distance": classical_trace_distance(
                    probabilities, ideal_probabilities
                ),
            }
            assert 0 <= row["sample_distance"] <= 1.0 + 1e-12
            results.append(row)

assert len(results) == repeats * sum(len(values) for values in sweeps.values())
print(f"Collected {len(results)} result rows")

# %% [markdown]
# 初期設定では、2つの比較を合わせて9個の点があります。基準の設定（$N=96$、$K=64$）はどちらの比較にも含まれ、測定は1回だけ行うので、異なる設定は8通りです。5回の繰り返しのそれぞれで9個の点を記録するので、結果は合計45行になります。

# %% [markdown]
# ### 確率を直接比較する
#
# まず、基準の設定で実行した**1回分**の実験を見ます。$K$個のqDRIFT回路の測定カウントを集計して求めた確率について、理想的な確率との古典のトレース距離$D$を計算します。比較のため、全ての回路の選び方で平均した場合の距離と、上界$B_N$も並べます。

# %%
example_distance = classical_trace_distance(example_probabilities, ideal_probabilities)
baseline_average_distance = qdrift_average_distance(baseline_steps, evolution_time)
baseline_bound = paper_error_bound(baseline_steps, evolution_time)

assert 0 <= baseline_average_distance <= min(1.0, baseline_bound) + 1e-12
print(f"Measured, repeat 1:              D = {example_distance:.6f}")
print(f"Circuit-averaged distribution:   D = {baseline_average_distance:.6f}")
print(f"Paper upper bound:             B_N = {baseline_bound:.6f}")

# %% [markdown]
# 初期設定では、実測の$D$は約0.016です。全ての回路の選び方で平均した場合の約0.005より大きく、上界の約0.048よりは小さい値になっています。
#
# 次の棒グラフは、全ハミルトニアンから求めた理想的な確率と、この実験で求めた確率を示します。

# %%
positions = np.arange(len(basis))
fig, axis = plt.subplots(figsize=(9, 4), layout="constrained")
axis.bar(positions - 0.2, ideal_probabilities, 0.4, label="Ideal evolution under H")
axis.bar(
    positions + 0.2,
    example_probabilities,
    0.4,
    label="qDRIFT measured (repeat 1)",
)
axis.set_xticks(positions, ["".join(map(str, bits)) for bits in basis])
axis.set_xlabel("Measurement outcome (q0)")
axis.set_ylabel("Probability")
axis.set_title(
    f"Baseline: N={baseline_steps}, K={baseline_num_circuits}, "
    f"S={shots_per_circuit}; D={example_distance:.4f}"
)
axis.legend(fontsize=8)
plt.show()

# %% [markdown]
# この例では測定結果が2通りなので、$D$は2組の棒の高さの差に等しくなります。実測の$D$は1回分の実験の値で、回路の抽出と測定のばらつきを含みます。上界$B_N$が抑えるのは、全ての回路の選び方で平均した場合の距離であり、実測の値ではありません。

# %% [markdown]
# ### 1つの設定だけを変える
#
# $N$と$K$をそれぞれ変えた実験の結果を見ます。各設定について、5回の繰り返しで得た古典のトレース距離の平均、最小、最大を表にまとめます。各実験で距離を計算してから平均しており、全ての繰り返しの測定結果を合計したものではありません。基準の設定は両方の比較に含まれるので、その2行は同じ測定結果です。

# %%
print(
    "Changed setting | value |  N |  K |     S | total shots |  mean D |  min D |  max D"
)
mean_distances = {}
for setting, values in sweeps.items():
    for value in values:
        rows = [r for r in results if r["setting"] == setting and r["value"] == value]
        errors = np.asarray([r["sample_distance"] for r in rows])
        mean_distances[setting, value] = float(errors.mean())
        row = rows[0]
        print(
            f"{setting:15s} | {value:5d} | {row['steps']:2d} | "
            f"{row['num_circuits']:2d} | {row['shots']:5d} | "
            f"{row['total_shots']:11d} | {errors.mean():7.4f} | "
            f"{errors.min():.4f} | {errors.max():.4f}"
        )

if not docs_test_mode:
    # Check |mean - 0.005| <= 0.004 for the mean distance at N=384, K=64:
    # - 0.005: value reported in the text (0.0048 with these seeds).
    # - atol=0.004: sampling variation. Over 4,000 simulated seed sets the
    #   mean is 0.0035 with standard deviation 0.001.
    # - rtol=0: no relative term, so the tolerance is exactly atol.
    assert np.isclose(mean_distances["steps", 384], 0.005, atol=0.004, rtol=0)

# %% [markdown]
# 初期設定の結果では、$N$を6から384に増やすと距離の平均が約0.048から約0.005に、$K$を1から256に増やすと約0.064から約0.007に小さくなっています。最小と最大の差が大きく、繰り返しごとのばらつきも見て取れます。
#
# 実測値と比べるために、各$N$について、全ての回路の選び方で平均した確率の距離と上界$B_N$を計算します。

# %%
average_distances = {
    steps: qdrift_average_distance(steps, evolution_time)
    for steps in sorted({*step_counts, baseline_steps})
}
paper_bounds = {
    steps: paper_error_bound(steps, evolution_time) for steps in average_distances
}
assert all(
    0 <= average_distances[steps] <= min(1.0, paper_bounds[steps]) + 1e-12
    for steps in average_distances
)

print("Steps N | D of circuit-averaged distribution | paper bound B_N")
for steps in average_distances:
    print(
        f"{steps:7d} | {average_distances[steps]:33.6f} | {paper_bounds[steps]:15.6f}"
    )

# %% [markdown]
# どの$N$でも、平均した確率の距離は上界$B_N$より小さくなっています。$N=6$では$B_N$が1を超えていて、距離は最大でも1なので、上界は意味のある制限になっていません。
#
# これらを1つの図にまとめます。青い点は各繰り返しの実測値を、青い線はその平均を示します。橙の線は全ての回路の選び方で平均した確率の距離、破線は上界$B_N$です。右の図では$N$を基準値に固定しているので、橙の線と破線は水平になります。縦軸は対数目盛です。
#
# 5回の繰り返しは、結果のばらつきを見るためのものです。点や平均が毎回単調に下がるとは限りません。

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
labels = {
    "steps": (
        "Pauli evolutions per circuit, N",
        f"K={baseline_num_circuits}, S={shots_per_circuit}",
    ),
    "num_circuits": (
        "Random circuits, K",
        f"N={baseline_steps}, S={shots_per_circuit}",
    ),
}
for axis, (setting, values) in zip(axes, sweeps.items()):
    means = []
    for value in values:
        rows = [r for r in results if r["setting"] == setting and r["value"] == value]
        errors = [r["sample_distance"] for r in rows]
        axis.scatter([value] * len(errors), errors, color="C0", alpha=0.35, s=25)
        means.append(float(np.mean(errors)))
    axis.plot(
        values, means, "o-", color="C0", label=f"Measured mean ({repeats} repeats)"
    )
    steps_at_values = values if setting == "steps" else [baseline_steps] * len(values)
    axis.plot(
        values,
        [average_distances[steps] for steps in steps_at_values],
        "s-",
        color="C1",
        label="Circuit-averaged distribution",
    )
    axis.plot(
        values,
        [paper_bounds[steps] for steps in steps_at_values],
        "--",
        color="C3",
        label=r"Paper upper bound $B_N$",
    )
    axis.set_xscale("log", base=2)
    axis.set_yscale("log")
    axis.set_xticks(values, [str(value) for value in values])
    axis.set_xlabel(labels[setting][0])
    axis.set_title(labels[setting][1])
    axis.grid(alpha=0.25, which="both")
axes[0].set_ylabel("Classical trace distance to ideal probabilities")
axes[0].legend(fontsize=8)
plt.show()

# %% [markdown]
# ### 各設定が変えるもの
#
# 橙の線は、回路の抽出や測定のばらつきを含まない、qDRIFTの近似そのものによる誤差です。どの$N$でも破線の上界$B_N$以下に収まっていて、$N$を増やすと小さくなります。これは、この例が論文の保証と整合していることを示す数値例です。
#
# 青い実測値は、回路の抽出と測定のばらつきの分だけ橙の線から外れます。上界$B_N$は実測値を直接抑えるものではなく、初期設定では、右の図の$K$が小さい設定に破線を超える点があります。$K$を増やすと、回路の抽出によるばらつきが小さくなり、$S$が同じでも総ショット数が増えるため、実測値は0ではなく橙の線に近づいていきます。左の図でも、実測値の減り方が上界の減り方と一致するとは限りません。
#
# 上界は誤差の上限であり、誤差の予測値ではありません。橙の線と破線が一致する必要はなく、この比較が全ての入力状態に対する保証を数値的に証明するわけでもありません。

# %% [markdown]
# ### 原論文のゲート数とリソース推定を比較する
#
# 原論文は、回路に含まれる時間発展$V_j$の個数をゲート数として数えます。原論文の擬似コードは、目標誤差$\epsilon$に対する個数として、$N$が大きいときの次の見積もりを使っています{cite:p}`10.1103/PhysRevLett.123.070503`。
#
# $$N_{\mathrm{paper}}=\left\lceil\frac{2\lambda^2t^2}{\epsilon}\right\rceil.$$
#
# $N_{\mathrm{paper}}$は、このノートブックで便宜的に付けた記号です。この式は[誤差の保証](#qdrift-error-guarantee)の近似式$2\lambda^2t^2/N\le\epsilon$から得られます。この見積もりは指数関数の因子を含まないので、誤差の保証があるのは$B_N\le\epsilon$を満たす個数に対してだけです。式に現れるのは$\lambda$、$t$、$\epsilon$だけで、ハミルトニアンの項数$L$は直接には現れません。
#
# Qamomileの[リソース推定](../tutorial/04_resource_estimation.ipynb)は、回路を実行せずに、QKernelに含まれる操作の数を求めます。ここでは、`epsilon`を変えて`qdrift`で回路を生成し、それぞれに含まれるPauli時間発展の回数を数えて、論文の式と比較します。回数の取得には、実装の節で定義した`counted_pauli_evolutions`を使います。この関数は`qm.resources.logical`で回路を解析します。
#
# `qdrift`では各$H_j$がPauli文字列なので、論文のゲート1個はPauli時間発展1回に対応します。回数は項の抽出結果によらないため、目標誤差ごとに1本だけ回路を生成します。

# %%
target_errors = (0.5, 0.2, 0.1, 0.05, 0.02, 0.01)
gate_count_results = []
for epsilon in target_errors:
    evolution = qdrift(
        hamiltonian,
        t=evolution_time,
        epsilon=epsilon,
        num_circuits=1,
        seed=42,
    )[0]
    estimated_steps = counted_pauli_evolutions(evolution)
    paper_steps = max(
        1, int(np.ceil(2 * (lambda_value * evolution_time) ** 2 / epsilon))
    )
    assert estimated_steps >= paper_steps
    assert paper_error_bound(estimated_steps, evolution_time) <= epsilon
    assert (
        estimated_steps == 1
        or paper_error_bound(estimated_steps - 1, evolution_time) > epsilon
    )
    gate_count_results.append(
        {
            "epsilon": epsilon,
            "paper_steps": paper_steps,
            "estimated_steps": estimated_steps,
            "paper_bound": paper_error_bound(paper_steps, evolution_time),
            "estimated_bound": paper_error_bound(estimated_steps, evolution_time),
        }
    )

# %% [markdown]
# 目標誤差ごとに、論文の式の$N$とリソース推定で得た$N$、それぞれの$N$での$B_N$を表にします。

# %%
print("Target error | formula N | estimated N | B_N (formula) | B_N (estimated)")
for row in gate_count_results:
    print(
        f"{row['epsilon']:12g} | {row['paper_steps']:9d} | "
        f"{row['estimated_steps']:11d} | {row['paper_bound']:13.6f} | "
        f"{row['estimated_bound']:15.6f}"
    )

# %% [markdown]
# どの目標誤差でも、リソース推定で得た$N$は論文の式の$N$より3大きくなっています。論文の式の$N$を使うと$B_N$が目標誤差を上回り（目標誤差0.1に対して約0.107）、リソース推定で得た$N$では目標誤差以下に収まります。
#
# 2つの回数を図でも比べます。

# %%
fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
axis.plot(
    target_errors,
    [row["paper_steps"] for row in gate_count_results],
    "--",
    label=r"Paper formula $\lceil 2\lambda^2t^2/\epsilon\rceil$",
)
axis.plot(
    target_errors,
    [row["estimated_steps"] for row in gate_count_results],
    "o",
    label="Qamomile resource estimate",
)
axis.set_xscale("log")
axis.set_yscale("log")
axis.set_xticks(target_errors, [f"{epsilon:g}" for epsilon in target_errors])
axis.minorticks_off()
axis.set_xlabel(r"Target error $\epsilon$")
axis.set_ylabel("Pauli evolutions per circuit, N")
axis.set_title("Gate count required for a target error")
axis.grid(alpha=0.25, which="both")
axis.legend(fontsize=8)
plt.show()

# %% [markdown]
# 図では、2つの回数がほぼ重なっています。差は3のままなので、目標誤差を小さくするほど、2つの回数の比は1に近づきます。
#
# リソース推定で得た回数が少し大きくなるのは、`qdrift`が、指数関数を含む$B_N\le\epsilon$を満たす最小の$N$を選ぶためです。論文の擬似コードも、上の式の代わりに付録の厳密な式を解く方法に触れています。
#
# ここで比較したのはPauli時間発展の回数です。それぞれを実機のゲートへ分解したときのゲート数は、Pauli文字列や実行先によって変わります。
#
# ## まとめ
#
# - `qdrift`で複数の回路を生成し、その測定結果を集計して全ハミルトニアンによる理想的な確率と比較しました。
# - `steps`は1回路の長さを、`num_circuits`は平均に使う回路の数を変えます。どちらを増やしても、実行に必要なコストは増えます。
# - 論文の上界は、全ての回路の選び方で平均した時間発展を対象にします。この例では、全ての回路の選び方で平均した測定分布と理想的な分布との距離を計算し、実測値と並べてその上界と比較しました。有限本の回路・有限ショットによる実測値には、さらにばらつきが生じます。
# - `t`を固定して`epsilon`を指定すると、論文の上界からステップ数を選べます。回路コストを自分で変えて試す場合は、`steps`を直接指定できます。
# - 目標誤差ごとのPauli時間発展の回数をリソース推定で数え、論文のゲート数の式と比較しました。`qdrift`は指数関数を含む上界から$N$を選ぶため、回数は論文の式の値より少し大きくなります。
