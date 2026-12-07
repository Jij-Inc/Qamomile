# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# ---
# tags: [algorithm, optimization, variational]
# ---
#
# # ウォームスタートQAOA
#
# 6変数の制約なし二値二次最適化（QUBO）問題の連続緩和を解き、その解からウォームスタートの初期状態とミキサーを Qamomile で構成します。層数を $p=2$ に固定し、3 種類の QAOA のサンプル平均エネルギーを比較します。

# %%
# Install Qamomile and JijModeling through pip!
# # !pip install qamomile "jijmodeling>=2,<3"

# %%
from __future__ import annotations

import itertools
import os
from statistics import fmean

import jijmodeling as jm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy.optimize import minimize

import qamomile as qm
from qamomile.optimization import QAOAConverter
from qamomile.stdlib import ising_cost, x_mixer

docs_test_mode = os.environ.get("QAMOMILE_DOCS_TEST") == "1"

# %% [markdown]
# ## 背景
#
# 量子近似最適化アルゴリズム（QAOA）は、コスト演算とミキサー演算を交互に適用し、組合せ最適化問題の近似解を求めます{cite:p}`10.48550/arXiv.1411.4028`。層数 $p$ を増やすと回路の深さも増すため、ノイズのある量子デバイスで回路を浅く保つには、少ない層数で低エネルギーのサンプルを得ることが課題です。
#
# 標準 QAOA では、一般にすべてのビット列の一様重ね合わせを初期状態として用いるため、初期状態には対象とする最適化問題の情報が含まれていません。そこで、古典最適化によって得られた情報を初期状態に埋め込むことで、少ない層数でも低エネルギーのサンプルが得られやすくなることが期待されます。この考え方に基づくウォームスタート QAOA（WS-QAOA）では、古典的に求めた緩和解を用いて初期状態を変更し、その初期状態が基底状態となるようにミキサーハミルトニアンを構成します{cite:p}`10.22331/q-2021-06-17-479`。

# %% [markdown]
# ## 問題設定
#
# QUBO の目的関数を次のように表します。
#
# :::{math}
# :label: ws-qubo
# \min_{\boldsymbol{x} \in \{0, 1 \}^n} \boldsymbol{x}^\top \Sigma \boldsymbol{x} + \boldsymbol{\mu}^\top \boldsymbol{x}
# :::
#
# ここで、$\boldsymbol{x}$ は $n$ 個の二値変数を並べたベクトル、$\Sigma \in \mathbb{R}^{n \times n}$ は対称行列、$\boldsymbol{\mu} \in \mathbb{R}^n$ は実ベクトルです。二値変数では $x_i^2=x_i$ が成り立つため、$\boldsymbol{\mu}$ を $\Sigma$ の対角成分に加えることもできます。
#
# ### 凸 2 次計画問題の設定
#
# 式{eq}`ws-qubo`の $\Sigma$ と $\boldsymbol{\mu}$ を設定します。$\Sigma$ には対称な正定値行列を用います。

# %%
n = 6

Sigma = np.array(
    [
        [2.00, 0.40, 0.00, 0.00, 0.00, 0.00],
        [0.40, 1.80, 0.30, 0.00, 0.00, 0.00],
        [0.00, 0.30, 1.60, 0.20, 0.00, 0.00],
        [0.00, 0.00, 0.20, 1.70, 0.35, 0.00],
        [0.00, 0.00, 0.00, 0.35, 1.90, 0.25],
        [0.00, 0.00, 0.00, 0.00, 0.25, 1.50],
    ],
    dtype=float,
)

mu = np.array([-0.976, -3.226, -1.900, -2.714, -1.638, -2.790], dtype=float)

assert Sigma.shape == (n, n)
assert mu.shape == (n,)
assert np.allclose(Sigma, Sigma.T), "Sigma must be symmetric."

eigenvalues = np.linalg.eigvalsh(Sigma)
assert eigenvalues.min() >= -1e-10, (
    "Continuous WS-QAOA in this notebook assumes Sigma is PSD."
)

print("eigenvalues(Sigma) =", np.round(eigenvalues, 6))

# %% [markdown]
# ### JijModeling を用いた数理最適化問題の定式化
#
# ここでは、数理最適化モデラーである [JijModeling](https://jij-inc-jijmodeling-tutorials-ja.readthedocs-hosted.com/ja/latest/introduction.html) を用いて、二値最適化問題を定式化します。二値変数では $x_i^2=x_i$ が成り立つため、目的関数を次のように展開できます。
#
# :::{math}
# :label: ws-qubo-coefficients
# \boldsymbol{x}^\top \Sigma \boldsymbol{x} + \boldsymbol{\mu}^\top \boldsymbol{x}
# = \sum_i (\Sigma_{ii} + \mu_i) x_i + 2 \sum_{i<j} \Sigma_{ij} x_i x_j
# = \sum_i Q_{ii} x_i + \sum_{i<j} Q_{ij} x_i x_j
# :::
#
# JijModeling の `BinaryVar` で二値変数を定義し、式{eq}`ws-qubo-coefficients`の目的関数を設定します。`formulation.eval({})` により、数理最適化モデルの標準データ形式である [OMMX](https://jij-inc.github.io/ommx/ja/introduction.html) のインスタンスを生成します。ここでは係数を定式化時に与えているため、`eval()` に渡すインスタンスデータは空の辞書です。これにより、QUBO 係数の辞書を手作業で構築せずに数理モデルを Qamomile に渡せます。
#
# また、この例では変数が少ないため、元の目的関数を用いてすべてのビット列を列挙し、厳密な最適解を求めて比較の基準とします。

# %%
# Define the binary optimization problem with JijModeling.
formulation = jm.Problem("Warm-start QAOA QUBO")
x = formulation.BinaryVar("x", shape=(n,))

# Binary objective: x_i**2 = x_i on {0, 1}.
for i in range(n):
    formulation += float(Sigma[i, i] + mu[i]) * x[i]

for i in range(n):
    for j in range(i + 1, n):
        if Sigma[i, j] != 0.0:
            formulation += float(2.0 * Sigma[i, j]) * x[i] * x[j]

display(formulation)

# Create an OMMX instance (no placeholders in this formulation).
instance = formulation.eval({})

# Enumerate all bitstrings using the original objective for validation.
all_bits = np.array(list(itertools.product([0, 1], repeat=n)), dtype=int)
exact_energies = np.einsum("bi,ij,bj->b", all_bits, Sigma, all_bits) + all_bits @ mu

exact_energy = float(exact_energies.min())
optimal_mask = np.isclose(exact_energies, exact_energy, atol=1e-10, rtol=0.0)
optimal_bits = all_bits[optimal_mask]

print()
print("Exact binary optimum (validation only)")
print("  f(x*)               =", exact_energy)
print("  number of optima    =", len(optimal_bits))
for bits in optimal_bits:
    print("  optimal bit string  =", bits.tolist())

# %% [markdown]
# ## アルゴリズム
#
# ### 連続緩和による初期状態作成
#
# $\Sigma$ が半正定値の場合、この QUBO を次のように緩和することができます。
#
# :::{math}
# :label: ws-qp
# \min_{\boldsymbol{c} \in [0, 1]^n} \boldsymbol{c}^\top \Sigma \boldsymbol{c} + \boldsymbol{\mu}^\top \boldsymbol{c}
# :::
#
# これは凸二次計画問題（QP）であり、最適解 $\boldsymbol{c}^\ast$ は古典最適化手法で効率的に求めることができます。不定な二次形式を持つ QUBO に対する半正定値計画（SDP）緩和と丸めについては、{cite:t}`10.22331/q-2021-06-17-479`をご覧ください。
#
# ### Continuous Warm-Start QAOA
#
# 式{eq}`ws-qp`の最適解 $\boldsymbol{c}^\ast$ を、次のように初期状態に埋め込みます。
#
# :::{math}
# :label: ws-initial-state
# \vert \phi^\ast \rangle
# = \bigotimes_{i=0}^{n-1} \hat{R}_Y (\theta_i) \vert 0 \rangle.
# :::
#
# $\theta_i = 2 \mathrm{arcsin} \sqrt{c_i^\ast}$ とすると、量子ビット $i$ で $\vert 1 \rangle$ を測定する確率は $\sin^2(\theta_i/2)=c_i^\ast$ です。
#
# 標準 QAOA では、一般にミキサーハミルトニアン $\hat{H}_M = - \sum_i X_i$ を用い、その基底状態 $\bigotimes_{i=0}^{n-1} \vert + \rangle = \vert + \rangle^{\otimes n}$ を初期状態とします。ウォームスタートの場合にも式{eq}`ws-initial-state`を基底状態とするように、各量子ビットのミキサーハミルトニアンを次のように変更します。
#
# :::{math}
# :label: ws-mixer
# \hat{H}_{M, i}^{(\mathrm{ws})}
# = \left( \begin{array}{cc}
# 2 c_i^\ast -1 & - 2 \sqrt{c_i^\ast (1 - c_i^\ast)} \\
# - 2 \sqrt{c_i^\ast (1 - c_i^\ast)} & 1 - 2 c_i^\ast
# \end{array} \right)
# = -\sin \theta_i \hat{X} - \cos \theta_i \hat{Z}.
# :::
#
# このハミルトニアンの基底状態は $\hat{R}_Y (\theta_i) \vert 0 \rangle$ で、固有値は $-1$ です。したがって、全体のミキサー $\hat{H}_M^{(\mathrm{ws})} = \sum_i \hat{H}_{M, i}^{(\mathrm{ws})}$ の基底状態は式{eq}`ws-initial-state`で、固有値は $-n$ です。ブロッホ球上では、標準 QAOA のミキサーは $x$ 軸周りの回転を生成し、WS-QAOA のミキサーは $(-\sin \theta_i, 0, -\cos \theta_i)$ を軸とする回転を生成します。
#
# ミキサーハミルトニアンによる時間発展演算子は $e^{-i \beta_k \hat{H}_M^{(\mathrm{ws})}}$ です。各量子ビットに作用する演算子は、単一量子ビット回転を用いて次のように表すことができます。
#
# :::{math}
# :label: ws-mixer-evolution
# e^{-i \beta_k \hat{H}_{M, i}^{(\mathrm{ws})}}
# = \hat{R}_Y (\theta_i) \hat{R}_Z (-2\beta_k) \hat{R}_Y (- \theta_i).
# :::
#
# この構成には到達可能性の課題があります。$c_i^\ast = 0$ の場合、$\theta_i = 0$ なので、$\vert \phi_i^\ast \rangle = \vert 0 \rangle$ であり、さらにミキサーは $\hat{H}_{M, i}^{(\mathrm{ws})} = - \hat{Z}_i$ となります。コストハミルトニアンも $\hat{Z}_i, \hat{Z}_i \hat{Z}_j$ だけから構成されている場合、$\hat{Z} \vert 0 \rangle = \vert 0 \rangle$ であることから、その量子ビットは常に $\vert 0 \rangle$ となります。
#
# 式{eq}`ws-qubo`の最適解を $\boldsymbol{d}^\ast$ とします。もし $c_i^\ast = 0$ であるのに $d_i^\ast = 1$ の場合、真の最適解に到達することはできません。$c_i^\ast = 1$ であるのに $d_i^\ast = 0$ の場合も同様です。
#
# この到達可能性の課題に対処するため、{cite:t}`10.22331/q-2021-06-17-479`では正則化パラメータ $\epsilon \in [0, 0.5]$ を導入し、回転角を次のように計算することにします。
#
# :::{math}
# :label: ws-regularization
# \theta_i
# = \left\{ \begin{array}{ll}
# 2 \mathrm{arcsin} (\sqrt{c_i^\ast}) & \mathrm{if} \ c_i^\ast \in [\epsilon, 1 -\epsilon] \\
# 2 \mathrm{arcsin} (\sqrt{\epsilon}) & \mathrm{if} \ c_i^\ast \leq \epsilon \\
# 2 \mathrm{arcsin} (\sqrt{1-\epsilon}) & \mathrm{if} \ c_i^\ast \geq 1 - \epsilon
# \end{array} \right.
# :::
#
# $c_i^\ast$ が $[\epsilon, 1-\epsilon]$ の範囲内ならそのまま使い、範囲外なら近い方の端点 $\epsilon$ または $1-\epsilon$ に置き換えます。$c_i^\ast$ が 0 に近い場合でも、$x_i=1$ を測定する確率は $\epsilon$ 以上になります。
#
# $\epsilon=0$ では正則化を行わないため、上述の到達可能性の課題が残ります。$\epsilon=0.5$ ではすべての量子ビットで $\theta_i=\pi/2$ となり、$\hat{H}_{M,i}^{(\mathrm{ws})}=-X_i$ となります。このとき、初期状態とミキサーは標準 QAOA のものに戻ります。

# %% [markdown]
# ## 実装
#
# それでは、これまで説明してきた WS-QAOA を、Qamomile で実装しましょう。
#
# ### 連続緩和 QP を解く
#
# QAOA へのウォームスタート初期状態を準備するために、式{eq}`ws-qp`で定義される連続緩和問題を解きます。ここでは SciPy の L-BFGS-B 法を用い、$0 \leq c_i \leq 1$ の範囲で目的関数を最小化します。
#
# 二値変数について成立する恒等式 $x_i^2=x_i$ は、連続変数については一般に成立しません。そのため、JijModeling で定義した二値目的関数をそのまま連続緩和するのではなく、元の $\Sigma$ と $\boldsymbol{\mu}$ を用いた二次目的関数を最適化します。

# %%
qp_result = minimize(
    fun=lambda c: float(c @ Sigma @ c + mu @ c),
    x0=np.full(n, 0.5, dtype=float),
    jac=lambda c: 2.0 * Sigma @ c + mu,
    bounds=[(0.0, 1.0)] * n,
    method="L-BFGS-B",
    options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 1000},
)

if not qp_result.success:
    raise RuntimeError(f"QP solver failed: {qp_result.message}")

c_star = np.clip(qp_result.x, 0.0, 1.0)
qp_energy = float(c_star @ Sigma @ c_star + mu @ c_star)

print("QP status :", qp_result.message)
print("c*        :", np.round(c_star, 6))
print("f(c*)     :", qp_energy)

# %% [markdown]
# ### 正則化パラメータの導入と初期分布の作成
#
# 正則化パラメータ $\epsilon$ を設定し、先ほど求めた $c_i^\ast$ を $[\epsilon, 1-\epsilon]$ の範囲に収めます。次に、式{eq}`ws-regularization`を用い、各量子ビットの回転角を計算します。
#
# 上述の通り、$\epsilon = 0.5$ の場合には、ウォームスタート QAOA は標準 QAOA に一致します。ここでは、$$0.0 \leq \epsilon < 0.5$$ に限定して、ウォームスタート QAOA の有効性を検証することにしましょう。

# %%
epsilon = 0.10

if not (0.0 <= epsilon < 0.5):
    raise ValueError("epsilon must satisfy 0 <= epsilon < 0.5")

c_tilde = np.clip(c_star, epsilon, 1.0 - epsilon)
thetas = 2.0 * np.arcsin(np.sqrt(c_tilde))
theta_binding = [float(value) for value in thetas]

uniform_probabilities = np.full(len(all_bits), 1.0 / len(all_bits), dtype=float)
warm_probabilities = np.prod(
    np.where(all_bits == 1, c_tilde[None, :], 1.0 - c_tilde[None, :]),
    axis=1,
)

assert np.isclose(uniform_probabilities.sum(), 1.0)
assert np.isclose(warm_probabilities.sum(), 1.0)

standard_initial_optimum_probability = float(uniform_probabilities[optimal_mask].sum())
warm_initial_optimum_probability = float(warm_probabilities[optimal_mask].sum())
standard_initial_mean_energy = float(uniform_probabilities @ exact_energies)
warm_initial_mean_energy = float(warm_probabilities @ exact_energies)

print("epsilon   :", epsilon)
print("c_tilde   :", np.round(c_tilde, 6))
print("theta     :", np.round(thetas, 6))

initial_summary = pd.DataFrame(
    {
        "initial mean energy": [
            standard_initial_mean_energy,
            warm_initial_mean_energy,
            warm_initial_mean_energy,
        ],
        "initial mean optimality gap": [
            standard_initial_mean_energy - exact_energy,
            warm_initial_mean_energy - exact_energy,
            warm_initial_mean_energy - exact_energy,
        ],
        "initial P(optimum)": [
            standard_initial_optimum_probability,
            warm_initial_optimum_probability,
            warm_initial_optimum_probability,
        ],
    },
    index=[
        "Standard QAOA",
        "Warm initial state + X mixer",
        "Continuous WS-QAOA",
    ],
)

display(initial_summary.round(6))

# %% [markdown]
# ### Qamomile を用いたバイナリモデル・イジングモデルの生成
#
# 先ほど JijModeling で生成した OMMX インスタンスを `QAOAConverter` に渡し、Qamomile のバイナリモデルを取得します。さらに `to_ising()` を呼び出すことで、スピン変数を用いた表現であるイジングモデルに変換します。量子回路で用いるコストハミルトニアンからは、グローバル位相にしか影響しない定数項を除きます。
#
# 全64通りのビット列について、変換後のバイナリモデルのエネルギーが元の目的関数の値と一致することも確認します。

# %%
# Convert the OMMX instance into a Qamomile binary model.
converter = QAOAConverter(instance)
binary_model = converter.model
spin_model = binary_model.to_ising()
cost_hamiltonian = spin_model.hamiltonian - qm.Hamiltonian.identity(
    spin_model.constant, num_qubits=n
)

assert binary_model.num_variables == n
assert spin_model.num_variables == n
# Verify all 2**n bitstrings against the original objective.
model_energies = np.array(
    [binary_model.energy(bits.tolist()) for bits in all_bits],
    dtype=float,
)
assert np.allclose(model_energies, exact_energies, atol=1e-12, rtol=0.0)
max_energy_error = float(np.max(np.abs(model_energies - exact_energies)))

print("Binary model vartype :", binary_model.vartype)
print("Number of qubits     :", spin_model.num_variables)
print("Maximum energy error :", max_energy_error)
print(
    "Ising linear terms   :",
    {
        indices[0]: value
        for indices, value in spin_model.coefficients.items()
        if len(indices) == 1
    },
)
print(
    "Ising quadratic terms:",
    {
        indices: value
        for indices, value in spin_model.coefficients.items()
        if len(indices) == 2
    },
)
print("Ising constant       :", spin_model.constant)


# %% [markdown]
# ### 量子カーネルの実装
#
# ここでは、各層で同じコスト演算を使う3種類の QAOA を比較します。
#
# 1. **標準 QAOA**：一様重ね合わせと X ミキサーを使用する手法
# 2. **Warm initial state + X mixer**：ウォームスタート初期状態と X ミキサーを使用する手法
# 3. **Continuous WS-QAOA**：ウォームスタート初期状態と、それに対応したミキサーを使用する手法
#
# 標準 QAOA には、Qamomile が提供する `QAOAConverter` を使用します。これにより、標準的な回路の構成を自分で記述する必要がなくなります。一方、2 つのウォームスタート手法については、初期状態およびミキサーをどのように変更するかを明確にするため、量子カーネルを明示的に実装します。
#
# なお、本記事ではミキサーハミルトニアンを $\hat{H}_M=-\sum_i X_i$ と定義しています。一方、Qamomile の標準 QAOA では $\sum_i X_i$ に対応する符号規約が用いられるため、標準 QAOA を実行する際には $\beta$ の符号を反転して渡します。
#
# 2 つ目の回路では、初期状態のみを式{eq}`ws-initial-state`のウォームスタート状態に置き換えます。


# %%
@qm.qkernel
def warm_initial_only_qaoa_sampling(
    layers: qm.Const[qm.Int],
    hamiltonian: qm.Const[qm.Observable],
    thetas: qm.Const[qm.Vector[qm.Real, size]],  # noqa: F821
    gammas: qm.Param[qm.Vector[qm.Real, layers]],  # noqa: F821
    betas: qm.Param[qm.Vector[qm.Real, layers]],  # noqa: F821
    size: qm.Const[qm.Int],
) -> qm.Shot[qm.Bits[size]]:  # noqa: F821
    q = qm.qubits(size)

    for i in range(size):
        q = qm.ry(q, thetas[i], target=i)

    for layer in range(layers):
        q = ising_cost(q, hamiltonian, gammas[layer])
        q = x_mixer(q, size, -betas[layer])

    return qm.measure(q)


# %% [markdown]
# Continuous WS-QAOA では、X ミキサーも式{eq}`ws-mixer`のミキサーに置き換えます。その時間発展は式{eq}`ws-mixer-evolution`で与えられます。


# %%
@qm.qkernel
def continuous_ws_qaoa_sampling(
    layers: qm.Const[qm.Int],
    hamiltonian: qm.Const[qm.Observable],
    thetas: qm.Const[qm.Vector[qm.Real, size]],  # noqa: F821
    gammas: qm.Param[qm.Vector[qm.Real, layers]],  # noqa: F821
    betas: qm.Param[qm.Vector[qm.Real, layers]],  # noqa: F821
    size: qm.Const[qm.Int],
) -> qm.Shot[qm.Bits[size]]:  # noqa: F821
    q = qm.qubits(size)

    for i in range(size):
        q = qm.ry(q, thetas[i], target=i)

    for layer in range(layers):
        q = ising_cost(q, hamiltonian, gammas[layer])

        for i in range(size):
            q = qm.ry(q, -thetas[i], target=i)
            q = qm.rz(q, -2.0 * betas[layer], target=i)
            q = qm.ry(q, thetas[i], target=i)

    return qm.measure(q)


# %% [markdown]
# $\epsilon=0.5$（$\theta_i=\pi/2$）では、2 つのウォームスタート回路は標準 QAOA と同じ初期状態とミキサーに戻ります。ここでは `qm.Reference()` で 2 つのウォームスタート回路を同じ乱数シードで実行し、$p=1,2$ のテスト角度で各ビット列の測定回数が一致することを確認します。

# %%
reference = qm.Reference()
simulator_seed = 901
run_equivalence_check = True


def counts_at_half_epsilon(kernel, layers):
    return qm.run(
        kernel,
        on=reference,
        layers=layers,
        hamiltonian=cost_hamiltonian,
        size=n,
        thetas=(float(np.pi / 2.0),) * n,
        parameters={"gammas": (0.37,) * layers, "betas": (-0.41,) * layers},
        shots=512,
        seed=simulator_seed,
    ).result.counts


if run_equivalence_check:
    for sanity_p in (1, 2):
        initial_only_counts = counts_at_half_epsilon(
            warm_initial_only_qaoa_sampling, sanity_p
        )
        continuous_counts = counts_at_half_epsilon(continuous_ws_qaoa_sampling, sanity_p)
        assert initial_only_counts == continuous_counts
        print(
            f"At epsilon=0.5, the two warm-start circuits give the same counts for p={sanity_p}."
        )

# %% [markdown]
# 標準 QAOA の回路と 2 つのウォームスタートカーネルを、`qm.Reference()` で実行できるようコンパイルします。

# %%
p = 2

# Built-in standard QAOA baseline.
standard_executable = qm.compile(converter.program(layers=p), to=reference)
initial_only_executable = qm.compile(
    warm_initial_only_qaoa_sampling,
    to=reference,
    layers=p,
    hamiltonian=cost_hamiltonian,
    thetas=tuple(theta_binding),
    size=n,
)
continuous_executable = qm.compile(
    continuous_ws_qaoa_sampling,
    to=reference,
    layers=p,
    hamiltonian=cost_hamiltonian,
    thetas=tuple(theta_binding),
    size=n,
)

print(f"Compilation finished: n={n}, p={p}")

# %% [markdown]
# 3 手法で共通の初期角度と、COBYLA の設定を行います。

# %%
METHOD_STANDARD = "Standard QAOA"
METHOD_INITIAL_ONLY = "Warm initial state + X mixer"
METHOD_CONTINUOUS = "Continuous WS-QAOA"

sample_shots = 1 if docs_test_mode else 512
optimizer_options = {"maxiter": 100}
if docs_test_mode:
    # COBYLA requires a budget of at least the parameter count plus two.
    optimizer_options.update(maxiter=2 * p + 2, f_target=float("inf"))
optimizer_seed = 900

rng = np.random.default_rng(optimizer_seed)
shared_initial_params = np.concatenate(
    [
        rng.uniform(0.0, np.pi, p),
        rng.uniform(-np.pi, np.pi, p),
    ]
)

print("shared initial gammas:", np.round(shared_initial_params[:p], 6))
print("shared initial betas :", np.round(shared_initial_params[p:], 6))
print("sample_shots         :", sample_shots)
print("maxiter              :", optimizer_options["maxiter"])


# Check whether the published experimental settings are used.
published_sigma = (
    np.diag([2.00, 1.80, 1.60, 1.70, 1.90, 1.50])
    + np.diag([0.40, 0.30, 0.20, 0.35, 0.25], k=1)
    + np.diag([0.40, 0.30, 0.20, 0.35, 0.25], k=-1)
)

published_mu = np.array(
    [-0.976, -3.226, -1.900, -2.714, -1.638, -2.790]
)

is_published_settings = (
    not docs_test_mode
    and n == 6
    and np.array_equal(Sigma, published_sigma)
    and np.array_equal(mu, published_mu)
    and epsilon == 0.10
    and p == 2
    and sample_shots == 512
    and optimizer_options == {"maxiter": 100}
    and optimizer_seed == 900
    and simulator_seed == 901
)


# %% [markdown]
# ## 結果
#
# QAOA の層を適用する前の期待エネルギーは、初期状態の表に示したとおり、一様重ね合わせでは $-0.62200$、2 つのウォームスタート手法で共通の初期状態では $-2.50552$ です。
#
# 3 手法で共通の初期角度を使って 2 層を適用した後のサンプル平均エネルギーを比較し、各手法の QAOA パラメータを個別に最適化します。`qm.run()` で得たサンプルを `converter.decode()` でデコードし、その平均エネルギーを古典最適化手法 COBYLA に渡します。


# %%
def sampled_mean_energy(params, executable, method_name):
    gammas = [float(value) for value in params[:p]]
    betas = [float(value) for value in params[p:]]

    # The built-in QAOA mixer uses the opposite beta
    # convention from H_M = -sum_i X_i in this article.
    run_betas = (
        [-beta for beta in betas]
        if method_name == METHOD_STANDARD
        else betas
    )

    record = qm.run(
        executable,
        on=reference,
        shots=sample_shots,
        seed=simulator_seed,
        parameters={
            "gammas": tuple(gammas),
            "betas": tuple(run_betas),
        },
    )

    samples = converter.decode(record)
    objectives = samples.objectives
    assert len(objectives) == sample_shots

    lowest = samples.best_feasible
    previous = lowest_samples.get(method_name)
    if previous is None or lowest.objective < previous.objective:
        lowest_samples[method_name] = lowest

    mean_energy = fmean(objectives.values())
    cost_histories[method_name].append(mean_energy)
    return mean_energy

cost_histories = {
    METHOD_STANDARD: [],
    METHOD_INITIAL_ONLY: [],
    METHOD_CONTINUOUS: [],
}

optimization_specs = [
    (METHOD_STANDARD, standard_executable),
    (METHOD_INITIAL_ONLY, initial_only_executable),
    (METHOD_CONTINUOUS, continuous_executable),
]

optimization_results = {}
lowest_samples = {}

for method_name, executable in optimization_specs:
    result = minimize(
        sampled_mean_energy,
        shared_initial_params.copy(),
        args=(executable, method_name),
        method="COBYLA",
        options=optimizer_options,
    )
    assert len(cost_histories[method_name]) == result.nfev
    if docs_test_mode:
        assert result.nfev == 1

    optimization_results[method_name] = result
    lowest = lowest_samples[method_name]
    x_values = lowest.extract_decision_variables("x")
    sampled_bits = [int(x_values[(i,)]) for i in range(n)]

    print()
    print(method_name)
    print("  message :", result.message)
    print("  nfev    :", result.nfev)
    print("  estimate:", result.fun)
    print("  lowest sampled energy:", round(lowest.objective, 6))
    print("  lowest-energy bits   :", sampled_bits)
    print("  gammas  :", np.round(result.x[:p], 6))
    print("  betas   :", np.round(result.x[p:], 6))

    # All three methods must sample an exact optimal bitstring
    # under the published experimental settings.
    if is_published_settings:
        assert np.isclose(
            lowest.objective,
            exact_energy,
            atol=1e-10,
            rtol=0.0,
        ), f"{method_name} did not sample the exact optimal energy."

        assert np.any(
            np.all(optimal_bits == sampled_bits, axis=1)
        ), f"{method_name} did not sample an exact optimal bitstring."


# Validate the reported optimization results in normal execution.
if not docs_test_mode:
    best_mean_energies = {
        method_name: float(np.min(history))
        for method_name, history in cost_histories.items()
    }

    standard_mean = best_mean_energies[METHOD_STANDARD]
    initial_only_mean = best_mean_energies[METHOD_INITIAL_ONLY]
    continuous_mean = best_mean_energies[METHOD_CONTINUOUS]

    if is_published_settings:
        # Validate the ranking under the published settings.
        assert continuous_mean < standard_mean, (
            "Continuous WS-QAOA must outperform standard QAOA."
        )
        assert continuous_mean < initial_only_mean, (
            "Continuous WS-QAOA must outperform the warm initial state "
            "with the X mixer."
        )

        print("Optimization result checks passed.")

    else:
        print("Ranking checks skipped for non-default settings.")

    print()
    print("Best sampled mean energies:")

    for method_name, energy in best_mean_energies.items():
        print(f"  {method_name}: {energy:.6f}")


# %% [markdown]
# 最後に、評価ごとのサンプル平均エネルギーと、その評価までの最良値をそれぞれ描画します。

# %%
if not docs_test_mode:
    plt.figure(figsize=(9, 4))
    for method_name, history in cost_histories.items():
        plt.plot(np.arange(1, len(history) + 1), history, label=method_name)
    plt.axhline(exact_energy, linestyle="--", label="exact binary optimum")
    plt.xlabel("objective evaluation")
    plt.ylabel("sampled mean energy")
    plt.title("Raw optimization histories")
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(9, 4))
    for method_name, history in cost_histories.items():
        best_so_far = np.minimum.accumulate(np.asarray(history, dtype=float))
        plt.plot(np.arange(1, len(history) + 1), best_so_far, label=method_name)
    plt.axhline(exact_energy, linestyle="--", label="exact binary optimum")
    plt.xlabel("objective evaluation")
    plt.ylabel("best sampled mean energy so far")
    plt.title("Best-so-far optimization histories")
    plt.legend()
    plt.tight_layout()
    plt.show()

# %% [markdown]
# 本チュートリアルのデフォルト設定では、Continuous WS-QAOA の最良サンプル平均エネルギーが最も低くなりました。ただし、正則化パラメータやその他の実験設定によっては、3 手法のエネルギー順位が変化する可能性があります。

# %% [markdown]
# ## まとめ
#
# {cite:t}`10.22331/q-2021-06-17-479`が提案したウォームスタート QAOA を Qamomile で実装しました。
#
# * 3 手法とも、厳密解と同じ最適ビット列（エネルギー $-3.73$）をサンプリングしました。
# * 初期状態に合わせてミキサーを構成することで、ウォームスタート状態がミキサーハミルトニアンの基底状態となります。
