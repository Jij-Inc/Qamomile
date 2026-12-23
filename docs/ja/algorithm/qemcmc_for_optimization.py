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
# # 組合せ最適化のための量子強化型マルコフ連鎖モンテカルロ法
#
# このノートブックでは、{cite:p}`10.48550/arXiv.2602.06171`で提案された、量子強化型マルコフ連鎖モンテカルロ法(Quantum-enhanced Markov Chain Monte Carlo: QeMCMC)を応用した最適化手法をQamomileで実装します。この手法では、量子回路による候補状態の生成に、動的なウォームスタートとパラレルテンパリング(レプリカ交換法)を組み合わせ、低エネルギーの解を探索します。具体例として最大独立集合問題(Maximum Independent Set: MIS)を取り上げ、JijModelingとOMMXを用いた数理モデルの構築、Qamomileによる量子回路の実装、古典的な受理・棄却処理とレプリカ交換、そして最適化結果の評価を行います。なお、QeMCMCの基本原理や先行研究については、既存の[QeMCMCの記事](qe_mcmc.ipynb)も合わせてご覧ください。

# %%
# QamomileとJijModelingをインストールします。
# # !pip install qamomile "jijmodeling>=2,<3" networkx matplotlib

# %%
from __future__ import annotations

import os

import jijmodeling as jm
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from IPython.display import display
from matplotlib.lines import Line2D

import qamomile as qm
from qamomile.optimization import BinaryModel
from qamomile.stdlib import ising_cost

docs_test_mode = os.environ.get("QAMOMILE_DOCS_TEST") == "1"

# %% [markdown]
# ## 背景
#
# ### 組合せ最適化と量子コンピューティング
#
# 組合せ最適化は、量子コンピューティングの重要な応用分野の一つです。古典アルゴリズムに対し、大幅な高速化をもたらす可能性のある量子最適化アルゴリズムが、広く研究されてきました。その代表例に、量子近似最適化アルゴリズム(QAOA)があります{cite:p}`10.48550/arXiv.1411.4028`。しかし、現行の量子ハードウェアにはノイズがあるため、使用できる量子ビット数や回路の深さには制限があります。
#
# QAOAを改良する方法として、初期状態を古典最適化から求めるウォームスタート技法などが提案されてきました。しかしウォームスタートQAOAは、初期状態として準備された解に強く依存することが知られています。初期に与えられた解の周辺に探索が偏るために、良い初期解が与えられればその周囲を詳しく探索できる一方で、エネルギー障壁を超えた先にあるより良い解へ移動しにくくなる可能性を持ちます。
#
# ### MCMCを用いた組合せ最適化
#
# 組合せ最適化問題の目的関数をエネルギー $E(\mathbf{s})$ として表現すると、最適化は低エネルギー状態の探索とみなすことができます。
#
# マルコフ連鎖モンテカルロ法 (Markov Chain Monte Carlo: MCMC) では、現在の状態 $\mathbf{s}$ から新たな候補状態 $\mathbf{s}'$ を生成し、受理・棄却の判定を繰り返すことで状態空間を探索します。ここで状態とは、マルコフ連鎖が各反復で保持している解のことであり、本チュートリアルで扱う二値最適化問題では、古典的なビット列 $\mathbf{s}\in\{0,1\}^n$ に対応します。
#
# MCMCを用いてボルツマン分布に従うサンプリングを行う場合、温度が低いほど低エネルギー状態が得られやすくなるため、最適化に利用することができます。
#
#
# ### 先行研究: QeMCMC
#
# QeMCMC は、量子回路を MCMC の候補状態の生成に用いる手法です{cite:p}`10.1038/s41586-023-06095-4`。基本原理や実装の詳細については、[QeMCMC の記事](https://jij-inc-qamomile.readthedocs-hosted.com/latest/ja/algorithm/qe-mcmc/)をご覧ください。
#
# ここでは、以降の説明に必要な数式を導入します。現在のビット列を $\mathbf{s}$、候補となるビット列を $\mathbf{s}'$ とすると、量子回路 $U=e^{-iHt}$ による提案確率は
#
# $$
# Q(\mathbf{s}' \vert \mathbf{s})
# = \vert \langle \mathbf{s}' \vert U \vert \mathbf{s} \rangle \vert^2
# $$
#
# です。提案確率が対称である場合、Metropolis–Hastings法における候補状態の採択確率は
#
# $$
# A(\mathbf{s}' \vert \mathbf{s})
# = \min \left[ 1, e^{-\Delta E / T} \right]
# $$ (eq:qemcmc-acceptance)
#
# となります。ここで $\Delta E=E(\mathbf{s}')-E(\mathbf{s})$ はエネルギー差、$T$ は温度です。提案確率が非対称な場合には、一般に提案確率の比による補正が必要となります。
#
# 従来の QeMCMC では、時間発展を生成するハミルトニアンとして
#
# $$
# H
# = (1-\kappa)\alpha H_\mathrm{prob}
# + \kappa H_\mathrm{mix}
# $$
#
# を用います。ここで $H_\mathrm{prob}$ は問題のエネルギーを表現するハミルトニアン、$H_\mathrm{mix}=\sum_i X_i$ はミキサーハミルトニアンです。$\alpha=\|H_\mathrm{mix}\|_F/\|H_\mathrm{prob}\|_F$ は規格化定数、$\kappa$ は2つの項の重みを調整するパラメータ、$t$ は時間発展の時間です。

# %% [markdown]
# ## 問題設定
#
# 最大独立集合問題(Maximum Independent Set: MIS)は、グラフにおいて互いに辺で結ばれていない頂点の集合(独立集合)のうち、頂点数が最大となるものを求める組合せ最適化問題です。
#
# このノートブックでは、3行6列、合計18頂点からなるグリッドグラフを考えます。このグリッドグラフは、水平方向に隣接する頂点を組み合わせることで、互いに頂点を共有しない9組のペアに分割できます。独立集合では各ペアから最大1頂点しか選択できないため、独立集合の大きさは最大9となります。一方、チェッカーボード状に頂点を選択すれば、実際に9頂点の独立集合を構成できます。したがって、この問題の厳密な最適値は9となります。

# %%
# 18-node graph: 3 x 6 grid
n_rows = 3
n_cols = 6
n = n_rows * n_cols

edges = []
for row in range(n_rows):
    for col in range(n_cols):
        node = row * n_cols + col
        if col + 1 < n_cols:
            edges.append((node, node + 1))
        if row + 1 < n_rows:
            edges.append((node, node + n_cols))

# %% [markdown]
# 生成したグラフを、可視化してみましょう。

# %%
graph = nx.Graph()
graph.add_nodes_from(range(n))
graph.add_edges_from(edges)

# Shared vertex positions for the instance and solution plots.
positions = {
    row * n_cols + col: (col, -row)
    for row in range(n_rows)
    for col in range(n_cols)
}

fig, ax = plt.subplots(figsize=(9, 5))

nx.draw_networkx_edges(
    graph,
    pos=positions,
    ax=ax,
    edge_color="#888888",
    width=1.5,
)

# All input vertices use a neutral appearance.
nx.draw_networkx_nodes(
    graph,
    pos=positions,
    ax=ax,
    node_size=850,
    node_color="#D9D9D9",
    edgecolors="#444444",
    linewidths=1.8,
)

nx.draw_networkx_labels(
    graph,
    pos=positions,
    ax=ax,
    font_size=11,
    font_color="#222222",
)

ax.set_title("18-node MIS instance: 3 x 6 grid graph", fontsize=14)
ax.set_xlim(-0.6, n_cols - 0.4)
ax.set_ylim(-n_rows + 0.4, 0.6)
ax.set_aspect("equal")
ax.axis("off")
fig.tight_layout()
plt.show()

# %% [markdown]
# このグリッドグラフのMISを、数理最適化モデラーの[JijModeling](https://jij-inc-jijmodeling-tutorials-ja.readthedocs-hosted.com/ja/latest/introduction.html)で定式化します。各頂点$i$に対して二値変数$x_i\in\{0,1\}$を導入し、頂点を選択する場合を$x_i=1$とします。
#
# $$
# \begin{aligned}
# \max_{\boldsymbol{x}}\quad &\sum_{i\in V}x_i \\
# \mathrm{subject\ to}\quad &x_i x_j=0 \qquad \forall (i,j)\in E, \\
# &x_i\in\{0,1\}.
# \end{aligned}
# $$
#
# 二値変数において、$x_i x_j=0$は$x_i+x_j\leq 1$と等価ですが、ここでは余分なスラック変数を導入せずに制約なし二値変数二次最適化問題(Quadratic Unconstrained Binary Optimization: QUBO)に変換できるよう、前者の等式制約を用います。
#
# `formulation.eval({})`で[OMMX](https://jij-inc.github.io/ommx/ja/introduction.html)のインスタンスを生成します。頂点数と辺の情報は定式化時に与えているため、インスタンスデータは空の辞書です。JijModelingからOMMXを介してQamomileにモデルを渡す例として、[QAOAによるグラフ分割](qaoa_graph_partition.ipynb)の記事もご覧ください。

# %%
# One binary variable per vertex and one constraint per edge.
formulation = jm.Problem(
    "Maximum Independent Set",
    sense=jm.ProblemSense.MAXIMIZE,
)
x = formulation.BinaryVar("x", shape=(n,))
formulation += x.sum()

for i, j in edges:
    formulation += formulation.Constraint(
        f"edge ({i},{j})",
        x[i] * x[j] == 0,
    )

display(formulation)
instance = formulation.eval({})

# Record the OMMX ID -> vertex mapping before penalty conversion.
variables_df = instance.decision_variables_df
assert len(variables_df) == n
assert len(instance.constraints_df) == len(edges)
id_to_vertex = {
    int(variable_id): int(subscripts[0])
    for variable_id, subscripts in variables_df["subscripts"].items()
}
assert set(id_to_vertex.values()) == set(range(n))
assert len(id_to_vertex) == n

print("Number of vertices    =", n)
print("Number of edges       =", len(edges))
print("Number of variables   =", len(variables_df))
print("Number of constraints =", len(instance.constraints_df))

# %% [markdown]
# ## アルゴリズム
#
# 従来のQeMCMC {cite:p}`10.1038/s41586-023-06095-4`の「量子回路を提案分布生成器として用いる」という考え方を継承し、これを組合せ最適化に応用し、基底状態を効率よく探索する方法を提案したのが{cite:p}`10.48550/arXiv.2602.06171`です。
#
# ### MCMC提案の量子回路
#
# 先ほどの$H_\mathrm{prob}$の部分を、組合せ最適化問題をイジングハミルトニアンで表現したものに置き換えます。
#
# $$
# H
# = (1 - \kappa) \alpha H_\mathrm{cost} + \kappa H_\mathrm{mix}
# $$
#
# すると
#
# $$
# U
# = e^{-it\{(1-\kappa) \alpha H_\mathrm{cost} + \kappa H_\mathrm{mix}\}}
# \underbrace{\approx}_{\mathrm{Trotter \ decomposition}} e^{-it \kappa H_\mathrm{mix}} e^{-it(1-\kappa) \alpha H_\mathrm{cost}}
# $$
#
# となります。トロッター分解は、一般に可換でない複数のハミルトニアンの和による時間発展を、各ハミルトニアンによる時間発展の積で近似する手法です。トロッター分解の詳細や Qamomile を用いた実装については、[Suzuki–Trotter 分解によるハミルトニアンシミュレーション](https://jij-inc-qamomile.readthedocs-hosted.com/latest/ja/algorithm/hamiltonian-simulation/) をご覧ください。
#
# ここでは、時間発展を 2 つの同じトロッターステップに分割することで
#
# $$
# e^{-itH}
# \approx \left(e^{-i\beta H_\mathrm{mix}} e^{-i\gamma H_\mathrm{cost}} \right)^2, \quad
# \left( \gamma = \frac{t}{2} (1 - \kappa) \alpha, \ \beta = \frac{t}{2} \kappa \right)
# $$ (eq:qeopt-qaoa-p2)
#
# のように整理できます。これはp = 2のQAOAに似た量子回路に他なりません。
#
# ### ウォームスタート
#
# これまで説明してきたQeMCMCと異なり、{cite:p}`10.48550/arXiv.2602.06171`では、現在の受理された状態$\vert \mathbf{s}_k \rangle$をウォームスタートにします。ウォームスタートQAOAの詳細については、{cite:t}`10.22331/q-2021-06-17-479`をご覧ください。
#
# 正則化パラメータ$0 < \epsilon < 1/2$を導入し、次のようにソフトニングを行います。
#
# $$
# \tilde{s}_i
# = \left\{ \begin{array}{ll}
# \epsilon & s_i = 0 \\
# 1 - \epsilon & s_i = 1
# \end{array} \right.
# $$
#
# これを用い、角度を$\theta_i = 2 \mathrm{arcsin} \sqrt{\tilde{s}_i}$のようにすることで、この状態に対応した量子状態
#
# $$
# \vert \psi_\mathrm{WS} (s_k) \rangle
# = \bigotimes_i R_y (\theta_i) \vert 0 \rangle
# $$
#
# を作成します。WS-QAOAのときと同様、ミキサーもこれに合わせて変更を行います。具体的には
#
# $$
# H_{\mathrm{mix}, i}^{(\mathrm{WS})}
# = - \sin \theta_i X_i - \cos \theta_i Z_i
# $$
#
# のようにすることで、$\vert \psi_\mathrm{WS} \rangle$がミキサーの基底状態になります。従って、{cite:p}`10.48550/arXiv.2602.06171`では各反復で現在の状態$s_k$が変更するたびに$\theta_i (s_k)$が変化し、それに合わせて初期状態とミキサーの変更も行います。つまりこの提案は、WS-QAOAをマルコフ連鎖の動的な生成器として扱うと言えるでしょう。
#
# ### パラレルテンパリング(レプリカ交換法)
#
# 背景で紹介したパラレルテンパリングについて、具体的な状態交換の方法を説明します。異なる温度$T_r$を持つ複数のマルコフ連鎖を用意し、それぞれをレプリカと呼びます。候補状態の採択確率の式{eq}`eq:qemcmc-acceptance`から、高温ではエネルギーの増加を伴う遷移も採択されやすく、低温では低エネルギー状態が優先されることがわかります。異なる温度のレプリカ間で状態を確率的に交換することで、これらの探索を組み合わせます。
#
# レプリカ$r, r'$の交換確率は、次のように与えられます。
#
# $$
# A_\mathrm{exchange} (\mathbf{s}_r, \mathbf{s}_{r'})
# = \min \left[ 1, \exp \left\{ \left( \frac{1}{T_r} - \frac{1}{T_{r'}} \right) (E(\mathbf{s}_{r}) - E(\mathbf{s}_{r'})) \right\} \right]
# $$
#
# ### アルゴリズムの流れ
#
# ここまでの話から、{cite:p}`10.48550/arXiv.2602.06171`で提案されたアルゴリズムの流れをまとめます。
#
# 1. QAOAの$\beta, \gamma$、ウォームスタートのための正則化パラメータ$\epsilon$、各レプリカの温度$T_r \ (r = 1, 2, \dots, R)$を決める。
# 2. 複数の温度のレプリカを初期化する。
# 3. 各レプリカの現在の解$\mathbf{s}_k^{(r)}$から、$\vert \psi_\mathrm{WS}(\mathbf{s}_k^{(r)}) \rangle$を作り、対応するウォームスタートミキサーを設定する。
# 4. $p = 2$のQAOAに似た量子回路を実行し、多数の候補を生成する。
# 5. 量子回路から得られた測定結果をエネルギーの低い順に並べ、あるエネルギー以下の測定結果から、候補状態を1つ選択します。
# 6. エネルギー差とレプリカの温度に基づく、Metropolis型のヒューリスティックな受理判定を行うことで、候補状態を受理するかを決定します。
# 7. 一定のステップ間隔で、隣接する温度のレプリカ間の状態を交換する。
# 8. 3-7を繰り返す
#
# ステップ6の部分では、低エネルギー候補のフィルタリングにより、提案分布が非対称になります。このため、ステップ6の処理は厳密なMetropolis-Hastings法ではありません。本実装では提案確率の非対称性に対する補正を行わないため、詳細釣り合いは保証されないことに注意が必要です。
#
# この手法では浅い量子回路を反復することで、最適解の発見を目指す手法になっていることがわかります。また、標準的なウォームスタートQAOAとは異なり、初期に準備するウォームスタート状態も固定されていません。QeMCMCによる解の探索に任せるだけでなく、反復ごとにウォームスタート状態を作り直すことで、良い解へと近づいていくイメージです。

# %% [markdown]
# ## 実装
#
# ここまで説明してきた、QeMCMCを組合せ最適化計算に応用した手法を、Qamomileで実装しましょう。
#
# ### 各種パラメータの設定
#
# 以降のスクリプトで用いるパラメータを初期化します。
#
# * `penalty`: MISをQUBOにしたときのペナルティ項の係数
# * `epsilon`: ウォームスタートに用いる正則化パラメータを、$0 < \epsilon< 0.5$の範囲で指定
# * `gamma, beta`: 式{eq}`eq:qeopt-qaoa-p2`で定義されるQAOAに似た回路のパラメータ
# * `shots`: 量子回路の測定回数
# * `top_k`: 低エネルギー状態のうち候補として抽出する個数。$1 \leq$ `top_k` $\leq$ `shots`を満たす整数を指定します。ただし、境界値と同じエネルギーを持つ測定結果も含むため、候補数がtop_kを超える場合があります。
# * `num_replicas`: レプリカ交換法に用いるレプリカの個数。2 以上の整数を指定
# * `temperatures`: 各レプリカの温度。全て有限かつ正の値とし、その個数は `num_replicas` と一致する必要がある
# * `swap_interval`: レプリカ交換を行うステップ数。1 以上の整数を指定
# * `max_iterations`: 最大反復回数

# %%
# Seed the classical search and the simulator runs.
rng = np.random.default_rng(42)

# MIS penalty
penalty = 2.0
assert penalty > 1.0, (
    "The MIS penalty must be greater than 1.0."
)

# Warm-start / QAOA-like proposal parameters
epsilon = 0.25
gamma = 0.70
beta = 0.40

# Validate the warm-start regularization parameter.
if not 0.0 < epsilon < 0.5:
    raise ValueError(
        f"epsilon must satisfy 0 < epsilon < 0.5 "
        f"(epsilon={epsilon})."
    )

# Multi-shot low-energy selection
shots = 1 if docs_test_mode else 128
top_k = 1 if docs_test_mode else 10
# Validate sampling and filtering parameters.
if shots < 1:
    raise ValueError("shots must be at least 1.")

if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)):
    raise TypeError("top_k must be an integer.")

if not 1 <= top_k <= shots:
    raise ValueError(
        f"top_k must satisfy 1 <= top_k <= shots "
        f"(top_k={top_k}, shots={shots})."
    )

# Parallel tempering

# Parallel tempering
num_replicas = 2 if docs_test_mode else 5

# Validate the number of replicas.
if isinstance(num_replicas, (bool, np.bool_)) or not isinstance(
    num_replicas, (int, np.integer)
):
    raise TypeError("num_replicas must be an integer.")

if num_replicas < 2:
    raise ValueError("num_replicas must be at least 2.")

# Generate and validate replica temperatures.
try:
    temperatures = np.asarray(
        np.geomspace(0.05, 2.0, num_replicas), dtype=float
    )
except (TypeError, ValueError) as exc:
    raise ValueError(
        "temperatures must be valid numeric temperatures."
    ) from exc

if temperatures.shape != (num_replicas,):
    raise ValueError(
        "temperatures must contain one temperature per replica."
    )

if not np.all(np.isfinite(temperatures)) or not np.all(temperatures > 0):
    raise ValueError(
        "temperatures must be finite and strictly positive."
    )

# Validate the replica-exchange interval.
swap_interval = 1

if isinstance(swap_interval, (bool, np.bool_)) or not isinstance(
    swap_interval, (int, np.integer)
):
    raise TypeError("swap_interval must be an integer.")

if swap_interval < 1:
    raise ValueError("swap_interval must be at least 1.")

max_iterations = 1 if docs_test_mode else 20

print("docs test mode =", docs_test_mode)
print("n              =", n)
print("number edges   =", len(edges))
print("shots          =", shots)
print("num replicas   =", num_replicas)
print("max iterations =", max_iterations)
print("temperatures   =", temperatures)

# %% [markdown]
# ### イジングハミルトニアンの生成
#
# 先ほど定式化したMISの各制約条件を、OMMXを用いてペナルティ項として目的関数に組み込みます。最大化の目的関数の符号を反転し、二値変数の性質$(x_i x_j)^2=x_i x_j$を利用することで、次のQUBOを得ます。
#
# $$
# H_\mathrm{QUBO}
# = - \sum_{i \in V} x_i
# + \lambda \sum_{(i,j) \in E} x_i x_j
# $$
#
# $x_i=(1-Z_i)/2$を代入すると、イジングハミルトニアンは
#
# $$
# H_\mathrm{Ising}
# = C
# + \sum_i \left(\frac{1}{2}-\frac{\lambda d_i}{4}\right) Z_i
# + \frac{\lambda}{4}\sum_{(i,j)\in E} Z_i Z_j
# $$
#
# となります。ここで$d_i$は頂点$i$の次数であり、定数項は$C=-n/2+\lambda|E|/4$です。今回の問題では$n=18$、$|E|=27$、$\lambda=2$であるため、$C=4.5$となります。
#
# 提案回路で使用するハミルトニアンからこの定数項を取り除いても、すべての状態のエネルギーが一律に変化するだけなので、状態間のエネルギー差は維持されます。また、量子回路の時間発展にはグローバル位相を与えるだけであり、測定確率にも影響しません。
#
# 本実装では、OMMXの`to_hubo()`にペナルティ係数を指定し、得られた係数をQamomileの`BinaryModel.from_hubo()`に渡します。OMMXの変数IDをグラフの頂点番号に対応付けたうえで、`to_ising()`によってイジング模型に変換します。元のエネルギーのスケールを維持するため、ハミルトニアンの規格化は行いません。

# %%
# Convert the OMMX instance to a penalized binary polynomial.
# Evaluate again so the original constrained instance remains unchanged.
penalty_instance = formulation.eval({})
assert penalty_instance.decision_variables_df["subscripts"].to_dict() == (
    variables_df["subscripts"].to_dict()
)
hubo, hubo_constant = penalty_instance.to_hubo(
    uniform_penalty_weight=penalty,
)

# Relabel OMMX IDs by graph vertex number, preserving the coefficients.
vertex_hubo = {
    tuple(sorted(id_to_vertex[int(variable_id)] for variable_id in term)): coefficient
    for term, coefficient in hubo.items()
}
binary_model = BinaryModel.from_hubo(
    vertex_hubo,
    constant=hubo_constant,
    variables=range(n),
)
spin_model = binary_model.to_ising()

assert binary_model.num_variables == n
assert binary_model.variables == tuple(range(n))
assert binary_model.order == 2
assert spin_model.num_variables == n

# Omit the constant term in the quantum proposal circuit.
cost_hamiltonian = spin_model.hamiltonian - qm.Hamiltonian.identity(
    spin_model.constant,
    num_qubits=n,
)

print("Number of qubits =", cost_hamiltonian.num_qubits)
print("Number of terms  =", len(cost_hamiltonian.terms))
print("Ising constant   =", spin_model.constant)

# %% [markdown]
# 生成されたハミルトニアンが、定数項を除く意図したQUBOを正しく表現していることを、以下の係数比較によって検証します。

# %% tags=["hide-cell"]
# Analytical reference coefficients (validation only).
degree = np.array([graph.degree[i] for i in range(n)], dtype=int)
expected_constant = float(-n / 2.0 + penalty * len(edges) / 4.0)
expected_terms = {
    (i,): float(0.5 - penalty * degree[i] / 4.0)
    for i in range(n)
}
expected_terms.update({
    tuple(sorted((i, j))): float(penalty / 4.0)
    for i, j in edges
})

# Inspect the actual Hamiltonian that will be passed to qm.compile.
actual_terms = {}
for word, coefficient in dict(cost_hamiltonian.terms).items():
    factors = getattr(word, "factors", word)
    assert all(factor.pauli.value == "Z" for factor in factors)
    indices = tuple(sorted(factor.index for factor in factors))
    assert np.isclose(complex(coefficient).imag, 0.0, atol=1e-12, rtol=0.0)
    actual_terms[indices] = (
        actual_terms.get(indices, 0.0) + float(complex(coefficient).real)
    )

assert cost_hamiltonian.num_qubits == n
assert np.isclose(spin_model.constant, expected_constant, atol=1e-12, rtol=0.0)
assert np.isclose(cost_hamiltonian.constant, 0.0, atol=1e-12, rtol=0.0)
for term in set(actual_terms) | set(expected_terms):
    assert np.isclose(
        actual_terms.get(term, 0.0),
        expected_terms.get(term, 0.0),
        atol=1e-12,
        rtol=0.0,
    ), f"Proposal Hamiltonian coefficient mismatch: {term}"

print("Proposal Hamiltonian coefficient checks passed.")
print("Constant offset =", expected_constant)

# %% [markdown]
# ### 探索の停止条件
#
# 問題設定で説明したように、今回のグリッドグラフの最大独立集合は9頂点からなります。ペナルティ係数$\lambda>1$のもとでは、隣接頂点を同時に選択した状態からその一方を除くことでQUBOエネルギーを減少させられるため、QUBOの最適解も独立集合となります。したがって、QUBOの最適エネルギーは$-9$です。本実装では、この既知の最適エネルギーを探索の停止条件として使用します。

# %%
# One exact optimum for a 3 x 6 grid.
exact_state = np.zeros(n, dtype=int)

for row in range(n_rows):
    for col in range(n_cols):
        if (row + col) % 2 == 0:
            exact_state[row * n_cols + col] = 1

# Use the known optimal energy as the stopping criterion.
exact_energy = float(-exact_state.sum())

print("known optimum energy =", exact_energy)
print("MIS size             =", int(exact_state.sum()))

# %% [markdown]
# 代表的なビット列を用いて、QUBO、バイナリモデル、イジング模型、および提案回路用ハミルトニアンのエネルギーの整合性を検証します。

# %% tags=["hide-cell"]
zero_state = np.zeros(n, dtype=int)

edge_state = np.zeros(n, dtype=int)
i, j = edges[0]
edge_state[i] = 1
edge_state[j] = 1

test_cases = [
    ("all-zero", zero_state, 0.0),
    ("edge endpoints", edge_state, penalty - 2.0),
    ("checkerboard", exact_state, -9.0),
]

for name, bits, expected_energy in test_cases:
    # Independent reference: the intended MIS QUBO.
    qubo_energy = float(
        -bits.sum()
        + penalty * sum(bits[i] * bits[j] for i, j in edges)
    )

    binary_energy = float(binary_model.energy(bits.tolist()))
    z = 1 - 2 * bits
    ising_energy = float(spin_model.energy(z.tolist()))

    # Evaluate the actual proposal Hamiltonian.
    circuit_energy = float(
        complex(cost_hamiltonian.constant).real
    ) + sum(
        coefficient * float(np.prod(z[list(indices)]))
        for indices, coefficient in actual_terms.items()
    )

    assert np.isclose(
        qubo_energy, expected_energy,
        atol=1e-12, rtol=0.0,
    ), name

    assert np.isclose(
        binary_energy, qubo_energy,
        atol=1e-12, rtol=0.0,
    ), name

    assert np.isclose(
        ising_energy, qubo_energy,
        atol=1e-12, rtol=0.0,
    ), name

    assert np.isclose(
        circuit_energy + expected_constant,
        qubo_energy,
        atol=1e-12, rtol=0.0,
    ), name

    print(
        f"{name:15s}: QUBO={qubo_energy:6.2f}, "
        f"Binary={binary_energy:6.2f}, "
        f"Ising={ising_energy:6.2f}, "
        f"Circuit={circuit_energy:6.2f}"
    )

print("QUBO/Ising/Hamiltonian checks passed.")
print("one optimum =", np.flatnonzero(exact_state).tolist())

# %% [markdown]
# ### 量子カーネルの実装
#
# 各レプリカが現在保持しているビット列 $\mathbf{s}$ から回転角 $\theta_i$ を計算し、ウォームスタート初期状態を準備します。


# %%
@qm.qkernel
def marshall_warm_qaoa_sampling(
    width: qm.Const[qm.Int],
    hamiltonian: qm.Const[qm.Observable],
    thetas: qm.Param[qm.Vector[qm.Real, width]],  # noqa: F821
    gamma: qm.Param[qm.Real],
    beta: qm.Param[qm.Real],
) -> qm.Shot[qm.Bits[width]]:  # noqa: F821
    q = qm.qubits(width)

    # Warm-start initial state
    for i in range(width):
        q = qm.ry(q, thetas[i], target=i)

    # p = 2, gamma_1 = gamma_2 = gamma, beta_1 = beta_2 = beta
    q = ising_cost(q, hamiltonian, gamma)
    for i in range(width):
        q = qm.ry(q, -thetas[i], target=i)
        q = qm.rz(q, -2.0 * beta, target=i)
        q = qm.ry(q, thetas[i], target=i)

    q = ising_cost(q, hamiltonian, gamma)
    for i in range(width):
        q = qm.ry(q, -thetas[i], target=i)
        q = qm.rz(q, -2.0 * beta, target=i)
        q = qm.ry(q, thetas[i], target=i)

    return qm.measure(q)


# %% tags=["hide-cell"]
# Qubit 1 stays in |0>, so the ZZ cost acts as Z on qubit 0.
# Starting from |+>, two layers of Rz(pi/4) then Rx(-pi/2) give <Z> = -1/2.
check_result = qm.run(
    marshall_warm_qaoa_sampling,
    on=qm.Reference(),
    width=2,
    hamiltonian=qm.Z(0) * qm.Z(1),
    parameters={"thetas": (np.pi / 2, 0.0), "gamma": np.pi / 8, "beta": np.pi / 4},
    shots=1 if docs_test_mode else 2048,
    seed=42,
).result

assert set(check_result.counts) <= {(0, 0), (1, 0)}

# Statistical accuracy is checked only in normal reader runs.
if not docs_test_mode:
    assert abs(check_result.probability((1, 0)) - 0.75) < 0.05



# %% [markdown]
# ### 量子回路のコンパイル
#
# 先ほど定義した量子カーネルを、Qamomileの内蔵シミュレーター`qm.Reference()`で実行するためにコンパイルしましょう。ただし、量子ビット数`width`とOMMXから生成・検証した`cost_hamiltonian`は固定し、`thetas`, `gamma`, `beta`は柔軟に変更できるパラメータとして使えるようにします。

# %%
executor = qm.Reference()
executable = qm.compile(
    marshall_warm_qaoa_sampling,
    to=executor.target,
    width=n,
    hamiltonian=cost_hamiltonian,
)

print("Compiled for qm.Reference().")

# %% [markdown]
# ### 各レプリカの初期状態の準備
#
# レプリカ交換のために、`num_replicas`個のランダムな初期ビット列を生成します。またここで生成された初期状態のエネルギーを計算し、この時点でどのレプリカが一番低エネルギーかを記録します。

# %%
replica_states = [rng.integers(0, 2, size=n) for _ in range(num_replicas)]
replica_energies = np.array(
    [
        -state.sum() + penalty * sum(state[i] * state[j] for i, j in edges)
        for state in replica_states
    ],
    dtype=float,
)

best_replica = int(np.argmin(replica_energies))
best_state = replica_states[best_replica].copy()
best_energy = float(replica_energies[best_replica])

# Store the best-so-far curve and every temperature slot after each full iteration.
history_best = [best_energy]
history_replicas = [replica_energies.copy()]

print("initial energies =", replica_energies.tolist())
print("initial best     =", best_energy)

# %% [markdown]
# ### メインループ
#
# ここまでで準備したものを用い、アルゴリズムのメインループを組み立てましょう。各レプリカでは、現在の状態からウォームスタート初期状態とミキサーを構成し、QAOAに似た量子回路を実行して複数の候補をサンプリングします。得られた測定結果をエネルギーの低い順に並べ、エネルギーが第`top_k`位の値以下の測定結果をすべて残し、その中から候補状態を1つ選びます。このとき、同じエネルギーを持つ測定結果も残すため、選別後の候補数は`top_k`を超える場合があります。
#
# 次に、選択した候補状態に対して、レプリカの温度とエネルギー差に基づくヒューリスティックなMetropolis型の受理判定を行います。候補状態が受理された場合には現在状態を更新し、次の反復におけるウォームスタートの初期状態として使用します。一方、棄却された場合には現在状態を維持します。
#
# なお、状態に依存するウォームスタートと低エネルギー候補の選別によって、実効的な提案分布は非対称になり得ます。本実装では提案確率の比を考慮しないため、詳細釣り合いは保証されません。
#
# すべてのレプリカの更新後には、隣接する温度のレプリカ間で状態の交換を試みます。

# %%
for iteration in range(1, max_iterations + 1):
    # ----- Local QeMCMC-inspired update for every replica -----
    for r in range(num_replicas):
        state = replica_states[r]
        current_energy = float(replica_energies[r])
        temperature = float(temperatures[r])

        # Dynamic warm start from the currently accepted state.
        soft = np.where(state == 0, epsilon, 1.0 - epsilon)
        thetas = (2.0 * np.arcsin(np.sqrt(soft))).tolist()

        sample_result = qm.run(
            executable,
            on=executor,
            shots=shots,
            seed=int(rng.integers(2**31)),
            parameters={
                "thetas": tuple(thetas),
                "gamma": gamma,
                "beta": beta,
            },
        ).result

        # Preserve multiplicity of measured bitstrings.
        shot_states = np.asarray([
            outcome
            for outcome, count in sample_result.counts.items()
            for _ in range(count)
        ])
        assert shot_states.shape == (shots, n), "Expected one n-bit outcome per shot."
        assert np.isin(shot_states, [0, 1]).all(), "Measurement outcomes must be binary."
        shot_states = shot_states.astype(int, copy=False)

        shot_energies = np.array(
            [
                -bits.sum() + penalty * sum(bits[i] * bits[j] for i, j in edges)
                for bits in shot_states
            ],
            dtype=float,
        )

        # Keep the low-energy tail. Include all ties at the top_k cutoff.
        sorted_energy = np.sort(shot_energies)
        cutoff_energy = sorted_energy[top_k - 1]
        pool_indices = np.flatnonzero(shot_energies <= cutoff_energy)
        proposal_index = int(rng.choice(pool_indices))
        proposal_state = shot_states[proposal_index].copy()
        proposal_energy = float(shot_energies[proposal_index])

        # Heuristic Metropolis step (effective Q is asymmetric after filtering).
        delta_energy = proposal_energy - current_energy
        if delta_energy <= 0.0:
            acceptance = 1.0
        else:
            acceptance = np.exp(-delta_energy / temperature)

        if rng.random() < acceptance:
            replica_states[r] = proposal_state
            replica_energies[r] = proposal_energy

        if replica_energies[r] < best_energy:
            best_energy = float(replica_energies[r])
            best_state = replica_states[r].copy()

    # ----- Replica exchange: alternate even / odd neighboring pairs -----
    if iteration % swap_interval == 0:
        start = (iteration // swap_interval - 1) % 2

        for i in range(start, num_replicas - 1, 2):
            j = i + 1
            log_ratio = (1.0 / temperatures[i] - 1.0 / temperatures[j]) * (
                replica_energies[i] - replica_energies[j]
            )
            swap_acceptance = 1.0 if log_ratio >= 0.0 else np.exp(log_ratio)

            if rng.random() < swap_acceptance:
                replica_states[i], replica_states[j] = (
                    replica_states[j].copy(),
                    replica_states[i].copy(),
                )
                replica_energies[i], replica_energies[j] = (
                    replica_energies[j],
                    replica_energies[i],
                )

    history_best.append(best_energy)
    history_replicas.append(replica_energies.copy())

    print(
        f"iter={iteration:2d}  cold={replica_energies[0]:6.1f}  best={best_energy:5.1f}"
    )

    if best_energy <= exact_energy + 1e-12:
        print("Reached the exact optimum.")
        break

# %% [markdown]
# ## 結果
#
# 得られた最良のビット列からQUBOエネルギーを再計算し、記録された最良エネルギーと一致することを確認します。また、選択された頂点が独立集合を構成しているかを調べます。既知の最適エネルギー$-9$に到達した場合には、独立集合が9頂点からなることも検証します。

# %%
# Recompute the QUBO energy of the best solution.
best_qubo_energy = float(
    -best_state.sum()
    + penalty * sum(
        best_state[i] * best_state[j]
        for i, j in edges
    )
)

# The stored best energy must match the actual QUBO energy.
assert np.isclose(best_qubo_energy, best_energy)
assert best_energy >= exact_energy - 1e-12, (
    "The best energy is below the known optimum."
)

# Check independence and the number of selected vertices.
selected_vertices = np.flatnonzero(best_state).tolist()

feasible = all(
    not (best_state[i] == 1 and best_state[j] == 1)
    for i, j in edges
)

# Validate optimal solutions only when the run reaches the optimum.
if best_energy <= exact_energy + 1e-12:
    assert np.isclose(best_energy, -9.0, atol=1e-12, rtol=0.0)
    assert feasible, "The best solution is not an independent set."
    assert len(selected_vertices) == 9, (
        "The optimal independent set must contain nine vertices."
    )

print("best energy       =", best_energy)
print("recomputed energy =", best_qubo_energy)
print("known optimum     =", exact_energy)
print("best bitstring    =", best_state.tolist())
print("selected vertices =", selected_vertices)
print("independent set?  =", feasible)
print("matches optimum?  =", np.isclose(best_energy, exact_energy))

# %% [markdown]
# 各反復において、各レプリカがどのようなエネルギー状態を遷移する様子を可視化しましょう。

# %%

history_replicas_array = np.asarray(history_replicas)

fig, ax = plt.subplots(figsize=(11, 6))

# Sequential colors ordered from cold to hot.
colors = plt.get_cmap("Blues")(
    np.linspace(0.40, 0.95, num_replicas)
)

# Optimization trajectory of every temperature slot.
for r, color in enumerate(colors):
    ax.plot(
        history_replicas_array[:, r],
        color=color,
        linewidth=2.0,
        alpha=0.9,
        label=f"replica {r} (T={temperatures[r]:.3f})",
        zorder=2,
    )

# Best solution found anywhere up to each iteration.
ax.plot(
    history_best,
    color="tab:red",
    linewidth=3.0,
    linestyle="-",
    label="best found",
    zorder=4,
)

# Known optimum for the 3 x 6 grid.
ax.axhline(
    exact_energy,
    color="black",
    linestyle="--",
    linewidth=2.2,
    label="known optimum",
    zorder=5,
)

# Increase text sizes for readability in rendered documentation.
ax.set_xlabel("iteration", fontsize=14)
ax.set_ylabel("QUBO energy", fontsize=14)
ax.set_title("Optimization history of all replicas", fontsize=15)
ax.tick_params(axis="both", labelsize=12)

ax.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    fontsize=12,
    frameon=True,
)

ax.grid(alpha=0.25)
fig.tight_layout()
plt.show()


# %% [markdown]
# 図に示した実行では、5回目の反復で最良エネルギーが既知の最適値$-9$に達しました。最後に、求まった解がどのようなグラフかを見てみましょう。

# %%
# Classify vertices using the optimized bitstring.
selected_nodes = [i for i in range(n) if best_state[i] == 1]
unselected_nodes = [i for i in range(n) if best_state[i] == 0]

fig, ax = plt.subplots(figsize=(9, 5))

# Same edges and positions as the input graph.
nx.draw_networkx_edges(
    graph,
    pos=positions,
    ax=ax,
    edge_color="#888888",
    width=1.5,
)

# Unselected (0): red-outlined hollow circles.
nx.draw_networkx_nodes(
    graph,
    pos=positions,
    nodelist=unselected_nodes,
    ax=ax,
    node_size=850,
    node_color="white",
    edgecolors="#C63D3D",
    linewidths=2.5,
    node_shape="o",
)

# Selected (1): filled blue circles.
nx.draw_networkx_nodes(
    graph,
    pos=positions,
    nodelist=selected_nodes,
    ax=ax,
    node_size=850,
    node_color="#2166AC",
    edgecolors="#173A63",
    linewidths=1.8,
    node_shape="o",
)

# Use readable label colors on each background.
nx.draw_networkx_labels(
    graph,
    pos=positions,
    labels={i: str(i) for i in unselected_nodes},
    ax=ax,
    font_size=11,
    font_color="#222222",
)

nx.draw_networkx_labels(
    graph,
    pos=positions,
    labels={i: str(i) for i in selected_nodes},
    ax=ax,
    font_size=11,
    font_color="white",
)

# Legend matching the visual encoding.
legend_handles = [
    Line2D(
        [0], [0],
        marker="o",
        linestyle="None",
        markerfacecolor="#2166AC",
        markeredgecolor="#173A63",
        markersize=12,
        label="selected (1)",
    ),
    Line2D(
        [0], [0],
        marker="o",
        linestyle="None",
        markerfacecolor="white",
        markeredgecolor="#C63D3D",
        markeredgewidth=2,
        markersize=12,
        label="unselected (0)",
    ),
]

ax.legend(
    handles=legend_handles,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.03),
    ncol=2,
    frameon=False,
    fontsize=11,
)

ax.set_title(
    f"Best candidate: |S| = {len(selected_nodes)}, E = {best_energy:.1f}",
    fontsize=14,
)
ax.set_xlim(-0.6, n_cols - 0.4)
ax.set_ylim(-n_rows + 0.4, 0.6)
ax.set_aspect("equal")
ax.axis("off")
fig.tight_layout()
plt.show()


# %% [markdown]
# 最適値に到達すると、チェッカーボード状に頂点が選択されます。乱数や反復回数によっては、最適値に到達しない場合もあります。

# %% [markdown]
# ## まとめ
#
# * 従来のQeMCMCとウォームスタートQAOA・レプリカ交換法を組合せた{cite:p}`10.48550/arXiv.2602.06171`をご紹介しました。
# * 量子回路を用いて解を直接生成するのではなく、浅い量子回路を解の提案分布生成器として用いる手法です。
# * 各反復後に得られた解を、次の反復でのウォームスタート初期状態とすることで、最適解探索を改善することができます。
# * Qamomileには`ising_cost`関数があり、これにより$e^{-i H_\mathrm{Ising} t}$を容易に生成することができます。
# * JijModelingでMISの目的関数と制約条件を直接定式化し、OMMXを介してQamomileのバイナリモデルを構築しました。
# * 元のペナルティ係数を維持し、提案回路で使用するハミルトニアンが定数項を除いて元のQUBOと等価であることを検証します。
