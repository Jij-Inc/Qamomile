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
# tags: [algorithm, sample-based]
# ---
#
# # サンプルベース量子クリロフ対角化法（SKQD）
#
# このノートブックでは、Qamomileでサンプルベース量子クリロフ対角化法（SKQD）を実装し、8スピンのXXZ鎖の基底状態エネルギーを推定します。複数の時刻でスピン鎖を測定し、得られたビット列から次元の小さいハミルトニアンを構成して、古典計算機で対角化します。

# %%
# pipで最新版のQamomileをインストールします。
# # !pip install qamomile

# %%
from __future__ import annotations

import itertools
import os

import matplotlib.pyplot as plt
import numpy as np

import qamomile as qm
from qamomile.stdlib import suzuki_trotter

docs_test_mode = os.environ.get("QAMOMILE_DOCS_TEST") == "1"

# %% [markdown]
# ## 背景
#
# 量子化学や多体物理学の基本的な課題の一つは、系がとり得る最低のエネルギー（基底状態エネルギー）を求めることです。これはハミルトニアンの最小固有値です。
#
# スピン$\tfrac{1}{2}$の粒子が$n$個並ぶ鎖を考えます。各スピンを1量子ビットで表すと、状態空間の次元は$N=2^n$です。$N$通りのスピン配置のうち、ごく一部だけを使って基底状態エネルギーを推定できるでしょうか。
#
# **サンプルベース量子対角化法**（SQD）では、測定で得たビット列をもとに、古典計算機での対角化に使う計算基底状態を選びます。[Quantum Selected Configuration Interaction（QSCI）の例](qsci.ipynb)でも、この方法を使います。ただし、入力状態での出現確率が低い配置は見落としやすくなります。
#
# **クリロフ量子対角化法**（KQD）では、同じ参照状態を等間隔に選んだ各時刻まで時間発展させます。こうして得た状態が張る部分空間でハミルトニアンを対角化します。これらの状態は互いに直交するとは限らないため、標準的なKQDでは、状態間のハミルトニアンの行列要素に加えて、状態間の重なりも必要です。
#
# [Yuら](https://doi.org/10.48550/arXiv.2501.09702)が提案した**SKQD**は、この2つの考え方を組み合わせた手法です。時間発展によって、参照状態では観測しにくい配置が現れやすくなることがあります。各時刻の状態を計算基底で測定し、得られたビット列から重複を除くと、それぞれに対応する計算基底状態は正規直交系をなします。これを基底として古典計算機で対角化するため、異なる時刻の状態間の重なりを測定する必要はありません。
#
# 基底状態を$|g\rangle$とし、ビット列$x_1,x_2,\ldots$を重み$|\langle x_j|g\rangle|^2$の大きい順に並べます。SKQDが特に有望なのは、参照状態が$|g\rangle$と十分な重なりを持ち、上位$L$個のビット列に重みのほとんどが集中している場合です。
#
# $$
# \sum_{j=1}^{L}|\langle x_j|g\rangle|^2\approx 1,\qquad L\ll N.
# $$
#
# 推定精度は、これらのビット列のうちどれを実際に観測できるかに依存します。

# %% [markdown]
# ## 問題設定
#
# 開放境界条件のもとで、$n$個のスピンが並ぶ1次元鎖を考えます。$i$は鎖に沿って付けたサイト番号です。パウリ演算子$X_i$、$Y_i$、$Z_i$は、それぞれサイト$i$のスピンの$x$、$y$、$z$成分に対応します。XXZハミルトニアンでは、隣り合うスピンの同じ成分同士が結合します。結合の強さを$x$成分と$y$成分では$J_{xy}$、$z$成分では$J_z$とします。
#
# $$
# H=\sum_{i=0}^{n-2}\left[J_{xy}(X_iX_{i+1}+Y_iY_{i+1})+J_z Z_iZ_{i+1}\right].
# $$
#
# 隣り合うサイト間の結合を、左側のサイト番号が偶数か奇数かで2組に分けます。同じ組の結合はスピンを共有しません。この性質を利用して、時間発展を近似するときに各組の時間発展を別々に計算します。
#
# この例では、$n=8$、$J_{xy}=0.3$、$J_z=1$とします。

# %%
n_spins = 8
j_xy, j_z = 0.3, 1.0


def bond_layer(start):
    layer = qm.Hamiltonian.zero(num_qubits=n_spins)
    for i in range(start, n_spins - 1, 2):
        layer += j_xy * (qm.X(i) * qm.X(i + 1) + qm.Y(i) * qm.Y(i + 1))
        layer += j_z * qm.Z(i) * qm.Z(i + 1)
    return layer


layers = (bond_layer(0), bond_layer(1))
hamiltonian = layers[0] + layers[1]

# %% [markdown]
# この例では、$z$軸に対して上向きの状態を$|0\rangle$、下向きの状態を$|1\rangle$とします。上向きと下向きのスピンが交互に並んだ状態をネール状態と呼びます。今回は、サイト0が上向きのネール状態$|01010101\rangle$を参照状態として使います。
#
# この鎖は十分に小さいので、すべての計算基底状態を使ってハミルトニアンを対角化できます。

# %%
all_configs = tuple(itertools.product((0, 1), repeat=n_spins))
full_matrix = qm.linalg.subspace_hamiltonian(all_configs, hamiltonian)
assert full_matrix.shape == (2**n_spins, 2**n_spins)

full_energies, full_states = np.linalg.eigh(full_matrix)
exact_energy = full_energies[0]
ground_state = full_states[:, 0]
print(f"Exact ground-state energy: {exact_energy:.8f}")

# %% [markdown]
# このエネルギーを基準に、SKQDの推定値を評価します。

# %% [markdown]
# (skqd-algorithm)=
# ## アルゴリズム
#
# 観測したビット列から重複を除き、各ビット列に対応する行と列をハミルトニアンの行列から1つずつ選びます。
#
# **1. 参照状態を時間発展させる。** 時間刻み$\Delta t$と時刻数$d$を決めます。ネール状態$|\psi_0\rangle$を出発点として、$\hbar=1$の単位系で次の状態を準備します。
#
# $$
# |\psi_k\rangle=e^{-iHk\Delta t}|\psi_0\rangle,\qquad k=0,\ldots,d-1.
# $$
#
# **2. スピン配置を集める。** $d$個の時刻それぞれで、対応する状態を独立に$M$回準備し、その都度、計算基底で測定します。合計$dM$ショットで得たビット列から重複を除いた集合を$S$とします。各ビット列は1つの計算基底状態に対応し、$|S|\le dM$です。
#
# **3. 射影したハミルトニアンを対角化する。** 集合$S$に含まれるビット列$x,y$について、次の行列要素を計算します。
#
# $$
# (H_S)_{xy}=\langle x|H|y\rangle.
# $$
#
# $H_S$の最小固有値を$E_S$、$H$の基底状態エネルギーを$E_0$とします。行列要素を厳密に計算すると、[レイリー・リッツの原理](https://doi.org/10.1137/1.9781611970739)より$E_S\ge E_0$が成り立ちます。$S$に新しいビット列を加えると、$E_S$は下がるか、同じ値にとどまります。

# %% [markdown]
# ### エネルギー誤差は何で決まるか
#
# 基底状態での重みが大きい上位$L$個のビット列$x_1,\ldots,x_L$を考えます。その重みの合計を$\alpha_L=\sum_{j=1}^{L}|\langle x_j|g\rangle|^2$とします。$S$がこの$L$個をすべて含むとき、[Yuらの定理1](https://arxiv.org/pdf/2501.09702v3#page=3)とレイリー・リッツの原理から、次の不等式が得られます。
#
# $$
# 0\le E_S-E_0\le \sqrt{8}\,\|H\|\sqrt{1-\sqrt{\alpha_L}}.
# $$
#
# ここで、$\|H\|$は$H$の固有値の絶対値の最大値です。$H$を固定すると、$\alpha_L$が1に近づくにつれて、誤差の上界は0に近づきます。

# %% [markdown]
# ### 何ショットあれば十分か
#
# 上位$L$個のビット列のそれぞれについて、少なくとも1つの測定時刻で観測確率が共通の正の値$p_*$以上になると仮定します。その時刻はビット列ごとに異なってもかまいません。少なくとも1つを取りこぼす確率の許容値を$0<\eta<1$とします。[Yuらの式（S44）](https://arxiv.org/pdf/2501.09702v3#page=18)より、各時刻のショット数$M$が次の条件を満たせば、確率$1-\eta$以上で$L$個すべてを観測できます。
#
# $$
# M\ge \frac{\ln(L/\eta)}{p_*}.
# $$
#
# ショット数を増やすと、ビット列を取りこぼす確率は下がります。一方、$L$を固定したときのエネルギー誤差の上界は変わりません。
#
# **総ショット数を多項式で抑えられる条件** $H$の固有値を重複度も含めて小さい順に$E_0 \le E_1 \le \cdots \le E_{N-1}$と並べます。ここでショット数を評価する際には、基底状態が縮退していないこと、すなわち$E_0 < E_1$を仮定します。エネルギーギャップは$\Delta E_1 = E_1 - E_0$、スペクトル幅は$\Delta E_{N-1} = E_{N-1} - E_0$です。
#
# 目標精度と成功確率を固定します。量子ビット数$n$を増やしても、次の条件が成り立つ場合を考えます。
#
# - エネルギー誤差の上界が目標精度を満たすような$L$を、$n$の多項式で抑えられる。
# - エネルギーギャップをスペクトル幅で割った値、参照状態と基底状態の重なりの絶対値の二乗、上位$L$個の重みの最小値が、いずれも$n$の多項式の逆数以上である。
#
# 時間刻み$\Delta t$には、$\pi$をスペクトル幅で割った値を使います。時間発展が厳密な場合、[Yuらの解析](https://arxiv.org/pdf/2501.09702v3#page=3)によれば、$d$と$1/p_*$の両方を$n$の多項式で抑えられるように時刻数$d$を選べます。したがって、目標を達成するのに十分な総ショット数$dM$も$n$の多項式で抑えられます。
#
# このノートブックの回路では時間発展を近似します。そこで[結果](#skqd-result)の節では、上位$L$個のビット列がすべて得られたかどうかを直接確認します。

# %% [markdown]
# ## 実装
#
# ### ネール状態の準備と時間発展
#
# 量子ビットを0から数え、番号が奇数の量子ビットにXゲートを適用します。次に、時間発展を近似する同じステップを$k$回繰り返します。[2次の鈴木・トロッター分解](hamiltonian_simulation.ipynb)の1ステップでは、偶数の組で半ステップ、奇数の組で1ステップ、再び偶数の組で半ステップだけ時間発展させます。

# %%
step = suzuki_trotter(term_count=2, order=2, steps=1)


@qm.qkernel
def sample_chain(
    width: qm.Const[qm.Int],
    k: qm.Const[qm.Int],
    terms: qm.Const[qm.Vector[qm.Observable, 2]],
    dt: qm.Param[qm.Real],
) -> qm.Shot[qm.Bits[width]]:  # noqa: F821
    state = qm.qubits(width)
    for i in range(width // 2):
        state = qm.x(state, target=2 * i + 1)
    for _ in range(k):
        state = step(state, terms, dt)
    return qm.measure(state)


def chain_program(k):
    return qm.specialize(sample_chain, width=n_spins, k=k, terms=layers)


# %% [markdown]
# ### 各時刻でのサンプリング
#
# Qamomileの参照シミュレータを使い、時間刻みを$\Delta t=0.2$として、8つの時刻でそれぞれ256ショットずつ測定します。各時刻でビット列ごとの出現回数を記録した辞書のキーは、量子ビット順にビットを並べたタプルです。時刻0では、すべてのショットで`01010101`が得られるはずです。

# %%
dt = 0.2
num_times = 2 if docs_test_mode else 8
shots = 1 if docs_test_mode else 256
engine = qm.Reference()
counts_by_time = []

for k in range(num_times):
    artifact = qm.compile(chain_program(k), to=engine)
    record = qm.run(
        artifact, on=engine, parameters={"dt": dt}, shots=shots, seed=42 + k
    )
    counts = record.result.counts
    assert sum(counts.values()) == shots
    counts_by_time.append(counts)

reference_bits = tuple(i % 2 for i in range(n_spins))
assert counts_by_time[0] == {reference_bits: shots}

# %% [markdown]
# ### 観測した配置が張る部分空間での対角化
#
# 各時刻で得た配置を集合に追加していきます。時刻ごとに、それまでに得たビット列と元のハミルトニアンを`qm.linalg.solve_subspace`に渡します。戻り値の固有値配列の先頭がその部分空間での最低エネルギーです。

# %%
selected = set()
dimensions = []
energies = []

for counts in counts_by_time:
    selected.update(counts)
    eigenvalues, _ = qm.linalg.solve_subspace(sorted(selected), hamiltonian)
    dimensions.append(len(selected))
    energies.append(eigenvalues[0])

# %% [markdown]
# (skqd-result)=
# ## 結果
#
# 表の各行は、その時刻までの測定結果をすべて使って計算したものです。厳密解との差をエネルギー誤差$E_S-E_0$とし、相対誤差$|E_S-E_0|/|E_0|$は百分率で示します。

# %%
time_points = np.arange(1, num_times + 1)
errors = np.array(energies) - exact_energy
relative_errors = np.abs(errors) / abs(exact_energy)

assert dimensions[0] == 1
assert np.all(np.diff(dimensions) >= 0)
assert np.all(errors >= -1e-10)
assert np.all(np.diff(energies) <= 1e-10)
if not docs_test_mode:
    assert errors[-1] < errors[1] < errors[0]
    assert errors[-1] < 0.05
    assert relative_errors[3] >= 0.01 > relative_errors[4]
    assert np.isclose(relative_errors[-1], 0.00575, atol=5e-6, rtol=0)

print(
    "Time points  Total shots  Basis size  Energy estimate  Energy error  Relative error"
)
for d, size, energy, error, relative in zip(
    time_points, dimensions, energies, errors, relative_errors
):
    print(
        f"{d:11d}  {d * shots:11d}  {size:10d}  {energy:15.6f}  "
        f"{error:12.6f}  {relative:14.3%}"
    )

# %% [markdown]
# 時刻0では、256ショットすべてで同じ配置が得られます。次の時刻の測定結果を加えると、基底に使う配置は11通りに増え、エネルギー誤差は約0.85から約0.18に減ります。8つの時刻で観測した配置は全256通りのうち39通りです。エネルギー誤差は約0.045まで小さくなり、相対誤差は0.575%になります。
#
# この小さな鎖では、厳密に求めた基底状態$|g\rangle$を使って、観測した配置が基底状態の重みのどれだけを占めるかを確認できます。
#
# $$
# \text{Coverage}(S)=\sum_{x\in S}|\langle x|g\rangle|^2.
# $$

# %%
coverage = sum(
    abs(amplitude) ** 2
    for bits, amplitude in zip(all_configs, ground_state)
    if bits in selected
)
assert 0 <= coverage <= 1 + 1e-12
if not docs_test_mode:
    assert np.isclose(coverage, 0.9823, atol=5e-5, rtol=0)
print(f"Ground-state coverage ({len(selected)} configurations): {coverage:.2%}")

# %% [markdown]
# [アルゴリズム](#skqd-algorithm)の節で示したエネルギー誤差の上界を求めます。ここでは、厳密に求めた基底状態での重みが大きい順に、重みの合計が90%以上になるまでビット列を選びます。最後に選んだビット列と同じ重みを持つものもすべて含めます。

# %%
weights = np.abs(ground_state) ** 2
ranked = np.sort(weights)[::-1]
cutoff = ranked[np.searchsorted(np.cumsum(ranked), 0.90)]
tied = np.isclose(weights, cutoff, atol=1e-12, rtol=0)
leading = np.flatnonzero((weights > cutoff) | tied)

alpha_L = weights[leading].sum()
h_norm = np.max(np.abs(full_energies))
bound = np.sqrt(8) * h_norm * np.sqrt(1 - np.sqrt(alpha_L))

assert len(leading) == 12
assert np.isclose(alpha_L, 0.9319, atol=5e-5, rtol=0)
assert np.isclose(bound, 4.136, atol=5e-4, rtol=0)
print(f"L = {len(leading)}, alpha_L = {alpha_L:.2%}")
print(f"Energy error bound: {bound:.3f}")

# %% [markdown]
# 上位12個のビット列で、基底状態の重みの93.19%を占めています。これらのビット列をすべて観測できれば、エネルギー誤差は4.136以下になることが保証されます。
#
# それでは、実際の測定でこの12個のビット列がいつすべてそろったかを確認し、その時点以降のエネルギー誤差を上界と比較しましょう。

# %%
missing = {all_configs[j] for j in leading}
compared = []

for d, (counts, error) in enumerate(zip(counts_by_time, errors), start=1):
    missing.difference_update(counts)
    if not missing:
        assert error <= bound + 1e-10
        compared.append(d)
        print(f"d = {d} | Bound: {bound:.3f} | Error: {error:.6f}")

if not docs_test_mode:
    assert compared == [7, 8]
if missing:
    print("Some leading configurations are missing.")

# %% [markdown]
# 時刻数$d$ごとのエネルギー誤差と理論上の上界を比べてみましょう。縦軸は対数目盛です。

# %%
fig, ax = plt.subplots(figsize=(8.8, 4.6), layout="constrained")
ax.semilogy(
    time_points,
    errors,
    "o-",
    color="#0072b2",
    linewidth=2,
    label="Absolute energy error",
)
if compared:
    ax.axvspan(compared[0], num_times + 0.3, color="#fff3e5", zorder=0)
    ax.axvline(compared[0], color="#a94706", linestyle=":", zorder=1)
    ax.plot(
        compared,
        [bound] * len(compared),
        "o--",
        color="#a94706",
        linewidth=2,
        label=f"Theoretical upper bound ({bound:.3f})",
    )

ax.set(
    xticks=time_points,
    xlim=(0.7, num_times + 0.3),
    xlabel=r"Number of time points, $d$",
    ylabel=r"Absolute energy error, $E_S-E_0$",
)
ax.margins(y=0.12)
ticks = [0.03, 0.05, 0.1, 0.2, 0.5, 1, 2, 5]
ax.set_yticks(ticks, labels=[str(tick) for tick in ticks])
ax.minorticks_off()
ax.grid(axis="y", color="#dee6eb")
ax.spines[:].set_visible(False)
ax.tick_params(length=0, pad=7)
ax.legend(loc="upper left", ncols=2, fontsize=11, frameon=False, borderaxespad=2.2)
plt.show()

# %% [markdown]
# 青い実線はエネルギーの絶対誤差を、オレンジ色の水平な破線は理論上の上界（4.136）を示しています。$d=7$で上位12個のビット列が初めてすべてそろいました。オレンジ色で塗られた範囲では、この上界が保証されます。
#
# この例では、相対誤差1%を推定精度の目安とします。図のオレンジ色の範囲で保証されるのは、絶対誤差が4.136以下になることです。この上界を$|E_0|$で割ると、相対誤差の上界は約52.67%です。したがって、上位12個のビット列がすべてそろっても、相対誤差が1%を下回る保証はありません。
#
# 上位12個のビット列だけを使ってハミルトニアンを対角化すると、相対誤差は4.03%です。一方、$d=5$までに得られた31個のビット列には、上位12個のうち11個しか含まれていませんでしたが、相対誤差はすでに0.931%でした。
#
# :::{note}
# 上位$L$個のビット列をすべて観測しても、理論上の上界が許容誤差を上回り、目標精度を保証できない場合があります。実際の推定精度は、対象とするハミルトニアンや参照状態、測定で得られたビット列によって異なります。
# :::
#
# 時刻を1つ増やすたびに、総ショット数も256ずつ増えます。総ショット数を固定した場合に時刻数だけを増やす効果は、この比較からは分かりません。

# %% [markdown]
# ## まとめ
#
# このノートブックでは、QamomileでSKQDを実装し、8スピンのXXZ鎖の基底状態エネルギーを推定しました。
#
# - SKQDは、SQDとKQDの考え方を組み合わせた手法です。参照状態を異なる時刻まで時間発展させ、測定で得られたビット列をもとに部分空間を構成し、その部分空間でハミルトニアンを古典計算機で対角化します。
# - [Yuら](https://arxiv.org/pdf/2501.09702v3#page=3)は、厳密な時間発展のもとで上位$L$個のビット列を高い確率ですべて観測できる条件を示しています。これには、基底状態が縮退していないこと、その重みが少数の配置に集中していること、参照状態と基底状態の重なりが十分に大きいことが含まれます。今回は回路で時間発展を近似したため、上位12個のビット列がすべてそろい、エネルギー誤差の上界を適用できることを直接確認しました。
# - 推定精度は、どの配置を観測したかに依存します。今回は全256通りのうち39通りの配置を観測しました。これらの配置は基底状態の重みの98.23%を占め、基底状態エネルギーの推定値の絶対誤差は約0.045でした。
# - Qamomileでは、`suzuki_trotter`で時間発展を近似し、`qm.linalg.solve_subspace`で観測した配置が張る部分空間での対角化を行えます。
