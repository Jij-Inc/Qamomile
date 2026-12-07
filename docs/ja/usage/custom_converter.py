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
# # 独自のConverterの書き方
#
# `QAOAConverter`など、Qamomileの最適化手法は`Converter`のサブクラスとして提供されています。`Converter`は、最適化手法が満たすべき最低限のルールを定めます。このノートブックでは、ユーザーが自身で`Converter`のサブクラスを書く方法を説明します。例として、再帰的QAOA（RQAOA）を実装し、MaxCut問題を解きます。

# %%
# pipで最新版のQamomileをインストールします。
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
# ## Converterが提供するもの
#
# すべてのConverterには、主に2つの役割があります。問題を量子プログラムに変換すること（エンコーディング）と、そのプログラムの出力を同じ問題の解に戻すこと（デコーディング）です。また、個々のConverter（例えば、`QAOAConverter`）は、その手法で利用する操作やプロパティも持ちます。一方で、プログラムの実行や（必要とされる場合の）実行時に含まれる古典側のループは、Converterの役割ではありません。
#
# `Converter`は基底クラスとして以下の機能を提供します。
#
# - 問題として`BinaryModel`または`ommx.v1.Instance`を受け取り、それを引数として、サブクラスで実装される`verify`メソッドを呼び出します。
# - コストを`BinaryModel`として`self.model`に保持します（[`BinaryModel`の使い方](binary_model.ipynb)を参照）。
# - `decode`メソッドでサブクラスで実装される`_decode_model`を呼び出し、サブクラス特有のデコーディングを行った上で結果を問題として与えられた形式（`BinaryModel`または`ommx.v1.Instance`）に対応する形で返します。
#    - `BinaryModel`の場合は、値とそのモデルでのエネルギーを`DecodedSamples`として返します。OMMXのインスタンスの場合は、値をそのインスタンスで評価し、`ommx.v1.SampleSet`を返します。
#
# また、`Converter`基底クラスは以下の3つを抽象メソッドとして定義することで、手法ごとの具体的なエンコーディングとデコーディングの方法をサブクラスの実装に委ねます。
#
# | メソッド | 書く内容 |
# | --- | --- |
# | `verify(problem)` | その手法で扱えない問題を拒否します。 |
# | `program(...)` | `self.model`から量子プログラムを作ります。 |
# | `_decode_model(data)` | 手法の出力を`self.model`の変数の値に変換し、`DecodedSamples`として返します。 |
#
# `Converter`基底クラスを継承するときは、`Converter[Data, Result]`のように2つの型引数を指定します。型引数は型チェッカーやエディタが使うもので、実行時の動作は変えません。
#
# | 型引数 | 意味 |
# | --- | --- |
# | `Data` | 利用者が`decode`に渡し、`_decode_model`が受け取るデータの型です。測定の記録や期待値のベクトルなど、手法の出力にあたります。 |
# | `Result` | `_decode_model`が返す値の型です。`DecodedSamples`を指定します。`DecodedSamples`は、`self.model`の変数への割り当てを、それぞれのエネルギーおよび出現回数とともに保持します。割り当てを1つだけ求める手法は、その割り当てを出現回数1で返します。 |

# %% [markdown]
# ## 問題
#
# MaxCutは、グラフの頂点を2つのグループに分け、グループをまたぐ辺の数をできるだけ多くする問題です。二値変数 $x_v$ は、頂点 $v$ がどちらのグループに入るかを表します。
#
# この問題を[JijModeling](https://jij-inc-jijmodeling-tutorials-ja.readthedocs-hosted.com/ja/latest/introduction.html)で書きます{cite:p}`jijmodeling-ja`。頂点の数と辺のリストはプレースホルダーにするので、定式化は特定のグラフに依存しません。後述する通り、JijModelingを使って定式化した問題に具体的なインスタンスデータを与えることで、[OMMX](https://jij-inc.github.io/ommx/en/introduction.html)のインスタンスを出力できます{cite:p}`ommx-ja`。

# %%
maxcut = jm.Problem("MaxCut", sense=jm.ProblemSense.MAXIMIZE)


@maxcut.update
def _(problem: jm.DecoratedProblem):
    # グラフのデータ。あとで `eval` が代入する。
    num_vertices = problem.Dim()
    # 辺のリスト。1行が1本の辺 [u, v]
    edges = problem.Natural(ndim=2)

    # x[v] は頂点 v のグループ。
    x = problem.BinaryVar(shape=(num_vertices,))

    # 辺ごとに1項。辺がカットされているとき1になる。
    problem += (
        edges.rows()
        .map(lambda edge: x[edge[0]] + x[edge[1]] - 2 * x[edge[0]] * x[edge[1]])
        .sum()
    )


maxcut

# %% [markdown]
# ここでは、頂点が8個、辺が12本のグラフを使います。`eval`でグラフを代入し、`ommx.v1.Instance`を取得します。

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
# 今回の場合、頂点数8の小規模なグラフなので、$2^8 = 256$ 通りの割り当てをすべて試行できます。のちにRQAOAの結果と比較するため、ここでは総当たりで最大カットを求めておきます。

# %%
exact_cut = max(
    instance.evaluate(dict(enumerate(bits))).objective
    for bits in itertools.product((0, 1), repeat=num_vertices)
)
print("largest cut:", exact_cut)
assert exact_cut == 9

# %% [markdown]
# ## 再帰的QAOA
#
# RQAOA {cite:p}`10.1103/PhysRevLett.125.260505` は、1ラウンドごとに問題から変数を1つ取り除きます。コストはスピン変数 $z_i \in \{+1, -1\}$ で書きます。1ラウンドは次の3つのステップからなります。
#
# 1. 現在のスピンモデルに対してQAOAを実行し、測定します。
# 2. モデルの各項について、その項に含まれるスピンの積を全ショットで平均することで、相関を得ます。そして、相関の絶対値が最も大きい項を選びます。
# 3. 選んだ項の積が、常に相関の符号と等しいと仮定してモデルを作り直します。例えば、項が $z_i z_j$ なら、$z_i = \pm z_j$ のような関係式を得ます。このようにしてモデル中の $z_i$ を置き換えることで、変数を1つ削減します。
#
# このラウンドを繰り返すことで、モデルを小さくしていきます。すべての割り当てを古典的に試して最適解を求められる大きさになるまで、ラウンドを続けます。こうして求めた現在のモデルの最適解に、記録した関係式を逆順に適用することで、元の変数すべての値が得られます。
#
# :::{note}
# RQAOAは、常に最良の解を見つけるわけではありません。関係式は有限のショット数から推定したものであり、誤った関係式をあとのラウンドで取り消すことはできません。
# :::
#
# :::{note}
# Qamomileで通常のQAOAを行う方法については、[QAOAによるMaxCut](../algorithm/qaoa_maxcut.ipynb)等を参照してください。
# :::
#
# 次の表は、[Converterが提供するもの](#custom-converter-provides)の節で説明した項目と、RQAOAのConverterでの対応を示したものです。
#
# | 項目 | RQAOAでは |
# | --- | --- |
# | `verify(problem)` | 制約が残っている問題を拒否します。 |
# | `program(...)` | 現在のスピンモデルに対するQAOAのプログラムを作ります。 |
# | `_decode_model(data)` | 記録した関係式を使って、残った変数からすべての変数の値を求め、その割り当て1つを`DecodedSamples`として返します。 |
# | `Data` | 残った変数のスピンです。変数IDからスピンへの対応なので、型は`Mapping[int, int]`です。 |
# | `Result` | すべての変数に値を与える割り当てを1つ持つ`DecodedSamples`です。RQAOAは割り当てを1つだけ求めるので、出現回数は1です。 |
# | 手法に特有の操作やプロパティ | 項を選んで変数を1つ取り除くメソッド、記録した関係式、現在のスピンモデルです。 |
#
# 角度の探索、ラウンドの繰り返し、小さなモデルを解く処理は、Converterの役割ではないためConverterクラスのメソッドやプロパティには含まれません。

# %% [markdown]
# ## `RQAOAConverter`クラス
#
# ここでは実際に`RQAOAConverter`クラスを実装します。前節のステップ3の関係式（relation）を表す型として、以下の`Relation`を定義します。例えば、`(i, (j,), -1)`は $z_i = -z_j$ を表します。一般に`(i, rest, sign)`は、$z_i$ が`rest`に含まれるスピンの積の`sign`倍に等しいことを表します。

# %%
Relation = tuple[int, tuple[int, ...], int]

# %% [markdown]
# 1ラウンドの量子部分は、通常のQAOAです。ここでは`RQAOAConverter`の中で利用する量子カーネル`qaoa_sample`を先に定義しておきます。標準ライブラリの`qaoa_state`がコストのハミルトニアンに対するQAOAの状態を準備し、`qaoa_sample`がすべての量子ビットを測定します。2つの角度のベクトルはパラメータのまま残すので、実行のたびに変えられます。


# %%
@qm.qkernel
def qaoa_sample(
    width: qm.Const[qm.Int],
    layers: qm.Const[qm.Int],
    hamiltonian: qm.Const[qm.Observable],
    gammas: qm.Param[qm.Vector[qm.Real, layers]],
    betas: qm.Param[qm.Vector[qm.Real, layers]],
) -> qm.Shot[qm.Bits[width]]:
    """コストのハミルトニアンに対するQAOAの状態を測定する。"""
    return qm.measure(qaoa_state(width, layers, hamiltonian, gammas, betas))


# %% [markdown]
# `qaoa_sample`量子カーネルを用いて、`RQAOAConverter`クラスを定義します。`RQAOAConverter`はそれまでのラウンドで見つけた関係式と、それらの関係式を適用したあとに残るスピンモデルを保持します。`update_model`メソッドがこの2つを更新します。`update_model`を実行する前に作ったプログラムは更新前のモデルに対するものなので、`program`はラウンドごとに呼び出します。各メソッドが何をするかは、1行のdocstringに書いています。`_substitute`、`_correlation`、`update_model`がRQAOAに固有のメソッドです。


# %%
class RQAOAConverter(Converter[Mapping[int, int], DecodedSamples]):
    """1ラウンドごとに変数を1つ取り除き、残ったスピンから解を復元する。"""

    def __init__(self, problem: Problem) -> None:
        """変数を取り除いていない、問題のスピンモデルから始める。"""
        super().__init__(problem)
        self._relations: list[Relation] = []
        self._reduced_model = self.model.to_ising()

    @staticmethod
    def _substitute(model: BinaryModel, relation: Relation) -> BinaryModel:
        """関係式に従って変数を1つ置き換えたスピンモデルを返す。"""
        removed, rest, sign = relation
        terms: dict[tuple[int, ...], float] = {}
        constant = model.constant
        for variables, coefficient in model.coefficients.items():
            if removed in variables:
                # スピンの2乗は1なので、2回現れる変数は打ち消される。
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
        """制約が残っている問題を拒否する。"""
        verify_unconstrained(problem)

    @property
    def relations(self) -> tuple[Relation, ...]:
        """関係式を、見つけた順に返す。"""
        return tuple(self._relations)

    @property
    def reduced_model(self) -> BinaryModel:
        """関係式を適用したあとに残るスピンモデルを返す。"""
        return self._reduced_model

    def program(self, *, layers: int = 1) -> qm.Program:
        """現在のモデルに対するQAOAのプログラムを作る。"""
        model = self.reduced_model
        return qm.specialize(
            qaoa_sample,
            width=model.num_variables,
            layers=layers,
            hamiltonian=model.hamiltonian,
        )

    @staticmethod
    def _correlation(samples, variables: tuple[int, ...]) -> float:
        """指定したスピンの積を全ショットで平均する。"""
        total = sum(
            math.prod(row.values[v] for v in variables) * row.occurrences
            for row in samples.samples
        )
        return total / samples.total_occurrences

    def update_model(self, record: qm.RunRecord) -> Relation:
        """相関が最も強い項の変数を1つ取り除き、その関係式を返す。"""
        model = self.reduced_model
        samples = model.decode(decision_bits(record, model.num_variables))
        term = max(model.coefficients, key=lambda t: abs(self._correlation(samples, t)))
        sign = 1 if self._correlation(samples, term) >= 0 else -1
        relation = (term[0], term[1:], sign)
        self._relations.append(relation)
        self._reduced_model = self._substitute(model, relation)
        return relation

    def _decode_model(self, data: Mapping[int, int]) -> DecodedSamples:
        """残った変数のスピンから、すべての変数の値を求める。"""
        spins = dict(data)
        # 最後の関係式から最初の関係式へと順に適用する。
        for removed, rest, sign in reversed(self.relations):
            spins[removed] = sign * math.prod(spins[v] for v in rest)
        if self.model.vartype is VarType.BINARY:
            values = {v: (1 - spins[v]) // 2 for v in self.model.variables}
        else:
            values = {v: spins[v] for v in self.model.variables}
        # 割り当て1つを、`self.model` でのエネルギーと出現回数1とともに返す。
        sample = DecodedSample(tuple(values.items()), self.model.energy(values), 1)
        return DecodedSamples(self.model.vartype, (sample,))


# %% [markdown]
# 次の図は、RQAOAを1回実行するときに、`RQAOAConverter`のメソッドをどの順に使うかを示します。長方形はConverterのメソッド、角の丸い箱は自分で書くコード、ひし形は条件分岐です。
#
# ```mermaid
# flowchart TD
#     create["RQAOAConverter(problem)"]
#     program["program()<br>現在のモデルに対するQAOAのプログラム"]
#     search(["角度を探索して測定する"])
#     update["update_model(record)<br>現在のモデルから変数を1つ取り除く"]
#     small{"現在のモデルは<br>十分に小さいか"}
#     solve(["現在のモデルを厳密に解く"])
#     decode["decode(spins)<br>元の問題の解"]
#     create --> program --> search --> update --> small
#     small -- いいえ --> program
#     small -- はい --> solve --> decode
# ```

# %% [markdown]
# ## 1ラウンド
#
# 以降では、この`RQAOAConverter`を使うときのワークフローを確認します。ここでは1ラウンドのワークフローをみていきます。最初にOMMXのインスタンスから`RQAOAConverter`を作りましょう。まだ変数を取り除いていないので、現在のモデルには8個の変数が存在しています。

# %%
converter = RQAOAConverter(instance)
print("variables:", converter.reduced_model.variables)
assert converter.reduced_model.num_variables == num_vertices

# %% [markdown]
# 実行や古典ループはConverterの役割ではないため、角度の探索などの古典側の処理は、以降で自分で書きます。探索には以下3つの設定がありますので、先に定義をしておきます。

# %%
# エネルギーを1回推定するときのショット数
search_shots = 16 if docs_test_mode else 256
# 相関を測るときのショット数
correlation_shots = 32 if docs_test_mode else 1024
# 角度の探索1回あたりのエネルギー推定回数
max_energy_evaluations = 4 if docs_test_mode else 30

# %% [markdown]
# QAOAのパラメータ調整をするための関数を`tune_and_sample`として定義します。この関数は、プログラムを1回だけコンパイルし、現在のモデルのエネルギーを測定結果から推定します。`scipy.optimize.minimize`に2つの角度 $\gamma$ と $\beta$ を調整させ、最後に調整した角度で再度量子プログラムを実行し、測定結果を取得します。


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
# 1ラウンド分として、探索を実行し、最後の記録を`update_model`に渡します。Converterは関係式を1つ保持し、現在のモデルの変数は1つ減ります。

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
# 関係式`(6, (7,), -1)`は、$z_6 = -z_7$ を意味します。符号が異なることから、頂点6と頂点7は別のグループに入ります。この関係式によって、頂点6を表す変数 $z_6$ は現在のモデルから取り除かれたので、次のラウンドは7量子ビットでの実行となります。

# %% [markdown]
# ## 再帰のループ
#
# 残りのラウンドを実行していきましょう。ここでは変数が3個になったら止めることにします。

# %%
cutoff = 3

while converter.reduced_model.num_variables > cutoff:
    record = tune_and_sample(converter, seed=7 + len(converter.relations))
    converter.update_model(record)

for relation in converter.relations:
    print("relation:", relation)

# %% [markdown]
# 上記の出力の各行は各ラウンドで見つけた関係式です。8個の変数から始まったため、5個の関係式により5個の変数が取り除かれ、残りが3個となったためループが終了したことがわかります。なお、最初の行は、前の節で見つけた関係式です。

# %%
reduced = converter.reduced_model
print("remaining variables:", reduced.variables)
print("remaining terms:", dict(reduced.coefficients))
assert len(converter.relations) + reduced.num_variables == num_vertices
if not docs_test_mode:
    assert reduced.num_variables == cutoff

# %% [markdown]
# ## 現在のモデルに対する全探索と復号
#
# ここでは十分小さくなった現在のモデルに対して、全探索を行い、エネルギーが最も低いものを見つけ出します。

# %%
best_spins = min(
    itertools.product((1, -1), repeat=reduced.num_variables), key=reduced.energy
)
remaining_spins = dict(zip(reduced.variables, best_spins))
print("remaining spins:", remaining_spins)

# %% [markdown]
# 最後に、見つけ出した解を`decode`メソッドに与えることで元の問題、つまりJijModelingで定式化した問題の解を取得します。`RQAOAConverter`の実行ではスピン変数に変換したモデルを扱ってきましたが、`decode`は元の問題に対する解を返すメソッドであることに注意してください。元の問題はOMMXのインスタンスだったため、そのインスタンスで評価した`ommx.v1.SampleSet`が返ります。`_decode_model`が返した割り当ては1つなので、サンプルIDは0の1つだけで、`decoded.get(0)`がその`ommx.v1.Solution`を返します。この解の目的関数の値は、カットされた辺の数です。このノートブックの設定では、RQAOAは最大カットに到達します。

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
# ## まとめ
#
# このノートブックでは、次のことを学びました。
#
# - Converterは、問題を量子プログラムに変換し、プログラムの出力を解に戻します。サブクラスでは`verify`、`program`、`_decode_model`を実装します。
# - Converterは、その手法に特有の操作やプロパティも持ちます。RQAOAでは、記録した関係式と`update_model`メソッドがこれにあたります。プログラムの実行と古典側のループは、自分のコードに書きます。
# - 継承した`decode`は、値をOMMXのインスタンスで評価し、OMMXの`SampleSet`を返します。サブクラスに追加のコードは必要ありません。
