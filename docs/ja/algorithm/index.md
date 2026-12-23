---
slug: algorithm
---

# アルゴリズム

各ページでは、1つの量子アルゴリズムまたはその応用について、何をするものか、どのような場面で役立つか、どの程度の精度が得られるか、Qamomileでどう実装するかを説明します。[チュートリアル](../tutorial/index.md)を読み終えていることと、最適化における目的関数値のような応用分野の基礎を知っていることを前提とします。導出や詳しい理論の多くは、引用した文献に委ねます。実行結果は、実装を動かした例として示します。

::::{grid} 1 1 1 1

:::{card}
:header: **Grover適応探索**
:link: grover_adaptive_search
`BinaryModel`とGroverオラクルを使い、古典側でしきい値を更新しながらポートフォリオの二値目的関数を最小化します。
:::

:::{card}
:header: **ハミルトニアンシミュレーション**
:link: hamiltonian_simulation
Suzuki積公式でRabi振動をシミュレーションし、解析解と比較します。
:::

:::{card}
:header: **qDRIFT：ランダムな回路による時間発展**
:link: qdrift.ipynb
qDRIFTでラビ振動をシミュレーションし、目標誤差からステップ数を選びます。ステップ数や回路数を変えて、測定結果を理想的な時間発展と比較します。全ての回路の選び方で平均した測定分布と理想的な分布との距離を、原論文の上界とも比較します。
:::

:::{card}
:header: **ハイブリッド量子ニューラルネットワーク**
:link: hybrid_qnn
量子回路をPyTorchと組み合わせ、パラメータシフト法で求めた勾配を使って学習します。
:::

:::{card}
:header: **Möttönen振幅エンコーディング**
:link: mottonen_amplitude_encoding
古典的な振幅データから量子状態を準備し、測定確率を確認します。
:::

:::{card}
:header: **量子フーリエ変換（QFT）**
:link: qft.ipynb
QFTをスクラッチ実装と組み込みの`qft`で実装し、周波数の推定結果を比較して、必要なゲート数を確認します。
:::

:::{card}
:header: **量子振幅推定によるオプション価格計算**
:link: option_pricing
資産価格の分布とペイオフを量子状態に符号化し、期待ペイオフを推定して割引後のオプション価格を求めます。
:::

:::{card}
:header: **多次元量子フーリエ変換**
:link: multidimensional_qft
量子レジスタを論理的な軸に分け、各軸に同じQFT関数を適用します。
:::

:::{card}
:header: **Pauli相関エンコーディング**
:link: pce_maxcut
20変数のMaxCut問題を3量子ビットに符号化し、推定したPauli相関から分割を復元します。
:::

:::{card}
:header: **Pauli相関エンコーディングを用いたポートフォリオ最適化**
:link: portfolio_pce
30銘柄の相関グラフをPCEで再帰的に分割し、各クラスタから選んだ銘柄のポートフォリオを等比率のベースラインと比較します。
:::

:::{card}
:header: **QAOAによる制約付きグラフ分割**
:link: qaoa_graph_partition
JijModelingとOMMXで制約付き問題を定式化し、QAOAの結果から制約の充足と目的関数値を確認します。
:::

:::{card}
:header: **QAOAによるMaxCut**
:link: qaoa_maxcut
量子近似最適化アルゴリズム（QAOA）をQamomileで実装する例です。MaxCutについて、ゼロから構築する方法と組み込みの`qaoa_state`の2通りを紹介します。
:::

:::{card}
:header: **QSVT固有状態フィルタリングによるグラフ分割**
:link: qsvt_eigenstate_filter_graph_partitioning
実数多項式による固有状態フィルタを構成し、成功確率を推定して、頂点数の等しいグラフ分割を求めます。
:::

:::{card}
:header: **量子回路を用いたMarkov連鎖Monte Carlo法**
:link: qe_mcmc
Quantum-enhanced MCMC（QeMCMC）をQamomileで実装する例です。イジング模型のボルツマン分布に対するサンプリングについて、QeMCMCを実行し、古典MCMCと比較します。
:::

:::{card}
:header: **組合せ最適化のための量子強化型マルコフ連鎖モンテカルロ法**
:link: qemcmc_for_optimization.ipynb
QeMCMCを応用し、組合せ最適化問題の最適化を行います。
:::

:::{card}
:header: **量子選択配置間相互作用（QSCI）**
:link: qsci
試行状態をサンプリングし、得られた部分空間のハミルトニアンから変分エネルギーを求めます。
:::

:::{card}
:header: **サンプルベース量子クリロフ対角化法（SKQD）**
:link: skqd.ipynb
時間発展させた状態を測定し、得られたビット列を基底としてハミルトニアンを対角化することで、8スピンのXXZ鎖の基底状態エネルギーを推定します。
:::

:::{card}
:header: **量子特異値変換（QSVT）**
:link: qsvt.ipynb
非エルミート行列をブロックエンコーディングし、2次の特異値多項式を適用して、射影後の行列と論理リソースを検証します。
:::

:::{card}
:header: **反復符号**
:link: repetition_code.ipynb
3量子ビット反復符号を実装し、ビット反転と位相反転の訂正方法を別々の例で説明します。
:::

:::{card}
:header: **9量子ビットShor符号**
:link: shor_code.ipynb
ビット反転符号化と位相反転符号化を組み合わせて9量子ビットのShor符号を構成し、シンドロームから単一量子ビットのPauli誤りを訂正します。
:::

:::{card}
:header: **量子位相推定（QPE）**
:link: qpe
個々の操作と`qamomile.stdlib`の`phase_estimation`の両方で量子位相推定を実装し、推定精度と論理ゲート数を比較します。
:::

:::{card}
:header: **量子カーネル分類**
:link: quantum_kernel_classification
量子状態の重なりからカーネル行列を推定し、サポートベクトル分類器に使います。
:::

:::{card}
:header: **スタビライザとSteane符号**
:link: steane_code
Steane符号を構成し、シンドロームからPauli誤りを訂正します。
:::

:::{card}
:header: **水素分子のVQE**
:link: vqe_for_hydrogen
分子ハミルトニアンを構成し、4量子ビットの試行状態を最適化して基底状態エネルギーを推定します。
:::

:::{card}
:header: **ADAPT-VQE**
:link: adapt_vqe
適応的に演算子を追加することでアンザッツを構築する、VQE の改良版です。
:::

:::{card}
:header: **ウォームスタートQAOA**
:link: warm_starting_qaoa.ipynb
適切な初期状態とミキサーを準備することで、より低エネルギーに到達可能な QAOA 手法です。
:::

::::
