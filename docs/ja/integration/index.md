---
slug: integration
---

# インテグレーション

各ページでは、Qamomileを1つの外部SDK、サービス、またはパッケージと組み合わせて使う方法を示します。Qamomileのプログラムをどのように渡し、どのように変換または実行するかを説明します。その外部ツールをすでに知っていることを前提とします。インストールと認証の設定は必要最小限にとどめ、それ以外は公式ドキュメントへのリンクで示します。例題にQAOAなどのアルゴリズムを使うことがありますが、アルゴリズムの説明は[アルゴリズム](../algorithm/index.md)にあります。

::::{grid} 1 1 1 1

:::{card}
:header: **Amazon Braketサポート**
:link: braket_support
2量子ビットの回路をローカルで実行し、回転角を変えて試します。Amazon Braketの実機に同じ回路を送信する例も紹介します。
:::

:::{card}
:header: **CUDA-Qサポート**
:link: cudaq_support
CUDA-QのCPUシミュレーターで量子回路を動かし、利用できる操作を確認します。
:::

:::{card}
:header: **HUGRサポート**
:link: hugr_support
Seleneで回路をシミュレーションし、Quantinuumの実機Heliosに同じ回路を送信する例を紹介します。
:::

:::{card}
:header: **Qamomileで使うOMMX Quantum Benchmarks**
:link: ommx_quantum_benchmarks_qaoa
LABS問題を15量子ビットのQAOA回路で解き、測定結果をOMMXで復元して、SCIPの解と既知の最適値を比較します。
:::

:::{card}
:header: **qBraidサポート**
:link: qbraid_support
2量子ビットの回路を準備し、qBraid経由でIQM Emeraldの実機に送信する例を紹介します。
:::

:::{card}
:header: **Qiskitサポート**
:link: qiskit_support
Qiskit Aerで回路をシミュレーションし、IBMの量子コンピューターに回路を送信する例を紹介します。
:::

:::{card}
:header: **QURI Partsサポート**
:link: quri_parts_support
Qulacsで回路を動かし、QURI Partsのサンプラーで同じ回路をIQM Emeraldの実機に送信する例を紹介します。
:::

::::
