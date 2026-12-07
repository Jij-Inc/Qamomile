---
slug: usage
---

# 使い方

各ページでは、Qamomileの機能を1つ取り上げ、オプション、制約、よくある使い方、注意点を[チュートリアル](../tutorial/index.md)より詳しく説明します。チュートリアルを読み終えていることを前提とし、各ページのコードは単独で実行できます。量子アルゴリズムについては[アルゴリズム](../algorithm/index.md)を参照してください。クラスや関数の網羅的な一覧は[APIリファレンス](../api/index.md)を参照してください。

::::{grid} 1 1 1 1

:::{card}
:header: **`BinaryModel`の使い方**
:link: binary_model
多項式の係数からモデルを作り、変数に値を代入して目的関数を評価し、測定結果を元の変数IDに対応づけます。
:::

:::{card}
:header: **独自のConverterの書き方**
:link: custom_converter
再帰的QAOAを`Converter`のサブクラスとして実装し、OMMXのインスタンスに対して実行して、継承した`decode`からOMMXの解を得ます。
:::

:::{card}
:header: **量子ビット列の操作**
:link: qubit_arrays
量子ビット列の一部へのゲート操作、部分ごとに処理するための分割、次の処理へ渡すための結合を紹介します。
:::

:::{card}
:header: **リソース推定の詳細ガイド**
:link: resource_estimation
個々のリソース指標の意味、推定結果の保存・復元、物理リソースの推定とその仮定を確認します。
:::

::::
