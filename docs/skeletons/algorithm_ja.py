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
# tags: [algorithm]
# ---
#
# # ページタイトル
#
# このノートブックで扱うアルゴリズム、具体的な問題例、Qamomileでの実装手順を示します。アルゴリズムに関する学術的な主張は、検証できた範囲に絞ります。

# %%
# pipで最新版のQamomileをインストールします。
# # !pip install qamomile

# %%
# このノートブックで使用するモジュールをここでインポートします。
import os

# import qamomile as qm

docs_test_mode = os.environ.get("QAMOMILE_DOCS_TEST") == "1"

# %% [markdown]
# ## 背景
#
# 必要に応じて、このノートブックを理解するための背景に絞って説明します。

# %% [markdown]
# ## 問題設定
#
# 必要に応じて、具体的な問題例、前提、パラメータ、比較の基準となる期待結果を示します。

# %%
# 問題に使うデータと比較用の基準値をここで用意します。
# 乱数を使う例では、シードを固定します。

# %% [markdown]
# ## アルゴリズム
#
# アルゴリズムを文章や数式で説明します。導出はQamomileでの実装に必要な範囲に絞ります。

# %% [markdown]
# ## 実装
#
# Qamomileでアルゴリズムを実装します。Qamomileの標準的な関数や観測量を使い、回路の描画やassertで実装を確認します。

# %%
# Qamomileを使った実装をここに記述します。

# %% [markdown]
# 回路図のどこに注目すると、実装のどの部分を確かめられるかを説明します。

# %%
# 必要に応じて、Qamomileの回路を描画したり、内容を確認したりします。

# %% [markdown]
# ## 結果
#
# 必要に応じて、実行結果と期待結果を比較します。

# %%
# アルゴリズムを実行して結果を表示し、期待した値や性質をassertで確かめます。

# %% [markdown]
# 出力から値や傾向を一つ取り上げます。期待した結果と比較し、今回の実行から何が分かるかを説明します。

# %% [markdown]
# ## Qamomileの組み込み機能
#
# アルゴリズムを一から実装した場合、Qamomileに同じ処理を行う組み込みの関数、実験機能、補助関数があれば、それを使った例も示します。

# %%
# 該当する組み込みAPIの使用例をここに記述します。

# %% [markdown]
# ## まとめ
#
# このノートブックで取り組んだ内容を振り返ります。
#
# - 要点1
# - 要点2
# - 要点3
