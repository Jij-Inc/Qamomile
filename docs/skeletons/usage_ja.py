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
# tags: [usage]
# ---
#
# # ページタイトル
#
# このページで扱うQamomileの機能、APIの使い方、または作業手順を示します。読者が達成する目的は1つに絞ります。

# %%
# pipで最新版のQamomileをインストールします。
# # !pip install qamomile

# %%
# このノートブックで使用するモジュールをここでインポートします。
import os

# import qamomile as qm

docs_test_mode = os.environ.get("QAMOMILE_DOCS_TEST") == "1"

# %% [markdown]
# ## 機能や作業手順の概要
#
# この機能で何ができるか、どのような場面で使うかを説明します。

# %% [markdown]
# ## 最小限の例
#
# Qamomileでこの機能を試せる最小限の例を示します。

# %%
# 最小限の例を実行し、結果を表示します。
# 重要なデータの形状、値、動作をassertで確認します。

# %% [markdown]
# 結果のどこを見ると、この機能の働きが分かるかを説明します。

# %% [markdown]
# ## よく使うパターン
#
# 任意の節です。実際のアプリケーションでの典型的な使い方が最小限の例と異なる場合は、その使い方を示します。

# %%
# ここによく使うパターンの例を書きます。

# %% [markdown]
# ## 注意点
#
# 任意の節です。利用上の制約、つまずきやすい点、選択に伴う利点と欠点を説明します。
#
# :::{note}
# ヒントや補足は1ブロックにつき1つに絞ります。
# :::

# %% [markdown]
# ## まとめ
#
# このノートブックで学んだことを振り返ります。
#
# - 要点1
# - 要点2
# - 要点3
