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
# tags: [tutorial]
# ---
#
# # ページタイトル
#
# このチュートリアルで扱うQamomileの使い方を1つに絞り、読み終えると何ができるかを示します。理論や応用例の説明は簡潔にし、詳しい仕組みは使い方を解説するページで扱います。

# %%
# pipで最新版のQamomileをインストールします。
# # !pip install qamomile

# %%
# このノートブックで使用するモジュールをここでインポートします。
import os

# import qamomile as qm

docs_test_mode = os.environ.get("QAMOMILE_DOCS_TEST") == "1"

# %% [markdown]
# ## 目標
#
# 読者が取り組む課題を簡潔に説明します。入力、期待する出力、このページで扱うQamomileの概念を示します。

# %% [markdown]
# ## Qamomileでの実装
#
# 必要なQamomileの関数や公開オブジェクトを紹介します。一連の手順が最後まで動く最小の例を使います。

# %%
# Qamomileの関数やオブジェクトをここで定義します。
# 常に成り立つべき重要な条件をassertで確かめます。

# %% [markdown]
# ## 実行前の確認
#
# 実行前にQamomileのオブジェクトを確認する方法を示します。Qamomileの描画機能やリソース見積もりを使います。

# %%
# Qamomileで回路を描画するか、必要なリソースを見積もります。

# %% [markdown]
# ## 実行
#
# ローカルの実行先（エンドポイント）を1つ選び、`qm.run(...)`で例を実行します。ドキュメントのテストが短時間で終わる規模にします。

# %%
# `qm.run(...)`で実行して結果を表示し、その形状や重要な値をassertで確かめます。

# %% [markdown]
# 出力のどこを見ると、冒頭で示した目標を達成できたかが分かるのかを説明します。

# %% [markdown]
# ## まとめ
#
# このチュートリアルでできるようになったことを振り返ります。
#
# - 要点1
# - 要点2
# - 要点3
