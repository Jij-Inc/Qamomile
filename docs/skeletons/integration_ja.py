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
# tags: [integration]
# ---
#
# # ページタイトル
#
# Qamomileと連携する外部SDK、サービス、またはパッケージを示し、このページを読み終えると何を接続できるかを説明します。

# %%
# pipで最新版のQamomileをインストールします。
# # !pip install qamomile

# %%
# このノートブックで使用するモジュールをここでインポートします。
import os

# import qamomile as qm

docs_test_mode = os.environ.get("QAMOMILE_DOCS_TEST") == "1"

# %% [markdown]
# ## 連携先
#
# 連携先の役割と、どの手順でQamomileとデータや処理を受け渡すかを説明します。

# %% [markdown]
# ## インストール
#
# 任意の節です。このページで使うパッケージのインストールや認証情報の設定に絞って説明します。ドキュメントのテストには、APIキーや外部の状態を変更する操作を含めません。

# %% [markdown]
# ## Qamomileでの実装
#
# 連携先に送る、連携先から受け取る、または連携先で実行するQamomileのオブジェクトを用意します。

# %%
# ここでQamomileの関数、オブザーバブル、モデル、または連携に使うオブジェクトを定義します。

# %% [markdown]
# ## 接続
#
# 連携先向けのコンパイル、実行先、アダプター、または必要な変換の手順を示します。

# %%
# ここでQamomileを連携先に接続します。

# %% [markdown]
# ## 実行または確認
#
# 任意の節です。認証情報を使わず、外部の状態を変更せずにローカルで動かせる場合に実行します。それ以外の場合は、生成したオブジェクトの内容を確認し、読者自身の環境で何を実行するかを説明します。

# %%
# ここで実行するか、生成したオブジェクトの内容を確認します。

# %% [markdown]
# 結果の値や生成したオブジェクトの項目を一つ取り上げ、連携先が何を受け取ったか、または何を返したかを説明します。

# %% [markdown]
# ## まとめ
#
# このノートブックで取り組んだ内容を振り返ります。
#
# - 要点1
# - 要点2
# - 要点3
