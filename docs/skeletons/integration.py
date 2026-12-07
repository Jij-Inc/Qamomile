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
# # Page Title
#
# State what external SDK, service, or package is integrated with Qamomile and
# what the reader will connect by the end.

# %%
# Install the latest Qamomile through pip!
# # !pip install qamomile

# %%
# Put every import used by the notebook here.
import os

# import qamomile as qm

docs_test_mode = os.environ.get("QAMOMILE_DOCS_TEST") == "1"

# %% [markdown]
# ## Integration Target
#
# Explain the target and the specific boundary where Qamomile interacts with it.

# %% [markdown]
# ## Installation
#
# Optional. Include only the package or credential setup needed for this page.
# Keep API keys and side-effecting operations out of docs tests.

# %% [markdown]
# ## Build with Qamomile
#
# Create the Qamomile object that will be sent to, received from, or executed
# through the integration target.

# %%
# Define the Qamomile function, observable, model, or integration object here.

# %% [markdown]
# ## Connect
#
# Show the integration-specific compilation target, execution endpoint,
# adapter, or conversion step.

# %%
# Connect Qamomile to the integration target here.

# %% [markdown]
# ## Run or Inspect
#
# Optional. Execute only if the page can run locally without credentials or
# side effects. Otherwise, inspect the emitted object and explain what the user
# should run in their own environment.

# %%
# Execute or inspect here.

# %% [markdown]
# Explain which value in the result or field in the generated object shows
# what the integration target received or produced.

# %% [markdown]
# ## Summary
#
# In this notebook, we:
#
# - Take-home message 1.
# - Take-home message 2.
# - Take-home message 3.
