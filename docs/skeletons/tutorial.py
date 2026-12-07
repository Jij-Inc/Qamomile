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
# # Page Title
#
# State the single Qamomile workflow this tutorial teaches and what the reader
# will be able to do by the end. Keep theory and advanced variants brief; move
# detailed mechanics to a usage page.

# %%
# Install the latest Qamomile through pip!
# # !pip install qamomile

# %%
# Put every import used by the notebook here.
import os

# import qamomile as qm

docs_test_mode = os.environ.get("QAMOMILE_DOCS_TEST") == "1"

# %% [markdown]
# ## Goal
#
# Explain the small task the reader will complete. Name the inputs, expected
# outputs, and the Qamomile concepts used in this page.

# %% [markdown]
# ## Build with Qamomile
#
# Introduce the Qamomile function or public object the reader needs. Prefer the smallest
# complete example that demonstrates the workflow.

# %%
# Define the Qamomile function or object here.
# Add assertions that check the important invariants.

# %% [markdown]
# ## Inspect
#
# Show the reader how to inspect the Qamomile object before running it. Prefer
# Qamomile-native diagrams and resource checks.

# %%
# Draw with Qamomile or estimate resources here.

# %% [markdown]
# ## Run
#
# Run the example on one local execution endpoint with `qm.run(...)`. Keep the
# runtime small enough for docs tests.

# %%
# Run the example with `qm.run(...)`, display the result, and assert its shape or key values.

# %% [markdown]
# Point to the part of the output that shows whether the example achieved
# the goal stated at the start of the tutorial.

# %% [markdown]
# ## Summary
#
# In this tutorial, we learned how to:
#
# - Take-home message 1.
# - Take-home message 2.
# - Take-home message 3.
