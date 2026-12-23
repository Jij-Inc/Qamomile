# Documentation Skeletons

These files are authoring templates for Qamomile documentation pages. They live
outside [docs/en/](../en/) and [docs/ja/](../ja/), so they are not rendered,
synced, or executed by the documentation build.

## How to use

Choose a pair from the table below and follow the steps for [creating a new page](../README.md#creating-a-new-page). Replace the placeholders in both languages and keep the examples in sync.

For SDK and IR support pages, name each execution target in the table and check its supported features against the examples. Replace the installation and setup placeholders, run the examples locally where supported, and identify targets that only export a program.

## Available skeletons

The skeleton files are the source of truth for page shape and section-specific
body outlines.

| English | Japanese | Use for |
| --- | --- | --- |
| [tutorial.py](tutorial.py) | [tutorial_ja.py](tutorial_ja.py) | Teaching a new user a Qamomile workflow without deep side topics. |
| [algorithm.py](algorithm.py) | [algorithm_ja.py](algorithm_ja.py) | Explaining an algorithm through Qamomile implementation and results. |
| [usage.py](usage.py) | [usage_ja.py](usage_ja.py) | Explaining one Qamomile feature, API pattern, or workflow detail. |
| [integration.py](integration.py) | [integration_ja.py](integration_ja.py) | Walking through a specific workflow that connects Qamomile to another tool or service. |
| [sdk_support.py](sdk_support.py) | [sdk_support_ja.py](sdk_support_ja.py) | Documenting which features Qamomile supports through a particular SDK or IR (intermediate representation), with examples for its execution targets. |
