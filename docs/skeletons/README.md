# Documentation Skeletons

These files are authoring templates for Qamomile documentation pages. They live
outside [docs/en/](../en/) and [docs/ja/](../ja/), so they are not rendered,
synced, or executed by the documentation build.

## How to use

Follow the [docs-authoring skill](../../.claude/skills/docs-authoring/SKILL.md)
to write a page from a template. It covers choosing the section, copying the
template pair, and the conventions every page follows. SDK and IR support pages
have additional steps in
[SDK and IR support pages](../../.claude/skills/docs-authoring/references/sdk-support-page.md).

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
