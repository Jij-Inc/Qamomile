# Qamomile Documentation

This directory contains the documentation for Qamomile, built with **Jupyter Book 2** and **jupytext**.

## Quick start

Start in the repository root after completing the
[development prerequisites](../README.md#development). Documentation builds also
need **Bash** and **Node.js 24**, matching [Read the Docs](../.readthedocs.yaml).
The Python tools and native compiler are installed from `uv.lock`:

```bash
node --version
uv sync --frozen --group docs --extra hugr
uv run --no-sync python -c "import qamomile, qamomile._qamomile_native, jupytext"
UV_NO_SYNC=1 ./docs/build.sh build-en
UV_NO_SYNC=1 ./docs/build.sh serve-en
```

Open `http://localhost:8000`; stop the server with Ctrl+C. For Japanese, replace
`build-en` / `serve-en` with `build-ja` / `serve-ja`. Build first: invoking
`serve-en` or `serve-ja` without existing HTML triggers a full notebook sync
and execution. The `build-*` commands use committed outputs and do not execute
notebooks, so they are suitable for an initial preview or prose-only changes.
The first build needs network access to download the Jupyter Book theme.
Both language configurations pin the same stable theme release. Update it
together with Jupyter Book in `uv.lock`, then check both language builds,
including the tag filter page that is hidden from the sidebar.

`UV_NO_SYNC=1` keeps the prepared docs environment for every `uv run` inside
the script. A later plain `uv sync` can remove docs-only dependencies; repeat
`uv sync --frozen --group docs --extra hugr` to restore them. After editing Rust, use
`uv sync --frozen --group docs --extra hugr --reinstall-package qamomile` before
running notebook examples.

For one runnable page, edit its Jupytext `.py` source, mirror executable changes
in the other language, and run:

```bash
uv run --no-sync pytest tests/docs/test_tutorials.py -m docs --changed-docs --docs-file docs/en/tutorial/01_your_first_quantum_kernel.py
unset QAMOMILE_DOCS_TEST
UV_NO_SYNC=1 ./docs/build.sh page-build docs/en/tutorial/01_your_first_quantum_kernel.py
```

Substitute the page being edited; pass both EN/JA paths to `page-build` when
both changed. It syncs and executes only those notebooks before rendering the
language. Pages that call external services also require configured credentials
and authorization for that execution.

Notebooks select the `python3` kernel. Launch Jupyter from this environment with
`uv run --no-sync jupyter lab`. If an existing user kernel selects another
Python installation, register this environment's kernel locally:

```bash
uv run --no-sync python -m ipykernel install --sys-prefix --name python3 --display-name "Qamomile (.venv)"
```

Commit the edited `.py` source and its executed `.ipynb` pair. Generated API
pages, the tag filter page, injected tag blocks, and `_build_src/` stay out of committed
source. Authoring policies, templates, and the full command reference follow.

## Overview

This documentation system uses a modern workflow where:

- **Source files**: Python scripts (`.py`) in jupytext format
- **Paired notebooks**: `.ipynb` files are generated with jupytext and executed before pushing, so rendered docs can ship with committed outputs
- **Build-dir synchronization**: [docs/build.sh](build.sh) `build` copies the docs into `_build_src/` and runs `jupytext --update` there after tag injection; this syncs cell sources in the build copy but does not execute notebooks or replace the pre-push `.ipynb` workflow
- **API reference**: Generated from docstrings with `griffe` through
  [docs/generate_api.py](generate_api.py). The generated Markdown is written
  to gitignored `docs/api/`, copied into `docs/{en,ja}/api/` during builds,
  and the API TOC region in each language's `myst.yml` is refreshed.
- **Bilingual**: English (`en/`) and Japanese (`ja/`) documentation with identical structure

### Why This Approach?

1. **Reviewable source**: `.py` files are the main authoring surface, so content and code changes can be reviewed without relying only on notebook JSON diffs
2. **IDE support**: Edit source pages with full Python IDE features (linting, type checking, refactoring)
3. **Jupyter Book 2.x**: MyST config files
   ([en](en/myst.yml), [ja](ja/myst.yml)), Python-driven docs workflow

## Authoring Policy

Choose a section by what the reader will learn. The introduction in each section's `index.md` describes its scope. Use the [template table](skeletons/README.md#available-skeletons) to select an English and Japanese pair. Keep each section index in sync with its articles.

For details on compiler responsibilities, see the [Rust crate](../rust/qamomile-compiler/src/lib.rs) and [Python package](../qamomile/__init__.py).

### Article conventions

- Give each article one purpose. Start with a short paragraph explaining what
  the reader will do, then introduce each step before its code.
- Use the same lowercase snake_case filename in both languages, such as
  `portfolio_pce.py`. The filename determines the page URL and the link
  from the section index.
- Keep the template's Jupytext header and standard `python3` kernel. Match
  tags, section order, and executable code across both languages.
- Explain what the results show and check the expected behavior with
  assertions. Cite the algorithm and any theoretical claims.
- Use the article title for its index card and check that the card opens
  the article. Keep regression tests in `tests/`.

### Skeletons

Authoring templates live in [docs/skeletons/](skeletons/). They are
intentionally outside [docs/en/](en/) and [docs/ja/](ja/), so they are not
rendered, synced, or executed by the docs build. The [skeleton guide](skeletons/README.md#available-skeletons)
lists English and Japanese templates for each article type. In the
`integration/` section, choose SDK/IR support for a feature-by-feature
guide and integration for a workflow that connects Qamomile to another tool or service.

### Notebook Execution Strategy

ReadTheDocs has a build time limit that is too short to execute all notebooks during hosting. Therefore, notebooks must be **pre-executed before pushing** to the branch:

```
.py (source) → jupytext → .ipynb (notebook) → jupyter execute → .ipynb (with outputs)
```

ReadTheDocs builds with `execute.enabled: false`, assuming that executed `.ipynb` files with outputs already exist in the branch.

> **Important — do NOT set `QAMOMILE_DOCS_TEST` when executing docs**
>
> Every runnable article reads the `QAMOMILE_DOCS_TEST` environment variable
> and switches to a **minimal workload** when it equals `"1"`. This flag
> exists only so that
> [tests/docs/test_tutorials.py](../tests/docs/test_tutorials.py)
> can run quickly in CI — it is **not** the configuration we want to
> ship in the rendered docs.
>
> When you execute notebooks for the actual docs build (locally, via
> `./docs/build.sh page-build`, `./docs/build.sh execute`,
> `./docs/build.sh execute-en`, `./docs/build.sh execute-ja`,
> `./docs/build.sh sync-build`, `./docs/build.sh sync-build-en`,
> `./docs/build.sh sync-build-ja`, `./docs/build.sh fresh-en`,
> `./docs/build.sh fresh-ja`, or `./docs/build.sh serve-en` /
> `./docs/build.sh serve-ja` when build output is missing, or in any
> pre-push workflow), make sure `QAMOMILE_DOCS_TEST` is **unset** (or not
> equal to `"1"`) so the notebooks run with the full settings and produce
> the high-quality outputs intended for readers.
>
> CI checks that the example completes and preserves result types, shapes, and
> counts. Use one shot, the minimum optimizer budget, one representative case,
> and synthetic input data where the APIs permit them. Keep statistical
> accuracy, convergence, and solution-quality assertions in normal execution.
> An empty post-selected sample set is valid in smoke execution. Preserve the
> compile, execute, and decode paths, or the forward and backward passes, with
> their smallest valid inputs. Normal execution retains reader-facing settings.
>
> SciPy raises COBYLA's `maxiter` to at least `number_of_parameters + 2`.
> Test mode also sets `f_target` to positive infinity so the optimizer stops
> after its first objective evaluation. Keep at least two shots per measurement
> group when the example displays a finite standard error.

## Directory Guide

| Path | Purpose |
| --- | --- |
| [docs/en/](en/) | English documentation source. |
| [docs/ja/](ja/) | Japanese documentation source mirroring `docs/en/`. |
| [docs/en/tutorial/](en/tutorial/) / [docs/ja/tutorial/](ja/tutorial/) | New-user tutorials for learning Qamomile workflows. |
| [docs/en/hands-on/](en/hands-on/) / [docs/ja/hands-on/](ja/hands-on/) | Hands-on notebooks on quantum circuits, resource estimation, and optimization. |
| [docs/en/algorithm/](en/algorithm/) / [docs/ja/algorithm/](ja/algorithm/) | Algorithm walkthroughs implemented with Qamomile. |
| [docs/en/usage/](en/usage/) / [docs/ja/usage/](ja/usage/) | Focused usage notes for Qamomile features and API patterns. |
| [docs/en/integration/](en/integration/) / [docs/ja/integration/](ja/integration/) | Integration guides for external SDKs, services, or packages. |
| [docs/en/release_notes/](en/release_notes/) / [docs/ja/release_notes/](ja/release_notes/) | Versioned release notes. |
| [docs/skeletons/](skeletons/) | Non-rendered authoring templates for new notebook-style pages. |
| [docs/assets/](assets/) | Shared static assets such as images, CSS, and logos. |
| `docs/api/` | Gitignored generated API reference Markdown produced by [docs/generate_api.py](generate_api.py). |
| [docs/api_gen/](api_gen/) | API reference generation code built on `griffe`. |
| [docs/scripts/](scripts/) | Build helper scripts for tag pages, injected UI, and post-build tweaks. |
| `docs/_build_src/` | Gitignored build scratch tree populated by [docs/build.sh](build.sh). |

## Development Workflow

### Setup

Use the prerequisites and preview sequence in [Quick start](#quick-start).
To restore or update the prepared documentation environment:

```bash
uv sync --frozen --group docs --extra hugr
```

The `docs` group includes the regular development tools and the
credential-free engine integrations exercised by the documentation suite.
Pages that require external credentials still need their service-specific
setup.

### Checking paragraphs

Keep each prose paragraph on one source line and separate paragraphs with a blank line. To check edited paragraphs, run this command from the repository root.

```bash
uv run --no-sync python -m docs.check_changed_prose
```

The check compares the working tree, including new files, with the common ancestor of your branch and `origin/main`. Use `--base REV` to select a different base. It reports the source file and line for breaks touched by your changes under `docs/en/` and `docs/ja/`. Join the reported lines if they form one paragraph, or add a blank line if a new paragraph begins there.

### Editing an existing page

1. Edit the `.py` source following the [article conventions](#article-conventions).
2. Sync, execute, and build the edited page.

   English page:

   ```bash
   ./docs/build.sh page-build docs/en/<section>/foo.py
   ./docs/build.sh serve-en    # browse English docs at http://localhost:8000
   ```

   Japanese page:

   ```bash
   ./docs/build.sh page-build docs/ja/<section>/foo.py
   ./docs/build.sh serve-ja    # browse Japanese docs at http://localhost:8000
   ```

   `page-build` is for runnable pages. It updates and executes only the
   specified paired `.ipynb` files, then rebuilds the affected language from
   `_build_src/`, where tag-related content is injected and all section
   sources are synced with Jupytext. If a page calls a remote service, run it
   only with permission and the required credentials. To edit or translate the
   page without calling the service, run
   `uv run jupytext --to ipynb --update <page.py>`. This updates the notebook
   source without running the cells. Note any untested examples in the pull
   request.

### Creating a new page

1. **Choose a section and template pair** using the
   [skeleton guide](skeletons/README.md#available-skeletons). Copy the templates
   into the matching `en/` and `ja/` sections. Follow the
   [article conventions](#article-conventions) in both languages.

2. **Update the section landing page** by adding a bullet/link in
   the matching `<section>/index.md`. Section index pages are
   hand-written, so update the visible article list and any nearby
   section-specific guidance as needed. Do not add a `## Browse by tag`
   heading or tag chip cloud yourself; those are synthesised into the
   build-dir copy automatically. The article ordering inside the
   sidebar nav is whatever your filename sorts to alphabetically
   (mystmd discovers the .ipynb files via a glob in each language's
   `myst.yml`: [en](en/myst.yml), [ja](ja/myst.yml)); use
   `01_`, `02_`, … prefixes if you need a curated order.

3. **Check navigation and bibliography settings** in `myst.yml` ([en](en/myst.yml) /
   [ja](ja/myst.yml)). The toc uses
   `pattern: <section>/*.ipynb`, so any new `.ipynb` you drop into
   the section is auto-discovered. (The tag filter page is similarly
   discovered via `pattern: tags/*.md`.) If the page
   introduces a new bibliography file, register it under `project.bibliography`
   in both language configurations.

4. **Check docs-test coverage.** Pages under
   `tutorial/`, `hands-on/`, `algorithm/`, `usage/`, and `integration/` are already
   discovered by [tests/docs/test_tutorials.py](../tests/docs/test_tutorials.py)'s
   `TUTORIAL_PATTERNS`.
   If a page cannot run in CI because it needs credentials or remote
   side effects, add that specific page to `SKIP_TUTORIALS` with a
   reason. If it only needs optional packages, add the import module
   names to `OPTIONAL_SKIP_MODULES` instead of skipping the whole
   directory.

5. **Sync, execute, and build the new runnable pages**:

   ```bash
   ./docs/build.sh page-build docs/en/<section>/your_new_topic.py docs/ja/<section>/your_new_topic.py
   ```

   `page-build` executes the specified pages. For integration pages that
   need API keys or remote side effects, add an explicit docs-test skip and
   execute the notebook only with the required credentials and authorization
   for the remote operation.

6. **Preview locally**:

   ```bash
   ./docs/build.sh serve-en    # browse English docs at http://localhost:8000
   # or
   ./docs/build.sh serve-ja    # browse Japanese docs at http://localhost:8000
   ```

   `page-build` has already executed the specified page sources and rebuilt
   the affected language from `_build_src/`, where chip blocks,
   and browse-by-tag clouds are injected — your committed
   source stays clean.

7. **Review the changes to the source and paired notebook.** Check that the
   examples match and that the saved outputs show the results readers should see.

### Adding a new section directory

Article sections live at the top level under `docs/<lang>/`. Add a sibling
section by registering it in the build and navigation configuration.

#### Adding a sibling section (e.g. a new `theory/`)

Update each of the following:

1. **Create the section directories**: `docs/en/<new>/` and
   `docs/ja/<new>/`. Drop the first article's `.py` in.
2. **Create `<new>/index.md`** in both en/ja with the standard
   landing-page shape. Just intro paragraph + `## All articles` (or
   localised equivalent) — **do not** add a `## Browse by tag`
   heading; the build pipeline synthesises it from `tags:`
   frontmatter:
   ```markdown
   ---
   slug: <new>
   ---

   # <Section Title>

   Three to five sentences telling readers what the pages cover and leave out.

   ## All articles

   - [First Article Title](first_article) — short description
   ```
3. **Register the section in [docs/scripts/build_doc_tags.py](scripts/build_doc_tags.py)**:
   - Map `"<new>"` to its required tag in `SECTIONS`.
   - Reuse an existing tag unless a change to the tag list was explicitly
     requested. Adding a section alone does not require a new entry in
     `ALLOWED_TAGS`.
4. **Add the section to each `myst.yml` toc** ([en](en/myst.yml) /
   [ja](ja/myst.yml)), under the
   hand-written part. Use a `pattern:` child so any future article
   in the section is auto-discovered without further toc edits:
   ```yaml
   - title: <English title>
     file: <new>/index.md
     children:
       - pattern: <new>/*.ipynb
   ```
5. **Add a top-level link in [docs/en/index.md](en/index.md) and
   [docs/ja/index.md](ja/index.md)** alongside the other section bullets.
6. **Register the section in [docs/build.sh](build.sh)**:
   - Add `"<new>"` to `SYNC_DIRS` if its `.py` sources should be synced
     to `.ipynb` during `sync`, `build`, and `page-build` workflows. This is
     usually safe even for credentialed pages because jupytext sync does not
     execute code.
   - Add `"<new>"` to `TARGET_DIRS` only if the section's notebooks can be
     bulk-executed without credentials, network access, or other side effects.
     Sections like `integration/` stay out of `TARGET_DIRS` and rely on
     page-level execution or docs-test skips for credentialed pages.
7. **Update [tests/docs/test_tutorials.py](../tests/docs/test_tutorials.py)'s
   `TUTORIAL_PATTERNS`**
   if the section's notebooks should be exercised by the docs tests:
   ```python
   "docs/en/<new>/**/*.py",
   "docs/en/<new>/**/*.ipynb",
   ```
   The English patterns also select Japanese pages with a localization record.
   Prefer adding the directory pattern and then skipping only the
   specific credentialed or side-effecting pages via `SKIP_TUTORIALS`.
8. **Update the `Directory Guide` section of this README** to
   mention the new directory.
9. **Describe the section's scope** in both index introductions. Update the
   [template table](skeletons/README.md#available-skeletons) with the template
   pair for this section, reusing an existing pair when it fits.

After these steps, run `./docs/build.sh build` to verify the new section
appears in the rendered nav and that auto-managed content (chip
blocks on articles, browse-by-tag cloud on the new `index.md`)
shows up correctly inside `_build_src/`. The Tags toc itself is
discovered via the existing `pattern: "tags/*.md"` entry in each
language's `myst.yml` ([en](en/myst.yml), [ja](ja/myst.yml)), so it
does not need touching.

### Tags

Articles under `{tutorial,hands-on,algorithm,usage,integration}/` are
tag-filterable in both English and Japanese. Tags are declared in each article's
jupytext frontmatter as shown in the skeletons.

Tags are language-agnostic (same string for `en` and `ja`). The build
pipeline runs [docs/scripts/build_doc_tags.py](scripts/build_doc_tags.py)
against `_build_src/`
(the scratch copy) and turns those declarations into:

Section index cards can also show an article thumbnail. Add an optional
`thumbnail:` field to the same article frontmatter; the value is emitted
as written into the matching section card. When `thumbnail:` is omitted,
the card uses `../../assets/qamomile_logo.png`. Paths should resolve from
the section index page (for shared assets, that usually means
`../../assets/<image>`). Inline code spans in card bodies are converted
to raw `<code>` elements in the build copy because MyST card bodies do
not currently parse inline Markdown there.

| Output | Where it ends up | In git? |
|---|---|---|
| Tag landing page: chip cloud, all/any match controls, and one card per tagged article (the multi-tag filter) | `_build_src/<lang>/tags/index.md` | no |
| Inline tag chips at the top of each article | injected into the `.py`/`.ipynb` inside `_build_src/<lang>/<section>/` | no |
| Section-index card tag chips, thumbnail slots, and header links | injected into cards inside `_build_src/<lang>/<section>/index.md` | no |
| Browse-by-tag chip cloud on each section's `index.md` | injected into `_build_src/<lang>/<section>/index.md` | no |

Where the script injects in the build-dir copy:

| Where | How the script finds the spot |
|---|---|
| Article `.py` body | inserted right after the first H1 |
| Section `index.md` cards | matched by each card's `:link:` target (or an already linked header) and the corresponding article slug; generated output links the header so card tags can remain clickable |
| Tag filter result cards | reuse the matching section `index.md` card body as the article summary |
| Section `index.md` browse block | a whole `## Browse by tag` section is synthesised and inserted before the article card grid, or before the H2 that introduces that grid |

The landing page is filtered in the browser by
[docs/assets/tag-filter.js](assets/tag-filter.js), which `inject_colab_launch.py`
copies into each build and links from every HTML page. Clicking tag chips selects
them, and the match switch chooses whether an article needs all or any of the
selected tags. The selection lives only in the URL (`?tags=a,b&match=any`), so
filtered views can be bookmarked or shared. Every tag chip on the site
(article tops, section cards, browse-by-tag clouds, and the landing page
itself) links to `/tags?tags=<tag>`, so a click lands on the filter with
that tag preselected and the reader can add more tags there. The script only sets classes and
attributes on the generated elements, and the `qamomile-tag-filter-*` class
names are shared between `build_doc_tags.py`, the script, and
`custom-theme.css` (a test keeps them in sync). Without JavaScript the controls
stay hidden and the landing page shows every card unfiltered, so a chip
click does not narrow the list. There are no per-tag pages.

The landing page is picked up by mystmd via a single
`- pattern: "tags/*.md"` toc entry in each language's `myst.yml`
([en](en/myst.yml), [ja](ja/myst.yml)) with `hidden: true`, so the
script does **not** maintain any region inside those files. The committed
source therefore has no tag-managed regions to track — articles and
section index page summaries stay hand-written. The API reference has a separate
auto-generated TOC region in `myst.yml`, managed by
[docs/generate_api.py](generate_api.py).

`./docs/build.sh build`, `./docs/build.sh build-en`, and
`./docs/build.sh build-ja` run `setup_build_src` (copy → inject →
jupytext sync) before MyST builds, so RTD and local builds stay in sync
without manual steps. PRs that change tag taxonomy or article tags only
diff the actual `tags:` frontmatter line, not the chip-block churn that
comes with it.

#### Tag whitelist

Allowed tags live in `ALLOWED_TAGS` inside
[docs/scripts/build_doc_tags.py](scripts/build_doc_tags.py). The taxonomy is intentionally small.
The whitelist is **enforced by CI** via
[tests/docs/test_tag_whitelist.py](../tests/docs/test_tag_whitelist.py) — any PR that uses a tag outside
the set fails the unit-test job. If `test_tag_whitelist` fails on a PR,
fix the typo in the article frontmatter, or extend `ALLOWED_TAGS` only
when the new tag is intentional and approved.

**Adding a new tag is a deliberate maintainer decision**, not a
side-effect of writing an article. Stay within the existing set
unless the project owner has explicitly approved the new tag. Release
notes (`release_notes/`) are intentionally out of scope and never tagged.

## Troubleshooting

### "No module named 'qamomile'"

Ensure documentation dependencies are installed in the active environment:

```bash
uv sync --frozen --group docs --extra hugr
```

### Port 8000 already in use

```bash
cd docs/en/_build/html
uv run python -m http.server 8001
```

## Additional Resources

- [Jupyter Book Documentation](https://jupyterbook.org/)
- [Jupytext Documentation](https://jupytext.readthedocs.io/)
- [MyST Markdown Guide](https://myst-parser.readthedocs.io/)
- [Qamomile GitHub](https://github.com/Jij-Inc/Qamomile)

## License

Same license as the main Qamomile project.
