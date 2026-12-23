"""Verify generated documentation tag cards keep navigation clickable."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "docs" / "scripts" / "build_doc_tags.py"

pytestmark = pytest.mark.docs


def _load_build_doc_tags():
    """Import ``build_doc_tags.py`` as an isolated module for rendering tests."""
    spec = importlib.util.spec_from_file_location("build_doc_tags_rendering", SCRIPT)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["build_doc_tags_rendering"] = module
    spec.loader.exec_module(module)
    return module


def _article(
    mod,
    title: str = "QAOA for MaxCut",
    card_body: str | None = "Build a QAOA circuit with `qaoa_state`.",
):
    """Build a minimal tagged article fixture."""
    return mod.Article(
        section="algorithm",
        slug="qaoa_maxcut",
        title=title,
        tags=("algorithm", "optimization"),
        thumbnail=None,
        py_path=PROJECT_ROOT / "docs" / "en" / "algorithm" / "qaoa_maxcut.py",
        card_body=card_body,
    )


@pytest.mark.parametrize("link", ["qaoa_maxcut", "qaoa_maxcut.ipynb"])
def test_section_card_tags_are_clickable(link: str) -> None:
    """Section cards should link their title and keep tag chips clickable."""
    mod = _load_build_doc_tags()
    article = _article(mod)
    card = f""":::{{card}}
:header: **QAOA for MaxCut**
:link: {link}
Build a QAOA circuit with `qaoa_state`.
:::
"""

    rendered = mod.CARD_DIRECTIVE_RE.sub(
        lambda match: mod._enhance_card_block(match, {article.slug: article}),
        card,
    )

    assert ":link:" not in rendered
    assert f":header: [**QAOA for MaxCut**]({link})" in rendered
    assert '<a class="tag-chip" href="/tags?tags=algorithm">algorithm</a>' in rendered
    assert (
        '<a class="tag-chip" href="/tags?tags=optimization">optimization</a>'
        in rendered
    )
    assert "tag-chip-static" not in rendered
    assert "<code>qaoa_state</code>" in rendered


def test_filter_page_results_are_cards_with_filter_chips() -> None:
    """Filter page results render as full cards whose chips open the filter."""
    mod = _load_build_doc_tags()
    article = _article(
        mod,
        title="Steane [7,1,3] Code",
        card_body="CSS construction with <code>qaoa_state</code> as inline code.",
    )

    rendered = mod._render_tags_index(
        mod._tag_map([article]), [article], mod.STRINGS["en"]
    )

    assert "::::{grid} 1 1 1 1" in rendered
    assert ":::{card}" in rendered
    assert (
        ":header: [**Steane \\[7,1,3\\] Code**](../algorithm/qaoa_maxcut.ipynb)"
        in rendered
    )
    assert "CSS construction with <code>qaoa_state</code> as inline code." in rendered
    assert '<a class="tag-chip" href="/tags?tags=algorithm">algorithm</a>' in rendered
    assert "### [" not in rendered
    assert "tag-chip-static" not in rendered


@pytest.mark.parametrize("link", ["qaoa_maxcut", "qaoa_maxcut.ipynb"])
def test_section_card_body_extraction_reuses_handwritten_summary(
    tmp_path: Path, link: str
) -> None:
    """Section card body extraction should map card summaries by article slug."""
    mod = _load_build_doc_tags()
    index = tmp_path / "index.md"
    index.write_text(
        f"""::::{{grid}} 1 1 1 1

:::{{card}}
:header: **QAOA for MaxCut**
:link: {link}
Build a QAOA circuit with `qaoa_state`.
:::

::::
""",
        encoding="utf-8",
    )

    bodies = mod._extract_section_card_bodies(index)

    assert bodies == {
        "qaoa_maxcut": "Build a QAOA circuit with <code>qaoa_state</code>."
    }


@pytest.fixture(scope="module", params=("en", "ja"))
def built_book(request):
    """Read page URLs from a local HTML build, including custom MyST slugs."""
    override = os.environ.get("QAMOMILE_BUILT_DOCS")
    docs = Path(override) if override else PROJECT_ROOT / "docs"
    language = docs / request.param
    html = language / "_build" / "html"
    if not html.exists() and override is None:
        pytest.skip(f"Build the {request.param} HTML book to check card destinations")
    assert html.is_dir(), f"Missing HTML build: {html}"
    references = json.loads((html / "myst.xref.json").read_text())["references"]
    routes = {}
    for ref in references:
        if ref["kind"] == "page":
            page = json.loads((html / ref["data"].lstrip("/")).read_text())
            routes[page["location"]] = ref["url"]
    return language, html, routes


def _wrong_card_destinations(
    source_index: str, rendered_index: str, section: str, routes: dict[str, str]
) -> list[str]:
    from bs4 import BeautifulSoup

    mod = _load_build_doc_tags()
    # MyST's static HTML includes the deployment prefix, while its page URLs omit it.
    base = re.search(r'"BASE_URL":\s*"([^"]*)"', rendered_index)
    prefix = base[1].rstrip("/") if base else ""
    index_url = prefix + routes[f"/{section}/index.md"]
    soup = BeautifulSoup(rendered_index, "html.parser")
    cards = soup.select("article .myst-card")
    sources = list(mod.CARD_DIRECTIVE_RE.finditer(source_index))
    assert sources and len(cards) == len(sources), section
    wrong_destinations = []
    for source, card in zip(sources, cards, strict=True):
        link = mod._extract_card_link(source["body"])
        assert link, source.group(0)
        target = Path(urlsplit(link).path)
        if not target.suffix:
            target = target.with_suffix(".ipynb")
        expected = prefix + routes[f"/{section}/{target}"]
        anchors = card.select(".myst-card-header a[href]")
        assert len(anchors) == 1, (section, link)
        href = anchors[0]["href"]
        assert isinstance(href, str), (section, link)
        actual = urljoin(index_url + "/", href)
        if actual != expected:
            wrong_destinations.append(f"{link}: expected {expected}, got {actual}")
    return wrong_destinations


@pytest.mark.parametrize("section", _load_build_doc_tags().SECTIONS)
def test_rendered_section_cards_open_article_tops(built_book, section: str) -> None:
    """Each rendered card must take the reader to the intended sibling article."""
    language, html, routes = built_book
    index = language / section / "index.md"
    page = html / routes[f"/{section}/index.md"].strip("/") / "index.html"
    errors = _wrong_card_destinations(
        index.read_text(encoding="utf-8"),
        page.read_text(encoding="utf-8"),
        section,
        routes,
    )
    assert not errors, "\n".join(errors)


@pytest.mark.parametrize(
    ("link", "href", "valid"),
    [
        ("qdrift", "/algorithm/qdrift", True),
        ("qdrift.ipynb", "/algorithm/qdrift", True),
        ("qdrift", "/api/stdlib/qdrift#qdrift", False),
        ("qdrift", "/algorithm/qdrift#qdrift", False),
    ],
)
def test_card_destination_check(link: str, href: str, valid: bool) -> None:
    source = f":::{{card}}\n:header: qDRIFT\n:link: {link}\n:::\n"
    rendered = f"""<article><div class="myst-card"><div class="myst-card-header">
    <a href="{href}">qDRIFT</a></div></div></article>"""
    target = "/algorithm/qdrift"
    routes = {"/algorithm/index.md": "/algorithm", "/algorithm/qdrift.ipynb": target}
    assert _wrong_card_destinations(source, rendered, "algorithm", routes) == (
        [] if valid else [f"{link}: expected {target}, got {href}"]
    )


@pytest.mark.parametrize(
    "link",
    [
        "https://example.com/docs",
        "mailto:docs@example.com",
        "tel:+8100000000",
        "urn:isbn:9780000000000",
        "//example.com/docs",
    ],
)
def test_card_link_slug_ignores_external_links(link: str) -> None:
    """Card link slug extraction should ignore URI-style external links."""
    mod = _load_build_doc_tags()

    assert mod._card_link_slug(link) is None


def test_card_link_slug_keeps_sibling_article_links() -> None:
    """Card link slug extraction should keep local article links."""
    mod = _load_build_doc_tags()

    assert mod._card_link_slug("qaoa_maxcut.ipynb?view=card#overview") == "qaoa_maxcut"


def test_strip_browse_by_tag_section_removes_stale_heading() -> None:
    """Browse-by-tag stripping should remove headings with old localized text."""
    mod = _load_build_doc_tags()
    text = f"""# Algorithms

Intro text.

## Old tag heading

{mod.BROWSE_BEGIN}
chips
{mod.BROWSE_END}

::::{{grid}} 1 1 1 1
::::
"""

    stripped = mod._strip_browse_by_tag_section(text)

    assert "Old tag heading" not in stripped
    assert mod.BROWSE_BEGIN not in stripped
    assert mod.BROWSE_END not in stripped
    assert "::::{grid} 1 1 1 1" in stripped


def _multi_tag_articles(mod):
    """Three articles across two sections; the first two share several tags."""
    root = PROJECT_ROOT / "docs" / "en"

    def make(section: str, slug: str, title: str, tags: tuple[str, ...]):
        return mod.Article(
            section=section,
            slug=slug,
            title=title,
            tags=tags,
            thumbnail=None,
            py_path=root / section / f"{slug}.py",
        )

    return [
        make("usage", "b_usage", "Zeta usage", ("usage", "finance", "variational")),
        make("algorithm", "z_algo", "Zulu algorithm", ("algorithm", "finance")),
        make("algorithm", "a_algo", "Alpha algorithm", ("algorithm", "variational")),
    ]


def _render_index(mod, articles, locale: str = "en") -> str:
    return mod._render_tags_index(mod._tag_map(articles), articles, mod.STRINGS[locale])


def test_tags_index_lists_each_article_once_in_section_then_title_order() -> None:
    """Multi-tag articles are one card each, ordered by section then title."""
    mod = _load_build_doc_tags()
    articles = _multi_tag_articles(mod)

    rendered = _render_index(mod, articles)

    headers = re.findall(r"^:header: \[\*\*(.+?)\*\*\]\((.+?)\)$", rendered, re.M)
    assert [h[0] for h in headers] == [
        "Alpha algorithm",
        "Zulu algorithm",
        "Zeta usage",
    ]
    assert [h[1] for h in headers] == [
        "../algorithm/a_algo.ipynb",
        "../algorithm/z_algo.ipynb",
        "../usage/b_usage.ipynb",
    ]
    assert rendered.count(":::{card}") == len(articles)


def test_tags_index_cards_sit_inside_the_results_grid() -> None:
    """The filter script finds cards through the results grid class."""
    mod = _load_build_doc_tags()
    rendered = _render_index(mod, _multi_tag_articles(mod))

    grid = re.search(
        r"::::\{grid\} 1 1 1 1\n:class: qamomile-tag-filter-results\n(.*?)\n::::\n",
        rendered,
        re.S,
    )
    assert grid is not None
    assert grid.group(1).count(":::{card}") == 3
    # The empty-state message comes after the grid, never inside it.
    assert "qamomile-tag-filter-empty" not in grid.group(1)
    assert rendered.index("qamomile-tag-filter-empty") > grid.end() - 1


def test_tags_index_has_chip_cloud_and_controls() -> None:
    """The landing page carries a chip per tag and the match controls."""
    mod = _load_build_doc_tags()
    rendered = _render_index(mod, _multi_tag_articles(mod))

    cloud = re.search(
        r'<div class="qamomile-tag-filter-chips">(.*?)</div>', rendered, re.S
    )
    assert cloud is not None
    assert re.findall(r'href="/tags\?tags=([a-z-]+)"', cloud.group(1)) == [
        "algorithm",
        "finance",
        "usage",
        "variational",
    ]
    controls = re.search(
        r'<div class="qamomile-tag-filter-controls">(.*)</div>', rendered
    )
    assert controls is not None
    for cls in (
        "qamomile-tag-filter-match-all",
        "qamomile-tag-filter-match-any",
        "qamomile-tag-filter-clear",
        "qamomile-tag-filter-count",
    ):
        assert cls in controls.group(1)
    # The count span is empty: the script fills it through data-count.
    assert '<span class="qamomile-tag-filter-count"></span>' in rendered
    assert "Showing" in rendered and "of 3 articles" in rendered


def test_tags_index_japanese_copy_is_localised() -> None:
    """Japanese pages use Japanese control copy, not the English strings."""
    mod = _load_build_doc_tags()
    rendered = _render_index(mod, _multi_tag_articles(mod), locale="ja")

    assert mod.STRINGS["ja"]["filter_match_any"] in rendered
    assert "3 件中" in rendered
    assert "Showing" not in rendered
    assert "any tag" not in rendered


def test_every_chip_links_to_the_filter_page_for_its_tag() -> None:
    """A chip on any surface opens ``/tags?tags=<its own tag>``."""
    mod = _load_build_doc_tags()
    articles = _multi_tag_articles(mod)
    surfaces = {
        "article top": mod._build_chip_block(articles[0], mod.STRINGS["en"]),
        "generated card": mod._render_article_card(articles[0], "../a/x.ipynb"),
        "tags index": _render_index(mod, articles),
    }
    chip = re.compile(r'<a class="tag-chip" href="([^"]*)">([^<]*)</a>')

    assert mod._chip("finance") == (
        '<a class="tag-chip" href="/tags?tags=finance">finance</a>'
    )
    for surface, text in surfaces.items():
        found = chip.findall(text)
        assert found, surface
        for href, tag in found:
            assert href == f"/{mod.TAGS_INDEX_SLUG}?tags={tag}", (surface, href)


def test_tags_landing_page_slug_is_the_chip_target() -> None:
    """The landing page's frontmatter slug is the path every chip links to."""
    mod = _load_build_doc_tags()
    rendered = _render_index(mod, _multi_tag_articles(mod))

    assert f"\nslug: {mod.TAGS_INDEX_SLUG}\n" in rendered
    assert f'href="/{mod.TAGS_INDEX_SLUG}?tags=finance"' in rendered


def test_section_browse_by_tag_cloud_chips_open_the_filter(tmp_path: Path) -> None:
    """The browse-by-tag cloud injected into a section index links to the filter."""
    mod = _load_build_doc_tags()
    index = tmp_path / "index.md"
    index.write_text("# Algorithms\n\n::::{grid} 1 1 1 1\n::::\n", encoding="utf-8")
    articles = _multi_tag_articles(mod)

    mod._inject_browse_by_tag(
        index, "algorithm", mod._tag_map(articles), mod.STRINGS["en"]
    )

    text = index.read_text(encoding="utf-8")
    assert mod.BROWSE_BEGIN in text
    assert '<a class="tag-chip" href="/tags?tags=finance">finance</a>' in text
    assert "../tags/" not in text


def test_build_leaves_only_the_filter_page_in_tags_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A build writes ``tags/index.md`` only and deletes stale per-tag pages."""
    mod = _load_build_doc_tags()
    monkeypatch.setattr(mod, "DOCS_ROOT", tmp_path)
    section = tmp_path / "en" / "algorithm"
    section.mkdir(parents=True)
    (section / "qaoa_maxcut.py").write_text(
        "# %% [markdown]\n# ---\n# tags: [algorithm, finance]\n# ---\n"
        "#\n# # An article\n",
        encoding="utf-8",
    )
    tags_dir = tmp_path / "en" / "tags"
    tags_dir.mkdir()
    (tags_dir / "finance.md").write_text("# old per-tag page\n", encoding="utf-8")
    (tags_dir / "retired-tag.md").write_text("# gone\n", encoding="utf-8")

    _, removed = mod._build_for_locale("en")

    assert sorted(p.name for p in tags_dir.iterdir()) == ["index.md"]
    assert {p.name for p in removed} == {"finance.md", "retired-tag.md"}
    assert '<a class="tag-chip" href="/tags?tags=finance">' in (
        tags_dir / "index.md"
    ).read_text(encoding="utf-8")


def test_tag_filter_class_names_agree_across_renderer_script_and_css() -> None:
    """Every shared class is emitted or defined, and every emitted one is used."""
    mod = _load_build_doc_tags()
    articles = _multi_tag_articles(mod)
    pattern = re.compile(r"qamomile-tag-filter-[a-z]+(?:-[a-z]+)*")

    emitted = set(pattern.findall(_render_index(mod, articles)))
    emitted |= set(pattern.findall(mod._render_article_card(articles[0], "x.ipynb")))
    script = set(
        pattern.findall(
            (PROJECT_ROOT / "docs" / "assets" / "tag-filter.js").read_text("utf-8")
        )
    )
    styles = set(
        pattern.findall(
            (PROJECT_ROOT / "docs" / "assets" / "custom-theme.css").read_text("utf-8")
        )
    )

    assert script, "tag-filter.js references no shared classes"
    assert script <= emitted | styles, sorted(script - emitted - styles)
    assert emitted <= script | styles, sorted(emitted - script - styles)
