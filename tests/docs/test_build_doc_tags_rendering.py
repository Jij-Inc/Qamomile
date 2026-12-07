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
    assert '<a class="tag-chip" href="../tags/algorithm.md">algorithm</a>' in rendered
    assert (
        '<a class="tag-chip" href="../tags/optimization.md">optimization</a>'
        in rendered
    )
    assert "tag-chip-static" not in rendered
    assert "<code>qaoa_state</code>" in rendered


def test_tag_page_results_are_cards() -> None:
    """Per-tag result pages should render article results as full cards."""
    mod = _load_build_doc_tags()
    article = _article(
        mod,
        title="Steane [7,1,3] Code",
        card_body="CSS construction with <code>qaoa_state</code> as inline code.",
    )

    rendered = mod._render_tag_page(
        "algorithm",
        [article],
        mod.STRINGS["en"],
        ["algorithm", "optimization"],
    )

    assert "::::{grid} 1 1 1 1" in rendered
    assert ":::{card}" in rendered
    assert (
        ":header: [**Steane \\[7,1,3\\] Code**](../algorithm/qaoa_maxcut.ipynb)"
        in rendered
    )
    assert "CSS construction with <code>qaoa_state</code> as inline code." in rendered
    assert '<a class="tag-chip" href="./algorithm.md">algorithm</a>' in rendered
    assert '<a class="tag-chip" href="./optimization.md">optimization</a>' in rendered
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
