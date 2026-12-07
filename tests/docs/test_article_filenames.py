"""Verify that documentation article files use lowercase snake_case names.

The file name of an article is its URL slug and the link target of its
section-index card, so a mixed-case or hyphenated name is user-visible. The
rule is stated in the docs-authoring skill's page conventions.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCS_ROOT = PROJECT_ROOT / "docs"
ARTICLE_SUFFIXES = frozenset({".py", ".ipynb"})
SNAKE_CASE = re.compile(r"[a-z0-9]+(_[a-z0-9]+)*")

pytestmark = pytest.mark.docs


def _article_files() -> list[Path]:
    """Collect the article sources and notebooks of every docs section.

    Returns:
        list[Path]: Sorted ``.py`` and ``.ipynb`` files directly under each
            section directory of ``docs/en`` and ``docs/ja``.
    """
    files: list[Path] = []
    for language in ("en", "ja"):
        for path in (DOCS_ROOT / language).glob("*/*"):
            if path.parent.name.startswith(("_", ".")):
                continue
            if path.suffix in ARTICLE_SUFFIXES:
                files.append(path)
    return sorted(files)


_ARTICLE_FILES = _article_files()


@pytest.mark.parametrize(
    "path",
    _ARTICLE_FILES,
    ids=[str(path.relative_to(PROJECT_ROOT)) for path in _ARTICLE_FILES],
)
def test_article_filename_is_lowercase_snake_case(path: Path) -> None:
    """An article file name has only lowercase letters, digits, and underscores."""
    assert SNAKE_CASE.fullmatch(path.stem), (
        f"{path.relative_to(PROJECT_ROOT)} is not lowercase snake_case. "
        "Rename it using lowercase letters, digits, and underscores, for "
        "example portfolio_pce.py, and update its section index card."
    )


def test_article_discovery_is_nonempty() -> None:
    """Discovery must find articles, or the parametrized test checks nothing."""
    assert _ARTICLE_FILES, f"No article files found under {DOCS_ROOT}."
