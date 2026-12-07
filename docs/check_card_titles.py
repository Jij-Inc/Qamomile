"""Report new differences between section card titles and notebook article titles."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

from markdown_it import MarkdownIt

from docs.changed_pages import changed_pages, git, review_base
from docs.scripts import build_doc_tags as tags

_MARKDOWN = MarkdownIt()


def _visible_text(markdown: str) -> str:
    tokens = _MARKDOWN.parseInline(markdown)[0].children or []
    text = "".join(t.content for t in tokens if t.type in {"text", "code_inline"})
    return " ".join(text.split())


def _article_titles(source: str) -> tuple[str, str]:
    _, _, cell = tags._extract_first_markdown_cell(source)
    metadata, body = tags._parse_article_frontmatter(cell)
    heading = tags._extract_h1(body) or ""
    sidebar = metadata.get("short_title") or metadata.get("title") or heading
    return _visible_text(heading), _visible_text(str(sidebar))


def _cards(index: Path, source: str) -> Iterator[tuple[Path, str]]:
    for match in tags.CARD_DIRECTIVE_RE.finditer(source):
        body = match["body"]
        slug = tags._card_link_slug(tags._extract_card_link(body) or "")
        if slug:
            header = re.search(r"^:header:[ \t]*(.*)$", body, re.MULTILINE)
            yield (
                index.with_name(f"{slug}.py"),
                _visible_text(header[1] if header else ""),
            )


def _matches(page: Path, card: str, heading: str, sidebar: str) -> bool:
    if not heading or heading != sidebar:
        return False
    if card == heading:
        return True
    chapter = re.match(r"(\d+)_", page.stem)
    return bool(
        page.parent.name == "tutorial"
        and chapter
        and card == f"{int(chapter[1])}. {heading}"
    )


def _check_section(
    index: Path, root: Path, base: str, changes: dict[Path, Path | None]
) -> Iterator[str]:
    def original(path: Path, current: str) -> str:
        if path not in changes:
            return current
        old_path = changes[path]
        return git(root, "show", f"{base}:{old_path}").decode() if old_path else ""

    if not (root / index).is_file():
        return
    index_source = (root / index).read_text(encoding="utf-8")
    old_cards = set(_cards(changes.get(index) or index, original(index, index_source)))
    for page, card in _cards(index, index_source):
        old_page = changes.get(page, page)
        old_card = (old_page, card) in old_cards
        if old_card and page not in changes:
            continue
        if not (root / page).is_file():
            continue
        source = (root / page).read_text(encoding="utf-8")
        heading, sidebar = _article_titles(source)
        if _matches(page, card, heading, sidebar):
            continue
        if (
            old_card
            and old_page is not None
            and (heading, sidebar) == _article_titles(original(page, source))
            and not _matches(old_page, card, heading, sidebar)
        ):
            continue
        message = f"{index}: card {card!r} links to {page} with heading {heading!r}"
        if sidebar != heading:
            message += f" and sidebar title {sidebar!r}"
        yield message


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", default="origin/main", help="branch or revision to compare with"
    )
    args = parser.parse_args(argv)
    try:
        root, base = review_base(args.base)
        changes = {path: old for old, path in changed_pages(root, base)}
        indexes = {
            path.with_name("index.md")
            for path in changes
            if len(path.parts) == 4
            and path.parent.name in tags.SECTIONS
            and (path.suffix == ".py" or path.name == "index.md")
        }
        errors = [
            error
            for index in sorted(indexes)
            for error in _check_section(index, root, base, changes)
        ]
        for error in errors:
            print(error)
        return int(bool(errors))
    except (OSError, UnicodeError, subprocess.CalledProcessError) as exc:
        print(f"Cannot check card titles: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
