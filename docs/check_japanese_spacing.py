"""Report spaces between Japanese text and ASCII words or digits in article sources."""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from collections.abc import Callable, Iterator
from html.parser import HTMLParser
from pathlib import Path

from markdown_it import MarkdownIt
from markdown_it.rules_inline import StateInline, image, link
from markdown_it.rules_inline.backticks import backtick
from markdown_it.token import Token
from mdit_py_plugins.myst_role import myst_role_plugin
from mdit_py_plugins.texmath import texmath_plugin

from docs.check_prose_breaks import _markdown_cells, _parser, prose_directive_body

_JAPANESE = r"々〆〇ぁ-ゖゝ-ゟァ-ヺー-ヿㇰ-ㇿ㐀-䶿一-鿿豈-﫿ｦ-ﾟ\U00020000-\U0002FA1F\U00030000-\U000323AF"
_BOUNDARY = re.compile(
    rf"(?<=[{_JAPANESE}]) +(?=[a-zA-Z0-9])|(?<=[a-zA-Z0-9]) +(?=[{_JAPANESE}])"
)
_URL = re.compile(r"(?:https?|ftp)://[^\s<>\x00]+", re.IGNORECASE)


class _HTMLProse(HTMLParser):
    """Collect text readers see, preserving source lines and skipping literal elements."""

    _literal = {"code", "pre", "kbd", "script", "style", "textarea", "math", "svg"}

    def __init__(self) -> None:
        super().__init__()
        self.depth = 0
        self.lines: dict[int, list[str]] = defaultdict(list)

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in self._literal:
            self.depth += 1
        if tag in self._literal or tag in {"br", "p", "li", "td", "th", "div"}:
            self.lines[self.getpos()[0] - 1].append("\x00")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._literal:
            self.depth = max(0, self.depth - 1)

    def handle_data(self, data: str) -> None:
        if not self.depth:
            for n, line in enumerate(data.split("\n"), self.getpos()[0] - 1):
                self.lines[n].append(line)


InlineRule = Callable[[StateInline, bool], bool]


def _track_end_line(rule: InlineRule) -> InlineRule:
    """Keep physical line numbers when inline Markdown hides source newlines."""

    def tracked(state: StateInline, silent: bool) -> bool:
        start = state.pos
        count = len(state.tokens)
        matched = rule(state, silent)
        if (
            matched
            and not silent
            and len(state.tokens) > count
            and "\n" in state.src[start : state.pos]
        ):
            state.tokens[-1].meta["end_line"] = state.src.count("\n", 0, state.pos)
        return matched

    return tracked


def _inline_lines(children: list[Token], first_line: int) -> Iterator[tuple[int, str]]:
    line = first_line
    parts: list[str] = []
    html = _HTMLProse()
    autolink = False
    for child in children:
        if child.type in {"softbreak", "hardbreak"}:
            yield line, "".join(parts)
            parts.clear()
            line = first_line + child.meta["line"] + 1
            continue
        end_line = child.meta.get("end_line")
        if child.type == "html_inline":
            html.feed(child.content)
            if html.lines:
                parts.append("\x00")
                html.lines.clear()
        elif child.type in {"link_open", "link_close"} and child.markup == "autolink":
            autolink = child.type == "link_open"
            parts.append("\x00")
        elif html.depth or autolink:
            pass
        elif child.type == "text":
            parts.append(child.content)
        elif child.type == "code_inline":
            # The outer edges are visible prose boundaries. Ignore the code inside.
            parts.append(child.content[:1] + "\x00")
            if end_line is not None:
                yield line, "".join(parts)
                parts.clear()
                line = first_line + end_line
            parts.append(child.content[-1:])
            continue
        elif child.type in {
            "em_open",
            "em_close",
            "strong_open",
            "strong_close",
            "link_open",
            "link_close",
        }:
            pass
        else:
            parts.append("\x00")
        next_line = (
            first_line + end_line
            if end_line is not None
            else line + child.content.count("\n")
        )
        if next_line != line:
            yield line, "".join(parts)
            parts.clear()
            line = next_line
    yield line, "".join(parts)


def _markdown_spacing(
    parser: MarkdownIt, source: str, first_line: int
) -> Iterator[tuple[int, str]]:
    for token in parser.parse(source):
        if token.map is None:
            continue
        start = first_line + token.map[0]
        if token.type in {"colon_fence", "fence"}:
            body = prose_directive_body(token, start)
            if body is not None:
                body_line, markdown = body
                options = token.content.splitlines()[: body_line - start - 1]
                for offset, option in enumerate(options, 1):
                    if title := re.match(
                        r":(?:header|title|caption):[ \t]+(.+)", option
                    ):
                        yield from _markdown_spacing(parser, title[1], start + offset)
                yield from _markdown_spacing(parser, markdown, body_line)
            continue
        if token.type == "inline":
            lines = _inline_lines(token.children or [], start)
        elif token.type == "html_block":
            html = _HTMLProse()
            html.feed(token.content)
            html.close()
            lines = (
                (start + offset, "".join(parts)) for offset, parts in html.lines.items()
            )
        else:
            continue
        for line, prose in lines:
            prose = _URL.sub("\x00", prose)
            for space in _BOUNDARY.finditer(prose):
                yield line, prose[space.start() - 1 : space.end() + 1]


def japanese_spacing(path: Path, source: str) -> Iterator[tuple[int, str]]:
    """Yield each offending boundary and its one-based source line."""
    parser = _parser().use(myst_role_plugin).use(texmath_plugin, delimiters="brackets")
    for name, rule in (("backticks", backtick), ("link", link), ("image", image)):
        parser.inline.ruler.at(name, _track_end_line(rule))
    for first_line, markdown in _markdown_cells(path, source):
        yield from _markdown_spacing(parser, markdown, first_line)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths", nargs="+", type=Path, help="Japanese .md or Jupytext .py source"
    )
    args = parser.parse_args(argv)
    found = False
    for path in args.paths:
        if path.suffix not in {".md", ".py"}:
            parser.error(f"expected a .md or .py source: {path}")
        for line, boundary in japanese_spacing(path, path.read_text(encoding="utf-8")):
            print(
                f"{path}:{line}: remove space between Japanese and ASCII in {boundary!r}"
            )
            found = True
    return int(found)


if __name__ == "__main__":
    raise SystemExit(main())
