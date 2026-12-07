"""Locate artificial breaks in Markdown paragraphs and Jupytext Markdown cells."""

from __future__ import annotations

import io
import re
import tokenize
from collections.abc import Callable, Iterator
from html.parser import HTMLParser
from pathlib import Path

from markdown_it import MarkdownIt
from markdown_it.rules_block import StateBlock
from markdown_it.rules_inline import StateInline, escape, html_inline, newline
from markdown_it.token import Token
from mdit_py_plugins.amsmath import amsmath_plugin
from mdit_py_plugins.colon_fence import colon_fence_plugin
from mdit_py_plugins.deflist import deflist_plugin
from mdit_py_plugins.dollarmath import dollarmath_plugin
from mdit_py_plugins.footnote import footnote_plugin
from mdit_py_plugins.front_matter import front_matter_plugin
from mdit_py_plugins.myst_blocks import myst_block_plugin

Break = tuple[int, int, str]
_CELL_MARKER = re.compile(r"^#\s*%%(?:\s|$)")
# These directives parse their bodies as Markdown. Other fences (e.g. math,
# code-cell, mermaid and toctree) have their own body syntax.
_PROSE_DIRECTIVES = {
    "admonition",
    "attention",
    "caution",
    "danger",
    "error",
    "hint",
    "important",
    "note",
    "seealso",
    "tip",
    "warning",
    "card",
    "grid",
    "grid-item",
    "grid-item-card",
    "figure",
    "tab-set",
    "tab-item",
    "dropdown",
}


class _HTMLBreaks(HTMLParser):
    """Locate br elements in HTML text, including raw HTML blocks."""

    _excluded = {"pre", "code", "table", "script", "style", "textarea"}

    def __init__(self) -> None:
        super().__init__()
        self.excluded_depth = 0
        self.break_lines: list[int] = []

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in self._excluded:
            self.excluded_depth += 1
        elif tag == "br" and not self.excluded_depth:
            self.break_lines.append(self.getpos()[0] - 1)

    def handle_endtag(self, tag: str) -> None:
        if tag in self._excluded and self.excluded_depth:
            self.excluded_depth -= 1

    def breaks(self, fragment: str, first_line: int) -> Iterator[Break]:
        self.reset()
        self.break_lines.clear()
        self.feed(fragment)
        for offset in self.break_lines:
            yield (
                first_line + offset,
                first_line + offset,
                "forced line break from HTML <br>",
            )


def _with_line_number(
    rule: Callable[[StateInline, bool], bool],
) -> Callable[[StateInline, bool], bool]:
    """Record the physical location before the parser normalizes inline content."""

    def annotate(state: StateInline, silent: bool) -> bool:
        start = state.pos
        if not rule(state, silent):
            return False
        if not silent:
            token = state.tokens[-1]
            if token.type in {"softbreak", "hardbreak", "html_inline"}:
                token.meta["line"] = state.src.count("\n", 0, start)
                token.meta["marker"] = state.src[start]
        return True

    return annotate


def _display_math_starts(state: StateBlock, start: int, end: int, silent: bool) -> bool:
    """Allow a display equation to interrupt prose without a separating blank line."""
    pos = state.bMarks[start] + state.tShift[start]
    return silent and state.src.startswith("$$", pos)


def _bracket_math(state: StateBlock, start: int, end: int, silent: bool) -> bool:
    """Consume a bracket-delimited display equation within its enclosing block."""
    pos = state.bMarks[start] + state.tShift[start]
    if not state.src.startswith(r"\[", pos) or state.is_code_block(start):
        return False
    for row in range(start, end):
        if state.src[state.bMarks[row] : state.eMarks[row]].rstrip().endswith(r"\]"):
            if not silent:
                state.line = row + 1
            return True
    return False


def _parser() -> MarkdownIt:
    parser = (
        MarkdownIt("commonmark")
        .enable("table")
        .use(deflist_plugin)
        .use(footnote_plugin)
        .use(front_matter_plugin)
        .use(myst_block_plugin)
        .use(colon_fence_plugin)
        .use(dollarmath_plugin, double_inline=True)
        .use(amsmath_plugin)
    )
    parser.block.ruler.before(
        "math_block",
        "display_math_starts",
        _display_math_starts,
        {"alt": ["paragraph"]},
    )
    parser.block.ruler.before(
        "fence", "bracket_math", _bracket_math, {"alt": ["paragraph"]}
    )
    for name, rule in (
        ("newline", newline),
        ("escape", escape),
        ("html_inline", html_inline),
    ):
        parser.inline.ruler.at(name, _with_line_number(rule))
    return parser


def _markdown_cells(path: Path, source: str) -> Iterator[tuple[int, str]]:
    """Yield a one-based starting line and the unwrapped Markdown of each cell."""
    if path.suffix == ".md":
        yield 1, source
        return
    if path.suffix != ".py":
        return

    lines = source.splitlines()
    # Python's tokenizer keeps marker-like text inside a code string in its cell.
    markers = [
        (token.start[0], token.string)
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT
        and not token.start[1]
        and _CELL_MARKER.match(token.string)
    ]
    markers.append((len(lines) + 1, ""))
    for (marker, header), (next_marker, _) in zip(markers, markers[1:]):
        if re.match(r"^#\s*%%\s+\[markdown\]", header):
            cell = lines[marker : next_marker - 1]
            # Markdown cells may also be delimited by Python triple quotes.
            quoted = re.fullmatch(
                r"""(\s*)[rR]?("{3}|'{3})(.*?)\2\s*""", "\n".join(cell), re.DOTALL
            )
            if quoted:
                yield marker + 1 + quoted[1].count("\n"), quoted[3]
            else:
                yield (
                    marker + 1,
                    "\n".join(
                        line.removeprefix("#").removeprefix(" ") for line in cell
                    ),
                )


def prose_directive_body(token: Token, first_line: int) -> tuple[int, str] | None:
    """Return the first source line and Markdown body of a prose directive."""
    directive = re.match(r"\{([\w-]+)\}", token.info.strip())
    if not directive or directive[1] not in _PROSE_DIRECTIVES:
        return None
    options = re.match(r"(?::[\w-]+:.*\n(?:[ \t]+.*\n)*)*", token.content)
    assert options is not None
    return first_line + 1 + options[0].count("\n"), token.content[options.end() :]


def _markdown_breaks(
    parser: MarkdownIt, source: str, first_line: int
) -> Iterator[Break]:
    lines = source.splitlines()
    tokens = []
    env = {}
    parser.block.parse(source, parser, env, tokens)
    for index, token in enumerate(tokens):
        if token.map is None:
            continue
        start, end = token.map
        number = first_line + start
        if token.type in {"colon_fence", "fence"}:
            body = prose_directive_body(token, number)
            if body is not None:
                body_line, markdown = body
                yield from _markdown_breaks(parser, markdown, body_line)
            continue

        html = _HTMLBreaks()
        if token.type == "html_block":
            yield from html.breaks(token.content, number)
            continue
        if token.type != "inline" or tokens[index - 1].type != "paragraph_open":
            continue
        content = token.content

        # Block parsing trims the final line of a paragraph. Restore a terminal
        # hard-break marker and supply a newline so the inline parser sees it.
        content = content.rstrip(" ")
        last_line = lines[end - 1]
        spaces = len(last_line) - len(last_line.rstrip(" "))
        if spaces >= 2 or content.endswith("\\"):
            content += " " * spaces + "\n."
        children = []
        parser.inline.parse(content, parser, env, children)
        for child in children:
            if "line" not in child.meta:
                continue
            line = number + child.meta["line"]
            if child.type == "html_inline":
                yield from html.breaks(child.content, line)
                continue
            if html.excluded_depth:
                continue
            if child.type == "softbreak" and line < first_line + end - 1:
                yield line, line + 1, "manual line wrap inside a paragraph"
            elif child.type == "hardbreak":
                marker = (
                    "backslash" if child.meta["marker"] == "\\" else "trailing spaces"
                )
                yield line, line, f"forced line break from {marker}"


def prose_breaks(path: Path, source: str) -> Iterator[Break]:
    """Yield inclusive source line ranges and a diagnostic for each prose break."""
    parser = _parser()
    source = source.replace("\r\n", "\n").replace("\r", "\n")
    for first_line, markdown in _markdown_cells(path, source):
        yield from _markdown_breaks(parser, markdown, first_line)
