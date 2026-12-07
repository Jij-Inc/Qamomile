"""Verify prose breaks against source line numbers and Markdown structure."""

from pathlib import Path

import pytest

pytestmark = pytest.mark.docs


def diagnostics(source: str, suffix: str = ".md") -> list[tuple[int, int, str]]:
    from docs.check_prose_breaks import prose_breaks

    return list(prose_breaks(Path("page" + suffix), source))


def test_break_types_and_physical_lines() -> None:
    assert diagnostics(
        "# Title\n\n英語と\n日本語。\n\n"
        "Line with spaces   \nnext line.\n\n"
        "Line with a slash\\\nnext line.\n\n"
        "Use <BR /> or leave a blank line.\n"
    ) == [
        (3, 4, "manual line wrap inside a paragraph"),
        (6, 6, "forced line break from trailing spaces"),
        (9, 9, "forced line break from backslash"),
        (12, 12, "forced line break from HTML <br>"),
    ]


@pytest.mark.parametrize(
    ("marker", "kind"),
    [("  ", "trailing spaces"), ("\\", "backslash")],
)
def test_marker_at_end_of_paragraph(marker: str, kind: str) -> None:
    assert diagnostics(f"One paragraph.{marker}\r\n\r\nAnother paragraph.") == [
        (1, 1, f"forced line break from {kind}"),
    ]


def test_jupytext_scans_only_markdown_cells() -> None:
    source = (
        '# %%\ntext = """\n# %% [markdown]\n# example\n# text\n"""\n'
        "# %% [markdown]\n# ## Heading\n#\n# これは\n# 説明です。\n"
        "# %% [raw]\n# unprocessed\n# text\n"
        "# %% [markdown]\n# End.  \n"
        '# %%\n# trailing spaces  \ncode = "<br>"\n'
    )
    assert diagnostics(source, ".py") == [
        (10, 11, "manual line wrap inside a paragraph"),
        (16, 16, "forced line break from trailing spaces"),
    ]


def test_inline_code_and_math_preserve_positions() -> None:
    source = (
        "A ``multiline `code`\n<br/>`` span and a formula $a\n+b$ are allowed,\n"
        "but this line is wrapped.\n\n"
        r"An escaped tag \<br> and the string `<br />` are examples."
    )
    assert diagnostics(source) == [(3, 4, "manual line wrap inside a paragraph")]


def test_directive_contents_and_offsets() -> None:
    source = (
        "::::{grid} 1\n\n:::{card}\n:header: **Title**\n:link: page\n"
        "This card's prose\nis wrapped.\n:::\n::::\n\n"
        "```{figure} image.png\n:width: 100%\n\nA caption<br>continues.\n```"
    )
    assert diagnostics(source) == [
        (6, 7, "manual line wrap inside a paragraph"),
        (14, 14, "forced line break from HTML <br>"),
    ]


def test_structural_lines_and_literal_blocks() -> None:
    source = (
        "---\nslug: tutorial\ntags: [algorithm]\n---\n"
        "(anchor)=\n# Heading\n\nA standalone paragraph.\n\n"
        "1. First item.\n2. Second item.\n   - Nested item.\n\n"
        "| left | right |\n| --- | --- |\n| value | <br> |\n\n"
        "[^1]: A footnote.\n[^2]: Another footnote.\n\n"
        "Term\n: Its definition.\n\n"
        "~~~python\nfirst  \nsecond = '<br>'\n~~~\n\n"
        "    # indented code  \n    value = '<br>'\n\n"
        "% comment\n% another comment\n\n"
        "```{math}\nA = \\begin{pmatrix}a & b \\\\\nc & d\\end{pmatrix}\n```\n"
        ":::{note}\n:class: margin\n:caption: |\n  First option line\n  Another line\nA note.\n:::\n"
    )
    assert diagnostics(source) == []


def test_adjacent_display_math_interrupts_wrapped_paragraphs() -> None:
    source = (
        "A wrapped\nintroduction.\n$$\n"
        "\\begin{pmatrix}\na & b \\\\\nc & d\n\\end{pmatrix}\n$$\n"
        "A wrapped\nconclusion.\n"
    )
    assert diagnostics(source) == [
        (1, 2, "manual line wrap inside a paragraph"),
        (9, 10, "manual line wrap inside a paragraph"),
    ]


def test_html_breaks_exclude_literal_elements_comments_and_table_rows() -> None:
    source = (
        "<p>普通の文章<br>に改行があります。</p>\n\n"
        "<p><code><br/></code> ends here.</p>\n\n"
        "<!-- <br> -->\n\n"
        "<pre>\n<br>\n</pre>\n\n"
        "<table><tr><td>one<br>two</td></tr></table>\n\n"
        "<br />\n- one\n- two\n\n"
        "The literal <code><br></code> appears here."
    )
    assert diagnostics(source) == [
        (1, 1, "forced line break from HTML <br>"),
        (13, 13, "forced line break from HTML <br>"),
    ]


def test_triple_quoted_markdown_cell() -> None:
    source = '# %% [markdown]\n"""\nA.\n\nB\ncontinues.\n"""\n'
    assert diagnostics(source, ".py") == [(5, 6, "manual line wrap inside a paragraph")]


def test_bracket_delimited_display_math() -> None:
    source = "Intro.\n\\[\na & b \\\\\nc & d\n\\]\nConclusion.\n"
    assert diagnostics(source) == []
