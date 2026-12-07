"""Exercise Japanese spacing checks on the prose readers see."""

from pathlib import Path

import pytest

from docs.check_japanese_spacing import japanese_spacing, main

pytestmark = pytest.mark.docs


def boundaries(markdown: str) -> list[tuple[int, str]]:
    return list(japanese_spacing(Path("page.md"), markdown))


def test_report_each_space_in_the_original_sentence():
    assert boundaries("手法を Qamomile で実装します。") == [(1, "を Q"), (1, "e で")]
    assert boundaries("手法をQamomileで実装します。") == []


def test_headings_link_labels_and_formatting():
    assert boundaries(
        "# 手法 2 の例\n\n"
        '手法を [**Qamomile**](<https://example.test/日本 語> "手法 Q") で実装。\n'
        "[解説 ABC の記事](page.md)。"
    ) == [(1, "法 2"), (1, "2 の"), (3, "を Q"), (3, "e で"), (4, "説 A"), (4, "C の")]


def test_exclude_math_code_urls_and_preserve_physical_lines():
    assert boundaries(
        "説明\n\n"
        "文中の `変数 x`、$日本 x$、\\(日本 x\\)、<code>変数 x</code>。\n"
        "URL <https://example.test/日本> と https://example.test/日本 があります。\n\n"
        "```python\n値 = '日本 x'\n```\n\n"
        "$$\n日本 x\n$$\n\n"
        "複数行の`日本 x\nabc` の例。"
    ) == [(15, "c の")]


def test_jupytext_markdown_and_directives_only(tmp_path: Path, capsys):
    page = tmp_path / "article.py"
    source = (
        '# %%\nexample = "日本 Qamomile 例"\n'
        "# %% [markdown]\n# :::{note}\n# 本文 3 件。\n# :::\n"
        "# %% [raw]\n# 日本 Q\n"
    )
    page.write_text(source)
    assert main([str(page)]) == 1
    errors = capsys.readouterr().out.splitlines()
    assert len(errors) == 2
    assert all(line.startswith(f"{page}:5:") for line in errors)
    page.write_text(source.replace("本文 3 件", "本文3件"))
    assert main([str(page)]) == 0
    assert not capsys.readouterr().out


def test_html_prose_and_literal_content():
    assert boundaries(
        '<p title="属性 A">手法を <a href="dest">Qamomile</a> で実装。</p>\n'
        "<pre>日本 x</pre>\n"
        "<p>数 1 <code>変数 x</code>です。</p>"
    ) == [(1, "を Q"), (1, "e で"), (3, "数 1")]
    assert boundaries("A<code>変数 x</code> 本と、日本<br/> API。") == []


def test_card_titles_and_multiline_link_labels():
    assert boundaries(
        ":::{card}\n:header: **手法 2**\n:link: 日本 x.ipynb\n"
        "[複数行の\nQamomile](article) の例。\n:::"
    ) == [(2, "法 2"), (5, "e の")]
