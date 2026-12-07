"""Check section card and article title changes in a temporary repository."""

from pathlib import Path

import pytest

from docs.check_card_titles import main
from tests.docs.test_changed_prose import git

pytestmark = pytest.mark.docs


def article(title: str, section: str = "algorithm") -> str:
    return f"# %% [markdown]\n# ---\n# tags: [{section}]\n# ---\n#\n# # {title}\n"


def card(title: str) -> str:
    return f":::{{card}}\n:header: **{title}**\n:link: search\nDescription.\n:::\n"


@pytest.fixture
def section(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    git("init", "-q", "-b", "main")
    section = Path("docs/en/algorithm")
    section.mkdir(parents=True)
    (section / "index.md").write_text(card("Search"))
    (section / "search.py").write_text(article("Search"))
    git("add", ".")
    git("commit", "-qm", "Add article")
    git("update-ref", "refs/remotes/origin/main", "HEAD")
    return section


@pytest.mark.parametrize("first_edit", ["card", "article"])
def test_rename_requires_both_titles(section: Path, first_edit: str, capsys):
    index = section / "index.md"
    page = section / "search.py"
    if first_edit == "card":
        index.write_text(card("Grover Search"))
    else:
        page.write_text(article("Grover Search"))
    git("commit", "-qam", "Rename one title")

    assert main([]) == 1
    assert "Grover Search" in capsys.readouterr().out
    index.write_text(card("Grover Search"))
    page.write_text(article("Grover Search"))
    assert main([]) == 0


def test_inherited_mismatch_survives_unrelated_edits(section: Path):
    index = section / "index.md"
    page = section / "search.py"
    page.write_text(article("Existing long title"))
    git("commit", "-qam", "Record existing mismatch")
    index.write_text(card("Search").replace("Description.", "Updated description."))
    with page.open("a") as stream:
        stream.write("#\n# A new paragraph.\n")

    assert main(["--base", "HEAD"]) == 0
    index.write_text(card("Another short title"))
    assert main(["--base", "HEAD"]) == 1


@pytest.mark.parametrize(
    ("language", "title", "renamed"),
    [
        ("en", "First Kernel", "Renamed Kernel"),
        ("ja", "最初のカーネル", "新しいカーネル"),
    ],
)
def test_untracked_numbered_tutorial_card(
    section: Path, language, title, renamed, capsys
):
    directory = section.parents[1] / language / "tutorial"
    directory.mkdir(parents=True)
    page = directory / "01_kernel.py"
    page.write_text(article(title, "tutorial"))
    (directory / "index.md").write_text(
        f":::{{card}}\n:header: [**1. {title}**](01_kernel.ipynb)\n:::\n"
    )

    assert main([]) == 0
    page.write_text(article(renamed, "tutorial"))
    assert main([]) == 1
    assert renamed in capsys.readouterr().out


@pytest.mark.parametrize("field", ["title", "short_title"])
def test_sidebar_override_can_diverge_from_card_and_heading(section: Path, field: str):
    page = section / "search.py"
    page.write_text(
        article("Search").replace("# tags:", f"# {field}: Old name\n# tags:")
    )
    assert main([]) == 1


def test_numbered_algorithm_card_differs_from_unnumbered_article(section: Path):
    (section / "01_search.py").write_text(article("Search"))
    (section / "index.md").write_text(
        card("1. Search").replace(":link: search", ":link: 01_search")
    )
    assert main([]) == 1
