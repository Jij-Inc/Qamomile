"""Exercise the pre-review prose check against actual branch and worktree edits."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from docs.check_changed_prose import main

pytestmark = pytest.mark.docs


def git(*args: str) -> None:
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Docs test",
            "-c",
            "user.email=docs@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-c",
            f"core.hooksPath={os.devnull}",
            *args,
        ],
        check=True,
        capture_output=True,
    )


@pytest.fixture
def page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    git("init", "-q", "-b", "main")
    page = Path("docs/en/old page.md")
    page.parent.mkdir(parents=True)
    page.write_text(
        "An inherited\nline wrap.\n\nFirst paragraph.\n\nSecond paragraph.\n"
    )
    git("add", ".")
    git("commit", "-qm", "Baseline")
    git("update-ref", "refs/remotes/origin/main", "HEAD")
    git("switch", "-qc", "review")
    return page


def test_deleted_separator_in_committed_page(page: Path, capsys):
    page.write_text(
        page.read_text().replace("paragraph.\n\nSecond", "paragraph.\nSecond")
    )
    git("commit", "-qam", "Remove separator")
    assert main([]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith(f"{page}:4:")


def test_removing_code_fence_exposes_unchanged_lines_as_prose(page: Path, capsys):
    page.write_text("~~~text\nTwo example\nlines of code.\n~~~\n")
    git("commit", "-qam", "Fence example")
    page.write_text("Two example\nlines of code.\n")
    assert main(["--base", "HEAD"]) == 1
    assert capsys.readouterr().out.startswith(f"{page}:1:")


def test_new_staged_unstaged_and_untracked_breaks(page: Path, capsys):
    # A clean rename and unrelated edits carry the inherited wrap forward.
    moved = page.with_name("renamed page.md")
    git("mv", str(page), str(moved))
    git("commit", "-qm", "Rename existing article")
    assert main([]) == 0
    with moved.open("a") as stream:
        stream.write("\nChanged <br> paragraph.\n")
    git("add", str(moved))
    with moved.open("a") as stream:
        stream.write("\nUnstaged <br/> paragraph.\n")

    new_page = Path("docs/ja/tutorial/new.py")
    new_page.parent.mkdir(parents=True)
    new_page.write_text("# %% [markdown]\n# 段落の\n# 続き。\n")
    new_page.with_suffix(".ipynb").write_text('{"raw": "<br>"}')
    Path("docs/README.md").write_text("Developer\nguide.\n")

    assert main(["--base", "main"]) == 1
    messages = capsys.readouterr().out.splitlines()
    assert sorted(line.partition(": ")[0] for line in messages) == sorted(
        [f"{moved}:8", f"{moved}:10", f"{new_page}:2"]
    )


def test_branch_uses_merge_base_even_after_main_moves(page: Path):
    git("switch", "-q", "main")
    page.write_text("Updated upstream paragraph.\n")
    git("commit", "-qam", "Update main independently")
    git("switch", "-q", "review")
    # Comparing directly to main's tip would misclassify the old wrap as new.
    with page.open("a") as stream:
        stream.write("\nA single added paragraph.\n")
    assert main(["--base", "main"]) == 0


def test_missing_base_fails_visibly(page: Path, capsys):
    assert main(["--base", "missing-ref"]) == 2
    assert "Cannot check documentation changes" in capsys.readouterr().err
