"""Find English and Japanese documentation sources changed during review."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Iterator
from pathlib import Path

SOURCE_PATHS = [
    f":(glob)docs/{language}/**/*.{suffix}"
    for language in ("en", "ja")
    for suffix in ("md", "py")
]


def git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=root)


def review_base(revision: str) -> tuple[Path, str]:
    root = Path(
        os.fsdecode(git(Path.cwd(), "rev-parse", "--show-toplevel")).rstrip("\n")
    )
    base = git(root, "merge-base", revision, "HEAD").decode().strip()
    return root, base


def changed_pages(root: Path, base: str) -> Iterator[tuple[Path | None, Path]]:
    """Yield old and current source paths, preserving the baseline for renames."""
    status = git(
        root,
        "diff",
        "--name-status",
        "-z",
        "--find-renames",
        "--diff-filter=AMRT",
        base,
        "--",
        *SOURCE_PATHS,
    )
    fields = iter(os.fsdecode(status).split("\0")[:-1])
    for change in fields:
        path = Path(next(fields))
        if change.startswith("R"):
            yield path, Path(next(fields))
        else:
            old_path = None if change == "A" else path
            yield old_path, path

    others = git(
        root, "ls-files", "--others", "--exclude-standard", "-z", "--", *SOURCE_PATHS
    )
    for name in os.fsdecode(others).split("\0")[:-1]:
        yield None, Path(name)
