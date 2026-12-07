"""Report paragraph breaks introduced in English and Japanese documentation."""

from __future__ import annotations

import argparse
import subprocess
import sys
from difflib import SequenceMatcher
from pathlib import Path

from docs.changed_pages import changed_pages, git, review_base
from docs.check_prose_breaks import prose_breaks


def _introduced_breaks(
    path: Path, source: str, old_path: Path | None, original: str
) -> list[tuple[int, int, str]]:
    findings = list(prose_breaks(path, source))
    if not findings or old_path is None:
        return findings

    # Carry existing findings across unchanged lines. A break also becomes new
    # when deleting a blank line or changing markup joins previously separate text.
    matches = SequenceMatcher(
        None, original.splitlines(), source.splitlines(), autojunk=False
    )
    line_map = {
        block.a + i + 1: block.b + i + 1
        for block in matches.get_matching_blocks()
        for i in range(block.size)
    }
    inherited = {
        (line_map[first], line_map[last], message)
        for first, last, message in prose_breaks(old_path, original)
        if first in line_map and last in line_map
    }
    return [finding for finding in findings if finding not in inherited]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        default="origin/main",
        help="branch or revision to compare with (default: origin/main)",
    )
    args = parser.parse_args(argv)

    try:
        root, base = review_base(args.base)
        failed = False
        for old_path, path in changed_pages(root, base):
            current = root / path
            if current.is_symlink():
                continue
            source = current.read_text(encoding="utf-8")
            original = (
                git(root, "show", f"{base}:{old_path}").decode() if old_path else ""
            )
            for line, _, message in _introduced_breaks(
                path, source, old_path, original
            ):
                print(f"{path}:{line}: {message}")
                failed = True
        return int(failed)
    except (OSError, UnicodeError, subprocess.CalledProcessError) as exc:
        print(f"Cannot check documentation changes: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
