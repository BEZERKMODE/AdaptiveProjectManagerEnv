"""
Print one version's section of CHANGELOG.md: the release notes for a tag.

    python scripts/changelog_section.py v1.2.0          # or 1.2.0
    python scripts/changelog_section.py v1.2.0 --changelog path/to/CHANGELOG.md

Prints the body of the "## [1.2.0] - <date>" section (without the heading).
Exits 1 if the section is missing or empty, so a release can't go out without
notes. .github/workflows/release.yml runs it for the pushed tag. Standard
library only.
"""

import argparse
import re
import sys
from pathlib import Path

CHANGELOG = Path(__file__).resolve().parent.parent / "CHANGELOG.md"


def section(text: str, version: str) -> str:
    """The body of the "## [version]" section of a Keep a Changelog file.

    Raises:
        LookupError: If there is no such section or it is empty.
    """
    version = version[1:] if version.startswith("v") else version
    heading = re.compile(rf"^## \[{re.escape(version)}\](?:\s+-\s+.*)?$", re.M)
    match = heading.search(text)
    if match is None:
        raise LookupError(f"CHANGELOG.md has no '## [{version}] - <date>' section")
    following = re.compile(r"^## \[", re.M).search(text, match.end())
    # Link reference definitions ("[1.2.0]: https://...") end the last section.
    links = re.compile(r"^\[[^\]]+\]:\s", re.M).search(text, match.end())
    ends = [m.start() for m in (following, links) if m is not None]
    body = text[match.end() : min(ends) if ends else len(text)].strip()
    if not body:
        raise LookupError(f"CHANGELOG.md section [{version}] is empty")
    return body


def main() -> None:
    parser = argparse.ArgumentParser(description="Print one version's CHANGELOG.md section.")
    parser.add_argument("version", help="version or tag, e.g. 1.2.0 or v1.2.0")
    parser.add_argument("--changelog", type=Path, default=CHANGELOG)
    args = parser.parse_args()
    try:
        print(section(args.changelog.read_text(encoding="utf-8"), args.version))
    except LookupError as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
