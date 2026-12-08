"""CHANGELOG.md and the release-notes extraction (plan #79)."""

import importlib.util
import re
from pathlib import Path

import pytest

from apm_env.graders.version import SCORING_VERSION

REPO_ROOT = Path(__file__).resolve().parent.parent
CHANGELOG = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")

_spec = importlib.util.spec_from_file_location(
    "changelog_section", REPO_ROOT / "scripts" / "changelog_section.py"
)
changelog_section = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(changelog_section)

SAMPLE = """# Changelog

## [Unreleased]

## [1.2.0] - 2027-01-15

### Fixed

- Something.

## [1.1.0] - 2026-12-24

### Added

- Another thing.

[1.2.0]: https://example.invalid/compare/v1.1.0...v1.2.0
[1.1.0]: https://example.invalid/releases/tag/v1.1.0
"""


def test_changelog_follows_keep_a_changelog():
    assert CHANGELOG.startswith("# Changelog\n")
    headings = re.findall(r"^## \[([^\]]+)\]", CHANGELOG, re.M)
    assert headings[0] == "Unreleased"
    for version in headings[1:]:
        assert re.fullmatch(r"\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?", version), version
        assert re.search(
            rf"^## \[{re.escape(version)}\] - \d{{4}}-\d{{2}}-\d{{2}}$", CHANGELOG, re.M
        )
    categories = set(re.findall(r"^### (.+)$", CHANGELOG, re.M))
    assert categories <= {
        "Scoring",
        "Added",
        "Changed",
        "Deprecated",
        "Removed",
        "Fixed",
        "Security",
    }


def test_changelog_names_the_current_scoring_version():
    assert f"`SCORING_VERSION` {SCORING_VERSION}" in CHANGELOG


@pytest.mark.parametrize("version", ["1.2.0", "v1.2.0"])
def test_section_returns_the_body_without_the_heading(version):
    assert changelog_section.section(SAMPLE, version) == "### Fixed\n\n- Something."


def test_last_section_stops_at_the_link_definitions():
    assert changelog_section.section(SAMPLE, "1.1.0") == "### Added\n\n- Another thing."


@pytest.mark.parametrize("version", ["1.3.0", "1.2", "Unreleased"])
def test_missing_or_empty_section_is_an_error(version):
    with pytest.raises(LookupError):
        changelog_section.section(SAMPLE, version)


def test_real_changelog_released_sections_are_not_empty():
    headings = re.findall(r"^## \[([^\]]+)\]", CHANGELOG, re.M)
    released = headings[1:]
    if released:
        for version in released:
            assert "### " in changelog_section.section(CHANGELOG, version)
    else:
        assert "### " in changelog_section.section(CHANGELOG, "Unreleased")
