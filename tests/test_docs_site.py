"""The mkdocs site (plan #128): every page in docs/ is in the navigation."""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def _nav_files(node) -> set:
    if isinstance(node, str):
        return {node}
    if isinstance(node, list):
        return set().union(*(_nav_files(item) for item in node)) if node else set()
    if isinstance(node, dict):
        return set().union(*(_nav_files(value) for value in node.values()))
    return set()


def test_every_markdown_page_is_in_the_navigation():
    config = yaml.safe_load((REPO_ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    in_nav = _nav_files(config["nav"])
    pages = {
        p.relative_to(REPO_ROOT / "docs").as_posix() for p in (REPO_ROOT / "docs").rglob("*.md")
    }
    assert pages == in_nav


def test_the_design_documents_live_in_docs():
    for name in ("Problem", "Architecture", "Tasks", "State_Actions", "Reward_Design"):
        assert (REPO_ROOT / "docs" / f"{name}.md").exists()
        assert not (REPO_ROOT / f"{name}.md").exists()
