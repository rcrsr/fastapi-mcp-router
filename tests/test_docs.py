"""Tests that the Markdown documentation stays navigable and complete.

Covers relative links and heading anchors across README.md, CHANGELOG.md, docs/, and
examples/README.md, and that every public export has a heading in docs/reference.md.
"""

import re
from pathlib import Path

import pytest

import fastapi_mcp_router

ROOT = Path(__file__).resolve().parent.parent
PAGES = sorted(
    [ROOT / "README.md", ROOT / "CHANGELOG.md", ROOT / "examples" / "README.md", *(ROOT / "docs").glob("*.md")]
)
LINK = re.compile(r"\]\(([^)\s]+)\)")
HEADING = re.compile(r"^#+\s+(.*)$")


def _anchors(page: Path) -> set[str]:
    anchors: set[str] = set()
    in_fence = False
    for line in page.read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            in_fence = not in_fence
        match = None if in_fence else HEADING.match(line)
        if match:
            title = match.group(1).strip().lower().replace("\\", "")
            anchors.add(re.sub(r"[^\w\- ]", "", title).replace(" ", "-"))
    return anchors


@pytest.mark.unit
@pytest.mark.parametrize("page", PAGES, ids=lambda page: str(page.relative_to(ROOT)))
def test_resolve_relative_links_in_page(page: Path) -> None:
    broken: list[str] = []
    for link in LINK.findall(page.read_text(encoding="utf-8")):
        if link.startswith(("http://", "https://", "mailto:")):
            continue
        path, _, anchor = link.partition("#")
        target = (page.parent / path).resolve() if path else page
        if not target.exists():
            broken.append(link)
            continue
        if anchor and target.suffix == ".md" and anchor not in _anchors(target):
            broken.append(link)
    assert broken == []


@pytest.mark.unit
def test_document_every_public_export_in_reference() -> None:
    documented = _anchors(ROOT / "docs" / "reference.md")
    missing = [name for name in fastapi_mcp_router.__all__ if name.lower() not in documented]
    assert missing == []
