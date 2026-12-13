"""Tests that the Markdown documentation stays navigable and complete.

Covers relative links and heading anchors across README.md, CHANGELOG.md, docs/, and
examples/README.md, and that every public export has a heading in docs/reference.md.
"""

import ast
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
    seen: dict[str, int] = {}
    in_fence = False
    for line in page.read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            in_fence = not in_fence
        match = None if in_fence else HEADING.match(line)
        if match:
            title = match.group(1).strip().lower().replace("\\", "")
            slug = re.sub(r"[^\w\- ]", "", title).replace(" ", "-")
            # GitHub suffixes repeated heading slugs with -1, -2, and so on.
            count = seen.get(slug, 0)
            seen[slug] = count + 1
            anchors.add(slug if count == 0 else f"{slug}-{count}")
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


@pytest.mark.unit
@pytest.mark.parametrize(
    "name",
    [
        "ToolDefinition",
        "PromptDefinition",
        "PromptArgument",
        "decode_cursor",
    ],
)
def test_omit_unexported_types_from_reference(name: str) -> None:
    reference = (ROOT / "docs" / "reference.md").read_text(encoding="utf-8")
    assert name not in fastapi_mcp_router.__all__
    assert name not in reference


def _python_blocks(page: Path) -> list[str]:
    return re.findall(r"^```python\n(.*?)^```", page.read_text(encoding="utf-8"), flags=re.DOTALL | re.MULTILINE)


@pytest.mark.unit
@pytest.mark.parametrize("source", _python_blocks(ROOT / "docs" / "testing.md"))
def test_run_python_blocks_in_testing_page(source: str) -> None:
    namespace: dict[str, object] = {"__name__": "testing_page_block"}
    exec(compile(source, "docs/testing.md", "exec"), namespace)
    tests = [value for key, value in namespace.items() if key.startswith("test_") and callable(value)]
    for test in tests:
        test()
    has_assert = any(isinstance(node, ast.Assert) for node in ast.parse(source).body)
    assert tests or has_assert
