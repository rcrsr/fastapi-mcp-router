"""Tests that the Markdown documentation stays navigable and complete.

Covers relative links and heading anchors across README.md, CHANGELOG.md, docs/, and
examples/README.md, and that every public export has a heading in docs/reference.md.
"""

import ast
import re
from pathlib import Path

import pytest

import fastapi_mcp_router
from fastapi_mcp_router.runtime_post import _LOWEST_LEGACY_VERSION
from fastapi_mcp_router.stateless import _ALL_PROTOCOL_VERSIONS, _SUPPORTED_PROTOCOL_VERSIONS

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
def test_list_every_public_export_in_reference_index() -> None:
    text = (ROOT / "docs" / "reference.md").read_text(encoding="utf-8")
    index = text.split("\n## ", 1)[0]
    indexed = {name.removesuffix("()") for name in re.findall(r"\[`([^`]+)`\]\(#", index)}
    missing = [name for name in fastapi_mcp_router.__all__ if name not in indexed]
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


def _literal_status_codes(tree: ast.AST) -> set[int]:
    """Return every integer literal passed as a ``status_code=`` keyword in a parsed module."""
    return {
        node.value.value
        for node in ast.walk(tree)
        if isinstance(node, ast.keyword)
        and node.arg == "status_code"
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, int)
    }


def _status_table_text() -> str:
    text = (ROOT / "docs" / "router.md").read_text(encoding="utf-8")
    section = text.split("### HTTP Status Codes", 1)[1]
    return re.split(r"^#+ ", section, maxsplit=1, flags=re.MULTILINE)[0]


@pytest.mark.unit
def test_document_every_response_status_in_router_table() -> None:
    """Every literal ``status_code=`` in the package appears as a token in the router status table.

    Computed statuses (a variable or expression) are not checked.
    """
    table = _status_table_text()
    documented = set(re.findall(r"(?<!\d)\d{3}(?!\d)", table))
    used = {
        code
        for path in sorted((ROOT / "fastapi_mcp_router").glob("*.py"))
        for code in _literal_status_codes(ast.parse(path.read_text(encoding="utf-8")))
    }

    assert sorted(str(code) for code in used if str(code) not in documented) == []


@pytest.mark.unit
def test_collect_literal_status_codes_detects_integer_literals_only() -> None:
    """The AST check collects integer literals and ignores computed statuses."""
    tree = ast.parse("JSONResponse(status_code=499)\nJSONResponse(status_code=code)\nJSONResponse(status_code=a + 1)")

    assert _literal_status_codes(tree) == {499}


_VERSION = re.compile(r"\d{4}-\d{2}-\d{2}")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("page", "anchor", "expected"),
    [
        ("protocol.md", "Legacy whitelist (highest to lowest):", _SUPPORTED_PROTOCOL_VERSIONS),
        ("protocol.md", "newest first:", _ALL_PROTOCOL_VERSIONS),
        ("protocol.md", '"supportedVersions": [', _ALL_PROTOCOL_VERSIONS),
        ("concepts.md", "| **Legacy** |", tuple(reversed(_SUPPORTED_PROTOCOL_VERSIONS))),
        ("design-decisions.md", "**Four protocol versions, one endpoint.**", tuple(reversed(_ALL_PROTOCOL_VERSIONS))),
        ("router.md", "**Legacy** means the session-based protocol versions", tuple(reversed(_ALL_PROTOCOL_VERSIONS))),
        ("router.md", "**Legacy versions** (", _SUPPORTED_PROTOCOL_VERSIONS),
    ],
)
def test_list_supported_versions_in_doc_line(page: str, anchor: str, expected: tuple[str, ...]) -> None:
    """The versions listed after an anchor phrase, to the end of its line, match the code constants."""
    text = (ROOT / "docs" / page).read_text(encoding="utf-8")
    assert text.count(anchor) == 1
    after = text.split(anchor, 1)[1].split("\n", 1)[0]

    assert tuple(_VERSION.findall(after)) == expected


@pytest.mark.unit
@pytest.mark.parametrize("versions", [_SUPPORTED_PROTOCOL_VERSIONS, _ALL_PROTOCOL_VERSIONS])
def test_order_supported_versions_newest_first(versions: tuple[str, ...]) -> None:
    """Each version tuple is sorted newest first."""
    assert versions == tuple(sorted(versions, reverse=True))


@pytest.mark.unit
def test_lowest_legacy_version_is_first_legacy_release() -> None:
    """The version assumed for a missing header is the oldest legacy release."""
    assert _LOWEST_LEGACY_VERSION == "2025-03-26"
