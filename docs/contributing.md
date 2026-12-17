# Contributing

## Prerequisites

- Python 3.11 or later
- [uv](https://docs.astral.sh/uv/)
- Optional: Node.js 22, for the MCP conformance suite
- Optional: a Redis server, for the live Redis tests

## Setup

```bash
git clone https://github.com/rcrsr/fastapi-mcp-router.git
cd fastapi-mcp-router
uv sync --extra dev
uv run lefthook install
```

The git hooks run these checks for you:

| Hook | Checks |
|------|--------|
| pre-commit | `ruff` lint and format, `tach` import boundaries, module length |
| commit-msg | The first line starts with a conventional prefix: `feat`, `fix`, `docs`, `ci`, `test`, `chore`, `refactor`, `perf`, `build`, or `release`, e.g. `fix: reject empty cursor` |
| pre-push | `ty` type check and the full test suite (about 50 s) |

Skip the hooks for one commit with `LEFTHOOK=0 git commit ...`. CI runs the same checks, except the commit message prefix.

## Running Checks

```bash
# Tests with the coverage floor (98%)
uv run pytest

# Tests without coverage, for faster iteration
uv run pytest --no-cov

# Lint, format, types, import boundaries, module length (what CI runs)
uv run ruff check . && uv run ruff format --check . && uv run ty check . \
  && uv run tach check --exact && bash scripts/check-module-length.sh

# Redis store tests against a real Redis (DB 15 is flushed)
REDIS_URL=redis://localhost:6379/15 uv run pytest -m redis_live --no-cov

# Randomized concurrency stress tests (deselected by default)
uv run pytest -m stress --no-cov

# MCP conformance suite (needs Node.js; CI runs it on every pull request)
bash conformance/run.sh
```

## Code Layout

- `fastapi_mcp_router/` is flat: no sub-packages, and no `utils` or `helpers` modules. Put code in the module that owns the concern.
- [tach.toml](../tach.toml) defines which modules may import which.
- `scripts/check-module-length.sh` caps module length. When it or `ruff` flags size or complexity, split the code instead of adding `# noqa` or raising the cap.

## Pull Requests

- **Bug fixes start with a failing regression test:** a unit test in `tests/test_registry.py` for `registry.py`, an integration test for `router.py`.
- **Tests:** Write flat `test_verb_noun_scenario` functions, not test classes. Mark async tests with `@pytest.mark.asyncio`.
- **Docs:** Update the page in [docs/](README.md) that covers the behavior. `tests/test_docs.py` checks every relative link and anchor, and that every public export appears in [docs/reference.md](reference.md).
- **Store guarantees:** A guarantee of `SessionStore` or `TaskStore` lives in the base class docstring, and each bullet there names the contract check that tests it. Change the bullet and its check together; a test enforces that the two match one to one. A guarantee no check covers is not part of the interface. A guarantee that needs the backend's clock is checked through an optional harness hook, such as `SessionStoreHarness.elapse`, and skipped without it.
- **Changelog:** Add an entry under `## [Unreleased]` in [CHANGELOG.md](../CHANGELOG.md). Mark breaking changes `BREAKING` and include a migration note. Before 1.0, renamed or removed API gets no deprecation shim.

[CLAUDE.md](../CLAUDE.md) holds the full project conventions, written for coding agents.
