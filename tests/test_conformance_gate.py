"""Tests for the tasks conformance gate function in conformance/run.sh."""

import re
import subprocess
from pathlib import Path

import pytest

RUN_SH = Path(__file__).resolve().parent.parent / "conformance" / "run.sh"

PRETTY_FAILURE = """[
  {"id": "a", "status": "SUCCESS"},
  {
    "id": "b",
    "status": "FAILURE"
  },
  {"id": "c", "status": "SUCCESS"}
]
"""
COMPACT_FAILURE = '[{"id":"a","status":"SUCCESS"},{"id":"b","status":"FAILURE"}]'
NO_FAILURE = """[
  {"id": "a", "status": "SUCCESS"},
  {"id": "b", "status": "SKIPPED"}
]
"""


def _gate_function() -> str:
    """Extract the check_tasks_gate function text from run.sh."""
    lines = RUN_SH.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if re.match(r"^check_tasks_gate\(\)", line))
    end = next(i for i in range(start + 1, len(lines)) if re.match(r"^}", lines[i]))
    return "\n".join(lines[start : end + 1])


def _run_gate(results_dir: Path) -> subprocess.CompletedProcess[str]:
    block = _gate_function()
    assert block.strip()
    return subprocess.run(
        ["bash", "-c", block + '\ncheck_tasks_gate "$1"', "_", str(results_dir)],
        capture_output=True,
        text=True,
    )


def _write_checks(results_dir: Path, name: str, content: str) -> Path:
    scenario = results_dir / name
    scenario.mkdir()
    path = scenario / "checks.json"
    path.write_text(content)
    return path


@pytest.mark.unit
def test_gate_function_is_extracted_from_run_sh() -> None:
    block = _gate_function()

    assert block.startswith("check_tasks_gate()")
    assert block.rstrip().endswith("}")


@pytest.mark.unit
def test_gate_fails_on_pretty_printed_failure_and_names_file(tmp_path: Path) -> None:
    checks = _write_checks(tmp_path, "server-tasks-x", PRETTY_FAILURE)

    result = _run_gate(tmp_path)

    assert result.returncode == 1
    assert str(checks) in result.stderr


@pytest.mark.unit
def test_gate_fails_on_compact_failure(tmp_path: Path) -> None:
    _write_checks(tmp_path, "server-tasks-x", COMPACT_FAILURE)

    result = _run_gate(tmp_path)

    assert result.returncode == 1


@pytest.mark.unit
def test_gate_passes_with_only_success_and_skipped(tmp_path: Path) -> None:
    _write_checks(tmp_path, "server-tasks-x", NO_FAILURE)

    result = _run_gate(tmp_path)

    assert result.returncode == 0, result.stderr


@pytest.mark.unit
def test_gate_fails_when_no_tasks_results_exist(tmp_path: Path) -> None:
    _write_checks(tmp_path, "server-other", PRETTY_FAILURE)

    result = _run_gate(tmp_path)

    assert result.returncode == 1
    assert "no server-tasks-* results" in result.stderr


def _function(name: str) -> str:
    """Extract one top-level function from run.sh."""
    lines = RUN_SH.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if re.match(rf"^{name}\(\)", line))
    end = next(i for i in range(start + 1, len(lines)) if re.match(r"^}", lines[i]))
    return "\n".join(lines[start : end + 1])


def _run_plan(*args: str) -> subprocess.CompletedProcess[str]:
    block = _function("plan_run")
    return subprocess.run(
        ["bash", "-c", block + '\nplan_run "$@"', "_", *args],
        capture_output=True,
        text=True,
    )


@pytest.mark.unit
@pytest.mark.parametrize("flags", [["--scenario", "x"], ["--scenario=x"], ["--suite", "all"], ["--suite=all"]])
def test_plan_skips_requirements_for_scenario_or_suite(flags: list[str]) -> None:
    result = _run_plan(*flags)

    assert result.returncode == 0
    assert result.stdout.strip() == "skip-requirements"
    assert "requirements run skipped" in result.stderr


@pytest.mark.unit
@pytest.mark.parametrize("flags", [["--scenario", "x"], ["--suite=all"]])
@pytest.mark.parametrize("requirements", [["--requirements", "2026-07-28"], ["--requirements=2026-07-28"]])
def test_plan_rejects_requirements_with_scenario_or_suite(flags: list[str], requirements: list[str]) -> None:
    result = _run_plan(*requirements, *flags)

    assert result.returncode == 2
    assert "--requirements cannot be combined" in result.stderr


@pytest.mark.unit
@pytest.mark.parametrize(
    "args",
    [
        ["--requirements", "--scenario", "x"],
        ["--requirements", "--suite=all"],
        ["--requirements", "2026-07-28", "--spec-version", "2025-06-18"],
        ["--requirements=2026-07-28", "--spec-version=2025-06-18"],
    ],
)
def test_plan_rejects_requirements_with_a_flag_in_place_of_its_revision_or_a_spec_version(args: list[str]) -> None:
    result = _run_plan(*args)

    assert result.returncode == 2
    assert result.stdout.strip() == ""


@pytest.mark.unit
def test_plan_rejects_requirements_followed_by_a_flag_other_than_a_narrowing_one() -> None:
    result = _run_plan("--requirements", "--filter", "x")

    assert result.returncode == 2
    assert "needs a revision" in result.stderr


@pytest.mark.unit
def test_plan_runs_everything_by_default() -> None:
    result = _run_plan()

    assert result.returncode == 0
    assert result.stdout.strip() == "all"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["--spec-version=2025-06-18"], "spec"),
        (["--spec-version", "2025-06-18"], "spec"),
        (["--requirements=2026-07-28"], "requirements 2026-07-28"),
        (["--requirements", "2026-07-28"], "requirements 2026-07-28"),
    ],
)
def test_plan_selects_explicit_run(args: list[str], expected: str) -> None:
    result = _run_plan(*args)

    assert result.returncode == 0
    assert result.stdout.strip() == expected
