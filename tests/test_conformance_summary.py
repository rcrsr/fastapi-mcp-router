"""Tests for conformance/summary.py."""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

SUMMARY_PY = Path(__file__).resolve().parent.parent / "conformance" / "summary.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("conformance_summary", SUMMARY_PY)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(root: Path, run: str, scenario: str, statuses: list[str]) -> None:
    directory = root / run / scenario
    directory.mkdir(parents=True)
    (directory / "checks.json").write_text(json.dumps([{"id": str(i), "status": s} for i, s in enumerate(statuses)]))


@pytest.fixture(name="summary")
def summary_fixture() -> ModuleType:
    return _load()


@pytest.mark.unit
def test_main_counts_checks_per_run(summary: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _write(tmp_path, "2025-11-25", "server-a-2026-12-09T17-22-10-145Z", ["SUCCESS", "SUCCESS", "SKIPPED"])
    _write(tmp_path, "2025-11-25", "server-b-2026-12-09T17-22-10-146Z", ["SUCCESS", "WARNING"])
    _write(tmp_path, "requirements-2026-07-28", "server-c-2026-12-09T17-22-11-001Z", ["SUCCESS"])

    code = summary.main([str(tmp_path)])

    out = capsys.readouterr().out
    assert code == 0
    assert "| 2025-11-25 | 2 | 3 | 0 | 1 | 1 |" in out
    assert "| requirements-2026-07-28 | 1 | 1 | 0 | 0 | 0 |" in out
    assert "No failed checks." in out


@pytest.mark.unit
def test_main_lists_failed_scenarios_with_stripped_names(
    summary: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(tmp_path, "2025-11-25", "server-tools-list-2026-12-09T17-22-10-145Z", ["SUCCESS", "FAILURE"])

    code = summary.main([str(tmp_path)])

    out = capsys.readouterr().out
    assert code == 0
    assert "- 2025-11-25: tools-list" in out
    assert "No failed checks." not in out


@pytest.mark.unit
def test_main_exits_one_when_no_results(
    summary: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "2025-11-25").mkdir()

    code = summary.main([str(tmp_path)])

    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert "no conformance results" in captured.err


@pytest.mark.unit
def test_main_exits_one_when_directory_missing(
    summary: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = summary.main([str(tmp_path / "missing")])

    assert code == 1
    assert "no conformance results" in capsys.readouterr().err


@pytest.mark.unit
def test_scenario_name_keeps_digits_in_name(summary: ModuleType) -> None:
    name = summary.scenario_name("server-json-schema-2020-12-2026-12-09T17-22-12-551Z")

    assert name == "json-schema-2020-12"


@pytest.mark.unit
def test_main_reports_scenario_without_checks_file_as_failed(
    summary: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(tmp_path, "2025-11-25", "server-a-2026-12-09T17-22-10-145Z", ["SUCCESS"])
    (tmp_path / "2025-11-25" / "server-b-2026-12-09T17-22-10-146Z").mkdir()

    code = summary.main([str(tmp_path)])

    out = capsys.readouterr().out
    assert code == 0
    assert "| 2025-11-25 | 2 | 1 | 0 | 0 | 0 |" in out
    assert "- 2025-11-25: b" in out


@pytest.mark.unit
def test_main_reports_malformed_checks_file_as_failed(
    summary: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    directory = tmp_path / "2025-11-25" / "server-a-2026-12-09T17-22-10-145Z"
    directory.mkdir(parents=True)
    (directory / "checks.json").write_text("{not json")

    code = summary.main([str(tmp_path)])

    out = capsys.readouterr().out
    assert code == 0
    assert "| 2025-11-25 | 1 | 0 | 0 | 0 | 0 |" in out
    assert "- 2025-11-25: a" in out


@pytest.mark.unit
@pytest.mark.parametrize("payload", ["null", "{}", '"text"', "[1]", '[{"status": "SUCCESS"}, null]'])
def test_collect_counts_non_list_of_objects_checks_as_failed(summary: ModuleType, tmp_path: Path, payload: str) -> None:
    directory = tmp_path / "2025-11-25" / "server-a-2026-12-09T17-22-10-145Z"
    directory.mkdir(parents=True)
    (directory / "checks.json").write_text(payload)

    runs, failed = summary.collect(tmp_path)

    assert runs["2025-11-25"][0] == 1
    assert failed == [("2025-11-25", "a")]
