"""Print a Markdown summary of conformance results: counts per run and failed scenarios."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

_STATUSES = ("SUCCESS", "FAILURE", "WARNING", "SKIPPED")
_TIMESTAMP_SUFFIX = re.compile(r"-\d{4}-\d{2}-\d{2}T[\d-]+Z$")


def scenario_name(directory: str) -> str:
    """Strip the `server-` prefix and the timestamp suffix from a scenario directory name."""
    return _TIMESTAMP_SUFFIX.sub("", directory.removeprefix("server-"))


def collect(results: Path) -> tuple[dict[str, tuple[int, Counter[str]]], list[tuple[str, str]]]:
    """Read every checks.json under results.

    Returns:
        Per-run (scenario count, status counts) and (run, scenario) pairs with a failed check.
    """
    runs: dict[str, tuple[int, Counter[str]]] = {}
    failed: list[tuple[str, str]] = []
    for run_dir in sorted(p for p in results.iterdir() if p.is_dir()):
        scenarios = 0
        counts: Counter[str] = Counter()
        for checks_file in sorted(run_dir.glob("*/checks.json")):
            checks = json.loads(checks_file.read_text())
            statuses = [check.get("status") for check in checks]
            scenarios += 1
            counts.update(statuses)
            if "FAILURE" in statuses:
                failed.append((run_dir.name, scenario_name(checks_file.parent.name)))
        if scenarios:
            runs[run_dir.name] = (scenarios, counts)
    return runs, failed


def render(runs: dict[str, tuple[int, Counter[str]]], failed: list[tuple[str, str]]) -> str:
    """Render the Markdown table and the failed-scenario list."""
    lines = [
        "| Run | Scenarios | Passed | Failed | Warning | Skipped |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for run, (scenarios, counts) in runs.items():
        lines.append(f"| {run} | {scenarios} | " + " | ".join(str(counts[s]) for s in _STATUSES) + " |")
    lines.append("")
    if failed:
        lines.append("Scenarios with failed checks:")
        lines.extend(f"- {run}: {name}" for run, name in failed)
    else:
        lines.append("No failed checks.")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    """Print the summary for the results directory in argv[0]; return 1 when no results exist."""
    if len(argv) != 1:
        sys.stderr.write("usage: summary.py RESULTS_DIR\n")
        return 2
    results = Path(argv[0])
    runs, failed = collect(results) if results.is_dir() else ({}, [])
    if not runs:
        sys.stderr.write(f"no conformance results found under {results}\n")
        return 1
    sys.stdout.write(render(runs, failed) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
