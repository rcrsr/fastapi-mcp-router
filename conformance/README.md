# MCP conformance suite

Runs the official `@modelcontextprotocol/conformance` server scenarios against
a fixture app built only from this library's public API.

```bash
bash conformance/run.sh                            # spec 2025-11-25 and 2025-06-18, then requirements 2026-07-28
bash conformance/run.sh --spec-version 2025-06-18  # one spec revision
bash conformance/run.sh --requirements 2026-07-28  # requirements run only
CONFORMANCE_SPEC_VERSIONS= bash conformance/run.sh # skip the spec-version runs
bash conformance/run.sh --spec-version=2025-06-18  # the = form works too, also for --requirements=
bash conformance/run.sh --scenario tools-list      # one scenario; skips the requirements run
bash conformance/run.sh --suite all                # include pending scenarios
```

`--spec-version` runs only the scenarios tagged for that revision. It does not
change the version the client negotiates: conformance 0.1.16 sends `2025-11-25`
on every run, so neither run exercises 2025-06-18 negotiation. `2025-03-26` is
skipped on purpose: conformance 0.1.16 has no server scenarios for it and would
exit 0 having tested nothing.

`--scenario` and `--suite` (space or `=` form) narrow the spec-version run, so
`run.sh` skips the default requirements run and prints why: the requirements
runner rejects both flags. Passing `--requirements` together with either, or with `--spec-version`, exits
2 before the fixture server starts, as does `--requirements` with no revision (a following flag is not read as the revision).
With `--spec-version`, only the spec-version run happens. `run.sh` does not
handle `--filter`: runner 0.2.0-alpha.12 has no such flag.

The 2026-07-28 revision runs differently: it is a requirements suite
(`--requirements 2026-07-28`), not a spec-version run, and needs a newer
client than the spec-version runs. `CONFORMANCE_VERSION` (default 0.1.16) pins
the spec-version runs; `CONFORMANCE_REQUIREMENTS_VERSION` (default
0.2.0-alpha.12) pins the requirements run. `CONFORMANCE_REQUIREMENTS` selects
revisions (default `2026-07-28`); an empty value skips them, as an empty
`CONFORMANCE_SPEC_VERSIONS` skips the spec-version runs. The runner also reports
`tasks-*` scenarios that do not affect its own exit code; `run.sh` gates on them
separately (see below).

Requires Node.js 20+ (`npx`). Results land in `conformance/results/` (gitignored).

| File | Purpose |
|------|---------|
| `app.py` | Fixture server: tools, resources, prompts named by the scenarios |
| `summary.py` | Prints a Markdown table of scenario and check counts per run from `results/`, for the CI job summary |
| `run.sh` | Starts uvicorn on port 3001, runs the suite, tears down |
| `baseline.yml` | Expected failures for the spec-version runs (currently none) |
| `baseline.2026-07-28.yml` | Expected failures for the requirements run (currently none) |

The suite exits 1 on any scenario that fails outside the baseline, and also on
any baselined scenario that starts passing. When you close a gap, delete its
entry from the matching baseline in the same PR.

The tasks extension (`io.modelcontextprotocol/tasks`) is a separate hard gate in `run.sh`: after the 2026-07-28 requirements run it exits 1 if any `server-tasks-*/checks.json` holds a `"status": "FAILURE"` check, or if no `server-tasks-*` directory exists. The gate applies even to scenarios listed in the baseline, and `baseline.2026-07-28.yml` carries no tasks entries. It does not run when `--scenario`, `--suite` or `--spec-version` (either form) skips the requirements run, since the tasks results are then absent. `run.sh` does not handle `--filter`; it is forwarded to the runner as-is.

A second check in the same run is a tripwire for #44: `tasks-status-notifications` must still report `SKIPPED`. The runner skips it until its harness moves to `subscriptions/listen`. When a runner bump makes it run checks, or the scenario disappears, `run.sh` exits 1. Review the new results, baseline any gaps, then delete `check_status_notifications_skipped`.

CI runs the suite in the `Conformance` workflow (`.github/workflows/conformance.yml`) on every PR, every push to main, and weekly, with one matrix entry per spec revision plus one for the 2026-07-28 requirements run, and publishes the per-run table in the job summary.
