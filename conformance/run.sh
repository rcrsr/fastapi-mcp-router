#!/usr/bin/env bash
# Run the official MCP conformance suite against the fixture server.
#
# Usage:
#   bash conformance/run.sh                            # active suite, every spec version below
#   bash conformance/run.sh --scenario tools-list      # forward extra flags to the suite
#   bash conformance/run.sh --spec-version 2025-06-18  # one spec version only
#   bash conformance/run.sh --requirements 2026-07-28  # one requirements revision only
#
# Env:
#   CONFORMANCE_PORT           port for the fixture server (default 3001)
#   CONFORMANCE_VERSION        pinned @modelcontextprotocol/conformance version (default 0.1.16)
#   CONFORMANCE_RESULTS        results dir (default conformance/results)
#   CONFORMANCE_SPEC_VERSIONS  space-separated spec revisions to run (default "2025-11-25 2025-06-18";
#                              set it empty to skip them)
#   CONFORMANCE_REQUIREMENTS   space-separated requirements revisions to run (default "2026-07-28";
#                              set it empty to skip them)
#   CONFORMANCE_REQUIREMENTS_VERSION  pinned conformance version for the requirements run
#                              (default 0.2.0-alpha.12; the spec-version runs stay on CONFORMANCE_VERSION)
#
# 2025-03-26 is deliberately absent: conformance 0.1.16 ships zero server
# scenarios for it, so a run would exit 0 having tested nothing.
set -euo pipefail

cd "$(dirname "$0")/.."

PORT="${CONFORMANCE_PORT:-3001}"
VERSION="${CONFORMANCE_VERSION:-0.1.16}"
RESULTS="${CONFORMANCE_RESULTS:-conformance/results}"
SPEC_VERSIONS="${CONFORMANCE_SPEC_VERSIONS-2025-11-25 2025-06-18}"
REQUIREMENTS="${CONFORMANCE_REQUIREMENTS-2026-07-28}"
REQUIREMENTS_VERSION="${CONFORMANCE_REQUIREMENTS_VERSION:-0.2.0-alpha.12}"
URL="http://127.0.0.1:${PORT}/mcp"
BASELINE="conformance/baseline.yml"

rm -rf "$RESULTS"  # script-owned, gitignored; keep only the latest run
mkdir -p "$RESULTS"
uv run uvicorn conformance.app:app --host 127.0.0.1 --port "$PORT" --log-level warning \
  > "$RESULTS/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

server_ready=0
for _ in $(seq 1 60); do
  # A bare ping without Mcp-Session-Id is expected to 400 (session required);
  # any HTTP response at all means uvicorn is up and routing requests.
  status=$(curl -sS -o /dev/null -w '%{http_code}' -X POST -H 'Content-Type: application/json' -H 'Accept: application/json' \
      -d '{"jsonrpc":"2.0","id":0,"method":"ping"}' "$URL" 2>/dev/null || echo "000")
  if [ "$status" != "000" ]; then
    server_ready=1
    break
  fi
  sleep 0.25
done

if [ "$server_ready" -ne 1 ]; then
  echo "ERROR: fixture server did not become ready at $URL within 15s." >&2
  echo "See $RESULTS/server.log for details." >&2
  exit 1
fi

run_suite() {
  npx -y "@modelcontextprotocol/conformance@${VERSION}" server \
    --url "$URL" \
    --expected-failures "$BASELINE" \
    "$@"
}

# Run the requirements suite for one revision; extra flags are forwarded.
run_requirements() {
  local rev="$1"
  shift
  npx -y "@modelcontextprotocol/conformance@${REQUIREMENTS_VERSION}" server \
    --url "$URL" \
    --requirements "$rev" \
    --expected-failures "conformance/baseline.${rev}.yml" \
    "$@"
}

# Fail when any tasks scenario recorded a FAILURE check, or when none ran: the
# tasks scenarios are a hard gate even though the baseline tolerates other gaps.
check_tasks_gate() {
  local dir="$1" found=0 f
  for f in "$dir"/server-tasks-*/checks.json; do
    [ -f "$f" ] || continue
    found=1
    if grep -q '"status": *"FAILURE"' "$f"; then
      echo "ERROR: tasks conformance failure in $f" >&2
      return 1
    fi
  done
  if [ "$found" -ne 1 ]; then
    echo "ERROR: no server-tasks-* results found under $dir" >&2
    return 1
  fi
}

# Tripwire for #44: the runner skips tasks-status-notifications until its harness
# moves to subscriptions/listen. Fail once the scenario runs (or disappears), so
# the runner bump that ships its checks also gets them reviewed; then delete this.
check_status_notifications_skipped() {
  local dir="$1" f found=0
  for f in "$dir"/server-tasks-status-notifications-*/checks.json; do
    [ -f "$f" ] || continue
    found=1
    if ! grep -q '"status": *"SKIPPED"' "$f" || grep -q '"status": *"\(SUCCESS\|FAILURE\|WARNING\)"' "$f"; then
      echo "ERROR: tasks-status-notifications now runs checks ($f)." >&2
      echo "Review the results, baseline any gaps, and remove check_status_notifications_skipped (#44)." >&2
      return 1
    fi
  done
  if [ "$found" -ne 1 ]; then
    echo "ERROR: no tasks-status-notifications result under $dir; the scenario was renamed or removed." >&2
    echo "Re-check its coverage and remove check_status_notifications_skipped (#44)." >&2
    return 1
  fi
}

# The tasks gate needs the full scenario set, so it is skipped when a scenario
# selection flag narrows the run.
GATE=1
case " $* " in
  *" --scenario "* | *" --scenario="* | *" --filter "* | *" --filter="*) GATE=0 ;;
esac

# An explicit --spec-version or --requirements wins over the default loops.
case " $* " in
  *" --spec-version "*) run_suite --output-dir "$RESULTS" "$@"; exit $? ;;
  *" --requirements "*)
    args=("$@")
    for i in "${!args[@]}"; do
      if [ "${args[$i]}" = "--requirements" ]; then
        rev="${args[$((i + 1))]:?--requirements needs a revision}"
        unset "args[$i]" "args[$((i + 1))]"
        break
      fi
    done
    rc=0
    run_requirements "$rev" --output-dir "$RESULTS" "${args[@]}" || rc=1
    if [ "$GATE" -eq 1 ]; then check_tasks_gate "$RESULTS" || rc=1; check_status_notifications_skipped "$RESULTS" || rc=1; fi
    exit $rc
    ;;
esac

status=0
for spec in $SPEC_VERSIONS; do
  echo "=== conformance: spec-version $spec ==="
  run_suite --spec-version "$spec" --output-dir "$RESULTS/$spec" "$@" || status=1
done
for rev in $REQUIREMENTS; do
  echo "=== conformance: requirements $rev ==="
  run_requirements "$rev" --output-dir "$RESULTS/requirements-$rev" "$@" || status=1
  if [ "$GATE" -eq 1 ]; then
    check_tasks_gate "$RESULTS/requirements-$rev" || status=1
    check_status_notifications_skipped "$RESULTS/requirements-$rev" || status=1
  fi
done
exit $status
