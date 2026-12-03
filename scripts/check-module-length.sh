#!/usr/bin/env bash
# Fail when a package module exceeds its line cap.
# Default cap: 1500 lines. Modules listed in BASELINE are over the cap today;
# their entry is a ceiling that only moves down. Lower it when a module shrinks.
set -euo pipefail

DEFAULT_CAP=1500
declare -A BASELINE=(
  [fastapi_mcp_router/router.py]=5558
  [fastapi_mcp_router/session.py]=1538
)

status=0
for file in fastapi_mcp_router/*.py; do
  lines=$(wc -l <"$file")
  cap=${BASELINE[$file]:-$DEFAULT_CAP}
  if ((lines > cap)); then
    echo "$file: $lines lines > cap $cap. Split the module or move code to the module that owns it."
    status=1
  fi
done
exit $status
