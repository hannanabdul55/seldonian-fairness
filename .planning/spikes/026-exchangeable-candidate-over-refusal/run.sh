#!/bin/bash
# Holds the shared GPU lock for spike 026 (gpu-lock convention). Args go to gen026.py, or to
# pool026.py when the first one is --pool (amendment 1, stage 0).
# CAP (seconds, default 7 h; amendment 1) kills the stage at the budget (CONVENTIONS 2026-10-01; 014 ran
# 12.8 h without one). A killed run has no safety test; its live log keeps the predicted tests.
cd "$(dirname "$0")"
CAP=${CAP:-25200}
SCRIPT=gen026.py; [ "${1:-}" = "--pool" ] && SCRIPT=pool026.py
export SCRIPT
root_gb=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
if [ "$root_gb" -lt 4 ]; then echo "not starting: ${root_gb} GB free on /" >&2; exit 1; fi
export CAP
exec flock /tmp/claude-gpu.lock bash -c '
  echo "owner=seldonian-fairness spike026 $* pid=$$ start=$(date -Is)" > /tmp/claude-gpu.lock.info
  timeout --signal=INT --kill-after=120 "$CAP" ../../../.venv/bin/python "$SCRIPT" "$@"
  rc=$?
  [ "$rc" -eq 124 ] && echo "stopped at the CAP of $CAP s" >&2
  : > /tmp/claude-gpu.lock.info
  [ -z "${NO_BACKUP:-}" ] && ../../../scripts/backup_offdisk.sh
  exit $rc' _ "$@"
