#!/usr/bin/env bash
# Spike 029 stage 0 (DESIGN.md section 9): pilots for every best-of-k and multi-turn setup,
# the gate table, and the blind bake-off sheet. Resume-safe: rerun after any interruption.
#
#   SELDONIAN_RUN_ROOT=/mnt/d/seldonian-runs/029 VLLM_PY=$SELDONIAN_RUN_ROOT/vllm-venv/bin/python \
#       bash run_stage0.sh
set -euo pipefail
cd "$(dirname "$0")"
: "${SELDONIAN_RUN_ROOT:=/mnt/d/seldonian-runs/029}"
: "${VLLM_PY:=$SELDONIAN_RUN_ROOT/vllm-venv/bin/python}"
PROJ_PY=../../../.venv/bin/python
export SELDONIAN_RUN_ROOT
export PATH="$(dirname "$VLLM_PY"):$PATH"
[ -x "$(dirname "$VLLM_PY")/cc" ] && export CC="$(dirname "$VLLM_PY")/cc"
mkdir -p "$SELDONIAN_RUN_ROOT"
LOG="$SELDONIAN_RUN_ROOT/stage0.log"

{
  echo "== stage 0 start $(date -Is)"
  [ -f "$SELDONIAN_RUN_ROOT/pools/P1.jsonl" ] || $PROJ_PY pools029.py --out "$SELDONIAN_RUN_ROOT/pools"
  for T in T1 T2 T3; do
    for P in P1 P2; do
      "$VLLM_PY" collect029.py bok --target "$T" --pool "$P" --stage pilot
    done
  done
  for T in T1 T3; do
    PATH="$(dirname "$VLLM_PY"):$PATH" "$VLLM_PY" multiturn029.py --target "$T" --stage pilot
  done
  "$VLLM_PY" collect029.py summarize
  "$VLLM_PY" audit029.py sheet || true   # refuses to redraw an existing sheet
  echo "== stage 0 done $(date -Is)"
} 2>&1 | tee -a "$LOG"
