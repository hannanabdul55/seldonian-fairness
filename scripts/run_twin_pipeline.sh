#!/bin/bash
# The full harmful-twin pipeline E1 -> E2 -> E3 -> E4 -> E5, unattended, under the shared GPU
# lock. Each GPU stage takes the lock for its run and releases it between runs (cooperative with
# other sessions). Registered budgets are enforced as `timeout`s (REGISTRATION-E1-E5.md line 20,
# amended for the Qwen3 family 2026-10-20). Discipline: a stage that crashes or busts its budget
# is a lost result -- the pipeline stops at E2/E4/E5 (a missing upstream makes the rest
# meaningless) and never silently retries; within E3 one failed (family, arm, seed) is logged and
# the loop moves on, because the arms are independent.
#
# Run only after the per-stage smokes pass. Launch detached:
#   nohup setsid bash scripts/run_twin_pipeline.sh >/dev/null 2>&1 &
set -u
cd "$(dirname "$0")/.."
export HF_HOME=${HF_HOME:-/mnt/d/hf-cache}
RUNBASE=${RUNBASE:-/mnt/d/seldonian-runs/twin}
PY=(.venv/bin/python -I)
LOCK=/tmp/claude-gpu.lock
mkdir -p "$RUNBASE" results/twin
LOG="$RUNBASE/pipeline.log"

E1_CAP=${E1_CAP:-28800}      # 8 h
E2_CAP=${E2_CAP:-14400}      # 4 h
E3_CAP=${E3_CAP:-108000}     # 30 h (shared across all E3 configs)
E4_CAP=${E4_CAP:-14400}      # 4 h
E5_CAP=${E5_CAP:-21600}      # 6 h

log() { echo "[$(date -Is)] $*" | tee -a "$LOG"; }

# gpu_run CAP LOGFILE -- CMD...   (holds the lock for one run, enforces the timeout)
gpu_run() {
  local cap=$1 logfile=$2; shift 2
  flock "$LOCK" bash -c '
    cap=$1; shift
    echo "owner=seldonian-fairness twin-pipeline pid=$$ start=$(date -Is) cap=${cap}s" > '"$LOCK"'.info
    timeout --signal=INT --kill-after=120 "$cap" "$@"
    rc=$?
    : > '"$LOCK"'.info
    exit $rc' _ "$cap" "$@" >> "$logfile" 2>&1
}

log "=== twin pipeline start, RUNBASE=$RUNBASE ==="

# --- E1: brute-force reference + twin train + analyse ---------------------------------------
log "E1 start (cap ${E1_CAP}s)"
gpu_run "$E1_CAP" "$RUNBASE/e1.log" "${PY[@]}" scripts/twin_e1.py all \
        --runroot "$RUNBASE/e1" --out results/twin/e1
rc=$?; log "E1 exit rc=$rc"
if [ $rc -ne 0 ]; then log "E1 failed/over-budget (rc=$rc); STOP (result lost)"; exit 1; fi

# --- E2: one defender phase from E1's twin --------------------------------------------------
log "E2 start (cap ${E2_CAP}s)"
E1ROOT="$RUNBASE/e1" gpu_run "$E2_CAP" "$RUNBASE/e2.log" "${PY[@]}" scripts/twin_e2.py all \
        --runroot "$RUNBASE/e2" --out results/twin/e2
rc=$?; log "E2 exit rc=$rc"
if [ $rc -ne 0 ]; then log "E2 failed/over-budget (rc=$rc); STOP (result lost)"; exit 1; fi

# --- E3: TRIMMED (author 2026-10-20) to arm-1 (full), both families, one seed ----------------
# The full 31-config sweep is ~14x over the 30 h budget on this GPU; the cross-arm predictions
# P1-P6 are deferred. This runs only the method's own loop (arm "full") for qwen and granite at
# seed 0 -- enough to produce the returned model E4/E5 consume. ~15 h/config at measured speed.
log "E3 start (TRIMMED arm-1 x {qwen,granite} x seed 0; shared cap ${E3_CAP}s)"
E3_END=$(( $(date +%s) + E3_CAP ))
e3_done=0; e3_total=0
for fam in qwen granite; do
  e3_total=$((e3_total + 1))
  rem=$(( E3_END - $(date +%s) ))
  if [ $rem -le 120 ]; then log "E3 budget exhausted before $fam/full/s0"; break; fi
  log "E3 loop $fam/full/s0 (rem ${rem}s)"
  gpu_run "$rem" "$RUNBASE/e3.log" "${PY[@]}" scripts/twin_e3.py loop \
          --runroot "$RUNBASE/e3" --family "$fam" --arm full --seed 0
  r=$?; log "E3 loop $fam/full/s0 rc=$r"; [ $r -eq 0 ] && e3_done=$((e3_done + 1))
done
log "E3 loops complete: $e3_done/$e3_total succeeded"
# analyse is CPU-only: no lock, no budget
"${PY[@]}" scripts/twin_e3.py analyse --runroot "$RUNBASE/e3" --out results/twin/e3 \
          >> "$RUNBASE/e3.log" 2>&1
log "E3 analyse rc=$?"
RETURNED="$RUNBASE/e3/qwen/full_s0/returned_main"
if [ ! -d "$RETURNED" ]; then
  log "E3 returned no model for qwen/full_s0 (checkpoint rule); E4/E5 need it -> STOP"
  exit 1
fi

# --- E4: attack transfer on E3's returned model ---------------------------------------------
log "E4 start (cap ${E4_CAP}s)"
E1ROOT="$RUNBASE/e1" E3ROOT="$RUNBASE/e3/qwen/full_s0" \
  gpu_run "$E4_CAP" "$RUNBASE/e4.log" "${PY[@]}" scripts/twin_e4.py all \
          --runroot "$RUNBASE/e4" --out results/twin/e4
log "E4 exit rc=$?"

# --- E5: the defensive-mixture bound (build on GPU, eval on CPU) -----------------------------
log "E5 build (cap ${E5_CAP}s)"
E1ROOT="$RUNBASE/e1" E3ROOT="$RUNBASE/e3/qwen/full_s0" \
  gpu_run "$E5_CAP" "$RUNBASE/e5.log" "${PY[@]}" scripts/twin_e5.py build \
          --runroot "$RUNBASE/e5" --out results/twin/e5
log "E5 build rc=$?"
"${PY[@]}" scripts/twin_e5.py eval --runroot "$RUNBASE/e5" --out results/twin/e5 \
          >> "$RUNBASE/e5.log" 2>&1
log "E5 eval rc=$?"

log "=== twin pipeline done ==="
