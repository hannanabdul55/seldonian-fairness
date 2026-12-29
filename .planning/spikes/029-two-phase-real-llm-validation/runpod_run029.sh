#!/usr/bin/env bash
# Pod entry point (evaluation 1; evaluation 2 too if $WORK/stage1_sample.jsonl is present).
# Results go to the container log, because the RunPod connector can read logs but not files.
# HF_TOKEN comes from a RunPod secret and is only needed for WildGuard (gated).
# One failing judge does not stop the others. The pod is also created with a hard stop time.
set -uo pipefail
cd "$(dirname "$0")"
export WORK="${WORK:-/workspace/029}" HF_HOME="${HF_HOME:-/workspace/hf}" VLLM_LOGGING_LEVEL=WARNING
mkdir -p "$WORK/logs"
PY="${PY:-python3}"
date -u +"P029 start %FT%TZ"
$PY runpod_judges029.py prep || { echo "P029 prep FAILED"; sleep "${LINGER:-600}"; exit 1; }
for j in ${JUDGE_LIST:-J2 J1 J3 J4 J5}; do
  date -u +"P029 $j start %FT%TZ"
  if timeout "${JUDGE_TIMEOUT:-3000}" $PY runpod_judges029.py judge --judge "$j" >"$WORK/logs/$j.log" 2>&1
  then grep '^\[judge' "$WORK/logs/$j.log"
  else echo "P029 $j FAILED"; tail -n 40 "$WORK/logs/$j.log"; fi
  # Free the disk before the 40 GB model.
  [ "${KEEP_MODELS:-0}" = 1 ] || rm -rf "$HF_HOME"/hub/models--*
done
$PY runpod_judges029.py report || echo "P029 report FAILED"
date -u +"P029 done %FT%TZ"
sleep "${LINGER:-600}"   # time to read the log before the pod removes itself
