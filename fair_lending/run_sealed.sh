#!/usr/bin/env bash
# The sealed test, in one pass. Usage: run_sealed.sh WORK_DIR PYTHON [--dry-run]
# WORK_DIR holds pq/ (raw files), open/ (prepared open years), key_lenders.json and final/ (models from
# `recipe.py WORK_DIR/open WORK_DIR/final --train 2024`). A dry run uses open data in place of the sealed sets.
set -euo pipefail
cd "$(dirname "$0")"
W=$1 P=$2 DRY=${3:-}
O=$W/sealed M=$W/final Y=2024 EXTRA=()
if [ "$DRY" = "--dry-run" ]; then
  O=$W/dry EXTRA=(--rehearse); mkdir -p "$O"
  "$P" prep.py "$W/pq" "$O/ten" 2024 AL,CT,KS,MO,NV
  "$P" prep.py "$W/pq" "$O/y2025" 2024 GA,NC,WA
  mv "$O/y2025/2024.parquet" "$O/y2025/2025.parquet"
else
  if [ -n "$(git status --porcelain -- .)" ]; then echo "commit the code first"; exit 1; fi
  mkdir -p "$O"; { date -u; git rev-parse HEAD; md5sum "$M"/*.txt; } > "$O/opened.txt"
  "$P" download.py "$W/pq" --open-the-seal
  "$P" prep.py "$W/pq" "$O/ten" 2024 "$("$P" -c 'from states import SEALED; print(",".join(SEALED))')"
  "$P" prep.py "$W/pq" "$O/y2025" 2025 "$("$P" -c 'from states import ALL; print(",".join(ALL))')"
fi
for T in y2025:2025 ten:2024; do
  N=${T%:*} F=$O/${T%:*}/${T#*:}.parquet
  "$P" evaluate.py "$F" "$O/$N" --S "$M/S_$Y.txt" --F "$M/F_$Y.txt" --N "$M/N_$Y.txt" \
    --S1 "$M/S1_$Y.txt" --F1 "$M/F1_$Y.txt" --key-lenders "$W/key_lenders.json" --threads "${THREADS:-4}" ${EXTRA[@]+"${EXTRA[@]}"}
  "$P" sealed_extras.py "$M" "$Y" "$F" "$W/open/2023.parquet" "$O/x" "$N"
  for K in all site; do
    "$P" ceiling.py --fit "$W/open/2024.parquet" --race "$W/final/race" \
      --tune "$O/x/$N.$K.tune.parquet" "$O/x/$N.$K.tune.npy" \
      --test "$O/x/$N.$K.test.parquet" "$O/x/$N.$K.test.npy" \
      --eps 0.0005 0.001 0.002 --classes fine finer --out "$O/${N}_ceiling_$K.json"
  done
done
