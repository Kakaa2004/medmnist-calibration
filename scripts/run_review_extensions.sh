#!/usr/bin/env bash
# Post-review loss-configuration arms.  All non-loss settings are inherited
# unchanged from the corresponding primary config.
set -euo pipefail

ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
PY="${PYTHON:-python}"
LOG_FILE="${REVIEW_LOG:-$ROOT/review_extensions.log}"
STATUS_FILE="${REVIEW_STATUS:-$ROOT/review_extensions_status.txt}"
cd "$ROOT"
: > "$LOG_FILE"
rm -f "$STATUS_FILE"

CONFIGS=(
  pneumoniamnist_bsce_gra_g1p1
  pneumonia_bsce_g1_norm2
  dermamnist_bsce_gra_g1p1
  dermamnist_bsce_g2
)

for name in "${CONFIGS[@]}"; do
  for seed in 42 7 2026; do
    printf '+ %s %s train\n' "$name" "$seed" >> "$LOG_FILE"
    "$PY" -m medcalib.cli train --config "configs/${name}.yaml" --seed "$seed" >> "$LOG_FILE" 2>&1
    printf '+ %s %s evaluate\n' "$name" "$seed" >> "$LOG_FILE"
    "$PY" -m medcalib.cli evaluate --config "configs/${name}.yaml" --seed "$seed" >> "$LOG_FILE" 2>&1
    echo "$(date -u +%FT%TZ) done ${name} seed${seed}" >> "$ROOT/review_extensions_progress.txt"
  done
done

"$PY" scripts/summarize_results.py --output-root outputs >> "$LOG_FILE" 2>&1
echo REVIEW_EXTENSIONS_DONE > "$STATUS_FILE"
