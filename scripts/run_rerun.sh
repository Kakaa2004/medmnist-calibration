#!/usr/bin/env bash
# Reproduce the full experiment matrix, including the non-independent
# pneumonia_ce_notemp control (CE checkpoints re-evaluated with T = 1).
set -euo pipefail

# Make cuBLAS work deterministically, as requested by torch's runtime warning
# when deterministic algorithms are enabled with CUDA >= 10.2. Respect a
# caller-provided value; training is still subject to PyTorch's documented
# CUDA reproducibility caveats for other operators.
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
# Import this checkout, never an editable install pointing at another clone.
# This makes the full matrix reproducible from any extracted source copy.
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "$ROOT/.venv/bin/python" ]]; then
    PY="$ROOT/.venv/bin/python"
  elif [[ -x /root/venv/bin/python ]]; then
    PY=/root/venv/bin/python
  else
    PY=python
  fi
else
  PY="$PYTHON"
fi
LOG_FILE="${RERUN_LOG:-$ROOT/rerun.log}"
PROGRESS_FILE="${RERUN_PROGRESS:-$ROOT/rerun_progress.txt}"
STATUS_FILE="${RERUN_STATUS:-$ROOT/rerun_status.txt}"

cd "$ROOT"
mkdir -p "$(dirname "$LOG_FILE")" "$(dirname "$PROGRESS_FILE")" "$(dirname "$STATUS_FILE")"
rm -f "$STATUS_FILE"

on_error() {
  local line=$1
  echo "RERUN_FAILED at line ${line}; see ${LOG_FILE}" > "$STATUS_FILE"
}
trap 'on_error "$LINENO"' ERR

run_logged() {
  printf '+ %s\n' "$*" >> "$LOG_FILE"
  "$@" >> "$LOG_FILE" 2>&1
}

run_matrix() {
  local dataset=$1
  local loss seed
  for loss in ce focal bsce_gra; do
    for seed in 42 7 2026; do
      run_logged "$PY" -m medcalib.cli train \
        --config "configs/${dataset}_${loss}.yaml" --seed "$seed"
      run_logged "$PY" -m medcalib.cli evaluate \
        --config "configs/${dataset}_${loss}.yaml" --seed "$seed"
      echo "$(date +%H:%M) done ${dataset}_${loss} seed${seed}" >> "$PROGRESS_FILE"
    done
  done
}

run_matrix pneumoniamnist
run_matrix dermamnist

# Ablations (3 seeds each): gamma sensitivity, course variant, capacity.
for name in pneumonia_bsce_g2 pneumonia_bsce_g8 pneumonia_bsce_variant pneumonia_ce_resnet18; do
  for seed in 42 7 2026; do
    run_logged "$PY" -m medcalib.cli train \
      --config "configs/${name}.yaml" --seed "$seed"
    run_logged "$PY" -m medcalib.cli evaluate \
      --config "configs/${name}.yaml" --seed "$seed"
    echo "$(date +%H:%M) done ${name} seed${seed}" >> "$PROGRESS_FILE"
  done
done

# Control: reuse ONLY the CE checkpoint (and optional training history) under
# a new run directory. Do not copy metrics.json, predictions or figures from
# the temperature-scaled run. --overwrite is explicit so the script is also
# safe to rerun after an earlier successful evaluation.
for seed in 42 7 2026; do
  src="$ROOT/outputs/pneumonia_ce/seed${seed}"
  dst="$ROOT/outputs/pneumonia_ce_notemp/seed${seed}"
  if [[ ! -f "$src/best.pt" ]]; then
    echo "Missing source checkpoint: $src/best.pt" >&2
    exit 1
  fi
  mkdir -p "$dst"
  cp -f "$src/best.pt" "$dst/best.pt"
  for item in history.json training_curves.png; do
    if [[ -f "$src/$item" ]]; then
      cp -f "$src/$item" "$dst/$item"
    fi
  done
  run_logged "$PY" -m medcalib.cli evaluate \
    --config configs/pneumonia_ce_notemp.yaml --seed "$seed" --overwrite
  echo "$(date +%H:%M) done pneumonia_ce_notemp seed${seed}" >> "$PROGRESS_FILE"
done

run_logged "$PY" scripts/summarize_results.py --output-root outputs
echo RERUN_DONE > "$STATUS_FILE"
