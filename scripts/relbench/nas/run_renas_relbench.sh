#!/usr/bin/env bash
# EA-NAS: one dataset after another, the same search time budget (seconds) for each.
# Usage:
#   bash scripts/relbench/nas/run_renas_relbench.sh                  # default: 10 seconds
#   TIME_BUDGET=30 bash scripts/relbench/nas/run_renas_relbench.sh   # 30 seconds
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${ROOT_DIR}"

TIME_BUDGET="${TIME_BUDGET:-10}"

OUT_DIR="run_outputs/data/relbench/baselines"
CSV="${OUT_DIR}/renas_relbench_results.csv"
LOG_DIR="${OUT_DIR}/renas_logs"
mkdir -p "${LOG_DIR}"
CONDA_EXE="${CONDA_EXE:-conda}"

DATASETS=(
  avito-ad-ctr
  event-user-repeat
  avito-user-clicks
  event-user-attendance
  trial-study-outcome
  trial-site-success
  ratebeer-user-active
  ratebeer-beer-positive
  hm-user-churn
  hm-item-sales
)

GPU=0
for DS in "${DATASETS[@]}"; do
  LOG="${LOG_DIR}/renas_${DS}.log"
  echo "[run] ${DS}"

  "${CONDA_EXE}" run -n ptnas --no-capture-output bash -c "
    OMP_NUM_THREADS=4 PYTHONPATH='src:.' python scripts/relbench/nas/re_nas_relbench.py \
      --data_dir 'datasets/fit-medium-table/${DS}' \
      --device cuda:$((GPU % 8)) \
      --time_budget ${TIME_BUDGET} --n_reps 3 \
      --output_csv '${CSV}'
  " > "${LOG}" 2>&1

  echo "[done] ${DS}"
  GPU=$((GPU + 1))
done

echo "[all done] CSV: ${CSV}"
