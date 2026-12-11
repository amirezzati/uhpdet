#!/usr/bin/env bash
# 5 x 10-fold repeated CV (50 held-out folds) with 95% CIs for every baseline,
# same protocol as Table 13. CPU only.
#
#   conda activate halclassifier
#   bash Baselines/scripts/run_cv.sh                                   # everything available
#   bash Baselines/scripts/run_cv.sh --model qwen --benchmark AMBER    # any repeated_cv.py flags
#   bash Baselines/scripts/run_cv.sh --all-families                    # also report every classifier family
#
# Input : Results/Baselines/<model>/<benchmark>/baseline_scores.csv
# Output: Results/Baselines/CV/<model>_<benchmark>/<baseline>.json  (tuning, 50 fold metrics, summary)
#         Results/Baselines/CV/summary.{csv,json,md}, summary_table13_rows.tex
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
mkdir -p "${REPO_ROOT}/Results/Baselines"
python Baselines/repeated_cv.py "$@" 2>&1 | tee "${REPO_ROOT}/Results/Baselines/cv.log"
