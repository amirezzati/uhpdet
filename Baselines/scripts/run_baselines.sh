#!/usr/bin/env bash
# Compute all 12 baseline scores (Tables 1-2) on the first 500 yes + 500 no questions
# of AMBER and PhD for the given LVLMs. Resumable: re-running skips finished samples.
#
#   conda activate uhpdet
#   bash Baselines/scripts/run_baselines.sh                    # blip qwen internvl, sequentially
#   CUDA_VISIBLE_DEVICES=1 bash Baselines/scripts/run_baselines.sh qwen   # one model on GPU 1
#
# Environment overrides:
#   BENCHMARKS="AMBER PHD"            benchmarks to run
#   STAGES="whitebox selfcheck vlu"   stage subset (all three in one process needs ~30-35 GB GPU memory)
#   AUX_DEVICE=cuda:1                 put SelfCheckGPT / cross-encoder / VLU LLM on another GPU
#   N_PER_LABEL=500  SELFCHECK_SAMPLES=9
#
# Output: Results/Baselines/<model>/<benchmark>/{whitebox,selfcheck,vlu}.jsonl
#         Results/Baselines/<model>/<benchmark>/baseline_scores.{json,csv}
#         logs in Results/Baselines/logs/
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

MODELS=("$@")
[ ${#MODELS[@]} -eq 0 ] && MODELS=(blip qwen internvl)
read -r -a BENCHS <<< "${BENCHMARKS:-AMBER PHD}"
read -r -a STAGE_LIST <<< "${STAGES:-whitebox selfcheck vlu}"
AUX_ARGS=()
[ -n "${AUX_DEVICE:-}" ] && AUX_ARGS=(--aux-device "${AUX_DEVICE}")

LOG_DIR="${REPO_ROOT}/Results/Baselines/logs"
mkdir -p "${LOG_DIR}"

for model in "${MODELS[@]}"; do
  for bench in "${BENCHS[@]}"; do
    log="${LOG_DIR}/${model}_${bench}.log"
    echo "==> ${model} / ${bench}  (stages: ${STAGE_LIST[*]})  log: ${log}"
    python Baselines/run_baselines.py \
      --model "${model}" --benchmark "${bench}" \
      --stages "${STAGE_LIST[@]}" \
      --n-per-label "${N_PER_LABEL:-500}" \
      --selfcheck-samples "${SELFCHECK_SAMPLES:-9}" \
      ${AUX_ARGS[@]+"${AUX_ARGS[@]}"} 2>&1 | tee -a "${log}"
  done
done
