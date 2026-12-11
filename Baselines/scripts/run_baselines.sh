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
#   STAGES="whitebox selfcheck vlu"   stage subset
#   AUX_DEVICE=cuda:1                 optional: put the cross-encoder / SelfCheckGPT scorers / VLU LLM on another GPU
#
# GPU memory: the run goes in phases and only one phase's models are on the GPU at a time
# (LVLM + cross-encoder ~18 GB at most), so one 24 GB GPU is enough.
#   N_PER_LABEL=500  SELFCHECK_SAMPLES=9
#   LIMIT=4                           quick test: only the first K samples, written to Results/Baselines_test/
#                                     (separate from the real results, so nothing carries over)
#
# Output: Results/Baselines/<model>/<benchmark>/{whitebox,selfcheck,vlu}.jsonl            final per-stage scores
#         Results/Baselines/<model>/<benchmark>/{vlu_rephrase,selfcheck_passages,vlu_answers}.jsonl  intermediate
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
OUT_DIR="${REPO_ROOT}/Results/Baselines"
if [ -n "${LIMIT:-}" ]; then
  AUX_ARGS+=(--limit "${LIMIT}")
  OUT_DIR="${REPO_ROOT}/Results/Baselines_test"
  export UHPDET_RESULTS_DIR="${OUT_DIR}"
  echo "TEST MODE: first ${LIMIT} samples only -> ${OUT_DIR}"
fi

LOG_DIR="${OUT_DIR}/logs"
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
