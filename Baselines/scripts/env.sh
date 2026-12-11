# Sourced by the other scripts: repo-relative paths and a repo-local HF cache.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export REPO_ROOT
export UHPDET_MODELS_DIR="${UHPDET_MODELS_DIR:-${REPO_ROOT}/Models}"   # the 3 LVLMs + VLU LLM
export HF_HOME="${HF_HOME:-${REPO_ROOT}/.hf_cache}"                    # auxiliary scorer models
export TOKENIZERS_PARALLELISM=false
cd "${REPO_ROOT}"
