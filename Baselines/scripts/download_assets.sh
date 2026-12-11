#!/usr/bin/env bash
# Download everything the baseline pipeline needs, into the paths the repo expects:
#
#   Benchmark_Images/amber/image/AMBER_*.jpg                    AMBER images (Google Drive archive)
#   Benchmark_Images/phd/phd_images/{train2014,val2014}/*.jpg   COCO images used by PhD
#   Models/instructblip-vicuna-7b                               InstructBLIP-7B
#   Models/Qwen2.5-VL-7B-Instruct                               Qwen2.5-VL-7B
#   Models/InternVL3_5-4B                                       InternVL3.5-4B
#   Models/Qwen2.5-3B-Instruct                                  VL-Uncertainty auxiliary LLM
#   Models/selfcheck/*                                          SelfCheckGPT MQAG + NLI models (safetensors)
#   .hf_cache/                                                  TokenSAR cross-encoder, BERTScore roberta-large
#
# Run from anywhere, inside the `uhpdet` conda env:
#   conda activate uhpdet
#   bash Baselines/scripts/download_assets.sh            # only the PhD images needed (first 500 yes/no)
#   PHD_FULL_COCO=1 bash Baselines/scripts/download_assets.sh   # full COCO train2014 + val2014 (~19 GB)
#
# Optional: export HF_TOKEN=... first if your server needs it for Hugging Face downloads.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

AMBER_GDRIVE_ID="1MaCHgtupcZUjf007anNl4_MV0o4DjXvl"   # link from github.com/junyangwang0410/AMBER README
N_PER_LABEL="${N_PER_LABEL:-500}"
TMP_DIR="${REPO_ROOT}/.download_tmp"
mkdir -p "${TMP_DIR}" "${UHPDET_MODELS_DIR}" "${HF_HOME}"

extract() {  # extract <archive> <dest>: zip or tar, with or without the unzip binary
  python - "$1" "$2" <<'PYEOF'
import sys, tarfile, zipfile
src, dst = sys.argv[1], sys.argv[2]
if zipfile.is_zipfile(src):
    zipfile.ZipFile(src).extractall(dst)
elif tarfile.is_tarfile(src):
    tarfile.open(src).extractall(dst)
else:
    sys.exit(f"unknown archive format: {src}")
PYEOF
}

echo "==> 1/5  Python packages missing from uhpdet.yml"
# torch / transformers are already satisfied by uhpdet.yml, so pip leaves them untouched
pip install selfcheckgpt "bert_score==0.3.13" "spacy>=3.7,<4" "sentence-transformers==5.1.2"
# huggingface_hub's HTTP client calls brotlicffi with `output_buffer_limit`, which only exists in
# brotlicffi>=1.2.0.0; an older one crashes brotli-encoded downloads with
# "Decompressor.decompress() got an unexpected keyword argument 'output_buffer_limit'"
pip install -U "brotlicffi>=1.2.0.0"
python -m spacy download en_core_web_sm

echo "==> 2/5  AMBER images -> Benchmark_Images/amber/image"
AMBER_DIR="${REPO_ROOT}/Benchmark_Images/amber/image"
mkdir -p "${AMBER_DIR}"
if [ "$(find "${AMBER_DIR}" -name 'AMBER_*.jpg' | wc -l)" -lt 1004 ]; then
  gdown "https://drive.google.com/uc?id=${AMBER_GDRIVE_ID}" -O "${TMP_DIR}/amber_images.archive"
  mkdir -p "${TMP_DIR}/amber"
  extract "${TMP_DIR}/amber_images.archive" "${TMP_DIR}/amber"
  # the archive layout is not documented: collect every AMBER_*.jpg wherever it is
  find "${TMP_DIR}/amber" -type f -name 'AMBER_*.jpg' -exec mv -f {} "${AMBER_DIR}/" \;
fi
echo "    $(find "${AMBER_DIR}" -name 'AMBER_*.jpg' | wc -l) AMBER images"

echo "==> 3/5  PhD (COCO 2014) images -> Benchmark_Images/phd/phd_images"
PHD_DIR="${REPO_ROOT}/Benchmark_Images/phd/phd_images"
mkdir -p "${PHD_DIR}/train2014" "${PHD_DIR}/val2014"
if [ "${PHD_FULL_COCO:-0}" = "1" ]; then
  for split in train2014 val2014; do
    wget -c "http://images.cocodataset.org/zips/${split}.zip" -O "${TMP_DIR}/${split}.zip"
    extract "${TMP_DIR}/${split}.zip" "${PHD_DIR}"
  done
else
  python - "${N_PER_LABEL}" > "${TMP_DIR}/phd_images.txt" <<'EOF'
import json, sys
n = int(sys.argv[1])
paths = set()
for t in ("yes", "no"):
    data = json.load(open(f"Benchmarks/PHD_{t}_questions/data_with_outputs_unified.json"))
    paths |= {s["image"] for s in [s for s in data if s.get("image")][:n]}
for p in sorted(paths):
    print(p)
EOF
  while read -r rel; do
    split="$(basename "$(dirname "${rel}")")"          # train2014 | val2014
    out="${REPO_ROOT}/${rel}"
    [ -s "${out}" ] || wget -q "http://images.cocodataset.org/${split}/$(basename "${rel}")" -O "${out}"
  done < "${TMP_DIR}/phd_images.txt"
fi

echo "==> 4/5  LVLMs + VL-Uncertainty LLM -> ${UHPDET_MODELS_DIR}"
python - <<'EOF'
import os, time
from huggingface_hub import snapshot_download
root = os.environ["UHPDET_MODELS_DIR"]
for repo_id, local in [
    ("Salesforce/instructblip-vicuna-7b", "instructblip-vicuna-7b"),
    ("Qwen/Qwen2.5-VL-7B-Instruct", "Qwen2.5-VL-7B-Instruct"),
    ("OpenGVLab/InternVL3_5-4B", "InternVL3_5-4B"),
    ("Qwen/Qwen2.5-3B-Instruct", "Qwen2.5-3B-Instruct"),
]:
    print("   ", repo_id)
    for attempt in range(1, 6):  # files already downloaded are skipped on retry
        try:
            snapshot_download(repo_id, local_dir=os.path.join(root, local))
            break
        except Exception as e:
            if attempt == 5:
                raise
            print(f"    attempt {attempt} failed ({type(e).__name__}: {e}); retrying in 30 s")
            time.sleep(30)
EOF

echo "==> 5/5  Scorer models: MQAG + NLI -> ${UHPDET_MODELS_DIR}/selfcheck, cross-encoder + BERTScore -> ${HF_HOME}"
python - <<'EOF'
# MQAG / NLI weights come from each repo's safetensors-conversion PR (main only has a .bin,
# which transformers will not load with torch<2.6); see SELFCHECK_MODEL_SPECS in common.py.
import os, sys
sys.path.insert(0, "Baselines")
from huggingface_hub import snapshot_download
from common import SELFCHECK_MODEL_SPECS
root = os.environ["UHPDET_MODELS_DIR"]
for hub_id, local, revision in SELFCHECK_MODEL_SPECS.values():
    print("   ", hub_id, revision)
    snapshot_download(hub_id, revision=revision, local_dir=os.path.join(root, local),
                      ignore_patterns=["*.bin"])
EOF
python - <<'EOF'
import sys
sys.path.insert(0, "Baselines")
from sentence_transformers import CrossEncoder
from selfcheck import SelfCheckScorer
CrossEncoder("cross-encoder/stsb-roberta-large", device="cpu")
scores = SelfCheckScorer(device="cpu").score("There is a cat.", ["There is a cat.", "There is a dog."])
print("    scorer models load and run:", scores)
EOF

echo "==> Checking that every selected image exists"
python - "${N_PER_LABEL}" <<'EOF'
import json, os, sys
n, missing, total = int(sys.argv[1]), [], 0
for b in ("AMBER", "PHD"):
    for t in ("yes", "no"):
        data = json.load(open(f"Benchmarks/{b}_{t}_questions/data_with_outputs_unified.json"))
        for s in [s for s in data if s.get("image")][:n]:
            total += 1
            if not os.path.isfile(s["image"]):
                missing.append(s["image"])
print(f"    {total - len(missing)}/{total} sample images present")
if missing:
    print("    MISSING (first 10):", *sorted(set(missing))[:10], sep="\n      ")
    sys.exit(1)
EOF
rm -rf "${TMP_DIR}"
echo "Done."
