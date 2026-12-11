# Baselines (Tables 1–2) and their repeated-CV confidence intervals

Only the 12 baselines reported in the paper are kept:

| Family | Baselines | Code |
|---|---|---|
| White-box | AvgProb, AvgEnt, MaxProb, MaxEnt, P_True, SeqLogProb, TokenSAR | `whitebox.py` |
| Black-box (SelfCheckGPT) | QA (MQAG), BERTScore, Unigram, NLI | `selfcheck.py` |
| Black-box | VL-Uncertainty | `vl_uncertainty.py` |

The LVLMs are InstructBLIP-7B (`blip`), Qwen2.5-VL-7B (`qwen`) and InternVL3.5-4B (`internvl`). The data is
the first 500 yes-questions + first 500 no-questions of AMBER and PhD (`Benchmarks/`). PhD entries without an
image are skipped.

```
Baselines/
├── common.py           # data selection, LVLM wrappers (one generate() API for 3 models), labels
├── whitebox.py         # 7 white-box scores
├── selfcheck.py        # 4 SelfCheckGPT scores
├── vl_uncertainty.py   # VL-Uncertainty score
├── run_baselines.py    # computes all scores for one (model, benchmark); resumable
├── merge_scores.py     # per-stage jsonl -> baseline_scores.json / .csv
├── repeated_cv.py      # 5x10-fold CV + 95% CI for every baseline (Table 13 protocol)
└── scripts/
    ├── download_assets.sh  # images, LVLMs, auxiliary models, missing pip packages
    ├── run_baselines.sh    # score computation (GPU)
    ├── run_cv.sh           # repeated CV (CPU)
    └── env.sh              # repo paths, HF cache location
```

## Protocol

* **Label.** Each LVLM answers the question greedily, using the same prompt, 30 tokens and `to_binary` parser as
  `Framework/inference.py`. `hal_label = 1` when the answer disagrees with the ground truth. Every baseline scores
  this same answer.
* **Scores.** The formulas are taken unchanged from the original implementations (the legacy
  `general_uncertainty.py`, `Whitebox_baselines/compute_metrics.py`, `selfcheckgpt_discriminative.py`, and
  `VL_Uncertainty.py` with the settings in `run_AMBER_PHD.sh`). SelfCheckGPT uses 9 sampled passages (9 + 1 greedy
  = 10 LVLM calls, as in the inference-budget table); you can change this with `SELFCHECK_SAMPLES`.
* **GPU memory.** `run_baselines.py` works in four phases and keeps only one phase's models on the GPU
  (peak ~18 GB, so a single 24 GB GPU is enough):
  1. the VL-Uncertainty LLM rephrases every question;
  2. the LVLM gives the greedy answer, the white-box scores, the SelfCheckGPT passages and the VL-Uncertainty
     answers;
  3. the SelfCheckGPT scorers score the passages;
  4. the VL-Uncertainty LLM clusters the answers.
* **Repeated CV.** Each baseline's single score goes through the same pipeline as UHP Detection:
  * Classifier pool and grids: the nine families of `Framework/classifier.py`.
  * Tuning: the family and its hyperparameters are tuned once per setting (grouped 5-fold, AUC-ROC).
  * Folds: 5 × stratified 10-fold with groups = source image, seeds 42–46, giving 50 held-out folds. All baselines
    in a setting share the same folds.
  * Reported: mean ± SD, a 95% t-CI over the folds (as in Table 13), a Nadeau–Bengio corrected CI, and a test
    against chance.

## Outputs

```
Results/Baselines/<model>/<AMBER|PHD>/{whitebox,selfcheck,vlu}.jsonl   raw per-stage records (resume points)
Results/Baselines/<model>/<AMBER|PHD>/{vlu_rephrase,selfcheck_passages,vlu_answers}.jsonl   intermediate phases
Results/Baselines/<model>/<AMBER|PHD>/baseline_scores.json             merged: one record per sample, all 12 scores
Results/Baselines/<model>/<AMBER|PHD>/baseline_scores.csv
Results/Baselines/CV/<model>_<BENCH>/<baseline>.json                   tuning + 50 fold metrics + summary
Results/Baselines/CV/summary.{csv,json,md}, summary_table13_rows.tex
```

See `scripts/*.sh` headers for all options.
