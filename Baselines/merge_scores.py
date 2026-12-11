"""Merge the per-stage JSONL files into one baseline-score file per setting.

Output: Results/Baselines/<model>/<benchmark>/baseline_scores.json, a list of
    {uid, id, type, truth, image, query, response, pred, hal_label,
     scores: {AvgProb, AvgEnt, MaxProb, MaxEnt, P_True, SeqLogProb, TokenSAR,
              QA, BERTScore, Unigram, NLI, VL-Uncertainty}}
plus a flat baseline_scores.csv used by repeated_cv.py.

    python Baselines/merge_scores.py --model qwen --benchmark AMBER
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from common import BENCHMARKS, LVLM_SPECS, RESULTS_DIR, read_jsonl, stage_path

BASELINES = {
    "whitebox": ["AvgProb", "AvgEnt", "MaxProb", "MaxEnt", "P_True", "SeqLogProb", "TokenSAR"],
    "selfcheck": ["QA", "BERTScore", "Unigram", "NLI"],
    "vlu": ["VL-Uncertainty"],
}
ALL_BASELINES = [b for names in BASELINES.values() for b in names]
META = ["uid", "id", "type", "truth", "image", "query", "response", "pred", "hal_label"]


def merge(model: str, benchmark: str, n_expected: int | None = None) -> bool:
    stages = {s: read_jsonl(stage_path(model, benchmark, s)) for s in BASELINES}
    present = {s: r for s, r in stages.items() if r}
    if not present:
        print(f"[merge] nothing to merge for {model}/{benchmark}")
        return False
    missing = [s for s in BASELINES if s not in present]
    counts = {s: len(r) for s, r in present.items()}
    print(f"[merge] {model}/{benchmark} records per stage: {counts}; missing stages: {missing or 'none'}")

    # label reference: whitebox if available (greedy answer is the same in every stage)
    ref_stage = "whitebox" if "whitebox" in present else next(iter(present))
    uids = list(present[ref_stage])
    merged, label_mismatch = [], 0
    for uid in uids:
        ref = present[ref_stage][uid]
        rec = {k: ref.get(k) for k in META}
        rec["scores"] = {}
        for s, recs in present.items():
            other = recs.get(uid)
            if other is None:
                continue
            if other["hal_label"] != ref["hal_label"]:
                label_mismatch += 1
            rec["scores"].update(other["scores"])
        merged.append(rec)
    if label_mismatch:
        print(f"[merge] WARNING: {label_mismatch} stage records disagree with the {ref_stage} greedy label "
              f"(non-deterministic decoding); the {ref_stage} label is used")

    out_dir = RESULTS_DIR / model / benchmark
    with open(out_dir / "baseline_scores.json", "w") as f:
        json.dump(merged, f, indent=2)
    rows = [{**{k: r[k] for k in META}, **{b: r["scores"].get(b) for b in ALL_BASELINES}} for r in merged]
    pd.DataFrame(rows).to_csv(out_dir / "baseline_scores.csv", index=False)
    complete = not missing and (n_expected is None or all(c >= n_expected for c in counts.values()))
    print(f"[merge] wrote {len(merged)} samples -> {out_dir / 'baseline_scores.json'} (complete={complete})")
    return complete


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(LVLM_SPECS), nargs="+", default=list(LVLM_SPECS))
    p.add_argument("--benchmark", choices=BENCHMARKS, nargs="+", default=list(BENCHMARKS))
    a = p.parse_args()
    for m in a.model:
        for b in a.benchmark:
            merge(m, b)
