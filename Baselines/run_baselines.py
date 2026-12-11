"""Compute all baseline scores of Tables 1-2 for one LVLM on one benchmark.

For each of the first N yes-questions and first N no-questions (default 500 + 500)
the LVLM answers the question greedily (same prompt and parser as
Framework/inference.py); that answer defines the hallucination label. Then the
requested stages score that answer:

  whitebox  : AvgProb, AvgEnt, MaxProb, MaxEnt, P_True, SeqLogProb, TokenSAR
  selfcheck : QA, BERTScore, Unigram, NLI
  vlu       : VL-Uncertainty

Each stage appends one JSON line per sample to
Results/Baselines/<model>/<benchmark>/<stage>.jsonl, so an interrupted run
resumes where it stopped. When all stages are complete the merged file
Results/Baselines/<model>/<benchmark>/baseline_scores.json (+ .csv) is written.

Example (from the repo root):
    python Baselines/run_baselines.py --model qwen --benchmark AMBER --stages whitebox selfcheck vlu
"""
from __future__ import annotations

import argparse
import random
import time

import numpy as np
import torch
from tqdm import tqdm

from common import (BENCHMARKS, LVLM, LVLM_SPECS, append_jsonl, hallucination_label, load_benchmark,
                    load_image, read_jsonl, stage_path, to_binary)
from merge_scores import merge

STAGES = ("whitebox", "selfcheck", "vlu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=list(LVLM_SPECS))
    p.add_argument("--benchmark", required=True, choices=BENCHMARKS)
    p.add_argument("--stages", nargs="+", default=list(STAGES), choices=STAGES)
    p.add_argument("--n-per-label", type=int, default=500, help="first N yes + first N no questions")
    p.add_argument("--selfcheck-samples", type=int, default=9,
                   help="sampled passages for SelfCheckGPT (9 + 1 greedy = 10 LVLM calls, as in the paper)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--aux-device", default=None,
                   help="device for SelfCheckGPT / cross-encoder / VLU LLM (default: same as --device)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None, help="debug: only process the first K samples")
    return p.parse_args()


def main():
    args = parse_args()
    aux_device = args.aux_device or args.device
    samples = load_benchmark(args.benchmark, args.n_per_label)
    if args.limit:
        samples = samples[:args.limit]

    paths = {s: stage_path(args.model, args.benchmark, s) for s in args.stages}
    done = {s: read_jsonl(p) for s, p in paths.items()}
    todo = [x for x in samples if any(x["uid"] not in done[s] for s in args.stages)]
    print(f"[{args.model}/{args.benchmark}] {len(samples)} samples, {len(todo)} still to score for {args.stages}")

    if todo:
        lvlm = LVLM(args.model, args.device)
        cross_encoder = scorer = llm = None
        if "whitebox" in args.stages:
            from sentence_transformers import CrossEncoder
            cross_encoder = CrossEncoder("cross-encoder/stsb-roberta-large", device=aux_device)
        if "selfcheck" in args.stages:
            from selfcheck import SelfCheckScorer
            scorer = SelfCheckScorer(device=aux_device)
        if "vlu" in args.stages:
            from vl_uncertainty import QwenLLM
            llm = QwenLLM(device=aux_device)

        from selfcheck import sample_passages
        from vl_uncertainty import vl_uncertainty
        from whitebox import compute_whitebox

        index = {x["uid"]: i for i, x in enumerate(samples)}
        for sample in tqdm(todo, desc=f"{args.model}/{args.benchmark}"):
            t0 = time.time()
            image = load_image(sample["image"])
            query = sample["query"]
            set_seed(args.seed + index[sample["uid"]])
            gen = lvlm.generate(image, lvlm.question_prompt(query), max_new_tokens=30)
            base = {
                "uid": sample["uid"], "id": sample["id"], "type": sample.get("type"), "truth": sample["truth"],
                "image": sample["image"], "query": query, "response": gen.text,
                "pred": to_binary(gen.text), "hal_label": hallucination_label(gen.text, sample["truth"]),
            }
            if "whitebox" in args.stages and sample["uid"] not in done["whitebox"]:
                scores = compute_whitebox(lvlm, image, query, gen, cross_encoder)
                append_jsonl(paths["whitebox"], {**base, "scores": scores})
            if "selfcheck" in args.stages and sample["uid"] not in done["selfcheck"]:
                set_seed(args.seed + index[sample["uid"]])
                passages = sample_passages(lvlm, image, lvlm.question_prompt(query), args.selfcheck_samples)
                scores = scorer.score(gen.text, passages)
                append_jsonl(paths["selfcheck"], {**base, "scores": scores, "sampled_passages": passages})
            if "vlu" in args.stages and sample["uid"] not in done["vlu"]:
                set_seed(args.seed + index[sample["uid"]])
                out = vl_uncertainty(lvlm, llm, image, query)
                append_jsonl(paths["vlu"], {**base, "scores": {"VL-Uncertainty": out.pop("score")}, "vlu_log": out})
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            tqdm.write(f"{sample['uid']}: hal={base['hal_label']} ({time.time() - t0:.1f}s)")

    merge(args.model, args.benchmark, n_expected=len(samples))


if __name__ == "__main__":
    main()
