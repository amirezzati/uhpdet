"""Compute all baseline scores of Tables 1-2 for one LVLM on one benchmark.

For each of the first N yes-questions and first N no-questions (default 500 + 500)
the LVLM answers the question greedily (same prompt and parser as
Framework/inference.py); that answer defines the hallucination label. Then the
requested stages score that answer:

  whitebox  : AvgProb, AvgEnt, MaxProb, MaxEnt, P_True, SeqLogProb, TokenSAR
  selfcheck : QA, BERTScore, Unigram, NLI
  vlu       : VL-Uncertainty

The work runs in four phases, and only the models of the current phase are on
the GPU (peak ~18 GB, so one 24 GB GPU is enough):

  1. vlu       : auxiliary LLM rephrases every question            -> vlu_rephrase.jsonl
  2. all       : LVLM greedy answer + white-box scores (with the
                 TokenSAR cross-encoder), SelfCheckGPT passages,
                 VL-Uncertainty answers                            -> whitebox.jsonl,
                                                                      selfcheck_passages.jsonl,
                                                                      vlu_answers.jsonl
  3. selfcheck : SelfCheckGPT scorers score the passages           -> selfcheck.jsonl
  4. vlu       : auxiliary LLM clusters the answers                -> vlu.jsonl

Every phase appends one JSON line per sample, so an interrupted run resumes
where it stopped. At the end the merged file
Results/Baselines/<model>/<benchmark>/baseline_scores.json (+ .csv) is written.

Example (from the repo root):
    python Baselines/run_baselines.py --model qwen --benchmark AMBER --stages whitebox selfcheck vlu
"""
from __future__ import annotations

import argparse
import gc
import random
import time

import numpy as np
import torch
from tqdm import tqdm

from common import (BENCHMARKS, LVLM, LVLM_SPECS, append_jsonl, hallucination_label, load_benchmark,
                    load_image, read_jsonl, stage_path, to_binary)
from merge_scores import merge

STAGES = ("whitebox", "selfcheck", "vlu")


def free() -> None:
    """Release GPU memory after the caller has dropped its model references."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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
                   help="device for the cross-encoder, SelfCheckGPT scorers and VLU LLM (default: --device)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None, help="debug: only process the first K samples")
    return p.parse_args()


def main():
    args = parse_args()
    aux_device = args.aux_device or args.device
    samples = load_benchmark(args.benchmark, args.n_per_label)
    if args.limit:
        samples = samples[:args.limit]
    index = {x["uid"]: x["seed_offset"] for x in samples}  # seed = --seed + this; independent of N
    tag = f"{args.model}/{args.benchmark}"
    stages = set(args.stages)

    def path(name):
        return stage_path(args.model, args.benchmark, name)

    final = {s: read_jsonl(path(s)) for s in stages}
    passages = read_jsonl(path("selfcheck_passages")) if "selfcheck" in stages else {}
    vlu_answers = read_jsonl(path("vlu_answers")) if "vlu" in stages else {}
    rephrased = read_jsonl(path("vlu_rephrase")) if "vlu" in stages else {}

    def needs(stage, uid):
        return stage in stages and uid not in final[stage]

    print(f"[{tag}] {len(samples)} samples; still to score: "
          + ", ".join(f"{s}={sum(needs(s, x['uid']) for x in samples)}" for s in args.stages))

    # ---- phase 1: VLU rephrasing (LLM only) ---------------------------------------------------
    todo = [x for x in samples if needs("vlu", x["uid"]) and x["uid"] not in vlu_answers
            and x["uid"] not in rephrased]
    if todo:
        from vl_uncertainty import QwenLLM, rephrase_questions
        llm = QwenLLM(device=aux_device)
        for x in tqdm(todo, desc=f"{tag} 1/4 VLU rephrase"):
            set_seed(args.seed + index[x["uid"]])
            rec = {"uid": x["uid"], "perturbed_questions": rephrase_questions(llm, x["query"])}
            append_jsonl(path("vlu_rephrase"), rec)
            rephrased[x["uid"]] = rec
        llm = None
        free()

    # ---- phase 2: everything that needs the LVLM ---------------------------------------------
    def lvlm_todo(x):
        u = x["uid"]
        return (needs("whitebox", u) or (needs("selfcheck", u) and u not in passages)
                or (needs("vlu", u) and u not in vlu_answers))

    todo = [x for x in samples if lvlm_todo(x)]
    if todo:
        from selfcheck import sample_passages
        from vl_uncertainty import sample_answers
        from whitebox import compute_whitebox
        lvlm = LVLM(args.model, args.device)
        cross_encoder = None
        if any(needs("whitebox", x["uid"]) for x in todo):
            from sentence_transformers import CrossEncoder
            cross_encoder = CrossEncoder("cross-encoder/stsb-roberta-large", device=aux_device)
        for x in tqdm(todo, desc=f"{tag} 2/4 LVLM"):
            t0, u = time.time(), x["uid"]
            image = load_image(x["image"])
            query = x["query"]
            set_seed(args.seed + index[u])
            gen = lvlm.generate(image, lvlm.question_prompt(query), max_new_tokens=30)
            base = {
                "uid": u, "id": x["id"], "type": x.get("type"), "truth": x["truth"],
                "image": x["image"], "query": query, "response": gen.text,
                "pred": to_binary(gen.text), "hal_label": hallucination_label(gen.text, x["truth"]),
            }
            if needs("whitebox", u):
                scores = compute_whitebox(lvlm, image, query, gen, cross_encoder)
                append_jsonl(path("whitebox"), {**base, "scores": scores})
            if needs("selfcheck", u) and u not in passages:
                set_seed(args.seed + index[u])
                rec = {**base, "sampled_passages": sample_passages(
                    lvlm, image, lvlm.question_prompt(query), args.selfcheck_samples)}
                append_jsonl(path("selfcheck_passages"), rec)
                passages[u] = rec
            if needs("vlu", u) and u not in vlu_answers:
                set_seed(args.seed + index[u])
                pq = rephrased[u]["perturbed_questions"]
                rec = {**base, "perturbed_questions": pq, "answers": sample_answers(lvlm, image, pq)}
                append_jsonl(path("vlu_answers"), rec)
                vlu_answers[u] = rec
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            tqdm.write(f"{u}: hal={base['hal_label']} ({time.time() - t0:.1f}s)")
        lvlm = cross_encoder = None
        free()

    # ---- phase 3: SelfCheckGPT scoring (scorer models only) ----------------------------------
    todo = [x for x in samples if needs("selfcheck", x["uid"])]
    if todo:
        from selfcheck import SelfCheckScorer
        scorer = SelfCheckScorer(device=aux_device)
        for x in tqdm(todo, desc=f"{tag} 3/4 SelfCheckGPT"):
            rec = passages[x["uid"]]
            scores = scorer.score(rec["response"], rec["sampled_passages"])
            append_jsonl(path("selfcheck"), {**rec, "scores": scores})
        scorer = None
        free()

    # ---- phase 4: VLU clustering (LLM only) --------------------------------------------------
    todo = [x for x in samples if needs("vlu", x["uid"])]
    if todo:
        from vl_uncertainty import QwenLLM, cluster_entropy
        llm = QwenLLM(device=aux_device)
        for x in tqdm(todo, desc=f"{tag} 4/4 VLU clustering"):
            set_seed(args.seed + index[x["uid"]])
            rec = dict(vlu_answers[x["uid"]])
            out = cluster_entropy(llm, rec.pop("answers"))
            vlu_log = {"perturbed_questions": rec.pop("perturbed_questions"),
                       "answers": vlu_answers[x["uid"]]["answers"], "clusters": out["clusters"]}
            append_jsonl(path("vlu"), {**rec, "scores": {"VL-Uncertainty": out["score"]}, "vlu_log": vlu_log})
        llm = None
        free()

    merge(args.model, args.benchmark, n_expected=len(samples))


if __name__ == "__main__":
    main()
