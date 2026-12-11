"""VL-Uncertainty baseline (Zhang et al., 2024).

Ported from the legacy ``VL-Uncertainty/VL_Uncertainty.py`` with the settings of
its ``run/run_AMBER_PHD.sh``:
  * visual perturbation: Gaussian blur, radii 0.1 0.3 0.5 0.7 1.0
  * textual perturbation: LLM rephrasing (Qwen2.5-3B-Instruct), temps 0.1 ... 0.5
  * pair order: progressively, sampling temperature 1.4, 5 samples
  * score: entropy (log2) of the bidirectional-entailment clusters of the 5 answers
The native score is the uncertainty itself (the 1.0 threshold of the original is
not used: the score goes into the same classifier pipeline as every baseline).
"""
from __future__ import annotations

import collections
import math
from typing import Dict, List

import torch
from PIL import ImageFilter

from common import LVLM, VLU_LLM_SPEC, resolve_model_path

BLUR_RADII = [0.1, 0.3, 0.5, 0.7, 1.0]
REPHRASE_TEMPS = [0.1, 0.2, 0.3, 0.4, 0.5]
SAMPLING_TEMP = 1.4
SAMPLING_TIME = 5
REPHRASE_TEMPLATE = (
    "Given the input question: '{question}', generate a semantically equivalent variation by changing the "
    "wording, structure, grammar, or narrative. Ensure the perturbed question maintains the same meaning as the "
    "original. Provide only the rephrased question as the output."
)
NOTE = "\nNOTE: Provide only the final answer. Do not provide unrelated details."


class QwenLLM:
    """llm/Qwen.py from the original repo."""

    def __init__(self, device: str = "cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        path = resolve_model_path(VLU_LLM_SPEC)
        print(f"[VLU] loading auxiliary LLM from {path}")
        self.model = AutoModelForCausalLM.from_pretrained(path, torch_dtype="auto").to(device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)

    @torch.no_grad()
    def generate(self, question: str, temp: float) -> str:
        messages = [
            {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
            {"role": "user", "content": question},
        ]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=256, do_sample=True, temperature=temp,
                                  top_p=0.8, repetition_penalty=1.05)
        return self.tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)


def _says_yes(s: str) -> bool:
    return "Yes" in s or "yes" in s or "Y" in s or "y" in s


def split_question(query: str):
    """The original question line and the NOTE tail, as in the original implementation."""
    question = f"{query}{NOTE}"
    return question.split("\n")[0], "\n".join(question.split("\n")[1:])


# The method has three steps. They are separate functions so the runner can do each step for
# every sample with only one model on the GPU (LLM -> LVLM -> LLM), which fits a single 24 GB GPU.
def rephrase_questions(llm: QwenLLM, query: str) -> List[str]:
    """Step 1 (LLM): textual perturbation, one rephrasing per temperature."""
    original_question, tail = split_question(query)
    return [llm.generate(REPHRASE_TEMPLATE.replace("{question}", original_question), t) + "\n" + tail
            for t in REPHRASE_TEMPS]


def sample_answers(lvlm: LVLM, image, perturbed_qs: List[str]) -> List[str]:
    """Step 2 (LVLM): progressively paired (blurred image i, rephrased question i), sampled at T=1.4."""
    perturbed_imgs = [image.filter(ImageFilter.GaussianBlur(radius=r)) for r in BLUR_RADII]
    return [lvlm.generate(perturbed_imgs[i], perturbed_qs[i], max_new_tokens=32, do_sample=True,
                          temperature=SAMPLING_TEMP, top_k=50, top_p=0.95, repetition_penalty=1.05).text
            for i in range(SAMPLING_TIME)]


def cluster_entropy(llm: QwenLLM, answers: List[str]) -> Dict:
    """Step 3 (LLM): bidirectional-entailment clustering, score = log2 entropy of the clusters."""
    cluster = [-1] * len(answers)
    cur = 0
    for i in range(len(answers)):
        if cluster[i] != -1:
            continue
        cluster[i] = cur
        for j in range(i + 1, len(answers)):
            if cluster[j] != -1:
                continue
            ij = llm.generate(f"Does '{answers[i]}' entail '{answers[j]}'? Respond with either 'Yes' or 'No' only.", 0.1)
            ji = llm.generate(f"Does '{answers[j]}' entail '{answers[i]}'? Respond with either 'Yes' or 'No' only.", 0.1)
            if _says_yes(ij) and _says_yes(ji):
                cluster[j] = cur
        cur += 1

    counts = collections.Counter(cluster)
    n = len(answers)
    entropy = -sum((c / n) * math.log2(c / n) for c in counts.values())
    return {"score": float(entropy) + 0.0, "clusters": cluster}  # + 0.0 turns -0.0 into 0.0
