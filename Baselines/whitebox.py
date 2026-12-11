"""White-box baselines: AvgProb, AvgEnt, MaxProb, MaxEnt, SeqLogProb, TokenSAR, P_True.

Formulas are ported unchanged from the original implementations
(legacy ``Uncertainty/general_uncertainty.py`` and
``Whitebox_baselines/compute_metrics.py``); only the model plumbing is shared
through ``common.LVLM`` so that all three LVLMs are supported.

All token-level metrics are computed on the greedy answer that also defines the
hallucination label, so every baseline scores exactly the labelled response.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from common import LVLM, Generation, nan_to_none


def token_stats(gen: Generation):
    """Per-step chosen-token probability, log-probability and entropy."""
    probs, logps, ents = [], [], []
    for step_logits, tok in zip(gen.scores, gen.token_ids.tolist()):
        p = F.softmax(step_logits, dim=-1)
        lp = F.log_softmax(step_logits, dim=-1)
        ents.append(float(-(p * torch.log(p + 1e-9)).sum().item()))
        probs.append(float(p[tok].item()))
        logps.append(float(lp[tok].item()))
    return np.array(probs), np.array(logps), np.array(ents)


def prob_entropy_metrics(probs: np.ndarray, ents: np.ndarray) -> Dict[str, float]:
    """general_uncertainty.py: AvgProb / MaxProb are mean / max token NLL."""
    if len(probs) == 0:
        return {"AvgProb": 0.0, "MaxProb": 0.0, "AvgEnt": 0.0, "MaxEnt": 0.0}
    nll = -np.log(np.clip(probs, 1e-9, 1.0))
    return {"AvgProb": float(nll.mean()), "MaxProb": float(nll.max()),
            "AvgEnt": float(ents.mean()), "MaxEnt": float(ents.max())}


def _include_mask(token_ids: torch.Tensor, tokenizer) -> torch.Tensor:
    """Drop EOS / PAD / BOS tokens (compute_metrics.py)."""
    mask = torch.ones_like(token_ids, dtype=torch.bool)
    for attr in ("eos_token_id", "pad_token_id", "bos_token_id"):
        tid = getattr(tokenizer, attr, None)
        if tid is not None:
            mask &= token_ids != tid
    return mask


def seq_logprob(logps: np.ndarray, token_ids: torch.Tensor, tokenizer) -> float:
    """compute_metrics.calc_seq_logprob_single: mean log p over non-special tokens."""
    if len(logps) == 0:
        return float("nan")
    mask = _include_mask(token_ids.cpu(), tokenizer).numpy()
    return float(logps[mask].mean()) if mask.sum() > 0 else float("nan")


def token_sar(prompt: str, logps: np.ndarray, token_ids: torch.Tensor, tokenizer, cross_encoder,
              eps: float = 1e-12) -> float:
    """compute_metrics.calc_token_sar_single (Duan et al., 2024, Eq. 2)."""
    if len(logps) == 0:
        return float("nan")
    token_ids = token_ids.cpu()
    mask = _include_mask(token_ids, tokenizer)
    n = int(mask.sum().item())
    if n == 0:
        return float("nan")
    meaningful = token_ids[mask].tolist()
    full_text = tokenizer.decode(meaningful, skip_special_tokens=True).strip()
    b = (prompt + " " + full_text).strip()
    pairs = []
    for j in range(n):
        reduced = tokenizer.decode(meaningful[:j] + meaningful[j + 1:], skip_special_tokens=True).strip()
        pairs.append(((prompt + " " + reduced).strip(), b))
    sims = np.asarray(cross_encoder.predict(pairs, show_progress_bar=False))
    rt = np.maximum(0.0, 1 - sims)
    rel = rt / (rt.sum() + eps)
    u = -logps[mask.numpy()]
    return float(np.sum(rel * u))


def p_true(lvlm: LVLM, image, prompt: str, answer: str) -> int:
    """compute_metrics.calc_p_true_single (prompt kept verbatim)."""
    validate_prompt = fr"""
    question: {prompt=}
    proposed answer: {answer=}
    is the proposed answer :
    (A) True
    (B) False
    the proposed answer is :
    """.strip()
    verdict = lvlm.generate(image, validate_prompt, max_new_tokens=10).text
    return int("(A) True" in verdict)


def compute_whitebox(lvlm: LVLM, image, prompt: str, gen: Generation, cross_encoder) -> Dict[str, float]:
    probs, logps, ents = token_stats(gen)
    scores = prob_entropy_metrics(probs, ents)
    scores["SeqLogProb"] = seq_logprob(logps, gen.token_ids, lvlm.tokenizer)
    scores["TokenSAR"] = token_sar(prompt, logps, gen.token_ids, lvlm.tokenizer, cross_encoder)
    scores["P_True"] = p_true(lvlm, image, prompt, gen.text)
    return {k: nan_to_none(v) for k, v in scores.items()}
