"""Black-box SelfCheckGPT baselines: QA (MQAG), BERTScore, Unigram, NLI.

Ported from the legacy ``SelfCheckGPT/selfcheckgpt_discriminative.py``: the
scorer settings are unchanged; the main passage is the greedy (labelled) answer
and the sampled passages come from the same LVLM with T=0.9, top-p=0.95.
"""
from __future__ import annotations

from typing import Dict, List

import torch

from common import LVLM, SELFCHECK_MODEL_SPECS, resolve_model_path


class SelfCheckScorer:
    def __init__(self, device: str = "cuda"):
        import spacy
        from selfcheckgpt.modeling_selfcheck import (SelfCheckBERTScore, SelfCheckMQAG,
                                                     SelfCheckNgram, SelfCheckNLI)
        paths = {k: resolve_model_path(v) for k, v in SELFCHECK_MODEL_SPECS.items()}
        self.nlp = spacy.load("en_core_web_sm")
        # same models as SelfCheckMQAG() / SelfCheckNLI() defaults, loaded from the local safetensors copies
        self.mqag = SelfCheckMQAG(device=device, g1_model=paths["g1_model"], g2_model=paths["g2_model"],
                                  answering_model=paths["answering_model"],
                                  answerability_model=paths["answerability_model"])
        self.bertscore = SelfCheckBERTScore(rescale_with_baseline=True)
        self.ngram = SelfCheckNgram(n=1)
        self.nli = SelfCheckNLI(device=device, nli_model=paths["nli_model"])

    @staticmethod
    def _safe_scalar(x) -> float:
        try:
            v = float(x)
        except Exception:
            return 0.0
        return 0.0 if v != v or v in (float("inf"), float("-inf")) else v

    def _safe_mean(self, xs) -> float:
        if xs is None or len(xs) == 0:
            return 0.0
        return self._safe_scalar(torch.tensor(xs, dtype=torch.float32).mean().item())

    def score(self, answer: str, alt_passages: List[str]) -> Dict[str, float]:
        sentences = [s.text.strip() for s in self.nlp(answer or "").sents if s.text.strip()]
        if not sentences:
            return {"BERTScore": 0.0, "QA": 0.0, "Unigram": 0.0, "NLI": 0.0}
        bert = self._safe_mean(self.bertscore.predict(sentences=sentences, sampled_passages=alt_passages))
        qa = self._safe_mean(self.mqag.predict(
            sentences=sentences, passage=answer, sampled_passages=alt_passages,
            num_questions_per_sent=3, scoring_method="bayes_with_alpha", beta1=0.8, beta2=0.8))
        unigram = self._safe_scalar(self.ngram.predict(
            sentences=sentences, passage=answer, sampled_passages=alt_passages)["doc_level"]["avg_max_neg_logprob"])
        nli = self._safe_mean(self.nli.predict(sentences=sentences, sampled_passages=alt_passages))
        return {"BERTScore": bert, "QA": qa, "Unigram": unigram, "NLI": nli}


def sample_passages(lvlm: LVLM, image, prompt: str, n: int, max_new_tokens: int = 100) -> List[str]:
    return [lvlm.generate(image, prompt, max_new_tokens=max_new_tokens, do_sample=True,
                          temperature=0.9, top_p=0.95).text for _ in range(n)]
