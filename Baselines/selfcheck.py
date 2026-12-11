"""Black-box SelfCheckGPT baselines: QA (MQAG), BERTScore, Unigram, NLI.

Ported from the legacy ``SelfCheckGPT/selfcheckgpt_discriminative.py``: the
scorer settings are unchanged; the main passage is the greedy (labelled) answer
and the sampled passages come from the same LVLM with T=0.9, top-p=0.95.

One change to SelfCheckGPT's BERTScore (see ``ShortAnswerBERTScore``): it drops
sampled sentences of 3 tokens or fewer, so for yes/no answers ("Yes", "No.")
nothing is left to compare against and bert_score crashes. Here such a passage is
kept whole instead of dropped.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch

from common import LVLM, SELFCHECK_MODEL_SPECS, resolve_model_path


class ShortAnswerBERTScore:
    """SelfCheckBERTScore.predict (selfcheckgpt 0.1.7) with two changes:

    * a sampled passage with no sentence longer than 3 tokens is used whole instead of being
      dropped (the original then calls bert_score with no references and crashes); empty
      passages are skipped;
    * the roberta-large scorer is loaded once (BERTScorer) instead of on every bert_score.score
      call. Model, layer and baseline rescaling are the same as bert_score.score(lang="en").
    Score per sentence = 1 - mean over passages of the max F1 against the passage's sentences.
    """

    def __init__(self, nlp, device: str = "cuda"):
        from bert_score import BERTScorer
        self.nlp = nlp
        self.scorer = BERTScorer(lang="en", rescale_with_baseline=True, device=device)
        print("SelfCheck-BERTScore initialized (short answers kept)")

    @torch.no_grad()
    def predict(self, sentences: List[str], sampled_passages: List[str]) -> np.ndarray:
        per_passage = []
        for passage in sampled_passages:
            sample_sents = [s.text.strip() for s in self.nlp(passage).sents if len(s) > 3]
            if not sample_sents and passage.strip():
                sample_sents = [passage.strip()]
            if not sample_sents:
                continue
            refs = [x for x in sentences for _ in sample_sents]          # r1,r1,..,r2,r2,..
            cands = sample_sents * len(sentences)                        # s1,s2,..,s1,s2,..
            _, _, f1 = self.scorer.score(cands, refs, verbose=False)
            per_passage.append(f1.reshape(len(sentences), len(sample_sents)).max(dim=1).values.numpy())
        if not per_passage:
            return np.array([])
        return 1.0 - np.stack(per_passage, axis=1).mean(axis=-1)


class SelfCheckScorer:
    def __init__(self, device: str = "cuda"):
        import spacy
        from selfcheckgpt.modeling_selfcheck import SelfCheckMQAG, SelfCheckNgram, SelfCheckNLI
        paths = {k: resolve_model_path(v) for k, v in SELFCHECK_MODEL_SPECS.items()}
        self.nlp = spacy.load("en_core_web_sm")
        # same models as SelfCheckMQAG() / SelfCheckNLI() defaults, loaded from the local safetensors copies
        self.mqag = SelfCheckMQAG(device=device, g1_model=paths["g1_model"], g2_model=paths["g2_model"],
                                  answering_model=paths["answering_model"],
                                  answerability_model=paths["answerability_model"])
        self.bertscore = ShortAnswerBERTScore(self.nlp, device=device)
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
