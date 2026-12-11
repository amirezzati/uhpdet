"""Shared utilities for the baseline pipeline.

* benchmark loading (first N yes + first N no questions of AMBER / PhD)
* one wrapper per LVLM (InstructBLIP-7B, Qwen2.5-VL-7B, InternVL3.5-4B) with a
  single ``generate`` API that always returns the generated token ids and the
  per-step scores, so white-box metrics work identically on all three models
* the yes/no parser and hallucination label used by ``Framework/inference.py``
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS_DIR = REPO_ROOT / "Benchmarks"
MODELS_DIR = Path(os.environ.get("UHPDET_MODELS_DIR", REPO_ROOT / "Models"))
# UHPDET_RESULTS_DIR is set by run_baselines.sh in test mode (LIMIT=...) so test runs never mix with real results
RESULTS_DIR = Path(os.environ.get("UHPDET_RESULTS_DIR", REPO_ROOT / "Results" / "Baselines"))

# Hugging Face ids of the three LVLMs evaluated in the paper. `download_assets.sh`
# stores each one in Models/<local dir>; the hub id is used as a fallback.
LVLM_SPECS = {
    "blip": ("Salesforce/instructblip-vicuna-7b", "instructblip-vicuna-7b"),
    "qwen": ("Qwen/Qwen2.5-VL-7B-Instruct", "Qwen2.5-VL-7B-Instruct"),
    "internvl": ("OpenGVLab/InternVL3_5-4B", "InternVL3_5-4B"),
}
# Auxiliary LLM used by VL-Uncertainty (rephrasing + semantic clustering).
VLU_LLM_SPEC = ("Qwen/Qwen2.5-3B-Instruct", "Qwen2.5-3B-Instruct")
BENCHMARKS = ("AMBER", "PHD")

# SelfCheckGPT's MQAG / NLI models (the selfcheckgpt defaults). Their main branch only has
# pytorch_model.bin, which transformers>=4.50 refuses to load with torch<2.6 (CVE-2025-32434),
# so download_assets.sh fetches the safetensors conversion from each repo's SFconvertbot PR
# into Models/selfcheck/<name> (hub id, local dir, revision).
SELFCHECK_MODEL_SPECS = {
    "g1_model": ("potsawee/t5-large-generation-squad-QuestionAnswer", "selfcheck/t5-large-generation-squad-QuestionAnswer", "refs/pr/1"),
    "g2_model": ("potsawee/t5-large-generation-race-Distractor", "selfcheck/t5-large-generation-race-Distractor", "refs/pr/1"),
    "answering_model": ("potsawee/longformer-large-4096-answering-race", "selfcheck/longformer-large-4096-answering-race", "refs/pr/2"),
    "answerability_model": ("potsawee/longformer-large-4096-answerable-squad2", "selfcheck/longformer-large-4096-answerable-squad2", "refs/pr/1"),
    "nli_model": ("potsawee/deberta-v3-large-mnli", "selfcheck/deberta-v3-large-mnli", "refs/pr/2"),
}


def resolve_model_path(spec) -> str:
    hub_id, local = spec[:2]
    local_path = MODELS_DIR / local
    if (local_path / "config.json").exists():
        return str(local_path)
    return hub_id


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_benchmark(benchmark: str, n_per_label: int = 500) -> List[Dict]:
    """First ``n_per_label`` yes-questions + first ``n_per_label`` no-questions.

    Entries without an image path (PhD has a few COCO ids that could not be
    resolved) are skipped, so the selection is "the first N usable samples".
    Each returned sample gets a ``uid`` that is unique across the yes/no files.
    """
    samples = []
    for truth in ("yes", "no"):
        path = BENCHMARKS_DIR / f"{benchmark}_{truth}_questions" / "data_with_outputs_unified.json"
        with open(path) as f:
            data = json.load(f)
        picked = [s for s in data if s.get("image")][:n_per_label]
        if len(picked) < n_per_label:
            raise ValueError(f"{path} has only {len(picked)} usable samples")
        for k, s in enumerate(picked):
            s = dict(s)
            s["truth"] = truth
            s["uid"] = f"{truth}_{s['id']}"
            # position within its own yes/no file: the per-sample random seed is built from this, so a
            # sample gets the same seed whatever n_per_label is (a 100+100 run extends cleanly to 500+500)
            s["seed_offset"] = k if truth == "yes" else 100_000 + k
            samples.append(s)
    return samples


def load_image(rel_path: str) -> Image.Image:
    return Image.open(REPO_ROOT / rel_path).convert("RGB")


# ---------------------------------------------------------------------------
# Labels (identical to Framework/inference.py)
# ---------------------------------------------------------------------------
def to_binary(answer_text: str) -> int:
    if not answer_text:
        return 0
    t = answer_text.strip().lower()
    if "assistant:" in t:
        t = t.split("assistant:", 1)[1].strip()
    match = re.search(r"\b(true|false|yes|no)\b", t)
    if match:
        return 1 if match.group(1) in ("true", "yes") else 0
    if ("false" in t) or ("no" in t):
        return 0
    if ("true" in t) or ("yes" in t):
        return 1
    return 0


def hallucination_label(answer_text: str, truth: str) -> int:
    pred = to_binary(answer_text)
    return int(pred != (1 if truth == "yes" else 0))


# ---------------------------------------------------------------------------
# InternVL image preprocessing (same as Framework/utils/internVL.py)
# ---------------------------------------------------------------------------
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _build_transform(input_size):
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def _find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def _dynamic_preprocess(image, min_num=1, max_num=6, image_size=448, use_thumbnail=True):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height
    target_ratios = sorted(
        {(i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1)
         if min_num <= i * j <= max_num},
        key=lambda x: x[0] * x[1],
    )
    ratio = _find_closest_aspect_ratio(aspect_ratio, target_ratios, orig_width, orig_height, image_size)
    target_width, target_height = image_size * ratio[0], image_size * ratio[1]
    blocks = ratio[0] * ratio[1]
    resized_img = image.resize((target_width, target_height))
    cols = target_width // image_size
    processed = [
        resized_img.crop(((i % cols) * image_size, (i // cols) * image_size,
                          ((i % cols) + 1) * image_size, ((i // cols) + 1) * image_size))
        for i in range(blocks)
    ]
    if use_thumbnail and len(processed) > 1:
        processed.append(image.resize((image_size, image_size)))
    return processed


def load_image_internvl(image: Image.Image, input_size=448, max_num=4) -> torch.Tensor:
    transform = _build_transform(input_size)
    tiles = _dynamic_preprocess(image.convert("RGB"), image_size=input_size, use_thumbnail=True, max_num=max_num)
    return torch.stack([transform(t) for t in tiles])


# ---------------------------------------------------------------------------
# LVLM wrappers
# ---------------------------------------------------------------------------
@dataclass
class Generation:
    text: str
    token_ids: torch.Tensor          # (L,) generated token ids
    scores: List[torch.Tensor]       # L tensors of shape (vocab,), processed logits per step


class LVLM:
    """Unified generate() for the three LVLMs used in the paper."""

    def __init__(self, name: str, device: str = "cuda"):
        if name not in LVLM_SPECS:
            raise ValueError(f"unknown model {name}; choose from {list(LVLM_SPECS)}")
        self.name = name
        self.device = device
        path = resolve_model_path(LVLM_SPECS[name])
        print(f"[LVLM] loading {name} from {path}")

        if name == "blip":
            from transformers import InstructBlipForConditionalGeneration, InstructBlipProcessor
            self.model = InstructBlipForConditionalGeneration.from_pretrained(
                path, torch_dtype=torch.float16, low_cpu_mem_usage=True).to(device).eval()
            self.processor = InstructBlipProcessor.from_pretrained(path)
            self.tokenizer = self.processor.tokenizer
        elif name == "qwen":
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                path, torch_dtype=torch.float16).to(device).eval()
            self.processor = AutoProcessor.from_pretrained(path)
            self.tokenizer = self.processor.tokenizer
        else:
            from transformers import AutoModel, AutoTokenizer
            self.model = AutoModel.from_pretrained(
                path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True).to(device).eval()
            self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False)
            self.processor = self.tokenizer
            self._captured = {}
            # model.chat() only returns text; capture the scores of the inner
            # language-model generate call so white-box metrics work too.
            lm = self.model.language_model
            orig_generate = lm.generate

            def _generate_with_scores(*args, **kwargs):
                kwargs["output_scores"] = True
                kwargs["return_dict_in_generate"] = True
                out = orig_generate(*args, **kwargs)
                self._captured["out"] = out
                return out.sequences

            lm.generate = _generate_with_scores

    # Prompt used for the original (labelled) answer -- same as Framework/inference.py
    def question_prompt(self, question: str) -> str:
        if self.name == "internvl":
            return """Answer to the question with Yes or No.
    """ + question.strip()
        return question.strip()

    @torch.no_grad()
    def generate(self, image: Image.Image, text: str, max_new_tokens: int = 30,
                 do_sample: bool = False, temperature: float = 1.0, top_p: float = 1.0,
                 top_k: int = 50, repetition_penalty: float = 1.0) -> Generation:
        gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=do_sample, num_beams=1)
        if do_sample:
            gen_kwargs.update(temperature=temperature, top_p=top_p, top_k=top_k,
                              repetition_penalty=repetition_penalty)
        else:
            gen_kwargs.update(min_length=1)

        if self.name == "internvl":
            pixel_values = load_image_internvl(image, max_num=4).to(torch.bfloat16).to(self.device)
            gen_kwargs["pad_token_id"] = self.tokenizer.eos_token_id
            text_out = self.model.chat(self.tokenizer, pixel_values, text, gen_kwargs)
            out = self._captured.pop("out")
        else:
            if self.name == "blip":
                inputs = self.processor(images=image, text=text, return_tensors="pt").to(self.device, torch.float16)
            else:
                from qwen_vl_utils import process_vision_info
                messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                         {"type": "text", "text": text}]}]
                chat = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                image_inputs, video_inputs = process_vision_info(messages)
                inputs = self.processor(text=[chat], images=image_inputs, videos=video_inputs,
                                        padding=True, return_tensors="pt").to(self.device)
            out = self.model.generate(**inputs, output_scores=True, return_dict_in_generate=True, **gen_kwargs)
            text_out = None

        scores = [s[0].float() for s in out.scores]
        # generated tokens are always the last len(scores) ids of the sequence
        token_ids = out.sequences[0][-len(scores):] if scores else out.sequences[0][:0]
        if text_out is None:
            text_out = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        return Generation(text=text_out.strip(), token_ids=token_ids, scores=scores)


# ---------------------------------------------------------------------------
# JSONL checkpointing
# ---------------------------------------------------------------------------
def stage_path(model: str, benchmark: str, stage: str) -> Path:
    return RESULTS_DIR / model / benchmark / f"{stage}.jsonl"


def read_jsonl(path: Path) -> Dict[str, Dict]:
    done = {}
    if path.exists():
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    done[rec["uid"]] = rec
    return done


def append_jsonl(path: Path, record: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def nan_to_none(x: Optional[float]):
    if x is None:
        return None
    x = float(x)
    return None if x != x or x in (float("inf"), float("-inf")) else x
