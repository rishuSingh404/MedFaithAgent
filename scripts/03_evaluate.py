"""
03_evaluate.py — Evaluate model on VQA-RAD test set (v2 — Blackbox VLM XAI)
=============================================================================
Measures the 5-dimension rubric across the full test split (451 samples).
Can evaluate any checkpoint: SFT baseline, GRPO step-N, or final GRPO.

Metrics (all via DeepInfra API, same rubric used during GRPO training):
  - faithfulness          : Are concepts actually visible in the image?
  - necessity             : Is each concept causally necessary?
  - sufficiency           : Do concepts together fully explain the answer?
  - concept_coverage      : How well do concepts cover key visual findings?
  - clinical_reasoning_q  : Does CoT read like a senior radiologist?
  - r1_format             : Graduated rule-based (0/0.1/0.25/0.5/0.75/1.0)
  - n_concepts_mean       : Average number of concepts per output
  - cot_words_mean        : Average CoT word count
  - causal_rate           : Fraction of outputs with causal language

Paper Table 1:
  Compare SFT-only vs GRPO on faithfulness, necessity, sufficiency,
  concept_coverage, clinical_reasoning_q, format_rate.

Usage:
    export DEEPINFRA_API_KEY="..." HF_TOKEN="..." WANDB_API_KEY="..."

    # Evaluate SFT baseline
    python 03_evaluate.py --model checkpoints/sft_v1/final --run-name sft_baseline

    # Evaluate GRPO final model
    python 03_evaluate.py --model checkpoints/grpo_v2/final --run-name grpo_final

    # Evaluate a specific GRPO checkpoint
    python 03_evaluate.py --model checkpoints/grpo_v2/step_0400 --run-name grpo_step400

    # Quick sanity check (20 samples, no WandB)
    python 03_evaluate.py --model checkpoints/grpo_v2/final --num 20 --no-wandb
"""

import os
import re
import json
import io
import gc
import time
import base64
import random
import argparse
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import torch
import requests
from PIL import Image
from tqdm import tqdm

# ── Credentials ───────────────────────────────────────────────────────────────
HF_TOKEN      = os.environ.get("HF_TOKEN", "")
DEEPINFRA_KEY = os.environ.get("DEEPINFRA_API_KEY", "")
WANDB_KEY     = os.environ.get("WANDB_API_KEY", "")

DEEPINFRA_URL = "https://api.deepinfra.com/v1/openai/chat/completions"
RUBRIC_MODEL  = "Qwen/Qwen3-VL-235B-A22B-Instruct"

TEST_JSON     = "vqa_rad_sft_v2_test.json"
IMAGE_MAX_SIDE = 448
MAX_NEW_TOKENS = 512
TEMPERATURE    = 0.0        # Greedy for eval
API_WORKERS    = 16         # Parallel rubric calls
API_MAX_RETRY  = 5

# ── Same rubric prompt as training ─────────────────────────────────────────────
RUBRIC_PROMPT = """You are a senior medical AI evaluation expert and radiologist. You are reviewing a post-hoc explanation produced by an explainability model for a blackbox radiology AI.

The blackbox AI was shown the medical image, asked: "{question}"
The blackbox AI answered: "{answer}"

The explainability model produced:
Concepts identified: {concepts}
Chain-of-Thought: {cot}

Evaluate whether this explanation faithfully and causally explains the blackbox model's answer. Score each dimension 0 to 10:

- faithfulness: Are all identified concepts actually visible and clinically relevant in THIS specific image? (0=all hallucinated or irrelevant, 10=every concept is clearly observable and relevant)
- necessity: Is each identified concept causally necessary — would removing any single concept make it impossible to arrive at the answer? (0=all concepts are redundant, 10=each concept is indispensable)
- sufficiency: Do these concepts together provide complete sufficient evidence for the answer, with no critical findings missing? (0=major gaps, answer cannot be reached from these concepts alone, 10=fully explains the answer)
- concept_coverage: How well do the generated concepts cover the key visual findings that a clinician would identify in this image? (0=misses most important findings, 10=comprehensively covers all important findings)
- clinical_reasoning_quality: Does the Chain-of-Thought reason like an expert clinician — first-person systematic observation, correct medical terminology, sound causal logic leading to the answer? (0=incoherent or non-clinical, 10=reads like a senior radiologist's dictation)

Respond ONLY with valid JSON, no other text:
{{"faithfulness": N, "necessity": N, "sufficiency": N, "concept_coverage": N, "clinical_reasoning_quality": N}}"""


# ═══════════════════════════════════════════════════════════════════════════════
# UTILS
# ═══════════════════════════════════════════════════════════════════════════════

def resize_image(img: Image.Image) -> Image.Image:
    w, h = img.size
    if max(w, h) <= IMAGE_MAX_SIDE:
        return img
    scale = IMAGE_MAX_SIDE / max(w, h)
    return img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)


def image_to_b64(img: Image.Image, quality: int = 85) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def parse_output(text: str) -> Tuple[List[str], str]:
    concepts = []
    m = re.search(r"Concepts\s*:(.*?)(?:Chain-of-Thought|$)", text, re.DOTALL | re.IGNORECASE)
    if m:
        raw = m.group(1).strip()
        items = [c.strip() for c in raw.replace("\n", ",").split(",")]
        items = [re.sub(r"^\d+[\.\)]\s*|^\*+\s*|^\-\s*|^\•\s*", "", c).strip() for c in items]
        concepts = [c for c in items if len(c) >= 2][:10]

    cot = ""
    m2 = re.search(r"Chain-of-Thought\s*:(.*?)$", text, re.DOTALL | re.IGNORECASE)
    if m2:
        cot = m2.group(1).strip()

    return concepts, cot


def r1_format(concepts: List[str], cot: str) -> float:
    n       = len(concepts)
    n_words = len(cot.split()) if cot else 0
    has_obs = bool(re.search(r"\bI (observe|see|note|identify|notice)\b", cot, re.IGNORECASE))
    has_caus = bool(re.search(
        r"\b(indicates|characteristic of|consistent with|suggests|therefore|thus|"
        r"leading to|results in|providing evidence)\b", cot, re.IGNORECASE
    ))
    has_synth = bool(re.search(
        r"\b(integrating|combining|considering|together|collectively|overall)\b",
        cot, re.IGNORECASE
    ))
    if n >= 5 and n_words >= 30 and has_obs and has_caus and has_synth:
        return 1.0
    if n >= 5 and n_words >= 20 and has_caus:
        return 0.75
    if n >= 4 and n_words >= 10:
        return 0.5
    if n >= 3 and n_words >= 5:
        return 0.25
    if n >= 3:
        return 0.1
    return 0.0


# ═══════════════════════════════════════════════════════════════════════════════
# RUBRIC API CALL
# ═══════════════════════════════════════════════════════════════════════════════

def rubric_call(img_b64: str, question: str, answer: str, concepts: List[str], cot: str) -> Dict[str, float]:
    prompt = RUBRIC_PROMPT.format(
        question=question, answer=answer,
        concepts=", ".join(concepts), cot=cot,
    )
    payload = {
        "model": RUBRIC_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                {"type": "text", "text": prompt},
            ],
        }],
        "temperature": 0.0,
        "max_tokens": 120,
    }
    headers = {
        "Authorization": f"Bearer {DEEPINFRA_KEY}",
        "Content-Type": "application/json",
    }
    for attempt in range(API_MAX_RETRY):
        try:
            resp = requests.post(DEEPINFRA_URL, headers=headers, json=payload, timeout=60)
            if resp.status_code == 429:
                time.sleep((2 ** attempt) * 2 + random.uniform(0, 1.5))
                continue
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"]["content"].strip()
            m = re.search(r"\{[^}]+\}", raw, re.DOTALL)
            if not m:
                return {}
            scores = json.loads(m.group(0))
            return {k: float(v) / 10.0 for k, v in scores.items()}
        except Exception:
            time.sleep((2 ** attempt) + random.uniform(0, 0.5))
    return {}


# ═══════════════════════════════════════════════════════════════════════════════
# INFERENCE
# ═══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def generate_output(model, processor, img: Image.Image, prompt_text: str, eos_id: int) -> str:
    img_r = resize_image(img)
    messages = [{"role": "user", "content": [
        {"type": "image", "image": img_r},
        {"type": "text",  "text":  prompt_text},
    ]}]
    prompt_str = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[prompt_str], images=[img_r], return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    prompt_len = inputs["input_ids"].shape[1]

    out = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        temperature=1.0,
        eos_token_id=eos_id,
        pad_token_id=eos_id,
    )
    ids = out[0][prompt_len:]
    eos_pos = (ids == eos_id).nonzero(as_tuple=True)[0]
    if len(eos_pos):
        ids = ids[:eos_pos[0].item()]
    return processor.decode(ids, skip_special_tokens=True)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Evaluate explainability model on VQA-RAD test set")
    parser.add_argument("--model",         default="checkpoints/grpo_v2/final",
                        help="Path to model checkpoint (local) or HF repo ID")
    parser.add_argument("--test-json",     default=TEST_JSON,
                        help="Test JSON file (default: vqa_rad_sft_v2_test.json)")
    parser.add_argument("--num",           type=int, default=0,
                        help="Number of samples to evaluate (0 = all)")
    parser.add_argument("--run-name",      default="eval_grpo_final")
    parser.add_argument("--wandb-project", default="medxai-eval")
    parser.add_argument("--no-wandb",      action="store_true")
    parser.add_argument("--output",        default="eval_results.json")
    parser.add_argument("--workers",       type=int, default=API_WORKERS,
                        help="Parallel API workers for rubric calls")
    args = parser.parse_args()

    if not DEEPINFRA_KEY:
        raise RuntimeError("Set DEEPINFRA_API_KEY in environment")

    # ── WandB ────────────────────────────────────────────────────────────────
    import wandb
    if not args.no_wandb:
        if WANDB_KEY:
            wandb.login(key=WANDB_KEY)
        wandb.init(
            project=args.wandb_project,
            name=args.run_name,
            config={
                "model": args.model,
                "rubric_model": RUBRIC_MODEL,
                "test_json": args.test_json,
                "num_samples": args.num or "all",
            },
        )
    else:
        wandb.init(mode="disabled")

    # ── Load model ────────────────────────────────────────────────────────────
    print(f"[1/3] Loading model: {args.model}", flush=True)
    from unsloth import FastVisionModel
    model, processor = FastVisionModel.from_pretrained(
        args.model,
        load_in_4bit=True,
        dtype=torch.bfloat16,
        token=HF_TOKEN or None,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    _tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    eos_id = _tok.eos_token_id
    device = next(model.parameters()).device
    print(f"  Model on {device}, EOS={eos_id}", flush=True)

    # ── Load test data + images ───────────────────────────────────────────────
    print("[2/3] Loading test data...", flush=True)
    with open(args.test_json) as f:
        test_data = json.load(f)

    from datasets import load_dataset as hf_load
    vqa_rad = hf_load("flaviagiammarino/vqa-rad", split="test", token=HF_TOKEN or None)
    print(f"  Test samples: {len(test_data)} | VQA-RAD test images: {len(vqa_rad)}", flush=True)

    if args.num > 0:
        test_data = test_data[:args.num]
        print(f"  Evaluating subset: {len(test_data)} samples", flush=True)

    # ── Inference + parallel rubric ───────────────────────────────────────────
    print("[3/3] Running inference + rubric evaluation...", flush=True)
    results = []
    all_scores = {
        "faithfulness": [], "necessity": [], "sufficiency": [],
        "concept_coverage": [], "clinical_reasoning_quality": [],
        "r1_format": [], "n_concepts": [], "cot_words": [], "causal_rate": [],
    }

    # Buffer for parallel rubric calls
    pending_rubric = []   # (sample_idx, img_b64, question, answer, concepts, cot, r1)

    def flush_rubric():
        """Run pending rubric calls in parallel, attach scores to results."""
        if not pending_rubric:
            return
        futures = {}
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for item in pending_rubric:
                idx, img_b64, q, a, concepts, cot, r1 = item
                # Only call API if R1 >= 0.1 (same gate as training)
                if r1 >= 0.1 and concepts:
                    fut = ex.submit(rubric_call, img_b64, q, a, concepts, cot)
                    futures[fut] = idx
                else:
                    results[idx]["scores"] = {}

            for fut in as_completed(futures):
                idx = futures[fut]
                try:
                    scores = fut.result()
                except Exception:
                    scores = {}
                results[idx]["scores"] = scores

                # Record into all_scores
                for k in ["faithfulness", "necessity", "sufficiency",
                           "concept_coverage", "clinical_reasoning_quality"]:
                    all_scores[k].append(scores.get(k, 0.0))
        pending_rubric.clear()

    RUBRIC_BATCH = 32   # flush every 32 samples to keep memory light

    for si, sample in enumerate(tqdm(test_data, desc="Evaluating", unit="sample")):
        sid = sample["source_id"]
        # Parse original index from source_id like "vqa_rad_test_42"
        orig_idx = int(sid.split("_")[-1])

        # Get image from HF test split
        try:
            img = vqa_rad[orig_idx]["image"].convert("RGB")
        except Exception as e:
            print(f"  WARN: image {orig_idx} not found: {e}", flush=True)
            continue

        msgs = sample["messages"]
        prompt_text = msgs[0]["content"][1]["text"]

        # Extract Q/A from prompt
        q_m = re.search(r'Question:\s*"(.+?)"', prompt_text)
        a_m = re.search(r'answered:\s*"(.+?)"',  prompt_text)
        question = q_m.group(1) if q_m else ""
        answer   = a_m.group(1) if a_m else ""

        # Inference
        try:
            raw_output = generate_output(model, processor, img, prompt_text, eos_id)
        except Exception as e:
            print(f"  ERROR inference {sid}: {e}", flush=True)
            raw_output = ""

        # Parse
        concepts, cot = parse_output(raw_output)
        r1 = r1_format(concepts, cot)
        n_cpts = len(concepts)
        n_words = len(cot.split()) if cot else 0
        causal = bool(re.search(
            r"\b(because|therefore|indicates|consistent with|leading to)\b",
            cot, re.IGNORECASE
        )) if cot else False

        all_scores["r1_format"].append(r1)
        all_scores["n_concepts"].append(n_cpts)
        all_scores["cot_words"].append(n_words)
        all_scores["causal_rate"].append(float(causal))

        entry = {
            "source_id": sid,
            "question":  question,
            "answer":    answer,
            "output":    raw_output,
            "concepts":  concepts,
            "cot":       cot,
            "r1_format": r1,
            "n_concepts": n_cpts,
            "cot_words":  n_words,
            "scores":    {},   # filled by flush_rubric
        }
        results.append(entry)

        img_b64 = image_to_b64(img)
        pending_rubric.append((len(results) - 1, img_b64, question, answer, concepts, cot, r1))

        if len(pending_rubric) >= RUBRIC_BATCH:
            flush_rubric()
            gc.collect()
            torch.cuda.empty_cache()

    flush_rubric()   # final batch

    # ── Compute summary ───────────────────────────────────────────────────────
    def _mean(lst):
        return float(np.mean(lst)) if lst else 0.0

    summary = {
        "model":           args.model,
        "n_samples":       len(results),
        # Main paper metrics
        "faithfulness":    _mean(all_scores["faithfulness"]),
        "necessity":       _mean(all_scores["necessity"]),
        "sufficiency":     _mean(all_scores["sufficiency"]),
        "concept_coverage":_mean(all_scores["concept_coverage"]),
        "clinical_reasoning_quality": _mean(all_scores["clinical_reasoning_quality"]),
        # Aggregate rubric
        "rubric_mean": _mean(
            [np.mean([
                r.get("faithfulness", 0), r.get("necessity", 0),
                r.get("sufficiency", 0), r.get("concept_coverage", 0),
                r.get("clinical_reasoning_quality", 0)
            ]) for r in [s["scores"] for s in results] if r]
        ),
        # Format / quality
        "r1_format_mean":  _mean(all_scores["r1_format"]),
        "format_rate":     float(np.mean([s > 0   for s in all_scores["r1_format"]])),
        "full_format_rate":float(np.mean([s >= 1.0 for s in all_scores["r1_format"]])),
        "n_concepts_mean": _mean(all_scores["n_concepts"]),
        "cot_words_mean":  _mean(all_scores["cot_words"]),
        "causal_rate":     _mean(all_scores["causal_rate"]),
    }

    print(f"\n{'='*65}", flush=True)
    print(f"Evaluation Results: {args.model}", flush=True)
    print(f"{'='*65}", flush=True)
    print(f"  Samples evaluated : {summary['n_samples']}", flush=True)
    print(f"  {'Metric':<36} {'Score':>8}", flush=True)
    print(f"  {'-'*44}", flush=True)
    for k in ["faithfulness", "necessity", "sufficiency",
              "concept_coverage", "clinical_reasoning_quality",
              "rubric_mean", "r1_format_mean", "format_rate",
              "full_format_rate", "n_concepts_mean", "cot_words_mean", "causal_rate"]:
        v = summary[k]
        print(f"  {k:<36} {v:>8.4f}", flush=True)
    print(f"{'='*65}", flush=True)

    # ── Save results ──────────────────────────────────────────────────────────
    out_path = args.output
    with open(out_path, "w") as f:
        json.dump({"summary": summary, "samples": results}, f, indent=2)
    print(f"\nSaved → {out_path}", flush=True)

    # ── WandB ────────────────────────────────────────────────────────────────
    if not args.no_wandb:
        wandb.log({f"eval/{k}": v for k, v in summary.items() if isinstance(v, float)})
        # Per-sample table
        table = wandb.Table(columns=["source_id", "question", "n_concepts", "cot_words",
                                     "r1_format", "faithfulness", "sufficiency"])
        for s in results:
            sc = s["scores"]
            table.add_data(s["source_id"], s["question"][:80],
                           s["n_concepts"], s["cot_words"],
                           s["r1_format"],
                           sc.get("faithfulness", 0),
                           sc.get("sufficiency", 0))
        wandb.log({"eval/samples_table": table})
        wandb.finish()

    print("Done.", flush=True)


if __name__ == "__main__":
    main()
