"""
02_grpo_train.py — GRPO on 40% split (v2 — Blackbox VLM XAI)
=============================================================
Task: Given (image, question, blackbox-answer), the model learns to generate:
  - Concepts: semantic visual concepts the blackbox VLM used
  - Chain-of-Thought: doctor-style first-person clinical reasoning narrative

Rewards (4-signal system — ALL via API or rule-based, zero local models):
  R1: Format       (0.10) — graduated 5-level rule-based: concept count + CoT + clinical language
  R2: Faithfulness (0.25) — LLM judge: are concepts actually visible in the image?
  R3: Causal       (0.35) — LLM judge: mean(necessity, sufficiency) — causal completeness
  R4: Quality      (0.30) — LLM judge: mean(semantic_match, clinical_reasoning) — vocab + style

  R2/R3/R4 come from ONE DeepInfra API call per completion (5 dimensions, Qwen3-VL-235B).
  No BiomedCLIP. No self-certainty. No local models whatsoever.

Stability fixes vs v6b:
  - Graduated R1 (5-level): eliminates binary threshold instability
  - G=6 (CoT outputs are 3x longer than bbox format)
  - 600 steps (CoT learning needs more passes)
  - OOM handling in generate_group
  - Jittered backoff in rubric API calls
  - Pre-clip gradient norm tracking
  - Consecutive skip counter with WandB alert
  - Tensor deletion in grpo_loss loop

Custom loop (no TRL GRPOTrainer) — required with Unsloth.

Reads:
  split_indices.json          (from 00_create_split.py)
  vqa_rad_sft_v2_train.json   (full v2 training data)
  flaviagiammarino/vqa-rad    (HF, for PIL images)

Writes:
  checkpoints/grpo_v2/step_XXXX/
  checkpoints/grpo_v2/final/
  grpo_v2_log.jsonl

Usage:
  export DEEPINFRA_API_KEY="..." HF_TOKEN="..." WANDB_API_KEY="..."
  python 02_grpo_train.py [--resume] [--smoke]
"""

import os, sys, re, json, io, gc, time, base64, math, argparse, random
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
import requests
import wandb
from PIL import Image
from datasets import load_dataset as hf_load_dataset
from transformers import get_cosine_schedule_with_warmup
from unsloth import FastVisionModel

os.environ["TORCHDYNAMO_DISABLE"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"


# ── Config ────────────────────────────────────────────────────────────────────
HF_TOKEN      = os.environ.get("HF_TOKEN", "")
DEEPINFRA_KEY = os.environ["DEEPINFRA_API_KEY"]
WANDB_KEY     = os.environ.get("WANDB_API_KEY", "")
DEEPINFRA_URL = "https://api.deepinfra.com/v1/openai/chat/completions"
RUBRIC_MODEL  = "Qwen/Qwen3-VL-235B-A22B-Instruct"

SFT_CKPT  = "checkpoints/sft_v1/final"
SFT_JSON  = "vqa_rad_sft_v3_train.json"
SPLIT_JSON = "split_indices.json"
OUT_DIR   = Path("checkpoints/grpo_v2")
LOG_PATH  = Path("grpo_v2_log.jsonl")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Hyperparameters ───────────────────────────────────────────────────────────
G                    = 8       # A100 80GB handles 8 completions; better LOO baseline (7 LOO samples)
TOTAL_STEPS          = 600     # More steps: CoT learning harder than bbox
LR                   = 1e-6
WARMUP_RATIO         = 0.08    # 8% of optimizer steps (= 6 out of 75 optimizer updates)
KL_COEF              = 0.02    # Lower: less constraint, policy can explore more freely
TEMPERATURE          = 0.92    # Higher: more diverse CoTs → larger advantage spread
REPETITION_PENALTY   = 1.1
MAX_NEW_TOKENS       = 512     # Concept list (~30 tok) + CoT (~150 tok) + headroom
BATCH_SIZE           = 1
GRAD_ACCUM           = 8       # 48 effective completions per update
LOG_EVERY            = 5
SAVE_EVERY           = 100
EVAL_EVERY           = 100
EVAL_SAMPLES         = 10
MAX_CONSEC_SKIP      = 15
DEEPINFRA_MAX_RETRIES = 5
IMAGE_MAX_SIDE       = 448

# Reward weights (sum = 1.0)
# R1: Format       — rule-based (no API)
# R2: Faithfulness — faithfulness / 10  from rubric API
# R3: Causal       — mean(necessity, sufficiency) / 10  from rubric API
# R4: Quality      — mean(concept_coverage, clinical_reasoning_quality) / 10  from rubric API
# R2/R3/R4 all come from ONE API call (5 dimensions returned in one JSON).
W_FORMAT      = 0.10
W_FAITHFULNESS = 0.25
W_CAUSAL      = 0.35
W_QUALITY     = 0.30

# Stability thresholds
DAPO_RUBRIC_MIN_STD = 0.01   # Below GDPO_MIN_STD=0.02 so DAPO only fires when R3 is truly constant
ADVANTAGE_CLIP      = 5.0
GDPO_MIN_STD        = 0.02

def log(msg):
    print(f"[grpo_v2] {msg}", flush=True)


# ═══════════════════════════════════════════════════════════════
# IMAGE UTILS
# ═══════════════════════════════════════════════════════════════

def resize_image(img: Image.Image, max_side: int = IMAGE_MAX_SIDE) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    scale = max_side / max(w, h)
    return img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)


def image_to_b64(img: Image.Image, quality: int = 85) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


# ═══════════════════════════════════════════════════════════════
# OUTPUT PARSING
# ═══════════════════════════════════════════════════════════════

def parse_output(text: str) -> Tuple[List[str], str]:
    """Parse model output into (concepts_list, cot_text)."""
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


# ═══════════════════════════════════════════════════════════════
# R1: FORMAT REWARD (graduated 5-level — fixes v6b instability)
# ═══════════════════════════════════════════════════════════════

def r1_format(concepts: List[str], cot: str) -> float:
    """
    5-level graduated reward. Key fix: any output with ≥3 concepts gets ≥0.1
    so gradient signal flows from the very first step, preventing v6b oscillation.
    """
    n       = len(concepts)
    n_words = len(cot.split()) if cot else 0

    has_observation = bool(re.search(
        r"\bI (observe|see|note|identify|notice)\b", cot, re.IGNORECASE
    ))
    has_causal = bool(re.search(
        r"\b(indicates|characteristic of|consistent with|suggests|therefore|thus|"
        r"leading to|results in|providing evidence)\b",
        cot, re.IGNORECASE
    ))
    has_synthesis = bool(re.search(
        r"\b(integrating|combining|considering|together|collectively|overall)\b",
        cot, re.IGNORECASE
    ))

    # Full doctor-style CoT
    if n >= 5 and n_words >= 30 and has_observation and has_causal and has_synthesis:
        return 1.0
    # Good CoT with causal language
    if n >= 5 and n_words >= 20 and has_causal:
        return 0.75
    # Decent CoT with some reasoning
    if n >= 4 and n_words >= 10:
        return 0.5
    # Minimal: concepts + short CoT
    if n >= 3 and n_words >= 5:
        return 0.25
    # Concepts present but minimal CoT
    if n >= 3:
        return 0.1
    return 0.0


# ═══════════════════════════════════════════════════════════════
# API RUBRIC — Qwen3-VL-235B via DeepInfra (5 dimensions, one call)
# Dimension mapping:
#   faithfulness           → R2 (weight 0.25)
#   necessity + sufficiency → R3 (weight 0.35, mean of two)
#   concept_coverage + clinical_reasoning_quality → R4 (weight 0.30, mean of two)
# ═══════════════════════════════════════════════════════════════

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


def _single_rubric_call(
    img_b64: str, question: str, answer: str, concepts_str: str, cot: str
) -> Tuple[float, float, float, Dict[str, float]]:
    """
    One API call returns 5 scores → maps to 3 reward signals:
      r2 = faithfulness / 10
      r3 = mean(necessity, sufficiency) / 10
      r4 = mean(concept_coverage, clinical_reasoning_quality) / 10
    Returns (r2, r3, r4, sub_scores_dict_normalized).
    """
    prompt = RUBRIC_PROMPT.format(
        question=question, answer=answer, concepts=concepts_str, cot=cot
    )
    payload = {
        "model": RUBRIC_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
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
    for attempt in range(DEEPINFRA_MAX_RETRIES):
        try:
            resp = requests.post(DEEPINFRA_URL, headers=headers, json=payload, timeout=60)
            if resp.status_code == 429:
                wait = (2 ** attempt) * 2 + random.uniform(0, 1.5)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"]["content"].strip()
            m = re.search(r"\{[^}]+\}", raw, re.DOTALL)
            if not m:
                return 0.0, 0.0, 0.0, {}
            scores = json.loads(m.group(0))
            faith  = float(scores.get("faithfulness",              0)) / 10.0
            neces  = float(scores.get("necessity",                  0)) / 10.0
            suffi  = float(scores.get("sufficiency",                0)) / 10.0
            cover  = float(scores.get("concept_coverage",           0)) / 10.0
            clin   = float(scores.get("clinical_reasoning_quality", 0)) / 10.0
            r2 = faith
            r3 = (neces + suffi) / 2.0
            r4 = (cover + clin)  / 2.0
            sub = {
                "faithfulness":              faith,
                "necessity":                 neces,
                "sufficiency":               suffi,
                "concept_coverage":          cover,
                "clinical_reasoning_quality":clin,
            }
            return r2, r3, r4, sub
        except Exception:
            time.sleep((2 ** attempt) + random.uniform(0, 0.5))
    return 0.0, 0.0, 0.0, {}


def rubric_batch(
    img_b64: str, question: str, answer: str,
    parsed: List[Tuple[List[str], str]],
    r1_scores: List[float],
) -> Tuple[List[float], List[float], List[float], List[Dict[str, float]]]:
    """
    Fire G rubric calls in parallel. Gate: r1 >= 0.1.
    Returns (r2_scores, r3_scores, r4_scores, sub_scores_list).
    """
    r2_results  = [0.0] * len(parsed)
    r3_results  = [0.0] * len(parsed)
    r4_results  = [0.0] * len(parsed)
    sub_results = [{}]  * len(parsed)

    futures = {}
    with ThreadPoolExecutor(max_workers=G) as ex:
        for i, (concepts, cot) in enumerate(parsed):
            if r1_scores[i] < 0.1 or not concepts:
                continue
            fut = ex.submit(
                _single_rubric_call, img_b64, question, answer,
                ", ".join(concepts), cot
            )
            futures[fut] = i

        for fut in as_completed(futures):
            i = futures[fut]
            try:
                r2, r3, r4, sub = fut.result()
                r2_results[i]  = r2
                r3_results[i]  = r3
                r4_results[i]  = r4
                sub_results[i] = sub
            except Exception:
                pass

    return r2_results, r3_results, r4_results, sub_results


# ═══════════════════════════════════════════════════════════════
# GDPO NORMALIZATION
# ═══════════════════════════════════════════════════════════════

def gdpo_normalize(rewards: List[float]) -> List[float]:
    r   = np.array(rewards, dtype=np.float32)
    mu  = r.mean()
    std = r.std()
    if std < GDPO_MIN_STD:
        return (r - mu).tolist()
    return ((r - mu) / std).tolist()


# ═══════════════════════════════════════════════════════════════
# DR-GRPO ADVANTAGE (leave-one-out baseline)
# ═══════════════════════════════════════════════════════════════

def dr_grpo_advantage(rewards: List[float]) -> List[float]:
    r   = np.array(rewards, dtype=np.float32)
    n   = len(r)
    loo = [(r.sum() - r[i]) / max(n - 1, 1) for i in range(n)]
    adv = r - np.array(loo)
    std = adv.std()
    if std < 1e-8:
        return [0.0] * n
    adv = adv / std
    adv = np.clip(adv, -ADVANTAGE_CLIP, ADVANTAGE_CLIP)
    return adv.tolist()


# ═══════════════════════════════════════════════════════════════
# GENERATION
# ═══════════════════════════════════════════════════════════════

@torch.no_grad()
def generate_group(
    model, processor, img: Image.Image,
    prompt_text: str, eos_id: int, device: str,
    g_override: Optional[int] = None,
    greedy: bool = False,
) -> Tuple[List[str], List[int]]:
    n = g_override if g_override is not None else G
    img_r = resize_image(img)
    messages = [{"role": "user", "content": [
        {"type": "image", "image": img_r},
        {"type": "text",  "text":  prompt_text},
    ]}]
    prompt_str = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[prompt_str], images=[img_r], return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    prompt_len = inputs["input_ids"].shape[1]

    model.eval()
    try:
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=not greedy,
            temperature=TEMPERATURE if not greedy else 1.0,
            repetition_penalty=REPETITION_PENALTY,
            eos_token_id=eos_id,
            pad_token_id=eos_id,
            num_return_sequences=n,
        )
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            torch.cuda.empty_cache()
            gc.collect()
            log("WARNING: OOM in generate_group — skipping step")
            return [], []
        raise
    finally:
        model.train()

    texts, lengths = [], []
    for seq in out:
        ids = seq[prompt_len:]
        eos_pos = (ids == eos_id).nonzero(as_tuple=True)[0]
        if len(eos_pos):
            ids = ids[:eos_pos[0].item()]
        texts.append(processor.decode(ids, skip_special_tokens=True))
        lengths.append(len(ids))

    return texts, lengths


# ═══════════════════════════════════════════════════════════════
# GRPO LOSS (custom loop — no TRL)
# ═══════════════════════════════════════════════════════════════

def grpo_loss(
    model, ref_model, processor,
    img: Image.Image, prompt_text: str,
    completions: List[str], advantages: np.ndarray,
    eos_id: int, device: str, ref_device: str = "cuda:0",
    grad_accum: int = 1,
) -> Optional[Tuple[float, float]]:
    adv_t = torch.tensor(advantages, dtype=torch.float32, device=device)

    if adv_t.abs().max().item() < 1e-6:
        return None

    img_r = resize_image(img)
    messages = [{"role": "user", "content": [
        {"type": "image", "image": img_r},
        {"type": "text",  "text":  prompt_text},
    ]}]
    prompt_str = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    prompt_enc = processor(text=[prompt_str], images=[img_r], return_tensors="pt")
    prompt_len = prompt_enc["input_ids"].shape[1]
    del prompt_enc

    total_loss = 0.0
    total_kl   = 0.0
    G_val = len(completions)

    for i, comp_text in enumerate(completions):
        full_str = prompt_str + comp_text
        enc = processor(text=[full_str], images=[img_r], return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        comp_ids = enc["input_ids"][0, prompt_len:].clone()  # clone so enc can be freed

        if len(comp_ids) == 0:
            del enc, comp_ids
            continue

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**enc).logits
        comp_logits = logits[0, prompt_len - 1:-1, :].float()
        lp      = F.log_softmax(comp_logits, dim=-1)
        tok_lp  = lp[torch.arange(len(comp_ids)), comp_ids]
        policy_lp = tok_lp.sum()
        del logits, comp_logits, lp, tok_lp

        enc_ref = {k: v.to(ref_device) for k, v in enc.items()} if ref_device != device else enc
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ref_logits = ref_model(**enc_ref).logits.to(device)
        if ref_device != device:
            del enc_ref
        ref_comp_logits = ref_logits[0, prompt_len - 1:-1, :].float()
        ref_lp      = F.log_softmax(ref_comp_logits, dim=-1)
        ref_tok_lp  = ref_lp[torch.arange(len(comp_ids)), comp_ids]
        ref_lp_sum  = ref_tok_lp.sum()
        del ref_logits, ref_comp_logits, ref_lp, ref_tok_lp
        del enc, comp_ids

        kl_i = policy_lp.detach() - ref_lp_sum
        loss_i = -(adv_t[i] * policy_lp) / G_val + KL_COEF * (kl_i / G_val)
        
        (loss_i / grad_accum).backward()

        total_loss += float(loss_i.item())
        total_kl   += float(kl_i.item()) / G_val
        
        del policy_lp, ref_lp_sum, kl_i, loss_i

    return total_loss, total_kl


# ═══════════════════════════════════════════════════════════════
# EVAL LOOP (R1 only — no API calls, no local models)
# ═══════════════════════════════════════════════════════════════

def run_eval(model, processor, eval_data, idx_to_image, eos_id, device, step):
    format_rates, cot_words_list = [], []

    for row in eval_data:
        sid = row["source_id"]
        orig_idx = int(sid.split("_")[-1])
        img = idx_to_image.get(orig_idx)
        if img is None:
            continue

        prompt_text = row["messages"][0]["content"][1]["text"]

        try:
            texts, _ = generate_group(model, processor, img, prompt_text,
                                       eos_id, device, g_override=1, greedy=True)
        except Exception as e:
            log(f"  eval generate failed: {e}")
            continue

        if not texts:
            continue

        concepts, cot = parse_output(texts[0])
        r1 = r1_format(concepts, cot)
        format_rates.append(r1)
        cot_words_list.append(len(cot.split()) if cot else 0)

    metrics = {
        "eval/format_rate":    float(np.mean(format_rates))   if format_rates   else 0.0,
        "eval/cot_words_mean": float(np.mean(cot_words_list)) if cot_words_list else 0.0,
    }
    wandb.log(metrics, step=step)
    log(f"  EVAL step={step}: format={metrics['eval/format_rate']:.3f} "
        f"cot_words={metrics['eval/cot_words_mean']:.1f}")
    return metrics


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke",  action="store_true", help="3 steps, G=2, no saves")
    args = parser.parse_args()

    global G, TOTAL_STEPS, SAVE_EVERY
    if args.smoke:
        G = 2; TOTAL_STEPS = 3; SAVE_EVERY = 9999
        log("=== SMOKE MODE: 3 steps, G=2 ===")

    # ── WandB ──────────────────────────────────────────────────────────────
    if WANDB_KEY:
        wandb.login(key=WANDB_KEY)
    wandb.init(
        project="medxai-grpo-v2",
        name="grpo_v2_cot_235b",
        resume="allow" if args.resume else "never",
        mode="disabled" if args.smoke else "online",
        config={
            "G": G, "lr": LR, "kl_coef": KL_COEF,
            "temperature": TEMPERATURE, "max_new_tokens": MAX_NEW_TOKENS,
            "total_steps": TOTAL_STEPS, "grad_accum": GRAD_ACCUM,
            "w_format": W_FORMAT, "w_faithfulness": W_FAITHFULNESS,
            "w_causal": W_CAUSAL, "w_quality": W_QUALITY,
            "rubric_model": RUBRIC_MODEL, "warmup_ratio": WARMUP_RATIO,
            "dapo_min_std": DAPO_RUBRIC_MIN_STD, "advantage_clip": ADVANTAGE_CLIP,
            "eval_every": EVAL_EVERY, "eval_samples": EVAL_SAMPLES,
            "task": "blackbox_vlm_xai", "sft_json": SFT_JSON,
        },
    )

    device = "cuda"

    # ── Policy model + frozen reference ────────────────────────────────────
    log("[1/4] Loading policy model...")
    model, processor = FastVisionModel.from_pretrained(
        SFT_CKPT, load_in_4bit=True, dtype=torch.bfloat16,
        use_gradient_checkpointing="unsloth",
        token=HF_TOKEN or None,
    )
    _tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    eos_id = _tok.eos_token_id
    log(f"  EOS token id = {eos_id}")

    # Clear default max_length from Qwen's generation config to avoid the
    # "max_new_tokens and max_length both set" warning — max_new_tokens takes precedence.
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.max_length = None

    log("  Loading frozen reference model...")
    # Put reference on GPU 1 if available — frees GPU 0 for larger activation buffers
    ref_device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    ref_model, _ = FastVisionModel.from_pretrained(
        SFT_CKPT, load_in_4bit=True, dtype=torch.bfloat16,
        token=HF_TOKEN or None,
    )
    if ref_device != device:
        ref_model = ref_model.to(ref_device)
    if hasattr(ref_model, "generation_config") and ref_model.generation_config is not None:
        ref_model.generation_config.max_length = None
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    log(f"  Reference model on {ref_device}")

    trainable = total = 0
    for name, param in model.named_parameters():
        total += param.numel()
        if "lora" in name.lower():
            param.requires_grad_(True)
            trainable += param.numel()
        else:
            param.requires_grad_(False)
    log(f"  Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    # ── Data ───────────────────────────────────────────────────────────────
    log("[2/4] Loading data...")
    with open(SFT_JSON) as f:
        all_data = json.load(f)
    with open(SPLIT_JSON) as f:
        split = json.load(f)

    grpo_indices = set(split["grpo"])
    grpo_data    = []
    for item in all_data:
        orig_idx = int(item["source_id"].split("_")[-1])
        if orig_idx in grpo_indices:
            grpo_data.append(item)

    vqa_rad = hf_load_dataset("flaviagiammarino/vqa-rad", split="train",
                               token=HF_TOKEN or None)
    idx_to_image = {i: vqa_rad[i]["image"].convert("RGB") for i in range(len(vqa_rad))}

    # Reserve last EVAL_SAMPLES for periodic eval (R1 only, no API calls)
    eval_data  = grpo_data[-EVAL_SAMPLES:]
    grpo_data  = grpo_data[:-EVAL_SAMPLES]
    log(f"  GRPO train: {len(grpo_data)} | Eval: {len(eval_data)} | Images: {len(idx_to_image)}")

    # ── Optimizer + scheduler ──────────────────────────────────────────────
    log("[3/4] Setting up optimizer...")
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR, weight_decay=0.01,
    )
    # Scheduler steps by OPTIMIZER updates, not by training steps.
    # With GRAD_ACCUM=8 and TOTAL_STEPS=600, there are 75 optimizer updates.
    # Warmup covers 8% of optimizer updates = 6 updates (~48 training steps).
    total_optimizer_steps  = max(1, TOTAL_STEPS // GRAD_ACCUM)   # 75
    warmup_optimizer_steps = max(1, int(WARMUP_RATIO * total_optimizer_steps))  # 6
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_optimizer_steps,
        num_training_steps=total_optimizer_steps,
    )
    log(f"  Scheduler: {warmup_optimizer_steps} warmup + {total_optimizer_steps - warmup_optimizer_steps} cosine optimizer steps")

    # ── Resume ─────────────────────────────────────────────────────────────
    step = ds_idx = 0
    ckpt_file = OUT_DIR / "state.json"
    if args.resume and ckpt_file.exists():
        state  = json.loads(ckpt_file.read_text())
        step   = state["step"]
        ds_idx = state["ds_idx"]
        log(f"Resuming from step {step}")

    # Metric buffers
    buf = {k: deque(maxlen=50) for k in [
        "loss", "kl", "r1", "r2", "r3", "r4", "combined",
        "grad_norm", "pre_clip_norm", "dapo_filtered", "step_time",
    ]}
    r3_sub_buf = deque(maxlen=50)  # Per-step Dict[str, float] of rubric sub-scores

    grad_accum_count = 0
    pre_clip_norm    = 0.0
    grad_norm        = 0.0
    consec_skip      = 0
    optimizer.zero_grad()

    log(f"Starting GRPO from step {step} (G={G}, LR={LR}, KL={KL_COEF}, steps={TOTAL_STEPS})")

    while step < TOTAL_STEPS:
        step_start = time.time()
        row = grpo_data[ds_idx % len(grpo_data)]
        ds_idx += 1

        sid = row["source_id"]
        orig_idx = int(sid.split("_")[-1])
        img = idx_to_image.get(orig_idx)
        if img is None:
            continue

        msgs = row["messages"]
        user_text = msgs[0]["content"][1]["text"]
        q_match = re.search(r'Question:\s*"(.+?)"', user_text)
        a_match = re.search(r'answered:\s*"(.+?)"', user_text)
        question = q_match.group(1) if q_match else ""
        answer   = a_match.group(1) if a_match else ""

        prompt_text = user_text

        # ── Generate G completions ──────────────────────────────────────────
        completions, lengths = generate_group(
            model, processor, img, prompt_text, eos_id, device
        )

        if not completions:
            consec_skip += 1
            if consec_skip >= MAX_CONSEC_SKIP:
                log(f"ALERT: {consec_skip} consecutive skipped steps (OOM/empty)")
                if not args.smoke:
                    wandb.alert(title="Training Stall",
                                text=f"{consec_skip} consecutive skips (OOM or empty)")
            buf["dapo_filtered"].append(1)
            step += 1
            continue

        # ── Parse all completions ───────────────────────────────────────────
        parsed = [parse_output(c) for c in completions]  # [(concepts, cot), ...]

        # ── R1: Format (graduated, rule-based) ─────────────────────────────
        r1_raw = [r1_format(concepts, cot) for concepts, cot in parsed]

        # Truncation guard: zero reward if output hit max token limit
        for i, L in enumerate(lengths):
            if L >= MAX_NEW_TOKENS - 2:
                r1_raw[i] = 0.0

        # ── R2/R3/R4: Single API call per completion (5 dim → 3 rewards) ───
        img_b64 = image_to_b64(img)
        r2_raw, r3_raw, r4_raw, rubric_subs = rubric_batch(
            img_b64, question, answer, parsed, r1_raw
        )

        # ── DAPO filter: skip step if ALL rubric signals are constant ───────
        combined_for_dapo = [
            W_FAITHFULNESS * r2_raw[i] + W_CAUSAL * r3_raw[i] + W_QUALITY * r4_raw[i]
            for i in range(G)
        ]
        if float(np.std(combined_for_dapo)) < DAPO_RUBRIC_MIN_STD and not args.smoke:
            buf["dapo_filtered"].append(1)
            consec_skip += 1
            if consec_skip >= MAX_CONSEC_SKIP:
                log(f"ALERT: {consec_skip} consecutive DAPO-filtered steps")
                if not args.smoke:
                    wandb.alert(title="Training Stall",
                                text=f"{consec_skip} consecutive DAPO-filtered steps")
            wandb.log({"train/dapo_filtered": 1, "train/step": step})
            step += 1
            continue
        buf["dapo_filtered"].append(0)

        # Track rubric sub-scores for this step
        step_sub = {}
        for key in ["faithfulness", "necessity", "sufficiency",
                    "concept_coverage", "clinical_reasoning_quality"]:
            vals = [s.get(key, 0.0) for s in rubric_subs if s]
            step_sub[key] = float(np.mean(vals)) if vals else 0.0
        r3_sub_buf.append(step_sub)

        # ── GDPO: normalize each reward independently ───────────────────────
        adv_r1 = gdpo_normalize(r1_raw)
        adv_r2 = gdpo_normalize(r2_raw)
        adv_r3 = gdpo_normalize(r3_raw)
        adv_r4 = gdpo_normalize(r4_raw)

        combined = [
            W_FORMAT       * adv_r1[i] +
            W_FAITHFULNESS * adv_r2[i] +
            W_CAUSAL       * adv_r3[i] +
            W_QUALITY      * adv_r4[i]
            for i in range(G)
        ]
        combined_arr = np.array(combined, dtype=np.float32)

        # ── DR-GRPO advantages ──────────────────────────────────────────────
        adv_arr = np.array(dr_grpo_advantage(combined_arr.tolist()))

        # ── GRPO loss ───────────────────────────────────────────────────────
        result = grpo_loss(
            model, ref_model, processor,
            img, prompt_text, completions, adv_arr,
            eos_id, device, ref_device, GRAD_ACCUM,
        )
        if result is None:
            consec_skip += 1
            step += 1
            continue

        loss_val, kl_val = result
        grad_accum_count += 1

        if grad_accum_count >= GRAD_ACCUM:
            # Pre-clip norm (post-clip is always ≤ 1.0 — not informative)
            grads = [p.grad.detach().norm() for p in model.parameters()
                     if p.requires_grad and p.grad is not None]
            pre_clip_norm = float(torch.stack(grads).norm().item()) if grads else 0.0

            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            ))
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            grad_accum_count = 0
            consec_skip = 0  # Reset consecutive skip counter on successful update
            buf["grad_norm"].append(grad_norm)
            buf["pre_clip_norm"].append(pre_clip_norm)

        buf["loss"].append(loss_val)
        buf["kl"].append(kl_val)
        buf["r1"].append(float(np.mean(r1_raw)))
        buf["r2"].append(float(np.mean(r2_raw)))
        buf["r3"].append(float(np.mean(r3_raw)))
        buf["r4"].append(float(np.mean(r4_raw)))
        buf["combined"].append(float(np.mean(combined_arr)))
        buf["step_time"].append(time.time() - step_start)

        def _m(k): return float(np.mean(buf[k])) if buf[k] else 0.0

        def _sub_m(key):
            vals = [d.get(key, 0.0) for d in r3_sub_buf]
            return float(np.mean(vals)) if vals else 0.0

        if step % LOG_EVERY == 0:
            log_dict = {
                # Training core
                "train/step":             step,
                "train/loss":             _m("loss"),
                "train/kl_mean":          _m("kl"),
                "train/grad_norm_post":   _m("grad_norm"),
                "train/grad_norm_pre":    _m("pre_clip_norm"),
                "train/lr":               scheduler.get_last_lr()[0],
                "train/step_time_s":      _m("step_time"),
                "train/consec_skip":      consec_skip,
                "train/dapo_filter_rate": _m("dapo_filtered"),
                # Per-reward means + std
                "rewards/r1_format_mean":       _m("r1"),
                "rewards/r1_format_std":        float(np.std(r1_raw)),
                "rewards/r2_faithfulness_mean": _m("r2"),
                "rewards/r2_faithfulness_std":  float(np.std(r2_raw)),
                "rewards/r3_causal_mean":       _m("r3"),
                "rewards/r3_causal_std":        float(np.std(r3_raw)),
                "rewards/r4_quality_mean":      _m("r4"),
                "rewards/r4_quality_std":       float(np.std(r4_raw)),
                "rewards/combined_mean":        _m("combined"),
                # Rubric sub-scores (smoothed over window — 5 dimensions)
                "rubric/faithfulness":              _sub_m("faithfulness"),
                "rubric/necessity":                 _sub_m("necessity"),
                "rubric/sufficiency":               _sub_m("sufficiency"),
                "rubric/concept_coverage":          _sub_m("concept_coverage"),
                "rubric/clinical_reasoning_quality":_sub_m("clinical_reasoning_quality"),
                # Convergence
                "convergence/advantage_mean":     float(np.mean(adv_arr)),
                "convergence/advantage_std":      float(np.std(adv_arr)),
                "convergence/adv_pct_clipped":    float(np.mean(np.abs(adv_arr) >= ADVANTAGE_CLIP - 0.01)),
                # Quality metrics
                "quality/format_rate":      float(np.mean([r > 0    for r in r1_raw])),
                "quality/full_format_rate": float(np.mean([r >= 1.0 for r in r1_raw])),
                "quality/n_concepts_mean":  float(np.mean([len(c) for c, _ in parsed])),
                "quality/n_concepts_min":   float(np.min ([len(c) for c, _ in parsed])),
                "quality/cot_words_mean":   float(np.mean([len(ct.split()) for _, ct in parsed])),
                "quality/cot_causal_rate":  float(np.mean([
                    bool(re.search(r"\b(because|therefore|indicates|consistent with)\b", ct, re.I))
                    for _, ct in parsed
                ])),
                # System
                "system/gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
            }
            wandb.log(log_dict, step=step)
            log(
                f"step={step:4d} loss={_m('loss'):.4f} "
                f"r1(fmt)={_m('r1'):.3f} r2(faith)={_m('r2'):.3f} "
                f"r3(causal)={_m('r3'):.3f} r4(qual)={_m('r4'):.3f} "
                f"kl={_m('kl'):.4f} gnorm={_m('grad_norm'):.2f} "
                f"cot_words={float(np.mean([len(ct.split()) for _, ct in parsed])):.0f}"
            )

            with open(LOG_PATH, "a") as f:
                f.write(json.dumps({"step": step, **{k.split("/")[-1]: v
                                    for k, v in log_dict.items()}}) + "\n")

        # ── Periodic eval ───────────────────────────────────────────────────
        if step % EVAL_EVERY == 0 and step > 0 and not args.smoke:
            run_eval(model, processor, eval_data, idx_to_image, eos_id, device, step)

        # ── Save checkpoint ─────────────────────────────────────────────────
        if step % SAVE_EVERY == 0 and step > 0 and not args.smoke:
            ckpt_dir = OUT_DIR / f"step_{step:04d}"
            ckpt_dir.mkdir(exist_ok=True)
            model.save_pretrained(str(ckpt_dir))
            processor.save_pretrained(str(ckpt_dir))
            ckpt_file.write_text(json.dumps({"step": step + 1, "ds_idx": ds_idx}))
            log(f"Saved → {ckpt_dir}")

        step += 1
        gc.collect()
        torch.cuda.empty_cache()

    if not args.smoke:
        final_dir = OUT_DIR / "final"
        final_dir.mkdir(exist_ok=True)
        model.save_pretrained(str(final_dir))
        processor.save_pretrained(str(final_dir))
        log(f"Training complete. Final model → {final_dir}")

    wandb.finish()
    log("Done.")


if __name__ == "__main__":
    main()
