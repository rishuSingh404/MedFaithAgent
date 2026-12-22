"""
generate_sft_v3.py — Generate RadLex-Constrained SFT Dataset (v3)
==================================================================
Same structure as generate_sft_v2.py but concepts are constrained to the
RadLex vocabulary (~160 terms) defined in radlex_vocab.py.

Key changes from v2:
  - Teacher prompt includes full RadLex vocab block → model picks from it
  - SFT prompt includes same vocab block → student learns the constrained space
  - parse_concepts_v3(): snaps each concept to the nearest RadLex term
    (case-insensitive exact match, then partial match fallback)
  - Quality gate: ≥3 RadLex-matched concepts + ≥15 CoT words

Outputs:
  vqa_rad_sft_v3_train.json  (1793 samples, train split)
  vqa_rad_sft_v3_test.json   (451 samples, test split)

Usage:
    export DEEPINFRA_API_KEY="..."
    python generate_sft_v3.py --split train --output vqa_rad_sft_v3_train.json
    python generate_sft_v3.py --split test  --output vqa_rad_sft_v3_test.json
"""

import os
import io
import re
import json
import base64
import argparse
import time
import random
import logging
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm
from PIL import Image
from datasets import load_dataset

from radlex_vocab import RADLEX_VOCAB_BLOCK, RADLEX_SET, RADLEX_ALL

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

DEEPINFRA_API_URL = "https://api.deepinfra.com/v1/openai/chat/completions"
TEACHER_MODEL     = "Qwen/Qwen3-VL-235B-A22B-Instruct"
MAX_WORKERS       = 32

# ── Teacher prompt: RadLex-constrained clinical reasoning ─────────────────────
TEACHER_PROMPT = """You are a senior radiologist explaining how a medical AI model arrived at its answer. Write exactly as you would naturally think aloud while reading this scan.

The AI model was shown this image, asked "{question}", and answered "{answer}".

Identify 4-6 key visual findings visible in this specific image that this model most plausibly used. Then write a first-person clinical reasoning narrative explaining the reasoning chain.

IMPORTANT: You MUST select concepts ONLY from the approved RadLex vocabulary below. Use the exact term as listed — do not paraphrase, abbreviate, or invent new terms. Choose the 4-6 most relevant terms for this specific image.

APPROVED RADLEX VOCABULARY:
{vocab_block}

Requirements:
- Each concept must come from the vocabulary above, spelled exactly as listed
- Use first-person narrative: "I observe...", "I note...", "I see...", "I identify..."
- Interpret each finding clinically: "this indicates...", "characteristic of...", "consistent with..."
- Build toward the answer causally: show why the findings together are necessary and sufficient
- Be faithful to the image — even if the answer might be wrong, show the plausible reasoning
- Write 3-5 sentences — detailed enough for a clinician to follow the logic

OUTPUT FORMAT (strictly — no extra text, no bold, no numbering, no markdown):
Concepts: Term1, Term2, Term3, Term4, Term5

Chain-of-Thought: I observe [finding 1] in [region], characterized by [visual description] — this is [clinical interpretation 1]. I also note [finding 2] which appears [description], indicating [interpretation 2]. [Finding 3] is visible, showing [description], consistent with [interpretation 3]. Integrating these observations, [concepts] together provide sufficient and necessary evidence to conclude that [answer], as each feature contributes causally to this interpretation."""

# ── Student SFT prompt (used during model training) ────────────────────────────
SFT_PROMPT = """You are explaining the visual reasoning of a medical AI model — as a senior radiologist would think through the case.

The model was shown this medical image and asked:
Question: "{question}"
The model answered: "{answer}"

Identify 4-6 visual concepts this model likely used, then write a first-person clinical reasoning chain in the style of a radiologist narrating their thought process.

IMPORTANT: Select concepts ONLY from the approved RadLex vocabulary below. Use exact terms as listed.

APPROVED RADLEX VOCABULARY:
{vocab_block}

Format your response EXACTLY as:
Concepts: Term1, Term2, Term3, Term4, Term5

Chain-of-Thought: I observe [finding] in [region] — [visual description]. This indicates [clinical meaning]. I also note [finding 2]... Integrating these findings, [concepts] together provide sufficient evidence for [answer] because [causal explanation]."""


def image_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def call_teacher(api_key: str, img_b64: str, prompt: str, max_retries: int = 5) -> str:
    import requests
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    payload = {
        "model": TEACHER_MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                {"type": "text", "text": prompt},
            ],
        }],
        "temperature": 0.3,
        "max_tokens": 600,
    }
    for attempt in range(max_retries):
        try:
            resp = requests.post(DEEPINFRA_API_URL, headers=headers, json=payload, timeout=120)
            if resp.status_code == 429:
                wait = (2 ** attempt) * 3 + random.uniform(0, 2)
                logger.warning(f"429 rate limit — waiting {wait:.1f}s (attempt {attempt+1})")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep((2 ** attempt) * 2 + random.uniform(0, 1))
            else:
                raise e
    raise RuntimeError("Max retries exceeded")


def parse_concepts_v3(text: str) -> list:
    """
    Parse concepts from 'Concepts: ...' line, then validate each against RadLex.
    Matching strategy:
      1. Exact match (case-insensitive) → use as-is
      2. Partial match: generated term is a substring of a RadLex term or vice versa → use RadLex term
      3. No match → discard
    Returns list of exact RadLex preferred terms (up to 8).
    """
    m = re.search(r"Concepts\s*:(.*?)(?:Chain-of-Thought|$)", text, re.DOTALL | re.IGNORECASE)
    if not m:
        return []
    raw = m.group(1).strip()
    items = [c.strip() for c in (raw.split(",") if "," in raw else raw.split("\n"))]
    cleaned = []
    for item in items:
        item = re.sub(r"^\d+[\.\)]\s*|^\*+\s*|^\-\s*|^\•\s*", "", item).strip()
        item = re.sub(r"\s+", " ", item).strip()
        if len(item) < 2:
            continue
        cleaned.append(item)

    matched = []
    seen = set()
    for cand in cleaned:
        cand_low = cand.lower()

        # Exact match
        if cand_low in RADLEX_SET:
            canonical = next(t for t in RADLEX_ALL if t.lower() == cand_low)
            if canonical not in seen:
                seen.add(canonical)
                matched.append(canonical)
            continue

        # Partial match: RadLex term contains candidate or candidate contains RadLex term
        best = None
        best_len = 0
        for radlex_term in RADLEX_ALL:
            rl_low = radlex_term.lower()
            if cand_low in rl_low or rl_low in cand_low:
                # Prefer the longer (more specific) match
                if len(radlex_term) > best_len:
                    best = radlex_term
                    best_len = len(radlex_term)
        if best and best not in seen:
            seen.add(best)
            matched.append(best)

    return matched[:8]


def parse_cot(text: str) -> str:
    m = re.search(r"Chain-of-Thought\s*:(.*?)$", text, re.DOTALL | re.IGNORECASE)
    if not m:
        return ""
    return m.group(1).strip()


def quality_ok(concepts: list, cot: str) -> bool:
    return len(concepts) >= 3 and len(cot.split()) >= 15


def process_sample(api_key, i, sample, prefix, split_name, max_retries_per_sample):
    """Process one sample — runs in a worker thread."""
    sid = f"{prefix}_{i}"
    q   = sample["question"]
    a   = str(sample["answer"])
    img = sample["image"]

    try:
        img_b64        = image_to_base64(img)
        teacher_prompt = TEACHER_PROMPT.format(question=q, answer=a, vocab_block=RADLEX_VOCAB_BLOCK)
        sft_prompt     = SFT_PROMPT.format(question=q, answer=a, vocab_block=RADLEX_VOCAB_BLOCK)

        concepts, cot = [], ""
        for attempt in range(max_retries_per_sample + 1):
            raw      = call_teacher(api_key, img_b64, teacher_prompt)
            concepts = parse_concepts_v3(raw)
            cot      = parse_cot(raw)
            if quality_ok(concepts, cot):
                break
            logger.warning(
                f"  {sid} attempt {attempt+1}: concepts={len(concepts)} "
                f"cot_words={len(cot.split())} — retrying"
            )

        if not quality_ok(concepts, cot):
            logger.warning(
                f"Skipping {sid}: quality gate failed "
                f"(concepts={len(concepts)}, cot_words={len(cot.split())})"
            )
            return sid, None

        asst_text = f"Concepts: {', '.join(concepts)}\n\nChain-of-Thought: {cot}"
        record = {
            "source_id": sid,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": f"vqa_rad_{split_name}/images/{i:04d}.png"},
                        {"type": "text", "text": sft_prompt},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": asst_text}],
                },
            ],
        }
        return sid, record

    except Exception as e:
        logger.error(f"Error on {sid}: {e}")
        return sid, None


def load_existing(path: str) -> list:
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        print(f"Loaded {len(data)} existing samples from {path}")
        return data
    return []


def save(data: list, path: str):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Generate v3 SFT dataset — RadLex-constrained")
    parser.add_argument("--split",                   choices=["train", "test"], required=True)
    parser.add_argument("--output",                  required=True)
    parser.add_argument("--checkpoint-every",        type=int, default=50)
    parser.add_argument("--max-retries-per-sample",  type=int, default=2)
    parser.add_argument("--workers",                 type=int, default=MAX_WORKERS,
                        help=f"Parallel API workers (default {MAX_WORKERS})")
    args = parser.parse_args()

    api_key = os.getenv("DEEPINFRA_API_KEY") or os.getenv("DEEPINFRA_KEY")
    if not api_key:
        raise RuntimeError("Set DEEPINFRA_API_KEY in environment")

    print(f"Loading VQA-RAD {args.split} split...", flush=True)
    ds         = load_dataset("flaviagiammarino/vqa-rad")
    split_data = ds[args.split]
    prefix     = f"vqa_rad_{args.split}"
    total      = len(split_data)
    print(f"  Total samples : {total}", flush=True)
    print(f"  Teacher model : {TEACHER_MODEL}", flush=True)
    print(f"  Workers       : {args.workers} parallel API calls", flush=True)
    print(f"  RadLex vocab  : {len(RADLEX_ALL)} terms", flush=True)

    # Resume from checkpoint
    ckpt_path = args.output + ".ckpt"
    data      = load_existing(ckpt_path) if os.path.exists(ckpt_path) else []
    done      = {d["source_id"] for d in data}
    print(f"  Already done  : {len(done)} | Remaining: {total - len(done)}", flush=True)

    # Thread-safe state
    _lock          = threading.Lock()
    success_count  = [len(done)]
    error_count    = [0]
    checkpoint_due = [0]

    def on_complete(sid, record):
        with _lock:
            if record is not None:
                data.append(record)
                done.add(sid)
                success_count[0] += 1
                checkpoint_due[0] += 1
                if checkpoint_due[0] >= args.checkpoint_every:
                    save(data, ckpt_path)
                    checkpoint_due[0] = 0
            else:
                error_count[0] += 1

    # Build pending list (skip already done)
    pending = [
        (i, split_data[i])
        for i in range(total)
        if f"{prefix}_{i}" not in done
    ]

    print(f"\nStarting parallel generation ({len(pending)} samples, {args.workers} workers)...", flush=True)
    start_time = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                process_sample,
                api_key, i, sample, prefix, args.split,
                args.max_retries_per_sample,
            ): i
            for i, sample in pending
        }

        with tqdm(total=len(futures), desc=f"Generating ({args.split})", unit="sample") as pbar:
            for fut in as_completed(futures):
                sid, record = fut.result()
                on_complete(sid, record)
                pbar.update(1)
                pbar.set_postfix(
                    ok=success_count[0],
                    err=error_count[0],
                    elapsed=f"{(time.time()-start_time)/60:.1f}m",
                )

    # Final save
    save(data, args.output)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    elapsed = (time.time() - start_time) / 60
    print(f"\n{'='*60}", flush=True)
    print(f"SFT v3 Dataset — split={args.split}", flush=True)
    print(f"  Teacher model : {TEACHER_MODEL}", flush=True)
    print(f"  RadLex terms  : {len(RADLEX_ALL)}", flush=True)
    print(f"  Workers       : {args.workers}", flush=True)
    print(f"  Success       : {success_count[0]} | Errors: {error_count[0]}", flush=True)
    print(f"  Time elapsed  : {elapsed:.1f} min", flush=True)
    print(f"  Output        : {args.output}", flush=True)
    print(f"  Size          : {Path(args.output).stat().st_size / 1024:.1f} KB", flush=True)
    print(f"{'='*60}", flush=True)


if __name__ == "__main__":
    main()
