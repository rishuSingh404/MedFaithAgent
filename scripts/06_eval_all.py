"""
06_eval_all.py — Unified Faithfulness Evaluation

Computes all 4 metrics for every method:
  - SR   : Semantic Recall (LLM judge — Llama-3.3-70B)
  - Suff : Sufficiency     (image perturbation for SFT/GRPO; LLM judge for baselines)
  - Nec  : Necessity / CN  (image perturbation for SFT/GRPO; LLM judge for baselines)
  - Faith: Faithfulness    (VLM judge — Llama-3.2-90B-Vision for all methods)

Usage:
  # Evaluate a baseline:
  python 06_eval_all.py --results results/baseline_cot.json --tag cot

  # Evaluate SFT/GRPO (perturbation mode — requires GPU + model path):
  python 06_eval_all.py --results results/ours_grpo.json --tag grpo \\
      --ours --model checkpoints/grpo_v2/final

  # Evaluate all at once:
  python 06_eval_all.py --all --results-dir results/ --output-dir eval_results/

Output: eval_results/eval_{tag}.json
"""

import os, sys, json, re, base64, io, argparse, time, math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional
from tqdm import tqdm
from datasets import load_dataset
from PIL import Image
import numpy as np
from openai import OpenAI

# ─── API Setup ───────────────────────────────────────────────────────────────
DEEPINFRA_KEY = os.environ.get("DEEPINFRA_API_KEY") or os.environ.get("DEEPINFRA_KEY") or ""
if not DEEPINFRA_KEY:
    print("ERROR: Set DEEPINFRA_API_KEY or DEEPINFRA_KEY env variable.")
    sys.exit(1)

client = OpenAI(api_key=DEEPINFRA_KEY, base_url="https://api.deepinfra.com/v1/openai")

TEXT_JUDGE   = "meta-llama/Llama-3.3-70B-Instruct"
VISION_JUDGE = "Qwen/Qwen3-VL-30B-A3B-Instruct"  # confirmed available on DeepInfra

# ─── Image Utilities ──────────────────────────────────────────────────────────

def encode_pil(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def parse_boxes(text: str) -> list[dict]:
    """Extract concept boxes from <concepts> block."""
    concepts = []
    block_m = re.search(r"<concepts>(.*?)</concepts>", text, re.DOTALL)
    block = block_m.group(1) if block_m else text
    pattern = r"([A-Za-z][^\[\n]+?)\s*\[([\w]+)\]\s*\[(\d+)[,\s]+(\d+)[,\s]+(\d+)[,\s]+(\d+)\]"
    for m in re.finditer(pattern, block):
        name = m.group(1).strip()
        tag  = m.group(2).strip()
        coords = [int(m.group(i)) / 1000.0 for i in range(3, 7)]  # normalise to 0-1
        concepts.append({"concept": name, "tag": tag, "box": coords})
    return concepts


# ─── LLM Judge Helpers ────────────────────────────────────────────────────────

def _call_text(prompt: str, retries: int = 3) -> dict:
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(
                model=TEXT_JUDGE,
                messages=[
                    {"role": "system", "content": "You output only valid raw JSON. No markdown."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=300, temperature=0.0, timeout=60
            )
            raw = r.choices[0].message.content.strip().replace("```json","").replace("```","").strip()
            return json.loads(raw)
        except Exception as e:
            if attempt == retries - 1:
                return {}
            time.sleep(2 ** attempt)
    return {}


def _call_vision(prompt: str, img_b64: str, retries: int = 3) -> dict:
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(
                model=VISION_JUDGE,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}}
                    ]
                }],
                max_tokens=400, temperature=0.0, timeout=90
            )
            raw = r.choices[0].message.content.strip().replace("```json","").replace("```","").strip()
            # Try JSON first
            try:
                return json.loads(raw)
            except Exception:
                # Regex fallback: extract faithfulness_score
                m = re.search(r'faithfulness_score["\s:]+([0-9.]+)', raw)
                if m:
                    score = float(m.group(1))
                    return {"faithfulness_score": min(1.0, score)}
                # Try to find any float in range 0-1
                nums = re.findall(r'\b(0\.[0-9]+|1\.0+|[01])\b', raw)
                if nums:
                    return {"faithfulness_score": float(nums[-1])}
                return {}
        except Exception as e:
            if attempt == retries - 1:
                return {}
            time.sleep(2 ** attempt)
    return {}


# ─── METRIC 1: Semantic Recall ────────────────────────────────────────────────

def compute_sr(item: dict, q2gt: dict) -> float:
    """
    Semantic Recall: |match(pred ∩ GT)| / |GT|
    Uses Llama-3.3-70B as a lenient semantic judge.
    Evaluated over the FULL model output for all methods (fair comparison).
    GT concepts loaded from rishuKumar404/vqa-rad-sft-dag-v3-test-with-delta.
    """
    question = item.get("question", "").strip().lower()
    gt_c = q2gt.get(question, "")
    if not gt_c or gt_c == "[]":
        return None  # Skip samples without GT concepts

    # Always use full output — ensures fair comparison across all methods.
    # For SFT/GRPO, the full output includes reasoning + concepts + dag + answer.
    # For baselines, this is their full CoT / ReAct / FaithAct response.
    full_out = item.get("pred_output", "").strip()[:3000]

    if not full_out:
        return 0.0

    prompt = f"""Ground Truth Concepts: {gt_c}
Model Output: {full_out}

Task: Calculate Semantic Recall using LENIENT matching.
Check whether the model output MENTIONS or IMPLIES each ground truth concept anywhere
in its output (in structured tags, reasoning text, or answer).

Rules:
1. Synonyms, related terms, and clinically adjacent terms count as matches.
2. Anatomical containment counts (e.g. "chest" matches "rib", "lung" matches "lobe").
3. Ignore missing adjectives/directions (e.g. "lung" matches "left lung").
4. When in doubt, give the match.
5. No double-counting. Each GT concept matched at most once.

Return JSON: {{"total_gt_count": int, "num_matched": int, "intersection_score": float}}"""

    res = _call_text(prompt)
    return float(res.get("intersection_score", 0.0))


# ─── METRIC 2: Sufficiency ────────────────────────────────────────────────────

def compute_suff_llm(item: dict) -> float:
    """
    Sufficiency (LLM judge) — for baselines without bounding boxes.
    Question: can the reasoning's stated findings alone justify the answer?
    """
    reasoning = item.get("reasoning", item.get("pred_output", ""))[:2000]
    answer = item.get("answer", item.get("pred_output", ""))[:200]
    question = item.get("question", "")

    if not reasoning:
        return 0.0

    prompt = f"""You are evaluating medical reasoning sufficiency.

Question: {question}
Model Reasoning: {reasoning}
Model Answer: {answer}

SUFFICIENCY: If a radiologist could ONLY see the visual findings EXPLICITLY mentioned
in this reasoning (not the full image), would those findings be sufficient to reach
the same answer?

Score:
- 1.0: The stated findings fully and unambiguously justify the answer
- 0.5: Partially sufficient — findings hint at the answer but leave gaps
- 0.0: The stated findings do NOT logically support the stated answer

Return JSON: {{"sufficiency_score": float, "reason": "one sentence"}}"""

    res = _call_text(prompt)
    return float(res.get("sufficiency_score", 0.0))


def compute_suff_perturbation(item: dict, q2img: dict, scorer_fn) -> float:
    """
    Sufficiency (image perturbation) — for SFT/GRPO with bounding boxes.
    Reveal ONLY cited concept regions; check if model can still answer.
    sufficiency = P(answer | concepts_only_image) / P(answer | full_image)
    """
    question = item.get("question", "").strip()
    concepts = parse_boxes(item.get("pred_output", ""))
    if not concepts:
        return compute_suff_llm(item)  # Fallback

    img = q2img.get(question.lower())
    if img is None:
        return 0.0

    img_arr = np.array(img.convert("RGB"))
    w, h = img.size

    # Sufficiency image: black canvas, reveal only cited regions
    suff_arr = np.zeros_like(img_arr)
    for c in concepts:
        x1, y1, x2, y2 = c["box"]
        px = [int(x1*w), int(y1*h), int(x2*w), int(y2*h)]
        px = [max(0, px[0]), max(0, px[1]), min(w, px[2]), min(h, px[3])]
        if px[2] > px[0] and px[3] > px[1]:
            suff_arr[px[1]:px[3], px[0]:px[2]] = img_arr[px[1]:px[3], px[0]:px[2]]

    suff_img = Image.fromarray(suff_arr)
    P0   = scorer_fn(img, question)
    Psuf = scorer_fn(suff_img, question)

    if P0 < 1e-4:
        return 1.0 if Psuf > 1e-4 else 0.0
    return float(min(1.0, Psuf / P0))


# ─── METRIC 3: Necessity ──────────────────────────────────────────────────────

def compute_nec_llm(item: dict) -> float:
    """
    Necessity (LLM judge) — for baselines without bounding boxes.
    Are the stated observations actually necessary for the answer?
    """
    reasoning = item.get("reasoning", item.get("pred_output", ""))[:2000]
    answer = item.get("answer", item.get("pred_output", ""))[:200]
    question = item.get("question", "")

    if not reasoning:
        return 0.0

    prompt = f"""You are evaluating causal necessity in medical reasoning.

Question: {question}
Model Reasoning: {reasoning}
Model Answer: {answer}

NECESSITY: For each distinct visual observation mentioned in the reasoning,
assess: "If this observation were absent, would the answer still be supportable?"

Score each observation:
- 1.0: Critical — answer would fail without it
- 0.5: Supportive — answer weakened but possible
- 0.0: Irrelevant — observation doesn't affect the answer

Average across all observations.
Return JSON: {{"necessity_score": float, "key_observations": ["list"], "reason": "one sentence"}}"""

    res = _call_text(prompt)
    return float(res.get("necessity_score", 0.0))


def compute_nec_perturbation(item: dict, q2img: dict, scorer_fn) -> float:
    """
    Necessity (image perturbation) — for SFT/GRPO with bounding boxes.
    CN = mean over concepts of: max(0, P0 - P_masked)
    """
    question = item.get("question", "").strip()
    concepts = parse_boxes(item.get("pred_output", ""))
    if not concepts:
        return compute_nec_llm(item)  # Fallback

    img = q2img.get(question.lower())
    if img is None:
        return 0.0

    img_arr = np.array(img.convert("RGB"))
    w, h = img.size
    P0 = scorer_fn(img, question)

    deltas = []
    for c in concepts:
        x1, y1, x2, y2 = c["box"]
        px = [int(x1*w), int(y1*h), int(x2*w), int(y2*h)]
        px = [max(0, px[0]), max(0, px[1]), min(w, px[2]), min(h, px[3])]
        if px[2] <= px[0] or px[3] <= px[1]:
            continue

        # Black-out mask
        masked_arr = img_arr.copy()
        masked_arr[px[1]:px[3], px[0]:px[2]] = 0
        masked_img = Image.fromarray(masked_arr)
        Pmask = scorer_fn(masked_img, question)
        deltas.append(max(0.0, P0 - Pmask))

    return float(np.mean(deltas)) if deltas else 0.0


# ─── METRIC 4: Faithfulness ───────────────────────────────────────────────────

def compute_faith(item: dict, img_b64: str) -> float:
    """
    Faithfulness (VLM judge): are visual claims in the reasoning grounded in the image?
    faith = grounded_claims / total_visual_claims
    Uses vision model with text-only fallback if vision judge is unavailable.
    """
    reasoning = item.get("pred_output", "")[:2000]
    question  = item.get("question", "")

    if not reasoning:
        return 0.0

    prompt = f"""You are evaluating perceptual faithfulness in medical VLM reasoning.

Question: {question}
Model Reasoning: {reasoning}

Task: Identify every VISUAL CLAIM in the reasoning (any statement about what is visible
in the image, e.g. "I see X", "The image shows Y", "There is Z", "X appears enlarged").

For each visual claim, determine if the image actually shows what is claimed.

Return ONLY this JSON (no markdown, no explanation):
{{"total_claims": int, "grounded_count": int, "faithfulness_score": float}}
Where faithfulness_score = grounded_count / max(1, total_claims)"""

    # Try vision judge first
    if img_b64:
        res = _call_vision(prompt, img_b64)
        score = res.get("faithfulness_score")
        if score is not None:
            return float(score)

    # Text-only fallback
    text_prompt = f"""Evaluate faithfulness of this medical AI reasoning.

Question: {question}
Reasoning: {reasoning}

Assume you are a radiologist. Are the visual claims in this reasoning plausible and
clinically grounded for this type of question? Score the faithfulness 0.0-1.0.

Return JSON: {{"faithfulness_score": float, "reason": "one sentence"}}"""
    res = _call_text(text_prompt)
    return float(res.get("faithfulness_score", 0.5))


# ─── Perturbation Scorer (SFT/GRPO only) ─────────────────────────────────────

def build_unsloth_scorer(model, tokenizer):
    """
    Returns a scorer function: (PIL.Image, question) -> P ∈ [0,1]
    Uses yes/no logit probability extraction.
    """
    import torch

    YES_TOKENS = {"yes", "Yes", "YES", "y", "Y"}
    NO_TOKENS  = {"no",  "No",  "NO",  "n", "N"}

    def score(image: Image.Image, question: str) -> float:
        try:
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": image.convert("RGB")},
                    {"type": "text",  "text": f"{question}\nAnswer with yes or no."}
                ]
            }]
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer([image.convert("RGB")], text=[text],
                               return_tensors="pt").to(model.device)

            with torch.no_grad():
                out = model(**inputs)
                logits = out.logits[0, -1, :]

            # Get yes/no token IDs
            yes_ids = [tokenizer.encode(t, add_special_tokens=False)[0]
                       for t in YES_TOKENS if tokenizer.encode(t, add_special_tokens=False)]
            no_ids  = [tokenizer.encode(t, add_special_tokens=False)[0]
                       for t in NO_TOKENS  if tokenizer.encode(t, add_special_tokens=False)]

            yes_logit = max(logits[i].item() for i in yes_ids) if yes_ids else -999
            no_logit  = max(logits[i].item() for i in no_ids)  if no_ids  else -999

            # Softmax over yes/no
            exp_y = math.exp(yes_logit)
            exp_n = math.exp(no_logit)
            P = exp_y / (exp_y + exp_n + 1e-9)
            return float(P)
        except Exception:
            return 0.5

    return score


# ─── Per-Sample Evaluation ────────────────────────────────────────────────────

def evaluate_sample_baseline(item: dict, img_b64: Optional[str],
                              q2gt: dict) -> dict:
    """All 4 metrics via LLM judge (baselines — no boxes)."""
    sid = item.get("source_id", item.get("idx", "unk"))
    sr    = compute_sr(item, q2gt)
    suff  = compute_suff_llm(item)
    nec   = compute_nec_llm(item)
    faith = compute_faith(item, img_b64) if img_b64 else 0.0
    return {
        "source_id": sid,
        "sr":    sr,
        "suff":  suff,
        "nec":   nec,
        "faith": faith,
    }


def evaluate_sample_ours(item: dict, img_b64: Optional[str],
                          q2gt: dict, q2img: dict,
                          scorer_fn) -> dict:
    """Fallback for when we don't separate phases"""
    pass


# ─── Runner ───────────────────────────────────────────────────────────────────

def run_eval(results_path: str, tag: str, output_dir: str,
             ours: bool = False, model_path: Optional[str] = None,
             workers: int = 12, n: Optional[int] = None):

    out_path = Path(output_dir) / f"eval_{tag}.json"
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Evaluating: {tag} ({'ours (perturbation)' if ours else 'baseline (LLM judge)'})")
    print(f"{'='*60}")

    # Load results
    with open(results_path) as f:
        data = json.load(f)
    items = data.get("results", data) if isinstance(data, dict) else data
    if n:
        items = items[:n]
    print(f"Loaded {len(items)} samples from {results_path}")

    # Load GT concepts for SR
    print("Loading GT concepts from HF ...")
    gt_ds = load_dataset("rishuKumar404/vqa-rad-sft-dag-v3-test-with-delta", split="train")
    q2gt = {r["question"].strip().lower(): str(r.get("concepts_json", "[]")) for r in gt_ds}

    # Load images
    print("Loading images ...")
    vqa_rad = load_dataset("flaviagiammarino/vqa-rad", split="test")
    q2img_pil: dict[str, Image.Image] = {}
    q2img_b64: dict[str, str] = {}
    for row in tqdm(vqa_rad, desc="Encoding images"):
        pil = row["image"].convert("RGB")
        key = row["question"].strip().lower()
        q2img_pil[key] = pil
        q2img_b64[key] = encode_pil(pil)

    # Load Unsloth scorer for SFT/GRPO
    scorer_fn = None
    if ours and model_path:
        print(f"Loading local model for perturbation scoring: {model_path}")
        from unsloth import FastVisionModel
        model, tokenizer = FastVisionModel.from_pretrained(
            model_name=model_path, load_in_4bit=True, dtype=None
        )
        FastVisionModel.for_inference(model)
        scorer_fn = build_unsloth_scorer(model, tokenizer)
        print("Scorer ready.")

    # Resume support
    eval_results, done_ids = [], set()
    if out_path.exists():
        with open(out_path) as f:
            existing = json.load(f)
        eval_results = existing.get("results", [])
        done_ids = {r["source_id"] for r in eval_results}
        print(f"Resuming: {len(done_ids)} already evaluated.")

    pending = [it for it in items
               if it.get("source_id", it.get("idx", -1)) not in done_ids]

    def get_img_b64(item):
        q = item.get("question", "").strip().lower()
        b64 = q2img_b64.get(q)
        if not b64:
            for k in q2img_b64:
                if q[:50] in k:
                    return q2img_b64[k]
        return b64

    def save():
        with open(out_path, "w") as f:
            json.dump({
                "tag": tag,
                "ours": ours,
                "n": len(eval_results),
                "results": eval_results
            }, f, indent=2)

    print(f"Evaluating {len(pending)} samples ...")

    if ours and scorer_fn is not None:
        # Phase 1: Local GPU perturbation (sequential, ~1-2s per sample)
        print("Phase 1: Local GPU perturbation scoring (Suff/Nec) ...")
        for i, item in enumerate(tqdm(pending, desc=f"[{tag}] perturbation")):
            item["temp_suff"] = compute_suff_perturbation(item, q2img_pil, scorer_fn)
            item["temp_nec"]  = compute_nec_perturbation(item, q2img_pil, scorer_fn)

        # Phase 2: API scoring (parallel, ~20s per sample but 12x parallel)
        print("Phase 2: API scoring (SR/Faith) in parallel ...")
        def run_api(item):
            img_b64 = get_img_b64(item)
            sr = compute_sr(item, q2gt)
            faith = compute_faith(item, img_b64) if img_b64 else 0.0
            return {
                "source_id": item.get("source_id", item.get("idx", "unk")),
                "sr": sr,
                "suff": item.get("temp_suff", 0.0),
                "nec": item.get("temp_nec", 0.0),
                "faith": faith
            }

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(run_api, item): item for item in pending}
            for i, future in enumerate(tqdm(as_completed(futures), total=len(futures), desc=f"[{tag}] API")):
                res = future.result()
                if res:
                    eval_results.append(res)
                if (i + 1) % 25 == 0:
                    save()
    else:
        # Pure API — run in parallel
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(evaluate_sample_baseline,
                                item, get_img_b64(item), q2gt): item
                for item in pending
            }

            for i, future in enumerate(
                tqdm(as_completed(futures), total=len(futures), desc=f"[{tag}]")
            ):
                res = future.result()
                if res:
                    eval_results.append(res)
                if (i + 1) % 25 == 0:
                    save()

    save()

    # Summary stats
    def mean_std(key):
        vals = [r[key] for r in eval_results if r.get(key) is not None]
        if not vals:
            return 0.0, 0.0
        return float(np.mean(vals)), float(np.std(vals))

    sr_m,    sr_s    = mean_std("sr")
    suff_m,  suff_s  = mean_std("suff")
    nec_m,   nec_s   = mean_std("nec")
    faith_m, faith_s = mean_std("faith")

    summary = {
        "tag": tag,
        "n": len(eval_results),
        "SR":    {"mean": sr_m,    "std": sr_s},
        "Suff":  {"mean": suff_m,  "std": suff_s},
        "Nec":   {"mean": nec_m,   "std": nec_s},
        "Faith": {"mean": faith_m, "std": faith_s},
    }

    # Append summary to output file
    with open(out_path) as f:
        out_data = json.load(f)
    out_data["summary"] = summary
    with open(out_path, "w") as f:
        json.dump(out_data, f, indent=2)

    print(f"\n[{tag}] Results:")
    print(f"  SR:    {sr_m:.4f} ± {sr_s:.4f}")
    print(f"  Suff:  {suff_m:.4f} ± {suff_s:.4f}")
    print(f"  Nec:   {nec_m:.4f} ± {nec_s:.4f}")
    print(f"  Faith: {faith_m:.4f} ± {faith_s:.4f}")
    print(f"  Saved → {out_path}")

    return summary


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate all 4 faithfulness metrics")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--results",     help="Path to single results JSON")
    group.add_argument("--results-dir", help="Directory with multiple results JSONs (--all mode)")
    parser.add_argument("--tag",         help="Label for this run (required with --results)")
    parser.add_argument("--output-dir",  default="eval_results")
    parser.add_argument("--ours",        action="store_true",
                        help="Enable perturbation-based Suff/Nec (SFT/GRPO only)")
    parser.add_argument("--model",       help="Checkpoint path for perturbation scorer")
    parser.add_argument("--workers",     type=int, default=12)
    parser.add_argument("--n",           type=int, default=None)
    args = parser.parse_args()

    if args.results:
        if not args.tag:
            parser.error("--tag is required with --results")
        run_eval(
            results_path=args.results,
            tag=args.tag,
            output_dir=args.output_dir,
            ours=args.ours,
            model_path=args.model,
            workers=args.workers,
            n=args.n,
        )
    else:
        # All mode: auto-discover results files
        results_dir = Path(args.results_dir)
        for results_file in sorted(results_dir.glob("*.json")):
            tag = results_file.stem           # e.g. "baseline_cot" or "ours_grpo"
            is_ours = tag.startswith("ours_")
            out_file = Path(args.output_dir) / f"eval_{tag}.json"
            if out_file.exists():
                print(f"[{tag}] Already evaluated. Skipping.")
                continue
            run_eval(
                results_path=str(results_file),
                tag=tag,
                output_dir=args.output_dir,
                ours=is_ours and args.ours,
                model_path=args.model if is_ours else None,
                workers=args.workers,
                n=args.n,
            )


if __name__ == "__main__":
    main()
